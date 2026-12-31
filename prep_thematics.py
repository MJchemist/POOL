#!/usr/bin/env python3
# Author: Masoud Keramati
# Ondrechen Research Group, Northeastern University
# License: MIT
"""
prep_thematics.py -- open-source replacement for the Tinker/UHBD front end
(makeinput + <PDBID>.hbuild.csh + fixpkasdosbs).

It turns a raw PDB into the two files the rest of the open pipeline needs:
    pkaSH.pdb      protonated protein, CHARMM19 variant residue names
    sitesinpr.pdb  ordered titratable-site list (site atom serial = charge center)

Then:  apbs_pool.py  ->  titrate_mom.py  ->  POOL Java.  No Tinker, no UHBD.

STAGES
  [0] strip terminal HIS   -- protocol rule: the first and last residue of the
                              input PDB must not be HIS. Remove iteratively from
                              each end until the terminal residue is not HIS.
  [1] protonate            -- PDB2PQR (ships with APBS). Adds/optimizes hydrogens,
                              identifies chain termini, assigns HIS tautomers.
                              Default: all HISE (matches .key `HISD-LIST NO`).
  [2] translate + emit     -- reimplements fixpkasdosbs: map PDB2PQR names to the
                              CHARMM19 variant vocabulary in pkaS.dat, take
                              charges/radii from pkaS.dat, detect disulfides (CSS),
                              write pkaSH.pdb + sitesinpr.pdb.

The Tinker H-build's minimize/dynamics/average dance only produced relaxed
hydrogen positions on a fixed heavy-atom frame; PDB2PQR's optimizer subsumes it,
so that machinery (and the .key ACTIVE/INACTIVE list) is not reproduced.

Charge-center atom per titratable type (derived from 1cez pkaSH.pdb vs sitesinpr):
    N-terminus -> N     C-terminus -> C
    LYS -> NZ   ARG -> CZ   HIS -> ND1
    ASP -> CG   GLU -> CD   TYR -> OH   CYS -> SG
"""

import argparse
import os
import subprocess
import sys

# Site charge-center atom and formal-charge sign per titratable residue type.
SITE_ATOM = {
    "LYS": ("NZ", +1), "ARG": ("CZ", +1), "HIS": ("ND1", +1),
    "ASP": ("CG", -1), "GLU": ("CD", -1), "TYR": ("OH", -1), "CYS": ("SG", -1),
}
NTERM_ATOM = ("N", +1)
CTERM_ATOM = ("C", -1)

# How CHARMM19 variant names in pkaS.dat map from a base 3-letter residue.
# Interior residues keep the base name; termini get N/C suffix; HIS tautomer -> HISB.
def variant_name(base, is_nterm, is_cterm, his_tautomer="E", is_disulfide=False):
    b = base.upper()
    if b in ("HIS", "HIE", "HID", "HIP"):
        b = "HISB" if his_tautomer == "E" else "HISA"
    if b == "CYS" and is_disulfide:
        b = "CSS"
    if is_nterm:
        return b + "N"
    if is_cterm:
        return b + "C"
    return b


# ----------------------------------------------------------------------------
# Minimal PDB residue model
# ----------------------------------------------------------------------------
class Residue:
    __slots__ = ("resname", "chain", "resseq", "icode", "atoms")
    def __init__(self, resname, chain, resseq, icode):
        self.resname = resname; self.chain = chain
        self.resseq = resseq; self.icode = icode
        self.atoms = []          # list of dicts: name,x,y,z,element


def best_altlocs(path):
    """For every atom that has alternate locations, the altloc code carrying the highest
    occupancy. A PDB file lists altlocs alphabetically, not by occupancy, so altloc A is
    not always the dominant conformer (7NEI chain B is one example: its catalytic Ser131
    is altloc B at 0.68, against altloc A at 0.32). Ties keep the one listed first."""
    best = {}
    with open(path) as fh:
        for line in fh:
            if not line.startswith("ATOM"):
                continue
            alt = line[16:17]
            if alt in (" ", ""):
                continue
            key = (line[21:22].strip(), line[22:26].strip(), line[26:27].strip(),
                   line[12:16].strip())
            try:
                occ = float(line[54:60])
            except ValueError:
                occ = 0.0
            if key not in best or occ > best[key][0]:
                best[key] = (occ, alt)
    return dict((k, v[1]) for k, v in best.items())


def read_pdb_residues(path):
    """Residues from ATOM records. HETATM (waters, ligands, ions) is skipped -- pkaS.dat
    has no parameters for them -- and of each atom's alternate locations only the one with
    the highest occupancy is kept, so the heavy-atom frame is a single conformer."""
    residues = []
    cur = None
    skipped_het = set()
    best_alt = best_altlocs(path)
    with open(path) as fh:
        for line in fh:
            if line.startswith("TER"):
                cur = None
                continue
            if line.startswith("HETATM"):
                skipped_het.add(line[17:20].strip())
                continue
            if not line.startswith("ATOM"):
                continue
            name = line[12:16].strip()
            altloc = line[16:17]
            if altloc not in (" ", ""):
                akey = (line[21:22].strip(), line[22:26].strip(), line[26:27].strip(), name)
                if best_alt.get(akey, altloc) != altloc:
                    continue                               # not the dominant conformer
            resname = line[17:20].strip()
            chain = line[21:22].strip()
            resseq = line[22:26].strip()
            icode = line[26:27].strip()
            try:
                x = float(line[30:38]); y = float(line[38:46]); z = float(line[46:54])
            except ValueError:
                continue
            element = line[76:78].strip() or name[0]
            key = (chain, resseq, icode, resname)
            if cur is None or (cur.chain, cur.resseq, cur.icode) != (chain, resseq, icode):
                cur = Residue(resname, chain, resseq, icode)
                residues.append(cur)
            cur.atoms.append(dict(name=name, x=x, y=y, z=z, element=element))
    if skipped_het:
        sys.stderr.write("skipped HETATM residues (no pkaS.dat parameters): %s\n"
                         % ", ".join(sorted(skipped_het)))
    return residues


# ----------------------------------------------------------------------------
# [0] strip terminal HIS (iteratively) from each end of the structure
# ----------------------------------------------------------------------------
def strip_terminal_his(residues):
    removed = []
    def is_his(r):
        return r.resname.upper() in ("HIS", "HIE", "HID", "HIP", "HSD", "HSE", "HSP")
    while residues and is_his(residues[0]):
        removed.append(("N-term", residues[0].resname, residues[0].resseq))
        residues.pop(0)
    while residues and is_his(residues[-1]):
        removed.append(("C-term", residues[-1].resname, residues[-1].resseq))
        residues.pop()
    return residues, removed


# Force the THEMATICS neutral reference states, expressed as PDB2PQR's fixed-state
# residue names (PDB2PQR keeps these fixed during optimization):
#   Asp -> ASH (neutral COOH)   Glu -> GLH   Lys -> LYN (neutral NH2)
#   His -> HIE (Neps-H, = pkaS HISB)   disulfide Cys -> CYX
# This makes every titratable residue neutral so PDB2PQR's integer-charge check
# passes, and places the reference-state protons (HD/HE/2xHZ/etc.).
NEUTRAL_STATE = {"ASP": "ASH", "GLU": "GLH", "LYS": "LYN",
                 "HIS": "HIE", "HIE": "HIE", "HID": "HIE", "HIP": "HIE"}

def force_reference_states(residues, his_tautomer="E"):
    disulf = find_disulfides(residues)
    renamed = []
    his_target = "HIE" if his_tautomer == "E" else "HID"
    for idx, r in enumerate(residues):
        base = r.resname.upper()
        new = None
        if base in ("CYS", "CYX", "CSS") and idx in disulf:
            new = "CYX"
        elif base in ("HIS", "HIE", "HID", "HIP"):
            new = his_target
        elif base in NEUTRAL_STATE:
            new = NEUTRAL_STATE[base]
        if new and new != r.resname:
            renamed.append((r.resname, r.resseq, new))
            r.resname = new
    return residues, renamed


def write_pdb(residues, path, params_names=None):
    """Write residues in STANDARD PDB columns for handing to PDB2PQR. Residue names
    here are 3-letter standard/reference-state names (ALA, ASH, GLH, LYN, HIE, CYX),
    which fit cols 18-20 with chain in 22. (The final pkaSH.pdb uses the separate
    UHBD chain-less writer _write_pdb_serialized for the 4-char variant names.)"""
    serial = 0
    with open(path, "w") as fh:
        for r in residues:
            rn = r.resname[:3].rjust(3)          # standard 3-char residue field
            chain = (r.chain or " ")[:1]
            for a in r.atoms:
                if params_names is not None and (r.resname, a["name"]) not in params_names:
                    continue
                serial += 1
                # columns: 13-16 name, 18-20 resName, 22 chainID, 23-26 resSeq
                fh.write("ATOM  %5d %-4s %3s %1s%4s    %8.3f%8.3f%8.3f\n" % (
                    serial, _atname(a["name"]), rn, chain,
                    str(r.resseq).rjust(4), a["x"], a["y"], a["z"]))
        fh.write("TER\nEND\n")


def _atname(name):
    # PDB atom-name column convention: 1-3 char names start at col 14 (one space).
    if len(name) >= 4:
        return name[:4]
    return " " + name.ljust(3)


# ----------------------------------------------------------------------------
# [1] protonate with PDB2PQR
# ----------------------------------------------------------------------------
def run_pdb2pqr(in_pdb, out_pqr, userff, usernames, neutral_termini=True, extra=None):
    """Strategy 1: assign charges/radii from the pkaS user forcefield. No --with-ph
    (fixed neutral reference states come from the residue renaming), no --ff CHARMM."""
    exe = None
    for cand in ("pdb2pqr", "pdb2pqr30", "pdb2pqr.py"):
        if _which(cand):
            exe = cand; break
    if exe is None:
        sys.exit("ERROR: pdb2pqr not found on PATH (it ships with APBS).")
    cmd = [exe, "--userff", userff, "--usernames", usernames, "--keep-chain"]
    if neutral_termini:
        cmd += ["--neutraln", "--neutralc"]
    if extra:
        cmd += extra
    cmd += [in_pdb, out_pqr]
    sys.stderr.write("running: %s\n" % " ".join(cmd))
    subprocess.run(cmd, check=True)
    return out_pqr


def _which(x):
    for p in os.environ.get("PATH", "").split(os.pathsep):
        f = os.path.join(p, x)
        if os.path.isfile(f) and os.access(f, os.X_OK):
            return f
    return None


# ----------------------------------------------------------------------------
# disulfide detection: SG-SG within 2.5 A
# ----------------------------------------------------------------------------
def find_disulfides(residues):
    sgs = []
    for ri, r in enumerate(residues):
        if r.resname.upper().startswith("CY"):
            for a in r.atoms:
                if a["name"] == "SG":
                    sgs.append((ri, a))
    ss = set()
    for i in range(len(sgs)):
        for j in range(i + 1, len(sgs)):
            (ri, ai), (rj, aj) = sgs[i], sgs[j]
            d2 = (ai["x"]-aj["x"])**2 + (ai["y"]-aj["y"])**2 + (ai["z"]-aj["z"])**2
            if d2 < 2.5**2:
                ss.add(ri); ss.add(rj)
    return ss


# ----------------------------------------------------------------------------
# [2] translate protonated structure -> pkaSH.pdb + sitesinpr.pdb
# ----------------------------------------------------------------------------
def parse_params_resnames(params_path):
    """Set of residue names defined in pkaS.dat (to validate our variant names)."""
    names = set()
    with open(params_path) as fh:
        for line in fh:
            t = line.split()
            if len(t) >= 6 and t[0].upper() not in ("MINE", "RESI"):
                names.add(t[0])
    return names


def parse_params_atomset(params_path):
    """Set of (resname, atomname) pairs defined in pkaS.dat -- the united-atom set."""
    pairs = set()
    with open(params_path) as fh:
        for line in fh:
            t = line.split()
            if len(t) >= 6 and t[0].upper() not in ("MINE", "RESI"):
                pairs.add((t[0], t[1]))
    return pairs


def parse_params_charges(params_path):
    """dict[resname][atomname] = charge, from pkaS.dat."""
    blocks = {}
    with open(params_path) as fh:
        for line in fh:
            t = line.split()
            if len(t) >= 6 and t[0].upper() not in ("MINE", "RESI"):
                try:
                    blocks.setdefault(t[0], {})[t[1]] = float(t[2])
                except ValueError:
                    pass
    return blocks


# ----------------------------------------------------------------------------
# Termini, hydrogen naming/repair, and completeness checks
# ----------------------------------------------------------------------------
def find_termini(residues):
    """Indices of N- and C-terminal residues: first/last residue of every chain
    (a change of chain ID starts a new chain). Chain breaks inside a chain are
    only reported, not treated as termini (UHBD/makeinput did not either)."""
    n = len(residues)
    nterm, cterm = {0}, {n - 1}
    for i in range(1, n):
        a, b = residues[i - 1], residues[i]
        if (a.chain or "") != (b.chain or ""):
            cterm.add(i - 1)
            nterm.add(i)
            continue
        c, nn = _get(a, "C"), _get(b, "N")
        if c and nn and _dist(c, nn) > 2.0:
            sys.stderr.write("WARN: chain break between %s%s and %s%s (C-N %.1f A); "
                             "not treated as termini\n"
                             % (a.resname, a.resseq, b.resname, b.resseq, _dist(c, nn)))
    return nterm, cterm


def _get(r, name):
    for a in r.atoms:
        if a["name"] == name:
            return a
    return None


def _xyz(a):
    return (a["x"], a["y"], a["z"])


def _dist(a, b):
    return sum((p - q) ** 2 for p, q in zip(_xyz(a), _xyz(b))) ** 0.5


def _sub(p, q):
    return tuple(x - y for x, y in zip(p, q))


def _norm(v):
    l = sum(x * x for x in v) ** 0.5
    return tuple(x / l for x in v)


def _dot(p, q):
    return sum(x * y for x, y in zip(p, q))


def _cross(p, q):
    return (p[1] * q[2] - p[2] * q[1], p[2] * q[0] - p[0] * q[2], p[0] * q[1] - p[1] * q[0])


def _place(origin, bond, along, perp, angle_deg, perp2=None, phi_deg=0.0):
    """Point at distance `bond` from origin, making `angle_deg` with -along (i.e. the
    bond angle to the atom `along` points away from), rotated by phi about `along`."""
    import math
    th = math.radians(180.0 - angle_deg)
    ph = math.radians(phi_deg)
    side = perp if perp2 is None else tuple(math.cos(ph) * a + math.sin(ph) * b
                                             for a, b in zip(perp, perp2))
    d = tuple(math.cos(th) * u + math.sin(th) * s for u, s in zip(along, side))
    return tuple(o + bond * x for o, x in zip(origin, d))


def _frame(center, back, ref):
    """Unit vector u = center-back, unit v perpendicular to u toward `ref`, w = u x v."""
    u = _norm(_sub(center, back))
    p = _sub(ref, back)
    v = _norm(tuple(a - _dot(p, u) * b for a, b in zip(p, u)))
    return u, v, _cross(u, v)


def _new_h(name, pos):
    return dict(name=name, x=pos[0], y=pos[1], z=pos[2], element="H")


# PDB2PQR writes its own canonical proton names; pkaS.dat uses CHARMM19 names.
# (Verified on a real PDB2PQR run: ASH HD2 sits on OD2 and GLH HE2 on OE2, the same
# oxygens that carry HD/HE in pkaS.dat and in the Tinker-built reference.)
PQR_TO_PKAS = {
    "ASP": {"HD1": "HD", "HD2": "HD"},
    "GLU": {"HE1": "HE", "HE2": "HE"},
}


def _base3(resname):
    b = resname.upper()
    if b.endswith(("N", "C")) and len(b) == 4:
        b = b[:3]
    return {"CSS": "CYS", "CYX": "CYS", "HISB": "HIS", "HISA": "HIS"}.get(b, b[:3])


def fix_hydrogens(residues, nterm, cterm, params_atoms):
    """Translate PDB2PQR proton names to pkaS.dat names and (re)build the hydrogens
    pkaS.dat expects but PDB2PQR does not provide: terminal HT1/HT2 and HXT (PDB2PQR
    drops both terminal residues with this user forcefield; _restore_dropped_termini
    puts back only their heavy atoms) and any missing backbone amide H."""
    from collections import Counter
    fixed = Counter()
    for idx, r in enumerate(residues):
        rn = r.resname
        # 1. rename PDB2PQR protons to pkaS.dat names
        ren = PQR_TO_PKAS.get(_base3(rn), {})
        for a in r.atoms:
            new = ren.get(a["name"])
            if new and (rn, new) in params_atoms and not _get(r, new):
                fixed["%s %s->%s" % (_base3(rn), a["name"], new)] += 1
                a["name"] = new

        N, CA, C = _get(r, "N"), _get(r, "CA"), _get(r, "C")

        # 2. N-terminus: neutral NH2 with pkaS names HT1, HT2 (HT3 if defined)
        if idx in nterm:
            want = [h for h in ("HT1", "HT2", "HT3") if (rn, h) in params_atoms]
            have = [h for h in want if _get(r, h)]
            if want and len(have) < len(want) and N and CA and C:
                old = [a for a in r.atoms if a["name"].startswith("H") and
                       a["name"] not in want and _dist(a, N) < 1.3]
                missing = [h for h in want if not _get(r, h)]
                u, v, w = _frame(_xyz(N), _xyz(CA), _xyz(C))
                phis = {1: [180.0], 2: [120.0, -120.0], 3: [180.0, 60.0, -60.0]}[len(want)]
                for k, h in enumerate(missing):
                    if old:                              # reuse a PDB2PQR position
                        a = old.pop(0)
                        a["name"] = h
                    else:                                # build sp3 position
                        r.atoms.append(_new_h(h, _place(_xyz(N), 1.01, u, v, 109.5, w,
                                                        phis[want.index(h)])))
                    fixed["N-term %s" % h] += 1

        # 3. backbone amide H (missing on restored terminal residues)
        elif (rn, "H") in params_atoms and not _get(r, "H") and N and CA and idx > 0:
            prev_c = _get(residues[idx - 1], "C")
            if prev_c and _dist(prev_c, N) < 2.0:
                d = _norm(tuple(a + b for a, b in zip(_norm(_sub(_xyz(N), _xyz(prev_c))),
                                                      _norm(_sub(_xyz(N), _xyz(CA))))))
                r.atoms.append(_new_h("H", tuple(p + 1.01 * x for p, x in zip(_xyz(N), d))))
                fixed["amide H"] += 1

        # 4. C-terminus: neutral COOH proton HXT on OXT (syn to O)
        if idx in cterm and (rn, "HXT") in params_atoms and not _get(r, "HXT"):
            OXT, O = _get(r, "OXT"), _get(r, "O")
            if OXT and O and C:
                near = [a for a in r.atoms if a["name"].startswith("H") and _dist(a, OXT) < 1.2]
                if near:
                    near[0]["name"] = "HXT"
                else:
                    u, v, _ = _frame(_xyz(OXT), _xyz(C), _xyz(O))
                    r.atoms.append(_new_h("HXT", _place(_xyz(OXT), 0.96, u, v, 109.5)))
                fixed["C-term HXT"] += 1
            else:
                sys.stderr.write("WARN: C-terminus %s %s has no OXT; cannot place HXT\n"
                                 % (rn, r.resseq))
    if fixed:
        sys.stderr.write("hydrogen fixes: %s\n" % ", ".join(
            "%s x%d" % kv for kv in sorted(fixed.items())))
    return fixed


# ----------------------------------------------------------------------------
# Fixed-frame hydrogen builder (the Tinker way: heavy atoms never move)
# ----------------------------------------------------------------------------
# Tinker's hbuild (setactive H only -> minimize -> dynamics -> average) placed the
# pkaS.dat united-atom hydrogens on the UNMOVED heavy-atom frame. This builder does the
# same deterministically: ideal geometry for the fixed hydrogens, and a hydrogen-bond
# search for rotatable ones. Conventions below were measured on the Tinker-built 1CEZ
# pkaSH.pdb (e.g. Arg HH11 cis to NE; Asn HD21 trans to OD1; COOH mostly syn).
# Tinker's own rotor H positions came from averaged dynamics and cannot be reproduced.
_BOND_NH, _BOND_OH, _BOND_SH = 1.01, 0.96, 1.33

# canonical hydrogen order within a residue (as written by Tinker/xyzpdb)
H_ORDER = ["HT1", "HT2", "HT3", "H", "HE", "HH11", "HH12", "HH21", "HH22", "HD",
           "HD1", "HD21", "HD22", "HE1", "HE2", "HE21", "HE22", "HG", "HG1", "HH",
           "HZ1", "HZ2", "HZ3", "HXT"]


def _is_h(a):
    return a.get("element", "").upper() == "H" or a["name"][0] == "H" or \
        (a["name"][0].isdigit() and a["name"][1:2] == "H")


def _bisector_h(center, a, b, bond):
    d = _norm(tuple(x + y for x, y in zip(_norm(_sub(center, a)), _norm(_sub(center, b)))))
    return tuple(c + bond * x for c, x in zip(center, d))


class _Grid:
    """Cell list over heavy atoms (+ hydrogens as they are placed) for H placement."""
    def __init__(self, residues, cell=3.5):
        self.cell = cell
        self.cells = {}
        for r in residues:
            for a in r.atoms:
                if not _is_h(a):
                    self.add(a, r)

    def _key(self, p):
        return tuple(int(c // self.cell) for c in p)

    def add(self, a, r):
        self.cells.setdefault(self._key(_xyz(a)), []).append((a, r))

    def near(self, p, rad):
        kx, ky, kz = self._key(p)
        n = int(rad // self.cell) + 1
        for i in range(kx - n, kx + n + 1):
            for j in range(ky - n, ky + n + 1):
                for k in range(kz - n, kz + n + 1):
                    for a, r in self.cells.get((i, j, k), ()):
                        q = _xyz(a)
                        d = sum((x - y) ** 2 for x, y in zip(p, q)) ** 0.5
                        if d <= rad:
                            yield a, r, d


def _is_acceptor(a, r):
    """Hydrogen-bond acceptors: every oxygen, plus the unprotonated His ring nitrogen."""
    nm = a["name"]
    if nm[0] == "O":
        return True
    if r.resname.startswith("HISB") and nm == "ND1":     # HISB = H on NE2
        return True
    if r.resname.startswith("HISA") and nm == "NE2":     # HISA = H on ND1
        return True
    return False


def _score_h(grid, donor, hpos):
    """Lower is better: -1 per good hydrogen bond, + penalty for close contacts."""
    s = 0.0
    dx = _xyz(donor)
    for a, r, d in grid.near(hpos, 3.0):
        if a is donor:
            continue
        if _dist(a, donor) < 1.95 and not _is_h(a):     # bonded to the donor
            continue
        if _is_h(a):
            if d < 1.7:
                s += (1.7 - d) * 5.0
            continue
        if _is_acceptor(a, r) and d < 2.6:
            v1 = _sub(dx, hpos); v2 = _sub(_xyz(a), hpos)
            cosang = _dot(v1, v2) / ((_dot(v1, v1) * _dot(v2, v2)) ** 0.5)
            if cosang < -0.34:                               # D-H...A angle > 110 deg
                s -= 1.0
                continue
        if d < 2.2:
            s += (2.2 - d) * 5.0
    return s


def _rotor(grid, r, donor, back, ref, names, bond, angle, phis, sets, bias=None):
    """Try each candidate set of dihedrals (relative to ref-back-donor-H) and keep the
    one with the best hydrogen-bond score. `sets` is a list of tuples of phi offsets
    (one per name), `phis` the base dihedrals scanned."""
    u, v, w = _frame(_xyz(donor), _xyz(back), _xyz(ref))
    best = None
    for p0 in phis:
        for offs in sets:
            pos = [_place(_xyz(donor), bond, u, v, angle, w, p0 + o) for o in offs]
            sc = sum(_score_h(grid, donor, p) for p in pos)
            if bias:
                sc += bias(p0)
            if best is None or sc < best[0] - 1e-9:
                best = (sc, pos)
    out = []
    for nm, p in zip(names, best[1]):
        a = _new_h(nm, p)
        r.atoms.append(a); grid.add(a, r); out.append(a)
    return out


def build_all_hydrogens(residues, nterm, cterm, params_atoms):
    """Remove any hydrogens and build exactly the pkaS.dat hydrogens on the fixed
    heavy-atom frame. Returns a Counter of what was built."""
    from collections import Counter
    for r in residues:
        r.atoms = [a for a in r.atoms if not _is_h(a)]
    # Crystal structures often lack the C-terminal OXT. Like Tinker, add it: in the
    # CA-C-O plane, 1.25 A from C, pointing away from both CA and O (~120 deg to each).
    for idx in cterm:
        r = residues[idx]
        CA, C, O = _get(r, "CA"), _get(r, "C"), _get(r, "O")
        if (r.resname, "OXT") in params_atoms and not _get(r, "OXT") and CA and C and O:
            d = _norm(tuple(a + b for a, b in zip(_norm(_sub(_xyz(C), _xyz(CA))),
                                                  _norm(_sub(_xyz(C), _xyz(O))))))
            p = tuple(c + 1.25 * x for c, x in zip(_xyz(C), d))
            r.atoms.append(dict(name="OXT", x=p[0], y=p[1], z=p[2], element="O"))
            sys.stderr.write("added missing OXT to C-terminus %s %s\n" % (r.resname, r.resseq))
    grid = _Grid(residues)
    built = Counter()
    grid12 = [30.0 * k for k in range(12)]

    def want(r, nm):
        return (r.resname, nm) in params_atoms

    def add(r, nm, pos):
        a = _new_h(nm, pos); r.atoms.append(a); grid.add(a, r); built[nm] += 1

    # pass 1: hydrogens with fixed positions (so rotors can see them)
    rotors = []
    for idx, r in enumerate(residues):
        g = lambda nm: _get(r, nm)
        N, CA, C = g("N"), g("CA"), g("C")
        b3 = _base3(r.resname)
        if idx not in nterm and want(r, "H") and N and CA:
            prev_c = _get(residues[idx - 1], "C") if idx > 0 else None
            if prev_c and _dist(prev_c, N) < 2.0:
                add(r, "H", _bisector_h(_xyz(N), _xyz(prev_c), _xyz(CA), _BOND_NH))
            elif C:
                u, v, w = _frame(_xyz(N), _xyz(CA), _xyz(C))
                add(r, "H", _place(_xyz(N), _BOND_NH, u, v, 119.0, w, 180.0))
        for hn, c, a1, a2 in (("HE2", "NE2", "CD2", "CE1"), ("HD1", "ND1", "CG", "CE1"),
                              ("HE1", "NE1", "CD1", "CE2"), ("HE", "NE", "CD", "CZ")):
            if want(r, hn) and g(c) and g(a1) and g(a2) and b3 in ("HIS", "TRP", "ARG"):
                add(r, hn, _bisector_h(_xyz(g(c)), _xyz(g(a1)), _xyz(g(a2)), _BOND_NH))
        # planar NH2 / NH: (H name, N, bonded C, reference atom, dihedral)
        for hn, n_, c_, ref, phi in (("HH11", "NH1", "CZ", "NE", 0.0), ("HH12", "NH1", "CZ", "NE", 180.0),
                                     ("HH21", "NH2", "CZ", "NE", 180.0), ("HH22", "NH2", "CZ", "NE", 0.0),
                                     ("HD21", "ND2", "CG", "OD1", 180.0), ("HD22", "ND2", "CG", "OD1", 0.0),
                                     ("HE21", "NE2", "CD", "OE1", 180.0), ("HE22", "NE2", "CD", "OE1", 0.0)):
            if want(r, hn) and g(n_) and g(c_) and g(ref) and b3 in ("ARG", "ASN", "GLN"):
                u, v, w = _frame(_xyz(g(n_)), _xyz(g(c_)), _xyz(g(ref)))
                add(r, hn, _place(_xyz(g(n_)), _BOND_NH, u, v, 120.0, w, phi))
        rotors.append((idx, r))

    syn_bias = lambda p0: (-0.3 if abs(((p0 + 180.0) % 360.0) - 180.0) < 1 else 0.0)
    # pass 2: rotatable hydrogens, chosen by hydrogen-bond score
    for idx, r in rotors:
        g = lambda nm: _get(r, nm)
        b3 = _base3(r.resname)
        # sp3 NH2/NH3: Tinker numbers H1 -> H2 -> H3 going -120 deg about the X-N bond
        # (checked on 1CEZ: with +120 every Lys HZ1/HZ2 pair came out swapped)
        if idx in nterm and g("N") and g("CA") and g("C"):
            hs = [h for h in ("HT1", "HT2", "HT3") if want(r, h)]
            if hs:
                sets = {1: [(0.0,)], 2: [(0.0, -120.0)], 3: [(0.0, -120.0, -240.0)]}[len(hs)]
                for a in _rotor(grid, r, g("N"), g("CA"), g("C"), hs, _BOND_NH, 109.5, grid12, sets):
                    built[a["name"]] += 1
        for hn, d_, b_, ref, bond, ang, phis, bias in (
                ("HG", "OG", "CB", "CA", _BOND_OH, 109.5, grid12, None),            # Ser
                ("HG1", "OG1", "CB", "CA", _BOND_OH, 109.5, grid12, None),          # Thr
                ("HG", "SG", "CB", "CA", _BOND_SH, 96.0, grid12, None),             # Cys
                ("HH", "OH", "CZ", "CE1", _BOND_OH, 109.5, [0.0, 180.0], None),     # Tyr
                ("HD", "OD2", "CG", "OD1", _BOND_OH, 109.5, [0.0, 180.0], syn_bias),  # Asp
                ("HE", "OE2", "CD", "OE1", _BOND_OH, 109.5, [0.0, 180.0], syn_bias)):  # Glu
            if want(r, hn) and not g(hn) and g(d_) and g(b_) and g(ref):
                for a in _rotor(grid, r, g(d_), g(b_), g(ref), [hn], bond, ang, phis, [(0.0,)], bias):
                    built[hn] += 1
        if b3 == "LYS" and g("NZ") and g("CE") and g("CD"):
            hs = [h for h in ("HZ1", "HZ2", "HZ3") if want(r, h)]
            if hs:
                sets = {1: [(0.0,)], 2: [(0.0, -120.0)], 3: [(0.0, -120.0, -240.0)]}[len(hs)]
                for a in _rotor(grid, r, g("NZ"), g("CE"), g("CD"), hs, _BOND_NH, 109.5, grid12, sets):
                    built[a["name"]] += 1
        if idx in cterm and want(r, "HXT") and g("OXT") and g("C") and g("O"):
            _rotor(grid, r, g("OXT"), g("C"), g("O"), ["HXT"], _BOND_OH, 109.5, [0.0, 180.0],
                   [(0.0,)], syn_bias)
            built["HXT"] += 1
        elif idx in cterm and want(r, "HXT"):
            sys.stderr.write("WARN: C-terminus %s %s has no OXT; cannot place HXT\n"
                             % (r.resname, r.resseq))

    for r in residues:                       # Tinker order: heavy atoms, then H in H_ORDER
        heavy = [a for a in r.atoms if not _is_h(a)]
        hyd = sorted((a for a in r.atoms if _is_h(a)),
                     key=lambda a: H_ORDER.index(a["name"]) if a["name"] in H_ORDER else 99)
        r.atoms = heavy + hyd
    sys.stderr.write("built %d hydrogens on the fixed heavy-atom frame\n" % sum(built.values()))
    return built


ALT_NAMES = [{"CD", "CD1"}]     # pkaS.dat lists both for Ile; either one satisfies


def check_completeness(residues, blocks):
    """Every residue should carry every atom of its pkaS.dat block, and (all sites in
    their neutral reference state) sum to zero charge. Report anything else.
    Returns the number of problem residues."""
    from collections import Counter
    missing_ct = Counter()
    bad_q = []
    for r in residues:
        blk = blocks.get(r.resname)
        if blk is None:
            missing_ct[(r.resname, "<no pkaS.dat block>")] += 1
            continue
        present = {a["name"] for a in r.atoms if a.get("serial") is not None}
        missing = set(blk) - present
        for g in ALT_NAMES:
            if g & present:
                missing -= g
        for m in missing:
            missing_ct[(r.resname, m)] += 1
        q = sum(blk[a] for a in present if a in blk)
        if missing or abs(q) > 0.005:
            bad_q.append((r.resname, r.resseq, q, sorted(missing)))
    if bad_q:
        sys.stderr.write("WARN: %d residue(s) incomplete or not neutral vs pkaS.dat.\n"
                         "      missing atoms: %s\n" % (len(bad_q), ", ".join(
                             "%s %s x%d" % (k[0], k[1], v) for k, v in missing_ct.most_common())))
        for rn, rs, q, m in bad_q[:10]:
            sys.stderr.write("      %s %s  charge %+.3f  missing %s\n" % (rn, rs, q, m))
        if len(bad_q) > 10:
            sys.stderr.write("      ... and %d more\n" % (len(bad_q) - 10))
    else:
        sys.stderr.write("check: all %d residues complete and neutral vs pkaS.dat\n"
                         % len(residues))
    return len(bad_q)


def emit(residues, params_names, params_atoms, out_pdb, out_sites, his_tautomer="E",
         blocks=None, build_h=False, renumber=False, out_map=None, relax=None):
    disulf = find_disulfides(residues)
    n = len(residues)
    nterm, cterm = find_termini(residues)
    # PDB2PQR emits reference-state names (ASH/GLH/LYN/HIE/CYX); map back to the
    # base residue so variant naming and site classification work, and so the final
    # pkaSH.pdb uses pkaS.dat's vocabulary (ASP/GLU/LYS/HISB/CSS).
    REF_TO_BASE = {"ASH": "ASP", "GLH": "GLU", "LYN": "LYS",
                   "HIE": "HIS", "HID": "HIS", "HIP": "HIS", "CYX": "CYS"}
    disulf_ids = set()
    for r in residues:
        if r.resname.upper() == "CYX":
            disulf_ids.add(id(r))
        r.resname = REF_TO_BASE.get(r.resname.upper(), r.resname.upper())
    # original labels for the .map (resname, chain, PDB residue number). makeinput wrote
    # His under its tautomer name (HIE), and MakeTable copies that into the .pka/.mom
    # labels (e.g. HIE790A), so do the same.
    his_map = "HIE" if his_tautomer == "E" else "HID"
    orig = [(his_map if r.resname == "HIS" else r.resname, r.chain,
             str(r.resseq).strip() + (r.icode or "")) for r in residues]

    # assign pkaS variant residue names (ILEN, ALAC, HISB, CSS, ...)
    for idx, r in enumerate(residues):
        base = r.resname.upper()
        is_ss = id(r) in disulf_ids
        vname = variant_name(base, idx in nterm, idx in cterm, his_tautomer, is_ss)
        if vname not in params_names:
            alt = variant_name(base, False, False, his_tautomer, is_ss)
            if alt in params_names:
                vname = alt
        r.resname = vname

    if build_h:
        # Tinker way: heavy atoms untouched, all pkaS.dat hydrogens built on that frame
        build_all_hydrogens(residues, nterm, cterm, params_atoms)
        if relax:
            # Tinker's minimize + dynamics + avgstruc on the hydrogens (OpenMM, OPLS-UA)
            import hrelax_openmm
            hrelax_openmm.relax_hydrogens(residues, relax["prm"], nterm, cterm,
                                          seed=relax["seed"], platform=relax.get("platform"),
                                          threads=relax.get("threads"))
    else:
        # PDB2PQR path: translate its proton names, build what it did not provide
        fix_hydrogens(residues, nterm, cterm, params_atoms)

    # Assign serials in memory over the UNITED-ATOM-filtered atom list, and record
    # each atom's serial. Membership test uses the (resname, atom) set from pkaS.dat.
    serial = 0
    for r in residues:
        for a in r.atoms:
            if (r.resname, a["name"]) in params_atoms:
                serial += 1
                a["serial"] = serial
            else:
                a["serial"] = None      # dropped from the UA set

    if renumber:
        # makeinput/Tinker renumbered residues 1..N in pkaSH.pdb and sitesinpr.pdb;
        # the .map carries the original PDB numbers for MakeTable's labels
        for i, r in enumerate(residues):
            r.resseq = str(i + 1)
    if out_map:
        with open(out_map, "w") as fh:
            for i, (rn, ch, rs) in enumerate(orig):
                # UHBD/makeinput layout, verified with the real MakeTable:  "ILE  A       6       1"
                fh.write("%-3s  %1s%8s%8s\n" % (rn[:3], (ch or "A")[:1], rs,
                                                 str(i + 1) if renumber else rs))
        sys.stderr.write("wrote %s (%s)\n" % (out_map, "original number -> 1..N index"
                                              if renumber else "identity numbering"))

    _write_pdb_serialized(residues, out_pdb)

    # emit sites directly from the in-memory (already-serialized) atoms
    with open(out_sites, "w") as fh:
        fh.write("HEADER\n")
        for idx, r in enumerate(residues):
            base3 = r.resname.upper().rstrip("NC")[:3]
            # Disulfide-bonded Cys (CSS) have no SH proton and are not titrated,
            # as in the original makeinput/Tinker route; only free Cys (CYS) are sites.
            disulfide = base3 in ("CSS", "CYX")
            if idx in nterm:
                _emit_site_mem(fh, r, NTERM_ATOM[0])
            if base3 in SITE_ATOM and not disulfide:
                _emit_site_mem(fh, r, SITE_ATOM[base3][0])
            if idx in cterm:
                _emit_site_mem(fh, r, CTERM_ATOM[0])
        fh.write("END\n")

    return check_completeness(residues, blocks) if blocks is not None else 0


def _write_pdb_serialized(residues, path):
    """Write only atoms assigned a serial (the united-atom set), in UHBD's PDB
    layout: 4-char residue name in cols 18-21 and NO chain column (matches the
    original Tinker pkaSH.pdb and our sitesinpr.pdb)."""
    with open(path, "w") as fh:
        fh.write("HEADER\nCOMPND\nSOURCE\n")
        for r in residues:
            rn = r.resname[:4].ljust(4)
            for a in r.atoms:
                if a.get("serial") is None:
                    continue
                # Tinker's xyzpdb writes Lys HZ1/HZ2 starting in column 13 (all other
                # names follow the usual column-14 rule); copied so files line up.
                nm = a["name"].ljust(4) if a["name"] in ("HZ1", "HZ2", "HZ3") \
                    else _atname(a["name"])
                fh.write("ATOM  %5d %-4s %-4s%5s    %8.3f%8.3f%8.3f\n" % (
                    a["serial"], nm, rn,
                    str(r.resseq).rjust(4), a["x"], a["y"], a["z"]))
        fh.write("END\n")                       # Tinker's pkaSH.pdb has no TER line


def _emit_site_mem(fh, r, atomname):
    for a in r.atoms:
        if a["name"] == atomname and a.get("serial") is not None:
            fh.write("ATOM  %5d %-4s %-4s%5s    %8.3f%8.3f%8.3f\n" % (
                a["serial"], atomname.ljust(4), r.resname[:4],
                str(r.resseq).rjust(4), a["x"], a["y"], a["z"]))
            return
    sys.stderr.write("WARN: site atom %s missing in %s %s\n"
                     % (atomname, r.resname, r.resseq))


def read_pdb_serials(path):
    """Return dict[(chain,resseq,atomname)] = (serial, x, y, z, resname)."""
    out = {}
    with open(path) as fh:
        for line in fh:
            if not line.startswith("ATOM"):
                continue
            serial = int(line[6:11]); name = line[12:16].strip()
            resname = line[17:21].strip(); chain = line[21:22].strip()
            resseq = line[22:26].strip()
            x = float(line[30:38]); y = float(line[38:46]); z = float(line[46:54])
            out[(chain, str(resseq), name)] = (serial, x, y, z, resname)
    return out


def _emit_site(fh, written, r, atomname):
    key = (r.chain or "", str(r.resseq).strip(), atomname)
    if key not in written:
        sys.stderr.write("WARN: site atom %s missing in %s %s\n"
                         % (atomname, r.resname, r.resseq))
        return
    serial, x, y, z, resname = written[key]
    fh.write("ATOM  %5d %-4s %-4s%5s    %8.3f%8.3f%8.3f\n" %
             (serial, atomname.ljust(4), resname[:4], str(r.resseq).rjust(4), x, y, z))


def _generate_userff(params_path, out_dat, out_names):
    """Write a PDB2PQR user forcefield (.DAT + .names) from pkaS.dat, adding the
    neutral-state residue aliases PDB2PQR uses (ASH/GLH/LYN/HIE/CYX) so its output
    residue names resolve to pkaS.dat's charge/radius blocks."""
    rows = []
    with open(params_path) as fh:
        for line in fh:
            t = line.split()
            if len(t) < 6 or t[0].upper() in ("MINE", "RESI"):
                continue
            try:
                chrg = float(t[2]); radi = float(t[5])
            except ValueError:
                continue
            rows.append((t[0], t[1], chrg, radi))

    # index pkaS blocks by residue name
    by_res = {}
    for resn, atom, c, r in rows:
        by_res.setdefault(resn, []).append((atom, c, r))

    # alias: PDB2PQR name -> pkaS.dat source block (neutral reference states)
    ALIAS = {"ASH": "ASP", "GLH": "GLU", "LYN": "LYS",
             "HIE": "HISB", "HID": "HISA", "CYX": "CSS"}

    with open(out_dat, "w") as fh:
        fh.write("# pkaS user forcefield (CHARMM19 united-atom, neutral reference)\n")
        # original blocks
        for resn, atom, c, r in rows:
            fh.write("%s\t%s\t%.3f\t%.4f\t%s\n" % (resn, atom, c, r, atom))
        # aliased neutral-state blocks (same params, PDB2PQR residue names)
        for pqr_name, src in ALIAS.items():
            for atom, c, r in by_res.get(src, []):
                fh.write("%s\t%s\t%.3f\t%.4f\t%s\n" % (pqr_name, atom, c, r, atom))

    # minimal, well-formed names file. Map PDB2PQR canonical atom names to the
    # names used as keys in pkaS.DAT. Global remaps apply to all residues; the
    # per-residue block fixes the acid carboxyl proton (PDB2PQR: HD2/HE2 -> pkaS HD/HE).
    # NOTE: these remaps only affect PDB2PQR's parameter LOOKUP; the PQR it writes
    # keeps PDB2PQR's own atom names (e.g. ASH HD2). Names are translated to pkaS.dat
    # afterwards in fix_hydrogens(). (HG1 is NOT remapped: pkaS.dat names Thr's
    # hydroxyl proton HG1, so remapping it to HG broke the Thr lookup.)
    GLOBAL = [("HN", "H")]
    PER_RESIDUE = {
        "ASH": [("HD2", "HD")],   # Asp carboxyl proton
        "GLH": [("HE2", "HE")],   # Glu carboxyl proton
        # add more here as warnings reveal them (e.g. Lys HZ names, termini)
    }
    with open(out_names, "w") as fh:
        fh.write("<?xml version='1.0'?>\n<ffnames>\n")
        # global (wildcard residue)
        fh.write("    <residue>\n        <name>.*</name>\n")
        for canon, pk in GLOBAL:
            fh.write("        <atom>\n            <name>%s</name>\n"
                     "            <useatomname>%s</useatomname>\n        </atom>\n"
                     % (canon, pk))
        fh.write("    </residue>\n")
        # per-residue
        for resn, maps in PER_RESIDUE.items():
            fh.write("    <residue>\n        <name>%s</name>\n" % resn)
            for canon, pk in maps:
                fh.write("        <atom>\n            <name>%s</name>\n"
                         "            <useatomname>%s</useatomname>\n        </atom>\n"
                         % (canon, pk))
            fh.write("    </residue>\n")
        fh.write("</ffnames>\n")
    sys.stderr.write("generated user forcefield: %s (+ ASH/GLH/LYN/HIE/CYX aliases), %s\n"
                     % (out_dat, out_names))


def main():
    ap = argparse.ArgumentParser(description="Open prep: raw PDB -> pkaSH.pdb + sitesinpr.pdb")
    ap.add_argument("--pdb", required=True, help="raw input PDB")
    ap.add_argument("--params", required=True, help="pkaS.dat (variant-name vocabulary)")
    ap.add_argument("--out-pdb", default="pkaSH.pdb")
    ap.add_argument("--out-sites", default="sitesinpr.pdb")
    ap.add_argument("--ph", type=float, default=7.0)
    ap.add_argument("--his", choices=["E", "D"], default="E",
                    help="HIS tautomer (default E = HISE, matches .key HISD-LIST NO)")
    ap.add_argument("--workdir", default="prep_work")
    ap.add_argument("--userff", default=None,
                    help="PDB2PQR user forcefield .DAT (default: auto-generate from --params)")
    ap.add_argument("--usernames", default=None,
                    help="PDB2PQR user names .names (default: auto-generate from --params)")
    ap.add_argument("--skip-pdb2pqr", action="store_true",
                    help="input is already protonated; skip PDB2PQR")
    ap.add_argument("--hydrogens", choices=["build", "pdb2pqr"], default="build",
                    help="build (default): like Tinker -- heavy atoms kept EXACTLY as in the "
                         "input, pkaS.dat hydrogens built on that fixed frame, no PDB2PQR. "
                         "pdb2pqr: old path; PDB2PQR places H but also flips Asn/Gln/His, "
                         "swaps carboxyl O and debumps side chains (heavy atoms move).")
    ap.add_argument("--relax-h", action="store_true",
                    help="after building hydrogens, repeat Tinker's hbuild relaxation with "
                         "OpenMM: minimize (0.25 kcal/mol/A) + 800 x 1 fs dynamics at 293 K + "
                         "average of 16 frames, hydrogens only, OPLS-UA from --prm. "
                         "Needs OpenMM (conda install -c conda-forge openmm).")
    ap.add_argument("--prm", default="oplsua_UHBD.prm",
                    help="Tinker OPLS-UA parameter file for --relax-h (default oplsua_UHBD.prm)")
    ap.add_argument("--seed", type=int, default=20261130,
                    help="random seed for the --relax-h dynamics (fixed => reproducible)")
    ap.add_argument("--platform", default=None,
                    help="OpenMM platform for --relax-h (CPU, CUDA, OpenCL; default: fastest)")
    ap.add_argument("--threads", type=int, default=1,
                    help="CPU threads for --relax-h (default 1). One thread gives identical "
                         "output on every rerun (~100 s for 1CEZ); more threads are faster "
                         "(8 threads ~20 s) but not bit-for-bit reproducible. 0 = OpenMM's "
                         "default platform and thread count.")
    ap.add_argument("--keep-numbering", action="store_true",
                    help="keep the input PDB residue numbers in pkaSH.pdb/sitesinpr.pdb "
                         "(default: renumber 1..N like makeinput/Tinker)")
    ap.add_argument("--out-map", default=None,
                    help="residue map for MakeTable (default: <input pdb name>.map, "
                         "e.g. 1cez.map)")
    ap.add_argument("--from-pqr", default=None,
                    help="reuse an existing PDB2PQR output (e.g. prep_work/protonated.pqr) "
                         "instead of running PDB2PQR again")
    ap.add_argument("--strict", action="store_true",
                    help="exit with status 2 if any residue is incomplete or not neutral "
                         "relative to pkaS.dat")
    args = ap.parse_args()

    os.makedirs(args.workdir, exist_ok=True)
    params_names = parse_params_resnames(args.params)
    params_atoms = parse_params_atomset(args.params)
    blocks = parse_params_charges(args.params)

    # [0] strip terminal HIS
    residues = read_pdb_residues(args.pdb)
    residues, removed = strip_terminal_his(residues)
    for where, rn, rs in removed:
        sys.stderr.write("stripped terminal HIS: %s %s %s\n" % (where, rn, rs))

    # [0b] force neutral reference states (ASH/GLH/LYN/HIE) + disulfide CYX so
    # PDB2PQR keeps them fixed and its integer-charge check passes
    residues, renamed = force_reference_states(residues, his_tautomer=args.his)
    sys.stderr.write("forced reference states on %d residues "
                     "(Asp->ASH, Glu->GLH, Lys->LYN, His->HIE, SS-Cys->CYX)\n"
                     % len(renamed))
    stripped_pdb = os.path.join(args.workdir, "stripped.pdb")
    write_pdb(residues, stripped_pdb)

    # [1] protonate
    build_h = args.hydrogens == "build" and not args.from_pqr
    if build_h:
        prot_res = residues                     # heavy atoms exactly as read; H rebuilt in emit
    elif args.skip_pdb2pqr:
        protonated = stripped_pdb
        prot_res = read_pdb_residues(protonated)
    elif args.from_pqr:
        prot_res = read_pdb_residues(args.from_pqr)
    else:
        # auto-generate the pkaS user forcefield if not provided
        userff = args.userff or os.path.join(args.workdir, "pkaS.DAT")
        usernames = args.usernames or os.path.join(args.workdir, "pkaS.names")
        if not args.userff or not args.usernames:
            _generate_userff(args.params, userff, usernames)
        pqr = os.path.join(args.workdir, "protonated.pqr")
        run_pdb2pqr(stripped_pdb, pqr, userff, usernames, neutral_termini=True)
        prot_res = read_pdb_residues(pqr)      # PQR is PDB-like in columns 1..54

    # [1b] PDB2PQR silently drops terminal residues it can't cap (observed on
    # chains starting mid-numbering with a bare terminus). Restore any leading/
    # trailing residues from the pre-PDB2PQR structure so the terminus is correct.
    # `residues` here is the pre-PDB2PQR list (reference-state names, no added H).
    if not build_h and not args.skip_pdb2pqr:
        prot_res = _restore_dropped_termini(residues, prot_res)

    # [2] translate + emit (+ hydrogens, renumbering, map, pkaS.dat completeness check)
    out_map = args.out_map or os.path.splitext(os.path.basename(args.pdb))[0] + ".map"
    nbad = emit(prot_res, params_names, params_atoms, args.out_pdb, args.out_sites,
                his_tautomer=args.his, blocks=blocks, build_h=build_h,
                renumber=not args.keep_numbering, out_map=out_map,
                relax=(dict(prm=args.prm, seed=args.seed, platform=args.platform,
                            threads=args.threads or None) if args.relax_h else None))
    sys.stderr.write("wrote %s and %s (%d residues)\n"
                     % (args.out_pdb, args.out_sites, len(prot_res)))
    if nbad and args.strict:
        sys.exit(2)


def _res_key(r):
    return (r.chain or "", str(r.resseq).strip())


def _restore_dropped_termini(pre_res, prot_res):
    """If PDB2PQR dropped leading/trailing residues, splice them back from the
    pre-PDB2PQR structure (pre_res). Matches by (chain, resseq). Only restores at
    the ENDS, since interior drops would indicate a different problem worth surfacing.
    The restored terminal residue keeps its heavy atoms (from pre_res); its missing
    hydrogens (HT1/HT2, HXT, amide H) are then built by fix_hydrogens() in emit()."""
    if not prot_res or not pre_res:
        return prot_res
    pre_keys = [_res_key(r) for r in pre_res]
    prot_keys = [_res_key(r) for r in prot_res]

    # restore leading residues present in pre_res but missing before the first
    # surviving protonated residue
    first_prot = prot_keys[0]
    if first_prot in pre_keys:
        i = pre_keys.index(first_prot)
        lead = pre_res[:i]
        if lead:
            sys.stderr.write("restored %d dropped N-terminal residue(s): %s\n"
                             % (len(lead), ", ".join("%s%s" % (r.resname, r.resseq) for r in lead)))
            prot_res = lead + prot_res

    # restore trailing residues after the last surviving protonated residue
    last_prot = prot_keys[-1]
    if last_prot in pre_keys:
        j = pre_keys.index(last_prot)
        tail = pre_res[j + 1:]
        if tail:
            sys.stderr.write("restored %d dropped C-terminal residue(s): %s\n"
                             % (len(tail), ", ".join("%s%s" % (r.resname, r.resseq) for r in tail)))
            prot_res = prot_res + tail
    return prot_res


if __name__ == "__main__":
    main()
