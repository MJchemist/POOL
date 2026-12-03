#!/usr/bin/env python3
# Author: Masoud Keramati
# Ondrechen Research Group, Northeastern University
# License: MIT
"""
hrelax_openmm.py -- Tinker's hydrogen relaxation for THEMATICS, done with OpenMM.

Reproduces the hydrogen-only part of <PDBID>.hbuild.csh:

    setactive  <id>                 only hydrogens may move
    minimize   <id> 0.25            minimize to RMS gradient 0.25 kcal/mol/A
    dynamic    <id> 800 1.0 0.05 293   800 x 1 fs at 293 K, frame every 0.05 ps
    avgstruc   <id> 1 16            average the 16 frames
    xyzpdb     <id>                 -> pkaSH.pdb

using the SAME force field Tinker read: the OPLS-UA parameter file oplsua_UHBD.prm
(including the lab's custom neutral COOH / neutral NH2 / terminal COOH biotypes).
Heavy atoms are given zero mass, so OpenMM never moves them (exactly like setactive).

Force-field details taken from the .prm header and Tinker's conventions:
  * Lennard-Jones, sigma given directly (RADIUSTYPE SIGMA, RADIUSSIZE DIAMETER),
    geometric combining rule for sigma AND epsilon (so LJ is a CustomNonbondedForce;
    OpenMM's NonbondedForce would use Lorentz-Berthelot).
  * 1-2 and 1-3 pairs excluded; 1-4 pairs scaled by 1/8 (vdW) and 1/2 (charge).
  * dielectric 1, no cutoff (the .key file set none).
  * Tinker bond/angle energies are k*dx^2 (no 1/2), torsions V*(1+cos(n*phi-delta)).
  * Charges are the .prm OPLS-UA charges (what Tinker used), NOT pkaS.dat's.
Differences from Tinker that cannot be removed:
  * dynamics is stochastic; Tinker's own reruns differ too. A fixed seed makes this
    script reproducible run to run.
  * Langevin thermostat (1/ps) instead of Tinker's dynamic thermostat.
  * the custom `UHBD ON` keyword of the lab's Tinker build is not reproduced.

Requires OpenMM:  conda install -c conda-forge openmm
"""

import math
import re
import sys
from collections import defaultdict

KCAL = 4.184          # kcal -> kJ
ANG = 0.1             # Angstrom -> nm

# pkaS.dat residue name -> Tinker biotype residue description
RES_DESC = {
    "GLY": "Glycine", "ALA": "Alanine", "VAL": "Valine", "LEU": "Leucine",
    "ILE": "Isoleucine", "SER": "Serine", "THR": "Threonine", "CYS": "Cysteine (-SH)",
    "CSS": "Cystine (-SS-)", "PRO": "Proline", "PHE": "Phenylalanine",
    "TYR": "Tyrosine", "TRP": "Tryptophan", "HISB": "Histidine (HE)",
    "HISA": "Histidine (HD)", "ASP": "Aspartic Acid", "ASN": "Asparagine",
    "GLU": "Glutamic Acid", "GLN": "Glutamine", "MET": "Methionine",
    "LYS": "Lysine", "ARG": "Arginine",
}
# terminal biotype descriptions use the 3-letter code (HIS (HE), CYS (-SH), ...)
TERM_CODE = {"HISB": "HIS (HE)", "HISA": "HIS (HD)", "CYS": "CYS (-SH)", "CSS": "CYS (-SS)"}
# the lab's custom neutral-state biotypes (# Biotypes for UHBD in oplsua_UHBD.prm)
NEUTRAL = {
    ("ASP", "CG"): 649, ("ASP", "OD1"): 650, ("ASP", "OD2"): 651, ("ASP", "HD"): 652,
    ("GLU", "CD"): 653, ("GLU", "OE1"): 654, ("GLU", "OE2"): 655, ("GLU", "HE"): 656,
    ("LYS", "NZ"): 657, ("LYS", "HZ"): 658,
}
CTERM_NEUTRAL = {"C": 659, "O": 660, "OXT": 661, "HXT": 662}


# ----------------------------------------------------------------------------
# Tinker .prm reader
# ----------------------------------------------------------------------------
class TinkerPrm:
    def __init__(self, path):
        self.header = {}
        self.atom_class = {}          # type -> class (OPLS-UA: class == type)
        self.atom_mass = {}
        self.vdw, self.charge = {}, {}
        self.bond, self.angle = {}, {}
        self.torsion = {}
        self.imptors = []
        self.biotype = {}             # (atom name, description) -> type
        self.by_number = {}           # biotype number -> type
        for line in open(path):
            s = line.split("#")[0] if not line.lstrip().startswith("biotype") else line
            t = s.split()
            if not t:
                continue
            key = t[0].lower()
            try:
                if key in ("vdwtype", "radiusrule", "radiustype", "radiussize",
                           "epsilonrule", "vdw-14-scale", "chg-14-scale", "dielectric"):
                    self.header[key] = t[1]
                elif key == "atom":
                    # atom <type> <symbol> "<description>" <atomic number> <mass> <valence>
                    ty = int(t[1])
                    q = re.findall(r'"[^"]*"\s+(\d+)\s+([\d.]+)', line)
                    self.atom_class[ty] = ty          # OPLS-UA: no separate class column
                    self.atom_mass[ty] = float(q[0][1]) if q else 12.0
                elif key == "vdw":
                    self.vdw[int(t[1])] = (float(t[2]), float(t[3]))
                elif key == "charge":
                    self.charge[int(t[1])] = float(t[2])
                elif key == "bond":
                    a, b = int(t[1]), int(t[2])
                    self.bond[tuple(sorted((a, b)))] = (float(t[3]), float(t[4]))
                elif key == "angle":
                    a, b, c = int(t[1]), int(t[2]), int(t[3])
                    self.angle[(a, b, c)] = self.angle[(c, b, a)] = (float(t[4]), float(t[5]))
                elif key == "torsion":
                    k = tuple(int(x) for x in t[1:5])
                    terms = [(float(t[i]), float(t[i + 1]), int(t[i + 2]))
                             for i in range(5, len(t) - 2, 3)]
                    self.torsion[k] = self.torsion[k[::-1]] = terms
                elif key == "imptors":
                    k = tuple(int(x) for x in t[1:5])
                    terms = [(float(t[i]), float(t[i + 1]), int(t[i + 2]))
                             for i in range(5, len(t) - 2, 3)]
                    self.imptors.append((k, terms))
                elif key == "biotype":
                    # biotype <number> <atom name> "<residue description>" <atom type>
                    m = re.match(r'\s*biotype\s+(\d+)\s+(\S+)\s+"([^"]*)"\s+(\d+)', line)
                    if m:
                        self.biotype.setdefault((m.group(2), m.group(3)), int(m.group(4)))
                        self.by_number[int(m.group(1))] = int(m.group(4))
            except (ValueError, IndexError):
                pass
        self.vdw14 = 1.0 / float(self.header.get("vdw-14-scale", 1.0))
        self.chg14 = 1.0 / float(self.header.get("chg-14-scale", 1.0))
        if self.header.get("radiustype", "SIGMA").upper() != "SIGMA" or \
                self.header.get("radiusrule", "GEOMETRIC").upper() != "GEOMETRIC":
            raise ValueError("only RADIUSTYPE SIGMA + RADIUSRULE GEOMETRIC are implemented")


# ----------------------------------------------------------------------------
# atom typing (what Tinker's pdbxyz did via the biotype table)
# ----------------------------------------------------------------------------
def _candidates(name):
    """Exact name, then trailing digits stripped one at a time (HD21->HD2->HD)."""
    out = [name]
    n = name
    while n and n[-1].isdigit():
        n = n[:-1]
        out.append(n)
    return out


def add_tinker_only_hydrogens(residues, nterm):
    """Tinker simulated hydrogens that pkaS.dat (and so pkaSH.pdb) does not keep:
    aromatic ring H (this .prm has explicit aromatic C-H, type 75), the 4th Arg HH22
    and the 3rd N-terminal HT3. For 1CEZ these are exactly the 462 atoms between
    Tinker's 8933 ("SETACTIVE> There are 8933 atoms") and pkaSH.pdb's 8471.
    fixpkasdosbs removed them after Tinker; remove_tinker_only_hydrogens() does too."""
    from prep_thematics import _get, _xyz, _bisector_h, _frame, _place, _new_h
    RING = {   # H name: (ring atom, its two ring neighbours)
        "PHE": [("HD1", "CD1", "CG", "CE1"), ("HD2", "CD2", "CG", "CE2"),
                ("HE1", "CE1", "CD1", "CZ"), ("HE2", "CE2", "CD2", "CZ"), ("HZ", "CZ", "CE1", "CE2")],
        "TYR": [("HD1", "CD1", "CG", "CE1"), ("HD2", "CD2", "CG", "CE2"),
                ("HE1", "CE1", "CD1", "CZ"), ("HE2", "CE2", "CD2", "CZ")],
        "TRP": [("HD1", "CD1", "CG", "NE1"), ("HE3", "CE3", "CD2", "CZ3"), ("HZ2", "CZ2", "CE2", "CH2"),
                ("HZ3", "CZ3", "CE3", "CH2"), ("HH2", "CH2", "CZ2", "CZ3")],
        "HISB": [("HD2", "CD2", "CG", "NE2"), ("HE1", "CE1", "ND1", "NE2")],
        "HISA": [("HD2", "CD2", "CG", "NE2"), ("HE1", "CE1", "ND1", "NE2")],
    }
    added = []
    for idx, r in enumerate(residues):
        base = r.resname[:-1] if len(r.resname) == 4 and r.resname[-1] in "NC" and \
            r.resname not in ("HISB", "HISA") else r.resname
        g = lambda nm: _get(r, nm)
        for hn, c, a1, a2 in RING.get(base, ()):
            if g(c) and g(a1) and g(a2) and not g(hn):
                h = _new_h(hn, _bisector_h(_xyz(g(c)), _xyz(g(a1)), _xyz(g(a2)), 1.08))
                h["tinker_only"] = True; r.atoms.append(h); added.append(h)
        if base == "ARG" and g("NH2") and g("CZ") and g("NE") and not g("HH22"):
            u, v, w = _frame(_xyz(g("NH2")), _xyz(g("CZ")), _xyz(g("NE")))
            h = _new_h("HH22", _place(_xyz(g("NH2")), 1.01, u, v, 120.0, w, 0.0))
            h["tinker_only"] = True; r.atoms.append(h); added.append(h)
        if idx in nterm and g("N") and g("CA") and g("C") and g("HT1") and g("HT2") and not g("HT3"):
            # the free tetrahedral position: opposite the sum of the three existing bonds
            n_ = _xyz(g("N"))
            s = [sum(_xyz(g(x))[k] - n_[k] for x in ("CA", "HT1", "HT2")) for k in range(3)]
            l = sum(c * c for c in s) ** 0.5
            h = _new_h("HT3", tuple(n_[k] - 1.01 * s[k] / l for k in range(3)))
            h["tinker_only"] = True; r.atoms.append(h); added.append(h)
    return added


def remove_tinker_only_hydrogens(residues):
    for r in residues:
        r.atoms = [a for a in r.atoms if not a.get("tinker_only")]


def assign_types(residues, prm, nterm, cterm):
    """Return (typed, untyped_heavy): typed = list of (residue index, atom, tinker type).
    Raises if a hydrogen cannot be typed; untyped heavy atoms are reported."""
    typed, missing, untyped_heavy = [], [], []
    for idx, r in enumerate(residues):
        rn = r.resname
        base = rn[:-1] if len(rn) == 4 and rn[-1] in "NC" and rn not in ("HISB", "HISA") else rn
        desc = RES_DESC.get(base)
        code = TERM_CODE.get(base, base)
        for a in r.atoms:
            nm = a["name"]
            ty = None
            # neutral-state biotypes first (lab's custom section)
            for c in _candidates(nm):
                if (base, c) in NEUTRAL:
                    ty = prm.by_number[NEUTRAL[(base, c)]]
                    break
            if ty is None and idx in cterm and nm in CTERM_NEUTRAL:
                ty = prm.by_number[CTERM_NEUTRAL[nm]]
            bb = "HN" if nm in ("H", "HT1", "HT2", "HT3") else nm
            if ty is None and idx in nterm and bb in ("N", "CA", "C", "HN", "O", "HA", "CD"):
                ty = prm.biotype.get((bb, "N-Terminal " + code))
            if ty is None and idx in cterm and bb in ("N", "CA", "HN"):
                ty = prm.biotype.get((bb, "C-Terminal " + code))
            if ty is None and desc:
                for c in _candidates(bb):
                    ty = prm.biotype.get((c, desc))
                    if ty is not None:
                        break
            if ty is None:
                (missing if nm[0] == "H" else untyped_heavy).append("%s %s %s" % (rn, r.resseq, nm))
            else:
                typed.append((idx, a, ty))
    if missing:
        raise ValueError("no OPLS-UA biotype for %d hydrogen(s), e.g. %s"
                         % (len(missing), ", ".join(missing[:8])))
    return typed, untyped_heavy


def connectivity(typed):
    """Bonds from distances (heavy-heavy < 1.9 A, S-S/C-S < 2.2 A, X-H < 1.3 A)."""
    xyz = [(a["x"], a["y"], a["z"]) for _, a, _ in typed]
    is_h = [a["name"][0] == "H" for _, a, _ in typed]
    is_s = [a["name"][0] == "S" for _, a, _ in typed]
    cell = defaultdict(list)
    for i, p in enumerate(xyz):
        cell[tuple(int(c // 2.5) for c in p)].append(i)
    bonds = []
    for i, p in enumerate(xyz):
        kx, ky, kz = (int(c // 2.5) for c in p)
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    for j in cell.get((kx + dx, ky + dy, kz + dz), ()):
                        if j <= i or (is_h[i] and is_h[j]):
                            continue
                        d = math.dist(p, xyz[j])
                        if is_h[i] or is_h[j]:
                            lim = 1.45 if (is_s[i] or is_s[j]) else 1.3     # S-H is 1.33 A
                        else:
                            lim = 2.2 if (is_s[i] or is_s[j]) else 1.9
                        if d < lim:
                            bonds.append((i, j))
    return bonds


# ----------------------------------------------------------------------------
# OpenMM system and the Tinker protocol
# ----------------------------------------------------------------------------
def relax_hydrogens(residues, prm_path, nterm, cterm, seed=20261130, steps=800,
                    dt_fs=1.0, temp=293.0, frame_every=50, minimize_tol=0.25,
                    platform=None, threads=None, log=sys.stderr):
    """threads: CPU-platform thread count. Multithreaded force sums are not bitwise
    reproducible (summation order varies), so the same seed can give slightly
    different hydrogens; threads=1 makes reruns identical."""
    try:
        import openmm as mm
        from openmm import unit as u
    except ImportError:
        sys.exit("ERROR: --relax-h needs OpenMM (conda install -c conda-forge openmm)")

    prm = TinkerPrm(prm_path)
    extra = add_tinker_only_hydrogens(residues, nterm)
    typed, untyped = assign_types(residues, prm, nterm, cterm)
    if untyped:
        log.write("hrelax: WARN %d heavy atom(s) have no OPLS-UA type and are left out of "
                  "the relaxation, e.g. %s\n" % (len(untyped), ", ".join(untyped[:5])))
    n = len(typed)
    types = [t for _, _, t in typed]
    mobile = [a["name"][0] == "H" for _, a, _ in typed]
    bonds = connectivity(typed)
    nbr = defaultdict(set)
    for i, j in bonds:
        nbr[i].add(j); nbr[j].add(i)

    sysm = mm.System()
    for i in range(n):
        sysm.addParticle(prm.atom_mass[types[i]] if mobile[i] else 0.0)   # 0 = fixed

    # ---- bonded terms that involve at least one hydrogen (others are constant) ----
    hb = mm.HarmonicBondForce()
    miss = defaultdict(int)
    for i, j in bonds:
        if not (mobile[i] or mobile[j]):
            continue
        p = prm.bond.get(tuple(sorted((types[i], types[j]))))
        if p is None:
            miss["bond %d-%d" % tuple(sorted((types[i], types[j])))] += 1; continue
        hb.addBond(i, j, p[1] * ANG, 2.0 * p[0] * KCAL / ANG ** 2)
    ha = mm.HarmonicAngleForce()
    angles = []
    for b in range(n):
        nb = sorted(nbr[b])
        for x in range(len(nb)):
            for y in range(x + 1, len(nb)):
                a, c = nb[x], nb[y]
                angles.append((a, b, c))
                if not (mobile[a] or mobile[b] or mobile[c]):
                    continue
                p = prm.angle.get((types[a], types[b], types[c]))
                if p is None:
                    miss["angle %d-%d-%d" % (types[a], types[b], types[c])] += 1; continue
                ha.addAngle(a, b, c, math.radians(p[1]), 2.0 * p[0] * KCAL)
    pt = mm.PeriodicTorsionForce()
    pairs14 = set()
    for b, c in bonds:
        for a in nbr[b] - {c}:
            for d in nbr[c] - {b, a}:
                pairs14.add(tuple(sorted((a, d))))
                if not (mobile[a] or mobile[b] or mobile[c] or mobile[d]):
                    continue
                terms = prm.torsion.get((types[a], types[b], types[c], types[d]))
                if terms is None:
                    miss["torsion %d-%d-%d-%d" % (types[a], types[b], types[c], types[d])] += 1
                    continue
                for V, phase, per in terms:
                    pt.addTorsion(a, b, c, d, per, math.radians(phase), V * KCAL)
    # improper torsions (Tinker IMPTORS: third atom is the trivalent centre)
    for c in range(n):
        nb = sorted(nbr[c])
        if len(nb) != 3:
            continue
        atoms = [c] + nb
        if not any(mobile[x] for x in atoms):
            continue
        import itertools
        for (t1, t2, t3, t4), terms in prm.imptors:
            if t3 != types[c]:
                continue
            for a, b, d in itertools.permutations(nb):
                if (types[a], types[b], types[d]) == (t1, t2, t4):
                    for V, phase, per in terms:
                        pt.addTorsion(a, b, c, d, per, math.radians(phase), V * KCAL)
                    break
            else:
                continue
            break
    sysm.addForce(hb); sysm.addForce(ha); sysm.addForce(pt)

    # ---- nonbonded: Coulomb in NonbondedForce, geometric-rule LJ in a custom force ----
    nb = mm.NonbondedForce()
    nb.setNonbondedMethod(mm.NonbondedForce.NoCutoff)
    lj = mm.CustomNonbondedForce("4*eps*((sig/r)^12-(sig/r)^6); sig=sqrt(sig1*sig2); eps=sqrt(eps1*eps2)")
    lj.addPerParticleParameter("sig"); lj.addPerParticleParameter("eps")
    lj.setNonbondedMethod(mm.CustomNonbondedForce.NoCutoff)
    for i in range(n):
        s, e = prm.vdw.get(types[i], (0.0, 0.0))
        nb.addParticle(prm.charge.get(types[i], 0.0), 1.0, 0.0)
        lj.addParticle([s * ANG, e * KCAL])
    excl = set(tuple(sorted(b)) for b in bonds) | set(tuple(sorted((a, c))) for a, _, c in angles)
    pairs14 -= excl
    for i, j in excl:
        nb.addException(i, j, 0.0, 1.0, 0.0); lj.addExclusion(i, j)
    for i, j in pairs14:
        si, ei = prm.vdw.get(types[i], (0.0, 0.0)); sj, ej = prm.vdw.get(types[j], (0.0, 0.0))
        qq = prm.charge.get(types[i], 0.0) * prm.charge.get(types[j], 0.0) * prm.chg14
        sig = math.sqrt(si * sj) * ANG or 0.1
        eps = math.sqrt(ei * ej) * KCAL * prm.vdw14
        nb.addException(i, j, qq, sig, eps)        # LJ 1-4 here, with the geometric mean
        lj.addExclusion(i, j)
    sysm.addForce(nb); sysm.addForce(lj)
    if miss:
        log.write("hrelax: %d bonded term type(s) without parameters (skipped): %s\n"
                  % (len(miss), ", ".join("%s x%d" % kv for kv in sorted(miss.items())[:8])))

    # ---- Tinker protocol ----
    integ = mm.LangevinMiddleIntegrator(temp * u.kelvin, 1.0 / u.picosecond, dt_fs * u.femtoseconds)
    integ.setRandomNumberSeed(seed)
    if threads and not platform:
        platform = "CPU"
    plat = mm.Platform.getPlatformByName(platform) if platform else None
    props = {"Threads": str(threads)} if (threads and platform == "CPU") else {}
    ctx = mm.Context(sysm, integ, plat, props) if plat else mm.Context(sysm, integ)
    pos = [mm.Vec3(a["x"] * ANG, a["y"] * ANG, a["z"] * ANG) for _, a, _ in typed]
    ctx.setPositions(pos)
    e0 = ctx.getState(getEnergy=True).getPotentialEnergy().value_in_unit(u.kilocalorie_per_mole)
    # Tinker minimize: RMS gradient 0.25 kcal/mol/A (OpenMM tolerance is kJ/mol/nm)
    mm.LocalEnergyMinimizer.minimize(ctx, minimize_tol * KCAL / ANG, 10000)
    e1 = ctx.getState(getEnergy=True).getPotentialEnergy().value_in_unit(u.kilocalorie_per_mole)
    ctx.setVelocitiesToTemperature(temp * u.kelvin, seed)
    acc = [[0.0, 0.0, 0.0] for _ in range(n)]
    nframes = 0
    for step in range(1, steps + 1):
        integ.step(1)
        if step % frame_every == 0:                 # Tinker dumps a frame every 0.05 ps
            p = ctx.getState(getPositions=True).getPositions(asNumpy=False)
            for i in range(n):
                if mobile[i]:
                    v = p[i].value_in_unit(u.angstrom)
                    acc[i][0] += v[0]; acc[i][1] += v[1]; acc[i][2] += v[2]
            nframes += 1
    moved = 0
    for i, (_, a, _) in enumerate(typed):           # avgstruc: average the frames
        if mobile[i]:
            a["x"], a["y"], a["z"] = (c / nframes for c in acc[i]); moved += 1
    remove_tinker_only_hydrogens(residues)          # what fixpkasdosbs dropped
    log.write("hrelax (OpenMM, OPLS-UA %s): %d atoms (%d Tinker-only H added), %d hydrogens "
              "moved; E %.1f -> %.1f kcal/mol after minimize; dynamics %d x %.1f fs at %.0f K, "
              "%d frames averaged\n"
              % (prm_path, n, len(extra), moved, e0, e1, steps, dt_fs, temp, nframes))
    return moved
