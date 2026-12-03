#!/usr/bin/env python3
# Author: Masoud Keramati
# Ondrechen Research Group, Northeastern University
# License: MIT
"""
apbs_pool.py -- APBS replacement for the UHBD electrostatics stage of POOL/THEMATICS.

It reproduces the `pkaS-potentials` file (the site-site interaction matrix plus
per-site self term) that `my_hybrid` consumes, using APBS instead of UHBD. Nothing
downstream changes: my_hybrid, hyb2chart, and the POOL Java fusion in newPOOLTIC.sh
all keep reading the same file.

WHAT IT REPLACES in pkaS-dosbs.csh:
    prepares ; uhbdini ; getgrids ; loop{ doinps ; uhbd ; uhbd ; getpots } ; dopss
                    --->  this one script  --->
    (my_hybrid and everything after it are untouched)

SINGLE-SITE APPROXIMATION (same as UHBD):
    For each titratable site i, put a +1 charge on that site's key atom, zero every
    other charge, solve the linearized PB equation with focusing, and read the
    potential at every other site j. W(i,j) = interaction energy of the two sites.
    The matrix is symmetric, so only the upper triangle (j > i) is stored.

WHY THE 2017 APBS ATTEMPT GAVE NaN:
    That attempt wrote only the *finest* focusing grid (~16 A box) and sampled the
    potential at every atom with `multivalue`. Almost every atom lies outside a 16 A
    box, and multivalue returns NaN outside the grid. Here we keep the potential on
    EVERY focusing level and, for each target site, sample it from the finest grid
    whose box actually contains that point. Distant sites resolve on the coarse grid
    (which encloses the whole protein) -> no NaN.

TWO CALIBRATION POINTS (see README) -- verify against ONE reference UHBD block:
    1. UNIT CONVERSION kT/e -> kcal/mol  (KT_KCAL below; 293 K to match UHBD temp).
    2. SELF-TERM definition (the header's 3rd field). Off-diagonals are rigorous;
       the diagonal self/desolvation term depends on how `prepares` built the model
       compound, so it is computed here with the standard Born convention and MUST
       be checked against a reference row (use --calibrate).

Requires: APBS in $PATH. Pure-Python DX reader + trilinear interpolation (no numpy
required, but numpy is used if available for speed).
"""

import argparse
import math
import os
import re
import subprocess
import sys

# ----------------------------------------------------------------------------
# Physical constants / calibration knobs
# ----------------------------------------------------------------------------
TEMP_K = 293.0                       # UHBD decks used temp 293.0
KT_KCAL = 0.0019872041 * TEMP_K      # kT in kcal/mol  (~0.5822 at 293 K)
PDIE = 20.0                          # protein dielectric (THEMATICS standard)
SDIE = 80.0                          # solvent dielectric (UHBD deck: sdie 80.0)
ION_CONC = 0.150                     # mol/L  (UHBD ionstr 150.0 mM)
ION_RADIUS = 2.0                     # A      (UHBD rion 2.0)
SRAD = 1.4                           # solvent probe radius (UHBD nmap 1.4)

# Model pKa and formal charge sign per titratable type.
# These are metadata my_hybrid reads (they were fixed in the old dopss stage);
# edit freely to match your lab's table. Values below are the common THEMATICS set.
PKMOD = {
    "NTR": (7.5, +1), "CTR": (3.8, -1),
    "LYS": (10.4, +1), "ARG": (12.0, +1), "HIS": (6.3, +1),
    "ASP": (4.0, -1), "GLU": (4.4, -1), "CYS": (8.3, -1), "TYR": (9.6, -1),
}


# ----------------------------------------------------------------------------
# Fortran-style E format:  0.191877E+00  (matches pkaS-potentials)
# ----------------------------------------------------------------------------
def fort_e(x):
    if x == 0.0:
        return " 0.000000E+00"
    s = "%.6e" % x                     # e.g. '1.918770e-01'
    mant, exp = s.split("e")
    mant = float(mant) / 10.0          # shift to 0.xxxxxx
    exp = int(exp) + 1
    sign = "-" if mant < 0 else " "
    return "%s%.6fE%+03d" % (sign, abs(mant), exp)


# ----------------------------------------------------------------------------
# Parse pkaS.dat  ->  params[(resname, atomname)] = (charge, radius)
# Format:  RESI ATOM  CHRG  EPSI  SIGM  RADI      (radius is the LAST column)
# ----------------------------------------------------------------------------
def parse_params(path):
    params = {}
    with open(path) as fh:
        for line in fh:
            t = line.split()
            if len(t) < 6:
                continue
            if t[0].upper() in ("MINE", "RESI"):   # header lines
                continue
            try:
                chrg = float(t[2]); radi = float(t[5])
            except ValueError:
                continue
            params[(t[0], t[1])] = (chrg, radi)
    if not params:
        sys.exit("ERROR: no parameters parsed from %s" % path)
    return params


# ----------------------------------------------------------------------------
# Minimal PDB reader. Handles standard columns; falls back to whitespace split.
# Returns list of dicts: serial, name, resname, resseq, x, y, z
# ----------------------------------------------------------------------------
def parse_pdb(path):
    atoms = []
    with open(path) as fh:
        for line in fh:
            if not line.startswith(("ATOM", "HETATM")):
                continue
            try:                                   # try fixed columns first
                serial = int(line[6:11])
                name = line[12:16].strip()
                resname = line[17:21].strip()
                resseq = line[22:26].strip()
                x = float(line[30:38]); y = float(line[38:46]); z = float(line[46:54])
            except (ValueError, IndexError):
                t = line.split()                   # fallback: whitespace
                if len(t) < 7:
                    continue
                serial = int(t[1]); name = t[2]; resname = t[3]
                resseq = t[4]; x = float(t[-3]); y = float(t[-2]); z = float(t[-1])
            atoms.append(dict(serial=serial, name=name, resname=resname,
                              resseq=resseq, x=x, y=y, z=z))
    if not atoms:
        sys.exit("ERROR: no atoms parsed from %s" % path)
    return atoms


def read_pqr_atoms(path):
    """Read an all-atom PQR (e.g. from `pdb2pqr --ff=PARSE`) into the same atom-dict
    format as parse_pdb, but carrying the per-atom `radius` (and `charge`, unused by
    the unit-probe model but kept for reference). This is the force-field seam: in
    PARSE mode the dielectric cavity is defined by these per-atom radii instead of by
    pkaS.dat residue-atom-type lookups. Coordinates/charges/probes are handled exactly
    as before, so the focusing solve, sample_finest, and born_self_term are unchanged.
    NOTE: resseq is stored as-is (no chain); model-compound grouping by resseq assumes
    a single chain, matching the united-atom pipeline. Prefix resseq with chain here if
    you extend to multi-chain inputs."""
    atoms = []
    for line in open(path):
        if not line.startswith(("ATOM", "HETATM")):
            continue
        try:                                       # fixed columns first
            serial = int(line[6:11]); name = line[12:16].strip()
            resname = line[17:21].strip(); resseq = line[22:26].strip()
            rest = line[30:].split()
            x = float(rest[0]); y = float(rest[1]); z = float(rest[2])
            charge = float(rest[3]); radius = float(rest[4])
        except (ValueError, IndexError):
            t = line.split()                       # whitespace fallback
            if len(t) < 10:
                continue
            serial = int(t[1]); name = t[2]; resname = t[3]
            if t[4].lstrip("-").isdigit():         # chain column absent
                resseq = t[4]; off = 5
            else:
                resseq = t[5]; off = 6
            x = float(t[off]); y = float(t[off+1]); z = float(t[off+2])
            charge = float(t[off+3]); radius = float(t[off+4])
        atoms.append(dict(serial=serial, name=name, resname=resname, resseq=resseq,
                          x=x, y=y, z=z, charge=charge, radius=radius))
    if not atoms:
        sys.exit("ERROR: no atoms parsed from PQR %s" % path)
    return atoms


def radius_of(a, params):
    """Single radius accessor -- the one place the force field enters the solve.
    PARSE mode: the atom already carries its radius (from the PQR).
    united-atom mode: look it up by (resname, atom) in pkaS.dat params."""
    if "radius" in a:
        return a["radius"]
    key = (a["resname"], a["name"])
    if key in params:
        return params[key][1]
    if key not in _warned:
        sys.stderr.write("WARN: no params for %s %s (radius 0)\n" % key)
        _warned.add(key)
    return 0.0


def charge_of(a, params):
    """Real (neutral-reference-state) partial charge of an atom, for the background
    term. PARSE mode: the PQR charge. United-atom mode: pkaS.dat, as UHBD's
    `set charge file "pkaS.dat"` did before `print elec phinrg`."""
    if "charge" in a:
        return a["charge"]
    return params.get((a["resname"], a["name"]), (0.0, 0.0))[0]


def classify_site(resname, atomname):
    """Map a site (resname, atom) to a PKMOD key for pKmod / charge sign.

    Termini are identified by ATOM NAME, not by a resname suffix. In the UHBD
    pipeline the terminal residue was renamed (e.g. ILEN/ALAC); PARSE and other
    modern force fields keep the plain resname (ILE/ALA), so a suffix test misses
    them and silently mislabels the N-terminus as an acid. No titratable side-chain
    site uses atom N, C, or OXT (they are CD/CG/CZ/ND1/NZ/OH/SG), so the backbone
    atom name alone unambiguously marks a terminus for every force field."""
    r = resname.upper()
    if atomname == "N":                 # N-terminus (base, pKmod 7.5, +1)
        return "NTR"
    if atomname in ("C", "OXT"):         # C-terminus (acid, pKmod 3.8, -1)
        return "CTR"
    base = r.rstrip("NC")[:3]            # strip any legacy terminal suffix
    base = {"HIS": "HIS", "CSS": "CYS", "CYX": "CYS", "HIE": "HIS",
            "HID": "HIS", "HIP": "HIS"}.get(base, base)
    if base not in PKMOD:
        sys.stderr.write("WARN: unrecognized site %s %s -- cannot classify; "
                         "defaulting to ASP. CHECK THIS.\n" % (resname, atomname))
        return "ASP"
    return base


# ----------------------------------------------------------------------------
# Build a PQR: all atoms get their pkaS.dat radius; all charges 0 except the
# source atom (by serial) which gets +1. Radius fallback is 0 (invisible to the
# dielectric map) with a warning, mirroring how UHBD skips unparameterized atoms.
# ----------------------------------------------------------------------------
_warned = set()

def build_pqr(atoms, params, source_serial, out_path):
    with open(out_path, "w") as fh:
        for a in atoms:
            radius = radius_of(a, params)
            charge = 1.0 if a["serial"] == source_serial else 0.0
            fh.write("ATOM  %5d %-4s %-4s%5s    %8.3f%8.3f%8.3f %7.4f %7.4f\n" % (
                a["serial"], a["name"][:4], a["resname"][:4], a["resseq"],
                a["x"], a["y"], a["z"], charge, radius))
        fh.write("TER\nEND\n")


def build_pqr_charges(atoms, params, charge_fn, out_path):
    """Write a PQR with radii from radius_of() and per-atom charge = charge_fn(atom).
    Used by the model-compound Born self-term (the E_prot / E_model energy solves)."""
    with open(out_path, "w") as fh:
        for a in atoms:
            radius = radius_of(a, params)
            charge = charge_fn(a)
            fh.write("ATOM  %5d %-4s %-4s%5s    %8.3f%8.3f%8.3f %7.4f %7.4f\n" % (
                a["serial"], a["name"][:4], a["resname"][:4], a["resseq"],
                a["x"], a["y"], a["z"], charge, radius))
        fh.write("TER\nEND\n")


def build_pqr_subset(atoms, params, charge_fn, keep_pred, out_path):
    """Like build_pqr_charges but writes ONLY atoms where keep_pred(atom) is True.
    Used to build the model-compound cavity (the site's own residue in isolation)
    for the Born desolvation reference."""
    n = 0
    with open(out_path, "w") as fh:
        for a in atoms:
            if not keep_pred(a):
                continue
            radius = radius_of(a, params)
            fh.write("ATOM  %5d %-4s %-4s%5s    %8.3f%8.3f%8.3f %7.4f %7.4f\n" % (
                a["serial"], a["name"][:4], a["resname"][:4], a["resseq"],
                a["x"], a["y"], a["z"], charge_fn(a), radius))
            n += 1
        fh.write("TER\nEND\n")
    return n


# ----------------------------------------------------------------------------
# Single enclosing-grid energy solve (calcenergy total) used by the model-compound
# Born self term. One grid, centered on the whole molecule, encloses the charge so
# that in the difference E_prot - E_model (same charge, same grid, protein cavity vs
# isolated-residue cavity) the bare-charge grid self-energy cancels, leaving the
# desolvation penalty. pdie is a parameter so the dielectric can be varied per call.
# ----------------------------------------------------------------------------
def write_energy_input(in_path, pqr_path, dime, glen, gcent, pdie, sdie):
    gx, gy, gz = gcent
    with open(in_path, "w") as fh:
        fh.write("read\n    mol pqr %s\nend\n" % os.path.basename(pqr_path))
        fh.write("elec name eng\n    mg-manual\n")
        fh.write("    dime %d %d %d\n" % (dime, dime, dime))
        fh.write("    glen %.3f %.3f %.3f\n" % (glen, glen, glen))
        fh.write("    gcent %.3f %.3f %.3f\n" % (gx, gy, gz))
        fh.write("    mol 1\n    lpbe\n    bcfl sdh\n")
        fh.write("    ion charge  1 conc %.3f radius %.2f\n" % (ION_CONC, ION_RADIUS))
        fh.write("    ion charge -1 conc %.3f radius %.2f\n" % (ION_CONC, ION_RADIUS))
        fh.write("    pdie %.4f\n    sdie %.4f\n" % (pdie, sdie))
        fh.write("    srfm smol\n    chgm spl2\n    sdens 10.00\n")
        fh.write("    srad %.2f\n    swin 0.30\n" % SRAD)
        fh.write("    temp %.2f\n    calcenergy total\n    calcforce no\nend\nquit\n" % TEMP_K)


_ENERGY_RE = re.compile(r"[Tt]otal electrostatic energy\s*=\s*([-+0-9.eE]+)\s*kJ/mol")

def parse_energy_kcal(stdout):
    """APBS prints 'Total electrostatic energy = ... kJ/mol'; convert to kcal/mol."""
    m = _ENERGY_RE.search(stdout)
    return None if not m else float(m.group(1)) / 4.184


def run_apbs_energy(in_path, workdir):
    """Run an APBS energy solve and return total electrostatic energy in kcal/mol."""
    res = subprocess.run(["apbs", os.path.basename(in_path)], cwd=workdir,
                         check=True, capture_output=True, text=True)
    return parse_energy_kcal(res.stdout)



# ----------------------------------------------------------------------------
# APBS dime must satisfy (n-1) divisible by 2^nlev. These are all /32.
# ----------------------------------------------------------------------------
_VALID_DIME = [33, 65, 97, 129, 161, 193, 225, 257]

def pick_dime(length, spacing, cap=161):
    need = int(math.ceil(length / spacing)) + 1
    for n in _VALID_DIME:
        if n >= need:
            return min(n, cap)
    return cap


def molecule_extent(atoms):
    xs = [a["x"] for a in atoms]; ys = [a["y"] for a in atoms]; zs = [a["z"] for a in atoms]
    return (min(xs), max(xs), min(ys), max(ys), min(zs), max(zs))


# ----------------------------------------------------------------------------
# Write an APBS mg-manual focusing deck: coarse grid (Debye-Huckel BC) enclosing
# the whole protein, then finer grids centered on the source atom. Every level is
# written to DX so we can sample targets from the finest grid that contains them.
# ----------------------------------------------------------------------------
def _clamp_center(child_c, child_glen, parent_c, parent_glen):
    """Shift child center inward per-axis so the child box fits inside the parent."""
    out = []
    for cc, pc in zip(child_c, parent_c):
        half = (parent_glen - child_glen) / 2.0
        if half <= 0:                       # child not smaller: just use parent center
            out.append(pc)
        else:
            out.append(min(max(cc, pc - half), pc + half))
    return tuple(out)


def write_apbs_input(atoms, source_xyz, pqr_path, in_path, dx_prefix, pad=25.0):
    xmin, xmax, ymin, ymax, zmin, zmax = molecule_extent(atoms)
    gx = (xmin + xmax) / 2.0; gy = (ymin + ymax) / 2.0; gz = (zmin + zmax) / 2.0
    ext = max(xmax - xmin, ymax - ymin, zmax - zmin)

    # Build the focusing hierarchy following UHBD's aggressive multi-level scheme:
    # small boxes so fine spacing costs few grid points. UHBD used 4 levels
    # (2.5/1.2/0.75/0.25 A over ~112/18/11/5 A). We reproduce that structure. Each
    # finer box is clamped inside its parent so `bcfl focus` stays valid near the
    # surface, and EVERY level is written to DX so sample_finest can read each target
    # atom from the finest grid that contains it (coarser levels cover atoms that
    # fall outside the tight fine box -- this is why all 4 levels are kept).
    L0_glen = max(ext + 2 * pad, 112.0)          # coarse: whole protein + BC padding
    L0_cen = (gx, gy, gz)
    L1_glen = min(L0_glen, 40.0)                  # focus toward the source
    L1_cen = _clamp_center(source_xyz, L1_glen, L0_cen, L0_glen)
    L2_glen = min(L1_glen, 18.0)
    L2_cen = _clamp_center(source_xyz, L2_glen, L1_cen, L1_glen)
    L3_glen = min(L2_glen, 10.0)                  # fine: tight box around the source
    L3_cen = _clamp_center(source_xyz, L3_glen, L2_cen, L2_glen)

    # (spacing target, glen, gcenter, bcfl, dx tag) -- UHBD-like graded spacing
    levels = [
        (2.5,  L0_glen, L0_cen, "sdh",   "L0"),   # BC grid, coarse (few points)
        (1.0,  L1_glen, L1_cen, "focus", "L1"),
        (0.5,  L2_glen, L2_cen, "focus", "L2"),
        (0.25, L3_glen, L3_cen, "focus", "L3"),   # fine resolution, small span
    ]

    with open(in_path, "w") as fh:
        fh.write("read\n    mol pqr %s\nend\n" % os.path.basename(pqr_path))
        for i, (sp, glen, cen, bcfl, tag) in enumerate(levels):
            dime = pick_dime(glen, sp)
            fh.write("elec name %s\n" % tag)
            fh.write("    mg-manual\n")
            fh.write("    dime %d %d %d\n" % (dime, dime, dime))
            fh.write("    glen %.3f %.3f %.3f\n" % (glen, glen, glen))
            fh.write("    gcent %.3f %.3f %.3f\n" % (cen[0], cen[1], cen[2]))
            fh.write("    mol 1\n    lpbe\n")
            fh.write("    bcfl %s\n" % bcfl)
            fh.write("    ion charge  1 conc %.3f radius %.2f\n" % (ION_CONC, ION_RADIUS))
            fh.write("    ion charge -1 conc %.3f radius %.2f\n" % (ION_CONC, ION_RADIUS))
            fh.write("    pdie %.4f\n    sdie %.4f\n" % (PDIE, SDIE))
            fh.write("    srfm smol\n    chgm spl2\n    sdens 10.00\n")
            fh.write("    srad %.2f\n    swin 0.30\n" % SRAD)
            fh.write("    temp %.2f\n    calcenergy no\n    calcforce no\n" % TEMP_K)
            fh.write("    write pot dx %s_%s\n" % (dx_prefix, tag))
            fh.write("end\n")
        fh.write("quit\n")
    return ["%s_%s.dx" % (dx_prefix, t) for (_, _, _, _, t) in levels]


# ----------------------------------------------------------------------------
# OpenDX reader (APBS gridded potential, units kT/e). z varies fastest.
# ----------------------------------------------------------------------------
def read_dx(path):
    nx = ny = nz = None
    ox = oy = oz = 0.0
    hx = hy = hz = 0.0
    delta_rows = []
    data = []
    reading = False
    with open(path) as fh:
        for line in fh:
            s = line.strip()
            if not reading:
                if s.startswith("object 1 class gridpositions counts"):
                    p = s.split(); nx, ny, nz = int(p[-3]), int(p[-2]), int(p[-1])
                elif s.startswith("origin"):
                    p = s.split(); ox, oy, oz = float(p[1]), float(p[2]), float(p[3])
                elif s.startswith("delta"):
                    p = s.split(); delta_rows.append((float(p[1]), float(p[2]), float(p[3])))
                elif s.startswith("object 3 class array"):
                    reading = True
            else:
                if s.startswith(("attribute", "component", "object")):
                    continue
                for tok in s.split():
                    try:
                        data.append(float(tok))
                    except ValueError:
                        pass
    if len(delta_rows) >= 3:
        hx, hy, hz = delta_rows[0][0], delta_rows[1][1], delta_rows[2][2]
    grid = dict(nx=nx, ny=ny, nz=nz, ox=ox, oy=oy, oz=oz, hx=hx, hy=hy, hz=hz, data=data)
    return grid


def interp_dx(grid, x, y, z):
    """Trilinear interpolation in kT/e. Returns None if the point is outside."""
    nx, ny, nz = grid["nx"], grid["ny"], grid["nz"]
    fx = (x - grid["ox"]) / grid["hx"]
    fy = (y - grid["oy"]) / grid["hy"]
    fz = (z - grid["oz"]) / grid["hz"]
    if fx < 0 or fy < 0 or fz < 0 or fx > nx - 1 or fy > ny - 1 or fz > nz - 1:
        return None
    i0 = int(math.floor(fx)); j0 = int(math.floor(fy)); k0 = int(math.floor(fz))
    i1 = min(i0 + 1, nx - 1); j1 = min(j0 + 1, ny - 1); k1 = min(k0 + 1, nz - 1)
    dx = fx - i0; dy = fy - j0; dz = fz - k0
    d = grid["data"]

    def val(i, j, k):
        return d[(i * ny + j) * nz + k]        # z fastest (APBS DX order)

    c00 = val(i0, j0, k0) * (1 - dx) + val(i1, j0, k0) * dx
    c01 = val(i0, j0, k1) * (1 - dx) + val(i1, j0, k1) * dx
    c10 = val(i0, j1, k0) * (1 - dx) + val(i1, j1, k0) * dx
    c11 = val(i0, j1, k1) * (1 - dx) + val(i1, j1, k1) * dx
    c0 = c00 * (1 - dy) + c10 * dy
    c1 = c01 * (1 - dy) + c11 * dy
    return c0 * (1 - dz) + c1 * dz


def sample_finest(grids, x, y, z):
    """Sample from the LAST (finest) grid that contains the point; None if all miss."""
    for g in reversed(grids):
        v = interp_dx(g, x, y, z)
        if v is not None:
            return v
    return None


# ----------------------------------------------------------------------------
# Driver
# ----------------------------------------------------------------------------
def run_apbs(in_path, workdir):
    with open(os.path.join(workdir, "apbs.log"), "a") as log:
        subprocess.run(["apbs", os.path.basename(in_path)], cwd=workdir,
                       check=True, stdout=log, stderr=log)


def main():
    global PDIE
    ap = argparse.ArgumentParser(description="APBS replacement for the UHBD stage of POOL.")
    # Two input modes:
    #   united-atom : --pdb pkaSH.pdb --params pkaS.dat  (radii by residue-atom type)
    #   all-atom    : --pqr  pkaSH.pqr                    (radii per atom, e.g. PARSE)
    ap.add_argument("--pdb", help="united-atom mode: protonated protein, e.g. pkaSH.pdb")
    ap.add_argument("--params", help="united-atom mode: charge/radius file, e.g. pkaS.dat")
    ap.add_argument("--pqr", help="all-atom mode: PARSE PQR from prep_parse.py "
                                  "(radii/charges per atom; --params not needed)")
    ap.add_argument("--pdie", type=float, default=None,
                    help="override protein dielectric (default %g; PARSE pKa work "
                         "often uses 2)." % PDIE)
    ap.add_argument("--sites", required=True, help="site list, e.g. sitesinpr.pdb")
    ap.add_argument("--out", default="pkaS-potentials", help="output matrix file")
    ap.add_argument("--workdir", default="apbs_work", help="scratch dir")
    ap.add_argument("--keep", action="store_true", help="keep DX/PQR/input files")
    ap.add_argument("--only-site", type=int, default=None,
                    help="run a single source site (1-based) -- for parallel job arrays")
    ap.add_argument("--nproc", type=int, default=1,
                    help="single-node parallelism for the FULL run: compute this many "
                         "sites at once, each in its own private scratch dir (avoids the "
                         "APBS io.mc collision), then assemble in order. On a SLURM "
                         "cluster prefer run_apbs_pool.slurm instead.")
    ap.add_argument("--calibrate", metavar="REF",
                    help="compare row 1 against a reference pkaS-potentials and stop")
    ap.add_argument("--self-probe", type=int, default=3,
                    help="in --calibrate, compute the model-compound Born self-term for this "
                         "many sites (each costs ~3 extra APBS solves; 0 to skip)")
    ap.add_argument("--rows", type=int, default=1,
                    help="in --calibrate, compare this many FULL rows (source sites 1..M, "
                         "each read against ALL sites) to the reference -- a fast first-M-"
                         "residues test. Each row is one source solve.")
    ap.add_argument("--self-method", choices=["uhbd", "born-box"], default="uhbd",
                    help="self term (3rd header field). uhbd (default): exactly UHBD's "
                         "getpots -- 1/2 [phi_prot(site) - phi_model(site)] + z * background, "
                         "both from focusing solves on identical grids (one extra model-"
                         "compound solve per site). born-box: Born half from the older "
                         "local-box energy solves (--self-box/--self-spacing), plus the same "
                         "background. Both now include the background term (sum of real "
                         "charges x potential, protein minus model compound).")
    ap.add_argument("--self-dime", type=int, default=None,
                    help="OVERRIDE grid points/axis for the Born self-term solves. "
                         "Normally leave unset and control resolution with --self-spacing; "
                         "the dime is then derived from --self-box / --self-spacing.")
    ap.add_argument("--self-box", type=float, default=36.0,
                    help="side length (A) of the LOCAL cubic grid for the Born self-term, "
                         "centered on each site's charge atom. Independent of protein size "
                         "-- the self term is a local (desolvation) quantity. Default 36.")
    ap.add_argument("--self-spacing", type=float, default=0.5,
                    help="target grid spacing (A) for the Born self-term solves; dime is "
                         "derived as box/spacing snapped to a valid multigrid value. The "
                         "self term wants finer spacing than the couplings; try 0.3-0.5.")
    args = ap.parse_args()

    if args.pdie is not None:
        PDIE = args.pdie               # threads into write_apbs_input and born solves

    os.makedirs(args.workdir, exist_ok=True)
    if args.pqr:
        atoms = read_pqr_atoms(args.pqr)          # all-atom: radii come from the PQR
        params = {}
        print("Force field: PARSE all-atom (radii from PQR %s)" % args.pqr)
    elif args.pdb and args.params:
        atoms = parse_pdb(args.pdb)               # united-atom: radii from pkaS.dat
        params = parse_params(args.params)
        print("Force field: united-atom (radii from %s)" % args.params)
    else:
        sys.exit("ERROR: give either --pqr (all-atom) OR --pdb + --params (united-atom).")
    print("Protein dielectric (pdie): %g" % PDIE)
    sites = parse_pdb(args.sites)      # each 'atom' here is a site; serial = charge center
    N = len(sites)
    print("Sites: %d   Atoms: %d" % (N, len(atoms)))

    # --- group-local grid for the Born self term ---------------------------
    # The self term is a LOCAL quantity (desolvation of one charged group), so
    # its grid is a small box centered on that group, sized by target SPACING,
    # NOT by protein size. Both Born solves (E_prot, E_model) share this exact
    # grid so the point-charge grid self-energy cancels in the difference.
    _self_box = args.self_box
    _self_dime = args.self_dime or pick_dime(_self_box, args.self_spacing, cap=257)
    site_serials = set(s["serial"] for s in sites)

    def _energy(charge_fn, pdie, tag, gcent, glen, dime):
        pqr = os.path.join(args.workdir, tag + ".pqr")
        inp = os.path.join(args.workdir, tag + ".in")
        build_pqr_charges(atoms, params, charge_fn, pqr)
        write_energy_input(inp, pqr, dime, glen, gcent, pdie, SDIE)
        E = run_apbs_energy(inp, args.workdir)
        if not args.keep:
            for f in (pqr, inp):
                try: os.remove(f)
                except OSError: pass
        return E

    def _energy_subset(charge_fn, keep_pred, pdie, tag, gcent, glen, dime):
        """Energy solve with only a subset of atoms present (model-compound cavity),
        on the SAME local grid as the full-protein solve so the bare-charge grid
        self-energy cancels in the difference."""
        pqr = os.path.join(args.workdir, tag + ".pqr")
        inp = os.path.join(args.workdir, tag + ".in")
        n = build_pqr_subset(atoms, params, charge_fn, keep_pred, pqr)
        write_energy_input(inp, pqr, dime, glen, gcent, pdie, SDIE)
        E = run_apbs_energy(inp, args.workdir)
        if not args.keep:
            for f in (pqr, inp):
                try: os.remove(f)
                except OSError: pass
        return E

    def born_self_term(i):
        """Model-compound Born desolvation self term for site i (kcal/mol):
              born(i) = E(site;protein cavity) - E(site;isolated-residue cavity)
        Both solves put +1 on the site atom and share a GROUP-LOCAL grid: a small
        cubic box (--self-box) centered on the site's charge atom, at target spacing
        (--self-spacing). Because the box tracks the group rather than the whole
        protein, resolution of the charged group -- and therefore self-term accuracy
        -- is independent of protein size, and the bare-charge grid self-energy
        cancels cleanly in the difference. Captures the LOCAL desolvation (burial by
        neighbors within the box), which dominates the self term."""
        s = sites[i - 1]; ssn = s["serial"]; srs = str(s["resseq"]).strip()
        gcent = (s["x"], s["y"], s["z"])            # local box on the site's group
        site_fn = lambda a: (1.0 if a["serial"] == ssn else 0.0)
        same_res = lambda a: (str(a["resseq"]).strip() == srs)
        E_prot  = _energy(site_fn, PDIE, "self%03d_prot" % i,
                          gcent, _self_box, _self_dime)
        E_model = _energy_subset(site_fn, same_res, PDIE, "self%03d_model" % i,
                                 gcent, _self_box, _self_dime)
        if E_prot is None or E_model is None:
            sys.stderr.write("WARN: Born self term failed for site %d\n" % i)
            return 0.0
        return E_prot - E_model

    def _phi_sums(grids, atom_list):
        """Sum of q_k * phi(k) (kT/e * e) over atom_list using real charges, sampled
        from the finest grid containing each atom. Returns (sum, n_outside)."""
        tot, out = 0.0, 0
        for a in atom_list:
            q = charge_of(a, params)
            if q == 0.0:
                continue
            v = sample_finest(grids, a["x"], a["y"], a["z"])
            if v is None:
                out += 1
                continue
            tot += q * v
        return tot, out

    def compute_row(i):
        """Return (self_term, [W(i, i+1), ..., W(i, N)], info) for 1-based site i.

        Off-diagonals from the focusing solve (q.phi). Self term as UHBD's getpots
        built it (verified on the 1CEZ UHBD run: reproduces 1.96215 for site 277):
            dG = 1/2 [phi_p(site) - phi_m(site)]                       (Born)
               + z   [sum_k q_k phi_p(k) - sum_{k in model} q_k phi_m(k)]  (background)
        phi_p / phi_m: potential of a unit charge on the site atom in the protein /
        in the isolated model residue, on IDENTICAL focusing grids (so the grid
        self-energy cancels); q_k: real neutral-state charges incl. the site atom's
        own; z: +1 base, -1 acid. With --self-method born-box the Born half comes
        from the older local-box energy solves instead."""
        s = sites[i - 1]
        tag = "site%03d" % i
        pqr = os.path.join(args.workdir, tag + ".pqr")
        inp = os.path.join(args.workdir, tag + ".in")
        build_pqr(atoms, params, s["serial"], pqr)
        dx_files = write_apbs_input(atoms, (s["x"], s["y"], s["z"]),
                                    pqr, inp, tag)
        run_apbs(inp, args.workdir)
        grids = [read_dx(os.path.join(args.workdir, f)) for f in dx_files]

        # protein side of the self term (UHBD: phiwrite at the site + phinrg)
        phi_p = sample_finest(grids, s["x"], s["y"], s["z"])
        bg_p, out_p = _phi_sums(grids, atoms)

        # model compound: the site's own residue alone, unit charge on the site atom,
        # solved on the PROTEIN's focusing grids (write_apbs_input takes the grid
        # layout from `atoms`), as UHBD's uhbdaa.inp reused the protein grid origin
        ssn = s["serial"]; srs = str(s["resseq"]).strip()
        same_res = lambda a: (str(a["resseq"]).strip() == srs)
        model_atoms = [a for a in atoms if same_res(a)]
        mtag = "model%03d" % i
        mpqr = os.path.join(args.workdir, mtag + ".pqr")
        minp = os.path.join(args.workdir, mtag + ".in")
        build_pqr_subset(atoms, params, lambda a: (1.0 if a["serial"] == ssn else 0.0),
                         same_res, mpqr)
        mdx = write_apbs_input(atoms, (s["x"], s["y"], s["z"]), mpqr, minp, mtag)
        run_apbs(minp, args.workdir)
        mgrids = [read_dx(os.path.join(args.workdir, f)) for f in mdx]
        phi_m = sample_finest(mgrids, s["x"], s["y"], s["z"])
        bg_m, out_m = _phi_sums(mgrids, model_atoms)
        if out_p or out_m:
            sys.stderr.write("WARN: site %d: %d protein / %d model charged atoms outside "
                             "all grids (left out of the background sum)\n" % (i, out_p, out_m))
        if not args.keep:
            for f in mdx + [mpqr, minp]:
                try: os.remove(os.path.join(args.workdir, os.path.basename(f)))
                except OSError: pass

        # off-diagonals W(i, j) for j > i, in kcal/mol
        row = []
        for j in range(i + 1, N + 1):
            t = sites[j - 1]
            phi = sample_finest(grids, t["x"], t["y"], t["z"])   # kT/e
            if phi is None:
                sys.stderr.write("WARN: site %d->%d outside all grids\n" % (i, j))
                phi = 0.0
            row.append(phi * KT_KCAL)

        if not args.keep:
            for f in dx_files:
                try: os.remove(os.path.join(args.workdir, f))
                except OSError: pass
            for f in (pqr, inp):
                try: os.remove(f)
                except OSError: pass

        # self term = Born + z * background  (all in kcal/mol)
        z = PKMOD[classify_site(s["resname"], s["name"])][1]
        if phi_p is None or phi_m is None:
            sys.stderr.write("WARN: site %d: site potential outside grids\n" % i)
            phi_p = phi_m = 0.0
        background = z * (bg_p - bg_m) * KT_KCAL
        if args.self_method == "born-box":
            born = born_self_term(i)
        else:
            born = 0.5 * (phi_p - phi_m) * KT_KCAL
        self_term = born + background
        info = dict(born=born, background=background, z=z,
                    phi_site_prot=phi_p * KT_KCAL, phi_site_model=phi_m * KT_KCAL,
                    qphi_prot=bg_p * KT_KCAL, qphi_model=bg_m * KT_KCAL)
        return self_term, row, info

    # --- calibration mode: compute row 1 (detail) + self terms for several sites ---
    if args.calibrate:
        self1, row1, info1 = compute_row(1)
        ref = read_reference_row(args.calibrate, 1, N)
        print("\nCALIBRATION (site 1)   computed  vs  reference")
        print(" self: %s   %s" % (fort_e(self1), fort_e(ref[0])))
        print("   = Born %.4f  +  z(%+d) x background %.4f  [self-method %s]"
              % (info1["born"], info1["z"], info1["background"] * info1["z"],
                 args.self_method))
        for k in range(min(8, len(row1))):
            print(" W1,%d: %s   %s" % (k + 2, fort_e(row1[k]), fort_e(ref[1][k])))
        if row1 and ref[1]:
            ratios = [c / r for c, r in zip(row1, ref[1]) if abs(r) > 1e-6]
            if ratios:
                m = sorted(ratios)[len(ratios)//2]
                print("\n median(computed/reference) off-diagonals = %.4f" % m)
                print(" -> multiply KT_KCAL by %.4f to match, if the ratio is flat." % (1.0/m))

        # multi-row test: first M full rows (source sites 1..M) vs reference
        nrows = min(args.rows, N)
        if nrows > 1:
            print("\nFIRST %d ROWS vs reference (each row = 1 source solve, read at all sites):"
                  % nrows, flush=True)
            print(" %4s %10s %14s %12s %9s %9s %9s %9s" %
                  ("site", "self c/r", "offdiag med c/r", "n offdiag",
                   "self", "ref", "Born", "z*bg"), flush=True)
            all_off_ratios = []
            for i in range(1, nrows + 1):
                si, ri_row, inf = compute_row(i) if i > 1 else (self1, row1, info1)
                rself, roff = read_reference_row(args.calibrate, i, N)
                sratio = (si / rself) if abs(rself) > 1e-9 else float('nan')
                rr = [c / r for c, r in zip(ri_row, roff) if abs(r) > 1e-6]
                all_off_ratios += rr
                med = sorted(rr)[len(rr)//2] if rr else float('nan')
                print(" %4d %10.4f %14.4f %12d %9.4f %9.4f %9.4f %9.4f"
                      % (i, sratio, med, len(rr), si, rself, inf["born"], inf["background"]),
                      flush=True)
            if all_off_ratios:
                s = sorted(all_off_ratios)
                med = s[len(s)//2]
                print(" ------------------------------------------------------------")
                print(" pooled off-diagonal median(c/r) over %d rows = %.4f"
                      % (nrows, med), flush=True)
                print(" (united-atom vs UHBD should sit near 1.00 and be flat across rows)")

        # self-term (model-compound Born) vs reference across the first few sites
        nen = min(args.self_probe, N)
        if nen > 0:
            print("\nSELF TERM (model-compound Born) first %d sites:" % nen, flush=True)
            print(" %4s %12s %12s %10s" % ("site", "born", "reference", "born/ref"),
                  flush=True)
            for i in range(1, nen + 1):
                b = born_self_term(i)
                ri = read_reference_row(args.calibrate, i, N)[0]
                ratio = (b / ri) if abs(ri) > 1e-9 else float('nan')
                print(" %4d %12.4f %12.4f %10.3f" % (i, b, ri, ratio), flush=True)
            print(" (born should track reference; residual shrinks as --self-dime rises)",
                  flush=True)
        return

    # --- single-site mode (parallel job arrays) ---
    if args.only_site is not None:
        i = args.only_site
        self_term, row, _ = compute_row(i)
        part = os.path.join(args.workdir, "row_%03d.part" % i)
        with open(part, "w") as fh:
            key = classify_site(sites[i-1]["resname"], sites[i-1]["name"])
            pk, sign = PKMOD[key]
            fh.write("%s %d %s %d\n" % (fmt_pk(pk), sign, fort_e(self_term).strip(), i))
            for v in row:
                fh.write("%s\n" % fort_e(v).strip())
        print("wrote %s" % part)
        return

    # --- full run: all sites, assemble pkaS-potentials ---
    if args.nproc and args.nproc > 1:
        run_parallel(args, N, sites)
        return

    with open(args.out, "w") as out:
        out.write("%5d\n" % N)
        for i in range(1, N + 1):
            self_term, row, _ = compute_row(i)
            key = classify_site(sites[i-1]["resname"], sites[i-1]["name"])
            pk, sign = PKMOD[key]
            out.write(" %s %5d %s %5d\n" % (fmt_pk(pk), sign,
                                            fort_e(self_term).strip(), i))
            for v in row:
                out.write(" %s\n" % fort_e(v).strip())
            print("  site %d/%d done" % (i, N))
    print("Wrote %s" % args.out)


def run_parallel(args, N, sites):
    """Single-node full run: launch each site as its own `--only-site` subprocess of
    this very script, in a private scratch subdir (so APBS's fixed-name io.mc can't
    collide), at most args.nproc at a time. Then assemble the parts in order.
    Each subprocess runs the identical, already-validated single-site code path."""
    import concurrent.futures
    import shutil

    base_cmd = [sys.executable, os.path.abspath(__file__)]
    if args.pqr:
        base_cmd += ["--pqr", args.pqr]
    else:
        base_cmd += ["--pdb", args.pdb, "--params", args.params]
    base_cmd += ["--sites", args.sites]
    if args.pdie is not None:
        base_cmd += ["--pdie", str(args.pdie)]
    base_cmd += ["--self-box", str(args.self_box), "--self-spacing", str(args.self_spacing),
                 "--self-method", args.self_method]
    if args.self_dime:
        base_cmd += ["--self-dime", str(args.self_dime)]
    if args.keep:
        base_cmd += ["--keep"]

    def one(i):
        wd = os.path.join(args.workdir, "w%03d" % i)
        os.makedirs(wd, exist_ok=True)
        cmd = base_cmd + ["--only-site", str(i), "--workdir", wd]
        log = os.path.join(wd, "site.log")
        with open(log, "w") as fh:
            subprocess.run(cmd, check=True, stdout=fh, stderr=subprocess.STDOUT)
        return i

    print("Parallel full run: %d sites, %d at a time" % (N, args.nproc), flush=True)
    done = 0
    failed = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.nproc) as ex:
        futs = {ex.submit(one, i): i for i in range(1, N + 1)}
        for fut in concurrent.futures.as_completed(futs):
            i = futs[fut]
            try:
                fut.result()
                done += 1
                print("  site %d done (%d/%d)" % (i, done, N), flush=True)
            except Exception as e:
                failed.append(i)
                sys.stderr.write("  site %d FAILED: %s (see %s/w%03d/site.log)\n"
                                 % (i, e, args.workdir, i))
    if failed:
        sys.exit("ERROR: %d site(s) failed: %s\nFix and rerun; completed parts are "
                 "kept, so you can rerun just the failures." % (len(failed), failed))

    assemble_parts(args, N, sites)
    if not args.keep:
        for i in range(1, N + 1):
            shutil.rmtree(os.path.join(args.workdir, "w%03d" % i), ignore_errors=True)


def assemble_parts(args, N, sites):
    """Stitch the per-site row_XXX.part files (from the parallel subprocesses) into a
    single pkaS-potentials, in site order, matching the serial full-run format."""
    missing = []
    for i in range(1, N + 1):
        part = os.path.join(args.workdir, "w%03d" % i, "row_%03d.part" % i)
        if not os.path.exists(part):
            missing.append(i)
    if missing:
        sys.exit("ERROR: missing parts for sites %s; cannot assemble." % missing)

    with open(args.out, "w") as out:
        out.write("%5d\n" % N)
        for i in range(1, N + 1):
            part = os.path.join(args.workdir, "w%03d" % i, "row_%03d.part" % i)
            with open(part) as fh:
                lines = [ln.rstrip("\n") for ln in fh if ln.strip()]
            hdr = lines[0].split()          # "pk sign self_term index"
            pk, sign, self_term = hdr[0], int(hdr[1]), hdr[2]
            out.write(" %s %5d %s %5d\n" % (pk, sign, self_term, i))
            for v in lines[1:]:
                out.write(" %s\n" % v.strip())
    print("Wrote %s (assembled from %d parts)" % (args.out, N))


def fmt_pk(pk):
    return ("%.1f" % pk)


def read_reference_row(path, which, N):
    """Read the self term and off-diagonals of site `which` from a pkaS-potentials."""
    with open(path) as fh:
        lines = [ln.strip() for ln in fh if ln.strip()]
    assert int(lines[0]) == N, "reference N mismatch"
    idx = 1
    for i in range(1, N + 1):
        header = lines[idx].split(); idx += 1
        self_term = float(header[2])
        count = N - i
        vals = [float(lines[idx + k]) for k in range(count)]
        idx += count
        if i == which:
            return (self_term, vals)
    raise ValueError("row %d not found" % which)


if __name__ == "__main__":
    main()
