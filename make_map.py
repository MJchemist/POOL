#!/usr/bin/env python3
# Author: Masoud Keramati
# Ondrechen Research Group, Northeastern University
# License: MIT
"""
make_map.py -- generate the residue-map file (XXXX.map) that MakeTable needs.

NOTE (2026-11-30): prep_thematics.py now writes the map itself (<pdb>.map, UHBD layout
"ILE  A       6       1") because, like makeinput/Tinker, it renumbers pkaSH.pdb and
sitesinpr.pdb 1..N -- after that, the original PDB numbers are no longer in pkaSH.pdb
and this script cannot recover them. Use this script only for runs made with
`prep_thematics.py --keep-numbering` (sites keep PDB numbers -> identity map below).

The UHBD pipeline produced this via its (replaced) prep steps; the open pipeline
must emit it itself. It is a pure property of the structure -- one line per residue:

    RESNAME  CHAIN  <resnum>  <index>

column 3 = the residue number AS IT APPEARS IN YOUR STRUCTURE (original PDB numbers
           in this pipeline, e.g. 6..883 -- NOT renumbered), and
column 4 = the 1-based sequential index (1..Nres).

HOW MakeTable USES IT (verified 2026-11-30 by running the real MakeTable on the 1CEZ
reference run): for each site in <id>.pkaS-sitesinpr.pdb it finds the map row whose
COLUMN 4 equals the site's residue number, and labels the site with column 1 +
column 3 + column 2 (e.g. "ILE6A") in .pka / .mom / .ioniz.list. It matches by value,
not by row position, and reads the columns free-format. Both of these maps gave
byte-identical .pka and .mom to the UHBD reference:
    UHBD style  (sites numbered 1..N):        ILE  A       6       1
    this script (sites keep PDB numbers):     ILE  A       6       6
So column 4 must use the SAME numbering as the site list. prep_thematics.py keeps the
original PDB numbers, hence the identity map written here. (The 1cez.map left in the
UHBD folder, "ILE 1 1" with no chain, is a later makeinput rewrite; with it MakeTable
labels sites "ILE1" -- wrong.)

Because MakeTable matches on the residue number alone, a structure in which two
chains reuse the same numbers cannot be labelled unambiguously; this script warns.

Usage (give it the same structure the site list was made from):
    python3 make_map.py --pdb pkaSH.pdb --out 1cez.map
    python3 make_map.py --pqr pkaSH.pqr --out 1cez.map
"""
import argparse
import sys


def read_residues(path):
    """Return ordered list of (resname, chain, resnum) -- one entry per residue,
    in file order, de-duplicated by (chain, resnum) so each residue appears once."""
    residues = []
    seen = set()
    for line in open(path):
        if not line.startswith(("ATOM", "HETATM")):
            continue
        try:                                       # fixed PDB/PQR columns
            resname = line[17:21].strip()
            chain = line[21:22].strip()
            resnum = line[22:26].strip()
        except IndexError:
            continue
        if not resname or not resnum:
            t = line.split()                       # whitespace fallback
            if len(t) < 6:
                continue
            resname = t[3]
            if t[4].lstrip("-").isdigit():
                chain = ""; resnum = t[4]
            else:
                chain = t[4]; resnum = t[5]
        key = (chain, resnum)
        if key in seen:
            continue
        seen.add(key)
        residues.append((resname, chain or "A", resnum))
    return residues


def main():
    ap = argparse.ArgumentParser(description="Generate the .map file for MakeTable.")
    ap.add_argument("--pqr", help="input PQR (e.g. pkaSH.pqr)")
    ap.add_argument("--pdb", help="input PDB (alternative to --pqr)")
    ap.add_argument("--out", required=True, help="output .map (e.g. 1cez.map)")
    ap.add_argument("--chain-default", default="A",
                    help="chain id to use when the structure has none (default A)")
    args = ap.parse_args()

    src = args.pqr or args.pdb
    if not src:
        sys.exit("ERROR: give --pqr or --pdb")

    residues = read_residues(src)
    if not residues:
        sys.exit("ERROR: no residues parsed from %s" % src)
    if residues[0][2] == "1" and residues[0][0].endswith("N") and len(residues[0][0]) == 4:
        sys.stderr.write("WARN: %s looks like a RENUMBERED pkaSH.pdb (first residue %s 1). "
                         "Its original PDB numbers are gone, so this map would label sites "
                         "wrongly; use the .map written by prep_thematics.py instead.\n"
                         % (src, residues[0][0]))
    nums = [rn for (_, _, rn) in residues]
    dups = sorted(set(n for n in nums if nums.count(n) > 1), key=lambda s: (len(s), s))
    if dups:
        sys.stderr.write("WARN: residue number(s) used more than once (multiple chains or "
                         "insertion codes): %s ... MakeTable matches on the number alone, so "
                         "these sites will be mislabelled. Renumber uniquely first.\n"
                         % ", ".join(dups[:10]))

    with open(args.out, "w") as fh:
        for (resname, chain, resnum) in residues:
            ch = chain or args.chain_default
            # This pipeline does NOT renumber: column 4 == column 3 (identity map).
            # UHBD renumbered 6..883 -> 1..878, so ITS map's 4th column was a sequential
            # index; here sites/potentials keep ORIGINAL numbers, so column 4 (the number
            # MakeTable matches site residue numbers against) is the original number too.
            fh.write("%-3s  %1s  %6s  %6s\n" % (resname[:3], ch, str(resnum), str(resnum)))

    sys.stderr.write("wrote %s: %d residues (index 1..%d, first=%s %s, last=%s %s)\n"
                     % (args.out, len(residues), len(residues),
                        residues[0][0], residues[0][2],
                        residues[-1][0], residues[-1][2]))


if __name__ == "__main__":
    main()
