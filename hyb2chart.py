#!/usr/bin/env python3
# Author: Masoud Keramati
# Ondrechen Research Group, Northeastern University
# License: MIT
"""
hyb2chart.py -- Python replacement for UHBD's hyb2chart (hyb2chart.f).

Reads the titration curves in hybrid.out plus the site names in pkaS-sitesinpr.pdb
and writes hybrid.chart: a table of every site's charge (z * theta) at every pH,
in blocks of 9 pH columns, each block ending with the TOTAL CHARGE line.
Output layout reproduces the original byte for byte (checked on the 1CEZ run).

    python3 hyb2chart.py [hybrid.out] [pkaS-sitesinpr.pdb] [hybrid.chart]
"""
import struct
import sys

PER_BLOCK = 9


def f32(x):
    """Round to IEEE single precision: the original stores everything as REAL*4."""
    return struct.unpack("f", struct.pack("f", x))[0]


def marked_at_ph7(res, q):
    """The original flags, in the pH 7.0 column only, sites that are still partly
    ionized there (REAL*4 comparisons, constants from the binary): Asp/Glu if
    q >= -0.98, Lys/Arg if q <= 0.98, Tyr/Cys if q < -0.02, His if q > 0.02, and
    every terminus (4th letter of the residue name C or N) unconditionally."""
    b3 = res[:3]
    m = ((b3 in ("ASP", "GLU") and q >= f32(-0.98)) or
         (b3 in ("LYS", "ARG") and q <= f32(0.98)) or
         (b3 in ("TYR", "CYS") and q < f32(-0.02)) or
         (b3 == "HIS" and q > f32(0.02)))
    return m or (len(res) > 3 and res[3] in "CN")


def F(x, w, d):
    """Fortran Fw.d (asterisks on overflow)."""
    s = "%.*f" % (d, x)
    if s.startswith("-") and float(s) == 0.0:
        s = s[1:]                      # Fortran prints a rounded-to-zero negative unsigned
    if len(s) > w and s.startswith("0."):
        s = s[1:]
    elif len(s) > w and s.startswith("-0."):
        s = "-" + s[2:]
    return s.rjust(w) if len(s) <= w else "*" * w


def read_hybrid_curves(path):
    """pH values and per-site charges (list over pH of list over sites)."""
    lines = open(path).read().splitlines()
    nph = int(lines[0].split()[0])
    n = int(lines[2 + nph].split()[0])
    k = 2 + nph + 1 + 1 + n                  # after nsites line, group header, group rows
    phs, q = [], []
    for _ in range(nph):
        phs.append(float(lines[k].split()[0]))
        q.append([float(lines[k + 1 + i].split()[0]) for i in range(n)])
        k += n + 1
    return phs, q, n


def read_sites(path):
    out = []
    for line in open(path):
        if line.startswith(("ATOM", "HETATM")):
            out.append((line[12:16].strip(), line[17:21].strip(), int(line[22:26])))
    return out


def main(argv=None):
    a = (argv if argv is not None else sys.argv[1:]) + [None] * 3
    hyb = a[0] or "hybrid.out"
    sites_pdb = a[1] or "pkaS-sitesinpr.pdb"
    out = a[2] or "hybrid.chart"
    phs, q, n = read_hybrid_curves(hyb)
    sites = read_sites(sites_pdb)
    if len(sites) != n:
        sys.exit("ERROR: %s has %d sites but %s has %d" % (sites_pdb, len(sites), hyb, n))
    phs = [f32(p) for p in phs]
    q = [[f32(v) for v in row] for row in q]
    totals = []
    for row in q:                                  # REAL*4 running sum, site order
        t = 0.0
        for v in row:
            t = f32(t + v)
        totals.append(t)
    # index of the pH 7.0 column, computed as the original does (REAL*4, truncated)
    jph = int(f32(f32(f32(7.0) - phs[0]) / f32(phs[1] - phs[0])) + 1.0) - 1 \
        if len(phs) > 1 else 0
    with open(out, "w") as fh:
        for b0 in range(0, len(phs), PER_BLOCK):
            cols = range(b0, min(b0 + PER_BLOCK, len(phs)))
            fh.write(" " * 14 + "".join(" " + F(phs[k], 6, 2) for k in cols) + "\n")
            for i, (atom, res, num) in enumerate(sites):
                star = 0 <= jph < len(phs) and marked_at_ph7(res, q[jph][i])
                # each value is (F6.2, A1): the A1 is '*' in the pH 7 column, else ' '
                fh.write("%-4s %-4s%5d " % (atom[:4], res[:4], num)
                         + "".join(F(q[k][i], 6, 2) + ("*" if (star and k == jph) else " ")
                                   for k in cols) + "\n")
            fh.write("TOTAL CHARGE  " + "".join(" " + F(totals[k], 6, 2) for k in cols) + "\n")
            fh.write("  \n")
    print(" Results can be found in: %s" % out)


if __name__ == "__main__":
    main()
