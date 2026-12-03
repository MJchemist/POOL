#!/usr/bin/env python3
# Author: Masoud Keramati
# Ondrechen Research Group, Northeastern University
# License: MIT
"""
maketable.py -- Python replacement for UHBD's utils/MakeTable (MakeBigTable2.f90).

    python3 maketable.py PDBID [NDEC]

Reads   PDBID.hybrid.out  PDBID.map  PDBID.pkaS-sitesinpr.pdb
Writes  PDBID.hybrid.exc   charge of every site vs pH          (F10.5, F12.5 ...)
        PDBID.hybrid.der   -d(charge)/dpH  (THEMATICS derivative curves)
        PDBID.mom          mean, variance, 3rd and 4th central moment of each
                           derivative curve (601-point Gauss-Legendre on a cubic
                           spline with zero end slopes)
        PDBID.pka          apparent pKa (from the hybrid.out group table)
        PDBID.s            buffer range: width (pH units) of the region where the
                           site is partly charged, |q| between 10^-NDEC and 1-10^-NDEC
        PDBID.ioniz.list   the site labels
Labels are RES + original residue number + chain (e.g. ILE6A) taken from the .map
row whose 4th column equals the site's residue number in the site list.
NDEC (default 5, as in the original) is the number of decimals |q| is rounded to
before the buffer-range search.

Algorithms and constants were taken from the original binary (5-point derivative
stencil, NR spline/splint with yp1=ypn=0, 601-point Gauss-Legendre on [pH1, pHn],
buffer-range rules); output reproduces the 1CEZ reference files.
"""
import sys

import numpy as np

NQUAD = 601


# ----------------------------------------------------------------------------
# Fortran-style formatting
# ----------------------------------------------------------------------------
def F(x, w, d):
    s = "%.*f" % (d, x)
    if s.startswith("-") and float(s) == 0.0:
        s = s[1:]
    if len(s) > w and s.startswith("0."):
        s = s[1:]
    elif len(s) > w and s.startswith("-0."):
        s = "-" + s[2:]
    return s.rjust(w) if len(s) <= w else "*" * w


# ----------------------------------------------------------------------------
# numerical routines (as in MathTools_Mod.f90)
# ----------------------------------------------------------------------------
def fderiv(x, y):
    """Derivative on a uniform grid, h = x[1]-x[0]: one-sided at the ends, central
    at the second/second-last point, 5-point stencil inside (needs n >= 5)."""
    n = len(x)
    h = x[1] - x[0]
    d = np.zeros(n)
    d[0] = (y[1] - y[0]) / h
    d[n - 1] = (y[n - 1] - y[n - 2]) / h
    d[1] = (y[2] - y[0]) / (h + h)
    d[n - 2] = (y[n - 1] - y[n - 3]) / (h + h)
    if n >= 5:
        i = np.arange(2, n - 2)
        d[i] = (y[i - 2] - 8.0 * y[i - 1] + 8.0 * y[i + 1] - y[i + 2]) / (h * 12.0)
    return d


def spline(x, y, yp1=0.0, ypn=0.0):
    """Numerical Recipes spline (clamped end slopes yp1, ypn; > 0.99e30 = natural)."""
    n = len(x)
    y2 = [0.0] * n
    u = [0.0] * n
    if yp1 > 0.99e30:
        y2[0] = u[0] = 0.0
    else:
        y2[0] = -0.5
        u[0] = (3.0 / (x[1] - x[0])) * ((y[1] - y[0]) / (x[1] - x[0]) - yp1)
    for i in range(1, n - 1):
        sig = (x[i] - x[i - 1]) / (x[i + 1] - x[i - 1])
        p = sig * y2[i - 1] + 2.0
        y2[i] = (sig - 1.0) / p
        u[i] = (6.0 * ((y[i + 1] - y[i]) / (x[i + 1] - x[i]) - (y[i] - y[i - 1])
                       / (x[i] - x[i - 1])) / (x[i + 1] - x[i - 1]) - sig * u[i - 1]) / p
    if ypn > 0.99e30:
        qn = un = 0.0
    else:
        qn = 0.5
        un = (3.0 / (x[n - 1] - x[n - 2])) * (ypn - (y[n - 1] - y[n - 2]) / (x[n - 1] - x[n - 2]))
    y2[n - 1] = (un - qn * u[n - 2]) / (qn * y2[n - 2] + 1.0)
    for k in range(n - 2, -1, -1):
        y2[k] = y2[k] * y2[k + 1] + u[k]
    return np.array(y2)


def splint(xa, ya, y2a, x):
    """Numerical Recipes splint, vectorized over the points x."""
    n = len(xa)
    klo = np.clip(np.searchsorted(xa, x, side="right") - 1, 0, n - 2)
    khi = klo + 1
    h = xa[khi] - xa[klo]
    a = (xa[khi] - x) / h
    b = (x - xa[klo]) / h
    return a * ya[klo] + b * ya[khi] + ((a ** 3 - a) * y2a[klo] + (b ** 3 - b) * y2a[khi]) * (h ** 2) / 6.0


def gauss_legendre(a, b, n=NQUAD):
    t, w = np.polynomial.legendre.leggauss(n)
    half, mid = (b - a) * 0.5, (b + a) * 0.5
    return t * half + mid, w * half


def moments(x, curve, nodes, weights):
    """Mean, variance, 3rd and 4th central moments of a (derivative) curve."""
    y2 = spline(list(x), list(curve), 0.0, 0.0)
    f = splint(x, curve, y2, nodes)
    wf = weights * f
    area = float(np.sum(wf))
    if area < 1e-22:
        return [0.0, 0.0, 0.0, 0.0]
    m1 = float(np.sum(wf * nodes)) / area
    d = nodes - m1
    return [m1, float(np.sum(wf * d * d)) / area, float(np.sum(wf * d * d * d)) / area,
            float(np.sum(wf * (d * d) * (d * d))) / area]


def buffer_range(ph, q, ndec=5):
    """Width of the partly-charged region (original MakeTable rules). |q| is first
    rounded to ndec decimals (the original's internal F10.5 write/read)."""
    n = len(ph)
    c = [abs(float("%.*f" % (ndec, v))) for v in q]
    first = lambda pred, default: next((i for i, v in enumerate(c) if pred(v)), default)
    # band limits exactly as stored in the binary (REAL*4 constants promoted to double)
    b02, b03, b07, b08 = 0.20000000298023224, 0.30000001192092896, 0.699999988079071, 0.800000011920929
    i_lo = first(lambda v: b02 <= v <= b03, n)
    i_hi = first(lambda v: b07 <= v <= b08, n)
    eps = 1.0
    for _ in range(ndec):
        eps = eps / 10.0
    if i_lo <= i_hi:                                   # |q| rises with pH (acids)
        i1 = first(lambda v: v > eps, i_lo)
        j = first(lambda v: v > 1.0 - eps, None)
        i2 = (j - 1) if j is not None else i_hi
    else:                                              # |q| falls with pH (bases)
        i1 = first(lambda v: v < 1.0 - eps, i_lo)
        j = first(lambda v: v < eps, None)
        i2 = (j - 1) if j is not None else n - 1
    i1 = min(i1, n - 1); i2 = min(max(i2, 0), n - 1)
    return abs(ph[i1] - ph[i2])


# ----------------------------------------------------------------------------
# input
# ----------------------------------------------------------------------------
def read_hybrid(path):
    L = open(path).read().splitlines()
    nph = int(L[0].split()[0])
    n = int(L[2 + nph].split()[0])
    g0 = 2 + nph + 2
    pkapp = [float(L[g0 + i].split()[2]) for i in range(n)]
    k = g0 + n
    ph, q = [], []
    for _ in range(nph):
        ph.append(float(L[k].split()[0]))
        q.append([float(L[k + 1 + i].split()[0]) for i in range(n)])
        k += n + 1
    return np.array(ph), np.array(q), pkapp, n


def read_sites(path):
    return [int(l[22:26]) for l in open(path) if l.startswith(("ATOM", "HETATM"))]


def read_map(path):
    m = {}
    for line in open(path):
        t = line.split()
        if len(t) >= 4:
            m[t[3]] = (t[0], t[1], t[2])
        elif len(t) == 3:                       # chain-less makeinput layout
            m[t[2]] = (t[0], "", t[1])
    return m


def main(argv=None):
    a = argv if argv is not None else sys.argv[1:]
    if not a:
        sys.exit("You need to supply the protein name as an argument.")
    pid = a[0]
    ndec = int(a[1]) if len(a) > 1 else 5
    ph, q, pkapp, n = read_hybrid(pid + ".hybrid.out")
    resnums = read_sites(pid + ".pkaS-sitesinpr.pdb")
    mp = read_map(pid + ".map")
    if len(resnums) != n:
        sys.exit("ERROR: %d sites in the site list, %d in hybrid.out" % (len(resnums), n))
    labels = []
    for r in resnums:
        if str(r) not in mp:
            sys.exit("ERROR: residue %d of the site list is not in column 4 of %s.map" % (r, pid))
        rn, ch, num = mp[str(r)]
        labels.append(rn + num + ch)

    der = np.column_stack([-fderiv(ph, q[:, j]) for j in range(n)])
    nodes, weights = gauss_legendre(ph[0], ph[-1])

    hdr = "   pH     " + "".join("  " + lab.ljust(10) for lab in labels)
    for ext, mat in (("hybrid.exc", q), ("hybrid.der", der)):
        with open("%s.%s" % (pid, ext), "w") as fh:
            fh.write(hdr + "\n")
            for i in range(len(ph)):
                fh.write(F(ph[i], 10, 5) + "".join(F(v, 12, 5) for v in mat[i]) + "\n")
    with open(pid + ".ioniz.list", "w") as fh:
        fh.write("%12d\n" % n)
        for lab in labels:
            fh.write(lab.ljust(10) + "\n")
    with open(pid + ".pka", "w") as fh:
        for lab, p in zip(labels, pkapp):
            fh.write(lab.ljust(10) + F(p, 14, 7) + "\n")
    with open(pid + ".mom", "w") as fh:
        for j, lab in enumerate(labels):
            fh.write(lab.ljust(10) + "".join(F(v, 12, 4) for v in moments(ph, der[:, j], nodes, weights)) + "\n")
    with open(pid + ".s", "w") as fh:
        for j, lab in enumerate(labels):
            fh.write(lab.ljust(10) + F(buffer_range(list(ph), list(q[:, j]), ndec), 14, 6) + "\n")


if __name__ == "__main__":
    main()
