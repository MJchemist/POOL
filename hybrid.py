#!/usr/bin/env python3
# Author: Masoud Keramati
# Ondrechen Research Group, Northeastern University
# License: MIT
"""
hybrid.py -- Python port of the UHBD single-site "hybrids" pKa program.

Reconstructed by disassembling a compiled copy of the original Fortran
program (source file name inside the binary: ``new.hybrid_jan2.f``, built with
Intel Fortran 9.1).  The algorithm, the constants, the input format and the
layout of ``hybrid.out`` follow the binary.  Routine names are the original
Fortran subroutine names.

Method (Gilson-style "hybrid" multi-site titration):
  * Sites whose protonation is essentially fixed at this pH are detected
    (``fixer``) and taken out of the clustering.
  * The remaining sites are grouped into clusters of strongly interacting
    sites (``clust2`` / ``tree``): sites i, j are linked when W(i,j) > gcut,
    and gcut is raised in steps of 0.1 until no cluster exceeds MAXC sites.
  * Inside each cluster all 2**m protonation states are enumerated exactly;
    interactions with the other clusters enter as a mean field built from
    their current fractional charges (``thetacluster``).
  * Cluster sweeps are repeated until the charged fractions change by less
    than 1e-6.

Usage (drop-in for the original):
    python hybrid.py                      # prompts for phstart,phstop,phstep
    echo "-5 20 0.25" | python hybrid.py
    python hybrid.py -5 20 0.25           # pH range on the command line
Options:
    -i/--infile  FILE   (default: pkaS-potentials)
    -o/--outfile FILE   (default: hybrid.out)

Input file (read with Fortran list-directed semantics; each READ starts on a
new line and ignores anything left over on its last line):
    nsites
    for i = 1..nsites:
        pK_model(i)  z(i)  dG(i)           z = +1 base, -1 acid
        W(i,j)                              one line per j = i+1..nsites
W is the site-site interaction (kcal/mol for unit charges) and is made
symmetric; dG is the desolvation/background shift for site i.
"""

import argparse
import math
import sys
import time

import numpy as np

# ---------------------------------------------------------------------------
# Constants, exactly as stored in the binary (several were REAL*4 literals
# promoted to double precision, hence the odd trailing digits).
# ---------------------------------------------------------------------------
KT_G = 0.6000000238418579           # kT in gexact        (0.6 as REAL*4)
KT_C = 0.6000000143051151           # kT in thetacluster  (-ln Z factor)
INV_KT = 1.6666666269302368         # 1/kT used in exp(-E/kT)
INV_LN10_KT = 0.7236937284469604    # 1/(ln(10) kT)
FIX_TOL = 0.05000000074505806       # "tcut": fixer tolerance (0.05 REAL*4)
MIX = 0.5                           # weight of theta_old vs theta_older
GCUT_STEP = 0.10000000149011612     # gcut increment in clust2 (0.1 REAL*4)
CONV_TOL = 9.999999974752427e-07    # convergence on theta (1e-6 REAL*4)
NO_GCUT = 9.998999595642090         # printed when no clustering happened
MAXC_PASSES = [10]                  # max cluster size; binary ends with one pass of 10


# ---------------------------------------------------------------------------
# Fortran-style I/O helpers
# ---------------------------------------------------------------------------
class ListReader:
    """Minimal Fortran list-directed READ: each call starts a new record."""

    def __init__(self, stream):
        self.stream = stream

    def read(self, n):
        vals = []
        while len(vals) < n:
            line = self.stream.readline()
            if line == "":
                raise EOFError("unexpected end of input")
            line = line.split("!")[0].replace(",", " ")
            vals.extend(line.split())
        return vals[:n]


def ffloat(tok):
    return float(tok.replace("D", "E").replace("d", "e"))


def fint(tok):
    try:
        return int(tok)
    except ValueError:
        raise ValueError("expected an integer charge, got %r" % tok)


def F(x, w, d):
    """Fortran Fw.d edit descriptor."""
    if x != x or x in (float("inf"), float("-inf")):
        return "*" * w
    s = "%.*f" % (d, x)
    if s.startswith("-") and float(s) == 0.0:
        s = s[1:]  # Fortran prints a rounded-to-zero negative without sign
    if len(s) > w and s.startswith("0."):
        s = s[1:]
    elif len(s) > w and s.startswith("-0."):
        s = "-" + s[2:]
    return s.rjust(w) if len(s) <= w else "*" * w


def I(n, w):
    s = "%d" % n
    return s.rjust(w) if len(s) <= w else "*" * w


# ---------------------------------------------------------------------------
# Routines from the original program
# ---------------------------------------------------------------------------
def gexact(pka0, ph, z):
    """Free energy of the non-interacting model compounds at this pH."""
    g = 0.0
    for i in range(len(z)):
        g = g - math.log(10.0 ** (z[i] * (pka0[i] - ph)) + 1.0) * KT_G
    return g


def fixer(pkai, z, ph, W, tol=FIX_TOL):
    """Flag sites whose charged fraction is < tol or > 1-tol both when all
    other sites are protonated and when all are deprotonated.

    Returns (fixed[bool], theta_fixed[float]) where theta_fixed holds the
    'all protonated' value used to freeze fixed sites."""
    n = len(z)
    zf = z.astype(float)
    Wz = W.copy()
    np.fill_diagonal(Wz, 0.0)
    zz = np.outer(zf, zf) * Wz                         # z_i z_j W(i,j)
    s1 = zz @ ((zf + 1.0) * 0.5)                       # other bases charged
    s2 = zz @ ((zf - 1.0) * -0.5)                      # other acids charged
    c = INV_LN10_KT * zf
    x1 = 10.0 ** (zf * ((pkai - c * s1) - ph))
    th1 = x1 / (1.0 + x1)
    x2 = 10.0 ** (zf * ((pkai - c * s2) - ph))
    th2 = x2 / (1.0 + x2)
    fixed = ((th2 < tol) & (th1 < tol)) | ((th2 > 1.0 - tol) & (th1 > 1.0 - tol))
    return fixed, th1


def clust2(W, fixed, maxc):
    """Group non-fixed sites into clusters of at most maxc sites.

    Returns (clusters, gcut_min, gcut_max)."""
    n = len(fixed)
    used = [False] * n
    clusters = []
    gmin, gmax = 1000.0, -1000.0
    sys.setrecursionlimit(max(sys.getrecursionlimit(), 2 * n + 100))

    def tree(i, jstart, members, gcut):
        row = W[i]
        for j in range(jstart, n):
            if not used[j] and not fixed[j] and row[j] > gcut:
                used[j] = True
                members.append(j)
                tree(j, jstart, members, gcut)

    for i in range(n):
        if used[i] or fixed[i]:
            continue
        gcut = 0.0
        while True:
            members = [i]
            used[i] = True
            tree(i, i + 1, members, gcut)
            gmin = min(gmin, gcut)
            gmax = max(gmax, gcut)
            if len(members) <= maxc:
                break
            for k in members:
                used[k] = False
            gcut += GCUT_STEP
        clusters.append(members)
    return clusters, gmin, gmax


def thetacluster(members, label, ic, th_older, th_old, W, ph, pkai, z, t=MIX):
    """Exact enumeration of one cluster in the mean field of the others.

    Returns (theta for members, cluster free energy Gc, mean intra-cluster
    interaction energy)."""
    idx = np.asarray(members)
    m = len(idx)
    zf = z.astype(float)
    mix = t * th_old + (1.0 - t) * th_older
    other = label != ic
    field = W[idx][:, other] @ (zf[other] * mix[other])
    zi = zf[idx]
    s = zi * field
    pkeff = pkai[idx] - (zi * INV_LN10_KT) * s
    ka = 10.0 ** (0.0 - pkeff)
    h = 10.0 ** (0.0 - ph)
    pf = ka ** (-zi) * h ** zi                         # 10**(z (pKeff - pH))

    states = np.arange(2 ** m)
    B = ((states[:, None] >> np.arange(m)[None, :]) & 1).astype(float)
    U = np.triu(W[np.ix_(idx, idx)] * np.outer(zi, zi), k=1)
    E = np.einsum("sk,kl,sl->s", B, U, B)
    prod = np.prod(np.where(B > 0, pf[None, :], 1.0), axis=1)
    w = np.exp(E * -INV_KT) * prod
    Z = w.sum()
    theta = (w @ B) / Z
    return theta, math.log(Z) * -KT_C, float((E * w).sum()) / Z


# ---------------------------------------------------------------------------
# Main program
# ---------------------------------------------------------------------------
def read_potentials(path):
    with open(path) as fh:
        rd = ListReader(fh)
        n = fint(rd.read(1)[0])
        pka0 = np.zeros(n)
        z = np.zeros(n, dtype=int)
        W = np.zeros((n, n))
        neg = pos = 0
        for i in range(n):
            a, b, c = rd.read(3)
            pka0[i], z[i], W[i, i] = ffloat(a), fint(b), ffloat(c)
            if z[i] < 0:
                neg += z[i]
            elif z[i] > 0:
                pos += z[i]
            for j in range(i + 1, n):
                W[i, j] = W[j, i] = ffloat(rd.read(1)[0])
    pkai = pka0 - (z * INV_LN10_KT) * np.diag(W)
    return n, pka0, z, W, pkai, neg, pos


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("ph", nargs="*", type=float,
                    help="phstart phstop phstep (otherwise read from stdin)")
    ap.add_argument("-i", "--infile", default="pkaS-potentials")
    ap.add_argument("-o", "--outfile", default="hybrid.out")
    ap.add_argument("--max-iter", type=int, default=0,
                    help="cap on mean-field sweeps per pH (0 = no cap, as original)")
    args = ap.parse_args(argv)

    print(" point 0")
    print(" point 1")
    print(" phstart,phstop,phstep:")
    if len(args.ph) == 3:
        phstart, phstop, phstep = args.ph
    elif not args.ph:
        phstart, phstop, phstep = (ffloat(v) for v in ListReader(sys.stdin).read(3))
    else:
        ap.error("give all three of phstart phstop phstep, or none")
    nph = int((phstop - phstart) / phstep + 1.0)
    print(" about to begin")

    n, pka0, z, W, pkai, neg, pos = read_potentials(args.infile)
    print(" point 2")
    print(" Greatest possible neg charge:", neg)
    print(" Greatest possible pos charge:", pos)

    out = open(args.outfile, "w")
    print(" " + "   ph   N clusts   Lrgst clust    Gc(max)")
    out.write(" " + I(nph, 6) + "\n")
    out.write(" " + "  ph     mean q     Gion       dGion      "
              + "CPU(s)   gcut   tcut    Gelec" + "\n")

    phs = []
    thetastore = []
    for iph in range(nph):
        ph = iph * phstep + phstart
        phs.append(ph)
        t0 = time.process_time()

        th_old = np.ones(n)
        th_new = np.ones(n)
        th_older = np.ones(n)
        fixed, thfix = fixer(pkai, z, ph, W)
        th_old[fixed] = th_new[fixed] = th_older[fixed] = thfix[fixed]

        for ipass, maxc in enumerate(MAXC_PASSES):
            clusters, gmin, gmax = clust2(W, fixed, maxc)
            biggest = max((len(c) for c in clusters), default=-999)
            if ipass == len(MAXC_PASSES) - 1:
                print(" " + F(ph, 7, 3) + "  " + I(len(clusters), 4) + " " * 7
                      + I(biggest, 4) + " " * 10 + F(gmax, 8, 5))
            clusters += [[i] for i in range(n) if fixed[i]]   # fixed -> singletons
            label = np.empty(n, dtype=int)
            for ic, mem in enumerate(clusters):
                label[mem] = ic

            sweeps = 0
            while True:
                sum_e = sum_g = 0.0
                for ic, mem in enumerate(clusters):
                    th, gc, eint = thetacluster(mem, label, ic, th_older, th_old,
                                                W, ph, pkai, z)
                    th_new[mem] = th
                    sum_e += eint
                    sum_g += gc
                sweeps += 1
                done = len(clusters) == 1 or not np.any(np.abs(th_new - th_old) > CONV_TOL)
                if done or (args.max_iter and sweeps >= args.max_iter):
                    if not done:
                        print(" warning: pH %.3f not converged after %d sweeps" % (ph, sweeps))
                    break
                th_older = th_old.copy()
                th_old = th_new.copy()

        cpu = time.process_time() - t0
        gex = gexact(pka0, ph, z)

        # mean-field interaction energy between different clusters
        q = z * th_new
        M = W.copy()
        M[label[:, None] == label[None, :]] = 0.0     # drops diagonal + intra-cluster
        e_inter = 0.5 * float(q @ M @ q)

        gelec = sum_e + e_inter + float(th_new @ np.diag(W))
        meanq = float(q.sum())
        if gmax < 0.0:
            gmax = NO_GCUT
        thetastore.append(th_new.copy())
        out.write(" " + F(ph, 7, 2) + F(meanq, 8, 2) + F(sum_g - e_inter, 12, 2)
                  + F(sum_g - gex - e_inter, 10, 2) + F(cpu, 12, 6) + " "
                  + F(gmax, 6, 3) + " " + F(FIX_TOL, 6, 3) + F(gelec, 10, 2) + "\n")

    # apparent pKa: pH where the charged fraction crosses 1/2 (last crossing wins)
    out.write(" " + I(n, 6) + "\n")
    pkapp = np.full(n, 999.0)
    for k in range(nph - 1):
        a, b = thetastore[k], thetastore[k + 1]
        for i in range(n):
            if (a[i] < 0.5 and b[i] > 0.5) or (a[i] > 0.5 and b[i] < 0.5):
                pkapp[i] = phs[k] + (phs[k + 1] - phs[k]) / (b[i] - a[i]) * (0.5 - a[i])
    out.write(" Group    pk(model)  pK(app)     pK(app) - pK(model)\n")
    for i in range(n):
        out.write(I(i + 1, 4) + "   " + F(pka0[i], 8, 3) + " " * 5 + F(pkapp[i], 8, 3)
                  + " " * 8 + F(pkapp[i] - pka0[i], 8, 3) + "\n")

    # titration curves: charge of every site at every pH
    for k in range(nph):
        out.write(" " + F(phs[k], 9, 4) + "\n")
        for i in range(n):
            out.write(" " + F(z[i] * thetastore[k][i], 12, 7) + "\n")
    out.close()


if __name__ == "__main__":
    main()
