#!/usr/bin/env python3
# Author: Masoud Keramati
# Ondrechen Research Group, Northeastern University
# License: MIT
"""
stats.py -- Python replacement for UHBD's utils/Stats (Stats.f90).

    python3 stats.py PDBID

Reads   PDBID.ioniz.list  PDBID.mom            (written by maketable.py)
Writes  PDBID.quan          Hazen quantiles of |M3| and M4 at p = 1.0000 ... 0.9000
        PDBID.M3.stat       per p: mean and SD of |M3| over sites with |M3| <= quantile(p),
        PDBID.M4.stat         and mean + SD   (the same for M4)
        PDBID.M3.StDev.Q1   mean + f*SD over all sites, f = 1.00 ... 0.70
        PDBID.M4.StDev.Q1
M3 / M4 are the 3rd and 4th central moments of the THEMATICS derivative curves.

Conventions copied from the original binary (and reproduced on the 1CEZ run):
  * quantile = linear interpolation at position n*p + 1/2 ("Hazen")
  * values trimmed away are set to 0 and the mean/SD routines skip zeros, so a site
    whose moment is exactly 0 never enters a mean or SD
  * the SD divides by (count - 2)
"""
import math
import sys


def F(x, w, d):
    s = "%.*f" % (d, x)
    if s.startswith("-") and float(s) == 0.0:
        s = s[1:]
    return s.rjust(w) if len(s) <= w else "*" * w


def quantile(values, p):
    x = sorted(values)
    n = len(x)
    h = n * p + 0.5
    if h <= 1.0:
        return x[0]
    if h >= n:
        return x[-1]
    k = int(math.floor(h))
    return x[k - 1] + (h - k) * (x[k] - x[k - 1])


def mean_nonzero(v):
    s, c = 0.0, 0
    for x in v:
        if x != 0.0:
            s += x; c += 1
    return s / c if c else 0.0


def sd_nonzero(v, m):
    s, c = 0.0, 0
    for x in v:
        if x != 0.0:
            s += (x - m) * (x - m); c += 1
    return math.sqrt(s / (c - 2)) if c > 2 else 0.0


def main(argv=None):
    a = argv if argv is not None else sys.argv[1:]
    if not a:
        sys.exit("You need to supply the protein name as an argument.")
    pid = a[0]
    labels = [l.split()[0] for l in open(pid + ".ioniz.list").read().splitlines()[1:] if l.strip()]
    mom = {}
    for line in open(pid + ".mom"):
        t = line.split()
        if len(t) >= 5:
            mom[t[0]] = [float(x) for x in t[1:5]]
    m3 = [abs(mom[l][2]) for l in labels]
    m4 = [mom[l][3] for l in labels]

    levels = [1.0 - i * 0.0025 for i in range(41)]
    with open(pid + ".quan", "w") as fh:
        for p in levels:
            fh.write(F(p, 12, 8) + F(quantile(m3, p), 17, 8) + F(quantile(m4, p), 17, 8) + "\n")
    for tag, v in (("M3", m3), ("M4", m4)):
        with open("%s.%s.stat" % (pid, tag), "w") as fh:
            for p in levels:
                q = quantile(v, p)
                kept = [x if x <= q else 0.0 for x in v]
                m = mean_nonzero(kept)
                s = sd_nonzero(kept, m)
                fh.write(F(p, 12, 8) + F(m, 17, 8) + F(s, 17, 8) + F(m + s, 17, 8) + "\n")
        m = mean_nonzero(v)
        s = sd_nonzero(v, m)
        with open("%s.%s.StDev.Q1" % (pid, tag), "w") as fh:
            for i in range(31):
                f = 1.0 - i * 0.01
                fh.write(F(f, 16, 8) + F(m + f * s, 18, 8) + "\n")


if __name__ == "__main__":
    main()
