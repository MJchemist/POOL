#!/usr/bin/env python3
# Author: Masoud Keramati
# Ondrechen Research Group, Northeastern University
# License: MIT
"""
pool.py -- Python port of POOL (Partial Order Optimum Likelihood) as run by the
Ondrechen lab's newPOOLTIC.sh: THEMATICS M4 + buffer-range features, optionally
ConCavity, each turned into a probability with the lab's trained tables and then
combined into residue rankings.

    python3 pool.py PDBID [--tables DIR] [--concavity PATH_TO_concavity]

Inputs in the current folder (written by run_thematics.py / maketable.py):
    PDBID.pdb   PDBID.mom   PDBID.s   PDBID.map
Tables (DIR, default: ./pool_tables):
    M45_table.txt M45NI_table.txt BR5_table.txt BR5NI_table.txt ConCav_table.txt
Outputs (same names as the Java/C pipeline):
    PDBID.m4rank   PDBID.brrank   PDBID.bm4ranks        (THEMATICS only)
    PDBID.concavpoolrank          PDBID.tcranks         (THEMATICS + ConCavity)
    plus every intermediate file (.M3 .M4 .idx3/4 .om4 .pm4 .mbr .bidx .bthm ...)

Each step is a line-by-line port of the original Java (BrM4Int/*.java) and C
(sortTHECON.c, ...) programs, including their quirks, so that the files are
identical to those of the original pipeline.
"""
import math
import os
import platform
import sys
from fractions import Fraction
from decimal import Decimal

import numpy as np


# ============================================================================
# Java numeric semantics
# ============================================================================
def jstr(x):
    """Java Double.toString."""
    if x != x:
        return "NaN"
    if x in (float("inf"), float("-inf")):
        return "Infinity" if x > 0 else "-Infinity"
    if x == 0.0:
        return "-0.0" if math.copysign(1.0, x) < 0 else "0.0"
    sign = "-" if x < 0 else ""
    d = Decimal(repr(abs(x)))                    # shortest round-trip digits
    t = d.as_tuple()
    digits = "".join(map(str, t.digits)).rstrip("0") or "0"
    exp10 = len(t.digits) + t.exponent - 1       # scientific exponent of first digit
    # (trailing zeros stripped from digits; recompute exponent from original)
    a = abs(x)
    if 1e-3 <= a < 1e7:
        if exp10 >= 0:
            ip = digits[:exp10 + 1].ljust(exp10 + 1, "0")
            fp = digits[exp10 + 1:] or "0"
        else:
            ip = "0"
            fp = "0" * (-exp10 - 1) + digits
        return sign + ip + "." + fp
    mant = digits[0] + "." + (digits[1:] or "0")
    return sign + mant + "E" + str(exp10)


def jfloat(s):
    """Java Float.parseFloat: the float32 nearest to the exact decimal value."""
    exact = Fraction(s.strip())
    f = np.float32(float(exact))
    best = None
    for c in (np.nextafter(f, np.float32(-np.inf)), f, np.nextafter(f, np.float32(np.inf))):
        err = abs(Fraction(float(c)) - exact)
        if best is None or err < best[0] or (err == best[0] and
                                               (int(np.float32(c).view(np.int32)) & 1) == 0):
            best = (err, c)
    return float(best[1])


def jround(x):
    """Java Math.round: closest integer, ties toward +infinity."""
    r = math.floor(x)
    return int(r + 1) if x - r >= 0.5 else int(r)


def f32(x):
    return float(np.float32(x))


def jsplit_ws(line):
    """Java line.split("[\\t ]+"): a leading separator gives an empty first token."""
    import re
    return re.split(r"[\t ]+", line.rstrip("\n").rstrip("\r"))


# ============================================================================
# MakeMean.java : .mom -> .M3 .M4
# ============================================================================
def make_mean(pid, d="."):
    rows = []
    for data in open(os.path.join(d, pid + ".mom")):
        if not data.strip():
            break
        rows.append(data)
    name, num, m3, m4 = [], [], [], []
    chain = 1
    old_end = rows[0].split()[0][-1]
    tot3 = tot4 = 0.0
    for data in rows:
        t = data.split()
        first = t[0]
        name.append("HIS" if first[:3] in ("HIE", "HID") else first[:3])
        end = first[-1]
        if end.isdigit():
            num.append(first[3:] + ":1")
        else:
            if end != old_end:
                old_end = end
                chain += 1
            num.append(first[3:-1] + ":" + str(chain))
        v3, v4 = float(t[3]), float(t[4])
        m3.append(v3); m4.append(v4)
        tot3 += v3; tot4 += v4
    mean3, mean4 = tot3 / len(rows), tot4 / len(rows)
    with open(os.path.join(d, pid + ".M3"), "w") as f3, open(os.path.join(d, pid + ".M4"), "w") as f4:
        for i in range(len(rows)):
            v = abs(mean3 - m3[i])
            f3.write("%s\t%s\t%s\n" % (name[i], num[i], jstr(0.0001 if v == 0 else v)))
            v = m4[i] - mean4
            f4.write("%s\t%s\t%s\n" % (name[i], num[i], jstr(0.0001 if v == 0 else v)))


# ============================================================================
# MakeIdx.java / MakeIdx_NI.java  (and the buffer-range twins MakeBIdx*)
# ============================================================================
KEYATOM = {"VAL": "CB", "ALA": "CB", "LYS": "NZ", "ASN": "ND2", "ASP": "CG", "GLY": "CA",
           "CYS": "SG", "LEU": "CG", "GLU": "CD", "GLN": "NE2", "MET": "CE", "SER": "OG",
           "ILE": "CD1", "PHE": "CZ", "TRP": "NE1", "TYR": "OH", "THR": "OG1", "ARG": "CZ",
           "PRO": "CG", "HIS": "NE2", "HISA": "ND1"}   # HIS is put twice in Java; NE2 wins


def read_acids(pdb_path):
    """MakeIdx.init_acids: residues in file order, keyed by residue number only."""
    acids = []                      # list of [id, type, {atomname: (x,y,z) float32}]
    last = None
    cur = None
    for line in open(pdb_path):
        t = jsplit_ws(line)
        if not t[0].startswith("ATOM"):
            continue
        adj = -1 if (len(t[2]) > 3 and t[2][0].isalpha()) else 0
        try:
            if t[4 + adj][0].isalpha():
                chain = t[4 + adj]
                if len(chain) <= 1:
                    rid = int(t[5 + adj])
                    xyz = (jfloat(t[6 + adj]), jfloat(t[7 + adj]), jfloat(t[8 + adj]))
                else:
                    rid = int(chain[1:])
                    xyz = (jfloat(t[5 + adj]), jfloat(t[6 + adj]), jfloat(t[7 + adj]))
            else:
                try:
                    rid = int(t[4 + adj])
                except ValueError:
                    rid = int(t[4 + adj][:len(t[4].strip()) - 1])
                xyz = (jfloat(t[5 + adj]), jfloat(t[6 + adj]), jfloat(t[7 + adj]))
        except (ValueError, IndexError):
            continue
        if rid != last:
            if cur is not None:
                acids.append(cur)
            last = rid
            aname = t[3 + adj]
            if len(aname) > 3:
                aname = aname[-3:]
            cur = [rid, aname, {}]
        cur[2][t[2]] = xyz
    if cur is not None:
        acids.append(cur)
    return acids


def key_xyz(acid, use_keyatoms=True):
    """Aminoacid.dist: the residue's key atom, else CA. NOTE: Aminoacid reads the
    static map MakeIdx.keyatom, which only MakeIdx.main fills. When MakeIdx_NI /
    MakeBIdx_NI run (separate JVMs) the map is empty, so they always use CA."""
    a = acid[2].get(KEYATOM.get(acid[1])) if use_keyatoms else None
    return a if a is not None else acid[2].get("CA")


def read_props(path):
    """init_props: tokens split on [\\t :]+ ; dict id -> float32 value (later ids win)."""
    import re
    props = {}
    for line in open(path):
        t = re.split(r"[\t :]+", line.rstrip("\n"))
        if len(t) < 4:
            continue
        props[int(t[1])] = jfloat(t[3])
    return props


def neighbourhood_index(acids, props, cutoff=12.0, use_keyatoms=True):
    """prop_idx (rounded to 0.01) and prop_value for every residue (float32 distances)."""
    n = len(acids)
    K = np.array([key_xyz(a, use_keyatoms) for a in acids], dtype=np.float32)
    has = np.array([a[0] in props for a in acids])
    pv = np.array([props.get(a[0], 0.0) for a in acids], dtype=np.float64)   # float -> double
    idx, val = [], []
    c2 = cutoff * cutoff
    for i in range(n):
        dx = K[i, 0] - K[:, 0]; dy = K[i, 1] - K[:, 1]; dz = K[i, 2] - K[:, 2]
        dist = ((dx * dx + dy * dy) + dz * dz).astype(np.float64)   # float32 math, as Atom.dist
        dist[dist < 0.000001] = 0.000001
        m = (np.arange(n) != i) & (dist < c2) & has
        inv = 1.0 / dist[m]
        f1 = float(np.cumsum(inv)[-1]) if inv.size else 0.0
        pos = pv[m] > 0
        t2 = inv[pos] * pv[m][pos]
        f2 = float(np.cumsum(t2)[-1]) if t2.size else 0.0
        if f1 < 0.000001:
            f1 = 0.000001
        idx.append(jround(1.0 / f1 * f2 * 100.0) / 100.0)
        val.append((props.get(acids[i][0], 0.0) * 100.0) / 100.0)
    return idx, val


def _insert_rank(values, ids):
    """The Java insertion loop: descending, strict '>' (stable for ties)."""
    rv, rid = [], []
    for v, i in zip(values, ids):
        for j in range(len(rv)):
            if v > rv[j]:
                rv.insert(j, v); rid.insert(j, i)
                break
        else:
            rv.append(v); rid.append(i)
    return rv, rid


def write_idx(acids, idx, val, out_path):
    """MakeIdx.do_calc output (titratable residues): value-rank and idx-rank percentiles."""
    sel = [i for i in range(len(acids)) if val[i] != 0]
    _, temp = _insert_rank([val[i] for i in sel], [acids[i][0] for i in sel])
    s = len(sel)
    pct = [1.0 - float(i) / s for i in range(s)]
    _, temp2 = _insert_rank([idx[i] for i in sel], [acids[i][0] for i in sel])
    pos1 = {rid: j for j, rid in reversed(list(enumerate(temp)))}
    pos2 = {rid: j for j, rid in reversed(list(enumerate(temp2)))}
    with open(out_path, "w") as fh:
        for i in sel:
            rid = acids[i][0]
            a = jround(pct[pos1[rid]] * 100.0) / 100.0
            b = jround(pct[pos2[rid]] * 100.0) / 100.0
            fh.write("%s\t %s\t %d\t %s\n" % (jstr(a), jstr(b), rid, acids[i][1]))


def write_idx_ni(acids, idx, val, out_path):
    """MakeIdx_NI.do_calc output (non-titratable residues): idx-rank percentile."""
    _, temp2 = _insert_rank(idx, [a[0] for a in acids])
    s = len(acids)
    pos2 = {rid: j for j, rid in reversed(list(enumerate(temp2)))}
    with open(out_path, "w") as fh:
        for i in range(len(acids)):
            if val[i] == 0:
                rid = acids[i][0]
                p = jround((1.0 - float(pos2[rid]) / s) * 100.0) / 100.0
                fh.write("%s\t0.00\t %d\t %s\n" % (jstr(p), rid, acids[i][1]))


def make_idx(pid, d=".", feats=("M3", "M4"), outs=(("idx3", "idx3_NI"), ("idx4", "idx4_NI"))):
    acids = read_acids(os.path.join(d, pid + ".pdb"))
    for feat, (o, o_ni) in zip(feats, outs):
        props = read_props(os.path.join(d, "%s.%s" % (pid, feat)))
        idx, val = neighbourhood_index(acids, props, use_keyatoms=True)        # MakeIdx
        write_idx(acids, idx, val, os.path.join(d, "%s.%s" % (pid, o)))
        idx_ca, val = neighbourhood_index(acids, props, use_keyatoms=False)    # MakeIdx_NI
        write_idx_ni(acids, idx_ca, val, os.path.join(d, "%s.%s" % (pid, o_ni)))


# ============================================================================
# CombineM4.java / CombineBufferrange.java : .idx4(+_NI) -> .om4 / _NI.om4
# ============================================================================
def combine_feature(pid, d, src, src_ni, dst, dst_ni):
    tag = (pid + "." + src)[:4]
    for s, o in ((src, dst), (src_ni, dst_ni)):
        with open(os.path.join(d, pid + "." + s)) as fi, open(os.path.join(d, o), "w") as fo:
            for line in fi:
                t = line.split()
                if len(t) < 4:
                    continue
                fo.write("-1 %s\t%s\t1\t1\t%s\t%s\t%s \n" % (t[1], t[0], t[2], t[3], tag))


# ============================================================================
# Classify.java / BufferClassify.java : .om4 + tables -> .pm4
# ============================================================================
def read_table(path):
    lines = open(path).read().splitlines()
    n = int(lines[0])
    ids, prob = [], []
    for i in range(n):
        t = lines[1 + i].split()
        c = t[0]
        try:
            ids.append([int(c[0:1]), int(c[1:3]), int(c[3:5]), int(c[5:7]), int(c[7:9])])
        except ValueError:
            ids.append([0, 0, 0, 0, 0])
        try:
            prob.append(float(t[1]))
        except (ValueError, IndexError):
            prob.append(0.0)
    return ids, prob


def classify_lines(om_path, table_path):
    ids, prob = read_table(table_path)
    out = []
    for data in open(om_path):
        t = data.split()
        if not t:
            continue
        g = []
        for k in range(4):
            v = f32(jfloat(t[1 + k]) * np.float32(100))          # Float * int in float32
            g.append(jround(v) // 2 if jround(v) >= 0 else -((-jround(v)) // 2))
        a, b, c, dd = [(x // 10 * 10 if x < 30 else x) for x in g]
        kind, r_num, p_name = t[5], t[6], t[7]
        total = a + c + (b + dd) / 1.0
        if a > 50 or b > 50 or c > 50 or dd > 50 or a < 0 or b < 0 or c < 0 or dd < 0:
            continue
        pb_min, pb_max, min_ref, max_ref = 0.0, 1.0, -1, -1
        for j in range(len(ids)):
            I = ids[j]
            if a >= I[1] and b >= I[2] and c >= I[3] and dd >= I[4] and pb_min <= prob[j]:
                pb_min, min_ref = prob[j], j
            elif a <= I[1] and b <= I[2] and c <= I[3] and dd <= I[4] and pb_max >= prob[j]:
                pb_max, max_ref = prob[j], j
        p = 0.0
        if pb_min != pb_max:
            if pb_min < pb_max:
                tmax = 200.0 if max_ref == -1 else ids[max_ref][1] + ids[max_ref][3] + (ids[max_ref][2] + ids[max_ref][4]) / 1.0
                tmin = 0.0 if min_ref == -1 else ids[min_ref][1] + ids[min_ref][3] + (ids[min_ref][2] + ids[min_ref][4]) / 1.0
                p = pb_min + (pb_max - pb_min) * (total - tmin) / (tmax - tmin)
                p = jround(p * 1000) / 1000.0
        else:
            p = pb_min
        if p == 0:
            p = pb_min = pb_max = 1e-9
        out.append("%s\t%s\t%s\t%s\t%d.%d.%d.%d.0\t%s\t%s\t%s\n"
                   % (jstr(p), jstr(pb_min), jstr(pb_max), jstr(total), a, b, c, dd, kind, r_num, p_name))
    return out


def classify(pid, d, om, om_ni, table, table_ni, out):
    lines = classify_lines(os.path.join(d, om), table) + classify_lines(os.path.join(d, om_ni), table_ni)
    with open(os.path.join(d, out), "w") as fh:
        fh.writelines(lines)


# ============================================================================
# sortTHECON.c ("sortresults 1a0 OUT IN") and GNU `sort -nr`
# ============================================================================
def sortresults(in_path, out_path):
    with open(in_path) as fi, open(out_path, "w") as fo:
        for s in fi:
            t = s.split()
            if len(t) < 8:
                continue
            fo.write("%.5f\t%d\t%s\t%s\n" % (f32(float(t[0])), int(t[5]), t[6], t[7]))


def _collate_en_us(s):
    """First-level key of glibc's en_US.UTF-8 collation (what the original runs used):
    punctuation and white space are ignored, letters compare case-insensitively,
    digits sort before letters."""
    return "".join(ch.lower() for ch in s if ch.isalnum())


def sort_nr(in_path, out_path):
    """GNU `sort -nr` under en_US.UTF-8: numeric key descending; ties broken by the
    locale's whole-line comparison, also reversed (sort's last-resort compare)."""
    lines = open(in_path).read().splitlines(keepends=True)

    def key(l):
        try:
            v = float(l.split()[0])
        except (ValueError, IndexError):
            v = 0.0
        return (v, _collate_en_us(l), l.encode())
    lines.sort(key=key, reverse=True)
    with open(out_path, "w") as fh:
        fh.writelines(lines)


# ============================================================================
# MakeBufferMean.java : .s -> .mbr
# ============================================================================
def make_buffer_mean(pid, d="."):
    rows = []
    for data in open(os.path.join(d, pid + ".s")):
        if not data.strip():
            break
        rows.append(data)
    name, num, v = [], [], []
    chain = 1
    old_end = rows[0].split()[0][-1]
    total = 0.0
    for data in rows:
        t = data.split()
        first = t[0]
        name.append("HIS" if first[:3] in ("HIE", "HID") else first[:3])
        end = first[-1]
        if end.isdigit():
            num.append(first[3:] + ":1")
        else:
            if end != old_end:
                old_end = end
                chain += 1
            num.append(first[3:-1] + ":" + str(chain))
        x = float(t[1])
        v.append(x)
        total += x
    mean_all = total / len(rows)
    types = ("HIS", "LYS", "GLU", "ARG", "CYS", "ASP", "TYR")
    tot = {k: 0.0 for k in types}
    cnt = {k: 0 for k in types}
    for nm, x in zip(name, v):
        if nm in tot:
            tot[nm] += x
            cnt[nm] += 1
    with open(os.path.join(d, pid + ".mbr"), "w") as fh:
        for nm, nu, x in zip(name, num, v):
            if nm in types and cnt[nm] > 7:
                dum = x - tot[nm] / cnt[nm]
            else:
                dum = x - mean_all
            if dum == 0:
                dum = 0.0001
            fh.write("%s\t%s\t%s\n" % (nm, nu, jstr(dum)))


def make_bidx(pid, d="."):
    """MakeBIdx + MakeBIdx_NI: like MakeIdx on .mbr, but both use CA (see key_xyz)."""
    acids = read_acids(os.path.join(d, pid + ".pdb"))
    props = read_props(os.path.join(d, pid + ".mbr"))
    idx, val = neighbourhood_index(acids, props, use_keyatoms=False)
    write_idx(acids, idx, val, os.path.join(d, pid + ".bidx"))
    write_idx_ni(acids, idx, val, os.path.join(d, pid + ".NIbidx"))


def buffer_branch(pid, d, tables):
    make_buffer_mean(pid, d)
    make_bidx(pid, d)
    combine_feature(pid, d, "bidx", "NIbidx", pid + ".bthm", pid + ".NIbthm")
    classify(pid, d, pid + ".bthm", pid + ".NIbthm",
             os.path.join(tables, "BR5_table.txt"), os.path.join(tables, "BR5NI_table.txt"),
             pid + ".b")
    sortresults(os.path.join(d, pid + ".b"), os.path.join(d, pid + ".prob"))
    sort_nr(os.path.join(d, pid + ".prob"), os.path.join(d, pid + ".brrank"))


# ============================================================================
# ConCavity glue: PrepConCav.c, MapConCavity.c, rank2per (Rank2Per.c), InClassify.java
# ============================================================================
ONE2THREE = {"R": "ARG", "Q": "GLN", "F": "PHE", "Y": "TYR", "W": "TRP", "K": "LYS", "G": "GLY",
             "A": "ALA", "H": "HIS", "S": "SER", "P": "PRO", "E": "GLU", "D": "ASP", "T": "THR",
             "C": "CYS", "M": "MET", "L": "LEU", "N": "ASN", "I": "ILE", "V": "VAL"}


def prep_concav(scores_path):
    """PrepConCav.c: ConCavity residue scores -> 'score  RES  pos' (score as C float)."""
    out = []
    for s in open(scores_path):
        if s.startswith("#") or len(s) < 3:
            continue
        t = s.split()
        if len(t) < 3:
            continue
        r3 = ONE2THREE.get(t[1])
        if r3:
            out.append((f32(jfloat(t[2])), r3, int(t[0])))
    return out


def map_concavity(concav, map_path):
    """MapConCavity.c: the i-th ConCavity residue takes the i-th .map line's residue
    number (column 3). Positional, exactly like the C code."""
    mp = [l.split() for l in open(map_path) if l.strip()]
    if len(mp) != len(concav):
        raise SystemExit("ERROR; ConCavity Numbers Mismatch (%d ConCavity residues, %d in "
                         ".map)" % (len(concav), len(mp)))
    return ["%.18f\t%s\t%d\n" % (sc, r3, int(m[2])) for (sc, r3, _), m in zip(concav, mp)]


def rank2per(rank_path, pid, out_path):
    """Rank2Per.c: rank -> percentile (REAL*4 arithmetic), clamped to [0.01, 0.99]."""
    rows = []
    for s in open(rank_path):
        t = s.split()
        if len(t) >= 3:
            rows.append((t[1], int(t[2])))
    n = len(rows) + 1
    with open(out_path, "w") as fh:
        for k, (res, rid) in enumerate(rows, start=1):
            r = np.float32(np.float32(n - k) / np.float32(n + 1))
            p = np.float32(np.float32(r * np.float32(100.0)) / np.float32(100.0))
            if 0.009 >= float(p):
                fh.write("-1 0.01 1.0\t1.0\t1.0\t%d\t%s\t%s\n" % (rid, res, pid))
            else:
                if float(p) >= 0.99:
                    p = np.float32(0.99)
                fh.write("-1 %1.2f 1.0\t1.0\t1.0\t%d\t%s\t%s\n" % (float(p), rid, res, pid))


def run_concavity(pid, d, exe):
    """`concavity PDBID.pdb PDBID` (Capra et al. 2009, GPL) -> PDBID*.scores"""
    import glob
    import subprocess
    subprocess.run([exe, pid + ".pdb", pid], cwd=d, check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    found = sorted(glob.glob(os.path.join(d, pid + "*.scores")))
    if not found:
        raise SystemExit("ERROR: ConCavity wrote no %s*.scores" % pid)
    return found


def concavity_branch(pid, d, tables, exe, keep=False):
    scores = run_concavity(pid, d, exe)
    concav = prep_concav(scores[0])                         # ConCavity.sh: first match
    with open(os.path.join(d, pid + ".concavmap"), "w") as fh:
        fh.writelines(map_concavity(concav, os.path.join(d, pid + ".map")))
    concav_from_map(pid, d, tables)
    if not keep:
        import glob
        for pat in ("*residue.pdb", "*.scores", "*.pml", "*.dx"):
            for f in glob.glob(os.path.join(d, pid + pat)):
                os.remove(f)


def concav_from_map(pid, d, tables):
    """From PDBID.concavmap on: ranks, percentiles, ConCav_table probabilities."""
    P = lambda ext: os.path.join(d, pid + ext)
    sort_nr(P(".concavmap"), P(".conrawrank"))
    rank2per(P(".conrawrank"), pid, P(".int"))
    with open(P(".pint"), "w") as fh:
        fh.writelines(classify_lines(P(".int"), os.path.join(tables, "ConCav_table.txt")))
    sortresults(P(".pint"), P(".prob"))
    sort_nr(P(".prob"), P(".concavpoolrank"))
    for ext in (".prob", ".pint", ".int"):
        os.remove(P(ext))


# ============================================================================
# combine (combinecheckRES.c, from its machine code): product of two rankings
# ============================================================================
def combine(f1, f2, out_path):
    """For every line of f1, the lines of f2 with the same residue number AND name:
    print p1*p2 (REAL*4 product) as %1.18f. A missing input gives an empty output
    (the C program crashes on a NULL FILE; the shell redirect leaves an empty file)."""
    def rows(p):
        if not os.path.exists(p):
            return None
        out = []
        for s in open(p):
            t = s.split()
            if len(t) >= 4:
                out.append((np.float32(jfloat(t[0])), int(t[1]), t[2], t[3]))
        return out
    a, b = rows(f1), rows(f2)
    with open(out_path, "w") as fh:
        if a is None or b is None:
            return
        for p1, i1, r1, n1 in a:
            for p2, i2, r2, _ in b:
                if i1 == i2 and r1 == r2:
                    fh.write("%1.18f\t%d\t%s\t%s\n" % (float(np.float32(p2 * p1)), i1, r1, n1))


# ============================================================================
# driver (newPOOLTIC.sh)
# ============================================================================
def m4_branch(pid, d, tables):
    make_mean(pid, d)
    make_idx(pid, d)
    combine_feature(pid, d, "idx4", "idx4_NI", pid + ".om4", pid + "_NI.om4")
    classify(pid, d, pid + ".om4", pid + "_NI.om4",
             os.path.join(tables, "M45_table.txt"), os.path.join(tables, "M45NI_table.txt"),
             pid + ".pm4")
    sortresults(os.path.join(d, pid + ".pm4"), os.path.join(d, pid + ".prob"))
    sort_nr(os.path.join(d, pid + ".prob"), os.path.join(d, pid + ".m4rank"))


_CC_BIN = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                       "third_party", "concavity", "bin")
# ConCavity's makefile puts the executable in bin/<uname -m>: x86_64 on Linux,
# arm64 on an Apple Silicon Mac. Look for this machine's build first.
BUNDLED_CONCAVITY = [os.path.join(_CC_BIN, platform.machine(), "concavity"),
                     os.path.join(_CC_BIN, "x86_64", "concavity")]


def find_concavity(given=None, run_dir="."):
    """ConCavity executable, in this order:
       1. --concavity PATH            (must exist, else stop)
       2. ./concavity in the folder where POOL runs
       3. the copy bundled with this repo: third_party/concavity/bin/<arch>/concavity
       4. `concavity` on PATH
    Always returned as an absolute path (ConCavity runs inside the protein folder)."""
    import shutil
    ok = lambda p: os.path.isfile(p) and os.access(p, os.X_OK)
    if given:
        p = os.path.abspath(os.path.expanduser(given))
        if not ok(p):
            raise SystemExit("ERROR: --concavity %s is not an executable file" % p)
        return p, "--concavity"
    cand = [(os.path.join(os.path.abspath(run_dir), "concavity"), "run folder")]
    cand += [(p, "bundled") for p in BUNDLED_CONCAVITY]
    for p, how in cand:
        if ok(p):
            return p, how
    p = shutil.which("concavity")
    return (os.path.abspath(p), "PATH") if p else (None, None)


def run_pool(pid, d=".", tables=None, concavity=None, keep=False, log=print):
    """newPOOLTIC.sh: ConCavity -> (INTREPID) -> buffer range -> M4 -> combinations."""
    import shutil
    tables = tables or os.path.join(os.path.dirname(os.path.abspath(__file__)), "pool_tables")
    P = lambda ext: os.path.join(d, pid + ext)
    for need in (".pdb", ".mom", ".s", ".map"):
        if not os.path.exists(P(need)):
            raise SystemExit("ERROR: %s not found (run run_thematics.py first)" % P(need))

    exe, how = find_concavity(concavity, d)
    if exe:
        log("POOL: ConCavity (%s: %s)" % (how, exe))
        try:
            concavity_branch(pid, d, tables, exe, keep)
        except (OSError, SystemExit, Exception) as e:
            if how == "--concavity":
                raise                              # the user asked for this one: stop
            log("POOL: WARNING ConCavity failed (%s); continuing with THEMATICS-only "
                "rankings. Build it with `make` in third_party/concavity or pass "
                "--concavity PATH." % e)
            for ext in (".concavmap", ".conrawrank", ".concavpoolrank", ".int", ".pint"):
                if os.path.exists(P(ext)):
                    os.remove(P(ext))
    else:
        log("POOL: ConCavity not found -> THEMATICS-only rankings (give --concavity PATH)")
    if os.path.exists(P(".csv")):
        log("POOL: WARNING %s.csv found, but the INTREPID branch is not ported yet; skipped" % pid)
    log("POOL: buffer range")
    buffer_branch(pid, d, tables)
    log("POOL: M4")
    m4_branch(pid, d, tables)

    combine(P(".m4rank"), P(".brrank"), P(".bm4rank"))
    combine(P(".bm4rank"), P(".intrank"), P(".ibm4"))
    combine(P(".ibm4"), P(".concavpoolrank"), P(".TIC"))
    combine(P(".bm4rank"), P(".concavpoolrank"), P(".tc"))
    for src, dst in ((".TIC", ".TICranks"), (".ibm4", ".ibm4ranks"),
                     (".bm4rank", ".bm4ranks"), (".tc", ".tcranks")):
        sort_nr(P(src), P(dst))
        os.remove(P(src))
    log("\n  Only THEMATICS                    = %s.bm4ranks" % pid)
    log("  THEMATICS + INTREPID              = %s.ibm4ranks" % pid)
    log("  THEMATICS + ConCavity             = %s.tcranks" % pid)
    log("  THEMATICS + INTREPID + ConCavity  = %s.TICranks" % pid)


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description="POOL (Python port of newPOOLTIC.sh)")
    ap.add_argument("pdbid", help="protein id; PDBID.pdb .mom .s .map must be in the folder")
    ap.add_argument("--tables", default=None,
                    help="folder with M45_table.txt, BR5_table.txt, ConCav_table.txt, ... "
                         "(default: pool_tables next to this script)")
    ap.add_argument("--concavity", default=None,
                    help="path to the ConCavity executable (default: 'concavity' on PATH; "
                         "if none, the ConCavity rankings are skipped)")
    ap.add_argument("--keep", action="store_true", help="keep ConCavity's raw output files")
    a = ap.parse_args(argv)
    run_pool(a.pdbid, ".", a.tables, a.concavity, a.keep)


if __name__ == "__main__":
    main()
