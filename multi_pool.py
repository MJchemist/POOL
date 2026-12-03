#!/usr/bin/env python3
# Author: Masoud Keramati
# Ondrechen Research Group, Northeastern University
# License: MIT
"""
multi_pool.py -- run THEMATICS + POOL on every .pdb file in the current folder.

    python3 multi_pool.py [--jobs J] [--nproc N] [options]

For each XXXX.pdb in the current folder:
    1. make the folder XXXX/ and copy XXXX.pdb into it (the original is not moved)
    2. run run_thematics.py --pdb XXXX.pdb   inside XXXX/
    3. run pool.py XXXX                      inside XXXX/
Proteins run in parallel, J at a time; each protein's APBS step uses N processes,
so the run uses about J x N cores. Each protein's output goes to XXXX/run.log.
At the end a summary lists which proteins finished and which failed.

This script only calls the existing run_thematics.py and pool.py (expected next to
this file); it does not change what they compute.
"""
import argparse
import concurrent.futures
import glob
import os
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
# PDB files the pipeline itself writes; never treat them as inputs
GENERATED = {"pkash.pdb", "sitesinpr.pdb", "pkas-sitesinpr.pdb"}


def find_pdbs(folder):
    out = []
    for p in sorted(glob.glob(os.path.join(folder, "*.pdb"))):
        name = os.path.basename(p)
        if name.lower() in GENERATED or name.lower().endswith(".pkas-sitesinpr.pdb"):
            continue
        out.append(p)
    return out


def run_one(pdb, a):
    """THEMATICS + POOL for one structure in its own folder. Returns (id, ok, msg, secs)."""
    pid = os.path.splitext(os.path.basename(pdb))[0]
    work = os.path.abspath(pid)
    os.makedirs(work, exist_ok=True)
    target = os.path.join(work, pid + ".pdb")
    if not os.path.exists(target):
        shutil.copyfile(pdb, target)
    if a.skip_done and os.path.exists(os.path.join(work, pid + ".bm4ranks")):
        return pid, True, "skipped (already has %s.bm4ranks)" % pid, 0.0

    py = sys.executable
    thematics = [py, os.path.join(HERE, "run_thematics.py"), "--pdb", pid + ".pdb",
                 "--nproc", str(a.nproc)]
    if a.relax_h:
        thematics.append("--relax-h")
    if a.pdie is not None:
        thematics += ["--pdie", str(a.pdie)]
    if a.ph:
        thematics += ["--ph"] + a.ph
    if a.start:
        thematics += ["--from", a.start]
    pool = [py, os.path.join(HERE, "pool.py"), pid]
    if a.concavity:
        pool += ["--concavity", a.concavity]

    t0 = time.time()
    with open(os.path.join(work, "run.log"), "a") as log:
        log.write("\n===== %s  %s\n" % (pid, time.strftime("%Y-%m-%d %H:%M:%S")))
        for name, cmd in (("THEMATICS", thematics), ("POOL", pool)):
            log.write("+ %s\n" % " ".join(cmd)); log.flush()
            r = subprocess.run(cmd, cwd=work, stdout=log, stderr=subprocess.STDOUT)
            if r.returncode != 0:
                return pid, False, "%s failed (exit %d) -- see %s/run.log" % (name, r.returncode, pid), time.time() - t0
    return pid, True, "done", time.time() - t0


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--jobs", type=int, default=None,
                    help="proteins run at the same time (default: cores // --nproc, at least 1)")
    ap.add_argument("--nproc", type=int, default=4,
                    help="APBS processes per protein (passed to run_thematics.py; default 4)")
    ap.add_argument("--concavity", default=None, help="ConCavity executable for pool.py")
    ap.add_argument("--relax-h", action="store_true", help="run_thematics.py --relax-h (OpenMM)")
    ap.add_argument("--pdie", type=float, default=None, help="protein dielectric for APBS")
    ap.add_argument("--ph", nargs=3, default=None, metavar=("START", "STOP", "STEP"),
                    help="titration range (default -15 30 0.2)")
    ap.add_argument("--from", dest="start", default=None,
                    help="restart run_thematics.py at this step in every folder")
    ap.add_argument("--skip-done", action="store_true",
                    help="skip proteins whose folder already has XXXX.bm4ranks")
    a = ap.parse_args()
    if not a.concavity and os.path.isfile("concavity"):
        a.concavity = "concavity"   # ./concavity next to the PDB files (pool.py would not see it)
    # (otherwise pool.py itself finds the copy bundled in third_party/ or one on PATH)
    if a.concavity:      # each pool.py runs inside its protein folder: pass an absolute path
        a.concavity = os.path.abspath(os.path.expanduser(a.concavity))
        if not (os.path.isfile(a.concavity) and os.access(a.concavity, os.X_OK)):
            sys.exit("ERROR: --concavity %s is not an executable file" % a.concavity)

    pdbs = find_pdbs(".")
    if not pdbs:
        sys.exit("No .pdb files in %s" % os.getcwd())
    cores = os.cpu_count() or 1
    jobs = a.jobs or max(1, cores // max(1, a.nproc))
    jobs = min(jobs, len(pdbs))
    print("multi_pool: %d structure(s): %s" % (len(pdbs), ", ".join(os.path.basename(p) for p in pdbs)))
    print("multi_pool: %d at a time x %d APBS processes each (%d cores available)\n"
          % (jobs, a.nproc, cores), flush=True)

    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=jobs) as ex:
        futs = {ex.submit(run_one, p, a): p for p in pdbs}
        for f in concurrent.futures.as_completed(futs):
            try:
                pid, ok, msg, secs = f.result()
            except Exception as e:                      # unexpected error in the wrapper
                pid = os.path.splitext(os.path.basename(futs[f]))[0]
                ok, msg, secs = False, "error: %s" % e, 0.0
            results.append((pid, ok, msg))
            print("  %-12s %-4s %s%s" % (pid, "OK" if ok else "FAIL", msg,
                                         ("  (%.0f min)" % (secs / 60)) if secs else ""), flush=True)

    bad = [r for r in results if not r[1]]
    print("\nmulti_pool: %d finished, %d failed" % (len(results) - len(bad), len(bad)))
    for pid, ok, _ in sorted(results):
        if ok:
            print("  %s/%s.bm4ranks" % (pid, pid))
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
