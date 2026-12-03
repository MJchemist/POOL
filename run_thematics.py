#!/usr/bin/env python3
# Author: Masoud Keramati
# Ondrechen Research Group, Northeastern University
# License: MIT
"""
run_thematics.py -- the whole THEMATICS stage in Python: no UHBD, no Tinker.

Replaces  makeinput + <id>.hbuild.csh + pkaS-dosbs.csh  (and the UHBD utilities it
called). Produces every file newPOOLTIC.sh / POOL reads.

    python3 run_thematics.py --pdb 1cez.pdb [--params pkaS.dat] [--nproc 32]

Steps (all scripts are expected next to this one):
  1 prep      prep_thematics.py  -> pkaSH.pdb, sitesinpr.pdb, <id>.map
  2 apbs      apbs_pool.py       -> pkaS-potentials           (needs APBS on PATH)
  3 hybrid    hybrid.py          -> hybrid.out                (pH -15 30 0.2)
  4 chart     hyb2chart.py       -> hybrid.chart
  5 rename    hybrid.out -> <id>.hybrid.out, hybrid.chart -> <id>.hybrid.chart,
              sitesinpr.pdb -> <id>.pkaS-sitesinpr.pdb (pkaS-sitesinpr.pdb kept too)
  6 tables    maketable.py <id>  -> <id>.pka .mom .s .ioniz.list .hybrid.der .hybrid.exc
              stats.py <id>      -> <id>.quan .M3.stat .M4.stat .M3/.M4.StDev.Q1
Then run POOL as before:   ./newPOOLTIC.sh <id>

Use --from STEP to restart at a step (files from the earlier steps must exist), e.g.
--from hybrid with an existing pkaS-potentials.
"""
import argparse
import os
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
STEPS = ["prep", "apbs", "hybrid", "chart", "rename", "tables"]


def run(cmd, stdin=None):
    print("+ " + " ".join(cmd), flush=True)
    t = time.time()
    r = subprocess.run(cmd, input=stdin, text=True)
    if r.returncode != 0:
        sys.exit("ERROR: step failed (exit %d): %s" % (r.returncode, " ".join(cmd)))
    print("  done in %.1f s" % (time.time() - t), flush=True)


def need(*files):
    missing = [f for f in files if not os.path.exists(f)]
    if missing:
        sys.exit("ERROR: missing %s (run the earlier steps first)" % ", ".join(missing))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--pdb", required=True, help="input structure, e.g. 1cez.pdb")
    ap.add_argument("--id", default=None, help="protein id used in file names "
                    "(default: --pdb name without extension)")
    ap.add_argument("--params", default="pkaS.dat",
                    help="charge/radius file (default: ./pkaS.dat, else <repo>/data/pkaS.dat)")
    ap.add_argument("--relax-h", action="store_true",
                    help="prep: Tinker-style OpenMM hydrogen relaxation (needs OpenMM)")
    ap.add_argument("--prm", default="oplsua_UHBD.prm",
                    help="--relax-h OPLS-UA file (default: ./oplsua_UHBD.prm, else <repo>/data/)")
    ap.add_argument("--nproc", type=int, default=1, help="apbs_pool.py parallel sites")
    ap.add_argument("--pdie", type=float, default=None, help="apbs_pool.py protein dielectric")
    ap.add_argument("--ph", nargs=3, default=["-15.0", "30.0", "0.2"],
                    metavar=("START", "STOP", "STEP"), help="titration range for hybrid.py")
    ap.add_argument("--from", dest="start", choices=STEPS, default="prep",
                    help="start at this step")
    a = ap.parse_args()
    # data files: use the given path, else the copy shipped in <repo>/data/
    for attr in ("params", "prm"):
        p = getattr(a, attr)
        if not os.path.exists(p) and os.path.exists(os.path.join(HERE, "data", p)):
            setattr(a, attr, os.path.join(HERE, "data", p))
    pid = a.id or os.path.splitext(os.path.basename(a.pdb))[0]
    py = sys.executable
    S = lambda name: os.path.join(HERE, name)
    todo = STEPS[STEPS.index(a.start):]
    print("THEMATICS (Python) for %s; steps: %s" % (pid, " ".join(todo)), flush=True)

    if "prep" in todo:
        need(a.pdb, a.params)
        cmd = [py, S("prep_thematics.py"), "--pdb", a.pdb, "--params", a.params,
               "--out-map", pid + ".map", "--strict"]
        if a.relax_h:
            cmd += ["--relax-h", "--prm", a.prm]
        run(cmd)

    if "apbs" in todo:
        need("pkaSH.pdb", "sitesinpr.pdb", a.params)
        cmd = [py, S("apbs_pool.py"), "--pdb", "pkaSH.pdb", "--params", a.params,
               "--sites", "sitesinpr.pdb", "--out", "pkaS-potentials", "--nproc", str(a.nproc)]
        if a.pdie is not None:
            cmd += ["--pdie", str(a.pdie)]
        run(cmd)

    if "hybrid" in todo:
        need("pkaS-potentials")
        run([py, S("hybrid.py")] + list(a.ph))

    if "chart" in todo:
        need("hybrid.out", "sitesinpr.pdb")
        shutil.copyfile("sitesinpr.pdb", "pkaS-sitesinpr.pdb")   # name hyb2chart reads
        run([py, S("hyb2chart.py"), "hybrid.out", "pkaS-sitesinpr.pdb", "hybrid.chart"])

    if "rename" in todo:
        need("hybrid.out", "hybrid.chart", "pkaS-sitesinpr.pdb")
        os.replace("hybrid.out", pid + ".hybrid.out")
        os.replace("hybrid.chart", pid + ".hybrid.chart")
        shutil.copyfile("pkaS-sitesinpr.pdb", pid + ".pkaS-sitesinpr.pdb")
        print("+ renamed hybrid.out/.chart -> %s.hybrid.out/.chart; site list -> "
              "%s.pkaS-sitesinpr.pdb" % (pid, pid), flush=True)

    if "tables" in todo:
        need(pid + ".hybrid.out", pid + ".map", pid + ".pkaS-sitesinpr.pdb")
        run([py, S("maketable.py"), pid])
        run([py, S("stats.py"), pid])

    print("\nTHEMATICS files ready for POOL:  ./newPOOLTIC.sh %s" % pid, flush=True)


if __name__ == "__main__":
    main()
