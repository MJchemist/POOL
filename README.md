# POOL

An open-source Python implementation of the **THEMATICS + POOL** pipeline for predicting
catalytic and functionally important residues in protein structures (Ondrechen group,
Northeastern University).

The original pipeline depended on TINKER, UHBD, compiled Fortran/C utilities and Java
programs. This version replaces all of them with Python, using **APBS** for the
electrostatics and, optionally, **OpenMM** for TINKER-style hydrogen relaxation and
**ConCavity** for pocket information.

```
raw PDB ──► run_thematics.py ──► PDBID.mom, .s, .pka, ... ──► pool.py ──► PDBID.bm4ranks
                                                                       └─► PDBID.tcranks (+ConCavity)
```

---

## Requirements (Linux)

| | needed for | install |
|---|---|---|
| Python ≥ 3.9 + numpy | everything | conda / pip |
| [APBS](https://www.poissonboltzmann.org/) (`apbs` on `PATH`) | electrostatics (step 2) | `conda install -c conda-forge apbs` |
| [OpenMM](https://openmm.org/) | optional `--relax-h` | `conda install -c conda-forge openmm` |
| [ConCavity](https://compbio.cs.princeton.edu/concavity/) (Capra et al. 2009, GPL-3.0) | optional ConCavity rankings | **bundled** in `third_party/concavity/` (see below) |

The quickest setup:

```bash
git clone https://github.com/MJchemist/POOL.git
cd POOL
conda env create -f environment.yml
conda activate thematics-pool
```

No Java, TINKER, UHBD or lab-specific binaries are needed.

### ConCavity

ConCavity is included (source, `COPYING`, and a prebuilt x86-64 Linux binary in
`third_party/concavity/bin/x86_64/concavity`). `pool.py` finds it by itself, in this order:

1. `--concavity PATH`
2. a `concavity` executable in the folder where you run POOL
3. the bundled `third_party/concavity/bin/<arch>/concavity` (`x86_64` is shipped
   prebuilt; `arm64` appears if you build it yourself on an Apple Silicon Mac)
4. `concavity` on your `PATH`

The prebuilt binary needs the system OpenGL libraries `libGL.so.1` and `libGLU.so.1`
(present on most Linux desktops; on minimal servers install e.g. `libgl1 libglu1-mesa` on
Debian/Ubuntu or `mesa-libGL mesa-libGLU` on RHEL/Rocky). If it still does not run,
rebuild it (needs a C++ compiler and the OpenGL/GLU/freeglut development packages, e.g.
`libglu1-mesa-dev freeglut3-dev`):

```bash
cd third_party/concavity && make
```

Without a working ConCavity, POOL still runs and writes the THEMATICS-only ranking.

**Windows:** the prebuilt binary is a Linux (x86-64) program and does not run on Windows.
Run the whole pipeline inside WSL (Windows Subsystem for Linux), where it works as on
Linux (install `libgl1 libglu1-mesa` with `apt`). Without ConCavity, POOL still writes the
THEMATICS ranking (`PDBID.bm4ranks`) but leaves `PDBID.tcranks` empty.

**Mac:** the prebuilt Linux binary does not run, but the included source builds on macOS.
You need the Xcode command line tools (`xcode-select --install`); GLUT and OpenGL come
with the system. One extra flag is needed, because the 2009 code uses narrowing
initialisers that Clang rejects by default:

```bash
cd third_party/concavity
make opt USER_CFLAGS="-Wno-c++11-narrowing"
```

This writes `third_party/concavity/bin/arm64/concavity` (or `bin/x86_64/` on an Intel Mac),
which `pool.py` then picks up on its own. Takes a couple of minutes and prints a lot of
warnings; what matters is that the last line links the executable.

The macOS build was checked against 1CEZ: `bm4ranks`, `ibm4ranks` and `TICranks` come out
identical to the Linux run, and `tcranks` has the same top 100 in the same order. A few
positions further down the list swap places, because the raw ConCavity scores differ in
the fourth decimal between the two builds.

---

## Quick start (example: 1CEZ)

Step-by-step instructions are also in `instruction.txt` / `instruction.pdf`.

```bash
cd examples/1cez
python3 ../../run_thematics.py --pdb 1cez.pdb --nproc 8
python3 ../../pool.py 1cez                       # uses the bundled ConCavity
```

Results:

| file | ranking |
|---|---|
| `1cez.bm4ranks` | THEMATICS only (buffer range + M4) |
| `1cez.tcranks` | THEMATICS + ConCavity (empty if ConCavity is unavailable) |
| `1cez.ibm4ranks`, `1cez.TICranks` | with INTREPID (not ported yet; empty) |

Each line: `probability  residue-number  residue  PDBID`, highest first.

The electrostatics step (two APBS solves per titratable site) dominates the run time;
on a cluster run it inside a batch job and set `--nproc` to the number of cores.

---

## How residues are prepared

`prep_thematics.py` (run automatically as the first step of `run_thematics.py`) follows the
original THEMATICS protocol:

* **Titratable sites:** Lys, Arg, His, Asp, Glu, Tyr, free Cys, and the N- and C-termini.
* **Disulfide-bonded cysteines are not titrated.** Cys residues in a disulfide bond (named
  `CSS`) have no SH proton, so, as in the original pipeline, only free Cys (`CYS`) are
  titratable sites. Disulfides are detected from the structure (S–S distance).
* **Missing C-terminal oxygen is added.** Crystal structures often lack the C-terminal `OXT`
  atom; it is built in the carboxylate plane (as TINKER did), so the C-terminus is complete.
* **Terminal His removed:** a His at either end of the chain is removed, as in the original
  protocol.
* Heavy atoms are otherwise kept exactly as in the input PDB; hydrogens are added.

## What each step does

### `run_thematics.py` — THEMATICS (replaces makeinput + TINKER hbuild + `pkaS-dosbs.csh`)

| step | script | output |
|---|---|---|
| prep | `prep_thematics.py` | `pkaSH.pdb`, `sitesinpr.pdb`, `PDBID.map` — heavy atoms kept exactly as in the input (a missing C-terminal OXT is added), disulfide-bonded Cys (CSS) not titrated, united-atom hydrogens built (optionally relaxed with OpenMM/OPLS-UA, `--relax-h`) |
| apbs | `apbs_pool.py` | `pkaS-potentials` — site–site interactions and self terms from APBS (protein dielectric 20, 150 mM, 293 K) |
| hybrid | `hybrid.py` | `hybrid.out` — titration curves, hybrid (cluster + mean-field) method, pH −15…30 |
| chart | `hyb2chart.py` | `hybrid.chart` |
| tables | `maketable.py`, `stats.py` | `PDBID.pka .mom .s .ioniz.list .hybrid.der .hybrid.exc .quan .M3/.M4.stat ...` |

Restart from a later step with `--from STEP` (e.g. `--from hybrid`). Other options:
`--relax-h`, `--pdie`, `--ph START STOP STEP`, `--params`, `--nproc`.

### `pool.py` — POOL (replaces `newPOOLTIC.sh`, `ConCavity.sh` and the Java classifiers)

Buffer-range and M4 features (and ConCavity scores, if available) are converted to
probabilities with the trained tables in `pool_tables/` and combined into rankings.
Options: `--concavity PATH`, `--tables DIR`, `--keep`.

### Many structures: `multi_pool.py`

Put the `.pdb` files in one folder and run, from that folder:

```bash
python3 /path/to/POOL/multi_pool.py --jobs 4 --nproc 8
```

Each `XXXX.pdb` gets its own folder `XXXX/` (the original file is copied, not moved),
and `run_thematics.py` + `pool.py` run inside it; `--jobs` proteins run at once, each
using `--nproc` APBS processes (about jobs × nproc cores in total). Logs go to
`XXXX/run.log`; a summary of finished/failed proteins is printed at the end.
Also: `--concavity PATH`, `--relax-h`, `--pdie`, `--ph`, `--from STEP`, `--skip-done`
(skip proteins that already have `XXXX.bm4ranks`, to resume an interrupted batch).

### Helpers

* `make_map.py` — residue map, only for runs made with `prep_thematics.py --keep-numbering`.

---

## Fidelity to the original pipeline

Each stage was ported from the original programs (sources where available, otherwise
the compiled binaries) and checked file-by-file on 1CEZ:

* `hybrid.py`, `hyb2chart.py`, `maketable.py`, `stats.py`: byte-identical to UHBD's
  `my_hybrid`, `hyb2chart`, `MakeTable`, `Stats` (given the same `pkaS-potentials`).
* `pool.py`: every intermediate and final ranking byte-identical to the Java/C POOL
  (including original quirks such as CA-based distances in the NI and buffer-range
  indices, Java number formatting and `sort -nr` tie order under `en_US.UTF-8`).
* `prep_thematics.py`: identical site list, residue map and heavy atoms to the TINKER
  route; hydrogen positions agree to ~0.05 Å (fixed) / ~0.15 Å (rotatable, with
  `--relax-h`); TINKER's dynamics is stochastic, so exact hydrogens are not reproducible.
* `apbs_pool.py`: APBS instead of UHBD. Site–site interactions agree with UHBD to ~1 %;
  self terms follow UHBD's definition (Born + background) but are sensitive to the
  different grids/surfaces, so pKa values and rankings can differ somewhat from UHBD runs.

Known limitations: INTREPID is not ported; the ConCavity mapping assumes a single chain
(as in the original); multi-chain structures with repeated residue numbers are not
supported by the residue labelling (`make_map.py` warns).

---

## Author

Masoud Keramati, Ondrechen Research Group, Northeastern University.

## Citing

If you use POOL, or results obtained with it, in your work, please cite:

1. Tong W, Wei Y, Murga LF, Ondrechen MJ, Williams RJ. Partial order optimum likelihood
   (POOL): maximum likelihood prediction of protein active site residues using 3D structure
   and sequence properties. *PLoS Comput. Biol.* 2009; 5(1): e1000266.
   https://doi.org/10.1371/journal.pcbi.1000266
2. Keramati M, Ruffner LA, Begay SC, Beuning PJ, Ondrechen MJ. Distal residues contribute to
   enzymatic catalysis in human phosphoglucose isomerase through modulation of dynamics and
   electrostatics. *J. Chem. Phys.* 2025; 163(1): 015101. https://doi.org/10.1063/5.0274141
3. Somarowthu S, Brodkin HR, D'Aquino JA, Ringe D, Ondrechen MJ, Beuning PJ. A tale of two
   isomerases: compact versus extended active sites in ketosteroid isomerase and
   phosphoglucose isomerase. *Biochemistry* 2011; 50(43): 9283–9295.
   https://doi.org/10.1021/bi201089v

This pipeline also uses these programs; please cite them too:

* APBS: Jurrus et al., *Protein Science* 27, 112 (2018)
* ConCavity (if used): Capra, Laskowski, Thornton, Singh & Funkhouser, *PLoS Comput. Biol.*
  5, e1000585 (2009)

## License

The code in this repository is MIT — see [`LICENSE`](LICENSE).

`third_party/concavity/` is ConCavity by Capra et al., under its own license, the GNU
GPL v3 (see `third_party/concavity/COPYING`). It is a separate program that `pool.py` runs
as an external executable; it is not linked into this code. Two lines of
`apps/concavity/concavity.C` were changed so that it compiles with Clang and so that the
per-residue `.scores` file carries PDB residue numbers rather than a 1..N index, which is
what POOL's mapping step expects (the Linux binary shipped here already behaves this way).
