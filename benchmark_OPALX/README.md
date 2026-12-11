# PyFFA–OPALX benchmark: generate and run on the computing host

Clone the complete repository, then run everything from this directory. Only
source, compact generation recipes and a small statistical acceptance summary
are versioned. No field map, particle file or raw simulation output is downloaded
or published. All generated data stays in the Git-ignored `output/` directory.

## Physical case

The benchmark uses a directly generated transverse 4D KV shell and a longitudinal
2D Gaussian in injection time and energy, rather than the injection-painted
historical beam in Fig. 6(a).

| Setting | Value |
|---|---|
| Kinetic energy | 300 MeV protons |
| Macroparticles / total protons | 200,000 / 2.08e13 |
| Geometric rms emittance per plane | 50, 70, 90 mm mrad; no extra factor of pi |
| Transverse matching | Energy-dependent closed orbit and zero-current Twiss |
| Longitudinal parent sigma_s | 1.5 m |
| Longitudinal energy spread | Calculated from the generated SEO and linear two-gap RF covariance |
| Longitudinal truncation / seed | Normalized radius 4 / 20261207 |
| RF | Two 50 kV gaps, 100 kV total crest voltage, harmonic 1, phase 0 |
| Longitudinal self-field | Disabled; transverse-field azimuthal rotation retained |
| Tracker / timestep | Boris / 0.02 ns |
| SC grid / update | 128 longitudinal by 128 by 128 transverse / every 20 steps |
| Slice method | largest_gap_h1, 4+120+4, core fraction 0.995 |
| Records | 25,000 IDs, 101 crossings spanning the first 100 turns |

All particle input columns and units are stated in the generated ASCII header.
The eight columns are radius [m], radial trajectory angle [rad], vertical
position [m], vertical trajectory angle [rad], azimuth [rad], kinetic energy
[MeV], injection time [ns], and global particle ID. The header names `pr` and
`pz` denote trajectory angles in this input format.
They describe arrival at the injection azimuth with finite injection times,
not a simultaneous spatial bunch snapshot. SEO P_r/P is converted with asin
before adding the transverse trajectory angle. RF covariance matching is a
small-amplitude approximation, not a self-consistent 6D SC equilibrium.

## Build the input data remotely

Use Python 3.12, a working MPI implementation, and the packages in
`requirements.txt`. An MPI/FFTW build environment may be needed when installing
mpi4py and pyFFTW. Activate the site's own environment before these commands:

```bash
git clone https://github.com/acphymeow/PyFFA.git
cd PyFFA/benchmark_OPALX
python -m pip install -r requirements.txt
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
python prepare_inputs.py
python check_methods.py
```

`prepare_inputs.py` runs the repository's actual magnetic-map generator,
MPI closed-orbit/Twiss solver, RF-map generator, and fixed-seed particle generator.
The physical lattice, mesh, orbit-energy scan and RF settings are explicit in
`recipes/`; runtime paths are derived from this directory. The core modules come
from `../src` and `../examples`.

Generated data goes to `output/inputs`. Each successful generation stage is
recorded in `generation_progress.json`, with separate logs. The final manifest
records sizes, SHA256 values, recipe hash and source commit. Re-running the
preparation verifies an existing complete build; it does not silently replace
inputs from a different recipe. Preserve an old output directory before changing
the recipe. Generated maps are native PyFFA files; no additional archive is made.

The default SEO parallelism is four ranks, configurable in `settings.py`.
For a scheduled multi-core node, `OPALX_SEO_RANKS=17` selects one rank for each
energy in the 280–600 MeV, 20 MeV scan. Do not invoke the outer preparation script
under mpirun: it launches MPI only for the SEO stage. Magnetic-map generation
uses the core generator's eight worker processes.
Generation subprocesses use one Numba thread per process to avoid nested thread
pools inside the MPI SEO solver.

## Track and analyze

Edit `EMITTANCE` in `settings.py` to 50, 70 or 90; the default is 70. No Python
command-line parameters are needed. The exact tracking command is:

```bash
mpirun -np 50 python run_track.py
python analyze_case.py
```

Repeat for all three cases, then calculate theory and plot:

```bash
python theory.py
python compare.py
```

The optional Slurm example is `run_APG.submit`. Batch jobs can set
`OPALX_EMITTANCE`, `OPALX_TURNS`, and `OPALX_OUTPUT_SUBDIR`. A separate short smoke
test can use 0.55 turns and subdirectory `smoke`; it is not a substitute for the
100-turn benchmark. An existing case directory causes an error to preserve data.

`run_track.py` reads the generated initial sample only on rank 0, matching current
main's initialization interface. It records actual core import paths, source
hashes, versions, MPI size, configuration and input manifest. The SC diagnostics
check finite fields and exactly zero local longitudinal Es. Other ranks receive
the initial particles through the production MPI distribution.

Only crossings 0 through 100 enter tune extraction. Stop and recording margins
allow complete detector-buffer writing. `analyze_case.py` checks recorded IDs,
finite 101-point trajectories and full saved bunch snapshots. Its CSV retains
original FFT, Hann FFT and mean-phase tunes, plus phase/spectrum diagnostics;
it does not filter particles.

## Meaning of the footprint

The main plot is the arithmetic average of 100 per-turn phase increments, using
identical turn weights in both planes. The normalized complex coordinates use
energy-dependent SEO subtraction and bare Twiss. Increment branches are
x[-0.5,0.5), z[-0.75,0.25), corresponding to the existing absolute-tune choices.
The FFT alternatives use mean subtraction, eightfold padding and parabolic
interpolation. Rotation averages and strongest Fourier lines are different
observables for modulated or multi-mode motion. No theoretical-diagonal prior
is used to choose tunes or particles.

The plot retains all 25,000 recorded IDs with common axis limits, bins and color
scale. Its PIC marker is one actual particle minimizing Qx+Qz. The theory marker
is the first-order KV estimate at peak longitudinal line density, integrated
with the newly generated Twiss. A red dashed segment connects theory to the
rounded bare tune. This does not relabel the published historical FFT minimum
2.7417 as a new 100-turn result.

`baseline_summary.json` contains only small median/quantile acceptance values
from the prior a998c92 first-100-turn analysis, not trajectories or field data.
`compare.py` reports new-minus-baseline changes and checks predeclared limits:
median differences <=0.01, p01–p99 quantile differences <=0.02, and mean absolute
quantile difference <=0.01 in each plane. These distribution regression criteria
are not physical solver-accuracy bounds. Regenerating input maps and optics is
explicitly distinguished from replaying the previous frozen inputs.

All large inputs, raw output, graphs and tables are generated on the computing
host and remain outside Git history. Full tracking is computationally expensive;
the parameter set is not silently reduced for a laptop demonstration.

## Completed HPC reproduction (2026-12-11)

Checkout `6c1ead9ce56114527c302cb152a472463fc6166e` generated all numerical
inputs on the computing host (job 782077). A 200,000-particle, 50-rank short
test passed (782078), followed by three completed 100-turn runs and trajectory
analyses (782079_0/1/2), taking 4:56:27, 4:58:12 and 5:00:01 respectively.
Each case retained 200,000 particles at the final log record and passed checks
on all 25,000 recorded trajectories with 101 crossings. Saved bunch snapshots
were finite and complete; sampled local longitudinal SC fields were zero.

The automatically generated footprint comparison (782081) passed all declared
distribution regression criteria. Across all cases and both planes, the
largest median change from the earlier reference was 0.000489 and the largest
p01--p99 quantile change was 0.001348. All points lie inside the common plot
limits. This is a statistical reproduction using regenerated optics, rather
than a bitwise replay of the archived trajectories.

| Geometric rms emittance [mm mrad] | PIC Qx | PIC Qz | Initial theory Qx | Initial theory Qz |
|---|---:|---:|---:|---:|
| 50 | 2.74594 | 2.31860 | 2.75383 | 2.30443 |
| 70 | 2.88668 | 2.44648 | 2.89074 | 2.44974 |
| 90 | 2.96329 | 2.52895 | 2.96680 | 2.53046 |

PIC values use the actual particle minimizing Qx+Qz in the recorded sample,
with the first-100-turn mean-phase estimator described above. They are not
independent minima in each plane. Large numerical inputs, tracks and generated
figures remain on the computing host, outside Git history.
