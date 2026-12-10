# PyFFA–OPALX KV–Gaussian benchmark

This directory supports a complete new tracking run from frozen inputs and a
separate quick plot of archived results. Run commands **from this directory**
after cloning the complete PyFFA repository. The core code is imported from
`../src` and `../examples`; no personal HPC installation is used.

This is a directly generated standard distribution, not the injection-painted
historical beam in Fig.6(a). It does not reproduce the published FFT statistic
2.7417 by replacing it with a different initial state or tune definition.

## Conditions

| Parameter | Value |
|---|---|
| Proton kinetic energy | 300 MeV |
| Total protons / macroparticles | 2.08e13 / 200000 |
| Geometric rms emittance per plane | 50,70,90 mm mrad; no extra factor of pi |
| Transverse distribution | 4D KV shell about energy-dependent SEO; zero-current Twiss matched |
| Longitudinal distribution | 2D Gaussian in injection time and energy; normalized-radius4 truncation |
| Parent sigma_s / sigma_E | 1.5 m /0.562875148 MeV |
| Seed | 20261207; saved ASCII files are authoritative |
| Injection | One full-intensity batch with the saved injection times; no painting |
| RF | Enabled; two50kV gaps,100kV total crest voltage; harmonic1,phase0deg |
| Longitudinal self-field | Disabled; transverse-field azimuthal rotation is retained |
| Tracker / timestep | Boris /0.02ns |
| SC grid / update | 128 longitudinal by128 by128 transverse; every20steps |
| Longitudinal grid | largest_gap_h1,4+120+4,core fraction0.995 |
| Recording | 25000 evenly spaced saved IDs; crossings0..100 at30deg |

The RF covariance is an approximate small-amplitude bucket match,not a full6D
self-consistent SC equilibrium. The initial table columns are r[m],radial
trajectory angle[rad],z[m],vertical angle[rad],azimuth[rad],kinetic energy[MeV],
injection time[ns],global ID. All particles cross the injection azimuth according
to their recorded times; this is not a simultaneous common-time spatial dump.
The generator converts SEO P_r/P to asin(P_r/P) before adding transverse angles.

## Environment

Use Python3.12 with NumPy,SciPy,Numba,mpi4py,pyFFTW and Matplotlib. A working
MPI implementation and FFTW/Python build environment are system dependencies.
The Python packages are listed in `requirements.txt`; actual run versions and
the MPI library are recorded in each `run_record.json`. No fixed machine-specific
environment activation path is shipped. Use one BLAS/OpenMP thread per MPI rank.

```bash
git clone https://github.com/acphymeow/PyFFA.git
cd PyFFA/benchmark_OPALX
python -m pip install -r requirements.txt
python prepare_inputs.py
python check_methods.py
```

`prepare_inputs.py` downloads individual files from the versioned GitHub input
release,not an archive. It verifies sizes and SHA256 values from
`inputs/manifest.json`. Existing mismatched files cause an error; they are not
silently replaced. All frozen field coefficients,optics and RF files are retained.
Large inputs and generated tracking files are excluded from ordinary Git history.

## Complete reproduction

Edit `EMITTANCE` in `settings.py` to50,70 or90. The default is70 and100turns.
No command-line parameters are needed by the Python scripts. The exact launch is:

```bash
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
mpirun -np 50 python run_track.py
python analyze_case.py
```

Repeat for all three emittances,then:

```bash
python theory.py
python compare.py
```

The optional `run_APG.submit` is a Slurm example. Environment overrides
`OPALX_EMITTANCE` and `OPALX_TURNS` are provided for batch orchestration only.
For a separate short smoke test,use `OPALX_TURNS=0.55` and
`OPALX_OUTPUT_SUBDIR=smoke`; it does not replace the100-turn reproduction.
Changing ranks can change floating-point reduction order; bitwise agreement is
not required. The wrapper only loads the saved initial sample on rank0,as
required by current main; the SC diagnostic collectives run on every rank.

Outputs go to `output/kv50`, `output/kv70`, `output/kv90`. A pre-existing case
directory causes an error to preserve previous results. The stop time includes
a0.35-reference-turn margin to complete all101crossings; tune extraction uses
only the100intervals between crossings0and100.

## Analysis and reference comparison

`analyze_case.py` retains original untapered FFT,Hann FFT,and equal-turn mean
phase advance. Its complex signal uses energy-dependent SEO subtraction and
bare-Twiss normalization. FFT uses mean subtraction,8x padding and parabolic
interpolation. The phase-increment branches are x[-0.5,0.5) and z[-0.75,0.25),
giving absolute tunes x[2.5,3.5) and z[2.25,3.25). The rotation average is
3+the arithmetic mean of100increments in cycles,with identical turn weights in
both planes. It is a different observable from the strongest Fourier line.

No theoretical-line prior or particle quality cut enters the estimates.
Near-origin and near-branch diagnostics and competing spectral content are
retained. `check_methods.py` checks known-frequency motion,branch crossing and
opposite-plane amplitude weighting; these are estimator checks,not proof of
stationary physical tunes. Coupling,reference-orbit choice and time variation
can affect finite-window rotation numbers.

Theory integrates the first-order KV defocusing using frozen zero-current
Twiss and peak longitudinal line density,including the2DGaussian truncation
factor. The PIC marker is one actual recorded particle minimizing Qx+Qz;
it is not a pair assembled from separate-plane extrema. No longitudinal cut is
used. All25000recorded IDs remain in the plot with common axes,bins and color
scale. The red dashed segment connects the rounded bare tune and theory point.

`reference_results` contains the prior a998c92 benchmark's first100crossings
only. Its tracking lasted400turns; later crossings are not used here. New main
runs have separately recorded source hashes and environments. Before examining
new results,we set distribution regression thresholds: median differences at
most0.01; allp01..p99quantile differences at most0.02; mean absolute quantile
difference at most0.01 in either plane. The comparison also reports differences
instead of asserting particle-by-particle equality or solver-accuracy bounds.

Quick plotting without tracking or input downloads:

```bash
python plot_reference.py
```

This uses saved tunes only and does not recompute spectra. Full reproduction
requires the complete workflow above. The archived paper's painted distribution,
late400-turn FFT window and minimum horizontal tune2.7417remain a distinct
historical result and are not relabeled as the new benchmark.

## Regenerating the initial distribution

After preparing inputs,run `python generate_initial.py`. It writes a separate
copy under `output/generated_initial` and an RF-only covariance/envelope check;
it never replaces the authoritative input files. Compare its particle hashes
and statistics with the manifest. Preserve saved inputs when library-dependent
last-digit generation differences occur. Frozen lattice and field-map inputs
are used directly; regenerated maps are not silently substituted.
