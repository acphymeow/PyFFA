# PyFFA–OPALX: reproduce the KV–Gaussian space-charge benchmark

Generate the inputs, track three emittances, extract tunes and plot footprints
from this directory inside the **complete PyFFA repository**. Copying this
directory alone is insufficient: scripts use `../src` and `../examples`.
All maps, orbit/optics tables and particles are generated on the computing host.
No simulation-data download is needed. Generated data stays in Git-ignored
`output/`; no large data files are uploaded, committed or archived.

## 1. What is being reproduced?

The original paper used an injection-painted beam, approximately KV-like
transversely and Gaussian-like longitudinally. This benchmark directly generates
a transverse **4D KV shell** and a **longitudinal 2D Gaussian**, with fixed seeds
and painting disabled. It is a controlled new code-to-code benchmark, rather
than an exact replay of the historical painted beam.

The published **Qx=2.7417** is a historical FFT-based minimum in the 50-emittance
sample, using 400 archived turn-by-turn records after injection. The main plot
here uses **mean phase advance over the first 100 turns**. FFT and Hann-FFT tunes
are also saved for the new trajectories. Different populations, windows and
statistics should be compared separately. The original production commit and
random realization should not be identified with today's main without separate
historical evidence.

## 2. Version, environment and working directory

Tested executable source: `6c1ead9ce56114527c302cb152a472463fc6166e`.
Public merge: `22a5630df491c48f13173b83a6c0c699ae36253d`, with identical
executable code and additional validation documentation.

Tested on Linux with Python 3.12.0, Open MPI 4.1.5, NumPy 2.0.2, SciPy 1.14.1,
Numba 0.60.0, mpi4py 4.0.1, pyFFTW 0.15.0 and Matplotlib 3.9.3.
[`requirements.txt`](requirements.txt) lists minimum dependencies; the command
below pins the versions used for this validation. Use a Python/MPI environment
compatible with your site's launcher and allocate CPUs before invoking mpirun.

```bash
git clone https://github.com/acphymeow/PyFFA.git
cd PyFFA
# Optional: pin the validated code instead of following main.
git checkout 22a5630df491c48f13173b83a6c0c699ae36253d
cd benchmark_OPALX

# Activate your site's Python/MPI environment first.
python -m pip install numpy==2.0.2 scipy==1.14.1 numba==0.60.0 \
    mpi4py==4.0.1 pyfftw==0.15.0 matplotlib==3.9.3
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MPLBACKEND=Agg
```

Run all subsequent commands from `PyFFA/benchmark_OPALX`. Entry scripts select
this checkout's modules; no paths to our HPC installation are needed.

## 3. Physical and numerical parameters

| Parameter | Baseline |
|---|---|
| Particle / energy | Protons / 300 MeV |
| Macroparticles / total protons | 200,000 / 2.08e13 |
| Weight | 1.04e8 protons per macroparticle |
| Geometric rms emittance in each plane | 50, 70 or 90 mm mrad; **no extra factor of pi** |
| Transverse matching | 4D KV shell; energy-dependent closed orbit and **bare-lattice** Twiss |
| Longitudinal distribution | 2D Gaussian in injection time and energy, normalized-radius cutoff 4 |
| Parent rms bunch length | sigma_s=1.5 m |
| Parent rms energy spread | Calculated from the linear two-gap RF covariance; about 0.562875 MeV |
| Random seeds | 20261207 longitudinal; 20261208 transverse |
| RF | Enabled: **50 kV per gap × 2 = 100 kV total crest voltage**, h=1, phase 0 |
| Painting / kicker | Disabled / disabled |
| Space charge | Transverse 2.5D slice-by-slice PIC, SC_type=1 |
| Local longitudinal self-field | `enable_LSC=False`; transverse-field rotation into Ephi is retained |
| Grid / slice layout | 128 × 128 × 128; largest_gap_h1, 4+120+4, core fraction 0.995 |
| SC update | Every 20 integration steps; endpoint fields extrapolated between updates |
| Integrator / timestep | Boris / 2e-11 s = 0.02 ns |
| Analysis | First 100 turns, 101 crossings at azimuth 30 degrees |
| Tune sample | 25,000 particle IDs, no longitudinal-center or quality cut |
| Aperture | R=10.3–12.3 m, z=−0.14–0.14 m |
| Rounded bare tunes | Qx0=3.233, Qz0=2.813 |

The finite truncated sample has rms length about 1.49374 m and rms energy
spread about 0.56191 MeV. Parent and sample rms values differ. RF covariance
matching is a small-amplitude approximation; the beam is not a self-consistent
6D SC equilibrium. Zero synchronous phase does not mean RF is off.

### Longitudinal initial state for an OPALX comparison

Use the same longitudinal parent distribution for all three transverse
emittances. Energy spread below means **rms kinetic-energy spread**, not a full
width, FWHM, or relative momentum spread.

| Quantity at the injection section (azimuth 0) | Value |
|---|---:|
| Reference kinetic energy | 300 MeV |
| Parent sigma_s | 1.5 m |
| Parent sigma_t | 7.667296679252021 ns |
| Parent sigma_Ek | **0.5628751482681614 MeV** |
| Parent correlation rho(t, Delta_Ek) | −0.004549287292151523 |
| Truncation | Normalized 2D radius <=4 |
| Energy projection's absolute cutoff | abs(Delta_Ek) <=2.251500593072646 MeV |
| Actual 200,000-particle sample sigma_s | 1.4937389903234 m |
| Actual sample sigma_Ek | **0.5619058569216349 MeV** |

The parent parameters define the generator. Do not replace them with the
finite-sample rms values: truncation and statistical sampling account for their
difference. The quoted energy cutoff is a projection bound, not a rectangular
cut applied independently to time and energy.

To generate the same distribution shape in another code, draw independent
standard-normal variables a,b, retaining only a*a+b*b <=16, and set

```text
Delta_t [ns] = 7.667296679252021 * a
Delta_Ek [MeV] = 0.5628751482681614 *
                (rho*a + sqrt(1-rho*rho)*b)
rho = -0.004549287292151523
Ek = 300 + Delta_Ek
```

The PyFFA generator uses NumPy RandomState(20261207) for this sampling.
Independent generators in two codes need not produce identical particles from
the same integer seed. For a particle-by-particle comparison, generate once and
translate the same uncompressed ASCII sample, preserving particle IDs.

Here positive Delta_t means a **later arrival** at the injection section.
For an arrival-distance convention define s_arr=+v0*Delta_t, with
v0=195636097.40823695 m/s (convert ns to seconds). If the receiving code instead
uses a simultaneous spatial coordinate positive toward the bunch head, use
s_head=−v0*Delta_t; the sign of the longitudinal position–energy correlation
then reverses. Check the receiving code's coordinate convention rather than
copying the sign of rho unchanged. The ASCII file is an injection-time
distribution, not a simultaneous snapshot. The expressions above use the
reference speed; an exactly simultaneous 6D snapshot requires propagation to a
common time.

If the receiving code takes relative momentum instead of energy, convert each
particle exactly using p*c=sqrt(Ek*(Ek+2*m_p*c*c)), with m_p*c*c=938.2720813 MeV
and p0=808.0614139902982 MeV/c, then form (p-p0)/p0. The linearized parent
rms sigma_p/p0 is approximately **0.0010674300 (0.106743%)**. This differs from
sigma_Ek/300 MeV. For exact covariance values and actual sampled statistics,
use the generated `output/inputs/bucket_match.json` and `initial_checks.json`.

### Integrator used in the validated runs

All three completed 100-turn cases used **Boris**, selected by
`track.solver_type=1`, with `track.time_step=2e-11` s (0.02 ns). This is verified
in their saved `output/kv50/config_track.json`, `kv70/config_track.json` and
`kv90/config_track.json`. In this checkout `solver_type=0` selects RK4; that
was not the integrator used for the reference results in this README. Keep
the SC update at every 20 integration steps when matching the numerical setup.

To add an RK4 comparison, set `SOLVER_TYPE=0` and a separate `OUTPUT_SUBDIR`
in `settings.py`, or use the batch overrides below. Boris remains the default
(`SOLVER_TYPE=1`). Reuse the existing inputs so the particle realization is
identical; keep the same timestep, RF, SC grid and update interval.

```bash
export OPALX_SOLVER_TYPE=0
export OPALX_OUTPUT_SUBDIR=rk4_100turn
# Select 50, 70 or 90 and run both commands with the same environment.
export OPALX_EMITTANCE=70
export OPALX_TURNS=100
mpirun -np 50 python run_track.py
python analyze_case.py
```

These commands write `output/rk4_100turn/kv70/`, preserving the Boris results.
The run record explicitly stores the integrator and benchmark-script hashes.
The historical validation table below refers to Boris; the additional RK4
100-turn validation is pending. `compare.py` still reads the default Boris
case locations; use the new per-case `tunes.csv` files for an RK4/Boris comparison.

The 16-sector scaling FFAG uses sigmoid fringes, field index 7.630003,
reference radius 12 m, reference peak field 1.65 T and spiral angle 49.973388
degrees. Full geometry and meshes are in [`recipes/bmap.json`](recipes/bmap.json).
The SEO/Twiss scan covers 280–600 MeV in 20 MeV steps. Tracking uses expansion
order M=2. The RF recipe's later ramps start at turn 1000 and do not enter
this 100-turn calculation.

## 4. Generate all numerical inputs

```bash
# Default SEO parallelism is 4 ranks. Use 17 on a suitable CPU allocation:
export OPALX_SEO_RANKS=17
python prepare_inputs.py
python check_methods.py
```

Preparation runs the actual repository generators in this order:

1. `../examples/main_Bmap.py`: magnetic maps.
2. `../examples/main_SEO.py`: MPI closed orbits and Twiss tables.
3. `../examples/main_Emap.py`: frequency curve and spiral RF-field maps.
4. `generate_initial.py`: all three fixed-seed particle distributions.

Physical recipes are in `recipes/`; runtime paths are derived from this checkout.
The magnetic-map generator uses eight worker processes. Generation subprocesses
use one Numba thread per process to avoid nested thread pools. **Do not run the
outer preparation script under mpirun**: it launches MPI only for SEO itself.

Check for `ALL_INPUTS_GENERATED_AND_VERIFIED` and successful method checks.

| Under `output/inputs/` | Contents |
|---|---|
| `logs/bmap.log`, `seo.log`, `rf.log`, `initial.log` | Per-stage logs |
| `lattice/FD16/` | Magnetic maps and `resultsSEO_noError/` orbit/optics tables |
| `rf/` | Frequency curve and RF-field maps |
| `initial/kv50_initial.txt`, `kv70_initial.txt`, `kv90_initial.txt` | One uncompressed ASCII file per emittance |
| `bucket_match.json`, `initial_checks.json` | Covariance, sample statistics and hashes |
| `generation_progress.json`, `manifest.json` | Completed stages, recipe/file hashes and source version |

The eight ASCII columns are radius [m], radial trajectory angle [rad], vertical
position [m], vertical trajectory angle [rad], azimuth [rad], kinetic energy
[MeV], injection time [ns], global particle ID. Header names `pr` and `pz` mean
trajectory angles in this input format. SEO normalized radial momentum is
converted with asin before adding the transverse angle. Inputs represent
arrival at an injection section with finite arrival times, not a simultaneous
bunch snapshot.

Re-running preparation resumes completed stages or verifies an existing full
manifest. A changed recipe causes an error rather than silently reusing inputs.
Preserve the old `output/` directory before preparing a different physical case.
Changing a seed, particle count or beam definition requires consistent edits in
the generator and tracking/theory settings; editing `settings.py` alone does
not regenerate existing particle files.

## 5. Exact tracking launch command

For one case, edit `EMITTANCE` to 50, 70 or 90 in [`settings.py`](settings.py),
keep `TURNS=100`, then run:

```bash
mpirun -np 50 python run_track.py
python analyze_case.py
```

No Python command-line arguments are needed. Use the same emittance for both
commands. Batch environment overrides take precedence over the settings file;
clear `OPALX_EMITTANCE`, `OPALX_TURNS` and `OPALX_OUTPUT_SUBDIR` when returning
to ordinary settings-file use.

Alternatively, run all three cases sequentially on one allocated 50-rank node:

```bash
set -e
for EMIT in 50 70 90; do
    OPALX_EMITTANCE="$EMIT" OPALX_TURNS=100 OPALX_OUTPUT_SUBDIR='' \
        mpirun -np 50 python run_track.py
    OPALX_EMITTANCE="$EMIT" OPALX_TURNS=100 OPALX_OUTPUT_SUBDIR='' \
        python analyze_case.py
done
python theory.py
python compare.py
```

[`run_APG.submit`](run_APG.submit) is a site-specific Slurm example for **one**
case. Edit its partition, resource request and `EMIT`, activate your environment,
then submit from this directory with `sbatch run_APG.submit`. Prepare inputs
first. For three parallel cases, allocate three nodes and submit separately
with EMIT=50/70/90; do not start the same case twice.

The tested runtime was about five hours per case with 50 MPI ranks on one node.
Three nodes ran concurrently; sequential execution takes roughly three times
as long. Other hardware/MPI layouts may differ. Allow space for maps and
75,000 individual trajectory files across the three cases.

## 6. Results and acceptance checks

| Output | Meaning |
|---|---|
| `output/kv50/`, `kv70/`, `kv90/` | Independent case directories |
| `config_track.json`, `run_record.json` in each case | Actual config, commit, core import paths, source hashes, software versions and input hashes |
| `completed.json` | Tracking returned successfully; not sufficient alone for scientific acceptance |
| `sc_diagnostics.jsonl` | Sampled particle counts, finite SC fields and local Es checks |
| `output/Tune_Dump/` inside each case | 25,000 recorded trajectories |
| `output/Bunch_Turn0/`, `Bunch_Turn10/`, `Bunch_Turn99/` inside each case | Full bunch snapshots at azimuth 90 degrees |
| `tunes.csv`, `analysis_validation.json` in each case | FFT/Hann/mean-phase tunes and trajectory/snapshot checks |
| `output/theory.json` | Initial peak-density KV estimate |
| `output/comparison/tune_footprint.png`, `.pdf` | Three hist2d footprints, common axes and color scale |
| `output/comparison/PIC_max_tune_shift.csv` | Selected actual PIC particles and theoretical points |
| `output/comparison/comparison.json` | Statistical regression metrics and pass/fail status |

Successful analysis prints `ANALYSIS_VALIDATED <emittance> 25000`. It requires
101 finite consecutive-turn crossings for each recorded ID, complete finite
200,000-particle snapshots, and finite sampled SC fields with local Es=0.
Tracking has a small stopping/recording margin beyond 100 turns to flush
detector buffers; analysis uses only the first 101 crossings.

`compare.py` needs all three analyzed cases. It compares their distributions
with the small earlier PyFFA summaries in `baseline_summary.json`: maximum
absolute median change <=0.01, maximum p01–p99 quantile change <=0.02, and mean
absolute quantile change <=0.01 per plane. It writes a report and raises an
error on failure. Check `all_passed: true`. These are statistical regression
criteria, not absolute solver-accuracy bounds or a comparison with OPALX data.

## 7. Tune estimator and theory points

The normalized complex signal uses energy-dependent SEO subtraction and bare
Twiss. Its main tune is 3 plus the arithmetic mean of 100 per-turn phase
increments, on branches x:[−0.5,0.5), z:[−0.75,0.25). Both planes use equal
time weights. FFT alternatives remove the mean, use eightfold zero padding and
parabolic peak interpolation; the Hann alternative also applies a Hann window.
Dominant spectral peaks and mean phase advances can differ for modulated motion.

The plot retains all 25,000 IDs, without longitudinal-center selection or a
theoretical-diagonal constraint. Its cyan marker is **one actual particle
minimizing Qx+Qz**, not independently selected minima in the two planes. The
blue circle is the rounded bare tune, the magenta star is initial KV theory,
and a red dashed line connects the bare and theoretical points.

The first-order estimate in `theory.py` is

$$
\Delta Q_i=\frac{1}{4\pi}\oint\beta_i(s)k_{\mathrm{sc},i}(s)\,ds,
\qquad k_{\mathrm{sc},i}=-\frac{r_p\lambda_0}
{\beta_{\mathrm{rel}}^2\gamma^3\sigma_i(s)[\sigma_x(s)+\sigma_z(s)]},
\qquad \sigma_i=\sqrt{\beta_i\epsilon_i}.
$$

Here lambda_0=N/(sqrt(2*pi)*sigma_s) is a **number** line density, r_p is the
classical proton radius, and beta_i is the generated bare-lattice Twiss beta.
The code applies the cut-Gaussian center-density correction
erf(4/sqrt(2))/(1-exp(−8)). It freezes the initial KV distribution and excludes
self-consistent envelope evolution and dispersion broadening.

## 8. Completed validation: 2026-12-11

All inputs were generated on HPC (782077); a full-particle-count short test
passed (782078). All three 100-turn runs and analyses (782079_0/1/2) completed
with 200,000 particles in the final logs. Each passed 25,000 complete tracks,
three full bunch snapshots and 187 sampled SC checks. Production source hashes
matched the tested Git source.

| Emittance [mm mrad] | Runtime including analysis | PIC Qx | PIC Qz | Theory Qx | Theory Qz |
|---|---|---:|---:|---:|---:|
| 50 | 4:56:27 | 2.74594 | 2.31860 | 2.75383 | 2.30443 |
| 70 | 4:58:12 | 2.88668 | 2.44648 | 2.89074 | 2.44974 |
| 90 | 5:00:01 | 2.96329 | 2.52895 | 2.96680 | 2.53046 |

Comparison 782081 passed all criteria. The largest median change from the
earlier reference was 0.000489; the largest p01–p99 quantile change was 0.001348.
All points lie within the common plot limits. This statistically reproduces
the earlier PyFFA first-100-turn footprint with regenerated optics; it does
not establish a new controlled agreement with OPALX.

## 9. Restarting and common errors

- **Output exists:** tracking refuses to overwrite a case. Preserve it and use
  a different `OUTPUT_SUBDIR`, or preserve all `output/` and use another checkout.
  The comparison reads default `output/kv50/70/90` locations; custom locations
  require corresponding explicit changes in `compare.py`.
- **Manifest mismatch:** preserve the old inputs and regenerate the intended
  recipe. Do not mix maps, optics and particles from different builds.
- **Missing map/module:** use the complete repository, work from this directory
  and finish `prepare_inputs.py` before tracking.
- **Short smoke run:** `OPALX_TURNS=0.55` and `OPALX_OUTPUT_SUBDIR=smoke` are
  useful for a separate short test, but `analyze_case.py` requires 100 turns.
- **Log timing:** `current step` prints every 1,000 steps. Differences between
  `clock` timestamps give wall time; `tracking time` is physical simulated time.
  Before timed injection begins, zero active particles is expected. Check counts
  after injection and at completion.
