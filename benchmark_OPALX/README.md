# KV–Gaussian benchmark for a PyFFA–OPALX comparison

The purpose is to compare the same beam, lattice and tune observable in both
codes. This benchmark directly generates a transverse 4D KV distribution and a
longitudinal 2D Gaussian. The paper's injection-painted beam and historical FFT
result Qx=2.7417 are a separate case.

## 1. Conditions for OPALX

| Quantity | Input |
|---|---|
| Particle / reference kinetic energy | Proton / 300 MeV |
| Macroparticles / total protons | 200,000 / 2.08e13 |
| Lattice | 16-sector scaling FFAG; R0=12 m, reference peak field 1.65 T, k=7.630003, spiral angle 49.973388 degrees, Enge fringes |
| Enge entrance coefficients (c0–c5) | (0, 1, 0, 0, 0, 0) |
| Enge exit coefficients (c0–c5) | (0, 1, 0, 0, 0, 0) |
| Rounded bare tunes | (Qx0,Qz0)=(3.233,2.813) |
| RF | Two 50 kV gaps: **100 kV total crest voltage per turn**, h=1, synchronous phase 0 |
| RF gap spacing | 180 degrees |
| SC | Transverse 2.5D PIC; local longitudinal self-field disabled |
| PyFFA SC grid / update | 128 slices × 128 × 128 transverse nodes; 4+120+4 slices; core fraction 0.995; update every 20 steps |
| PyFFA tracking | RK4; timestep 0.02 ns |
| Painting / kicker | Disabled / disabled |
| Window / observation | First 100 turns; 101 crossings at azimuth 30 degrees |

Tunes are calculated from the mean phase advance over the first 100 turns,
using bare-Twiss normalized coordinates. The method is implemented by
`tune_from_signal()` in [`main_analysis.py`](main_analysis.py).

## 2. Initial particle distribution: input parameters

| Input | Value |
|---|---|
| Transverse distribution | 4D KV shell |
| Geometric rms emittance in each plane | Three cases: 50, 70, 90 mm mrad; **no additional factor of pi** |
| Matching | Energy-dependent closed orbit and bare-lattice Twiss at injection azimuth 0; no SC matching |
| Longitudinal distribution | 2D Gaussian in injection time and kinetic energy |
| Rms bunch length | 1.5 m |
| Rms kinetic-energy spread | **0.562875 MeV** |
| Initial time–energy correlation | −0.00455 |
| Longitudinal truncation | 4σ in longitudinal phase space |

Particle-distribution inputs are defined in `BunchPara` in
[`config_track.py`](config_track.py). The generation method is implemented in
[`main_initial.py`](main_initial.py).
The same tracking JSON defines both the initial bunch and the tracking run;
no separate initial-distribution configuration is required.

## 3. PyFFA launch commands: config → main, one stage at a time

Use the complete PyFFA checkout and a Python/MPI environment with
[`requirements.txt`](requirements.txt). Start at the repository root:

```bash
source ./SetEnvCmd.sh
cd benchmark_OPALX
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 MPLBACKEND=Agg
```

**Magnetic field.** Edit the parameters in `config_Bmap.py`, write the input JSON,
then run the standard magnetic-map generator:

```bash
python config_Bmap.py
python ../examples/main_Bmap.py -j config_Bmap.json
```

**Closed orbit and Twiss.** Edit `config_SEO.py`:

```bash
python config_SEO.py
mpirun -np 17 python ../examples/main_SEO.py -j config_SEO.json
```

**RF electric field.** Edit `config_Emap.py`:

```bash
python config_Emap.py
python ../examples/main_Emap.py -j config_Emap.json
```

**Particles and tracking.** Edit `config_track.py`, following the same sections
as `examples/config_track.py`: `track`, `SC`, `BmapAndSEO`, `Emap`, `BunchPara`,
`Paint`, `Aperture` and `DumpPara`. All parameters and units are shown directly;
no recipes template is loaded. RK4 is selected by default
(`track['solver_type']=0`).
The script writes the standard `config_track.json` (default 70 mm mrad) and
three additional case JSONs for the `EMITTANCE_CASES` scan:

```bash
python config_track.py
mpirun -np 50 python main_track.py -j config_track_50.json
mpirun -np 50 python main_track.py -j config_track_70.json
mpirun -np 50 python main_track.py -j config_track_90.json
```

This benchmark `main_track.py` generates particles in memory from
`BunchPara` in the selected tracking JSON and calls `../examples/main_track.py`. No pre-existing
particle file, archived optics or historical tracking data is needed: the
orbit/Twiss tables are generated in the preceding SEO step. No fixed random
seed is used.

**Analysis.** Edit the input directories at the top of `main_analysis.py`, then
run once after all three cases finish. This one script extracts the PIC tunes,
calculates the KV theory, prints the PIC/theory results, writes a comparison
table and draws the three footprint panels:

```bash
python main_analysis.py
```

Fields and optics are generated under `output/inputs/`; each case writes its own
`config_track.json`, `run_record.json` and trajectory files.
The output directory is selected by `OUTPUT_SUBDIR` in `config_track.py`.
Analysis outputs are `PIC_vs_theory.csv`, `analysis_summary.json`, per-case tune
tables, and `tune_footprint.png` / `.pdf` in the selected analysis directory.
`analysis_results.md` contains the PIC/theory table and embeds the footprint.
The PIC point is one actual particle minimizing Qx+Qz. No numerical data is
uploaded or committed.

## 4. Reference tune footprints and comparison

The reference dataset uses 200,000 macroparticles per case. Tunes are obtained
from the first 100 turns of 25,000 recorded particles, using mean phase advance.
The PIC marker is one actual particle minimizing Qx+Qz; the theoretical marker
is the initial peak-line-density KV estimate.

| Geometric rms emittance [mm mrad] | PIC Qx | PIC Qz | Theory Qx | Theory Qz |
|---|---:|---:|---:|---:|
| 50 | 2.74594 | 2.31860 | 2.75383 | 2.30443 |
| 70 | 2.88668 | 2.44648 | 2.89074 | 2.44974 |
| 90 | 2.96329 | 2.52895 | 2.96680 | 2.53046 |

![PyFFA KV-Gaussian tune footprints](figures/tune_footprint.png)

The three panels use identical axes, hist2d bins and color normalization.
The red dashed line connects the bare working point to the theoretical
maximum-shift point. Source details for the archived reference figure and
table are recorded in [reference_results.json](figures/reference_results.json).
