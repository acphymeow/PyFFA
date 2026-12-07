# Longitudinal grids and the LSC switch

The production `SC_type=1` solver uses `Build_2_5D_SliceGrid_sbs_new_fixProjection`. It now selects a longitudinal grid explicitly and supports an independent longitudinal-space-charge (LSC) switch. The transverse CIC/FFT solver, disk longitudinal-field kernel, energy-dependent slice projection, field-update interval, and particle field columns retain their roles.

## Configuration

All user options remain flat entries in `examples/config_track.py`:

```python
SC['enable_SC'] = True
SC['SC_type'] = 1
SC['enable_LSC'] = True
SC['slice_method'] = 'largest_gap_h1'
SC['halo_slices'] = 4
SC['core_fraction'] = 0.995
SC['occupied_buckets'] = 1
SC['histogram_bins'] = 2048
SC['smooth_sigma_bins'] = 1.5
SC['gap_density_fraction'] = 0.03
SC['minimum_gap_bins'] = 4
```

The example above enables SC type 1 explicitly. The checked-in research template retains its previous overall `enable_SC` and `SC_type` selections; choosing a default longitudinal grid does not enable SC by itself.

| Key | Meaning |
|---|---|
| `enable_LSC` | Include the local disk-kernel longitudinal field when SC type 1 is enabled |
| `slice_method` | `largest_gap_h1` (default) or `density_bins` |
| `halo_slices` | Maximum slice budget on each populated halo side in `largest_gap_h1` |
| `core_fraction` | Charge fraction used in density-bin core selection; no particles are discarded |
| `occupied_buckets` | Number of occupied bunches, not an additional RF harmonic order |
| `histogram_bins` | Number of bins in the MPI-global periodic histogram |
| `smooth_sigma_bins` | Histogram-smoothing width used in core selection |
| `gap_density_fraction` | Low-density gap threshold used only by `density_bins` |
| `minimum_gap_bins` | Minimum low-density gap length used only by `density_bins` |

Keep all keys when generating the JSON, including the density-specific keys when selecting `largest_gap_h1`: the tracking entry point explicitly builds the complete internal parameter dictionary. Missing required keys fail rather than receiving silent compatibility defaults.

From the repository root, enable the environment with `. ./SetEnvCmd.ps1` on PowerShell or `source ./SetEnvCmd.sh` on Linux/HPC. Review the ordinary field-map, SEO, RF and output paths, then use:

```bash
python examples/config_track.py
python examples/main_track.py -j config_track.json
```

The first command regenerates the flat JSON configuration. Existing external/HPC SC-type-1 configurations also need these keys. `enable_LSC` is a startup setting; switching it during tracking would also require managing the macro-step field history and is not supported by this change. The switch does not alter `SC_type=0` or GaussianToy behaviour.

## Grid semantics

`largest_gap_h1` accepts `occupied_buckets=1`. It removes only the largest cyclic run of exactly zero-count bins in the MPI-global histogram. Internal empty or low-density regions retain their physical distances. The selected core bins define one continuous bounding interval; populated left and right halos receive their own budgets. For 128 total slices and four slices per halo side, the usual allocation is `4 + 120 + 4`. An absent halo side returns its budget to the core. A distribution without empty bins, a multiple-bunch request, or an insufficient core budget raises an error.

`density_bins` finds separated occupied intervals using smoothed low-density gaps. Each interval receives fine core cells and up to two coarse edge cells. It retains its multiple-occupied-bunch option and its coarse-halo approximation. Large empty spans inside an edge cell can yield poor halo-field accuracy, so this option is not a general high-resolution halo model.

Both methods retain all particles and normalize deposited charge by the actual cell widths. Core selection is not a particle cut. The histogram and grid boundaries are MPI-global; ranks do not build independent longitudinal meshes.

`BunchLength` in the solver result is the sum of core-envelope lengths, and `s_grid` contains nonuniform cell centers. Do not infer one common `ds` from them. `BunchObj.SC_longitudinal_diagnostics` provides slice edges, widths, core/halo counts and method information; the largest-gap branch also reports the occupied length and removed gap. These internal arrays are not additional user configuration nesting.

## LSC and coordinate rotation

`enable_LSC=False` skips the local longitudinal disk-field calculation and returns a zero local `Es` map. The transverse FFT calculation and reference-orbit projection remain active. For local transverse field `Ex` and reference slope `pr0`, rotation still contributes to the global azimuthal field. Therefore disabling LSC must not zero the entire `LocalBunch[:,12]` column.

The production assignments remain:

```text
LocalBunch[:,10] = Esc_r
LocalBunch[:,11] = Esc_z
LocalBunch[:,12] = Esc_fi
```

Both RK4 and Boris receive the same flat SC settings. The internal mapping is `slice_method -> method`, `halo_slices -> halo_slices_per_side`, and `core_fraction -> retain_fraction`; the other grid keys retain their names.

## Reproducible checks

These checks construct synthetic reference orbits and charge distributions; no local Bmap, SEO, particle dataset or generated tracking JSON is required:

```bash
python tools/tool_test_sc_config.py
python tools/tool_test_sc_density_grid.py
python tools/tool_test_sc_largest_gap_production.py
python tools/tool_test_lsc_switch.py
```

The configuration test executes only the actual SC assignment blocks from the two `main_track.py` solver branches; it does not run a tracking job. The field tests use the production bunch solver. They cover nonuniform-cell charge normalization, periodic cuts, empty ranks, core/halo assignment, active grid selection, and consistency of RK4/Boris representations. The LSC test uses a nonzero orbit slope to check that disabling local `Es` preserves the transverse azimuthal contribution.

For MPI checks, run the three field-test scripts with `mpiexec -n 2`, for example:

```bash
mpiexec -n 2 python tools/tool_test_sc_largest_gap_production.py
mpiexec -n 2 python tools/tool_test_lsc_switch.py
```

Outputs are isolated below the Git-ignored `output/` directory. Grid/charge/interface checks establish numerical consistency; they do not by themselves establish halo-field accuracy or long-term beam dynamics. The largest-gap method retains the existing longitudinal kernel and slice field approximation.

## Numba compilation and shared filesystems

PyFFA's tracked Python sources disable Numba's disk cache, including the SC Green-kernel builder and benchmark helpers. JIT compilation remains enabled: each MPI process compiles a specialization on first use and reuses it in memory. A new process compiles it again, so startup can take longer.

This avoids concurrent Numba cache-file writes on shared HPC storage, which caused failures in a multi-node run on an NFS mount. No per-rank `NUMBA_CACHE_DIR` is required for these functions. Existing HPC copies must be updated separately; updating GitHub does not modify already running jobs.

This setting does not cache or freeze SC field values. The Green kernel is still rebuilt for the current `dx,dz` at each SC update, while FFT plans retain their existing lifecycle.

## Validated tracking snapshot

The [300-turn campaign record](../benchmarks/sc_tune_current/README.md) documents the completed tracking and FFT jobs. On 2026-11-30, the four production files `src/FFAG_SC_new.py`, `src/FFAG_Bunch.py`, `examples/main_track.py` and `examples/config_track.py` were checked byte-for-byte against that campaign's archived source snapshot. This commit packages that validated implementation without changing its algorithms.

The representative run used 300 MeV, 200,000 macroparticles, 52 MPI ranks, Boris, `largest_gap_h1`, 128 slices allocated `4+120+4`, LSC off, and RF/painting/kickers off. Tracking job 380611 and FFT job 380714 completed successfully. The new and old samples each supplied 20,000 particle tunes; central-90% widths differed by about -1.71% horizontally and -2.45% vertically.

The initial random samples differ, so the comparison concerns distributions, not per-particle solver errors. The historical run predates Enge integration and is not a validation of every RF/SC/field-model combination. The campaign record also identifies a diagnostic active-mask count difference; it is not an independent loss or stepwise charge-conservation benchmark. Raw campaign datasets and HPC deployment materials remain local and are not shipped with the core and synthetic regression tests.
