# RK4 and space-charge performance branch

This branch packages the validated performance version. It is intended for review as a separate feature branch. RK4 automatically selects the fused or original general-purpose step according to the configured physics.

## Supported tracking paths

The fused RK4 step currently requires analytical Enge fields with `max_order=0`, RF acceleration disabled, and magnetic errors/kickers disabled. All six entrance and exit Enge coefficients are used. Other configurations automatically use the original general-purpose RK4; physical effects are not disabled to enter the fast path. The specialized kernel retains explicit checks when called directly. RF phase advances even with acceleration disabled. Boris propagation remains separate and unchanged.

RF acceleration, second-harmonic cavities, higher-order analytical fields, sigmoid fields, OPERA 3D maps, magnetic errors and kickers use the original four-stage RK4 calculation. Custom RHS callbacks also use that calculation. Existing configuration files need no new switch. The selection is checked for each step, and a different Bmap object or particle-array shape rebuilds the fused preparation. Field geometry and coefficients must remain fixed during a tracking run, as in the benchmark.

## Changes

- Generate/read the global initial distribution on rank 0 and distribute local particles. Convert only the selected solver's state representation; release unused full arrays.
- Allow the bunch constructor to accept an already local distribution. The coordinate conventions and columns are retained.
- Share immutable OPERA 3D magnetic maps once per node, with explicit MPI window cleanup.
- Fuse four RK4 stages, analytical Enge field evaluation and the equations of motion in Numba. Each stage still evaluates the field at its own intermediate position; this is not a frozen-magnetic-field approximation. Space-charge columns 10/11/12 remain frozen within each RK4 step, as before. No fastmath or C++ is introduced.
- Remove large SC multiplication temporaries, one redundant float32 copy, and zero initialization of field grids which are completely overwritten. Keep required density initialization and the protective kernel copy.
- Use `Reduce_scatter` to give each rank a subset of longitudinal slices. Compute only those slice FFTs, then `Allgatherv` complete rho, potential and transverse fields to retain the original return interface.
- Rebuild the Green kernel from the current dx/dz on every SC update. The FFT plan can be reused; the physical kernel cannot be frozen across changing grids.

The SC implementation remains the fixProjection solver with the selected longitudinal grid and slice-energy reference frames. Local longitudinal Es control and the transverse rotation contribution to Ephi are retained. The later shared-SC-grid, shared-view and packed-grid experiments are excluded.

## Compatibility and reproducibility

This branch also retains existing performance-version example paths: `config_Bmap.py` writes `./Bmaps/Bmap_test`, and `config_SEO.py` reads that directory. Check these paths before generating inputs. Tracking configuration parameters such as particle count, time step, SC update frequency, RF and painting are not changed automatically.

Rank-0 initialization changes the random-number execution pattern. Without a fixed or saved initial distribution, do not expect particle-by-particle equality with independently generated initial samples. For controlled comparisons, load the same initial particles.

MPI float32 reduction order changes in the slice-distributed SC path. Bitwise equivalence to the replicated solver is not promised. Identical repeated runs and small measured field/state differences are distinct from bitwise equality between algorithms.

## Evidence and limits

The compatibility repair is checked by `tools/tool_test_rk4_dispatch.py`: 56 checks passed at each of one and two MPI ranks in an isolated source snapshot. Synthetic 20-step cases cover all fallback categories, custom callbacks, solver reuse and frozen nonzero SC input columns. Fallback states match the existing general RK4 bitwise; fused states meet the existing numerical tolerances. These are RK4 compatibility checks, not a new SC solver benchmark or long-term validation. The historical timing results below predate the dispatch repair; performance was not remeasured for this repair.

Before the compatibility repair, the performance source was validated on one dual-socket Xeon Gold 6258R node with 50 MPI ranks, one thread per rank, 200,000 particles, analytical Enge M=0, a 128^3 SC grid, dt=0.02 ns, SC updates every 20 steps, local LSC disabled, and RF/kickers/errors disabled.

Four 4000-step ABBA runs compared fused RK4 plus array-optimized replicated SC with the slice-distributed version. Mean wall time was 60.121 s versus 38.104 s, or 15.030 versus 9.526 s per 1000 steps: 1.578x additional speedup. All particles survived. Maximum final radial/vertical position differences were 2.883/2.761 nm; first-particle-field relative L2 difference was 1.507e-6. Each version's two repeats had bitwise-identical final states. Results were rechecked from complete final arrays and source hashes.

The public interface tests passed 56 checks at one and two MPI ranks, covering RK4/Boris, both longitudinal grids and the LSC switch. These short tests do not establish long-term tune, DA, beam-loss accuracy, every RF/field combination, or multi-node scaling. Timing excludes input generation and JIT warmup and includes the actual tracking loop, MPI synchronization, SC diagnostics and thousand-step logging.

An earlier controlled four-way RK4 comparison measured 114.680 s baseline, 102.272 s fusion-only, 108.130 s SC-array-only and 60.830 s combined over 4000 steps. Those are a separate experiment from the slice-distribution comparison. They are not a comparison with historical Boris production runs.

## Running and checking

Source `SetEnvCmd.sh` on Linux or `SetEnvCmd.ps1` on PowerShell to add src/examples for the current shell. Keep the working directory consistent with relative map/output paths. Supply the normal tracking JSON explicitly.

```bash
source ./SetEnvCmd.sh
python examples/main_track.py --help
python tools/tool_test_rk4_dispatch.py
mpiexec -n 1 python tools/tool_test_lsc_switch.py
mpiexec -n 2 python tools/tool_test_lsc_switch.py
```

The small performance evidence summary is in `benchmarks/performance_fast/validation_summary.json`. Machine-specific data, raw particle arrays, maps, credentials, large logs and cancelled experiments are not part of this commit.
