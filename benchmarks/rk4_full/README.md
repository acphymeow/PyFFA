# Complete modular time-domain RK4 validation

The fused step now covers built-in sigmoid/Enge fields, loaded higher orders,
OPERA maps, fixed/spiral RF and second harmonics, magnetic errors, kickers,
and the original frozen-per-step SC inputs. Batch field APIs and the fused
step share single-particle calculations. RF evaluation retains a separate
compiled call boundary because a forced nested-inlining candidate failed
the fixed-gap reference comparison. That failed candidate is excluded.

The seven production source hashes in `validation_summary.json` match the
final tested and installed HPC version. The SC solver, initialization and
configuration changes already in the parent performance branch are retained.
This increment does not change those algorithms or the outer tracking loop.

Validation used an independent frozen reference before shared functions
were extracted: 28 field/RF configurations at two MPI ranks, each with zero
and nonzero frozen SC input fields, 40 steps, complete states/increments,
field and RHS boundary checks, gap indexes and work buffers. It also covers
inactive/injected flags, reverse stepping, one particle, empty local arrays,
custom RHS callbacks and independently owned increment arrays.

A separate two-rank coupled test used a generated Enge M=2 map, spiral RF
and a second harmonic, errors/kickers, SC_type=1 with local LSC on/off,
delayed injection, existing losses, matrix restart at step 50, and output
callbacks over 100 steps. All 12 saved state/trace arrays were byte-identical.
The existing 56 switch/reuse interface checks, Enge high-precision and phase
checks, compile/import and CLI checks passed.

## Controlled timing

One node, 50 single-threaded MPI ranks, 200,000 particles, 4000 steps,
dt=0.02ns, analytical Enge M=0 with all six coefficients nonzero, RF/errors/
kickers off, transverse SC on, 128^3 grid and SC every 20 steps. All versions
used the same initial particles, SC solver and FFTW wisdom. Timing includes
the real tracking loop, synchronization, diagnostics and thousand-step logs,
and excludes initialization/JIT warmup.

| Version | Mean 4000-step time | Mean per 1000 steps |
|---|---:|---:|
| General RK4, two ABBA measurements | 81.9235 s | 20.4809 s |
| Complete fused RK4, two ABBA measurements | 43.6564 s | 10.9141 s |
| Prior specialized kernel, one measurement | 38.5861 s | 9.6465 s |

The complete kernel was 1.87655x faster than general RK4 in this case and
13.14% slower than the specialized kernel's single measurement. All four
general/fused measurements had identical complete 50-rank state SHA256s.
This is not a portable speed guarantee or long-term tune/DA/loss validation.

## Reproducing reference checks

From a checkout with the history containing `ad6a853`, enable src/examples:

```bash
source ./SetEnvCmd.sh
python tools/tool_prepare_rk4_reference.py
python tools/tool_test_rk4_full.py --implementation reference --case-index 1 --output output/rk4_reference
python tools/tool_test_rk4_full.py --implementation general --case-index 1 --output output/rk4_reference
python tools/tool_test_rk4_full.py --implementation fused --case-index 1 --output output/rk4_reference
python tools/tool_compare_rk4_reference.py --directory output/rk4_reference --mpi 1
mpiexec -n 2 python tools/tool_test_rk4_dispatch.py
```

Omit `--case-index` to run all 28 configurations; it can take time to compile
each physics combination. Reference preparation refuses to overwrite an
existing directory. The summary records the original frozen-source comparison;
the Git-pinned reference has identical numerical ASTs for the relevant modules.

Large raw logs, arrays, maps, private machine paths and development experiments
are excluded from Git. See [the full implementation guide](../../docs/rk4_fusion.md).

## Subsequent finite-turn regression

See [the 512-turn DA/tune record](../rk4_longterm/README.md) for additional no-SC long-tracking checks of this exact numerical source. Long SC tune was stopped at the user's request and is not claimed as completed. The original short-test and timing conditions above remain unchanged.
