# Performance validation summary

This directory records the scope and numerical/performance results for the fused-RK4 and slice-distributed SC branch. See [the implementation and support guide](../../docs/performance_fast.md) before use.

The JSON summary records measured values, not a portable speed guarantee. The slice comparison used 200,000 particles and 50 single-threaded MPI ranks on one dual-socket Xeon Gold6258R node. Both variants used the same initial distribution, SEO tables, Enge parameters and FFTW wisdom. Each performed 4000 steps, dt=0.02ns, with a 128^3 grid and SC every20 steps, RF and local LSC disabled.

The slice method returned full rho/phi/Ex/Ez arrays. No diagnostic grid was omitted to inflate speedup. All 200,000 particles survived. The complete 16-column final states, IDs and file hashes were independently checked. Interface coverage additionally includes the existing LSC on/off test at one and two ranks. Raw HPC outputs remain outside Git.
