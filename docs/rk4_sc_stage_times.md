# SC field extrapolation at RK4 stage times

The tracking loop solves SC once per configured `SC_step` integration steps.
It extrapolates each particle's global cylindrical field components from the
two latest valid endpoint samples. RK4 now continues that same extrapolation
at stage offsets 0, dt/2, dt/2 and dt, rather than freezing the step-start
SC vector while reevaluating the external fields. No extra Poisson solves
are required. All three components are retained, including the rotated
transverse contribution to Ephi when the local longitudinal field is disabled.

The change applies to the SC_type=1/2 endpoint-history paths. Startup and
particles without two valid samples use zero field slope. Boris and
SC_type=0 keep their existing behavior. The low-level optional
`sc_slope=None` preserves constant-field single-step calls. The full PIC
scheme is still limited by linear SC extrapolation, not fourth order.

In a 100-turn controlled test with nine deterministic probes, the benchmark
Enge M=2 lattice, no RF, a known linear vertical field Ez=7e6*z V/m, and
20-step field sampling/extrapolation, the four vertical probes' rms phase
area divided by its initial value was:

| Scheme | dt=0.02 ns | dt=0.01 ns |
|---|---:|---:|
| Previous RK4 coupling | 0.706468 | 0.875387 |
| Stage-time extrapolation | 0.999007 | 0.999855 |
| Boris reference | 0.999225 | 0.999932 |

This is a finite-probe diagnostic, not an exact 6D phase-volume calculation
or a full PIC accuracy proof. A production-loop check additionally verified
45 integration steps, exactly three SC solves, zero startup slopes, and the
correct subsequent history derivatives. Existing Enge M=2 dual-harmonic RF
compatibility tests passed for 16 saved arrays with constant SC inputs.

Run the analytic stage-wiring regression after enabling the PyFFA paths:

```bash
python tools/tool_test_rk4_sc_stages.py
```
