# Finite-turn DA and tune regression before main integration

The candidate is Git commit `7157330dc5abb7f0449c5711d2e5d2339b9b7a27`. No numerical source changed during
this acceptance round. The time-domain reference is `ad6a853`, before
extracting shared scalar fields, with its general RK4 explicitly selected.
The angular-DA reference is main commit `0f553e6`. Each version ran in an
independent Python process from a Git snapshot and used the same saved
initial particles and field coefficients. Source and input SHA256s were
checked, and complete downloaded arrays were compared independently. Git
archive on Windows exported CRLF line endings; all tested source files were
also compared after LF normalization against their pinned Git contents.
No source-content difference remained. The hashes below identify Git blobs;
the evidence archive retains the separate raw tested-file hashes.

## Time-domain DA and section tunes

Sigmoid and six-nonzero-coefficient Enge, loaded Taylor order M=2, 300 and
600 MeV, 512 turns, four MPI particle shards, 612 polar-grid launches plus
nine small-amplitude probes per case. The polar grid is 9 directions x
17 amplitude radii x four phase pairs (0,0), (90,0), (0,90), (90,90) degrees.
The maximum total CS invariant is 8000 in the project's pi mm mrad numerical
convention; no additional pi factor is applied.

Each particle was advanced with the production time-RK4 single-step and
post-step APIs until loss or 512 actual crossings of the same azimuthal
section. The time step was the reference closed-orbit period / 8192.
Section states were interpolated at each actual crossing, rather than
sampling after a fixed number of time steps. RF, SC, errors and kickers
were off. Calculation bounds were 10.8 <= r <= 12.2 m, |z| <= 0.1 m.

| Model and energy/MeV | Original survivors | Classification differences | Maximum fractional tune difference |
|---|---:|---:|---:|
| sigmoid_300 | 415/612 | 0 | 0.000e+00 |
| sigmoid_600 | 413/612 | 0 | 0.000e+00 |
| enge_300 | 408/612 | 0 | 1.312e-07 |
| enge_600 | 413/612 | 0 | 1.021e-08 |

All sampled directional DA bins agree. First-loss steps, reasons, complete
states and section trajectories were also checked; the compact summary
below records exact equality separately from floating-point differences.
The boundary is the last stable radial sample before the first unstable
sample along each amplitude direction; outer stable islands do not extend
that boundary. Directions with no failed outer sample are censored lower
bounds at the scan limit, not measured limiting apertures.
Maximum stable small-probe radial/vertical section difference:
`1.927443e-09 m`. Maximum tune difference: `1.311949e-07`
(predeclared tolerance 1e-5). Small-probe FFT tunes were also checked against
independently calculated cell-matrix linear tunes, with tolerance .002.
The sigmoid complete states and section arrays are bitwise identical.
Enge high-amplitude trajectories are not bitwise identical: the largest
final position differences are 51.80 micrometres at 300 MeV and 6.81
micrometres at 600 MeV. Their survival classifications and first-loss steps
are unchanged. These larger-orbit differences are reported separately from
the small-probe acceptance; no universal trajectory-equality claim is made.

Tunes use linear detrending and a Hann-window FFT peak followed by continuous frequency fitting
over 512 section samples, excluding frequencies below one cycle per window.
Real-coordinate spectra have fractional aliases;
displayed full tunes use the branch nearest the cell-matrix linear tune.
This branch choice is not an independent measurement of the integer tune.

## Standard angular DA

The existing `FFAG_DA.track_fixed_energy_da` API was also exercised at
300/600 MeV, sigmoid M=2, 200 turns and 8192 angular steps per turn, with
the same 612-point grid and bounds. It continues to use angular RK4, not
the fused time integrator. Both energies had zero classification differences
and identical sampled directional DA bins against the main snapshot.

## Space charge and limits

The requested 128-turn SC tune jobs were stopped at the user's request to
avoid additional runtime. Their partial trajectories are excluded from
acceptance; no completed long-term SC-tune comparison is claimed here.
The previous SC field/MPI/interface and coupled short-tracking checks remain
as documented in [the complete-kernel report](../rk4_full/README.md).
Before cancellation, an additional short test completed 40960 steps with
8192 particles at two MPI ranks (five reference periods), saving two section
crossings. Complete final states and saved section arrays were bitwise
identical between general and fused RK4 with the same optimized SC solver.
Two crossings do not provide a long-term SC tune measurement.

These results are finite-grid, finite-turn implementation regression checks.
They do not establish infinite-time DA, physical vacuum-chamber acceptance,
all transverse phases, RF/SC long-term accuracy, all field models or numerical
convergence of every high-amplitude orbit. Directions without a failed outer
sample remain censored lower bounds. Concurrent test wall times are not a
controlled performance comparison; use the prior 50-rank timing evidence.

Full drivers, frozen maps, original logs, particle arrays, comparisons and
figures are retained in the local/HPC `da_tune_20261210` evidence archive,
outside Git. The main test controller records a nonzero child status because
SC was intentionally stopped; acceptance uses twelve completed DA run
records and the actual numerical comparisons, not scheduler status alone.

## Source hashes

| Numerical source | SHA256 |
|---|---|
| `src/FFAG_Field.py` | `bf649146caffac1841238820c49a065d525f2488e0dc0965d06d01d656ebd6d1` |
| `src/FFAG_Field_Kernels.py` | `ec37921aa8f4c6460ecfecb188e4921383b30037a9dbb74a2c3ed4dea1b140d4` |
| `src/FFAG_Fringe.py` | `31b2339dd6bda71c779ffc7b6e12928db57ac4be1dc6a4930a103aea02e32c35` |
| `src/FFAG_MathTools.py` | `7742ebde27f1713146d7eeb4e6f45165838dec0e6e1a353176a166506d861cbe` |
| `src/FFAG_Utils.py` | `1033e6e080f6a5676626ce4022c78e586240ce1754a2a3ef2c4d3f6eb6c62556` |
| `src/FFAG_RK4_Fused.py` | `faf55cf05e70b33ab118ade867081c9fdac970e2150048cee926668c9d0b8615` |
| `src/FFAG_track.py` | `a70d61f9a46e4d7bcc1776e2862475bbdabee9f302ebf9b791a690ea8683f536` |

## Compact measured results

```json
{
  "records": [
    {
      "case": "time_sigmoid_300",
      "arrays": {
        "state": {
          "equal": true,
          "maximum_absolute": 0.0
        },
        "alive": {
          "equal": true,
          "maximum_absolute": 0.0
        },
        "loss_turn": {
          "equal": true,
          "maximum_absolute": 0.0
        },
        "loss_step": {
          "equal": true,
          "maximum_absolute": 0.0
        },
        "reason": {
          "equal": true,
          "maximum_absolute": 0.0
        },
        "sections": {
          "equal": true,
          "maximum_absolute": 0.0
        },
        "crossings": {
          "equal": true,
          "maximum_absolute": 0.0
        }
      },
      "survived": 415,
      "final_rz_max_m": 0.0,
      "final_vrz_max_m_per_s": 0.0,
      "classification_differences": 0,
      "completed_survivor_crossings": 512,
      "DA_equal": true,
      "boundary_emit_total": [
        8000.000000000001,
        8000.000000000001,
        5281.250000000001,
        3125.0,
        2000.0000000000002,
        1531.2500000000002,
        1125.0000000000005,
        1125.0000000000005,
        1125.0000000000005
      ],
      "boundary_censored": [
        true,
        true,
        false,
        false,
        false,
        false,
        false,
        false,
        false
      ],
      "maximum_tune_difference": 0.0,
      "small_amplitude_vs_linear": [
        {
          "particle": 613,
          "plane": "r",
          "measured_Q": 3.2331268523652685,
          "linear_Q": 3.2331268103202824,
          "difference": 4.2044986159339715e-08
        },
        {
          "particle": 613,
          "plane": "z",
          "measured_Q": 2.812311964983217,
          "linear_Q": 2.8123119837250985,
          "difference": 1.8741881380179848e-08
        },
        {
          "particle": 614,
          "plane": "r",
          "measured_Q": 3.233126917149283,
          "linear_Q": 3.2331268103202824,
          "difference": 1.0682900075664747e-07
        },
        {
          "particle": 614,
          "plane": "z",
          "measured_Q": 2.8123122768947892,
          "linear_Q": 2.8123119837250985,
          "difference": 2.9316969074599797e-07
        },
        {
          "particle": 615,
          "plane": "r",
          "measured_Q": 3.2331210127893906,
          "linear_Q": 3.2331268103202824,
          "difference": 5.79753089180457e-06
        },
        {
          "particle": 615,
          "plane": "z",
          "measured_Q": 2.8123434606202418,
          "linear_Q": 2.8123119837250985,
          "difference": 3.147689514326757e-05
        }
      ],
      "probe_rz_max_m": 0.0,
      "probe_relative_velocity_difference": 0.0
    },
    {
      "case": "time_sigmoid_600",
      "arrays": {
        "state": {
          "equal": true,
          "maximum_absolute": 0.0
        },
        "alive": {
          "equal": true,
          "maximum_absolute": 0.0
        },
        "loss_turn": {
          "equal": true,
          "maximum_absolute": 0.0
        },
        "loss_step": {
          "equal": true,
          "maximum_absolute": 0.0
        },
        "reason": {
          "equal": true,
          "maximum_absolute": 0.0
        },
        "sections": {
          "equal": true,
          "maximum_absolute": 0.0
        },
        "crossings": {
          "equal": true,
          "maximum_absolute": 0.0
        }
      },
      "survived": 413,
      "final_rz_max_m": 0.0,
      "final_vrz_max_m_per_s": 0.0,
      "classification_differences": 0,
      "completed_survivor_crossings": 512,
      "DA_equal": true,
      "boundary_emit_total": [
        8000.000000000001,
        8000.000000000001,
        5281.250000000001,
        3125.0,
        2000.0000000000002,
        1531.2500000000002,
        1125.0000000000005,
        1125.0000000000005,
        1125.0000000000005
      ],
      "boundary_censored": [
        true,
        true,
        false,
        false,
        false,
        false,
        false,
        false,
        false
      ],
      "maximum_tune_difference": 0.0,
      "small_amplitude_vs_linear": [
        {
          "particle": 613,
          "plane": "r",
          "measured_Q": 3.2331285221677715,
          "linear_Q": 3.2331283426720456,
          "difference": 1.7949572583830786e-07
        },
        {
          "particle": 613,
          "plane": "z",
          "measured_Q": 2.8123537921369626,
          "linear_Q": 2.812353777413378,
          "difference": 1.4723584573772541e-08
        },
        {
          "particle": 614,
          "plane": "r",
          "measured_Q": 3.233128453006018,
          "linear_Q": 3.2331283426720456,
          "difference": 1.1033397218085383e-07
        },
        {
          "particle": 614,
          "plane": "z",
          "measured_Q": 2.8123542719240597,
          "linear_Q": 2.812353777413378,
          "difference": 4.945106817366707e-07
        },
        {
          "particle": 615,
          "plane": "r",
          "measured_Q": 3.2331257527351887,
          "linear_Q": 3.2331283426720456,
          "difference": 2.58993685697817e-06
        },
        {
          "particle": 615,
          "plane": "z",
          "measured_Q": 2.81240215948661,
          "linear_Q": 2.812353777413378,
          "difference": 4.838207323221155e-05
        }
      ],
      "probe_rz_max_m": 0.0,
      "probe_relative_velocity_difference": 0.0
    },
    {
      "case": "time_enge_300",
      "arrays": {
        "state": {
          "equal": false,
          "maximum_absolute": 1016.4349273606203
        },
        "alive": {
          "equal": true,
          "maximum_absolute": 0.0
        },
        "loss_turn": {
          "equal": false,
          "maximum_absolute": 3.53225004801061e-10
        },
        "loss_step": {
          "equal": true,
          "maximum_absolute": 0.0
        },
        "reason": {
          "equal": true,
          "maximum_absolute": 0.0
        },
        "sections": {
          "equal": false,
          "maximum_absolute": 2910.850584522821
        },
        "crossings": {
          "equal": true,
          "maximum_absolute": 0.0
        }
      },
      "survived": 408,
      "final_rz_max_m": 5.1797777809555606e-05,
      "final_vrz_max_m_per_s": 1016.4349273606203,
      "classification_differences": 0,
      "completed_survivor_crossings": 512,
      "DA_equal": true,
      "boundary_emit_total": [
        8000.000000000001,
        8000.000000000001,
        5281.250000000001,
        3125.0,
        2000.0000000000002,
        1531.2500000000002,
        1125.0000000000005,
        781.25,
        500.00000000000006
      ],
      "boundary_censored": [
        true,
        true,
        false,
        false,
        false,
        false,
        false,
        false,
        false
      ],
      "maximum_tune_difference": 1.3119491374183334e-07,
      "small_amplitude_vs_linear": [
        {
          "particle": 613,
          "plane": "r",
          "measured_Q": 3.233561834064874,
          "linear_Q": 3.233561826799338,
          "difference": 7.2655361726958745e-09
        },
        {
          "particle": 613,
          "plane": "z",
          "measured_Q": 2.8208826171687815,
          "linear_Q": 2.82088262913144,
          "difference": 1.196265841940658e-08
        },
        {
          "particle": 614,
          "plane": "r",
          "measured_Q": 3.2335618710876797,
          "linear_Q": 3.233561826799338,
          "difference": 4.428834188274777e-08
        },
        {
          "particle": 614,
          "plane": "z",
          "measured_Q": 2.8208829320895643,
          "linear_Q": 2.82088262913144,
          "difference": 3.0295812436520464e-07
        },
        {
          "particle": 615,
          "plane": "r",
          "measured_Q": 3.2335658545842616,
          "linear_Q": 3.233561826799338,
          "difference": 4.027784923810174e-06
        },
        {
          "particle": 615,
          "plane": "z",
          "measured_Q": 2.82091451057392,
          "linear_Q": 2.82088262913144,
          "difference": 3.1881442480230504e-05
        }
      ],
      "probe_rz_max_m": 1.2306848873322451e-09,
      "probe_relative_velocity_difference": 4.5131213690140576e-10
    },
    {
      "case": "time_enge_600",
      "arrays": {
        "state": {
          "equal": false,
          "maximum_absolute": 218.65209529176354
        },
        "alive": {
          "equal": true,
          "maximum_absolute": 0.0
        },
        "loss_turn": {
          "equal": false,
          "maximum_absolute": 4.297362465877086e-11
        },
        "loss_step": {
          "equal": true,
          "maximum_absolute": 0.0
        },
        "reason": {
          "equal": true,
          "maximum_absolute": 0.0
        },
        "sections": {
          "equal": false,
          "maximum_absolute": 512.9175950134995
        },
        "crossings": {
          "equal": true,
          "maximum_absolute": 0.0
        }
      },
      "survived": 413,
      "final_rz_max_m": 6.805761421358608e-06,
      "final_vrz_max_m_per_s": 218.65209529176354,
      "classification_differences": 0,
      "completed_survivor_crossings": 512,
      "DA_equal": true,
      "boundary_emit_total": [
        8000.000000000001,
        8000.000000000001,
        4500.000000000002,
        3125.0,
        2000.0000000000002,
        1531.2500000000002,
        1125.0000000000005,
        1125.0000000000005,
        1125.0000000000005
      ],
      "boundary_censored": [
        true,
        true,
        false,
        false,
        false,
        false,
        false,
        false,
        false
      ],
      "maximum_tune_difference": 1.0210214340666823e-08,
      "small_amplitude_vs_linear": [
        {
          "particle": 613,
          "plane": "r",
          "measured_Q": 3.2335648249675586,
          "linear_Q": 3.2335648225551137,
          "difference": 2.4124449105045187e-09
        },
        {
          "particle": 613,
          "plane": "z",
          "measured_Q": 2.820967011152644,
          "linear_Q": 2.8209670200296153,
          "difference": 8.876971158144897e-09
        },
        {
          "particle": 614,
          "plane": "r",
          "measured_Q": 3.233564768028792,
          "linear_Q": 3.2335648225551137,
          "difference": 5.4526321680015144e-08
        },
        {
          "particle": 614,
          "plane": "z",
          "measured_Q": 2.8209674868807575,
          "linear_Q": 2.8209670200296153,
          "difference": 4.668511421890287e-07
        },
        {
          "particle": 615,
          "plane": "r",
          "measured_Q": 3.233559199934858,
          "linear_Q": 3.2335648225551137,
          "difference": 5.622620255607558e-06
        },
        {
          "particle": 615,
          "plane": "z",
          "measured_Q": 2.821015295798125,
          "linear_Q": 2.8209670200296153,
          "difference": 4.827576850985338e-05
        }
      ],
      "probe_rz_max_m": 1.9274430940185994e-09,
      "probe_relative_velocity_difference": 7.231015874289881e-10
    },
    {
      "case": "angular_sigmoid_300",
      "arrays": {
        "state": {
          "equal": false,
          "maximum_absolute": 9.606709004683633e-10
        },
        "alive": {
          "equal": true,
          "maximum_absolute": 0.0
        },
        "loss_turn": {
          "equal": true,
          "maximum_absolute": 0.0
        },
        "reason": {
          "equal": true,
          "maximum_absolute": 0.0
        }
      },
      "classification_differences": 0,
      "DA_equal": true
    },
    {
      "case": "angular_sigmoid_600",
      "arrays": {
        "state": {
          "equal": false,
          "maximum_absolute": 2.1165389406385682e-10
        },
        "alive": {
          "equal": true,
          "maximum_absolute": 0.0
        },
        "loss_turn": {
          "equal": true,
          "maximum_absolute": 0.0
        },
        "reason": {
          "equal": true,
          "maximum_absolute": 0.0
        }
      },
      "classification_differences": 0,
      "DA_equal": true
    }
  ],
  "long_SC_tune": "skipped at user request",
  "failures": [],
  "comparison_sha256": "fd08302c1c52deb3c676fa63d07a7f51c6d0fc456aa35698f2e03db0c270b2e4"
}
```
