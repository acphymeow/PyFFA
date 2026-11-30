# Enge fringe fields

PyFFA supports `sigmoid` and `enge` edges in the analytical field model. Enge profiles are evaluated by the production `GetBz` and `GetBfields` interfaces and by the existing high-order Taylor-map generator. The tabulated OPERA 3D field model uses its supplied field data and does not use these edge parameters.

## Configuration

Keep the existing lattice parameters in `examples/config_Bmap.py` and add:

```python
Bmap['fringe_model'] = 'enge'
Bmap['enge_coefficients'] = (
    (0., 1., 0., 0., 0., 0.),  # Entrance c0..c5
    (0., 1., 0., 0., 0., 0.),  # Exit c0..c5
)
```

`fringe_model` is required and accepts exactly `sigmoid` or `enge`. For Enge, `enge_coefficients` is a finite array of shape `(2, 6)`. Row 0 controls the entrance; row 1 controls the exit. Each row is ordered from the constant coefficient to the fifth-degree coefficient. Both rows are shared by all nonzero magnets; per-magnet Enge coefficients are not implemented.

The current linear coefficients reproduce the original sigmoid model. Higher coefficients can change the field shape and should be fitted to measured or finite-element fields before use as a magnet model. The nonlinear coefficients in the tests are numerical examples, not a fitted magnet.

To select the original edge formula, use `Bmap['fringe_model'] = 'sigmoid'`. The Enge coefficient key is then unused. Missing model keys and invalid Enge coefficient shapes raise errors.

## Angular normalization and entrance/exit composition

For a magnet occupying cell-local angular positions `x0` to `x1`, the existing configuration gives

```text
cell_angle = 2*pi / NSector
magnet_angle = cell_angle * interval_1[i]
W0 = magnet_angle * fringe_width_1[i]
ell = W0 / 16
```

All angles in these expressions are in radians. Nonzero magnets require positive `W0`. Define

$$
E(\eta)=\frac{1}{1+\exp P(\eta)},\qquad
P(\eta)=\sum_{j=0}^{5}c_j\eta^j.
$$

The contribution of each magnet to the flutter profile is

$$
F_i(u)=a_i\,
E_{\rm in}\!\left(\frac{x_0-u}{\ell}\right)
E_{\rm out}\!\left(\frac{u-x_1}{\ell}\right),
$$

where `a_i` is the configured signed strength. Contributions are summed over magnets. With `P(eta)=eta`, the rising and falling factors have the original sigmoid steepness `16/W0`.

This is an angular model. `ell` is not a distance normal to the magnet edge. The spiral phase, radial field amplitude, edge positions, polarity, and strength continue to use the existing configuration and geometry. The amplitude reference radius `R0_m` does not change the existing spiral phase origin.

## Generate and use maps

From the repository root, enable the environment:

```powershell
. ./SetEnvCmd.ps1
```

On Linux/HPC use `source ./SetEnvCmd.sh`. Set a new `config['folder']` in the template if previous maps must be retained, then use the normal workflow:

```bash
python examples/config_Bmap.py
python examples/main_Bmap.py -j config_Bmap.json
```

`config_Bmap.py` writes the generation JSON in the working directory. The generator saves the selected fringe model and coefficients in the output directory's `config_Bmap.json`, together with the usual `Br_order_n.npz`, `Bz_order_n.npz`, and `Bfi_order_n.npz` files. Point the SEO/tracking configuration at that map directory as usual.

Changing coefficients or the edge model requires regeneration of the map and its metadata together. Editing only the metadata of an existing higher-order map can combine inconsistent base fields and Taylor coefficients.

`config['expand_order']=M` keeps `Bz` through `z^(2M)` and `Br/Btheta` through `z^(2M+1)`. The template still uses `M=0`. In particular, `Br_order_0.npz` and `Bfi_order_0.npz` store coefficients of `z`, in T/m; they are not transverse fields on the median plane. The tracking Taylor order must not exceed the generated order.

For an existing sigmoid map, first back up its saved `config_Bmap.json`, then explicitly add the following within its `Bmap` block to identify the original formula:

```json
"fringe_model": "sigmoid"
```

This metadata addition does not regenerate or correct old coefficient arrays. Regeneration is needed to obtain the consistency fixes described below. Large local maps and generated JSON files remain excluded from Git; this commit does not ship or overwrite those datasets. External/HPC copies of old configurations need the same explicit model key.

## Implementation and consistency fixes

| Location | Responsibility |
|---|---|
| `src/FFAG_Fringe.py` | Stable Enge values, first derivatives, Bell-polynomial higher derivatives, and the Numba tracking kernel |
| `src/FFAG_Field.py` | Model selection in `GetBz`/`GetBfields` and interpolation of higher-order maps |
| `src/FFAG_HighOrder.py` | Entrance/exit product differentiation and the existing cylindrical derivative/Laplacian chain |
| `examples/main_Bmap.py` | Reuses the runtime spiral-phase polynomial when generating coefficients |

The generator evaluates the continuous shifted angle modulo one cell instead of rolling an angular array by an integer number of grid samples. The cell endpoint is therefore treated using the same periodic coordinate convention as runtime evaluation. Generation also reuses the runtime spiral-phase fit and coefficient representation. Radial interpolation uses `r_axis[1]-r_axis[0]`, the actual spacing of the generated `linspace`, rather than its potentially different nominal configuration step.

These changes remove the generation/runtime phase mismatch and the corresponding high-order interpolation indexing error. The stored map is still discrete; interpolation away from its nodes has a separate discretization error. Finite-order off-plane fields also retain truncation error and require convergence checks over the intended beam aperture. Periodic coordinate folding does not establish smoothness of an arbitrary profile across the sector cut.

## Verification

The default checks build isolated configurations and small maps from the checked-in SCALE template. They do not require `config_Bmap.json`, `Bmaps/`, or other simulation data to be present in a fresh checkout. `mpmath` is an additional test dependency; it is not required by production Enge evaluation.

```bash
python -m pip install mpmath
python tools/tool_test_bmap_phase.py
python tools/tool_test_enge_production.py
```

Reports and temporary maps are written below the Git-ignored `output/validation/` directory. The checks cover:

- Fractional and negative phase shifts, periodic endpoints, and sigmoid derivatives through order 5.
- Linear Enge/sigmoid equivalence through Taylor index `M=2`.
- Nonlinear entrance/exit product derivatives through order 7 against 70-digit `mpmath` references.
- Nonlinear cylindrical-Laplacian coefficients against independent finite differences, away from the existing sector cut.
- Reconstruction at map nodes through the production field and higher-order interpolation interfaces.
- Tracking RHS dispatch, inactive-particle flags, and invalid configuration errors.

For a separately generated full-resolution **linear-equivalent Enge** map:

```bash
python tools/tool_test_enge_production.py --full-map-dir /path/to/generated/map
```

This optional check compares all nodes against a sigmoid reference built from that map's own configuration, then checks stored coefficients against Enge runtime queries at `z=50 mm`. It does not assume a particular local `Bmaps/Bmap_test` directory. The JSON report lists component errors in `(Br, Bz, Btheta)` order. It checks `M=0`; the default tests separately check higher-order reconstruction on smaller grids.

Reference checks for the current 16-sector SCALE lattice used 1,400 radial by 4,501 angular nodes. Linear Enge/sigmoid differences were at the level of `7e-16 T`; sampled nonlinear derivative errors were about `1.5e-14` after scaling, and nonlinear Laplacian relative L2 error was about `3.3e-7`. Official multiprocessing generation with nonlinear Enge at `M=2` matched serial generation in the checked case. These are numerical consistency checks, not evidence of a fitted physical magnet or completed long-term beam tracking.
