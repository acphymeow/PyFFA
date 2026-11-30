"""Production Enge integration checks. Run after SetEnvCmd.ps1/SetEnvCmd.sh.

python tools/tool_test_enge_production.py
Optional full-resolution generated-map check:
python tools/tool_test_enge_production.py --full-map-dir PATH
No pre-generated JSON or map data are required for the default checks.
Test outputs are isolated under output/validation/enge_fringe.
mpmath is used only for independent high-precision test references.
"""

import argparse
import copy
import json
from pathlib import Path
import runpy

import mpmath as mp
import numba
import numpy as np
from numpy.polynomial import Polynomial

from FFAG_Field import FFAG_Bfield_analytical
from FFAG_Fringe import read_fringe_config
from FFAG_HighOrder import BmapParams_to_ConvexParams, Generate_F, Generate_Bmaps_Serial
from FFAG_ParasAndConversion import FFAG_GlobalParameters, FFAG_ConversionTools
from FFAG_track import FunctionForSEOUnified


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT/"output/validation/enge_fringe"
COMPONENTS = (("Br", "Br_Taylor_coeff"), ("Bz", "Bz_Taylor_coeff"), ("Bfi", "Bfi_Taylor_coeff"))


def evaluate(field, r, theta, z, higher=True):
    r, theta, z = np.broadcast_arrays(r, theta, z)
    r, theta, z = (np.array(a.ravel(), copy=True) for a in (r, theta, z))
    bz, br, bt = (np.zeros_like(r) for _ in range(3))
    flags = np.ones_like(r)
    field.GetBfields(r, theta, z, flags, flags, bz, br, bt)
    if higher and field.max_order:
        field.AddHigherOrderBmaps(r, theta, z, bz, br, bt, field.max_order)
    return np.stack((br, bz, bt))


def make_case(base, name, model, coefficients):
    cfg = copy.deepcopy(base)
    directory = OUTPUT/name
    directory.mkdir(parents=True, exist_ok=True)
    cfg["config"].update(folder=str(directory), expand_order=2)
    b = cfg["Bmap"]
    b.update(fringe_model=model, enge_coefficients=coefficients,
             rmin_max_step_m=[10.8, 12.2, .1], theta_step_rad=float(np.deg2rad(.05)),
             Bmean=None, r_axis=None)
    path = directory/"config_Bmap.json"
    path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    field = FFAG_Bfield_analytical(str(path), 0, AddNumricalMap=False)
    params = BmapParams_to_ConvexParams(b)
    coefficients = Generate_Bmaps_Serial(2, field.r_axis, field.fi_axis, params,
                    Polynomial(field.s_rad_polynomial[::-1]), tuple(b["coefficients_tupel"]))
    for (component, key), values in zip(COMPONENTS, coefficients):
        for n, array in enumerate(values):
            np.savez(directory/f"{component}_order_{n}.npz", **{key: array})
    loaded = FFAG_Bfield_analytical(str(path), 2, AddNumricalMap=True)
    return loaded, params, coefficients


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full-map-dir")
    args = parser.parse_args()
    numba.set_num_threads(min(4, numba.get_num_threads()))
    OUTPUT.mkdir(parents=True, exist_ok=True)
    base = runpy.run_path(str(ROOT/"examples/config_Bmap.py"))["config_data"]
    if base["Bmap"]["Type"] != "SCALE":
        raise ValueError("These reference checks require the SCALE template")
    base["Bmap"]["coefficients_tupel"] = [base["Bmap"]["B0_T"], base["Bmap"]["k_value"]]
    linear = [[0, 1, 0, 0, 0, 0], [0, 1, 0, 0, 0, 0]]
    nonlinear = [[.12, 1, 0, .04, 0, .001], [-.08, 1.1, 0, .06, 0, .0015]]
    sigmoid, sig_params, sig_coeff = make_case(base, "sigmoid_M2", "sigmoid", linear)
    enge, enge_params, enge_coeff = make_case(base, "enge_linear_M2", "enge", linear)
    nonlin, nonlin_params, nonlin_coeff = make_case(base, "enge_nonlinear_M2", "enge", nonlinear)
    theta = enge.fi_axis
    coefficient_field_error = 0.
    for sig_arrays, enge_arrays, component in zip(sig_coeff, enge_coeff, range(3)):
        for n in range(3):
            power = 2*n if component == 1 else 2*n+1
            coefficient_field_error = max(coefficient_field_error,
                float(np.max(abs(sig_arrays[n]-enge_arrays[n]))*.02**power))
    assert coefficient_field_error < 1e-8
    print("PASS: linear Enge vs sigmoid Taylor coefficients through M=2", flush=True)

    # Independently differentiate the original two-edge formula in 70-digit arithmetic.
    mp.mp.dps = 70
    scale = min(p[2]/16 for p in nonlin_params)
    derivative_error = 0.
    def edge(eta, cs):
        return 1/(1+mp.exp(sum(mp.mpf(c)*eta**j for j, c in enumerate(cs))))
    def reference_profile(u):
        return sum(mp.mpf(strength*sign)*edge((mp.mpf(x0)-u)/mp.mpf(width/16), nonlinear[0])
                   * edge((u-mp.mpf(x1))/mp.mpf(width/16), nonlinear[1])
                   for x0, x1, width, (strength, sign) in nonlin_params)
    for u in np.deg2rad([5.8, 10.2, 14.1, 16.7]):
        for n in range(8):
            ref = mp.diff(reference_profile, mp.mpf(float(u)), n)
            actual = nonlin_params.evaluate(np.array([u]), n)[1][0]
            scaled_ref = float(ref)*scale**n
            derivative_error = max(derivative_error,
                abs(actual*scale**n-scaled_ref)/(1+abs(scaled_ref)))
    assert derivative_error < 1e-8, derivative_error
    print("PASS: nonlinear full-profile derivatives 0..7 vs mpmath", flush=True)

    node_errors = {}
    for label, field, arrays in (("sigmoid", sigmoid, sig_coeff), ("enge_linear", enge, enge_coeff),
                                  ("enge_nonlinear", nonlin, nonlin_coeff)):
        r, t = np.meshgrid(field.r_axis, field.fi_axis, indexing="ij")
        z = .02
        actual = evaluate(field, r, t, z)
        target = np.stack([sum(array*z**(2*n if i == 1 else 2*n+1) for n, array in enumerate(values))
                            for i, values in enumerate(arrays)]).reshape(3, -1)
        error = float(np.max(abs(actual-target)))
        node_errors[label] = error
        print(f"M=2 production node consistency, {label}: {error:.6e} T", flush=True)
        assert error < 1e-9, (label, error)
    np.testing.assert_allclose(evaluate(sigmoid, r, t, .02), evaluate(enge, r, t, .02), atol=1e-8, rtol=1e-8)

    # Independent cylindrical Laplacian of GetBz checks high-order generator geometry/signs.
    radius = nonlin.r_axis[len(nonlin.r_axis)//2]
    hr, ht = 1e-4, 2e-6
    def b0(r, t):
        return nonlin.GetBz(np.full_like(t, r), t)
    center = b0(radius, theta)
    rp, rm = b0(radius+hr, theta), b0(radius-hr, theta)
    lap = (rp-2*center+rm)/hr**2 + (rp-rm)/(2*hr*radius) + (b0(radius, theta+ht)-2*center+b0(radius, theta-ht))/(ht**2*radius**2)
    u = np.mod(theta-np.polyval(nonlin.s_rad_polynomial, radius), 2*np.pi/nonlin.Nsectors)
    mask = (u>.001)&(u<2*np.pi/nonlin.Nsectors-.001)
    expected = -.5*lap[mask]
    actual = nonlin_coeff[1][1][len(nonlin.r_axis)//2][mask]
    lap_error = float(np.linalg.norm(actual-expected)/np.linalg.norm(expected))
    assert lap_error < 2e-5, lap_error

    # Explicitly exercise SEO/tracking dispatch, including loaded higher-order maps.
    gp = FFAG_GlobalParameters()
    momentum = FFAG_ConversionTools().Ek2P(300.)
    state = np.array([11.9, .01, .015, -.002, momentum, 0.])
    gp.Bmap = sigmoid
    old_rhs = FunctionForSEOUnified(.23, state, gp)
    gp.Bmap = enge
    new_rhs = FunctionForSEOUnified(.23, state, gp)
    np.testing.assert_allclose(old_rhs, new_rhs, atol=1e-10, rtol=1e-10)
    gp.Bmap = nonlin
    assert np.all(np.isfinite(FunctionForSEOUnified(.23, state, gp)))
    for field in (enge, nonlin):
        flags = np.array([1., 0., 1.]); alive = np.array([1., 1., 0.])
        bz, br, bt = (np.full(3, 7.) for _ in range(3))
        field.GetBfields(np.full(3, 11.9), np.full(3,.23), np.full(3,.01), flags, alive, bz, br, bt)
        for a in (bz, br, bt):
            np.testing.assert_array_equal(a[1:], 7.)
    for bad in ({}, {"fringe_model":"bad"}, {"fringe_model":"enge","enge_coefficients":[0,1]}):
        try:
            read_fringe_config(bad)
        except (KeyError, ValueError):
            pass
        else:
            raise AssertionError("Invalid fringe configuration accepted")

    report = dict(linear_coefficient_field_error_T=coefficient_field_error,
                  high_precision_profile_scaled_error=derivative_error, higher_order_node_max_error_T=node_errors,
                  nonlinear_laplacian_relative_L2=lap_error, tracking_rhs_and_active_flags="PASS",
                  invalid_configuration_checks="PASS", result="PASS")
    if args.full_map_dir:
        directory = Path(args.full_map_dir)
        full_config = json.loads((directory/"config_Bmap.json").read_text(encoding="utf-8"))
        if (full_config["Bmap"]["fringe_model"] != "enge"
                or not np.array_equal(full_config["Bmap"]["enge_coefficients"], linear)):
            raise ValueError("--full-map-dir requires a linear-equivalent Enge map")
        field = FFAG_Bfield_analytical(str(directory/"config_Bmap.json"), 0, AddNumricalMap=False)
        full_config["Bmap"]["fringe_model"] = "sigmoid"
        baseline_path = OUTPUT/"sigmoid_full_reference.json"
        baseline_path.write_text(json.dumps(full_config, indent=2), encoding="utf-8")
        baseline = FFAG_Bfield_analytical(str(baseline_path), 0, AddNumricalMap=False)
        maxima = np.zeros(3)
        for start in range(0, field.r_size, 24):
            rr, tt = np.meshgrid(field.r_axis[start:start+24], field.fi_axis, indexing="ij")
            maxima = np.maximum(maxima, np.max(abs(evaluate(field, rr, tt, .05)-evaluate(baseline, rr, tt, .05)),axis=1))
        maps = []
        for component, key in COMPONENTS:
            with np.load(directory/f"{component}_order_0.npz") as loaded:
                maps.append(loaded[key])
        map_maxima = np.zeros(3)
        for start in range(0, field.r_size, 24):
            rr, tt = np.meshgrid(field.r_axis[start:start+24], field.fi_axis, indexing="ij")
            expected = evaluate(field, rr, tt, .05)
            actual = np.stack([a[start:start+24]*(1 if i == 1 else .05) for i,a in enumerate(maps)]).reshape(3,-1)
            map_maxima = np.maximum(map_maxima, np.max(abs(actual-expected),axis=1))
        assert np.max(maxima)<1e-10 and np.max(map_maxima)<1e-10
        report.update(full_grid_shape=[field.r_size,field.fi_size],
                      full_grid_Enge_vs_sigmoid_max_T=maxima.tolist(), full_grid_map_vs_Enge_max_T=map_maxima.tolist())
    (OUTPUT/"validation.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(json.dumps(report,indent=2),flush=True)


if __name__ == "__main__":
    main()
