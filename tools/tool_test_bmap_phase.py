"""Regression checks for continuous, periodic Bmap generation.

Run from the repository root after SetEnvCmd.ps1 / SetEnvCmd.sh:
    python tools/tool_test_bmap_phase.py
Builds its own sigmoid reference from the checked-in SCALE template.
No pre-generated JSON or map data are required.
"""

import json
from pathlib import Path
import runpy

import numba
import numpy as np
from numpy.polynomial import Polynomial

from FFAG_Field import FFAG_Bfield_analytical, GetB0F_nth_derivative
from FFAG_HighOrder import (
    BmapParams_to_ConvexParams, Generate_F, Generate_F_givenR,
    Generate_Bmaps_Serial,
)


def main():
    numba.set_num_threads(min(4, numba.get_num_threads()))
    root = Path(__file__).resolve().parents[1]
    config = runpy.run_path(str(root/"examples/config_Bmap.py"))["config_data"]
    bmap = config["Bmap"]
    if bmap["Type"] != "SCALE":
        raise ValueError("These phase checks require the SCALE template")
    bmap.update(fringe_model="sigmoid", Bmean=None, r_axis=None,
                coefficients_tupel=[bmap["B0_T"], bmap["k_value"]])
    output = root/"output/validation/bmap_phase"
    output.mkdir(parents=True, exist_ok=True)
    config["config"]["folder"] = str(output)
    config_path = output/"config_Bmap.json"
    config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")
    field = FFAG_Bfield_analytical(str(config_path), 0, AddNumricalMap=False)
    magnets = BmapParams_to_ConvexParams(bmap)
    period = 2*np.pi/bmap["NSector"]
    theta = np.linspace(0, period, 721)
    step = theta[1]-theta[0]
    checks = 0
    for phase in (0., .37*step, -.62*step, 1.7*step, period+.37*step):
        for order in range(6):
            actual = Generate_F(theta, magnets, phase, order)
            expected = GetB0F_nth_derivative(np.mod(theta-phase, period), field.convex_params, order)
            for result, reference in zip(actual, expected):
                np.testing.assert_allclose(result, reference, rtol=1e-10, atol=1e-10)
            checks += 1
    print(f"PASS: {checks} profile/derivative checks, fractional and negative phases, periodic endpoint")

    phase = .37*step
    shifted = Generate_F(theta, magnets, phase, 1)
    whole_cells = Generate_F(theta, magnets, phase+3*period, 1)
    for a, b in zip(shifted, whole_cells):
        np.testing.assert_allclose(a, b, rtol=1e-10, atol=1e-10)
    assert np.max(abs(shifted[0]-Generate_F(theta, magnets, 0., 0)[0])) > 1e-5
    print("PASS: phase periodicity and non-quantized fractional translation")

    polynomial = Polynomial(field.s_rad_polynomial[::-1])
    radius = 11.9
    for a, b in zip(Generate_F_givenR(theta, magnets, radius, polynomial, 1),
                    Generate_F(theta, magnets, polynomial(radius), 1)):
        np.testing.assert_array_equal(a, b)
    print("PASS: radius-dependent profile uses the same continuous phase")

    radii = np.array([11.2, 11.9, 12.2])
    br, bz, bt = Generate_Bmaps_Serial(
        1, radii, theta, magnets, polynomial, tuple(bmap["coefficients_tupel"])
    )
    for i, radius in enumerate(radii):
        rr = np.full_like(theta, radius)
        z = np.full_like(theta, .05)
        flags = np.ones_like(theta)
        bz_ref, br_ref, bt_ref = (np.zeros_like(theta) for _ in range(3))
        field.GetBfields(rr, theta, z, flags, flags, bz_ref, br_ref, bt_ref)
        np.testing.assert_allclose(bz[0][i], bz_ref, rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose(br[0][i]*.05, br_ref, rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose(bt[0][i]*.05, bt_ref, rtol=1e-10, atol=1e-10)
    print("PASS: generated M=0 coefficients agree with production GetBfields")

    rr, tt = np.broadcast_arrays(radii[:, None], theta[None, :])
    def bz0(r, theta_query):
        r, theta_query = np.broadcast_arrays(r, theta_query)
        result = field.GetBz(np.ascontiguousarray(r.ravel()), np.ascontiguousarray(theta_query.ravel()))
        return result.reshape(r.shape)
    hr, ht = 1e-4, 2e-6
    center = bz0(rr, tt)
    plus_r, minus_r = bz0(rr+hr, tt), bz0(rr-hr, tt)
    laplacian = ((plus_r-2*center+minus_r)/hr**2
                 + (plus_r-minus_r)/(2*hr*rr)
                 + (bz0(rr, tt+ht)-2*center+bz0(rr, tt-ht))/(ht**2*rr**2))
    u = np.mod(tt-np.polyval(field.s_rad_polynomial, rr), period)
    # The model's tiny existing sector-cut discontinuity is excluded from differentiation.
    mask = (u > .001) & (u < period-.001)
    expected = -.5*laplacian[mask]
    relative_l2 = np.linalg.norm(bz[1][mask]-expected)/np.linalg.norm(expected)
    assert relative_l2 < 2e-5, relative_l2
    print(f"PASS: M=1 Bz coefficient vs independent cylindrical finite differences, relL2={relative_l2:.3e}")
    print("All Bmap phase regression checks passed.")


if __name__ == "__main__":
    main()
