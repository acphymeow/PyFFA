"""Check automatic RK4 selection against the existing general RK4 step.

Run after SetEnvCmd.ps1/SetEnvCmd.sh. Fixtures are small synthetic fields,
not a long-term beam-dynamics validation or a performance benchmark.
"""
import os
os.environ['NUMBA_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'

import copy
import json
from pathlib import Path
import runpy
import tempfile
from unittest.mock import patch

from mpi4py import MPI
import numpy as np

from FFAG_Field import (FFAG_Bfield_analytical, FFAG_Bfield_3D_opera,
                        FFAG_EField_new, FFAG_BField_Error, FFAG_BumpKickerField)
from FFAG_MathTools import RK4_Post_Step_njit
from FFAG_ParasAndConversion import FFAG_GlobalParameters
import FFAG_track as track

ROOT = Path(__file__).resolve().parents[1]
comm = MPI.COMM_WORLD
checks = []
DT = 2.e-11


def check(name, condition):
    assert comm.allreduce(bool(condition), op=MPI.LAND), name
    checks.append(name)
    if comm.rank == 0:
        print('PASS', name, flush=True)


def analytical(directory, model, order):
    cfg = copy.deepcopy(runpy.run_path(str(ROOT/'examples/config_Bmap.py'))['config_data'])
    b = cfg['Bmap']
    b.update(fringe_model=model, rmin_max_step_m=[10.8, 12.2, .1],
             theta_step_rad=.005, Bmean=None, r_axis=None,
             coefficients_tupel=[b['B0_T'], b['k_value']],
             enge_coefficients=[[.02, 1., .0012, .002, .000005, .00001],
                                [-.03, .98, -.0013, .003, -.0000075, .000015]])
    directory.mkdir()
    cfg['config'].update(folder=str(directory), expand_order=order)
    path = directory/'config_Bmap.json'
    path.write_text(json.dumps(cfg), encoding='utf-8')
    field = FFAG_Bfield_analytical(str(path), order, AddNumricalMap=False)
    if order:
        # Synthetic nonzero Taylor coefficients exercise the real interpolation.
        shape = (order+1, field.r_size, field.fi_size)
        field.Bz_stack = np.full(shape, 300.)
        field.Br_stack = np.full(shape, 200.)
        field.Bfi_stack = np.full(shape, -100.)
    return field


def opera(directory):
    directory.mkdir()
    metadata = dict(coordinate_system=dict(model_origin_radius_m=0., model_origin_azimuth_deg=0.),
                    grid=dict(ny=3, nr=3, nphi=3, r_min_m=10.8, r_max_m=12.2, dr_m=.7,
                              phi_min_deg=0., phi_max_deg=22.5, dphi_deg=11.25,
                              y_min_m=0., y_max_m=.02, dy_m=.01),
                    array_layout=dict(shape=[3,3,3], axis_order=['y','r','phi'], flatten_order='C'))
    (directory/'synthetic.json').write_text(json.dumps(metadata), encoding='utf-8')
    np.savez(directory/'synthetic.npz', br=np.full((3,3,3), .01),
             bphi=np.full((3,3,3), .005), bz=np.full((3,3,3), 1.),
             y_axis=np.array([0., .01, .02]), r_axis=np.array([10.8, 11.5, 12.2]),
             phi_axis_rad=np.deg2rad([0., 11.25, 22.5]))
    return FFAG_Bfield_3D_opera(str(directory))


def parameters(field, freq_path):
    gp = FFAG_GlobalParameters()
    gp.AddBMap(field)
    gp.AddEMap(FFAG_EField_new(str(freq_path), False))
    gp.AddBHarmonics(FFAG_BField_Error([], False))
    gp.AddBumpKickers(None)
    return gp


def initial_state(gp, sc):
    rng = np.random.default_rng(20261210)
    state = np.zeros((32,16))
    state[:,0] = rng.uniform(11.43, 11.47, len(state))
    state[:,1] = rng.uniform(-2.e7, -1.e7, len(state))
    state[:,2] = rng.uniform(-.005, .005, len(state))
    state[:,3] = rng.uniform(-1.e5, 1.e5, len(state))
    state[:,4] = rng.uniform(-.001, .001, len(state))
    state[:,5] = gp.E0+300.e6*gp.q
    state[:,7:9] = 1.
    state[::7,7] = 0.
    state[::11,8] = 0.
    state[:,9] = .7
    if sc:
        state[:,10:13] = rng.uniform(-1.e4, 1.e4, (len(state),3))
    state[:,15] = np.arange(len(state))
    return state


def run(gp, state, general=False, solver=None):
    state = state.copy()
    rk = track.FFAG_RungeKutta() if solver is None else solver
    n = len(state)
    buffers = [np.zeros(n) for _ in range(7)]
    gap = np.full(n, -1, dtype=np.int64)
    derivative = np.zeros_like(state)
    for step in range(20):
        # Also test particles which become inactive after the buffers were used.
        if step == 5:
            state[1,8] = 0.
        if step == 10:
            state[::7,7] = 1.
        t = step*DT
        if general:
            def rhs(stage_t, stage_state, stage_gp):
                return track.FunctionForAccelerationBunch_dt(
                    stage_t, stage_state, stage_gp, *buffers, gap, derivative)[0]
            increment = rk.rk4_step(rhs, t, state, DT, gp)
        else:
            increment = rk.rk4_step_malloc(
                track.FunctionForAccelerationBunch_dt, t, state, DT, gp,
                *buffers, gap, derivative, n, 0)[0]
        RK4_Post_Step_njit(state, increment)
    return state


with tempfile.TemporaryDirectory(prefix='pyffa_rk4_dispatch_') as temporary:
    directory = Path(temporary)
    freq = directory/'frequency.txt'
    freq.write_text('acc_phi_paint = 0\ngap_azimuth = [0]\ngap_width = 0.2\n'
                    'E_rmin = 10.8\nE_rmax = 12.2\nharmonic = 1\nrf_shift = [0]\n'
                    '#Time (s) Frequency (Hz) Voltage (V)\n'
                    '-0.000001 4500000 50000\n0.000001 4600000 50000\n', encoding='utf-8')
    enge = analytical(directory/'enge', 'enge', 0)
    sigmoid = analytical(directory/'sigmoid', 'sigmoid', 0)
    high_order = analytical(directory/'high_order', 'enge', 2)
    opera_field = opera(directory/'opera')
    cases = []
    for name, field in [('Enge M0', enge), ('sigmoid', sigmoid),
                        ('Enge M2', high_order), ('OPERA 3D', opera_field)]:
        cases.append((name, parameters(field, freq), True))
    for name in ['RF', 'second harmonic', 'magnetic errors', 'kicker']:
        gp = parameters(enge, freq)
        if name in ['RF', 'second harmonic']:
            gp.Emap.EnableFlag = True
        if name == 'second harmonic':
            gp.Emap.second_harmonic = FFAG_EField_new(str(freq), True)
            gp.Emap.second_harmonic_voltage = 25000.
            gp.Emap.second_harmonic_phase_offset = .2
        if name == 'magnetic errors':
            gp.AddBHarmonics(FFAG_BField_Error([
                dict(m=1, amp_Gs=10., phase_deg=0., rmin=10.8, rmax=12.2)], True))
        if name == 'kicker':
            gp.AddBumpKickers(FFAG_BumpKickerField([
                dict(phi_start_deg=359., phi_span_deg=2., BL_Tm=.002, L_eff_m=.2,
                     sign=-1., rmin_m=10.8, rmax_m=12.2)], True))
        cases.append((name, gp, True))

    baseline = {}
    original_fused = track.rk4_step_fused
    for name, gp, use_fused in cases:
        for sc in (False, True):
            state = initial_state(gp, sc)
            expected = run(gp, state, general=True)
            with patch.object(track, 'rk4_step_fused', wraps=original_fused) as fused:
                actual = run(gp, state)
            label = name+('/SC' if sc else '/no SC')
            check(label+': correct selection', fused.call_count == (20 if use_fused else 0))
            check(label+': finite state', np.isfinite(actual).all())
            if use_fused:
                tolerance = [2.e-10, .01, 2.e-10, .01, 2.e-10, 1.e-23,
                             0., 0., 0., 2.e-10, 0., 0., 0., 0., 0., 0.]
                equivalent = all(np.allclose(actual[:,j], expected[:,j], rtol=2.e-12, atol=tol)
                                 for j, tol in enumerate(tolerance))
            else:
                equivalent = np.array_equal(actual, expected)
            check(label+': matches general RK4', equivalent)
            baseline[(name, sc)] = actual
    for name in ['RF', 'second harmonic', 'magnetic errors', 'kicker', 'Enge M2']:
        reference = 'RF' if name == 'second harmonic' else 'Enge M0'
        check(name+': physical effect retained',
              not np.array_equal(baseline[(name, True)], baseline[(reference, True)]))

    # One solver can encounter another supported map or another bunch size.
    solver = track.FFAG_RungeKutta()
    gp = parameters(enge, freq)
    run(gp, initial_state(gp, True), solver=solver)
    other = copy.deepcopy(enge)
    other.B0 *= .9
    gp.AddBMap(other)
    state = initial_state(gp, True)[:16]
    actual = run(gp, state, solver=solver)
    expected = run(gp, state, general=True)
    check('reused solver: rebuild map and shape',
          np.allclose(actual[:,[0,2,4,9]], expected[:,[0,2,4,9]], rtol=2.e-12, atol=2.e-10))
    gp.Emap.EnableFlag = True
    with patch.object(track, 'rk4_step_fused', wraps=original_fused) as fused:
        actual = run(gp, state, solver=solver)
    check('reused solver: RF enabled in fused path', fused.call_count == 20 and
          np.allclose(actual[:,[0,2,4,9]], run(gp, state, general=True)[:,[0,2,4,9]],
                      rtol=2.e-12, atol=2.e-10))

    # Custom equations must not be replaced by the specialized particle RHS.
    def custom_rhs(t, state, gp, *buffers):
        return np.full_like(state, 2.), *buffers[:3]
    n = 2
    state = np.zeros((n,16))
    buffers = [np.zeros(n) for _ in range(7)]
    with patch.object(track, 'rk4_step_fused', wraps=original_fused) as fused:
        increment = track.FFAG_RungeKutta().rk4_step_malloc(
            custom_rhs, 0., state, .1, None, *buffers,
            np.full(n,-1,dtype=np.int64), np.zeros_like(state), n, 0)[0]
    check('custom RHS retained', fused.call_count == 0 and np.allclose(increment, .2))

if comm.rank == 0:
    output = ROOT/'output/validation/rk4_dispatch'
    output.mkdir(parents=True, exist_ok=True)
    (output/f'checks_mpi{comm.size}.json').write_text(
        json.dumps(dict(checks=checks, scope='synthetic 20-step RK4 compatibility'), indent=2),
        encoding='utf-8')
    print(f'All {len(checks)} checks passed with {comm.size} MPI ranks.', flush=True)
