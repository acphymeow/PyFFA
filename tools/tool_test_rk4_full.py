"""Independent frozen-reference comparison for the complete fused time RK4.

Run after SetEnvCmd. --implementation reference loads the unchanged source
snapshot before importing any PyFFA modules; general and fused load src/.
"""
import argparse
import os
os.environ['NUMBA_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--implementation', choices=['reference','general','fused'], required=True)
parser.add_argument('--output', required=True)
parser.add_argument('--steps', type=int, default=40)
parser.add_argument('--case-index', type=int, default=-1,
                    help='Run one of the 28 field/RF cases; -1 runs all.')
args = parser.parse_args()
if args.implementation == 'reference':
    reference = ROOT/'benchmarks/rk4_full_20261210/reference'
    if not (reference/'src/FFAG_track.py').is_file():
        raise FileNotFoundError('Prepare the pinned reference first: python tools/tool_prepare_rk4_reference.py')
    sys.path[:0] = [str(reference/'src'), str(reference/'examples')]
import copy
import hashlib
import json
import runpy
import tempfile
import numpy as np
from mpi4py import MPI
from FFAG_Field import (FFAG_Bfield_analytical, FFAG_Bfield_3D_opera,
    FFAG_EField_new, FFAG_EField_spiral, FFAG_SpiralFieldMap,
    FFAG_BField_Error, FFAG_BumpKickerField)
from FFAG_MathTools import RK4_Post_Step_njit
from FFAG_ParasAndConversion import FFAG_GlobalParameters
import FFAG_track as track
expected_source = reference if args.implementation == 'reference' else ROOT
assert Path(track.__file__).resolve() == expected_source/'src/FFAG_track.py'
comm = MPI.COMM_WORLD
DT = 2.e-11
output = Path(args.output).resolve()
output.mkdir(parents=True, exist_ok=True)
records = {}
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




def integrate(gp, state, dt):
    state = state.copy()
    rk = track.FFAG_RungeKutta()
    n = len(state)
    buffers = [np.zeros(n) for _ in range(7)]
    gap = np.full(n, -1, dtype=np.int32)
    derivative = np.zeros_like(state)
    first_increment = None
    previous_increment = None
    previous_values = None
    for step in range(args.steps):
        if step == 5 and n > 1:
            state[1,8] = 0.
        if step == 10:
            state[::7,7] = 1.
        t = (step-1)*dt
        if args.implementation == 'fused':
            increment = rk.rk4_step_malloc(track.FunctionForAccelerationBunch_dt,
                t, state, dt, gp, *buffers, gap, derivative, n, 0)[0]
        else:
            def rhs(stage_t, stage_state, stage_gp):
                return track.FunctionForAccelerationBunch_dt(stage_t, stage_state,
                    stage_gp, *buffers, gap, derivative)[0]
            increment = rk.rk4_step(rhs, t, state, dt, gp)
        if previous_increment is not None:
            assert not np.shares_memory(previous_increment, increment)
            np.testing.assert_array_equal(previous_increment, previous_values)
        previous_increment, previous_values = increment, increment.copy()
        if first_increment is None:
            first_increment = increment.copy()
        RK4_Post_Step_njit(state, increment)
    if args.implementation == 'fused':
        assert hasattr(rk, '_rk4_fused_key')
    assert np.isfinite(state).all()
    return state, np.column_stack(buffers), gap.copy(), derivative.copy(), first_increment


with tempfile.TemporaryDirectory(prefix='pyffa_rk4_full_') as temporary:
    directory = Path(temporary)
    common = ('acc_phi_paint = 0\ngap_azimuth = [0,180]\ngap_width = 0.2\n'
              'E_rmin = 10.8\nE_rmax = 12.2\nharmonic = 1\nrf_shift = [17,-23]\n')
    table = '#Time (s) Frequency (Hz) Voltage (V)\n-0.000001 4400000 40000\n0 4500000 50000\n0.000001 4600000 60000\n'
    freq = directory/'fixed.txt'
    freq.write_text(common+table, encoding='utf-8')
    r_axis = np.linspace(10.8,12.2,5)
    phi_axis = np.linspace(-.01,.01,5)
    rr, pp = np.meshgrid(r_axis, phi_axis, indexing='ij')
    for name, values in [('Er_coef.txt', .03+.01*rr+.3*pp),
                          ('Ez_coef.txt', .2+.01*rr-.1*pp),
                          ('Ephi_coef.txt', 1.+.02*rr+.2*pp)]:
        data = np.empty((6,6))
        data[0,0], data[0,1:], data[1:,0], data[1:,1:] = 0., phi_axis, r_axis, values
        np.savetxt(directory/name, data)
    extra = ('gap_model = spiral\nEk_gap = [290,310]\nr_gap = [11.4,11.5]\n'
             'phi_gap_deg = [0,0]\nphi_gap_unwrapped_deg = [0,0]\n')
    spiral_freq = directory/'spiral.txt'
    spiral_freq.write_text(common+extra+table, encoding='utf-8')
    second_freq = directory/'second.txt'
    second_header = ('second_harmonic_phase_offset_deg = 31\nsecond_harmonic_voltage_V = 25000\n'
        'second_harmonic_Er_map_file = Er_coef.txt\nsecond_harmonic_Ez_map_file = Ez_coef.txt\n'
        'second_harmonic_Ephi_map_file = Ephi_coef.txt\n')
    second_freq.write_text(common+extra+second_header+table, encoding='utf-8')
    fields = []
    for model in ['sigmoid','enge']:
        for order in [0,1,2]:
            fields.append((model+str(order), analytical(directory/(model+str(order)), model, order)))
    fields.append(('opera', opera(directory/'opera')))
    # Nonconstant OPERA data exposes coordinate folding, interpolation and symmetry.
    op = fields[-1][1]
    yy, rr, pp = np.meshgrid(op.y_axis, op.r_axis, op.phi_axis_rad, indexing='ij')
    op.br_map[:] = .01+.02*yy+.0001*rr+.003*pp
    op.bfi_map[:] = .005-.01*yy+.002*pp
    op.bz_map[:] = .9+.01*rr+.02*pp+.1*yy
    for array in [op.br_map,op.bfi_map,op.bz_map]:
        array.setflags(write=False)
    configs = [('off',freq,False), ('fixed',freq,True),
               ('spiral',spiral_freq,True), ('second',second_freq,True)]
    for field_index, (field_name, field) in enumerate(fields):
        for rf_index, (rf_name, rf_path, enabled) in enumerate(configs):
            if args.case_index >= 0 and args.case_index != 4*field_index+rf_index:
                continue
            gp = parameters(field, freq)
            gp.AddEMap(FFAG_EField_new(str(rf_path),enabled) if rf_name in ['off','fixed']
                       else FFAG_EField_spiral(str(rf_path),enabled))
            gp.AddBHarmonics(FFAG_BField_Error([
                dict(m=1,amp_Gs=10.,phase_deg=13.,rmin=10.8,rmax=12.2),
                dict(m=3,amp_Gs=-7.,phase_deg=-21.,rmin=11.,rmax=12.)],True))
            gp.AddBumpKickers(FFAG_BumpKickerField([
                dict(phi_start_deg=359.5,phi_span_deg=1.,BL_Tm=.002,L_eff_m=.2,
                     sign=-1.,rmin_m=10.8,rmax_m=12.2,Br_T=.001,Bfi_T=-.002)],True))
            for sc in [False,True]:
                state = initial_state(gp,sc)
                state[:8,4] = [-2*np.pi-.001,-.001,0.,.001, np.pi,2*np.pi-.001,2*np.pi+.001,4*np.pi+.001]
                name = field_name+'_'+rf_name+('_sc' if sc else '_zero')
                result = integrate(gp,state,DT)
                for suffix, values in zip(['state','buffers','gap','derivative','increment'],result):
                    records[name+'_'+suffix] = values
                # Direct RHS at boundaries checks fields independently of the RK stages.
                boundary = state.copy()
                boundary[:7,0] = [10.6,10.8,10.8+1e-12,11.5,12.2-1e-12,12.2,12.2+1e-12]
                boundary[:7,2] = [-.03,-.01,0.,.01,.02,.03,-.02]
                boundary[:,7:9] = 1.
                arrays = [np.full(len(state),.123) for _ in range(7)]
                gaps = np.full(len(state),-1,dtype=np.int32)
                derivative = np.zeros_like(state)
                track.FunctionForAccelerationBunch_dt(0.,boundary,gp,*arrays,gaps,derivative)
                records[name+'_boundary_fields'] = np.column_stack(arrays)
                records[name+'_boundary_rhs'] = derivative
                records[name+'_boundary_gap'] = gaps
                if comm.rank == 0:
                    print('DONE',name,flush=True)
    # Reverse-time stepping, an empty local rank and one-particle state.
    if args.case_index in [-1,12]:
        gp = parameters(fields[3][1],freq)
        for n, dt in [(1,DT),(2,-DT),(0,DT)]:
            state = initial_state(gp,True)[:n]
            for suffix, values in zip(['state','buffers','gap','derivative','increment'],integrate(gp,state,dt)):
                records[f'special_{n}_{suffix}'] = values
    if args.implementation != 'reference':
        def custom_rhs(t,state,gp,*buffers):
            return np.full_like(state,2.),*buffers[:3]
        state = np.zeros((2,16))
        result = track.FFAG_RungeKutta().rk4_step_malloc(custom_rhs,0.,state,.1,None,
            *[np.zeros(2) for _ in range(7)],np.full(2,-1,dtype=np.int32),np.zeros_like(state),2,0)[0]
        assert np.allclose(result,.2)
np.savez_compressed(output/f'{args.implementation}_mpi{comm.size}_rank{comm.rank}.npz',**records)
if comm.rank == 0:
    report = dict(implementation=args.implementation,mpi_size=comm.size,
        arrays=len(records),steps=args.steps,track_module=track.__file__,
        scope='synthetic full-field compatibility; frozen nonzero SC columns')
    (output/f'{args.implementation}_mpi{comm.size}.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report),flush=True)
