"""Check longitudinal SC on/off without removing rotated transverse fields."""

import os
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['NUMBA_NUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'

from pathlib import Path
import json
import numpy as np
import pyfftw
from mpi4py import MPI
from FFAG_Bunch import FFAG_Bunch
from FFAG_SC_new import build_seo_s_matrix

comm = MPI.COMM_WORLD
checks = []
output = Path('output/lsc_switch_validation')


def check(name, condition):
    assert comm.allreduce(bool(condition), op=MPI.LAND), name
    checks.append(name)
    if comm.rank == 0:
        print('PASS', name, flush=True)


def field_case(method, solver):
    rng = np.random.default_rng(2027)
    n = 4096
    phi = 1.0 + rng.normal(0, .03, n)
    rest, speed, radius = 938.2723, 2.99792458e8, 11.4
    gamma = 1 + 300/rest
    r = radius*(1 + .04*np.cos(phi)) + rng.normal(0, .004, n)
    matrix = np.zeros((n, 16))
    matrix[:, 0], matrix[:, 2], matrix[:, 4] = r, rng.normal(0, .003, n), phi
    matrix[:, 5] = speed*np.sqrt(1-1/gamma**2)/r
    if solver == 'RK4':
        matrix[:, 5] = gamma*rest*1e6*1.60217662e-19
    matrix[:, 7:9] = 1
    matrix[:, 15] = np.arange(n)
    bunch = FFAG_Bunch(matrix, marcosize=1e5, sc_grid_size=(64,24,24,8), BunchType=solver)
    bunch.Step_SurviveFlag[:] = True
    bunch.SC_longitudinal_grid['method'] = method
    bunch.SEO_Ek_axis = np.array([290.,300.,310.])
    bunch.SEO_fi_axis = np.linspace(0,2*np.pi,513)
    radii = radius*(1+.04*np.cos(bunch.SEO_fi_axis))
    pr0 = -.04*np.sin(bunch.SEO_fi_axis)/(1+.04*np.cos(bunch.SEO_fi_axis))
    bunch.SEO_r_matrix = np.tile(radii,(3,1))
    bunch.SEO_pr0_geom_matrix = np.tile(pr0,(3,1))
    bunch.SEO_s_matrix, bunch.SEO_perimeter = build_seo_s_matrix(
        bunch.SEO_fi_axis, bunch.SEO_r_matrix, bunch.SEO_pr0_geom_matrix)
    a = pyfftw.empty_aligned((48,48),dtype='complex64')
    b = pyfftw.empty_aligned((48,48),dtype='complex64')
    forward = pyfftw.FFTW(a,b,direction='FFTW_FORWARD',flags=('FFTW_ESTIMATE',),threads=1)
    inverse = pyfftw.FFTW(b,a,direction='FFTW_BACKWARD',flags=('FFTW_ESTIMATE',),threads=1)
    name = method+'/'+solver
    check(name+': LSC defaults on', bunch.enable_LSC is True)
    on_result = bunch.Build_2_5D_SliceGrid_sbs_new_fixProjection(forward,inverse)
    on = bunch.LocalBunch[:,10:13].copy()
    edges = bunch.SC_longitudinal_diagnostics['slice_edges'].copy()
    bunch.enable_LSC = False
    off_result = bunch.Build_2_5D_SliceGrid_sbs_new_fixProjection(forward,inverse)
    off = bunch.LocalBunch[:,10:13].copy()
    pr = bunch.Malloc_SC_pr0_star[:len(off)]
    norm = np.sqrt(1+pr**2)
    ex_on = (on[:,0]-pr*on[:,2])/norm
    ex_off = (off[:,0]-pr*off[:,2])/norm
    es_off = (pr*off[:,0]+off[:,2])/norm
    es_on = on_result[9][bunch.Malloc_SC_slice_indices[:len(off)]]
    check(name+': nonzero local longitudinal field', np.max(abs(es_on))>0)
    check(name+': nonzero reference slope', np.max(abs(pr))>.01)
    check(name+': identical geometry', np.array_equal(edges,bunch.SC_longitudinal_diagnostics['slice_edges']))
    check(name+': identical charge deposition', np.array_equal(on_result[0],off_result[0]))
    check(name+': identical transverse field maps', np.array_equal(on_result[2],off_result[2]) and np.array_equal(on_result[3],off_result[3]))
    check(name+': off returns zero Es map', np.all(off_result[9]==0))
    check(name+': local Es removed', np.allclose(es_off,0,atol=1e-8))
    check(name+': local Ex retained', np.allclose(ex_on,ex_off,rtol=1e-12,atol=1e-8))
    check(name+': Ez retained', np.array_equal(on[:,1],off[:,1]))
    check(name+': transverse azimuthal component retained', np.max(abs(off[:,2]))>0 and np.allclose(off[:,2],-pr*ex_off/norm,atol=1e-8))
    check(name+': radial LSC difference correct', np.allclose(on[:,0]-off[:,0],pr*es_on/norm,atol=1e-8))
    check(name+': azimuthal LSC difference correct', np.allclose(on[:,2]-off[:,2],es_on/norm,atol=1e-8))
    rows = comm.gather(np.column_stack((bunch.LocalBunch[:,15],on,off)),root=0)
    if comm.rank == 0:
        result = np.concatenate(rows)
        result = result[np.argsort(result[:,0])]
        output.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(output/f'{method}_{solver}_mpi{comm.size}.npz', fields=result)
    return on, off


for method in ['largest_gap_h1','density_bins']:
    bon, boff = field_case(method,'Boris')
    ron, roff = field_case(method,'RK4')
    check(method+': RK4/Boris on fields agree',np.allclose(bon,ron,rtol=2e-5,atol=1e-7))
    check(method+': RK4/Boris off fields agree',np.allclose(boff,roff,rtol=2e-5,atol=1e-7))

if comm.rank == 0:
    (output/f'checks_mpi{comm.size}.json').write_text(json.dumps(dict(checks=checks),indent=2))
    print(f'All {len(checks)} checks passed with {comm.size} MPI ranks.',flush=True)
