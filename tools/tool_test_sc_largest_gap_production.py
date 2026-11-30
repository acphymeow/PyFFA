"""Geometry, charge conservation and production 2.5D SC checks; supports mpiexec."""

import json
import os
from pathlib import Path

os.environ['OMP_NUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['NUMBA_NUM_THREADS'] = '1'

import numpy as np
import pyfftw
from mpi4py import MPI

from FFAG_Bunch import FFAG_Bunch
from FFAG_SC_new import DEFAULT_LONGITUDINAL_GRID, density_slice_grid_mpi
from FFAG_SC_new import ComputeSliceBoundsAndCoordsSBS_edges, DistributeChargeSBS_Njit


comm = MPI.COMM_WORLD
rank, size = comm.rank, comm.size
PERIOD = 72.0
OUTPUT = Path('output/sc_largest_gap_production_checks')
checks = []


def check(name, condition):
    assert comm.allreduce(bool(condition), op=MPI.LAND), name
    checks.append(name)
    if rank == 0:
        print('PASS', name, flush=True)



from FFAG_SC_new import largest_gap_slice_grid_mpi

def geometry_checks():
    rng = np.random.default_rng(123)
    values = np.r_[np.clip(rng.normal(0, .2, 10000), -.7, .7), [-2.02]*12, [3.98]*12] % PERIOD
    parameters = DEFAULT_LONGITUDINAL_GRID.copy()
    parameters['method'] = 'largest_gap_h1'
    parameters['halo_slices_per_side'] = 4
    u, edges, info = largest_gap_slice_grid_mpi(values[rank::size], PERIOD, 128, comm, parameters)
    _, serial_edges, serial = largest_gap_slice_grid_mpi(values, PERIOD, 128, MPI.COMM_SELF, parameters)
    check('exactly largest empty run excluded', info['removed_gap_bins'] == 1876)
    check('MPI-identical geometry', np.array_equal(edges, serial_edges))
    check('4+120+4 budget', (info['left_halo_slices'], info['core_slices'], info['right_halo_slices']) == (4,120,4))
    check('all particles inside retained support', np.all((u >= edges[0]) & (u <= edges[-1])))
    check('all particles counted', info['total_count'] == len(values))
    check('internal empty gaps retained', info['occupied_length'] > 6 and info['occupied_length'] < 6.1)
    check('strict cell boundaries', len(edges) == 129 and np.all(np.diff(edges)>0))
    check('one retained interval plus gap equals circumference', np.isclose(info['occupied_length']+info['removed_gap_length'], PERIOD))

    p = parameters.copy()
    p['retain_fraction'] = 1.0
    _, e, d = largest_gap_slice_grid_mpi(values[rank::size], PERIOD, 128, comm, p)
    check('q=1 returns unused halo slots to core', d['core_slices'] == 128 and d['halo_counts'].sum() == 0)
    check('q=1 retains positive cell widths', np.all(np.diff(e)>0))
    _, e, d = largest_gap_slice_grid_mpi(np.empty(0), PERIOD, 128, comm, parameters)
    check('globally empty bunch', d['empty'] and d['total_count'] == 0 and len(e) == 129)
    _, _, d = largest_gap_slice_grid_mpi(values if rank == 0 else np.empty(0), PERIOD, 128, comm, parameters)
    check('empty ranks participate', d['total_count'] == len(values))
    check('largest-gap method is default', DEFAULT_LONGITUDINAL_GRID['method'] == 'largest_gap_h1')
    for name, changes, coordinates, slices in [
        ('h>1 rejected', {'occupied_buckets':2}, values[rank::size], 128),
        ('no empty gap rejected', {}, (np.arange(2048)+.5)*PERIOD/2048, 128),
        ('insufficient core budget rejected', {}, values[rank::size], 8),
        ('invalid q rejected', {'retain_fraction':1.1}, values[rank::size], 128),
    ]:
        p = parameters.copy()
        p.update(changes)
        rejected = False
        try:
            largest_gap_slice_grid_mpi(coordinates, PERIOD, slices, comm, p)
        except ValueError:
            rejected = True
        check(name, rejected)


geometry_checks()


def production_case(buckets, solver='Boris'):
    rng = np.random.default_rng(2026 + buckets)
    ncore = 2400
    s = rng.normal(0, .3, 12000) % PERIOD
    ek = 300 + rng.uniform(-0.1, 0.1, len(s))
    rest, speed = 938.2723, 2.99792458e8
    r0 = PERIOD / (2 * np.pi)
    radius = r0 + 0.002 * (ek - 300) + rng.normal(0, 0.004, len(s))
    gamma = 1 + ek / rest
    velocity = speed * np.sqrt(1 - 1 / gamma**2)
    matrix = np.zeros((len(s), 16))
    matrix[:, 0], matrix[:, 2] = radius, rng.normal(0, 0.003, len(s))
    matrix[:, 4], matrix[:, 5] = s / r0, velocity / radius
    if solver == 'RK4':
        matrix[:, 5] = gamma * rest * 1e6 * 1.60217662e-19
    matrix[:, 7:9] = 1
    matrix[:, 15] = np.arange(len(s))
    bunch = FFAG_Bunch(matrix, marcosize=1e5, sc_grid_size=(128, 24, 24, 8.0), BunchType=solver)
    bunch.SC_longitudinal_grid['occupied_buckets'] = buckets
    bunch.SC_longitudinal_grid['halo_slices_per_side'] = 4
    bunch.Step_SurviveFlag[:] = True
    bunch.SEO_Ek_axis = np.array([290., 300., 310.])
    bunch.SEO_fi_axis = np.linspace(0, 2 * np.pi, 129)
    radii = r0 + 0.002 * (bunch.SEO_Ek_axis - 300)
    bunch.SEO_r_matrix = np.repeat(radii[:, None], 129, axis=1)
    bunch.SEO_pr0_geom_matrix = np.zeros_like(bunch.SEO_r_matrix)
    bunch.SEO_s_matrix = radii[:, None] * bunch.SEO_fi_axis[None, :]
    bunch.SEO_perimeter = 2 * np.pi * radii
    buffer_a = pyfftw.empty_aligned((48, 48), dtype='complex64')
    buffer_b = pyfftw.empty_aligned((48, 48), dtype='complex64')
    forward = pyfftw.FFTW(buffer_a, buffer_b, direction='FFTW_FORWARD', flags=('FFTW_ESTIMATE',), threads=1)
    inverse = pyfftw.FFTW(buffer_b, buffer_a, direction='FFTW_BACKWARD', flags=('FFTW_ESTIMATE',), threads=1)
    result = bunch.Build_2_5D_SliceGrid_sbs_new_fixProjection(forward, inverse)
    fields = bunch.LocalBunch[:, 10:13]
    check('production method selected', bunch.SC_longitudinal_diagnostics['method'] == 'largest_gap_h1')
    check(f'production h={buckets}: finite fields', np.isfinite(fields).all())
    check(f'production h={buckets}: nonzero fields', comm.allreduce(float(np.sum(fields**2)), op=MPI.SUM) > 0)
    total_charge = len(s) * bunch.marcosize * bunch.q_charge
    check(f'production h={buckets}: longitudinal charge conserved', np.isclose(result[11].sum(), total_charge, rtol=1e-12))
    widths = bunch.SC_longitudinal_diagnostics['slice_widths']
    cell_area = (result[5] - result[4]) / 24 * (result[7] - result[6]) / 24
    check(f'production h={buckets}: 3D charge normalization conserved',
          np.isclose(np.sum(result[0].astype(float) * widths[:, None, None]) * cell_area, total_charge, rtol=2e-6))
    check(f'production h={buckets}: all halo particles included',
          bunch.SC_longitudinal_diagnostics['core_counts'].sum() + bunch.SC_longitudinal_diagnostics['halo_counts'].sum() == len(s))
    check(f'production h={buckets}: s grid uses cell centers', np.allclose(result[10], 0.5 * (
        bunch.SC_longitudinal_diagnostics['slice_edges'][:-1] + bunch.SC_longitudinal_diagnostics['slice_edges'][1:])))
    gathered = comm.gather(np.column_stack((bunch.LocalBunch[:, 15], fields)), root=0)
    if rank == 0:
        rows = np.concatenate(gathered)
        rows = rows[np.argsort(rows[:, 0])]
        OUTPUT.mkdir(parents=True, exist_ok=True)
        suffix = '' if solver == 'Boris' else '_' + solver
        np.savez_compressed(OUTPUT / f'production_h{buckets}_mpi{size}{suffix}.npz', fields=rows,
                            slice_edges=bunch.SC_longitudinal_diagnostics['slice_edges'])
    return fields.copy()


boris_fields = production_case(1)
rk4_fields = production_case(1, solver='RK4')
check('RK4 and Boris project the same physical SC fields', np.allclose(boris_fields, rk4_fields, rtol=2e-5, atol=1e-7))
if rank == 0:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / f'checks_mpi{size}.json').write_text(json.dumps(dict(mpi_ranks=size, checks=checks), indent=2))
    print(f'All {len(checks)} checks passed with {size} MPI ranks.', flush=True)
