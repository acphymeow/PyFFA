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
OUTPUT = Path('output/sc_density_grid_validation')
checks = []


def check(name, condition):
    assert comm.allreduce(bool(condition), op=MPI.LAND), name
    checks.append(name)
    if rank == 0:
        print('PASS', name, flush=True)


def geometry_case(name, values, buckets=1, q=0.995):
    parameters = DEFAULT_LONGITUDINAL_GRID.copy()
    parameters['occupied_buckets'] = buckets
    parameters['retain_fraction'] = q
    local = values[rank::size]
    u, edges, info = density_slice_grid_mpi(local, PERIOD, 64, comm, parameters)
    serial_u, serial_edges, serial = density_slice_grid_mpi(values, PERIOD, 64, MPI.COMM_SELF, parameters)
    check(name + ': MPI grid equals serial', np.array_equal(edges, serial_edges))
    check(name + ': bin counts equal serial', np.array_equal(info['histogram_counts'], serial['histogram_counts']))
    check(name + ': all charge classified', info['core_counts'].sum() + info['halo_counts'].sum() == len(values))
    check(name + ': strictly increasing grid', len(edges) == 65 and np.all(np.diff(edges) > 0))
    check(name + ': exactly requested intervals', len(info['core_lengths']) == buckets)
    check(name + ': coordinates only translated', np.allclose((u + info['cut']) % PERIOD, local % PERIOD))
    check(name + ': finite narrow cores', np.all((info['core_lengths'] > 0) & (info['core_lengths'] < 2)))
    n = len(local)
    rng = np.random.default_rng(1700 + rank)
    x, z = rng.uniform(-0.01, 0.01, (2, n))
    arrays = [np.empty((64, max(1, n))) for _ in range(3)]
    indices = np.empty(n, dtype=np.int64)
    assigned = ComputeSliceBoundsAndCoordsSBS_edges(x + 11, z, u, x, edges, *arrays, indices)
    counts = assigned[4]
    rho = DistributeChargeSBS_Njit(assigned[2], assigned[3], counts, 1.0,
                                 float(info['core_lengths'].sum()), -0.02, 0.02, -0.02, 0.02,
                                 16, 16, 64, np.diff(edges))
    deposited = float(np.sum(rho.astype(float) * np.diff(edges)[:, None, None]) * (0.04 / 16)**2)
    deposited = comm.allreduce(deposited, op=MPI.SUM)
    check(name + ': deposited charge conserved', np.isclose(deposited, len(values), rtol=2e-6))
    return info


rng = np.random.default_rng(20261118)
core = (PERIOD - 0.1 + rng.uniform(-0.3, 0.3, 6000)) % PERIOD
clean = geometry_case('crossing 0/C', core)
with_halo = geometry_case('crossing plus diffuse halo', np.r_[core, rng.uniform(0, PERIOD, 20)])
check('halo does not expand core to ring scale',
      abs(clean['core_lengths'][0] - with_halo['core_lengths'][0]) < 4 * PERIOD / 2048)
check('diffuse halo explicitly retained', with_halo['halo_counts'].sum() > 0)
two_lobes = np.r_[rng.uniform(-0.4, -0.1, 2000), rng.uniform(0.1, 0.4, 2000)] % PERIOD
geometry_case('single bunch with internal low-density hole', two_lobes)
geometry_case('q=1 keeps every populated core bin', core, q=1.0)
for h in (2, 3, 4):
    values = np.concatenate([(PERIOD * k / h + rng.uniform(-0.3, 0.3, 2000)) % PERIOD for k in range(h)])
    geometry_case(f'{h} occupied bunches', values, buckets=h)
small = np.array([0.1, 0.2]) if rank == 0 else np.empty(0)
_, edges, info = density_slice_grid_mpi(small, PERIOD, 16, comm, DEFAULT_LONGITUDINAL_GRID)
check('empty ranks participate correctly', info['total_count'] == 2 and np.all(np.diff(edges) > 0))
_, edges, info = density_slice_grid_mpi(np.empty(0), PERIOD, 16, comm, DEFAULT_LONGITUDINAL_GRID)
check('globally empty bunch has zero-charge geometry', info['empty'] and info['total_count'] == 0)
uniform = (np.arange(2048) + 0.5) * PERIOD / 2048
rejected = False
try:
    density_slice_grid_mpi(uniform[rank::size], PERIOD, 16, comm, DEFAULT_LONGITUDINAL_GRID)
except ValueError:
    rejected = True
check('coasting distribution fails explicitly rather than using extrema', rejected)


def production_case(buckets, solver='Boris'):
    rng = np.random.default_rng(2026 + buckets)
    ncore = 2400
    s = np.concatenate([(PERIOD * k / buckets + rng.uniform(-0.35, 0.35, ncore // buckets)) % PERIOD
                        for k in range(buckets)])
    s = np.r_[s, np.linspace(0, PERIOD, 9, endpoint=False) + 0.01]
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
    bunch = FFAG_Bunch(matrix, marcosize=1e5, sc_grid_size=(64, 24, 24, 8.0), BunchType=solver)
    bunch.SC_longitudinal_grid['method'] = 'density_bins'
    bunch.SC_longitudinal_grid['occupied_buckets'] = buckets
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
production_case(2)
rk4_fields = production_case(1, solver='RK4')
check('RK4 and Boris project the same physical SC fields', np.allclose(boris_fields, rk4_fields, rtol=2e-5, atol=1e-7))
if rank == 0:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / f'checks_mpi{size}.json').write_text(json.dumps(dict(mpi_ranks=size, checks=checks), indent=2))
    print(f'All {len(checks)} checks passed with {size} MPI ranks.', flush=True)
