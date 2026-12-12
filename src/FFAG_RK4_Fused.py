"""Complete built-in time-domain RK4 using shared single-particle fields.

Python prepares views and four RF settings. Numba advances each particle
through all stages without batch intermediates. SC follows the supplied
per-particle field slope at each stage time.
"""
from collections import namedtuple
import numpy as np
from numba import njit, prange
from FFAG_Field_Kernels import (
    analytical_field_scalar, higher_order_scalar, opera_field_scalar,
    harmonics_scalar, kicker_scalar, fixed_gap_scalar, spiral_gap_scalar,
    motion_scalar)

COLUMNS = (0, 1, 2, 3, 4, 5, 9)


@njit(inline='always')
def tuple_sc_advance(field, slope, elapsed):
    return (field[0]+elapsed*slope[0], field[1]+elapsed*slope[1],
            field[2]+elapsed*slope[2])

# Named groups hold references, including MPI shared OPERA maps, not copies.
MagneticData = namedtuple('MagneticData',
    'kind model order period b0 index poly dpoly geometry coefficients '
    'r0 dr nr p0 dp np z0 dz nz bz_coeff br_coeff bt_coeff br_map bt_map bz_map')
ElectricData = namedtuple('ElectricData',
    'kind enabled azimuths scale shifts polygons boxes '
    'r0 dr nr p0 dp np er_map ez_map ef_map')
AdderData = namedtuple('AdderData',
    'harmonic_enabled m amplitude phase hrmin hrmax kicker_enabled '
    'start span krmin krmax bz br bt')


def prepare_magnetic(field):
    """Geometry/coefficients are fixed per run; map arrays remain referenced."""
    empty = np.empty(0)
    empty2 = np.empty((0, 0))
    empty3 = np.empty((0, 0, 0))
    period = 2*np.pi/field.Nsectors
    if field.field_type == 'analytical':
        model = {'sigmoid': 0, 'enge': 1}[field.fringe_model]
        bz, br, bt = empty3, empty3, empty3
        if field.max_order:
            bz, br, bt = field.Bz_stack, field.Br_stack, field.Bfi_stack
        return MagneticData(0, model, field.max_order, period, field.B0,
            field.k_value, field.s_rad_polynomial, field.s_rad_polynomial_prime,
            field.convex_params, field.enge_coefficients,
            field.r_min, field.r_step, field.r_size,
            field.fi_min, field.fi_step, field.fi_size, 0., 1., 0,
            bz, br, bt, empty3, empty3, empty3)
    if field.field_type == 'opera3d':
        return MagneticData(1, 0, 0, period, 0., 0., empty, empty, empty2, empty2,
            field.r_min, field.r_step, field.r_size,
            field.fi_min, field.fi_step, field.fi_size,
            field.y_min, field.y_step, field.y_size,
            empty3, empty3, empty3, field.br_map, field.bfi_map, field.bz_map)
    raise ValueError(f'Unsupported Bmap field_type: {field.field_type!r}')


def prepare_electric(field, spatial_only=False):
    empty2 = np.empty((0, 0))
    kind = 'spiral' if spatial_only else field.GapType
    shifts = np.empty(0) if spatial_only else field.rf_shift
    if kind == 'fixed':
        return ElectricData(0, field.EnableFlag, field.gap_azimuths,
            field.acc_Etot_uniform, shifts, np.asarray(field.acc_regions),
            np.asarray(field.box_bounds), 0., 1., 0, 0., 1., 0,
            empty2, empty2, empty2)
    if kind == 'spiral':
        return ElectricData(1, field.EnableFlag, field.gap_azimuths,
            field.acc_Etot_uniform, shifts, np.empty((0, 0, 0)), empty2,
            field.r0, field.dr, field.nr, field.phi0, field.dphi, field.nphi,
            field.Er_map, field.Ezcoef_map, field.Ephi_map)
    raise ValueError(f'Unsupported Emap gap type: {kind!r}')


def prepare_adders(harmonics, kickers):
    empty = np.empty(0)
    if kickers is None:
        kicker_data = (False, empty, empty, empty, empty, empty, empty, empty)
    else:
        kicker_data = (kickers.enable_flag, kickers.phi_start_arr,
            kickers.phi_span_arr, kickers.rmin_arr, kickers.rmax_arr,
            kickers.Bz_arr, kickers.Br_arr, kickers.Bfi_arr)
    return AdderData(harmonics.enable_flag, harmonics.m_arr, harmonics.amp_arr,
        harmonics.phase_arr, harmonics.rmin_arr, harmonics.rmax_arr, *kicker_data)


@njit(inline='always')
def magnetic_field(r, phi, z, active, previous, field, adders, options):
    local = phi-field.period*np.floor(phi/field.period)
    if options[0] == 0:
        # Analytical batch functions leave inactive base-field slots alone.
        bz, br, bt = previous
        if active:
            bz, br, bt = analytical_field_scalar(r, local, z, field.b0,
                field.index, field.period, field.poly, field.dpoly,
                field.geometry, field.coefficients, options[1])
        if options[2]:
            bz, br, bt = higher_order_scalar(r, local, z,
                field.r0, field.dr, field.nr, field.p0, field.dp, field.np,
                field.bz_coeff, field.bt_coeff, field.br_coeff,
                options[2], bz, br, bt)
    else:
        bz, br, bt = 0.0, 0.0, 0.0
        if active:
            x = phi-field.p0
            table_phi = field.p0+x-field.period*np.floor(x/field.period)
            bz, br, bt = opera_field_scalar(r, table_phi, z,
                field.r0, field.dr, field.nr, field.p0, field.dp, field.np,
                field.z0, field.dz, field.nz, field.br_map, field.bt_map, field.bz_map)
    if options[3]:
        bz += harmonics_scalar(r, phi, z, adders.m, adders.amplitude,
                                adders.phase, adders.hrmin, adders.hrmax)
    if active and options[4]:
        dbz, dbr, dbt = kicker_scalar(r, phi, adders.start, adders.span,
            adders.krmin, adders.krmax, adders.bz, adders.br, adders.bt)
        bz += dbz
        br += dbr
        bt += dbt
    return bz, br, bt, local


# 嵌套强制内联版本的固定RF多gap对照未通过；保留此编译调用边界。
# 仍在Numba内执行，不返回Python，也不生成整批级间状态。
@njit(inline='never')
def electric_field(r, phi, z, voltage, field, kind, enabled):
    if not enabled:
        return 0.0, 0.0, 0.0, -1
    amplitude = field.scale*voltage
    if kind == 1:
        er, ez, ef, gap, local, flag = spiral_gap_scalar(r, phi, z,
            field.azimuths, amplitude, field.r0, field.dr, field.nr,
            field.p0, field.dp, field.np, field.er_map, field.ez_map, field.ef_map)
        return er, ez, ef, gap
    # 原批量接口按顺序覆盖：倒序查找首个命中，等价于最后一次覆盖。
    # 直接返回也避免四级内联中携带循环输出变量。
    for j in range(len(field.azimuths)-1, -1, -1):
        polygon = field.polygons[j]
        box = field.boxes[j]
        erj, ezj, efj, hit = fixed_gap_scalar(r, phi, amplitude,
            field.azimuths[j]+np.pi/2.0, polygon[:,0], polygon[:,1],
            box[0], box[1], box[2], box[3])
        if hit:
            return erj, ezj, efj, j
    return 0.0, 0.0, 0.0, -1


@njit(inline='always')
def particle_rhs(y, active, stale, sc, q, c, rest, magnetic, adders,
                 main_rf, second_rf, has_second, second_voltage, second_phase,
                 rf_rate, voltage, previous_b, options):
    r, vr, z, vz, phi, energy, phase = y
    bz, br, bt, local = magnetic_field(r, phi, z, active, previous_b, magnetic, adders, options)
    er, ez, ef, gap = 0.0, 0.0, 0.0, -1
    if options[6]:
        er, ez, ef, gap = electric_field(r, phi, z, voltage, main_rf, options[5], True)
    if options[7]:
        main_factor = 0.0
        if gap >= 0:
            main_factor = np.sin(phase+main_rf.shifts[gap])
        er2, ez2, ef2, gap2 = electric_field(r, phi, z, second_voltage, second_rf, options[8], options[9])
        second_factor = np.sin(2.0*phase+second_phase)
        er = er*main_factor+er2*second_factor
        ez = ez*main_factor+ez2*second_factor
        ef = ef*main_factor+ef2*second_factor
    factor = 0.0
    if options[6]:
        factor = 1.0 if options[7] else np.sin(phase+main_rf.shifts[gap])
    if active:
        derivative = motion_scalar(r, vr, vz, energy,
            er*factor+sc[0], ez*factor+sc[1], ef*factor+sc[2],
            bz, br, bt, q, c, rest, rf_rate)
    else:
        # The original post-step API advances only inactive particles' RF clock.
        derivative = (stale[0], stale[1], stale[2], stale[3], stale[4], stale[5], rf_rate)
    return derivative, (bz, br, bt), (er, ez, ef), gap, local


@njit(inline='always')
def intermediate(y, derivative, dt, fraction):
    return (y[0]+fraction*(dt*derivative[0]), y[1]+fraction*(dt*derivative[1]),
            y[2]+fraction*(dt*derivative[2]), y[3]+fraction*(dt*derivative[3]),
            y[4]+fraction*(dt*derivative[4]), y[5]+fraction*(dt*derivative[5]),
            y[6]+fraction*(dt*derivative[6]))


# A compiled function is reused across warmup, new bunches and restarts.
_kernels = {}


def make_fused_increment(options):
    """选项在编译时固定：未开启的场分支不会进入逐粒子计算。

    只按开关组合编译，磁场强度、网格和系数仍是传入的数值/数组。
    """
    @njit(parallel=True, fastmath=False)
    def advance(state, dt, q, c, rest, magnetic, adders,
                        main_rf, second_rf, has_second, second_voltage, second_phase,
                        rates, voltages, bz, br, bt, ez, er, ef, local_phi,
                        gap_index, derivative4, increment, sc_slope=None):
        for i in prange(len(state)):
            y = (state[i,0], state[i,1], state[i,2], state[i,3], state[i,4], state[i,5], state[i,9])
            sc = (state[i,10], state[i,11], state[i,12])
            # Continue the per-particle macrostep extrapolation at stage times.
            slope = (0., 0., 0.) if sc_slope is None else (sc_slope[i,0], sc_slope[i,1], sc_slope[i,2])
            sc_half = tuple_sc_advance(sc, slope, .5*dt)
            sc_end = tuple_sc_advance(sc, slope, dt)
            active = state[i,7] == 1.0 and state[i,8] == 1.0
            stale = (derivative4[i,0], derivative4[i,1], derivative4[i,2],
                     derivative4[i,3], derivative4[i,4], derivative4[i,5])
            a = particle_rhs(y, active, stale, sc, q, c, rest, magnetic, adders,
                main_rf, second_rf, has_second, second_voltage, second_phase,
                rates[0], voltages[0], (bz[i], br[i], bt[i]), options)
            b = particle_rhs(intermediate(y, a[0], dt, .5), active, stale, sc_half,
                q, c, rest, magnetic, adders, main_rf, second_rf, has_second,
                second_voltage, second_phase, rates[1], voltages[1], a[1], options)
            cc = particle_rhs(intermediate(y, b[0], dt, .5), active, stale, sc_half,
                q, c, rest, magnetic, adders, main_rf, second_rf, has_second,
                second_voltage, second_phase, rates[2], voltages[2], b[1], options)
            d = particle_rhs(intermediate(y, cc[0], dt, 1.), active, stale, sc_end,
                q, c, rest, magnetic, adders, main_rf, second_rf, has_second,
                second_voltage, second_phase, rates[3], voltages[3], cc[1], options)
            for j in range(7):
                column = COLUMNS[j]
                increment[i,column] = (dt*a[0][j]+2*(dt*b[0][j])+2*(dt*cc[0][j])+dt*d[0][j])/6
                derivative4[i,column] = d[0][j]
            bz[i], br[i], bt[i] = d[1]
            er[i], ez[i], ef[i] = d[2]
            gap_index[i], local_phi[i] = d[3], d[4]
    return advance


def rk4_step_fused(self, func, t, state, dt, gp, bz, br, bt,
                   ez, er, ef, phi_mod, gap_index, dxdt,
                   survived_local, lost_local, sc_slope=None):
    bmap, emap, harmonics, kickers = gp.Bmap, gp.Emap, gp.BHarmonics, gp.BumpKickers
    second = emap.second_harmonic
    key = (bmap, emap, harmonics, kickers, bmap.field_type, bmap.max_order,
           emap.EnableFlag, second, harmonics.enable_flag,
           False if kickers is None else kickers.enable_flag)
    if not hasattr(self, '_rk4_fused_key') or self._rk4_fused_key != key:
        self._rk4_magnetic = prepare_magnetic(bmap)
        self._rk4_main_rf = prepare_electric(emap)
        self._rk4_second_rf = (self._rk4_main_rf if second is None else
            prepare_electric(second, spatial_only=not hasattr(second, 'GapType')))
        self._rk4_adders = prepare_adders(harmonics, kickers)
        b = self._rk4_magnetic
        e = self._rk4_main_rf
        e2 = self._rk4_second_rf
        a = self._rk4_adders
        options = (b.kind, b.model, b.order, a.harmonic_enabled, a.kicker_enabled,
                   e.kind, e.enabled, second is not None, e2.kind, e2.enabled)
        if options not in _kernels:
            _kernels[options] = make_fused_increment(options)
        self._rk4_advance = _kernels[options]
        self._rk4_fused_key = key
    # Match the original API: callers may retain an increment after the next
    # step. The large stage arrays are eliminated, but this output is owned.
    increment = np.zeros_like(state)
    values = [emap.Interpolation1D_freq_curve(stage_t)
              for stage_t in (t, t+.5*dt, t+.5*dt, t+dt)]
    rates = tuple(v[0]*np.pi*2 for v in values)
    voltages = tuple(v[1] for v in values)
    second_voltage = 0.0 if second is None else emap.second_harmonic_voltage
    second_phase = 0.0 if second is None else emap.second_harmonic_phase_offset
    self._rk4_advance(state, dt, gp.q, gp.c, gp.E0, self._rk4_magnetic,
        self._rk4_adders, self._rk4_main_rf, self._rk4_second_rf,
        second is not None, second_voltage, second_phase, rates, voltages,
        bz, br, bt, ez, er, ef, phi_mod, gap_index, dxdt, increment, sc_slope)
    return increment, bz, br, bt
