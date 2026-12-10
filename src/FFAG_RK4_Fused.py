"""解析Enge M=0/RF关闭的融合RK4；SC列10/11/12接口保留。"""
import numpy as np
from numba import njit, prange

COLUMNS = (0,1,2,3,4,5,9)

@njit(inline='always', fastmath=False)
def enge6(eta, coefficients):
    p, dp = coefficients[5], 0.
    for j in range(4, -1, -1):
        dp = dp*eta+p
        p = p*eta+coefficients[j]
    e = np.exp(-abs(p))
    small = e/(1.+e)
    value = small if p >= 0. else 1.-small
    return value, -small*(1.-small)*dp

@njit(inline='always', fastmath=False)
def particle_rhs(y, er, ez, ef, rf_rate, q, c, rest_energy, field):
    # field只含标量/数组，不把Python磁场对象传入Numba。
    b0, index, period, poly, dpoly, geometry, entrance, exit = field
    r, vr, z, vz, phi, energy, rf_phase = y
    phi_mod = phi-period*np.floor(phi/period)
    phase, dphase = 0., 0.
    for coefficient in poly:
        phase = phase*r+coefficient
    for coefficient in dpoly:
        dphase = dphase*r+coefficient
    u = phi_mod-phase
    u -= period*np.floor(u/period)
    amplitude = b0*r**index
    amplitude_prime = index*amplitude/r if index != 0. else 0.
    f, fp = 0., 0.
    for j in range(geometry.shape[0]):
        x0, x1 = geometry[j, 0], geometry[j, 1]
        slope, strength = geometry[j, 2], geometry[j, 3]
        left, dl = enge6((x0-u)*slope, entrance)
        right, dr = enge6((u-x1)*slope, exit)
        f += strength*left*right
        fp += strength*(-dl*right+left*dr)*slope
    bz = amplitude*f
    br = (amplitude_prime*f-amplitude*fp*dphase)*z
    bt = amplitude*fp/r*z

    inv_gamma2 = (rest_energy/energy)**2
    v2 = (1.-inv_gamma2)*(c*c)
    phi_dot = np.sqrt(v2-vr**2-vz**2)/r
    work = vr*er+(r*phi_dot)*ef+vz*ez
    ar = (r*phi_dot*phi_dot+q*c**2/energy*(er-r*phi_dot*bz+vz*bt)
          -q*vr/energy*work)
    az = q*c**2/energy*(ez+r*phi_dot*br-vr*bt)-q*vz/energy*work
    return vr, ar, vz, az, phi_dot, q*work, rf_rate, bz, br, bt, phi_mod

@njit(inline='always', fastmath=False)
def intermediate(y, derivative, dt, factor):
    # 先dt*导数，再乘factor，对齐生产NumPy表达式的运算顺序。
    return (y[0]+factor*(dt*derivative[0]), y[1]+factor*(dt*derivative[1]),
            y[2]+factor*(dt*derivative[2]), y[3]+factor*(dt*derivative[3]),
            y[4]+factor*(dt*derivative[4]), y[5]+factor*(dt*derivative[5]),
            y[6]+factor*(dt*derivative[6]))

@njit(parallel=True, fastmath=False)
def fused_increment(state, dt, q, c, rest_energy, field, rf_rates,
               bz, br, bt, phi_mod, derivative4, increment):
    for i in prange(state.shape[0]):
        if state[i, 7] != 1. or state[i, 8] != 1.:
            # 未注入/失活粒子的RF时钟依旧推进。
            increment[i, 9] = (dt*rf_rates[0]+2*(dt*rf_rates[1])+
                             2*(dt*rf_rates[2])+dt*rf_rates[3])/6
            derivative4[i, 9] = rf_rates[3]
            phi = state[i, 4]
            phi_mod[i] = phi-field[2]*np.floor(phi/field[2])
            continue
        y = (state[i, 0], state[i, 1], state[i, 2], state[i, 3],
             state[i, 4], state[i, 5], state[i, 9])
        # 三个SC场从本步初态读一次，四级保持同一份冻结场。
        er, ez, ef = state[i, 10], state[i, 11], state[i, 12]
        a = particle_rhs(y, er, ez, ef, rf_rates[0], q, c, rest_energy, field)
        b = particle_rhs(intermediate(y, a, dt, .5),
                         er, ez, ef, rf_rates[1], q, c, rest_energy, field)
        cc = particle_rhs(intermediate(y, b, dt, .5),
                          er, ez, ef, rf_rates[2], q, c, rest_energy, field)
        d = particle_rhs(intermediate(y, cc, dt, 1.),
                         er, ez, ef, rf_rates[3], q, c, rest_energy, field)
        for j in range(7):
            column = COLUMNS[j]
            increment[i, column] = (dt*a[j]+2*(dt*b[j])+2*(dt*cc[j])+dt*d[j])/6
            derivative4[i, column] = d[j]
        # 生产工作缓冲区在第四次RHS后保留第四级的场。
        bz[i], br[i], bt[i], phi_mod[i] = d[7], d[8], d[9], d[10]

def rk4_step_fused(self, func, t, state, dt, gp, bz, br, bt,
                   ez, er, ef, phi_mod, gap_index, dxdt,
                   survived_local, lost_local):
    if (not hasattr(self, '_rk4_fused_increment')
            or self._rk4_fused_bmap is not gp.Bmap
            or self._rk4_fused_increment.shape != state.shape):
        bmap = gp.Bmap
        if bmap.field_type != 'analytical' or bmap.fringe_model != 'enge' or bmap.max_order != 0:
            raise ValueError('融合RK4当前要求解析Enge场、max_order=0')
        if gp.Emap.EnableFlag or gp.Emap.second_harmonic is not None:
            raise ValueError('融合RK4当前要求RF加速关闭，RF时钟仍正常推进')
        if gp.BHarmonics.enable_flag or (gp.BumpKickers is not None and gp.BumpKickers.enable_flag):
            raise ValueError('融合RK4当前要求磁场误差和kicker关闭')
        geometry = bmap.convex_params.copy()
        geometry[:, 2] = 16./geometry[:, 2]
        geometry[:, 3] = abs(geometry[:, 3])*geometry[:, 4]
        geometry = np.ascontiguousarray(geometry[:, :4])
        entrance = np.ascontiguousarray(bmap.enge_coefficients[0])
        exit = np.ascontiguousarray(bmap.enge_coefficients[1])
        self._rk4_fused_field = (bmap.B0, bmap.k_value, 2*np.pi/bmap.Nsectors,
                                bmap.s_rad_polynomial, bmap.s_rad_polynomial_prime,
                                geometry, entrance, exit)
        self._rk4_fused_bmap = bmap
        self._rk4_fused_increment = np.zeros_like(state)
    rates = tuple(gp.Emap.Interpolation1D_freq_curve(stage_t)[0]*2*np.pi
                  for stage_t in (t, t+.5*dt, t+.5*dt, t+dt))
    fused_increment(state, dt, gp.q, gp.c, gp.E0, self._rk4_fused_field, rates,
                    bz, br, bt, phi_mod, dxdt, self._rk4_fused_increment)
    ez.fill(0.)
    er.fill(0.)
    ef.fill(0.)
    gap_index.fill(-1)
    return self._rk4_fused_increment, bz, br, bt
