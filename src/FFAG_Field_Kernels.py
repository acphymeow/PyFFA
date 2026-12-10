"""Shared single-particle fields and equations used by batch APIs and fused RK4.

Angles, interpolation/extrapolation rules and field addition follow the
original production functions. Only the outer particle loops are removed.
"""
import numpy as np
from numba import njit


@njit(inline='always')
def enge_value_derivative(eta, coefficients):
    p, dp = (coefficients[-1], 0.0)
    for j in range(len(coefficients) - 2, -1, -1):
        dp = dp * eta + p
        p = p * eta + coefficients[j]
    e = np.exp(-abs(p))
    small = e / (1 + e)
    value = small if p >= 0 else 1 - small
    return (value, -small * (1 - small) * dp)


@njit(inline='always')
def enge_profile_scalar(u, geometry, coefficients):
    value, derivative = (0.0, 0.0)
    for j in range(len(geometry)):
        x0, x1, width, strength, sign = geometry[j]
        scale = width / 16.0
        left, dleft = enge_value_derivative((x0 - u) / scale, coefficients[0])
        right, dright = enge_value_derivative((u - x1) / scale, coefficients[1])
        amplitude = abs(strength) * sign
        value += amplitude * left * right
        derivative += amplitude * (-dleft * right + left * dright) / scale
    return (value, derivative)


@njit(inline='always')
def analytical_field_scalar(r, phi, z, b0, index, period, poly, dpoly,
                            geometry, coefficients, model):
    """model=0: original sigmoid; model=1: six-coefficient Enge."""
    phase, dphase = 0.0, 0.0
    for coefficient in poly:
        phase = phase*r+coefficient
    for coefficient in dpoly:
        dphase = dphase*r+coefficient
    u = phi-phase
    u -= period*np.floor(u/period)
    amplitude = b0*r**index if index != 0.0 else b0
    amplitude_prime = b0*index*r**(index-1) if index != 0.0 else 0.0
    if model == 1:
        f, fp = enge_profile_scalar(u, geometry, coefficients)
    else:
        f, fp = 0.0, 0.0
        for j in range(len(geometry)):
            x0, x1, width, strength, sign = geometry[j]
            slope = 16.0/width
            left = 1.0/(1.0+np.exp(-slope*(u-x0)))
            right = 1.0/(1.0+np.exp(slope*(u-x1)))
            value = sign*np.abs(strength)
            f += value*left*right
            dl = slope*left*(1.0-left)
            dr = -slope*right*(1.0-right)
            fp += value*(dl*right+left*dr)
    bz = amplitude*f
    bt = amplitude*fp/r*z
    br = (amplitude_prime*f-amplitude*fp*dphase)*z
    return bz, br, bt


@njit(fastmath=True)
def higher_order_scalar(x, y, z, X0, dX, NX, Y0, dY, NY, Bz_stack, Bfi_stack, Br_stack, max_order, bz_total, br_total, bt_total):
    """叠加 n>=1 的项；保留原索引、外推和局部fastmath设置。"""
    i = int((x - X0) / dX)
    j = int((y - Y0) / dY)
    if i < 0:
        i = 0
    elif i >= NX - 1:
        i = NX - 2
    if j < 0:
        j = 0
    elif j >= NY - 1:
        j = NY - 2
    tx = (x - (X0 + i * dX)) / dX
    ty = (y - (Y0 + j * dY)) / dY
    w00 = (1.0 - tx) * (1.0 - ty)
    w01 = (1.0 - tx) * ty
    w10 = tx * (1.0 - ty)
    w11 = tx * ty
    i1, j1 = (i + 1, j + 1)
    z2 = z * z
    z_even = z2
    z_odd = z_even * z
    for n in range(1, max_order + 1):
        bz = w00 * Bz_stack[n, i, j] + w01 * Bz_stack[n, i, j1] + w10 * Bz_stack[n, i1, j] + w11 * Bz_stack[n, i1, j1]
        bfi = w00 * Bfi_stack[n, i, j] + w01 * Bfi_stack[n, i, j1] + w10 * Bfi_stack[n, i1, j] + w11 * Bfi_stack[n, i1, j1]
        br = w00 * Br_stack[n, i, j] + w01 * Br_stack[n, i, j1] + w10 * Br_stack[n, i1, j] + w11 * Br_stack[n, i1, j1]
        bz_total += bz * z_even
        bt_total += bfi * z_odd
        br_total += br * z_odd
        if n != max_order:
            z_even *= z2
            z_odd *= z2
    return bz_total, br_total, bt_total


@njit(fastmath=False)
def opera_field_scalar(r, phi, z, r0, dr, nr, phi0, dphi, nphi, y0, dy, ny, br_map, bfi_map, bz_map):
    """输入表格角度；保留z对称性，以及超过最外径时的零场。"""
    rp = r
    phip = phi
    zp = z
    if rp > r0 + dr * (nr - 1):
        bz_total = 0.0
        br_total = 0.0
        bt_total = 0.0
        return 0.0, 0.0, 0.0
    sign_z = 1.0
    if zp < 0.0:
        sign_z = -1.0
        zp = -zp
    ir = int((rp - r0) / dr)
    if ir < 0:
        ir = 0
        tr = 0.0
    elif ir >= nr - 1:
        ir = nr - 2
        tr = 1.0
    else:
        tr = (rp - (r0 + ir * dr)) / dr
    ip = int((phip - phi0) / dphi)
    if ip < 0:
        ip = 0
        tp = 0.0
    elif ip >= nphi - 1:
        ip = nphi - 2
        tp = 1.0
    else:
        tp = (phip - (phi0 + ip * dphi)) / dphi
    iy = int((zp - y0) / dy)
    if iy < 0:
        iy = 0
        ty = 0.0
    elif iy >= ny - 1:
        iy = ny - 2
        ty = 1.0
    else:
        ty = (zp - (y0 + iy * dy)) / dy
    ir1 = ir + 1
    ip1 = ip + 1
    iy1 = iy + 1
    wr0 = 1.0 - tr
    wr1 = tr
    wp0 = 1.0 - tp
    wp1 = tp
    wy0 = 1.0 - ty
    wy1 = ty
    br_val = 0.0
    bfi_val = 0.0
    bz_val = 0.0
    for yy in range(2):
        if yy == 0:
            iyq = iy
            wy = wy0
        else:
            iyq = iy1
            wy = wy1
        for rr in range(2):
            if rr == 0:
                irq = ir
                wr = wr0
            else:
                irq = ir1
                wr = wr1
            for pp in range(2):
                if pp == 0:
                    ipq = ip
                    wp = wp0
                else:
                    ipq = ip1
                    wp = wp1
                w = wy * wr * wp
                br_val += w * br_map[iyq, irq, ipq]
                bfi_val += w * bfi_map[iyq, irq, ipq]
                bz_val += w * bz_map[iyq, irq, ipq]
    br_total = sign_z * br_val
    bt_total = sign_z * bfi_val
    bz_total = bz_val
    return bz_total, br_total, bt_total


@njit(fastmath=False)
def harmonics_scalar(r, phi, z, m_arr, amp_arr, phase_arr, rmin_arr, rmax_arr):
    """当前生产误差模型仅叠加Bz，不补入原实现中未开启的分量。"""
    Nh = len(m_arr)
    if r <= 0.0:
        return 0.0
    Bz = 0.0
    Br = 0.0
    Bfi = 0.0
    for k in range(Nh):
        if rmin_arr[k] <= r <= rmax_arr[k]:
            m = m_arr[k]
            A = amp_arr[k]
            ph = phase_arr[k]
            c = np.cos(m * phi + ph)
            Bz += A * c
    return Bz


@njit(fastmath=False)
def kicker_scalar(r, phi, phi_start_arr, phi_span_arr, rmin_arr, rmax_arr, Bz_arr, Br_arr, Bfi_arr):
    Nk = len(phi_start_arr)
    two_pi = 2.0*np.pi
    Bz = 0.0
    Br = 0.0
    Bfi = 0.0
    for k in range(Nk):
        if r < rmin_arr[k] or r > rmax_arr[k]:
            continue
        dphi = phi - phi_start_arr[k]
        dphi = dphi - two_pi * np.floor(dphi / two_pi)
        if 0.0 <= dphi <= phi_span_arr[k]:
            Bz += Bz_arr[k]
            Br += Br_arr[k]
            Bfi += Bfi_arr[k]


    return Bz, Br, Bfi


@njit(fastmath=False)
def fixed_gap_scalar(r, phi, acc_Etot, theta_n, poly_x, poly_y, box_x_min, box_x_max, box_y_min, box_y_max):
    """单个固定gap的空间电场和命中标记，不含RF时间调制。"""
    Nv = len(poly_x)
    er, ez, ef, hit = 0.0, 0.0, 0.0, False
    x = r * np.cos(phi)
    y = r * np.sin(phi)
    if x < box_x_min or x > box_x_max or y < box_y_min or (y > box_y_max):
        return 0.0, 0.0, 0.0, False
    inside = True
    prev = 0.0
    for j in range(Nv):
        x0 = poly_x[j]
        y0 = poly_y[j]
        x1 = poly_x[(j + 1) % Nv]
        y1 = poly_y[(j + 1) % Nv]
        cross = (x1 - x0) * (y - y0) - (y1 - y0) * (x - x0)
        if j == 0:
            prev = cross
        elif cross * prev < 0.0:
            inside = False
            break
    if inside:
        dtheta = theta_n - phi
        er = acc_Etot * np.cos(dtheta)
        ef = acc_Etot * np.sin(dtheta)
        ez = 0.0
        hit = True
    return er, ez, ef, hit


@njit(fastmath=False)
def electric_map_scalar(x, y, z, X0, dX, NX, Y0, dY, NY, Er_map, Ezcoef_map, Ephi_map, rf_amp):
    flag = 0
    i = int(np.floor((x - X0) / dX))
    j = int(np.floor((y - Y0) / dY))
    if i < 0:
        i = 0
        flag = 1
    elif i >= NX - 1:
        i = NX - 2
        flag = 1
    if j < 0:
        j = 0
        flag = 1
    elif j >= NY - 1:
        j = NY - 2
        flag = 1
    xx0 = X0 + i * dX
    yy0 = Y0 + j * dY
    tx = (x - xx0) / dX
    ty = (y - yy0) / dY
    w00 = (1.0 - tx) * (1.0 - ty)
    w01 = (1.0 - tx) * ty
    w10 = tx * (1.0 - ty)
    w11 = tx * ty
    er00 = Er_map[i, j]
    er01 = Er_map[i, j + 1]
    er10 = Er_map[i + 1, j]
    er11 = Er_map[i + 1, j + 1]
    er_val = w00 * er00 + w01 * er01 + w10 * er10 + w11 * er11
    ez00 = Ezcoef_map[i, j]
    ez01 = Ezcoef_map[i, j + 1]
    ez10 = Ezcoef_map[i + 1, j]
    ez11 = Ezcoef_map[i + 1, j + 1]
    ezcoef_val = w00 * ez00 + w01 * ez01 + w10 * ez10 + w11 * ez11
    ef00 = Ephi_map[i, j]
    ef01 = Ephi_map[i, j + 1]
    ef10 = Ephi_map[i + 1, j]
    ef11 = Ephi_map[i + 1, j + 1]
    ephi_val = w00 * ef00 + w01 * ef01 + w10 * ef10 + w11 * ef11
    er = rf_amp * er_val
    ez = rf_amp * ezcoef_val * z
    ef = rf_amp * ephi_val
    return er, ez, ef, flag


@njit
def spiral_gap_scalar(r, phi, z, gap_azimuths, rf_amp,
                      r0, dr, nr, phi0, dphi, nphi, er_map, ez_map, ef_map):
    """Keep the original first-matching-gap rule and radial extrapolation."""
    phi_max = phi0+dphi*(nphi-1)
    for gap in range(len(gap_azimuths)):
        local = phi-gap_azimuths[gap]
        shift = np.round(((phi0+phi_max)*0.5-local)/(2.0*np.pi))
        local += shift*(2.0*np.pi)
        if phi0 <= local <= phi_max:
            er, ez, ef, flag = electric_map_scalar(
                r, local, z, r0, dr, nr, phi0, dphi, nphi,
                er_map, ez_map, ef_map, rf_amp)
            return er, ez, ef, gap, local, flag
    return 0.0, 0.0, 0.0, -1, 0.0, 0


@njit(inline='always')
def motion_scalar(r, vr, vz, energy, er, ez, ef, bz, br, bt,
                  q, c, rest_energy, rf_rate):
    """Total electric fields already include RF modulation and frozen SC."""
    inv_gamma2 = (rest_energy/energy)**2
    beta2 = 1.0-inv_gamma2
    v2 = beta2*(c*c)
    vperp2 = v2-vr**2-vz**2
    phi_dot = np.sqrt(vperp2)/r
    work = vr*er+(r*phi_dot)*ef+vz*ez
    ar = (r*phi_dot*phi_dot+q*c**2/energy*(er-r*phi_dot*bz+vz*bt)
          -q*vr/energy*work)
    az = q*c**2/energy*(ez+r*phi_dot*br-vr*bt)-q*vz/energy*work
    return vr, ar, vz, az, phi_dot, q*work, rf_rate
