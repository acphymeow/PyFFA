"""Enge edge evaluation shared by analytical tracking and Taylor-map generation.

E(eta)=1/(1+exp(sum(c_j*eta**j))), eta=angular_offset/(W0/16).
Coefficients have shape (2,6): entrance/exit, each ordered c0..c5.
The linear choice (0,1,0,0,0,0) reproduces the original sigmoid exactly.
"""

from math import comb

import numba as nb
import numpy as np
from numpy.polynomial import polynomial


def read_fringe_config(bmap):
    model = bmap["fringe_model"]
    if model == "sigmoid":
        return model, np.empty((2, 0), dtype=float)
    if model != "enge":
        raise ValueError("Bmap['fringe_model'] must be 'sigmoid' or 'enge'")
    coefficients = np.asarray(bmap["enge_coefficients"], dtype=float)
    if coefficients.shape != (2, 6) or not np.all(np.isfinite(coefficients)):
        raise ValueError("Bmap['enge_coefficients'] must contain two finite rows of c0..c5")
    return model, np.ascontiguousarray(coefficients)


@nb.njit
def enge_value_derivative(eta, coefficients):
    p, dp = coefficients[-1], 0.0
    for j in range(len(coefficients)-2, -1, -1):
        dp = dp*eta+p
        p = p*eta+coefficients[j]
    e = np.exp(-abs(p))
    small = e/(1+e)
    value = small if p >= 0 else 1-small
    return value, -small*(1-small)*dp


@nb.njit
def enge_profile_scalar(u, geometry, coefficients):
    value, derivative = 0.0, 0.0
    for j in range(len(geometry)):
        x0, x1, width, strength, sign = geometry[j]
        scale = width/16.0
        left, dleft = enge_value_derivative((x0-u)/scale, coefficients[0])
        right, dright = enge_value_derivative((u-x1)/scale, coefficients[1])
        amplitude = abs(strength)*sign
        value += amplitude*left*right
        derivative += amplitude*(-dleft*right+left*dright)/scale
    return value, derivative


@nb.njit
def enge_profile_01(u, geometry, coefficients):
    values, derivatives = np.empty_like(u), np.empty_like(u)
    for i in range(u.size):
        value, derivative = enge_profile_scalar(u.flat[i], geometry, coefficients)
        values.flat[i], derivatives.flat[i] = value, derivative
    return values, derivatives


@nb.njit(parallel=True)
def enge_bfields_njit(r, fi, z, inj, alive, bz, br, bt, s_poly, ds_poly,
                      b0, field_index, nsectors, geometry, coefficients):
    period = 2*np.pi/nsectors
    for i in nb.prange(r.size):
        if inj[i] != 1 or alive[i] != 1:
            continue
        phase, dphase = 0.0, 0.0
        for c in s_poly:
            phase = phase*r[i]+c
        for c in ds_poly:
            dphase = dphase*r[i]+c
        u = fi[i]-phase
        u -= period*np.floor(u/period)
        f, fp = enge_profile_scalar(u, geometry, coefficients)
        a = b0*r[i]**field_index
        ap = b0*field_index*r[i]**(field_index-1) if field_index != 0 else 0.0
        bz[i] = a*f
        br[i] = (ap*f-a*fp*dphase)*z[i]
        bt[i] = a*fp/r[i]*z[i]


class EngeFringeParameters(list):
    """Picklable geometry list carrying Enge data through the existing generator.

    Iteration retains the original (x0,x1,W0,(strength,sign)) layout.
    """

    def __init__(self, geometry, coefficients):
        super().__init__(geometry)
        self.coefficients = coefficients
        self.geometry_array = np.asarray([
            (x0, x1, width, strength, sign)
            for x0, x1, width, (strength, sign) in geometry
        ], dtype=float)
        if np.any(self.geometry_array[:, 2] <= 0):
            raise ValueError("Nonzero magnets require positive fringe_width_1")

    def evaluate(self, x, order):
        x = np.asarray(x, dtype=float)
        if order <= 1:
            value, derivative = enge_profile_01(x, self.geometry_array, self.coefficients)
            return value, value if order == 0 else derivative
        value, derivative = np.zeros_like(x), np.zeros_like(x)
        for x0, x1, width, (strength, sign) in self:
            left = enge_derivatives(-x, self.coefficients[0], width/16, -x0, order)
            right = enge_derivatives(x, self.coefficients[1], width/16, x1, order)
            amplitude = abs(strength)*sign
            value += amplitude*left[0]*right[0]
            for j in range(order+1):
                derivative += amplitude*comb(order, j)*(-1)**j*left[j]*right[order-j]
        return value, derivative


def enge_derivatives(s, coefficients, length_scale=1.0, s0=0.0, max_order=8):
    """返回 [f, df/ds, ..., d^max_order f/ds^max_order]。

    输出形状为 (max_order + 1, *s.shape)，也支持标量 s。
    对 g(p)=1/(1+exp(p))，令 Q_0(y)=y，则
        g^(n)(p) = Q_n(g(p)),
        Q_(n+1)(y) = -y(1-y) Q_n'(y)。
    最后使用不完全 Bell 多项式组合 P 的各阶导数。
    """
    if not isinstance(max_order, (int, np.integer)) or max_order < 0:
        raise ValueError("max_order must be a nonnegative integer")
    if not np.isfinite(length_scale) or length_scale <= 0:
        raise ValueError("length_scale must be finite and positive")
    coefficients = np.asarray(coefficients, dtype=float)
    if coefficients.ndim != 1 or coefficients.size == 0:
        raise ValueError("coefficients must be a nonempty one-dimensional array")
    if not np.all(np.isfinite(coefficients)):
        raise ValueError("coefficients must be finite")
    s = np.asarray(s, dtype=float)
    if not np.all(np.isfinite(s)) or not np.isfinite(s0):
        raise ValueError("s and s0 must be finite")

    eta = (s - s0) / length_scale
    p = polynomial.polyval(eta, coefficients)
    if not np.all(np.isfinite(p)):
        raise ValueError("P(eta) is outside the finite floating-point range")

    # 只计算非正数的指数，避免 exp(P) 溢出。
    exp_negative = np.exp(-np.abs(p))
    small_value = exp_negative / (1.0 + exp_negative)
    values = np.zeros((max_order + 1,) + s.shape)
    values[0] = np.where(p >= 0, small_value, 1.0 - small_value)
    if max_order == 0:
        return values

    # 在 y <= 1/2 处评价导数多项式，改善接近 f=1 时的消减误差。
    outer_derivatives = np.zeros_like(values)
    derivative_polynomial = np.array([0.0, 1.0])
    for order in range(1, max_order + 1):
        derivative_polynomial = polynomial.polymul(
            polynomial.polyder(derivative_polynomial), [0.0, -1.0, 1.0]
        )
        positive_side = polynomial.polyval(small_value, derivative_polynomial)
        outer_derivatives[order] = np.where(
            p >= 0, positive_side, (-1) ** (order + 1) * positive_side
        )

    # P 的导数直接相对 s 计算，包含 length_scale^(-order)。
    inner_derivatives = np.zeros_like(values)
    for order in range(1, max_order + 1):
        inner_derivatives[order] = polynomial.polyval(
            eta, polynomial.polyder(coefficients, m=order)
        ) / length_scale**order

    # B[n,k] = sum_j C(n-1,j-1) P^(j) B[n-j,k-1]。
    bell = np.zeros((max_order + 1, max_order + 1) + s.shape)
    bell[0, 0] = 1.0
    for order in range(1, max_order + 1):
        for terms in range(1, order + 1):
            for inner_order in range(1, order - terms + 2):
                bell[order, terms] += (
                    comb(order - 1, inner_order - 1)
                    * inner_derivatives[inner_order]
                    * bell[order - inner_order, terms - 1]
                )
            values[order] += outer_derivatives[terms] * bell[order, terms]
    return values
