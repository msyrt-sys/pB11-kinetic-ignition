"""
Second solution of the steady balance: maxima of M and M_x with the fusion alphas.

Written with Claude Code (Opus 5.6, Anthropic) in December 2026 from the text of the paper, before the
main code was opened. Two conventions were afterwards taken from the main code: the Coulomb logarithms
of the ions and the way in which the widths of the birth spectrum are applied. Both are
described in the paper. See README.md.

It shares with ../src the physical constants, the cross-section functions sigma(E) and the
transport integrals of proton-alpha scattering. The reactivity integral, the alpha distribution,
the power terms, the root finding and the maximization are separate code. The first integral of
the alpha equation,

    4 pi v^2 (D f' + A f) = S N(v),   N(v) = fraction of the alphas born above v,

is solved with an integrating factor from f = 0 at (3/2) T_i upward (Simpson rule), not with the
finite-volume scheme of the main code.

Usage: python steady_burn.py > steady_burn.json     (about 2 min)
"""
from functools import lru_cache
import json
import os
import sys

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.linalg import solve_banded
from scipy.optimize import brentq, minimize
from scipy.special import erf, kve

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
import alpha_p_elastic as elastic                # noqa: E402
import constants as c                            # noqa: E402
import cross_sections as xsec                    # noqa: E402

KEV, E4, WATT = c.keV_to_erg, c.e_esu**4, 1e-7
M_P, M_B, M_A, M_E = c.m_p_g, c.m_B_g, c.m_alpha_g, c.m_e_g
Q, REST = c.Q_pB11_keV, c.E_rest_keV
SIGMA = {'TB': xsec.sigma_TB, 'wang': xsec.sigma_wang, 'NS': xsec.sigma_NS}
E_MAX, CELLS = 14000.0, 1500                     # upper limit (keV) and Simpson intervals of the alpha grid


# ---------------------------------------------------------------- reactivity
def gauss_panels(edges, n):
    x, w = np.polynomial.legendre.leggauss(n)
    a, b = np.asarray(edges[:-1])[:, None], np.asarray(edges[1:])[:, None]
    return (0.5 * (b - a) * (x + 1) + a).ravel(), (0.5 * (b - a) * w).ravel()


ENERGY, WEIGHT = gauss_panels(np.unique(np.concatenate([
    np.geomspace(0.5, 100, 12), np.arange(100, 130, 10.0), np.arange(130, 166.1), np.arange(170, 400, 10.0),
    np.arange(400, 1000.1, 25.0), [642.0, 668.0, 700.0], np.arange(1000, 3500.1, 50.0),
    np.arange(3500, 9760.1, 100.0), [9760.0]])), 12)


@lru_cache(maxsize=None)
def reactivity(name, T):
    """<sigma v> (cm^3/s) and mean center-of-mass energy of the reacting pairs (keV)."""
    k = SIGMA[name](ENERGY) * ENERGY * np.exp(-ENERGY / T) * WEIGHT
    return (np.sqrt(8.0 / (np.pi * c.mu_pB11_g)) * (T * KEV)**-1.5 * k.sum() * c.barn_cm2 * KEV**2,
            (k * ENERGY).sum() / k.sum())


# ---------------------------------------------------------------- electrons
def relativistic_factor(T_e):
    x = T_e / REST
    return np.sqrt(0.5 * np.pi * x) * (1 + 2 * x + 2 * x * x) / kve(2, 1 / x)


def electron_energy(T_e):
    """Mean kinetic energy (keV) of relativistic Maxwellian electrons."""
    x = T_e / REST
    return REST * (3 * x + kve(1, 1 / x) / kve(2, 1 / x) - 1)


def coulomb_log(n_e, T_e):
    return 24 - np.log(np.sqrt(n_e) / (1e3 * T_e))


def bremsstrahlung(n_e, nZ2, T_e):
    x = T_e / REST
    return 5.34e-31 * n_e**2 * np.sqrt(T_e) * (nZ2 / n_e * (1 + 1.78 * x**1.34)
                                             + 2.12 * x * (1 + 1.1 * x + x * x - 1.25 * x**2.5))


def exchange(n_e, n_p, n_B, T_i, T_e):
    s = 0.0
    for n, Z, m in ((n_p, 1, M_P), (n_B, 5, M_B)):
        rate = 4 * np.sqrt(2 * np.pi) * n * Z**2 * E4 * coulomb_log(n_e, T_e) / (3 * np.sqrt(M_E) * (T_e * KEV)**1.5)
        s += 3 * M_E / m * n_e * rate * (T_i - T_e) * KEV
    return s * relativistic_factor(T_e) * WATT


def cold_ion_share(n_p, n_B, T_e):
    """Electron share of the energy of an alpha with Q/3 that slows down on ions at rest."""
    E_c = 59.2 * T_e * ((n_p * c.amu_g / M_P + 25 * n_B * c.amu_g / M_B) / (n_p + 5 * n_B))**(2 / 3)
    y = Q / 3 / E_c
    x, w = np.polynomial.legendre.leggauss(80)
    t = 0.5 * np.sqrt(y) * (x + 1)
    return 1 - np.sum(np.sqrt(y) * w * t / (1 + t**3)) / y


# ---------------------------------------------------------------- alphas
MU_PA = M_P * M_A / (M_P + M_A)
_E_TABLE = np.geomspace(2e-3, 30.0, 700)                                    # center-of-mass energy (MeV)
_TRANSPORT = CubicSpline(np.log(_E_TABLE), np.array([elastic.transport_excess(E) for E in _E_TABLE]) * c.fm2_to_cm2)


def nuclear_moments(v, T_i):
    """A/n_p and D/n_p of alphas with speed v on Maxwellian protons, from the first two velocity moments
    of the cross section in excess of Rutherford scattering."""
    beta = M_P / (2 * T_i * KEV)
    width = 8.5 / np.sqrt(2 * beta)
    x, w = np.polynomial.legendre.leggauss(160)
    lo, hi = np.maximum(1e6, v - width), v + width
    u = 0.5 * (hi - lo)[:, None] * (x + 1) + lo[:, None]
    a = 2 * beta * u * v[:, None]
    e = np.exp(-2 * a)
    I0 = (1 - e) / a                                                         # int mu^k exp[a (mu - 1)] dmu
    I1 = (1 + e) / a - I0 / a
    I2 = (1 - e) / a - 2 * I1 / a
    f = ((beta / np.pi)**1.5 * 2 * np.pi * u * u * np.exp(-beta * (u - v[:, None])**2)
         * 0.5 * (hi - lo)[:, None] * w)
    S1, SB, S2 = np.moveaxis(_TRANSPORT(np.log(np.maximum(0.5 * MU_PA * u * u / (1e3 * KEV), _E_TABLE[0]))), -1, 0)
    r = MU_PA / M_A
    parallel = r * r * np.sum(f * u**3 * (SB * I2 + 0.5 * S2 * (I0 - I2)), axis=1)
    perpendicular = r * r * np.sum(f * u**3 * (SB * (I0 - I2) + 0.5 * S2 * (I0 + I2)), axis=1)
    slope = CubicSpline(v, 0.5 * v * v * parallel).derivative()(v)
    return r * np.sum(f * u * u * S1 * I1, axis=1) + slope / v**2 - perpendicular / (2 * v), 0.5 * parallel


def chandrasekhar(x):
    return (erf(np.sqrt(x)) - 2 / np.sqrt(np.pi) * np.sqrt(x) * np.exp(-x)) / (2 * x)


class Alphas:
    """Distribution of the alphas above (3/2) T_i; everything that depends only on T_i is stored."""

    def __init__(self, name, T_i):
        self.T_i, (_, self.E_cm) = T_i, reactivity(name, T_i)
        lo, hi = (np.sqrt(2 * E * KEV / M_A) for E in (1.5 * T_i, E_MAX))
        self.v = v = np.linspace(lo, hi, 2 * CELLS + 1)
        self.born_above = np.zeros_like(v)
        for w, share, width in ((2 / 3, 4 / 9, 350.0), (1 / 3, 1 / 9, 550.0)):
            E_g = share * (Q + self.E_cm)
            spread = T_i / 3 + width**2 / (2 * E_g)
            U, s = np.sqrt(2 * (E_g + 0.5 * T_i - 1.5 * spread) * KEV / M_A), np.sqrt(spread * KEV / M_A)
            a, b = (v + U) / (np.sqrt(2) * s), (v - U) / (np.sqrt(2) * s)
            self.born_above += w * (1 - 0.5 * (erf(a) + erf(b))
                                    + s / (U * np.sqrt(2 * np.pi)) * (np.exp(-b * b) - np.exp(-a * a)))
        self.ions = []
        for Z, m in ((1, M_P), (5, M_B)):
            mu, u2 = m * M_A / (m + M_A), 4000.0 * KEV / M_A + 3 * T_i * KEV / m
            self.ions.append((4 * np.pi * (2 * Z)**2 * E4 / (M_A**2 * v) * chandrasekhar(m * v * v / (2 * T_i * KEV)),
                              max(2 * Z * c.e_esu**2 / (mu * u2), c.hbar_erg_s / (2 * mu * np.sqrt(u2)))))
        nodes = np.linspace(lo, hi, 240)
        self.nuclear = [CubicSpline(nodes, q)(v) for q in nuclear_moments(nodes, T_i)]

    def solve(self, n_p, n_B, n_e, T_e):
        """Density (s) and energy given to the electrons (keV) for a source of 1 alpha cm^-3 s^-1."""
        v, T_i = self.v, self.T_i
        d, n_fuel = v[1] - v[0], n_p + 5 * n_B
        D_e = (16 * np.pi * E4 * n_e / (M_A**2 * v) * chandrasekhar(M_E * v * v / (2 * T_e * KEV))
               * coulomb_log(n_fuel, T_e) * relativistic_factor(T_e))
        A_e = D_e * M_A * v / (T_e * KEV)
        debye = np.sqrt(KEV / (4 * np.pi * c.e_esu**2 * (n_fuel / T_e + (n_p + 25 * n_B) / T_i)))
        D_i = sum(n * np.log(debye / b) * q for n, (q, b) in zip((n_p, n_B), self.ions))
        A = A_e + D_i * M_A * v / (T_i * KEV) + n_p * self.nuclear[0]
        D = D_e + D_i + n_p * self.nuclear[1]
        h, g = A / D, self.born_above / (4 * np.pi * v * v * D)                  # f' = g - h f
        h0, hm, h1, g0, gm, g1 = h[:-2:2], h[1:-1:2], h[2::2], g[:-2:2], g[1:-1:2], g[2::2]
        half, full = d / 12 * (5 * h0 + 8 * hm - h1), d / 3 * (h0 + 4 * hm + h1)
        f = np.zeros_like(v)
        step = d / 3 * (np.exp(-full) * g0 + 4 * np.exp(half - full) * gm + g1)
        f[2::2] = solve_banded((1, 0), np.vstack([np.ones(step.size), np.append(-np.exp(-full[1:]), 0.0)]), step)
        f[1::2] = (f[:-2:2] * np.exp(-half)
                   + d / 12 * (5 * np.exp(-half) * g0 + 8 * gm - np.exp(full - half) * g1))
        w = np.full_like(v, 2.0)
        w[1::2] = 4.0
        w[[0, -1]] = 1.0
        w *= 4 * np.pi * d / 3
        return np.sum(w * v * v * f), np.sum(w * M_A * v**3 * (D_e * (g - h * f) + A_e * f)) / KEV


@lru_cache(maxsize=None)
def alphas(name, T_i):
    return Alphas(name, T_i)


# ---------------------------------------------------------------- balance
def balance(name, T_i, f_B, mode, n_i=1e14, tau_E=np.inf):
    """mode: 'pure fuel', 'with alphas', 'steady burn' or 'steady burn, no electrons replaced'."""
    n_p, n_B = (1 - f_B) * n_i, f_B * n_i
    P_F = n_p * n_B * reactivity(name, T_i)[0] * Q * KEV * WATT
    rate = P_F / (Q * KEV * WATT)
    burn, out = mode.startswith('steady'), {'n_alpha': 0.015 * n_i if mode != 'pure fuel' else 0.0}

    def electrons(T_e):
        if mode == 'pure fuel':
            n_a, P_ae = 0.0, cold_ion_share(n_p, n_B, T_e) * P_F
        else:
            n_a, last = out['n_alpha'], np.inf
            while abs(n_a - last) > 1e-10 * n_i:
                last = n_a
                density, to_e = alphas(name, T_i).solve(n_p, n_B, n_p + 5 * n_B + 2 * n_a, T_e)
                n_a = 3 * rate * density
            P_ae = 3 * rate * to_e * KEV * WATT
        n_e = n_p + 5 * n_B + 2 * n_a
        P_B = bremsstrahlung(n_e, n_p + 25 * n_B + 4 * n_a, T_e)
        P_xe = 6 * rate * electron_energy(T_e) * KEV * WATT if mode == 'steady burn' else 0.0
        U_e = n_e * electron_energy(T_e) * KEV * WATT
        out.update(T_e=T_e, n_alpha=n_a, P_ae=P_ae, P_B=P_B, P_xe=P_xe, U=U_e + 1.5 * n_i * T_i * KEV * WATT)
        return (exchange(n_e, n_p, n_B, T_i, T_e) + P_ae - P_B - P_xe - U_e / tau_E) / P_F

    electrons(brentq(electrons, 5.0, 0.9999 * T_i, xtol=1e-8, rtol=1e-12))
    P_x = out['P_xe'] + (4.5 * T_i * rate * KEV * WATT if burn else 0.0)
    ratio = P_F / (out['P_B'] + P_x + out['U'] / tau_E)
    return {'ratio': ratio, 'T_i_keV': T_i, 'f_B': f_B, 'T_e_keV': out['T_e'], 'n_alpha_over_n_i': out['n_alpha'] / n_i,
            'P_alpha_e_over_P_F': out['P_ae'] / P_F}


def maximum(name, mode, **options):
    def cost(z):
        inside = 0.3 < z[0] < 15 and 0.1 < z[1] < 6
        return -balance(name, 100 * float(z[0]), 0.1 * float(z[1]), mode, **options)['ratio'] if inside else 1e3
    z = np.array([3.0, 1.3])
    z = minimize(cost, z, method='Nelder-Mead',
                 options=dict(xatol=1e-4, fatol=1e-10, initial_simplex=z + [[0, 0], [0.25, 0], [0, 0.08]])).x
    return balance(name, 100 * float(z[0]), 0.1 * float(z[1]), mode, **options)


def main():
    out = {}
    for name in SIGMA:
        cases = [(m, m, {}) for m in ('pure fuel', 'with alphas', 'steady burn', 'steady burn, no electrons replaced')]
        cases += [('with alphas, n_i = 1e20 cm^-3', 'with alphas', dict(n_i=1e20)),
                  ('steady burn, n_i = 1e24 cm^-3', 'steady burn', dict(n_i=1e24)),
                  ('steady burn, n_i tau_E = 1e16 cm^-3 s', 'steady burn', dict(tau_E=100.0))]
        out[name] = {label: maximum(name, mode, **o) for label, mode, o in cases}
        alphas.cache_clear()
    print(json.dumps(out, indent=2))


if __name__ == '__main__':
    main()
