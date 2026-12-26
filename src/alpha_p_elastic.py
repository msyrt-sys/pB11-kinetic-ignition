"""
alpha_p_elastic.py — nuclear plus Coulomb elastic scattering of protons on 4He.

Spin-1/2 on spin-0 scattering with the S1/2, P1/2 and P3/2 partial waves. The
phase shifts follow from the Coulomb-modified effective-range expansion

  C_0^2 k cot d_0                    = -1/a + r k^2/2            - 2 k_C h(eta)
  C_0^2 (1+eta^2) k^3 cot d_1(J)     = -1/a + r k^2/2 - P k^4/4  - 2 k_C k^2 (1+eta^2) h(eta)

  eta = k_C/k,  k_C = Z1 Z2 alpha mu c^2/(hbar c),  C_0^2 = 2 pi eta/(exp(2 pi eta) - 1),
  h(eta) = Re psi(i eta) - ln(eta),

with the parameters of the phase-shift analysis of Arndt, Long and Roper,
Nucl. Phys. A 209, 429 (1973), as tabulated (same convention) by Higa, EPJ Web
Conf. 3, 06001 (2010) = arXiv:1001.0540, Table 3 (S1/2, P3/2), and by Koenig, Lee
and Hammer, J. Phys. G 40, 045106 (2013) = arXiv:1210.8304, Table II (all three).
No parameter is adjusted here. The amplitudes are

  f = f_C + (1/k) Sum_l e^{2 i sigma_l} [(l+1) T_{l+} + l T_{l-}] P_l(cos th)
  g =       (1/k) Sum_l e^{2 i sigma_l} [T_{l+} - T_{l-}] sin(th) P_l'(cos th)
  T = e^{i d} sin d,   dsigma/dOmega = |f|^2 + |g|^2,
  f_C = -eta/(2 k sin^2(th/2)) exp(-i eta ln sin^2(th/2) + 2 i sigma_0).

The part of dsigma/dOmega beyond |f_C|^2 (nuclear plus interference) enters
the kinetic model through transport_excess() and excess_table().

Energies in MeV (centre of mass unless stated), lengths in fm.
"""
import numpy as np
from scipy.special import digamma, loggamma

from constants import (alpha_fs, hbar_c_MeV_fm, m_alpha_u, m_p_u, u_to_MeV,
                       Z_alpha, Z_p)

M_P_MEV = m_p_u * u_to_MeV
M_ALPHA_MEV = m_alpha_u * u_to_MeV
MU_MEV = M_P_MEV * M_ALPHA_MEV / (M_P_MEV + M_ALPHA_MEV)
K_C = Z_alpha * Z_p * alpha_fs * MU_MEV / hbar_c_MeV_fm        # fm^-1

# channel: (l, a [fm^(2l+1)], r [fm^(1-2l)], P [fm]) and quoted 1-sigma errors. The error
# of the P3/2 effective range is 0.013 in Higa and 0.113 in Koenig et al.
ERE = {
    'S1/2': dict(l=0, a=4.97, r=1.295, P=0.0),
    'P1/2': dict(l=1, a=-19.36, r=0.349, P=0.0),
    'P3/2': dict(l=1, a=-44.83, r=-0.365, P=-2.39),
}
ERE_ERR = {
    'S1/2': dict(a=0.12, r=0.082),
    'P1/2': dict(a=0.50, r=0.021),
    'P3/2': dict(a=0.51, r=0.013, P=0.15),
}

T_MIN = 1e-3        # sin(theta/2) below which the excess cross section is dropped


def wave_number(E_cm):
    return np.sqrt(2.0 * MU_MEV * np.asarray(E_cm, dtype=float)) / hbar_c_MeV_fm


def _h(eta):
    return np.real(digamma(1j * eta)) - np.log(eta)


def _c0sq(eta):
    return 2.0 * np.pi * eta / np.expm1(2.0 * np.pi * eta)


def phase_shift(E_cm, channel, ere=None):
    """Nuclear phase shift (rad) of 'S1/2', 'P1/2' or 'P3/2' at E_cm (MeV)."""
    q = (ere or ERE)[channel]
    k = wave_number(E_cm)
    eta = K_C / k
    K = -1.0 / q['a'] + 0.5 * q['r'] * k**2 - 0.25 * q['P'] * k**4
    if q['l'] == 0:
        num, den = K - 2.0 * K_C * _h(eta), _c0sq(eta) * k
    else:
        num = K - 2.0 * K_C * k**2 * (1.0 + eta**2) * _h(eta)
        den = _c0sq(eta) * (1.0 + eta**2) * k**3
    d = np.arctan2(den, num)                       # (0, pi); resonant waves pass 90 deg
    return np.where(d > 0.5 * np.pi, d - np.pi, d) if q['l'] == 0 else d


def coulomb_phase(l, eta):
    return np.imag(loggamma(l + 1.0 + 1j * eta))


def dsigma_cm(E_cm, theta, ere=None):
    """(dsigma/dOmega, Rutherford dsigma/dOmega) in fm^2/sr at c.m. angle theta."""
    k = wave_number(E_cm)
    eta = K_C / k
    s2 = np.sin(0.5 * theta)**2
    e0, e1 = np.exp(2j * coulomb_phase(0, eta)), np.exp(2j * coulomb_phase(1, eta))
    fC = -eta / (2.0 * k * s2) * np.exp(-1j * eta * np.log(s2)) * e0
    T = {c: np.exp(1j * phase_shift(E_cm, c, ere)) * np.sin(phase_shift(E_cm, c, ere)) for c in ERE}
    f = fC + (e0 * T['S1/2'] + e1 * (2.0 * T['P3/2'] + T['P1/2']) * np.cos(theta)) / k
    g = e1 * (T['P3/2'] - T['P1/2']) * np.sin(theta) / k
    return np.abs(f)**2 + np.abs(g)**2, np.abs(fC)**2


_X, _W = np.polynomial.legendre.leggauss(300)


def transport_excess(E_cm, t_max=1.0, ere=None):
    """Transport integrals of the excess cross section over sin(theta/2) < t_max:

        S1 = Int (1 - cos th) ds,  SB = Int (1 - cos th)^2 ds,  S2 = Int sin^2 th ds
        ds = (dsigma/dOmega - Rutherford) dOmega.                 Returns fm^2.
    """
    a, b = np.log(T_MIN), np.log(t_max)
    t = np.exp(0.5 * (b - a) * (_X + 1.0) + a)
    w = 0.5 * (b - a) * _W * 8.0 * np.pi * t * t                    # dOmega = 8 pi t dt
    s, r = dsigma_cm(E_cm, 2.0 * np.arcsin(t), ere)
    ds, omc = (s - r) * w, 2.0 * t * t                              # 1 - cos th = 2 t^2
    return np.array([np.sum(ds * omc), np.sum(ds * omc**2), np.sum(ds * omc * (2.0 - omc))])


def coulomb_transport(E_cm, lnL):
    """Coulomb momentum-transfer cross section 4 pi b0^2 lnL (fm^2)."""
    b0 = Z_alpha * Z_p * alpha_fs * hbar_c_MeV_fm / (2.0 * np.asarray(E_cm))
    return 4.0 * np.pi * b0**2 * lnL


def excess_table(E_grid, t_nodes, ere=None):
    """dsigma/dOmega minus Rutherford (fm^2/sr) on E_grid x t_nodes, t = sin(theta/2)."""
    th = 2.0 * np.arcsin(t_nodes)
    out = np.empty((len(E_grid), len(t_nodes)))
    for i, E in enumerate(E_grid):
        s, r = dsigma_cm(E, th, ere)
        out[i] = s - r
    return out


def resonance_pole(channel='P3/2', guess_MeV=(50.0, -9.0), ere=None):
    """S-matrix pole (E_R, Gamma/2) in MeV of a P-wave channel, from
    -1/a + r k^2/2 - P k^4/4 = 2 k_C k^2 (1+eta^2) H(eta),
    H(eta) = psi(i eta) + 1/(2 i eta) - ln(i eta)."""
    q = (ere or ERE)[channel]

    def D(k):
        eta = K_C / k
        H = digamma(1j * eta) + 1.0 / (2j * eta) - np.log(1j * eta)
        return (-1.0 / q['a'] + 0.5 * q['r'] * k**2 - 0.25 * q['P'] * k**4
                - 2.0 * K_C * k**2 * (1.0 + eta**2) * H)

    k = complex(*guess_MeV) / hbar_c_MeV_fm
    for _ in range(100):
        step = D(k) / ((D(k + 1e-7) - D(k - 1e-7)) / 2e-7)
        k -= step
        if abs(step) < 1e-14:
            break
    E = (k * hbar_c_MeV_fm)**2 / (2.0 * MU_MEV)
    return E.real, -E.imag
