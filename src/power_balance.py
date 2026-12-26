"""
power_balance.py — zero-dimensional power balance of a p-11B plasma.

A plasma is a list of ion species (density, charge number, mass in g), see
mixture(). All functions accept NumPy arrays.

  P_F   = n_p n_B <sigma v>(T_i) Q
  P_B   NRL classical bremsstrahlung times the Svensson (1982) relativistic
        factor (Putvinski et al. 2019, Eq. 7)
  P_ie  Braginskii/NRL ion-electron exchange times the relativistic factor R
        (Putvinski et al. 2019, Eq. 10)
  P_ae  = f_ae P_F, classical slowing-down partition of the alpha energy
  T_e   root of P_ie + P_ae = P_B

Units: densities in cm^-3, temperatures and energies in keV, powers in W cm^-3.
"""
import numpy as np
from scipy.optimize import brentq
from scipy.special import kve

import cross_sections as cs
from constants import (E_rest_keV, Q_pB11_keV, Z_alpha, Z_B, Z_p, amu_g, c_cm, e_esu, keV_to_erg,
                       m_alpha_g, m_alpha_u, m_B_g, m_e_g, m_p_g, sigma_T_cm2)

E_ALPHA_KEV = Q_pB11_keV / 3.0          # mean alpha birth energy, 2.894 MeV
IMPURITY_MASS_U = {6: 11.9967, 26: 55.9206}          # nuclear masses of C-12, Fe-56


# ---------------------------------------------------------------- composition
def mixture(n_p, n_B, n_alpha=0.0, n_imp=0.0, Z_imp=6):
    """Ion species of the plasma as a list of (density, Z, mass in g)."""
    s = [(n_p, Z_p, m_p_g), (n_B, Z_B, m_B_g)]
    if np.any(n_alpha):
        s.append((n_alpha, Z_alpha, m_alpha_g))
    if np.any(n_imp):
        s.append((n_imp, Z_imp, IMPURITY_MASS_U[Z_imp] * amu_g))
    return s


def electron_density(ions):
    return sum(n * Z for n, Z, _ in ions)


def Z_eff(ions):
    """Z_eff = Sum n_i Z_i^2 / n_e."""
    return sum(n * Z**2 for n, Z, _ in ions) / electron_density(ions)


# ---------------------------------------------------------------- radiation and fusion
def P_bremsstrahlung(n_e, T_e, Zeff):
    """Bremsstrahlung power:

        5.34e-31 n_e^2 Z_eff sqrt(T_e) [1 + 1.78 x^1.34
            + 2.12 x (1 + 1.1 x + x^2 - 1.25 x^2.5)/Z_eff],   x = T_e/(m_e c^2)

    (the last term is electron-electron bremsstrahlung)."""
    x = T_e / E_rest_keV
    ee = 2.12 * x * (1.0 + 1.1 * x + x**2 - 1.25 * x**2.5) / Zeff
    return 5.34e-31 * n_e**2 * Zeff * np.sqrt(T_e) * (1.0 + 1.78 * x**1.34 + ee)


def P_synchrotron(n_e, T_e, B):
    """Synchrotron power emitted by relativistic Maxwellian electrons in the field B (G), without
    reabsorption: n_e sigma_T c (B^2/8 pi) (4/3) <p^2>/(m_e c)^2, <p^2>/(m_e c)^2 = 3x K_3(1/x)/K_2(1/x)."""
    x = T_e / E_rest_keV
    return n_e * sigma_T_cm2 * c_cm * B**2 / (8.0 * np.pi) * 4.0 * x * kve(3, 1.0 / x) / kve(2, 1.0 / x) * 1e-7


_SV = {}


def reactivity(T_i, xs):
    """<sigma v> (cm^3/s) of the cross section xs ('TB', 'wang', 'NS'), cached."""
    T = np.asarray(T_i, dtype=float)
    u, inv = np.unique(T.ravel(), return_inverse=True)
    todo = [t for t in u if (xs, t) not in _SV]
    if todo:
        with cs.use_cross_section(xs):
            _SV.update({(xs, t): v for t, v in zip(todo, cs.reactivity(todo))})
    out = np.array([_SV[xs, t] for t in u])[inv].reshape(T.shape)
    return out if out.ndim else float(out)


def P_fusion(n_p, n_B, T_i, xs):
    """Maxwellian fusion power."""
    return n_p * n_B * reactivity(T_i, xs) * Q_pB11_keV * keV_to_erg * 1e-7


# ---------------------------------------------------------------- ion-electron exchange
def relativistic_R(T_e):
    """Relativistic factor of the ion-electron exchange,
    R(x) = (1 + 2x + 2x^2) sqrt(pi x/2) exp(-1/x)/K_2(1/x), x = T_e/(m_e c^2)."""
    x = np.asarray(T_e, dtype=float) / E_rest_keV
    return (1.0 + 2.0 * x + 2.0 * x**2) * np.sqrt(np.pi * x / 2.0) / kve(2, 1.0 / x)


def coulomb_log_ei(n_e, T_e):
    """NRL electron-ion Coulomb logarithm 24 - ln(n_e^(1/2)/T_e[eV])."""
    return 24.0 - np.log(np.sqrt(n_e) / (np.asarray(T_e, dtype=float) * 1000.0))


def exchange_coefficient(ions, n_e, T_e, lnL=None):
    """K (W cm^-3 keV^-1) with P_ie = K (T_i - T_e):

        P_ie = Sum_i 3 (m_e/m_i)(n_e/tau_ei)(T_i - T_e) R(x),
        1/tau_ei = 4 sqrt(2 pi) n_i Z_i^2 e^4 lnL / (3 m_e^(1/2) T_e^(3/2)).

    lnL=None uses coulomb_log_ei."""
    T_e = np.asarray(T_e, dtype=float)
    lnL = coulomb_log_ei(n_e, T_e) if lnL is None else lnL
    unit = 4.0 * np.sqrt(2.0 * np.pi) / 3.0 * e_esu**4 * lnL / (m_e_g**0.5 * (T_e * keV_to_erg)**1.5)
    s = sum(n * Z**2 * m_e_g / m for n, Z, m in ions)
    return 3.0 * n_e * unit * s * relativistic_R(T_e) * keV_to_erg * 1e-7


def electron_energy(T_e):
    """Mean kinetic energy (keV) of a relativistic Maxwellian electron,
    m_e c^2 [3x + K_1(1/x)/K_2(1/x) - 1], x = T_e/(m_e c^2); 3/2 T_e for x -> 0."""
    x = np.asarray(T_e, dtype=float) / E_rest_keV
    return E_rest_keV * (3.0 * x + kve(1, 1.0 / x) / kve(2, 1.0 / x) - 1.0)


# ---------------------------------------------------------------- alpha energy partition
def _ion_integral(x):
    """Int_0^x du/(1 + u^(3/2))."""
    s = np.sqrt(np.asarray(x, dtype=float))

    def F(s):
        return (-2.0 / 3.0 * np.log1p(s) + np.log(s * s - s + 1.0) / 3.0
                + 2.0 / np.sqrt(3.0) * np.arctan((2.0 * s - 1.0) / np.sqrt(3.0)))
    return F(s) - F(0.0)


def critical_energy(ions, n_e, T_e):
    """E_c = 14.8 A_a T_e [Sum_j n_j Z_j^2/(n_e A_j)]^(2/3) (Stix 1972)."""
    s = sum(n * Z**2 / (m / amu_g) for n, Z, m in ions) / n_e
    return 14.8 * m_alpha_u * np.asarray(T_e, dtype=float) * s**(2.0 / 3.0)


def alpha_electron_share(ions, n_e, T_e, E_0=E_ALPHA_KEV):
    """Fraction of the birth energy E_0 of an alpha given to electrons in the
    classical slowing-down partition for ions at rest (Stix 1972):
    f_ae = 1 - (E_c/E_0) Int_0^(E_0/E_c) du/(1 + u^(3/2))."""
    x = E_0 / critical_energy(ions, n_e, T_e)
    return 1.0 - _ion_integral(x) / x


# ---------------------------------------------------------------- electron balance
def thermal_balance(n_p, n_B, T_i, xs, T_e=None, lnL=None):
    """Self-consistent electron temperature and margin M = P_F/P_B of the pure
    fuel at ion temperature T_i. A given T_e is used as it is. Raises ValueError
    if the electron balance has no root below T_i."""
    ions = mixture(n_p, n_B)
    n_e, Z = electron_density(ions), Z_eff(ions)
    P_F = P_fusion(n_p, n_B, T_i, xs)

    def terms(Te):
        return (exchange_coefficient(ions, n_e, Te, lnL) * (T_i - Te),
                alpha_electron_share(ions, n_e, Te), P_bremsstrahlung(n_e, Te, Z))

    if T_e is None:
        def residual(Te):
            P_ie, f, P_B = terms(Te)
            return P_ie + f * P_F - P_B
        T_e = brentq(residual, 1.0, T_i, xtol=1e-9)
    P_ie, f, P_B = terms(T_e)
    return {'T_i': T_i, 'T_e': T_e, 'P_F': P_F, 'P_B': float(P_B), 'P_ie': float(P_ie),
            'f_ae': float(f), 'M': P_F / float(P_B)}


if __name__ == '__main__':
    n_i, f_B = 1e14, 0.15
    print(f'n_i = {n_i:.0e} cm^-3, f_B = {f_B}; self-consistent T_e')
    print(f"{'xs':>5} {'T_i':>5} {'T_e':>7} {'P_F (W/cm3)':>12} {'P_B (W/cm3)':>12} {'M':>8}")
    for xs in cs.SIGMA:
        for T in (100.0, 200.0, 300.0, 400.0, 500.0):
            b = thermal_balance((1 - f_B) * n_i, f_B * n_i, T, xs)
            print(f"{xs:>5} {T:>5.0f} {b['T_e']:>7.2f} {b['P_F']:>12.4e} {b['P_B']:>12.4e} {b['M']:>8.4f}")
