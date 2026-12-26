"""
alpha_balance.py — electron power balance with the fusion-born alphas.

power_balance.thermal_balance treats pure fuel: no alphas in n_e and Z_eff, and
the electron share of the alpha energy for ions at rest and one birth energy.
balance() replaces both by the steady alpha distribution that the fusion source
itself maintains (kinetic_model.alpha_population):

  partition  the energy each alpha gives to electrons while it slows down from
             the birth spectrum to E_cut = cut * T_i (cut = 1.5) on Maxwellian ions
             of finite temperature. The energy per reaction is Q plus the kinetic energy
             of the reacting pair;
  charge     the density n_alpha of the alphas above E_cut enters n_e and
             Z_eff. Alphas below E_cut are ash and are removed at once, so that
             n_alpha is the smallest content of a plasma whose alphas slow down
             in it;
  exhaust    a steady burn removes, per reaction, three alphas with the energy
             E_cut and six electrons with their mean thermal energy, and refuels
             with cold neutral matter. The electron part enters the electron balance.
             exhaust='alphas' leaves the electron part out (no electrons replaced: the
             fuel nuclei bring the charge that the exhausted alphas carry away).

M = P_F/P_B (P_B includes sync * P_B if a synchrotron loss is given).
M_x = P_F/(P_B + P_x), with the exhaust power P_x, must reach 1 for a steady burn
without external heating, even if heat conduction is zero. For M_x < 1 the external
power is at least (1/M_x - 1) P_F, so that the gain G = P_F/P_ext is at most
M_x/(1 - M_x). With an energy confinement time tau_E the losses W_i/tau_E and
W_e/tau_E of the thermal ions and electrons are added to P_B + P_x, and the gain is
equal to M_x/(1 - M_x). If the ash stays in the plasma for the time tau_ash, its density
is 3 (P_F/Q) tau_ash.

If T_e is prescribed below its self-consistent value, the power
X = P_ie + P_ae - P_xe - P_B has to be withdrawn from the electrons. eta_min is the
fraction of X that must be returned to the ions for a steady burn without external
heating: P_F - P_B - P_x - (1 - eta) X = 0. If a smaller fraction eta is returned, the
gain is P_F/[P_B + P_x + (1 - eta) X - P_F].
"""
import numpy as np
from scipy.optimize import brentq, minimize

import cross_sections as cs
import kinetic_model as km
import power_balance as pb
from constants import Q_pB11_keV, Z_alpha, Z_B, Z_p, e_esu, keV_to_erg, m_alpha_g, m_B_g, m_p_g

START = {'TB': (315.0, 0.126), 'wang': (315.0, 0.127), 'NS': (285.0, 0.125)}
_E_CM = {}


def reaction_energy(T_i, xs):
    """Mean center-of-mass energy (keV) of the reacting pairs."""
    key = (float(T_i), xs)
    if key not in _E_CM:
        with cs.use_cross_section(xs):
            _E_CM[key] = float(cs.mean_reaction_energy(T_i))
    return _E_CM[key]


def balance(n_p, n_B, T_i, xs, charge=True, exhaust=False, T_e=None, K=1.0, kappa=1.0, dlnL=0.0, extra=(),
            sync=0.0, tau_E=np.inf, tau_ash=0.0, cut=km.E_CUT_OVER_TI, brems=pb.P_bremsstrahlung, **alpha):
    """T_e (self-consistent unless given) and all power densities (W cm^-3).

    K      multiplies the Maxwellian fusion power
    kappa  multiplies the ion-electron exchange P_ie
    dlnL   is added to the electron-ion Coulomb logarithm (P_ie and drag of the electrons on the alphas)
    extra  further thermal ions at T_i as (n/(n_p + n_B), Z, mass in g); they enter
           n_e, Z_eff and P_ie, not the slowing down of the fast alphas
    sync   synchrotron loss in units of P_B
    tau_E  energy confinement time (s) of the thermal ions and electrons; the alphas above
           E_cut are confined
    tau_ash  confinement time (s) of the ash. Its energy and that of its electrons leave
           with it (P_x) and are not lost a second time with tau_E
    cut    lower edge of the alpha population in units of T_i
    alpha  options of kinetic_model.alpha_population"""
    fuel = pb.mixture(n_p, n_B) + [(x * (n_p + n_B), Z, m) for x, Z, m in extra]
    P_F = K * float(pb.P_fusion(n_p, n_B, T_i, xs))
    rate = P_F / (Q_pB11_keV * keV_to_erg * 1e-7)                # reactions cm^-3 s^-1
    n_ash = 3.0 * rate * tau_ash
    E_cm = reaction_energy(T_i, xs)
    E_cut = cut * T_i
    per_reaction = rate * keV_to_erg * 1e-7                      # keV per reaction -> W cm^-3
    W_i = 1.5 * T_i * sum(n for n, _, _ in fuel) * keV_to_erg * 1e-7                # J cm^-3
    if n_ash:
        fuel = fuel + [(n_ash, Z_alpha, m_alpha_g)]
    n_e0 = pb.electron_density(fuel)
    out = {}

    def residual(T_e):
        logs, R_e = km.coulomb_logs(n_p, n_B, T_i, T_e), float(pb.relativistic_R(T_e))
        logs['ae'] += dlnL
        n_a = 0.0
        for _ in range(3 if charge else 1):                      # n_alpha and n_e
            n_e = n_e0 + Z_alpha * n_a
            pop = km.alpha_population(n_p, n_B, T_i, T_e, E_cm, logs, R_e, n_e=n_e, E_cut=E_cut, **alpha)
            n_a = 3.0 * rate * pop['density'] if charge else 0.0
        ions = fuel + ([(n_a, Z_alpha, m_alpha_g)] if charge else [])
        n_e = pb.electron_density(ions)
        P_B = (1.0 + sync) * float(brems(n_e, T_e, pb.Z_eff(ions)))
        P_ie = kappa * float(pb.exchange_coefficient(fuel, n_e, T_e, pb.coulomb_log_ei(n_e, T_e) + dlnL)) * (T_i - T_e)
        f = 3.0 * pop['to_e'] / Q_pB11_keV
        P_xe = 6.0 * float(pb.electron_energy(T_e)) * per_reaction if exhaust is True else 0.0
        P_xa = 3.0 * E_cut * per_reaction if exhaust else 0.0
        W_e = (n_e - Z_alpha * n_ash) * float(pb.electron_energy(T_e)) * keV_to_erg * 1e-7
        X = P_ie + f * P_F - P_xe - P_B - W_e / tau_E
        out.update(T_i=float(T_i), T_e=T_e, f_B=n_B / (n_p + n_B), P_F=P_F, P_B=P_B, P_ie=P_ie, X=X,
                   P_ae=f * P_F, P_xe=P_xe, P_xa=P_xa, f_ae=f, M=P_F / P_B,
                   M_x=P_F / (P_B + P_xe + P_xa + (W_i + W_e) / tau_E), W=W_i + W_e,
                   n_alpha_over_ni=n_a / (n_p + n_B), n_ash_over_ni=n_ash / (n_p + n_B),
                   n_alpha_over_ne=n_a / n_e, slowing_time=pop['density'], population=pop, E_cm=E_cm)
        return X / P_B

    if T_e is None:
        T_e = brentq(residual, 0.15 * T_i, 0.98 * T_i, xtol=1e-7 * T_i)
    residual(T_e)
    if out['X'] > 1e-3 * out['P_B']:
        out['eta_min'] = 1.0 - (P_F - out['P_B'] - out['P_xe'] - out['P_xa']) / out['X']
    return out


def peak(xs, n_i=1e14, start=None, **kw):
    """Balance at the maximum of M (of M_x with exhaust) over T_i and f_B."""
    goal = 'M_x' if kw.get('exhaust') else 'M'
    best = {goal: 0.0}

    def neg(p):
        T_i, f_B = 100.0 * p[0], 0.1 * p[1]
        if not (T_i > 30.0 and 0.0 < f_B < 1.0):
            return 0.0
        b = balance((1.0 - f_B) * n_i, f_B * n_i, T_i, xs, **kw)
        if b[goal] > best[goal]:
            best.update(b)
        return -b[goal]

    T0, f0 = start or START[xs]
    x = np.array([T0 / 100.0, 10.0 * f0])
    r = minimize(neg, x, method='Nelder-Mead',
                 options={'xatol': 1e-3, 'fatol': 1e-9, 'initial_simplex': x + [[0, 0], [0.2, 0], [0, 0.1]]})
    if not r.success:
        raise RuntimeError(f'peak, {xs}: {r.message}')
    return best


def boron_temperature(b, n_i=1e14, share=None):
    """T_B - T_p (keV) from the energy balance of the boron ions in the steady burn b of
    peak(..., exhaust=True): alpha heating, exchange with protons and electrons, energy of the
    reacting nuclei (replaced by cold fuel) and the fraction share of the external power
    (default: the number fraction f_B), to first order in T_B - T_p."""
    T, T_e, f_B, pop = b['T_i'], b['T_e'], b['f_B'], b['population']
    n_p, n_B = (1.0 - f_B) * n_i, f_B * n_i
    fuel = pb.mixture(n_p, n_B)
    n_e = pb.electron_density(fuel) + Z_alpha * b['n_alpha_over_ni'] * n_i
    M = m_p_g + m_B_g
    E_B = 1.5 * T * m_B_g / M + b['E_cm'] * m_p_g / M                    # reacting boron nucleus
    lnL = km.coulomb_logs(n_p, n_B, T, T_e)['pB']
    rate = (8.0 / 3.0 * np.sqrt(2.0 * np.pi) * n_B * (Z_p * Z_B)**2 * e_esu**4 * lnL / (m_p_g * m_B_g)
            / (T * keV_to_erg * (1.0 / m_p_g + 1.0 / m_B_g))**1.5)       # 1/s, protons on boron
    C_pB = 1.5 * n_p * rate * keV_to_erg * 1e-7                          # W cm^-3 keV^-1
    C_Be = float(pb.exchange_coefficient(fuel[1:], n_e, T_e))
    P_ext = b['P_B'] + b['P_xe'] + b['P_xa'] - b['P_F']
    net = (b['P_F'] / Q_pB11_keV * (3.0 * pop['to_B'] - E_B) - C_Be * (T - T_e)
           + (f_B if share is None else share) * P_ext)
    return net / (C_pB + C_Be), C_Be


def recovery(xs, n_i=1e14, eta=None, **kw):
    """Electrons colder than their balance requires, with exhaust: smallest eta_min over
    T_i, f_B and T_e, or, if a returned fraction eta is given, the largest gain G."""
    best = {'cost': np.inf}

    def cost(p):
        T_i, f_B = 100.0 * p[0], 0.1 * p[1]
        b = balance((1.0 - f_B) * n_i, f_B * n_i, T_i, xs, T_e=0.1 * p[2] * T_i, **kw)
        if eta is None:
            c = b.get('eta_min', 10.0)
        elif b['X'] < 0.0:                                       # electrons would have to be heated
            c = 10.0
        else:
            c = (b['P_B'] + b['P_xe'] + b['P_xa'] + (1.0 - eta) * b['X']) / b['P_F'] - 1.0       # 1/G
            b['G'] = 1.0 / c
        if c < best['cost']:
            best.clear()
            best.update(b, cost=c)
        return c

    x = np.array([START[xs][0] / 100.0, 10.0 * START[xs][1], 4.0])
    r = minimize(cost, x, method='Nelder-Mead', options={
        'xatol': 1e-3, 'fatol': 1e-8, 'initial_simplex': x + [[0, 0, 0], [0.3, 0, 0], [0, 0.1, 0], [0, 0, -0.5]]})
    if not r.success:
        raise RuntimeError(f'recovery, {xs}: {r.message}')
    return best


def gain_with_ash(xs, ratio, n_i=1e14, **kw):
    """Largest gain over T_i, f_B and tau_E if the ash confinement time is ratio * tau_E."""
    best = {'M_x': 0.0}

    def neg(p):
        T_i, f_B, tau = 100.0 * p[0], 0.1 * p[1], 10.0**p[2] / n_i
        if not (0.2 < p[1] < 6.0 and 0.6 < p[0] < 9.0 and 13.0 < p[2] < 19.0):
            return 1.0
        b = balance((1.0 - f_B) * n_i, f_B * n_i, T_i, xs, exhaust=True, tau_E=tau, tau_ash=ratio * tau, **kw)
        if b['M_x'] > best['M_x']:
            best.update(b, n_tau=n_i * tau)
        return -b['M_x']

    x = np.array([2.6, 1.4, 15.7 - 0.5 * np.log10(ratio / 0.1)])
    r = minimize(neg, x, method='Nelder-Mead', options={
        'xatol': 1e-3, 'fatol': 1e-8, 'initial_simplex': x + [[0, 0, 0], [0.3, 0, 0], [0, 0.3, 0], [0, 0, 0.3]]})
    if not r.success:
        raise RuntimeError(f'gain_with_ash, {xs}: {r.message}')
    best['G'] = best['M_x'] / (1.0 - best['M_x'])
    return best
