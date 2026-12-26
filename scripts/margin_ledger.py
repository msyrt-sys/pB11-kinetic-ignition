#!/usr/bin/env python3
"""
margin_ledger.py — thermal margin of p-11B with every modeling choice as a switch.

Model: Maxwellian ions at T_i, electrons at the T_e that solves
    P_ie(T_i, T_e) + f_ae(T_e) P_F(T_i) = P_B(T_e),
margin M = P_F/P_B, maximized over T_i and the boron fraction f_B.

Switches (REFERENCE holds the reference value of each)
  xs        'TB', 'wang', 'NS'
  resonance fractional change of the 0.6 MeV resonance: cubic ramps over
            0.4-0.6-0.8 MeV (construction of Wang et al. 2027, Eq. 7); '0.7 b' brings the
            cross section at 0.6 MeV to this value
  low       fractional change of the cross section below 0.4 MeV
  E_scale   the cross section is evaluated at E_scale * E
  brems     'nrl'   NRL classical x Svensson (power_balance)
            'wang'  5.172e-31 n_e^2 sqrt(T_e) {Z_eff [1 + 0.7936x + 1.874x^2]
                    + (3/sqrt2) x}, Wang et al. (2027) Eq. (10)
            'rider' the same with Rider's prefactor 5.344e-31
            'xie'   fit of Xie (2024), brems_crosscheck.p_xie
  kappa     multiplier of the ion-electron exchange
  lnL       Coulomb logarithm: number or 'nrl'
  dlnL      constant added to the NRL Coulomb logarithm
  rel_R     relativistic factor R(T_e) of the exchange (bool)
  depletion factor exp[-(3.5 (m_e/m_p) (T_i/T_e) Sum_i n_i Z_i^2/(n_e A_i))^(2/3)]
            of Rider (1995) and Rider & Catto (1995) for slow electrons (bool)
  alpha_e   electron share of the alpha power: number or 'stix'
  Te_Ti     fixed T_e/T_i instead of the electron balance (None: balance)
  Q_keV     energy per reaction
  f_B       n_B/(n_p + n_B): number or 'opt'
  n_i       n_p + n_B (cm^-3); enters through the Coulomb logarithm only

Outputs (figures/): ledger_margins.csv, ledger_shapley.csv, ledger_scan.csv,
ledger_thresholds.csv, ledger_curves.csv.

Usage: python margin_ledger.py
"""
import argparse
import csv
import itertools
import math
import os
import sys

import numpy as np
from scipy.optimize import brentq, minimize_scalar

_THIS = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.normpath(os.path.join(_THIS, '..', 'src')), _THIS]

import brems_crosscheck as bx                                          # noqa: E402
import cross_sections as cs                                            # noqa: E402
import power_balance as pb                                             # noqa: E402
from constants import Q_pB11_keV, e_esu, hbar_erg_s, keV_to_erg, m_e_g        # noqa: E402

FIGURES = os.path.normpath(os.path.join(_THIS, '..', 'figures'))
XS = ('TB', 'wang', 'NS')
NAME = {'TB': 'Tentori-Belloni', 'wang': 'Wang et al.', 'NS': 'Nevins-Swain'}

REFERENCE = dict(xs='TB', resonance=0.0, low=0.0, E_scale=1.0, brems='nrl', kappa=1.0, lnL='nrl', dlnL=0.0,
                 rel_R=True, depletion=False, alpha_e='stix', Te_Ti=None, Q_keV=Q_pB11_keV,
                 f_B='opt', n_i=1e14)

# Brown, Preston, and Singleton, Phys. Rep. 410, 237 (2005): exchange to leading order with the
# constant under the logarithm, lnL = [ln(8 T_e^2/(hbar w_pe)^2) - gamma - 1]/2. With T_e in eV
# and n_e in cm^-3 this is the NRL form with 24.268 instead of 24.
DLNL_BPS = (0.5 * math.log(8.0) - math.log(hbar_erg_s * math.sqrt(4.0 * math.pi * e_esu**2 / m_e_g)
            / (1e-3 * keV_to_erg)) - 0.5 * (np.euler_gamma + 1.0) - 24.0)

# Wang et al., Nucl. Fusion 67, 016026 (2027), Eqs. (8)-(13): n_p/n_e = 1/2, n_B/n_e = 1/10
# (f_B = 1/6), 8.7 MeV per reaction, 5% of the fusion power to electrons, Braginskii
# exchange without relativistic factor. The article states no Coulomb logarithm or density.
WANG = dict(REFERENCE, xs='wang', brems='wang', rel_R=False, alpha_e=0.05, f_B=1.0 / 6.0,
            Q_keV=8700.0)


# ---------------------------------------------------------------- model
_SV = {}


def _ramp(E):
    """0 below 0.4 MeV, 1 at 0.6 MeV, 0 above 0.8 MeV, cubic in between."""
    t = np.clip(1.0 - np.abs(E - 600.0) / 200.0, 0.0, 1.0)
    return 3.0 * t**2 - 2.0 * t**3


def reactivity(T, c):
    if c['resonance'] == 0.0 and c['low'] == 0.0 and c['E_scale'] == 1.0:
        return pb.reactivity(T, c['xs'])
    key = (round(float(T), 6), c['xs'], c['resonance'], c['low'], c['E_scale'])
    if key not in _SV:
        base, change = cs.SIGMA[c['xs']], c['resonance']
        if isinstance(change, str):
            change = float(change.split()[0]) / np.max(base(np.arange(500.0, 700.0, 0.5))) - 1.0
        cs.SIGMA['_modified'] = lambda E: (base(c['E_scale'] * E) * (1.0 + change * _ramp(E))
                                           * np.where(np.asarray(E) < 400.0, 1.0 + c['low'], 1.0))
        with cs.use_cross_section('_modified'):
            _SV[key] = float(cs.reactivity(T)[0])
        del cs.SIGMA['_modified']
    return _SV[key]


def P_brems(c, n_p, n_B, T_e):
    if c['brems'] == 'xie':
        return bx.p_xie(n_p, n_B, T_e)
    ions = pb.mixture(n_p, n_B)
    n_e, Z = pb.electron_density(ions), pb.Z_eff(ions)
    if c['brems'] == 'nrl':
        return float(pb.P_bremsstrahlung(n_e, T_e, Z))
    return bx.p_rider(n_e, T_e, Z, {'wang': bx.C_WANG, 'rider': bx.C_RIDER}[c['brems']])


def P_exchange(c, n_p, n_B, T_i, T_e):
    ions = pb.mixture(n_p, n_B)
    n_e = pb.electron_density(ions)
    lnL = pb.coulomb_log_ei(n_e, T_e) + c['dlnL'] if c['lnL'] == 'nrl' else c['lnL']
    P = c['kappa'] * (T_i - T_e) * float(pb.exchange_coefficient(ions, n_e, T_e, lnL))
    if not c['rel_R']:
        P /= float(pb.relativistic_R(T_e))
    if c['depletion']:
        s = sum(n * Z**2 * m_e_g / m for n, Z, m in ions) / n_e
        P *= math.exp(-(3.5 * s * T_i / T_e)**(2.0 / 3.0))
    return P


def alpha_share(c, n_p, n_B, T_e):
    if c['alpha_e'] != 'stix':
        return c['alpha_e']
    ions = pb.mixture(n_p, n_B)
    return float(pb.alpha_electron_share(ions, pb.electron_density(ions), T_e, c['Q_keV'] / 3.0))


def balance(c, T_i, f_B=None):
    """Powers, T_e and M at T_i (and f_B, default c['f_B'])."""
    f_B = c['f_B'] if f_B is None else f_B
    n_p, n_B = (1.0 - f_B) * c['n_i'], f_B * c['n_i']
    P_F = n_p * n_B * reactivity(T_i, c) * c['Q_keV'] * keV_to_erg * 1e-7

    def residual(T_e):
        return (P_exchange(c, n_p, n_B, T_i, T_e) + alpha_share(c, n_p, n_B, T_e) * P_F
                - P_brems(c, n_p, n_B, T_e))
    T_e = c['Te_Ti'] * T_i if c['Te_Ti'] else brentq(residual, 1.0, 1.5 * T_i, xtol=1e-7)
    P_B = P_brems(c, n_p, n_B, T_e)
    return dict(T_i=T_i, f_B=f_B, T_e=T_e, P_F=P_F, P_B=P_B, M=P_F / P_B)


def peak(c):
    """Balance at the maximum of M over T_i in 100-700 keV (and f_B if 'opt')."""
    def best_T(f_B):
        T = np.arange(100.0, 701.0, 20.0)
        i = int(np.argmax([balance(c, t, f_B)['M'] for t in T]))
        r = minimize_scalar(lambda t: -balance(c, t, f_B)['M'], method='bounded',
                            bounds=(T[max(i - 1, 0)], T[min(i + 1, T.size - 1)]),
                            options={'xatol': 0.02})
        return balance(c, float(r.x), f_B)
    if c['f_B'] != 'opt':
        return best_T(c['f_B'])
    r = minimize_scalar(lambda f: -best_T(f)['M'], bounds=(0.05, 0.30), method='bounded',
                        options={'xatol': 1e-4})
    return best_T(float(r.x))


# ---------------------------------------------------------------- attribution
def shapley(a, b, factors):
    """Shapley values of the switches {name: (keys)} for ln M_peak(b) - ln M_peak(a)."""
    names, memo = list(factors), {}

    def v(on):
        if on not in memo:
            c = dict(a)
            for n in on:
                c.update({k: b[k] for k in factors[n]})
            memo[on] = math.log(peak(c)['M'])
        return memo[on]

    phi = dict.fromkeys(names, 0.0)
    orders = list(itertools.permutations(names))
    for order in orders:
        on = frozenset()
        for n in order:
            phi[n] += (v(on | {n}) - v(on)) / len(orders)
            on = on | {n}
    return phi, math.exp(v(frozenset())), math.exp(v(frozenset(names)))


# ---------------------------------------------------------------- tasks
ROWS = [
    ('reference', {}),
    ('lnL = 15', dict(lnL=15.0)),
    ('lnL = 17', dict(lnL=17.0)),
    ('lnL = 20', dict(lnL=20.0)),
    ('lnL of Brown, Preston, and Singleton', dict(dlnL=DLNL_BPS)),
    ('exchange x 0.8', dict(kappa=0.8)),
    ('exchange x 0.5', dict(kappa=0.5)),
    ('no R(T_e)', dict(rel_R=False)),
    ('slow-electron depletion', dict(depletion=True)),
    ('no alpha heating of electrons', dict(alpha_e=0.0)),
    ('5% of alpha power to electrons', dict(alpha_e=0.05)),
    ('Xie bremsstrahlung', dict(brems='xie')),
    ('Rider bremsstrahlung', dict(brems='rider')),
    ('0.6 MeV resonance -10%', dict(resonance=-0.10)),
    ('0.6 MeV resonance +10%', dict(resonance=0.10)),
    ('0.6 MeV resonance scaled to 0.7 b at 0.6 MeV', dict(resonance='0.7 b')),
    ('cross section below 0.4 MeV +10%', dict(low=0.10)),
    ('f_B = 1/6', dict(f_B=1.0 / 6.0)),
    ('n_i = 1e15', dict(n_i=1e15)),
    ('n_i = 1e16', dict(n_i=1e16)),
    ('n_i = 1e17', dict(n_i=1e17)),
    ('n_i = 1e18', dict(n_i=1e18)),
    ('n_i = 1e20', dict(n_i=1e20)),
    ('n_i = 1e22', dict(n_i=1e22)),
    ('n_i = 1e24', dict(n_i=1e24)),
]

def write_csv(path, header, rows):
    with open(path, 'w', newline='', encoding='utf-8') as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)
    print(f'  -> {path}')


def task_margins(out):
    print('Peak margins (reference balance, one switch changed at a time)')
    rows = []
    for name, change in ROWS:
        for xs in XS:
            p = peak(dict(REFERENCE, xs=xs, **change))
            rows.append([name, xs, f"{p['M']:.6f}", f"{p['T_i']:.1f}", f"{p['f_B']:.4f}",
                         f"{p['T_e']:.2f}", f"{p['T_e'] / p['T_i']:.4f}"])
        print(f'  {name:<38}' + '  '.join(f'{r[1]} {float(r[2]):.4f}' for r in rows[-3:]), flush=True)
    write_csv(os.path.join(out, 'ledger_margins.csv'),
              ['case', 'cross_section', 'M_peak', 'Ti_keV', 'f_B', 'Te_keV', 'Te_over_Ti'], rows)


def task_shapley(out):
    print('Wang Eqs. (8)-(13) with the NRL Coulomb logarithm -> reference balance (Wang cross section)')
    names = ('bremsstrahlung', 'relativistic factor R(T_e)', 'alpha heating of electrons',
             'fuel mix', 'energy per reaction')
    keys = (('brems',), ('rel_R',), ('alpha_e',), ('f_B',), ('Q_keV',))
    end = dict(REFERENCE, xs='wang')
    phi, start, stop = shapley(WANG, end, dict(zip(names, keys)))
    # the bremsstrahlung share, split at Rider's prefactor
    pre = math.log(peak(dict(WANG, brems='rider'))['M'] / start)
    rows = [['start', f'{start:.6f}', '', '']]
    for n, p in sorted(phi.items(), key=lambda kv: kv[1]):
        rows.append([n, '', f'{p:.6f}', f'{100 * math.expm1(p):.3f}'])
        print(f'  {n:<32} {100 * math.expm1(p):+.2f}%')
    rows.append(['of the bremsstrahlung share: prefactor alone', '', f'{pre:.6f}', f'{100 * math.expm1(pre):.3f}'])
    rows.append(['end', f'{stop:.6f}', f'{sum(phi.values()):.6f}', f'{100 * (stop / start - 1):.3f}'])
    print(f'  {start:.4f} -> {stop:.4f}; prefactor alone {100 * math.expm1(pre):+.2f}%')
    write_csv(os.path.join(out, 'ledger_shapley.csv'), ['step', 'M_peak', 'phi_lnM', 'percent'], rows)


def task_scan(out):
    print('Exchange strength and T_i scans')
    rows = [[xs, f'{k:.2f}', f"{peak(dict(REFERENCE, xs=xs, kappa=float(k)))['M']:.6f}"]
            for xs in XS for k in np.arange(0.4, 1.21, 0.1)]
    write_csv(os.path.join(out, 'ledger_scan.csv'), ['cross_section', 'kappa', 'M_peak'], rows)
    rows = []
    for xs in XS:
        c = dict(REFERENCE, xs=xs)
        f_B = peak(c)['f_B']
        for T in np.arange(100.0, 701.0, 10.0):
            b = balance(c, float(T), f_B)
            rows.append([xs, f'{f_B:.4f}', f'{T:.0f}', f"{b['T_e']:.2f}", f"{b['P_F']:.5e}",
                         f"{b['P_B']:.5e}", f"{b['M']:.6f}"])
    write_csv(os.path.join(out, 'ledger_curves.csv'),
              ['cross_section', 'f_B', 'Ti_keV', 'Te_keV', 'PF_W_cm3', 'PB_W_cm3', 'M'], rows)


def task_thresholds(out):
    print('Values at which the pure-fuel peak margin equals 1')
    rows = []
    for xs, n_hi in (('TB', 17.0), ('wang', 24.0), ('NS', 25.0)):
        for name, key, lo, hi, conv in (
                ('exchange multiplier', 'kappa', 0.3, 1.0, float),
                ('fixed Coulomb logarithm', 'lnL', 5.0, 20.0, float),
                ('ion density (cm^-3)', 'n_i', 14.0, n_hi, lambda v: 10.0**v)):
            x = brentq(lambda v: peak(dict(REFERENCE, xs=xs, **{key: conv(v)}))['M'] - 1.0, lo, hi, xtol=1e-4)
            p = peak(dict(REFERENCE, xs=xs, **{key: conv(x)}))
            lnL = float(pb.coulomb_log_ei((1 + 4 * p['f_B']) * (conv(x) if key == 'n_i' else 1e14), p['T_e']))
            rows.append([xs, name, f'{conv(x):.4g}', f'{lnL:.2f}' if key == 'n_i' else ''])
            print(f'  {xs:<5} {name:<26} {conv(x):.4g}' + (f' (lnL {lnL:.2f})' if key == 'n_i' else ''))
        # shift of the density x by the uncertainty of the logarithm and of the main resonance
        for name, change, lo, hi in (('lnL + 1', dict(dlnL=1.0), 0.0, 1.5), ('lnL - 1', dict(dlnL=-1.0), -1.5, 0.0),
                                     ('main resonance +10%', dict(resonance=0.1), -2.5, 0.0),
                                     ('main resonance -10%', dict(resonance=-0.1), 0.0, 2.1)):
            y = brentq(lambda v: peak(dict(REFERENCE, xs=xs, n_i=10.0**v, **change))['M'] - 1.0, x + lo, x + hi, xtol=1e-4)
            rows.append([xs, f'ion density (cm^-3), {name}', f'{10.0**y:.4g}', ''])
            print(f'  {xs:<5} {rows[-1][1]:<40} {10.0**y:.4g} (factor {10.0**(y - x):.3g})')
    # density and mixture of Ghorbanpour and Belloni, Front. Phys. 12, 1405435 (2024)
    T = brentq(lambda T: balance(dict(REFERENCE, n_i=1e26), T, 0.15 / 1.15)['M'] - 1.0, 100.0, 300.0)
    rows.append(['TB', 'lowest T_i (keV) at 1e26 cm^-3, n_B/n_p = 0.15', f'{T:.1f}', ''])
    print(f'  TB    {rows[-1][1]}: {T:.1f}')
    write_csv(os.path.join(out, 'ledger_thresholds.csv'),
              ['cross_section', 'parameter', 'value_at_M_1', 'lnL_there'], rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', default=FIGURES)
    a = ap.parse_args()
    for task in (task_margins, task_shapley, task_scan, task_thresholds):
        task(a.out)


if __name__ == '__main__':
    main()
