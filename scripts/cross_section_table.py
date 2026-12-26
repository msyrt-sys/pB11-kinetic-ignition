#!/usr/bin/env python3
"""
cross_section_table.py — cross sections and Maxwellian reactivities of the three
parameterizations in src/cross_sections.py.

Outputs (figures/)
  xsec_sigma.csv        sigma(E) and S(E), E = 50-5000 keV (centre of mass)
  xsec_reactivity.csv   <sigma v>(T) and ratios, T = 50-1800 keV
  xsec_summary.csv      scalars: constants, maxima, energy range of the reactivity
                        integrand, comparison with the published reactivity fits,
                        quadrature check, S-factor continued above its range, lowest
                        T_i of the tangent criterion below

Usage: python cross_section_table.py
"""
import argparse
import csv
import os
import sys

import numpy as np
from scipy.integrate import quad

_THIS = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.normpath(os.path.join(_THIS, '..', 'src')))
import cross_sections as cs                      # noqa: E402
from constants import m_B11_nuc_u, m_p_u         # noqa: E402

NAMES = ('TB', 'wang', 'NS')
S_FACTOR = {'TB': cs.S_TB, 'wang': cs.S_wang, 'NS': cs.S_NS}
E_TOP = {'TB': cs.TB_E3, 'wang': cs.W_E3, 'NS': cs.NS_E3}
BREAKS = {'TB': [cs.TB_E1, cs.TB_E2, *cs.TB_E], 'wang': [cs.W_E1, cs.W_E2, *cs.W_E],
          'NS': [cs.NS_E1, cs.NS_E2, *cs.NS_E]}


def reactivity(xs, T, **kw):
    with cs.use_cross_section(xs):
        return cs.reactivity(T, **kw)


def adaptive(xs, T, constant_S_above=False):
    """<sigma v> with scipy.integrate.quad; optionally S(E) = S(E_top) up to 20 MeV."""
    def f(E):
        if E <= E_TOP[xs]:
            sig = cs.SIGMA[xs](E)[0]
        else:
            sig = S_FACTOR[xs](E_TOP[xs])[0] / (E / 1e3) * np.exp(-np.sqrt(cs.E_G_keV / E))
        return sig * E * np.exp(-E / T)
    total = quad(f, 0.5, E_TOP[xs], points=sorted([140.0, 148.0, 156.0, *BREAKS[xs]]), limit=2000,
                 epsabs=0.0, epsrel=1e-10)[0]
    if constant_S_above:
        total += quad(f, E_TOP[xs] * (1 + 1e-12), 20000.0, epsabs=0.0, epsrel=1e-9)[0]
    return (np.sqrt(8.0 / (np.pi * cs.mu_pB11_g)) / (T * cs.keV_to_erg)**1.5
            * total * cs.barn_cm2 * cs.keV_to_erg**2)


def tangent_temperature(xs):
    """Lowest T_i (keV) from which on, up to 800 keV, <sigma v> as a function of the proton
    temperature T_p at fixed boron temperature T_i stays below its tangent at T_p = T_i for
    all T_p < 1500 keV. Every superposition of Maxwellian proton distributions with the mean
    energy (3/2) T_i then has a lower reactivity than the Maxwellian at T_i."""
    T = np.arange(5.0, 1801.0, 1.0)
    sv = reactivity(xs, T)
    a = m_B11_nuc_u / (m_p_u + m_B11_nuc_u)      # weight of T_p in the relative motion
    T_p = np.arange(0.0, 1500.0, 2.0)

    def below(T_i):
        f = np.interp(a * T_p + (1.0 - a) * T_i, T, sv)
        slope = a * np.interp(T_i, T, np.gradient(sv, T))
        return np.all(f <= np.interp(T_i, T, sv) + slope * (T_p - T_i) + 1e-6 * sv.max())
    grid = np.arange(150.0, 801.0, 1.0)
    return grid[np.nonzero([not below(t) for t in grid])[0][-1] + 1]


def write(path, header, rows):
    with open(path, 'w', newline='', encoding='utf-8') as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)
    print(f'  -> {path}')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', default=os.path.normpath(os.path.join(_THIS, '..', 'figures')))
    a = ap.parse_args()

    E = np.unique(np.concatenate([np.geomspace(50.0, 5000.0, 400), np.arange(300.0, 801.0, 5.0),
                                  np.linspace(140.0, 156.0, 33)]))
    write(os.path.join(a.out, 'xsec_sigma.csv'),
          ['E_cm_keV'] + [f'sigma_{x}_b' for x in NAMES] + [f'S_{x}_MeV_b' for x in NAMES],
          [[f'{e:.2f}'] + [f'{cs.SIGMA[x](e)[0]:.6g}' for x in NAMES]
           + [f'{S_FACTOR[x](e)[0]:.6g}' for x in NAMES] for e in E])

    T = np.arange(50.0, 1801.0, 10.0)
    sv = {x: reactivity(x, T) for x in NAMES}
    write(os.path.join(a.out, 'xsec_reactivity.csv'),
          ['T_keV'] + [f'sv_{x}_cm3_s' for x in NAMES] + ['TB_over_wang', 'TB_over_NS'],
          [[f'{t:.0f}'] + [f'{sv[x][i]:.6e}' for x in NAMES]
           + [f"{sv['TB'][i] / sv[x][i]:.5f}" for x in ('wang', 'NS')] for i, t in enumerate(T)])
    print('  T (keV)   <sigma v> (1e-16 cm^3/s) TB, Wang, NS')
    for t in range(100, 601, 100):
        print(f'  {t:>6}   ' + '  '.join(f'{1e16 * sv[x][T == t][0]:.3f}' for x in NAMES))

    rows = [['mu_c2_MeV', '', f'{cs.mu_pB11_keV / 1e3:.4f}'], ['E_G_keV', '', f'{cs.E_G_keV:.1f}'],
            ['Q_keV', '', f'{cs.Q_pB11_keV:.2f}']]
    fine = np.arange(300.0, 1000.0, 0.1)
    for x in NAMES:
        s = cs.SIGMA[x](fine)
        rows += [['E_of_sigma_max_keV', x, f'{fine[np.argmax(s)]:.1f}'],
                 ['sigma_max_b', x, f'{s.max():.4f}'],
                 ['T_of_sv_max_keV', x, f'{T[np.argmax(sv[x])]:.0f}']]
        with cs.use_cross_section(x):
            lo, hi = cs.reactivity_integrand_band(300.0)
        rows += [['integrand_10pct_300keV_keV', x, f'{lo:.0f}'], ['integrand_90pct_300keV_keV', x, f'{hi:.0f}']]
        rows.append(['lowest_Ti_tangent_criterion_keV', x, f'{tangent_temperature(x):.0f}'])
        for t in (300.0, 600.0):
            q = adaptive(x, t)
            rows += [[f'grid_minus_adaptive_pct_{t:.0f}keV', x, f'{100 * (reactivity(x, t)[0] / q - 1):.5f}'],
                     [f'S_continued_to_20MeV_pct_{t:.0f}keV', x,
                      f'{100 * (adaptive(x, t, True) / q - 1):.4f}']]
    for t in (100.0, 200.0, 300.0, 400.0, 500.0):
        rows.append([f'integral_minus_published_fit_pct_{t:.0f}keV', 'TB',
                     f"{100 * (reactivity('TB', t)[0] / cs.sigma_v_TB_analytic(t)[0] - 1):.3f}"])
    for t in (300.0, 400.0, 500.0, 600.0):
        rows.append([f'integral_minus_published_fit_pct_{t:.0f}keV', 'NS',
                     f"{100 * (reactivity('NS', t)[0] / cs.sigma_v_NS_analytic(t)[0] - 1):.3f}"])
    for r in rows:
        print('  ' + ' '.join(r))
    write(os.path.join(a.out, 'xsec_summary.csv'), ['quantity', 'cross_section', 'value'], rows)


if __name__ == '__main__':
    main()
