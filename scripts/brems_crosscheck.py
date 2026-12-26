#!/usr/bin/env python3
"""
brems_crosscheck.py — bremsstrahlung of a p-11B plasma from three formulas: the NRL
classical form with the Svensson factor (power_balance.P_bremsstrahlung), Rider's
relativistic form, and the fit of H. Xie, Plasma Phys. Control. Fusion 66, 125005 (2024)
("fit #1", Eqs. 61-68).

Rider (Ph.D. thesis, MIT, 1995; Phys. Plasmas 4, 1039 (1997)), x = T_e/m_e c^2:
    C n_e^2 sqrt(T_e) {Z_eff [1 + 0.7936 x + 1.874 x^2] + (3/sqrt2) x},
with C = 1.69e-32 W cm^3 eV^-1/2 = 5.344e-31 W cm^3 keV^-1/2. Eq. (10) of Wang et al.,
Nucl. Fusion 67, 016026 (2027), has the same form with C = 5.172e-31 W cm^3 keV^-1/2.

Xie, Eq. (61), Maxwellian quasi-neutral plasma, SI units, t = k T_e/m_e c^2:
    P = 32 pi e^6 / [3 (4 pi eps0)^3 h m_e c^3] * (2 pi k T_e / 3 m_e)^(1/2)
        * n_e^2 [Z g_ei(t, Z) + g_ee(t)],
generalized to a mixture as n_e^2 Z g_ei -> n_e sum_j n_j Z_j^2 g_ei(t, Z_j).
Coefficients as printed below Eq. (65) of the article; stated range t <= 10.

Writes figures/brems_crosscheck.csv: ratios to the NRL x Svensson form for
T_e = 50-600 keV at f_B = 0.13 and 1/6.

Usage: python brems_crosscheck.py
"""
import argparse
import csv
import math
import os
import sys

import numpy as np

_THIS = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.normpath(os.path.join(_THIS, '..', 'src')))
import power_balance as pb                       # noqa: E402
from constants import E_rest_keV                 # noqa: E402

C_RIDER = 1.69e-32 * math.sqrt(1000.0)           # W cm^3 keV^-1/2
C_WANG = 5.172e-31

# CODATA 2018, SI
E_SI, EPS0, H_SI = 1.602176634e-19, 8.8541878128e-12, 6.62607015e-34
ME_SI, C_SI = 9.1093837015e-31, 2.99792458e8

C0 = 2.0 * math.sqrt(3.0) / math.pi
C_NR = [0.4302, 24.2255e-5, 0.7546e-5, 0.5282, 0.3301, 0.0911]
C_R = [0.55467, 2.6346, -2.277595, 1.1480, -0.36465, 0.07451, -0.00975, 0.0007885,
       -3.5841e-5, 6.99834e-7]
C_Z = [5.760e4, 3.440, 16.80, 0.1333]


def p_rider(n_e, T_e, Z_eff, C=C_RIDER):
    x = T_e / E_rest_keV
    return C * n_e**2 * math.sqrt(T_e) * (Z_eff * (1.0 + 0.7936 * x + 1.874 * x * x)
                                          + 3.0 / math.sqrt(2.0) * x)


def g_ei(t, Z):
    """Thermally averaged electron-ion Gaunt factor, Eqs. (62)-(65)."""
    f_nr = (C_NR[0] * (1.0 - math.exp(-(C_NR[1] * Z * Z / t)**C_NR[3]))
            - (C_NR[0] + C_NR[5]) * math.exp(-(t / (C_NR[2] * Z * Z))**C_NR[4]))
    f_r = C0 * sum(c * t**(j + 1) for j, c in enumerate(C_R))
    y = 100.0 * t * math.sqrt(10.0 / Z)
    f_z = (Z / 10.0) * C_Z[0] * y**C_Z[1] / math.expm1(C_Z[2] * y**C_Z[3])
    return C0 * (1.0 + f_nr - f_z) + f_r


def g_ee(t):
    """Thermally averaged electron-electron Gaunt factor, Eqs. (66)-(68)."""
    F_ee = 0.5 * (math.tanh(0.602 * (math.log10(t) + 5.06)) + 1.0)
    F_nr = t * 3.0 * math.sqrt(3.0) / (math.sqrt(2.0) * math.pi) * (
        math.tanh(-2.153 * math.log10(t / 0.43)) + 1.0)
    return F_ee * F_nr * (1.0 + 0.53 * t + 9.48 * t**2 - 0.67 * t**3 + 0.027 * t**4)


def p_xie(n_p, n_B, T_e):
    """Bremsstrahlung power density (W/cm^3), Xie Eq. (61)."""
    t = T_e / E_rest_keV
    n_e = n_p + 5.0 * n_B
    pref = 1e6 * (32.0 * math.pi * E_SI**6 / (3.0 * (4.0 * math.pi * EPS0)**3 * H_SI * ME_SI * C_SI**3)
                  * math.sqrt(2.0 * math.pi * T_e * 1e3 * E_SI / (3.0 * ME_SI)))
    return pref * (n_e * (n_p * g_ei(t, 1) + 25.0 * n_B * g_ei(t, 5)) + n_e**2 * g_ee(t))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=os.path.normpath(os.path.join(_THIS, '..', 'figures')))
    a = ap.parse_args()
    rows = []
    for f_B in (0.13, 1.0 / 6.0):
        n_p, n_B = (1.0 - f_B) * 1e14, f_B * 1e14
        ions = pb.mixture(n_p, n_B)
        n_e, Z = pb.electron_density(ions), pb.Z_eff(ions)
        r = []
        for T_e in np.arange(50.0, 601.0, 10.0):
            ref = float(pb.P_bremsstrahlung(n_e, T_e, Z))
            r.append((T_e, p_xie(n_p, n_B, T_e) / ref, p_rider(n_e, T_e, Z) / ref,
                      p_rider(n_e, T_e, Z, C_WANG) / ref))
            rows.append([f'{f_B:.4f}', f'{T_e:.0f}'] + [f'{x:.5f}' for x in r[-1][1:]])
        print(f'f_B = {f_B:.3f}, ratio to NRL x Svensson')
        for name, k in (('Xie', 1), ('Rider', 2), ('Wang Eq. (10)', 3)):
            v = {q[0]: q[k] for q in r}
            lo, hi = (f(((x, T) for T, x in v.items() if T >= 100.0)) for f in (min, max))
            print(f'  {name:<14} 100 keV {v[100.0]:.4f}, 160 keV {v[160.0]:.4f}, 300 keV {v[300.0]:.4f}; '
                  f'100-600 keV: {lo[0]:.4f} ({lo[1]:.0f} keV) to {hi[0]:.4f} ({hi[1]:.0f} keV)')
    with open(os.path.join(a.out, 'brems_crosscheck.csv'), 'w', newline='', encoding='utf-8') as fh:
        w = csv.writer(fh)
        w.writerow(['f_B', 'Te_keV', 'xie_over_ref', 'rider_over_ref', 'wang_eq10_over_ref'])
        w.writerows(rows)


if __name__ == '__main__':
    main()
