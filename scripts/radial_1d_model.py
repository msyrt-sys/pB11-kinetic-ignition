#!/usr/bin/env python3
"""
radial_1d_model.py — power balance of a cylindrical p-11B plasma with a prescribed
hot core and cooler edge.

Cylinder of radius a = 100 cm (variable in evaluate), quantities per unit length, x = r/a.
Prescribed profiles (not a transport solution):
  T(x) = T_edge + (T_core - T_edge) (1 - x^2)^nu,  nu = 1.5 (variant: 1)
  T_i,edge = 0.3 T_i,core, T_e,core = 0.4 T_i,core, T_e,edge = 0.9 T_i,edge
  n_p = 0.85e14, n_B = 0.15e14, n_alpha = 1.5e12 cm^-3, uniform
Local powers from src/power_balance.py at the prescribed T_e.

Heat diffusivity, the same for ions and electrons, T = (T_i + T_e)/2:
  Bohm       chi_B = 6.25e5 T[keV]/B[T] cm^2/s  (c T/16 e B)
  gyro-Bohm  chi_B rho_p/a, rho_p = thermal proton gyroradius (2T/m_p)^(1/2)/omega_cp

  P_cross(r) = -2 pi r chi [(n_p + n_B + n_alpha) dT_i/dr + n_e dT_e/dr]
  P_cond     = max_r P_cross(r), at r = r_m
  P_LB       = P_cond - Int_(r_m)^a (P_B - P_F) dA : least power that must leave through
               the surface in steady state. Heating between r_m and a adds to it; if P_LB < 0,
               at least -P_LB must be supplied there. The prescribed profile conducts less than
               P_LB to the surface: it is not a steady solution outside r_m

Outputs (figures/): radial_grid.csv, radial_summary.csv (with the radius at which the smallest
P_LB/P_F falls to 1).
Checks: uniform profile = 0-D power balance; radial resolution x 4.

Usage: python radial_1d_model.py
"""
import argparse
import csv
import os
import sys

import numpy as np
from scipy.optimize import brentq

_THIS = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.normpath(os.path.join(_THIS, '..', 'src')))
import power_balance as pb                                  # noqa: E402
from constants import Q_pB11_keV, c_cm, e_esu, keV_to_erg, m_p_g    # noqa: E402

A = 100.0                                                   # cm
T_TAB = np.linspace(50.0, 650.0, 1201)
TI = np.linspace(200.0, 600.0, 13)
B = np.linspace(5.0, 20.0, 12)
W = 1e7


def evaluate(xs, T_core, B_T, model, nu=1.5, kappa=0.3, te_core=0.4, te_edge=0.9, n_alpha=1.5e12, N=1201, a=A):
    r = np.linspace(0.0, a, N)
    x = r / a
    shape, slope = (1.0 - x**2)**nu, -2.0 * nu * x / a * (1.0 - x**2)**(nu - 1.0)
    Ti_e, Te_c, Te_e = kappa * T_core, te_core * T_core, te_edge * kappa * T_core
    T_i, dT_i = Ti_e + (T_core - Ti_e) * shape, (T_core - Ti_e) * slope
    T_e, dT_e = Te_e + (Te_c - Te_e) * shape, (Te_c - Te_e) * slope
    one = np.ones_like(r)
    n_a = n_alpha * one
    ions = pb.mixture(0.85e14 * one, 0.15e14 * one, n_a)
    n_e, n_i = pb.electron_density(ions), 1e14 + n_a
    P_F = 0.85e14 * 0.15e14 * np.interp(T_i, T_TAB, pb.reactivity(T_TAB, xs)) * Q_pB11_keV * keV_to_erg
    P_B = W * pb.P_bremsstrahlung(n_e, T_e, pb.Z_eff(ions))
    T = 0.5 * (T_i + T_e)
    chi = 6.25e5 * T / B_T
    if model == 'gyro-Bohm':
        chi = chi * np.sqrt(2.0 * T * keV_to_erg / m_p_g) / (e_esu * B_T * 1e4 / (m_p_g * c_cm)) / a
    area = 2.0 * np.pi * r
    cross = -area * chi * (n_i * dT_i + n_e * dT_e) * keV_to_erg
    m = int(np.argmax(cross))
    I_F, I_B = np.trapezoid(P_F * area, r), np.trapezoid(P_B * area, r)
    shell = np.trapezoid(((P_B - P_F) * area)[m:], r[m:])
    heat = np.trapezoid((1.5 * n_i * T_i + n_e * pb.electron_energy(T_e)) * keV_to_erg * area, r)
    return dict(xs=xs, chi=model, nu=nu, T_core=T_core, B=B_T, I_F=I_F, I_B=I_B, cond=cross[m] / I_F,
                bound=(cross[m] - shell) / I_F, surface=cross[-1] / I_F, r_m=x[m], tau=heat / cross[m] if m else np.inf,
                zero_flux=I_F / I_B - 1.0, profile=(x, T_i, T_e, P_F / W, P_B / W, cross / W))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', default=os.path.normpath(os.path.join(_THIS, '..', 'figures')))
    a = ap.parse_args()

    u = evaluate('wang', 300.0, 10.0, 'Bohm', nu=1.0, kappa=1.0, te_core=0.5, te_edge=0.5, n_alpha=0.0)
    ref = pb.thermal_balance(0.85e14, 0.15e14, 300.0, 'wang', T_e=150.0)
    d = max(abs(u['I_F'] / (np.pi * A**2 * W) / ref['P_F'] - 1), abs(u['I_B'] / (np.pi * A**2 * W) / ref['P_B'] - 1))
    fine = evaluate('wang', 400.0, 10.0, 'Bohm', N=4801)['cond'] / evaluate('wang', 400.0, 10.0, 'Bohm')['cond'] - 1
    print(f'  uniform profile against 0-D: {d:.1e}; four times the radial nodes: {fine:.1e}')
    assert d < 1e-3 and abs(fine) < 1e-4

    res = [evaluate(xs, float(T), float(b), model, nu) for xs in ('TB', 'wang') for model in ('Bohm', 'gyro-Bohm')
           for nu in (1.5, 1.0) for b in B for T in TI]
    cols = ('xs', 'chi', 'nu', 'T_core', 'B', 'cond', 'bound', 'surface', 'r_m', 'tau', 'zero_flux')
    with open(os.path.join(a.out, 'radial_grid.csv'), 'w', newline='', encoding='utf-8') as fh:
        w = csv.writer(fh)
        w.writerow(['cross_section', 'diffusivity', 'nu', 'Ti_core_keV', 'B_T', 'Pcond_over_PF', 'PLB_over_PF',
                    'Psurface_over_PF', 'r_m_over_a', 'tau_conduction_s', 'PF_over_PB_minus_1'])
        w.writerows([[f'{r[k]:.6g}' if isinstance(r[k], (float, np.floating)) else r[k] for k in cols] for r in res])
    rows = []
    for xs in ('TB', 'wang'):
        for model in ('Bohm', 'gyro-Bohm'):
            for nu in (1.5, 1.0):
                s = [r for r in res if (r['xs'], r['chi'], r['nu']) == (xs, model, nu)]
                for key in ('cond', 'bound', 'surface', 'r_m', 'tau', 'zero_flux'):
                    lo, hi = min(s, key=lambda r: r[key]), max(s, key=lambda r: r[key])
                    rows.append([xs, model, f'{nu:g}', key, f'{lo[key]:.6g}', f"{lo['T_core']:.0f}", f"{lo['B']:.2f}",
                                 f'{hi[key]:.6g}', f"{hi['T_core']:.0f}", f"{hi['B']:.2f}"])
                print(f"  {xs:<5} {model:<10} nu {nu}: conduction/fusion >= {min(r['cond'] for r in s):.4g}, "
                      f"lower bound >= {min(r['bound'] for r in s):.4g}, r_m/a {min(r['r_m'] for r in s):.2f}-"
                      f"{max(r['r_m'] for r in s):.2f}, P_F/P_B - 1 <= {max(r['zero_flux'] for r in s):.4f}")
            radius = brentq(lambda R: min(evaluate(xs, float(T), float(b), model, nu, a=R)['bound'] for nu in (1.5, 1.0)
                                          for b in B for T in TI) - 1.0, A, 200.0 * A, xtol=0.1)
            rows.append([xs, model, 'any', 'radius (cm) for bound = 1', f'{radius:.4g}'] + [''] * 5)
            print(f'  {xs:<5} {model:<10} lower bound = 1 at a = {radius:.4g} cm')
    with open(os.path.join(a.out, 'radial_summary.csv'), 'w', newline='', encoding='utf-8') as fh:
        w = csv.writer(fh)
        w.writerow(['cross_section', 'diffusivity', 'nu', 'quantity', 'min', 'Ti_core_keV_at_min', 'B_T_at_min',
                    'max', 'Ti_core_keV_at_max', 'B_T_at_max'])
        w.writerows(rows)


if __name__ == '__main__':
    main()
