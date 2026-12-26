#!/usr/bin/env python3
"""
published_margins.py — thermal p-11B margins P_F/P_B published by other groups, computed
again from the equations and choices stated there, then with those choices replaced one
after the other by the ones of this work (power_balance.py, pure fuel).

  Putvinski et al., Nucl. Fusion 59, 076018 (2019), Fig. 4, T_i = 300 keV, f_B = 0.15: the
      kinetic multiplier read from that figure (putvinski_factor.py) times the Maxwellian
      fusion power; alphas in two groups, with the energy of the reacting nuclei.
  Ochs et al., Phys. Rev. E 106, 055215 (2022) with the erratum 109, 049901 (2024), alpha
      energy not channeled, no ash: f_B = 0.15, fusion rate times phi_k = 1.178 - 0.178
      T/(700 keV), alphas in two groups heat the electrons, reactant energy 3 T_i added to
      the alpha energy. The published excess of 2.8% belongs to 300 keV and f_B = 0.15. Alpha ash is added to the bremsstrahlung only, as stated there; the
      density at which the maximum of P_F/P_B falls to one is given. Further rows: phi_k = 1,
      and half of the ion-electron exchange.
  Liu et al., Phys. Plasmas 32, 012101 (2025): T_i = 300 keV, lnL = 15, electrons heated by
      the ions only (Rider's equations).
  Liu et al., Plasma Phys. Control. Fusion 68, 065045 (2026): the same equations at
      n_i = 1e14 cm^-3, f_B = 0.15; states n tau = 8e22 m^-3 s for ignition with a Maxwellian
      at 300 keV, which fixes the margin; lnL = 18 and 15 in its collision calculations, none for
      this condition.
  Chirkov & Kazakov, Plasma 6, 379 (2023), Figs. 4 and 6: 5% of P_F heats the electrons,
      electron heat loss 1.5 n_e T_e/tau, x_B = n_B/n_p; 'old' data = NS, 'new' data = TB here.
      The Coulomb logarithm is not stated there. Fig. 7: density of the alphas that are
      slowing down (fuel confined, thermalized alphas removed), compared with alpha_balance.py.
  Wang et al. (2027): wang_diagnostic.py.

TB stands in for the Sikora-Weller data, to which it is a fit. The curve that Fig. 2 of Putvinski et al.
labels with these data is larger below 0.43 MeV (putvinski_factor.py); the balance of that work and the
margins of this work are also evaluated with this curve.

Outputs (figures/): published_margins.csv, published_chirkov.csv, published_chirkov_alphas.csv.

Usage: python published_margins.py
"""
import argparse
import csv
import math
import os

from scipy.optimize import brentq, minimize_scalar

import margin_ledger as ml                         # also adds src/ to the module path
import alpha_balance as ab
import brems_crosscheck as bx
import power_balance as pb
from constants import E_rest_keV, Q_pB11_keV, keV_to_erg
from putvinski_factor import FIG4                  # also adds its cross section 'fig2'

REF = ml.REFERENCE

# Chirkov & Kazakov, Fig. 7 (x_B = 0.14, 'new' data): T_i (keV) and n_alpha/n_p, read from the figure.
CHIRKOV_FIG7 = ((100., .0028), (200., .0126), (300., .0200), (400., .0240), (500., .0265))


def rider_exchange(n_p, n_B, T_i, T_e, lnL):
    """Ion-electron power (W cm^-3) in Rider's form, with the slow-electron depletion factor."""
    A_B, n_e = 11.0093 / 1.00728, n_p + 5.0 * n_B
    s = n_p + 25.0 * n_B / A_B
    depletion = math.exp(-(3.5 * s / n_e / 1836.15 * T_i / T_e)**(2.0 / 3.0))
    return (7.61e-28 * n_e * s * (1.0 + 0.3 * T_e / E_rest_keV) / (1e3 * T_e)**1.5 * lnL * depletion
            * 1e3 * (T_i - T_e))


def rider_margin(T_i, f_B, lnL=None, xs='TB', n_i=1e14, alpha=False):
    """Margin and T_e from Rider's exchange and bremsstrahlung formulas; NRL lnL if None."""
    n_p, n_B = (1.0 - f_B) * n_i, f_B * n_i
    ions = pb.mixture(n_p, n_B)
    n_e, Z = pb.electron_density(ions), pb.Z_eff(ions)
    P_F = float(pb.P_fusion(n_p, n_B, T_i, xs))

    def residual(T_e):
        L = float(pb.coulomb_log_ei(n_e, T_e)) if lnL is None else lnL
        heat = float(pb.alpha_electron_share(ions, n_e, T_e)) * P_F if alpha else 0.0
        return rider_exchange(n_p, n_B, T_i, T_e, L) + heat - bx.p_rider(n_e, T_e, Z)
    T_e = brentq(residual, 5.0, 0.999 * T_i)
    return P_F / bx.p_rider(n_e, T_e, Z), T_e, P_F, n_e


def phi_k(T):
    return max(1.0, 1.178 - 0.178 * T / 700.0)


def ochs_margin(T_i, f_B=0.15, K=None, two_groups=True, reactant_energy=True, ash=0.0, exchange=1.0, xs='TB'):
    """Balance of Ochs et al. with one ion temperature; K multiplies the fusion power
    (None: phi_k), exchange the ion-electron power; ash = n_alpha/n_i enters the
    bremsstrahlung only."""
    n_p, n_B = (1.0 - f_B) * 1e14, f_B * 1e14
    ions = pb.mixture(n_p, n_B)
    n_e = pb.electron_density(ions)
    with_ash = pb.mixture(n_p, n_B, ash * 1e14)

    def P_B(T_e):
        return float(pb.P_bremsstrahlung(pb.electron_density(with_ash), T_e, pb.Z_eff(with_ash)))
    P_F = float(pb.P_fusion(n_p, n_B, T_i, xs)) * (phi_k(T_i) if K is None else K)
    groups = ((2 / 3, 4 / 9), (1 / 3, 1 / 9)) if two_groups else ((1.0, 1 / 3),)
    P_alpha = P_F * (1.0 + (3.0 * T_i / Q_pB11_keV if reactant_energy else 0.0))

    def residual(T_e):
        share = sum(3.0 * w * e * float(pb.alpha_electron_share(ions, n_e, T_e, e * Q_pB11_keV)) for w, e in groups)
        return exchange * float(pb.exchange_coefficient(ions, n_e, T_e)) * (T_i - T_e) + share * P_alpha - P_B(T_e)
    T_e = brentq(residual, 10.0, 0.999 * T_i)
    return P_F / P_B(T_e), T_e


def chirkov(T_i, x_B, np_tau, xs, lnL=None):
    """P_F/P_B, T_e and P_F/P_ext with the electron heat loss 1.5 n_e T_e/tau; np_tau in m^-3 s."""
    f_B = x_B / (1.0 + x_B)
    n_p, n_B = (1.0 - f_B) * 1e14, f_B * 1e14
    ions = pb.mixture(n_p, n_B)
    n_e, Z = pb.electron_density(ions), pb.Z_eff(ions)
    P_F = float(pb.P_fusion(n_p, n_B, T_i, xs))
    loss = 1.5 * keV_to_erg * 1e-7 / (np_tau * 1e-6 / n_p)            # W cm^-3 per (cm^-3 keV)

    def residual(T_e):
        return (float(pb.exchange_coefficient(ions, n_e, T_e, lnL)) * (T_i - T_e) + 0.05 * P_F
                - float(pb.P_bremsstrahlung(n_e, T_e, Z)) - loss * n_e * T_e)
    T_e = brentq(residual, 5.0, 0.999 * T_i)
    P_B = float(pb.P_bremsstrahlung(n_e, T_e, Z))
    P_ext = P_B + loss * (1e14 * T_i + n_e * T_e) - P_F
    return P_F / P_B, T_e, P_F / P_ext if P_ext > 0 else math.inf


def maximum(f, lo, hi):
    r = minimize_scalar(lambda T: -f(T), bounds=(lo, hi), method='bounded', options={'xatol': 0.05})
    return -r.fun, float(r.x)


def write(path, header, rows):
    with open(path, 'w', newline='', encoding='utf-8') as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)
    print(f'  -> {path}')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', default=ml.FIGURES)
    a = ap.parse_args()
    rows = []

    def row(work, step, T_i, M, T_e=None, published=''):
        rows.append([work, step, f'{T_i:.1f}', f'{M:.4f}', '' if T_e is None else f'{T_e:.1f}', published])
        print(f'  {work:<18} {step:<58} T_i {T_i:5.0f}  M {M:.4f}' + (f'  T_e {T_e:.1f}' if T_e else '')
              + (f'   published {published}' if published else ''))

    def reference(work, T_i, f_B):
        b = ml.balance(REF, T_i, f_B)
        row(work, 'all choices of this work, pure fuel', T_i, b['M'], b['T_e'])

    # ---- Putvinski et al. 2019
    w = 'Putvinski 2019'
    P_F, P_B = next(q[1:] for q in FIG4 if q[0] == 300.0)
    K = P_F / float(pb.P_fusion(0.85e14, 0.15e14, 300.0, 'TB'))
    row(w, f'fusion power times {K:.3f}', 300.0, *ochs_margin(300.0, K=K), f'{P_F / P_B:.3f} (read from Fig. 4)')
    row(w, 'without this factor', 300.0, *ochs_margin(300.0, K=1.0))
    row(w, 'without this factor, cross section of its Fig. 2', 300.0, *ochs_margin(300.0, K=1.0, xs='fig2'))
    reference(w, 300.0, 0.15)

    # ---- Ochs et al. 2022
    w = 'Ochs 2022'
    M, T0 = maximum(lambda T: ochs_margin(T)[0], 200.0, 450.0)
    row(w, 'as stated, maximum', T0, M, ochs_margin(T0)[1])
    row(w, 'as stated', 300.0, *ochs_margin(300.0), '1.028 near 300 keV')
    for name, o in (('as stated', {}), ('half of the exchange', dict(exchange=0.5))):
        if o:
            M, T0 = maximum(lambda T: ochs_margin(T, **o)[0], 200.0, 450.0)
            row(w, name, T0, M, ochs_margin(T0, **o)[1])
        y = brentq(lambda q: maximum(lambda T: ochs_margin(T, ash=q, **o)[0], 200.0, 450.0)[0] - 1.0, 0.0, 0.3, xtol=1e-6)
        M, T0 = maximum(lambda T: ochs_margin(T, ash=y, **o)[0], 200.0, 450.0)
        row(w, f'{name}, ash {100 * y:.3f}% of n_i', T0, M, ochs_margin(T0, ash=y, **o)[1], '' if o else '2% of n_i')
    M, T0 = maximum(lambda T: ochs_margin(T, K=1.0)[0], 200.0, 450.0)
    row(w, 'without phi_k, maximum', T0, M, ochs_margin(T0, K=1.0)[1])
    row(w, 'without phi_k', 300.0, *ochs_margin(300.0, K=1.0))
    row(w, '  and one alpha energy, no reactant energy', 300.0,
        *ochs_margin(300.0, K=1.0, two_groups=False, reactant_energy=False))
    reference(w, 300.0, 0.15)

    # ---- Liu et al. 2025
    w = 'Liu 2025'
    for name, f_B in (('n_p = 5 n_B', 1 / 6), ('85:15', 0.15)):
        row(w, f'as stated, {name}', 300.0, *rider_margin(300.0, f_B, 15.0)[:2],
            f'{1 / (1 - 0.0831):.3f}, T_e 136.1 keV')
    row(w, 'NRL Coulomb logarithm', 300.0, *rider_margin(300.0, 1 / 6)[:2])
    row(w, '  and alpha heating of electrons', 300.0, *rider_margin(300.0, 1 / 6, alpha=True)[:2])
    reference(w, 300.0, 1 / 6)

    # ---- Liu et al. 2026: margin implied by n tau = U/(P_F - P_B)
    w = 'Liu 2026'
    M, T_e, P_F, n_e = rider_margin(300.0, 0.15, 18.0)
    U = 1.5 * keV_to_erg * 1e-7 * (1e14 * 300.0 + n_e * T_e)                 # J cm^-3
    row(w, 'as stated, lnL = 18', 300.0, M, T_e, f'{1 / (1 - U / (8e22 / 1e20) / P_F):.3f} (from n tau = 8e22 m^-3 s)')
    row(w, 'the same with lnL = 15', 300.0, *rider_margin(300.0, 0.15, 15.0)[:2])
    row(w, 'NRL Coulomb logarithm', 300.0, *rider_margin(300.0, 0.15)[:2])
    row(w, '  and alpha heating of electrons', 300.0, *rider_margin(300.0, 0.15, alpha=True)[:2])
    reference(w, 300.0, 0.15)

    # ---- maxima of this work with the cross section of Fig. 2 of Putvinski et al.
    w = 'This work, Fig. 2'
    ab.START['fig2'] = ab.START['TB']
    b = ml.peak(dict(REF, xs='fig2'))
    row(w, 'pure fuel', b['T_i'], b['M'], b['T_e'])
    for step, exhaust in (('with alphas', False), ('steady burn, M_x', True), ('steady burn, no electrons replaced, M_x', 'alphas')):
        b = ab.peak('fig2', exhaust=exhaust)
        row(w, step, b['T_i'], b['M_x' if exhaust else 'M'], b['T_e'])
    write(os.path.join(a.out, 'published_margins.csv'),
          ['work', 'choices', 'Ti_keV', 'M', 'Te_keV', 'published'], rows)

    # ---- Chirkov & Kazakov 2023, maxima in Fig. 4 and value at 375 keV in Fig. 6(b)
    rows = []
    for case, x_B, np_tau, xs, T, published in (('1', .19, 1.7e21, 'NS', None, '0.85'), ('2', .19, 5.0e21, 'NS', None, '0.81'),
                                                ('3', .19, 1e30, 'NS', None, '0.79'), ('4', .14, 16.2e21, 'TB', None, '1.02'),
                                                ('4, no electron heat loss', .14, 1e30, 'TB', None, ''),
                                                ('5, no electron heat loss', .14, 1e30, 'TB', 375.0, '1.01')):
        for lnL in (None, 18.0):
            M, T0 = maximum(lambda T: chirkov(T, x_B, np_tau, xs, lnL)[0], 150.0, 600.0) if T is None else (0.0, T)
            M, T_e, gain = chirkov(T0, x_B, np_tau, xs, lnL)
            rows.append([case, x_B, f'{np_tau:.3g}', xs, 'NRL' if lnL is None else f'{lnL:.0f}', f'{M:.4f}',
                         f'{T0:.0f}', f'{T_e:.1f}', f'{gain:.2f}', published])
            print(f'  Chirkov 2023 case {case:<26} lnL {rows[-1][4]:<4} M {M:.4f} at {T0:.0f} keV, T_e {T_e:.0f}, '
                  f'P_F/P_ext {gain:.2f}   published {published}')
    write(os.path.join(a.out, 'published_chirkov.csv'),
          ['case', 'nB_over_np', 'np_tau_m3_s', 'cross_section', 'lnL', 'M_peak', 'Ti_keV', 'Te_keV',
           'PF_over_Pext', 'read_from_figure'], rows)
    rows = []
    for T, published in CHIRKOV_FIG7:
        b = ab.balance(1e14 / 1.14, 0.14e14 / 1.14, T, 'TB')
        rows.append([f'{T:.0f}', f"{1.14 * b['n_alpha_over_ni']:.4f}", f"{b['T_e']:.1f}", published])
        print(f"  Chirkov 2023 Fig. 7: T_i {T:.0f} keV  n_alpha/n_p {rows[-1][1]}  published {published}")
    write(os.path.join(a.out, 'published_chirkov_alphas.csv'),
          ['Ti_keV', 'n_alpha_over_np', 'Te_keV', 'read_from_figure'], rows)


if __name__ == '__main__':
    main()
