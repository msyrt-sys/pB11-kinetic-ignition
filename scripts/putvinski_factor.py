#!/usr/bin/env python3
"""
putvinski_factor.py — fusion power with nonthermal protons in S. V. Putvinski, D. D. Ryutov
and P. N. Yushmanov, Nucl. Fusion 59, 076018 (2019): the values plotted in its Fig. 4 and
the values that follow from its printed equations.

FIG4 holds values read from Fig. 4 (axes calibrated on the grid lines); the dashed curve of
that figure, the older cross section with Maxwellian protons, comes out within 1% of the NS
Maxwellian at 250, 320, 500 and 550 keV. FIG2 holds the curve labeled 'Sikora & Weller 2016'
in its Fig. 2, the cross section which that work states to use (mean of two readings; the NS
curve of the same figure comes out within 5 keV). TB is a fit to the data of Sikora and
Weller, but this curve lies above TB between 0.2 and 0.43 MeV.

Multiplier: P_F with the calculated proton distribution over P_F with a Maxwellian at the ion
temperature T and the TB cross section, at equal densities.

Printed equations: proton equation (3)-(5) with field particles Maxwellian at T (protons,
boron) and T_e (electrons), diffusion (A.22)-(A.24), relativistic factor on all electron
terms, alpha terms (A.12) and (A.14), alpha distribution (B.10) with (B.2), (B.3), folded with
a two-group source broadened by the thermal motion of the reacting pair. The thermal
correction (B.11) is applied to the protons only, as in Fig. B1 of that work, whose value at
v = 0 is 0.28; with the correction for boron as well, f_alpha would vary as v^-3 at low speed.
The alpha source follows from the fusion power with the calculated distribution. The burnup
term, stated there to be below 1% (and negative), is left out, so that
f = exp[-Int F/(m_p D) dv]. n_i = 1e14 cm^-3, f_B = 0.15, T_e from power_balance.py.

Outputs (figures/): putvinski_factor.csv (at the temperatures of FIG4), putvinski_curve.csv
(printed equations every 20 keV) and putvinski_variants.csv (deviation of several variants of
the equations from FIG4).

Usage: python putvinski_factor.py
"""
import argparse
import csv
import os
import sys

import numpy as np
from scipy.optimize import brentq

_THIS = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.normpath(os.path.join(_THIS, '..', 'src')))

import cross_sections as cs                      # noqa: E402
import kinetic_model as km                       # noqa: E402
import power_balance as pb                       # noqa: E402
from constants import (Q_pB11_keV, e_esu, keV_to_erg, m_alpha_g, m_B_g, m_e_g, m_p_g)   # noqa: E402

# T (keV), fusion power (new cross section, kinetic effects) and bremsstrahlung in MW/m^3
FIG4 = ((150., .3761, .5525), (200., .5849, .6516), (280., .8139, .7938), (300., .8577, .8326),
        (320., .8850, .8629), (340., .9123, .8930), (400., .9664, .9909), (450., 1.0052, 1.0587),
        (500., 1.0381, 1.1267), (550., 1.0617, 1.1912), (600., 1.0811, 1.2587), (650., 1.1007, 1.3171))
# center-of-mass energy (keV) and cross section (b)
FIG2 = (
    (245., .110), (260., .138), (275., .168), (290., .204), (305., .250), (320., .307), (335., .369),
    (350., .426), (365., .476), (380., .519), (400., .569), (420., .633), (440., .703), (460., .816),
    (480., .921), (500., 1.042), (515., 1.135), (540., 1.233), (562., 1.315), (580., 1.344), (600., 1.343),
    (620., 1.296), (640., 1.233), (660., 1.173), (680., 1.073), (700., .960), (720., .823), (740., .706),
    (760., .619), (790., .467), (830., .395), (870., .341), (910., .322), (960., .314), (1050., .319),
    (1150., .335), (1250., .356), (1300., .359), (1400., .343), (1500., .313), (1600., .290), (1700., .270),
    (1800., .271), (1930., .272), (2000., .306), (2070., .350), (2140., .411), (2220., .484), (2300., .589),
    (2350., .648), (2400., .667), (2450., .629), (2500., .552), (2550., .465), (2600., .393), (2680., .348),
    (2750., .363), (2850., .422), (2950., .480), (3050., .561), (3150., .625), (3250., .666), (3350., .678),
    (3410., .670), (3460., .653))
N_P, N_B = 0.85e14, 0.15e14
N_E = N_P + 5.0 * N_B
C = 0.75 * np.sqrt(np.pi)
VTH = {}


def sigma_fig2(E_cm_keV):
    """Curve of Fig. 2 (b); below the table TB, scaled to join it, and above the table TB."""
    E = np.asarray(E_cm_keV, dtype=float)
    x, s = np.array(FIG2).T
    tb = cs.sigma_TB(E)
    low = tb * s[0] / float(np.ravel(cs.sigma_TB(x[0]))[0])
    return np.where(E < x[0], low, np.where(E > x[-1], tb, np.interp(E, x, s)))


cs.SIGMA['fig2'] = sigma_fig2


def cumulative(y, x):
    return np.concatenate([[0.0], np.cumsum(0.5 * (y[1:] + y[:-1]) * np.diff(x))])


def slowing_down(T, T_e, lnL, xs='TB', shape='two'):
    """Alpha distribution per unit source (s^4/cm^6 per cm^-3 s^-1) on a velocity grid."""
    v = np.linspace(1e-4, 1.0, 20001) * np.sqrt(2.0 * 14000.0 * keV_to_erg / m_alpha_g)
    E = 0.5 * m_alpha_g * v**2 / keV_to_erg
    Te, R = T_e * keV_to_erg, float(pb.relativistic_R(T_e))
    tau_s = 3.0 * m_alpha_g * Te**1.5 / (4.0 * np.sqrt(2.0 * np.pi * m_e_g) * lnL * e_esu**4 * 4.0 * N_E) / R   # (B.2)
    w_p, w_B = N_P / m_p_g, 25.0 * N_B / m_B_g                                # n Z^2/m
    v3 = C * m_e_g / N_E * (w_p + w_B) * (2.0 * Te / m_e_g)**1.5 / R          # (B.3)
    thermal = v**3 / (v**3 + C * (2.0 * T * keV_to_erg / m_p_g)**1.5)
    delta = (w_p * thermal + w_B) / (w_p + w_B)                               # (B.11), protons
    with cs.use_cross_section(xs):
        S = km.birth_spectrum(E, T, cs.mean_reaction_energy(T), shape) * m_alpha_g * v / keV_to_erg
    born_above = 1.0 - cumulative(S, v) / cumulative(S, v)[-1]
    return v, tau_s * born_above / (4.0 * np.pi * (v**3 + v3 * delta))        # (B.10)


def solve(T, xs='TB', lnL=None, alphas=1.0, cut=0.0, electrons=1.0, shape='two'):
    """Multiplier, mean energy over (3/2) T, and alpha power to the protons over the fusion power.
    alphas multiplies the density of the alphas that this fusion power sustains, electrons the electron
    terms of the proton equation; alphas below cut * T are left out."""
    T_e = float(pb.thermal_balance(N_P, N_B, T, 'TB')['T_e'])
    lnL = float(pb.coulomb_log_ei(N_E, T_e)) if lnL is None else lnL
    kT, kTe = T * keV_to_erg, T_e * keV_to_erg
    vT = np.sqrt(2.0 * kT / m_p_g)
    v = np.linspace(1e-3, 7.0, 7001) * vT
    G = 4.0 * np.pi * lnL * e_esu**4 / m_p_g**2
    D_i = G * (N_P * kT / m_p_g / (v**3 + C * vT**3) + 25.0 * N_B * kT / m_B_g / v**3)            # (A.22), (A.23)
    D_e = electrons * G * float(pb.relativistic_R(T_e)) * 2.0 * N_E / (3.0 * np.sqrt(np.pi)) * np.sqrt(m_e_g / (2.0 * kTe))
    D, W = D_i + D_e, m_p_g * v * (D_i / kT + D_e / kTe)
    for key in ('TB', xs):
        if (key, T) not in VTH:
            VTH[key, T] = km.reaction_kernel(v, T, cs.SIGMA[key])
    f_M = np.exp(-(v / vT)**2)
    f_M *= N_P / np.trapezoid(4.0 * np.pi * v**2 * f_M, v)
    P_M = np.trapezoid(v**2 * f_M * VTH['TB', T], v)
    rate = N_P * N_B * float(pb.reactivity(T, 'TB'))
    va, fa = slowing_down(T, T_e, lnL, xs, shape)
    fa = np.where(0.5 * m_alpha_g * va**2 >= cut * kT, 3.0 * rate * alphas * fa, 0.0)
    I4, I2, I1 = (cumulative(va**k * fa, va) for k in (4, 2, 1))
    D_a = 4.0 * G * 4.0 * np.pi / 3.0 * (np.interp(v, va, I4) / v**3 + I1[-1] - np.interp(v, va, I1))       # (A.12)
    W_a = 4.0 * G * 4.0 * np.pi * m_p_g / m_alpha_g * np.interp(v, va, I2) / v**2                           # (A.14)
    factor, last = 1.0, 0.0
    while abs(factor - last) > 1e-9:
        f = np.exp(-cumulative((W + factor * W_a) / (D + factor * D_a), v))
        f *= N_P / np.trapezoid(4.0 * np.pi * v**2 * f, v)
        factor, last = np.trapezoid(v**2 * f * VTH[xs, T], v) / P_M, factor
    energy = np.trapezoid(v**4 * f, v) / np.trapezoid(v**4 * f_M, v)
    flux = D_a * np.gradient(f, v) + W_a * f                                  # inward
    power = -np.trapezoid(4.0 * np.pi * m_p_g * v**3 * flux, v) / (rate * Q_pB11_keV * keV_to_erg)
    return factor, energy, power


def needed(T, target, **kw):
    """Factor on the alpha density for which the multiplier is target, and the power to the protons then."""
    m = brentq(lambda m: solve(T, alphas=m, **kw)[0] - target, 0.5, 20.0, xtol=1e-4)
    return m, solve(T, alphas=m, **kw)[2]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', default=os.path.normpath(os.path.join(_THIS, '..', 'figures')))
    a = ap.parse_args()

    def write(name, header, rows):
        path = os.path.join(a.out, name)
        with open(path, 'w', newline='', encoding='utf-8') as fh:
            w = csv.writer(fh)
            w.writerow(header)
            w.writerows(rows)
        print(f'  -> {path}')

    rows, plotted = [], {}
    for T, P_F, P_B in FIG4:
        plotted[T] = P_F / float(pb.P_fusion(N_P, N_B, T, 'TB'))              # MW m^-3 = W cm^-3
        curve = float(pb.reactivity(T, 'fig2') / pb.reactivity(T, 'TB'))
        (eq, energy, power), (none, energy0, _), (eq2, energy2, power2) = solve(T), solve(T, alphas=0.0), solve(T, 'fig2')
        row = [f'{T:.0f}', f'{P_F / P_B:.4f}', f'{plotted[T]:.4f}', f'{curve:.4f}', f'{eq:.4f}', f'{energy:.4f}',
               f'{power:.4f}', f'{none:.4f}', f'{energy0:.4f}', f'{eq2:.4f}', f'{energy2:.4f}', f'{power2:.4f}']
        text = ''
        for kw in (dict(), dict(cut=1.5), dict(xs='fig2')):                   # alpha density that gives FIG4
            if T <= 400.0:
                m, power = needed(T, plotted[T], **kw)
                row += [f'{m:.2f}', f'{power:.3f}']
                text += f'; {kw or "TB"}: alpha density x {m:.1f}, {power:.2f} P_F to the protons'
            else:
                row += ['', '']
        rows.append(row)
        print(f'  T {T:.0f} keV: Fig. 4 P_F/P_B {P_F / P_B:.3f}, multiplier {plotted[T]:.3f}, Fig. 2 over TB {curve:.3f}; '
              f'equations {eq:.3f}, mean energy {energy:.3f}, no alphas {none:.3f}{text}', flush=True)
    write('putvinski_factor.csv',
          ['Ti_keV', 'fig4_PF_over_PB', 'fig4_multiplier', 'fig2_reactivity_over_TB', 'equations_multiplier',
           'equations_mean_energy', 'alpha_power_to_protons_over_PF', 'no_alphas_multiplier', 'no_alphas_mean_energy',
           'fig2_equations_multiplier', 'fig2_equations_mean_energy', 'fig2_alpha_power_to_protons_over_PF',
           'density_factor_needed', 'power_to_protons_then', 'density_factor_needed_above_1p5T',
           'power_to_protons_then_above_1p5T', 'fig2_density_factor_needed', 'fig2_power_to_protons_then'], rows)
    write('putvinski_curve.csv', ['Ti_keV', 'multiplier', 'mean_energy', 'alpha_power_to_protons_over_PF'],
          [[T] + [f'{x:.4f}' for x in solve(float(T))] for T in range(140, 661, 20)])
    variants = [('as printed', {}), ('lnL = 15', dict(lnL=15.0)), ('lnL = 20', dict(lnL=20.0)), ('lnL = 25', dict(lnL=25.0)),
                ('one birth energy', dict(shape='mono')), ('alphas above 1.5 T', dict(cut=1.5)),
                ('alpha density x 2', dict(alphas=2.0)), ('alpha density x 3', dict(alphas=3.0)),
                ('alpha density x 4', dict(alphas=4.0)), ('no electron terms', dict(electrons=0.0))]
    rows = []
    for xs in ('TB', 'fig2'):
        for name, kw in variants:
            m = {T: solve(T, xs, **kw)[0] for T in plotted}
            d = np.array([m[T] / plotted[T] - 1.0 for T in plotted])
            rows.append([xs, name] + [f'{m[T]:.4f}' for T in (150., 300., 600.)]
                        + [f'{np.sqrt(np.mean(d**2)):.4f}', f'{np.abs(d).max():.4f}'])
            print(f'  {xs:5s}{name:20s} multiplier {" ".join(rows[-1][2:5])}; deviation from Fig. 4: rms {rows[-1][5]}, '
                  f'largest {rows[-1][6]}', flush=True)
    write('putvinski_variants.csv', ['cross_section', 'variant', 'multiplier_150', 'multiplier_300', 'multiplier_600',
                                     'rms_deviation_from_fig4', 'largest_deviation_from_fig4'], rows)


if __name__ == '__main__':
    main()
