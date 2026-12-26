#!/usr/bin/env python3
"""
wang_diagnostic.py — the energy balance of Wang et al., Nucl. Fusion 67, 016026 (2027),
Sec. 4, compared with its published Figs. 3, 8 and 9 (values read by wang_digitize.py).

That work prescribes the ion temperature T and obtains T_e from its Eq. (13),
    0.05 P_fus(T) + (3/2) nu (T - T_e) = P_brem(T_e),
with n_p/n_e = 1/2, n_B/n_e = 1/10, 8.7 MeV per reaction (Eq. 8), bremsstrahlung Eq. (10)
and the exchange coefficient nu of Eq. (12), whose Coulomb logarithm is not stated.
Configuration WANG of margin_ledger.py.

Two hypotheses about the plotted curves are tested here:
  fixed ratio   T_e/T is constant instead of the solution of Eq. (13)
  E scale 12/11 the parameterization of Table 1 is evaluated at (12/11) E, the proton
                energy in the laboratory frame, instead of the centre-of-mass energy E

Outputs (figures/): wang_fig3.csv, wang_fig8.csv, wang_fig9.csv, wang_fig9_other.csv, wang_summary.csv.

Usage: python wang_diagnostic.py
"""
import argparse
import csv
import os

import numpy as np
from scipy.optimize import brentq, minimize_scalar

import margin_ledger as ml

W = ml.WANG
LAB = 12.0 / 11.0

# Fig. 3: <sigma v> (1e-22 m^3/s) of the Wang parameterization with the 4.7 MeV term.
FIG3 = ((100., .744), (120., 1.198), (150., 1.806), (200., 2.64), (250., 3.245), (300., 3.679), (350., 4.006),
        (400., 4.268), (450., 4.5), (500., 4.703), (550., 4.902), (600., 5.09), (700., 5.44), (800., 5.76))

# Fig. 8: P/n_e^2 (1e-41 MW m^3) of fusion, bremsstrahlung at T_e = T, bremsstrahlung at the
# self-consistent T_e.
FIG8 = ((100., .5237, 2.112, 1.074), (120., .8066, 2.468, 1.219), (150., 1.231, 3.029, 1.408),
        (178., 1.583, 3.61, 1.586), (200., 1.828, 4.106, 1.722), (225., 2.06, 4.705, 1.888),
        (250., 2.25, 5.355, 2.059), (275., 2.416, 6.043, 2.222), (300., 2.558, 6.778, 2.401),
        (325., 2.686, 7.585, 2.577), (358., 2.818, 8.717, 2.826), (400., 2.972, 10.31, 3.136),
        (430., 3.067, 11.55, 3.356), (450., 3.117, 12.4, 3.519), (500., 3.268, 14.79, 3.976),
        (550., 3.399, 17.4, 4.404), (600., 3.543, 20.32, 4.901), (650., 3.658, 23.47, 5.398),
        (700., 3.794, 27., 5.922), (750., 3.917, 30.72, 6.475), (800., 4.013, 34.92, 7.068),
        (850., 4.094, 39.31, 7.696), (900., 4.214, 44.1, 8.356))

# Fig. 9: P_fus/P_brem of the Wang curve, of the curves for the two other cross sections (the
# NS curve disappears behind the legend above 360 keV), and the maxima of the three curves (T, value).
FIG9 = ((120., .667), (150., .876), (178., 1.000), (200., 1.056), (225., 1.087), (250., 1.095), (275., 1.085),
        (300., 1.065), (325., 1.039), (358., 1.000), (400., .946), (430., .908))
FIG9_OTHER = {
    'TB': ((120., .731), (150., .977), (178., 1.128), (200., 1.199), (225., 1.240), (250., 1.253), (275., 1.243),
           (300., 1.220), (325., 1.189), (358., 1.141), (400., 1.075), (430., 1.028)),
    'NS': ((120., .638), (150., .826), (178., .927), (200., .965), (225., .982), (250., .975), (275., .951),
           (300., .918), (325., .878), (358., .822))}
FIG9_PEAKS = {'wang': (247., 1.095), 'TB': (250., 1.253), 'NS': (232., .982)}

N_P, N_B = (1.0 - W['f_B']) * W['n_i'], W['f_B'] * W['n_i']
UNIT = 1e-12 * 1e41 / (N_P + 5.0 * N_B)**2            # W cm^-3 -> 1e-41 MW m^3


def p_brem(T_e):
    return float(ml.P_brems(W, N_P, N_B, T_e)) * UNIT


def p_fus(T, s=1.0):
    return ml.balance(dict(W, Te_Ti=0.4, E_scale=s), T)['P_F'] * UNIT


def margin(T, **change):
    return ml.balance(dict(W, **change), T)['M']


def rms(pairs):
    return float(np.sqrt(np.mean([(m / d - 1.0)**2 for m, d in pairs])))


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
    summary = []

    def note(name, value):
        summary.append([name, value])
        print(f'  {name}: {value}')

    # Eqs. (8)-(13) as printed
    p = ml.peak(W)
    note('Eqs. 8-13, NRL Coulomb logarithm: peak P_fus/P_brem', f"{p['M']:.4f}")
    note('  at T (keV)', f"{p['T_i']:.0f}")
    fit = minimize_scalar(lambda L: rms([(margin(T, lnL=L), m) for T, m in FIG9]), bounds=(2.0, 40.0),
                          method='bounded', options={'xatol': 1e-3})
    L_fit = float(fit.x)
    note('constant kappa*lnL that fits Fig. 9 best', f'{L_fit:.2f}')
    note('  rms deviation (%)', f'{100 * fit.fun:.2f}')
    q = ml.peak(dict(W, lnL=L_fit))
    note('  peak of that curve', f"{q['M']:.4f} at {q['T_i']:.0f} keV")
    # the density enters through the logarithm only
    fit = minimize_scalar(lambda x: rms([(margin(T, dlnL=0.5 * np.log(W['n_i']) - 0.5 * x * np.log(10.0)), m) for T, m in FIG9]),
                          bounds=(10.0, 30.0), method='bounded', options={'xatol': 1e-3})
    note('density (cm^-3) that fits Fig. 9 best with the NRL logarithm', f'{10.0**fit.x:.1e}')
    note('  rms deviation (%) at this density', f'{100 * fit.fun:.2f}')
    for n_i in (1e16, 1e18, 1e20, 1e22):
        note(f'  peak at n_i = {n_i:.0e} cm^-3', f"{ml.peak(dict(W, n_i=n_i))['M']:.4f}")
    note('largest kappa*lnL with peak P_fus/P_brem >= 1',
         f"{brentq(lambda L: ml.peak(dict(W, lnL=L))['M'] - 1.0, 5.0, 20.0, xtol=1e-4):.2f}")

    # Fig. 8: T_e/T implied by the plotted self-consistent bremsstrahlung, plotted fusion power
    rows, implied = [], []
    for T, fus, equal, own in FIG8:
        r = brentq(lambda te: p_brem(te) - own, 1.0, 3000.0) / T
        implied.append(r)
        rows.append([f'{T:.0f}', f'{r:.4f}', f"{ml.balance(W, T)['T_e'] / T:.4f}",
                     f"{ml.balance(dict(W, lnL=L_fit), T)['T_e'] / T:.4f}", f'{equal / p_brem(T):.4f}',
                     f'{fus / p_fus(T):.4f}', f'{fus / p_fus(T, LAB):.4f}'])
    write(os.path.join(a.out, 'wang_fig8.csv'),
          ['T_keV', 'Te_over_T_from_plot', 'Te_over_T_eqs_NRL', 'Te_over_T_eqs_best_fit',
           'plotted_over_eq10_at_Te_equal_T', 'plotted_over_table1_fusion', 'plotted_over_table1_fusion_12_11'], rows)
    implied = np.array(implied)
    note('Fig. 8: T_e/T implied, range and mean over 100-900 keV',
         f'{implied.min():.3f}-{implied.max():.3f}, {implied.mean():.3f}')
    note('Eqs. 11-13, NRL logarithm: T_e/T at 100 and 900 keV', f'{float(rows[0][2]):.3f}, {float(rows[-1][2]):.3f}')

    # energy argument of Table 1
    for name, data, model in (('Fig. 3 reactivity', FIG3, lambda T, s: ml.reactivity(T, dict(W, E_scale=s)) * 1e16),
                              ('Fig. 8 fusion power', [r[:2] for r in FIG8], p_fus)):
        best = minimize_scalar(lambda s: rms([(model(T, s), d) for T, d in data]), bounds=(0.9, 1.3),
                               method='bounded', options={'xatol': 1e-5})
        note(f'{name}: rms deviation (%) from Table 1 at E', f'{100 * rms([(model(T, 1.0), d) for T, d in data]):.2f}')
        note(f'{name}: rms deviation (%) from Table 1 at (12/11)E',
             f'{100 * rms([(model(T, LAB), d) for T, d in data]):.2f}')
        note(f'{name}: best energy scale (12/11 = {LAB:.4f})', f'{best.x:.4f} (rms {100 * best.fun:.2f}%)')
    write(os.path.join(a.out, 'wang_fig3.csv'), ['T_keV', 'plotted_1e-22_m3_s', 'table1', 'table1_at_12_11_E'],
          [[f'{T:.0f}', d, *(f'{ml.reactivity(T, dict(W, E_scale=s)) * 1e16:.4f}' for s in (1.0, LAB))]
           for T, d in FIG3])

    # Fig. 9 with a constant T_e/T
    ratio = {}
    for s, name in ((1.0, 'E'), (LAB, '(12/11)E')):
        b = minimize_scalar(lambda r: rms([(margin(T, Te_Ti=r, E_scale=s), m) for T, m in FIG9]),
                            bounds=(0.3, 0.5), method='bounded', options={'xatol': 1e-5})
        ratio[s] = float(b.x)
        c = dict(W, Te_Ti=ratio[s], E_scale=s)
        note(f'Fig. 9, constant T_e/T, Table 1 at {name}: best T_e/T', f'{b.x:.4f}')
        note(f'Fig. 9, constant T_e/T, Table 1 at {name}: rms deviation (%)', f'{100 * b.fun:.2f}')
        q = ml.peak(c)
        note(f'Fig. 9, constant T_e/T, Table 1 at {name}: peak', f"{q['M']:.4f} at {q['T_i']:.0f} keV")
        if s == LAB:
            for xs, (T0, m0) in FIG9_PEAKS.items():
                q = ml.peak(dict(c, xs=xs))
                note(f'  same, {xs} curve: published / computed peak',
                     f"{m0:.3f} at {T0:.0f} keV / {q['M']:.4f} at {q['T_i']:.0f} keV = {m0 / q['M']:.3f}")
            other = [(xs, T, m, margin(T, Te_Ti=ratio[s], E_scale=s, xs=xs)) for xs, v in FIG9_OTHER.items() for T, m in v]
            write(os.path.join(a.out, 'wang_fig9_other.csv'),
                  ['cross_section', 'T_keV', 'published', 'fixed_ratio_12_11', 'excess_percent'],
                  [[xs, f'{T:.0f}', m, f'{c:.4f}', f'{100 * (c / m - 1):.1f}'] for xs, T, m, c in other])
    for s, name in ((LAB, '(12/11)E'), (1.0, 'E')):
        q = ml.peak(dict(ml.REFERENCE, xs='wang', E_scale=s))
        note(f'reference balance of this work, Table 1 at {name}: peak', f"{q['M']:.4f} at {q['T_i']:.0f} keV")
    E = np.arange(400.0, 800.0, 0.1)
    note('Table 1: E of the maximum cross section (keV); same at (12/11)E',
         '{0:.0f}; {1:.0f}'.format(*(E[np.argmax(ml.cs.sigma_wang(s * E))] for s in (1.0, LAB))))

    f_ref = round(ml.peak(dict(ml.REFERENCE, xs='wang'))['f_B'], 4)
    write(os.path.join(a.out, 'wang_fig9.csv'),
          ['T_keV', 'published', 'eqs_NRL', 'eqs_best_fit', 'fixed_ratio', 'fixed_ratio_12_11', 'reference'],
          [[f'{T:.0f}', dict(FIG9).get(T, ''), *(f'{x:.5f}' for x in (
              margin(T), margin(T, lnL=L_fit), margin(T, Te_Ti=ratio[1.0]), margin(T, Te_Ti=ratio[LAB], E_scale=LAB),
              ml.balance(dict(ml.REFERENCE, xs='wang'), T, f_ref)['M']))]
           for T in sorted({*np.arange(100.0, 601.0, 10.0), *(t for t, _ in FIG9)})])
    write(os.path.join(a.out, 'wang_summary.csv'), ['quantity', 'value'], summary)


if __name__ == '__main__':
    main()
