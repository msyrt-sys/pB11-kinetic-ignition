#!/usr/bin/env python3
"""
validation_agreement.py — the separately written programs in validation/ against the main code.

second_implementation.json: reactivities at 75-600 keV, and the maximum of P_F/P_B for
f_B = 0.15 in the configuration of that program (bremsstrahlung with the prefactor of
Wang et al., exchange without R(T_e), no alpha heating of electrons, 8.68 MeV per reaction).
It continues S(E) as a constant above the validity range of each parameterization (to
20 MeV); the main code sets sigma = 0 there. The reactivities of the main code are given
for both treatments.

steady_burn.json: maxima of M (pure fuel, with alphas) and M_x (steady burn), compared with
alpha_margin.csv and alpha_margin_gain.csv in the output directory (run alpha_margin.py first).

proton_distribution.json: kinetic factor K, compared with kinetic_factor.csv and kinetic_checks.csv
in the output directory (run kinetic_factor.py first). The main code leaves the electrons of the alphas
out of the proton equation; the separate program includes them.

Output: figures/validation_agreement.csv.   Usage: python validation_agreement.py
"""
import argparse
import csv
import json
import os

import cross_section_table as xt
import margin_ledger as ml

VALIDATION = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'validation'))
# case of steady_burn.json: level and density in alpha_margin.csv, quantity
STEADY = {'pure fuel': ('fuel', '1e+14', 'M'), 'with alphas': ('charge', '1e+14', 'M'),
          'steady burn': ('exhaust', '1e+14', 'M_x'),
          'steady burn, no electrons replaced': ('exhaust_alphas', '1e+14', 'M_x'),
          'with alphas, n_i = 1e20 cm^-3': ('charge', '1e+20', 'M'),
          'steady burn, n_i = 1e24 cm^-3': ('exhaust', '1e+24', 'M_x')}
# case of proton_distribution.json: case in kinetic_factor.csv
KINETIC = {'reference case': 'nuclear', 'no alphas': 'no alphas', 'Coulomb scattering by the alphas only': 'coulomb',
           'n_alpha = 0.08 n_i': 'bath'}


def read(path):
    with open(path, encoding='utf-8-sig') as fh:
        return json.load(fh) if path.endswith('.json') else list(csv.DictReader(fh))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', default=ml.FIGURES)
    a = ap.parse_args()
    second = read(os.path.join(VALIDATION, 'second_implementation.json'))
    steady = read(os.path.join(VALIDATION, 'steady_burn.json'))
    margin, gain = (read(os.path.join(a.out, f)) for f in ('alpha_margin.csv', 'alpha_margin_gain.csv'))
    K = {(r['cross_section'], r['Ti_keV'], r['case']): r['K'] for r in read(os.path.join(a.out, 'kinetic_factor.csv'))}
    K |= {(r['cross_section'], '300', r['case'].replace('1e+', '1e')): r['K'] for r in read(os.path.join(a.out, 'kinetic_checks.csv'))}
    rows = []
    for xs, name in (('TB', 'TB'), ('wang', 'Wang'), ('NS', 'NS')):
        for T, v in second['reactivity_cm3_s'][name].items():
            main_, tail = float(ml.pb.reactivity(float(T), xs)), xt.adaptive(xs, float(T), constant_S_above=True)
            rows.append(['reactivity (cm^3/s)', name, T, f'{v:.6e}', f'{main_:.6e}', f'{100 * (v / main_ - 1):.4f}',
                         f'{100 * (v / tail - 1):.4f}'])
        p = ml.peak(dict(ml.REFERENCE, xs=xs, brems='wang', rel_R=False, alpha_e=0.0, f_B=0.15, Q_keV=8680.0))
        q = second['thermal_peak_fB_0p15'][name]
        rows.append(['peak P_F/P_B', name, f"{p['T_i']:.1f}", f"{q['peak_ratio']:.6f}", f"{p['M']:.6f}",
                     f"{100 * (q['peak_ratio'] / p['M'] - 1):.4f}", ''])
        for case, q in steady[xs].items():
            if case in STEADY:
                level, n_i, goal = STEADY[case]
                m = next(r for r in margin if (r['cross_section'], r['level'], r['n_i_cm3']) == (xs, level, n_i))
            else:                                                # steady burn, n_i tau_E = 1e16 cm^-3 s
                goal = 'M_x'
                m = next(r for r in gain if r['cross_section'] == xs and float(r['tau_ash_over_tau_E']) == 0.0
                         and float(r['n_tau_cm3_s']) == 1e16)
            rows.append([f'maximum of {goal}, {case}', name, f"{q['T_i_keV']:.1f}", f"{q['ratio']:.6f}", m[goal],
                         f"{100 * (q['ratio'] / float(m[goal]) - 1):.4f}", ''])
        for label, q in read(os.path.join(VALIDATION, 'proton_distribution.json')).items():
            other, _, rest = label.partition(', ')
            T, _, case = rest.partition(' keV')
            case = case[2:] or 'reference case'
            if other == xs and (main_ := K.get((xs, T, KINETIC.get(case, case)))):
                rows.append([f'K, {case}', name, T, f"{q['K']:.6f}", main_, f"{100 * (q['K'] / float(main_) - 1):.4f}", ''])
    for r in rows:
        print('  {:<55} {:<5} T {:<6} separate {}  main {}  difference {}%  (same S continuation: {}%)'.format(*r))
    path = os.path.join(a.out, 'validation_agreement.csv')
    with open(path, 'w', newline='', encoding='utf-8') as fh:
        w = csv.writer(fh)
        w.writerow(['quantity', 'cross_section', 'T_keV', 'separate_program', 'main_code', 'difference_percent',
                    'difference_percent_same_S_continuation'])
        w.writerows(rows)
    print(f'  -> {path}')


if __name__ == '__main__':
    main()
