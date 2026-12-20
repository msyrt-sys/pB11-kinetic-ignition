#!/usr/bin/env python3
"""
kinetic_decomposition.py — Table 2: staged decomposition of the kinetic
enhancement enh = P_F[f_FP] / P_F[Maxwell] at one operating point.

Stages (main_validation.fp_coupled_calculation):
  1. thermal Fokker-Planck steady state, no alpha drive   (include_alpha=False)
  2. + Coulomb (Putvinski) alpha->proton drive              (include_belloni=False)
  3. + Belloni R-matrix nuclear elastic factor              (include_belloni=True)

Operating point (defaults): Wang cross section, T_i = 180 keV, f_B = 0.15,
n_i = 1e14 cm^-3, n_alpha/n_e = 0.05, F_scale = 1, self-consistent T_e from
src/power_balance.find_self_consistent_Te (override with --Te).
The Fokker-Planck operator uses a single Coulomb logarithm lnL = 17 (as in
Putvinski et al. 2019), independent of the electron power balance.

Usage
  python kinetic_decomposition.py                 # self-consistent T_e
  python kinetic_decomposition.py --Te 90.37      # reproduce v2.2 (old T_e)
Output: figures/kinetic_decomposition.csv
"""
import argparse
import csv
import io
import os
import sys

_THIS = os.path.dirname(os.path.abspath(__file__))
_SRC = os.path.normpath(os.path.join(_THIS, '..', 'src'))
sys.path.insert(0, _SRC)
sys.path.insert(0, _THIS)

_real = sys.stdout
sys.stdout = io.StringIO()
import cross_sections as cs            # noqa: E402
import power_balance as pb            # noqa: E402
import main_validation as mv          # noqa: E402
sys.stdout = _real


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--xs', default='wang')
    ap.add_argument('--Ti', type=float, default=180.0)
    ap.add_argument('--f-B', type=float, default=0.15)
    ap.add_argument('--n-i', type=float, default=1e14)
    ap.add_argument('--n-alpha', type=float, default=0.05)
    ap.add_argument('--Te', type=float, default=None)
    ap.add_argument('--out', default=os.path.normpath(os.path.join(_THIS, '..', 'figures')))
    ap.add_argument('--tag', default=None,
                    help="file-name suffix; default '_sigmacalc' when PB11_F_SOURCE=sigmacalc")
    a = ap.parse_args()
    fsrc = os.environ.get('PB11_F_SOURCE', 'phaseshift').strip().lower()

    cs.CROSS_SECTION = a.xs
    n_p, n_B = (1 - a.f_B) * a.n_i, a.f_B * a.n_i
    Te = a.Te if a.Te is not None else pb.find_self_consistent_Te(n_p, n_B, a.Ti)
    stages = [('thermal FP (no alpha)', dict(include_alpha=False)),
              ('+ Coulomb (Putvinski) alpha', dict(include_alpha=True, include_belloni=False)),
              ('+ nuclear factor (' + fsrc + ')', dict(include_alpha=True, include_belloni=True))]
    rows = []
    print(f"{a.xs}, T_i={a.Ti:.0f} keV, T_e={Te:.2f} keV (T_e/T_i={Te/a.Ti:.3f}), "
          f"f_B={a.f_B}, n_alpha/n_e={a.n_alpha}")
    for name, kw in stages:
        _o = sys.stdout
        sys.stdout = io.StringIO()
        try:
            r = mv.fp_coupled_calculation(a.Ti, Te, n_p, n_B, n_alpha_over_ne=a.n_alpha, **kw)
        finally:
            sys.stdout = _o
        enh = r['kinetic_enhancement']
        print(f"  {name:<34s} enh = {enh:.4f}   T_eff = {r['T_eff_keV']:.1f} keV   "
              f"shape-only enh = {r['kinetic_enhancement_shape']:.4f}")
        rows.append([a.xs, a.Ti, f'{Te:.3f}', a.f_B, a.n_alpha, name, f'{enh:.5f}',
                     f"{r['T_eff_keV']:.2f}", f"{r['kinetic_enhancement_shape']:.5f}"])
    tag = '' if a.Te is None else f'_Te{a.Te:g}'
    tag += a.tag if a.tag is not None else ('_sigmacalc' if fsrc == 'sigmacalc' else '')
    with open(os.path.join(a.out, f'kinetic_decomposition{tag}.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['cross_section', 'Ti_keV', 'Te_keV', 'f_B', 'n_alpha_over_ne', 'stage', 'enh',
                    'T_eff_keV', 'enh_shape'])
        w.writerows(rows)


if __name__ == '__main__':
    main()
