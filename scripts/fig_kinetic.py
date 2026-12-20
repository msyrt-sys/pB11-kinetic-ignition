#!/usr/bin/env python3
"""
fig_kinetic.py — Fig. 3: kinetic peak P_F/P_B versus p = (n_alpha/n_e) * F_scale.

Reads the outputs of scripts/sensitivity_analysis_2d.py (four runs):
  sensitivity_2d_grid.csv / _summary.csv                         shape metric, phase-shift F
  sensitivity_2d_grid_sigmacalc.csv / _summary_sigmacalc.csv     shape metric, SigmaCalc F
  sensitivity_2d_grid_apparent.csv / ...                         apparent metric, phase-shift F
  sensitivity_2d_grid_apparent_sigmacalc.csv / ...               apparent metric, SigmaCalc F
(generate them with
   python sensitivity_analysis_2d.py
   PB11_F_SOURCE=sigmacalc python sensitivity_analysis_2d.py --tag _sigmacalc
   python sensitivity_analysis_2d.py --metric apparent --tag _apparent
   PB11_F_SOURCE=sigmacalc python sensitivity_analysis_2d.py --metric apparent --tag _apparent_sigmacalc)

(a) shape metric: enh = P_F[f_FP] / P_F[Maxwellian with the mean energy of f_FP]
(b) apparent metric: enh = P_F[f_FP] / P_F[Maxwellian at T_i] (includes the shift of
    the mean proton energy produced by the alpha drive and the electron drag)
Output: figures/kinetic_shape.png/.pdf
"""
import csv
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

_THIS = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.normpath(os.path.join(_THIS, '..', 'figures'))
COL = {'TB': '#2a78d6', 'wang': '#eb6834'}
LAB = {'TB': 'TB', 'wang': 'Wang'}
INK, INK2, GRID = '#0b0b0b', '#52514e', '#e4e3df'
NOMINAL_P, CONSERV_P = 0.05, 0.005


def curve(tag, xs):
    with open(os.path.join(FIG, f'sensitivity_2d_grid{tag}.csv'), newline='') as fh:
        rows = [r for r in csv.DictReader(fh) if r['cross_section'] == xs]
    pts = {}
    for r in rows:                      # peak depends on p alone (verified collapse)
        pts[round(float(r['p']), 8)] = float(r['peak_PF_PB'])
    p = sorted(pts)
    return p, [pts[k] for k in p]


def summary(tag):
    with open(os.path.join(FIG, f'sensitivity_2d_summary{tag}.csv'), newline='') as fh:
        return {r['cross_section']: r for r in csv.DictReader(fh)}


def main():
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.1), sharex=True)
    panels = [(axes[0], '', '_sigmacalc', '(a) same mean energy (shape only)'),
              (axes[1], '_apparent', '_apparent_sigmacalc', '(b) against the $T_i$ Maxwellian')]
    for ax, t_ps, t_sc, title in panels:
        s_ps = summary(t_ps)
        for xs in ('TB', 'wang'):
            p, y = curve(t_ps, xs)
            ax.plot(p, y, '-', color=COL[xs], lw=2, label=f'{LAB[xs]}, phase-shift $F$')
            p, y = curve(t_sc, xs)
            ax.plot(p, y, '--', color=COL[xs], lw=2, label=f'{LAB[xs]}, SigmaCalc $F$')
            th = float(s_ps[xs]['thermal_only_peak'])
            ax.axhline(th, color=COL[xs], lw=0.9, ls=':', zorder=1)
            cou = float(s_ps[xs]['putvinski_only_peak(no_Rmatrix,n_a=0.05)'])
            ax.plot([NOMINAL_P], [cou], marker='s', ms=5, mfc='white', mec=COL[xs], mew=1.4,
                    ls='', zorder=4)
        ax.axhline(1.0, color=INK2, lw=1, ls='--', zorder=1)
        ax.axvline(NOMINAL_P, color=GRID, lw=1.2, zorder=0)
        ax.axvline(CONSERV_P, color=GRID, lw=1.2, zorder=0)
        ax.set_xscale('log')
        ax.set_xlabel(r'$p = (n_\alpha/n_e)\,F_\mathrm{scale}$', color=INK2, fontsize=9)
        ax.set_title(title, loc='left', fontsize=9.5, color=INK)
        ax.grid(color=GRID, lw=0.5, zorder=0)
        for s in ('top', 'right'):
            ax.spines[s].set_visible(False)
        ax.tick_params(labelsize=8)
    axes[0].set_ylabel(r'kinetic peak $P_\mathrm{fus}/P_\mathrm{brems}$', color=INK2, fontsize=9)
    lo = min(a.get_ylim()[0] for a in axes)
    axes[0].set_ylim(lo, 1.06)
    axes[1].set_ylim(lo, max(axes[1].get_ylim()[1], 1.06))
    axes[0].text(NOMINAL_P, 1.045, ' nominal', fontsize=7, color=INK2, ha='left')
    axes[0].text(CONSERV_P, 1.045, ' conservative', fontsize=7, color=INK2, ha='left')
    h, l = axes[0].get_legend_handles_labels()
    h.append(plt.Line2D([], [], marker='s', mfc='white', mec=INK2, ls='', ms=5))
    l.append('Coulomb drive only, $n_\\alpha/n_e = 0.05$')
    h.append(plt.Line2D([], [], color=INK2, ls=':', lw=0.9))
    l.append('Maxwellian (thermal) peak')
    fig.legend(h, l, loc='lower center', ncol=3, frameon=False, fontsize=7,
               bbox_to_anchor=(0.5, -0.13))
    fig.tight_layout()
    path = os.path.join(FIG, 'kinetic_shape')
    fig.savefig(path + '.png', dpi=300, bbox_inches='tight')
    fig.savefig(path + '.pdf', bbox_inches='tight')
    print(f'[OK] {path}.png/.pdf')


if __name__ == '__main__':
    main()
