#!/usr/bin/env python3
"""
figures.py — draws the figures of the paper from the CSV files in figures/ (or DIR, where the
figures are then written too).

  fig1_cross_sections   cross sections and Maxwellian reactivities
  fig2_margins          power ratios with and without alphas against T_i and ion density
  fig3_wang             published and recomputed ratios of Wang et al., and T_e/T_i
  fig4_gain             largest gain of a steady burn against n_i tau_E
  fig5_kinetic          factor of the fusion power from the proton distribution
  fig6_pulsed_radial    energy gain of the pulsed model, conduction loss of the radial model

Usage: python figures.py [--out DIR]
"""
import argparse
import csv
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt                  # noqa: E402
import numpy as np                               # noqa: E402

FIGURES = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'figures'))
XS = ('TB', 'wang', 'NS')
NAME = {'TB': 'Tentori–Belloni', 'wang': 'Wang et al.', 'NS': 'Nevins–Swain'}
COLOR = {'TB': '#0b4f9e', 'wang': '#d95f0e', 'NS': '#1b9e77'}
MARK = {'TB': 'o', 'wang': 's', 'NS': '^'}          # tells the cross sections apart in gray print
INK, SOFT = '#1a1a1a', '#6b6b6b'
ONE, TWO = 3.37, 6.69                            # column widths (in)

plt.rcParams.update({
    'font.family': 'STIXGeneral', 'mathtext.fontset': 'stix', 'font.size': 9, 'axes.labelsize': 9.5,
    'xtick.labelsize': 8.5, 'ytick.labelsize': 8.5, 'legend.fontsize': 8.5, 'axes.linewidth': 0.6,
    'lines.linewidth': 1.4, 'lines.solid_capstyle': 'round', 'xtick.direction': 'in', 'ytick.direction': 'in',
    'xtick.top': True, 'ytick.right': True, 'xtick.major.width': 0.6, 'ytick.major.width': 0.6,
    'xtick.minor.width': 0.5, 'ytick.minor.width': 0.5, 'xtick.minor.visible': True, 'ytick.minor.visible': True,
    'legend.frameon': False, 'legend.handlelength': 2.2, 'text.color': INK, 'axes.labelcolor': INK,
    'axes.edgecolor': INK, 'pdf.fonttype': 42, 'savefig.dpi': 300})


def table(name):
    """Columns of a CSV file; numbers where every entry is one, blanks as nan."""
    with open(os.path.join(OUT, name + '.csv'), encoding='utf-8') as fh:
        rows = list(csv.DictReader(fh))
    out = {}
    for k in rows[0]:
        v = [r[k] for r in rows]
        try:
            out[k] = np.array([float(x) if x else np.nan for x in v])
        except ValueError:
            out[k] = np.array(v)
    return out


def panel(ax, letter, x=0.03, y=0.97):
    ax.text(x, y, f'({letter})', transform=ax.transAxes, va='top', ha='left')


def key(xs):
    return plt.Line2D([], [], color=COLOR[xs], marker=MARK[xs], ms=3.5)


def save(fig, name):
    for ext, meta in (('pdf', {'CreationDate': None, 'ModDate': None}), ('png', None)):
        fig.savefig(os.path.join(OUT, f'{name}.{ext}'), metadata=meta)
    plt.close(fig)
    print(f'  -> {name}.pdf, .png')


# ---------------------------------------------------------------- figures
def cross_sections():
    s, r = table('xsec_sigma'), table('xsec_reactivity')
    fig, ax = plt.subplots(2, 1, figsize=(ONE, 4.5), layout='constrained')
    for xs in XS:
        ax[0].plot(s['E_cm_keV'] / 1e3, s[f'sigma_{xs}_b'], color=COLOR[xs], label=NAME[xs],
                   ls={'TB': '-', 'wang': '--', 'NS': '-.'}[xs])
        ax[1].plot(r['T_keV'], r[f'sv_{xs}_cm3_s'] * 1e16, color=COLOR[xs],
                   ls={'TB': '-', 'wang': '--', 'NS': '-.'}[xs])
    ax[0].set(xlim=(0, 3), ylim=(0, 1.6), xlabel='Center-of-mass energy (MeV)', ylabel='Cross section (b)')
    ax[0].legend(loc='upper right')
    ax[1].set(xlim=(50, 600), ylim=(0, 6.5), xlabel=r'$T_i$ (keV)',
              ylabel=r'$\langle\sigma v\rangle$ ($10^{-16}$ cm$^3$ s$^{-1}$)')
    panel(ax[0], 'a')
    panel(ax[1], 'b')
    save(fig, 'fig1_cross_sections')


LEVELS = (('fuel', 'M', '--', r'$P_F/P_B$, pure fuel'), ('charge', 'M', '-', r'$P_F/P_B$, with alphas'),
          ('exhaust', 'M_x', ':', r'$P_F/(P_B+P_x)$, steady burn'))


def margins():
    c, p, d = table('alpha_margin_curves'), table('ledger_curves'), table('alpha_margin')
    fig, ax = plt.subplots(1, 2, figsize=(TWO, 2.9), layout='constrained', sharey=True)
    for xs in XS:
        for level, q, ls, _ in LEVELS:
            lw = 1.7 if ls == ':' else 1.4
            if level == 'fuel':
                k = p['cross_section'] == xs
                ax[0].plot(p['Ti_keV'][k], p['M'][k], ls, color=COLOR[xs], lw=lw, marker=MARK[xs], ms=3.5, markevery=0.2)
            else:
                k = (c['cross_section'] == xs) & (c['level'] == level)
                ax[0].plot(c['Ti_keV'][k], c[q][k], ls, color=COLOR[xs], lw=lw, marker=MARK[xs], ms=3.5, markevery=0.2)
            k = (d['cross_section'] == xs) & (d['level'] == level)
            ax[1].plot(d['n_i_cm3'][k], d[q][k], ls, color=COLOR[xs], lw=lw, marker=MARK[xs], ms=3.5, clip_on=False)
    for a in ax:
        a.axhline(1.0, color=SOFT, lw=0.7, zorder=0)
    ax[0].set(xlim=(100, 600), ylim=(0.3, 1.3), xlabel=r'$T_i$ (keV)', ylabel='Power ratio')
    ax[1].set(xscale='log', xlim=(1e14, 1e24), xlabel=r'$n_i$ (cm$^{-3}$)')
    ax[1].set_xticks([1e14, 1e16, 1e18, 1e20, 1e22, 1e24])
    ax[0].legend([key(x) for x in XS], [NAME[x] for x in XS], loc='upper right')
    ax[1].legend([plt.Line2D([], [], color=INK, ls=ls, lw=1.7 if ls == ':' else 1.4) for _, _, ls, _ in LEVELS],
                 [t for *_, t in LEVELS], loc='lower right')
    panel(ax[0], 'a')
    panel(ax[1], 'b')
    save(fig, 'fig2_margins')


def wang():
    f9, f8, note = table('wang_fig9'), table('wang_fig8'), table('wang_summary')
    ratio = float(note['value'][list(note['quantity']).index('Fig. 9, constant T_e/T, Table 1 at (12/11)E: best T_e/T')])
    fig, ax = plt.subplots(2, 1, figsize=(ONE, 4.6), layout='constrained', sharex=True)
    k = np.isfinite(f9['published'])
    ax[0].plot(f9['T_keV'][k], f9['published'][k], 'o', ms=4.0, mfc='white', mec=INK, mew=0.9, label='Wang et al., Fig. 9')
    ax[0].plot(f9['T_keV'], f9['fixed_ratio_12_11'], '-', color=COLOR['TB'],
               label=rf'$T_e/T_i={ratio:.3f}$, $\sigma(12E/11)$')
    ax[0].plot(f9['T_keV'], f9['eqs_NRL'], '--', color=COLOR['wang'], label='printed equations')
    ax[0].axhline(1.0, color=SOFT, lw=0.7, zorder=0)
    ax[0].set(ylim=(0.2, 1.45), ylabel=r'$P_F/P_B$')
    ax[0].legend(loc='upper right')
    ax[1].plot(f8['T_keV'], f8['Te_over_T_from_plot'], 'o', ms=4.0, mfc='white', mec=INK, mew=0.9,
               label='from Wang et al., Fig. 8')
    ax[1].plot(f8['T_keV'], f8['Te_over_T_eqs_NRL'], '--', color=COLOR['wang'], label='printed equations')
    ax[1].set(xlim=(100, 600), ylim=(0.2, 0.8), xlabel=r'$T_i$ (keV)', ylabel=r'$T_e/T_i$')
    ax[1].legend(loc='upper right')
    panel(ax[0], 'a')
    panel(ax[1], 'b')
    save(fig, 'fig3_wang')


def gain():
    g = table('alpha_margin_gain')
    fig, ax = plt.subplots(figsize=(ONE, 2.8), layout='constrained')
    ash = ((0.0, '-', '0'), (0.1, '--', '0.1'), (1.0, ':', '1'))
    for xs in XS:
        for ratio, ls, _ in ash:
            k = (g['cross_section'] == xs) & (g['tau_ash_over_tau_E'] == ratio) & np.isfinite(g['n_tau_cm3_s'])
            ax.plot(g['n_tau_cm3_s'][k], g['G'][k], ls, color=COLOR[xs], marker=MARK[xs], ms=3.5,
                    markevery=(XS.index(xs) * 2, 8), lw=1.7 if ls == ':' else 1.4)
    ax.axhline(1.0, color=SOFT, lw=0.7, zorder=0)
    ax.set(xscale='log', xlim=(1e14, 1e18), ylim=(0, 3), xlabel=r'$n_i\tau_E$ (cm$^{-3}$ s)', ylabel=r'$P_F/P_{\rm ext}$')
    first = ax.legend([key(x) for x in XS], [NAME[x] for x in XS], loc='upper left')
    ax.add_artist(first)
    ax.legend([plt.Line2D([], [], color=INK, ls=ls, lw=1.7 if ls == ':' else 1.4) for _, ls, _ in ash],
              [t for *_, t in ash], loc='upper left', bbox_to_anchor=(0.0, 0.72), title=r'$\tau_{\rm ash}/\tau_E$',
              title_fontsize=8.5, alignment='left')
    save(fig, 'fig4_gain')


def kinetic():
    k, p, f = table('kinetic_factor'), table('putvinski_factor'), table('kinetic_distribution')
    q = table('putvinski_curve')
    fig, ax = plt.subplots(2, 1, figsize=(ONE, 4.7), layout='constrained')
    ax[0].axhline(1.0, color=SOFT, lw=0.7, zorder=0)
    ax[0].plot(p['Ti_keV'], p['fig4_multiplier'], 's', ms=4.0, mfc='white', mec=INK, mew=0.9,
               label='Putvinski et al. (TB)')
    ax[0].plot(p['Ti_keV'], p['fig4_multiplier'] / p['fig2_reactivity_over_TB'], 'o', ms=3.4, mfc=INK, mec=INK, mew=0.0,
               label='Putvinski et al. (their Fig. 2)')
    ax[0].plot(q['Ti_keV'], q['multiplier'], '--', color=INK, lw=1.1, label='their printed equations (TB)')
    for xs in XS:
        s = (k['cross_section'] == xs) & (k['case'] == 'nuclear')
        ax[0].plot(k['Ti_keV'][s], k['K'][s], '-', color=COLOR[xs], label='this work, ' + NAME[xs])
    ax[0].set(xlim=(140, 620), ylim=(0.9, 1.33), xlabel=r'$T_i$ (keV)', ylabel=r'$P_F[f]/P_F[f_M]$')
    ax[0].legend(loc='upper right', labelspacing=0.25)
    E = f['E_keV']
    for case, ls, color, text in (('no alphas', '-.', SOFT, 'no alphas'), ('coulomb', '--', COLOR['TB'], 'Coulomb scattering'),
                                  ('nuclear', '-', COLOR['wang'], 'Coulomb and nuclear')):
        ax[1].plot(E / 1e3, f[case + '_f_over_fM'], ls, color=color, label=text)
    ax[1].axhline(1.0, color=SOFT, lw=0.7, zorder=0)
    ax[1].set(xlim=(0, 4), ylim=(0.4, 1.6), xlabel='Proton energy (MeV)', ylabel=r'$f/f_M$')
    ax[1].legend(loc='upper left', bbox_to_anchor=(0.08, 1.0), labelspacing=0.25)
    panel(ax[0], 'a')
    panel(ax[1], 'b')
    save(fig, 'fig5_kinetic')


def pulsed_radial():
    p, r = table('pulsed_lines'), table('radial_grid')
    fig, ax = plt.subplots(1, 2, figsize=(TWO, 2.8), layout='constrained')
    for start, xs in ((1, 'TB'), (3, 'wang')):
        k = (p['cross_section'] == xs) & (p['case'] == 'f_ch = 0')
        style = dict(color=COLOR[xs], marker=MARK[xs], ms=3.5, markevery=(start, 4))
        ax[0].plot(p['tau_E_s'][k], p['max_G_p'][k], '-', **style)
        ax[0].plot(p['tau_E_s'][k], p['max_M_p'][k], '--', **style)
        for d, ls in (('Bohm', '-'), ('gyro-Bohm', '--')):
            s = (r['cross_section'] == xs) & (r['diffusivity'] == d) & (r['nu'] == 1.5)
            T = np.unique(r['Ti_core_keV'][s])
            lo = [np.min(r['PLB_over_PF'][s & (r['Ti_core_keV'] == t)]) for t in T]
            ax[1].plot(T, lo, ls, **style)
    ax[0].axhline(1.0, color=SOFT, lw=0.7, zorder=0)
    ax[0].set(xscale='log', yscale='log', xlim=(1e-2, 1e2), ylim=(3e-4, 3), xlabel=r'$\tau_E$ (s)', ylabel='Energy ratio')
    ax[1].axhline(1.0, color=SOFT, lw=0.7, zorder=0)
    ax[1].set(yscale='log', xlim=(200, 600), ylim=(0.5, 1e5), xlabel=r'Core $T_i$ (keV)', ylabel=r'Conducted power$/P_F$')
    ax[0].legend([key(x) for x in ('TB', 'wang')] + [plt.Line2D([], [], color=INK, ls=l) for l in ('-', '--')],
                 [NAME['TB'], NAME['wang'], r'$G_p$', r'$M_p$'], loc='lower right')
    ax[1].legend([plt.Line2D([], [], color=INK, ls=l) for l in ('-', '--')], ['Bohm', 'gyro-Bohm'],
                 loc='center right', bbox_to_anchor=(1.0, 0.55))
    panel(ax[0], 'a')
    panel(ax[1], 'b')
    save(fig, 'fig6_pulsed_radial')


def main():
    global OUT
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', default=FIGURES)
    OUT = ap.parse_args().out
    for draw in (cross_sections, margins, wang, gain, kinetic, pulsed_radial):
        draw()


if __name__ == '__main__':
    main()
