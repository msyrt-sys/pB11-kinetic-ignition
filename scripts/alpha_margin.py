#!/usr/bin/env python3
"""
alpha_margin.py — thermal margin of p-11B with the fusion-born alphas
(src/alpha_balance.py), maximized over T_i and f_B.

Levels, each including the previous one
  fuel       pure fuel, cold-ion partition of the alpha energy (power_balance)
  partition  energy partition from the slowing-down distribution
  charge     charge of the alphas above 1.5 T_i in n_e and Z_eff
  exhaust    steady burn with cold neutral fuel: the exhausted alphas and electrons carry
             their heat out; the quantity maximized is M_x = P_F/(P_B + P_x) instead of M
  exhaust_alphas   the same without the electrons (the fuel nuclei bring the charge that the
             alphas carry away, so that no electrons are replaced)

Outputs (figures/)
  alpha_margin.csv            levels for three cross sections, n_i = 1e14 ... 1e24 cm^-3
  alpha_margin_checks.csv     n_i = 1e14 cm^-3, level 'charge': lower edge of the alpha
                              population, birth spectrum, nuclear scattering (without it, and with
                              the nuclear part of the cross section times 0.5 or 2), alpha grid;
                              thermal ash, impurities, synchrotron loss; steady burn (M_x)
                              with a synchrotron loss, and with 1.6 times the fusion rate;
                              the favorable changes of Sec. IV combined (M, M_x). The
                              collision operator is applied at T_i and f_B of the
                              reference maximum. Last three rows: M_x at 1e24 cm^-3 without
                              replacement of electrons, electron-ion Coulomb logarithm
                              smaller by 1
  alpha_margin_required.csv   factor on the fusion power, and factor on the ion-electron
                              exchange, at which M ('charge') and M_x ('exhaust') reach 1,
                              n_i = 1e14 cm^-3; density at which the TB margin reaches 1, and
                              at which M_x reaches 1 with 1.6 times the fusion rate;
                              n_i tau_E for G = 1 and for half of the largest gain; largest
                              ratio of the ash and energy confinement times that allows G = 1; both
                              limits for G = 1 also with the favorable changes of Sec. IV combined;
                              field with the pressure of the plasma and emitted synchrotron power
  alpha_margin_boron.csv      steady burn: boron temperature from its own energy balance, and
                              M_x with it, for two divisions of the external heating
  alpha_margin_gain.csv       steady burn with an energy confinement time: largest gain
                              G = P_F/P_ext against n_i tau_E, n_i = 1e14 cm^-3, for ash that is
                              removed at once or confined for 0.1 or 1 times tau_E
  alpha_margin_ash.csv        largest gain over n_i tau_E against tau_ash/tau_E
  alpha_margin_recovery.csv   electrons held below their self-consistent temperature: smallest
                              fraction eta of the withdrawn heat that must return to the ions
                              (G = inf), and largest gain for smaller fractions
  alpha_margin_share.csv      share of Q that the alphas give to the electrons at the maximum of M
                              ('charge'): Eq. (4); without nuclear scattering, for cold ions, one birth
                              energy Q/3, and then with the finite ion temperature, the kinetic energy of
                              the reacting nuclei, and the spread of the birth energies (contributions
                              averaged over all orders); with nuclear scattering
  alpha_margin_curves.csv     M ('charge') and M_x ('exhaust') versus T_i at the f_B of the peak

Usage: python alpha_margin.py [--jobs N]     (several minutes with 10 processes)
"""
import argparse
import csv
import itertools
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.optimize import brentq

_THIS = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.normpath(os.path.join(_THIS, '..', 'src')), _THIS]

import alpha_balance as ab                       # noqa: E402
import brems_crosscheck as bx                    # noqa: E402
import kinetic_model as km                       # noqa: E402
import margin_ledger as ml                       # noqa: E402
import power_balance as pb                       # noqa: E402
from constants import Q_pB11_keV, amu_g, keV_to_erg, m_alpha_g, m_B_g, m_p_g     # noqa: E402

LEVELS = {'partition': dict(charge=False), 'charge': dict(), 'exhaust': dict(exhaust=True),
          'exhaust_alphas': dict(exhaust='alphas')}
GOAL = {'charge': 'M', 'exhaust': 'M_x'}
ASH = (0.01, 0.03, 0.1, 0.3, 1.0, 3.0)                           # tau_ash/tau_E
COLUMNS = ('M', 'M_x', 'T_i', 'f_B', 'T_e', 'f_ae', 'n_alpha_over_ni', 'n_alpha_over_ne', 'slowing_time',
           'P_F', 'P_B', 'P_ie', 'P_ae', 'P_xe', 'P_xa')
# changes that raise the margins: stronger 0.6 MeV resonance, weaker exchange, radiation formula
# of Rider, one birth energy for all alphas, largest kinetic factor for this spectrum (kinetic_factor.py)
FAVORABLE = dict(resonance=0.1, kappa=0.95, brems=bx.p_rider, shape='mono', K=1.008)
CHECKS = (
    ('reference', {}),
    *((f'lower edge {c} T_i', dict(cut=c)) for c in (1.0, 2.0, 3.0)),
    *((f'steady burn, lower edge {c} T_i', dict(exhaust=True, cut=c)) for c in (1.0, 3.0)),
    ('one birth energy (Q + E_cm)/3', dict(shape='mono')),
    ('no nuclear p-alpha scattering', dict(nuclear=False)),
    *((f'{k}nuclear p-alpha cross section times {s}', dict(o, nuclear=s))
      for k, o in (('', {}), ('steady burn, ', dict(exhaust=True))) for s in (0.5, 2.0)),
    ('collision operator for nuclear p-alpha scattering', dict(nuclear='boltzmann')),
    ('steady burn, collision operator for nuclear p-alpha scattering', dict(exhaust=True, nuclear='boltzmann')),
    ('alpha grid 800 cells', dict(n=800)),
    ('thermal ash 1% of the fuel ions', dict(extra=((0.01, 2, m_alpha_g),))),
    ('thermal ash 5% of the fuel ions', dict(extra=((0.05, 2, m_alpha_g),))),
    ('C6+ 1% of the fuel ions', dict(extra=((0.01, 6, pb.IMPURITY_MASS_U[6] * amu_g),))),
    ('Fe26+ 0.1% of the fuel ions', dict(extra=((0.001, 26, pb.IMPURITY_MASS_U[26] * amu_g),))),
    ('synchrotron loss 10% of P_B', dict(sync=0.1)),
    ('steady burn, synchrotron loss 50% of P_B', dict(exhaust=True, sync=0.5)),
    ('steady burn, fusion rate times 1.6', dict(exhaust=True, K=1.6)),
    ('combined favorable changes', FAVORABLE),
    ('steady burn, combined favorable changes', dict(FAVORABLE, exhaust=True)),
    ('steady burn, no electrons replaced, combined favorable changes', dict(FAVORABLE, exhaust='alphas')))


def prepared(xs, options):
    """Options of alpha_balance: a change of the 0.6 MeV resonance becomes a factor on the fusion rate at 300 keV."""
    options = dict(options)
    if resonance := options.pop('resonance', 0.0):
        factor = ml.reactivity(300.0, dict(ml.REFERENCE, xs=xs, resonance=resonance)) / float(pb.reactivity(300.0, xs))
        options['K'] = options.get('K', 1.0) * factor
    return options


def run(job):
    xs, n_i, level, options = job
    if level == 'fuel':
        p = ml.peak(dict(ml.REFERENCE, xs=xs, n_i=n_i))
        b = pb.thermal_balance((1 - p['f_B']) * n_i, p['f_B'] * n_i, p['T_i'], xs)
        return dict(b, f_B=p['f_B'], M_x=b['M'], P_ae=b['f_ae'] * b['P_F'], P_xe=0.0, P_xa=0.0,
                    n_alpha_over_ni=0.0, n_alpha_over_ne=0.0, slowing_time=float('nan'))
    options = prepared(xs, dict(LEVELS[level], **options))
    if at := options.pop('at', None):
        T_i, f_B = at
        b = ab.balance((1.0 - f_B) * n_i, f_B * n_i, T_i, xs, **options)
    else:
        b = ab.peak(xs, n_i, **options)
    return {k: float(b[k]) for k in COLUMNS}


def share(job):
    """Share of Q that the alphas give to the electrons in the plasma of the balance b at 1e14 cm^-3, and
    the contributions to it: ion temperature, kinetic energy of the reacting nuclei (with the broadening of
    the birth energies by the thermal motion of the pairs), spread of the birth energies (two groups with
    their assumed widths). The Coulomb logarithms, R(T_e), and the lower edge of the distribution stay fixed."""
    xs, b = job
    T_i, T_e, E_cm = b['T_i'], b['T_e'], ab.reaction_energy(b['T_i'], xs)
    n_p, n_B = (1.0 - b['f_B']) * 1e14, b['f_B'] * 1e14
    logs, R_e = km.coulomb_logs(n_p, n_B, T_i, T_e), float(pb.relativistic_R(T_e))

    def f(warm, kinetic, spread, nuclear=False):                 # cold: 1 keV for the ions, 0.5 keV for the pairs
        a = km.alpha_population(n_p, n_B, T_i if warm else 1.0, T_e, E_cm if kinetic else 0.0, logs, R_e,
                                nuclear=nuclear, shape='two' if spread else 'mono',
                                E_cut=km.E_CUT_OVER_TI * T_i, n=1600, T_pair=T_i if kinetic else 0.5,
                                n_e=n_p + 5.0 * n_B + 2e14 * b['n_alpha_over_ni'])
        return 3.0 * a['to_e'] / Q_pB11_keV
    s = {c: f(*c) for c in itertools.product((False, True), repeat=3)}
    part = np.zeros(3)
    for order in itertools.permutations(range(3)):
        c = [False] * 3
        for k in order:
            before = s[tuple(c)]
            c[k] = True
            part[k] += (s[tuple(c)] - before) / 6.0
    fuel = pb.mixture(n_p, n_B)
    return [('Eq. (4)', float(pb.alpha_electron_share(fuel, pb.electron_density(fuel), T_e))),
            ('cold ions, one birth energy Q/3', s[False, False, False]),
            ('  contribution of the ion temperature', part[0]), ('  contribution of the kinetic energy of the nuclei', part[1]),
            ('  contribution of the spread of the birth energies', part[2]), ('all three', s[True, True, True]),
            ('and nuclear scattering', f(True, True, True, True))]


def required(job):
    """Factor on the fusion power (K) or on the exchange (kappa) that brings the best margin to 1."""
    xs, level, name, lo, hi = job
    x = brentq(lambda x: run((xs, 1e14, level, {name: x}))[GOAL.get(level, 'M_x')] - 1.0, lo, hi, xtol=1e-4)
    return x, run((xs, 1e14, level, {name: x}))


def boron(job):
    """T_B - T_p and M_x with that boron temperature: P_ie and <sigma v> at their two-temperature values."""
    xs, share = job
    b = ab.peak(xs, exhaust=True)
    dT, C_Be = ab.boron_temperature(b, share=share)
    T_eff = b['T_i'] + dT * m_p_g / (m_p_g + m_B_g)
    K = float(pb.P_fusion(1.0, 1.0, T_eff, xs) / pb.P_fusion(1.0, 1.0, b['T_i'], xs))
    c = ab.balance((1 - b['f_B']) * 1e14, b['f_B'] * 1e14, b['T_i'], xs, exhaust=True, K=K,
                   kappa=1.0 + C_Be * dT / b['P_ie'])
    return b['T_i'], dT, b['M_x'], c['M_x']


def threshold(job):
    """Density at which the largest M or M_x reaches 1."""
    xs, level, options, lo, hi = job
    return 10.0**brentq(lambda x: run((xs, 10.0**x, level, options))[GOAL[level]] - 1.0, lo, hi, xtol=1e-3)


def gain(job, options={}):
    """Steady burn at the largest gain for n_i tau_E = n_tau (cm^-3 s) and tau_ash = ratio * tau_E."""
    xs, ratio, n_tau = job
    b = ab.peak(xs, 1e14, exhaust=True, tau_E=n_tau / 1e14, tau_ash=ratio * n_tau / 1e14 if ratio else 0.0,
                **prepared(xs, options))
    return dict(b, G=b['M_x'] / (1.0 - b['M_x']))


def gain_threshold(job):
    """n_i tau_E at which the largest gain is G."""
    xs, G, options = job
    return 10.0**brentq(lambda x: gain((xs, 0.0, 10.0**x), options)['G'] - G, 14.0, 18.0, xtol=1e-3)


def ash_gain(job):
    return ab.gain_with_ash(*job)


def ash_threshold(job):
    """tau_ash/tau_E at which the largest gain is 1."""
    xs, options = job
    options = prepared(xs, options)
    return 10.0**brentq(lambda x: ab.gain_with_ash(xs, 10.0**x, **options)['G'] - 1.0, -2.0, -0.5, xtol=1e-3)


def synchrotron(xs):
    """Steady burn: field B (T) with B^2/8 pi equal to the thermal pressure, and the synchrotron
    power that the electrons emit in it, divided by P_B."""
    b = ab.peak(xs, exhaust=True)
    n_e = 1e14 * (1.0 + 4.0 * b['f_B'] + 2.0 * b['n_alpha_over_ni'])
    B = np.sqrt(8.0 * np.pi * (1e14 * b['T_i'] + n_e * b['T_e']) * keV_to_erg)
    return B / 1e4, float(pb.P_synchrotron(n_e, b['T_e'], B)) / b['P_B']


def recover(job):
    xs, level, eta = job
    return ab.recovery(xs, eta=eta, **LEVELS[level])


def curve(job):
    xs, level, f_B, T_i = job
    b = ab.balance((1 - f_B) * 1e14, f_B * 1e14, T_i, xs, **LEVELS[level])
    return [b[k] for k in ('T_e', 'M', 'M_x', 'n_alpha_over_ni')]


def write(path, header, rows):
    with open(path, 'w', newline='', encoding='utf-8') as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)
    print(f'  -> {path}')


def fmt(b):
    return [f'{b[k]:.6g}' for k in COLUMNS]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', default=ml.FIGURES)
    ap.add_argument('--jobs', type=int, default=max(1, (os.cpu_count() or 2) - 2))
    a = ap.parse_args()
    with ProcessPoolExecutor(a.jobs) as ex:
        jobs = [(xs, n, lv, {}) for n in (1e14, 1e16, 1e18, 1e20, 1e22, 1e24) for xs in ml.XS
                for lv in ('fuel', *LEVELS)]
        res = {}
        for (xs, n, lv, _), b in zip(jobs, ex.map(run, jobs)):
            res[xs, n, lv] = b
            print(f"  n_i {n:.0e} {xs:<5} {lv:<10} M {b['M']:.4f} M_x {b['M_x']:.4f} T_i {b['T_i']:.1f} "
                  f"f_B {b['f_B']:.4f} T_e {b['T_e']:.1f} f_ae {b['f_ae']:.4f} n_a/n_i {b['n_alpha_over_ni']:.4f}")
        write(os.path.join(a.out, 'alpha_margin.csv'), ['cross_section', 'n_i_cm3', 'level', *COLUMNS],
              [[xs, f'{n:.0e}', lv, *fmt(b)] for (xs, n, lv), b in res.items()])

        def fixed(xs, o):
            if o.get('nuclear') != 'boltzmann':
                return o
            r = res[xs, 1e14, 'exhaust' if o.get('exhaust') else 'charge']
            return dict(o, at=(r['T_i'], r['f_B']))
        jobs = [(xs, name, fixed(xs, o)) for xs in ml.XS for name, o in CHECKS]
        rows = []
        for (xs, name, _), b in zip(jobs, ex.map(run, [(xs, 1e14, 'charge', o) for xs, _, o in jobs])):
            goal, level = ('M', 'charge') if 'steady' not in name else ('M_x', 'exhaust_alphas' if 'no electrons' in name else 'exhaust')
            rel = 100 * (b[goal] / res[xs, 1e14, level][goal] - 1)
            rows.append([xs, name, f'{rel:.2f}', *fmt(b)])
            print(f"  {xs:<5} {name:<62} {goal} {b[goal]:.4f} ({rel:+.2f}%)")
        name = 'no electrons replaced, n_i = 1e24 cm^-3, Coulomb logarithm smaller by 1'
        for xs, b in zip(ml.XS, ex.map(run, [(xs, 1e24, 'exhaust_alphas', dict(dlnL=-1.0)) for xs in ml.XS])):
            rel = 100 * (b['M_x'] / res[xs, 1e24, 'exhaust_alphas']['M_x'] - 1)
            rows.append([xs, name, f'{rel:.2f}', *fmt(b)])
            print(f"  {xs:<5} {name} M_x {b['M_x']:.4f} ({rel:+.2f}%)")
        write(os.path.join(a.out, 'alpha_margin_checks.csv'), ['cross_section', 'case', 'change_percent', *COLUMNS],
              rows)

        what = {'K': 'fusion power', 'kappa': 'ion-electron exchange'}
        jobs = [(xs, lv, *q) for q in (('K', 1.0, 3.0), ('kappa', 0.05, 1.0)) for xs in ml.XS
                for lv in (*GOAL, 'exhaust_alphas') if q[0] == 'K' or lv in GOAL]
        required_rows = []
        for (xs, lv, name, *_), (x, b) in zip(jobs, ex.map(required, jobs)):
            required_rows.append([xs, lv, what[name], f'{x:.4f}',
                                  *(f'{b[k]:.5g}' for k in ('M', 'M_x', 'T_i', 'f_B', 'T_e', 'n_alpha_over_ni'))])
            print(f"  {xs:<5} {lv:<14} = 1 needs {x:.3f} times the {what[name]} (M {b['M']:.3f} at "
                  f"T_i {b['T_i']:.0f} keV)")

        def note(xs, level, quantity, value):
            required_rows.append([xs, level, quantity, f'{value:.3g}', *[''] * 6])
            print(f'  {xs:<5} {level:<8} {quantity}: {value:.3g}')
        jobs = [('TB', 'charge', {}, 18.0, 20.0)] + [(xs, 'exhaust', dict(K=1.6), 19.0, 23.0) for xs in ('wang', 'NS')]
        for (xs, lv, o, *_), n in zip(jobs, ex.map(threshold, jobs)):
            note(xs, lv, 'density (cm^-3)' + (', fusion rate times 1.6' if o else ''), n)

        jobs = [(xs, r, n_tau) for xs in ml.XS for r, x in ((0.0, 18.0), (0.1, 17.0), (1.0, 17.0))
                for n_tau in (*np.logspace(14.0, x, round(8 * (x - 14.0)) + 1), *([np.inf] if r == 0.0 else []))]
        G = dict(zip(jobs, ex.map(gain, jobs)))
        write(os.path.join(a.out, 'alpha_margin_gain.csv'),
              ['cross_section', 'tau_ash_over_tau_E', 'n_tau_cm3_s', 'G', 'M_x', 'M', 'Ti_keV', 'f_B', 'Te_keV',
               'n_ash_over_ni', 'W_over_PF_s'],
              [[xs, f'{r:g}', f'{x:.4e}', *(f'{b[k]:.5g}' for k in ('G', 'M_x', 'M', 'T_i', 'f_B', 'T_e', 'n_ash_over_ni')),
                f"{b['W'] / b['P_F']:.4g}"] for (xs, r, x), b in G.items()])
        favorable = 'G = 1, combined favorable changes'
        jobs = [(xs, name, g, o) for xs in ml.XS
                for name, g, o in (('G = 1', 1.0, {}), ('half of the largest G', 0.5 * G[xs, 0.0, np.inf]['G'], {}),
                                   (favorable, 1.0, FAVORABLE))]
        for (xs, name, *_), x in zip(jobs, ex.map(gain_threshold, [(xs, g, o) for xs, _, g, o in jobs])):
            note(xs, 'exhaust', f'n_i tau_E (cm^-3 s), {name}', x)
        jobs = [(xs, name, o) for xs in ml.XS for name, o in (('G = 1', {}), (favorable, FAVORABLE))]
        for (xs, name, _), x in zip(jobs, ex.map(ash_threshold, [(xs, o) for xs, _, o in jobs])):
            note(xs, 'exhaust', f'tau_ash/tau_E, {name}', x)
        for xs, (B, P) in zip(ml.XS, ex.map(synchrotron, ml.XS)):
            note(xs, 'exhaust', 'field (T) with the pressure of the plasma', B)
            note(xs, 'exhaust', 'synchrotron emission in this field / P_B', P)
        write(os.path.join(a.out, 'alpha_margin_required.csv'),
              ['cross_section', 'level', 'quantity', 'value', 'M', 'M_x', 'Ti_keV', 'f_B', 'Te_keV',
               'n_alpha_over_ni'], required_rows)

        jobs = [(xs, r) for xs in ml.XS for r in ASH]
        rows = [[xs, r, *(f'{b[k]:.5g}' for k in ('G', 'n_tau', 'n_ash_over_ni', 'M', 'T_i', 'f_B', 'T_e'))]
                for (xs, r), b in zip(jobs, ex.map(ash_gain, jobs))]
        for r in rows:
            print(f'  {r[0]:<5} tau_ash = {r[1]:<4} tau_E: largest G {r[2]} at n_i tau_E = {r[3]}, ash {r[4]} n_i')
        write(os.path.join(a.out, 'alpha_margin_ash.csv'),
              ['cross_section', 'tau_ash_over_tau_E', 'G', 'n_tau_cm3_s', 'n_ash_over_ni', 'M', 'Ti_keV', 'f_B',
               'Te_keV'], rows)

        jobs, rows = [(xs, s) for xs in ml.XS for s in (None, 0.0)], []
        for (xs, s), r in zip(jobs, ex.map(boron, jobs)):
            rows.append([xs, 'protons' if s == 0.0 else 'by number', f'{r[0]:.1f}', f'{r[1]:.2f}', f'{r[2]:.5f}',
                         f'{r[3]:.5f}'])
            print(f'  {xs:<5} external heating {rows[-1][1]:<9} T_B - T_p {r[1]:+.2f} keV, M_x {r[2]:.4f} -> {r[3]:.4f}')
        write(os.path.join(a.out, 'alpha_margin_boron.csv'),
              ['cross_section', 'external_heating', 'Ti_keV', 'TB_minus_Tp_keV', 'M_x_one_temperature', 'M_x'], rows)

        jobs, rows = [(xs, 'exhaust', eta) for xs in ml.XS for eta in (0.7, 0.8, 0.85, 0.9, None)], []
        for (xs, _, eta), b in zip(jobs, ex.map(recover, jobs)):
            rows.append([xs, f"{b['eta_min'] if eta is None else eta:.5g}", 'inf' if eta is None else f"{b['G']:.4g}",
                         *(f'{b[k]:.5g}' for k in ('T_i', 'f_B', 'T_e', 'M')), f"{b['X'] / b['P_F']:.4g}"])
            print(f'  {xs:<5} returned fraction {rows[-1][1]}: G = {rows[-1][2]} at T_i {rows[-1][3]}, '
                  f'T_e {rows[-1][5]} keV, X/P_F {rows[-1][7]}')
        write(os.path.join(a.out, 'alpha_margin_recovery.csv'),
              ['cross_section', 'eta', 'G', 'Ti_keV', 'f_B', 'Te_keV', 'M', 'X_over_PF'], rows)

        jobs = [(xs, res[xs, 1e14, 'charge']) for xs in ml.XS]
        rows = [[xs, k, f'{v:.4f}'] for (xs, _), s in zip(jobs, ex.map(share, jobs)) for k, v in s]
        write(os.path.join(a.out, 'alpha_margin_share.csv'), ['cross_section', 'case', 'share_of_Q'], rows)

        jobs = [(xs, lv, round(res[xs, 1e14, lv]['f_B'], 4), float(T)) for xs in ml.XS for lv in GOAL
                for T in np.arange(100.0, 701.0, 10.0)]
        rows = [[xs, lv, f, f'{T:.0f}', *(f'{v:.6g}' for v in b)]
                for (xs, lv, f, T), b in zip(jobs, ex.map(curve, jobs, chunksize=8))]
        write(os.path.join(a.out, 'alpha_margin_curves.csv'),
              ['cross_section', 'level', 'f_B', 'Ti_keV', 'Te_keV', 'M', 'M_x', 'n_alpha_over_ni'], rows)


if __name__ == '__main__':
    main()
