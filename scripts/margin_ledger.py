#!/usr/bin/env python3
"""
margin_ledger.py — thermal-margin ledger for p-11B.

Why do published thermal fusion-to-bremsstrahlung peaks differ for the SAME
cross section?  This script implements a 0-D thermal model in which every
modeling choice that enters the electron power balance is an independent
switch, reproduces a published result (Wang et al., Nucl. Fusion 67, 016026
(2027), Fig. 9) and our own
earlier implementation, and attributes the difference between any two
configurations to the individual choices with an order-independent (Shapley)
decomposition of ln(peak P_fus/P_brem).

Model (Maxwellian ions at T_i; electrons at a self-consistent T_e):
    P_ie(T_i, T_e) + f_ae(T_e) * P_fus(T_i) = P_brem(T_e)
    margin(T_i) = P_fus(T_i) / P_brem(T_e)

Switches
  brems    'rider'    : Rider / Wang Eq.(10),
                        5.172e-31 W cm^3 sqrt(T_e[keV]) {Z_eff[1+0.7936x+1.874x^2] + (3/sqrt2) x}
             'svensson' : NRL 5.34e-31 W cm^3 sqrt(T_e[keV]) x Svensson relativistic factor
                        (Putvinski 2019 Eq. 7; src/power_balance.P_bremsstrahlung)
  ei_norm  1.0 : Braginskii / NRL energy exchange, Q_e = 3 (m_e/m_i)(n_e/tau_e)(T_i - T_e)
           0.5 : half of that (normalization of src/power_balance.P_ion_electron_transfer
                 in releases up to v2.2)
  lnL      float, or 'nrl' : NRL e-i Coulomb logarithm 24 - ln(sqrt(n_e)/T_e[eV])
  rel_R    bool : Putvinski Eq.(10) relativistic enhancement R(x) of the e-i rate
  alpha_e  'none'      : all fusion energy to ions (Wang et al. arXiv:2601.00241v1)
           float       : fixed fraction of fusion power to electrons (Wang et al. 2027
                         Eq. 11: 0.05, after Chirkov & Kazakov 2023)
           'empirical' : f_ae = 0.15 sqrt(150/T_e) (src/power_balance, capped at 0.5)
           'stix'      : classical slowing-down partition of a Q/3 = 2.894 MeV alpha
  f_B      boron ion fraction n_B/(n_p+n_B); Wang's n_p/n_e = 1/2, n_B/n_e = 1/10 is f_B = 1/6;
           'opt' maximizes the peak over f_B in [0.05, 0.30]
  Y_keV    energy per reaction (Wang 8700, repo 8681)
  xs       'wang' | 'TB' | 'NS' ; xs_res: fractional change of the 0.6 MeV resonance
           (Wang's +-10% construction: cubic ramps over 0.4-0.6-0.8 MeV)
  no47     bool : drop the 4.7 MeV resonance term of the Wang S-factor

The ion density is fixed at n_i = 1e14 cm^-3 (the paper's reference); the
margin is density-independent except through lnL = 'nrl'.

Usage
  python margin_ledger.py --task all
Outputs (figures/): ledger_reproduction.csv, ledger_shapley.csv,
  ledger_corrected.csv, ledger_waterfall.png/.pdf
"""
import argparse
import csv
import itertools
import math
import os
import sys

import numpy as np
from scipy.optimize import brentq, minimize_scalar

_THIS = os.path.dirname(os.path.abspath(__file__))
_SRC = os.path.normpath(os.path.join(_THIS, '..', 'src'))
sys.path.insert(0, _SRC)

import cross_sections as cs                      # noqa: E402
import power_balance as pb                       # noqa: E402
from collision_operators import m_p_g, m_B_g, m_e_g, e_esu  # noqa: E402

KEV_ERG = 1.602176634e-9
ME_C2_KEV = 510.99895
N_I = 1.0e14                       # cm^-3, reference ion density
E_ALPHA_KEV = 8681.0 / 3.0         # mean alpha birth energy (Q/3)
A_P, A_B, A_ALPHA = 1.00728, 11.00930, 4.00151

# Wang et al., Nucl. Fusion 67, 016026 (2027), Eqs. (8)-(13): Rider bremsstrahlung (Eq. 10),
# 5% of the fusion power to electrons (Eq. 11), Braginskii exchange (Eq. 12, Coulomb log
# not stated), P_alpha,e + P_ie = P_brem (Eq. 13); n_p/n_e = 1/2, n_B/n_e = 1/10, Y = 8.7 MeV.
WANG = dict(brems='rider', ei_norm=1.0, lnL=None, rel_R=False, alpha_e=0.05,
            f_B=1.0 / 6.0, Y_keV=8700.0, xs='wang', xs_res=0.0, no47=False)


# ------------------------------------------------------------------
# reactivity (repo integrator) with optional 0.6 MeV resonance scaling
# ------------------------------------------------------------------
def _cubic(t):
    t = np.clip(t, 0.0, 1.0)
    return 3 * t**2 - 2 * t**3


def _resonance_weight(E_keV):
    """Wang 2026 Eq.(7) construction: 0 below 0.4 MeV, ramps to 1 at 0.6 MeV,
    back to 0 at 0.8 MeV."""
    up = _cubic((E_keV - 400.0) / 200.0)
    down = 1.0 - _cubic((E_keV - 600.0) / 200.0)
    return np.where(E_keV < 600.0, up, down)


_SV_CACHE = {}


def _sigma_wang_no47(E_cm_keV):
    """Wang S-factor without its 4.7 MeV resonance term (segment 3 only)."""
    E = np.atleast_1d(E_cm_keV).astype(float)
    sig = cs.sigma_wang(E)
    m = (E > cs.W_E2) & (E <= cs.W_E3)
    dS = cs.W_A[4] / ((E[m] - cs.W_E[4]) ** 2 + cs.W_dE[4] ** 2)
    sig[m] -= dS / (E[m] / 1000.0) * np.exp(-np.sqrt(cs.E_G_keV / E[m]))
    return sig


def reactivity(T_keV, xs='wang', xs_res=0.0, no47=False):
    key = (round(float(T_keV), 6), xs, round(xs_res, 6), bool(no47))
    if key in _SV_CACHE:
        return _SV_CACHE[key]
    base = {'wang': cs.sigma_wang, 'TB': cs.sigma_TB, 'NS': cs.sigma_NS}[xs]
    if no47:
        if xs != 'wang':
            raise ValueError('no47 applies to the Wang parameterization only')
        base = _sigma_wang_no47
    old = cs.sigma_fusion
    cs.sigma_fusion = (lambda E: base(E) * (1.0 + xs_res * _resonance_weight(np.asarray(E))))
    try:
        sv = float(cs.sigma_v_TB_numerical(T_keV)[0])
    finally:
        cs.sigma_fusion = old
    _SV_CACHE[key] = sv
    return sv


# ------------------------------------------------------------------
# model pieces (all W/cm^3)
# ------------------------------------------------------------------
def densities(f_B):
    n_p, n_B = (1.0 - f_B) * N_I, f_B * N_I
    n_e = n_p + 5.0 * n_B
    z_eff = (n_p + 25.0 * n_B) / n_e
    return n_p, n_B, n_e, z_eff


def p_brem(cfg, n_e, z_eff, Te):
    if cfg['brems'] == 'rider':
        x = Te / ME_C2_KEV
        return 5.172e-31 * n_e**2 * math.sqrt(Te) * (
            z_eff * (1 + 0.7936 * x + 1.874 * x * x) + 3.0 / math.sqrt(2.0) * x)
    return float(pb.P_bremsstrahlung(n_e, Te, z_eff))


def coulomb_log(cfg, n_e, Te):
    if cfg['lnL'] == 'nrl':
        return 24.0 - math.log(math.sqrt(n_e) / (Te * 1e3))
    return float(cfg['lnL'])


def p_ie(cfg, n_p, n_B, n_e, Ti, Te):
    """Electron-ion energy exchange into electrons (NRL/Spitzer two-temperature
    form x ei_norm x optional relativistic R)."""
    lnL = coulomb_log(cfg, n_e, Te)
    te, ti = Te * KEV_ERG, Ti * KEV_ERG
    pref = 8.0 * math.sqrt(2.0 * math.pi) / 3.0 * e_esu**4 * lnL
    nu = 0.0
    for n_i, Z, m_i in ((n_p, 1, m_p_g), (n_B, 5, m_B_g)):
        nu += pref * Z**2 * n_i / (m_e_g * m_i * (te / m_e_g + ti / m_i) ** 1.5)
    P = 1.5 * n_e * nu * (ti - te) * cfg['ei_norm'] / 1e7
    if cfg['rel_R']:
        P *= pb.relativistic_R_factor(Te)
    return P


def alpha_e_fraction(cfg, n_p, n_B, n_e, Te):
    mode = cfg['alpha_e']
    if isinstance(mode, (int, float)) and not isinstance(mode, bool):
        return float(mode)
    if mode == 'none':
        return 0.0
    if mode == 'empirical':
        return min(0.15 * (150.0 / max(Te, 50.0)) ** 0.5, 0.5)
    # Stix: E_c = 14.8 A_alpha T_e [sum_j n_j Z_j^2 / (n_e A_j)]^(2/3)
    s = (n_p * 1.0 / A_P + n_B * 25.0 / A_B) / n_e
    Ec = 14.8 * A_ALPHA * Te * s ** (2.0 / 3.0)
    x = E_ALPHA_KEV / Ec
    u = np.linspace(0.0, x, 2001)
    f_ion = np.trapezoid(1.0 / (1.0 + u**1.5), u) / x
    return 1.0 - f_ion


def p_fus(cfg, n_p, n_B, Ti):
    return (n_p * n_B * reactivity(Ti, cfg['xs'], cfg['xs_res'], cfg.get('no47', False))
            * cfg['Y_keV'] * KEV_ERG / 1e7)


def solve_Te(cfg, Ti, f_B):
    n_p, n_B, n_e, z_eff = densities(f_B)
    Pf = p_fus(cfg, n_p, n_B, Ti)

    def resid(Te):
        return (p_ie(cfg, n_p, n_B, n_e, Ti, Te)
                + alpha_e_fraction(cfg, n_p, n_B, n_e, Te) * Pf
                - p_brem(cfg, n_e, z_eff, Te))
    # T_e <= T_i unless alpha heating of electrons alone outweighs bremsstrahlung;
    # the Svensson fit is not valid (turns negative) far above T_e ~ 1 MeV.
    hi = Ti
    if resid(hi) > 0.0:
        hi = 1.5 * Ti
    return brentq(resid, 1.0, hi, xtol=1e-6)


def margin(cfg, Ti, f_B):
    n_p, n_B, n_e, z_eff = densities(f_B)
    Te = solve_Te(cfg, Ti, f_B)
    return p_fus(cfg, n_p, n_B, Ti) / p_brem(cfg, n_e, z_eff, Te), Te


def peak(cfg):
    """Maximum of margin over T_i (and over f_B when cfg['f_B'] == 'opt')."""
    def best_T(fb):
        T = np.arange(100.0, 702.0, 10.0)
        m = np.array([margin(cfg, t, fb)[0] for t in T])
        i = int(np.argmax(m))
        lo, hi = T[max(i - 1, 0)], T[min(i + 1, len(T) - 1)]
        r = minimize_scalar(lambda t: -margin(cfg, t, fb)[0], bounds=(lo, hi),
                            method='bounded', options={'xatol': 0.05})
        return -r.fun, r.x
    if cfg['f_B'] == 'opt':
        r = minimize_scalar(lambda fb: -best_T(fb)[0], bounds=(0.05, 0.30),
                            method='bounded', options={'xatol': 1e-4})
        fb = r.x
    else:
        fb = cfg['f_B']
    m, Ti = best_T(fb)
    Te = margin(cfg, Ti, fb)[1]
    return dict(peak=m, Ti=Ti, Te=Te, f_B=fb)


def window(cfg, f_B, T=np.arange(100.0, 702.0, 2.0)):
    """T_i interval where margin > 1 (linear interpolation of crossings)."""
    m = np.array([margin(cfg, t, f_B)[0] for t in T]) - 1.0
    idx = np.where(np.diff(np.sign(m)) != 0)[0]
    xs = [T[i] - m[i] * (T[i + 1] - T[i]) / (m[i + 1] - m[i]) for i in idx]
    return xs


# ------------------------------------------------------------------
# Shapley attribution of ln(peak) between two configurations
# ------------------------------------------------------------------
def shapley(cfg_a, cfg_b, factors):
    """factors: dict name -> list of cfg keys switched together.
    Returns {name: contribution to ln(peak_b) - ln(peak_a)}."""
    names = list(factors)
    memo = {}

    def value(subset):
        key = frozenset(subset)
        if key not in memo:
            cfg = dict(cfg_a)
            for n in subset:
                for k in factors[n]:
                    cfg[k] = cfg_b[k]
            memo[key] = math.log(peak(cfg)['peak'])
        return memo[key]

    phi = {n: 0.0 for n in names}
    perms = list(itertools.permutations(names))
    for p in perms:
        s = []
        for n in p:
            before = value(s)
            s = s + [n]
            phi[n] += value(s) - before
    return {n: v / len(perms) for n, v in phi.items()}, value([]), value(names)


def _w(path, hdr, rows):
    with open(path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(hdr)
        w.writerows(rows)


# ------------------------------------------------------------------
# tasks
# ------------------------------------------------------------------
# Wang et al. 2027 Fig. 9 (red curve, original cross section), digitized from the
# published (CC-BY) figure rendered at 5x; axis calibrated on the tick labels
# (1 px = 0.0014 in ratio, 0.34 keV in T); curve centre read to ~ +-0.005 in ratio.
WANG_FIG9 = [(120., 0.665), (150., 0.876), (178., 1.001), (200., 1.057), (225., 1.089),
             (250., 1.096), (275., 1.087), (300., 1.067), (325., 1.041), (358., 1.001),
             (400., 0.947), (430., 0.909)]

REPO_V22 = dict(brems='svensson', ei_norm=0.5, lnL=17.0, rel_R=True, alpha_e='empirical',
                f_B='opt', Y_keV=8681.0, xs='wang', xs_res=0.0, no47=False)

CORRECTED = dict(brems='svensson', ei_norm=1.0, lnL='nrl', rel_R=True, alpha_e='stix',
                 f_B='opt', Y_keV=8681.0, xs='wang', xs_res=0.0, no47=False)

WANG_STATED = dict(WANG, lnL='nrl')       # Wang Eqs.(8)-(13) with the standard Coulomb log

FACTORS_WANG = {
    'bremsstrahlung formula (Rider -> NRL x Svensson)': ['brems'],
    'relativistic e-i enhancement R(x)': ['rel_R'],
    'alpha heating of electrons (5% fixed -> Stix)': ['alpha_e'],
    'fuel mix (f_B = 1/6 -> optimum)': ['f_B'],
    'energy per reaction (8.700 -> 8.681 MeV)': ['Y_keV'],
}
FACTORS_REPO = {
    'e-i exchange normalization (half -> Braginskii)': ['ei_norm'],
    'Coulomb logarithm (17 -> NRL)': ['lnL'],
    'alpha heating of electrons (empirical -> Stix)': ['alpha_e'],
}


def task_reproduce(out):
    print('=' * 72)
    print('1) REPRODUCTION — Wang 2027 Fig. 9 vs Wang Eqs.(8)-(13); repo v2.2')
    print('=' * 72)
    fB = 1.0 / 6.0
    n_p, n_B, n_e, z = densities(fB)
    rows = []
    pk = max(WANG_FIG9, key=lambda tr: tr[1])
    print(f'Published Fig. 9 (digitized): peak {pk[1]:.3f} at {pk[0]:.0f} keV')
    print('Wang Eqs.(8)-(13): Rider brems, Braginskii exchange, 5% alpha->e, f_B=1/6, Y=8.7 MeV')
    print(f"{'ei_norm, lnL':>14} | {'peak':>6} | {'Ti_peak':>7} | {'Te/Ti':>5} | window (keV)")
    for k, lnL in ((1.0, 8.0), (1.0, 10.0), (1.0, 12.0), (1.0, 15.0), (1.0, 17.0), (1.0, 20.0),
                   (1.0, 'nrl'), (0.5, 17.0), (0.5, 'nrl')):
        cfg = dict(WANG, lnL=lnL, ei_norm=k)
        p = peak(cfg)
        win = window(cfg, fB)
        lab = (f'{lnL:.1f}' if lnL != 'nrl' else 'NRL') + ('' if k == 1.0 else f' x{k:g}')
        print(f"{lab:>14} | {p['peak']:6.3f} | {p['Ti']:7.0f} | {p['Te']/p['Ti']:5.2f} | "
              + (', '.join(f'{x:.0f}' for x in win) or 'none'))
        rows.append(['wang_eqs', lab, f"{p['peak']:.4f}", f"{p['Ti']:.1f}",
                     f"{p['Te']/p['Ti']:.3f}", ';'.join(f'{x:.1f}' for x in win)])
    p = peak(dict(WANG, lnL='nrl', alpha_e='none'))
    print(f"  (preprint arXiv:2601.00241v1 balance, no alpha->e, NRL lnL: peak {p['peak']:.3f} "
          f"at {p['Ti']:.0f} keV)")
    rows.append(['wang_eqs_preprint_no_alpha_e', 'NRL', f"{p['peak']:.4f}", f"{p['Ti']:.1f}",
                 f"{p['Te']/p['Ti']:.3f}", ''])

    # implied T_e from the published curve (same reactivity, same Rider brems)
    print('\nT_e implied by the published Fig. 9 vs Braginskii balance (T_e/T_i):')
    print(f"{'T_i':>5} | {'Fig.9':>6} | {'implied':>7} | {'lnL=10':>6} | {'lnL=17':>6} | "
          f"{'NRL':>6} | {'NRLx0.5':>7}")
    diag = []
    for T, r in WANG_FIG9:
        Pf = p_fus(WANG, n_p, n_B, T)
        Te_imp = brentq(lambda te: p_brem(WANG, n_e, z, te) - Pf / r, 1.0, T)
        b = [solve_Te(dict(WANG, lnL=L, ei_norm=k), T, fB) / T
             for k, L in ((1.0, 10.0), (1.0, 17.0), (1.0, 'nrl'), (0.5, 'nrl'))]
        print(f"{T:5.0f} | {r:6.3f} | {Te_imp/T:7.3f} | {b[0]:6.3f} | {b[1]:6.3f} | {b[2]:6.3f} | "
              f"{b[3]:7.3f}")
        diag.append([T, r, f'{Te_imp:.2f}', f'{Te_imp/T:.4f}'] + [f'{x:.4f}' for x in b])
    _w(os.path.join(out, 'ledger_wang_fig9_diagnostic.csv'),
       ['Ti_keV', 'fig9_ratio', 'implied_Te_keV', 'implied_Te_over_Ti',
        'braginskii_Te_over_Ti_lnL10', 'lnL17', 'lnL_NRL', 'lnL_NRL_x0.5'], diag)

    def sse(L):
        c = dict(WANG, lnL=L)
        return sum((margin(c, T, fB)[0] - r) ** 2 for T, r in WANG_FIG9)
    fit = minimize_scalar(sse, bounds=(2.0, 40.0), method='bounded')
    rms = math.sqrt(fit.fun / len(WANG_FIG9))
    cfit = dict(WANG, lnL=fit.x)
    print(f"best-fit exchange strength (ei_norm x lnL = {fit.x:.2f}): rms misfit {rms:.3f}")
    print('  fit:', ', '.join(f'{T:.0f}:{margin(cfit, T, fB)[0]:.3f}' for T, _ in WANG_FIG9))
    print('  pub:', ', '.join(f'{T:.0f}:{r:.3f}' for T, r in WANG_FIG9))

    p = peak(REPO_V22)
    print(f"\nRepo v2.2 implementation re-expressed here: peak {p['peak']:.4f} at Ti={p['Ti']:.0f} keV, "
          f"f_B={p['f_B']:.3f}, Te/Ti={p['Te']/p['Ti']:.2f}")
    print('  (bench_thermal_optimum_summary.csv, grid search: 1.01505 at Ti=375, f_B=0.125)')
    rows.append(['repo_v2.2', 'ei_norm=0.5,lnL=17', f"{p['peak']:.4f}", f"{p['Ti']:.1f}",
                 f"{p['Te']/p['Ti']:.3f}", f"f_B={p['f_B']:.4f}"])
    rows.append(['wang_fig9_fit', f'ei_norm*lnL={fit.x:.3f}', '', '', '', f'rms={rms:.4f}'])
    _w(os.path.join(out, 'ledger_reproduction.csv'),
       ['model', 'lnL_or_note', 'peak_margin', 'Ti_peak_keV', 'Te_over_Ti', 'window_or_fB'], rows)


def _ledger(out, name, a, b, factors):
    phi, va, vb = shapley(a, b, factors)
    print(f"  start: {math.exp(va):.4f}")
    rows = [['start', f'{math.exp(va):.4f}', '', '']]
    for n, v in sorted(phi.items(), key=lambda kv: kv[1]):
        print(f"    {n:<52s}: {100*(math.exp(v)-1):+6.2f} %")
        rows.append([n, '', f'{v:.5f}', f'{100*(math.exp(v)-1):.3f}'])
    print(f"  end  : {math.exp(vb):.4f}   (check {math.exp(va + sum(phi.values())):.4f})")
    rows.append(['end', f'{math.exp(vb):.4f}', '', ''])
    _w(os.path.join(out, f'ledger_shapley_{name}.csv'),
       ['step', 'peak_margin', 'dln_peak', 'percent'], rows)
    return phi, va, vb


def task_shapley(out):
    print('\n' + '=' * 72)
    print('2) LEDGERS (order-independent Shapley attribution of ln peak)')
    print('=' * 72)
    print('(a) Wang Eqs.(8)-(13) with NRL lnL  ->  standard-physics model')
    _ledger(out, 'wang', WANG_STATED, CORRECTED, FACTORS_WANG)
    print('(b) repo v2.2 implementation  ->  standard-physics model')
    _ledger(out, 'repo', REPO_V22, CORRECTED, FACTORS_REPO)


def task_corrected(out):
    print('\n' + '=' * 72)
    print('3) STANDARD-PHYSICS MARGINS — three evaluations, 0.6 MeV resonance +-10%, lnL')
    print('=' * 72)
    rows = []
    # (xs, 0.6 MeV resonance change, lnL, alpha->e mode, drop 4.7 MeV resonance)
    cases = [('TB', 0.0, 'nrl', 'stix', False), ('wang', -0.10, 'nrl', 'stix', False),
             ('wang', 0.0, 'nrl', 'stix', False), ('wang', +0.10, 'nrl', 'stix', False),
             ('NS', 0.0, 'nrl', 'stix', False),
             ('wang', 0.0, 15.0, 'stix', False), ('wang', 0.0, 17.0, 'stix', False),
             ('wang', 0.0, 20.0, 'stix', False),
             ('TB', 0.0, 'nrl', 0.05, False), ('wang', 0.0, 'nrl', 0.05, False),
             ('NS', 0.0, 'nrl', 0.05, False), ('wang', 0.0, 'nrl', 'stix', True)]
    for xs, res, lnL, ae, no47 in cases:
        cfg = dict(CORRECTED, xs=xs, xs_res=res, lnL=lnL, alpha_e=ae, no47=no47)
        p = peak(cfg)
        n_p, n_B, n_e, z = densities(p['f_B'])
        fae = alpha_e_fraction(cfg, n_p, n_B, n_e, p['Te'])
        L = coulomb_log(cfg, n_e, p['Te'])
        tag = (f'{xs}' + (f' res{res:+.0%}' if res else '') + (f' lnL={lnL}' if lnL != 'nrl' else '')
               + (f' ae={ae}' if ae != 'stix' else '') + (' no4.7MeV' if no47 else ''))
        print(f"  {tag:<26s}: peak {p['peak']:.4f} at Ti={p['Ti']:.0f} keV, f_B={p['f_B']:.3f}, "
              f"Te/Ti={p['Te']/p['Ti']:.3f}, lnL={L:.2f}, f_ae={fae:.3f}")
        rows.append([xs, res, lnL, ae, int(no47), f"{p['peak']:.4f}", f"{p['Ti']:.1f}",
                     f"{p['f_B']:.4f}", f"{p['Te']/p['Ti']:.4f}", f'{L:.3f}', f'{fae:.4f}'])
    _w(os.path.join(out, 'ledger_corrected.csv'),
       ['cross_section', 'res_0p6MeV_change', 'lnL', 'alpha_e', 'no_4p7MeV', 'peak_margin',
        'Ti_peak_keV', 'opt_f_B', 'Te_over_Ti', 'lnL_at_peak', 'alpha_to_e_fraction'], rows)


KAPPA = (0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2)


def task_exchange(out):
    print('\n' + '=' * 72)
    print('4) EXCHANGE-STRENGTH SCAN (standard physics, e-i rate x kappa) and Wang Eqs. per xs')
    print('=' * 72)
    rows = []
    for xs in ('TB', 'wang', 'NS'):
        line = f'  {xs:<5}'
        for k in KAPPA:
            p = peak(dict(CORRECTED, xs=xs, ei_norm=k))
            rows.append(['standard', xs, k, f"{p['peak']:.4f}", f"{p['Ti']:.1f}",
                         f"{p['Te']/p['Ti']:.4f}"])
            line += f'  k={k:.1f}:{p["peak"]:.3f}'
        print(line)
    for xs in ('TB', 'wang', 'NS'):
        p = peak(dict(WANG_STATED, xs=xs))
        print(f"  Wang Eqs.(8)-(13), NRL lnL, {xs:<5}: peak {p['peak']:.4f} at Ti={p['Ti']:.0f}")
        rows.append(['wang_eqs_nrl', xs, 1.0, f"{p['peak']:.4f}", f"{p['Ti']:.1f}",
                     f"{p['Te']/p['Ti']:.4f}"])
    _w(os.path.join(out, 'ledger_exchange_scan.csv'),
       ['model', 'cross_section', 'kappa', 'peak_margin', 'Ti_peak_keV', 'Te_over_Ti'], rows)


def task_bands(out):
    """Energy-band decomposition of the reactivity integrand and of the
    TB-Wang / NS-Wang differences (fractions of the Wang reactivity)."""
    print('\n' + '=' * 72)
    print('5) REACTIVITY BAND DECOMPOSITION (CM energy bands)')
    print('=' * 72)
    E = np.linspace(1.0, 9000.0, 180001)
    sig = {'TB': cs.sigma_TB(E), 'wang': cs.sigma_wang(E), 'NS': cs.sigma_NS(E)}
    bands = [(0, 300), (300, 500), (500, 800), (800, 1500), (1500, 3000), (3000, 9000)]
    rows = []
    for T in (300.0, 600.0):
        w = {k: E * v * np.exp(-E / T) for k, v in sig.items()}
        Iw = np.trapezoid(w['wang'], E)
        tot = {k: np.trapezoid(w[k], E) / Iw - 1.0 for k in ('TB', 'NS')}
        print(f"  T_i={T:.0f} keV: TB/Wang-1 = {100*tot['TB']:+.2f}%, NS/Wang-1 = {100*tot['NS']:+.2f}%")
        for a, b in bands:
            m = (E >= a) & (E < b)
            share = np.trapezoid(w['wang'][m], E[m]) / Iw
            dTB = np.trapezoid((w['TB'] - w['wang'])[m], E[m]) / Iw
            dNS = np.trapezoid((w['NS'] - w['wang'])[m], E[m]) / Iw
            print(f"    {a:>5}-{b:<5} keV: Wang share {100*share:5.1f}%  TB-Wang {100*dTB:+6.2f}%  "
                  f"NS-Wang {100*dNS:+6.2f}%")
            rows.append([T, a, b, f'{share:.5f}', f'{dTB:.5f}', f'{dNS:.5f}'])
    _w(os.path.join(out, 'ledger_reactivity_bands.csv'),
       ['Ti_keV', 'E_lo_keV', 'E_hi_keV', 'wang_share', 'TB_minus_wang', 'NS_minus_wang'], rows)


def task_crosscheck(out):
    """Configuration of validation/p11b_independent_validation.py (Rider brems,
    Braginskii exchange without R, NRL lnL, no alpha->e, f_B=0.15, Y=8.68 MeV)."""
    print('\n' + '=' * 72)
    print('6) CROSS-CHECK CONFIGURATION for validation/ (compare p11b_results.json)')
    print('=' * 72)
    rows = []
    for xs in ('TB', 'wang', 'NS'):
        p = peak(dict(WANG, lnL='nrl', alpha_e='none', f_B=0.15, Y_keV=8680.0, xs=xs))
        print(f"  {xs:<5}: peak {p['peak']:.4f} at Ti={p['Ti']:.1f} keV, Te={p['Te']:.2f} keV")
        rows.append([xs, f"{p['peak']:.5f}", f"{p['Ti']:.2f}", f"{p['Te']:.3f}"])
    _w(os.path.join(out, 'ledger_validation_crosscheck.csv'),
       ['cross_section', 'peak_margin', 'Ti_peak_keV', 'Te_keV'], rows)


def task_figure(out):
    """Fig.: (a) peak thermal margins, (b) Shapley ledger, (c) exchange-strength scan."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    def read(name):
        with open(os.path.join(out, name), newline='') as fh:
            return list(csv.DictReader(fh))
    corr = read('ledger_corrected.csv')
    exch = read('ledger_exchange_scan.csv')
    shap = read('ledger_shapley_wang.csv')
    COL = {'TB': '#2a78d6', 'wang': '#eb6834', 'NS': '#1baf7a'}   # validated slots 1-3
    LAB = {'TB': 'TB', 'wang': 'Wang', 'NS': 'NS'}
    INK, INK2, GRID = '#0b0b0b', '#52514e', '#e4e3df'
    UP, DOWN = '#2a78d6', '#e34948'                                # diverging poles

    fig = plt.figure(figsize=(7.0, 5.6))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.15], hspace=0.55, wspace=0.42)
    axa = fig.add_subplot(gs[0, :])
    axb = fig.add_subplot(gs[1, 0])
    axc = fig.add_subplot(gs[1, 1])

    # (a) peak thermal margins
    rows_a = [('Wang et al. (2027), Fig. 9 as published', None),
              ('Wang Eqs. (8)–(13), NRL $\\ln\\Lambda$', 'wang_eqs_nrl'),
              ('standard electron balance (this work)', 'standard')]
    for yi, (lab, model) in enumerate(rows_a):
        y = len(rows_a) - 1 - yi
        if model is None:
            axa.plot([max(r for _, r in WANG_FIG9)], [y], 'o', mfc='white', mec=COL['wang'],
                     mew=1.6, ms=8, zorder=3)
            continue
        for k, xs in enumerate(('TB', 'wang', 'NS')):
            dy = (k - 1) * 0.16
            if model == 'standard':
                r = [c for c in corr if c['cross_section'] == xs and float(c['res_0p6MeV_change']) == 0.0
                     and c['lnL'] == 'nrl' and c['alpha_e'] == 'stix' and c['no_4p7MeV'] == '0'][0]
                v = float(r['peak_margin'])
                if xs == 'wang':
                    lo = float([c for c in corr if c['cross_section'] == 'wang'
                                and float(c['res_0p6MeV_change']) < 0][0]['peak_margin'])
                    hi = float([c for c in corr if c['cross_section'] == 'wang'
                                and float(c['res_0p6MeV_change']) > 0][0]['peak_margin'])
                    # (only the +-10% resonance rows have a nonzero res change)
                    axa.plot([lo, hi], [y + dy, y + dy], '-', color=COL[xs], lw=2, zorder=2)
            else:
                v = float([e for e in exch if e['model'] == model and e['cross_section'] == xs][0]['peak_margin'])
            axa.plot([v], [y + dy], 'o', color=COL[xs], ms=8, zorder=3,
                     mec='white', mew=1.2, label=LAB[xs] if yi == 2 else None)
    axa.axvline(1.0, color=INK2, lw=1, ls='--', zorder=1)
    axa.text(1.003, 2.42, 'break-even', color=INK2, fontsize=8, va='center')
    axa.set_yticks(range(len(rows_a)))
    axa.set_yticklabels([r[0] for r in rows_a][::-1], fontsize=8.5, color=INK)
    axa.set_ylim(-0.5, 2.6)
    axa.set_xlabel('peak thermal $P_\\mathrm{fus}/P_\\mathrm{brems}$ (Maxwellian ions)', color=INK2)
    axa.grid(axis='x', color=GRID, lw=0.6, zorder=0)
    axa.legend(frameon=False, fontsize=8, loc='upper left', ncol=3, handletextpad=0.2)
    axa.set_title('(a)', loc='left', fontsize=10, color=INK)

    # (b) Shapley ledger, Wang Eqs. (NRL lnL) -> standard physics (Wang cross section)
    steps = [s for s in shap if s['step'] not in ('start', 'end')]
    start = float([s for s in shap if s['step'] == 'start'][0]['peak_margin'])
    end = float([s for s in shap if s['step'] == 'end'][0]['peak_margin'])
    steps.sort(key=lambda s: float(s['percent']))
    short = {'bremsstrahlung': 'brems. formula', 'relativistic': 'relativistic $R(x)$',
             'alpha heating': '$\\alpha\\to e$ heating', 'fuel mix': 'fuel mix $f_B$',
             'energy per': 'energy/reaction'}
    labs = [next(v for k, v in short.items() if s['step'].startswith(k)) for s in steps]
    vals = [float(s['percent']) for s in steps]
    axb.barh(range(len(vals)), vals, color=[UP if v > 0 else DOWN for v in vals],
             height=0.62, zorder=2)
    for i, v in enumerate(vals):
        axb.text(v + (0.12 if v > 0 else -0.12), i, f'{v:+.1f}%', va='center',
                 ha='left' if v > 0 else 'right', fontsize=7.5, color=INK)
    axb.set_yticks(range(len(vals)))
    axb.set_yticklabels(labs, fontsize=8, color=INK)
    axb.axvline(0, color=INK2, lw=0.8)
    axb.set_xlim(-5.2, 3.6)
    axb.set_xlabel('Shapley share of the change (%)', color=INK2, fontsize=9)
    axb.grid(axis='x', color=GRID, lw=0.6, zorder=0)
    axb.set_title(f'(b) Wang: {start:.3f} $\\to$ {end:.3f}', loc='left', fontsize=10, color=INK)

    # (c) exchange-strength scan
    for xs in ('TB', 'wang', 'NS'):
        pts = sorted((float(e['kappa']), float(e['peak_margin'])) for e in exch
                     if e['model'] == 'standard' and e['cross_section'] == xs)
        axc.plot([p[0] for p in pts], [p[1] for p in pts], '-o', color=COL[xs], lw=2, ms=4,
                 label=LAB[xs], zorder=3)
    axc.axhline(1.0, color=INK2, lw=1, ls='--', zorder=1)
    axc.axvspan(15.0 / 19.7, 1.0, color=GRID, alpha=0.8, zorder=0)
    axc.text(0.88, 1.285, '$\\ln\\Lambda$ 15–19.7', ha='center', va='top',
             fontsize=7, color=INK2)
    axc.set_xlabel('e–i exchange rate / Braginskii', color=INK2, fontsize=9)
    axc.set_ylabel('peak $P_\\mathrm{fus}/P_\\mathrm{brems}$', color=INK2, fontsize=9)
    axc.grid(color=GRID, lw=0.6, zorder=0)
    axc.legend(frameon=False, fontsize=8, loc='lower left')
    axc.set_title('(c)', loc='left', fontsize=10, color=INK)
    for ax in (axa, axb, axc):
        for s in ('top', 'right'):
            ax.spines[s].set_visible(False)
    path = os.path.join(out, 'margin_ledger')
    fig.savefig(path + '.png', dpi=300, bbox_inches='tight')
    fig.savefig(path + '.pdf', bbox_inches='tight')
    plt.close(fig)
    print(f'[OK] {path}.png/.pdf')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--task', default='all',
                    choices=['all', 'reproduce', 'ledger', 'corrected', 'exchange', 'bands',
                             'crosscheck', 'figure'])
    ap.add_argument('--out', default=os.path.normpath(os.path.join(_THIS, '..', 'figures')))
    a = ap.parse_args()
    if a.task in ('all', 'reproduce'):
        task_reproduce(a.out)
    if a.task in ('all', 'ledger'):
        task_shapley(a.out)
    if a.task in ('all', 'corrected'):
        task_corrected(a.out)
    if a.task in ('all', 'exchange'):
        task_exchange(a.out)
    if a.task in ('all', 'bands'):
        task_bands(a.out)
    if a.task in ('all', 'crosscheck'):
        task_crosscheck(a.out)
    if a.task in ('all', 'figure'):
        task_figure(a.out)


if __name__ == '__main__':
    main()
