#!/usr/bin/env python3
"""
Compares the tables and the numbers in the text of docs/manuscript.tex with the result files in figures/.

Every check builds a piece of the text or a table row from the CSV files and requires
that the manuscript contains it, in the named section where one is given. Bounds in the
text are checked against the extreme value.

Run:  python tests/test_manuscript.py   (or with pytest; about 5 s)
"""
import csv
import math
import os
import re
import sys

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
with open(os.path.join(ROOT, 'docs', 'manuscript.tex'), encoding='utf-8') as fh:
    TEX = ' '.join(fh.read().split())
XS = ('TB', 'wang', 'NS')
WANG = r'Wang \textit{et al.}'

SECTIONS = {'abstract': (r'\begin{abstract}', r'\end{abstract}'),
            'model': (r'\section{Model}', r'\section{Results}'),
            'fuel': (r'\section{Results}', r'\label{sec:published}'),
            'published': (r'\label{sec:published}', r'\label{sec:burn}'),
            'burn': (r'\label{sec:burn}', r'\label{sec:kinetic}'),
            'kinetic': (r'\label{sec:kinetic}', r'\label{sec:recovery}'),
            'recovery': (r'\label{sec:recovery}', r'\label{sec:pulsed}'),
            'pulsed': (r'\label{sec:pulsed}', r'\section{Discussion}'),
            'discussion': (r'\section{Discussion}', r'\section{Conclusions}'),
            'conclusions': (r'\section{Conclusions}', r'\begin{acknowledgments}'),
            'appendix': (r'\appendix', r'\begin{thebibliography}')}


# ---------------------------------------------------------------- helpers
def rows(name):
    with open(os.path.join(ROOT, 'figures', name + '.csv'), encoding='utf-8') as fh:
        return list(csv.DictReader(fh))


def pick(table, column, **key):
    """Value of a column in the only row that matches key."""
    r = [x for x in table if all(x[k] == v for k, v in key.items())]
    assert len(r) == 1, (key, len(r))
    return float(r[0][column])


def within(section, *text):
    """Requires the text in the named section."""
    start, end = SECTIONS[section]
    i = TEX.index(start)
    where = TEX[i:TEX.index(end, i)]
    for t in text:
        assert ' '.join(t.split()) in where, f'{section}: {t}'


def fmt(v, digits=3):
    return tuple(f'{x:.{digits}f}' for x in v)


def three(v, digits=3):
    """'a, b, and c'"""
    a = v if isinstance(v[0], str) else fmt(v, digits)
    return f'{a[0]}, {a[1]}, and {a[2]}'


def named(v, digits=3, unit=''):
    """'a (TB), b (Wang et al.), and c (NS)'"""
    a = v if isinstance(v[0], str) else fmt(v, digits)
    return rf'{a[0]}{unit} (TB), {a[1]}{unit} ({WANG}), and {a[2]}{unit} (NS)'


def span(v, digits=0):
    a, b = f'{min(v):.{digits}f}', f'{max(v):.{digits}f}'
    return a if a == b else f'{a}--{b}'


def power(v, digits=1):
    e = math.floor(math.log10(v))
    return f'{v / 10**e:.{digits}f}', e


def gain(m):
    return m / (1.0 - m)


FUEL, ALPHA, REQUIRED = rows('ledger_margins'), rows('alpha_margin'), rows('alpha_margin_required')
CHECKS = rows('alpha_margin_checks')


def alpha(level, column, n_i='1e+14'):
    return [pick(ALPHA, column, cross_section=x, level=level, n_i_cm3=n_i) for x in XS]


def required(quantity, column='value', level='exhaust'):
    return [pick(REQUIRED, column, cross_section=x, level=level, quantity=quantity) for x in XS]


def check(case, column='change_percent'):
    return [pick(CHECKS, column, cross_section=x, case=case) for x in XS]


def fuel_change(case):
    """Change of the pure-fuel maximum (%) for the three cross sections."""
    return [100 * (pick(FUEL, 'M_peak', case=case, cross_section=x) / pick(FUEL, 'M_peak', case='reference', cross_section=x) - 1)
            for x in XS]


def summary(name):
    return {x['quantity'].strip(): x['value'] for x in rows(name)}


# ---------------------------------------------------------------- tables
def test_table_reactivity():
    r = rows('xsec_reactivity')
    for T in (100, 200, 300, 400, 500, 600):
        a = [next(float(x[f'sv_{xs}_cm3_s']) for x in r if float(x['T_keV']) == T) * 1e16 for xs in XS]
        within('model', f'{T} & ' + ' & '.join(fmt(a)) + rf' & {a[0] / a[1]:.2f} & {a[0] / a[2]:.2f} \\')


def test_table_fuel():
    for text, case in ((r'Reference', 'reference'), (r'$\ln\Lambda=15$', 'lnL = 15'), (r'$\ln\Lambda=17$', 'lnL = 17'),
                       (r'$\ln\Lambda$ of Ref.~\onlinecite{bps}', 'lnL of Brown, Preston, and Singleton'),
                       (r'$P_{ie}$ reduced by 20\%', 'exchange x 0.8'), (r'$P_{ie}$ reduced by 50\%', 'exchange x 0.5'),
                       (r'$R=1$', 'no R(T_e)'), ('No alpha heating of electrons', 'no alpha heating of electrons'),
                       (r'$f_{\alpha e}=0.05$', '5% of alpha power to electrons'),
                       (r'Radiation formula of Ref.~\onlinecite{xie}', 'Xie bremsstrahlung'),
                       (r'Radiation formula of Ref.~\onlinecite{rider} (1997)', 'Rider bremsstrahlung'),
                       (r'Main resonance $-10\%$', '0.6 MeV resonance -10%'),
                       (r'Main resonance $+10\%$', '0.6 MeV resonance +10%'),
                       (r'Main resonance, 0.7~b at 0.6~MeV', '0.6 MeV resonance scaled to 0.7 b at 0.6 MeV'),
                       (r'Cross section below 0.4~MeV $+10\%$', 'cross section below 0.4 MeV +10%'),
                       (r'$n_i=10^{16}$~cm$^{-3}$', 'n_i = 1e16'), (r'$n_i=10^{18}$~cm$^{-3}$', 'n_i = 1e18'),
                       (r'$n_i=10^{20}$~cm$^{-3}$', 'n_i = 1e20'), (r'$n_i=10^{24}$~cm$^{-3}$', 'n_i = 1e24')):
        within('fuel', text + ' & ' + ' & '.join(fmt(pick(FUEL, 'M_peak', case=case, cross_section=x) for x in XS)) + r' \\')


def test_table_published():
    """Assumptions printed here as literals are the settings in scripts/published_margins.py."""
    p, c, w = rows('published_margins'), rows('published_chirkov'), summary('wang_summary')

    def m(work, choices):
        return pick(p, 'M', work=work, choices=choices)
    four = (('Putvinski 2019', 'fusion power times 1.106', 1.030), ('Ochs 2022', 'as stated', 1.028),
            ('Liu 2025', 'as stated, n_p = 5 n_B', 1.091), ('Liu 2026', 'as stated, lnL = 18', 1.021))
    M = [f'{m(*k[:2]):.3f}' for k in four]
    rider = r'exchange and radiation of Ref.~\onlinecite{rider}'
    within('published',
           rf"TB; $f_B=0.15$; $P_F\times1.106$ for nonthermal protons & 300 & {M[0]} & 1.030\footnotemark[1] \\",
           rf"TB; $f_B=0.15$; $P_F\times1.102$ for nonthermal protons & 300 & {M[1]} & 1.028 \\",
           rf"TB; $n_p=5n_B$; $\ln\Lambda=15$; $f_{{\alpha e}}=0$; {rider} & 300 & {M[2]} & 1.091\footnotemark[2] \\",
           rf"TB; $f_B=0.15$; $\ln\Lambda=18$; $f_{{\alpha e}}=0$; {rider} & 300 & {M[3]} & 1.021\footnotemark[3] \\",
           rf"& {WANG.split()[0]}; $n_p=5n_B$; $f_{{\alpha e}}=0.05$ & 344 & "
           rf"{float(w['Eqs. 8-13, NRL Coulomb logarithm: peak P_fus/P_brem']):.3f} & 1.095\footnotemark[4] \\")
    within('published', f"with 15, our ratio would be {m('Liu 2026', 'the same with lnL = 15'):.3f}.")
    assert '1.021' in next(r['published'] for r in p if r['choices'] == 'as stated, lnL = 18') and round(1 / (1 - 0.0831), 3) == 1.091
    dev, dev18 = [m(*k[:2]) / k[2] for k in four], []
    for r in c:
        if not r['read_from_figure']:
            continue
        ratio = float(r['M_peak']) / float(r['read_from_figure'])
        if r['lnL'] == '18':
            dev18.append(ratio)
            continue
        dev.append(ratio)
        v, e = power(float(r['np_tau_m3_s']) / 1e6)
        tau = r'$\tau\to\infty$' if e > 20 else rf"$n_p\tau={v.removesuffix('.0')}\times10^{{{e}}}$~cm$^{{-3}}$~s"
        within('published', rf"& {r['cross_section']}; $n_B/n_p={r['nB_over_np']}$; $f_{{\alpha e}}=0.05$; {tau} & {r['Ti_keV']} & "
               rf"{float(r['M_peak']):.3f} & {r['read_from_figure']}\footnotemark[1] \\")
    assert len(dev) == 9 and len(dev18) == 5 and max(abs(d - 1) for d in dev) < 0.05
    within('published', r'to within 5\%', rf'with a constant value of 18, our recalculation reproduces all five ratios to within '
           rf'{100 * max(abs(d - 1) for d in dev18):.1f}\%')
    above = [m(*k[:2]) for k in four]                                              # all published above unity
    below = [float(r['M_peak']) for r in c if r['lnL'] == 'NRL' and float(r['read_from_figure'] or 0) > 1]
    assert min(above) > 1 and len(below) == 2 and max(below) < 1
    within('abstract', r'Published ratios of 1.01--1.09 are reproduced to within 5\% (two below unity)')
    within('conclusions', f'we obtain {below[0]:.2f} and {below[1]:.2f}.')


def test_table_flows():
    for x, name in zip(XS, ('TB', 'Wang', 'NS')):
        for level, text in (('fuel', 'Pure fuel'), ('charge', 'With alphas'), ('exhaust', 'Steady burn')):
            b = {k: pick(ALPHA, k, cross_section=x, level=level, n_i_cm3='1e+14')
                 for k in ('T_i', 'T_e', 'f_B', 'n_alpha_over_ni', 'P_F', 'P_ae', 'P_ie', 'P_B', 'P_xe', 'P_xa', 'M', 'M_x')}
            P = b['P_F']
            ex, steady = b['P_xe'] + b['P_xa'], level == 'exhaust'
            within('burn', (name if level == 'fuel' else '') + f" & {text} & {b['T_i']:.0f} & {b['T_e']:.0f} & {b['f_B']:.3f} & "
                   + ('0' if level == 'fuel' else f"{100 * b['n_alpha_over_ni']:.2f}")
                   + f" & {P:.3f} & {b['P_ae'] / P:.3f} & {b['P_ie'] / P:.3f} & {b['P_B'] / P:.3f} & "
                   + (f"{b['P_xe'] / P:.3f} & {b['P_xa'] / P:.3f}" if steady else r'\dots & \dots')
                   + f" & {(b['P_B'] + ex - P) / P:.3f} & {b['M']:.3f} & " + (f"{b['M_x']:.3f}" if steady else r'\dots') + r' \\')


def test_table_tests():
    k = {x['case']: x for x in rows('kinetic_checks') if x['cross_section'] == 'wang'}

    def dK(case):
        return float(k[case]['difference'])
    single = r'single birth energy $(Q+\bar E)/3$'
    within('appendix', rf'$M$, ash removed at $1.0T_i$ & ${min(check("lower edge 1.0 T_i")):.1f}\%$',
           rf'$M$, ash removed at $3.0T_i$ & $+{max(check("lower edge 3.0 T_i")):.1f}\%$',
           rf'$M$, {single} & $+{max(check("one birth energy (Q + E_cm)/3")):.1f}\%$',
           rf'$M$, no nuclear proton--alpha scattering & ${min(check("no nuclear p-alpha scattering")):.1f}\%$',
           rf'$K$, {single} & $+{dK("one birth energy (Q + E_cm)/3"):.3f}$',
           rf'$K$, nuclear scattering by moments only & ${dK("all nuclear scattering by velocity moments"):.3f}$',
           r'$K$, 600 cells for protons & $2\times10^{-5}$', r'$K$, grid up to 8.5 thermal speeds & $<10^{-6}$',
           r'$K$, dividing angle $\sin(\theta/2)=0.1$ or 0.35 & $2\times10^{-5}$',
           rf'$K$, finer angular and energy quadrature & ${abs(dK("finer angular and energy quadrature")) * 1e6:.0f}\times10^{{-6}}$',
           r'$K$, heating by diffusion & $4\times10^{-4}$', r'Reactivity, adaptive quadrature & $6\times10^{-6}$')
    split = [abs(dK(f'splitting at sin(theta/2) = {s}')) for s in ('0.1', '0.35')]
    assert round(dK('600 proton cells') * 1e5) == 2 and abs(dK('velocity limit 8.5 v_th')) < 1e-6
    assert 1.4e-5 < max(split) < 2.5e-5
    f = {(x['Ti_keV'], x['case']): float(x['K']) for x in rows('kinetic_factor') if x['cross_section'] == 'wang'}
    assert round(1e4 * max(abs(v - f[T, 'nuclear']) for (T, case), v in f.items() if case == 'diffusive')) == 4
    q = [abs(float(x['value'])) / 100 for x in rows('xsec_summary') if x['quantity'].startswith('grid_minus_adaptive')]
    assert round(max(q) * 1e6) == 6
    d = max(abs(a / b - 1) for a, b in zip(check('alpha grid 800 cells', 'M'), check('reference', 'M')))
    within('appendix', rf'$M$, 800 cells for alphas & ${d * 1e5:.0f}\times10^{{-5}}$')


# ---------------------------------------------------------------- summary
def test_abstract_and_conclusions():
    m, m_a = alpha('exhaust', 'M_x'), alpha('exhaust_alphas', 'M_x')
    r, M_r, n = required('fusion power'), required('fusion power', 'M'), required('n_i tau_E (cm^-3 s), G = 1')
    v = summary('wang_summary')
    fuel, charge = alpha('fuel', 'M'), alpha('charge', 'M')
    G, G_a, M_w = three([gain(x) for x in m], 1), three([gain(x) for x in m_a], 1), v['Eqs. 8-13, NRL Coulomb logarithm: peak P_fus/P_brem']
    assert all(f'{x:.1f}' == '1.4' for x in M_r)
    for where in ('abstract', 'conclusions'):
        within(where, f'factors of {span(r, 1)}', f'is at most about {G}', f'{G_a} if ' + ('the fuel enters ionized' if where == 'abstract' else 'no electrons have to be replaced because'), r'by less than 1\%',
               f'{float(M_w):.3f}', '1.095')
    within('abstract', rf'is {fuel[0]:.3f} (Tentori--Belloni), {fuel[1]:.3f} ({WANG}), and {fuel[2]:.3f} (Nevins--Swain)',
           f'lower these values to {three(charge)}', r'requires $P_F/P_B\approx1.4$ with cold neutral fuel',
           'is consistent with a constant electron-to-ion temperature ratio.')
    within('conclusions', f'is {three(fuel)} for pure fuel and {three(charge)} with the alphas', 'would require a ratio of about 1.4',
           rf'at least ${min(n) // 1e15:.0f}\times10^{{15}}$ to ${math.ceil(max(n) / 1e15)}\times10^{{15}}$~cm$^{{-3}}$~s',
           r'if at least 95\% of the power withdrawn', 'Up to $10^{16}$~cm$^{-3}$, its gain stays below 3 with cold neutral '
           'fuel and below 5 if no electrons',
           f"would need a fusion rate {span(r + required('fusion power', level='exhaust_alphas'), 1)} times as large")
    eta = [float(x['eta']) for x in rows('alpha_margin_recovery') if x['G'] == 'inf']
    assert len(eta) == 3 and min(eta) > 0.945
    for level, limit in (('exhaust', 3), ('exhaust_alphas', 5)):
        assert gain(max(alpha(level, 'M_x', '1e+16'))) < limit
    assert max(float(x['M_x']) for x in ALPHA if x['level'].startswith('exhaust')) < 1.0
    low = check('no electrons replaced, n_i = 1e24 cm^-3, Coulomb logarithm smaller by 1', 'M_x')
    assert low[0] > 1.0 > max(low[1:])                                             # 'within the uncertainty' for TB only
    within('conclusions', 'the deficit for the Tentori--Belloni cross section is within the uncertainty of the Coulomb logarithm if no')
    within('burn', f'smaller by 1, $M_x$ would be {three(low, 2)}.')


# ---------------------------------------------------------------- model
def test_cross_section_text():
    x = rows('xsec_summary')

    def v(q, xs=''):
        return pick(x, 'value', quantity=q, cross_section=xs)
    within('model', f"$E_G={v('E_G_keV') / 1e3:.2f}$~MeV", f"$Q={v('Q_keV') / 1e3:.3f}$~MeV")
    fit = max(abs(float(r['value'])) for r in x if r['quantity'].startswith('integral_minus_published') and r['cross_section'] == 'TB')
    within('model', rf'agrees with the analytic fit of Ref.~\onlinecite{{tb}} within {math.ceil(10 * fit) / 10:.1f}\%',
           rf"by {v('integral_minus_published_fit_pct_300keV', 'NS'):.1f}\% at 300~keV and by "
           rf"{v('integral_minus_published_fit_pct_500keV', 'NS'):.0f}\% at 500~keV",
           'maximum is ' + named([v('sigma_max_b', a) for a in XS], 2, '~b'))
    E = [f"{v('E_of_sigma_max_keV', a):.0f}" for a in XS]
    within('published', f'lies at {E[1]}~keV, close to those of TB ({E[0]}~keV) and NS ({E[2]}~keV)')
    lo, hi = ([v(f'integrand_{q}pct_300keV_keV', a) for a in XS] for q in (10, 90))
    assert all(round(q, -2) == 400 for q in lo) and all(850 < q < 1050 for q in hi)
    c = [float(r['sigma_wang_b']) / float(r['sigma_TB_b']) for r in rows('xsec_sigma') if 500 <= float(r['E_cm_keV']) <= 1200]
    within('model', rf'{100 * (1 - max(c)):.0f}--{100 * (1 - min(c)):.0f}\% smaller than TB between 0.5 and 1.2~MeV')


def test_coefficients():
    """Coefficients printed in the equations and settings printed in the text against the code."""
    sys.path.insert(0, os.path.join(ROOT, 'src'))
    import numpy as np
    import alpha_p_elastic as ape
    import cross_sections as cs
    import kinetic_model as km
    import power_balance as pb
    from constants import E_rest_keV, m_alpha_u
    T = np.arange(80.0, 501.0, 10.0)
    with cs.use_cross_section('TB'):
        assert np.abs(cs.reactivity(T) / cs.sigma_v_TB_analytic(T) - 1.0).max() < 5e-3
    within('model', r'Between 80 and 500~keV, the TB integral agrees with the analytic fit')
    s, p1, p3 = (ape.ERE[k] for k in ('S1/2', 'P1/2', 'P3/2'))
    within('appendix', rf"$a={s['a']}$~fm and $r={s['r']}$~fm for $S_{{1/2}}$; $a={p1['a']}$~fm$^3$ and $r={p1['r']}$~fm$^{{-1}}$ for "
           rf"$P_{{1/2}}$; and $a={p3['a']}$~fm$^3$, $r={p3['r']}$~fm$^{{-1}}$, and $P={p3['P']}$~fm for $P_{{3/2}}$",
           rf'with $\sin(\theta/2)>{km.T_SPLIT}$', r'with $\sin(\theta/2)<10^{-3}$')
    assert ape.T_MIN == 1e-3 and km.V_MAX_VTH == 7.0
    within('model', f'At $T_e=165$~keV, $R={float(pb.relativistic_R(165.0)):.2f}$.', rf'E_c&={14.8 * m_alpha_u:.1f}\,T_e',
           rf'on {km.N_VA} cells for alphas up to {km.E_A_MAX_KEV / 1e3:.0f}~MeV and on {km.N_V} cells for protons up to seven times')
    c = [float(x) for x in re.search(
        r'P_B=\{\}&([\d.]+)\\times10\^\{-31\}.*?\(1\+([\d.]+)x\^\{([\d.]+)\}\)\\\\ &\+([\d.]+)x\(1\+([\d.]+)x\+x\^2-([\d.]+)x\^\{([\d.]+)\}\)',
        TEX).groups()]
    for T, Z in ((50.0, 2.0), (165.0, 2.7)):
        x = T / E_rest_keV
        P = c[0] * 1e-3 * T**0.5 * (Z * (1 + c[1] * x**c[2]) + c[3] * x * (1 + c[4] * x + x**2 - c[5] * x**c[6]))
        assert abs(P / float(pb.P_bremsstrahlung(1e14, T, Z)) - 1) < 1e-9, 'coefficients of the radiation formula'
    # mean energy of the reacting pairs, and share of the alphas born below (3/2) T_i, at the maxima
    pair, below = [], []
    for r in rows('alpha_margin'):
        if r['level'] in ('charge', 'exhaust', 'exhaust_alphas'):
            T = float(r['T_i'])
            with cs.use_cross_section(r['cross_section']):
                E_pair = cs.mean_reaction_energy(T)
            if float(r['n_i_cm3']) == 1e14:
                pair.append(E_pair / 1e3)
            E = np.linspace(0.0, math.sqrt(1.5 * T), 4001)**2
            below.append(100 * float(np.trapezoid(km.birth_spectrum(E, T, E_pair, 'two'), E)))
    within('model', f'cross section ({span(pair, 2)}~MeV at the maxima found below for $n_i=10^{{14}}$~cm$^{{-3}}$)',
           rf'the {span(below)}\% of the alphas that are born below it', rf"as {100 * 4.5 * 300 / 8700:.1f}\% of $P_F$ at 300~keV")


def test_settings():
    """Settings of the pulsed and radial models and of the kinetic tests, printed in the text, against the code."""
    sys.path.insert(0, os.path.join(ROOT, 'src'))
    sys.path.insert(0, os.path.join(ROOT, 'scripts'))
    import inspect
    import numpy as np
    import cross_sections as cs
    import kinetic_model as km
    import margin_ledger as ml
    import pulsed_0d_model as pu
    import radial_1d_model as ra
    d, r = pu.DEFAULT, {k: p.default for k, p in inspect.signature(ra.evaluate).parameters.items()}
    assert pu.N_I == d['n_i'] == 1e14 and d['f_ch'] == 0 and (d['te_ratio'], d['f_B']) == (0.1, 0.15) and ra.A == 100
    assert 'T_stop=40.0' in inspect.getsource(pu.dense)
    within('pulsed', r'pulses that end at $T_i=40$~keV')
    within('model', rf"starts from $n_i=10^{{14}}$~cm$^{{-3}}$, $f_B={d['f_B']}$, $T_i(0)={pu.TI0[0]:.0f}$--{pu.TI0[-1]:.0f}~keV, "
           rf"and $T_e(0)={d['te_ratio']}T_i(0)$", rf"ends when $T_i$ has fallen to {d['T_stop']:.0f}~keV",
           rf"radius $a=1$~m, $T=T_a+(T_0-T_a)(1-r^2/a^2)^q$ with $q={r['nu']}$ or 1, where",
           r'The ion temperatures are '
           rf"$T_{{i0}}={ra.TI[0]:.0f}$--{ra.TI[-1]:.0f}~keV and $T_{{ia}}={r['kappa']}T_{{i0}}$, and the electron temperatures are "
           rf"$T_{{e0}}={r['te_core']}T_{{i0}}$ and $T_{{ea}}={r['te_edge']}T_{{ia}}$",
           rf"with $f_B=0.15$ and $n_\alpha={r['n_alpha'] / 1e12}\times10^{{12}}$~cm$^{{-3}}$",
           rf'$B={ra.B[0]:.0f}$--{ra.B[-1]:.0f}~T')
    within('pulsed', r'for the coolest core, 200~keV, and the strongest field, 20~T',
           r'Initial ratios $T_e/T_i$ between 0.05 and 0.4 and a final temperature of 40~keV')
    assert {'te_ratio = 0.05', 'te_ratio = 0.2', 'te_ratio = 0.4', 'T_stop = 40'} <= {x['case'] for x in rows('pulsed_summary')}
    within('fuel', rf'which is larger by {ml.DLNL_BPS:.2f},')
    within('appendix', rf'use {km.N_VA} cells for alphas, {km.N_V} cells up to {km.V_MAX_VTH:.0f} thermal speeds for protons, and '
           rf'the dividing angle $\sin(\theta/2)={km.T_SPLIT}$')
    E, share = np.linspace(1.0, 3500.0, 7001), []
    for xs in XS:
        f = E * cs.SIGMA[xs](E) * np.exp(-E / 300.0)
        share.append(100 * f[(E >= 400) & (E <= 1000)].sum() / f.sum())
    assert all(75 < s < 85 for s in share), share
    within('model', r'At 300~keV, about 80\% of the reactions occur between 0.4 and 1.0~MeV')


# ---------------------------------------------------------------- results
def test_fuel_text():
    fuel, T, E, f = (alpha('fuel', q) for q in ('M', 'T_i', 'T_e', 'f_B'))
    L = [24 - math.log(math.sqrt(n * (1 + 4 * pick(FUEL, 'f_B', case=c, cross_section='TB')))
                       / (1e3 * pick(FUEL, 'Te_keV', case=c, cross_section='TB'))) for c, n in (('reference', 1e14), ('n_i = 1e18', 1e18))]
    within('model', rf'it is {L[0]:.1f} for $n_i=10^{{14}}$~cm$^{{-3}}$ and {L[1]:.1f} for $10^{{18}}$~cm$^{{-3}}$')
    within('fuel', f'$M$ reaches {named(fuel)}', f'$T_i={T[0]:.0f}$, {T[1]:.0f}, and {T[2]:.0f}~keV, '
           f'$T_e={E[0]:.0f}$, {E[1]:.0f}, and {E[2]:.0f}~keV, and $f_B={span(f, 2)}$')
    within('fuel', rf"instead of {L[0]:.1f} raises it by {span(fuel_change('lnL = 15'))}\%",
           rf"by 20\% raises it by {span(fuel_change('exchange x 0.8'))}\%",
           rf"neglect of the alpha heating of the electrons raises it by {span(fuel_change('no alpha heating of electrons'))}\%",
           rf"by ${sum(fuel_change('Xie bremsstrahlung')) / 3:.0f}\%$ and $+{fuel_change('Rider bremsstrahlung')[0]:.1f}\%$",
           rf"lowers $M$ by {-sum(fuel_change('lnL of Brown, Preston, and Singleton')) / 3:.1f}\%",
           rf"changes the maximum by {span(fuel_change('0.6 MeV resonance +10%'))}\%",
           rf"to 0.7~b at 0.6~MeV lowers it by {span([-c for c in fuel_change('0.6 MeV resonance scaled to 0.7 b at 0.6 MeV')])}\%",
           rf"(that of NS is {100 * (1 - fuel[2] / fuel[0]):.0f}\% below that of TB)")
    slope = [math.log(1 + c / 100) / math.log(0.8) for c in fuel_change('exchange x 0.8')]
    within('fuel', rf'of about $1/\ln\Lambda\approx{100 / L[0]:.0f}\%$, which corresponds to {-5 * sum(slope) / 3:.1f}\% in $M$')
    t = rows('ledger_thresholds')
    n = [power(pick(t, 'value_at_M_1', cross_section=x, parameter='ion density (cm^-3)'), 0) for x in XS]
    within('fuel', rf'near $n_i={n[0][0]}\times10^{{{n[0][1]}}}$~cm$^{{-3}}$ for TB, but only near ${n[1][0]}\times10^{{{n[1][1]}}}$ and '
           rf'${n[2][0]}\times10^{{{n[2][1]}}}$~cm$^{{-3}}$')
    n = {(x, c): pick(t, 'value_at_M_1', cross_section=x, parameter='ion density (cm^-3)' + c)
         for x in XS for c in ('', ', lnL + 1', ', lnL - 1', ', main resonance +10%', ', main resonance -10%')}
    shift = {k: max(v / n[k[0], ''], n[k[0], ''] / v) for k, v in n.items() if k[1]}
    assert all(7 <= v < 7.5 for k, v in shift.items() if 'lnL' in k[1]), shift
    assert all((100 < v < 220) if k[0] == 'TB' else (9 < v < 12.5) for k, v in shift.items() if 'resonance' in k[1]), shift
    within('fuel', 'shifts each of them by a factor of about 7', rf'by factors of about 10 ({WANG}\ and NS) or 100--200 (TB)',
           f"gives {pick(t, 'value_at_M_1', parameter='lowest T_i (keV) at 1e26 cm^-3, n_B/n_p = 0.15'):.0f}~keV for this density and the mixture of that work, $n_B/n_p=0.15$")


def test_published_text():
    p, c = rows('published_margins'), rows('published_chirkov')
    v, s = summary('wang_summary'), {x['step']: x for x in rows('ledger_shapley')}
    own = [float(x['M']) for x in p if x['choices'] == 'all choices of this work, pure fuel']

    def m(work, choices):
        return pick(p, 'M', work=work, choices=choices)
    within('published', rf'the physics of Sec.~\ref{{sec:fuel}} gives {span(own, 2)}.',
           f"give {m('Putvinski 2019', 'without this factor'):.3f} at 300~keV with TB and "
           f"{m('Putvinski 2019', 'without this factor, cross section of its Fig. 2'):.3f} with the larger")
    assert m('Ochs 2022', 'without phi_k') == m('Putvinski 2019', 'without this factor')
    ratio = {(r['case'], r['lnL']): float(r['M_peak']) for r in c}
    T_4 = next(r['Ti_keV'] for r in c if (r['case'], r['lnL']) == ('4, no electron heat loss', 'NRL'))
    within('published', f"only from {ratio['4, no electron heat loss', 'NRL']:.3f} (at {T_4}~keV without heat loss) to {ratio['4', 'NRL']:.3f}",
           f"where we obtain {ratio['5, no electron heat loss', 'NRL']:.2f}")
    M, T = v['same, wang curve: published / computed peak'].split(' /')[0].split(' at ')
    lab = 'at (12/11)E'
    within('published', f"maximum of {float(v['Eqs. 8-13, NRL Coulomb logarithm: peak P_fus/P_brem']):.3f} at {v['at T (keV)']}~keV",
           f"published maximum is {M} at {T.replace(' keV', '~keV')}",
           rf"require $\ln\Lambda\le{float(v['largest kappa*lnL with peak P_fus/P_brem >= 1']):.1f}$",
           rf"$\ln\Lambda={float(v['constant kappa*lnL that fits Fig. 9 best']):.1f}$, deviates from the published curve by "
           rf"{float(v['rms deviation (%)']):.0f}\%", rf"over all densities deviates by {float(v['rms deviation (%) at this density']):.0f}\%",
           rf"to {float(v[f'Fig. 3 reactivity: rms deviation (%) from Table 1 {lab}']):.1f}\% and "
           rf"{float(v[f'Fig. 8 fusion power: rms deviation (%) from Table 1 {lab}']):.1f}\% (rms)",
           rf"to {float(v['Fig. 3 reactivity: rms deviation (%) from Table 1 at E']):.1f}\% and "
           rf"{float(v['Fig. 8 fusion power: rms deviation (%) from Table 1 at E']):.1f}\% otherwise",
           rf"reproduced to {float(v[f'Fig. 9, constant T_e/T, Table 1 {lab}: rms deviation (%)']):.2f}\%",
           f"$T_e/T_i={float(v[f'Fig. 9, constant T_e/T, Table 1 {lab}: best T_e/T']):.3f}$ and",
           f"from {float(s['end']['M_peak']):.3f} to {float(v[f'reference balance of this work, Table 1 {lab}: peak'].split()[0]):.3f}",
           '$T_e/T_i=' + v['Fig. 8: T_e/T implied, range and mean over 100-900 keV'].split(',')[0].replace('-', '$--'),
           'falls from {:.2f} to {:.2f}'.format(*map(float, v['Eqs. 11-13, NRL logarithm: T_e/T at 100 and 900 keV'].split(', '))))
    o = {x: [(float(r['T_keV']), float(r['excess_percent'])) for r in rows('wang_fig9_other') if r['cross_section'] == x] for x in ('TB', 'NS')}
    assert max(e for _, e in o['TB']) - min(e for _, e in o['TB']) < 0.5
    within('published', rf"by a constant {o['TB'][0][1]:.0f}\% and the NS curve by {o['NS'][0][1]:.0f}\% at {o['NS'][0][0]:.0f}~keV to "
           rf"{o['NS'][-1][1]:.0f}\% at 360~keV")
    assert o['NS'][-1][0] == 358.0
    within('published', rf"$-{-float(s['bremsstrahlung']['percent']):.1f}\%$, the relativistic correction of the exchange "
           rf"$-{-float(s['relativistic factor R(T_e)']['percent']):.1f}\%$, the alpha heating "
           rf"$-{-float(s['alpha heating of electrons']['percent']):.1f}\%$, the reaction energy "
           rf"$-{-float(s['energy per reaction']['percent']):.1f}\%$, and the optimized mixture $+{float(s['fuel mix']['percent']):.1f}\%$",
           f"from {float(s['start']['M_peak']):.3f} to {float(s['end']['M_peak']):.3f}")


def test_alpha_text():
    fuel, part, charge, burn = (alpha(k, 'M') for k in ('fuel', 'partition', 'charge', 'exhaust'))
    assert burn[0] < 1.0
    share = [1 - a / b for a, b in zip(check('reference', 'f_ae'), check('no nuclear p-alpha scattering', 'f_ae'))]
    ash = next(r['choices'] for r in rows('published_margins') if r['choices'].startswith('as stated, ash')).split()[3]
    twice = [a / b for a, b in zip(alpha('charge', 'f_ae'), alpha('fuel', 'f_ae'))]
    assert all(1.8 < t < 2.1 for t in twice)
    within('burn', f'fall to {named(charge)}', rf"the alphas give {span([100 * v for v in alpha('charge', 'f_ae')])}\% of $Q$",
           rf'on protons reduces it by {span([100 * s for s in share])}\% of its value',
           rf'The larger share lowers $M$ by {span([100 * (1 - b / a) for a, b in zip(fuel, part)], 1)}\%',
           rf"have densities of {span([100 * v for v in alpha('charge', 'n_alpha_over_ni')], 1)}\% of $n_i$",
           rf'their charge lowers $M$ by a further {span([100 * (1 - b / a) for a, b in zip(part, charge)], 1)}\%',
           rf"1\% of $n_i$ lower $M$ by a further {span([-c for c in check('thermal ash 1% of the fuel ions')], 1)}\%, and 5\% lower it by "
           rf"{span([-c for c in check('thermal ash 5% of the fuel ions')])}\%",
           rf"at 0.1\% lowers $M$ by {span([-c for k in ('C6+ 1%', 'Fe26+ 0.1%') for c in check(k + ' of the fuel ions')])}\%",
           rf'an ash density of {float(ash.rstrip("%")):.1f}\% of $n_i$ reduces the ratio to unity')
    s = {k: [100 * pick(rows('alpha_margin_share'), 'share_of_Q', cross_section=x, case=k) for x in XS] for k in (
        'Eq. (4)', 'cold ions, one birth energy Q/3', '  contribution of the ion temperature', '  contribution of the kinetic energy of the nuclei',
        '  contribution of the spread of the birth energies', 'all three', 'and nuclear scattering')}
    eq4, cold, T, E, S, three_, nuclear = s.values()
    assert {f'{v:.0f}' for v in three_} == {'16'} and {f'{v:.0f}' for v in nuclear} == {'15'}
    within('burn', rf'the finite ion temperature contributes {span(T, 1)}\% of $Q$',
           rf'the kinetic energy of the reacting nuclei (with the thermal broadening of the birth energies) {span(E, 1)}\%',
           rf'the division into two groups with their assumed widths {span(S, 1)}\%', rf'lower the share by {span([a - b for a, b in zip(eq4, cold)], 1)}\% of $Q$', r'from about 16\% to 15\% of $Q$')
    f = next(r for r in rows('published_chirkov_alphas') if r['Ti_keV'] == '300')
    within('burn', rf"their density is {100 * float(f['n_alpha_over_np']):.1f}\% of $n_p$, close to the "
           rf"{100 * float(f['read_from_figure']):.1f}\% in Fig.~7")


def test_burn_text():
    m, m_a, T = alpha('exhaust', 'M_x'), alpha('exhaust_alphas', 'M_x'), alpha('exhaust', 'T_i')
    x = [(e + a) / p for e, a, p in zip(*(alpha('exhaust', c) for c in ('P_xe', 'P_xa', 'P_F')))]
    e = [100 * e / (e + a) for e, a in zip(alpha('exhaust', 'P_xe'), alpha('exhaust', 'P_xa'))]
    r, M = required('fusion power'), required('fusion power', 'M')
    r_a, M_a = required('fusion power', level='exhaust_alphas'), required('fusion power', 'M', 'exhaust_alphas')
    none = [gain(v) for v in alpha('charge', 'M')]
    within('burn', rf'it is {span(x, 2)} of $P_F$, and the electrons carry {span(e)}\% of it', f'maxima of $M_x$ are {named(m)}',
           f'between {min(T):.0f} and {max(T):.0f}~keV', f'by factors of {three(r, 2)}, more than $1/M_x$',
           f'would then be {span(M, 2)}', f'the gain limits are {three([gain(v) for v in m], 1)}.',
           f'The gain limits are then {three([gain(v) for v in m_a], 1)}.',
           f"the gain limits are {three([gain(v) for v in check('steady burn, lower edge 1.0 T_i', 'M_x')], 1)} for removal at $T_i$",
           f"and {three([gain(v) for v in check('steady burn, lower edge 3.0 T_i', 'M_x')], 1)} for removal at $3T_i$",
           '$P_F/P_B=' + span(M_a, 2).replace('--', '$--') + f', and the fusion power is too small for this by factors of {three(r_a, 1)}.',
           f'$M/(1-M)={none[0]:.1f}$, {none[1]:.1f}, and {none[2]:.1f}')
    g = [(float(x['n_tau_cm3_s']) * (1 - float(x['f_B'])), float(x['G'])) for x in rows('alpha_margin_gain')
         if x['cross_section'] == 'TB' and float(x['tau_ash_over_tau_E']) == 0.0 and x['n_tau_cm3_s'] != 'inf']
    near = min(g, key=lambda q: abs(math.log(q[0] / 1e15)))
    assert abs(near[0] / 1e15 - 1) < 0.05
    within('burn', rf'which is about {near[1]:.1f} at $n_p\tauE=10^{{15}}$~cm$^{{-3}}$~s')
    assert all(a > 1 / b for a, b in zip(r, m))
    n, h = required('n_i tau_E (cm^-3 s), G = 1'), required('n_i tau_E (cm^-3 s), half of the largest G')
    a, b = ([f'{v / 1e15:.1f}' for v in q] for q in (n, h))
    within('burn', rf'requires $n_i\tauE={a[0]}\times10^{{15}}$ (TB), ${a[1]}\times10^{{15}}$ ({WANG}), and ${a[2]}\times10^{{15}}$~cm',
           rf'reached at ${b[0]}\times10^{{15}}$, ${b[1]}\times10^{{15}}$, and ${b[2]}\times10^{{15}}$~cm')
    ash = rows('alpha_margin_ash')
    g = {t: [pick(ash, 'G', cross_section=x, tau_ash_over_tau_E=t) for x in XS] for t in ('0.1', '1.0')}
    tau = required('tau_ash/tau_E, G = 1')
    within('burn', f"does not exceed {three(g['0.1'], 2)} at any", f"it does not exceed {three(g['1.0'], 2)}.",
           rf'requires $\tauash/\tauE$ below {named(tau, 2)}')
    rate = [3 * P / (8.68193 * 1.602176634e-13) / 1e14 for P in alpha('exhaust', 'P_F')]
    assert all(0.0095 < v < 0.0145 for v in rate), rate                           # 'about 1% of n_i in alphas per second'
    d20, d24, a24 = alpha('exhaust', 'M_x', '1e+20'), alpha('exhaust', 'M_x', '1e+24'), alpha('exhaust_alphas', 'M_x', '1e+24')
    within('burn', rf'raises $M_x$ to {three(d20, 2)} at $10^{{20}}$~cm$^{{-3}}$ and to {three(d24)} at $10^{{24}}$~cm$^{{-3}}$ '
           r'[Fig.~\ref{fig:margins}(b)], '
           rf'where the gain limits are {three([gain(v) for v in d24], 1)}.', rf'$M_x$ reaches only {three(a24, 2)} at $10^{{24}}$')
    v, p = power(pick(REQUIRED, 'value', cross_section='TB', level='charge', quantity='density (cm^-3)'), 0)
    assert v == '1'
    within('burn', rf'for TB above about $10^{{{p}}}$')


def test_kinetic_text():
    k, q = rows('kinetic_factor'), rows('kinetic_checks')
    K = [float(x['K']) for x in k if x['case'] == 'nuclear']
    c, b = (max(float(x['K']) for x in k if x['case'] == case) for case in ('coulomb', 'bath'))
    single = max(float(x['K']) for x in k if x['case'] == 'one energy')
    assert max(abs(v - 1) for v in K + [single]) < 0.01
    dense = [float(x['K']) for x in q if x['case'].startswith('n_i =')]
    assert len(dense) == 4 and min(dense) > 1.0
    within('kinetic', f'between {min(K):.3f} and {max(K):.3f} for all three', f'the same energy, it reaches {single:.3f}.',
           rf'$K\le{c:.3f}$', f'gives only $K={b:.3f}$ at this temperature',
           f'lowers the maximum of $K$ from {c:.3f} to {max(K):.3f}')
    lo, hi = 1 + math.floor(1e3 * (min(dense) - 1)) / 1e3, 1 + math.ceil(1e3 * (max(dense) - 1)) / 1e3
    within('kinetic', f'at 300~keV, $K$ lies between {lo:.3f} and {hi:.3f} for $10^{{20}}$ and $10^{{24}}$')
    bath, fusion = (next(float(x['n_alpha_over_ne']) for x in k if x['case'] == case and x['Ti_keV'] == '300' and x['cross_section'] == 'wang')
                    for case in ('bath', 'nuclear'))
    assert 4.5 < bath / fusion < 5.5
    within('kinetic', rf'alpha density of {100 * bath * 1.6:.0f}\% of $n_i$, about five times')
    d = [(float(x['E_keV']), float(x['nuclear_f_over_fM']) - float(x['coulomb_f_over_fM'])) for x in rows('kinetic_distribution')]
    n = [(float(x['E_keV']), float(x['nuclear_f_over_fM'])) for x in rows('kinetic_distribution')]
    s = [(E1, E2) for (E1, a), (E2, b) in zip(d, d[1:]) if a * b < 0 and 200 < E1 < 4000]
    assert len(s) == 2, s
    within('kinetic', f'above {s[1][0] / 1e3:.1f}~MeV, where few', f'between {s[0][0] / 1e3:.1f} and {s[1][0] / 1e3:.1f}~MeV, where most')
    t = [f"{float(x['value']):.0f}" for x in rows('xsec_summary') if x['quantity'] == 'lowest_Ti_tangent_criterion_keV']
    within('kinetic', rf'from {t[0]} (TB), {t[1]} ({WANG}), and {t[2]}~keV (NS)')
    top = [E for (E, y), (_, a), (_, z) in zip(n[1:], n, n[2:]) if y > a and y > z and 200 < E < 4000]
    assert len(top) == 1
    within('kinetic', f'has a small local maximum near {top[0] / 1e3:.1f}~MeV')
    p, w = rows('putvinski_factor'), rows('putvinski_variants')
    v = [100 * (pick(p, 'fig4_multiplier', Ti_keV=T) - 1) for T in ('150', '300', '600')]
    e = [100 * (1 - pick(p, 'equations_multiplier', Ti_keV=T)) for T in ('150', '300', '600')]
    within('kinetic', rf'by {v[0]:.0f}\% at 150~keV, {v[1]:.0f}\% at 300~keV, and {v[2]:.0f}\% at 600~keV',
           rf'a decrease instead, by {e[0]:.0f}\%, {e[1]:.0f}\%, and {e[2]:.0f}\%',
           rf"only {100 * pick(p, 'equations_mean_energy', Ti_keV='300'):.0f}\%",
           'larger by {:.0f}\\%, {:.0f}\\%, and {:.0f}\\%'.format(*(100 * (pick(p, 'fig2_reactivity_over_TB', Ti_keV=T) - 1) for T in ('150', '300', '600'))),
           'similar decrease, by {:.0f}\\%, {:.0f}\\%, and {:.0f}\\%'.format(*(100 * (1 - pick(k, 'K', cross_section='wang', case='pinned', Ti_keV=T))
                                                                         for T in ('150', '300', '600'))),
           f"give the protons {pick(p, 'power_to_protons_then', Ti_keV='300'):.1f} or {pick(p, 'fig2_power_to_protons_then', Ti_keV='300'):.1f} times")
    assert 5.5 < pick(p, 'density_factor_needed', Ti_keV='300') < 6.5 and 3.5 < pick(p, 'fig2_density_factor_needed', Ti_keV='300') < 4.5
    within('kinetic', 'about six times the alpha density that fusion sustains, or four times', r'to within 3\% if the alpha density is tripled')
    assert max(pick(w, 'largest_deviation_from_fig4', cross_section='fig2', variant=x) for x in ('alpha density x 3', 'no electron terms')) < 0.03


def test_recovery_text():
    y = rows('alpha_margin_recovery')
    eta, T, X = ([pick(y, k, cross_section=x, G='inf') for x in XS] for k in ('eta', 'Te_keV', 'X_over_PF'))
    within('recovery', rf'the necessary $\eta_r$ is {named(eta, 2)}, at $T_e={T[0]:.0f}$, {T[1]:.0f}, and {T[2]:.0f}~keV',
           f'is then {three(X, 1)} times the fusion power',
           rf"for $\eta_r=0.85$ it reaches {named([pick(y, 'G', cross_section=x, eta='0.85') for x in XS], 1)}",
           r'above $\eta_r\approx0.7$')
    for x, m in zip(XS, alpha('exhaust', 'M_x')):
        assert abs(pick(y, 'G', cross_section=x, eta='0.7') / gain(m) - 1) < 2e-3 and pick(y, 'G', cross_section=x, eta='0.8') > 1.05 * gain(m)


def test_pulsed_radial():
    s, r = rows('pulsed_summary'), rows('radial_summary')

    def g(case, tau, q, x):
        return pick(s, 'maximum', case=case, tau_E_max_s=tau, quantity=q, cross_section=x)

    def two(case, tau, q, digits, scale=1.0):
        return [f'{scale * g(case, tau, q, x):.{digits}f}' for x in ('TB', 'wang')]
    a, b, m, c = (two('f_ch = 0', *k) for k in (('1', 'G_p', 3), ('100', 'G_p', 2), ('100', 'M_p', 0, 100.0), ('100', 'G_p', 2)))
    h, d20, d24, m24 = two('f_ch = 1', '100', 'G_p', 2), two('f_B = 0.2', '100', 'G_p', 2), \
        two('f_B = 0.2, n_i = 1e+24', '1e-08', 'G_p', 2), two('f_B = 0.2, n_i = 1e+24', '1e-08', 'M_p', 0, 100.0)
    within('pulsed', rf'reaches only {a[0]} (TB) and {a[1]} ({WANG})', f'it reaches {b[0]} and {b[1]}',
           rf'up to {m[0]}\% and {m[1]}\% of the radiated', f'would reach {h[0]} and {h[1]}',
           rf'rises from {d20[0]} and {d20[1]} at $10^{{14}}$~cm$^{{-3}}$ to {d24[0]} and {d24[1]} at $10^{{24}}$',
           rf'up to {m24[0]}\% and {m24[1]}\% of the losses')
    d = [100 * (g(k, '100', 'G_p', x) / g('f_ch = 0', '100', 'G_p', x) - 1)
         for k in ('te_ratio = 0.05', 'te_ratio = 0.2', 'te_ratio = 0.4', 'T_stop = 40') for x in ('TB', 'wang')]
    within('pulsed', rf'by ${min(d):.0f}\%$ to $+{max(d):.0f}\%$')
    burnup = []
    for f_B, n_i, tau in (('0.15', '1e+14', '100'), ('0.2', '1e+14', '100'), ('0.2', '1e+24', '1e-08')):
        for x in ('TB', 'wang'):
            p = [r for r in rows('pulsed_grid') if (r['xs'], r['f_ch'], r['te_ratio'], r['T_stop'], r['f_B'], r['n_i'], r['tau_E'])
                 == (x, '0', '0.1', '80', f_B, n_i, tau)]
            burnup.append(100 * float(max(p, key=lambda r: float(r['G_p']))['burnup']))
    within('pulsed', rf'At the maxima of $G_p$ for $n_i\tauE=10^{{16}}$~cm$^{{-3}}$~s, {span(burnup)}\% of the boron has reacted')
    v = rows('pulsed_dense')
    G = {(r['choices'], r['Te0_over_Ti0']): [float(q['max_G_p']) for q in v if (q['choices'], q['Te0_over_Ti0'], q['cross_section'])
                                             == (r['choices'], r['Te0_over_Ti0'], r['cross_section'])] for r in v if r['cross_section'] != 'wang'}
    own, theirs = ([span(G[c, te], 1) for te in ('1.0', '0.2')] for c in ('this work', 'phi_k, E_e = 3/2 T_e'))
    within('pulsed', f'over $T_i(0)$ and $f_B$ are {own[0]} and {own[1]} with TB. They rise to {theirs[0]} and {theirs[1]} if',
           rf"covers at most {100 * max(float(r['max_M_p']) for r in v):.0f}\% of the radiated energy")
    T0, f = ([float(r[k]) for r in v if r['cross_section'] != 'wang'] for k in ('Ti0_keV', 'f_B'))
    within('pulsed', f'These maxima lie at $T_i(0)={min(T0):.0f}$--{max(T0):.0f}~keV and $f_B={min(f):.2f}$--{max(f):.2f}')

    def bound(x, chi):
        return min(pick(r, 'min', cross_section=x, diffusivity=chi, nu=nu, quantity='bound') for nu in ('1.5', '1'))
    within('pulsed', rf"smallest ratios are ${bound('TB', 'Bohm') / 1000:.1f}\times10^3$ with Bohm diffusivity and "
           rf"{bound('TB', 'gyro-Bohm'):.0f} with gyro-Bohm diffusivity for TB, and ${bound('wang', 'Bohm') / 1000:.1f}\times10^3$ and "
           rf"{bound('wang', 'gyro-Bohm'):.0f} for {WANG}")
    assert {(x['Ti_core_keV_at_min'], x['B_T_at_min']) for x in r if x['quantity'] == 'bound'} == {('200', '20.00')}
    radius = {chi: [pick(r, 'min', cross_section=x, diffusivity=chi, quantity='radius (cm) for bound = 1') for x in ('TB', 'wang')]
              for chi in ('Bohm', 'gyro-Bohm')}
    assert all(6500 < v < 7500 for v in radius['Bohm']) and all(214 < v < 225 for v in radius['gyro-Bohm']), radius
    within('pulsed', r'at $a\approx70$~m with Bohm and at $a\approx2.2$~m with gyro-Bohm')
    z = [f"{1 + pick(r, 'max', cross_section=x, diffusivity='Bohm', nu=nu, quantity='zero_flux'):.2f}" for nu in ('1.5', '1') for x in ('TB', 'wang')]
    within('pulsed', rf'reaches only {z[0]} (TB) and {z[1]} ({WANG}) for $q=1.5$, and {z[2]} and {z[3]} for $q=1$')


# ---------------------------------------------------------------- discussion and appendices
def test_discussion():
    m, m_a = alpha('exhaust', 'M_x'), alpha('exhaust_alphas', 'M_x')
    g, g_a = (three([gain(v) for v in check(f'steady burn, {k}combined favorable changes', 'M_x')], 1) for k in ('', 'no electrons replaced, '))
    within('discussion', f'The gain limits rise to {g}, or to {g_a} if no electrons have to be replaced.')
    within('conclusions', f'raise these limits to {g} and to {g_a}.')
    within('discussion', f"deficit in fusion power is a factor of {span(required('fusion power'), 1)}.",
           f"only to {named(check('combined favorable changes', 'M'), 2)} and $M_x$ only to "
           f"{three(check('steady burn, combined favorable changes', 'M_x'), 2)}.",
           'we obtain $M_x={}$ (TB), {} ({}), and {} (NS)'.format(*(lambda p: (p[0], p[1], WANG, p[2]))(
               fmt(check('steady burn, fusion rate times 1.6', 'M_x'), 2))),
           rf"fall to {three([f'{100 * v:.0f}' + chr(92) + '%' for v in required('ion-electron exchange')])} of its classical value",
           f'at least {named([1 - v for v in m], 2)} with cold neutral fuel and {three([1 - v for v in m_a], 2)} if no electrons')
    p = {r['choices']: float(r['M']) for r in rows('published_margins') if r['work'] == 'This work, Fig. 2'}
    within('discussion', f"$M$ would be {p['pure fuel']:.2f} for pure fuel and {p['with alphas']:.2f} with alphas, and the gain limits would be "
           f"{gain(p['steady burn, M_x']):.1f} and {gain(p['steady burn, no electrons replaced, M_x']):.1f}")
    r = required('fusion power', level='exhaust_alphas')
    assert r[0] < 1.4 and all(1.55 < v < 1.65 for v in r[1:])                      # factor 1.6: more than sufficient, marginal
    n = [power(pick(REQUIRED, 'value', cross_section=x, level='exhaust', quantity='density (cm^-3), fusion rate times 1.6'), 0)
         for x in ('wang', 'NS')]
    assert n[0] == ('10', 20) and n[1] == ('2', 21), n
    within('discussion', rf'near $10^{{21}}$ ({WANG}) and $2\times10^{{21}}$~cm$^{{-3}}$ (NS)')
    rad = [100 * b / (b + e + a) for b, e, a in zip(*(alpha('exhaust', c) for c in ('P_B', 'P_xe', 'P_xa')))]
    within('discussion', rf'carries {span(rad)}\% of the power')
    ratio = [t / i for lv in ('fuel', 'charge', 'exhaust', 'exhaust_alphas') for t, i in zip(alpha(lv, 'T_e'), alpha(lv, 'T_i'))]
    g = min((r for r in rows('alpha_margin_gain') if r['cross_section'] == 'TB' and float(r['tau_ash_over_tau_E']) == 0.0 and r['n_tau_cm3_s']),
            key=lambda r: abs(math.log(float(r['n_tau_cm3_s']) / 1e15)))
    assert abs(float(g['n_tau_cm3_s']) / 1e15 - 1) < 0.02
    within('discussion', f'gives {span(ratio, 2)} at the maxima', f"({float(g['Te_keV']) / float(g['Ti_keV']):.2f} at $n_i\\tauE=10^{{15}}$~cm$^{{-3}}$~s "
           f"for TB, where the gain is {float(g['G']):.1f})",
           f"({alpha('exhaust', 'T_e', '1e+24')[0] / alpha('exhaust', 'T_i', '1e+24')[0]:.2f} at $10^{{24}}$~cm$^{{-3}}$ for TB)",
           rf"raises $M$ by {fuel_change('slow-electron depletion')[0]:.1f}\%")
    t = rows('alpha_margin_boron')
    within('discussion', rf"differ by less than {math.ceil(max(abs(float(x['TB_minus_Tp_keV'])) for x in t))}~keV in the steady burn, which "
           rf"changes $M_x$ by {100 * max(abs(float(x['M_x']) / float(x['M_x_one_temperature']) - 1) for x in t):.1f}\%")
    B, S = required('field (T) with the pressure of the plasma'), required('synchrotron emission in this field / P_B')
    assert all(f'{b:.1f}' in ('4.3', '4.4') for b in B) and all(70 <= s < 75 for s in S)
    within('discussion', f'{B[0]:.1f}~T for the steady burn', 'about 70 times $P_B$',
           rf"10\% of $P_B$ makes the ratio of $P_F$ to the total radiated power {span([-c for c in check('synchrotron loss 10% of P_B')])}\% smaller",
           f"for TB from {gain(m[0]):.1f} to {gain(check('steady burn, synchrotron loss 50% of P_B', 'M_x')[0]):.1f}")


def test_appendix_text():
    t, p = rows('alpha_p_transport'), rows('alpha_p_poles')
    a = [f"{100 * pick(t, 'ratio', E_alpha_lab_MeV=e):.0f}" for e in ('3.0', '5.0', '8.0')]
    within('appendix', rf'adds {a[0]}\% to the Coulomb momentum transfer at an alpha energy of 3~MeV, {a[1]}\% at 5~MeV, and {a[2]}\% at 8~MeV',
           f"pole at {pick(p, 'E_R_MeV', channel='P3/2'):.2f}~MeV with a width of {pick(p, 'width_MeV', channel='P3/2'):.2f}~MeV")
    op = [c for k in ('', 'steady burn, ') for c in check(k + 'collision operator for nuclear p-alpha scattering')]
    f = [100 * (1 - a / b) for a, b in zip(check('collision operator for nuclear p-alpha scattering', 'f_ae'), check('reference', 'f_ae'))]
    assert min(op) > 0.0 and max(op) < 0.1
    dK = [pick(rows('kinetic_checks'), 'difference', cross_section=x, case='collision operator in the equation of the alphas') for x in ('wang', 'TB')]
    within('appendix', rf'$P_{{\alpha e}}$ decreases by {span(f)}\%, the maxima of $M$ and $M_x$ increase by less than 0.1\%, and $K$ at 300~keV '
           rf'increases by ${1e4 * dK[0]:.0f}\times10^{{-4}}$ ({WANG}) and ${1e4 * dK[1]:.0f}\times10^{{-4}}$ (TB)')
    w = rows('validation_agreement')
    d = {k: max(abs(float(r[c])) for r in w if r['quantity'].startswith(k) and r[c]) for k, c in (
        ('reactivity', 'difference_percent_same_S_continuation'), ('peak P_F/P_B', 'difference_percent'), ('maximum of', 'difference_percent'))}
    within('appendix', rf"agree with ours within {math.ceil(1e3 * d['reactivity']) / 1e3:.3f}\%",
           rf"the maxima of $M$ agree within {math.ceil(1e2 * d['peak P_F/P_B']) / 1e2:.2f}\%",
           rf"agree with ours within {math.ceil(1e3 * d['maximum of']) / 1e3:.3f}\% for all three")
    k = {name: [abs(float(r['separate_program']) - float(r['main_code'])) for r in w if r['quantity'].startswith('K, ')
                and (r['quantity'] == 'K, reference case') == name] for name in (True, False)}
    assert len(k[True]) == 15 and len(k[False]) == 9
    within('appendix', rf'agree with ours within ${math.ceil(1e5 * max(k[True])):.0f}\times10^{{-5}}$ for all three cross sections between 150 and '
           rf'600~keV and within ${math.ceil(1e5 * max(k[False])) / 10:.1f}\times10^{{-4}}$ for the other cases at 300~keV')


# ---------------------------------------------------------------- form
def test_citations():
    cited = [k.strip() for m in re.finditer(r'\\(?:cite|onlinecite)\{([^}]*)\}', TEX) for k in m.group(1).split(',')]
    items = re.findall(r'\\bibitem\{(\w+)\}', TEX)
    assert list(dict.fromkeys(cited)) == items, 'bibliography is not in the order of first citation'
    labels, refs = set(re.findall(r'\\label\{([^}]*)\}', TEX)), set(re.findall(r'\\ref\{([^}]*)\}', TEX))
    assert refs <= labels, refs - labels
    for kind in ('fig', 'tab'):
        first = list(dict.fromkeys(re.findall(rf'\\ref\{{({kind}:\w+)\}}', TEX)))
        assert first == re.findall(rf'\\label\{{({kind}:\w+)\}}', TEX), f'{kind}: not cited in order: {first}'
    abstract = re.search(r'\\begin\{abstract\}(.*?)\\end\{abstract\}', TEX).group(1)
    assert len(re.sub(r'\$[^$]*\$', 'X', abstract).replace('~', ' ').replace('\\ ', ' ').split()) <= 250


def test_estimates():
    """Numbers in the text that no result file contains."""
    sys.path[:0] = [os.path.join(ROOT, 'src'), os.path.join(ROOT, 'scripts')]
    import numpy as np
    import alpha_balance as ab
    import cross_sections as cs
    import putvinski_factor as pf
    from constants import Q_pB11_keV, m_alpha_g, m_p_g, sigma_T_cm2
    E = np.arange(250.0, 371.0)
    within('kinetic', rf'lies about {100 * (np.mean(pf.sigma_fig2(E) / cs.sigma_TB(E)) - 1):.0f}\% above TB between 0.25 and 0.37~MeV',
           f"carry only {1 + (ab.reaction_energy(300.0, 'TB') + 1.5 * 300.0) / Q_pB11_keV:.2f} times the fusion power",
           f'for 4-MeV alphas corresponds to a proton energy of {4 * m_p_g / m_alpha_g:.0f}~MeV')
    within('discussion', f'mean free path for Thomson scattering is about {1 / (1.5e24 * sigma_T_cm2):.0f}~cm')
    rate = [3 * pick(ALPHA, 'P_F', cross_section=x, level='exhaust', n_i_cm3='1e+14') / (Q_pB11_keV * 1.602177e-16) for x in XS]
    within('burn', rf'about {100 * sum(rate) / 3e14:.0f}\% of $n_i$ in alphas per second')


def test_csv_headers():
    for name in os.listdir(os.path.join(ROOT, 'figures')):
        if name.endswith('.csv'):
            with open(os.path.join(ROOT, 'figures', name), encoding='utf-8') as fh:
                header = next(csv.reader(fh))
            assert len(header) == len(set(header)), f'{name}: repeated column name'


if __name__ == '__main__':
    failed = 0
    for name, fn in [(n, f) for n, f in globals().items() if n.startswith('test_')]:
        try:
            fn()
            print(f'{name}: ok')
        except AssertionError as err:
            failed += 1
            print(f'{name}: FAILED {err}')
    print('all passed' if not failed else f'{failed} failed')
    sys.exit(failed > 0)
