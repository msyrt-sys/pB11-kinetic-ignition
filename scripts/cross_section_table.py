#!/usr/bin/env python3
"""
cross_section_table.py — numerical sigma(E) table, reactivity-integrator
limits/quadrature, upper-limit convergence, and alpha-source normalization.

Answers referee items R2.2 (numerical sigma(E) table + integration limits of
<sigma v>) and R2.3 (alpha-source normalization).  Every number is computed
by calling the UNMODIFIED functions in src/ (cross_sections.py,
alpha_source.py); nothing is hard-coded except the requested energy grid.

Output:
  figures/sigma_E_table.csv   sigma(E) [mb] and S(E) [MeV b] for TB / Wang / NS
  stdout                      integrator limits & quadrature (read from the
                              code itself), convergence tests, alpha source.

Run:  py -3.11 scripts/cross_section_table.py
"""
import csv
import inspect
import io
import os
import sys

import numpy as np
from scipy.integrate import quad

sys.stdout.reconfigure(encoding="utf-8")

_THIS = os.path.dirname(os.path.abspath(__file__))
_SRC = os.path.normpath(os.path.join(_THIS, '..', 'src'))
_FIG = os.path.normpath(os.path.join(_THIS, '..', 'figures'))
sys.path.insert(0, _SRC)

_real_stdout = sys.stdout
sys.stdout = io.StringIO()          # silence any import-time prints
import cross_sections as cs         # noqa: E402
import alpha_source as als          # noqa: E402
sys.stdout = _real_stdout

OUT_CSV = os.path.join(_FIG, 'sigma_E_table.csv')

E_TABLE_KEV = [100, 150, 200, 300, 400, 500, 550, 600, 650, 700, 800,
               1000, 1500, 2000, 3000, 4000, 4700, 5000]

PARAMS = {
    # name : (sigma function [b], S function [MeV b], (E1, E2, E3) boundaries)
    'TB':   (cs.sigma_TB,   cs.S_TB,   (cs.TB_E1, cs.TB_E2, cs.TB_E3)),
    'Wang': (cs.sigma_wang, cs.S_wang, (cs.W_E1, cs.W_E2, cs.W_E3)),
    'NS':   (cs.sigma_NS,   cs.S_NS,   (cs.NS_E1, cs.NS_E2, cs.NS_E3)),
}
XS_SWITCH = {'TB': 'TB', 'Wang': 'wang', 'NS': 'NS'}


def segment(E, bounds):
    E1, E2, E3 = bounds
    if 0 < E <= E1:
        return 'S1'
    if E1 < E <= E2:
        return 'S2'
    if E2 < E <= E3:
        return 'S3'
    return 'outside(sigma=0 in code)'


def reactivity(xs, T, **kw):
    """Call the production integrator with CROSS_SECTION temporarily set."""
    old = cs.CROSS_SECTION
    cs.CROSS_SECTION = xs
    try:
        return float(cs.sigma_v_TB_numerical(T, **kw)[0])
    finally:
        cs.CROSS_SECTION = old


def section(title):
    print('\n' + '=' * 78)
    print(title)
    print('=' * 78)


# ----------------------------------------------------------------------
# 1. sigma(E) table
# ----------------------------------------------------------------------
def sigma_table():
    section('1. sigma(E) [mb] and S(E) [MeV b] at CM energies (straight from code)')
    E = np.array(E_TABLE_KEV, dtype=float)
    cols = {}
    for name, (sig, S, bnd) in PARAMS.items():
        cols['sigma_' + name + '_mb'] = sig(E) * 1e3        # b -> mb
        cols['S_' + name + '_MeVb'] = S(E)
        cols['segment_' + name] = [segment(e, bnd) for e in E]

    # self-consistency: sigma = S/E[MeV] exp(-sqrt(E_G/E)) inside the domain
    for name, (sig, S, bnd) in PARAMS.items():
        inside = E <= bnd[2]
        rec = S(E[inside]) / (E[inside] / 1e3) * np.exp(-np.sqrt(cs.E_G_keV / E[inside]))
        assert np.allclose(rec, sig(E[inside]), rtol=1e-12), name

    header = ['E_cm_keV',
              'sigma_TB_mb', 'sigma_Wang_mb', 'sigma_NS_mb',
              'S_TB_MeVb', 'S_Wang_MeVb', 'S_NS_MeVb',
              'segment_TB', 'segment_Wang', 'segment_NS']
    with open(OUT_CSV, 'w', newline='', encoding='utf-8') as fh:
        w = csv.writer(fh)
        w.writerow(header)
        for i, e in enumerate(E_TABLE_KEV):
            row = [e]
            for h in header[1:7]:
                row.append('%.6g' % cols[h][i])
            for h in header[7:]:
                row.append(cols[h][i])
            w.writerow(row)

    print(f"E_G = {cs.E_G_keV:.3f} keV,  mu c^2 = {cs.mu_pB11_keV/1e3:.4f} MeV, "
          f"Q = {cs.Q_pB11_keV:.2f} keV")
    print("Segment boundaries (keV)  E1 / E2 / E3(upper bound of sigma; sigma=0 above):")
    for name, (_, _, b) in PARAMS.items():
        print(f"   {name:5s}: {b[0]:g} / {b[1]:g} / {b[2]:g}")
    print(f"\n{'E_cm':>6} | {'sTB(mb)':>10} {'sWang(mb)':>10} {'sNS(mb)':>10} | "
          f"{'S_TB':>8} {'S_Wang':>8} {'S_NS':>8}  (MeV b)")
    print('-' * 78)
    for i, e in enumerate(E_TABLE_KEV):
        print(f"{e:>6} | {cols['sigma_TB_mb'][i]:>10.4g} {cols['sigma_Wang_mb'][i]:>10.4g} "
              f"{cols['sigma_NS_mb'][i]:>10.4g} | {cols['S_TB_MeVb'][i]:>8.4g} "
              f"{cols['S_Wang_MeVb'][i]:>8.4g} {cols['S_NS_MeVb'][i]:>8.4g}"
              + ('   [NS outside 3500 keV domain -> 0]' if e > cs.NS_E3 else ''))
    print(f"\n[OK] wrote {OUT_CSV}")


# ----------------------------------------------------------------------
# 2. Integrator limits / quadrature, read from the code itself
# ----------------------------------------------------------------------
def integrator_report():
    section('2. sigma_v_TB_numerical: integration limits and quadrature (from source)')
    f = cs.sigma_v_TB_numerical
    print('signature :', f.__name__ + str(inspect.signature(f)))
    src_lines, start = inspect.getsourcelines(f)
    keys = ('logspace', 'linspace', 'unique', 'trapezoid', 'sigma_fusion',
            'prefactor =', 'boltz =')
    for k, line in enumerate(src_lines):
        if any(key in line for key in keys):
            print(f"  cross_sections.py:{start + k:<4d} {line.strip()}")
    print('\nsigma(E) used by the integrator = cross_sections.sigma_fusion, '
          f'selected by CROSS_SECTION (module default = "{cs.CROSS_SECTION}").')
    print('sigma_* functions return 0 for E <= 0.5 keV (mask "E > 0.5").')

    # Reconstruct the default grid exactly as the code does and verify it
    # reproduces the code's reactivity to machine precision.
    n_points, E_max = 10000, 9760.0
    E_low = np.logspace(np.log10(0.5), np.log10(50), 500)
    E_mid = np.linspace(50, 2000, n_points // 2)
    E_high = np.linspace(2000, E_max, n_points // 2)
    grid = np.unique(np.concatenate([E_low, E_mid, E_high]))
    print(f"\nDefault grid: lower limit {grid[0]:g} keV, upper limit {grid[-1]:g} keV, "
          f"{grid.size} unique nodes")
    print(f"  0.5-50 keV  : 500 log-spaced nodes")
    print(f"  50-2000 keV : {n_points//2} linear nodes, dE = {(2000-50)/(n_points//2-1):.4f} keV")
    print(f"  2000-{E_max:g} keV: {n_points//2} linear nodes, dE = {(E_max-2000)/(n_points//2-1):.4f} keV")
    print('  quadrature  : composite trapezoid (np.trapezoid) of sigma*E*exp(-E/T) dE in CGS,')
    print('                prefactor sqrt(8/(pi mu)) T^-3/2')

    def replica(xs, T, lo_cut=None, hi_cut=None):
        old = cs.CROSS_SECTION
        cs.CROSS_SECTION = xs
        try:
            g = grid
            if lo_cut is not None:
                g = g[g >= lo_cut]
            if hi_cut is not None:
                g = g[g <= hi_cut]
            sig = cs.sigma_fusion(g) * cs.barn_cm2
            Ee = g * cs.keV_to_erg
            I = np.trapezoid(sig * Ee * np.exp(-g / T), Ee)
            return np.sqrt(8.0 / (np.pi * cs.mu_pB11_g)) / (T * cs.keV_to_erg)**1.5 * I
        finally:
            cs.CROSS_SECTION = old

    for xs in ('TB', 'wang', 'NS'):
        a, b = replica(xs, 300.0), reactivity(xs, 300.0)
        assert abs(a / b - 1) < 1e-12, (xs, a, b)
    print('  [check] grid reconstruction reproduces sigma_v_TB_numerical(300) to <1e-12 for TB/Wang/NS')

    # Fraction of the T=300 keV integral from sub-ranges of the default grid
    print('\nShare of <sigma v>(T) from energy sub-ranges (default grid, trapezoid on sub-grid):')
    print(f"{'param':>6} {'T':>5} | {'E<50 keV':>10} {'E>2000':>10} {'E>3000':>10} {'E>5000':>10}")
    for xs in ('TB', 'wang', 'NS'):
        for T in (300.0, 600.0):
            tot = replica(xs, T)
            fr_lo = replica(xs, T, hi_cut=50.0) / tot
            fr = [replica(xs, T, lo_cut=c) / tot for c in (2000.0, 3000.0, 5000.0)]
            print(f"{xs:>6} {T:>5.0f} | {fr_lo:>10.2e} {fr[0]:>10.2e} {fr[1]:>10.2e} {fr[2]:>10.2e}")


# ----------------------------------------------------------------------
# 3. Upper-limit and resolution convergence of <sigma v>
# ----------------------------------------------------------------------
def convergence_report():
    section('3. <sigma v> convergence: upper limit E_max and node count (production integrator)')
    E_max_list = [3000.0, 5000.0, 9760.0, 15000.0]
    print('Upper limit (n_points = 10000 default):')
    print(f"{'param':>6} {'T(keV)':>7} | " + ' '.join(f"{'Emax=%g' % e:>13}" for e in E_max_list)
          + ' | max rel. dev. from 9760')
    for xs in ('TB', 'wang', 'NS'):
        for T in (300.0, 600.0):
            vals = [reactivity(xs, T, E_max_keV=e) for e in E_max_list]
            ref = vals[E_max_list.index(9760.0)]
            dev = max(abs(v / ref - 1) for v in vals[1:])   # 5, 9.76, 15 MeV
            print(f"{xs:>6} {T:>7.0f} | " + ' '.join(f"{v:>13.6e}" for v in vals)
                  + f" | {dev:.2e} (5-15 MeV)")
    print('(dev computed over E_max = 5, 9.76, 15 MeV; 3 MeV column shown for reference)')

    print('\nNode count at E_max = 9760 keV, T = 300 keV:')
    n_list = [2000, 5000, 10000, 40000]
    print(f"{'param':>6} | " + ' '.join(f"{'n=%d' % n:>13}" for n in n_list))
    for xs in ('TB', 'wang', 'NS'):
        vals = [reactivity(xs, 300.0, n_points=n) for n in n_list]
        print(f"{xs:>6} | " + ' '.join(f"{v:>13.6e}" for v in vals)
              + f"   rel(10000 vs 40000) = {vals[2]/vals[3]-1:+.2e}")

    # Independent adaptive cross-check (scipy.quad, breakpoints at resonances)
    print('\nIndependent check: scipy.integrate.quad on [0.5 keV, upper bound of sigma],')
    print('with breakpoints at the S-factor resonance/segment energies, T = 300 keV:')
    pts = {
        'TB':   [cs.TB_EL, cs.TB_E1, cs.TB_E2] + list(cs.TB_E),
        'wang': [cs.W_EL, cs.W_E1, cs.W_E2] + list(cs.W_E),
        'NS':   [cs.NS_EL, cs.NS_E1, cs.NS_E2] + list(cs.NS_E),
    }
    sig_fn = {'TB': cs.sigma_TB, 'wang': cs.sigma_wang, 'NS': cs.sigma_NS}
    up = {'TB': cs.TB_E3, 'wang': cs.W_E3, 'NS': cs.NS_E3}
    T = 300.0
    for xs in ('TB', 'wang', 'NS'):
        fn = sig_fn[xs]
        integrand = lambda e: float(fn(e)[0]) * e * np.exp(-e / T)   # b keV
        val, err = quad(integrand, 0.5, up[xs], points=sorted(pts[xs]), limit=2000,
                        epsabs=0, epsrel=1e-10)
        # convert: b keV * keV -> cm^2 erg^2
        I = val * cs.barn_cm2 * cs.keV_to_erg**2
        sv = np.sqrt(8.0 / (np.pi * cs.mu_pB11_g)) / (T * cs.keV_to_erg)**1.5 * I
        prod = reactivity(xs, T)
        print(f"{xs:>6}: quad = {sv:.6e} cm^3/s (upper {up[xs]:g} keV), "
              f"production = {prod:.6e}, rel = {prod/sv-1:+.2e}")


# ----------------------------------------------------------------------
# 4. Alpha-source normalization (R2.3)
# ----------------------------------------------------------------------
def alpha_source_report():
    section('4. Alpha-source normalization: alpha_source.S_alpha_source_normalized')
    S = als.S_alpha_source_normalized
    print('signature :', S.__name__ + str(inspect.signature(S)))
    E = np.linspace(0.0, 20000.0, 400001)          # 0.05 keV spacing
    print(f"{'T_i(keV)':>8} | {'int S dE':>10} {'quad':>10} | {'<E> (keV)':>10} | "
          f"{'3<E>/Q':>7} | local maxima of S (keV) [S in 1/keV]")
    for Ti in (0.0, 180.0, 300.0):
        s = S(E, T_i_keV=Ti)
        I = np.trapezoid(s, E)
        Iq = quad(lambda x: float(S(x, T_i_keV=Ti)[0]), 0.0, 20000.0,
                  points=[800, 2200, 3700], limit=500)[0]
        Emean = np.trapezoid(E * s, E) / I
        imax = [i for i in range(1, E.size - 1) if s[i] > s[i - 1] and s[i] >= s[i + 1]]
        peaks = ', '.join(f"{E[i]:.0f} [{s[i]:.3e}]" for i in imax)
        print(f"{Ti:>8.0f} | {I:>10.6f} {Iq:>10.6f} | {Emean:>10.1f} | "
              f"{3*Emean/als.Q_pB11_keV:>7.4f} | {peaks}")
    print(f"(Q used in alpha_source.py = {als.Q_pB11_keV:g} keV; Q/3 = {als.E_alpha_avg_keV:.1f} keV)")

    # Component weights read from the function source (no transcription)
    src = inspect.getsource(S)
    print('\nComponent definitions (source lines of S_alpha_source_normalized):')
    for line in src.splitlines():
        ls = line.strip()
        if ls.startswith(('E_peak', 'sigma_', 'weight_')):
            print('   ', ls)

    # Rate normalization: alpha_source_rate = k * n_p n_B <sigma v>
    n_p, n_B, T = 8.5e13, 1.5e13, 300.0
    k = als.alpha_source_rate(n_p, n_B, T) / (n_p * n_B * cs.sigma_v_TB_numerical(T)[0])
    print(f"\nalpha_source_rate(n_p,n_B,T) / (n_p n_B <sigma v>) = {k:.6f}  "
          '(alphas per fusion event)')
    for line in inspect.getsource(als.alpha_source_rate).splitlines():
        if 'return' in line:
            print('    alpha_source.py:', line.strip())
    print('=> S_alpha is normalized to 1 per alpha (integral over E_alpha);')
    print('   the factor 3 (alphas per reaction) sits in alpha_source_rate.')

    # Where is the spectrum (and the alpha source) actually used?
    print('\nCall sites (scan of src/ and scripts/, definitions excluded):')
    root = os.path.normpath(os.path.join(_THIS, '..'))
    pats = ('S_alpha_source_normalized(', 'alpha_source_rate(',
            'E_birth_erg = E_alpha_avg_keV', 'n_alpha_target = n_alpha_over_ne')
    me = os.path.basename(__file__)
    for sub in ('src', 'scripts'):
        d = os.path.join(root, sub)
        for fn in sorted(os.listdir(d)):
            if not fn.endswith('.py') or fn == me:
                continue
            with open(os.path.join(d, fn), encoding='utf-8') as fh:
                for n, line in enumerate(fh, 1):
                    s = line.strip()
                    if s.startswith('def ') or s.startswith('#'):
                        continue
                    if any(p in s for p in pats):
                        print(f"   {sub}/{fn}:{n}: {s}")


if __name__ == '__main__':
    sigma_table()
    integrator_report()
    convergence_report()
    alpha_source_report()
