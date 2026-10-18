#!/usr/bin/env python3
"""
sobol_indices.py — variance-based global sensitivity of the four-term net-power
budget, and the "what would it take" requirement frontier.

Model: alpha_channeling_montecarlo.budget_ratios (the same function the 4.19e6
combinatorial scan uses), output Y = P_net/P_brems, over the Table 4 lever box.

Sobol' indices (Saltelli et al., Comput. Phys. Commun. 181, 259 (2010)):
    first order  S_i  = mean[ f(B) (f(A_B^i) - f(A)) ] / V
    total        ST_i = mean[ (f(A) - f(A_B^i))^2 ] / (2 V)          (Jansen)
with A, B the two halves of a scrambled 2d-dimensional Sobol' sequence
(N = 2^m rows each) and V = Var[f(A) ∪ f(B)]; 95% intervals by bootstrap over
rows.

Requirement frontier: max Y over the box (best of a 2^20 Sobol' sample, then
bounded L-BFGS-B polish), then each technology lever is pushed beyond its
Table 4 ceiling to its physical limit with all other levers free inside the box;
the value at which max Y = 0 is reported (bisection), or "not reached".

Usage:  python sobol_indices.py [--log2-n 15]
Outputs (figures/): sobol_indices.csv, sobol_indices.png/.pdf,
                    requirement_frontier.csv
"""
import argparse
import csv
import io
import os
import sys

import numpy as np

_THIS = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _THIS)
_real = sys.stdout
sys.stdout = io.StringIO()
import alpha_channeling_montecarlo as acm      # noqa: E402
sys.stdout = _real

import matplotlib                              # noqa: E402
matplotlib.use('Agg')
import matplotlib.pyplot as plt                # noqa: E402
from scipy.optimize import minimize           # noqa: E402
from scipy.stats import qmc                   # noqa: E402

NAMES = acm.LEVER_NAMES
LO, HI = acm.LEVER_LO, acm.LEVER_HI
D = len(NAMES)
SYM = {'Ti': '$T_i$', 'tau': '$T_e/T_i$', 'f_B': '$f_B$', 'r_ash': '$n_\\alpha/n_e$',
       'eta_ch': '$\\eta_\\mathrm{ch}$', 'f_tail': '$f_\\mathrm{tail}$',
       'eta_drive': '$\\eta_\\mathrm{drive}$', 'f_imp': '$f_\\mathrm{imp}$',
       'xi_sync': '$\\xi_\\mathrm{sync}$'}
DISP = {'wang': 'Wang', 'TB': 'TB'}
BLUE, ORANGE = '#2a78d6', '#eb6834'          # validated categorical slots 1-2
INK, INK2, GRID = '#0b0b0b', '#52514e', '#e4e3df'


def model(interp, xs, Zimp, variant):
    return lambda X: acm.budget_ratios(X, xs, Zimp, interp)[variant]


def sobol(f, m, seed, n_boot=300):
    N = 2 ** m
    u = qmc.Sobol(d=2 * D, scramble=True, seed=seed).random_base2(m)
    A = LO + u[:, :D] * (HI - LO)
    B = LO + u[:, D:] * (HI - LO)
    fA, fB = f(A), f(B)
    fAB = np.empty((D, N))
    for i in range(D):
        ABi = A.copy()
        ABi[:, i] = B[:, i]
        fAB[i] = f(ABi)

    def est(idx):
        a, b, ab = fA[idx], fB[idx], fAB[:, idx]
        V = np.var(np.concatenate([a, b]))
        S1 = np.mean(b * (ab - a), axis=1) / V
        ST = 0.5 * np.mean((a - ab) ** 2, axis=1) / V
        return S1, ST
    S1, ST = est(np.arange(N))
    rng = np.random.default_rng(seed + 1)
    boots = [est(rng.integers(0, N, N)) for _ in range(n_boot)]
    bS1 = np.array([b[0] for b in boots])
    bST = np.array([b[1] for b in boots])
    ci = lambda arr: (np.percentile(arr, 2.5, axis=0), np.percentile(arr, 97.5, axis=0))
    return dict(S1=S1, ST=ST, S1_ci=ci(bS1), ST_ci=ci(bST), mean=float(np.mean(fA)),
                std=float(np.std(fA)), N=N)


def maximize(f, lo, hi, seed, m=20):
    u = qmc.Sobol(d=D, scramble=True, seed=seed).random_base2(m)
    X = lo + u * (hi - lo)
    y = f(X)
    best = []
    for k in np.argsort(y)[-8:]:                          # polish the 8 best starts
        r = minimize(lambda x: -float(f(x[None, :])[0]), X[k], method='L-BFGS-B',
                     bounds=list(zip(lo, hi)))
        best.append((-r.fun, r.x))
    return max(best, key=lambda t: t[0])


TECH = [('eta_ch', 1.0), ('f_tail', 1.0), ('eta_drive', 1.0)]


def frontier(f, seed):
    ymax, xbest = maximize(f, LO, HI, seed)
    rows = [('box (Table 4)', '', '', f'{ymax:.4f}',
             ';'.join(f'{n}={v:.4g}' for n, v in zip(NAMES, xbest)))]
    for name, cap in TECH:
        j = NAMES.index(name)

        def ymax_at(v):
            lo, hi = LO.copy(), HI.copy()
            lo[j] = hi[j] = v
            return maximize(f, lo, hi, seed, m=16)[0]
        y_cap = ymax_at(cap)
        if y_cap < 0:
            rows.append((name, f'{HI[j]:g}', 'not reached', f'{y_cap:.4f}',
                         f'max at {name}={cap:g} (physical limit)'))
            continue
        # minimal value of this lever (others free in the box) giving max Y = 0,
        # searched over [Table-4 floor, physical limit]
        a, b = LO[j], cap
        if ymax_at(a) >= 0:
            rows.append((name, f'{HI[j]:g}', f'<= {a:g}', f'{y_cap:.4f}',
                         'positive already at the Table-4 floor'))
            continue
        for _ in range(25):
            mid = 0.5 * (a + b)
            (a, b) = (mid, b) if ymax_at(mid) < 0 else (a, mid)
        rows.append((name, f'{HI[j]:g}', f'{b:.4f}', f'{y_cap:.4f}',
                     f'max at {name}={cap:g}'))
    lo, hi = LO.copy(), HI.copy()
    for name, cap in TECH:
        j = NAMES.index(name)
        lo[j] = hi[j] = cap
    y_all = maximize(f, lo, hi, seed, m=16)[0]
    rows.append(('all three at physical limit', '', '', f'{y_all:.4f}',
                 'eta_ch=f_tail=eta_drive=1'))
    return rows


def plot(res, path):
    cases = [k for k in res]
    order = np.argsort(-res[cases[0]]['ST'])
    fig, axes = plt.subplots(1, len(cases), figsize=(4.2 * len(cases), 4.2), sharey=True)
    axes = np.atleast_1d(axes)
    y = np.arange(D)
    h = 0.36
    for ax, key in zip(axes, cases):
        r = res[key]
        for off, lab, col, val, ci in ((-h / 2, 'first order $S_i$', BLUE, r['S1'], r['S1_ci']),
                                       (h / 2, 'total $S_{T,i}$', ORANGE, r['ST'], r['ST_ci'])):
            v = np.clip(val[order], 0, None)
            lo_e = v - np.clip(ci[0][order], 0, None)
            hi_e = np.clip(ci[1][order], 0, None) - v
            ax.barh(y + off, v, height=h * 0.92, color=col, label=lab, zorder=2)
            ax.errorbar(v, y + off, xerr=[np.clip(lo_e, 0, None), np.clip(hi_e, 0, None)],
                        fmt='none', ecolor=INK2, elinewidth=0.8, capsize=1.5, zorder=3)
        ax.set_yticks(y)
        ax.set_yticklabels([SYM[NAMES[i]] for i in order], color=INK)
        ax.invert_yaxis()
        ax.set_xlim(0, 1)
        ax.set_xlabel('Sobol′ index of $P_\\mathrm{net}/P_\\mathrm{brems}$', color=INK2)
        xs, Z, vi = key
        ax.set_title(f'{DISP[xs]}, $Z_\\mathrm{{imp}}={Z}$, strict accounting', fontsize=10, color=INK)
        ax.grid(axis='x', color=GRID, lw=0.6, zorder=0)
        for s in ('top', 'right'):
            ax.spines[s].set_visible(False)
    axes[0].legend(frameon=False, loc='upper right', fontsize=9)
    fig.tight_layout()
    fig.savefig(path + '.png', dpi=300)
    fig.savefig(path + '.pdf')
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--log2-n', type=int, default=15)
    ap.add_argument('--seed', type=int, default=20261018)
    ap.add_argument('--out', default=os.path.normpath(os.path.join(_THIS, '..', 'figures')))
    a = ap.parse_args()
    interp = acm.build_interpolators()

    cases = [('wang', 6, 'ii'), ('TB', 6, 'ii')]
    extra = [('wang', 26, 'ii'), ('wang', 6, 'i')]
    res = {}
    rows = []
    for key in cases + extra:
        r = sobol(model(interp, *key), a.log2_n, a.seed)
        res[key] = r
        print(f"\n{DISP[key[0]]}, Z_imp={key[1]}, variant {key[2]}: N={r['N']} x {D + 2}, "
              f"E[Y]={r['mean']:.3f}, sd={r['std']:.3f}")
        print(f"  {'lever':<10} {'S1':>7} {'95% CI':>17} {'ST':>7} {'95% CI':>17}")
        for i in np.argsort(-r['ST']):
            print(f"  {NAMES[i]:<10} {r['S1'][i]:7.3f} [{r['S1_ci'][0][i]:6.3f},{r['S1_ci'][1][i]:6.3f}] "
                  f"{r['ST'][i]:7.3f} [{r['ST_ci'][0][i]:6.3f},{r['ST_ci'][1][i]:6.3f}]")
            rows.append([key[0], key[1], key[2], NAMES[i], f"{r['S1'][i]:.4f}",
                         f"{r['S1_ci'][0][i]:.4f}", f"{r['S1_ci'][1][i]:.4f}",
                         f"{r['ST'][i]:.4f}", f"{r['ST_ci'][0][i]:.4f}", f"{r['ST_ci'][1][i]:.4f}"])
        print(f"  sum S1 = {r['S1'].sum():.3f}  (1 - sum S1 = interaction share)")
    with open(os.path.join(a.out, 'sobol_indices.csv'), 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['cross_section', 'Z_imp', 'relax_variant', 'lever', 'S1', 'S1_lo95', 'S1_hi95',
                    'ST', 'ST_lo95', 'ST_hi95'])
        w.writerows(rows)
    plot({k: res[k] for k in cases}, os.path.join(a.out, 'sobol_indices'))
    print('\n[OK] sobol_indices.csv, sobol_indices.png/.pdf')

    frows = []
    for key in cases:
        print(f"\nREQUIREMENT FRONTIER — {DISP[key[0]]}, Z_imp={key[1]}, strict accounting")
        for r in frontier(model(interp, *key), a.seed):
            print(f"  {r[0]:<28} ceiling {r[1]:>5} -> required {r[2]:>12}   max Y at limit {r[3]:>8}   {r[4]}")
            frows.append([key[0], key[1], key[2]] + list(r))
    with open(os.path.join(a.out, 'requirement_frontier.csv'), 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['cross_section', 'Z_imp', 'relax_variant', 'lever', 'table4_ceiling',
                    'value_for_Pnet_0', 'max_ratio_at_limit', 'note'])
        w.writerows(frows)
    print('[OK] requirement_frontier.csv')


if __name__ == '__main__':
    main()
