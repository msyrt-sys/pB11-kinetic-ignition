#!/usr/bin/env python3
"""
fp_convergence.py — Fokker-Planck operator validation, grid convergence and
Coulomb-logarithm sensitivity of the staged kinetic enhancement
enh = P_F[f_FP] / P_F[Maxwell]  (referee items R1.3 / R2.5).

Operating point (as in scripts/kinetic_decomposition.py): Wang cross section,
T_i = 180 keV, f_B = 0.15, n_i = 1e14 cm^-3, n_alpha/n_e = 0.05, F_scale = 1,
self-consistent T_e from src/power_balance.find_self_consistent_Te.
Stages: (1) thermal FP, no alpha; (2) + Coulomb (Putvinski) alpha drive;
(3) + Belloni R-matrix factor.

Sections
  1. Operator validation (src/fp_solver.build_FP_operator, Chang-Cooper)
     a. Maxwell preservation, single-temperature field, N = 150..1200
        (parameters of fp_solver._test_maxwell_preservation, plus the
        operating-point temperature).
     b. Particle conservation (telescoping flux sum vs boundary flux) and the
        energy moment of L[f] vs the continuum value -4*pi*m*int v^3 J dv
        for two non-Maxwellian test distributions.
     c. Relaxation: src/fp_solver has NO time-stepping routine (only
        solve_steady_state; the module docstring mentions Crank-Nicolson but
        it is not implemented).  This script therefore relaxes with a local
        backward-Euler loop built on the production matrix from
        build_FP_operator (no source, no burnout, no alpha, single-T field).
  2. Grid convergence of the three enh stages: N, v_max/v_th, v_min/v_th and
     the alpha-speed grid (np.linspace(0.05 v_b, 1.2 v_b, 200) inside
     main_validation.fp_coupled_calculation).
  3. Coulomb-logarithm sensitivity of the FP operator (T_e held fixed), plus
     a no-burnout diagnostic.

The grid parameters of main_validation.fp_coupled_calculation are hard-coded,
so fp_enh() below mirrors that function line by line with the grids exposed.
At start-up the mirror is checked against the original at the production grid
(all three stages, two lnLambda values); the script aborts on any mismatch.
No existing file is modified.

Output: figures/fp_convergence.csv
Usage : py -3.11 scripts/fp_convergence.py
"""
import csv
import io
import os
import sys
import time

import numpy as np
from scipy.integrate import simpson
from scipy.sparse import eye as speye
from scipy.sparse.linalg import spsolve

sys.stdout.reconfigure(encoding="utf-8")

_THIS = os.path.dirname(os.path.abspath(__file__))
_SRC = os.path.normpath(os.path.join(_THIS, '..', 'src'))
_FIG = os.path.normpath(os.path.join(_THIS, '..', 'figures'))
sys.path.insert(0, _SRC)
sys.path.insert(0, _THIS)

_real = sys.stdout
sys.stdout = io.StringIO()          # several repo modules print on import
import cross_sections as cs                     # noqa: E402
import power_balance as pb                      # noqa: E402
import main_validation as mv                    # noqa: E402
import belloni_full_implementation              # noqa: E402,F401
sys.stdout = _real

from cross_sections import keV_to_erg           # noqa: E402
from collision_operators import (               # noqa: E402
    m_p_g, Z_B, D_total_thermal, F_total_thermal, coulomb_log,
)
from fp_solver import (                         # noqa: E402
    make_velocity_grid, build_FP_operator, solve_steady_state,
    maxwell_distribution, fusion_burnout_rate, chang_cooper_delta,
)
from alpha_source import (                      # noqa: E402
    alpha_source_rate, f_alpha_slowing_down, m_alpha_g, E_alpha_avg_keV,
    D_p_alpha_nonMaxwell, F_p_alpha_nonMaxwell,
    D_p_alpha_with_belloni, F_p_alpha_with_belloni,
)
from power_balance import P_fusion_kinetic      # noqa: E402

# ------------------------------------------------------------------
# Operating point
# ------------------------------------------------------------------
XS = 'wang'
TI = 180.0
F_B = 0.15
N_I = 1e14
N_ALPHA = 0.05
N_P, N_B = (1 - F_B) * N_I, F_B * N_I
N_E = N_P + Z_B * N_B
LNL_PROD = 17.0
PROD = dict(N=300, vmin=0.05, vmax=5.0, N_alpha=200)
STAGES = [('thermal FP (no alpha)', dict(include_alpha=False, include_belloni=False)),
          ('+ Coulomb (Putvinski) alpha', dict(include_alpha=True, include_belloni=False)),
          ('+ Belloni R-matrix', dict(include_alpha=True, include_belloni=True))]
STAGE_TAG = ['stage1_thermal', 'stage2_coulomb_alpha', 'stage3_belloni']

ROWS = []


def add_row(section, case, stage='', N='', vmin='', vmax='', N_alpha='', lnL='',
            metric='', value=None, ref=None, rel=None):
    def fmt(x, spec):
        return '' if x is None or x == '' else format(x, spec)
    ROWS.append([section, case, stage, N, fmt(vmin, 'g'), fmt(vmax, 'g'), N_alpha,
                 fmt(lnL, '.4g'), metric, fmt(value, '.6e') if metric != 'enh' else fmt(value, '.6f'),
                 fmt(ref, '.6f'), fmt(rel, '+.4e')])


def v_thermal(T_keV, m=m_p_g):
    return np.sqrt(2 * T_keV * keV_to_erg / m)


# ------------------------------------------------------------------
# Mirror of main_validation.fp_coupled_calculation with exposed grids
# ------------------------------------------------------------------
def fp_case(Ti, Te, n_p, n_B, lnL=17.0, include_alpha=True, include_belloni=True,
            n_alpha_over_ne=0.05, N=300, vmin=0.05, vmax=5.0, N_alpha=200,
            burnout=True):
    """Build the production FP problem (identical to fp_coupled_calculation
    except that N, v_min/v_th, v_max/v_th, the alpha-grid size and the burnout
    switch are parameters).  Returns a dict of operator ingredients."""
    n_e = n_p + Z_B * n_B
    v_th_p = v_thermal(Ti)
    v, dv = make_velocity_grid(vmin * v_th_p, vmax * v_th_p, N=N)
    D_th = D_total_thermal(v, n_p, n_B, n_e, Ti, Ti, Te, lnL)
    F_th = F_total_thermal(v, n_p, n_B, n_e, Ti, Ti, Te, lnL)
    D_a = np.zeros_like(v)
    F_a = np.zeros_like(v)
    if include_alpha:
        S_alpha_total = alpha_source_rate(n_p, n_B, Ti)
        v_birth = np.sqrt(2 * E_alpha_avg_keV * keV_to_erg / m_alpha_g)
        va = np.linspace(0.05 * v_birth, 1.2 * v_birth, N_alpha)
        fa = f_alpha_slowing_down(va, S_alpha_total, n_e, Te, n_p, n_B, Ti, Ti,
                                  v_birth_cm_s=v_birth, lnLambda=lnL)
        n_t = n_alpha_over_ne * n_e
        n_c = np.trapezoid(4 * np.pi * va**2 * fa, va)
        if n_c > 0:
            fa = fa * (n_t / n_c)
        full = os.environ.get('USE_FULL_TRUBNIKOV', '0') == '1'
        if include_belloni:
            D_a = D_p_alpha_with_belloni(v, va, fa, Ti, lnL, use_full_trubnikov=full)
            F_a = F_p_alpha_with_belloni(v, va, fa, Ti, lnL, use_full_trubnikov=full)
        else:
            D_a = D_p_alpha_nonMaxwell(v, va, fa, lnL)
            F_a = F_p_alpha_nonMaxwell(v, va, fa, lnL)
    D_tot = D_th + D_a
    F_tot = F_th + F_a
    if include_alpha:
        def D_fn(x):
            return D_total_thermal(x, n_p, n_B, n_e, Ti, Ti, Te, lnL) + np.interp(x, v, D_a)

        def F_fn(x):
            return F_total_thermal(x, n_p, n_B, n_e, Ti, Ti, Te, lnL) + np.interp(x, v, F_a)
    else:
        def D_fn(x):
            return D_total_thermal(x, n_p, n_B, n_e, Ti, Ti, Te, lnL)

        def F_fn(x):
            return F_total_thermal(x, n_p, n_B, n_e, Ti, Ti, Te, lnL)
    nu = fusion_burnout_rate(v, n_B) if burnout else np.zeros_like(v)
    f_M = maxwell_distribution(v, n_p, Ti, m_p_g)
    nu_typ = D_th[len(v) // 2] / v[len(v) // 2]**2   # scale is irrelevant (linear)
    S = nu_typ * f_M
    return dict(v=v, D=D_tot, F=F_tot, D_fn=D_fn, F_fn=F_fn, nu=nu, S=S, f_M=f_M,
                n_p=n_p, n_B=n_B, Ti=Ti)


def fp_enh(*args, **kw):
    c = fp_case(*args, **kw)
    v = c['v']
    f = solve_steady_state(v, c['D'], c['F'], c['S'], m_p_g, nu_fus=c['nu'],
                           D_func=c['D_fn'], F_func=c['F_fn'])
    norm = np.trapezoid(4 * np.pi * v**2 * f, v)
    if norm > 0:
        f = f * (c['n_p'] / norm)
    P_kin = P_fusion_kinetic(v, f, c['n_B'], c['Ti'])
    P_max = P_fusion_kinetic(v, c['f_M'], c['n_B'], c['Ti'])
    enh = P_kin / P_max if P_max > 0 else 1.0
    T_eff = m_p_g * np.trapezoid(4 * np.pi * v**4 * f, v) / (3 * c['n_p']) / keV_to_erg
    # shape-only enhancement: against a Maxwellian with the same mean energy
    fMe = maxwell_distribution(v, c['n_p'], T_eff, m_p_g)
    nMe = np.trapezoid(4 * np.pi * v**2 * fMe, v)
    if nMe > 0:
        fMe = fMe * (c['n_p'] / nMe)
    P_me = P_fusion_kinetic(v, fMe, c['n_B'], c['Ti'])
    LAST_SHAPE[0] = P_kin / P_me if P_me > 0 else 1.0
    return enh, T_eff


LAST_SHAPE = [float('nan')]      # shape-only enh of the most recent fp_enh() call


def quiet(fn, *a, **k):
    o = sys.stdout
    sys.stdout = io.StringIO()
    try:
        return fn(*a, **k)
    finally:
        sys.stdout = o


# ------------------------------------------------------------------
# Section 1a: Maxwell preservation
# ------------------------------------------------------------------
def maxwell_preservation(T, vmax, N, n_p=8.5e13, n_B=1.5e13, lnL=17.0):
    n_e = n_p + Z_B * n_B
    vth = v_thermal(T)
    v, _ = make_velocity_grid(0.05 * vth, vmax * vth, N=N)
    f_M = maxwell_distribution(v, 1.0, T, m_p_g)
    D = D_total_thermal(v, n_p, n_B, n_e, T, T, T, lnL)
    F = F_total_thermal(v, n_p, n_B, n_e, T, T, T, lnL)

    def D_fn(x):
        return D_total_thermal(x, n_p, n_B, n_e, T, T, T, lnL)

    def F_fn(x):
        return F_total_thermal(x, n_p, n_B, n_e, T, T, T, lnL)
    core = f_M > f_M.max() * np.exp(-9)
    core[-1] = False                                   # Dirichlet row
    out = {}
    for tag, L in (('halfpoint', build_FP_operator(v, D, F, m_p_g, D_func=D_fn, F_func=F_fn)),
                   ('linear_avg', build_FP_operator(v, D, F, m_p_g))):
        Lf = L @ f_M
        absLf = abs(L) @ f_M
        out[tag + '_rel_L2'] = np.linalg.norm(Lf[core]) / np.linalg.norm(absLf[core])
        out[tag + '_maxcore_over_maxf_per_s'] = np.max(np.abs(Lf[core])) / f_M.max()
    nu_c = D_fn(np.array([vth]))[0] / vth**2
    out['nu_coll_vth_per_s'] = nu_c
    return out


# ------------------------------------------------------------------
# Section 1b: conservation / energy moment
# ------------------------------------------------------------------
def test_functions(T, vth):
    def two_T(x):
        return 0.5 * maxwell_distribution(x, 1.0, 0.6 * T, m_p_g) + \
            0.5 * maxwell_distribution(x, 1.0, 1.5 * T, m_p_g)

    def two_T_d(x):
        T1, T2 = 0.6 * T * keV_to_erg, 1.5 * T * keV_to_erg
        return (-0.5 * m_p_g * x / T1 * maxwell_distribution(x, 1.0, 0.6 * T, m_p_g)
                - 0.5 * m_p_g * x / T2 * maxwell_distribution(x, 1.0, 1.5 * T, m_p_g))
    v0, s = 2.0 * vth, 0.4 * vth

    def shell(x):
        return np.exp(-(x - v0)**2 / (2 * s**2))

    def shell_d(x):
        return -(x - v0) / s**2 * shell(x)
    return {'two_temperature(0.6T,1.5T)': (two_T, two_T_d),
            'speed_shell(2vth,0.4vth)': (shell, shell_d)}


def conservation(case, f, fd=None):
    v = case['v']
    N = len(v)
    dv = v[1] - v[0]
    L = build_FP_operator(v, case['D'], case['F'], m_p_g,
                          D_func=case['D_fn'], F_func=case['F_fn'])
    fv = f(v)
    Lf = (L @ fv)[:N - 1]                             # drop Dirichlet row
    w = 4 * np.pi * v[:N - 1]**2 * dv
    # Chang-Cooper flux at the last interior half-point v_{N-3/2}, computed
    # independently of the matrix from D_fn, F_fn (same definitions as
    # build_FP_operator): J = alpha f_{N-1} + beta f_{N-2}
    vh = 0.5 * (v[N - 2] + v[N - 1])
    Dh = case['D_fn'](np.array([vh]))[0]
    Wh = case['F_fn'](np.array([vh]))[0] / m_p_g
    delta = 1.0 - chang_cooper_delta(Wh * dv / Dh)[0]
    J_e = (Dh / dv + Wh * delta) * fv[N - 1] + (-Dh / dv + Wh * (1.0 - delta)) * fv[N - 2]
    G_e = 4 * np.pi * vh**2 * J_e
    norm = np.sum(w * np.abs(Lf))
    dn = np.sum(w * Lf)
    res = {'particle_residual_after_boundary_flux': abs(dn - G_e) / norm,
           'boundary_flux_fraction': abs(G_e) / norm}
    if fd is not None:
        P_d = np.sum(w * 0.5 * m_p_g * v[:N - 1]**2 * Lf)
        xf = np.linspace(0.0, vh, 400001)
        J = case['D_fn'](xf) * fd(xf) + case['F_fn'](xf) / m_p_g * f(xf)
        Jvh = case['D_fn'](np.array([vh]))[0] * fd(vh) + \
            case['F_fn'](np.array([vh]))[0] / m_p_g * f(vh)
        P_c = -4 * np.pi * m_p_g * simpson(xf**3 * J, x=xf) + 2 * np.pi * m_p_g * vh**4 * Jvh
        res['energy_moment_rel_err_vs_continuum'] = abs(P_d - P_c) / abs(P_c)
        # continuum energy exchange in [0, v_min], which the grid excludes
        xl = np.linspace(0.0, v[0], 20001)
        Jl = case['D_fn'](xl) * fd(xl) + case['F_fn'](xl) / m_p_g * f(xl)
        res['energy_share_below_vmin'] = abs(-4 * np.pi * m_p_g * simpson(xl**3 * Jl, x=xl)) / abs(P_c)
    return res


# ------------------------------------------------------------------
# Section 1c: relaxation (script-local backward Euler)
# ------------------------------------------------------------------
def relaxation(N, T=TI, lnL=17.0, t_checks=(1, 10, 100, 1e3, 1e4)):
    vth = v_thermal(T)
    v, dv = make_velocity_grid(0.05 * vth, 5.0 * vth, N=N)

    def D_fn(x):
        return D_total_thermal(x, N_P, N_B, N_E, T, T, T, lnL)

    def F_fn(x):
        return F_total_thermal(x, N_P, N_B, N_E, T, T, T, lnL)
    L = build_FP_operator(v, D_fn(v), F_fn(v), m_p_g, D_func=D_fn, F_func=F_fn)
    tau = vth**2 / D_fn(np.array([vth]))[0]
    w = 4 * np.pi * v**2 * dv
    I = speye(N, format='csc')
    out = {}
    for name, (f, _) in test_functions(T, vth).items():
        fk = f(v)
        fk[-1] = 0.0
        n0 = np.sum(w * fk)
        fM = maxwell_distribution(v, 1.0, T, m_p_g)

        def l1(g):
            fm = fM * np.sum(w * g) / np.sum(w * fM)
            return np.sum(w * np.abs(g - fm)) / np.sum(w * fm)
        rec = {0: l1(fk)}
        dns = {0: 0.0}
        t, dt = 0.0, 0.01 * tau
        checks = sorted(t_checks)
        k = 0
        while k < len(checks):
            step = min(dt, checks[k] * tau - t)
            A = (I - step * L).tolil()
            A[N - 1, :] = 0.0
            A[N - 1, N - 1] = 1.0
            b = fk.copy()
            b[-1] = 0.0
            fk = spsolve(A.tocsc(), b)
            t += step
            dt *= 1.05
            if t >= checks[k] * tau * (1 - 1e-12):
                rec[checks[k]] = l1(fk)
                dns[checks[k]] = np.sum(w * fk) / n0 - 1
                k += 1
        T_eff = m_p_g * np.sum(w * v**2 * fk) / (3 * np.sum(w * fk)) / keV_to_erg
        T_eff_M = m_p_g * np.sum(w * v**2 * fM) / (3 * np.sum(w * fM)) / keV_to_erg
        out[name] = dict(l1=rec, dn=dns, T_eff=T_eff, T_eff_M_discrete=T_eff_M,
                         min_f=fk.min())
    return out, tau


# ------------------------------------------------------------------
def main():
    t_start = time.time()
    cs.CROSS_SECTION = XS
    Te = pb.find_self_consistent_Te(N_P, N_B, TI)
    print(f"Operating point: {XS}, T_i={TI:.0f} keV, T_e={Te:.4f} keV (self-consistent), "
          f"f_B={F_B}, n_i={N_I:.0e}, n_alpha/n_e={N_ALPHA}, n_e={N_E:.3e}")

    # ---------------- parity check of the mirror ----------------
    print("\n[parity] fp_enh mirror vs main_validation.fp_coupled_calculation "
          "(production grid N=300, 0.05-5 v_th, N_alpha=200)")
    max_dev = 0.0
    for lnL in (17.0, 20.0):
        for (name, kw) in STAGES:
            ref = quiet(mv.fp_coupled_calculation, TI, Te, N_P, N_B, lnLambda=lnL,
                        n_alpha_over_ne=N_ALPHA, **kw)['kinetic_enhancement']
            mine, _ = quiet(fp_enh, TI, Te, N_P, N_B, lnL=lnL, n_alpha_over_ne=N_ALPHA, **kw)
            max_dev = max(max_dev, abs(mine - ref))
            print(f"  lnL={lnL:4.1f} {name:<30s} original={ref:.10f} mirror={mine:.10f}")
    print(f"  max |mirror - original| = {max_dev:.3e}")
    if max_dev > 1e-12:
        sys.exit("ABORT: mirror does not reproduce fp_coupled_calculation")
    add_row('parity', 'mirror_vs_fp_coupled_calculation', metric='max_abs_diff_enh', value=max_dev)

    # ---------------- production values ----------------
    prod = {}
    print("\n[production] N=300, v=0.05-5 v_th, N_alpha=200, lnLambda=17")
    for (name, kw), tag in zip(STAGES, STAGE_TAG):
        enh, T_eff = quiet(fp_enh, TI, Te, N_P, N_B, lnL=LNL_PROD, n_alpha_over_ne=N_ALPHA, **kw)
        prod[tag] = enh
        print(f"  {name:<30s} enh = {enh:.5f}   (T_eff of f_p = {T_eff:.2f} keV)")
        add_row('production', 'production_grid', tag, 300, 0.05, 5.0, 200 if kw['include_alpha'] else '',
                LNL_PROD, 'enh', enh)
        add_row('production', 'production_grid', tag, 300, 0.05, 5.0, 200 if kw['include_alpha'] else '',
                LNL_PROD, 'T_eff_keV', T_eff)
        prod[tag + '_shape'] = LAST_SHAPE[0]
        print(f"  {'':<30s} shape-only enh = {LAST_SHAPE[0]:.5f}")
        add_row('production', 'production_grid', tag, 300, 0.05, 5.0, 200 if kw['include_alpha'] else '',
                LNL_PROD, 'enh_shape', LAST_SHAPE[0])
    kd = os.path.join(_FIG, 'kinetic_decomposition.csv')
    if os.path.exists(kd):
        with open(kd) as fh:
            vals = [float(r['enh']) for r in csv.DictReader(fh)]
        same = [f"{prod[t]:.5f}" == f"{x:.5f}" for t, x in zip(STAGE_TAG, vals)]
        print(f"  figures/kinetic_decomposition.csv enh = {vals}; match to 5 decimals: {same}")

    # ---------------- 1a Maxwell preservation ----------------
    print("\n[1a] Maxwell preservation, single-temperature field (T_p=T_B=T_e), "
          "n_p=8.5e13, n_B=1.5e13, lnL=17")
    print("     rel_L2 = ||L f_M||_2 / || |L| f_M ||_2 over core rows (f_M > e^-9 max), "
          "Dirichlet row excluded; also the self-test metric max|L f_M|/max f_M [1/s]")
    print(f"  {'case':<28s} {'N':>5s} {'halfpt rel_L2':>14s} {'halfpt [1/s]':>13s} "
          f"{'linavg rel_L2':>14s} {'linavg [1/s]':>13s} {'nu_coll(vth)':>13s}")
    for label, T, vmax in (('selftest_T300_vmax4', 300.0, 4.0), ('oppoint_T180_vmax5', TI, 5.0)):
        for N in (150, 300, 600, 1200):
            r = maxwell_preservation(T, vmax, N)
            print(f"  {label:<28s} {N:>5d} {r['halfpoint_rel_L2']:>14.3e} "
                  f"{r['halfpoint_maxcore_over_maxf_per_s']:>13.3e} {r['linear_avg_rel_L2']:>14.3e} "
                  f"{r['linear_avg_maxcore_over_maxf_per_s']:>13.3e} {r['nu_coll_vth_per_s']:>13.3e}")
            for m in ('halfpoint_rel_L2', 'halfpoint_maxcore_over_maxf_per_s',
                      'linear_avg_rel_L2', 'linear_avg_maxcore_over_maxf_per_s'):
                add_row('1a_maxwell', label, '', N, 0.05, vmax, '', 17.0, m, r[m])

    # ---------------- 1b conservation ----------------
    print("\n[1b] Particle conservation / energy moment of the production stage-1 operator "
          f"(T_i={TI:.0f}, T_e={Te:.2f} keV, lnL=17, 0.05-5 v_th)")
    print("     particle residual = |sum_i 4pi v_i^2 dv (Lf)_i - 4pi v_e^2 J_e| / sum_i 4pi v_i^2 dv |(Lf)_i|")
    print("     energy err = |discrete energy moment - continuum (-4pi m int_0^v_e v^3 J dv + boundary)| / |continuum|;"
          " share<vmin = |continuum part from [0, v_min]| / |continuum| (excluded by the grid)")
    print(f"  {'test f':<28s} {'N':>5s} {'particle res':>13s} {'bdry flux frac':>15s} {'energy rel err':>15s}"
          f" {'share<vmin':>11s}")
    vth = v_thermal(TI)
    tf = test_functions(TI, vth)
    for name, (f, fd) in tf.items():
        for N in (150, 300, 600, 1200):
            c = fp_case(TI, Te, N_P, N_B, lnL=17.0, include_alpha=False, include_belloni=False,
                        N=N)
            r = conservation(c, f, fd)
            print(f"  {name:<28s} {N:>5d} {r['particle_residual_after_boundary_flux']:>13.3e} "
                  f"{r['boundary_flux_fraction']:>15.3e} {r['energy_moment_rel_err_vs_continuum']:>15.3e}"
                  f" {r['energy_share_below_vmin']:>11.3e}")
            for m, val in r.items():
                add_row('1b_conservation', name + '|stage1_operator', '', N, 0.05, 5.0, '', 17.0, m, val)
    c3 = quiet(fp_case, TI, Te, N_P, N_B, lnL=17.0, n_alpha_over_ne=N_ALPHA,
               include_alpha=True, include_belloni=True, N=300)
    for name, (f, fd) in tf.items():
        r = conservation(c3, f, None)
        print(f"  {name + ' [stage-3 op]':<28s} {300:>5d} {r['particle_residual_after_boundary_flux']:>13.3e} "
              f"{r['boundary_flux_fraction']:>15.3e} {'n/a':>15s}")
        for m, val in r.items():
            add_row('1b_conservation', name + '|stage3_operator', '', 300, 0.05, 5.0, 200, 17.0, m, val)

    # ---------------- 1c relaxation ----------------
    print("\n[1c] Relaxation (fp_solver has no time stepper; script-local backward Euler on the "
          "build_FP_operator matrix, dt_0=0.01 tau growing x1.05/step; single-T field "
          f"T={TI:.0f} keV, no source/burnout/alpha, 0.05-5 v_th)")
    print("     rel L1 = sum w|f - c f_M(T)| / sum w c f_M(T), w = 4pi v^2 dv, c matches density")
    for N in (300, 1200):
        out, tau = relaxation(N)
        print(f"  N={N}: tau = v_th^2/D(v_th) = {tau:.4e} s")
        for name, r in out.items():
            l1s = '  '.join(f"t={k:g}tau:{val:.3e}" for k, val in r['l1'].items())
            dns = '  '.join(f"t={k:g}tau:{val:+.2e}" for k, val in r['dn'].items() if k)
            print(f"    {name:<28s} rel L1: {l1s}")
            print(f"    {'':<28s} density change: {dns}")
            print(f"    {'':<28s} final T_eff={r['T_eff']:.6f} keV (T_eff of discrete f_M(T) on the same grid: "
                  f"{r['T_eff_M_discrete']:.6f}), min f={r['min_f']:.2e}")
            for k, val in r['l1'].items():
                add_row('1c_relaxation', f"{name}|t={k:g}tau", '', N, 0.05, 5.0, '', 17.0,
                        'rel_L1_vs_Maxwell_T_field', val)
                if k:
                    add_row('1c_relaxation', f"{name}|t={k:g}tau", '', N, 0.05, 5.0, '', 17.0,
                            'density_change', r['dn'][k])
            add_row('1c_relaxation', f"{name}|final", '', N, 0.05, 5.0, '', 17.0,
                    'T_eff_final_over_T_eff_discrete_Maxwell_minus_1', r['T_eff'] / r['T_eff_M_discrete'] - 1)

    # ---------------- 2 grid convergence ----------------
    print("\n[2] Grid convergence of enh (lnL=17); rel = enh/enh_production - 1")
    dv_prod = (PROD['vmax'] - PROD['vmin']) / (PROD['N'] - 1)
    cases = []
    for N in (150, 300, 600, 1200):
        cases.append(('N_scan', dict(N=N, vmin=0.05, vmax=5.0, N_alpha=200)))
    for vmax in (4.0, 5.0, 6.0, 7.0):
        cases.append(('vmax_scan_N600', dict(N=600, vmin=0.05, vmax=vmax, N_alpha=200)))
    for vmax in (4.0, 5.0, 6.0, 7.0):
        Nf = 1 + int(round((vmax - 0.05) / dv_prod))
        cases.append(('vmax_scan_fixed_dv', dict(N=Nf, vmin=0.05, vmax=vmax, N_alpha=200)))
    for vmin in (0.02, 0.05):
        cases.append(('vmin_scan_N300', dict(N=300, vmin=vmin, vmax=5.0, N_alpha=200)))
    for Na in (100, 200, 400):
        cases.append(('alpha_grid_scan', dict(N=300, vmin=0.05, vmax=5.0, N_alpha=Na)))
    cases.append(('combined_fine', dict(N=1200, vmin=0.02, vmax=7.0, N_alpha=400)))
    print(f"  {'scan':<20s} {'N':>5s} {'vmin':>5s} {'vmax':>5s} {'N_a':>4s} | "
          + ' | '.join(f"{t:>34s}" for t in ('stage1 enh (rel) T_eff', 'stage2 enh (rel) T_eff',
                                              'stage3 enh (rel) T_eff')))
    for scan, g in cases:
        cells = []
        for (name, kw), tag in zip(STAGES, STAGE_TAG):
            if scan == 'alpha_grid_scan' and not kw['include_alpha']:
                cells.append(f"{'(no alpha grid)':>34s}")
                continue
            enh, T_eff = quiet(fp_enh, TI, Te, N_P, N_B, lnL=LNL_PROD, n_alpha_over_ne=N_ALPHA,
                               N=g['N'], vmin=g['vmin'], vmax=g['vmax'], N_alpha=g['N_alpha'], **kw)
            rel = enh / prod[tag] - 1
            cells.append(f"{enh:>10.6f} ({rel:+.3e}) {T_eff:6.2f}")
            na = g['N_alpha'] if kw['include_alpha'] else ''
            add_row('2_grid', scan, tag, g['N'], g['vmin'], g['vmax'], na, LNL_PROD, 'enh', enh,
                    prod[tag], rel)
            add_row('2_grid', scan, tag, g['N'], g['vmin'], g['vmax'], na, LNL_PROD, 'T_eff_keV', T_eff)
            add_row('2_grid', scan, tag, g['N'], g['vmin'], g['vmax'], na, LNL_PROD, 'enh_shape',
                    LAST_SHAPE[0], prod[tag + '_shape'], LAST_SHAPE[0] / prod[tag + '_shape'] - 1)
        print(f"  {scan:<20s} {g['N']:>5d} {g['vmin']:>5.2f} {g['vmax']:>5.1f} {g['N_alpha']:>4d} | "
              + ' | '.join(cells))

    # ---------------- 3 Coulomb logarithm ----------------
    lnL_ii = coulomb_log(N_E, TI, 'ii')
    lnL_ei = float(pb.coulomb_log_ei(N_E, Te))
    print(f"\n[3] Coulomb-log sensitivity (T_e fixed at {Te:.4f} keV; production grid)")
    print(f"  NRL ion-ion value used: collision_operators.coulomb_log(n_e={N_E:.3e}, T={TI:.0f} keV, 'ii')"
          f" = {lnL_ii:.4f}   [formula 23 - ln(2 n^0.5 / T_eV^1.5)]")
    print(f"  (info only: power_balance.coulomb_log_ei(n_e, T_e) = {lnL_ei:.4f})")
    for burn in (True, False):
        lab = 'with burnout (production)' if burn else 'DIAGNOSTIC: burnout switched off'
        print(f"  -- {lab}")
        lnLs = (15.0, 17.0, 20.0, lnL_ii)
        raw = {t: [] for t in STAGE_TAG}
        for lnL in lnLs:
            cells = []
            for (name, kw), tag in zip(STAGES, STAGE_TAG):
                enh, _ = quiet(fp_enh, TI, Te, N_P, N_B, lnL=lnL, n_alpha_over_ne=N_ALPHA,
                               burnout=burn, **kw)
                cells.append((tag, enh, LAST_SHAPE[0]))
                raw[tag].append(enh)
            row = []
            for tag, enh, shp in cells:
                base = prod[tag] if burn else None
                rel = enh / base - 1 if burn else None
                row.append(f"{enh:.6f}" + (f" ({rel:+.3e})" if burn else ''))
                add_row('3_lnLambda' if burn else '3_lnLambda_noburnout_diag',
                        'NRL_ii' if lnL == lnL_ii else f"lnL={lnL:g}", tag, 300, 0.05, 5.0,
                        200 if tag != 'stage1_thermal' else '', lnL, 'enh', enh,
                        base, rel)
                if burn:
                    sb = prod[tag + '_shape']
                    add_row('3_lnLambda', 'NRL_ii' if lnL == lnL_ii else f"lnL={lnL:g}", tag, 300,
                            0.05, 5.0, 200 if tag != 'stage1_thermal' else '', lnL, 'enh_shape',
                            shp, sb, shp / sb - 1)
            print(f"    lnL={lnL:7.4f}: " + ' | '.join(row))
        if not burn:
            spread = {t: max(x) / min(x) - 1 for t, x in raw.items()}
            for t, sp in spread.items():
                add_row('3_lnLambda_noburnout_diag', 'max/min-1 over lnL', t, 300, 0.05, 5.0,
                        200 if t != 'stage1_thermal' else '', '', 'enh_relative_spread', sp)
            print("    max/min - 1 over lnL (no burnout, unrounded): " +
                  ', '.join(f"{t}: {s:.3e}" for t, s in spread.items()))

    # ---------------- write CSV ----------------
    out = os.path.join(_FIG, 'fp_convergence.csv')
    with open(out, 'w', newline='', encoding='utf-8') as fh:
        w = csv.writer(fh)
        w.writerow(['section', 'case', 'stage', 'N', 'vmin_over_vth', 'vmax_over_vth', 'N_alpha',
                    'lnLambda', 'metric', 'value', 'ref_production', 'rel_change_vs_production'])
        w.writerows(ROWS)
    print(f"\nWrote {out} ({len(ROWS)} rows); runtime {time.time() - t_start:.1f} s")


if __name__ == '__main__':
    main()
