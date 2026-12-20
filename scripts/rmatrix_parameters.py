#!/usr/bin/env python3
"""
rmatrix_parameters.py — parameters of the alpha-p nuclear-elastic
("R-matrix" / phase-shift) model and its comparison with the SigmaCalc 2.0
reference data shipped in the repository (referee item R2.4).

Everything is read from, or computed by, the UNMODIFIED modules in src/:
  alpha_p_phaseshift.py          nuclear_amplitude_pragmatic, sigma_s_phase_shift
  sigmacalc_alpha_p_data.py      digitized SigmaCalc 2.0 dsigma/dOmega grid
  belloni_full_implementation.py belloni_F_factor, alpha_spectrum_stave_full
Numerical parameters are extracted from the source with `ast` (not retyped);
hard-coded kinematic literals are checked to be present in the source.

Outputs:
  figures/rmatrix_parameters.csv      every model parameter, value, unit, origin
  figures/rmatrix_vs_sigmacalc.csv    model vs SigmaCalc at all 22 x 10 grid points
  stdout                              ratio statistics, phase shifts, F(v_p)

Run:  py -3.11 scripts/rmatrix_parameters.py
"""
import ast
import csv
import inspect
import io
import os
import sys

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")

_THIS = os.path.dirname(os.path.abspath(__file__))
_SRC = os.path.normpath(os.path.join(_THIS, '..', 'src'))
_FIG = os.path.normpath(os.path.join(_THIS, '..', 'figures'))
sys.path.insert(0, _SRC)

_real_stdout = sys.stdout
sys.stdout = io.StringIO()       # these modules print self-tests at import
import alpha_p_phaseshift as aps            # noqa: E402
import sigmacalc_alpha_p_data as scd        # noqa: E402
import belloni_full_implementation as bfi   # noqa: E402
import alpha_source as als                  # noqa: E402
sys.stdout = _real_stdout

OUT_PAR = os.path.join(_FIG, 'rmatrix_parameters.csv')
OUT_CMP = os.path.join(_FIG, 'rmatrix_vs_sigmacalc.csv')

APS_FILE = os.path.join(_SRC, 'alpha_p_phaseshift.py')
with open(APS_FILE, encoding='utf-8') as _fh:
    APS_TEXT = _fh.read()
APS_LINES = APS_TEXT.splitlines()
APS_TREE = ast.parse(APS_TEXT)


def section(title):
    print('\n' + '=' * 78)
    print(title)
    print('=' * 78)


# ----------------------------------------------------------------------
# helpers: source introspection
# ----------------------------------------------------------------------
def _num(node):
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if (isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub)
            and isinstance(node.operand, ast.Constant)):
        return -node.operand.value
    return None


def _comments(lineno):
    """Inline comment on `lineno` + comment lines in the same paragraph above."""
    line = APS_LINES[lineno - 1]
    inline = line.split('#', 1)[1].strip() if '#' in line else ''
    block, k = [], lineno - 2
    while k >= 0 and APS_LINES[k].strip():
        s = APS_LINES[k].strip()
        if s.startswith('#'):
            block.insert(0, s.lstrip('#').strip())
        k -= 1
    return inline, ' | '.join(b for b in block if b)


def _func_node(name):
    for node in ast.walk(APS_TREE):
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
    raise KeyError(name)


def _code_without_docstring(fnode):
    body = fnode.body
    if body and isinstance(body[0], ast.Expr) and isinstance(getattr(body[0], 'value', None), ast.Constant):
        body = body[1:]
    return '\n'.join(ast.unparse(b) for b in body)


def numeric_assignments(fnode):
    out = []
    for node in ast.walk(fnode):
        if isinstance(node, ast.Assign) and len(node.targets) == 1 \
                and isinstance(node.targets[0], ast.Name):
            v = _num(node.value)
            if v is not None:
                out.append((node.targets[0].id, v, node.lineno))
    return out


def loaded_names(fnode):
    return {n.id for n in ast.walk(fnode)
            if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}


# ----------------------------------------------------------------------
# 1. Parameter table
# ----------------------------------------------------------------------
META = {
    # symbol : (parameter description, units, partial wave / role)
    'E_R1':    ('resonance energy', 'MeV (CM)', 'l=1 (P wave), Breit-Wigner phase'),
    'Gamma1':  ('resonance width (energy-independent)', 'MeV', 'l=1 (P wave)'),
    'E_R2':    ('resonance energy', 'MeV (CM)', 'second l=1 level'),
    'Gamma2':  ('resonance width', 'MeV', 'second l=1 level'),
    'a_S':     ('scattering length', 'fm', 'l=0 (S wave), delta0 = arctan(-k a_S)'),
    'E_R_D':   ('resonance energy', 'MeV (CM)', 'l=2 (D wave), Breit-Wigner phase'),
    'Gamma_D': ('resonance width (energy-independent)', 'MeV', 'l=2 (D wave)'),
    'm_a_amu': ('4He mass used for mu', 'u', 'kinematics'),
    'm_p_amu': ('proton mass used for mu', 'u', 'kinematics'),
    'amu_MeV': ('atomic mass unit', 'MeV/u', 'kinematics'),
    'e2_MeVfm': ('e^2 (= alpha hbar c)', 'MeV fm', 'Coulomb amplitude / eta'),
    'hbar_c_MeVfm': ('hbar c', 'MeV fm', 'wave number k'),
}


def parameter_table():
    section('1. alpha-p nuclear-elastic model: every parameter (extracted from source)')
    rows = []
    fN = _func_node('nuclear_amplitude_pragmatic')
    used = loaded_names(fN)

    # module-level constants
    for node in APS_TREE.body:
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            v = _num(node.value)
            name = node.targets[0].id
            if v is not None and name in META:
                inl, blk = _comments(node.lineno)
                d, u, r = META[name]
                rows.append(['constant', d, name, repr(v), u, r, 'yes (module-level)',
                             f'alpha_p_phaseshift.py:{node.lineno}', inl or blk])
    rows.append(['constant (derived)', 'reduced mass m_a m_p/(m_a+m_p)', 'mu_MeV',
                 f'{aps.mu_MeV:.6f}', 'MeV', 'kinematics', 'yes',
                 'alpha_p_phaseshift.py (mu_MeV)', 'computed from m_a_amu, m_p_amu, amu_MeV'])

    # level / phase-shift parameters inside nuclear_amplitude_pragmatic
    assigned = numeric_assignments(fN)
    PARAMS = {}
    for name, v, ln in sorted(assigned, key=lambda t: t[2]):
        PARAMS[name] = v
        d, u, r = META.get(name, ('(unlabelled literal)', '?', '?'))
        inl, blk = _comments(ln)
        is_used = 'yes' if name in used else 'NO (assigned, never used)'
        src = '; '.join(s for s in (inl, blk) if s)
        rows.append(['level/phase parameter', d, name, repr(v), u, r, is_used,
                     f'alpha_p_phaseshift.py:{ln}', src])
        if u == 'MeV (CM)':
            rows.append(['level/phase parameter (derived)', d + ' in alpha-lab energy (x5, code convention E_CM=E_a/5)',
                         name + '*5', repr(v * 5), 'MeV (alpha lab)', r,
                         is_used, f'alpha_p_phaseshift.py:{ln}', 'derived: code uses E_CM = E_alpha_lab/5'])

    # hard-coded literals inside expressions (presence asserted in source)
    code_fN = _code_without_docstring(fN)
    code_ss = _code_without_docstring(_func_node('sigma_s_phase_shift'))
    code_fC = _code_without_docstring(_func_node('coulomb_amplitude'))
    code_bk = inspect.getsource(bfi.dsigma_dEp_kernel)
    literal_rows = [
        ('E_CM = E_alpha_lab / 5', 'E_alpha_lab_MeV / 5', code_fN, '1/5',
         'CM/lab energy factor (code); exact m_p/(m_a+m_p) with module masses = %.6f'
         % (aps.m_p_amu / (aps.m_a_amu + aps.m_p_amu)), 'nuclear_amplitude_pragmatic'),
        ('partial-wave weight l=0', '1 / k', code_fN, '1', '(2l+1)/k e^{i d} sin d P_l', 'nuclear_amplitude_pragmatic'),
        ('partial-wave weight l=1', '3 / k', code_fN, '3', '(2l+1)/k e^{i d} sin d P_l', 'nuclear_amplitude_pragmatic'),
        ('partial-wave weight l=2', '5 / k', code_fN, '5', '(2l+1)/k e^{i d} sin d P_l', 'nuclear_amplitude_pragmatic'),
        ('angle map theta_aCM = pi - 2 theta_p,lab', 'np.pi - 2 * theta_p_lab_rad', code_ss, 'pi - 2 theta',
         'recoil-proton kinematics', 'sigma_s_phase_shift'),
        ('lab Jacobian dOmega_CM/dOmega_lab', '4 * np.cos(theta_p_lab_rad)', code_ss, '4 cos(theta_p,lab)',
         'recoil-proton kinematics', 'sigma_s_phase_shift'),
        ('unit conversion fm^2/sr -> mb/sr', 'sigma_lab * 10', code_ss, '10', 'units', 'sigma_s_phase_shift'),
        ('max recoil fraction E_p/E_a = 4 m_a m_p/(m_a+m_p)^2', '0.64 * E_alpha_MeV', code_bk, '0.64',
         'kinematics; exact with module masses = %.6f'
         % (4 * aps.m_a_amu * aps.m_p_amu / (aps.m_a_amu + aps.m_p_amu)**2), 'belloni dsigma_dEp_kernel'),
    ]
    for desc, needle, code, val, note, where in literal_rows:
        assert needle in code, (needle, where)
        rows.append(['hard-coded literal', desc, needle, val, '-', note, 'yes', where, '(literal in code)'])
    sig = inspect.signature(aps.coulomb_amplitude)
    rows.append(['constant', 'charges Z1, Z2 (default args)', 'Z1, Z2',
                 f"{sig.parameters['Z1'].default}, {sig.parameters['Z2'].default}", 'e',
                 'Coulomb amplitude', 'yes', 'coulomb_amplitude signature', ''])

    # features of a true R-matrix fit that are ABSENT (checked programmatically)
    names_all = {n.id for n in ast.walk(APS_TREE) if isinstance(n, ast.Name)}
    imports = [a.name for n in ast.walk(APS_TREE) if isinstance(n, (ast.Import, ast.ImportFrom))
               for a in n.names]
    absent = [
        ('channel radius a_c', not any('radius' in n.lower() for n in names_all)
         and 'a_c' not in names_all),
        ('reduced-width amplitudes / R-matrix level matrix / boundary condition B_c',
         not any(s in APS_TEXT for s in ('gamma_c', 'B_c', 'R_matrix', 'Rmat'))),
        ('energy-dependent widths (penetrabilities, Coulomb wave functions)',
         'scipy' not in ' '.join(imports) and 'penetr' not in code_fN.lower()),
        ('spin-orbit splitting (separate J = l +/- 1/2 phases) / spin-flip amplitude',
         sum(1 for n in ('delta_s', 'delta_p', 'delta_d') if n in code_fN) == 3
         and 'delta_p1' not in code_fN and 'g_' not in code_fN),
        ('Coulomb phase shifts sigma_l on nuclear partial waves (and 2i sigma_0 in f_C, '
         'although the coulomb_amplitude docstring writes it)',
         'sigma_0' not in code_fC and 'sigma_l' not in code_fN and 'loggamma' not in APS_TEXT),
    ]
    for desc, ok in absent:
        assert ok, desc
        rows.append(['NOT PRESENT in code', desc, '-', 'absent', '-', '-', '-',
                     'alpha_p_phaseshift.py (checked)', 'no such quantity in the model'])

    with open(OUT_PAR, 'w', newline='', encoding='utf-8') as fh:
        w = csv.writer(fh)
        w.writerow(['category', 'parameter', 'symbol_in_code', 'value', 'units',
                    'partial_wave_or_role', 'used_in_amplitude', 'code_location',
                    'code_comment_or_note'])
        w.writerows(rows)
    for r in rows:
        if r[0] == 'NOT PRESENT in code':
            print(f"  ABSENT: {r[1]}")
            continue
        print(f"  {r[2]:<32s} = {r[3]:<14s} {r[4]:<16s} used={r[6]:<26s} {r[7]}")
        if r[8]:
            print(f"      comment: {r[8][:150]}")

    # provenance statements found in the code (asserted verbatim)
    print('\nProvenance statements in the code (verbatim substrings, asserted present):')
    quotes = [
        (APS_TEXT, 'alpha_p_phaseshift.py docstring',
         'Pragmatic fit: we fit a DIRECT FUNCTION σ_s/σ_R(E, θ) that reproduces\nBelloni 2021 Fig. 2 contour structure.'),
        (APS_TEXT, 'nuclear_amplitude_pragmatic docstring',
         'sufficient to approximately reproduce Belloni Fig. 2'),
        (inspect.getsource(als.belloni_2021_factor), 'alpha_source.belloni_2021_factor docstring',
         'Phase-shift parameters are taken from Brandan-Plattner-Haeberli (1976)\n    and Hale (1990) R-matrix analyses.'),
        (inspect.getsource(als.belloni_2021_factor), 'alpha_source.belloni_2021_factor docstring',
         'Agreement with SigmaCalc 2.0 (Gurbich 2016) over 220 points: ~15-20%'),
    ]
    for text, where, q in quotes:
        assert q in text, (where, q)
        print(f"  [{where}] \"{' '.join(q.split())}\"")
    print(f"\n[OK] wrote {OUT_PAR}")
    return PARAMS


# ----------------------------------------------------------------------
# 2. Phase shifts implied by the parameters (replica verified vs the code)
# ----------------------------------------------------------------------
def phase_shifts(P):
    section('2. Phase shifts implied by the code parameters (degrees)')

    def amps(E_a, th):
        E_CM = E_a / 5
        k = aps.mu_MeV * np.sqrt(2 * E_CM / aps.mu_MeV) / aps.hbar_c_MeVfm
        dS = np.arctan(-k * P['a_S'])
        dP = np.arctan2(P['Gamma1'] / 2, P['E_R1'] - E_CM)
        dD = np.arctan2(P['Gamma_D'] / 2, P['E_R_D'] - E_CM)
        c = np.cos(th)
        f = ((1 / k) * np.exp(1j * dS) * np.sin(dS)
             + (3 / k) * np.exp(1j * dP) * np.sin(dP) * c
             + (5 / k) * np.exp(1j * dD) * np.sin(dD) * (3 * c**2 - 1) / 2)
        return k, dS, dP, dD, f

    th = np.linspace(0.01, np.pi - 0.01, 37)
    for E_a in (0.4, 1.0, 2.0, 4.0, 8.0, 12.4):
        f_code = aps.nuclear_amplitude_pragmatic(E_a, th)
        f_rep = amps(E_a, th)[4]
        assert np.allclose(f_rep, f_code, rtol=1e-12, atol=0), E_a
    print('[check] replica of nuclear_amplitude_pragmatic matches the code to 1e-12')
    print(f"{'E_a,lab(MeV)':>12} {'E_CM':>6} {'k(1/fm)':>8} | {'delta0':>8} {'delta1':>8} {'delta2':>8}")
    for E_a in (0.4, 1.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.4):
        k, dS, dP, dD, _ = amps(E_a, 0.0)
        print(f"{E_a:>12.1f} {E_a/5:>6.2f} {k:>8.4f} | {np.degrees(dS):>8.2f} "
              f"{np.degrees(dP):>8.2f} {np.degrees(dD):>8.2f}")


# ----------------------------------------------------------------------
# 3. Model vs SigmaCalc on the full digitized grid
# ----------------------------------------------------------------------
def _stats(r):
    r = np.asarray(r)
    lg = np.abs(np.log(r))
    return dict(N=r.size, min=r.min(), max=r.max(), median=np.median(r),
                gmean=np.exp(np.mean(np.log(r))),
                within2=np.mean((r >= 0.5) & (r <= 2.0)),
                within20=np.mean((r >= 1 / 1.2) & (r <= 1.2)),
                max_factor=np.exp(lg.max()))


def comparison():
    section('3. Model (sigma_s_phase_shift) vs SigmaCalc 2.0 grid: lab dsigma/dOmega_p [mb/sr]')
    E_list = scd.E_alpha_keV
    th_list = scd.theta_p_lab_deg
    ref = scd.sigma_s_mb_per_sr
    assert ref.shape == (th_list.size, E_list.size)
    rows, R = [], np.zeros_like(ref, dtype=float)
    for i, th in enumerate(th_list):
        for j, E in enumerate(E_list):
            thr = np.radians(th)
            m = float(aps.sigma_s_phase_shift(E / 1000.0, thr))
            Rm = float(aps.rutherford_lab(E / 1000.0, thr))
            Rr = float(scd.rutherford_inverse_kinematics_lab(E, th)[0])
            r = float(ref[i, j])
            # the module's interpolator returns the grid value at grid nodes
            assert abs(scd.sigma_s_alpha_p(E, th)[0] / r - 1) < 1e-12
            R[i, j] = m / r
            Ep = 0.64 * E * np.cos(thr)**2
            rows.append([int(E), int(th), f'{Ep:.1f}', f'{r:.6g}', f'{m:.6g}',
                         f'{m / r:.6g}', f'{r / Rr:.6g}', f'{m / Rm:.6g}',
                         f'{Rm:.6g}', f'{Rr:.6g}'])
    with open(OUT_CMP, 'w', newline='', encoding='utf-8') as fh:
        w = csv.writer(fh)
        w.writerow(['E_alpha_lab_keV', 'theta_p_lab_deg', 'E_p_recoil_keV(0.64Ecos2)',
                    'sigma_SigmaCalc_mb_sr', 'sigma_model_mb_sr', 'ratio_model_over_SigmaCalc',
                    'SigmaCalc_over_Rutherford', 'model_over_Rutherford',
                    'Rutherford_model_mb_sr', 'Rutherford_sigmacalc_module_mb_sr'])
        w.writerows(rows)
    print(f"[OK] wrote {OUT_CMP}")
    print('Note: SigmaCalc values are the repository digitization ("extracted manually from plot')
    print('images", sigmacalc_alpha_p_data.py docstring), not the evaluation tables themselves.')

    EE = np.broadcast_to(E_list[None, :], R.shape)
    TT = np.broadcast_to(th_list[:, None], R.shape)
    subsets = [
        ('all 220 points', np.ones_like(R, bool)),
        ('E_a <= 6000 keV (alpha grid of F)', EE <= 6000),
        ('E_a 2000-6000 keV', (EE >= 2000) & (EE <= 6000)),
        ('E_a > 6000 keV', EE > 6000),
        ('theta <= 30 deg', TT <= 30),
        ('theta >= 60 deg', TT >= 60),
    ]
    print(f"\n{'subset':<36} {'N':>4} {'min':>8} {'median':>8} {'max':>8} {'geomean':>8} "
          f"{'in[0.5,2]':>9} {'in+-20%':>8} {'max fac':>8}")
    for name, msk in subsets:
        s = _stats(R[msk])
        print(f"{name:<36} {s['N']:>4d} {s['min']:>8.3g} {s['median']:>8.3g} {s['max']:>8.3g} "
              f"{s['gmean']:>8.3g} {s['within2']:>9.2f} {s['within20']:>8.2f} {s['max_factor']:>8.3g}")
    i, j = np.unravel_index(np.argmin(R), R.shape)
    print(f"min ratio at E_a = {E_list[j]} keV, theta = {th_list[i]} deg")
    i, j = np.unravel_index(np.argmax(R), R.shape)
    print(f"max ratio at E_a = {E_list[j]} keV, theta = {th_list[i]} deg")

    print('\nratio model/SigmaCalc  (rows: E_a keV; cols: theta_p,lab deg)')
    print(f"{'E_a':>6} | " + ' '.join(f"{t:>6d}" for t in th_list))
    for j, E in enumerate(E_list):
        print(f"{E:>6d} | " + ' '.join(f"{R[i, j]:>6.2f}" for i in range(th_list.size)))
    return R


# ----------------------------------------------------------------------
# 4. Belloni F(v_p): nominal, and with the SigmaCalc kernel substituted
# ----------------------------------------------------------------------
m_p_g = 1.6726219e-24          # values used inside belloni_F_factor
keV_erg = 1.602176634e-9


def F_generic(E_p_keV, T_p, sig_fn, mask_fn=None, n_alpha_points=30):
    """Replica of belloni_F_factor (full-spectrum branch) with a pluggable
    lab dsigma/dOmega kernel sig_fn(E_a_MeV, theta_rad) [mb/sr].
    Returns (F, fraction of Rutherford-weighted integrand kept by mask)."""
    Eg_keV = np.linspace(100, 6000, n_alpha_points)
    Eg = Eg_keV / 1000
    S = bfi.alpha_spectrum_stave_full(Eg_keV, T_p)
    S = S / np.trapezoid(S, Eg_keV)
    Ep = E_p_keV / 1000.0
    num, den, den_all = np.zeros_like(Eg), np.zeros_like(Eg), np.zeros_like(Eg)
    for j, Ea in enumerate(Eg):
        if Ep >= 0.64 * Ea:
            continue
        c = np.sqrt(Ep / (0.64 * Ea))
        th = np.arccos(c)
        jac = np.pi / (0.64 * Ea * c)
        rr = S[j] * aps.rutherford_lab(Ea, th) * jac
        den_all[j] = rr
        if mask_fn is not None and not mask_fn(Ea, th):
            continue
        num[j] = S[j] * sig_fn(Ea, th) * jac
        den[j] = rr
    d = np.trapezoid(den, Eg_keV)
    return np.trapezoid(num, Eg_keV) / d, d / np.trapezoid(den_all, Eg_keV)


def F_report():
    section('4. Belloni enhancement F(v_p) = <dsigma/dE_p>_total / <dsigma/dE_p>_Rutherford')
    print('belloni_F_factor signature:', 'belloni_F_factor' + str(inspect.signature(bfi.belloni_F_factor)))
    Ep_list = [300.0, 600.0, 1000.0, 2000.0]

    def in_cov(Ea, th):
        return (400 <= Ea * 1000 <= 12400) and (1.0 <= np.degrees(th) <= 85.0)

    def sc_direct(Ea, th):          # module's own linear interpolator of sigma
        return float(scd.sigma_s_alpha_p(Ea * 1000, np.degrees(th))[0])

    from scipy.interpolate import RegularGridInterpolator
    ratio_grid = np.array([[scd.sigma_s_mb_per_sr[i, j] /
                            scd.rutherford_inverse_kinematics_lab(E, th)[0]
                            for j, E in enumerate(scd.E_alpha_keV)]
                           for i, th in enumerate(scd.theta_p_lab_deg)])
    ri = RegularGridInterpolator((scd.theta_p_lab_deg, scd.E_alpha_keV), ratio_grid)

    def sc_ratio(Ea, th):           # interpolate sigma/sigma_R instead (smoother)
        return float(ri([[np.degrees(th), Ea * 1000]])[0]) * aps.rutherford_lab(Ea, th)

    for T_p in (180.0, 300.0):
        v = np.sqrt(2 * np.array(Ep_list) * keV_erg / m_p_g)
        F_code = bfi.belloni_F_factor(v, T_p)
        print(f"\nT_p = {T_p:g} keV")
        print(f"{'E_p(keV)':>8} {'v_p(cm/s)':>11} | {'F nominal':>10} | {'F model':>8} "
              f"{'F SC(interp s)':>14} {'F SC(interp s/sR)':>17} {'kept':>6}")
        for Ep, vp, Fc in zip(Ep_list, v, F_code):
            Frep, _ = F_generic(Ep, T_p, aps.sigma_s_phase_shift)
            assert abs(Frep / Fc - 1) < 1e-10, (Ep, Frep, Fc)
            Fm, kept = F_generic(Ep, T_p, aps.sigma_s_phase_shift, in_cov)
            Fs1, _ = F_generic(Ep, T_p, sc_direct, in_cov)
            Fs2, _ = F_generic(Ep, T_p, sc_ratio, in_cov)
            print(f"{Ep:>8.0f} {vp:>11.4e} | {Fc:>10.4f} | {Fm:>8.4f} {Fs1:>14.4f} "
                  f"{Fs2:>17.4f} {kept:>6.3f}")
    print('\n"F nominal" = belloni_F_factor (production, full Stave spectrum, 30-pt alpha grid).')
    print('[check] replica of belloni_F_factor reproduces "F nominal" to <1e-10.')
    print('"F model" / "F SC" use the same replica restricted to SigmaCalc coverage')
    print('(400-12400 keV, 1-85 deg); "kept" = share of the Rutherford-weighted integrand')
    print('inside that coverage. SC(interp s) uses sigmacalc_alpha_p_data.sigma_s_alpha_p;')
    print('SC(interp s/sR) interpolates SigmaCalc/Rutherford on the same grid instead.')


# ----------------------------------------------------------------------
# 5. Alpha spectrum used inside F (belloni_full_implementation)
# ----------------------------------------------------------------------
def stave_spectrum_report():
    section('5. Alpha spectrum used inside F: alpha_spectrum_stave_full (belloni_full_implementation)')
    E = np.linspace(-30000.0, 30000.0, 600001)
    for T_p in (0.0, 180.0, 300.0):
        s = bfi.alpha_spectrum_stave_full(E, T_p)
        I = np.trapezoid(s, E)
        mean = np.trapezoid(E * s, E) / I
        neg = np.trapezoid(np.where(E < 0, s, 0.0), E)
        g = (E >= 100) & (E <= 6000)
        Ig = np.trapezoid(s[g], E[g])
        mean_g = np.trapezoid(E[g] * s[g], E[g]) / Ig
        thr = 1e-9 * s.max()       # ignore float-underflow noise in far tails
        imax = [i for i in range(1, E.size - 1)
                if s[i] > thr and s[i] > s[i - 1] and s[i] >= s[i + 1]]
        print(f"T_p={T_p:>5.0f}: int(-inf,inf)={I:.6f}  share E<0={neg:.4f}  <E>={mean:.1f} keV | "
              f"on F grid 100-6000 keV: share={Ig:.4f}, <E>={mean_g:.1f} keV | "
              f"local maxima: {', '.join('%.0f' % E[i] for i in imax)} keV")
    print('(belloni_F_factor renormalizes this spectrum to 1 on its 100-6000 keV grid.)')


if __name__ == '__main__':
    P = parameter_table()
    phase_shifts(P)
    comparison()
    F_report()
    stave_spectrum_report()
