#!/usr/bin/env python3
"""
pulsed_0d_model.py — two-temperature 0-D model of a p-11B pulse.

A hot-ion state (T_e < T_i) exists at t = 0 (the "spark") and evolves without
external heating, with energy confinement time tau_E, until T_i = T_stop.

  dU_i/dt = P_F - P_ae - P_ie - U_i/tau_E,      U_i = 1.5 (n_p + n_B + n_alpha) T_i
  dU_e/dt = P_ae + P_ie - P_B - U_e/tau_E,      U_e = n_e E_e(T_e)
  dn_p/dt = dn_B/dt = -R,  dn_alpha/dt = 3R,    R = n_p n_B <sigma v>(T_i)

E_e is the mean energy of relativistic Maxwellian electrons (3/2 T_e at low T_e).
Powers from src/power_balance.py with the alphas as a third ion species at T_i
(no ash removal, prompt local deposition). P_ae = (1 - f_ch) f_ae P_F, where f_ch
is the fraction of the electron share that is given to the ions at no cost.

  G_p = E_fus/E_spark                 pulse gain
  M_p = E_fus/(E_brems + E_transport) fusion energy over losses

n_p + n_B = n_i at t = 0. The values of n_i tau_E are the same at all densities; the CSV files
give tau_E and t_end in s. The run stops with an error if the energy
balance E_spark + E_fus = E_brems + E_transport + U_end is violated by more than 1e-5 E_spark.

Dense plasmas without heat conduction (tau_E infinite), 1e26 and 1e27 cm^-3, as in Ochs et al.,
Phys. Plasmas 33, 012703 (2026), who find gains of about 2 for T_e(0) = T_i(0) and of 2.2-2.8 for
T_e(0) = 0.2 T_i(0): maxima of G_p over f_B and T_i(0) for T_stop = 40 keV, with the model above and
with the choices of that work: fusion rate times phi_k(T_i), the cross section plotted in Fig. 2 of
Putvinski et al. for the Sikora-Weller data, and the electron energy 3/2 T_e.

Outputs (figures/): pulsed_grid.csv (every pulse with conduction), pulsed_summary.csv (maxima over
T_i(0) = 200-800 keV), pulsed_lines.csv (maxima versus tau_E), pulsed_dense.csv (dense plasmas:
the pulse with the largest G_p, and the largest M_p of all pulses).

Usage: python pulsed_0d_model.py [--jobs N]
"""
import argparse
import csv
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.integrate import solve_ivp

_THIS = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.normpath(os.path.join(_THIS, '..', 'src')))
import power_balance as pb                                  # noqa: E402
from constants import Q_pB11_keV, keV_to_erg                # noqa: E402
from published_margins import phi_k                         # noqa: E402  (its imports add the cross section 'fig2')

N_I = 1e14
W = 1e7                                                     # erg/s per W
T_TAB = np.linspace(20.0, 1000.0, 1961)
TI0 = np.linspace(200.0, 800.0, 25)
TAU_E = np.geomspace(0.01, 100.0, 17)                       # node 8 is exactly 1 s
T_STOP = 80.0
TE_TAB = np.linspace(1.0, 1000.0, 4000)
EE_TAB = pb.electron_energy(TE_TAB)
F_DENSE = [round(0.01 * k, 2) for k in range(17, 26)]       # f_B of the dense plasmas
DENSE = (('this work', 'TB', False, True), ('this work', 'wang', False, True), ('phi_k', 'TB', True, True),
         ('phi_k, E_e = 3/2 T_e', 'fig2', True, False))          # name, cross section, phi_k, relativistic electrons
_SV = {}


def sv(T, xs):
    if xs not in _SV:
        _SV[xs] = pb.reactivity(T_TAB, xs)
    return np.interp(T, T_TAB, _SV[xs])


def powers(n_p, n_B, n_a, T_i, T_e, xs, f_ch, K=1.0):
    """P_F, P_ae, P_ie, P_B in erg cm^-3 s^-1 and the reaction rate, which K multiplies."""
    ions = pb.mixture(n_p, n_B, max(n_a, 1.0))
    n_e = pb.electron_density(ions)
    rate = K * n_p * n_B * sv(T_i, xs)
    P_F = rate * Q_pB11_keV * keV_to_erg
    P_ae = (1.0 - f_ch) * float(pb.alpha_electron_share(ions, n_e, T_e)) * P_F
    P_ie = W * float(pb.exchange_coefficient(ions, n_e, T_e)) * (T_i - T_e)
    P_B = W * float(pb.P_bremsstrahlung(n_e, T_e, pb.Z_eff(ions)))
    return P_F, P_ae, P_ie, P_B, rate


def pulse(xs, T_i0, tau_E, f_ch=0.0, te_ratio=0.1, f_B=0.15, T_stop=T_STOP, n_i=N_I, series=False,
          kinetic=False, relativistic=True):
    c, s_n = 1.5 * keV_to_erg, n_i / N_I
    n_p, n_B = (1.0 - f_B) * n_i, f_B * n_i
    U_i0 = c * n_i * T_i0
    E_e0 = float(pb.electron_energy(te_ratio * T_i0)) if relativistic else 1.5 * te_ratio * T_i0
    U_e0 = (n_p + 5.0 * n_B) * E_e0 * keV_to_erg
    E_s = U_i0 + U_e0

    def temperatures(y):
        n_p, n_B, n_a = y[2:5]
        E_e = y[1] / (keV_to_erg * (n_p + 5.0 * n_B + 2.0 * n_a))
        return y[0] / (c * (n_p + n_B + n_a)), np.interp(E_e, EE_TAB, TE_TAB) if relativistic else E_e / 1.5

    def rhs(t, y):
        T_i, T_e = temperatures(y)
        P_F, P_ae, P_ie, P_B, rate = powers(*y[2:5], T_i, T_e, xs, f_ch, phi_k(T_i) if kinetic else 1.0)
        return [P_F - P_ae - P_ie - y[0] / tau_E, P_ae + P_ie - P_B - y[1] / tau_E,
                -rate, -rate, 3.0 * rate, P_F, P_B, (y[0] + y[1]) / tau_E]

    def stop(t, y):
        return temperatures(y)[0] - T_stop
    stop.terminal, stop.direction = True, -1
    y0 = np.array([U_i0, U_e0, n_p, n_B, 0.0, 0.0, 0.0, 0.0])
    s = solve_ivp(rhs, (0.0, 2000.0 / s_n), y0, method='Radau', events=stop, rtol=1e-6,
                  atol=s_n * np.array([1.0, 1.0, 1e6, 1e6, 1e6, 1.0, 1.0, 1.0]), max_step=max(tau_E, 1.0 / s_n))
    y = s.y[:, -1]
    E_fus, E_brems, E_tr = y[5:]
    residual = (E_s + E_fus - E_brems - E_tr - y[0] - y[1]) / E_s
    if s.status != 1 or abs(residual) > 1e-5:
        raise RuntimeError(f'pulse {xs} {T_i0} {tau_E}: status {s.status}, energy residual {residual:.1e}')
    out = dict(xs=xs, f_ch=f_ch, te_ratio=te_ratio, T_i0=T_i0, tau_E=tau_E, T_stop=T_stop, f_B=f_B, n_i=n_i,
               G_p=E_fus / E_s, M_p=E_fus / (E_brems + E_tr), brems=E_brems / E_s, transport=E_tr / E_s,
               U_end=(y[0] + y[1]) / E_s, t_end=s.t[-1], burnup=1.0 - y[3] / n_B, residual=residual)
    if series:
        out['t'], out['T_i'], out['T_e'] = s.t, *temperatures(s.y)
    return out


def _job(kw):
    return pulse(**kw)


def dense(jobs):
    """Largest G_p over f_B and T_i(0) without heat conduction, for the choices in DENSE."""
    out = []
    with ProcessPoolExecutor(jobs) as ex:
        for name, xs, kinetic, relativistic in DENSE:
            for n_i in (1e26, 1e27):
                for te_ratio, T0 in ((1.0, np.arange(120.0, 261.0, 10.0)), (0.2, np.arange(200.0, 441.0, 20.0))):
                    grid = [dict(xs=xs, T_i0=float(T), tau_E=np.inf, te_ratio=te_ratio, f_B=f, T_stop=40.0, n_i=n_i,
                                 kinetic=kinetic, relativistic=relativistic) for f in F_DENSE for T in T0]
                    res = list(ex.map(_job, grid, chunksize=4))
                    b = max(res, key=lambda r: r['G_p'])
                    out.append([xs, name, f'{n_i:g}', te_ratio, f"{b['G_p']:.4f}", f"{b['M_p']:.4f}", b['f_B'],
                                f"{b['T_i0']:.0f}", f"{b['burnup']:.3f}", f"{max(r['M_p'] for r in res):.4f}"])
                    print(f'  {xs:<5} {name:<22} n_i = {n_i:g}, T_e/T_i = {te_ratio}: max G_p {b["G_p"]:.3f}', flush=True)
    return out


COLS = ('xs', 'f_ch', 'te_ratio', 'T_stop', 'f_B', 'n_i', 'T_i0', 'tau_E', 'G_p', 'M_p', 'brems', 'transport',
        'U_end', 't_end', 'burnup', 'residual')
DEFAULT = dict(f_ch=0.0, te_ratio=0.1, T_stop=T_STOP, f_B=0.15, n_i=N_I)


def write(path, header, rows):
    with open(path, 'w', newline='', encoding='utf-8') as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)
    print(f'  -> {path}')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', default=os.path.normpath(os.path.join(_THIS, '..', 'figures')))
    ap.add_argument('--jobs', type=int, default=max(1, (os.cpu_count() or 2) - 2))
    a = ap.parse_args()
    cases = [dict(f_ch=f) for f in (0.0, 0.3, 1.0)] + [dict(te_ratio=r) for r in (0.05, 0.2, 0.4)] + [dict(T_stop=40.0)]
    cases += [dict(f_B=0.2), dict(f_B=0.2, n_i=1e20), dict(f_B=0.2, n_i=1e24)]
    jobs = [dict(xs=xs, T_i0=float(T), tau_E=float(t) / (c.get('n_i', N_I) / N_I), **c)
            for c in cases for xs in ('TB', 'wang') for t in TAU_E for T in TI0
            if 'f_ch' in c or t in (TAU_E[8], TAU_E[-1])]
    with ProcessPoolExecutor(a.jobs) as ex:
        res = list(ex.map(_job, jobs, chunksize=16))
    write(os.path.join(a.out, 'pulsed_grid.csv'), COLS,
          [[f'{r[k]:.6g}' if isinstance(r[k], float) else r[k] for k in COLS] for r in res])

    summary, lines = [], []
    for c in cases:
        for xs in ('TB', 'wang'):
            sel = [r for r in res if r['xs'] == xs and all(r[k] == v for k, v in {**DEFAULT, **c}.items())]
            name = ', '.join(f'{k} = {v:g}' for k, v in c.items())
            for top in (r * N_I / c.get('n_i', N_I) for r in (1.0, 100.0)):
                for key in ('G_p', 'M_p'):
                    b = max((r for r in sel if r['tau_E'] <= top * (1 + 1e-9)), key=lambda r: r[key])
                    summary.append([xs, name, f'{top:g}', key, f'{b[key]:.6g}', f"{b['T_i0']:.0f}", f"{b['U_end']:.4f}"])
                    print(f'  {xs:<5} {name:<24} tau_E <= {top:>5g} s: max {key} {b[key]:.4f} at T_i(0) = {b["T_i0"]:.0f} keV')
            for t in sorted({r['tau_E'] for r in sel}):
                q = [r for r in sel if r['tau_E'] == t]
                lines.append([xs, name, f'{t:.6g}'] + [f'{max(r[k] for r in q):.6g}' for k in ('G_p', 'M_p')])
    write(os.path.join(a.out, 'pulsed_summary.csv'),
          ['cross_section', 'case', 'tau_E_max_s', 'quantity', 'maximum', 'Ti0_keV', 'U_end_over_E_spark'], summary)
    write(os.path.join(a.out, 'pulsed_lines.csv'), ['cross_section', 'case', 'tau_E_s', 'max_G_p', 'max_M_p'], lines)
    write(os.path.join(a.out, 'pulsed_dense.csv'), ['cross_section', 'choices', 'n_i', 'Te0_over_Ti0', 'max_G_p', 'M_p',
                                                    'f_B', 'Ti0_keV', 'burnup', 'max_M_p'], dense(a.jobs))
    print(f"  largest energy residual {max(abs(r['residual']) for r in res):.1e}")


if __name__ == '__main__':
    main()
