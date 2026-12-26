#!/usr/bin/env python3
"""
kinetic_factor.py — effect of the steady proton distribution on the fusion power,
K = P_F[f_p]/P_F[f_M(T_i)] at equal proton density and equal mean energy (3/2) T_i
(src/kinetic_model.py). n_p + n_B = 1e14 cm^-3, f_B = 0.15, T_e from the pure-fuel
electron balance.

Cases
  no alphas   collisions with protons, boron and electrons, burnup and refuelling
  coulomb     + alphas sustained by the fusion reactions, Coulomb collisions only (also in
              the equation of the alphas)
  nuclear     + nuclear p-alpha scattering (Boltzmann operator): the reference case
  diffusive   as 'nuclear', the missing heat supplied by speed-independent diffusion
              instead of a uniform rescaling of all speeds
  bath        as 'nuclear' with n_alpha/n_e = 0.05 (8% of n_i), about five times the density
              that the fusion reactions sustain
  pinned      as 'nuclear', but field protons Maxwellian at T_i and no condition on the
              mean energy (linearized operator)
  one energy  as 'nuclear', all alphas born with (Q + E_cm)/3
  half, double   as 'nuclear', nuclear part of the p-alpha cross section times 0.5 or 2 (also in the
              equation of the alphas)

Outputs (figures/)
  kinetic_factor.csv         K, mean energy, power flows to the protons in units of P_F
  kinetic_distribution.csv   f_p/f_M at T_i = 300 keV, Wang cross section
  kinetic_checks.csv         T_i = 300 keV: grid, velocity limit, splitting angle, quadrature, nuclear
                             scattering, birth energy, T_e (Wang cross section); collision operator in
                             the equation of the alphas and other densities (Wang, TB)

Usage: python kinetic_factor.py [--jobs N]     (a few minutes with 8 processes)
"""
import argparse
import csv
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

_THIS = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.normpath(os.path.join(_THIS, '..', 'src')))

import kinetic_model as km                       # noqa: E402
from constants import keV_to_erg, m_p_g          # noqa: E402

F_B, N_I = 0.15, 1e14
T_LIST = (150.0, 200.0, 250.0, 300.0, 350.0, 400.0, 500.0, 600.0)
CASES = {
    'no alphas': dict(alphas=None),
    'coulomb': dict(alphas='fusion', nuclear=None),
    'nuclear': dict(alphas='fusion'),
    'diffusive': dict(alphas='fusion', heating='diffusive'),
    'bath': dict(alphas=0.05),
    'pinned': dict(alphas='fusion', field='pinned'),
    'one energy': dict(alphas='fusion', shape='mono'),
    'half': dict(alphas='fusion', scale=0.5),
    'double': dict(alphas='fusion', scale=2.0),
}
POWERS = ('power_e', 'power_B', 'power_a', 'power_aN')
CHECKS = (
    ('600 proton cells', dict(n=600)),
    ('velocity limit 8.5 v_th', dict(v_max=8.5, n=364)),
    ('splitting at sin(theta/2) = 0.1', dict(t_split=0.1)),
    ('splitting at sin(theta/2) = 0.35', dict(t_split=0.35)),
    ('finer angular and energy quadrature', dict(quad=dict(n_t=36, n_zeta=24, n_phi=12, n_groups=100))),
    ('all nuclear scattering by velocity moments', dict(nuclear='moments')),
    ('collision operator in the equation of the alphas', dict(alpha_nuclear='boltzmann')),
    ('one birth energy (Q + E_cm)/3', dict(shape='mono')),
    ('T_e 10 keV lower', dict(dTe=-10.0)),
)
DENSITIES = (1e20, 1e24)


def run(job):
    xs, T_i, name, options = job
    o = dict(CASES[name] if name in CASES else CASES['nuclear'], **options)
    n_i = o.pop('n_i', N_I)
    if 'dTe' in o:
        ions = km.pb.thermal_balance((1 - F_B) * n_i, F_B * n_i, T_i, xs)
        o['T_e'] = float(ions['T_e']) + o.pop('dTe')
    t = time.time()
    r = km.solve(T_i, F_B, n_i, xs, **o)
    return dict(K=r['K'], T_e=r['T_e'], T_eff=r['T_eff'] / T_i, heating=r['heating_over_PF'],
                n_a=r.get('n_alpha_over_ne', 0.0), iterations=r['iterations'], seconds=time.time() - t,
                E=0.5 * m_p_g * r['grid'].v**2 / keV_to_erg, ratio=r['f'] / r['f_M'],
                **{p: r.get(p, 0.0) for p in POWERS})


def write(path, header, rows):
    with open(path, 'w', newline='', encoding='utf-8') as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)
    print(f'  -> {path}', flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', default=os.path.normpath(os.path.join(_THIS, '..', 'figures')))
    ap.add_argument('--jobs', type=int, default=max(1, (os.cpu_count() or 2) - 2))
    a = ap.parse_args()
    jobs = [(xs, T, 'nuclear', {}) for xs in ('wang', 'TB', 'NS') for T in T_LIST]
    jobs += [('wang', T, c, {}) for c in CASES if c != 'nuclear' for T in T_LIST]
    jobs += [(xs, T, c, {}) for xs in ('TB', 'NS') for c in ('no alphas', 'coulomb', 'one energy', 'half', 'double')
             for T in T_LIST]
    checks = [(xs, 300.0, name, o) for xs in ('wang', 'TB') for name, o in CHECKS if xs == 'wang' or 'alpha_nuclear' in o]
    checks += [(xs, 300.0, f'n_i = {n:.0e} cm^-3', dict(n_i=n)) for xs in ('wang', 'TB') for n in DENSITIES]
    with ProcessPoolExecutor(a.jobs) as ex:
        rows, dist = [], {}
        for (xs, T, c, _), r in zip(jobs, ex.map(run, jobs)):
            rows.append([xs, f'{T:.0f}', c, f"{r['K']:.6f}", f"{r['T_e']:.3f}", f"{r['T_eff']:.6f}",
                         f"{r['heating']:.5f}", *(f'{r[p]:.5f}' for p in POWERS), f"{r['n_a']:.5f}", r['iterations']])
            print(f"  {xs:<5} {T:.0f} keV {c:<10} K {r['K']:.5f}  T_eff/T_i {r['T_eff']:.4f}  heating/P_F "
                  f"{r['heating']:+.4f}  n_a/n_e {r['n_a']:.4f}  ({r['seconds']:.0f} s)", flush=True)
            if xs == 'wang' and T == 300.0:
                dist['E'] = r['E']
                dist[c] = r['ratio']
        write(os.path.join(a.out, 'kinetic_factor.csv'),
              ['cross_section', 'Ti_keV', 'case', 'K', 'Te_keV', 'mean_energy_over_1p5Ti', 'heating_over_PF',
               *(f'{p}_over_PF' for p in POWERS), 'n_alpha_over_ne', 'iterations'], rows)
        write(os.path.join(a.out, 'kinetic_distribution.csv'), ['E_keV', *(f'{c}_f_over_fM' for c in CASES)],
              [[f"{dist['E'][i]:.3f}", *(f'{dist[c][i]:.6f}' for c in CASES)] for i in range(dist['E'].size)])
        ref = {r[0]: float(r[3]) for r in rows if r[1:3] == ['300', 'nuclear']}
        rows = [[xs, 'reference', f'{ref[xs]:.6f}', ''] for xs in ('wang', 'TB')]
        for (xs, _, name, _), r in zip(checks, ex.map(run, checks)):
            rows.append([xs, name, f"{r['K']:.6f}", f"{r['K'] - ref[xs]:+.6f}"])
            print(f"  {xs:<5} {name:<44} K {r['K']:.6f} ({r['K'] - ref[xs]:+.6f})", flush=True)
        write(os.path.join(a.out, 'kinetic_checks.csv'), ['cross_section', 'case', 'K', 'difference'], rows)


if __name__ == '__main__':
    main()
