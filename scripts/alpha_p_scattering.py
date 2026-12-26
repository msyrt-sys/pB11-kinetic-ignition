#!/usr/bin/env python3
"""
alpha_p_scattering.py — tables of the p-4He elastic scattering used in the kinetic
model (src/alpha_p_elastic.py; effective-range parameters of Arndt, Long and Roper,
Nucl. Phys. A 209, 429 (1973)).

Outputs (figures/)
  alpha_p_phase_shifts.csv    S1/2, P1/2 and P3/2 phase shifts (deg) with the change from the
                              quoted 1-sigma parameter errors (added in quadrature)
  alpha_p_cross_section.csv   dsigma/dOmega (c.m., mb/sr) and its ratio to Rutherford
  alpha_p_transport.csv       momentum-transfer cross section beyond Coulomb scattering, in units
                              of the Coulomb value 4 pi b_0^2 lnL with the lnL of the kinetic model
  alpha_p_poles.csv           S-matrix poles of the P waves

Usage: python alpha_p_scattering.py
"""
import argparse
import copy
import csv
import os
import sys

import numpy as np

_THIS = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.normpath(os.path.join(_THIS, '..', 'src')))

import alpha_p_elastic as el                     # noqa: E402
import kinetic_model as km                       # noqa: E402

TO_CM = el.M_P_MEV / (el.M_P_MEV + el.M_ALPHA_MEV)      # E_cm / E_alpha for protons at rest
E_ALPHA = (0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 12.0)      # MeV
THETA = (20, 40, 60, 90, 120, 150, 180)                 # deg, c.m.


def shifted(channel, parameter, sign):
    ere = copy.deepcopy(el.ERE)
    ere[channel][parameter] += sign * el.ERE_ERR[channel][parameter]
    return ere


def phase_error(E, channel):
    return np.degrees(np.sqrt(sum(
        (0.5 * (el.phase_shift(E, channel, shifted(channel, p, 1)) - el.phase_shift(E, channel, shifted(channel, p, -1))))**2
        for p in el.ERE_ERR[channel])))


def write(path, header, rows):
    with open(path, 'w', newline='', encoding='utf-8') as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)
    print(f'  -> {path}')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', default=os.path.normpath(os.path.join(_THIS, '..', 'figures')))
    a = ap.parse_args()

    rows = []
    for E in E_ALPHA:
        d = [(float(np.degrees(el.phase_shift(E * TO_CM, c))), float(phase_error(E * TO_CM, c))) for c in el.ERE]
        rows.append([E, f'{E * TO_CM:.4f}'] + [f'{x:.2f}' for pair in d for x in pair])
        print('  E_alpha {:5.1f} MeV: '.format(E) + ', '.join(f'{c} {x:7.2f} +- {e:.2f} deg' for c, (x, e) in zip(el.ERE, d)))
    write(os.path.join(a.out, 'alpha_p_phase_shifts.csv'),
          ['E_alpha_lab_MeV', 'E_cm_MeV'] + [f'{c}{s}' for c in el.ERE for s in ('_deg', '_error_deg')], rows)

    rows = []
    for E in E_ALPHA:
        s, r = el.dsigma_cm(E * TO_CM, np.radians(np.array(THETA, dtype=float)))
        rows.append([E] + [f'{10.0 * x:.4g}' for x in s] + [f'{x:.4f}' for x in s / r])
    write(os.path.join(a.out, 'alpha_p_cross_section.csv'),
          ['E_alpha_lab_MeV'] + [f'dsdo_{t}deg_mb_sr' for t in THETA] + [f'ratio_to_Rutherford_{t}deg' for t in THETA], rows)

    rows = []
    for E in E_ALPHA:
        lnL = km.coulomb_logs(0.85e14, 0.15e14, 300.0, 160.0, 1e3 * E)['ap']
        c, s = float(el.coulomb_transport(E * TO_CM, lnL)), float(el.transport_excess(E * TO_CM)[0])
        rows.append([E, f'{lnL:.2f}', f'{10.0 * c:.4g}', f'{10.0 * s:.4g}', f'{s / c:.4f}'])
        print(f'  E_alpha {E:5.1f} MeV: momentum transfer, nuclear part / Coulomb = {s / c:+.3f}')
    write(os.path.join(a.out, 'alpha_p_transport.csv'),
          ['E_alpha_lab_MeV', 'lnL', 'coulomb_mb', 'nuclear_plus_interference_mb', 'ratio'], rows)

    rows = []
    for c, guess in (('P3/2', (50.0, -9.0)), ('P1/2', (62.0, -35.0))):
        E_R, half = el.resonance_pole(c, guess)
        rows.append([c, f'{E_R:.4f}', f'{2 * half:.4f}'])
        print(f'  {c} pole: E_R = {E_R:.3f} MeV, width {2 * half:.3f} MeV (c.m.)')
    write(os.path.join(a.out, 'alpha_p_poles.csv'), ['channel', 'E_R_MeV', 'width_MeV'], rows)


if __name__ == '__main__':
    main()
