#!/usr/bin/env python3
"""
Checks of the model against closed-form results, published fits and conservation laws.

Run:  python tests/test_model.py   (or with pytest; about 1 min)
"""
import json
import os
import sys

import numpy as np
from scipy.integrate import quad
from scipy.special import erf

_THIS = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.normpath(os.path.join(_THIS, '..', d)) for d in ('src', 'scripts')]

import alpha_balance as ab                       # noqa: E402
import alpha_margin as am                        # noqa: E402
import alpha_p_elastic as el                     # noqa: E402
import cross_section_table as xt                 # noqa: E402
import cross_sections as cs                      # noqa: E402
import kinetic_model as km                       # noqa: E402
import margin_ledger as ml                       # noqa: E402
import power_balance as pb                       # noqa: E402
from constants import E_rest_keV, Q_pB11_keV, Z_alpha, Z_B, e_esu, keV_to_erg, m_alpha_g, m_e_g, m_p_g   # noqa: E402

N_P, N_B = 0.85e14, 0.15e14


def close(name, value, target, rel):
    d = abs(value / target - 1.0)
    print(f'    {name}: {value:.6g} (expected {target:.6g}, difference {d:.1e}, limit {rel:g})')
    assert d <= rel, name


# ---------------------------------------------------------------- cross sections
def test_constants():
    close('Gamow energy (keV) against Tentori & Belloni', cs.E_G_keV, 22589.0, 1e-4)
    close('energy per reaction (MeV)', Q_pB11_keV / 1e3, 8.682, 1e-4)


def test_reactivity():
    for T in (100.0, 300.0, 500.0):
        with cs.use_cross_section('TB'):
            close(f'TB, {T:.0f} keV, against the published fit', cs.reactivity(T)[0], cs.sigma_v_TB_analytic(T)[0], 0.01)
        for xs in ml.XS:
            close(f'{xs}, {T:.0f} keV, against adaptive quadrature', float(pb.reactivity(T, xs)), xt.adaptive(xs, T), 1e-5)


# ---------------------------------------------------------------- electrons
def test_relativistic_factors():
    for T in (50.0, 150.0, 300.0):
        x = T / E_rest_keV
        norm = quad(lambda p: p * p * np.exp(-(np.sqrt(1 + p * p) - 1) / x), 0, np.inf)[0]
        close(f'R({T:.0f} keV), Putvinski et al. Eq. (10)', float(pb.relativistic_R(T)),
              (1 + 2 * x + 2 * x * x) * np.sqrt(np.pi * x / 2) * x / norm, 1e-7)
        E = quad(lambda p: p * p * (np.sqrt(1 + p * p) - 1) * np.exp(-(np.sqrt(1 + p * p) - 1) / x), 0, np.inf)[0] / norm
        close(f'mean electron energy at {T:.0f} keV', float(pb.electron_energy(T)), E_rest_keV * E, 1e-7)


def test_exchange_against_nrl():
    """NRL formulary: nu = c (m1 m2)^1/2 Z1^2 Z2^2 n lnL/(m1 T2 + m2 T1)^3/2, T in eV. The formulary
    prints c = 1.8e-19; with all digits it is 8 (2 pi)^1/2 e^4/3 per eV^(3/2) = 1.754e-19."""
    ions, T_i, T_e = pb.mixture(N_P, N_B), 160.0, 150.0
    n_e = pb.electron_density(ions)
    c = 8.0 / 3.0 * np.sqrt(2.0 * np.pi) * e_esu**4 / (1e-3 * keV_to_erg)**1.5
    assert f'{c:.1e}' == '1.8e-19'
    nu = sum(c * np.sqrt(m_e_g * m) * Z**2 * n * 19.7 / (1e3 * (m_e_g * T_i + m * T_e))**1.5 for n, Z, m in ions)
    ours = float(pb.exchange_coefficient(ions, n_e, T_e, 19.7)) / float(pb.relativistic_R(T_e))
    close('exchange coefficient (W cm^-3 keV^-1)', ours, 1.5 * n_e * nu * keV_to_erg * 1e-7, 1e-3)


def test_alpha_share():
    """Electron share of the slowing-down energy, cold ions: closed form against its integral."""
    ions = pb.mixture(N_P, N_B)
    n_e = pb.electron_density(ions)
    E_c, E_0 = float(pb.critical_energy(ions, n_e, 150.0)), Q_pB11_keV / 3
    close('electron share', float(pb.alpha_electron_share(ions, n_e, 150.0)),
          quad(lambda E: 1 / (1 + (E_c / E)**1.5), 0, E_0)[0] / E_0, 1e-6)


# ---------------------------------------------------------------- distributions
def test_maxwellian_is_preserved():
    """No burnup, no alphas: K = 1 for T_e = T_i, up to a grid error that falls as h^2; for T_e < T_i
    the electron friction is linear in v up to (v/v_te)^2, and the uniform rescaling balances it."""
    d = [km.solve(300.0, 0.15, 1e14, 'wang', alphas=None, burnout=False, T_e=300.0, n=n)['K'] - 1.0 for n in (150, 300)]
    print(f'    K - 1 at T_e = T_i: {d[0]:.2e} (150 cells), {d[1]:.2e} (300 cells)')
    assert abs(d[1]) < 5e-5 and 3.5 < d[0] / d[1] < 4.5
    close('K at T_e = 150 keV', km.solve(300.0, 0.15, 1e14, 'wang', alphas=None, burnout=False, T_e=150.0)['K'], 1.0, 1e-4)


def test_boltzmann_operator():
    """p-alpha operator: conserves particles, and leaves them alone if both species have one temperature."""
    g = km.Grid(7.0 * np.sqrt(2 * 300.0 * keV_to_erg / m_p_g), 150)
    a = km.Grid(7.0 * np.sqrt(2 * 300.0 * keV_to_erg / m_alpha_g), 200)
    N_p, N_a = g.vol * km.maxwellian(1e12, m_p_g, 300.0, g.v), a.vol * km.maxwellian(1e12, m_alpha_g, 300.0, a.v)
    for name, grid, N, R, m in (('protons on alphas', g, N_p, km.nuclear_boltzmann(g, a, N_a), m_p_g),
                                ('alphas on protons', a, N_a, km.nuclear_boltzmann(a, g, N_p, m_alpha_g, m_p_g), m_alpha_g)):
        gross = np.sum(np.abs(np.diag(R)) * N)
        E = 0.5 * m * grid.v**2 / (1.5 * 300.0 * keV_to_erg)
        number, energy = abs(np.sum(R @ N)) / gross, abs(np.sum(E * (R @ N))) / gross
        print(f'    {name}: number source {number:.1e}, energy source {energy:.1e} per collision')
        assert number < 1e-12 and energy < 2e-3


def energy_loss(E, m_f, Z_f, n_f, T_f, lnL):
    """Mean energy loss rate (keV/s) of an alpha on a Maxwellian, NRL formulary."""
    v = np.sqrt(2.0 * E * keV_to_erg / m_alpha_g)
    x = m_f * v**2 / (2.0 * T_f * keV_to_erg)
    dpsi = 2.0 / np.sqrt(np.pi) * np.sqrt(x) * np.exp(-x)
    nu_0 = 4.0 * np.pi * (Z_alpha * Z_f * e_esu**2)**2 * lnL * n_f / (m_alpha_g**2 * v**3)
    return 2.0 * (m_alpha_g / m_f * (erf(np.sqrt(x)) - dpsi) - dpsi) * nu_0 * E


def test_slowing_down():
    """Alpha distribution on cold ions against the mean energy loss without energy diffusion."""
    T_i, T_e, E_cut, lnL = 1.0, 20.0, 100.0, 17.0
    fuel = [(N_P + Z_B * N_B, 1, m_e_g, T_e)] + [(n, Z, m, T_i) for n, Z, m in pb.mixture(N_P, N_B)]
    p = km.alpha_population(N_P, N_B, T_i, T_e, 0.0, dict.fromkeys(('pe', 'ae', 'pp', 'pB', 'ap', 'aB'), lnL), 1.0,
                            nuclear=False, shape='mono', E_cut=E_cut, n=1600)

    def rates(E):
        return [energy_loss(E, m, Z, n, T, lnL) for n, Z, m, T in fuel]

    E_0 = Q_pB11_keV / 3
    close('energy to electrons (keV)', p['to_e'], quad(lambda E: rates(E)[0] / sum(rates(E)), E_cut, E_0)[0], 0.01)
    close('slowing-down time (s)', p['density'], quad(lambda E: 1.0 / sum(rates(E)), E_cut, E_0)[0], 0.005)
    close('energy balance of the alphas (keV)', p['to_e'] + p['to_p'] + p['to_B'] + E_cut, p['E_birth'], 0.002)


def test_birth_spectrum():
    """One alpha, and three alphas carry Q + <E_cm> + (3/2) T_i."""
    E = np.linspace(0.0, np.sqrt(14000.0), 4001)**2
    for shape in ('two', 'mono'):
        S = km.birth_spectrum(E, 300.0, 600.0, shape)
        close(f'{shape}: norm', np.trapezoid(S, E), 1.0, 1e-5)
        close(f'{shape}: mean energy (keV)', np.trapezoid(S * E, E), (Q_pB11_keV + 600.0) / 3 + 150.0, 1e-5)
        assert S.min() >= 0.0


def test_alpha_p_scattering():
    s, r = el.dsigma_cm(0.05, np.radians(60.0))
    close('Rutherford limit at 50 keV, 60 degrees', float(s), float(r), 0.02)
    E_R, half = el.resonance_pole('P3/2')
    print(f'    P3/2 pole at {E_R:.3f} MeV, width {2 * half:.3f} MeV; phase at 6 MeV '
          f'{np.degrees(float(el.phase_shift(6.0, "P3/2"))):.0f} deg')
    assert 1.4 < E_R < 2.0 and 1.0 < 2 * half < 1.6
    assert float(el.phase_shift(6.0, 'P3/2')) > 0.5 * np.pi               # beyond the resonance


# ---------------------------------------------------------------- margins
def test_margins():
    for xs, fuel, alphas, steady in (('TB', 0.96683, 0.91273, 0.72419), ('wang', 0.80503, 0.76719, 0.62870),
                                     ('NS', 0.77929, 0.74698, 0.62041)):
        close(f'{xs}: pure fuel', ml.peak(dict(ml.REFERENCE, xs=xs))['M'], fuel, 1e-4)
        close(f'{xs}: with alphas', ab.peak(xs)['M'], alphas, 1e-4)
        close(f'{xs}: steady burn', ab.peak(xs, exhaust=True)['M_x'], steady, 1e-4)


def test_steady_burn_against_separate_program():
    """Electrons and alphas of the steady burn at the maxima that validation/steady_burn.py found."""
    with open(os.path.join(_THIS, '..', 'validation', 'steady_burn.json'), encoding='utf-8') as fh:
        other = json.load(fh)
    for xs in ml.XS:
        o = other[xs]['steady burn']
        b = ab.balance((1.0 - o['f_B']) * 1e14, o['f_B'] * 1e14, o['T_i_keV'], xs, exhaust=True)
        close(f'{xs}: T_e (keV)', b['T_e'], o['T_e_keV'], 1e-4)
        close(f'{xs}: alpha density over n_i', b['n_alpha_over_ni'], o['n_alpha_over_n_i'], 1e-3)
        close(f'{xs}: alpha heating of the electrons over P_F', b['P_ae'] / b['P_F'], o['P_alpha_e_over_P_F'], 1e-3)


def test_proton_distribution_against_separate_program():
    """K and f/f_M of the reference case at 300 keV against validation/proton_distribution.json."""
    with open(os.path.join(_THIS, '..', 'validation', 'proton_distribution.json'), encoding='utf-8') as fh:
        other = json.load(fh)['wang, 300 keV']
    r = km.solve(300.0, 0.15, 1e14, 'wang', alphas='fusion')
    E = 0.5 * m_p_g * r['grid'].v**2 / keV_to_erg
    for k, ratio in other['f_over_f_M'].items():
        E_p = float(k.split()[0])
        close(f'f/f_M at {k}', np.interp(E_p, E, r['f'] / r['f_M']), ratio, 1e-3 if E_p <= 2000.0 else 1e-2)
    close('kinetic factor', r['K'], other['K'], 5e-5)


def test_share_of_electrons():
    b = am.run(('TB', 1e14, 'charge', {}))                       # columns that alpha_margin.py keeps
    s = dict(am.share(('TB', b)))
    parts = [v for k, v in s.items() if k.startswith('  contribution')]
    assert len(parts) == 3 and min(parts) > 0.02
    close('electron share, sum of the contributions', s['cold ions, one birth energy Q/3'] + sum(parts), s['all three'], 1e-9)
    close('electron share, same as in the balance', s['and nuclear scattering'], b['f_ae'], 1e-3)


def test_external_power():
    """External power of a steady burn: total balance against the balance of the ions alone.
    The ions also heat the alphas born below E_cut to that energy."""
    n_i = 1e14
    for xs, T_i, f_B, tau_E in (('TB', 264.0, 0.127, np.inf), ('wang', 267.0, 0.127, np.inf), ('NS', 254.0, 0.126, np.inf),
                                ('wang', 270.0, 0.15, np.inf), ('wang', 270.0, 0.15, 30.0)):
        b = ab.balance((1 - f_B) * n_i, f_B * n_i, T_i, xs, exhaust=True, tau_E=tau_E)
        rate, pop = b['P_F'] / Q_pB11_keV, b['population']
        to_ions = 3.0 * rate * (pop['to_p'] + pop['to_pN'] + pop['to_B'] - pop['E_below'])
        ions = (b['P_ie'] + 1.5 * T_i * n_i * keV_to_erg * 1e-7 / tau_E + rate * (b['E_cm'] + 1.5 * T_i) - to_ions)
        close(f'{xs}, T_i = {T_i:.0f} keV, tau_E = {tau_E:g} s', ions, (1.0 / b['M_x'] - 1.0) * b['P_F'], 5e-4)


if __name__ == '__main__':
    failed = 0
    for name, fn in [(n, f) for n, f in globals().items() if n.startswith('test_')]:
        print(name)
        try:
            fn()
        except AssertionError as e:
            failed += 1
            print(f'    FAILED {e}')
    print('all passed' if not failed else f'{failed} failed')
    sys.exit(failed > 0)
