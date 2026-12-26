"""
Second solution of the proton equation: kinetic factor K at fixed mean proton energy.

Written with Claude Code (Opus 5.6, Anthropic) in December 2026 from the text of the paper and
steady_burn.py; the main solver of this equation and its values of K were not available. See README.md.

The steady equation for the isotropic proton distribution f(v),

    (1/v^2) d/dv [v^2 (D f' + A f)] + B[f] - nu_F f + P_F/(Q n_p) f_M - nu_H/(2 v^2) d(v^3 f)/dv = 0,

is solved in its weak form (Galerkin method), not with the finite-volume scheme of the main code. The
ratio g = f/f_M is a cubic spline on cells uniform in v^(3/2). The equation is multiplied by each
B-spline and integrated over velocity; the B-splines add up to 1, so that particles are conserved
exactly. The Boltzmann operator B enters as the mean change of each B-spline in a nuclear collision,
integrated over the alpha speed, the relative speed and both scattering angles.

It shares with ../src the physical constants and the cross-section functions sigma(E), and with
steady_burn.py the reactivity, T_e of pure fuel, the Coulomb logarithm of the electrons, and the birth
spectrum and collision terms of the alphas, which use ../src/alpha_p_elastic.py. The proton-alpha
amplitude below is separate code. SciPy 1.12 or later is needed.

Usage: python proton_distribution.py [--jobs N] > proton_distribution.json     (less than 1 min)
"""
import argparse
import json
from multiprocessing import Pool

import numpy as np
from numpy.polynomial import legendre
from scipy.integrate import cumulative_simpson
from scipy.interpolate import BSpline, CubicSpline
from scipy.special import digamma

import steady_burn as sb

c, KEV, E4 = sb.c, sb.KEV, sb.E4
M_P, M_B, M_A, M_E, MU = sb.M_P, sb.M_B, sb.M_A, sb.M_E, sb.MU_PA
F_B, ENERGIES = 0.15, (200, 400, 600, 1000, 1700, 2000, 2500, 3000)          # proton energies (keV) for f/f_M
STANDARD = dict(cells=80, limit=7.0, nodes=5, panels=5, n_u=12, n_theta=12, n_phi=8, divide=0.2)
VARIANTS = {'no alphas': dict(alphas=False), 'Coulomb scattering by the alphas only': dict(nuclear=False),
            'n_alpha = 0.08 n_i': dict(n_alpha=0.08), 'n_i = 1e20 cm^-3': dict(n_i=1e20),
            'n_i = 1e24 cm^-3': dict(n_i=1e24)}
TESTS = {'160 cells': dict(cells=160), 'velocity limit 8.5': dict(cells=107, limit=8.5),
         'finer quadrature': dict(panels=8, n_u=18, n_theta=18, n_phi=12),
         'dividing angle 0.1': dict(divide=0.1), 'dividing angle 0.35': dict(divide=0.35)}


class Splines:
    """Cubic B-splines of x = v/(2 T_i/m_p)^(1/2) on cells uniform in x^(3/2), with Gauss nodes."""

    def __init__(self, cells, limit, nodes):
        self.cells, self.limit, self.edges = cells, limit, limit * np.linspace(0, 1, cells + 1)**(2 / 3)
        self.knots = np.concatenate([[0.0] * 3, self.edges, [limit] * 3])
        self.x, w = sb.gauss_panels(self.edges, nodes)
        self.weight = 4 / np.sqrt(np.pi) * self.x**2 * np.exp(-self.x**2) * w           # f_M d^3v / n_p
        basis = BSpline(self.knots, np.eye(cells + 3), 3)
        self.B, self.B1, self.B2 = (basis(self.x, order) for order in range(3))
        self.powers = np.hstack([basis(self.edges[:-1], p) / (1, 1, 2, 6)[p] for p in range(4)]).reshape(4 * cells, -1)
        s, w = legendre.leggauss(nodes)
        integral = legendre.legval(s, legendre.legint(np.eye(nodes), lbnd=-1)).T
        self.above = 1 - integral @ np.linalg.inv(legendre.legvander(s, nodes - 1)) / w

    def below(self, y):
        """Integrals from 0 up to each node of a function given by its node values times the weights."""
        y = y.reshape(self.cells, -1)
        return (np.cumsum(y.sum(axis=1))[:, None] - y @ self.above.T).ravel()


# ---------------------------------------------------------------- nuclear proton-alpha scattering
def excess(u, z):
    """Elastic cross section minus that of pure Coulomb scattering (cm^2/sr) for the relative speed u and
    z = sin^2(theta/2), from the effective-range expansions of three partial waves (lengths in fm)."""
    k, k_C = 1e-13 * MU * u / c.hbar_erg_s, 2e-13 * c.e_esu**2 * MU / c.hbar_erg_s**2
    eta = k_C / k
    C2, h = 2 * np.pi * eta / np.expm1(2 * np.pi * eta), digamma(1j * eta).real - np.log(eta)

    def wave(l, a, r, P=0.0):                                                # exp(i delta) sin(delta) / k
        q = (k**2 + k_C**2)**l
        return C2 * q / (-1 / a + r / 2 * k**2 - P / 4 * k**4 - 2 * k_C * q * h - 1j * C2 * q * k)

    turn = (1 + 1j * eta) / (1 - 1j * eta)                                   # Coulomb phases of S and P waves
    s, p1, p3 = wave(0, 4.97, 1.295), turn * wave(1, -19.36, 0.349), turn * wave(1, -44.83, -0.365, -2.39)
    coulomb = -eta / (2 * k * z) * np.exp(-1j * eta * np.log(z))
    nuclear, flip = s + (2 * p3 + p1) * (1 - 2 * z), (p3 - p1) * 2 * np.sqrt(z * (1 - z))
    return (2 * (coulomb.conj() * nuclear).real + abs(nuclear)**2 + abs(flip)**2) * c.fm2_to_cm2


def scattering(grid, unit, speeds, n_u, n_theta, n_phi, divide):
    """Change of each B-spline per second for a proton at each node and 1 alpha cm^-3 of each speed. Above
    the dividing angle, the final speeds enter through their moments 0-3 in each cell, which are all that
    a cubic spline needs. Below it, the change is expanded to second order in the change of velocity."""
    theta, w = sb.gauss_panels([2 * np.arcsin(divide), np.pi], n_theta)
    z, w = np.sin(theta / 2)**2, 2 * np.pi * np.sin(theta) * w / n_phi
    y, w_y = sb.gauss_panels(np.log([1e-6, divide**2]), 16)
    y, w_y = np.exp(y), 4 * np.pi * np.exp(y) * w_y
    u = np.geomspace(5e7, 2e10, 1000)[:, None]
    small = excess(u, y) * w_y @ np.array([y, y * y]).T
    table = CubicSpline(np.log(u[:, 0]), np.hstack([excess(u, z) * w, small]))
    s, w_s = legendre.leggauss(n_u)
    cos_phi, r, v_a = np.cos(np.pi * (np.arange(n_phi) + 0.5) / n_phi), M_A / (M_P + M_A), speeds[:, None]
    first_index = 4 * grid.cells * np.arange(speeds.size)[:, None, None, None]
    out = np.empty(grid.B.shape + speeds.shape)
    for i, v in enumerate(grid.x * unit):
        u = np.maximum(v, v_a) + np.minimum(v, v_a) * s
        along = (v * v + u * u - v_a**2) / (2 * v)                           # component of u parallel to v
        across2 = np.maximum(u * u - along**2, 0.0)
        rate = (w_s * u * u / (2 * np.maximum(v, v_a)))[..., None] * table(np.log(np.maximum(u, 5e7)))
        rate, m1, m2 = rate[..., :-2, None], rate[..., -2], rate[..., -1]
        mean = v * v - 4 * r * (v * along - r * u * u)[..., None] * z        # final v^2 = mean + swing cos(phi)
        swing = 4 * r * v * np.sqrt(across2)[..., None] * np.sqrt(z * (1 - z))
        x = np.minimum(np.sqrt(np.maximum(mean[..., None] + swing[..., None] * cos_phi, 0.0)) / unit, grid.limit)
        cell = np.minimum(grid.cells * (x / grid.limit)**1.5, grid.cells - 1).astype(int)
        index, offset = (first_index + 4 * cell).ravel(), x - grid.edges[cell]
        gain = sum(np.bincount(index + p, (rate * offset**p).ravel(), 4 * grid.cells * speeds.size) for p in range(4))
        parallel2 = r * r * (4 * along**2 * m2 + 2 * across2 * (m1 - m2))
        parallel = -2 * r * along * m1 + (4 * (r * u)**2 * m1 - parallel2) / (2 * v)
        out[i] = (gain.reshape(speeds.size, -1) @ grid.powers).T - np.outer(grid.B[i], n_phi * rate.sum((1, 2, 3)))
        out[i] += np.outer(grid.B1[i], parallel.sum(1) / unit) + np.outer(grid.B2[i], parallel2.sum(1) / (2 * unit**2))
    return out


# ---------------------------------------------------------------- fusion and alphas
def fusion_rate(name, T_i, v):
    """Fusion rate (cm^3/s) of a proton of speed v per boron nucleus of a Maxwellian at T_i."""
    u, b, v = np.sqrt(2 * sb.ENERGY * KEV / c.mu_pB11_g), M_B / (2 * T_i * KEV), v[:, None]
    spread = np.sqrt(b / np.pi) * u / v * np.exp(-b * (u - v)**2) * -np.expm1(-4 * b * u * v)
    return spread @ (sb.SIGMA[name](sb.ENERGY) * c.barn_cm2 * sb.WEIGHT * KEV / c.mu_pB11_g)


def alpha_distribution(name, T_i, n_p, n_B, T_e, debye, nuclear):
    """Speeds, f_alpha and n_alpha sustained by the Maxwellian fusion rate; n_e contains 2 n_alpha."""
    alphas, n_fuel, rate = sb.alphas(name, T_i), n_p + 5 * n_B, n_p * n_B * sb.reactivity(name, T_i)[0]
    v, n_a, last = alphas.v, 0.0, np.inf
    D_1 = (16 * np.pi * E4 / (M_A**2 * v) * sb.chandrasekhar(M_E * v * v / (2 * T_e * KEV))
           * sb.coulomb_log(n_fuel, T_e) * sb.relativistic_factor(T_e))                           # D_e / n_e
    D_i = sum(n * np.log(debye / b) * q for n, (q, b) in zip((n_p, n_B), alphas.ions))
    A_n, D_n = (n_p * q if nuclear else 0.0 for q in alphas.nuclear)                              # nuclear scattering
    while abs(n_a - last) > 1e-12 * n_p:
        D_e, last = (n_fuel + 2 * n_a) * D_1, n_a
        D, A = D_e + D_i + D_n, M_A * v / KEV * (D_e / T_e + D_i / T_i) + A_n
        growth = np.exp(cumulative_simpson(A / D, x=v, initial=0))
        source = 3 * rate * alphas.born_above / (4 * np.pi * v * v * D)
        f = cumulative_simpson(growth * source, x=v, initial=0) / growth
        n_a = cumulative_simpson(4 * np.pi * v * v * f, x=v)[-1]
    return v, f, n_a


# ---------------------------------------------------------------- proton equation
def ion_log(Z, m, u2, debye):
    """Coulomb logarithm of protons on ions with charge number Z, mass m and mean square relative speed u2."""
    mu = m * M_P / (m + M_P)
    return np.log(debye / max(Z * c.e_esu**2 / (mu * u2), c.hbar_erg_s / (2 * mu * np.sqrt(u2))))


def maxwellian_field(x, C, m, T_ratio):
    """D and A - 2 x D for Maxwellian field particles of mass m and temperature T_i/T_ratio."""
    D = C / x * sb.chandrasekhar(m / M_P * T_ratio * x * x)
    return np.array([D, 2 * x * D * (T_ratio - 1)])


def isotropic_field(x, C, m, density, energy, inverse):
    """The same for any isotropic distribution, from its integrals of 1 and x^2 below x and of 1/x above x."""
    D = C / 3 * (energy / x**3 + inverse)
    return np.array([D, C * M_P / m * density / x**2 - 2 * x * D])


def flux_matrix(grid, field):
    """Weak form of (1/v^2) d/dv [v^2 (D f' + A f)]; the flux is f_M [D g' + (A - 2 x D) g] with g = f/f_M."""
    D, drift = (grid.weight * field)[..., None]
    return -grid.B1.T @ (D * grid.B1 + drift * grid.B)


def alpha_matrix(grid, unit, C, v_a, f_a, kernel):
    """Coulomb collisions with the alphas and, unless kernel is None, nuclear scattering."""
    v = v_a / unit
    density, energy, inverse = (cumulative_simpson(4 * np.pi * unit**3 * v**2 * f_a * q, x=v, initial=0)
                                for q in (1.0, v**2, 1 / v))
    at_nodes = CubicSpline(v, [density, energy, inverse[-1] - inverse], axis=1)(np.clip(grid.x, v[0], v[-1]))
    matrix = flux_matrix(grid, isotropic_field(grid.x, 4 * C, M_A, *at_nodes))
    if kernel is not None:
        speeds, w, change = kernel
        number = 4 * np.pi * speeds**2 * w * CubicSpline(v_a, f_a)(speeds)
        matrix += (grid.weight[:, None] * (change @ number)).T @ grid.B      # change: nodes, splines, speeds
    return matrix


def iterate(grid, linear, C):
    """Spline coefficients of g. The rate of replacement P_F/(Q n_p) and nu_H are two more unknowns, which
    follow from the density and the mean energy of the protons. The term nu_H g is linearized."""
    n, x, g, nu_H, change = len(linear), grid.x, np.ones(len(linear)), 0.0, 1.0
    M, right = np.zeros((n + 2, n + 2)), np.append(np.zeros(n), [1.0, 1.5])
    M[n, :n] = M[:n, n] = grid.weight @ grid.B
    M[n + 1, :n] = (grid.weight * x * x) @ grid.B
    heating = flux_matrix(grid, np.array([0 * x, -x / 2]))
    while change > 1e-12:
        y = grid.weight * (grid.B @ g)
        protons = isotropic_field(x, C, M_P, grid.below(y), grid.below(y * x * x), np.sum(y / x) - grid.below(y / x))
        M[:n, :n], M[:n, n + 1] = linear + flux_matrix(grid, protons) + nu_H * heating, heating @ g
        right[:n] = nu_H * heating @ g
        last, solution = g, np.linalg.solve(M, right)
        g, nu_H = solution[:n], solution[n + 1]
        change = np.sum(grid.weight * abs(grid.B @ (g - last)))
    return g


def kinetic_factor(grid, kernel, name, T_i, n_i=1e14, alphas=True, nuclear=True, n_alpha=None, maxwellian=False):
    """nuclear: nuclear scattering in the equations of the protons and of the alphas. n_alpha: prescribed density
    of the alphas over n_i. maxwellian: no burnup and T_e = T_i, so that K = 1 without alphas."""
    n_p, n_B, x, unit = (1 - F_B) * n_i, F_B * n_i, grid.x, np.sqrt(2 * T_i * KEV / M_P)
    T_e = T_i if maxwellian else sb.balance(name, T_i, F_B, 'pure fuel', n_i)['T_e_keV']
    n_fuel, n_a, linear = n_p + 5 * n_B, 0.0, 0.0
    debye = np.sqrt(KEV / (4 * np.pi * c.e_esu**2 * (n_fuel / T_e + (n_p + 25 * n_B) / T_i)))
    C, v2 = 4 * np.pi * E4 / (M_P**2 * unit**3), 3 * T_i * KEV / M_P                    # v2: mean v^2 of protons
    if alphas:
        v_a, f_a, n_a = alpha_distribution(name, T_i, n_p, n_B, T_e, debye, nuclear)
        if n_alpha:
            f_a, n_a = f_a * n_alpha * n_i / n_a, n_alpha * n_i
        log = ion_log(2, M_A, v2 + 4000 * KEV / M_A, debye)
        linear = alpha_matrix(grid, unit, C * log, v_a, f_a, kernel if nuclear else None)
    log_e = sb.coulomb_log(n_fuel, T_e) * sb.relativistic_factor(T_e)
    log_B = ion_log(5, M_B, v2 + 3 * T_i * KEV / M_B, debye)
    linear = linear + flux_matrix(grid, maxwellian_field(x, C * (n_fuel + 2 * n_a) * log_e, M_E, T_i / T_e)
                                  + maxwellian_field(x, 25 * C * n_B * log_B, M_B, 1.0))
    burnup = grid.weight * n_B * fusion_rate(name, T_i, x * unit)
    if not maxwellian:
        linear = linear - grid.B.T @ (burnup[:, None] * grid.B)
    g = iterate(grid, linear, C * n_p * ion_log(1, M_P, 2 * v2, debye))
    ratio = BSpline(grid.knots, g, 3)(np.sqrt(np.array(ENERGIES) / T_i))
    return {'K': burnup @ grid.B @ g / burnup.sum(), 'T_e_keV': T_e, 'n_alpha_over_n_i': n_a / n_i,
            'f_over_f_M': {f'{E} keV': q for E, q in zip(ENERGIES, ratio)}}


# ---------------------------------------------------------------- cases
def run(group):
    """Cases with the same T_i and the same numerical settings, which share the scattering integrals."""
    T_i, changes, cases = group
    o = {**STANDARD, **changes}
    grid, unit = Splines(o['cells'], o['limit'], o['nodes']), np.sqrt(2 * T_i * KEV / M_P)
    low, high = (np.sqrt(2 * E * KEV / M_A) for E in (1.5 * T_i, sb.E_MAX))
    speeds, w = sb.gauss_panels(low + (high - low) * np.linspace(0, 1, o['panels'] + 1)**1.5, 6)
    kernel = speeds, w, scattering(grid, unit, speeds, *(o[key] for key in ('n_u', 'n_theta', 'n_phi', 'divide')))
    return [kinetic_factor(grid, kernel, name, T_i, **options) for name, _, options in cases]


def main():
    parser = argparse.ArgumentParser(description='Kinetic factor K of the proton distribution, as JSON on stdout.')
    parser.add_argument('--jobs', type=int, default=1, help='number of processes')
    groups = [(T, {}, [(name, f'{name}, {T} keV', {}) for name in sb.SIGMA]) for T in (300, 150, 200, 400, 600)]
    groups[0][2].extend((n, f'{n}, 300 keV, {label}', o) for n in ('TB', 'wang') for label, o in VARIANTS.items())
    groups[0][2].append(('wang', 'Maxwellian limit', dict(alphas=False, maxwellian=True)))
    groups += [(300, changes, [('wang', label, {})]) for label, changes in TESTS.items()]
    with Pool(parser.parse_args().jobs) as pool:
        results = pool.map(run, groups, chunksize=1)
    out = {label: r for (_, _, cases), values in zip(groups, results) for (_, label, _), r in zip(cases, values)}
    checks = {f'change of K, {label}': out.pop(label)['K'] - out['wang, 300 keV']['K'] for label in TESTS}
    checks['K - 1, no alphas, no burnup, T_e = T_i'] = out.pop('Maxwellian limit')['K'] - 1
    print(json.dumps({**out, 'numerical tests, wang, 300 keV': checks}, indent=2))


if __name__ == '__main__':
    main()
