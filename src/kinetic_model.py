"""
kinetic_model.py — steady isotropic proton distribution at fixed mean energy
and the kinetic factor of the p-11B fusion power.

Proton equation (f = f(v), Int f d3v = n_p, <m_p v^2/2> = (3/2) T_i):

  0 = (1/v^2) d/dv [ v^2 ( D df/dv + W f ) ] + B_N[f] - nu_fus(v) f + S f_M/n_p
      - (nu_H/2) (1/v^2) d/dv ( v^3 f )

  D, W     Fokker-Planck diffusion coefficient and drag (W > 0 slows down),
           summed over protons (evaluated with f itself, iterated), boron and
           electrons (Maxwellian, T_i and T_e; exact error-function form; only
           the electrons of the fuel) and the fast alphas (Rosenbluth integrals
           over the alpha distribution);
  B_N      nuclear plus interference part of p-4He elastic scattering
           (alpha_p_elastic): linear Boltzmann operator for sin(theta/2) > T_SPLIT,
           first two velocity moments below;
  nu_fus   n_B <sigma g> over Maxwellian boron; S restores the density with
           Maxwellian protons at T_i;
  nu_H     uniform rescaling of all speeds (heating if positive), chosen so that
           the mean energy stays (3/2) T_i. It leaves a Maxwellian a Maxwellian.

The kinetic factor is K = P_F[f]/P_F[f_M(T_i)] at equal density and equal mean
energy.

Fast alphas: the same operator for test alphas on Maxwellian electrons,
protons and boron, with the fusion birth spectrum as source and f = 0 at and below
E_CUT_OVER_TI * T_i (thermalised alphas are ash, not part of the fast population).

Units: CGS; energies and temperatures in keV; powers relative to P_F.
"""
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.linalg import solve_banded
from scipy.special import erf

import alpha_p_elastic as el
import cross_sections as cs
import power_balance as pb
from constants import (Q_pB11_keV, Z_alpha, Z_B, Z_p, e_esu, fm2_to_cm2, hbar_erg_s,
                       keV_to_erg, m_alpha_g, m_B_g, m_e_g, m_p_g, mu_pB11_g)

T_SPLIT = 0.2             # sin(theta/2) separating velocity moments and Boltzmann operator
E_CUT_OVER_TI = 1.5       # lower edge of the fast-alpha population in units of T_i
N_V, V_MAX_VTH = 300, 7.0         # proton grid: cells, upper edge in sqrt(2 T_i/m_p)
N_VA, E_A_MAX_KEV = 400, 14000.0  # alpha grid
MU_PA_G = m_p_g * m_alpha_g / (m_p_g + m_alpha_g)
ERG_TO_MEV = 1e-3 / keV_to_erg


# ---------------------------------------------------------------- grids
class Grid:
    """Uniform speed grid; vol are shell volumes, so N = vol * f."""

    def __init__(self, v_max, n):
        self.edge = np.linspace(0.0, v_max, n + 1)
        self.v = 0.5 * (self.edge[1:] + self.edge[:-1])
        self.vol = 4.0 * np.pi / 3.0 * np.diff(self.edge**3)
        self.face = self.edge[1:-1]
        self.h = self.edge[1]
        self.n = n


def maxwellian(n, m, T_keV, v):
    T = T_keV * keV_to_erg
    return n * (m / (2.0 * np.pi * T))**1.5 * np.exp(-0.5 * m * v**2 / T)


# ---------------------------------------------------------------- Coulomb logarithms
def coulomb_logs(n_p, n_B, T_i, T_e, E_alpha_keV=2000.0):
    """Electron-ion: NRL value used in the electron power balance. Ion-ion:
    ln(lambda_D/b), b the larger of Z1 Z2 e^2/(mu u^2) and hbar/(2 mu u), with u
    the rms relative speed and lambda_D from electrons and ions."""
    n_e = n_p * Z_p + n_B * Z_B
    k_D2 = 4.0 * np.pi * e_esu**2 / keV_to_erg * (n_e / T_e + (n_p * Z_p**2 + n_B * Z_B**2) / T_i)

    def ii(m1, Z1, u1sq, m2, Z2):
        mu = m1 * m2 / (m1 + m2)
        u = np.sqrt(u1sq + 3.0 * T_i * keV_to_erg / m2)
        b = max(Z1 * Z2 * e_esu**2 / (mu * u**2), hbar_erg_s / (2.0 * mu * u))
        return -np.log(b * np.sqrt(k_D2))

    up = 3.0 * T_i * keV_to_erg / m_p_g
    ua = 2.0 * E_alpha_keV * keV_to_erg / m_alpha_g
    ei = float(pb.coulomb_log_ei(n_e, T_e))
    return {'pe': ei, 'ae': ei, 'pp': ii(m_p_g, Z_p, up, m_p_g, Z_p), 'pB': ii(m_p_g, Z_p, up, m_B_g, Z_B),
            'ap': ii(m_alpha_g, Z_alpha, ua, m_p_g, Z_p), 'aB': ii(m_alpha_g, Z_alpha, ua, m_B_g, Z_B)}


# ---------------------------------------------------------------- Fokker-Planck coefficients
def maxwellian_field(v, m, Z, n_f, m_f, Z_f, T_f, lnL):
    """D and W of a test particle (m, Z) on a Maxwellian field (exact)."""
    T = T_f * keV_to_erg
    x = v / np.sqrt(2.0 * T / m_f)
    P = erf(x) - 2.0 / np.sqrt(np.pi) * x * np.exp(-x**2)
    D = 4.0 * np.pi * lnL * (Z * Z_f * e_esu**2 / m)**2 * n_f * T / m_f * P / v**3
    return D, m * v * D / T


def isotropic_field(v, m, Z, grid, N_f, m_f, Z_f, lnL):
    """D and W on an isotropic field distribution given as cell contents N_f."""
    c = 2.0 * np.pi * lnL * (Z * Z_f * e_esu**2 / m)**2

    def cum(q):
        return np.interp(v, grid.edge, np.concatenate([[0.0], np.cumsum(q)]))

    below = cum(N_f * grid.v**2)
    above = np.sum(N_f / grid.v) - cum(N_f / grid.v)
    return 2.0 / 3.0 * c * (below / v**3 + above), 2.0 * c * m / m_f * cum(N_f) / v**2


_ZETA, _WZ = np.polynomial.legendre.leggauss(32)
_E_TAB = np.concatenate([np.geomspace(0.01, 0.1, 15)[:-1], np.linspace(0.1, 16.0, 319)])     # MeV
_MOM = {}


def _moment_table(t_max):
    if t_max not in _MOM:
        _MOM[t_max] = np.array([el.transport_excess(E, t_max) for E in _E_TAB]).T * fm2_to_cm2
    return _MOM[t_max]


def nuclear_moments(v, m, grid, N_f, t_max=1.0):
    """D and W from the first two velocity moments of the excess p-4He cross
    section (sin(theta/2) < t_max); m is the test mass (proton or alpha), N_f the
    cell contents of the isotropic partner distribution."""
    S1t, SBt, S2t = _moment_table(t_max)
    r = MU_PA_G / m
    keep = N_f > 1e-12 * N_f.max()
    vf, Nf = grid.v[keep][:, None], N_f[keep][:, None]

    def moments(s):
        A, Bl, Bt = np.zeros((3, s.size))
        for i, x in enumerate(s):
            u = np.sqrt(np.maximum(x * x + vf**2 - 2.0 * x * vf * _ZETA, 1e-30 * x * x))
            c2 = (x - vf * _ZETA) / u
            E = 0.5 * MU_PA_G * u**2 * ERG_TO_MEV
            S1, SB, S2 = (np.interp(E, _E_TAB, q, left=0.0) for q in (S1t, SBt, S2t))
            w = 0.5 * _WZ * Nf
            A[i] = -r * np.sum(w * u**2 * c2 * S1)
            c2 = c2**2
            Bl[i] = r * r * np.sum(w * u**3 * (c2 * SB + 0.5 * (1.0 - c2) * S2))
            Bt[i] = r * r * np.sum(w * u**3 * (0.5 * (1.0 - c2) * SB + 0.25 * (1.0 + c2) * S2))
        return A, Bl, Bt

    h = 1e-3 * v
    A, Bl, Bt = moments(v)
    dB = ((v + h)**2 * moments(v + h)[1] - (v - h)**2 * moments(v - h)[1]) / (2.0 * h * v**2)
    return 0.5 * Bl, -A + 0.5 * (dB - 2.0 * Bt / v)


def nuclear_boltzmann(grid, fgrid, N_f, m=m_p_g, m_f=m_alpha_g, t_min=T_SPLIT, n_t=24, n_zeta=16, n_phi=8,
                      n_groups=60):
    """Rate matrix R (1/s) of the linear Boltzmann operator for protons on fast
    alphas (or, with m = m_alpha and m_f = m_p, for alphas on protons), excess cross
    section at sin(theta/2) > t_min; N_f are the cell contents of the partner; dN/dt = R @ N.
    The deposition conserves number and energy."""
    edges = np.linspace(0, fgrid.n, n_groups + 1).astype(int)
    Ng = np.add.reduceat(N_f, edges[:-1])
    vg = np.add.reduceat(N_f * fgrid.v, edges[:-1]) / np.maximum(Ng, 1e-300)
    ok = Ng > 1e-10 * Ng.max()
    Ng, vg = Ng[ok][:, None], vg[ok][:, None]
    x, w = np.polynomial.legendre.leggauss(n_t)
    t = t_min + 0.5 * (1.0 - t_min) * (x + 1.0)
    wt = 0.5 * (1.0 - t_min) * w * 8.0 * np.pi * t
    ct, st = 1.0 - 2.0 * t**2, 2.0 * t * np.sqrt(1.0 - t**2)
    Eg = np.linspace(0.02, 16.0, 1600)
    tab = el.excess_table(Eg, t) * fm2_to_cm2
    z, wz = np.polynomial.legendre.leggauss(n_zeta)
    cphi = np.cos((np.arange(n_phi) + 0.5) * np.pi / n_phi)
    M = m + m_f
    E = 0.5 * m * grid.v**2
    R = np.zeros((grid.n, grid.n))
    for i, s in enumerate(grid.v):
        u = np.sqrt(s * s + vg**2 - 2.0 * s * vg * z)
        Vx, Vy = (m * s + m_f * vg * z) / M, m_f * vg * np.sqrt(1.0 - z**2) / M
        V = np.hypot(Vx, Vy)
        cps = ((s - vg * z) * Vx - vg * np.sqrt(1.0 - z**2) * Vy) / (u * V)
        sps = np.sqrt(np.maximum(1.0 - cps**2, 0.0))
        q = np.clip((0.5 * MU_PA_G * u**2 * ERG_TO_MEV - Eg[0]) / (Eg[1] - Eg[0]), 0.0, Eg.size - 1.001)
        j = q.astype(int)
        fr = (q - j)[..., None]
        rate = (Ng * 0.5 * wz * u)[..., None] * (tab[j] * (1.0 - fr) + tab[j + 1] * fr) * wt
        cchi = (cps[..., None] * ct)[..., None] + (sps[..., None] * st)[..., None] * cphi
        up = m_f / M * u
        w2 = (V**2 + up**2)[..., None, None] + (2.0 * V * up)[..., None, None] * cchi
        En = 0.5 * m * w2.ravel()
        r = np.repeat(rate[..., None] / n_phi, n_phi, axis=-1).ravel()
        k = np.clip(np.searchsorted(E, En) - 1, 0, grid.n - 2)
        a = np.clip((En - E[k]) / (E[k + 1] - E[k]), 0.0, 1.0)
        R[:, i] = np.bincount(k, r * (1.0 - a), grid.n) + np.bincount(k + 1, r * a, grid.n)
        R[i, i] -= r.sum()
    return R


def flux_matrix(D, W, grid):
    """Tridiagonal operator (1/v^2) d/dv[v^2 (D f' + W f)] on cell values f,
    exponentially fitted at the faces (Chang-Cooper); conserves particles and
    returns zero for f' / f = -W/D. Rows: super-, main, sub-diagonal."""
    z = W * grid.h / D
    small = np.abs(z) < 1e-6
    zs = np.where(small, 1.0, z)
    bern = np.where(small, 1.0 - 0.5 * z, zs / np.expm1(zs))         # z/(exp(z)-1)
    area = 4.0 * np.pi * grid.face**2 * D / grid.h
    lo, up = area * bern, area * (bern + z)                          # weights of f_i, f_{i+1}
    ab = np.zeros((3, grid.n))
    ab[1, :-1] -= lo / grid.vol[:-1]
    ab[0, 1:] += up / grid.vol[:-1]
    ab[1, 1:] -= up / grid.vol[1:]
    ab[2, :-1] += lo / grid.vol[1:]
    return ab


# ---------------------------------------------------------------- fusion
def reaction_kernel(v, T_B, sigma, E_max_keV=9760.0, n_g=6001):
    """<sigma g> (cm^3/s) of a proton of speed v on Maxwellian boron at T_B."""
    g = np.linspace(0.0, np.sqrt(2.0 * E_max_keV * keV_to_erg / mu_pB11_g), n_g)[1:]
    sg = sigma(0.5 * mu_pB11_g * g**2 / keV_to_erg) * 1e-24 * g
    u = np.sqrt(2.0 * T_B * keV_to_erg / m_B_g)
    out = np.empty_like(v)
    for i, x in enumerate(v):
        pdf = g / (np.sqrt(np.pi) * u * x) * np.exp(-((g - x) / u)**2) * -np.expm1(-4.0 * g * x / u**2)
        out[i] = np.trapezoid(sg * pdf, g)
    return out


def birth_spectrum(E, T_i, E_cm_mean, shape='two'):
    """Alpha birth spectrum per alpha (1/keV) in the laboratory frame.

    In the reaction frame the three alphas share Q + <E_cm>. 'two': 2/3 of the
    alphas around 4/9 and 1/3 around 1/9 of that energy (the 4 and 1 MeV groups
    of Stave et al. 2011) with assumed standard deviations of 350 and 550 keV;
    'mono': all at 1/3. The velocity of the reacting pair (Maxwellian at T_i, mass
    3 m_alpha) and the width of a group are added as isotropic Gaussian velocities,
    so that S >= 0, Int S dE = 1, and the mean energy of a group is exactly
    E_g + T_i/2 (three alphas carry Q + <E_cm> + (3/2) T_i)."""
    tot = Q_pB11_keV + E_cm_mean
    groups = {'two': ((2 / 3, 4 / 9, 350.0), (1 / 3, 1 / 9, 550.0)), 'mono': ((1.0, 1 / 3, 30.0),)}[shape]
    S = np.zeros_like(E)
    for w, frac, s in groups:
        E_g = frac * tot
        th = T_i / 3.0 + s**2 / (2.0 * E_g)                          # m_alpha <dv_x^2>
        e0 = E_g + 0.5 * T_i - 1.5 * th
        a, b = np.sqrt(E), np.sqrt(e0)
        S += w * (np.exp(-(a - b)**2 / th) - np.exp(-(a + b)**2 / th)) / np.sqrt(4.0 * np.pi * e0 * th)
    return S


def _energy_input(grid, D, W, f, m):
    """Power (erg cm^-3 s^-1) given to a species by coefficients D, W."""
    flux = D * np.diff(f) / grid.h + W * 0.5 * (f[1:] + f[:-1])
    return -4.0 * np.pi * np.sum(grid.face**2 * flux * m * grid.face) * grid.h


_PROTON_MOMENTS, _PROTON_BOLTZMANN = {}, {}
DT_NODE = 20.0            # keV, spacing of the T_i nodes in _alpha_proton_moments


def _unit_protons(T):
    """Maxwellian protons of density 1: grid and cell contents."""
    pg = Grid(6.0 * np.sqrt(2.0 * T * keV_to_erg / m_p_g), 200)
    return pg, pg.vol * maxwellian(1.0, m_p_g, T, pg.v)


def _alpha_proton_moments(g, T_i, t_max=1.0):
    """nuclear_moments of alphas on Maxwellian protons at T_i, per unit density.
    Computed once per T_i node on a fixed speed grid; cubic interpolation in T_i and v."""
    k = max(int(T_i / DT_NODE) - 1, 1)
    nodes = DT_NODE * np.arange(k, k + 4)
    face = Grid(1.03 * np.sqrt(2.0 * E_A_MAX_KEV * keV_to_erg / m_alpha_g), g.n).face
    q = 0.0
    for T in nodes:
        key = (g.n, float(T), t_max)
        if key not in _PROTON_MOMENTS:
            _PROTON_MOMENTS[key] = np.array(nuclear_moments(face, m_alpha_g, *_unit_protons(T), t_max))
        q = q + _PROTON_MOMENTS[key] * np.prod([(T_i - t) / (T - t) for t in nodes if t != T])
    return tuple(CubicSpline(face, q, axis=1)(g.face))


def alpha_population(n_p, n_B, T_i, T_e, E_cm_mean, logs, R_e, nuclear=True, shape='two',
                     E_cut=None, n=N_VA, n_e=None, T_pair=None):
    """Steady fast-alpha distribution for a source of 1 alpha cm^-3 s^-1:
    grid, cell contents N (cm^-3 per unit source), density (s) and the energy
    per alpha (keV) at birth and given to electrons, protons and boron. E_below is the
    energy per alpha that lifts the alphas born below E_cut to E_cut. n_e defaults to the
    electrons of the fuel, and the temperature T_pair of the motion of the reacting pairs to T_i.
    nuclear: True (nuclear scattering on protons by its first two velocity moments), a number
    (the same, with the nuclear part of the cross section multiplied by it), 'boltzmann' (linear
    Boltzmann operator for sin(theta/2) > T_SPLIT, moments below) or False."""
    E_cut = E_CUT_OVER_TI * T_i if E_cut is None else E_cut
    v_max, v_cut = (np.sqrt(2.0 * E * keV_to_erg / m_alpha_g) for E in (E_A_MAX_KEV, E_cut))
    k_cut = round(n * v_cut / v_max - 0.5)
    g = Grid(v_cut * n / (k_cut + 0.5), n)                              # f = 0 at the center of cell k_cut
    n_e = n_p + Z_B * n_B if n_e is None else n_e
    De, We = maxwellian_field(g.face, m_alpha_g, Z_alpha, n_e, m_e_g, 1, T_e, logs['ae'])
    ch = {'e': (De * R_e, We * R_e),
          'p': maxwellian_field(g.face, m_alpha_g, Z_alpha, n_p, m_p_g, Z_p, T_i, logs['ap']),
          'B': maxwellian_field(g.face, m_alpha_g, Z_alpha, n_B, m_B_g, Z_B, T_i, logs['aB'])}
    if nuclear:
        scale, t_max = (1.0, T_SPLIT) if nuclear == 'boltzmann' else (float(nuclear), 1.0)
        ch['pN'] = tuple(scale * n_p * c for c in _alpha_proton_moments(g, T_i, t_max))
    ab = flux_matrix(sum(c[0] for c in ch.values()), sum(c[1] for c in ch.values()), g)
    E = 0.5 * m_alpha_g * g.v**2 / keV_to_erg
    src = birth_spectrum(E, T_i if T_pair is None else T_pair, E_cm_mean, shape) * g.v
    src /= src.sum()
    cut = np.arange(n) <= k_cut
    ab[1] -= np.where(cut, 1e8 * np.abs(ab[1]).max(), 0.0)              # absorbing at any density
    R = None
    if nuclear == 'boltzmann':
        key = (n, float(T_i), float(E_cut))
        if key not in _PROTON_BOLTZMANN:
            _PROTON_BOLTZMANN[key] = nuclear_boltzmann(g, *_unit_protons(T_i), m=m_alpha_g, m_f=m_p_g)
        R = n_p * _PROTON_BOLTZMANN[key]
        A = np.diag(ab[1]) + np.diag(ab[0, 1:], 1) + np.diag(ab[2, :-1], -1) + R * g.vol / g.vol[:, None]
        f = np.linalg.solve(A, -src / g.vol)
    else:
        f = solve_banded((1, 1), ab, -src / g.vol)
    f[cut] = 0.0
    N = g.vol * f
    out = {'grid': g, 'N': N, 'density': N.sum(), 'E_birth': float(np.sum(src * E)),
           'E_below': float(np.sum(src[cut] * (E_cut - E[cut])))}
    for k, (D, W) in ch.items():
        out['to_' + k] = -_energy_input(g, D, W, f, m_alpha_g) / keV_to_erg
    if R is not None:
        out['to_pN'] -= float(np.sum(E * (R @ N)))
    return out


# ---------------------------------------------------------------- proton distribution
def solve(T_i, f_B, n_i, xs, alphas=None, nuclear='boltzmann', T_e=None, logs=None, R_e=None,
          field='self', heating='rescaling', burnout=True, shape='two', E_cut=None, alpha_nuclear=True,
          scale=1.0, n=N_V, v_max=V_MAX_VTH, t_split=T_SPLIT, quad=None, tol=1e-9, max_iter=400):
    """Steady proton distribution and kinetic factor.

    alphas   None, 'fusion' (density sustained by the Maxwellian fusion rate) or
             a number (n_alpha/n_e of the fast population, any source)
    nuclear  'boltzmann' (Boltzmann operator + small-angle moments), 'moments'
             (two moments at all angles) or None (Coulomb only, also for the alphas)
    alpha_nuclear  nuclear scattering in the equation of the alphas, option nuclear of
             alpha_population
    scale    factor on the nuclear part of the p-alpha cross section, for the protons and, unless
             alpha_nuclear is given, for the alphas
    field    'self': p-p terms from f, mean energy held at (3/2) T_i;
             'pinned': field protons Maxwellian at T_i and no heating, i.e. the
             linearized test-particle operator (mean energy not controlled)
    heating  'rescaling' or 'diffusive' (speed-independent diffusion)
    logs, R_e  Coulomb logarithms (dict or number) and electron-drag factor;
             default species values and the relativistic factor R(T_e)
    """
    sigma = cs.SIGMA[xs]
    n_p, n_B = (1.0 - f_B) * n_i, f_B * n_i
    n_e = n_p + Z_B * n_B
    with cs.use_cross_section(xs):
        E_cm = cs.mean_reaction_energy(T_i)
    if T_e is None:
        T_e = pb.thermal_balance(n_p, n_B, T_i, xs)['T_e']
    if logs is None:
        logs = coulomb_logs(n_p, n_B, T_i, T_e)
    elif not isinstance(logs, dict):
        logs = dict.fromkeys(('pe', 'ae', 'pp', 'pB', 'ap', 'aB'), float(logs))
    R_e = float(pb.relativistic_R(T_e)) if R_e is None else R_e

    g = Grid(v_max * np.sqrt(2.0 * T_i * keV_to_erg / m_p_g), n)
    f_M = maxwellian(n_p, m_p_g, T_i, g.v)
    f_M *= n_p / np.sum(g.vol * f_M)
    Kfus = reaction_kernel(g.v, T_i, sigma)
    rate_M = n_B * np.sum(g.vol * f_M * Kfus)                       # reactions cm^-3 s^-1
    P_F = rate_M * Q_pB11_keV * keV_to_erg
    nu = n_B * Kfus if burnout else np.zeros(n)
    De, We = maxwellian_field(g.face, m_p_g, Z_p, n_e, m_e_g, 1, T_e, logs['pe'])
    ch = {'e': (De * R_e, We * R_e),
          'B': maxwellian_field(g.face, m_p_g, Z_p, n_B, m_B_g, Z_B, T_i, logs['pB'])}
    out = {'T_e': T_e, 'logs': logs, 'grid': g, 'f_M': f_M, 'kernel': Kfus}
    R = None
    if alphas is not None:
        on_alphas = scale if alpha_nuclear is True else alpha_nuclear
        pop = alpha_population(n_p, n_B, T_i, T_e, E_cm, logs, R_e, on_alphas if nuclear else False, shape, E_cut)
        n_fus = 3.0 * rate_M * pop['density']
        n_a = n_fus if alphas == 'fusion' else float(alphas) * n_e
        N_a = pop['N'] * n_a / pop['density']
        ch['a'] = isotropic_field(g.face, m_p_g, Z_p, pop['grid'], N_a, m_alpha_g, Z_alpha, logs['ap'])
        if nuclear == 'moments':
            ch['aN'] = nuclear_moments(g.face, m_p_g, pop['grid'], scale * N_a)
        elif nuclear == 'boltzmann':
            ch['aN'] = nuclear_moments(g.face, m_p_g, pop['grid'], scale * N_a, t_split)
            R = nuclear_boltzmann(g, pop['grid'], scale * N_a, t_min=t_split, **(quad or {}))
        out.update(population=pop, n_alpha_over_ne=n_a / n_e, n_alpha_fusion_over_ne=n_fus / n_e)
    D0, W0 = sum(c[0] for c in ch.values()), sum(c[1] for c in ch.values())

    kin = 0.5 * m_p_g * g.v**2

    def energy(f):
        return np.sum(g.vol * kin * f)

    E0 = energy(f_M)
    reg = 0.0 if burnout else 1e-9 * abs(W0[g.n // 8] / g.face[g.n // 8])

    def steady(D, W, nu_H):
        if heating == 'diffusive':
            D = D + nu_H * E0 / n_p / (3.0 * m_p_g)
        else:
            W = W - 0.5 * nu_H * g.face
        ab = flux_matrix(D, W, g)
        ab[1] -= nu + reg
        if R is None:
            f = solve_banded((1, 1), ab, -f_M / n_p)
        else:
            A = np.diag(ab[1]) + np.diag(ab[0, 1:], 1) + np.diag(ab[2, :-1], -1) + R * g.vol / g.vol[:, None]
            f = np.linalg.solve(A, -f_M / n_p)
        return f * n_p / np.sum(g.vol * f)

    f, nu_H, it = f_M.copy(), 0.0, 0
    if field == 'pinned':
        pp = maxwellian_field(g.face, m_p_g, Z_p, n_p, m_p_g, Z_p, T_i, logs['pp'])
        f = steady(D0 + pp[0], W0 + pp[1], 0.0)
    else:
        dnu = 1e-2 * P_F / E0
        for it in range(1, max_iter + 1):
            pp = isotropic_field(g.face, m_p_g, Z_p, g, g.vol * f, m_p_g, Z_p, logs['pp'])
            D, W = D0 + pp[0], W0 + pp[1]
            x0, x1 = nu_H, nu_H + dnu                               # secant for the heating rate
            y0, y1 = energy(steady(D, W, x0)) / E0 - 1.0, energy(steady(D, W, x1)) / E0 - 1.0
            for _ in range(30):
                x0, y0, x1 = x1, y1, x1 - y1 * (x1 - x0) / (y1 - y0)
                f_new = steady(D, W, x1)
                y1 = energy(f_new) / E0 - 1.0
                if abs(y1) < 1e-11 or y1 == y0:
                    break
            nu_H = x1
            change = np.sum(g.vol * np.abs(f_new - f)) / n_p
            f = 0.5 * (f + f_new)
            if change < tol:
                break
        else:
            raise RuntimeError(f'kinetic_model.solve: no convergence ({change:.1e})')

    out.update(f=f, iterations=it, nu_H=nu_H, heating_over_PF=nu_H * E0 / P_F,
               T_eff=T_i * energy(f) / E0, P_F=P_F / 1e7,
               K=float(np.sum(g.vol * f * Kfus) / np.sum(g.vol * f_M * Kfus)))
    for k, (D, W) in ch.items():
        out['power_' + k] = _energy_input(g, D, W, f, m_p_g) / P_F
    if R is not None:
        out['power_aN'] += np.sum(kin * (R @ (g.vol * f))) / P_F
    return out
