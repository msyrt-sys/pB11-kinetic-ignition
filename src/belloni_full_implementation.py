"""
Belloni 2021 nuclear elastic factor F(v_p) from a phenomenological
phase-shift parameterization (alpha_p_phaseshift.py; see the STATUS note
there) or, opt-in, from the SigmaCalc 2.0 evaluation.

This module computes the α-p elastic scattering cross section from
Coulomb + nuclear phase shifts (via alpha_p_phaseshift.py) and returns
the energy-dependent enhancement factor F(v_p).

ALGORITHM:
1. α source: full Stave spectrum (default) or the 2-group approximation
2. For each v_p, compute E_p,recoil = 0.5 m_p v_p²
3. Obtain dσ/dE_p by angular integration (CM phase shift → lab transform)
4. Repeat with pure Rutherford
5. F(v_p) = (dσ/dE_p)_total / (dσ/dE_p)_R

NOTE: alpha_p_phaseshift.py is somewhat uncertain below 2 MeV because the
phase-shift fit has fewer data points at low energy. The region used by
Belloni (E_α > 2 MeV, ⁵Li resonance region) is well modelled.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
from alpha_p_phaseshift import sigma_s_phase_shift, rutherford_lab


def dsigma_dEp_kernel(E_alpha_MeV, E_p_MeV, use_rutherford=False):
    """dσ/dE_p (mb/MeV) at fixed E_α and proton recoil energy E_p.

    Kinematics: E_p = 0.64 E_α cos²(θ_p,lab)
    cos²(θ_p) = E_p / (0.64 E_α)
    dσ/dE_p = dσ/dΩ_lab × |dΩ_lab/dE_p|
            = σ_s × π / (0.64 E_α cos(θ_p,lab))
    """
    if E_p_MeV >= 0.64 * E_alpha_MeV or E_p_MeV <= 0:
        return 0.0

    cos2 = E_p_MeV / (0.64 * E_alpha_MeV)
    cos_theta = np.sqrt(cos2)
    theta_lab_rad = np.arccos(cos_theta)

    if use_rutherford:
        sigma_s = rutherford_lab(E_alpha_MeV, theta_lab_rad)
    else:
        sigma_s = sigma_s_phase_shift(E_alpha_MeV, theta_lab_rad)

    return sigma_s * np.pi / (0.64 * E_alpha_MeV * cos_theta)


def alpha_spectrum_stave_full(E_alpha_keV, T_p_keV=300):
    """Stave 2011 / Sikora-Weller 2016 α-spectrum (validated analytic fit).

    Energy distribution of the α-particle from p + 11B → 12C* → 3α.
    Validated against the Stave (2011) Phys. Lett. B 696, 26 Fig. 3
    experimental data.

    Mechanism (E_p = 0.675 MeV, 2⁻ 12C resonance):
    - 12C* → α_primary (ℓ=3) + 8Be* (2+ excited state)
    - 8Be* → α_secondary_high + α_secondary_low (unequal sharing)
    - α_primary and α_secondary_high have an opening angle of ~155°
      (Dee-Gilbert mechanism)

    Net distribution:
    - 2 α "high-energy" peaks near ~4 MeV (primary + 1 secondary, equal E)
    - 1 α "low-energy" peak near ~1 MeV (the remaining secondary)

    Validation against Stave Fig. 3: main peak at 4 MeV ✓, valley 2.5–3 MeV ✓,
    cutoff near 5 MeV ✓, mean E_α = 3.05 MeV ≈ Q/3 = 2.89 MeV.

    Doppler broadening: peaks broaden as T_p increases.

    Parameters
    ----------
    E_alpha_keV : ndarray
        α-particle energies (keV)
    T_p_keV : float
        Proton temperature (Doppler broadening)

    Returns
    -------
    S : ndarray
        Normalized spectrum (1/keV), ∫S dE ≈ 1 per α
    """
    E = np.atleast_1d(E_alpha_keV).astype(float)

    # 2 α near 4 MeV (primary + 1 secondary, equal-E from ℓ=3 mechanism)
    # Stave Fig. 3 main peak at 4.0 MeV, FWHM ~700 keV → σ ~300 keV intrinsic
    E_peak_high = 4000.0
    sigma_high_intrinsic = 350.0
    sigma_high = np.sqrt(sigma_high_intrinsic**2 + 5 * T_p_keV * 1000)
    weight_high = 2/3  # 2 α / 3 total

    # 1 α near 1 MeV (remaining secondary from 8Be decay)
    # Stave Fig. 3 low-E peak ~1 MeV, broad (kinematic distribution)
    E_peak_low = 1000.0
    sigma_low_intrinsic = 550.0
    sigma_low = np.sqrt(sigma_low_intrinsic**2 + 8 * T_p_keV * 1000)
    weight_low = 1/3  # 1 α / 3 total

    S = (weight_high / (sigma_high * np.sqrt(2*np.pi))) * \
        np.exp(-(E - E_peak_high)**2 / (2*sigma_high**2))
    S += (weight_low / (sigma_low * np.sqrt(2*np.pi))) * \
         np.exp(-(E - E_peak_low)**2 / (2*sigma_low**2))

    return S


def belloni_F_factor(v_proton_cm_s, T_p_keV=300.0, use_full_spectrum=True,
                      n_alpha_points=30):
    """Belloni 2021 enhancement F(v_p) from the phenomenological phase shifts.

    F(v_p) = ⟨(dσ/dE_p)_total⟩_α / ⟨(dσ/dE_p)_Rutherford⟩_α

    where ⟨⟩_α denotes average over the Stave alpha source spectrum.

    Two α-source models are supported:
    1. use_full_spectrum=False: 2-group approximation (1/3 at 1 MeV, 2/3 at 4 MeV)
       - Fast, but kinematically excludes E_p > 2.6 MeV
       - Maxwell-weighted <F> ≈ 5.3
    2. use_full_spectrum=True (default): full Stave/Sikora-Weller spectrum
       - More accurate, broader E_α range (0.1–6 MeV)
       - Maxwell-weighted <F> ≈ 6.5 (~25% larger)
       - High-E tail F = 30–80 captured

    Parameters
    ----------
    v_proton_cm_s : ndarray
        Proton speeds (cm/s)
    T_p_keV : float
        Proton temperature (Doppler broadening, used when full_spectrum=True)
    use_full_spectrum : bool
        If True, integrate the full Stave spectrum; otherwise use the 2-group fit
    n_alpha_points : int
        Number of points in the full-spectrum integration

    Returns
    -------
    F_arr : ndarray
        Dimensionless enhancement factor (typically 0.3 – 80)
    """
    m_p_g = 1.6726219e-24
    keV_erg = 1.602176634e-9

    v_p = np.atleast_1d(v_proton_cm_s)
    E_p_MeV = 0.5 * m_p_g * v_p**2 / keV_erg / 1000

    F_arr = np.ones_like(v_p)

    if not use_full_spectrum:
        # 2-group Stave (legacy approximation)
        E_alpha_list = [1.0, 4.0]
        weights = [1/3, 2/3]

        for k, Ep in enumerate(E_p_MeV):
            if Ep <= 0:
                continue
            dsig_total = 0.0
            dsig_R = 0.0
            for E_a, w in zip(E_alpha_list, weights):
                if Ep >= 0.64 * E_a:
                    continue
                dsig_total += w * dsigma_dEp_kernel(E_a, Ep, False)
                dsig_R += w * dsigma_dEp_kernel(E_a, Ep, True)
            if dsig_R > 0:
                F_arr[k] = dsig_total / dsig_R
    else:
        # Full Stave spectrum
        E_alpha_grid_keV = np.linspace(100, 6000, n_alpha_points)
        E_alpha_grid_MeV = E_alpha_grid_keV / 1000
        S_alpha = alpha_spectrum_stave_full(E_alpha_grid_keV, T_p_keV)
        norm = np.trapezoid(S_alpha, E_alpha_grid_keV)
        S_alpha_norm = S_alpha / norm if norm > 0 else S_alpha

        for k, Ep in enumerate(E_p_MeV):
            if Ep <= 0:
                continue

            integrand_total = np.zeros_like(E_alpha_grid_MeV)
            integrand_R = np.zeros_like(E_alpha_grid_MeV)

            for j, E_a in enumerate(E_alpha_grid_MeV):
                if Ep >= 0.64 * E_a:
                    continue
                integrand_total[j] = S_alpha_norm[j] * dsigma_dEp_kernel(E_a, Ep, False)
                integrand_R[j] = S_alpha_norm[j] * dsigma_dEp_kernel(E_a, Ep, True)

            dsig_total = np.trapezoid(integrand_total, E_alpha_grid_keV)
            dsig_R = np.trapezoid(integrand_R, E_alpha_grid_keV)

            if dsig_R > 0:
                F_arr[k] = dsig_total / dsig_R

    return F_arr


# ======================================================================
# OPT-IN evaluated-data variant: F(v_p) from the SigmaCalc 2.0 table
# ======================================================================
# Nothing above this block is changed, and nothing in the code calls the
# functions below unless asked to: alpha_source.belloni_2021_factor uses them
# only when alpha_source.F_SOURCE == 'sigmacalc' (environment variable
# PB11_F_SOURCE=sigmacalc). The default ('phaseshift') still calls
# belloni_F_factor above.
#
# Construction of sigma_s in belloni_F_factor_sigmacalc:
#   * data: sigmacalc_alpha_p_data.sigma_s_mb_per_sr, the SigmaCalc 2.0 lab
#     dsigma/dOmega_p (mb/sr) read by hand from the SigmaCalc plots at
#     22 alpha energies (400-12400 keV) x 10 proton-recoil angles (1-85 deg).
#   * interpolated quantity: ln(sigma_SC / sigma_R), with sigma_R the same
#     rutherford_lab() that forms the Rutherford denominator of F. Dividing
#     out sigma_R removes the steep 1/E^2 and 1/sin^4(theta_CM/2) Coulomb
#     dependence, leaving a ratio that varies slowly. Interpolating its
#     logarithm keeps it positive and treats factor-of-x deviations the same
#     in both directions.
#   * interpolation: bilinear in (theta_p,lab [deg], E_alpha,lab [keV]) of
#     that log-ratio (piecewise linear between grid nodes; exact at nodes).
#     interp='linear' interpolates the ratio itself (sensitivity check only;
#     it matters most in the 30-60 deg gap of the table, which sets F for
#     E_p ~ 0.7-2 MeV).
#   * outside the table (E_alpha < 400 keV or > 12400 keV, theta_p,lab < 1 deg
#     or > 85 deg): sigma_s = sigma_R (ratio 1, pure Rutherford fallback).
#     An E_p whose whole alpha-averaged integrand lies outside the table
#     therefore gets F = 1. outside='clamp' instead holds the ratio at its
#     nearest table edge (sensitivity check only).
#   * alpha-spectrum average and kinematics: identical to the full-spectrum
#     branch of belloni_F_factor (alpha_spectrum_stave_full on a 30-point
#     100-6000 keV grid renormalised to 1, E_p = 0.64 E_alpha cos^2 theta_p,lab,
#     dsigma/dE_p = sigma_s pi / (0.64 E_alpha cos theta_p,lab), trapezoid rule).
_SIGMACALC_CACHE = {}


def _sigmacalc_log_ratio_table():
    """(theta grid deg, E_alpha grid keV, ln(sigma_SC/sigma_R)) — cached."""
    if 'table' not in _SIGMACALC_CACHE:
        import sigmacalc_alpha_p_data as _scd
        th = np.asarray(_scd.theta_p_lab_deg, dtype=float)
        E = np.asarray(_scd.E_alpha_keV, dtype=float)
        sig = np.asarray(_scd.sigma_s_mb_per_sr, dtype=float)
        sig_R = rutherford_lab(E[None, :] / 1000.0, np.radians(th)[:, None])
        _SIGMACALC_CACHE['table'] = (th, E, np.log(sig / sig_R))
    return _SIGMACALC_CACHE['table']


def sigmacalc_over_rutherford(E_alpha_lab_MeV, theta_p_lab_rad, outside='rutherford',
                              interp='log'):
    """sigma_SigmaCalc / sigma_Rutherford at (E_alpha, theta_p,lab).

    Bilinear interpolation of ln(ratio) in (theta_p,lab [deg], E_alpha [keV])
    on the SigmaCalc table (interp='log', default; interp='linear' interpolates
    the ratio itself — sensitivity check only). Outside the table: 1.0
    (outside='rutherford', default) or the nearest-edge value (outside='clamp').
    """
    th_g, E_g, L = _sigmacalc_log_ratio_table()
    E = np.asarray(E_alpha_lab_MeV, dtype=float) * 1000.0
    th = np.degrees(np.asarray(theta_p_lab_rad, dtype=float))
    E, th = np.broadcast_arrays(E, th)
    inside = (E >= E_g[0]) & (E <= E_g[-1]) & (th >= th_g[0]) & (th <= th_g[-1])
    Ec = np.clip(E, E_g[0], E_g[-1])
    thc = np.clip(th, th_g[0], th_g[-1])
    i = np.clip(np.searchsorted(th_g, thc) - 1, 0, th_g.size - 2)
    j = np.clip(np.searchsorted(E_g, Ec) - 1, 0, E_g.size - 2)
    t = (thc - th_g[i]) / (th_g[i + 1] - th_g[i])
    u = (Ec - E_g[j]) / (E_g[j + 1] - E_g[j])
    if interp == 'log':
        G = L
    elif interp == 'linear':
        G = np.exp(L)
    else:
        raise ValueError("interp must be 'log' or 'linear'")
    g = ((1 - t) * (1 - u) * G[i, j] + t * (1 - u) * G[i + 1, j]
         + (1 - t) * u * G[i, j + 1] + t * u * G[i + 1, j + 1])
    r = np.exp(g) if interp == 'log' else g
    if outside == 'rutherford':
        r = np.where(inside, r, 1.0)
    elif outside != 'clamp':
        raise ValueError("outside must be 'rutherford' or 'clamp'")
    return r


def belloni_F_factor_sigmacalc(v_proton_cm_s, T_p_keV=300.0, n_alpha_points=30,
                               outside='rutherford', interp='log',
                               return_coverage=False):
    """F(v_p) = <dsigma/dE_p>_SigmaCalc / <dsigma/dE_p>_Rutherford.

    Same alpha-spectrum average, kinematics and quadrature as the
    full-spectrum branch of belloni_F_factor; only sigma_s differs (SigmaCalc
    2.0 table instead of sigma_s_phase_shift). See the block comment above for
    the interpolation and the Rutherford fallback outside the table.

    Parameters
    ----------
    v_proton_cm_s : ndarray
        Proton speeds (cm/s)
    T_p_keV : float
        Proton temperature (Doppler broadening of the alpha spectrum)
    n_alpha_points : int
        Points of the 100-6000 keV alpha-energy grid (30, as belloni_F_factor)
    outside : {'rutherford', 'clamp'}
        Ratio used outside the table: 1 (default) or nearest edge
    interp : {'log', 'linear'}
        Bilinear interpolation of ln(sigma/sigma_R) (default) or of
        sigma/sigma_R itself (sensitivity check)
    return_coverage : bool
        Also return, per v_p, the share of the Rutherford-weighted integrand
        that lies inside the table (1 = fully data-based, 0 = F set to 1)

    Returns
    -------
    F_arr : ndarray  (and coverage : ndarray if return_coverage)
    """
    m_p_g = 1.6726219e-24
    keV_erg = 1.602176634e-9

    v_p = np.atleast_1d(np.asarray(v_proton_cm_s, dtype=float))
    E_p_MeV = 0.5 * m_p_g * v_p**2 / keV_erg / 1000

    F_arr = np.ones_like(v_p)
    cover = np.zeros_like(v_p)

    E_alpha_grid_keV = np.linspace(100, 6000, n_alpha_points)
    E_alpha_grid_MeV = E_alpha_grid_keV / 1000
    S_alpha = alpha_spectrum_stave_full(E_alpha_grid_keV, T_p_keV)
    norm = np.trapezoid(S_alpha, E_alpha_grid_keV)
    S_alpha_norm = S_alpha / norm if norm > 0 else S_alpha

    th_g, E_g, _ = _sigmacalc_log_ratio_table()

    for k, Ep in enumerate(E_p_MeV):
        if Ep <= 0:
            continue
        ok = Ep < 0.64 * E_alpha_grid_MeV
        if not np.any(ok):
            continue
        E_a = E_alpha_grid_MeV[ok]
        cos_theta = np.sqrt(Ep / (0.64 * E_a))
        theta = np.arccos(cos_theta)
        # Rutherford dsigma/dE_p, as dsigma_dEp_kernel(E_a, Ep, use_rutherford=True)
        kern_R = rutherford_lab(E_a, theta) * np.pi / (0.64 * E_a * cos_theta)
        ratio = sigmacalc_over_rutherford(E_a, theta, outside, interp)

        integrand_total = np.zeros_like(E_alpha_grid_MeV)
        integrand_R = np.zeros_like(E_alpha_grid_MeV)
        integrand_in = np.zeros_like(E_alpha_grid_MeV)
        integrand_total[ok] = S_alpha_norm[ok] * ratio * kern_R
        integrand_R[ok] = S_alpha_norm[ok] * kern_R
        th_deg = np.degrees(theta)
        inside = ((E_a * 1000 >= E_g[0]) & (E_a * 1000 <= E_g[-1])
                  & (th_deg >= th_g[0]) & (th_deg <= th_g[-1]))
        integrand_in[ok] = np.where(inside, integrand_R[ok], 0.0)

        dsig_total = np.trapezoid(integrand_total, E_alpha_grid_keV)
        dsig_R = np.trapezoid(integrand_R, E_alpha_grid_keV)
        if dsig_R > 0:
            F_arr[k] = dsig_total / dsig_R
            cover[k] = np.trapezoid(integrand_in, E_alpha_grid_keV) / dsig_R

    if return_coverage:
        return F_arr, cover
    return F_arr


# Test: F(v_p) curve
import numpy as np
m_p_g = 1.6726219e-24
keV_erg = 1.602176634e-9
T_p_keV = 300.0
v_th_p = np.sqrt(2 * T_p_keV * keV_erg / m_p_g)  # T_p in keV, energy in erg

v_norm_grid = np.linspace(0.3, 4.5, 50)
v_p_grid = v_norm_grid * v_th_p
F_vals = belloni_F_factor(v_p_grid, T_p_keV)

print("F(v_p) — phenomenological phase-shift evaluation:")
print(f"{'v/v_th':>8} | {'E_p (keV)':>10} | {'F (phase-shift)':>14}")
print("-" * 40)
for vn, F in zip(v_norm_grid[::3], F_vals[::3]):
    v_p = vn * v_th_p
    Ep_keV = 0.5 * m_p_g * v_p**2 / keV_erg
    print(f"{vn:>8.2f} | {Ep_keV:>10.0f} | {F:>14.3f}")

# Maxwell-weighted average F (real physical impact):
weights_maxwell = v_norm_grid**2 * np.exp(-v_norm_grid**2)
weights_maxwell /= weights_maxwell.sum()
F_avg = np.sum(F_vals * weights_maxwell)
print(f"\nMaxwell-weighted average F: {F_avg:.2f}")

# Tail-weighted (v > 1.5 v_th)
mask = v_norm_grid > 1.5
F_tail = np.sum(F_vals[mask] * weights_maxwell[mask]) / np.sum(weights_maxwell[mask])
print(f"Tail-weighted (v > 1.5 v_th) average F: {F_tail:.2f}")
