"""
cross_sections.py — p-11B fusion cross sections and Maxwellian reactivity

Cross-section parameterizations (astrophysical S-factor, Gamow form
sigma(E) = S(E)/E exp(-sqrt(E_G/E)), CM energy):
  1. Tentori & Belloni, Nucl. Fusion 63, 086001 (2023)  [TB]  — Table 1,
     "This work" column (148 keV narrow-resonance term taken from NS, as in
     TB Sec. 2.1).
  2. Wang, Li, Wu & Cui, Nucl. Fusion 67, 016026 (2027)  [Wang] — Table 1.
  3. Nevins & Swain, Nucl. Fusion 40, 865 (2000)  [NS] — the "Nevins and
     Swain" column of TB Table 1.

Reactivity:
  reactivity(T)            Maxwellian integral of sigma_fusion (the
                           parameterization selected by CROSS_SECTION);
                           this is the integrator used by every calculation.
  sigma_v_TB_analytic(T)   TB high-temperature analytic fit (TB Eqs. 7-8,
                           Table 2, 70 <= T <= 500 keV); comparison only.
  sigma_v_NS_analytic(T)   NS-2000 analytic fit (Peres form + 148 keV
                           narrow-resonance term, TB Eqs. 7, 8, 15);
                           comparison only.

Units: sigma(E_CM) in barns (1 b = 1e-24 cm^2); <sigma v>(T) in cm^3/s;
E and T in keV.

Validity ranges of the parameterizations (CM energy):
  sigma_TB(E):    0.5 keV < E <= 9760 keV
  sigma_wang(E):  0.5 keV < E <= 10000 keV
  sigma_NS(E):    0.5 keV < E <= 3500 keV (sigma = 0 above)
"""

from contextlib import contextmanager

import numpy as np

from constants import alpha_fs, barn_cm2, keV_to_erg, mu_pB11_g, mu_pB11_keV, Q_pB11_keV, Z_B, Z_p

# Gamow energy: E_G = (π α Z₁ Z₂)² · 2 μ c²  (22589.1 keV; TB: 22.589 MeV).
# mu c^2 from bare-nucleus masses is 859.60 MeV (TB quote 859.526 MeV).
E_G_keV = (np.pi * alpha_fs * Z_p * Z_B)**2 * 2 * mu_pB11_keV


# ============================================================
# TENTORI-BELLONI (2023) S-FACTOR PARAMETERS
# ============================================================
#
# TB Table 1, "This work" column, with E, E_k, δE_k in keV and S in MeV·b:
#   S₁ = C₀ + C₁E + C₂E² + A_L/[(E-E_L)² + δE_L²]             0 < E ≤ 400
#   S₂ = D₀ + D₁x + D₂x² + D₅x⁵,  x = (E-400)/100              400 < E ≤ 668
#   S₃ = B + Σ_k A_k/[(E-E_k)² + δE_k²]                        668 < E ≤ 9760
# Every energy enters divided by 1 keV, so all coefficients carry MeV·b. The
# resonance terms have the bare amplitude A_k in the numerator: S(E_k) ≈ B + A_k/δE_k²,
# and δE_k is the half width at half maximum.

# --- S₁: 0 < E ≤ 400 keV ---
# S₁(E) = C₀ + C₁·(E/1keV) + C₂·(E/1keV)² + A_L / [((E-E_L)/1keV)² + (δE_L/1keV)²]
# From TB Table 1 "This work" column (verbatim, IOP open-access PDF):
TB_C0  = 197.0          # MeV·b (C₀, fixed by continuity S2(E1)=S1(E1))
TB_C1  = 0.269          # MeV·b   (NS: 0.240)
TB_C2  = 2.54e-4        # MeV·b   (NS: 2.31e-4)
# 148 keV narrow resonance: TB Table 1 lists "—" for A_L, E_L, δE_L in the
# "This work" column because these parameters are not refitted; TB Sec. 2.1
# takes them directly from Nevins-Swain, and TB Eq. 15 uses them for the
# resonant reactivity term. The term is therefore included in S₁.
# Bare-amplitude Lorentzian, A_L / [(E-E_L)² + δE_L²].
TB_AL  = 1.82e4         # MeV·b   (A_L, from NS)
TB_EL  = 148.0          # keV     (E_L)
TB_dEL = 2.35           # keV     (δE_L)

# --- S₂: 400 < E ≤ 668 keV ---
TB_D0  = 346.0          # MeV·b (NS: 330)
TB_D1  = 150.0          # MeV·b (NS: 66.1)
TB_D2  = -59.9          # MeV·b (NS: -20.3)
TB_D5  = -0.460         # MeV·b (NS: -1.58)

# --- S₃: 668 < E ≤ 9760 keV ---
TB_B   = 0.381          # MeV·b (NS: 4.38)
TB_A   = np.array([1.98e6, 3.89e6, 1.36e6, 3.71e6])  # MeV·b
TB_E   = np.array([640.9, 1211.0, 2340.0, 3294.0])   # keV
TB_dE  = np.array([85.5, 414.0, 221.0, 351.0])       # keV

# Boundaries
TB_E1 = 400.0    # S₁/S₂ boundary
TB_E2 = 668.0    # S₂/S₃ boundary
TB_E3 = 9760.0   # upper limit of validity

# ============================================================
# TB S-FACTOR FUNCTIONS
# ============================================================

def S1_TB(E_keV):
    """TB Eq. 3: low-energy S-factor (0 < E ≤ 400 keV).

    Polynomial C₀ + C₁E + C₂E² (TB "This work" values) plus the 148 keV
    narrow-resonance Lorentzian with the Nevins-Swain A_L, E_L, δE_L, which
    TB adopt unchanged (TB Sec. 2.1; the Sikora-Weller data do not resolve
    this resonance).

    Output: MeV·b
    """
    E = np.atleast_1d(E_keV).astype(float)
    # Polynomial background (C_n in MeV·b) + 148 keV NS resonance
    # (bare-amplitude Lorentzian, retained from Nevins-Swain).
    S = TB_C0 + TB_C1 * E + TB_C2 * E**2
    S = S + TB_AL / ((E - TB_EL)**2 + TB_dEL**2)
    return S


def S2_TB(E_keV):
    """TB Eq. 4: mid-energy S-factor (400 < E ≤ 668 keV)."""
    E = np.atleast_1d(E_keV).astype(float)
    dE = (E - TB_E1) / 100.0  # in 100-keV units
    S = TB_D0 + TB_D1 * dE + TB_D2 * dE**2 + TB_D5 * dE**5
    return S


def S3_TB(E_keV):
    """TB Eq. 5: high-energy S-factor (668 < E ≤ 9760 keV).

    S₃(E) = B + Σ_{k=0..3} A_k / [(E-E_k)² + δE_k²]

    Bare-amplitude Lorentzian: A_k appears directly in the numerator, so the
    resonance contributes A_k / δE_k² at its centre (energies in keV).

    Output: MeV·b
    """
    E = np.atleast_1d(E_keV).astype(float)
    S = np.full_like(E, TB_B)
    for k in range(4):
        S += TB_A[k] / ((E - TB_E[k])**2 + TB_dE[k]**2)
    return S


def S_TB(E_keV):
    """Tentori-Belloni (2023) astrophysical S-factor, piecewise.

    Parameters
    ----------
    E_keV : float or ndarray
        CM energy (keV). Validity: 0 < E ≤ 9760 keV.

    Returns
    -------
    S : ndarray
        S-factor (MeV·b).
    """
    E = np.atleast_1d(E_keV).astype(float)
    S = np.zeros_like(E)

    mask1 = (E > 0) & (E <= TB_E1)
    mask2 = (E > TB_E1) & (E <= TB_E2)
    mask3 = (E > TB_E2) & (E <= TB_E3)

    if np.any(mask1):
        S[mask1] = S1_TB(E[mask1])
    if np.any(mask2):
        S[mask2] = S2_TB(E[mask2])
    if np.any(mask3):
        S[mask3] = S3_TB(E[mask3])

    return S


def sigma_TB(E_cm_keV):
    """Tentori-Belloni (2023) p-11B fusion cross section.

    σ(E)[b] = S(E)[MeV·b] / E[MeV] · exp(-√(E_G/E))

    S is in MeV·b, so E is converted to MeV in S/E; the exponent depends on
    the ratio E_G/E only.

    Parameters
    ----------
    E_cm_keV : float or ndarray
        CM energy (keV).

    Returns
    -------
    sigma : ndarray
        Reaction cross section (barns).
    """
    E = np.atleast_1d(E_cm_keV).astype(float)
    sigma = np.zeros_like(E)
    mask = E > 0.5
    if np.any(mask):
        sigma[mask] = (S_TB(E[mask]) / (E[mask] / 1000.0)) * \
                      np.exp(-np.sqrt(E_G_keV / E[mask]))
    return sigma


# ============================================================
# WANG ET AL. (2027) — Nucl. Fusion 67, 016026
# ============================================================
#
# Wang, Li, Wu & Cui, "Revisiting p-11B fusion: updated cross-sections,
# reactivity, and energy balance", Nucl. Fusion 67, 016026 (2027; online
# 4 Nov 2026; preprint arXiv:2601.00241). Same three-segment S-factor
# structure as TB, with a different data set and a fifth resonance
# (4.7 MeV). Table 1 coefficients (MeV·b; energies in keV), with the same
# bare-amplitude Lorentzian form A_k / [((E-E_k)/keV)² + (δE_k/keV)²].
#
# Through the common integrator, <sigma v>(300 keV) = 3.628e-16 cm^3/s,
# against 4.374e-16 for TB; the difference comes mainly from the S2 segment
# (D1 = 102.4 against 150) and the 0.6 MeV resonance.

W_C0, W_C1, W_C2 = 197.0, 0.240, 2.31e-4                  # S1 polynomial
W_AL, W_EL, W_dEL = 1.82e4, 148.0, 2.35                   # S1 148 keV resonance
W_D0, W_D1, W_D2, W_D5 = 330.2, 102.436, -58.481, 0.0933  # S2 polynomial
W_B = 0.209689                                            # S3 background
W_A  = np.array([2.0235e6, 4.0102e6, 1.3220e6, 4.9451e6, 4.3430e5])  # MeV·b
W_E  = np.array([622.2, 1388.4, 2492.4, 3528.6, 4703.6])            # keV
W_dE = np.array([99.6, 449.9, 238.6, 398.5, 152.5])                 # keV
W_E1, W_E2, W_E3 = 400.0, 700.0, 10000.0                  # boundaries (keV)


def S_wang(E_keV):
    """Wang et al. (2027) piecewise S-factor (MeV·b). 5 Breit-Wigner resonances."""
    E = np.atleast_1d(E_keV).astype(float)
    S = np.zeros_like(E)
    m1 = (E > 0) & (E <= W_E1)
    m2 = (E > W_E1) & (E <= W_E2)
    m3 = (E > W_E2) & (E <= W_E3)
    S[m1] = (W_C0 + W_C1 * E[m1] + W_C2 * E[m1]**2
             + W_AL / ((E[m1] - W_EL)**2 + W_dEL**2))
    x = (E[m2] - W_E1) / 100.0
    S[m2] = W_D0 + W_D1 * x + W_D2 * x**2 + W_D5 * x**5
    s = np.full_like(E[m3], W_B)
    for k in range(5):
        s += W_A[k] / ((E[m3] - W_E[k])**2 + W_dE[k]**2)
    S[m3] = s
    return S


def sigma_wang(E_cm_keV):
    """Wang et al. (2027) p-11B fusion cross section (barns). E_cm in keV (CM)."""
    E = np.atleast_1d(E_cm_keV).astype(float)
    sigma = np.zeros_like(E)
    mask = E > 0.5
    if np.any(mask):
        sigma[mask] = (S_wang(E[mask]) / (E[mask] / 1000.0)) * \
                      np.exp(-np.sqrt(E_G_keV / E[mask]))
    return sigma


# ============================================================
# NEVINS-SWAIN (2000) — Nucl. Fusion 40, 865
# ============================================================
#
# Parameters: the "Nevins and Swain" column of Tentori-Belloni 2023 Table 1
# (verbatim), evaluated through the SAME bare-amplitude Lorentzian S-factor
# form and the SAME reactivity integrator as TB and Wang, so all three are
# compared on an identical footing.
#
# Integrating this NS S-factor gives <sigma v>(300 keV) = 3.516e-16 cm^3/s,
# 3.7% (300 keV), 9.1% (500 keV) and 11.3% (600 keV) above the NS-2000
# analytic reactivity fit (sigma_v_NS_analytic, resonant term included),
# whose stated validity ends at 500 keV. The S-factor integral is used for
# all three parameterizations; sigma_v_NS_analytic is a comparison only.

NS_C0, NS_C1, NS_C2 = 197.0, 0.240, 2.31e-4             # S1 polynomial
NS_AL, NS_EL, NS_dEL = 1.82e4, 148.0, 2.35             # S1 148 keV resonance
NS_D0, NS_D1, NS_D2, NS_D5 = 330.0, 66.1, -20.3, -1.58  # S2 polynomial
NS_B = 4.38                                            # S3 background
NS_A  = np.array([2.57e6, 5.67e5, 1.34e5, 5.68e5])     # MeV·b
NS_E  = np.array([581.3, 1083.0, 2405.0, 3344.0])      # keV
NS_dE = np.array([85.7, 234.0, 138.0, 309.0])          # keV
NS_E1, NS_E2, NS_E3 = 400.0, 642.0, 3500.0             # boundaries (keV)


def S_NS(E_keV):
    """Nevins-Swain (2000) piecewise S-factor (MeV·b), 4 Breit-Wigner resonances."""
    E = np.atleast_1d(E_keV).astype(float)
    S = np.zeros_like(E)
    m1 = (E > 0) & (E <= NS_E1)
    m2 = (E > NS_E1) & (E <= NS_E2)
    m3 = (E > NS_E2) & (E <= NS_E3)
    S[m1] = (NS_C0 + NS_C1 * E[m1] + NS_C2 * E[m1]**2
             + NS_AL / ((E[m1] - NS_EL)**2 + NS_dEL**2))
    x = (E[m2] - NS_E1) / 100.0
    S[m2] = NS_D0 + NS_D1 * x + NS_D2 * x**2 + NS_D5 * x**5
    s = np.full_like(E[m3], NS_B)
    for k in range(4):
        s += NS_A[k] / ((E[m3] - NS_E[k])**2 + NS_dE[k]**2)
    S[m3] = s
    return S


def sigma_NS(E_cm_keV):
    """Nevins-Swain 2000 p-11B fusion cross section (barns). E_cm in keV (CM)."""
    E = np.atleast_1d(E_cm_keV).astype(float)
    sigma = np.zeros_like(E)
    mask = (E > 0.5) & (E <= NS_E3)
    if np.any(mask):
        sigma[mask] = (S_NS(E[mask]) / (E[mask] / 1000.0)) * \
                      np.exp(-np.sqrt(E_G_keV / E[mask]))
    return sigma


def _peres_reactivity_cm3_s(T_keV, P):
    """Peres / Bosch-Hale form, TB Eqs. 7-8:
    <sv> = P1 θ sqrt(ξ/(μc² T³)) exp(-3ξ),  ξ = (E_G/4θ)^(1/3),
    θ = T / [1 - T(P2 + T(P4 + T P6)) / (1 + T(P3 + T(P5 + T P7)))].
    P1 in keV m^3/s, T and μc² in keV; returns cm^3/s."""
    P1, P2, P3, P4, P5, P6, P7 = P
    T = np.atleast_1d(T_keV).astype(float)
    theta = T / (1 - T * (P2 + T * (P4 + T * P6)) / (1 + T * (P3 + T * (P5 + T * P7))))
    xi = (E_G_keV / (4 * theta))**(1.0 / 3.0)
    return 1e6 * P1 * theta * np.sqrt(xi / (mu_pB11_keV * T**3)) * np.exp(-3 * xi)


# TB Table 2 (high-temperature fit, 70 <= T <= 500 keV)
TB_HT_P = (9.7827e-14, -5.1610e-2, 1.3240e-1, 3.8446e-4, 1.2499e-3, -5.6715e-6, 1.1615e-6)
# NS-2000 high-temperature fit, "Nevins and Swain" column of TB Table 2
NS_HT_P = (4.4467e-14, -5.9357e-2, 2.0165e-1, 1.0404e-3, 2.7621e-3, -9.1653e-6, 9.8305e-7)


def sigma_v_narrow_resonance(T_keV, A_L=NS_AL, E_L=NS_EL, dE_L=NS_dEL):
    """Narrow-resonance reactivity term, TB Eq. 15 (cm^3/s):
    <sv>_R = sqrt(8/(π μ)) (kT)^(-3/2) · π A_L/δE_L · exp[-sqrt(E_G/E_L) - E_L/kT],
    i.e. the Maxwellian integral of the Lorentzian A_L/[(E-E_L)²+δE_L²] in S₁
    taken in the narrow-resonance limit. A_L in MeV·b, E_L and δE_L in keV.
    With the NS parameters this equals 5.41e-15 T^(-3/2) exp(-148/T) cm^3/s
    (T in keV) to within 0.1%."""
    T = np.atleast_1d(T_keV).astype(float)
    area = np.pi * A_L / dE_L                       # ∫ S_res dE  (MeV·b·keV)
    area_cgs = area * (keV_to_erg * 1e3) * barn_cm2 * keV_to_erg   # erg·cm²·erg
    pref = np.sqrt(8.0 / (np.pi * mu_pB11_g)) / (T * keV_to_erg)**1.5
    return pref * area_cgs * np.exp(-np.sqrt(E_G_keV / E_L) - E_L / T)


def sigma_v_TB_analytic(T_keV):
    """Tentori-Belloni (2023) high-temperature analytic reactivity fit,
    TB Eqs. 7-8 with the "This work" parameters of TB Table 2 (cm^3/s).
    Stated range 70 <= T <= 500 keV, fit error < 1% there (TB Sec. 3.2);
    TB add no resonant term above 70 keV. Comparison only; not used in any
    power balance."""
    return _peres_reactivity_cm3_s(T_keV, TB_HT_P)


def sigma_v_NS_analytic(T_keV, include_resonance=True):
    """Nevins-Swain (2000) analytic reactivity fit above 50 keV (cm^3/s):
    Peres form with the NS parameters (TB Table 2, "Nevins and Swain"
    column) plus the 148 keV narrow-resonance term (TB Eq. 15 with the NS
    A_L, E_L, δE_L), which NS include in the high-temperature region (TB
    Sec. 3.2). include_resonance=False returns the non-resonant part only.

    Stated validity up to 500 keV. Comparison only; not used in any power
    balance. The NS S-factor integral (sigma_NS through reactivity)
    lies 3.7% (300 keV), 9.1% (500 keV) and 11.3% (600 keV) above this fit.
    """
    sv = _peres_reactivity_cm3_s(T_keV, NS_HT_P)
    if include_resonance:
        sv = sv + sigma_v_narrow_resonance(T_keV, NS_AL, NS_EL, NS_dEL)
    return sv


# ============================================================
# PRODUCTION CROSS-SECTION SELECTOR
# ============================================================
# sigma_fusion returns the parameterization named by CROSS_SECTION:
# "wang" (default), "TB" or "NS". Every quantity that calls sigma_fusion or
# reactivity follows this switch; use_cross_section(name) sets it temporarily.
CROSS_SECTION = "wang"
SIGMA = {'TB': sigma_TB, 'wang': sigma_wang, 'NS': sigma_NS}


@contextmanager
def use_cross_section(name):
    """Select a parameterization ('TB', 'wang', 'NS') inside a with-block."""
    global CROSS_SECTION
    if name not in SIGMA:
        raise ValueError(f'unknown cross section {name!r}')
    old, CROSS_SECTION = CROSS_SECTION, name
    try:
        yield
    finally:
        CROSS_SECTION = old


def sigma_fusion(E_cm_keV):
    """Production p-11B fusion cross section, selected by CROSS_SECTION."""
    return SIGMA[CROSS_SECTION](E_cm_keV)


# ============================================================
# MAXWELLIAN REACTIVITY
# ============================================================

def reactivity(T_keV, E_max_keV=9760, n_points=10000):
    """Maxwellian reactivity of sigma_fusion (the parameterization selected by
    CROSS_SECTION), by direct numerical integration.

    ⟨σv⟩(T) = √(8/(πμ)) · (1/T)^(3/2) · ∫₀^∞ E·σ(E)·exp(-E/T) dE

    Composite trapezoid rule on 0.5-50 keV (500 log-spaced nodes),
    50-2000 keV and 2000-E_max keV (n_points/2 linear nodes each).

    Parameters
    ----------
    T_keV : float or ndarray
        Ion temperature (keV).
    E_max_keV : float
        Upper integration bound.
    n_points : int
        Number of quadrature points.

    Returns
    -------
    sigma_v : ndarray
        Reaction-rate coefficient (cm³/s).
    """
    T_arr = np.atleast_1d(T_keV).astype(float)
    result = np.zeros_like(T_arr)

    for i, T in enumerate(T_arr):
        if T <= 0:
            continue
        # Hybrid grid: dense to capture the resonances
        E_low  = np.logspace(np.log10(0.5), np.log10(50), 500)
        E_mid  = np.linspace(50, 2000, n_points // 2)
        E_high = np.linspace(2000, E_max_keV, n_points // 2)
        E_grid = np.unique(np.concatenate([E_low, E_mid, E_high]))

        sig_cm2 = sigma_fusion(E_grid) * barn_cm2
        E_erg = E_grid * keV_to_erg
        boltz = np.exp(-E_grid / T)

        integrand = sig_cm2 * E_erg * boltz
        integral_val = np.trapezoid(integrand, E_erg)

        T_erg = T * keV_to_erg
        prefactor = np.sqrt(8.0 / (np.pi * mu_pB11_g)) / T_erg**1.5
        result[i] = prefactor * integral_val

    return result


def mean_reaction_energy(T_keV, E_max_keV=9760):
    """Mean centre-of-mass energy (keV) of the pairs that react, Maxwellian ions
    at T: ratio of the integrals of E^2 sigma exp(-E/T) and E sigma exp(-E/T)."""
    E = np.unique(np.concatenate([np.linspace(1.0, 1000.0, 8000), np.linspace(140.0, 156.0, 1601),
                                  np.linspace(1000.0, E_max_keV, 6000)]))
    w = sigma_fusion(E) * E * np.exp(-E / float(T_keV))
    return float(np.trapezoid(w * E, E) / np.trapezoid(w, E))


def reactivity_integrand_band(T_keV, lo=0.1, hi=0.9, E_max_keV=9760, n_points=10000):
    """CM energies (keV) below which the fractions lo and hi of the Maxwellian
    reactivity integral E·sigma(E)·exp(-E/T) of sigma_fusion are accumulated,
    on the grid of reactivity (cumulative trapezoid rule, linear
    interpolation between nodes)."""
    E_low = np.logspace(np.log10(0.5), np.log10(50), 500)
    E_mid = np.linspace(50, 2000, n_points // 2)
    E_high = np.linspace(2000, E_max_keV, n_points // 2)
    E = np.unique(np.concatenate([E_low, E_mid, E_high]))
    w = sigma_fusion(E) * E * np.exp(-E / float(T_keV))
    c = np.concatenate([[0.0], np.cumsum(0.5 * (w[1:] + w[:-1]) * np.diff(E))])
    c /= c[-1]
    return float(np.interp(lo, c, E)), float(np.interp(hi, c, E))


# ============================================================
# VALIDATION TESTS
# ============================================================

def _test_constants():
    """Print the derived constants next to the values quoted by TB."""
    print("=" * 70)
    print("PHYSICAL CONSTANTS")
    print("=" * 70)
    print(f"Q-value:     {Q_pB11_keV:.2f} keV  (atomic masses)")
    E_G_TB = 22589.0  # keV (TB Sec. 2.1)
    print(f"E_G:         {E_G_keV:.1f} keV  (TB: {E_G_TB:.0f} keV, "
          f"difference {100 * (E_G_keV / E_G_TB - 1):+.4f}%)")
    mu_TB = 859.526  # MeV (TB Sec. 2.2)
    mu_c2_MeV = mu_pB11_keV / 1000
    print(f"mu c^2:      {mu_c2_MeV:.4f} MeV (bare-nucleus masses; TB: {mu_TB:.3f} MeV, "
          f"difference {100 * (mu_c2_MeV / mu_TB - 1):+.4f}%)")


def _test_reactivity_vs_TB_fit(tol=0.01):
    """TB integral (sigma_TB through the production integrator) against the
    TB analytic fit (TB Eqs. 7-8, Table 2). Tolerance: the fit's stated
    accuracy (< 1% for 70 <= T <= 500 keV)."""
    print("\n" + "=" * 70)
    print("<sigma v>: TB integral vs TB analytic fit (TB Eqs. 7-8, Table 2)")
    print("=" * 70)
    with use_cross_section('TB'):
        print(f"{'T (keV)':>8} | {'integral':>12} | {'TB fit':>12} | {'rel. diff':>9}")
        ok = True
        for T in (100.0, 200.0, 300.0, 400.0, 500.0):
            sv = reactivity(T)[0]
            fit = sigma_v_TB_analytic(T)[0]
            d = sv / fit - 1
            ok &= abs(d) < tol
            print(f"{T:>8.0f} | {sv:>12.4e} | {fit:>12.4e} | {100 * d:>+8.3f}%")
    print("[OK]" if ok else "[FAIL]", f"all within {100 * tol:g}%")
    return ok


def _test_NS_vs_analytic():
    """NS integral against the NS-2000 analytic fit, with and without the
    148 keV resonant term."""
    print("\n" + "=" * 70)
    print("<sigma v>: NS integral vs NS-2000 analytic fit")
    print("=" * 70)
    with use_cross_section('NS'):
        print(f"{'T (keV)':>8} | {'integral':>12} | {'fit (HT+R)':>12} | {'offset':>8} | "
              f"{'fit (HT)':>12} | {'offset':>8}")
        for T in (300.0, 400.0, 500.0, 600.0):
            sv = reactivity(T)[0]
            f1 = sigma_v_NS_analytic(T)[0]
            f0 = sigma_v_NS_analytic(T, include_resonance=False)[0]
            print(f"{T:>8.0f} | {sv:>12.4e} | {f1:>12.4e} | {100 * (sv / f1 - 1):>+7.2f}% | "
                  f"{f0:>12.4e} | {100 * (sv / f0 - 1):>+7.2f}%")


if __name__ == "__main__":
    _test_constants()
    _test_reactivity_vs_TB_fit()
    _test_NS_vs_analytic()
