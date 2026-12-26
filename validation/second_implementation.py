"""
Second implementation of the p-11B reactivity and of the thermal margin P_F/P_B.

Written with an AI coding assistant (Codex Desktop 0.142.3, model GPT-5.5, OpenAI,
June and July 2026) from a description of the physics and the headline values of the main code,
without being given that code. SI units, scipy quadrature. The Coulomb logarithm was changed
later from a constant to the NRL form with Claude Code. Parts of the original script that
the paper does not use (sampling, pulsed and radial models) have been removed; the
remaining functions are unchanged. See README.md.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import json
import math

import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq


MEV_J = 1.602176634e-13
KEV_J = 1.602176634e-16
BARN_M2 = 1.0e-28
U_KG = 1.66053906660e-27
E_CHARGE = 1.602176634e-19
EPS0 = 8.8541878128e-12
M_E = 9.1093837139e-31
M_P = 1.67262192595e-27
M_B11 = 11.00930536 * U_KG

EG_MEV = 22.589
MU_U = 0.9228
MU_KG = MU_U * U_KG
Y_FUS_J = 8.68 * MEV_J


@dataclass(frozen=True)
class SParams:
    e1: float
    e2: float
    e3: float
    c0: float
    c1: float
    c2: float
    al: float | None
    el: float | None
    deltal: float | None
    d0: float
    d1: float
    d2: float
    d5: float
    a: tuple[float, ...]
    er: tuple[float, ...]
    delta: tuple[float, ...]
    b: float
    tail_const_s: bool = True


NS = SParams(
    e1=0.400,
    e2=0.642,
    e3=3.50,
    c0=197.0,
    c1=0.240,
    c2=2.31e-4,
    al=1.82e4,
    el=0.148,
    deltal=0.00235,
    d0=330.0,
    d1=66.1,
    d2=-20.3,
    d5=-1.58,
    a=(2.57e6, 5.67e5, 1.34e5, 5.68e5),
    er=(0.5813, 1.083, 2.405, 3.344),
    delta=(0.0857, 0.234, 0.138, 0.309),
    b=4.38,
)


TB = SParams(
    e1=0.400,
    e2=0.668,
    e3=9.76,
    c0=197.0,
    c1=0.269,
    c2=2.54e-4,
    # Tentori-Belloni include the 148 keV resonance in the low-T
    # analytic reactivity; using it here changes 300 keV by 0.2%.
    al=1.82e4,
    el=0.148,
    deltal=0.00235,
    d0=346.0,
    d1=150.0,
    d2=-59.9,
    d5=-0.460,
    a=(1.98e6, 3.89e6, 1.36e6, 3.71e6),
    er=(0.6409, 1.211, 2.340, 3.294),
    delta=(0.0855, 0.414, 0.221, 0.351),
    b=0.381,
)


WANG = SParams(
    e1=0.400,
    e2=0.700,
    e3=10.0,
    c0=197.0,
    c1=0.240,
    c2=2.31e-4,
    al=1.82e4,
    el=0.148,
    deltal=0.00235,
    d0=330.2,
    d1=102.436,
    d2=-58.481,
    d5=0.0933,
    a=(2.0235e6, 4.0102e6, 1.3220e6, 4.9451e6, 4.3430e5),
    er=(0.6222, 1.3884, 2.4924, 3.5286, 4.7036),
    delta=(0.0996, 0.4499, 0.2386, 0.3985, 0.1525),
    b=0.209689,
)


MODELS: dict[str, SParams] = {"NS": NS, "TB": TB, "Wang": WANG}


def breit_wigner_term(a_mevb: float, e_mev: float, er_mev: float, delta_mev: float) -> float:
    return a_mevb / (((e_mev - er_mev) / 0.001) ** 2 + (delta_mev / 0.001) ** 2)


def s_factor_mevb(e_mev: float, p: SParams, *, low_resonance: bool = True) -> float:
    if e_mev <= 0.0:
        return 0.0
    if e_mev <= p.e1:
        e_kev = e_mev * 1000.0
        s = p.c0 + p.c1 * e_kev + p.c2 * e_kev**2
        if low_resonance and p.al is not None and p.el is not None and p.deltal is not None:
            s += breit_wigner_term(p.al, e_mev, p.el, p.deltal)
        return s
    if e_mev <= p.e2:
        x = (e_mev - p.e1) / 0.1
        return p.d0 + p.d1 * x + p.d2 * x**2 + p.d5 * x**5
    if e_mev <= p.e3:
        return p.b + sum(
            breit_wigner_term(ak, e_mev, ek, dk)
            for ak, ek, dk in zip(p.a, p.er, p.delta)
        )
    if p.tail_const_s:
        return s_factor_mevb(p.e3, p, low_resonance=low_resonance)
    return 0.0


def sigma_barn(e_mev: float, p: SParams, *, low_resonance: bool = True) -> float:
    if e_mev <= 0.0:
        return 0.0
    return s_factor_mevb(e_mev, p, low_resonance=low_resonance) / e_mev * math.exp(
        -math.sqrt(EG_MEV / e_mev)
    )


def reactivity_cm3_s(
    t_kev: float,
    p: SParams,
    *,
    emax_mev: float = 20.0,
    low_resonance: bool = True,
) -> float:
    kt_j = t_kev * KEV_J

    def integrand(e_mev: float) -> float:
        sigma = sigma_barn(e_mev, p, low_resonance=low_resonance) * BARN_M2
        e_j = e_mev * MEV_J
        return sigma * e_j * math.exp(-e_j / kt_j) * MEV_J

    points = [p.e1, p.e2, p.e3, *p.er]
    if p.el:
        points.append(p.el)
    points = sorted(x for x in points if 0.0 < x < emax_mev)
    integral, err = quad(
        integrand,
        0.0,
        emax_mev,
        points=points,
        epsabs=0.0,
        epsrel=2e-7,
        limit=500,
    )
    prefactor = math.sqrt(8.0 / (math.pi * MU_KG)) / (kt_j ** 1.5)
    return prefactor * integral * 1.0e6


@lru_cache(maxsize=None)
def reactivity_m3_s(t_kev: float, model: str) -> float:
    return reactivity_cm3_s(t_kev, MODELS[model]) * 1.0e-6


def fractions_from_boron_ion_fraction(f_b: float) -> dict[str, float]:
    denom = 1.0 + 4.0 * f_b
    fp_e = (1.0 - f_b) / denom
    fb_e = f_b / denom
    z_eff = ((1.0 - f_b) + 25.0 * f_b) / denom
    zbar = denom
    return {"fp_e": fp_e, "fb_e": fb_e, "z_eff": z_eff, "zbar": zbar}


def brem_w_m3(te_kev: float, z_eff: float) -> float:
    # Rider/Svensson form used by Wang: the 5.172e-43 coefficient is MW m^3.
    x = te_kev / 511.0
    return (
        5.172e-37
        * math.sqrt(max(te_kev, 0.0))
        * (z_eff * (1.0 + 0.7936 * x + 1.874 * x * x) + 3.0 / math.sqrt(2.0) * x)
    )


def fusion_w_m3(ti_kev: float, model: str, f_b: float = 0.15, multiplier: float = 1.0) -> float:
    f = fractions_from_boron_ion_fraction(f_b)
    return f["fp_e"] * f["fb_e"] * reactivity_m3_s(ti_kev, model) * Y_FUS_J * multiplier


N_I_REF_M3 = 1.0e20   # reference ion density (1e14 cm^-3) for the Coulomb logarithm


def coulomb_log_ei(te_kev, n_e_m3):
    """NRL e-i Coulomb logarithm, 24 - ln(sqrt(n_e[cm^-3]) / T_e[eV])."""
    return 24.0 - np.log(np.sqrt(np.asarray(n_e_m3) * 1e-6) / (np.asarray(te_kev) * 1e3))


def ion_electron_exchange_w_m3(
    ti_kev: float,
    te_kev: float,
    f_b: float = 0.15,
    ln_lambda: float | None = None,
    density_scale: float = 1.0,
    n_e_m3: float | None = None,
) -> float:
    # Maxwellian electron-ion energy exchange, summed over p and B.
    # This returns P_ie / n_e^2 in W m^3; density_scale is kept for
    # impurity/alpha bookkeeping where the sum of ion fractions changes.
    # ln_lambda=None: NRL value at n_e (default: n_i = 1e20 m^-3).
    if ln_lambda is None:
        n_e = n_e_m3 if n_e_m3 is not None else N_I_REF_M3 * (1.0 + 4.0 * f_b)
        ln_lambda = float(coulomb_log_ei(te_kev, n_e))
    f = fractions_from_boron_ion_fraction(f_b)
    ions = [
        (f["fp_e"] * density_scale, 1.0, M_P),
        (f["fb_e"] * density_scale, 5.0, M_B11),
    ]
    te_j = te_kev * KEV_J
    ti_j = ti_kev * KEV_J
    delta_t_j = ti_j - te_j
    if delta_t_j <= 0.0:
        return 0.0
    total_coeff = 0.0
    coul = (E_CHARGE**2 / (4.0 * math.pi * EPS0)) ** 2
    for ni_over_ne, z, m_i in ions:
        thermal = te_j / M_E + ti_j / m_i
        nu_per_density = (
            8.0
            * math.sqrt(2.0 * math.pi)
            * ni_over_ne
            * z**2
            * coul
            * ln_lambda
            / (3.0 * M_E * m_i)
            * thermal ** (-1.5)
        )
        total_coeff += nu_per_density
    return 1.5 * delta_t_j * total_coeff


def self_consistent_te(
    ti_kev: float,
    f_b: float = 0.15,
    ln_lambda: float | None = None,
    z_eff_extra: float = 0.0,
) -> float:
    z_eff = fractions_from_boron_ion_fraction(f_b)["z_eff"] + z_eff_extra

    def balance(te: float) -> float:
        return ion_electron_exchange_w_m3(ti_kev, te, f_b, ln_lambda) - brem_w_m3(te, z_eff)

    lo = 1e-4
    hi = max(ti_kev * (1.0 - 1e-8), lo * 10.0)
    if balance(lo) < 0.0:
        return lo
    if balance(hi) > 0.0:
        return hi
    return brentq(balance, lo, hi, xtol=1e-7, rtol=1e-9, maxiter=100)


def thermal_ratio(
    ti_kev: float,
    model: str,
    f_b: float = 0.15,
    ln_lambda: float | None = None,
) -> tuple[float, float]:
    te = self_consistent_te(ti_kev, f_b, ln_lambda)
    z_eff = fractions_from_boron_ion_fraction(f_b)["z_eff"]
    return fusion_w_m3(ti_kev, model, f_b) / brem_w_m3(te, z_eff), te


def scan_thermal_base() -> dict[str, dict[str, float]]:
    out = {}
    temps = np.linspace(50.0, 600.0, 551)
    for name in ["NS", "TB", "Wang"]:
        ratios = np.array([thermal_ratio(float(t), name)[0] for t in temps])
        idx = int(np.argmax(ratios))
        out[name] = {
            "peak_ratio": float(ratios[idx]),
            "ti_kev": float(temps[idx]),
            "te_kev": float(thermal_ratio(float(temps[idx]), name)[1]),
        }
    return out


def main() -> None:
    out = {
        "reactivity_cm3_s": {
            name: {f"{t:g}": reactivity_cm3_s(t, MODELS[name]) for t in (75.0, 100.0, 200.0, 300.0, 400.0, 500.0, 600.0)}
            for name in ("TB", "Wang", "NS")
        },
        "thermal_peak_fB_0p15": scan_thermal_base(),
    }
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
