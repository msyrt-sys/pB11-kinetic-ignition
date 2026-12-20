# Second implementation (cross-check)

This folder contains a **second implementation** of the paper's central thermal,
combinatorial, pulsed and radial calculations. It shares **no code** with `../src/`
and was **written with an AI coding assistant (Codex Desktop 0.142.3, model GPT-5.5,
OpenAI; June 2026)** under the author's direction, from a written description of the
physics and the main pipeline's headline values, without access to its code. Its
Coulomb logarithm was later changed from a fixed value (12) to the NRL form with
Claude Code (see the "Use of AI tools" statement in the manuscript, Sec. II.I).

What it can and cannot establish:

- It **can** catch implementation errors in the main pipeline (units, integrators,
  sampling, bookkeeping), because it is written independently in a different unit
  system with different numerical methods.
- It **cannot** validate the physical assumptions: it uses the same published
  S-factor coefficients and the same class of physical models (Braginskii/NRL
  electron–ion exchange, NRL Coulomb logarithm, Rider bremsstrahlung). It is a
  cross-check of the implementation, not an independent verification of the physics.

Files:

- `p11b_independent_validation.py` — standalone implementation (numpy + scipy only).
- `p11b_results.json` — its archived output (regenerate with the command below).

## How it differs from the main pipeline

| aspect | main repo (`../src/`) | this implementation |
|---|---|---|
| units | mixed practical (cm⁻³, keV) | SI throughout (m⁻³, J) |
| reactivity integral | repo's own integrator | `scipy.integrate.quad` |
| bremsstrahlung | NRL classical 5.34×10⁻³¹ (mixed units) × Svensson g(x) | Rider form used by Wang et al., 5.172×10⁻³⁷ W m³ keV⁻¹ᐟ² (~3 % lower) |
| e–i exchange | Braginskii/NRL rate × Putvinski R(x) | Braginskii/NRL rate (no R) |
| Coulomb logarithm | NRL, at local n_e, T_e (≈ 19.7) | NRL, at n_i = 10²⁰ m⁻³ |
| α heating of electrons | classical (Stix) partition | none (all fusion energy to ions) |
| combinatorial sampling | Sobol QMC | uniform pseudo-random |
| pulsed model | repo stiff 0-D | own `scipy.solve_ivp` two-temperature ODE |

Because the thermal physics choices differ (bremsstrahlung form, R(x), α→e), the
thermal peaks below are compared with the **same configuration** evaluated by the
repo's ledger engine (`scripts/margin_ledger.py --task crosscheck`,
`figures/ledger_validation_crosscheck.csv`), not with the paper's standard balance.

## What it confirms

**Reactivity anchors ⟨σv⟩ (cm³/s).** The two codes agree to **< 0.1 %** at 300 keV:

| model | this implementation (300 keV) | repo Table 1 (300 keV) |
|---|---|---|
| TB   | 4.374×10⁻¹⁶ | 4.374×10⁻¹⁶ |
| Wang | 3.628×10⁻¹⁶ | 3.628×10⁻¹⁶ |
| NS   | 3.516×10⁻¹⁶ | 3.516×10⁻¹⁶ |

TB and Wang also agree to < 0.01 % at 600 keV; the NS parameterization differs by
~1.4 % at 600 keV (an NS high-energy-tail sensitivity, not a coefficient error).
The NS S-factor **integral** runs +3.9 % (300 keV) growing to ~+13 % (600 keV) above
the NS-2000 *analytic* reactivity fit, reproducing the repo's documented
analytic-vs-integral offset.

**Thermal peak P_F/P_B (Rider bremsstrahlung, Braginskii exchange without R, NRL lnΛ,
no α→e heating, f_B = 0.15):**

| model | this implementation | repo ledger engine, same configuration |
|---|---|---|
| TB   | 1.0473 @ 338 keV | 1.0473 @ 338.3 keV |
| Wang | 0.8690 @ 343 keV | 0.8689 @ 342.9 keV |
| NS   | 0.8360 @ 299 keV | 0.8359 @ 299.0 keV |

Agreement is better than 0.01 %. (With the paper's standard balance — Svensson
bremsstrahlung, R(x), classical α→e, optimized f_B — the repo gives TB 0.967,
Wang 0.805, NS 0.779; the difference is the ledger of Table 2 / Fig. 2.)

**Combinatorial boundary study (4.2×10⁶ samples, Wang, strict Rider accounting):**
**0 positive net-power samples** (best sample P_net/P_fus = −0.96), the same
conclusion as the repo's Sobol scan and global optimization (strict maximum
P_net/P_brems = −0.211). The best-case margins are not directly comparable: the two
scans normalize differently (P_fus vs P_brems) and use different lever ranges and
bookkeeping; only the null result is compared.

**Pulsed 0-D (transient Tₑ < Tᵢ, n_e = 10²⁶ m⁻³ scenario):** cycle-integrated gain
**G < 1 for every τ_E**, including the perfect-confinement limit (τ_E = 10⁹ s):
max G = 0.24 with no alpha heating, and 0.67 even when **all** alpha power is
credited to the ions.

**Spatial 1-D (radial):** boundary transport exceeds volume-integrated fusion by
**1× to ~10⁴×** across the radius/χ scan, and bremsstrahlung alone is **1.32× fusion**,
so the decoupled profile is sub-marginal even at χ → 0.

## Reproduce

```
python p11b_independent_validation.py > p11b_results.json
```

Requires numpy and scipy only. Runtime is dominated by the 4.2×10⁶-sample
combinatorial scan and the pulsed ODE integrations (order minutes).
