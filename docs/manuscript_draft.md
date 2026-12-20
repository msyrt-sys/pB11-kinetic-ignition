# Modeling choices that decide thermal proton–boron-11 ignition: a reproducible margin ledger and a global sensitivity analysis of net-power routes

**Mehmet Enes Süzek**

Department of Internal Medicine, Faculty of Medicine, Afyonkarahisar Health Sciences University, 03200 Afyonkarahisar, Türkiye
ORCID: 0009-0006-7825-6809 · zzenfal97@gmail.com

---

## Abstract

Assessments of thermonuclear proton–boron-11 (p-11B) ignition report peak fusion-to-bremsstrahlung ratios within a few percent to about 10% of unity, so their verdicts hinge on modeling choices that are rarely compared directly. We construct a reproducible margin ledger: a zero-dimensional thermal model in which every choice in the electron energy balance is a switch, with differences attributed by Shapley decomposition. With the Braginskii electron–ion energy exchange, the Coulomb logarithm evaluated at the plasma conditions (≈19.7), relativistic bremsstrahlung and exchange corrections, and classical alpha slowing-down, the peak Maxwellian ratio is 0.967, 0.805, and 0.779 for the Tentori–Belloni, Wang, and Nevins–Swain cross sections: no modern evaluation reaches thermal ignition. The exchange rate matters as much as the cross section: halving it raises the Wang ratio to 0.995, and Coulomb logarithms of 15–20 span 0.80–0.87. The electron balance of a recently published evaluation, re-implemented with the same Coulomb logarithm, gives 0.847 rather than the published 1.10, and no exchange strength reproduces the published temperature dependence. Against a Maxwellian of the same mean energy, a Fokker–Planck alpha-driven proton tail raises the peak ratio by at most 3% (Wang 0.823); larger apparent gains are bulk proton heating. For a four-term net-power budget, a Sobol′ analysis attributes 81% of the variance (total index) to T_e/T_i and under 1% to channeling and drive efficiencies; under strict recirculation accounting the global maximum for the Wang cross section is −0.21, and a positive budget would require a channeling efficiency of at least 0.67. Transient and one-dimensional treatments agree.

**Keywords:** proton–boron-11 fusion; aneutronic fusion; thermonuclear ignition; bremsstrahlung; electron–ion energy exchange; Coulomb logarithm; global sensitivity analysis; alpha channeling.

---

## I. Introduction

The aneutronic proton–boron-11 reaction, p + ¹¹B → 3α + 8.68 MeV, is attractive for fusion energy because it releases its energy almost entirely in charged particles and produces no primary neutrons. Its drawback is equally well known: the reactivity peaks near 600 keV and the bremsstrahlung radiated by the high-Z, high-temperature electrons is comparable to the fusion power, so that thermal p-11B operates at best near the boundary of net energy production [1]. Beam-driven p-11B fusion has nonetheless been measured in a magnetically confined plasma [2].

Recent work has revisited that boundary from several directions. Re-evaluations of the fusion cross section [3, 4] revise the reactivity relative to the long-standing Nevins–Swain parameterization [5], following new evaluations and measurements [6, 7]; kinetic effects—suprathermal proton tails sustained by slowing-down alpha particles, and the nuclear enhancement of large-angle alpha–proton scattering [8]—have been invoked to raise the fusion rate above its Maxwellian value [1]; and alpha channeling has been proposed to redirect alpha power into protons, including hybrid fast–thermal schemes in which waves sustain the reactive tail [9, 10]. The published verdicts differ. Putvinski et al. find fusion power exceeding bremsstrahlung by about 3% with a kinetic fusion rate [1], a result reproduced by Ochs et al. at 2.8% [9]; Wang et al. report a Maxwellian ratio of about 1.10 and conclude that bremsstrahlung does not preclude ignition [4]. Other recent analyses have examined the radiation limit on the energy gain [11], Rider's recirculating-power constraint for non-thermal steady states [12], ash accumulation [13], and inertial and dense-plasma routes [14–17]; most reach more restrictive conclusions.

Because all of these numbers lie close to unity, the verdict is decided by choices in the electron energy balance—the electron–ion exchange rate and its Coulomb logarithm, relativistic corrections, the share of alpha power deposited in electrons, the bremsstrahlung formula, the fuel mix—as much as by the cross section. These choices are rarely stated side by side, and a difference of a few percent in any of them can move a published margin across threshold.

This paper makes four contributions. (i) A **margin ledger**: a thermal model in which each choice is an explicit switch, used to reproduce published results where possible and to attribute differences between configurations with an order-independent Shapley decomposition (Secs. II.C–D, III.A–B). (ii) **Standard-physics thermal margins** for three cross-section evaluations, including the measured ~10% uncertainty of the dominant 0.6 MeV resonance [4, 7]. (iii) A **kinetic test** that separates the change of distribution shape from bulk heating of the protons, with the alpha–proton nuclear elastic factor taken from a phase-shift parameterization or from evaluated data (Secs. III.C–D). (iv) A **global sensitivity analysis** and a **requirement frontier** for a four-term net-power budget that charges the drive and recirculation costs of any non-equilibrium enhancement [18], with transient and one-dimensional checks (Secs. III.E–F). All code and data are released.

---

## II. Methods

### II.A Three cross sections, one integrator

We evaluate the Maxwellian reactivity

⟨σv⟩(T) = √(8/πμ) · (k_BT)^(−3/2) · ∫₀^∞ E σ(E) exp(−E/k_BT) dE,

with E the center-of-mass energy and μ the p-11B reduced mass (μc² = 859.5 MeV), for three astrophysical-S-factor parameterizations evaluated through the **same** integrator and the same Gamow form σ(E) = [S(E)/E] exp(−√(E_G/E)), E_G = 22.589 MeV:

- **Tentori–Belloni 2023 (TB)** [3] — Table 1 "this work" column, three energy segments with bare-amplitude Breit–Wigner resonances; below 3.48 MeV the fit is based on the Sikora–Weller data set [6], so TB stands in here for the Sikora–Weller cross section used in Refs. [1, 9];
- **Wang et al. 2027 (Wang)** [4] — Table 1 of that work, five resonances including the 4.7 MeV structure (removing it changes the thermal margin by <0.1%), the 148 keV narrow resonance retained;
- **Nevins–Swain 2000 (NS)** [5] — the "Nevins and Swain" reference column of TB Table 1, evaluated identically [19].

All energies are kept in the center-of-mass frame throughout the reactivity integral; the laboratory↔CM conversion (E_lab = E_cm·12/11 for a proton on a boron nucleus) enters only in the kinetic (lab-frame distribution) calculation of Sec. II.E.

### II.B Reactivity benchmark

Table 1 reports ⟨σv⟩(T) for the three parameterizations from 100 to 600 keV. At 300 keV, **TB = 4.37×10⁻¹⁶, Wang = 3.63×10⁻¹⁶, NS = 3.52×10⁻¹⁶ cm³/s**. The TB/Wang ratio is nearly flat at ~1.20; the TB/NS ratio rises from 1.24 (300 keV) to 1.45 (600 keV). The TB curve agrees with the original Tentori–Belloni tabulation to within 0.4%, the Wang curve agrees with the reactivity plotted in Ref. [4] to within the reading accuracy of that figure (~1% at 300 and 400 keV), and the parameterized cross sections reproduce the measured ¹¹B(p,α) S-factor [20]. Our NS reactivity, obtained by direct S-factor integration, lies 3.9–11.4% above the widely-used NS-2000 analytic fit over 300–600 keV [19]. Figure 1 shows σ(E) and ⟨σv⟩(T) for all three. Decomposing the reactivity integrand by energy band, 72% of the TB–Wang difference at 300 keV (14.8 of 20.6 percentage points) arises between 500 and 800 keV, i.e. from the 0.6 MeV resonance whose measured strength is uncertain at the ~10% level [4, 7].

### II.C Electron energy balance

Local power densities (W/cm³) are computed explicitly for Maxwellian ions at a common temperature T_i (protons and boron) and electrons at T_e:

- **Fusion:** P_F = n_p n_B ⟨σv⟩(T_i) Q, Q = 8.68 MeV (all charged).
- **Bremsstrahlung:** the NRL classical form with the Svensson relativistic correction [1, 21], P_B = 5.34×10⁻³¹ · n_e² · Z_eff · √(T_e) · g(x), x = T_e/m_ec², where g(x) = 1 + 1.78x^1.34 + 2.12x(1 + 1.1x + x² − 1.25x^2.5)/Z_eff contains the e–i and e–e relativistic terms. The coefficient is evaluated in mixed practical units (n_e in cm⁻³, T_e in keV, P_B in W/cm³); it is the standard NRL classical value [22], equivalent to 1.69×10⁻³² for T_e in eV (n_e in cm⁻³, P_B in W/cm³) and to 1.69×10⁻³⁸ in SI units (n_e in m⁻³, T_e in eV, P_B in W/m³). The correction was cross-checked against the recent analytical fit of Xie [23]. The ledger also implements the Rider form used in Ref. [4], 5.172×10⁻³¹ · n_e² · √(T_e) · {Z_eff[1 + 0.7936x + 1.874x²] + (3/√2)x} in the same units [18]. Z_eff and n_e follow a single ash-inclusive definition n_e = n_p + Z_B n_B + Z_α n_α, Z_eff = Σ n_i Z_i² / n_e.
- **Electron–ion energy exchange:** the Braginskii rate [22, 24]

  P_ie = Σ_i 3 (m_e/m_i) (n_e/τ_ei) (T_i − T_e) · R(x),  1/τ_ei = 4√(2π) n_i Z_i² e⁴ lnΛ / (3 m_e^(1/2) T_e^(3/2)),

  summed over protons and boron, with Putvinski's relativistic enhancement R(x) [1] (R = 1.09 at T_e = 150 keV); this is the rate of Eq. (A6) of Ref. [9].
- **Coulomb logarithm:** lnΛ = 24 − ln(n_e^(1/2)/T_e[eV]) [22], evaluated at the local n_e and T_e (≈19.7 at the thermal optimum for n_i = 10¹⁴ cm⁻³).
- **Alpha heating of electrons:** the classical slowing-down partition [25] for an alpha of mean birth energy E₀ = Q/3 = 2.894 MeV, with critical energy E_c = 14.8 A_α T_e [Σ_j n_j Z_j²/(n_e A_j)]^(2/3) and electron fraction f_αe = 1 − (E_c/E₀) ∫₀^(E₀/E_c) du/(1 + u^(3/2)) (f_αe = 0.075 at T_e = 165 keV). Ref. [4] instead adopts a fixed f_αe = 0.05 [11]; this choice changes the margin by less than 1% (Table 2).
- **Self-consistent T_e** follows from the steady electron balance P_ie + f_αe P_F = P_B. The thermal margin M = P_F/P_B is maximized over T_i ∈ [100, 700] keV and the boron fraction f_B = n_B/(n_p + n_B) ∈ [0.05, 0.30]. The ion density is n_i = 10¹⁴ cm⁻³; M is density-independent except through lnΛ.

### II.D The margin ledger

The thermal model of Sec. II.C is implemented with every choice as an independent switch: bremsstrahlung formula (NRL×Svensson or Rider), exchange-rate multiplier κ (κ = 1 for Braginskii), Coulomb logarithm (fixed value or NRL), relativistic factor R(x) (on/off), alpha heating of electrons (none, a fixed fraction, or classical), fuel mix (fixed f_B or optimized), energy per reaction, and the strength of individual resonances. Given two configurations a and b differing in a set K of switches, the change ln M_b − ln M_a of the peak margin is attributed to the individual switches by the Shapley value [26]

φ_k = Σ_{S ⊆ K∖{k}} |S|! (|K| − |S| − 1)! / |K|! · [v(S ∪ {k}) − v(S)],

where v(S) is ln M_peak with the switches in S set to configuration b. The decomposition is independent of the order in which switches are changed and sums exactly to the total change. To reproduce a published curve, the figure is rendered at 5× resolution, calibrated on its tick labels, and read to ±0.005 in the ratio; the electron temperature implied by a published ratio is obtained by inverting the bremsstrahlung formula of that work at the corresponding fusion power.

### II.E Maxwell-preserving Fokker–Planck operator

The proton distribution is evolved with an isotropic, one-dimensional (speed) Fokker–Planck operator using the Trubnikov diffusion and friction coefficients for collisions with Maxwellian field protons and boron at T_i and electrons at T_e (a linearized, test-particle operator), an alpha contribution (Sec. II.F), and a fusion burnout sink; the steady state f_p is normalized to n_p. The diffusion/friction functionals are evaluated **directly at the cell half-points** rather than by linear averaging, so that a Maxwellian at the field temperature is a discrete steady state to rounding error (relative residual ≤1.1×10⁻¹⁶, versus 4×10⁻¹⁰–4×10⁻⁶ with linear averaging). As in Ref. [1], the collision operator uses a single Coulomb logarithm, lnΛ = 17, independently of the electron power balance; the electron temperature entering the operator is the self-consistent T_e of Sec. II.C. Table 7 (Appendix C) collects the verification: particle conservation, relaxation of non-Maxwellian test functions to the field Maxwellian, and convergence of the enhancements defined below in grid resolution, velocity cutoffs, and lnΛ to ≤1.5×10⁻³ relative (the stage with the phase-shift nuclear factor changes by up to 3.3% only when the upper cutoff is lowered from 5 to 4 thermal speeds).

**Shape-only enhancement.** The steady state need not have the mean energy of the T_i Maxwellian: the alpha drive heats the protons and the electrons cool them, and this power flow is not part of the fixed-T_i balance of Sec. II.C. We therefore define the kinetic enhancement against a Maxwellian of the **same density and mean energy**, enh ≡ P_F[f_p]/P_F[f_M(T_eff)] with T_eff = (m_p/3n_p)∫4πv⁴f_p dv, so that it measures the effect of the shape of the distribution alone. The ratio against the T_i Maxwellian, enh_app ≡ P_F[f_p]/P_F[f_M(T_i)], is reported alongside as the *apparent* enhancement; it also contains the change of mean energy, that is, bulk heating or cooling of the protons whose cost the thermal balance does not charge.

### II.F Alpha drive and the α–p nuclear elastic factor

The alpha population is represented by the classical slowing-down distribution [1] with birth energy Q/3 = 2.89 MeV and density n_α/n_e. It drives the protons through the Trubnikov coefficients of a Maxwellian alpha field with the same density and mean energy (T_α,eff = m_α⟨v²⟩/3); replacing these by the full Rosenbluth integrals over the slowing-down distribution changes the shape-only enhancements of Table 3 by ≤0.23% (the apparent ones by up to 4%). Large-angle nuclear elastic scattering [8] multiplies both alpha coefficients by F(v_p) = ⟨dσ/dE_p⟩_total/⟨dσ/dE_p⟩_Rutherford, averaged over the measured 3α birth spectrum [20]. We evaluate F in two ways (Appendix B): from a phenomenological phase-shift parameterization chosen to reproduce the angular structure in Ref. [8], and from the SigmaCalc 2.0 evaluation of the α–p elastic cross section [27]. The parameterization exceeds the evaluation by a median factor of 1.55 and locally by an order of magnitude, which makes F 2–9 times larger at proton energies of 0.3–2 MeV; we take the SigmaCalc-based F as the reference and keep the phase-shift F as a high variant. **F enters as a scanned sensitivity parameter**: the total factor, Coulomb part included, is multiplied by F_scale ∈ [0.5, 2], with the nominal operating point at (n_α/n_e, F_scale) = (0.05, 1.0) and the conservative point at (0.01, 0.5).

### II.G Four-term net-power budget

The net-power study charges every loss channel, P_net = P_fus − P_brems − P_drive − P_relax. The wave-drive cost of channeling a power P_ch = η_ch P_α (η_ch the channeling efficiency, η_drive the wave-drive efficiency, P_α the alpha power) is P_drive = (1/η_drive − 1) P_ch. The recirculation splits as P_relax = P_{relax,tail} + P_{relax,dec}: continuous re-driving of the wave-sustained suprathermal tail, P_{relax,tail} = f_tail P_ch (the tail thermalizes on the slowing-down time), plus a decoupling cost bracketed by two variants—(i) no-double-count, P_{relax,dec} = max(0, P_αe + P_ie − P_B), the electron-power excess over bremsstrahlung, which vanishes at the self-consistent T_e; and (ii) strict (Rider) accounting [18], P_{relax,dec} = P_ie, the full ion→electron transfer treated as recirculating load. The tail fusion uses the cross section at its 600 keV (CM) peak, an upper bound. The budget additionally charges a synchrotron loss P_sync = ξ_sync P_B and an impurity contribution to n_e and Z_eff (Z_imp = 6 or 26). Its nine continuous levers and their ranges are listed in Table 4.

### II.H Global sensitivity and requirement frontier

Variance-based (Sobol′) indices of Y = P_net/P_brems over the Table 4 box are computed with the design of Saltelli et al. [28, 29]: two N × d matrices A and B from the halves of a scrambled 2d-dimensional Sobol′ sequence (d = 9, N = 2¹⁵), the first-order index S_i = ⟨f(B)[f(A_B^i) − f(A)]⟩/V and the total index S_T,i = ⟨[f(A) − f(A_B^i)]²⟩/(2V), with A_B^i equal to A except for column i taken from B and V the variance of the pooled outputs; 95% intervals are obtained by bootstrap over rows (300 resamples). The cost is N(d + 2) ≈ 3.6×10⁵ evaluations per case. The global maximum of Y over the box is found by bounded quasi-Newton polishing of the eight best points of a 2²⁰-point Sobol′ sample. For the **requirement frontier**, each technology lever (η_ch, f_tail, η_drive) is moved beyond its Table 4 ceiling toward its physical limit of 1 with all other levers free inside the box, and the value at which max Y = 0 is located by bisection.

### II.I Second implementation and use of AI tools

**Second implementation.** A second implementation (`validation/`) shares no code with the main pipeline: it uses SI units, its own S-factor code and adaptive quadrature, the Rider bremsstrahlung form, the Braginskii exchange without R(x), and no alpha heating of electrons. On that configuration (f_B = 0.15) it reproduces the ledger engine to better than 0.01% (peak ratios 1.0473, 0.8690, 0.8360 for TB, Wang, NS), and its own 4.2×10⁶-sample strict scan finds no positive net-power sample; the ledger engine in turn reproduces the main pipeline's thermal optimum to <0.1%. Because both implementations use the same physical inputs, this checks the implementation, not the physical assumptions.

**Use of AI tools.** In accordance with AIP Publishing policy, we disclose that AI tools were used substantively in this work. Claude Code (Anthropic; models Claude Opus 4.8 and Claude Opus 5.5) was used to write, debug, and run the simulation and analysis code in the released repository, to carry out the parameter scans, to generate the figures, and to draft and edit the manuscript text. The second implementation in `validation/` was written with Codex (OpenAI; Codex Desktop 0.142.3, model GPT-5.5, June 2026) from a written description of the physics, with the main pipeline's headline values given for comparison but without access to its code; its Coulomb logarithm was later changed from a fixed value to the NRL form with Claude Code. Codex and other general-purpose AI assistants were also asked to comment critically on drafts; these comments were treated as informal reviews, and any changes they prompted were made under the author's direction. AI tools were used to build and verify a fully reproducible numerical pipeline as a single author. The author defined the research question, directed all AI-assisted work, selected the modeling choices among the alternatives examined, required that every reported number be regenerated by the released code, and reviewed all results; the author takes full responsibility for the content. No AI tool is listed as an author.

---

## III. Results

### III.A Thermal margins under the standard electron balance

With the electron balance of Sec. II.C, the peak Maxwellian fusion-to-bremsstrahlung ratio (Table 2, Fig. 2a) is

- **TB: 0.967** at T_i = 323 keV,
- **Wang: 0.805** at T_i = 324 keV,
- **NS: 0.779** at T_i = 289 keV,

at an optimal boron fraction f_B ≈ 0.13 and a self-consistent T_e/T_i ≈ 0.51 (0.53 for NS); the alpha-to-electron fraction at the optimum is 0.075. **No modern cross-section evaluation reaches thermal ignition.** Varying the strength of the 0.6 MeV resonance by ±10%, the measured uncertainty [4, 7], moves the Wang margin over 0.773–0.838, so this conclusion is not sensitive to the resonance. The ~20% reactivity spread between evaluations maps onto a ~20% spread of the margin, but all three values lie below unity. With the fixed 5% alpha-to-electron fraction of Ref. [4] in place of the classical partition, the three margins are 0.975, 0.811, and 0.785.

### III.B The ledger: what moves a published margin

**Reproduction of a published thermal margin.** Figure 9 of Ref. [4] reports, for the Wang cross section with n_p/n_e = 1/2 and n_B/n_e = 1/10, a peak P_fus/P_brem of 1.096 at T ≈ 250 keV and P_fus > P_brem for 178 ≲ T ≲ 358 keV. Re-implementing the electron balance stated there (its Eqs. 8–13: Rider bremsstrahlung, a fixed 5% of the fusion power deposited in electrons, and Braginskii exchange, for which no Coulomb logarithm is stated) with the same reactivity and composition gives a peak of **0.847** at 344 keV with the NRL Coulomb logarithm, and no temperature window above unity. Among the variants tested, the peak exceeds unity only for lnΛ ≤ 10 (0.983 at 12, 1.040 at 10, 1.115 at 8) or for half the Braginskii rate (1.049), and then near T_i ≈ 390–410 keV rather than 250 keV (Table 2). Inverting the published ratio for the implied electron temperature gives T_e/T_i rising from 0.31 at 120 keV to 0.39 at 430 keV, whereas the stated balance yields a falling ratio for any exchange strength (0.68 → 0.42 with the NRL value); a least-squares fit of the exchange strength to the published curve leaves an rms misfit of 0.148, and the fitted curve still rises at 400–430 keV, where the published one has fallen below unity. We are therefore unable to reproduce Fig. 9 of Ref. [4] from its stated equations; the present conclusions use its cross section, not its energy balance.

**Attribution.** Starting from Wang's equations with the NRL Coulomb logarithm (0.847) and switching to the standard balance of Sec. II.C (0.805), the Shapley shares of the −5.0% change are: bremsstrahlung formula −3.4%, relativistic exchange factor R(x) −2.8%, alpha heating of electrons (fixed 5% → classical) −0.7%, energy per reaction −0.2%, and fuel-mix optimization +2.2% (Fig. 2b). The three largest entries are of the order of the margins being debated.

**Exchange strength.** The largest single lever, however, is the electron–ion exchange rate itself (Fig. 2c). Scaling the Braginskii rate by κ, the Wang margin is 0.995 at κ = 0.5, 0.861 at κ = 0.8, and 0.763 at κ = 1.2; TB exceeds unity for κ ≲ 0.9 (1.033 at κ = 0.8, 0.998 at κ = 0.9) and reaches 1.191 at κ = 0.5. A Coulomb logarithm of 15, 17, or 20 instead of the evaluated ≈19.7 gives Wang margins of 0.873, 0.841, and 0.802. A factor-two error in the exchange normalization or an underestimate of lnΛ therefore shifts the thermal margin by as much as the full spread between cross-section evaluations.

**Relation to kinetic results.** The ≈3% margin of Putvinski et al. [1] and the 2.8% reproduction of Ochs et al. [9] include a kinetic (non-Maxwellian) fusion rate with the Sikora–Weller cross section [6]; their electron temperature, T_e ≈ 150–163 keV at T_i = 300 keV [9], corresponds to T_e/T_i ≈ 0.50–0.54, consistent with the full exchange rate used here (0.51). For comparison, our TB peak with the Coulomb (Putvinski) kinetic drive is 0.990 at f_B = 0.15 (Sec. III.C), 3.2% above the Maxwellian value on the same grid—within a few percent of those values, a residual of the size of the individual ledger entries in Fig. 2(b) that we do not attempt to resolve.

### III.C Kinetic enhancement, decomposed

Table 3 decomposes the enhancement at the Wang operating point T_i = 180 keV, self-consistent T_e = 111 keV. Without alpha drive the electrons cool the Fokker–Planck steady state to T_eff = 168 keV; its apparent enhancement, 0.895, is this cooling, and the shape-only factor is 1.009. The Coulomb alpha drive heats the protons to T_eff = 195 keV (apparent 1.157) but raises the shape-only factor only to 1.021. Adding the phase-shift nuclear factor heats them to 347 keV, nearly twice T_i, for an apparent 1.752, while the shape-only factor falls to 0.873; with the SigmaCalc factor, T_eff = 204 keV, the apparent value is 1.221, and the shape-only factor 1.015. The large apparent enhancements are therefore bulk heating of the protons by alpha power. A fixed-T_i comparison credits that heating as extra reactivity without charging it, whereas in a self-consistent ion energy balance it would appear as a higher ion temperature.

Across T_i (140–420 keV in 40 keV steps, f_B = 0.15), the shape-only kinetic peak (Fig. 3a) at the nominal point is **0.919 (TB)** and **0.771 (Wang)** with the phase-shift factor and **0.973** and **0.811** with the SigmaCalc factor; at the conservative point it is 0.959 and 0.800, and 0.987 and 0.821. The Maxwellian peaks on the same grid are 0.959 and 0.799. The Coulomb drive alone (n_α/n_e = 0.05) gives the largest values found, **0.990 (TB)** and **0.823 (Wang)**, 3.2% and 3.0% above them; no point of the scanned (n_α, F_scale) box reaches unity with either factor. Against the T_i Maxwellian (Fig. 3b) the same solutions give 1.348 and 1.129 at the nominal point with the phase-shift factor (1.004 and 0.836 with SigmaCalc): the kinetic margins above unity are mean-energy effects.

### III.D Degeneracy of the kinetic uncertainties

The alpha→proton diffusion and friction scale as the product of the steady-state alpha density and the nuclear-factor scale, D_α ∝ (n_α/n_e)·F_scale. Consequently the kinetic enhancement depends only on the single combined parameter **p = (n_α/n_e)·F_scale**; we verify this collapse to machine precision (spread = 0 across off-diagonal pairs at fixed p, with the scale applied live). In the (n_α, F_scale) map, n_α enters only as the amplitude of the alpha-drive term while the bulk composition (n_e, Z_eff) is held at nominal, so the collapse onto p is exact by construction; the alpha contribution to n_e and Z_eff is retained in full in the net-power budget (Sec. III.E). With the shape-only enhancement there is no ignition boundary in the box (Fig. 3a): over p ∈ [0.005, 0.2] the peak decreases monotonically with p for the SigmaCalc factor and passes through a minimum near p ≈ 0.04 for the phase-shift factor, staying below the Coulomb-drive value throughout. With the apparent enhancement the boundary is a hyperbola p = p*, with p*(Wang) = 0.036 and p*(TB) = 0.014 for the phase-shift factor and 0.120 and 0.048 for the SigmaCalc factor (Fig. 3b). This is an *identifiability* statement: a single effective parameter, not two, governs the kinetic result.

### III.E Net-power budget: global sensitivity and requirement frontier

**Combinatorial scan.** A Sobol′ sample of **4.19×10⁶** points over the nine levers of Table 4, for two cross sections, two impurity charges, and both recirculation variants (Fig. 4a), finds **no positive net-power sample for the Wang cross section in either variant** (sample maxima −0.285 strict and −0.134 no-double-count, Z_imp = 6). For TB, 2 samples (0.48 per 10⁶; maximum 0.054) are positive under strict accounting and 329 (Z_imp = 6) or 157 (Z_imp = 26) under the no-double-count variant. The demonstrated-physics sub-box (η_ch ≤ 0.20, T_e/T_i ≥ 0.50, n_α/n_e ≥ 0.01) contains no positive sample for either cross section.

**Global maximum.** Optimization over the box confirms that the Wang null result is not a sampling artifact: under strict accounting (Z_imp = 6) the global maximum of P_net/P_brems is **−0.211**. For TB it is +0.151; both maxima sit at the same corner—T_i at the 600 keV edge, T_e = T_i, f_B ≈ 0.22, n_α/n_e at its 0.001 floor, every technology lever at its ceiling (η_ch = 0.5, f_tail = 0.6, η_drive = 0.8), and no impurity or synchrotron loss.

**Global sensitivity.** The Sobol′ indices (Fig. 4b, Table 4; Wang, strict, Z_imp = 6) show that the electron–ion temperature ratio controls the budget: S_T = 0.81 for T_e/T_i, 0.35 for T_i, and 0.11 for f_B, while every technology, ash, impurity, and synchrotron lever has S_T ≤ 0.01. First-order indices sum to 0.73, so 27% of the variance arises from interactions. The ranking is the same for TB, for Z_imp = 26, and for the no-double-count variant (S_T of T_e/T_i between 0.80 and 0.82 in all four cases). Within the plausible ranges, the outcome is set by the electron energy channel—the recirculation cost of holding T_e below T_i [18]—not by the channeling technology.

**Requirement frontier.** With all other levers free inside the box (strict accounting, Z_imp = 6), a positive Wang budget requires **η_ch ≥ 0.67** or **f_tail ≥ 0.80**, both beyond the idealized-theory ceilings of Table 4; raising η_drive alone to 1 is insufficient (maximum −0.19), and only with all three technology levers at their physical limit does the maximum reach +1.30. For TB the corresponding single-lever thresholds are η_ch ≥ 0.42, f_tail ≥ 0.51, and η_drive ≥ 0.36, again at the corner described above.

### III.F Transient and spatial regimes

**Time-dependent.** A two-temperature 0-D model with an instantaneous hot-ion spark and finite confinement time τ_E tests the transient T_e < T_i window. The instantaneous P_fus/P_brems reaches 2.76 (Wang) while the electrons are cold, but the **cycle-integrated gain** G = E_fus/(E_spark + E_brems + E_trans) is at most 0.017 for τ_E ≤ 1 s and **0.267 even at τ_E = 100 s**; crediting all alpha power to the ions (the most ion-favorable accounting) raises it only to 0.272 (Fig. 5).

**Spatial (1-D radial).** A cylindrical steady-state model with prescribed hot-core/cold-edge profiles, charging the conductive transport loss, tests spatial separation of fusion from radiation and ash. At realistic heat diffusivities (Bohm and gyro-Bohm, B ∈ [5, 20] T) the boundary heat conduction exceeds the volume-integrated fusion power by **~20× (gyro-Bohm) to ~10⁴× (Bohm)**; even in the χ → 0 limit the decoupled profile is sub-marginal, because concentrating fusion in a small hot core reduces the volume-integrated reactivity more than it saves edge bremsstrahlung (Fig. 6). This model prescribes T_e and does not use the exchange term.

Table 5 consolidates the regimes.

---

## IV. Discussion

**What decides the thermal verdict.** The ledger shows that, for p-11B, the electron energy balance is as consequential as the nuclear data. A factor two in the exchange rate moves the Wang margin from 0.805 to 0.995; a Coulomb logarithm of 15 instead of ≈19.7 moves it by 8%; the bremsstrahlung formula and the relativistic exchange factor contribute 3.4% and 2.8%. With the standard choices no modern evaluation reaches thermal ignition; margins above unity appear only when the exchange is weakened (lower κ or lnΛ) or when the relativistic exchange factor is omitted and the Rider bremsstrahlung form is used (TB reaches 1.018 in Wang's equations). Because published margins lie within a few percent of unity, we suggest that p-11B power balances report, alongside the cross section, the exchange normalization, the Coulomb logarithm and its argument, the relativistic corrections, the alpha-to-electron partition, the bremsstrahlung formula, and the fuel mix; the released ledger evaluates any such configuration.

**Relation to published results.** Our cross-section results agree with Ref. [4]; we differ on its energy balance, which we could not reproduce from the stated equations. The ≈3% kinetic margins of Refs. [1, 9] are close to our TB Coulomb-drive value (0.990) and use an exchange rate consistent with ours; the residual is within the ledger entries identified here. More restrictive conclusions for inertial and dense-plasma routes [14–16] are consistent with the present picture.

**Non-equilibrium routes.** The net-power budget, the transient model, and the 1-D model are three realizations of the recirculating-power limit on non-equilibrium fusion systems [18]: maintaining the non-thermal feature that helps—a suprathermal tail, a two-temperature state, a spatial gradient—costs more than it returns once the maintenance cost is charged, as Liu et al. also find for non-thermal steady states with modern cross sections [12]. The global sensitivity analysis makes this quantitative: T_e/T_i carries 81% of the variance, and the technology levers matter only at the corner where all of them sit at idealized ceilings simultaneously. The requirement frontier states what would change the conclusion for the Wang cross section: channeling efficiencies above 0.67 or driven-tail fractions above 0.80.

**What could change the conclusion.** (1) The strength of the 0.6 MeV resonance: ±10% moves the Wang margin by ±4%, insufficient to cross threshold. (2) Kinetic effects beyond the isotropic speed model: here the shape-only gain is at most 3%, and kinetic margins above unity appear only when bulk proton heating is credited at fixed T_i (Fig. 3b); anisotropic or beam-sustained tails are outside the model. (3) The Coulomb logarithm and relativistic exchange at T_e ≈ 150–200 keV, where the nonrelativistic NRL expression and the Putvinski factor are the standard but not the only choices. (4) Transport beyond the 0-D/1-D scope: a positive island surviving a full transport calculation would not be excluded here, but each regime was biased toward the optimistic side where assumptions were required.

---

## V. Conclusion

A reproducible ledger of modeling choices shows that the thermal ignition margin of proton–boron-11 is decided by the electron energy balance as much as by the cross section. With the Braginskii exchange at the evaluated Coulomb logarithm, relativistic corrections, and classical alpha slowing-down, the peak Maxwellian fusion-to-bremsstrahlung ratio is 0.967 (Tentori–Belloni), 0.805 (Wang), and 0.779 (Nevins–Swain); halving the exchange rate or lowering the Coulomb logarithm moves these values by as much as the spread between cross sections, and a published thermal margin of 1.10 could not be reproduced from its stated equations. At the same mean proton energy, the alpha-driven kinetic tail raises the peak ratio by at most 3%; larger apparent gains are bulk proton heating. In a four-term net-power budget, T_e/T_i controls 81% of the variance, the global strict-accounting maximum for the Wang cross section is −0.21, and a positive budget would require channeling efficiencies of at least 0.67; transient and one-dimensional regimes do not alter this. The ledger, the sensitivity analysis, and every figure are released for reuse.

---

## Author declarations

**Conflict of interest.** The author has no conflicts to disclose.

**Author contributions.** Mehmet Enes Süzek: Conceptualization; Methodology; Software; Validation; Formal analysis; Writing – original draft; Writing – review and editing.

---

## Data availability

All numerical results are reproduced by the released code in the environment pinned in `requirements.txt` (Python 3.11.3, numpy 2.4.4, scipy 1.17.1, matplotlib 3.10.9). All code and data are archived at Zenodo (all-versions DOI: 10.5281/zenodo.20080162, which resolves to the latest release, v3.0), and are also available at https://github.com/msyrt-sys/pB11-kinetic-ignition. Each figure and table is generated by a named script with its CSV output:

- Table 1, Figure 1 — `scripts/fig_cross_sections.py` (cross sections + reactivity); a ⟨σv⟩ benchmark gate verifies the integrator to <0.15%.
- Table 2, Figure 2 — `scripts/margin_ledger.py` (+ `ledger_*.csv`); thermal optimum also in `scripts/benchmark_suite.py` (+ `bench_*.csv`).
- Table 3 — `scripts/kinetic_decomposition.py` (+ `kinetic_decomposition*.csv`; nuclear factor from SigmaCalc with `PB11_F_SOURCE=sigmacalc`, full Rosenbluth alpha coefficients with `USE_FULL_TRUBNIKOV=1`).
- Figure 3 — `scripts/sensitivity_analysis_2d.py` (`--metric shape|apparent`, each with both nuclear factors; + `sensitivity_2d_grid*.csv`, `sensitivity_2d_summary*.csv`) and `scripts/fig_kinetic.py`.
- Tables 6–7, Appendix B — `scripts/cross_section_table.py` (+ `sigma_E_table.csv`), `scripts/rmatrix_parameters.py` (+ `rmatrix_parameters.csv`, `rmatrix_vs_sigmacalc.csv`), `scripts/fp_convergence.py` (+ `fp_convergence.csv`).
- Figure 4(a) — `scripts/alpha_channeling_montecarlo.py` (+ `montecarlo_*.csv`); includes a mandatory interpolation self-check (<0.1%).
- Figure 4(b), Table 4 — `scripts/sobol_indices.py` (+ `sobol_indices.csv`, `requirement_frontier.csv`).
- Figure 5 — `scripts/pulsed_0d_model.py` (+ `pulsed_*.csv`); interpolation self-check (<0.1%).
- Figure 6 — `scripts/radial_1d_model.py` (+ `radial_*.csv`); interpolation self-check (<0.1%) and a uniform-profile → 0-D reduction self-check (<1%).

The second implementation of Sec. II.I is in `validation/` with its output `p11b_results.json`.

---

## Appendix A: Cross-section inputs

Table 6 lists σ(E) of the three parameterizations at selected center-of-mass energies, evaluated by the functions used in the reactivity integrator (the 150 keV entry lies on the flank of the narrow 148 keV resonance). The NS parameterization is set to zero above its 3.5 MeV validity bound. The reactivity integral runs from 0.5 keV to 9.76 MeV (trapezoidal rule, 10 499 nodes); energies above 3 MeV contribute less than 0.07% of ⟨σv⟩ at 300 keV.

## Appendix B: The alpha–proton nuclear elastic factor

The factor F(v_p) of Sec. II.F is computed from a phenomenological phase-shift parameterization of α–p elastic scattering, not from a fitted R-matrix: an S-wave scattering length a_S = −1.5 fm; a P-wave Breit–Wigner phase with E_R = 1.6 MeV and Γ = 1.5 MeV (CM), representing the ⁵Li ground state; and a D-wave Breit–Wigner phase with E_R = 3.0 MeV and Γ = 4.0 MeV. Widths are energy independent; there is no channel radius, penetrability, spin–orbit splitting, or Coulomb phase on the nuclear partial waves. The parameters were chosen to reproduce the angular structure in Fig. 2 of Ref. [8]. Against the SigmaCalc 2.0 evaluation [27] at 220 points (22 alpha energies, 0.4–12.4 MeV; 10 proton recoil angles), the parameterized cross section has a median ratio of 1.55 to the evaluation, with only 33% of points within a factor of two (range 0.003–12.3); at 0.4 MeV, where the evaluation is Coulomb-like (0.92–0.99 of Rutherford), the parameterization reaches 6.2 times Rutherford. We therefore also compute F with the evaluated cross section, interpolating ln(σ/σ_Rutherford) bilinearly in energy and angle and taking F = 1 (Rutherford) outside the tabulated range. At T_p = 180 keV and proton energies of 0.3, 0.6, 1.0, and 2.0 MeV, F = 2.78, 5.37, 13.8, and 41.3 from the parameterization and 1.30, 1.24, 1.51, and 6.75 from the evaluation. The SigmaCalc values used here were read from the published plots; this reading, and the interpolation across the 30°–60° gap, are the main uncertainties of the evaluated F.

## Appendix C: Fokker–Planck operator verification

Table 7 summarizes the verification of the operator of Sec. II.E at the operating point of Table 3.

---

## References

1. S. V. Putvinski, D. D. Ryutov, and P. N. Yushmanov, *Nucl. Fusion* **59**, 076018 (2019).
2. R. M. Magee, K. Ogawa, T. Tajima, I. Allfrey, H. Gota, P. McCarroll, S. Ohdachi, M. Isobe, S. Kamio, V. Klumper, H. Nuga, M. Shoji, S. Ziaei, M. W. Binderbauer, and M. Osakabe, *Nat. Commun.* **14**, 955 (2023).
3. A. Tentori and F. Belloni, *Nucl. Fusion* **63**, 086001 (2023).
4. H.-Y. Wang, Y.-Q. Li, Q. Wu, and Z.-F. Cui, *Nucl. Fusion* **67**, 016026 (2027).
5. W. M. Nevins and R. Swain, *Nucl. Fusion* **40**, 865 (2000).
6. M. H. Sikora and H. R. Weller, *J. Fusion Energy* **35**, 538 (2016).
7. D. Mazzucconi, E. S. Bellotti, D. Vavassori, D. Dellasega, S. Agosteo, M. Passoni, A. Pola, and D. Bortot, *Eur. Phys. J. A* **61**, 114 (2025).
8. F. Belloni, *Plasma Phys. Control. Fusion* **63**, 055020 (2021).
9. I. E. Ochs, E. J. Kolmes, M. E. Mlodik, T. Rubin, and N. J. Fisch, *Phys. Rev. E* **106**, 055215 (2022).
10. E. J. Kolmes, I. E. Ochs, and N. J. Fisch, *Phys. Plasmas* **29**, 110701 (2022).
11. A. Yu. Chirkov and K. D. Kazakov, *Plasma* **6**, 379 (2023).
12. S. Liu, D. Wu, B. Liu, Y.-K. M. Peng, J. Dong, T. Liang, H. Huang, and Z.-M. Sheng, *Phys. Plasmas* **32**, 012101 (2025).
13. I. E. Ochs, E. J. Kolmes, and N. J. Fisch, *Phys. Plasmas* **32**, 052506 (2025).
14. S. D. Baalrud, *Phys. Plasmas* **32**, 102709 (2025).
15. I. E. Ochs, E. J. Kolmes, A. S. Glasser, and N. J. Fisch, *Phys. Plasmas* **33**, 012703 (2026).
16. I. Morozov, T. A. Mehlhorn, E. Ghorbanpour, M. Borscz, M. Tabak, A. Fuerbach, F. Ladouceur, and S. Pikuz, *Phys. Plasmas* **33**, 042705 (2026).
17. I. M. Ahmad, A. D. Husin, D. T. Tai, N. Tamam, A. Sulieman, and S. Yani, *Front. Nucl. Eng.* **5**, 1714531 (2026).
18. T. H. Rider, *Phys. Plasmas* **2**, 1853 (1995); **4**, 1039 (1997).
19. Our NS reactivity values are obtained by direct S-factor integration through the common integrator. The widely-cited NS-2000 *analytic* reactivity fit (Bosch–Hale/Peres form) is stated valid only to ~500 keV and plateaus beyond; evaluating it gives ⟨σv⟩ = 3.385×10⁻¹⁶ cm³/s at 300 keV, so that our NS S-factor integral lies **+3.9% (300 keV), +9.2% (500 keV), and +11.4% (600 keV)** above the analytic fit, the offset growing as the fit reaches its stated validity edge. Computing all three parameterizations through one integrator—rather than mixing an analytic fit with numerical integrals—is a deliberate choice for internal consistency; the cross-section coefficients were verified three independent ways against the published TB Table 1, and the analytic-fit offset is reproduced by the released code.
20. S. Stave, M. W. Ahmed, R. H. France, S. S. Henshaw, B. Müller, B. A. Perdue, R. M. Prior, M. C. Spraker, and H. R. Weller, *Phys. Lett. B* **696**, 26 (2011).
21. R. Svensson, *Astrophys. J.* **258**, 335 (1982).
22. J. D. Huba, *NRL Plasma Formulary* (Naval Research Laboratory, Washington, DC).
23. H. Xie, *Plasma Phys. Control. Fusion* **66**, 125005 (2024).
24. S. I. Braginskii, in *Reviews of Plasma Physics*, edited by M. A. Leontovich (Consultants Bureau, New York, 1965), Vol. 1, p. 205.
25. T. H. Stix, *Plasma Phys.* **14**, 367 (1972).
26. L. S. Shapley, in *Contributions to the Theory of Games II*, edited by H. W. Kuhn and A. W. Tucker, Annals of Mathematics Studies Vol. 28 (Princeton University Press, Princeton, NJ, 1953), pp. 307–317.
27. A. F. Gurbich, *Nucl. Instrum. Methods Phys. Res. B* **371**, 27 (2016).
28. I. M. Sobol′, *Math. Comput. Simul.* **55**, 271 (2001).
29. A. Saltelli, P. Annoni, I. Azzini, F. Campolongo, M. Ratto, and S. Tarantola, *Comput. Phys. Commun.* **181**, 259 (2010).

---

## Tables

### Table 1 — Maxwellian reactivity ⟨σv⟩(T) (10⁻¹⁶ cm³/s), identical integrator

| T (keV) | TB 2023 | Wang 2027 | NS 2000 | TB/Wang | TB/NS |
|---:|---:|---:|---:|---:|---:|
| 100 | 0.704 | 0.628 | 0.630 | 1.121 | 1.117 |
| 200 | 2.948 | 2.476 | 2.471 | 1.190 | 1.193 |
| 300 | 4.374 | 3.628 | 3.516 | 1.206 | 1.244 |
| 400 | 5.132 | 4.274 | 3.941 | 1.201 | 1.302 |
| 500 | 5.604 | 4.724 | 4.084 | 1.186 | 1.372 |
| 600 | 5.957 | 5.109 | 4.105 | 1.166 | 1.451 |

(CM-frame energy; E_G = 22.589 MeV; bare-amplitude Breit–Wigner S-factor; trapezoidal integration from 0.5 keV to 9.76 MeV on 10 499 nodes (σ_NS = 0 above its 3.5 MeV validity bound); extending the upper limit to 15 MeV, quadrupling the nodes, or adaptive quadrature changes ⟨σv⟩(300 keV) by ≤1.1×10⁻⁶ relative. Numerical σ(E) in Table 6; full 100–600 keV table at 50-keV resolution in the released CSV.)

### Table 2 — Thermal margin ledger: peak Maxwellian P_F/P_B

| Configuration | P_B | lnΛ | R(x) | α→e | f_B | TB | Wang | NS |
|---|---|---|---|---|---|---:|---:|---:|
| Ref. [4], Fig. 9 (as published) | Rider | n.s. | no | 5% | 1/6 | — | 1.096 | — |
| Ref. [4], Eqs. 8–13 (re-implemented) | Rider | NRL | no | 5% | 1/6 | 1.018 | 0.847 | 0.815 |
| … with lnΛ = 12 | Rider | 12 | no | 5% | 1/6 | — | 0.983 | — |
| … with lnΛ = 10 | Rider | 10 | no | 5% | 1/6 | — | 1.040 | — |
| … with lnΛ = 8 | Rider | 8 | no | 5% | 1/6 | — | 1.115 | — |
| … with exchange × 0.5 | Rider | NRL | no | 5% | 1/6 | — | 1.049 | — |
| **This work (standard balance)** | NRL+Sv. | NRL | yes | Stix | opt. | **0.967** | **0.805** | **0.779** |
| … with lnΛ = 15 | NRL+Sv. | 15 | yes | Stix | opt. | — | 0.873 | — |
| … with lnΛ = 17 | NRL+Sv. | 17 | yes | Stix | opt. | — | 0.841 | — |
| … with lnΛ = 20 | NRL+Sv. | 20 | yes | Stix | opt. | — | 0.802 | — |
| … with exchange × 0.5 | NRL+Sv. | NRL | yes | Stix | opt. | 1.191 | 0.995 | 0.952 |
| … 0.6 MeV resonance −10% | NRL+Sv. | NRL | yes | Stix | opt. | — | 0.773 | — |
| … 0.6 MeV resonance +10% | NRL+Sv. | NRL | yes | Stix | opt. | — | 0.838 | — |
| … without the 4.7 MeV resonance | NRL+Sv. | NRL | yes | Stix | opt. | — | 0.805 | — |
| … with α→e fixed at 5% | NRL+Sv. | NRL | yes | 5% | opt. | 0.975 | 0.811 | 0.785 |

(Exchange: Braginskii rate unless stated. n_i = 10¹⁴ cm⁻³; peaks over T_i and, where "opt.", over f_B. NRL+Sv.: NRL classical bremsstrahlung with the Svensson relativistic correction; NRL lnΛ ≈ 19.7 at the standard optimum; Stix: classical slowing-down partition; n.s.: not stated. Standard-balance optima: T_i = 323, 324, 289 keV, f_B ≈ 0.13, T_e/T_i = 0.51, 0.51, 0.53 for TB, Wang, NS. 5%: fixed alpha-to-electron fraction of Ref. [4]. Published value read from the figure at 5× resolution, ±0.005.)

### Table 3 — Kinetic enhancement decomposition (Wang, T_i = 180 keV, T_e = 111 keV)

| Stage | enh_app | T_eff (keV) | enh (shape only) |
|---|---:|---:|---:|
| Thermal FP (no alpha) | 0.895 | 168 | 1.009 |
| + Coulomb (Putvinski) drive | 1.157 | 195 | 1.021 |
| + nuclear factor, phase-shift | 1.752 | 347 | 0.873 |
| + nuclear factor, SigmaCalc | 1.221 | 204 | 1.015 |

(f_B = 0.15, n_α/n_e = 0.05, F_scale = 1, self-consistent T_e. enh_app ≡ P_F[f_p]/P_F[f_M(T_i)]; T_eff: mean-energy temperature of f_p; enh ≡ P_F[f_p]/P_F[f_M(T_eff)]. Each nuclear-factor row adds one factor to the Coulomb stage. Full Rosenbluth alpha coefficients change enh by ≤0.23%.)

### Table 4 — Net-power levers: ranges and Sobol′ indices (Wang, strict accounting, Z_imp = 6)

| Lever | Symbol | Range | S_i | S_T,i | Rationale |
|---|---|---|---:|---:|---|
| Temperature ratio | T_e/T_i | 0.30–1.00 | 0.550 | 0.811 | Below the self-consistent value (0.38–0.66 over T_i = 150–600 keV) up to full thermalization; sub-self-consistent values are charged via P_relax. |
| Ion temperature | T_i | 150–600 keV | 0.134 | 0.353 | Reactivity-relevant window. |
| Boron fraction | f_B | 0.05–0.30 | 0.031 | 0.105 | Brackets the optimal fraction (~0.13). |
| Synchrotron loss | ξ_sync | 0–0.30 | 0.006 | 0.007 | Fraction of bremsstrahlung; 0 (fully reabsorbed) to 0.30. |
| Drive efficiency | η_drive | 0.30–0.80 | 0.004 | 0.007 | Practical-to-optimistic RF/wave-drive efficiency. |
| Channeling efficiency | η_ch | 0–0.5 | 0.001 | 0.006 | Zero to the idealized-theory ceiling [9]. |
| Tail fraction | f_tail | 0.10–0.60 | 0.000 | 0.001 | Channeled power feeding the reactive tail; upper end optimistic. |
| Ash fraction | n_α/n_e | 0.001–0.05 | 0.000 | 0.001 | Active ash removal to accumulation. |
| Impurity fraction | f_imp | 0–0.02 | 0.000 | 0.000 | Clean plasma to few-percent wall contamination. |
| Impurity charge | Z_imp | {6, 26} | — | — | Carbon and iron (discrete scenario). |

(Ranges are the Sobol′ bounds of `scripts/alpha_channeling_montecarlo.py`. Indices from N(d + 2) ≈ 3.6×10⁵ evaluations; 95% bootstrap half-widths ≤ 0.035 for S_i and ≤ 0.03 for S_T,i. n_i is not a lever because P_net/P_brems is density-independent except through lnΛ.)

### Table 5 — Multi-regime summary (Wang cross section, strict accounting)

| Regime | Quantity | Result | Threshold |
|---|---|---|---|
| Thermal | peak P_F/P_B | 0.805 (TB 0.967; NS 0.779) | below |
| Kinetic | peak P_F/P_B, same mean energy | ≤ 0.823 (Coulomb drive); 0.811 at p = 0.05 with SigmaCalc F | below |
| Combinatorial | positive samples / 4.19×10⁶ | 0 (sample max −0.285; global max −0.211) | none |
| Transient | cycle gain G | ≤ 0.017 (τ_E ≤ 1 s); ≤ 0.267 (τ_E = 100 s) | ≪ 1 |
| Spatial 1-D | P_transport / P_fus (realistic χ) | ~20× – ~10⁴× | ≫ 1 |

### Table 6 — Fusion cross section σ(E) (mb) at selected CM energies

| E (keV) | TB 2023 | Wang 2027 | NS 2000 |
|---:|---:|---:|---:|
| 100 | 0.696 | 0.687 | 0.687 |
| 150 | 67.3 | 67.1 | 67.1 |
| 200 | 32.4 | 31.6 | 31.6 |
| 300 | 171.2 | 165.0 | 165.0 |
| 400 | 470.7 | 449.9 | 449.9 |
| 500 | 1050 | 901.8 | 901.7 |
| 550 | 1296 | 1057 | 1113 |
| 600 | 1413 | 1097 | 1192 |
| 650 | 1278 | 973.6 | 931.2 |
| 700 | 943.9 | 652.3 | 620.0 |
| 800 | 453.3 | 353.1 | 340.3 |
| 1000 | 296.4 | 225.9 | 240.0 |
| 1500 | 291.8 | 329.3 | 140.3 |
| 2000 | 289.5 | 254.8 | 127.0 |
| 3000 | 480.1 | 378.0 | 171.2 |
| 4000 | 174.1 | 356.3 | 0 |
| 4700 | 67.1 | 542.9 | 0 |
| 5000 | 51.7 | 163.9 | 0 |

(Same S-factor functions as the reactivity integrator; NS is zero above its 3.5 MeV validity bound. Full values with S(E) in `figures/sigma_E_table.csv`.)

### Table 7 — Fokker–Planck operator verification (Wang, T_i = 180 keV, T_e = 111 keV)

| Test | Result |
|---|---|
| Maxwell preservation, ‖L f_M‖/‖·|L| f_M‖, N = 150–1200 | ≤ 1.1×10⁻¹⁶ (half-point); 4×10⁻¹⁰–4×10⁻⁶ (linear average) |
| Particle conservation residual (non-Maxwellian test functions) | ≤ 2.1×10⁻¹² |
| Relaxation of a non-Maxwellian f to the field Maxwellian (implicit time stepping) | L1 difference 4×10⁻⁹ after 100 collision times; mean energy within 2×10⁻⁸ |
| Proton grid N = 150, 600, 1200 (production 300) | shape enh ≤ 1.3×10⁻⁴; apparent enh ≤ 2.2×10⁻³ |
| Lower cutoff v_min = 0.02 v_th (production 0.05) | ≤ 4.5×10⁻⁴; ≤ 1.4×10⁻³ |
| Upper cutoff v_max = 6, 7 v_th (production 5) | ≤ 4.1×10⁻⁴; ≤ 9.2×10⁻⁴ |
| Upper cutoff v_max = 4 v_th | ≤ 2.8×10⁻⁵ (stages 1–2), 1.5×10⁻² (stage 3); ≤ 6.3×10⁻⁵, 3.3×10⁻² |
| Alpha grid × 0.5, × 2 | ≤ 5.4×10⁻⁴; ≤ 3.1×10⁻³ |
| Combined finest grid (N = 1200, 0.02–7 v_th, 400 alpha nodes) | ≤ 2.5×10⁻⁴; ≤ 3.4×10⁻⁴ |
| Fokker–Planck lnΛ = 15, 20, and the NRL ion–ion value 24.1 (production 17) | ≤ 2.1×10⁻⁴; ≤ 1.5×10⁻³ |

(Relative changes of the shape-only and apparent enhancements of Table 3, all three stages, phase-shift nuclear factor. `scripts/fp_convergence.py`, `figures/fp_convergence.csv`.)

---

## Figure captions

**Figure 1.** p-11B fusion cross section σ(E) (a) and Maxwellian reactivity ⟨σv⟩(T) (b) for the Tentori–Belloni 2023, Wang 2027, and Nevins–Swain 2000 parameterizations, all evaluated through the identical reactivity integrator. At 300 keV the reactivities are 4.37, 3.63, and 3.52×10⁻¹⁶ cm³/s.

**Figure 2.** Thermal margin ledger. (a) Peak Maxwellian P_fus/P_brems for the three cross sections: as published in Ref. [4] (open circle, Wang cross section), Wang's Eqs. 8–13 re-implemented with the NRL Coulomb logarithm, and the standard electron balance of this work (bar: ±10% strength of the 0.6 MeV resonance). (b) Shapley attribution of the change from Wang's equations to the standard balance (Wang cross section). (c) Peak ratio versus the electron–ion exchange rate relative to Braginskii; the band spans Coulomb logarithms 15–19.7.

**Figure 3.** Kinetic peak P_fus/P_brems versus p = (n_α/n_e)·F_scale (T_i = 140–420 keV, f_B = 0.15), with the nuclear factor from the phase-shift parameterization (solid) and from SigmaCalc (dashed). (a) Shape-only enhancement, against a Maxwellian of the same mean energy; (b) apparent enhancement, against the Maxwellian at T_i. Dotted lines: Maxwellian peaks on the same grid; squares: Coulomb drive only at n_α/n_e = 0.05; gray dashed line: P_fus = P_brems. The peak depends on p alone (Sec. III.D).

**Figure 4.** Net-power budget. (a) Distribution of P_net/P_brems over 4.19×10⁶ Sobol′ samples for the two cross sections and the two recirculation variants (dashed: break-even). (b) First-order and total Sobol′ indices of P_net/P_brems (strict accounting, Z_imp = 6) with 95% bootstrap intervals.

**Figure 5.** Time-dependent two-temperature model. Top: T_i(t), T_e(t) and P_fus(t), P_brems(t) for representative pulses, showing the transient T_e < T_i window (instantaneous P_fus/P_brems up to 2.76). Bottom: cycle-integrated gain G over the (T_{i,0}, τ_E) plane; G < 0.27 everywhere, including τ_E = 100 s.

**Figure 6.** One-dimensional radial model. Top: hot-core/cold-edge profiles and the conductive power crossing each radius versus the cumulative fusion power (transport exceeds fusion by ~10⁴× at Bohm, B = 10 T). Bottom: P_net/∫P_brems and log₁₀(P_transport/∫P_fus) over the (T_{i,core}, B) plane for Bohm and gyro-Bohm diffusivity.
