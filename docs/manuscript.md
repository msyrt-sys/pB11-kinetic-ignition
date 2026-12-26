---
title: Ignition margin and gain limit of thermal proton–boron-11 plasmas with self-consistent alpha particles
author:
- |
  Mehmet Enes Süzek\
  Department of Internal Medicine, Faculty of Medicine, Afyonkarahisar Health Sciences University, 03200 Afyonkarahisar, Türkiye
abstract: |
  Published power balances of thermal proton–boron-11 plasmas disagree on whether the fusion power $`P_F`$ can exceed the bremsstrahlung power $`P_B`$. We compute the steady balance of a homogeneous plasma for three evaluated cross sections. For pure fuel at an ion density of $`10^{14}`$ cm<sup>−3</sup>, the largest $`P_F/P_B`$ is 0.967 (Tentori–Belloni), 0.805 (Wang *et al.*), and 0.779 (Nevins–Swain). The alpha particles that the reactions sustain, calculated from their kinetic equation, lower these values to 0.913, 0.767, and 0.747. A steady burn without external heating must also replace the thermal energy of exhausted particles, which requires $`P_F/P_B\approx1.4`$ with cold neutral fuel; the fusion power is too small by factors of 1.6–1.9. Without heat recovery, the gain (fusion over external heating power) at this density is at most about 2.6, 1.7, and 1.6, or 4.1, 2.2, and 2.1 if the fuel enters ionized, even with perfect confinement and immediate removal of thermalized alphas. Protons scattered by alphas do not close the gap: in a nonlinear Fokker–Planck calculation with nuclear scattering, they change $`P_F`$ by less than 1% at fixed mean proton energy. Published ratios of 1.01–1.09 are reproduced to within 5% (two below unity) with their stated assumptions, such as a constant Coulomb logarithm, little or no alpha heating of the electrons, or a fusion power raised by 10% for nonthermal protons. With our Coulomb logarithm, the equations printed by Wang *et al.* give 0.847; their published 1.095 is consistent with a constant electron-to-ion temperature ratio.
---

*Keywords:* proton–boron-11 fusion; ignition; bremsstrahlung; alpha particles; ion–electron energy exchange; Fokker–Planck equation

# I. Introduction

The reaction p $`+`$ <sup>11</sup>B $`\to3\alpha`$ releases 8.68 MeV in charged particles and consumes stable, abundant nuclei. Its cross section has its main maximum near 0.6 MeV in the center-of-mass frame, so that a thermal plasma must reach ion temperatures $`T_i`$ of about 300 keV. At the electron temperatures that accompany such ions, and because of the high charge of boron, the bremsstrahlung power density $`P_B`$ is comparable with the fusion power density $`P_F`$.<sup>1–3</sup> Whether a thermal plasma could sustain its own burn therefore depends on whether $`P_F/P_B`$ exceeds unity, and by how much. An early study of magnetic confinement was pessimistic because of the synchrotron radiation,<sup>4</sup> and a later review of the confinement requirements concluded that bremsstrahlung prevents ignition and drew attention to the accumulation of thermalized alphas (ash).<sup>5</sup> The question has gained interest since fusion reactions of energetic protons with boron were measured in a magnetically confined plasma.<sup>6</sup>

Published values of this ratio disagree. For Maxwellian ions, Rider found 0.53 with a Coulomb logarithm of 20,<sup>1</sup> Chirkov and Kazakov 0.79–1.02 for several assumptions about confinement and cross section,<sup>7</sup> Liu *et al.* 1.09,<sup>8</sup> and Wang *et al.*, with a new evaluation of the cross section, 1.095.<sup>9</sup> Putvinski *et al.* obtained 1.03 near 300 keV after a nonthermal proton distribution had raised the fusion power by about 10%,<sup>3</sup> and Ochs *et al.*, who represented this increase by a fitted factor, also obtained 1.03.<sup>10</sup> The conclusions differ as well. Putvinski *et al.* regard ignition as marginal but operation at high gain as possible,<sup>3</sup> Moustaizis *et al.* predict a self-sustained burn at magnetic-fusion density as a result of alpha heating and a related avalanche effect,<sup>11</sup> and Wang *et al.* conclude that bremsstrahlung does not preclude p–<sup>11</sup>B fusion,<sup>9</sup> whereas studies of inertial and dense-pinch plasmas reach more pessimistic conclusions.<sup>12–14</sup>

These values do not settle the question, for three reasons. First, they combine different cross sections with different Coulomb logarithms, radiation formulas, alpha-heating assumptions, and fuel mixtures. Second, most of them refer to fuel without alpha particles. A burning plasma contains at least the alphas that are slowing down in it, and these alphas and their electrons increase the bremsstrahlung. Moreover, $`P_F=P_B`$ is not the condition of a steady burn: the alphas must be exhausted, and they carry thermal energy out of the plasma.<sup>10</sup> Third, the increase of the fusion power by the fusion alphas is uncertain. A Fokker–Planck calculation of 1973 with the cross sections of that time gave 5–15%<sup>15</sup> (as quoted in Ref. 16), Putvinski *et al.* obtained about 10%,<sup>3</sup> and later studies adopted this value as a multiplier.<sup>10,13</sup>

In this paper, we compute the power balance with the same plasma model for three evaluations of the cross section. We add the alpha population that the reactions sustain, obtained from its kinetic equation, and the energy carried by the exhaust. This yields a limit on the gain $`P_F/P_{\mathrm{ext}}`$, where $`P_{\mathrm{ext}}`$ is the external heating power. We recalculate the published ratios from 0.79 to 1.095 with their stated assumptions and identify the assumptions that raise them. We recompute the increase of the fusion power by nonthermal protons with a nonlinear Fokker–Planck equation that keeps the mean proton energy fixed. Finally, we estimate how much heat would have to be recovered from the electrons and how pulsed operation and a nonuniform temperature affect the balance.

Parts of this analysis have precedents. The role of the Coulomb logarithm was shown in Refs. 1, 8, and 17. Rider<sup>1</sup> found for D–T, D–D, and D–<sup>3</sup>He plasmas that the reactivity depends mainly on the mean ion energy and only weakly on the shape of the distribution, and Kong *et al.*<sup>18</sup> and Liu *et al.*<sup>19</sup> compared proton distributions of equal mean energy for p–<sup>11</sup>B. Chirkov and Kazakov<sup>7</sup> estimated the density of the alphas that are slowing down, and Ochs *et al.*<sup>20</sup> calculated that of thermalized alphas for an imposed confinement time. The thermal energy carried away by the alphas was included in Refs. 10 and 20, and the breakeven condition of a power plant whose plasma is heated externally was given in Refs. 20 and 21. Vovkivsky and Chirkov<sup>22</sup> studied an externally driven burn with fuel supply and reported gains of about 5 near $`n_p\tau=10^{15}`$ cm<sup>−3</sup> s, where $`n_p`$ is the proton density and $`\tau`$ the confinement time; in that work, a relative drift of protons and boron can triple the gain. Here we obtain the alpha distribution from its kinetic equation together with the electron balance and add the energy of the exhausted electrons. To our knowledge, an upper limit on the gain of a steady thermal burn that includes the energy of both the exhausted alphas and the electrons has not been given, and the increase of the fusion power by the fusion alphas has not been tested with a nonlinear collision operator and present cross sections at fixed mean proton energy.

The main results hold for steady, homogeneous, optically thin plasmas with isotropic distributions and without synchrotron losses. Plasmas in which external power sustains a population of fast protons or a relative drift of protons and boron,<sup>22</sup> or in which waves transfer the alpha energy to protons,<sup>10,23</sup> are outside this scope.

# II. Model

## A. Cross sections and reactivity

We use three parameterizations of the cross section $`\sigma`$ as a function of the center-of-mass energy $`E`$: those of Tentori and Belloni (TB),<sup>24</sup> Wang *et al.*,<sup>9</sup> and Nevins and Swain (NS).<sup>25</sup> Below 3.5 MeV, TB fits the data of Sikora and Weller<sup>26</sup> to within about 10%; these data were used in Refs. 3 and 10. Wang *et al.* adopted later measurements<sup>27</sup> instead; their cross section is 14–31% smaller than TB between 0.5 and 1.2 MeV. All three have the form $`\sigma=[S(E)/E]\exp[-(E_G/E)^{1/2}]`$ with the astrophysical factor $`S(E)`$ and the Gamow energy $`E_G=22.59`$ MeV, include the narrow resonance at 148 keV, and are integrated in the same way to give the Maxwellian reactivity
``` math
\begin{equation}
\langle\sigma v\rangle=\left(\frac{8}{\pi\mu}\right)^{1/2} T_i^{-3/2}\int_0^\infty E\,\sigma(E)\,e^{-E/T_i}\,dE ,\qquad(1)
\end{equation}
```
where $`\mu`$ is the reduced mass and temperatures are in energy units. The integration extends to 9.76 MeV for TB and Wang *et al.* and to 3.5 MeV, the end of its range, for NS.

Figure 1 and Table I show the results. Between 80 and 500 keV, the TB integral agrees with the analytic fit of Ref. 24 within 0.5%. The NS integral exceeds the analytic reactivity fit of Ref. 25 by 3.7% at 300 keV and by 9% at 500 keV, the upper end of the range of this fit; we use the integral, so that our ratios TB/NS are smaller than those given in Ref. 24. At 300 keV, about 80% of the reactions occur between 0.4 and 1.0 MeV, that is, in the main resonance. Its maximum is 1.41 b (TB), 1.10 b (Wang *et al.*), and 1.20 b (NS). A recent measurement gives a still lower value of about 0.7 b.<sup>28,29</sup> The strength of this resonance is therefore the dominant nuclear uncertainty.

<img src="../figures/fig1_cross_sections.png" alt="image" />

FIG. 1. (a) Cross section of the p–<sup>11</sup>B fusion reaction as a function of the center-of-mass energy and (b) its Maxwellian reactivity, for the parameterizations of Tentori and Belloni (TB), Wang *et al.*, and Nevins and Swain (NS).

TABLE I. Maxwellian reactivity in $`10^{-16}`$ cm<sup>3</sup> s<sup>−1</sup> for the cross sections of Tentori and Belloni (TB), Wang *et al.*, and Nevins and Swain (NS), and ratios.

| $`T_i`$ (keV) |  TB   | Wang  |  NS   | TB/Wang | TB/NS |
|:-------------:|:-----:|:-----:|:-----:|:-------:|:-----:|
|      100      | 0.703 | 0.628 | 0.630 |  1.12   | 1.12  |
|      200      | 2.948 | 2.476 | 2.471 |  1.19   | 1.19  |
|      300      | 4.374 | 3.628 | 3.516 |  1.21   | 1.24  |
|      400      | 5.132 | 4.274 | 3.941 |  1.20   | 1.30  |
|      500      | 5.604 | 4.724 | 4.084 |  1.19   | 1.37  |
|      600      | 5.957 | 5.109 | 4.105 |  1.17   | 1.45  |

## B. Pure fuel

The plasma has the fuel-ion density $`n_i=n_p+n_B`$, the boron fraction $`f_B=n_B/n_i`$, a common ion temperature $`T_i`$, and the electron temperature $`T_e`$. All ions are fully ionized, so that the electron density is $`n_e=n_p+5n_B`$ and the effective charge is $`Z_\mathrm{eff}=(n_p+25n_B)/n_e`$. The fusion power density is $`P_F=n_pn_B\langle\sigma v\rangle Q`$ with the reaction energy $`Q=8.682`$ MeV. For the bremsstrahlung we use the formula of Ref. 30 with the relativistic corrections of Svensson,<sup>31</sup> as in Ref. 3,
``` math
\begin{equation}
\begin{split}
P_B={}&5.34\times10^{-31}\,n_e^2T_e^{1/2}\bigl[Z_\mathrm{eff}(1+1.78x^{1.34})\\
&+2.12x(1+1.1x+x^2-1.25x^{2.5})\bigr],\qquad(2)\end{split}
\end{equation}
```
where $`x=T_e/m_ec^2`$, $`P_B`$ is in W cm<sup>−3</sup>, $`n_e`$ in cm<sup>−3</sup>, and $`T_e`$ in keV. The last term in the brackets describes electron–electron bremsstrahlung.

The ions heat the electrons by collisions; the power density of this ion–electron exchange is<sup>3,30,32</sup>
``` math
\begin{equation}
\begin{split}
P_{ie}&=\sum_j\frac{3m_e}{m_j}\frac{n_e}{\tau_{ej}}\,(T_i-T_e)\,R(x),\\
\frac1{\tau_{ej}}&=\frac{4\sqrt{2\pi}\,n_jZ_j^2e^4\ln\Lambda}{3m_e^{1/2}T_e^{3/2}},\\
R(x)&=\left(\frac{\pi x}{2}\right)^{1/2}\frac{1+2x+2x^2}{e^{1/x}K_2(1/x)},\qquad(3)\end{split}
\end{equation}
```
in Gaussian units, where the sum runs over protons and boron, $`R`$ is a relativistic correction, and $`K_n`$ are modified Bessel functions of the second kind. At $`T_e=165`$ keV, $`R=1.10`$. The Coulomb logarithm is $`\ln\Lambda=24-\ln(n_e^{1/2}/T_e)`$ with $`T_e`$ in eV;<sup>30</sup> at the maximum of $`P_F/P_B`$ it is 19.7 for $`n_i=10^{14}`$ cm<sup>−3</sup> and 15.0 for $`10^{18}`$ cm<sup>−3</sup>.

For pure fuel, we neglect the density of the alphas but not their heating of the electrons, which receive the fraction
``` math
\begin{equation}
\begin{split}
f_{\alpha e}&=1-\frac{E_c}{E_0}\int_0^{E_0/E_c} \frac{dy}{1+y^{3/2}},\\
E_c&=59.2\,T_e\Bigl(\sum_j\frac{n_jZ_j^2m_u}{n_em_j}\Bigr)^{2/3}\qquad(4)\end{split}
\end{equation}
```
of the birth energy $`E_0=Q/3`$, where $`E_c`$ is the critical energy, at which an alpha loses equal power to the ions and to the electrons, and $`m_u`$ is the atomic mass unit.<sup>33</sup> The electron temperature follows from the electron power balance
``` math
\begin{equation}
P_{ie}+f_{\alpha e}P_F=P_B .\qquad(5)
\end{equation}
```
We maximize the ignition margin $`M=P_F/P_B`$ over $`T_i`$ and $`f_B`$. In an ignited plasma without other losses, the ions give to the electrons what they receive from the alphas, $`P_{ie}=(1-f_{\alpha e})P_F`$, and Eq. (5) becomes $`P_F=P_B`$. Any further loss makes ignition more difficult: energy losses of the ions must be covered in addition to $`P_{ie}`$, and energy losses of the electrons lower $`T_e`$ and thereby increase $`P_{ie}`$. Hence $`M\ge1`$, with $`M`$ evaluated at the $`T_e`$ of Eq. (5), is necessary for ignition, that is, for a burn without external heating.

## C. Fusion alphas and steady burn

The alphas have the density $`n_\alpha`$ and an isotropic velocity distribution $`f_\alpha(v)`$, with $`\int f_\alpha\,d^3v=n_\alpha`$, that satisfies the steady kinetic equation
``` math
\begin{equation}
\frac1{v^2}\frac{d}{dv}\left[v^2\left(D_\alpha\frac{df_\alpha}{dv}+A_\alpha f_\alpha\right)\right]+\frac{3P_F}{Q}\,s(v)=0 .\qquad(6)
\end{equation}
```
The diffusion coefficient $`D_\alpha`$ and the drag $`A_\alpha`$ (positive when it slows the alphas down) describe collisions with Maxwellian electrons at $`T_e`$, including the factor $`R`$, and with Maxwellian protons and boron at $`T_i`$. We add the nuclear part of elastic scattering on protons (Appendix A) to the exact coefficients for Maxwellian field particles (Appendix B). Collisions with electrons have the $`\ln\Lambda`$ of Sec. II B. For collisions between ions, $`\ln\Lambda=\ln(\lambda_D/b)`$, where $`\lambda_D`$ is the Debye length of the fuel ions and their electrons. The length $`b`$ is the larger of $`Z_1Z_2e^2/\mu u^2`$ and $`\hbar/2\mu u`$, where $`Z_1`$ and $`Z_2`$ are the charge numbers, $`\mu`$ is the reduced mass, and $`u^2=\langle v_1^2\rangle+\langle v_2^2\rangle`$ is the mean square relative speed of the two species; for the alphas, $`\langle v^2\rangle`$ is that of an energy of 2 MeV.

The source $`s(v)`$ is normalized to one alpha, $`\int s\,d^3v=1`$. In the frame of the reacting pair, the three alphas share $`Q+\overline{E}`$, where $`\overline{E}`$ is the mean center-of-mass energy of the reacting pairs, calculated for each $`T_i`$ and cross section (0.58–0.67 MeV at the maxima found below for $`n_i=10^{14}`$ cm<sup>−3</sup>). We adopt the common two-group approximation of the measured spectrum, two alphas near 4 MeV and one near 1 MeV,<sup>34,35</sup> and place the groups at 4/9 and 1/9 of $`Q+\overline{E}`$ with assumed standard deviations of 350 and 550 keV. These widths and the thermal motion of the center of mass of the pair at the temperature $`T_i`$ are represented by an isotropic Gaussian spread of the velocities. For a group of energy $`E_g`$ and standard deviation $`\delta E`$, its variance in each direction is $`[\frac13T_i+(\delta E)^2/2E_g]/m_\alpha`$, and the central speed is chosen such that the mean energy is $`E_g+\frac12T_i`$. The three alphas thus carry $`Q+\overline{E}+\frac32T_i`$, as in Ref. 3; the last two terms are the kinetic energy that the reacting nuclei withdraw from the ions.

Alphas that have slowed down to the energy $`\frac32T_i`$ are regarded as ash and are removed, that is, $`f_\alpha=0`$ at this energy; the 3–5% of the alphas that are born below it also count as ash. The remaining alphas contribute $`2n_\alpha`$ to $`n_e`$ and $`4n_\alpha`$ to $`n_eZ_\mathrm{eff}`$, and they heat the electrons with the power density $`P_{\alpha e}=4\pi m_\alpha\int v^3(D_e\,df_\alpha/dv+A_ef_\alpha)\,dv`$, where $`D_e`$ and $`A_e`$ are the electron parts of $`D_\alpha`$ and $`A_\alpha`$. This power replaces $`f_{\alpha e}P_F`$ in Eq. (5). Because ash is removed at once, $`n_\alpha`$ is the smallest alpha content of a plasma in which the alphas slow down to $`\frac32T_i`$.

In a steady burn, each reaction must be followed by the removal of three thermalized alphas and by the supply of new fuel. If the alphas leave with the mean thermal energy of the ions and the new fuel is cold and neutral, so that six electrons are replaced as well, this costs the power density
``` math
\begin{equation}
\begin{split}
P_x&=\frac{P_F}{Q}\left[\frac92T_i+6\overline{E}_e\right],\\
\overline{E}_e&=m_ec^2\left[3x+\frac{K_1(1/x)}{K_2(1/x)}-1\right],\qquad(7)\end{split}
\end{equation}
```
where $`\overline{E}_e`$ is the mean kinetic energy of the electrons. We assume that the outflowing particles transfer none of this energy to the incoming fuel. The alpha part of $`P_x`$ was given in Refs. 10 and 20; Ref. 10 estimated it as 15.5% of $`P_F`$ at 300 keV, noted that a thermonuclear burn cannot afford it, and pointed out that magnetic mirrors or alpha channeling could release the alphas at a lower energy. For cold neutral fuel, the electrons carry the larger part.

If the thermal energy density $`U=\frac32n_iT_i+n_e\overline{E}_e`$ of the fuel ions and electrons is lost, in addition to $`P_x`$, with the energy confinement time $`\tau_E`$, the total balance is
``` math
\begin{equation}
P_F+P_{\mathrm{ext}}=P_B+P_x+U/\tau_E.\qquad(8)
\end{equation}
```
The electron balance becomes $`P_{ie}+P_{\alpha e}=P_B+P_{xe}+U_e/\tau_E`$, where $`P_{xe}`$ and $`U_e`$ are the electron parts of $`P_x`$ and $`U`$. The external power is assumed to heat the ions, which is the most favorable case, because heating the electrons would raise $`T_e`$ and thereby $`P_B`$. With
``` math
\begin{equation}
M_x=\frac{P_F}{P_B+P_x+U/\tau_E},\qquad(9)
\end{equation}
```
the gain is
``` math
\begin{equation}
G=\frac{P_F}{P_{\mathrm{ext}}}=\frac{M_x}{1-M_x}.\qquad(10)
\end{equation}
```
A burn without external heating requires $`M_x=1`$. If $`M_x<1`$ for $`\tau_E\to\infty`$, no confinement time suffices for this way of refueling, and Eq. (10) with $`\tau_E\to\infty`$ gives the largest gain of a plasma whose ash is removed at once with the energy $`\frac32T_i`$ and whose electron temperature follows from the power balance. We refer to it as the gain limit. Different confinement times of ions and electrons or losses of fast alphas do not raise it: heat losses of the electrons lower $`T_e`$ and thereby increase $`P_{ie}`$, and lost fast alphas carry away more energy than their smaller density saves in radiation. For the steady burn, $`M_x`$ is maximized over $`T_i`$ and $`f_B`$. If the ash leaves with a finite confinement time $`\tau_{\mathrm{ash}}`$, its density is $`3(P_F/Q)\tau_{\mathrm{ash}}`$; we then include the ash in $`n_e`$, $`Z_\mathrm{eff}`$, and $`P_{ie}`$, but neither its ions nor its electrons in $`U`$, because their thermal energy is already contained in $`P_x`$. Collisions of the alphas above $`\frac32T_i`$ with the ash are neglected.

## D. Proton distribution at fixed mean energy

The fusion alphas give about half of the fusion power to the protons. To find out whether this changes the reaction rate, we solve for the isotropic proton distribution $`f(v)`$:
``` math
\begin{equation}
\begin{split}
\frac1{v^2}\frac{d}{dv}\left[v^2\left(D\frac{df}{dv}+Af\right)\right]+\mathcal B[f]-\nu_Ff\\&{}
+\frac{P_F}{Qn_p}f_M-\frac{\nu_H}{2v^2}\frac{d}{dv}(v^3f)=0 .
\qquad(11)\end{split}
\end{equation}
```
The coefficients $`D`$ and $`A`$ contain collisions with protons, boron, electrons, and the fusion alphas of Eq. (6) for the Maxwellian fusion rate. The proton part is calculated from $`f`$ itself, so that the equation is nonlinear. The term $`\mathcal B[f]`$ is a linear Boltzmann operator for nuclear elastic scattering on the alphas (Appendix A), and $`\nu_F(v)`$ is the fusion rate of a proton of speed $`v`$ in Maxwellian boron. The fourth term replaces the consumed protons with a Maxwellian $`f_M`$ at $`T_i`$. The last term stands for the external heating. It changes all speeds by the same factor, so that a Maxwellian remains a Maxwellian; its rate $`\nu_H`$ is chosen such that the mean proton energy stays at $`\frac32T_i`$.

The kinetic factor is
``` math
\begin{equation}
K=\frac{\int\nu_Ff\,d^3v}{\int\nu_Ff_M\,d^3v},\qquad(12)
\end{equation}
```
where $`f_M`$ has the same density and the same mean energy as $`f`$. The mean energy must be the same because the power that isotropic protons give to much faster electrons depends only on the mean proton energy. A change of $`f`$ therefore affects the balance almost only through the factor $`K`$ in $`P_F`$. A higher mean energy is equivalent to a higher $`T_i`$, over which $`M`$ is maximized. Unless stated otherwise, the power balances use $`K=1`$, and $`K`$ is calculated for $`n_i=10^{14}`$ cm<sup>−3</sup> and $`f_B=0.15`$ with the electrons of pure fuel, that is, with the $`T_e`$ of Eq. (5) and without the electrons that belong to the alphas.

## E. Published balances

For each published ratio, we first use the cross section, density, mixture, Coulomb logarithm, exchange and radiation formulas, and alpha heating stated in that work; what is not stated is taken from Sec. II B. TB represents the Sikora–Weller data. For Refs. 3, 8–10, and 19, we then replace the stated assumptions with those of Sec. II B, but keep the cross section and, except for Ref. 9, the mixture and the ion temperature. For Ref. 9, the effect of each replacement on $`\ln M`$ is averaged over all orders of replacement (Shapley value<sup>36</sup>), so that the contributions add up to the total change.

## F. Pulsed and nonuniform plasmas

Two simple models, evaluated with the cross sections of TB and Wang *et al.*, test whether a departure from the steady, uniform state helps. The pulsed model starts from $`n_i=10^{14}`$ cm<sup>−3</sup>, $`f_B=0.15`$, $`T_i(0)=200`$–800 keV, and $`T_e(0)=0.1T_i(0)`$. The thermal energies of the ions (including alphas) and electrons evolve as
``` math
\begin{equation}
\begin{split}
\dot U_i&=P_F-P_{\alpha e}-P_{ie}-U_i/\tau_E,\\
\dot U_e&=P_{\alpha e}+P_{ie}-P_B-U_e/\tau_E,\qquad(13)\end{split}
\end{equation}
```
with $`P_{\alpha e}=f_{\alpha e}P_F`$ from Eq. (4); the fuel burns up, and the alphas stay in the plasma. Unless stated otherwise, the pulse ends when $`T_i`$ has fallen to 80 keV. We evaluate the gain $`G_p`$, the ratio of the fusion energy to the initial thermal energy, and $`M_p`$, the ratio of the fusion energy to the energy lost by radiation and conduction.

The radial model prescribes the temperatures of a cylinder of radius $`a=1`$ m, $`T=T_a+(T_0-T_a)(1-r^2/a^2)^q`$ with $`q=1.5`$ or 1, where $`T_0`$ is the value on the axis ($`r=0`$) and $`T_a`$ the value at the edge. The ion temperatures are $`T_{i0}=200`$–600 keV and $`T_{ia}=0.3T_{i0}`$, and the electron temperatures are $`T_{e0}=0.4T_{i0}`$ and $`T_{ea}=0.9T_{ia}`$. The densities are uniform, $`n_i=10^{14}`$ cm<sup>−3</sup> with $`f_B=0.15`$ and $`n_\alpha=1.5\times10^{12}`$ cm<sup>−3</sup>. The heat diffusivity of ions and electrons is that of Bohm, $`\chi=c\overline{T}/16eB`$, or of gyro-Bohm scaling, $`\chi\rho_p/a`$, where $`\overline{T}`$ is the mean of $`T_i`$ and $`T_e`$, $`\rho_p=(2m_p\overline{T})^{1/2}c/eB`$ is the thermal proton gyroradius, and $`B=5`$–20 T. The conducted power is largest at a radius $`r_m`$. Outside $`r_m`$, part of it can cover the local excess of $`P_B`$ over $`P_F`$; in a steady state, at least the rest must leave through the surface. We compare this lower bound with the total fusion power; the prescribed profiles themselves conduct less to the surface and are therefore not steady solutions outside $`r_m`$.

## G. Numerical methods

Equations (6) and (11) are discretized with the scheme of Chang and Cooper<sup>37</sup> on 400 cells for alphas up to 14 MeV and on 300 cells for protons up to seven times $`(2T_i/m_p)^{1/2}`$; the cells are uniform in speed, and no particles cross the upper limits. Equation (11) is iterated until the absolute change of $`f`$ between two iterations, integrated over velocity, is less than $`10^{-9}n_p`$. Appendix B describes the numerical tests and three separately written programs. The code and all results are available.<sup>38</sup>

## H. Use of AI tools

AI tools were used for tasks that affect the results of this work. Claude Code (Anthropic; versions 2.1.181–2.1.358, models Claude Opus 4.8, Opus 5.5, and Opus 5.6, June to December 2026) was used to write, test, and run the simulation, analysis, and plotting code, to read data points from the figures of Refs. 3, 7, and 9, to search the literature, and to check bibliographic records; Claude Haiku 5.5 was used in the same application for some literature searches. The comparison of published balances within one common model was proposed by Claude Opus 5.5. The dependence of the gain limit on the energy at which the alphas leave was examined after a review of the draft with Codex (OpenAI; version 0.180.0-alpha.5.1, model gpt-6.3-astra). A first version of the code was written in May 2026 with Claude (Anthropic; version not recorded).

Of the three additional programs described in Appendix B, the first was written with Codex (OpenAI; version 0.142.3, model GPT-5.5, June and July 2026) from a written description of the physics and of the main results, without being given the main code; its Coulomb logarithm was later changed to that of Ref. 30 with Claude Code. The other two were written with Claude Code (Opus 5.6). The second is based on the text of this paper and was written before the main code was opened; two conventions were then taken from the main code. The third is based on the second program and on the text of this paper, from which all results for $`K`$ had been removed; the main code for this calculation was not opened, and two test cases were afterwards redefined to match ours.

The results are calculated by the released code, and all figures are drawn by the released scripts from computed or cited data. The author directed the work, approved the analysis plan, and takes full responsibility for the content.

# III. Results

## A. Pure fuel

<img src="../figures/fig2_margins.png" alt="image" />

FIG. 2. (a) Power ratios as functions of the ion temperature at $`n_i=10^{14}`$ cm<sup>−3</sup> and at the boron fraction of the respective maximum. (b) Maxima over $`T_i`$ and $`f_B`$ as functions of the ion density. Dashed lines, $`M`$ for pure fuel; solid lines, $`M`$ with the alphas that the reactions sustain; dotted lines, $`M_x`$ for a steady burn with cold neutral fuel, Eq. (9), with $`\tau_E\to\infty`$. A burn without external heating requires $`M_x=1`$ (horizontal line); $`M\ge1`$ is necessary but not sufficient.

TABLE II. Maximum of $`P_F/P_B`$ for pure fuel with the cross sections of Table I. Each row changes one assumption of the first row, which uses the model of Sec. II B with $`n_i=10^{14}`$ cm<sup>−3</sup>. $`P_{ie}`$ is the power that the ions give to the electrons, $`R`$ its relativistic correction, and $`f_{\alpha e}`$ the fraction of the alpha energy that heats the electrons.

| Assumption                            |  TB   | Wang  |  NS   |
|:--------------------------------------|:-----:|:-----:|:-----:|
| Reference                             | 0.967 | 0.805 | 0.779 |
| $`\ln\Lambda=15`$                     | 1.047 | 0.873 | 0.840 |
| $`\ln\Lambda=17`$                     | 1.009 | 0.841 | 0.811 |
| $`\ln\Lambda`$ of Ref. 39             | 0.963 | 0.802 | 0.776 |
| $`P_{ie}`$ reduced by 20%             | 1.033 | 0.861 | 0.830 |
| $`P_{ie}`$ reduced by 50%             | 1.190 | 0.995 | 0.952 |
| $`R=1`$                               | 0.994 | 0.828 | 0.799 |
| No alpha heating of electrons         | 0.990 | 0.821 | 0.794 |
| $`f_{\alpha e}=0.05`$                 | 0.974 | 0.810 | 0.785 |
| Radiation formula of Ref. 40          | 0.958 | 0.798 | 0.772 |
| Radiation formula of Ref. 2 (1997)    | 0.981 | 0.817 | 0.790 |
| Main resonance $`-10\%`$              | 0.926 | 0.772 | 0.745 |
| Main resonance $`+10\%`$              | 1.008 | 0.838 | 0.814 |
| Main resonance, 0.7 b at 0.6 MeV      | 0.761 | 0.687 | 0.637 |
| Cross section below 0.4 MeV $`+10\%`$ | 0.976 | 0.814 | 0.789 |
| $`n_i=10^{16}`$ cm<sup>−3</sup>       | 1.003 | 0.835 | 0.807 |
| $`n_i=10^{18}`$ cm<sup>−3</sup>       | 1.047 | 0.872 | 0.841 |
| $`n_i=10^{20}`$ cm<sup>−3</sup>       | 1.101 | 0.918 | 0.883 |
| $`n_i=10^{24}`$ cm<sup>−3</sup>       | 1.264 | 1.058 | 1.011 |

Figure 2(a) shows $`M`$ for pure fuel (dashed lines), and Table II lists its maxima. At $`n_i=10^{14}`$ cm<sup>−3</sup>, $`M`$ reaches 0.967 (TB), 0.805 (Wang *et al.*), and 0.779 (NS). The maxima lie at $`T_i=323`$, 324, and 289 keV, $`T_e=165`$, 165, and 154 keV, and $`f_B=0.13`$. None of the three cross sections allows ignition of pure fuel at this density. Ghorbanpour and Belloni likewise found that the dilute plasma of Ref. 3 does not ignite unless a suprathermal contribution is added to the reactivity.<sup>41</sup>

The maximum depends strongly on the treatment of the electrons. A Coulomb logarithm of 15 instead of 19.7 raises it by 8%, a reduction of the ion–electron exchange by 20% raises it by 7%, and neglect of the alpha heating of the electrons raises it by 2%. The radiation formulas of Ref. 40 and of the 1997 paper in Ref. 2 change it by $`-1\%`$ and $`+1.5\%`$. Equation (3) is a leading-logarithm result with a relative uncertainty of about $`1/\ln\Lambda\approx5\%`$, which corresponds to 1.5% in $`M`$; the logarithm of Brown, Preston, and Singleton,<sup>39</sup> which is larger by 0.27, lowers $`M`$ by 0.4%.

The uncertainty of the main resonance has a larger effect. Following Ref. 9, we change the cross section by 10% at 0.6 MeV and let the change decrease to zero at 0.4 and 0.8 MeV along cubic curves with zero slope at these three energies; this changes the maximum by 4%. Scaling the resonance in this way to 0.7 b at 0.6 MeV lowers it by 15–21%, about as much as the maxima of $`M`$ for the three cross sections differ (that of NS is 19% below that of TB). This change underestimates the effect of the measurement of Ref. 28, whose cross sections are smaller also outside the resonance. A cross section larger by 10% below 0.4 MeV raises the maximum by only 1%.

Because $`\ln\Lambda`$ decreases with density, $`M`$ increases slowly with density \[Fig. 2(b)\]. Pure fuel reaches $`M=1`$ near $`n_i=7\times10^{15}`$ cm<sup>−3</sup> for TB, but only near $`4\times10^{22}`$ and $`6\times10^{23}`$ cm<sup>−3</sup> for the cross sections of Wang *et al.* and NS. These densities are only rough estimates: a change of $`\ln\Lambda`$ by 1, the uncertainty of a leading-logarithm result, shifts each of them by a factor of about 7, and a change of the main resonance by 10% shifts them by factors of about 10 (Wang *et al.* and NS) or 100–200 (TB). At the density of inertial fusion, Ghorbanpour and Belloni found ideal ignition at $`T_i\approx150`$ keV for $`n_i\approx10^{26}`$ cm<sup>−3</sup> with the TB reactivity and a suprathermal contribution.<sup>41</sup> Our balance for pure fuel gives 175 keV for this density and the mixture of that work, $`n_B/n_p=0.15`$.

## B. Published ratios

TABLE III. Published ratios $`P_F/P_B`$ and our recalculation with the assumptions stated in each work. $`T_i`$ is the temperature of the published ratio in the first four rows and in the row with 375 keV; in the other rows it is that of the recalculated maximum. Unless stated otherwise, $`\ln\Lambda`$ is that of Sec. II B for $`n_i=10^{14}`$ cm<sup>−3</sup>. For Ref. 7, the electron balance contains the heat loss $`\frac32n_eT_e/\tau`$ with the energy confinement time $`\tau`$ of that work. For Refs. 3 and 10, the electrons are heated by two groups of alphas that also carry the energy of the reacting nuclei. The mixtures $`n_p=5n_B`$, $`n_B/n_p=0.19`$, and $`n_B/n_p=0.14`$ correspond to $`f_B=0.167`$, 0.160, and 0.123.

| Work | Cross section and main assumptions | $`T_i`$ (keV) | Recalculated | Published |
|:---|:---|:--:|:--:|:--:|
| Putvinski *et al.*<sup>3</sup> | TB; $`f_B=0.15`$; $`P_F\times1.106`$ for nonthermal protons | 300 | 1.042 | 1.030<sup>a</sup> |
| Ochs *et al.*<sup>10</sup> | TB; $`f_B=0.15`$; $`P_F\times1.102`$ for nonthermal protons | 300 | 1.038 | 1.028 |
| Liu *et al.* (2025)<sup>8</sup> | TB; $`n_p=5n_B`$; $`\ln\Lambda=15`$; $`f_{\alpha e}=0`$; exchange and radiation of Ref. 2 | 300 | 1.061 | 1.091<sup>b</sup> |
| Liu *et al.* (2026)<sup>19</sup> | TB; $`f_B=0.15`$; $`\ln\Lambda=18`$; $`f_{\alpha e}=0`$; exchange and radiation of Ref. 2 | 300 | 1.022 | 1.021<sup>c</sup> |
| Chirkov and Kazakov<sup>7</sup> | NS; $`n_B/n_p=0.19`$; $`f_{\alpha e}=0.05`$; $`n_p\tau=1.7\times10^{15}`$ cm<sup>−3</sup> s | 300 | 0.848 | 0.85<sup>a</sup> |
|  | NS; $`n_B/n_p=0.19`$; $`f_{\alpha e}=0.05`$; $`n_p\tau=5\times10^{15}`$ cm<sup>−3</sup> s | 295 | 0.800 | 0.81<sup>a</sup> |
|  | NS; $`n_B/n_p=0.19`$; $`f_{\alpha e}=0.05`$; $`\tau\to\infty`$ | 291 | 0.774 | 0.79<sup>a</sup> |
|  | TB; $`n_B/n_p=0.14`$; $`f_{\alpha e}=0.05`$; $`n_p\tau=1.6\times10^{16}`$ cm<sup>−3</sup> s | 319 | 0.987 | 1.02<sup>a</sup> |
|  | TB; $`n_B/n_p=0.14`$; $`f_{\alpha e}=0.05`$; $`\tau\to\infty`$ | 375 | 0.961 | 1.01<sup>a</sup> |
| Wang *et al.*<sup>9</sup> | Wang; $`n_p=5n_B`$; $`f_{\alpha e}=0.05`$ | 344 | 0.847 | 1.095<sup>d</sup> |

<sup>a</sup>Read from a figure of that work.

<sup>b</sup>Follows from $`P_F-P_B=0.0831P_F`$, as stated in that work.

<sup>c</sup>Follows from the published ignition condition $`n_i\tau_E=8\times10^{16}`$ cm<sup>−3</sup> s at 300 keV with the thermal energy $`\frac32(n_iT_i+n_eT_e)`$ and the fusion power of our recalculation. That work uses $`\ln\Lambda=18`$ and 15 in two collision calculations and states no value for this condition; with 15, our ratio would be 1.077.

<sup>d</sup>Read from Fig. 9 of that work, where the maximum lies at 247 keV.

Table III compares published ratios with our recalculation. With the assumptions stated in each work, we reproduce the ratios of Refs. 3, 7, 8, 10, and 19 to within 5%. The factor 1.106 makes $`P_F`$ equal to the published fusion power, so that the first row tests only $`P_B`$. With the mixtures and ion temperatures of the first four rows, the physics of Sec. II B gives 0.94–0.96. In Refs. 3 and 10, the excess over these values comes from the factor of about 1.1 for nonthermal protons (Sec. III D); without it, the balances of both works give 0.946 at 300 keV with TB and 0.978 with the larger cross section plotted in Fig. 2 of Ref. 3 (Sec. III D). In Refs. 8 and 19, it comes mainly from the constant, smaller Coulomb logarithm and from the omitted alpha heating of the electrons.

The ratio of 1.02 in Ref. 7 belongs to a plasma whose electrons are cooled by a finite confinement time. In our calculation, this cooling raises the maximum only from 0.974 (at 317 keV without heat loss) to 0.987, and the lost heat must be replaced, so that $`P_F/P_B>1`$ does not mean ignition in this case. That work also reports 1.01 at 375 keV for $`\tau\to\infty`$, that is, ignition without heat loss, where we obtain 0.96. It does not state its Coulomb logarithm; with a constant value of 18, our recalculation reproduces all five ratios to within 2.1%.

<img src="../figures/fig3_wang.png" alt="image" />

FIG. 3. Power balance of Ref. 9. (a) Published ratio (circles, read from Fig. 9 of that work), ratio from its printed equations with $`\ln\Lambda`$ of Sec. II B for $`n_i=10^{14}`$ cm<sup>−3</sup> (dashed line), and ratio for constant $`T_e/T_i`$ and the cross section evaluated at $`12E/11`$ (solid line). (b) $`T_e/T_i`$ that follows from the bremsstrahlung curve in Fig. 8 of that work (circles) and from the printed electron balance (dashed line).

The equations printed in Ref. 9 do not lead to the published ratio. They fix the mixture, the alpha heating, the exchange, and the bremsstrahlung, but neither the Coulomb logarithm nor the density is stated. With $`\ln\Lambda`$ of Sec. II B for $`n_i=10^{14}`$ cm<sup>−3</sup>, they give a maximum of 0.847 at 344 keV, whereas the published maximum is 1.095 at 247 keV \[Fig. 3(a)\]. No constant logarithm explains the difference: a maximum above unity would require $`\ln\Lambda\le11.3`$, and the best fit, $`\ln\Lambda=8.0`$, deviates from the published curve by 17% (rms). With the logarithm of Sec. II B, the best fit over all densities deviates by 16%.

The published figures contain further information. With the printed radiation formula, the bremsstrahlung curve in Fig. 8 of Ref. 9 corresponds to $`T_e/T_i=0.381`$–0.388 between 100 and 900 keV, whereas the printed electron balance gives a ratio that falls from 0.71 to 0.29 \[Fig. 3(b), shown up to 600 keV\]. The reactivity and the fusion power of that work (its Figs. 3 and 8) agree with the cross section given by the parameters in its Table 1 to 1.0% and 0.4% (rms) if this cross section is evaluated at $`12E/11`$ instead of $`E`$, and to 7.1% and 5.4% otherwise. For boron at rest, $`12E/11`$ is the proton energy in the laboratory frame. With these two features, that is, a fitted $`T_e/T_i=0.387`$ and $`\sigma(12E/11)`$, the published curve is reproduced to 0.04% (rms) \[solid line in Fig. 3(a)\]. It is thus consistent with a nearly constant temperature ratio, but not with the printed electron balance; the figures alone do not show how it was calculated. With the same two features, the TB curve in Fig. 9 of that work is overestimated by a constant 5% and the NS curve by 5% at 120 keV to 13% at 360 keV, for which we have no explanation. We evaluate the cross section at $`E`$, because its maximum then lies at 589 keV, close to those of TB (603 keV) and NS (592 keV); evaluation at $`12E/11`$ would change our result for pure fuel from 0.805 to 0.813.

Replacing the printed assumptions of Ref. 9 with those of Sec. II B changes the maximum from 0.847 to 0.805. The radiation formula contributes $`-3.4\%`$, the relativistic correction of the exchange $`-2.8\%`$, the alpha heating $`-0.7\%`$, the reaction energy $`-0.2\%`$, and the optimized mixture $`+2.2\%`$.

## C. Alpha particles and steady burn

TABLE IV. Power balance at the maximum for $`n_i=10^{14}`$ cm<sup>−3</sup>: pure fuel (maximum of $`M`$), with the alphas that the reactions sustain (maximum of $`M`$), and steady burn with cold neutral fuel and $`\tau_E\to\infty`$ (maximum of $`M_x`$). All powers except $`P_F`$ are divided by $`P_F`$; $`P_{\alpha e}`$ and $`P_{ie}`$ are the powers that the alphas and the fuel ions give to the electrons, $`P_{xe}`$ and $`P_{x\alpha}`$ the electron and alpha parts of the exhaust power $`P_x`$, and $`P_{\mathrm{ext}}=P_B+P_{xe}+P_{x\alpha}-P_F`$ the external heating power.

|  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
|:---|:---|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
|  |  | $`T_i`$ | $`T_e`$ |  | $`n_\alpha/n_i`$ | $`P_F`$ | Divided by $`P_F`$ |  |  |  |  |  |  |  |
|  |  | (keV) | (keV) | $`f_B`$ | (%) | (W cm<sup>−3</sup>) | $`P_{\alpha e}`$ | $`P_{ie}`$ | $`P_B`$ | $`P_{xe}`$ | $`P_{x\alpha}`$ | $`P_{\mathrm{ext}}`$ | $`M`$ | $`M_x`$ |
| TB | Pure fuel | 323 | 165 | 0.128 | 0 | 0.714 | 0.075 | 0.960 | 1.034 | … | … | 0.034 | 0.967 | … |
|  | With alphas | 307 | 163 | 0.125 | 1.70 | 0.678 | 0.152 | 0.944 | 1.096 | … | … | 0.096 | 0.913 | … |
|  | Steady burn | 264 | 142 | 0.127 | 1.44 | 0.612 | 0.166 | 1.078 | 1.058 | 0.186 | 0.137 | 0.381 | 0.946 | 0.724 |
| Wang | Pure fuel | 324 | 165 | 0.129 | 0 | 0.595 | 0.075 | 1.167 | 1.242 | … | … | 0.242 | 0.805 | … |
|  | With alphas | 308 | 163 | 0.126 | 1.42 | 0.567 | 0.152 | 1.151 | 1.303 | … | … | 0.303 | 0.767 | … |
|  | Steady burn | 267 | 143 | 0.127 | 1.21 | 0.514 | 0.165 | 1.287 | 1.264 | 0.188 | 0.139 | 0.591 | 0.791 | 0.629 |
| NS | Pure fuel | 289 | 154 | 0.126 | 0 | 0.528 | 0.081 | 1.202 | 1.283 | … | … | 0.283 | 0.779 | … |
|  | With alphas | 281 | 154 | 0.124 | 1.24 | 0.512 | 0.154 | 1.185 | 1.339 | … | … | 0.339 | 0.747 | … |
|  | Steady burn | 254 | 139 | 0.126 | 1.12 | 0.481 | 0.166 | 1.314 | 1.298 | 0.182 | 0.132 | 0.612 | 0.770 | 0.620 |

With the alphas that the reactions sustain, the maxima of $`M`$ fall to 0.913 (TB), 0.767 (Wang *et al.*), and 0.747 (NS) \[solid lines in Fig. 2\]. At this density, a thermal plasma therefore needs external heating even if nothing is lost by exhaust and heat conduction. Table IV lists the power flows. Two effects contribute to this decrease of $`M`$. First, the alphas give 15% of $`Q`$ to the electrons, about twice the share predicted by Eq. (4). Three causes raise this share. Averaged over all orders in which they can be added, the finite ion temperature contributes 4.1–4.4% of $`Q`$, the kinetic energy of the reacting nuclei (with the thermal broadening of the birth energies) 3.1–3.3%, and the division into two groups with their assumed widths 2.4–2.5%. The ion temperature matters because the drag of the ions weakens when the alpha speed approaches the thermal speed of the protons. The other differences from Eq. (4), such as the separate Coulomb logarithm for ions, lower the share by 1.5–1.6% of $`Q`$. Nuclear scattering on protons reduces it by 5–6% of its value, from about 16% to 15% of $`Q`$. The larger share lowers $`M`$ by 1.7–2.3%. Second, the alphas above $`\frac32T_i`$ have densities of 1.2–1.7% of $`n_i`$, and their charge lowers $`M`$ by a further 2.5–3.4%. For $`n_B/n_p=0.14`$ and $`T_i=300`$ keV, their density is 1.9% of $`n_p`$, close to the 2.0% in Fig. 7 of Ref. 7.

These values hold for a clean plasma without ash. Ash and impurities enter $`n_e`$, $`Z_\mathrm{eff}`$, and $`P_{ie}`$. Thermalized alphas with a density of 1% of $`n_i`$ lower $`M`$ by a further 2.2%, and 5% lower it by 10%. In the balance of Ref. 10, whose ratio exceeds unity without ash and in which ash affects only the bremsstrahlung, an ash density of 2.6% of $`n_i`$ reduces the ratio to unity; that work gives about 2%. Fully ionized carbon at 1% of $`n_i`$ or fully ionized iron at 0.1% lowers $`M`$ by 9–10%.

A steady burn must also cover the exhaust power $`P_x`$. With cold neutral fuel, it is 0.31–0.33 of $`P_F`$, and the electrons carry 58% of it. Because the electron part of this loss lowers $`T_e`$ and thereby $`P_B`$, $`M`$ is larger in the steady burn than its maximum with alphas but without exhaust (Table IV). The maxima of $`M_x`$ are 0.724 (TB), 0.629 (Wang *et al.*), and 0.620 (NS), at ion temperatures between 254 and 267 keV \[dotted lines in Fig. 2(a)\]. To reach $`M_x=1`$, the fusion power would have to be larger by factors of 1.58, 1.89, and 1.91, more than $`1/M_x`$ because $`P_x`$ and the alpha heating grow with $`P_F`$. The ratio $`P_F/P_B`$ would then be 1.41–1.44. A ratio slightly above unity is therefore not sufficient for a self-sustained burn, and no confinement time can compensate for the difference. With external heating, the gain limits are 2.6, 1.7, and 1.6.

The gain limit depends on the way in which fuel and ash are exchanged. The two nuclei of one reaction carry the same charge as the three alphas. If the fuel is ionized outside the hot plasma, for example in a cool edge layer, no electrons have to be replaced, and only the alpha part of $`P_x`$ remains. The gain limits are then 4.1, 2.2, and 2.1. A burn without external heating would require $`P_F/P_B=1.15`$–1.16, and the fusion power is too small for this by factors of 1.3, 1.6, and 1.6. The loss would be smaller still if the outflowing alphas gave part of their energy to the incoming fuel. The energy at which the alphas leave also matters: with cold neutral fuel, the gain limits are 3.0, 1.8, and 1.8 for removal at $`T_i`$ instead of $`\frac32T_i`$, and 2.0, 1.4, and 1.4 for removal at $`3T_i`$. Without $`P_x`$, one obtains $`M/(1-M)=10.5`$, 3.3, and 3.0, which are upper bounds for any way of refueling. Reference 7, whose balance does not contain $`P_x`$, accordingly finds gains of 5–10 if the thermalized alphas are removed. The high gains expected in Ref. 3 also refer to a balance without $`P_x`$.

<img src="../figures/fig4_gain.png" alt="image" />

FIG. 4. Largest gain $`P_F/P_{\mathrm{ext}}`$ of a steady burn with cold neutral fuel at $`n_i=10^{14}`$ cm<sup>−3</sup> as a function of $`n_i\tau_E`$, for immediate removal of the ash (solid lines) and for ash confinement times of $`0.1\tau_E`$ (dashed lines) and $`\tau_E`$ (dotted lines); the dashed and dotted lines are calculated up to $`n_i\tau_E=10^{17}`$ cm<sup>−3</sup> s. Alphas above $`\frac32T_i`$ are confined.

Figure 4 shows how the gain approaches the limits for cold neutral fuel. If the ash is removed at once, a gain of unity requires $`n_i\tau_E=2.3\times10^{15}`$ (TB), $`4.5\times10^{15}`$ (Wang *et al.*), and $`4.9\times10^{15}`$ cm<sup>−3</sup> s (NS), and half of the gain limit is reached at $`4.0\times10^{15}`$, $`3.0\times10^{15}`$, and $`3.0\times10^{15}`$ cm<sup>−3</sup> s. The ash must leave much faster than the energy, because the reactions produce about 1% of $`n_i`$ in alphas per second at this density. With an ash confinement time of $`0.1\tau_E`$, the gain does not exceed 1.16, 0.89, and 0.88 at any $`\tau_E`$; with equal confinement times of ash and energy, it does not exceed 0.52, 0.44, and 0.44. A gain of unity requires $`\tau_{\mathrm{ash}}/\tau_E`$ below 0.16 (TB), 0.06 (Wang *et al.*), and 0.05 (NS). This is consistent with Ochs *et al.*, who found that a power plant can break even only if the alphas are confined for about a tenth of the energy confinement time or less,<sup>20</sup> and with Chirkov and Kazakov, whose gain does not exceed unity for a finite confinement time of the alphas.<sup>7</sup> The gain of about 5 that Vovkivsky and Chirkov<sup>22</sup> reported near $`n_p\tau=10^{15}`$ cm<sup>−3</sup> s is larger than our value for TB, which is about 0.7 at $`n_p\tau_E=10^{15}`$ cm<sup>−3</sup> s even if the ash is removed at once; the relative drift, which can triple the gain in that work, would explain only part of this difference, and the density and the definitions of the gain and of the confinement time may also differ.

At higher density, the smaller Coulomb logarithm raises $`M_x`$ to 0.80, 0.70, and 0.69 at $`10^{20}`$ cm<sup>−3</sup> and to 0.896, 0.784, and 0.772 at $`10^{24}`$ cm<sup>−3</sup> \[Fig. 2(b)\], where the gain limits are 8.6, 3.6, and 3.4. Thus $`M_x`$ remains below unity for all three cross sections, although $`M`$ with alphas exceeds unity for TB above about $`10^{19}`$ cm<sup>−3</sup>. Even if no electrons have to be replaced, $`M_x`$ reaches only 0.98, 0.85, and 0.83 at $`10^{24}`$ cm<sup>−3</sup>. For TB, this deficit is within the uncertainty of the Coulomb logarithm: if $`\ln\Lambda`$ of the electron–ion collisions were smaller by 1, $`M_x`$ would be 1.02, 0.88, and 0.87. For inertial confinement, where the fuel is not exchanged during the burn, $`M_x`$ is not the relevant quantity.

## D. Proton distribution

<img src="../figures/fig5_kinetic.png" alt="image" />

FIG. 5. (a) Fusion power relative to that of a Maxwellian. Solid lines, $`K`$ of Eq. (12), at equal mean energy; the lines for the three cross sections nearly coincide. Symbols, fusion power read from Fig. 4 of Ref. 3, relative to that of a Maxwellian at $`T_i`$ with TB (squares) and with the cross section plotted in Fig. 2 of that work (circles); dashed line, solution of the equations printed there, with TB. The symbols and the dashed line do not refer to equal mean energy. (b) Proton distribution relative to the Maxwellian at $`T_i=300`$ keV for the cross section of Wang *et al.*: without alphas (dash-dotted line), with Coulomb scattering by the alphas (dashed line), and with Coulomb and nuclear scattering by the alphas (solid line). Outside the frame, the solid line rises to 8.8 and the dashed line falls to 0.29 at 4 MeV.

At fixed mean energy, the fusion alphas hardly change the fusion power. Between 150 and 600 keV, the kinetic factor $`K`$ lies between 0.996 and 1.005 for all three cross sections \[Fig. 5(a)\]; if all alphas are born with the same energy, it reaches 1.008. Figure 5(b) shows the distribution at 300 keV. Coulomb collisions with the alphas drive the protons toward the speed of the alphas, which for 4-MeV alphas corresponds to a proton energy of 1 MeV, and deplete the tail beyond. Coulomb collisions alone, also in Eq. (6), would give $`K\le1.010`$. Nuclear scattering transfers energy in large steps. Compared with Coulomb collisions alone, it raises the distribution above 1.7 MeV, where few reactions occur, and lowers it between 0.4 and 1.7 MeV, where most of them occur, so that $`K`$ decreases. At higher density, the effect is smaller still: at 300 keV, $`K`$ lies between 1.000 and 1.004 for $`10^{20}`$ and $`10^{24}`$ cm<sup>−3</sup> (TB and Wang *et al.*). Even an externally supplied alpha density of 8% of $`n_i`$, about five times the density that fusion sustains, gives only $`K=1.018`$ at this temperature (Wang *et al.*). Rider drew a similar conclusion from calculations for other fuels and expected it to hold for p–<sup>11</sup>B as well: nuclear elastic scattering raises the reactivity mainly through the mean ion energy, and a comparison that leaves the energy of the tail out of the mean energy overestimates the effect.<sup>1</sup>

For one class of distributions, the sign of the effect follows from a simple argument. Let $`g(T_p)`$ be the reactivity of protons at temperature $`T_p`$ with boron at $`T_i`$. If $`g`$ lies below its tangent at $`T_p=T_i`$ for all $`T_p`$, then every superposition of Maxwellian proton distributions with positive weights and the mean energy $`\frac32T_i`$ has a lower fusion power than the single Maxwellian. We find that this holds up to $`T_p=1500`$ keV for all $`T_i`$ from 226 (TB), 220 (Wang *et al.*), and 214 keV (NS) up to 800 keV. In the temperature range of interest, a hot Maxwellian tail balanced by a colder Maxwellian bulk therefore reduces the fusion power. Onofrio *et al.* used this criterion for D–D and D–T plasmas, where a bimodal distribution is favorable at low mean energy.<sup>42</sup>

The argument does not cover distributions that are concentrated near the resonance. The calculated distribution is a weak example: $`f/f_M`$ has a small local maximum near 0.6 MeV \[Fig. 5(b)\], so that $`K`$ can slightly exceed unity. At equal mean energy, prescribed proton tails raise the fusion power by up to 25%,<sup>19</sup> drifting and slowing-down distributions can also raise the reactivity,<sup>18</sup> and distributions optimized for this purpose can exceed the reactivity of a Maxwellian by 50–300%.<sup>43</sup> Distributions with effects of this size must be sustained by external or recirculated power; the fusion alphas do not produce them \[Fig. 5(b)\]. For dense, inertially confined fuel, studies of knock-on protons find that these add at most about 1–3% to the thermal reactions<sup>35,44</sup> and that no chain reaction (avalanche) develops.<sup>16</sup>

Our results differ from those of Ref. 3. The fusion power in its Fig. 4 exceeds that of a Maxwellian at $`T_i`$ with TB by 14% at 150 keV, 11% at 300 keV, and 2% at 600 keV. Part of this excess may come from the cross section. The curve for the Sikora–Weller data in Fig. 2 of that work lies about 40% above TB between 0.25 and 0.37 MeV, although TB fits these data to within about 10%. This curve would give a Maxwellian reactivity larger by 8%, 4%, and 3%. We solved the equations printed there with TB and our Coulomb logarithm, applying the thermal correction of the slowing-down rate to protons only, as in its Fig. B1, and obtained a decrease instead, by 7%, 2%, and 3% \[dashed line in Fig. 5(a)\]. In this solution the electrons cool the protons, whose mean energy at $`T_i=300`$ keV is only 94% of $`\frac32T_i`$. Our own operator gives a similar decrease, by 5%, 2%, and 3% with the cross section of Wang *et al.*, if the field protons are kept Maxwellian at $`T_i`$ and the heating term of Eq. (11) is omitted.

In the printed equations, the published fusion power at 300 keV would require about six times the alpha density that fusion sustains, or four times with the cross section plotted in that work. The alphas would then have to give the protons 1.9 or 1.4 times the fusion power, although they carry only 1.13 times the fusion power. With the plotted cross section, the printed equations reproduce the published curve to within 3% if the alpha density is tripled or if the electron terms are omitted, but we cannot tell whether either is the origin of the difference. The authors note themselves that the kinetic processes can raise or lower the fusion power by about 10%, depending on the details.<sup>3</sup> Tentori and Belloni expected an even larger increase because Ref. 3 apparently did not include nuclear scattering.<sup>24</sup> We find that, at fixed mean energy, nuclear scattering lowers the maximum of $`K`$ from 1.010 to 1.005.

## E. Electrons below their self-consistent temperature

The radiation could be reduced by keeping the electrons colder than the power balance dictates. This requires that the power $`X=P_{ie}+P_{\alpha e}-P_B-P_{xe}`$ be withdrawn from the electrons. If a fraction $`\eta_r`$ of $`X`$ is returned to the ions, a burn without external heating requires $`P_F=P_B+P_x+(1-\eta_r)X`$. Minimized over $`T_i`$, $`T_e`$, and $`f_B`$ for cold neutral fuel, the necessary $`\eta_r`$ is 0.95 (TB), 0.97 (Wang *et al.*), and 0.97 (NS), at $`T_e=69`$, 57, and 53 keV. The withdrawn power $`X`$ is then 4.7, 8.4, and 9.2 times the fusion power. This is an example of the general result that maintaining a plasma far from equilibrium requires a recirculated power larger than the fusion power.<sup>2</sup> With external heating, a smaller returned fraction is already useful: above $`\eta_r\approx0.7`$, the gain exceeds the limit for cold neutral fuel of Sec. III C, and for $`\eta_r=0.85`$ it reaches 3.7 (TB), 2.2 (Wang *et al.*), and 2.0 (NS).

## F. Pulsed and nonuniform plasmas

<img src="../figures/fig6_pulsed_radial.png" alt="image" />

FIG. 6. (a) Pulsed model: maxima over $`T_i(0)`$ of the gain $`G_p`$ (fusion energy over initial thermal energy) and of $`M_p`$ (fusion energy over radiated and conducted energy) as functions of the energy confinement time at $`n_i=10^{14}`$ cm<sup>−3</sup> and $`f_B=0.15`$. (b) Radial model with $`a=1`$ m and $`q=1.5`$, colors as in (a): conducted power that must leave the plasma, divided by the total fusion power; minimum over $`B=5`$–20 T.

In the pulsed model at $`n_i=10^{14}`$ cm<sup>−3</sup> and $`f_B=0.15`$, the fusion energy remains below the initial thermal energy \[Fig. 6(a)\]. For $`\tau_E\le1`$ s, the gain $`G_p`$ reaches only 0.048 (TB) and 0.040 (Wang *et al.*). For $`\tau_E=100`$ s, it reaches 0.68 and 0.56, and the fusion energy covers up to 52% and 45% of the radiated and conducted energy. If the alphas gave all their energy to the ions, $`G_p`$ would reach 0.70 and 0.57. Initial ratios $`T_e/T_i`$ between 0.05 and 0.4 and a final temperature of 40 keV change $`G_p`$ at 100 s by $`-6\%`$ to $`+1\%`$. At fixed $`n_i\tau_E`$, the results depend on density only through the Coulomb logarithm, but this dependence is not weak: for $`f_B=0.2`$ and $`n_i\tau_E=10^{16}`$ cm<sup>−3</sup> s, $`G_p`$ rises from 0.72 and 0.58 at $`10^{14}`$ cm<sup>−3</sup> to 1.08 and 0.85 at $`10^{24}`$ cm<sup>−3</sup>, where the fusion energy covers up to 64% and 57% of the losses. At the maxima of $`G_p`$ for $`n_i\tau_E=10^{16}`$ cm<sup>−3</sup> s, 42–53% of the boron has reacted. Chirkov and Kazakov estimated a gain of about unity if all boron reacts,<sup>7</sup> and time-dependent calculations by Levush and Cuperman gave a fusion energy close to but smaller than the bremsstrahlung loss.<sup>45</sup>

At $`10^{26}`$–$`10^{27}`$ cm<sup>−3</sup> and without heat conduction, Ochs *et al.* found gains of about 2 for $`T_e(0)=T_i(0)`$ and of 2.2–2.8 for $`T_e(0)=0.2T_i(0)`$.<sup>13</sup> For these conditions and pulses that end at $`T_i=40`$ keV, the largest gains of our model over $`T_i(0)`$ and $`f_B`$ are 1.2–1.3 and 1.6–1.8 with TB. They rise to 1.7–1.9 and 2.1–2.4 if we adopt the factor for nonthermal protons and the electron energy $`\frac32T_e`$ of that work and the cross section plotted in Ref. 3. These maxima lie at $`T_i(0)=150`$–340 keV and $`f_B=0.21`$–0.23. In all cases, the fusion energy covers at most 77% of the radiated energy.

In the radial model with $`a=1`$ m, heat conduction exceeds the fusion power by far \[Fig. 6(b)\]. The smallest ratios are $`8.4\times10^3`$ with Bohm diffusivity and 17 with gyro-Bohm diffusivity for TB, and $`9.7\times10^3`$ and 20 for Wang *et al.*; they occur for the coolest core, 200 keV, and the strongest field, 20 T. The conducted power divided by the fusion power decreases as $`a^{-2}`$ (Bohm) or $`a^{-3}`$ (gyro-Bohm). Because conduction also covers the excess of radiation outside $`r_m`$, the power that must leave falls to the fusion power already at $`a\approx70`$ m with Bohm and at $`a\approx2.2`$ m with gyro-Bohm diffusivity. The ratio of bremsstrahlung to fusion power does not depend on $`a`$. Even without conduction, the ratio of the total fusion power to the total bremsstrahlung reaches only 0.81 (TB) and 0.67 (Wang *et al.*) for $`q=1.5`$, and 0.89 and 0.74 for $`q=1`$, because the cooler edge, where the prescribed $`T_e`$ is close to $`T_i`$, radiates but produces little fusion power.

# IV. Discussion

With cold neutral fuel, the deficit in fusion power is a factor of 1.6–1.9. It exceeds the difference between the cross sections and the effect of every change listed in Table II. Even a combination of favorable changes, namely a main resonance stronger by 10%, an exchange weaker by 5%, the radiation formula of Ref. 2 (1997), a single birth energy for all alphas, and $`K=1.008`$, raises $`M`$ with alphas only to 0.99 (TB), 0.83 (Wang *et al.*), and 0.81 (NS) and $`M_x`$ only to 0.77, 0.67, and 0.66. For TB, the deficit without exhaust is therefore comparable with the uncertainties; that of the steady burn is much larger. The gain limits rise to 3.4, 2.0, and 2.0, or to 6.2, 2.8, and 2.7 if no electrons have to be replaced.

Polarizing the nuclear spins is predicted to raise the cross section by a factor of up to 1.6.<sup>46,47</sup> This factor applies to the main resonance only; if the whole reactivity is nevertheless multiplied by it, which overestimates the effect, we obtain $`M_x=1.01`$ (TB), 0.89 (Wang *et al.*), and 0.88 (NS) at $`n_i=10^{14}`$ cm<sup>−3</sup> with cold neutral fuel. A burn without external heating and without heat conduction would then be marginal for the largest cross section and impossible for the others. If no electrons have to be replaced, the factor of 1.6 would be more than sufficient for TB and marginal for the other two (Sec. III C). Without such an increase, the ion–electron exchange would have to fall to 25%, 14%, and 13% of its classical value for a burn with cold neutral fuel. Even strong magnetic fields were found not to suppress this exchange strongly under the conditions of a dense plasma focus.<sup>12</sup> Higher density alone is not sufficient either \[Fig. 2(b)\]; together with the factor of 1.6, it would raise $`M_x`$ for cold neutral fuel to unity near $`10^{21}`$ (Wang *et al.*) and $`2\times10^{21}`$ cm<sup>−3</sup> (NS).

The gain limit does not exclude an externally heated plasma as a source of electricity. If the power $`P_F+P_{\mathrm{ext}}`$ that leaves the plasma is converted to electricity with the efficiency $`\eta_c`$, and electricity is converted to ion heating with the efficiency $`\eta_h`$, a plant breaks even when $`\eta_c\eta_h(1+G)=1`$. With Eq. (10), this requires
``` math
\begin{equation}
\eta_c\eta_h\ge1-M_x ,\qquad(14)
\end{equation}
```
that is, at least 0.28 (TB), 0.37 (Wang *et al.*), and 0.38 (NS) with cold neutral fuel and 0.20, 0.31, and 0.32 if no electrons have to be replaced, in both cases without heat conduction and without ash. With cold neutral fuel, bremsstrahlung carries 77–81% of the power that leaves the plasma, so that $`\eta_c`$ is mainly the efficiency of converting x rays to electricity. Equation (14) is the breakeven condition of Refs. 20 and 21, written in terms of $`M_x`$; Ochs and Fisch emphasized that a plant can break even without ignition.<sup>21</sup>

Ahmad *et al.* found windows of net energy gain for prescribed ratios $`T_e/T_i`$ of 0.25 and 0.5,<sup>48</sup> and Liu *et al.* found an optimum between 0.4 and 0.6;<sup>8</sup> the reactor design of Ref. 49 assumes 0.25. In a steady plasma, this ratio is not a free parameter, as Refs. 8 and 50 also point out. The power balance gives 0.51–0.56 at the maxima of $`M`$ and $`M_x`$ for $`n_i=10^{14}`$ cm<sup>−3</sup>. Lower ratios result from heat losses of the electrons, which external heating must cover (0.41 at $`n_i\tau_E=10^{15}`$ cm<sup>−3</sup> s for TB, where the gain is 0.6), from a higher density (0.40 at $`10^{24}`$ cm<sup>−3</sup> for TB), or from the recovery described in Sec. III E.

The calculation has several limitations. First, it relies on the evaluated cross sections. If the main resonance is as weak as the measurement of Refs. 28 and 29 indicates, $`M`$ (Table II) and therefore also $`M_x`$ are smaller. With the larger cross section plotted in Fig. 2 of Ref. 3, the maximum of $`M`$ would be 1.00 for pure fuel and 0.94 with alphas, and the gain limits would be 2.9 and 4.8 for cold neutral and for ionized fuel. Second, all distributions are isotropic, the electrons are Maxwellian, and protons and boron share one temperature. From the energy balance of the boron ions, we estimate that the two ion temperatures differ by less than 4 keV in the steady burn, which changes $`M_x`$ by 0.1%. The depletion of slow electrons by collisions with ions,<sup>51</sup> which the model neglects, raises $`M`$ by 0.6%. Third, nuclear elastic scattering on boron and among protons is not included; the latter would bring the proton distribution closer to a Maxwellian. Fourth, the plasma is assumed to be optically thin. At $`n_i=10^{24}`$ cm<sup>−3</sup>, the mean free path for Thomson scattering is about 1 cm, and a larger plasma would exchange energy with its radiation by Compton scattering, so that the limits at this density are formal values.

Fifth, $`M_x`$ does not contain synchrotron radiation. In a magnetic field whose pressure equals that of the fuel ions and electrons, 4.4 T for the steady burn at $`n_i=10^{14}`$ cm<sup>−3</sup>, the electrons emit about 70 times $`P_B`$, so that the loss depends on reabsorption and wall reflection and can exceed $`P_B`$. A synchrotron loss of 10% of $`P_B`$ makes the ratio of $`P_F`$ to the total radiated power 6% smaller than $`M`$, and one of 50% of $`P_B`$ lowers the gain limit for TB from 2.6 to 1.4. For magnetically confined plasmas, the gain limits are therefore upper bounds. Pressure limits, stability, and engineering constraints are not considered. Finally, external heating that maintains fast protons near the resonance, or waves that transfer the alpha energy to protons, add reactions that are not thermal.<sup>10,23</sup> The gain limits derived here do not apply to such plasmas.

# V. Conclusions

We have calculated the power balance of thermal p–<sup>11</sup>B plasmas for three evaluations of the cross section (Tentori–Belloni, Wang *et al.*, and Nevins–Swain, in this order below), including the alpha particles that the reactions sustain and the energy that the exhaust carries away. At an ion density of $`10^{14}`$ cm<sup>−3</sup>, the largest ratio of fusion power to bremsstrahlung is 0.967, 0.805, and 0.779 for pure fuel and 0.913, 0.767, and 0.747 with the alphas. With these cross sections, a burn without external heating is therefore impossible at this density, even without losses by exhaust and heat conduction. The following values assume that the alphas leave with the mean thermal energy of the ions. With cold neutral fuel, such a burn would require a ratio of about 1.4, and the fusion power is too small for this by factors of 1.6–1.9 even with perfect confinement. With external heating and without recovery of heat from the electrons or the exhaust, the gain at this density is at most about 2.6, 1.7, and 1.6 with cold neutral fuel, or 4.1, 2.2, and 2.1 if no electrons have to be replaced because the fuel enters the plasma already ionized. Favorable input data (Sec. IV) raise these limits to 3.4, 2.0, and 2.0 and to 6.2, 2.8, and 2.7. With cold neutral fuel, a gain of unity requires $`n_i\tau_E`$ of at least $`2\times10^{15}`$ to $`5\times10^{15}`$ cm<sup>−3</sup> s, depending on the cross section, and an ash confinement time much shorter than $`\tau_E`$.

The published ratios of 1.02–1.09 of Refs. 3, 8, 10, and 19 follow mainly from a constant, smaller Coulomb logarithm and the omitted alpha heating of the electrons or from a fusion power raised by 10% for nonthermal protons. For the ratios of 1.02 and 1.01 of Ref. 7, which does not state its Coulomb logarithm, we obtain 0.99 and 0.96. The published maximum of 1.095 of Ref. 9 is consistent with a constant ratio of electron to ion temperature, whereas its printed equations give 0.847 with our Coulomb logarithm for $`n_i=10^{14}`$ cm<sup>−3</sup>. At fixed mean proton energy, the fusion alphas change the fusion power by less than 1%, so that we do not confirm an increase of 10% by nonthermal protons. With cold neutral fuel, colder electrons allow a burn without external heating only if at least 95% of the power withdrawn from them is returned to the ions. In the pulsed model at $`n_i=10^{14}`$ cm<sup>−3</sup>, the fusion energy remains below the initial thermal energy, and in the radial model, a cooler edge lowers the ratio of fusion power to bremsstrahlung.

Within this model, with the reference input data and without recovery of heat from the electrons or the exhaust, a steady thermal p–<sup>11</sup>B burn needs continuous external heating at all densities considered, $`10^{14}`$–$`10^{24}`$ cm<sup>−3</sup>. Up to $`10^{16}`$ cm<sup>−3</sup>, its gain stays below 3 with cold neutral fuel and below 5 if no electrons have to be replaced. At $`10^{24}`$ cm<sup>−3</sup>, the deficit for the Tentori–Belloni cross section is within the uncertainty of the Coulomb logarithm if no electrons have to be replaced. At $`10^{14}`$ cm<sup>−3</sup>, a burn without external heating would need a fusion rate 1.3–1.9 times as large as the present cross sections provide. These limits do not apply to inertially confined fuel, which is not exchanged during the burn. A precise measurement of the 0.6-MeV resonance would show how large the deficit is.

# Acknowledgments

The manuscript was drafted, edited, and audited with Claude Code (Sec. II H). Drafts were reviewed with Codex (OpenAI; models GPT-5.5 and gpt-6.3-astra), DeepSeek (DeepSeek), Gemini (Google), and other assistants whose names or versions were not recorded.

# Author declarations

## Conflict of interest

The author has no conflicts to disclose.

## Author contributions

**Mehmet Enes Süzek:** Conceptualization; Methodology; Software; Validation; Formal analysis; Writing – original draft; Writing – review and editing.

# Data availability

The data that support the findings of this study are openly available in Zenodo at <https://doi.org/10.5281/zenodo.20080162>, Ref. 38. The archive contains the code, tests, and the numerical values behind the tables and figures. No nuclear data tables are redistributed; the three cross sections are computed from the published parameters. The archive also contains values read from figures of other publications, among them the cross-section curve in Fig. 2 of Ref. 3.

# Appendix A: Proton–alpha scattering

The cross section of elastic scattering of protons on <sup>4</sup>He is calculated from the Coulomb amplitude and the nuclear phase shifts $`\delta`$ of the partial waves $`S_{1/2}`$, $`P_{1/2}`$, and $`P_{3/2}`$. It includes the Coulomb phases and the spin-flip amplitude. The phase shifts follow from the Coulomb-modified effective-range expansion
``` math
\begin{equation}
\begin{split}
C_0^2k\cot\delta_0&=-\frac1a+\frac r2k^2-2k_Ch,\\
C_0^2(1+\eta^2)k^3\cot\delta_1&=-\frac1a+\frac r2k^2-\frac P4k^4\\
&\quad-2k_Ck^2(1+\eta^2)h,\qquad(A1)\end{split}
\end{equation}
```
where $`a`$ is the scattering length (for $`P`$ waves, the scattering volume), $`r`$ the effective range, and $`P`$ the shape parameter of the respective partial wave, $`k`$ is the wave number, $`k_C=2e^2\mu/\hbar^2`$ with the reduced mass $`\mu`$, $`\eta=k_C/k`$, $`C_0^2=2\pi\eta/(e^{2\pi\eta}-1)`$, $`h=\mathrm{Re}\,\psi(i\eta)-\ln\eta`$, and $`\psi`$ is the digamma function. The parameters are those of the phase-shift analysis of Arndt *et al.*,<sup>52</sup> as tabulated in Refs. 53 and 54: $`a=4.97`$ fm and $`r=1.295`$ fm for $`S_{1/2}`$; $`a=-19.36`$ fm<sup>3</sup> and $`r=0.349`$ fm<sup>−1</sup> for $`P_{1/2}`$; and $`a=-44.83`$ fm<sup>3</sup>, $`r=-0.365`$ fm<sup>−1</sup>, and $`P=-2.39`$ fm for $`P_{3/2}`$. The $`P_{3/2}`$ wave has a resonance pole at 1.64 MeV with a width of 1.31 MeV (center of mass), the ground state of <sup>5</sup>Li.

The kinetic equations use the excess $`\sigma_x(\theta)`$ of the differential cross section over that of pure Coulomb scattering; this excess contains the nuclear and the interference terms. For alphas on protons at rest and $`\ln\Lambda\approx25`$, it adds 4% to the Coulomb momentum transfer at an alpha energy of 3 MeV, 17% at 5 MeV, and 111% at 8 MeV. In Eq. (6) it is represented by the moments of the velocity change $`\Delta\mathbf v`$ per unit time: $`\frac12\langle\Delta v_\parallel^2\rangle`$ is added to $`D_\alpha`$, and $`-\langle\Delta v_\parallel\rangle+(2v^2)^{-1}d(v^2\langle\Delta v_\parallel^2\rangle)/dv-\langle\Delta v_\perp^2\rangle/2v`$ to $`A_\alpha`$, where $`\langle\Delta v_\perp^2\rangle`$ is the sum over the two perpendicular directions; angles with $`\sin(\theta/2)<10^{-3}`$ are left out. In Eq. (11), scattering through center-of-mass angles with $`\sin(\theta/2)>0.2`$ is described by
``` math
\begin{equation}
\mathcal B[f]=\int d^3v_\alpha \int d\Omega\,u\,\sigma_x\,[f(\mathbf v')f_\alpha(\mathbf v_\alpha')-f(\mathbf v)f_\alpha(\mathbf v_\alpha)],\qquad(A2)
\end{equation}
```
where $`u`$ is the relative speed and the primes denote the velocities before the collision. The kinematics include the recoil of the alphas, whose distribution is kept fixed. Smaller angles contribute to $`A`$ and $`D`$ through the first two velocity moments. If such an operator is also used in Eq. (6), $`P_{\alpha e}`$ decreases by 2%, the maxima of $`M`$ and $`M_x`$ increase by less than 0.1%, and $`K`$ at 300 keV increases by $`4\times10^{-4}`$ (Wang *et al.*) and $`6\times10^{-4}`$ (TB).

# Appendix B: Collision coefficients, numerical tests, and additional programs

For a test particle of mass $`m`$ and charge number $`Z`$ and field particles with the subscript $`f`$, let $`C=4\pi(ZZ_fe^2/m)^2\ln\Lambda`$. A Maxwellian field gives $`D=(Cn_fT_f/m_fv^3)[\mathrm{erf}(y)-2\pi^{-1/2}y\,e^{-y^2}]`$ and $`A=(mv/T_f)D`$ with $`y=v/(2T_f/m_f)^{1/2}`$. An isotropic field distribution $`f_f`$ gives
``` math
\begin{equation}
\begin{split}
D&=\frac C3\left[\frac1{v^3}\int_{v'<v} v^{\prime2}f_f\,d^3v'+\int_{v'>v} \frac{f_f}{v'}\,d^3v'\right],\\
A&=\frac{Cm}{m_fv^2}\int_{v'<v} f_f\,d^3v' .\qquad(B1)\end{split}
\end{equation}
```
The coefficients for electrons are multiplied by $`R`$.

TABLE V. Largest changes of the results in tests of the numerical methods (upper part) and of model assumptions (lower part). $`M`$ is the maximum with alphas at $`n_i=10^{14}`$ cm<sup>−3</sup> for the three cross sections; $`P_{\mathrm{ext}}`$ is compared for steady burns near the maxima of $`M_x`$. $`K`$ is evaluated for the cross section of Wang *et al.* at 300 keV. A single birth energy keeps its thermal broadening. In the last row, which covers 150–600 keV, diffusion with a constant coefficient replaces the last term of Eq. (11). The changes of $`K`$ are absolute; all others are relative. The reference calculations use 400 cells for alphas, 300 cells up to 7 thermal speeds for protons, and the dividing angle $`\sin(\theta/2)=0.2`$.

| Test | Change |
|:---|---:|
| Reactivity, adaptive quadrature | $`6\times10^{-6}`$ |
| $`M`$, 800 cells for alphas | $`1\times10^{-5}`$ |
| $`P_{\mathrm{ext}}`$ from the total and from the ion balance | 0.04% |
| $`K`$, 600 cells for protons | $`2\times10^{-5}`$ |
| $`K`$, grid up to 8.5 thermal speeds | $`<10^{-6}`$ |
| $`K`$, dividing angle $`\sin(\theta/2)=0.1`$ or 0.35 | $`2\times10^{-5}`$ |
| $`K`$, finer angular and energy quadrature | $`2\times10^{-6}`$ |
| $`K-1`$, no alphas, no burnup, $`T_e=T_i`$ | $`3\times10^{-5}`$ |
| Energy balance of the pulsed model | $`<10^{-5}`$ |
| Conducted power, four times as many radii | $`<10^{-4}`$ |
|  |  |
| $`M`$, ash removed at $`1.0T_i`$ | $`-0.3\%`$ |
| $`M`$, ash removed at $`3.0T_i`$ | $`+1.0\%`$ |
| $`M`$, single birth energy $`(Q+\overline{E})/3`$ | $`+0.4\%`$ |
| $`M`$, no nuclear proton–alpha scattering | $`-0.5\%`$ |
| $`K`$, single birth energy $`(Q+\overline{E})/3`$ | $`+0.002`$ |
| $`K`$, nuclear scattering by moments only | $`-0.005`$ |
| $`K`$, heating by diffusion | $`4\times10^{-4}`$ |

Table V lists the numerical tests. In addition, three programs were written separately from the main code. The first repeats the cross sections, the reactivity, and the thermal power balance. Its reactivities between 75 and 600 keV agree with ours within 0.004% for TB and Wang *et al.* and, if $`S(E)`$ is continued above 3.5 MeV in both codes, also for NS. For a reduced balance with $`f_B=0.15`$, $`R=1`$, $`f_{\alpha e}=0`$, and the radiation formula printed in Ref. 9, the maxima of $`M`$ agree within 0.05%. The second program solves Eq. (6) by direct integration and repeats the power balances of Secs. II B and II C; it shares the cross-section functions and the transport integrals of Appendix A with the main code. Its maxima of $`M`$ and $`M_x`$ agree with ours within 0.002% for all three cross sections. The third program solves Eq. (11) in its weak form with cubic splines (Galerkin method) and includes the electrons of the alphas. It has its own code for the scattering amplitude and for $`\mathcal B`$, shares the cross-section functions with the main code, and takes $`T_e`$ and the source and collision terms of the alphas from the second program. Its values of $`K`$ agree with ours within $`7\times10^{-5}`$ for all three cross sections between 150 and 600 keV and within $`1.4\times10^{-4}`$ for the other cases at 300 keV that it includes: no alphas, Coulomb collisions alone, an alpha density of 8% of $`n_i`$, and $`n_i=10^{20}`$ and $`10^{24}`$ cm<sup>−3</sup>.

# References

1.  T. H. Rider, *Fundamental Limitations on Plasma Fusion Systems Not in Thermodynamic Equilibrium*, Ph.D. thesis (Massachusetts Institute of Technology, 1995).

2.  T. H. Rider, Phys. Plasmas **2**, 1853 (1995); **4**, 1039 (1997).

3.  S. V. Putvinski, D. D. Ryutov, and P. N. Yushmanov, Nucl. Fusion **59**, 076018 (2019).

4.  D. C. Moreau, Nucl. Fusion **17**, 13 (1977).

5.  W. M. Nevins, J. Fusion Energy **17**, 25 (1998).

6.  R. M. Magee, K. Ogawa, T. Tajima, I. Allfrey, H. Gota, P. McCarroll, S. Ohdachi, M. Isobe, S. Kamio, V. Klumper, H. Nuga, M. Shoji, S. Ziaei, M. W. Binderbauer, and M. Osakabe, Nat. Commun. **14**, 955 (2023).

7.  A. Yu. Chirkov and K. D. Kazakov, Plasma **6**, 379 (2023).

8.  S. Liu, D. Wu, B. Liu, Y.-K. M. Peng, J. Dong, T. Liang, H. Huang, and Z.-M. Sheng, Phys. Plasmas **32**, 012101 (2025).

9.  H.-Y. Wang, Y.-Q. Li, Q. Wu, and Z.-F. Cui, Nucl. Fusion **67**, 016026 (2027).

10. I. E. Ochs, E. J. Kolmes, M. E. Mlodik, T. Rubin, and N. J. Fisch, Phys. Rev. E **106**, 055215 (2022); **109**, 049901(E) (2024).

11. S. Moustaizis, C. Daponta, S. Eliezer, Z. Henis, P. Lalousis, N. Nissim, and Y. Schweitzer, J. Instrum. **19**, C01015 (2024).

12. S. D. Baalrud, Phys. Plasmas **32**, 102709 (2025).

13. I. E. Ochs, E. J. Kolmes, A. S. Glasser, and N. J. Fisch, Phys. Plasmas **33**, 012703 (2026).

14. I. Morozov, T. A. Mehlhorn, E. Ghorbanpour, M. Borscz, M. Tabak, A. Fuerbach, F. Ladouceur, and S. Pikuz, Phys. Plasmas **33**, 042705 (2026).

15. T. Weaver, G. Zimmerman, and L. Wood, *Exotic CTR Fuels: Non-Thermal Effects and Laser Fusion Applications*, Report No. UCRL-74938 (Lawrence Livermore Laboratory, Livermore, CA, 1973).

16. M. Borscz, T. A. Mehlhorn, P. A. Burr, I. Morozov, and S. Pikuz, arXiv:2604.06769 (2026).

17. M. J. Hay and N. J. Fisch, Phys. Plasmas **22**, 112116 (2015).

18. H. Kong, H. Xie, B. Liu, M. Tan, D. Luo, Z. Li, and J. Sun, Plasma Phys. Control. Fusion **66**, 015009 (2024).

19. S. Liu, D. Luo, Y.-K. M. Peng, J. Dong, H. Xie, N.-D. Khoo, H. Huang, Z. Li, B. Liu, and Z.-M. Sheng, Plasma Phys. Control. Fusion **68**, 065045 (2026).

20. I. E. Ochs, E. J. Kolmes, and N. J. Fisch, Phys. Plasmas **32**, 052506 (2025).

21. I. E. Ochs and N. J. Fisch, Phys. Plasmas **31**, 012503 (2024).

22. E. G. Vovkivsky and A. Yu. Chirkov, Fusion Sci. Technol. **81**, 848 (2025).

23. E. J. Kolmes, I. E. Ochs, and N. J. Fisch, Phys. Plasmas **29**, 110701 (2022).

24. A. Tentori and F. Belloni, Nucl. Fusion **63**, 086001 (2023).

25. W. M. Nevins and R. Swain, Nucl. Fusion **40**, 865 (2000).

26. M. H. Sikora and H. R. Weller, J. Fusion Energy **35**, 538 (2016).

27. D. Mazzucconi, E. S. Bellotti, D. Vavassori, D. Dellasega, S. Agosteo, M. Passoni, A. Pola, and D. Bortot, Eur. Phys. J. A **61**, 114 (2025).

28. S. Taskaev, V. Bessmeltsev, M. Bikchurina, T. Bykov, D. Kasatov, I. Kolesnikov, A. Nikolaev, E. Oks, G. Ostreinov, S. Savinov, A. Shuklina, E. Sokolova, and G. Yushkov, Nucl. Instrum. Methods Phys. Res., Sect. B **555**, 165490 (2024).

29. M. I. Bikchurina, T. A. Bykov, G. D. Verkhovod, D. A. Kasatov, Ya. A. Kolesnikov, G. M. Ostreinov, E. O. Sokolova, A. A. Shuklina, A. V. Krasilnikov, S. A. Meshchaninov, G. E. Nemtsev, and S. Yu. Taskaev, Plasma Phys. Rep. **52**, 273 (2026).

30. A. S. Richardson, *2019 NRL Plasma Formulary*, Report No. NRL/PU/6770--19-652 (Naval Research Laboratory, Washington, DC, 2019).

31. R. Svensson, Astrophys. J. **258**, 335 (1982).

32. S. I. Braginskii, in *Reviews of Plasma Physics*, edited by M. A. Leontovich (Consultants Bureau, New York, 1965), Vol. 1, p. 205.

33. T. H. Stix, Plasma Phys. **14**, 367 (1972).

34. S. Stave, M. W. Ahmed, R. H. France III, S. S. Henshaw, B. Müller, B. A. Perdue, R. M. Prior, M. C. Spraker, and H. R. Weller, Phys. Lett. B **696**, 26 (2011).

35. F. Belloni, Plasma Phys. Control. Fusion **63**, 055020 (2021).

36. L. S. Shapley, in *Contributions to the Theory of Games II*, edited by H. W. Kuhn and A. W. Tucker, Annals of Mathematics Studies Vol. 28 (Princeton University Press, Princeton, NJ, 1953), pp. 307–317.

37. J. S. Chang and G. Cooper, J. Comput. Phys. **6**, 1 (1970).

38. M. E. Süzek, *pB11-kinetic-ignition*, version 3.0 (Zenodo, 2026), <https://doi.org/10.5281/zenodo.20080162>.

39. L. S. Brown, D. L. Preston, and R. L. Singleton, Jr., Phys. Rep. **410**, 237 (2005).

40. H. Xie, Plasma Phys. Control. Fusion **66**, 125005 (2024).

41. E. Ghorbanpour and F. Belloni, Front. Phys. **12**, 1405435 (2024).

42. R. Onofrio, K. Ourabah, and C. Presilla, Phys. Rev. E **114**, 044136 (2026).

43. H. Xie and X. Wang, Plasma Phys. Control. Fusion **66**, 065009 (2024).

44. S. Hirose, T. Johzaki, W. Kim, and T. Endo, Plasma Phys. Control. Fusion **67**, 105022 (2025).

45. B. Levush and S. Cuperman, Nucl. Fusion **22**, 1519 (1982).

46. V. F. Dmitriev, Phys. At. Nucl. **69**, 1461 (2006).

47. M. W. Ahmed and H. R. Weller, J. Fusion Energy **33**, 103 (2014).

48. I. M. Ahmad, A. D. Husin, D. T. Tai, N. Tamam, A. Sulieman, and S. Yani, Front. Nucl. Eng. **5**, 1714531 (2026).

49. M.-S. Liu, H.-S. Xie, Y.-M. Wang, J.-Q. Dong, K.-M. Feng, X. Gu, X.-L. Huang, X.-C. Jiang, Y.-Y. Li, Z. Li, B. Liu, W.-J. Liu, D. Luo, Y.-K. M. Peng, Y.-J. Shi, S.-D. Song, X.-M. Song, T.-T. Sun, M.-Z. Tan, X.-Y. Wang, Y.-M. Yang, G. Yin, and H.-Y. Zhao, Phys. Plasmas **31**, 062507 (2024).

50. Z. Li, Phys. Plasmas **31**, 084701 (2024).

51. T. H. Rider and P. J. Catto, Phys. Plasmas **2**, 1873 (1995).

52. R. A. Arndt, D. D. Long, and L. D. Roper, Nucl. Phys. A **209**, 429 (1973).

53. R. Higa, EPJ Web Conf. **3**, 06001 (2010).

54. S. König, D. Lee, and H.-W. Hammer, J. Phys. G: Nucl. Part. Phys. **40**, 045106 (2013).
