# Separately written programs

Three programs repeat the central calculations. They test the implementation (units, integrals, root finding), not the
physical assumptions, because all programs use the same cross-section parameters and the same kind of electron balance.
`../scripts/validation_agreement.py` compares them with the main code and writes `../figures/validation_agreement.csv`.

## Reactivity and pure fuel: `second_implementation.py`

It calculates the reactivity and the thermal ratio P_F/P_B without using any code from `../src/`. It was written with
Codex Desktop 0.142.3 (model GPT-5.5, OpenAI) between 29 June and 1 July 2026, from a description of the physics and the
main results of the main code, without being given that code. Its Coulomb logarithm was changed later from a constant to
the NRL form with Claude Code (Anthropic). Parts that the paper does not use have been removed.

| | Main code | Second implementation |
|:--|:--|:--|
| Units | cm⁻³, keV, Gaussian | SI |
| Reactivity integral | fixed grid | `scipy.integrate.quad` |
| Bremsstrahlung | set to the formula printed by Wang et al. | formula printed by Wang et al. |
| Ion–electron exchange | relativistic factor R switched off | no relativistic factor |
| Alpha heating of electrons | switched off | none |
| NS cross section above 3.5 MeV | zero | S factor kept constant |

- Reactivities at 75–600 keV agree within 0.004 % for TB and Wang et al. For NS they agree within 0.004 % if both codes
  continue the S factor above 3.5 MeV in the same way; with the different treatment they differ by up to 1.4 % at 600 keV.
- The maxima of P_F/P_B (f_B = 0.15, n_i = 10¹⁴ cm⁻³) agree within 0.05 %. Main code and second implementation:
  1.0469 and 1.0473 (TB), 0.8686 and 0.8690 (Wang et al.), 0.8356 and 0.8360 (NS).
  Most of this difference comes from the ion thermal speed, which only the second implementation keeps in the exchange
  rate. Without it the maxima agree within 0.011 %.

## Alphas and steady burn: `steady_burn.py`

It calculates the maxima of P_F/P_B with the fusion alphas and of M_x for a steady burn. It was written with Claude Code
(Opus 5.6, Anthropic) in December 2026 from the text of the paper, before the main code was opened. Two conventions were
afterwards taken from the main code: the Coulomb logarithms of the ions and the way in which the widths of the birth
spectrum are applied. The paper describes both. The program shares the physical constants, the cross-section
functions σ(E) and the transport integrals of proton–alpha scattering with the main code; the reactivity integral, the
alpha distribution, the power terms, the root finding and the maximization are separate.

| | Main code | `steady_burn.py` |
|:--|:--|:--|
| Alpha distribution | finite volumes, Chang–Cooper weights, 400 cells | integrating factor and Simpson rule, 1500 intervals |
| Reactivity integral | fixed grid | Gauss–Legendre panels |
| Nuclear p–α moments | sum over field speeds and angles | integral over the relative speed |

The maxima of M and M_x agree within 0.002 % for all three cross sections: pure fuel, with alphas, steady burn with and
without replacement of electrons, at 10²⁰ and 10²⁴ cm⁻³, and at n_i τ_E = 10¹⁶ cm⁻³ s.

## Proton distribution: `proton_distribution.py`

It solves the equation of the proton distribution and calculates the kinetic factor K. It was written with Claude Code
(Opus 5.6, Anthropic) in December 2026 from `steady_burn.py` and the text of the paper, from which all results for K had
been removed. The main code for this calculation (`../src/kinetic_model.py`) was not opened. The program shares the
physical constants and the cross-section functions σ(E) with the main code and takes the reactivity, the electron
temperature, and the source and collision terms of the alphas from `steady_burn.py`.

| | Main code | `proton_distribution.py` |
|:--|:--|:--|
| Discretization | finite volumes, Chang–Cooper weights, 300 cells | weak form (Galerkin method), cubic splines on 80 cells |
| Nuclear scattering on alphas | rate matrix between cells, energy and particles conserved | mean change of each spline per collision |
| p–α amplitude | `../src/alpha_p_elastic.py` | separate code |
| Electrons of the alphas | left out | included |

- K agrees within 7×10⁻⁵ for all three cross sections at 150, 200, 300, 400, and 600 keV, and within 1.4×10⁻⁴ for the
  other cases at 300 keV: no alphas, Coulomb scattering only, n_α = 0.08 n_i, and n_i = 10²⁰ and 10²⁴ cm⁻³.
- f/f_M agrees within 0.1 % up to 2 MeV and within 1 % up to 3 MeV (reference case at 300 keV, Wang et al.).
- Two of these cases were redefined after the first comparison. With Coulomb scattering only, the program had kept the
  alpha distribution of the reference case (K = 1.0091 for TB and 1.0068 for Wang et al.), whereas the main code leaves
  nuclear scattering out of the equation of the alphas, too, as the paper states. The prescribed alpha density had
  been 5 % of all electrons instead of 5 % of the electrons of the fuel (8 % of n_i).

## Running the programs

```bash
python second_implementation.py > second_implementation.json
python steady_burn.py > steady_burn.json
python proton_distribution.py > proton_distribution.json
```

In Windows PowerShell, run these commands with `cmd /c "..."`, because its `>` changes the encoding.
