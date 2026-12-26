# Ignition margin and gain limit of thermal proton–boron-11 plasmas

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.20080162.svg)](https://doi.org/10.5281/zenodo.20080162)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/downloads/)

Code and data for the manuscript

> **Ignition margin and gain limit of thermal proton–boron-11 plasmas with self-consistent alpha particles**
> Mehmet Enes Süzek, Afyonkarahisar Health Sciences University ([PDF](docs/manuscript.pdf))

The code computes the steady power balance of a homogeneous, optically thin p-¹¹B plasma for three evaluations of
the fusion cross section: Tentori–Belloni 2023 (TB), Wang et al. 2027, and Nevins–Swain 2000 (NS). It includes

- the fusion alphas from their kinetic equation, with their charge, their heating of the electrons, and the energy that
  the exhausted particles carry away, for a steady burn with or without replacement of electrons and with a finite
  confinement time of the ash,
- the proton distribution from a nonlinear Fokker–Planck equation at fixed mean energy, with nuclear proton–alpha
  scattering,
- the power balances of other publications, recalculated with their stated assumptions,
- a pulsed and a radially resolved model.

Maxima at an ion density of 10¹⁴ cm⁻³:

| | TB | Wang et al. | NS |
|:--|:-:|:-:|:-:|
| P_F/P_B, pure fuel | 0.967 | 0.805 | 0.779 |
| P_F/P_B, with the alphas that the reactions sustain | 0.913 | 0.767 | 0.747 |
| P_F/(P_B + P_x), steady burn with exhaust power P_x, cold neutral fuel | 0.724 | 0.629 | 0.620 |
| Limit of the gain P_F/P_ext, cold neutral fuel | 2.6 | 1.7 | 1.6 |
| Limit of the gain P_F/P_ext, no electrons replaced | 4.1 | 2.2 | 2.1 |

The limits hold for perfect energy confinement, immediate removal of the ash with the mean thermal energy of the ions, no
recovery of heat from the electrons or the exhaust, and no synchrotron losses. Favorable input data raise them to 3.4,
2.0, and 2.0 and to 6.2, 2.8, and 2.7 (Sec. IV of the manuscript).

At fixed mean proton energy, the fusion alphas change the fusion power by less than 1 %.

## Installation

```bash
git clone https://github.com/msyrt-sys/pB11-kinetic-ignition.git
cd pB11-kinetic-ignition
pip install -r requirements.txt
```

All results were computed with Python 3.11.3 and the versions in `requirements.txt`.

## Reproducing the results

```bash
python scripts/reproduce_all.py
```

runs the tests and all calculations, writes the numbers to `figures/*.csv`, and draws the figures. This takes less than
half an hour on ten cores. Each script can also be run alone; the options are listed by `--help`. The three programs in
`validation/` are run separately (see `validation/README.md`); their results are stored there.

| Script | Content | Data in `figures/` | In the manuscript |
|:--|:--|:--|:--|
| `cross_section_table.py` | cross sections, reactivities, tangent criterion | `xsec_*.csv` | Tables I and V, Fig. 1, Secs. II A, III B, and III D |
| `margin_ledger.py` | pure fuel: maxima, sensitivities, threshold densities, attribution | `ledger_*.csv` | Table II, Fig. 2, Secs. III A, III B, and IV |
| `brems_crosscheck.py` | radiation formulas of Refs. 2, 30, 31, and 40 | `brems_crosscheck.csv` | formulas used for Table II |
| `alpha_margin.py` | alpha particles, steady burn, gain, ash, heat recovery | `alpha_margin*.csv` | Tables IV and V, Figs. 2 and 4, Secs. III C, III E, and IV, Appendix A |
| `published_margins.py` | recalculated balances of other publications | `published_*.csv` | Table III, Secs. III B, III C, and IV |
| `wang_diagnostic.py` | published curves of Wang et al. | `wang_*.csv` | Table III, Fig. 3, Sec. III B |
| `alpha_p_scattering.py` | proton–alpha scattering | `alpha_p_*.csv` | Appendix A |
| `kinetic_factor.py` | proton distribution and kinetic factor | `kinetic_*.csv` | Fig. 5, Table V, Secs. III D and IV, Appendix A |
| `putvinski_factor.py` | printed kinetic model of Putvinski et al. | `putvinski_*.csv` | Fig. 5, Sec. III D |
| `pulsed_0d_model.py` | pulsed model, also for the dense plasmas of Ref. 13 | `pulsed_*.csv` | Fig. 6, Sec. III F |
| `radial_1d_model.py` | radial model | `radial_*.csv` | Fig. 6, Sec. III F |
| `validation_agreement.py` | comparison with the programs in `validation/` | `validation_agreement.csv` | Appendix B |
| `figures.py` | figures from the CSV files | `fig*.pdf`, `fig*.png` | Figs. 1–6 |

`tests/test_model.py` checks the physics modules; it also contains the comparisons of the external power and of a
Maxwellian without sources in Table V. The energy balance of the pulsed model and the radial resolution are checked in
the two scripts. `tests/test_manuscript.py` compares the tables and the calculated numbers in the text of
`docs/manuscript.tex` with the CSV files.

`scripts/wang_digitize.py` reads the published curves of Wang et al. from the figure images, which are not included.
`scripts/build_manuscript.py` builds the PDF and the Word and Markdown copies of the manuscript; it needs LaTeX with
REVTeX 4.2, latexmk with Perl (which MiKTeX does not include), and pandoc.

## Layout

```
src/            constants, cross sections, power balance, alpha balance, proton kinetics, p-alpha scattering
scripts/        one script per calculation
figures/        results (CSV) and figures (PDF, PNG)
tests/          tests of the code and of the numbers in the manuscript
validation/     three separately written programs for the thermal balance, the steady burn, and the proton distribution
docs/           manuscript
```

Units are keV, cm, g, s, and Gaussian electric units; power densities are in W cm⁻³.

## Use of AI tools

Code, analysis, figures, and text were produced with substantial help from AI tools, mainly Claude Code (Anthropic);
`validation/second_implementation.py` was written with Codex (OpenAI). Section II H and the Acknowledgments of the
manuscript list the tools, versions, and tasks. The author directed the work and takes full responsibility for it.

## Citation

`CITATION.cff` contains the citation data. The DOI [10.5281/zenodo.20080162](https://doi.org/10.5281/zenodo.20080162)
always leads to the latest archived version.

## License

The code is released under the MIT License (`LICENSE`). It does not cover the manuscript files in `docs/`
(© 2026 Mehmet Enes Süzek) or the data from other publications listed in `THIRD_PARTY_NOTICES.md`.

## Contact

Mehmet Enes Süzek, Department of Internal Medicine, Afyonkarahisar Health Sciences University, Türkiye,
zzenfal97@gmail.com, ORCID [0009-0006-7825-6809](https://orcid.org/0009-0006-7825-6809)
