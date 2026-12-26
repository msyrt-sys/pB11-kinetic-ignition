# Data from other publications

The MIT License of this repository covers the code. It does not cover the following data, which belong to the cited works.

1. A. Tentori and F. Belloni, "Revisiting p-¹¹B fusion cross section and reactivity, and their analytic approximations",
   Nucl. Fusion 63, 086001 (2023), https://doi.org/10.1088/1741-4326/acda4b, license CC BY 4.0.
   Used: cross-section coefficients (TB and Nevins–Swain) and coefficients of the analytic reactivity fits, transcribed to
   Python in `src/cross_sections.py`; the cross-section coefficients also in `validation/second_implementation.py`.
2. H.-Y. Wang, Y.-Q. Li, Q. Wu, and Z.-F. Cui, Nucl. Fusion 67, 016026 (2027), https://doi.org/10.1088/1741-4326/aeb818,
   license CC BY 4.0.
   Used: cross-section coefficients, transcribed to Python in `src/cross_sections.py` and
   `validation/second_implementation.py`; values read from Figs. 3, 8, and 9 (all three curves of Fig. 9), in
   `scripts/wang_diagnostic.py` and `figures/wang_*.csv`.
3. S. V. Putvinski, D. D. Ryutov, and P. N. Yushmanov, Nucl. Fusion 59, 076018 (2019),
   https://doi.org/10.1088/1741-4326/ab1a60.
   Used: values at 12 temperatures read from Fig. 4 and the cross-section curve (65 points) read from Fig. 2,
   in `scripts/putvinski_factor.py`, `figures/putvinski_*.csv`, and `figures/published_margins.csv`.
4. A. Yu. Chirkov and K. D. Kazakov, Plasma 6, 379 (2023), https://doi.org/10.3390/plasma6030026, license CC BY 4.0.
   Used: four maxima read from Fig. 4, one value read from Fig. 6(b), and five alpha densities read from Fig. 7, in
   `scripts/published_margins.py` and `figures/published_*.csv`.
5. R. A. Arndt, D. D. Long, and L. D. Roper, Nucl. Phys. A 209, 429 (1973), https://doi.org/10.1016/0375-9474(73)90837-3,
   as tabulated by R. Higa, EPJ Web Conf. 3, 06001 (2010), https://doi.org/10.1051/epjconf/20100306001 (S1/2 and P3/2,
   with the shape parameter), and by S. König, D. Lee, and H.-W. Hammer, J. Phys. G: Nucl. Part. Phys. 40, 045106 (2013)
   (P1/2).
   Used: effective-range parameters of proton–⁴He scattering, in `src/alpha_p_elastic.py` and
   `validation/proton_distribution.py`.
6. H. Xie, Plasma Phys. Control. Fusion 66, 125005 (2024), https://doi.org/10.1088/1361-6587/ad877f.
   Used: fit coefficients of the bremsstrahlung formula, in `scripts/brems_crosscheck.py`.

Formulas and single values from other publications are cited where they are used. The manuscript files in `docs/` are not
covered by the MIT License either.
