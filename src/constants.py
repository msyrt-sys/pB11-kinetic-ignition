"""
constants.py — physical constants shared by all modules.

Units: CGS (cm, g, s, erg) with energies and temperatures in keV.
Masses: atomic masses from AME2020, electrons removed for bare nuclei.
Fundamental constants: CODATA 2018.
"""

# unit conversions
u_to_MeV = 931.49410242          # MeV per atomic mass unit
u_to_keV = u_to_MeV * 1000
amu_g = 1.66053906660e-24        # g
keV_to_erg = 1.602176634e-9
barn_cm2 = 1e-24
fm2_to_cm2 = 1e-26

# fundamental constants
alpha_fs = 1.0 / 137.035999084
c_cm = 2.99792458e10             # cm/s
hbar_erg_s = 1.054571817e-27
hbar_c_MeV_fm = 197.3269804
e_esu = 4.803204713e-10          # statcoulomb
m_e_g = 9.1093837015e-28         # g
m_e_u = 5.48579909065e-4         # u
E_rest_keV = m_e_g * c_cm**2 / keV_to_erg      # m_e c^2 = 511.0 keV
sigma_T_cm2 = 6.6524587321e-25   # Thomson cross section

# atomic masses (u)
m_H1_u = 1.007825031898
m_B11_u = 11.009305166
m_He4_u = 4.002603254130

# bare nuclei
m_p_u = m_H1_u - m_e_u
m_B11_nuc_u = m_B11_u - 5 * m_e_u
m_alpha_u = m_He4_u - 2 * m_e_u
m_p_g = m_p_u * amu_g
m_B_g = m_B11_nuc_u * amu_g
m_alpha_g = m_alpha_u * amu_g

# charge numbers
Z_p, Z_B, Z_alpha = 1, 5, 2

# p + 11B -> 3 alpha
mu_pB11_u = m_p_u * m_B11_nuc_u / (m_p_u + m_B11_nuc_u)
mu_pB11_keV = mu_pB11_u * u_to_keV
mu_pB11_g = mu_pB11_u * amu_g
Q_pB11_keV = (m_H1_u + m_B11_u - 3 * m_He4_u) * u_to_keV      # 8681.9 keV
