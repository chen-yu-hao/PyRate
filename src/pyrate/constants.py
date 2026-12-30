"""Physical constants and unit factors used throughout PyRate.

The defining SI constants are exact.  Keeping them in one module avoids the
silent mixture of cgs, atomic, and SI units that is common in legacy kinetics
codes.
"""

from __future__ import annotations

import math

# Exact SI defining constants.
BOLTZMANN_J_K = 1.380_649e-23
PLANCK_J_S = 6.626_070_15e-34
HBAR_J_S = PLANCK_J_S / (2.0 * math.pi)
AVOGADRO_MOL = 6.022_140_76e23
LIGHT_SPEED_M_S = 299_792_458.0
GAS_CONSTANT_J_MOL_K = BOLTZMANN_J_K * AVOGADRO_MOL

# Unit conversions (CODATA 2018 self-consistent values).
AMU_KG = 1.660_539_066_60e-27
ELECTRON_MASS_KG = 9.109_383_701_5e-31
AMU_ELECTRON_MASS = AMU_KG / ELECTRON_MASS_KG
ANGSTROM_M = 1.0e-10
BOHR_M = 5.291_772_109_03e-11
BOHR_ANGSTROM = BOHR_M / ANGSTROM_M
HARTREE_J = 4.359_744_722_207_1e-18
HARTREE_KJ_MOL = HARTREE_J * AVOGADRO_MOL / 1000.0
CAL_TO_J = 4.184
KCAL_TO_J = 4_184.0
KCAL_TO_KJ = CAL_TO_J
HARTREE_KCAL_MOL = HARTREE_KJ_MOL / CAL_TO_J
WAVENUMBER_TO_J = PLANCK_J_S * LIGHT_SPEED_M_S * 100.0
WAVENUMBER_TO_KJ_MOL = WAVENUMBER_TO_J * AVOGADRO_MOL / 1000.0
HARTREE_CM1 = HARTREE_J / WAVENUMBER_TO_J
BAR_PA = 100_000.0
ATM_PA = 101_325.0

DEFAULT_STANDARD_PRESSURE_PA = BAR_PA


def standard_concentration_mol_m3(
    temperature_k: float, pressure_pa: float = DEFAULT_STANDARD_PRESSURE_PA
) -> float:
    """Return the ideal-gas standard concentration ``p/(R T)`` in mol m⁻³."""

    if not math.isfinite(temperature_k) or temperature_k <= 0.0:
        raise ValueError("temperature must be finite and positive")
    if not math.isfinite(pressure_pa) or pressure_pa <= 0.0:
        raise ValueError("pressure must be finite and positive")
    return pressure_pa / (GAS_CONSTANT_J_MOL_K * temperature_k)


def standard_volume_per_molecule_m3(
    temperature_k: float, pressure_pa: float = DEFAULT_STANDARD_PRESSURE_PA
) -> float:
    """Return the ideal-gas volume per molecule at the standard pressure."""

    if not math.isfinite(temperature_k) or temperature_k <= 0.0:
        raise ValueError("temperature must be finite and positive")
    if not math.isfinite(pressure_pa) or pressure_pa <= 0.0:
        raise ValueError("pressure must be finite and positive")
    return BOLTZMANN_J_K * temperature_k / pressure_pa
