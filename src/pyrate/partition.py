"""Rigid-rotor, harmonic/Morse-oscillator, and hindered-rotor partition functions."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .constants import (
    AMU_KG,
    ANGSTROM_M,
    AVOGADRO_MOL,
    BOLTZMANN_J_K,
    DEFAULT_STANDARD_PRESSURE_PA,
    GAS_CONSTANT_J_MOL_K,
    LIGHT_SPEED_M_S,
    PLANCK_J_S,
    WAVENUMBER_TO_J,
    WAVENUMBER_TO_KJ_MOL,
)
from .geometry import rotor_geometry
from .models import HinderedRotor, Species
from .native import harmonic_log_partition

_ZERO_MOMENT_AMU_A2 = 1.0e-12
_MAX_EXP_ARG = 709.782712893384


@dataclass(frozen=True, slots=True)
class PartitionComponents:
    """Natural logarithms of dimensionless molecular partition functions."""

    translational: float
    rotational: float
    vibrational: float
    electronic: float

    @property
    def total(self) -> float:
        return self.translational + self.rotational + self.vibrational + self.electronic

    def as_dict(self) -> dict[str, float]:
        return {
            "log_q_trans": self.translational,
            "log_q_rot": self.rotational,
            "log_q_vib": self.vibrational,
            "log_q_elec": self.electronic,
            "log_q_total": self.total,
        }


def _validate_positive_temperature(temperature_k: float) -> None:
    if not math.isfinite(temperature_k) or temperature_k <= 0.0:
        raise ValueError("temperature must be finite and positive")


def log_translational_partition(
    mass_amu: float,
    temperature_k: float,
    standard_pressure_pa: float = DEFAULT_STANDARD_PRESSURE_PA,
) -> float:
    """Log ideal-gas translational partition function at a standard pressure."""

    if not math.isfinite(mass_amu) or mass_amu <= 0.0:
        raise ValueError("mass_amu must be finite and positive")
    if (
        not math.isfinite(temperature_k)
        or temperature_k <= 0.0
        or not math.isfinite(standard_pressure_pa)
        or standard_pressure_pa <= 0.0
    ):
        raise ValueError("temperature and standard pressure must be finite and positive")
    mass_kg = mass_amu * AMU_KG
    log_density_factor = 1.5 * (
        math.log(2.0 * math.pi * BOLTZMANN_J_K)
        + math.log(mass_kg)
        + math.log(temperature_k)
        - 2.0 * math.log(PLANCK_J_S)
    )
    log_volume = (
        math.log(BOLTZMANN_J_K) + math.log(temperature_k) - math.log(standard_pressure_pa)
    )
    return log_density_factor + log_volume


def log_rotational_partition(species: Species, temperature_k: float) -> float:
    """Log classical rigid-rotor partition function including symmetry number."""

    _validate_positive_temperature(temperature_k)
    geometry = rotor_geometry(species)
    sigma = float(species.symmetry_number)
    if geometry.rotor_type == "atomic":
        return 0.0

    m0, m1, m2 = geometry.moments_amu_a2
    conversion = AMU_KG * (ANGSTROM_M**2)
    log_prefactor = (
        math.log(8.0 * (math.pi**2) * BOLTZMANN_J_K)
        + math.log(temperature_k)
        - 2.0 * math.log(PLANCK_J_S)
    )

    if geometry.rotor_type == "linear":
        if m2 <= _ZERO_MOMENT_AMU_A2:
            raise ValueError(f"linear species {species.name!r} has zero rotational inertia")
        # Average the two perpendicular principal moments (m1, m2), never the parallel axis m0.
        inertia_amu_a2 = 0.5 * (m1 + m2) if m1 > 1.0e-12 * m2 else m2
        log_q_rot = log_prefactor + math.log(inertia_amu_a2 * conversion) - math.log(sigma)
    else:
        if (
            m0 <= _ZERO_MOMENT_AMU_A2
            or m1 <= _ZERO_MOMENT_AMU_A2
            or m2 <= _ZERO_MOMENT_AMU_A2
        ):
            raise ValueError(
                f"nonlinear species {species.name!r} requires three nonzero moments"
            )
        log_moments_si = (
            math.log(m0 * conversion)
            + math.log(m1 * conversion)
            + math.log(m2 * conversion)
        )
        log_q_rot = (
            0.5 * math.log(math.pi)
            + 1.5 * log_prefactor
            + 0.5 * log_moments_si
            - math.log(sigma)
        )

    if not math.isfinite(log_q_rot):
        raise ValueError(f"invalid rotational partition function for {species.name!r}")
    return log_q_rot


def _bessel_i0_power_series(x: float) -> float:
    """Return exp(-x) * I_0(x) to machine precision for 0 <= x <= 30."""

    half_x_sq = 0.25 * x * x
    term = 1.0
    total = 1.0
    k = 1
    while term > 1.0e-16 * total:
        term *= half_x_sq / float(k * k)
        total += term
        k += 1
    return math.exp(-x) * total


def _sqrt_2pi_u_scaled_bessel_i0(u: float) -> float:
    """Return sqrt(2 * pi * u) * exp(-u) * I_0(u) accurately for all u > 0."""

    x = abs(float(u))
    if x <= 30.0:
        return math.sqrt(2.0 * math.pi * x) * _bessel_i0_power_series(x)
    # Asymptotic series: 1 + 1/(8x) + 9/(128x^2) + ... (converges to <1e-16 in <=16 terms)
    inv_8x = 0.125 / x
    term = 1.0
    total = 1.0
    for k in range(1, 21):
        odd = float(2 * k - 1)
        term *= (odd * odd * inv_8x) / float(k)
        total += term
        if abs(term) < 1.0e-16 * total:
            break
    return total


def _scaled_bessel_i0(u: float) -> float:
    """Return exp(-u) * I_0(u) to double precision for u >= 0."""

    x = abs(float(u))
    if not math.isfinite(x):
        if math.isnan(x):
            raise ValueError("u must not be NaN")
        return 0.0
    if x <= 30.0:
        return _bessel_i0_power_series(x)
    if x > 1.0e307:
        return 0.0
    return _sqrt_2pi_u_scaled_bessel_i0(x) / math.sqrt(2.0 * math.pi * x)


def morse_mode_log_partition(
    frequency_cm1: float, anharmonicity_cm1: float, temperature_k: float
) -> float:
    """Return log partition function for a 1D Morse oscillator relative to v=0."""

    _validate_positive_temperature(temperature_k)
    if not math.isfinite(frequency_cm1) or not math.isfinite(anharmonicity_cm1):
        raise ValueError("frequency_cm1 and anharmonicity_cm1 must be finite")
    if frequency_cm1 <= 0.0:
        return 0.0
    if anharmonicity_cm1 <= 0.0:
        return harmonic_log_partition((frequency_cm1,), temperature_k)

    v_max = max(0, int(math.floor(frequency_cm1 / (2.0 * anharmonicity_cm1) - 0.5)))
    if v_max == 0:
        return 0.0

    hc_over_kt = WAVENUMBER_TO_J / (BOLTZMANN_J_K * temperature_k)
    total = 1.0
    fast_limit = min(v_max, 512)
    converged = False
    for v in range(1, fast_limit + 1):
        delta_cm1 = v * frequency_cm1 - v * (v + 1) * anharmonicity_cm1
        if delta_cm1 <= 0.0:
            converged = True
            break
        exponent = -delta_cm1 * hc_over_kt
        if exponent < -745.0:
            converged = True
            break
        term = math.exp(exponent)
        total += term
        if term < 1.0e-16 * total:
            converged = True
            break

    if not converged and v_max > fast_limit:
        upper = min(v_max, 200_000)
        v_arr = np.arange(fast_limit + 1, upper + 1, dtype=np.float64)
        deltas = v_arr * frequency_cm1 - v_arr * (v_arr + 1.0) * anharmonicity_cm1
        positive_deltas = deltas[deltas > 0.0]
        if positive_deltas.size > 0:
            exponents = -positive_deltas * hc_over_kt
            valid_exponents = exponents[exponents >= -745.0]
            if valid_exponents.size > 0:
                total += float(np.sum(np.exp(valid_exponents)))

    return math.log(total)


def hindered_rotor_log_correction(
    rotor: HinderedRotor,
    temperature_k: float,
    *,
    scheme: str = "pitzer-gwinn",
) -> float:
    """Return log(Q_HR / Q_HO) for a 1D hindered internal rotor.

    Supported ``scheme`` values:
    - ``"pitzer-gwinn"`` (or ``"bes0"``): Pitzer–Gwinn / Polyrate BES0 factor.
    - ``"truhlar"`` (or ``"chuang-truhlar"``): Truhlar smooth tanh interpolation.
    - ``"mcclurg"``: McClurg–Flagan–Goddard ZPE-corrected Pitzer–Gwinn factor.
    """

    _validate_positive_temperature(temperature_k)
    method = scheme.strip().lower()
    if method not in {"pitzer-gwinn", "bes0", "truhlar", "chuang-truhlar", "mcclurg"}:
        raise ValueError(
            "scheme must be 'pitzer-gwinn' ('bes0'), 'truhlar' ('chuang-truhlar'), "
            f"or 'mcclurg', got {scheme!r}"
        )

    u = (rotor.barrier_kj_mol * 1000.0) / (2.0 * GAS_CONSTANT_J_MOL_K * temperature_k)
    freq_hz = LIGHT_SPEED_M_S * 100.0 * rotor.frequency_cm1
    sigma = float(rotor.symmetry_number)

    if rotor.moment_amu_angstrom2 is not None:
        inertia_kg_m2 = rotor.moment_amu_angstrom2 * AMU_KG * (ANGSTROM_M**2)
        if u > 0.0:
            barrier_j = rotor.barrier_kj_mol * 1000.0 / AVOGADRO_MOL
            nu_cos_hz = (sigma / (2.0 * math.pi)) * math.sqrt(
                barrier_j / (2.0 * inertia_kg_m2)
            )
            freq_ratio = freq_hz / nu_cos_hz
            pg_ratio = freq_ratio * _sqrt_2pi_u_scaled_bessel_i0(u)
            fr_over_ho = freq_ratio * math.sqrt(2.0 * math.pi * u)
        else:
            fr_over_ho = (freq_hz / sigma) * math.sqrt(
                8.0 * (math.pi**3) * inertia_kg_m2 / (BOLTZMANN_J_K * temperature_k)
            )
            pg_ratio = fr_over_ho
    elif u > 0.0:
        pg_ratio = _sqrt_2pi_u_scaled_bessel_i0(u)
        fr_over_ho = math.sqrt(2.0 * math.pi * u)
    else:
        pg_ratio = 1.0
        fr_over_ho = 1.0

    if method in {"truhlar", "chuang-truhlar"}:
        tanh_val = math.tanh(fr_over_ho) if fr_over_ho < 20.0 else 1.0
        return math.log(max(tanh_val, 1.0e-300))

    log_pg = math.log(max(pg_ratio, 1.0e-300))
    if method == "mcclurg":
        h_nu_j = WAVENUMBER_TO_J * rotor.frequency_cm1
        x = h_nu_j / (BOLTZMANN_J_K * temperature_k)
        barrier_j = rotor.barrier_kj_mol * 1000.0 / AVOGADRO_MOL
        r = barrier_j / h_nu_j
        # McClurg, Flagan & Goddard (J. Chem. Phys. 106, 6675, 1997; Erratum 111, 7163, 1999):
        # Free-rotor limit (r -> 0) gives +x/2 (cancelling harmonic ZPE 0.5*h*nu);
        # deep-well quartic limit (r >> 1) gives +x/(16*r).
        return log_pg + x / (2.0 + 16.0 * r)
    return log_pg


def log_vibrational_partition(species: Species, temperature_k: float) -> float:
    """Log vibrational partition function with optional Morse anharmonicity and hindered rotors."""

    _validate_positive_temperature(temperature_k)
    frequencies = species.positive_frequencies_cm1
    has_replacement = any(r.replaces_lowest_frequency for r in species.hindered_rotors)

    if not species.anharmonicities_cm1 and not has_replacement:
        total = harmonic_log_partition(frequencies, temperature_k)
        for rotor in species.hindered_rotors:
            total += hindered_rotor_log_correction(rotor, temperature_k)
        return total

    mode_contributions: list[float] = []
    for idx, freq in enumerate(frequencies):
        x_e = (
            species.anharmonicities_cm1[idx]
            if idx < len(species.anharmonicities_cm1)
            else 0.0
        )
        if x_e > 0.0:
            mode_contributions.append(morse_mode_log_partition(freq, x_e, temperature_k))
        else:
            mode_contributions.append(harmonic_log_partition((freq,), temperature_k))

    total = sum(mode_contributions)
    available_indices = sorted(range(len(frequencies)), key=lambda i: frequencies[i])

    for rotor in species.hindered_rotors:
        if rotor.replaces_lowest_frequency and available_indices:
            low_idx = available_indices.pop(0)
            total -= mode_contributions[low_idx]
            total += harmonic_log_partition((rotor.frequency_cm1,), temperature_k)
        total += hindered_rotor_log_correction(rotor, temperature_k)
    return total


def zero_point_energy_kj_mol(species: Species) -> float:
    """Return vibrational zero-point energy from positive frequencies (including anharmonicity)."""

    if not species.include_zpe:
        return 0.0
    frequencies = species.positive_frequencies_cm1
    mode_zpes_cm1: list[float] = []
    for idx, freq in enumerate(frequencies):
        zpe_mode = 0.5 * freq
        if (
            idx < len(species.anharmonicities_cm1)
            and species.anharmonicities_cm1[idx] > 0.0
        ):
            zpe_mode -= 0.25 * min(species.anharmonicities_cm1[idx], 0.5 * freq)
        mode_zpes_cm1.append(zpe_mode)

    zpe_cm1 = sum(mode_zpes_cm1)
    if any(r.replaces_lowest_frequency for r in species.hindered_rotors):
        available_indices = sorted(range(len(frequencies)), key=lambda i: frequencies[i])
        for rotor in species.hindered_rotors:
            if rotor.replaces_lowest_frequency and available_indices:
                low_idx = available_indices.pop(0)
                zpe_cm1 -= mode_zpes_cm1[low_idx]
                zpe_cm1 += 0.5 * rotor.frequency_cm1
    return WAVENUMBER_TO_KJ_MOL * zpe_cm1


def log_electronic_partition(species: Species, temperature_k: float) -> float:
    """Log electronic partition function relative to its lowest state."""

    _validate_positive_temperature(temperature_k)
    if not species.electronic_states:
        return 0.0
    min_energy = min(state.energy_kj_mol for state in species.electronic_states)
    inverse_rt = 1000.0 / (GAS_CONSTANT_J_MOL_K * temperature_k)
    partition = 0.0
    for state in species.electronic_states:
        delta_kj_mol = state.energy_kj_mol - min_energy
        exponent = -delta_kj_mol * inverse_rt
        if exponent >= -745.0:
            partition += float(state.degeneracy) * math.exp(exponent)
    if partition <= 0.0 or not math.isfinite(partition):
        raise ValueError(f"electronic partition function vanished for {species.name!r}")
    return math.log(partition)


def partition_components(
    species: Species,
    temperature_k: float,
    standard_pressure_pa: float = DEFAULT_STANDARD_PRESSURE_PA,
) -> PartitionComponents:
    """Return all standard-state partition-function components."""

    return PartitionComponents(
        translational=log_translational_partition(
            species.mass_amu, temperature_k, standard_pressure_pa
        ),
        rotational=log_rotational_partition(species, temperature_k),
        vibrational=log_vibrational_partition(species, temperature_k),
        electronic=log_electronic_partition(species, temperature_k),
    )


def standard_gibbs_energy_kj_mol(
    species: Species,
    temperature_k: float,
    standard_pressure_pa: float = DEFAULT_STANDARD_PRESSURE_PA,
) -> float:
    """Return the RRHO molecular standard Gibbs energy.

    The result includes the supplied electronic energy and, by default, the
    harmonic zero-point energy.  The finite-temperature contribution is
    ``-R T ln(q)`` with the translational partition function evaluated at the
    ideal-gas volume per molecule corresponding to ``standard_pressure_pa``.
    """

    log_partition = partition_components(
        species, temperature_k, standard_pressure_pa
    ).total
    thermal_kj_mol = GAS_CONSTANT_J_MOL_K * temperature_k * log_partition / 1000.0
    return (
        species.electronic_energy_kj_mol
        + zero_point_energy_kj_mol(species)
        - thermal_kj_mol
    )


def molecular_partition_function(
    species: Species,
    temperature_k: float,
    standard_pressure_pa: float = DEFAULT_STANDARD_PRESSURE_PA,
) -> float:
    """Return the full dimensionless standard-state molecular partition function."""

    log_total = partition_components(species, temperature_k, standard_pressure_pa).total
    if log_total >= _MAX_EXP_ARG:
        return math.inf
    if log_total < -745.0:
        return 0.0
    return math.exp(log_total)


def frequency_energy_j_per_molecule(frequency_cm1: float) -> float:
    """Convert a wavenumber to one quantum of energy per molecule."""

    if not math.isfinite(frequency_cm1):
        raise ValueError("frequency_cm1 must be finite")
    return abs(frequency_cm1) * WAVENUMBER_TO_J
