"""Microcanonical state-counting and variational (μVT / US) helpers."""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence

import numpy as np
import numpy.typing as npt

from .constants import (
    AMU_KG,
    ANGSTROM_M,
    BOLTZMANN_J_K,
    PLANCK_J_S,
    WAVENUMBER_TO_J,
    WAVENUMBER_TO_KJ_MOL,
)
from .geometry import rotor_geometry
from .models import ReactionPath, Species
from .native import beyer_swinehart
from .partition import zero_point_energy_kj_mol

FloatArray = npt.NDArray[np.float64]

_ZERO_MOMENT_AMU_A2 = 1.0e-12
_MAX_GRAIN_COUNT = 50_000_000


def _safe_grain_count(maximum_energy_cm1: float, grain_cm1: float) -> int:
    ratio = maximum_energy_cm1 / grain_cm1
    eps_pad = 4.0 * float(np.finfo(np.float64).eps) * max(1.0, ratio)
    if ratio > float(_MAX_GRAIN_COUNT):
        raise ValueError("requested energy grid exceeds maximum supported bin count")
    grain_count = int(math.floor(ratio + eps_pad)) + 1
    if grain_count > _MAX_GRAIN_COUNT:
        raise ValueError("requested energy grid exceeds maximum supported bin count")
    return grain_count


def vibrational_density_of_states(
    frequencies_cm1: Iterable[float],
    grain_cm1: float,
    maximum_energy_cm1: float,
) -> tuple[FloatArray, FloatArray]:
    """Return energy grains and Beyer–Swinehart vibrational state counts.

    Frequencies at or below zero are ignored.
    """

    if not math.isfinite(grain_cm1) or grain_cm1 <= 0.0:
        raise ValueError("grain_cm1 must be finite and positive")
    if not math.isfinite(maximum_energy_cm1) or maximum_energy_cm1 < 0.0:
        raise ValueError("maximum_energy_cm1 cannot be negative and must be finite")

    freqs = tuple(float(value) for value in frequencies_cm1)
    if any(not math.isfinite(value) for value in freqs):
        raise ValueError("frequencies_cm1 must contain finite values")

    grain_count = _safe_grain_count(maximum_energy_cm1, grain_cm1)
    energies = np.asarray(
        np.arange(grain_count, dtype=np.float64) * grain_cm1, dtype=np.float64
    )
    density = np.asarray(
        beyer_swinehart(freqs, grain_cm1, grain_count), dtype=np.float64
    )
    return energies, density


def vibrational_sum_of_states(
    frequencies_cm1: Iterable[float],
    grain_cm1: float,
    maximum_energy_cm1: float,
) -> tuple[FloatArray, FloatArray]:
    """Return energy grains and cumulative Beyer–Swinehart vibrational sum of states N_vib(E)."""

    energies, density = vibrational_density_of_states(
        frequencies_cm1, grain_cm1, maximum_energy_cm1
    )
    return energies, np.asarray(np.cumsum(density), dtype=np.float64)


def _causal_convolve(a: FloatArray, b: FloatArray) -> FloatArray:
    """Return the first ``len(a)`` samples of the causal linear convolution of ``a`` and ``b``.

    Direct time-domain convolution (with a sparse fast path for few-mode densities)
    preserves full relative floating-point precision in the low-energy threshold
    bins even when high-energy state densities grow by 10+ orders of magnitude.
    """

    n = int(a.size)
    if n == 0:
        return np.zeros(0, dtype=np.float64)
    nonzero_indices = np.flatnonzero(a)
    if nonzero_indices.size == 0:
        return np.zeros(n, dtype=np.float64)
    if nonzero_indices.size <= 32:
        out = np.zeros(n, dtype=np.float64)
        for idx_val in nonzero_indices:
            shift = int(idx_val)
            out[shift:] += float(a[shift]) * b[: n - shift]
        return out
    return np.asarray(np.convolve(a, b)[:n], dtype=np.float64)


def _active_rovibrational_table(
    species: Species,
    grain_cm1: float,
    active_grains: int,
) -> FloatArray:
    if active_grains <= 0:
        return np.zeros(0, dtype=np.float64)
    if active_grains > _MAX_GRAIN_COUNT:
        raise ValueError("requested energy grid exceeds maximum supported bin count")

    vib_density = np.asarray(
        beyer_swinehart(species.positive_frequencies_cm1, grain_cm1, active_grains),
        dtype=np.float64,
    )
    geometry = rotor_geometry(species)
    sigma = float(species.symmetry_number)
    if species.electronic_states:
        min_e = min(state.energy_kj_mol for state in species.electronic_states)
        g_elec = float(
            sum(
                state.degeneracy
                for state in species.electronic_states
                if state.energy_kj_mol == min_e
            )
        )
    else:
        g_elec = 1.0

    if geometry.rotor_type == "atomic":
        return np.asarray(g_elec * np.cumsum(vib_density), dtype=np.float64)

    m0, m1, m2 = geometry.moments_amu_a2
    conversion = AMU_KG * (ANGSTROM_M**2)
    grain_j = WAVENUMBER_TO_J * grain_cm1
    # Half-grain midpoint offset gives second-order Laplace transform recovery of Q_rot(T).
    e_rot_j = (np.arange(active_grains, dtype=np.float64) + 0.5) * grain_j
    eight_pi2_over_h2 = 8.0 * (math.pi**2) / (PLANCK_J_S**2)

    if geometry.rotor_type == "linear":
        if m2 <= _ZERO_MOMENT_AMU_A2:
            raise ValueError(f"linear species {species.name!r} has zero rotational inertia")
        inertia_amu_a2 = 0.5 * (m1 + m2) if m1 > 1.0e-12 * m2 else m2
        inertia_si = inertia_amu_a2 * conversion
        n_rot = (eight_pi2_over_h2 * inertia_si / sigma) * e_rot_j
    else:
        if (
            m0 <= _ZERO_MOMENT_AMU_A2
            or m1 <= _ZERO_MOMENT_AMU_A2
            or m2 <= _ZERO_MOMENT_AMU_A2
        ):
            raise ValueError(
                f"nonlinear species {species.name!r} requires three nonzero moments"
            )
        # Classical 3D asymmetric-top rotational sum of states:
        # N_rot(E) = (4 / (3 * sigma)) * (8 * pi^2 / h^2)^(3/2) * sqrt(I_A * I_B * I_C) * E^(3/2)
        #          = (64 * sqrt(2) * pi^3 / (3 * sigma * h^3)) * sqrt(I_A * I_B * I_C) * E^(3/2),
        # matching Laplace-Stieltjes transform Q_rot(T) in partition.log_rotational_partition.
        sqrt_prod_i_si = math.sqrt(m0 * m1 * m2) * (conversion**1.5)
        coeff = (4.0 / (3.0 * sigma)) * (eight_pi2_over_h2**1.5) * sqrt_prod_i_si
        n_rot = np.asarray(coeff * np.power(e_rot_j, 1.5), dtype=np.float64)

    return np.asarray(g_elec * _causal_convolve(vib_density, n_rot), dtype=np.float64)


def rovibrational_sum_of_states(
    species: Species,
    energies_cm1: FloatArray | Sequence[float],
    grain_cm1: float,
    *,
    reference_vag_kj_mol: float = 0.0,
) -> FloatArray:
    """Return the rovibrational-electronic sum of states N^GT(E) on an energy grid.

    ``energies_cm1`` is measured above ``reference_vag_kj_mol``.  At each grain,
    the Beyer–Swinehart vibrational density of states is convolved with the
    rigid-rotor rotational sum of states and weighted by the ground electronic
    degeneracy.
    """

    if not math.isfinite(grain_cm1) or grain_cm1 <= 0.0:
        raise ValueError("grain_cm1 must be finite and positive")
    if not math.isfinite(reference_vag_kj_mol):
        raise ValueError("reference_vag_kj_mol must be finite")

    energies_arr = np.asarray(energies_cm1, dtype=np.float64)
    if energies_arr.ndim != 1 or np.any(~np.isfinite(energies_arr)):
        raise ValueError("energies_cm1 must be a finite 1D array")
    n_grains = int(energies_arr.size)
    if n_grains == 0:
        return np.zeros(0, dtype=np.float64)

    vag_kj_mol = species.electronic_energy_kj_mol + zero_point_energy_kj_mol(species)
    shift_cm1 = (vag_kj_mol - reference_vag_kj_mol) / WAVENUMBER_TO_KJ_MOL
    scale_cm1 = max(float(np.max(np.abs(energies_arr))), abs(shift_cm1), grain_cm1)
    tol = 16.0 * float(np.finfo(np.float64).eps) * scale_cm1

    is_unshifted_standard_grid = (
        abs(shift_cm1) <= tol
        and abs(float(energies_arr[0])) <= tol
        and (
            n_grains == 1
            or np.allclose(
                energies_arr,
                np.arange(n_grains, dtype=np.float64) * grain_cm1,
                rtol=1.0e-12,
                atol=tol,
            )
        )
    )
    if is_unshifted_standard_grid:
        return _active_rovibrational_table(species, grain_cm1, n_grains)

    e_avail = energies_arr - shift_cm1
    valid_mask = e_avail >= -tol
    if not np.any(valid_mask):
        return np.zeros(n_grains, dtype=np.float64)

    max_avail = max(0.0, float(np.max(e_avail[valid_mask])))
    table_size = _safe_grain_count(max_avail, grain_cm1)
    table = _active_rovibrational_table(species, grain_cm1, table_size)

    result = np.zeros(n_grains, dtype=np.float64)
    scaled = np.maximum(0.0, e_avail[valid_mask]) / grain_cm1
    eps_arr = 4.0 * float(np.finfo(np.float64).eps) * np.maximum(1.0, scaled)
    indices = np.minimum(table_size - 1, np.floor(scaled + eps_arr).astype(np.intp))
    result[valid_mask] = table[indices]
    return result


def _unified_statistical_sum_of_states_1d(n_of_s: FloatArray) -> float:
    """Compute Miller's microcanonical unified statistical N^US(E) across s at fixed E."""

    # If any dividing surface along the reaction path is classically closed (N(E, s) <= 0),
    # microcanonical flux through the path vanishes (0 <= N^US(E) <= N^muVT(E) = 0).
    if n_of_s.size == 0 or np.any(n_of_s <= 0.0):
        return 0.0
    n_min_global = float(np.min(n_of_s))

    # Local minima of N(E, s) correspond to bottlenecks (strict local maxima of 1 / N(E, s),
    # handling flat plateaus without mistaking monotonic steps for local maxima).
    inv_n = 1.0 / n_of_s
    size = int(inv_n.size)
    max_indices: list[int] = []
    idx = 1
    while idx < size - 1:
        end = idx
        while end + 1 < size and inv_n[end + 1] == inv_n[idx]:
            end += 1
        if end < size - 1 and inv_n[idx] > inv_n[idx - 1] and inv_n[end] > inv_n[end + 1]:
            max_indices.append(idx)
        idx = end + 1

    if len(max_indices) <= 1:
        return n_min_global

    inv_us = sum(float(inv_n[m_idx]) for m_idx in max_indices)
    for k in range(len(max_indices) - 1):
        left = max_indices[k]
        right = max_indices[k + 1]
        min_inv = float(np.min(inv_n[left : right + 1]))
        inv_us -= min_inv
    return 1.0 / inv_us if inv_us > 0.0 else n_min_global


def _log_boltzmann_integral(
    n_curve: FloatArray, energies_cm1: FloatArray, kt_cm1: float
) -> float:
    """Return log(sum_m N(E_m) * exp(-E_m / kT)) without overflow or underflow."""

    mask = n_curve > 0.0
    if not np.any(mask):
        return -math.inf
    log_terms = np.log(n_curve[mask]) - energies_cm1[mask] / kt_cm1
    max_log = float(np.max(log_terms))
    if not math.isfinite(max_log):
        return -math.inf
    return max_log + math.log(float(np.sum(np.exp(log_terms - max_log))))


def microcanonical_path_factors(
    path: ReactionPath,
    temperature_k: float,
    *,
    grain_cm1: float = 25.0,
) -> tuple[float, float]:
    """Return ``(gamma_muvt, gamma_us)`` relative to the minimum-flux dividing surface.

    ``gamma_muvt = k^muVT(T) / k^CVT(T) <= 1`` and ``gamma_us = k^US(T) / k^CVT(T) <= 1``
    are computed by Boltzmann-integrating the microcanonical sum of states
    ``N^GT(E, s)`` along the reaction path.
    """

    if not math.isfinite(temperature_k) or temperature_k <= 0.0:
        raise ValueError("temperature must be finite and positive")
    if not math.isfinite(grain_cm1) or grain_cm1 <= 0.0:
        raise ValueError("grain_cm1 must be finite and positive")

    vag_values = [
        pt.dividing_surface.electronic_energy_kj_mol
        + zero_point_energy_kj_mol(pt.dividing_surface)
        for pt in path.points
    ]
    vag_min = min(vag_values)
    vag_max = max(vag_values)
    kt_cm1 = (BOLTZMANN_J_K * temperature_k) / WAVENUMBER_TO_J
    span_cm1 = max(0.0, (vag_max - vag_min) / WAVENUMBER_TO_KJ_MOL)
    max_energy_cm1 = max(2000.0, span_cm1 + 16.0 * kt_cm1)
    target_grain = min(grain_cm1, max(1.0, 0.25 * kt_cm1))
    effective_grain = max(target_grain, max_energy_cm1 / 4000.0)

    energies_cm1, _ = vibrational_density_of_states((), effective_grain, max_energy_cm1)
    n_matrix = np.vstack(
        [
            rovibrational_sum_of_states(
                pt.dividing_surface,
                energies_cm1,
                effective_grain,
                reference_vag_kj_mol=vag_min,
            )
            for pt in path.points
        ]
    )

    # Overflow/underflow-safe thermal integral for each fixed dividing surface s_k
    log_surface_integrals = [
        _log_boltzmann_integral(n_matrix[row_idx], energies_cm1, kt_cm1)
        for row_idx in range(int(n_matrix.shape[0]))
    ]
    min_log_surface = min(log_surface_integrals)
    if not math.isfinite(min_log_surface):
        return 1.0, 1.0

    n_muvt = np.min(n_matrix, axis=0)
    log_muvt = _log_boltzmann_integral(n_muvt, energies_cm1, kt_cm1)
    if not math.isfinite(log_muvt):
        return 0.0, 0.0
    gamma_muvt = min(1.0, max(0.0, math.exp(min(0.0, log_muvt - min_log_surface))))

    n_cols = int(n_matrix.shape[1])
    n_us = np.array(
        [
            _unified_statistical_sum_of_states_1d(n_matrix[:, col])
            for col in range(n_cols)
        ],
        dtype=np.float64,
    )
    log_us = _log_boltzmann_integral(n_us, energies_cm1, kt_cm1)
    if not math.isfinite(log_us):
        return gamma_muvt, 0.0
    gamma_us = min(gamma_muvt, max(0.0, math.exp(min(0.0, log_us - min_log_surface))))
    return gamma_muvt, gamma_us
