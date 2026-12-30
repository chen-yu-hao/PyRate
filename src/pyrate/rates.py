"""Conventional and variational transition-state-theory rate constants."""

from __future__ import annotations

import math
import sys
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from .constants import (
    AVOGADRO_MOL,
    BOLTZMANN_J_K,
    GAS_CONSTANT_J_MOL_K,
    LIGHT_SPEED_M_S,
    PLANCK_J_S,
    WAVENUMBER_TO_KJ_MOL,
    standard_concentration_mol_m3,
)
from .models import Reaction, ReactionPath, Species
from .native import RefinedMaximum, refine_maximum, refine_minimum
from .partition import standard_gibbs_energy_kj_mol, zero_point_energy_kj_mol
from .states import rovibrational_sum_of_states

_MAX_LOG_FLOAT = math.log(sys.float_info.max)
_MIN_LOG_FLOAT = -745.0


def _validate_temperature(temperature_k: float) -> None:
    if not math.isfinite(temperature_k) or temperature_k <= 0.0:
        raise ValueError("temperature must be positive")


def _exp_clamped(exponent: float) -> float:
    if exponent < _MIN_LOG_FLOAT:
        return 0.0
    if exponent > _MAX_LOG_FLOAT:
        return math.inf
    return math.exp(exponent)


@dataclass(frozen=True, slots=True)
class CvtRate:
    """Variational bottleneck and its rate constant in SI molar units."""

    coordinate: float
    activation_gibbs_kj_mol: float
    rate_si: float
    sampled_coordinate: float
    sampled_activation_gibbs_kj_mol: float
    fit_points: int


@dataclass(frozen=True, slots=True)
class CusRate:
    """Canonical Unified Statistical (CUS) rate constant and extrema."""

    rate_si: float
    maxima_coordinates: tuple[float, ...]
    maxima_gibbs_kj_mol: tuple[float, ...]
    minima_coordinates: tuple[float, ...]
    minima_gibbs_kj_mol: tuple[float, ...]

    @property
    def has_intermediate_well(self) -> bool:
        return len(self.minima_coordinates) > 0


def _reactant_gibbs_kj_mol(reaction: Reaction, temperature_k: float) -> float:
    _validate_temperature(temperature_k)
    return sum(
        standard_gibbs_energy_kj_mol(
            reactant, temperature_k, reaction.standard_pressure_pa
        )
        for reactant in reaction.reactants
    )


def activation_gibbs_kj_mol(
    reaction: Reaction, dividing_surface: Species, temperature_k: float
) -> float:
    """Return the standard Gibbs free energy of activation."""

    _validate_temperature(temperature_k)
    transition_gibbs = standard_gibbs_energy_kj_mol(
        dividing_surface, temperature_k, reaction.standard_pressure_pa
    )
    reactant_gibbs = _reactant_gibbs_kj_mol(reaction, temperature_k)
    return transition_gibbs - reactant_gibbs


def log_reaction_equilibrium_constants(
    reaction: Reaction,
    temperature_k: float,
    *,
    reactant_gibbs_kj_mol: float | None = None,
) -> tuple[float, float, float]:
    """Return ``(delta_g_rxn_kj_mol, ln(K_p), ln(K_c_si))`` without overflow/clamping."""

    _validate_temperature(temperature_k)
    if not reaction.products:
        raise ValueError("reaction_equilibrium_constants requires reaction.products")
    reactant_gibbs = (
        reactant_gibbs_kj_mol
        if reactant_gibbs_kj_mol is not None
        else _reactant_gibbs_kj_mol(reaction, temperature_k)
    )
    product_gibbs = sum(
        standard_gibbs_energy_kj_mol(p, temperature_k, reaction.standard_pressure_pa)
        for p in reaction.products
    )
    delta_g_kj_mol = product_gibbs - reactant_gibbs
    log_kp = -delta_g_kj_mol * 1000.0 / (GAS_CONSTANT_J_MOL_K * temperature_k)
    delta_nu = len(reaction.products) - len(reaction.reactants)
    c0 = standard_concentration_mol_m3(temperature_k, reaction.standard_pressure_pa)
    log_kc_si = log_kp + (delta_nu * math.log(c0) if delta_nu != 0 else 0.0)
    return delta_g_kj_mol, log_kp, log_kc_si


def reaction_equilibrium_constants(
    reaction: Reaction, temperature_k: float
) -> tuple[float, float, float]:
    """Return ``(delta_g_rxn_kj_mol, K_p, K_c_si)`` when products are defined."""

    delta_g_kj_mol, log_kp, log_kc_si = log_reaction_equilibrium_constants(
        reaction, temperature_k
    )
    return delta_g_kj_mol, _exp_clamped(log_kp), _exp_clamped(log_kc_si)


def log_tst_rate_si(
    activation_gibbs_kj_mol_value: float,
    temperature_k: float,
    molecularity: int,
    standard_pressure_pa: float,
) -> float:
    """Natural log of an Eyring rate in SI molar concentration units.

    Unimolecular output is s⁻¹.  Bimolecular output is m³ mol⁻¹ s⁻¹.
    Termolecular output is m⁶ mol⁻² s⁻¹.
    """

    _validate_temperature(temperature_k)
    if not math.isfinite(activation_gibbs_kj_mol_value):
        raise ValueError("activation_gibbs_kj_mol must be finite")
    if molecularity < 1:
        raise ValueError("molecularity must be positive")
    if molecularity not in {1, 2, 3}:
        raise NotImplementedError("only uni-, bi-, and termolecular rates are supported")
    log_prefactor = math.log(BOLTZMANN_J_K * temperature_k / PLANCK_J_S)
    log_boltzmann = -activation_gibbs_kj_mol_value * 1000.0 / (
        GAS_CONSTANT_J_MOL_K * temperature_k
    )
    concentration = standard_concentration_mol_m3(
        temperature_k, standard_pressure_pa
    )
    conc_term = (1 - molecularity) * math.log(concentration) if molecularity != 1 else 0.0
    return log_prefactor + log_boltzmann + conc_term


def tst_rate_from_activation_gibbs_si(
    activation_gibbs_kj_mol_value: float,
    temperature_k: float,
    molecularity: int,
    standard_pressure_pa: float,
) -> float:
    log_rate = log_tst_rate_si(
        activation_gibbs_kj_mol_value,
        temperature_k,
        molecularity,
        standard_pressure_pa,
    )
    return _exp_clamped(log_rate)


def _conventional_tst_with_log(
    reaction: Reaction,
    temperature_k: float,
    *,
    reactant_gibbs_kj_mol: float | None = None,
) -> tuple[float, float, float]:
    _validate_temperature(temperature_k)
    r_gibbs = (
        reactant_gibbs_kj_mol
        if reactant_gibbs_kj_mol is not None
        else _reactant_gibbs_kj_mol(reaction, temperature_k)
    )
    ts_gibbs = standard_gibbs_energy_kj_mol(
        reaction.transition_state, temperature_k, reaction.standard_pressure_pa
    )
    delta_g = ts_gibbs - r_gibbs
    log_rate = log_tst_rate_si(
        delta_g,
        temperature_k,
        reaction.molecularity,
        reaction.standard_pressure_pa,
    )
    return delta_g, _exp_clamped(log_rate), log_rate


def conventional_tst_rate_si(reaction: Reaction, temperature_k: float) -> tuple[float, float]:
    """Return ``(ΔG‡, k_TST)`` for the designated transition state."""

    delta_g, rate, _ = _conventional_tst_with_log(reaction, temperature_k)
    return delta_g, rate


def _path_activation_gibbs(
    reaction: Reaction,
    temperature_k: float,
    *,
    reactant_gibbs_kj_mol: float | None = None,
) -> tuple[list[float], list[float]]:
    if reaction.path is None:
        raise ValueError("reaction path is required")
    r_gibbs = (
        reactant_gibbs_kj_mol
        if reactant_gibbs_kj_mol is not None
        else _reactant_gibbs_kj_mol(reaction, temperature_k)
    )
    coordinates = [point.coordinate for point in reaction.path.points]
    activation_gibbs = [
        standard_gibbs_energy_kj_mol(
            point.dividing_surface, temperature_k, reaction.standard_pressure_pa
        )
        - r_gibbs
        for point in reaction.path.points
    ]
    return coordinates, activation_gibbs


def _cvt_from_path_gibbs(
    coordinates: Sequence[float],
    activation_gibbs: Sequence[float],
    reaction: Reaction,
    temperature_k: float,
) -> tuple[CvtRate, float]:
    refined: RefinedMaximum = refine_maximum(coordinates, activation_gibbs)
    sampled_index = refined.sample_index
    sampled_gibbs = activation_gibbs[sampled_index]
    # Guard against sub-ULP negative rounding in Vandermonde polynomial evaluation
    # so the variational bound DeltaG_CVT >= DeltaG_sampled holds to 0 ULP.
    best_gibbs = max(refined.value, sampled_gibbs)
    best_coord = (
        refined.coordinate
        if refined.value >= sampled_gibbs - 1.0e-12
        else coordinates[sampled_index]
    )
    log_rate = log_tst_rate_si(
        best_gibbs,
        temperature_k,
        reaction.molecularity,
        reaction.standard_pressure_pa,
    )
    cvt = CvtRate(
        coordinate=best_coord,
        activation_gibbs_kj_mol=best_gibbs,
        rate_si=_exp_clamped(log_rate),
        sampled_coordinate=coordinates[sampled_index],
        sampled_activation_gibbs_kj_mol=sampled_gibbs,
        fit_points=refined.fit_points,
    )
    return cvt, log_rate


def cvt_rate_si(reaction: Reaction, temperature_k: float) -> CvtRate:
    """Return the canonical variational rate from a reaction-path grid.

    The generalized free energy of activation is maximized along the path,
    which is equivalent to minimizing the generalized TST rate.  A local
    polynomial fit using up to five path points refines the sampled maximum.
    """

    _validate_temperature(temperature_k)
    if reaction.path is None:
        raise ValueError("CVT requires reaction.path")
    coordinates, activation_gibbs = _path_activation_gibbs(reaction, temperature_k)
    cvt, _ = _cvt_from_path_gibbs(coordinates, activation_gibbs, reaction, temperature_k)
    return cvt


def _equal_runs(values: Sequence[float]) -> list[tuple[int, int]]:
    runs: list[tuple[int, int]] = []
    n = len(values)
    start = 0
    while start < n:
        end = start
        while end + 1 < n and values[end + 1] == values[start]:
            end += 1
        runs.append((start, end))
        start = end + 1
    return runs


def _cus_from_path_gibbs(
    coordinates: Sequence[float],
    activation_gibbs: Sequence[float],
    reaction: Reaction,
    temperature_k: float,
    *,
    cvt_result: CvtRate,
    log_k_cvt_si: float,
    max_bottlenecks: int = 10,
) -> tuple[CusRate, float]:
    if max_bottlenecks < 1:
        raise ValueError("max_bottlenecks must be at least 1")

    n_pts = len(coordinates)
    runs = _equal_runs(activation_gibbs)
    peak_runs: list[tuple[int, int]] = [
        (rs, re)
        for rs, re in runs
        if rs > 0
        and re < n_pts - 1
        and activation_gibbs[rs] > activation_gibbs[rs - 1]
        and activation_gibbs[re] > activation_gibbs[re + 1]
    ]

    # Keep top `max_bottlenecks` local maxima ordered by coordinate (matching polyag.F:2773).
    if len(peak_runs) > max_bottlenecks:
        peak_runs = sorted(
            sorted(
                peak_runs,
                key=lambda pair: activation_gibbs[pair[0]],
                reverse=True,
            )[:max_bottlenecks],
            key=lambda pair: pair[0],
        )

    if len(peak_runs) <= 1:
        return (
            CusRate(
                rate_si=cvt_result.rate_si,
                maxima_coordinates=(cvt_result.coordinate,),
                maxima_gibbs_kj_mol=(cvt_result.activation_gibbs_kj_mol,),
                minima_coordinates=(),
                minima_gibbs_kj_mol=(),
            ),
            log_k_cvt_si,
        )

    max_coords: list[float] = []
    max_gibbs: list[float] = []
    for rs, re in peak_runs:
        if rs == re:
            idx = rs
            can_use_five = (
                1 < idx < n_pts - 2
                and activation_gibbs[idx - 2] <= activation_gibbs[idx - 1] < activation_gibbs[idx]
                and activation_gibbs[idx] > activation_gibbs[idx + 1] >= activation_gibbs[idx + 2]
            )
            if can_use_five:
                win_x: Sequence[float] = coordinates[idx - 2 : idx + 3]
                win_y: Sequence[float] = activation_gibbs[idx - 2 : idx + 3]
            else:
                win_x = coordinates[idx - 1 : idx + 2]
                win_y = activation_gibbs[idx - 1 : idx + 2]
        else:
            # Collapse flat-top plateau symmetrically so forward/reverse paths match identically.
            mid_x = 0.5 * (coordinates[rs] + coordinates[re])
            win_x = (coordinates[rs - 1], mid_x, coordinates[re + 1])
            win_y = (activation_gibbs[rs - 1], activation_gibbs[rs], activation_gibbs[re + 1])
        refined_max = refine_maximum(win_x, win_y)
        best_max_g = max(refined_max.value, activation_gibbs[rs])
        max_coords.append(refined_max.coordinate)
        max_gibbs.append(best_max_g)

    min_coords: list[float] = []
    min_gibbs: list[float] = []
    for k in range(len(peak_runs) - 1):
        left_end = peak_runs[k][1]
        right_start = peak_runs[k + 1][0]
        min_val = min(activation_gibbs[i] for i in range(left_end, right_start + 1))
        min_indices = [
            i for i in range(left_end, right_start + 1) if activation_gibbs[i] == min_val
        ]
        ms = min_indices[0]
        me = min_indices[-1]
        if ms == me and 0 < ms < n_pts - 1:
            can_use_five_min = (
                1 < ms < n_pts - 2
                and left_end <= ms - 2
                and ms + 2 <= right_start
                and activation_gibbs[ms - 2] >= activation_gibbs[ms - 1] > activation_gibbs[ms]
                and activation_gibbs[ms] < activation_gibbs[ms + 1] <= activation_gibbs[ms + 2]
            )
            if can_use_five_min:
                m_win_x: Sequence[float] = coordinates[ms - 2 : ms + 3]
                m_win_y: Sequence[float] = activation_gibbs[ms - 2 : ms + 3]
            else:
                m_win_x = coordinates[ms - 1 : ms + 2]
                m_win_y = activation_gibbs[ms - 1 : ms + 2]
            refined_min = refine_minimum(m_win_x, m_win_y)
            best_min_g = min(refined_min.value, min_val, max_gibbs[k], max_gibbs[k + 1])
            min_coords.append(refined_min.coordinate)
            min_gibbs.append(best_min_g)
        elif ms < me and ms > 0 and me < n_pts - 1:
            mid_min_x = 0.5 * (coordinates[ms] + coordinates[me])
            m_win_x = (coordinates[ms - 1], mid_min_x, coordinates[me + 1])
            m_win_y = (activation_gibbs[ms - 1], min_val, activation_gibbs[me + 1])
            refined_min = refine_minimum(m_win_x, m_win_y)
            best_min_g = min(refined_min.value, min_val, max_gibbs[k], max_gibbs[k + 1])
            min_coords.append(refined_min.coordinate)
            min_gibbs.append(best_min_g)
        else:
            mid_idx = (ms + me) // 2
            min_coords.append(coordinates[mid_idx])
            min_gibbs.append(min(min_val, max_gibbs[k], max_gibbs[k + 1]))

    # Log-space shifted harmonic sum:
    # k_GT(s_ref) / k_CUS = sum_i exp((G_max,i - G_ref)/(RT)) - sum_j exp((G_min,j - G_ref)/(RT))
    # Every exponent is <= 0 because G_ref = max(G_max,i) >= G_max,i >= G_min,j, preventing
    # all 1/k underflow/overflow at arbitrarily low temperatures or high barriers.
    g_ref = max(max_gibbs)
    inv_rt = 1000.0 / (GAS_CONSTANT_J_MOL_K * temperature_k)
    recrossing_denom = sum(math.exp((g - g_ref) * inv_rt) for g in max_gibbs) - sum(
        math.exp((g - g_ref) * inv_rt) for g in min_gibbs
    )
    log_k_ref = log_tst_rate_si(
        g_ref, temperature_k, reaction.molecularity, reaction.standard_pressure_pa
    )
    log_k_cus = (
        log_k_ref - math.log(recrossing_denom)
        if recrossing_denom > 1.0
        else log_k_ref
    )

    return (
        CusRate(
            rate_si=_exp_clamped(log_k_cus),
            maxima_coordinates=tuple(max_coords),
            maxima_gibbs_kj_mol=tuple(max_gibbs),
            minima_coordinates=tuple(min_coords),
            minima_gibbs_kj_mol=tuple(min_gibbs),
        ),
        log_k_cus,
    )


def cus_rate_si(
    reaction: Reaction,
    temperature_k: float,
    *,
    max_bottlenecks: int = 10,
) -> CusRate:
    """Return the Canonical Unified Statistical (CUS) rate constant (Polyrate cusspl).

    When a single free-energy maximum exists along ``s``, ``k^CUS(T) == k^CVT(T)``.
    When multiple local maxima separated by intermediate wells exist,
    ``1 / k^CUS = sum_i (1 / k^GT(s_max,i)) - sum_j (1 / k^GT(s_min,j))``.
    """

    _validate_temperature(temperature_k)
    if reaction.path is None:
        raise ValueError("CUS requires reaction.path")
    if max_bottlenecks < 1:
        raise ValueError("max_bottlenecks must be at least 1")
    coordinates, activation_gibbs = _path_activation_gibbs(reaction, temperature_k)
    cvt, log_k_cvt = _cvt_from_path_gibbs(
        coordinates, activation_gibbs, reaction, temperature_k
    )
    cus, _ = _cus_from_path_gibbs(
        coordinates,
        activation_gibbs,
        reaction,
        temperature_k,
        cvt_result=cvt,
        log_k_cvt_si=log_k_cvt,
        max_bottlenecks=max_bottlenecks,
    )
    return cus


def _unified_statistical_states_1d(n_of_s: npt.NDArray[np.float64]) -> float:
    """Compute Miller's microcanonical unified statistical N^US(E) across s at fixed E."""

    if n_of_s.size == 0 or bool(np.any(n_of_s <= 0.0)):
        return 0.0
    n_min_global = float(np.min(n_of_s))
    inv_n_list = [float(val) for val in (1.0 / n_of_s)]
    n_pts = len(inv_n_list)
    runs = _equal_runs(inv_n_list)
    peak_runs = [
        (rs, re)
        for rs, re in runs
        if rs > 0
        and re < n_pts - 1
        and inv_n_list[rs] > inv_n_list[rs - 1]
        and inv_n_list[re] > inv_n_list[re + 1]
    ]
    if len(peak_runs) <= 1:
        return n_min_global

    inv_ref = max(inv_n_list[rs] for rs, _ in peak_runs)
    if inv_ref <= 0.0 or not math.isfinite(inv_ref):
        return n_min_global
    scaled_denom = sum(inv_n_list[rs] / inv_ref for rs, _ in peak_runs)
    for k in range(len(peak_runs) - 1):
        left_end = peak_runs[k][1]
        right_start = peak_runs[k + 1][0]
        min_inv = min(inv_n_list[i] for i in range(left_end, right_start + 1))
        scaled_denom -= min_inv / inv_ref
    if scaled_denom <= 0.0:
        return n_min_global
    return min(n_min_global, 1.0 / (inv_ref * scaled_denom))


def _microcanonical_variational_factors(
    path: ReactionPath,
    temperature_k: float,
) -> tuple[float, float, float]:
    """Return ``(gamma_muvt, gamma_us, gamma_icvt)`` via overflow-free Laplace quadrature.

    Each surface's canonical sum-of-states Laplace transform is evaluated directly
    above its own threshold ``V_a^G(s_k)`` in log space (zero shift quantization or
    exponential overflow), while microcanonical ``N^muVT(E)``, ``N^US(E)``, and
    threshold-restricted ``N^ICVT`` are integrated over ``E in [V_a^AG, V_a^AG + 18 k_B T]``
    where ``exp(-(E - V_a^AG) / k_B T) <= 1``.
    """

    _validate_temperature(temperature_k)
    vag_values = [
        pt.dividing_surface.electronic_energy_kj_mol
        + zero_point_energy_kj_mol(pt.dividing_surface)
        for pt in path.points
    ]
    vag_max = max(vag_values)
    kt_cm1 = (BOLTZMANN_J_K * temperature_k) / (PLANCK_J_S * LIGHT_SPEED_M_S * 100.0)
    tail_cm1 = max(400.0, 18.0 * kt_cm1)
    grain_cm1 = max(1.0, min(25.0, 0.05 * kt_cm1), tail_cm1 / 800.0)
    n_tail = int(tail_cm1 // grain_cm1) + 1
    tail_energies_cm1 = np.arange(n_tail, dtype=np.float64) * grain_cm1

    # Exact bin-integrated Laplace weights int_{E_m}^{E_m + dE} beta exp(-beta E) dE
    bin_factor = -math.expm1(-grain_cm1 / kt_cm1)
    boltz_weights: npt.NDArray[np.float64] = (
        np.exp(-tail_energies_cm1 / kt_cm1) * bin_factor
    )

    log_surface_integrals: list[float] = []
    above_vag_max_rows: list[npt.NDArray[np.float64]] = []

    for pt, vag_k in zip(path.points, vag_values, strict=True):
        # 1. Surface s_k's unshifted internal sum of states on [0, tail_cm1]
        n_local = rovibrational_sum_of_states(
            pt.dividing_surface,
            tail_energies_cm1,
            grain_cm1,
            reference_vag_kj_mol=vag_k,
        )
        local_integral = float(np.dot(n_local, boltz_weights))
        delta_v_cm1 = max(0.0, (vag_max - vag_k) / WAVENUMBER_TO_KJ_MOL)
        if local_integral > 0.0:
            log_surface_integrals.append(
                (delta_v_cm1 / kt_cm1) + math.log(local_integral)
            )
        else:
            log_surface_integrals.append(math.inf)

        # 2. Surface s_k's sum of states at total energy E = V_a^AG + tail_energies_cm1
        if delta_v_cm1 <= 1.0e-12:
            above_vag_max_rows.append(n_local)
        else:
            max_needed_cm1 = delta_v_cm1 + tail_cm1 + grain_cm1
            local_grain = max(grain_cm1, max_needed_cm1 / 2400.0)
            n_grid = int(max_needed_cm1 // local_grain) + 1
            grid_cm1 = np.arange(n_grid, dtype=np.float64) * local_grain
            n_extended = rovibrational_sum_of_states(
                pt.dividing_surface,
                grid_cm1,
                local_grain,
                reference_vag_kj_mol=vag_k,
            )
            shifted_row = np.interp(
                delta_v_cm1 + tail_energies_cm1, grid_cm1, n_extended
            )
            above_vag_max_rows.append(shifted_row.astype(np.float64, copy=False))

    min_log_surface = min(log_surface_integrals)
    if not math.isfinite(min_log_surface):
        return 1.0, 1.0, 1.0

    n_above_matrix = np.vstack(above_vag_max_rows)

    # Threshold-restricted ICVT factor: min_s int_{V_a^AG}^inf N(E, s) exp(-E/kT) dE
    icvt_surface_integrals = n_above_matrix @ boltz_weights
    min_icvt_integral = float(np.min(icvt_surface_integrals))
    if min_icvt_integral > 0.0:
        gamma_icvt = min(
            1.0, max(0.0, _exp_clamped(math.log(min_icvt_integral) - min_log_surface))
        )
    else:
        gamma_icvt = 0.0

    # Microcanonical VTST factor: int_{V_a^AG}^inf min_s N(E, s) exp(-E/kT) dE
    n_muvt = np.min(n_above_matrix, axis=0)
    muvt_integral = float(np.dot(n_muvt, boltz_weights))
    if muvt_integral > 0.0:
        gamma_muvt = min(
            gamma_icvt,
            max(0.0, _exp_clamped(math.log(muvt_integral) - min_log_surface)),
        )
    else:
        gamma_muvt = 0.0

    # Microcanonical Unified Statistical (US) factor
    n_us = np.array(
        [
            _unified_statistical_states_1d(n_above_matrix[:, col])
            for col in range(n_above_matrix.shape[1])
        ],
        dtype=np.float64,
    )
    us_integral = float(np.dot(n_us, boltz_weights))
    if us_integral > 0.0:
        gamma_us = min(
            gamma_muvt,
            max(0.0, _exp_clamped(math.log(us_integral) - min_log_surface)),
        )
    else:
        gamma_us = 0.0

    return gamma_muvt, gamma_us, gamma_icvt


def icvt_rate_si(
    reaction: Reaction,
    temperature_k: float,
    *,
    cvt_result: CvtRate | None = None,
) -> float:
    """Return Improved Canonical Variational (ICVT) rate excluding sub-threshold states."""

    _validate_temperature(temperature_k)
    if reaction.path is None:
        raise ValueError("ICVT requires reaction.path")
    cvt = cvt_result if cvt_result is not None else cvt_rate_si(reaction, temperature_k)
    _, _, gamma_icvt = _microcanonical_variational_factors(reaction.path, temperature_k)
    return cvt.rate_si * gamma_icvt


def _muvt_and_us_with_logs(
    reaction: Reaction,
    temperature_k: float,
    *,
    cvt_result: CvtRate,
    log_k_cvt_si: float,
) -> tuple[float, float, float, float]:
    if reaction.path is None:
        raise ValueError("muVT/US requires reaction.path")
    gamma_muvt, gamma_us, _ = _microcanonical_variational_factors(
        reaction.path, temperature_k
    )
    log_muvt = (
        log_k_cvt_si + math.log(gamma_muvt) if gamma_muvt > 0.0 else -math.inf
    )
    log_us = log_k_cvt_si + math.log(gamma_us) if gamma_us > 0.0 else -math.inf
    k_muvt = (
        cvt_result.rate_si * gamma_muvt
        if 0.0 < cvt_result.rate_si < math.inf
        else _exp_clamped(log_muvt)
    )
    k_us = (
        cvt_result.rate_si * gamma_us
        if 0.0 < cvt_result.rate_si < math.inf
        else _exp_clamped(log_us)
    )
    return k_muvt, k_us, log_muvt, log_us


def muvt_and_us_rates_si(
    reaction: Reaction,
    temperature_k: float,
    *,
    cvt_result: CvtRate | None = None,
) -> tuple[float, float]:
    """Return ``(k_muvt_si, k_us_si)`` using microcanonical sum-of-states minimization."""

    _validate_temperature(temperature_k)
    if reaction.path is None:
        raise ValueError("muVT/US requires reaction.path")
    if cvt_result is not None:
        cvt = cvt_result
        log_k_cvt = log_tst_rate_si(
            cvt.activation_gibbs_kj_mol,
            temperature_k,
            reaction.molecularity,
            reaction.standard_pressure_pa,
        )
    else:
        coords, gibbs = _path_activation_gibbs(reaction, temperature_k)
        cvt, log_k_cvt = _cvt_from_path_gibbs(coords, gibbs, reaction, temperature_k)
    k_muvt, k_us, _, _ = _muvt_and_us_with_logs(
        reaction, temperature_k, cvt_result=cvt, log_k_cvt_si=log_k_cvt
    )
    return k_muvt, k_us


def canonical_rate_unit(molecularity: int) -> str:
    if molecularity < 1:
        raise ValueError("molecularity must be positive")
    if molecularity == 1:
        return "s^-1"
    if molecularity == 2:
        return "m^3 mol^-1 s^-1"
    return f"m^{3 * (molecularity - 1)} mol^{1 - molecularity} s^-1"


_UNIT_ORDERS: dict[str, int] = {
    "s^-1": 1,
    "m^3 mol^-1 s^-1": 2,
    "cm^3 mol^-1 s^-1": 2,
    "L mol^-1 s^-1": 2,
    "cm^3 molecule^-1 s^-1": 2,
    "m^3 molecule^-1 s^-1": 2,
    "m^6 mol^-2 s^-1": 3,
    "cm^6 mol^-2 s^-1": 3,
    "L^2 mol^-2 s^-1": 3,
    "cm^6 molecule^-2 s^-1": 3,
    "m^6 molecule^-2 s^-1": 3,
}

_UNIT_FACTORS_FROM_SI: dict[str, float] = {
    "s^-1": 1.0,
    "m^3 mol^-1 s^-1": 1.0,
    "cm^3 mol^-1 s^-1": 1.0e6,
    "L mol^-1 s^-1": 1.0e3,
    "cm^3 molecule^-1 s^-1": 1.0e6 / AVOGADRO_MOL,
    "m^3 molecule^-1 s^-1": 1.0 / AVOGADRO_MOL,
    "m^6 mol^-2 s^-1": 1.0,
    "cm^6 mol^-2 s^-1": 1.0e12,
    "L^2 mol^-2 s^-1": 1.0e6,
    "cm^6 molecule^-2 s^-1": 1.0e12 / (AVOGADRO_MOL * AVOGADRO_MOL),
    "m^6 molecule^-2 s^-1": 1.0 / (AVOGADRO_MOL * AVOGADRO_MOL),
}


def normalize_rate_unit(unit: str, molecularity: int) -> str:
    if molecularity < 1:
        raise ValueError("molecularity must be positive")
    if molecularity not in {1, 2, 3}:
        raise NotImplementedError("only uni-, bi-, and termolecular rate units are supported")
    normalized = " ".join(
        unit.strip()
        .lower()
        .replace("³", "^3")
        .replace("⁶", "^6")
        .replace("⁻", "-")
        .replace("¹", "1")
        .replace("²", "2")
        .replace("·", " ")
        .split()
    )
    aliases = {
        "auto": canonical_rate_unit(molecularity),
        "si": canonical_rate_unit(molecularity),
        "s-1": "s^-1",
        "s^-1": "s^-1",
        "sec-1": "s^-1",
        "sec^-1": "s^-1",
        "1/s": "s^-1",
        "m3 mol-1 s-1": "m^3 mol^-1 s^-1",
        "m^3 mol^-1 s^-1": "m^3 mol^-1 s^-1",
        "cm3 mol-1 s-1": "cm^3 mol^-1 s^-1",
        "cm^3 mol^-1 s^-1": "cm^3 mol^-1 s^-1",
        "l mol-1 s-1": "L mol^-1 s^-1",
        "l mol^-1 s-1": "L mol^-1 s^-1",
        "l mol^-1 s^-1": "L mol^-1 s^-1",
        "dm3 mol-1 s-1": "L mol^-1 s^-1",
        "dm^3 mol^-1 s^-1": "L mol^-1 s^-1",
        "cm3 molecule-1 s-1": "cm^3 molecule^-1 s^-1",
        "cm^3 molecule^-1 s^-1": "cm^3 molecule^-1 s^-1",
        "cm3 molecule-1 sec-1": "cm^3 molecule^-1 s^-1",
        "m3 molecule-1 s-1": "m^3 molecule^-1 s^-1",
        "m^3 molecule^-1 s^-1": "m^3 molecule^-1 s^-1",
        "m6 mol-2 s-1": "m^6 mol^-2 s^-1",
        "m^6 mol^-2 s^-1": "m^6 mol^-2 s^-1",
        "cm6 mol-2 s-1": "cm^6 mol^-2 s^-1",
        "cm^6 mol^-2 s^-1": "cm^6 mol^-2 s^-1",
        "l2 mol-2 s-1": "L^2 mol^-2 s^-1",
        "l^2 mol^-2 s-1": "L^2 mol^-2 s^-1",
        "l^2 mol^-2 s^-1": "L^2 mol^-2 s^-1",
        "dm6 mol-2 s-1": "L^2 mol^-2 s^-1",
        "dm^6 mol^-2 s^-1": "L^2 mol^-2 s^-1",
        "cm6 molecule-2 s-1": "cm^6 molecule^-2 s^-1",
        "cm^6 molecule^-2 s^-1": "cm^6 molecule^-2 s^-1",
        "m6 molecule-2 s-1": "m^6 molecule^-2 s^-1",
        "m^6 molecule^-2 s^-1": "m^6 molecule^-2 s^-1",
    }
    try:
        result = aliases[normalized]
    except KeyError as exc:
        raise ValueError(f"unsupported rate unit {unit!r}") from exc
    unit_order = _UNIT_ORDERS[result]
    if unit_order != molecularity:
        if molecularity == 1:
            raise ValueError("unimolecular rates must use s^-1")
        if molecularity == 2:
            raise ValueError("bimolecular rates require a second-order unit")
        raise ValueError("termolecular rates require a third-order unit")
    return result


def convert_rate_from_si(value: float, molecularity: int, unit: str) -> tuple[float, str]:
    """Convert a rate from SI molar units to a requested unit."""

    target = normalize_rate_unit(unit, molecularity)
    return value * _UNIT_FACTORS_FROM_SI[target], target
