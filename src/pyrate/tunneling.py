"""Tunneling corrections used by canonical and variational rate calculations."""

from __future__ import annotations

import bisect
import math
import sys
from collections.abc import Callable
from dataclasses import dataclass

from .constants import (
    AMU_KG,
    ANGSTROM_M,
    AVOGADRO_MOL,
    BOHR_ANGSTROM,
    BOLTZMANN_J_K,
    GAS_CONSTANT_J_MOL_K,
    HBAR_J_S,
    LIGHT_SPEED_M_S,
    PLANCK_J_S,
)
from .models import Reaction, ReactionPath, Species, TunnelingProfile
from .native import (
    refine_maximum,
    thermal_eckart_kappa,
    thermal_wkb_kappa,
    thermal_wkb_profile_kappa,
    wigner_kappa,
    wkb_exponent,
    wkb_exponent_profile,
)
from .partition import zero_point_energy_kj_mol

_MAX_LOG_FLOAT = math.log(sys.float_info.max)
_MIN_LOG_FLOAT = -745.0
_SUPPORTED_PATH_PROFILE_METHODS = frozenset({"zct", "mepsag", "wkb", "sct", "cd-scsag"})


def _validate_temperature(temperature_k: float) -> None:
    if not math.isfinite(temperature_k) or temperature_k <= 0.0:
        raise ValueError("temperature must be positive")


def _exp_clamped(exponent: float) -> float:
    if exponent < _MIN_LOG_FLOAT:
        return 0.0
    if exponent > _MAX_LOG_FLOAT:
        return math.inf
    return math.exp(exponent)


def _kemble_probability(gamma: float) -> float:
    if gamma > _MAX_LOG_FLOAT:
        return 0.0
    if gamma < -_MAX_LOG_FLOAT:
        return 1.0
    return 1.0 / (1.0 + math.exp(gamma))


@dataclass(frozen=True, slots=True)
class _PreparedTunnelingProfile:
    """Pre-converted SI barrier profile for allocation-free multi-T/E evaluations."""

    coordinates_m: tuple[float, ...]
    energies_j: tuple[float, ...]
    reduced_mass_kg: float
    masses_kg: tuple[float, ...] | None
    threshold_j: float
    vmax_j: float
    energy_grid_points: int

    @classmethod
    def from_profile(cls, profile: TunnelingProfile) -> _PreparedTunnelingProfile:
        coordinates_m = tuple(val * ANGSTROM_M for val in profile.coordinates_angstrom)
        energies_j = tuple(
            val * 1000.0 / AVOGADRO_MOL for val in profile.energies_kj_mol
        )
        masses_kg = (
            tuple(m * AMU_KG for m in profile.effective_masses_amu)
            if profile.effective_masses_amu is not None
            else None
        )
        return cls(
            coordinates_m=coordinates_m,
            energies_j=energies_j,
            reduced_mass_kg=profile.reduced_mass_amu * AMU_KG,
            masses_kg=masses_kg,
            threshold_j=max(energies_j[0], energies_j[-1]),
            vmax_j=max(energies_j),
            energy_grid_points=profile.energy_grid_points,
        )

    def wkb_gamma(self, energy_j: float) -> float:
        if self.masses_kg is not None:
            return wkb_exponent_profile(
                self.coordinates_m, self.energies_j, energy_j, self.masses_kg
            )
        return wkb_exponent(
            self.coordinates_m, self.energies_j, energy_j, self.reduced_mass_kg
        )

    def effective_kemble_gamma(self, energy_j: float) -> float:
        """Return signed Kemble exponent gamma_eff(E) such that P(E) = 1 / (1 + exp(gamma_eff))."""

        if energy_j < self.threshold_j:
            return math.inf
        if energy_j <= self.vmax_j:
            return self.wkb_gamma(energy_j)
        reflected_j = 2.0 * self.vmax_j - energy_j
        if reflected_j <= self.threshold_j:
            return -math.inf
        return -self.wkb_gamma(reflected_j)

    def thermal_kappa(self, temperature_k: float) -> float:
        _validate_temperature(temperature_k)
        if self.masses_kg is not None:
            return thermal_wkb_profile_kappa(
                self.coordinates_m,
                self.energies_j,
                temperature_k,
                self.masses_kg,
                self.energy_grid_points,
            )
        return thermal_wkb_kappa(
            self.coordinates_m,
            self.energies_j,
            temperature_k,
            self.reduced_mass_kg,
            self.energy_grid_points,
        )

    def log_thermal_kappa(self, temperature_k: float) -> float:
        kappa = self.thermal_kappa(temperature_k)
        if math.isfinite(kappa) and kappa > 0.0:
            return math.log(kappa)
        vm_j = self.vmax_j - self.threshold_j
        if vm_j <= 0.0:
            return 0.0
        count = self.energy_grid_points + self.energy_grid_points % 2
        beta = 1.0 / (BOLTZMANN_J_K * temperature_k)
        return _log_simpson_plus_one(
            self.threshold_j,
            self.vmax_j,
            count,
            beta,
            self.wkb_gamma,
        )


def _sag_integrand_term(gamma: float, delta: float, beta: float) -> float:
    """Evaluate beta * P(gamma) * 2 * sinh(delta) without intermediate overflow."""

    if delta <= 0.0 or gamma == math.inf:
        return 0.0
    reflection_factor = -math.expm1(-2.0 * delta)
    if reflection_factor <= 0.0:
        return 0.0
    if gamma >= 0.0:
        exp_num = _exp_clamped(delta - gamma)
        if exp_num == 0.0:
            return 0.0
        if math.isinf(exp_num):
            return math.inf
        kemble_denom = 1.0 + _exp_clamped(-gamma)
        return beta * exp_num * (reflection_factor / kemble_denom)
    exp_num = _exp_clamped(delta)
    if math.isinf(exp_num):
        return math.inf
    kemble_denom = 1.0 + _exp_clamped(gamma)
    return beta * exp_num * (reflection_factor / kemble_denom)


def _log_sag_integrand_term(gamma: float, delta: float, log_beta: float) -> float:
    """Evaluate log(beta * P(gamma) * 2 * sinh(delta)) in pure log space."""

    if delta <= 0.0 or gamma == math.inf:
        return -math.inf
    reflection_factor = -math.expm1(-2.0 * delta)
    if reflection_factor <= 0.0:
        return -math.inf
    log_refl = math.log(reflection_factor)
    if gamma >= 0.0:
        return log_beta + (delta - gamma) + log_refl - math.log1p(_exp_clamped(-gamma))
    return log_beta + delta + log_refl - math.log1p(_exp_clamped(gamma))


def _log_simpson_plus_one(
    threshold_j: float,
    vmax_j: float,
    count: int,
    beta: float,
    gamma_fn: Callable[[float], float],
) -> float:
    """Compute log(1 + SimpsonIntegral) via log-sum-exp to prevent low-T overflow."""

    step = (vmax_j - threshold_j) / count
    log_beta = math.log(beta)
    log_step_over_3 = math.log(step / 3.0)
    log_terms: list[float] = [0.0]

    for idx in range(count):
        weight = 1.0 if idx == 0 else (2.0 if idx % 2 == 0 else 4.0)
        energy_j = threshold_j + idx * step
        delta = max(0.0, beta * (vmax_j - energy_j))
        log_val = _log_sag_integrand_term(gamma_fn(energy_j), delta, log_beta)
        if math.isfinite(log_val):
            log_terms.append(log_step_over_3 + math.log(weight) + log_val)

    max_log = max(log_terms)
    scaled_sum = sum(math.exp(term - max_log) for term in log_terms)
    return max_log + math.log(scaled_sum)


def transition_state_wigner_kappa(transition_state: Species, temperature_k: float) -> float:
    """Return Wigner's parabolic-barrier correction for one imaginary mode."""

    _validate_temperature(temperature_k)
    imaginary = transition_state.imaginary_frequencies_cm1
    if len(imaginary) != 1:
        raise ValueError(
            "Wigner tunneling requires exactly one imaginary transition-state frequency"
        )
    return wigner_kappa(imaginary[0], temperature_k)


def profile_wkb_kappa(profile: TunnelingProfile, temperature_k: float) -> float:
    """Return a canonical 1D WKB/ZCT or variable-mass SCT correction for a barrier profile."""

    return _PreparedTunnelingProfile.from_profile(profile).thermal_kappa(temperature_k)


def log_profile_wkb_kappa(profile: TunnelingProfile, temperature_k: float) -> float:
    """Return log(kappa_WKB) without floating-point overflow at extreme low temperatures."""

    return _PreparedTunnelingProfile.from_profile(profile).log_thermal_kappa(temperature_k)


def profile_transmission_probability(
    profile: TunnelingProfile, energy_kj_mol: float
) -> float:
    """Return the Kemble uniform semiclassical transmission probability P(E)."""

    if not math.isfinite(energy_kj_mol):
        raise ValueError("energy_kj_mol must be finite")
    prepared = _PreparedTunnelingProfile.from_profile(profile)
    energy_j = energy_kj_mol * 1000.0 / AVOGADRO_MOL
    gamma_eff = prepared.effective_kemble_gamma(energy_j)
    return _kemble_probability(gamma_eff)


def _path_coordinates_angstrom(path: ReactionPath) -> tuple[float, ...]:
    scale = BOHR_ANGSTROM if path.coordinate_unit == "bohr" else 1.0
    return tuple(point.coordinate * scale for point in path.points)


def path_adiabatic_ground_potentials_kj_mol(path: ReactionPath) -> tuple[float, ...]:
    """Return V_a^G(s) = V_MEP(s) + ZPE(s) along the reaction path in kJ/mol."""

    return tuple(
        point.dividing_surface.electronic_energy_kj_mol
        + zero_point_energy_kj_mol(point.dividing_surface)
        for point in path.points
    )


def _compute_cdscsag_effective_masses_amu(path: ReactionPath) -> tuple[float, ...]:
    """Compute Polyrate CD-SCSAG (SCT) effective masses mu_eff(s) along a reaction path."""

    mu_0 = path.reduced_mass_amu
    explicit = [point.effective_mass_amu for point in path.points]
    if all(m is not None for m in explicit):
        return tuple(float(m) for m in explicit if m is not None)

    coords_bohr = [
        point.coordinate
        if path.coordinate_unit == "bohr"
        else point.coordinate / BOHR_ANGSTROM
        for point in path.points
    ]
    n_pts = len(path.points)
    turning_points_bohr: list[float] = []
    has_turning_point: list[bool] = []
    bkap_values: list[float] = []

    mu_kg = mu_0 * AMU_KG
    bohr_m = BOHR_ANGSTROM * ANGSTROM_M

    for point in path.points:
        curvatures = point.curvatures_bohr_inv
        freqs = point.dividing_surface.positive_frequencies_cm1
        if not curvatures or not freqs:
            turning_points_bohr.append(0.0)
            has_turning_point.append(False)
            bkap_values.append(0.0)
            continue
        m_count = min(len(curvatures), len(freqs))
        b_sq_sum = 0.0
        denom_sum = 0.0
        for idx in range(m_count):
            b_m = curvatures[idx]
            omega_s_inv = 2.0 * math.pi * LIGHT_SPEED_M_S * 100.0 * freqs[idx]
            if omega_s_inv <= 0.0:
                continue
            # Dimensionless turning-point inverse length in bohr^-1:
            # t_m^-2 = (mu * omega_m / hbar) in bohr^-2
            alpha_bohr_inv2 = (mu_kg * omega_s_inv / HBAR_J_S) * (bohr_m**2)
            b_sq_sum += b_m * b_m
            denom_sum += (b_m * b_m) * (alpha_bohr_inv2**2)
        bkap = math.sqrt(b_sq_sum)
        if bkap > 0.0 and denom_sum > 0.0:
            tp = math.sqrt(bkap) / (denom_sum**0.25)
            turning_points_bohr.append(abs(tp))
            has_turning_point.append(True)
        else:
            turning_points_bohr.append(0.0)
            has_turning_point.append(False)
        bkap_values.append(bkap)

    effective_masses: list[float] = []
    for i, point in enumerate(path.points):
        if point.effective_mass_amu is not None:
            effective_masses.append(float(point.effective_mass_amu))
            continue
        bkap = bkap_values[i]
        tp = turning_points_bohr[i]
        if not has_turning_point[i] or bkap <= 0.0 or tp <= 0.0:
            effective_masses.append(mu_0)
            continue

        # 2nd-order non-uniform Lagrange derivative when both neighbors have defined
        # turning points (reduces identically to central difference on uniform grids);
        # falls back to one-sided difference if a neighbor has zero curvature (0/0 tp).
        if 0 < i < n_pts - 1 and has_turning_point[i - 1] and has_turning_point[i + 1]:
            h_prev = coords_bohr[i] - coords_bohr[i - 1]
            h_next = coords_bohr[i + 1] - coords_bohr[i]
            dt_ds = (
                (h_prev * h_prev) * turning_points_bohr[i + 1]
                + (h_next * h_next - h_prev * h_prev) * tp
                - (h_next * h_next) * turning_points_bohr[i - 1]
            ) / (h_prev * h_next * (h_prev + h_next))
        elif i + 1 < n_pts and has_turning_point[i + 1]:
            dt_ds = (turning_points_bohr[i + 1] - tp) / (coords_bohr[i + 1] - coords_bohr[i])
        elif i > 0 and has_turning_point[i - 1]:
            dt_ds = (tp - turning_points_bohr[i - 1]) / (coords_bohr[i] - coords_bohr[i - 1])
        else:
            dt_ds = 0.0

        arg = tp * bkap
        xarg = -2.0 * arg - arg * arg + dt_ds * dt_ds
        factor = _exp_clamped(xarg) if xarg < 0.0 else 1.0
        effective_masses.append(max(1.0e-6 * mu_0, mu_0 * factor))

    return tuple(effective_masses)


def path_tunneling_profile(
    path: ReactionPath,
    *,
    method: str = "zct",
    energy_grid_points: int = 400,
) -> TunnelingProfile:
    """Build a ZCT (MEPSAG) or SCT (CD-SCSAG) TunnelingProfile from a ReactionPath."""

    normalized = method.strip().lower()
    if normalized not in _SUPPORTED_PATH_PROFILE_METHODS:
        raise ValueError(
            f"unsupported path tunneling profile method {method!r}; "
            f"expected one of {sorted(_SUPPORTED_PATH_PROFILE_METHODS)}"
        )
    coordinates_angstrom = _path_coordinates_angstrom(path)
    energies_kj_mol = path_adiabatic_ground_potentials_kj_mol(path)
    effective_masses = (
        _compute_cdscsag_effective_masses_amu(path)
        if normalized in {"sct", "cd-scsag"}
        else None
    )
    return TunnelingProfile(
        coordinates_angstrom=coordinates_angstrom,
        energies_kj_mol=energies_kj_mol,
        reduced_mass_amu=path.reduced_mass_amu,
        energy_grid_points=energy_grid_points,
        effective_masses_amu=effective_masses,
    )


def _pchip_slopes(xs: tuple[float, ...], ys: tuple[float, ...]) -> tuple[float, ...]:
    """Compute Fritsch-Carlson monotone piecewise cubic Hermite slopes d_k."""

    n = len(xs)
    hs = [xs[i + 1] - xs[i] for i in range(n - 1)]
    deltas = [(ys[i + 1] - ys[i]) / hs[i] for i in range(n - 1)]
    slopes = [0.0] * n

    for i in range(1, n - 1):
        d_prev = deltas[i - 1]
        d_next = deltas[i]
        if d_prev * d_next <= 0.0:
            slopes[i] = 0.0
        else:
            w1 = 2.0 * hs[i] + hs[i - 1]
            w2 = hs[i] + 2.0 * hs[i - 1]
            slopes[i] = (w1 + w2) / (w1 / d_prev + w2 / d_next)

    # Shape-preserving non-centered three-point endpoint derivatives
    d0 = ((2.0 * hs[0] + hs[1]) * deltas[0] - hs[0] * deltas[1]) / (hs[0] + hs[1])
    if d0 * deltas[0] <= 0.0:
        d0 = 0.0
    elif deltas[0] * deltas[1] < 0.0 and abs(d0) > 3.0 * abs(deltas[0]):
        d0 = 3.0 * deltas[0]
    slopes[0] = d0

    dn = (
        (2.0 * hs[-1] + hs[-2]) * deltas[-1] - hs[-1] * deltas[-2]
    ) / (hs[-1] + hs[-2])
    if dn * deltas[-1] <= 0.0:
        dn = 0.0
    elif deltas[-1] * deltas[-2] < 0.0 and abs(dn) > 3.0 * abs(deltas[-1]):
        dn = 3.0 * deltas[-1]
    slopes[-1] = dn

    return tuple(slopes)


def _lagrange_eval(xs: tuple[float, ...], ys: tuple[float, ...], target: float) -> float:
    total = 0.0
    count = len(xs)
    for j in range(count):
        basis = 1.0
        xj = xs[j]
        for m in range(count):
            if m != j:
                basis *= (target - xs[m]) / (xj - xs[m])
        total += ys[j] * basis
    return total


@dataclass(frozen=True, slots=True)
class _PreparedPathVag:
    """Temperature-independent V_a^G(s) spline & FITMAX peak representation."""

    coordinates: tuple[float, ...]
    vag_kj_mol: tuple[float, ...]
    vag_max_kj_mol: float
    pchip_slopes: tuple[float, ...]
    peak_window_x: tuple[float, ...]
    peak_window_y: tuple[float, ...]

    @classmethod
    def from_path(
        cls,
        path: ReactionPath,
        *,
        vag_kj_mol: tuple[float, ...] | None = None,
    ) -> _PreparedPathVag:
        coords = tuple(pt.coordinate for pt in path.points)
        vag = (
            vag_kj_mol
            if vag_kj_mol is not None
            else path_adiabatic_ground_potentials_kj_mol(path)
        )
        refined = refine_maximum(coords, vag)
        vag_max = max(refined.value, vag[refined.sample_index])
        slopes = _pchip_slopes(coords, vag)
        if refined.fit_points in {3, 5}:
            start = refined.sample_index - refined.fit_points // 2
            stop = start + refined.fit_points
            win_x = coords[start:stop]
            win_y = vag[start:stop]
        else:
            win_x = ()
            win_y = ()
        return cls(
            coordinates=coords,
            vag_kj_mol=vag,
            vag_max_kj_mol=vag_max,
            pchip_slopes=slopes,
            peak_window_x=win_x,
            peak_window_y=win_y,
        )

    def evaluate(self, target_s: float) -> float:
        coords = self.coordinates
        vag = self.vag_kj_mol
        if target_s <= coords[0]:
            return min(self.vag_max_kj_mol, vag[0])
        if target_s >= coords[-1]:
            return min(self.vag_max_kj_mol, vag[-1])

        idx = bisect.bisect_right(coords, target_s) - 1
        idx = max(0, min(len(coords) - 2, idx))
        if abs(target_s - coords[idx]) <= 1.0e-15:
            return min(self.vag_max_kj_mol, vag[idx])
        if abs(target_s - coords[idx + 1]) <= 1.0e-15:
            return min(self.vag_max_kj_mol, vag[idx + 1])

        # Within the FITMAX peak stencil, evaluate the exact matching polynomial so
        # V_a^G(s_*^CVT) == V_a^AG when the variational bottleneck coincides with the peak.
        if (
            self.peak_window_x
            and self.peak_window_x[0] <= target_s <= self.peak_window_x[-1]
        ):
            poly_val = _lagrange_eval(self.peak_window_x, self.peak_window_y, target_s)
            y_lo = min(vag[idx], vag[idx + 1])
            y_span = abs(vag[idx + 1] - vag[idx])
            if (
                math.isfinite(poly_val)
                and y_lo - 0.5 * y_span <= poly_val <= self.vag_max_kj_mol + 1.0e-9
            ):
                return min(self.vag_max_kj_mol, poly_val)

        # Monotone piecewise cubic Hermite interpolation (Fritsch-Carlson PCHIP)
        h = coords[idx + 1] - coords[idx]
        t = (target_s - coords[idx]) / h
        t2 = t * t
        t3 = t2 * t
        h00 = 2.0 * t3 - 3.0 * t2 + 1.0
        h10 = t3 - 2.0 * t2 + t
        h01 = -2.0 * t3 + 3.0 * t2
        h11 = t3 - t2
        val = (
            h00 * vag[idx]
            + h10 * h * self.pchip_slopes[idx]
            + h01 * vag[idx + 1]
            + h11 * h * self.pchip_slopes[idx + 1]
        )
        return min(self.vag_max_kj_mol, val)

    def log_cag(self, temperature_k: float, variational_coordinate: float | None = None) -> float:
        _validate_temperature(temperature_k)
        target_s = 0.0 if variational_coordinate is None else float(variational_coordinate)
        if not math.isfinite(target_s):
            raise ValueError("variational_coordinate must be finite")
        vag_star = self.evaluate(target_s)
        diff_kj_mol = min(0.0, vag_star - self.vag_max_kj_mol)
        return (diff_kj_mol * 1000.0) / (GAS_CONSTANT_J_MOL_K * temperature_k)


def log_cag_kappa(
    reaction: Reaction,
    temperature_k: float,
    *,
    variational_coordinate: float | None = None,
) -> float:
    """Return natural logarithm of Polyrate's CAG factor ``ln(kappa^CAG(T)) <= 0``."""

    _validate_temperature(temperature_k)
    if reaction.path is None:
        return 0.0
    return _PreparedPathVag.from_path(reaction.path).log_cag(
        temperature_k, variational_coordinate
    )


def cag_kappa(
    reaction: Reaction,
    temperature_k: float,
    *,
    variational_coordinate: float | None = None,
) -> float:
    """Return Polyrate's Canonical Adiabatic Ground-State (CAG) factor kappa^CAG(T).

    In Polyrate 2023 (polyhl.F:1723 and polyrr.F:rate),
    ``kappa^CAG = exp((V_a^G(s_*) - V_a^AG) / (R * T))``, where ``V_a^AG`` is the
    maximum of the vibrationally adiabatic ground-state potential along ``s`` and
    ``s_*`` is ``0`` for conventional TST or ``s_*^CVT(T)`` for CVT.
    """

    return _exp_clamped(
        log_cag_kappa(
            reaction, temperature_k, variational_coordinate=variational_coordinate
        )
    )


def _eckart_parameters_j(reaction: Reaction) -> tuple[float, float, float] | None:
    """Return ``(v1_j, v2_j, imag_freq_cm1)`` or ``None`` for barrierless/degenerate cases."""

    imaginary = reaction.transition_state.imaginary_frequencies_cm1
    if len(imaginary) != 1:
        raise ValueError(
            "Eckart tunneling requires exactly one imaginary transition-state frequency"
        )
    imag_cm1 = abs(imaginary[0])
    if imag_cm1 <= 0.0:
        return None
    v_reactants = sum(
        sp.electronic_energy_kj_mol + zero_point_energy_kj_mol(sp)
        for sp in reaction.reactants
    )
    v_ts = (
        reaction.transition_state.electronic_energy_kj_mol
        + zero_point_energy_kj_mol(reaction.transition_state)
    )
    v1_kj_mol = v_ts - v_reactants
    if v1_kj_mol <= 0.0:
        return None
    if reaction.products:
        v_products = sum(
            sp.electronic_energy_kj_mol + zero_point_energy_kj_mol(sp)
            for sp in reaction.products
        )
        v2_kj_mol = v_ts - v_products
    elif reaction.path is not None:
        vag = path_adiabatic_ground_potentials_kj_mol(reaction.path)
        v2_kj_mol = max(vag) - vag[-1]
    else:
        v2_kj_mol = v1_kj_mol
    if v2_kj_mol <= 0.0:
        return None
    v1_j = v1_kj_mol * 1000.0 / AVOGADRO_MOL
    v2_j = v2_kj_mol * 1000.0 / AVOGADRO_MOL
    return v1_j, v2_j, imag_cm1


def _log_eckart_transmission(
    energy_j: float,
    v1_j: float,
    v2_j: float,
    imag_cm1: float,
) -> float:
    """Return exact log(P_Eckart(E)) without intermediate cosh/exp overflow or cancellation."""

    threshold_j = max(0.0, v1_j - v2_j)
    if energy_j <= threshold_j:
        return -math.inf
    u_star = PLANCK_J_S * LIGHT_SPEED_M_S * 100.0 * abs(imag_cm1)
    if u_star <= 0.0:
        return 0.0 if energy_j >= v1_j else -math.inf
    e_prod_j = max(0.0, energy_j - v1_j + v2_j)
    if e_prod_j <= 0.0:
        return -math.inf

    inv_sqrt_sum = (1.0 / math.sqrt(v1_j)) + (1.0 / math.sqrt(v2_j))
    pref = (4.0 * math.pi / u_star) / inv_sqrt_sum
    two_pi_alpha = pref * math.sqrt(energy_j)
    two_pi_beta = pref * math.sqrt(e_prod_j)
    a_plus = two_pi_alpha + two_pi_beta

    r1 = (4.0 * v1_j) / u_star
    r2 = (4.0 * v2_j) / u_star
    s_prod = r1 * r2
    d_arg = s_prod - 1.0

    if not math.isfinite(a_plus) or not math.isfinite(d_arg):
        if energy_j > v1_j:
            return 0.0
        if energy_j < v1_j:
            return -math.inf
        return -math.log(2.0)

    if d_arg >= 0.0:
        term_a = -math.expm1(-2.0 * two_pi_alpha)
        term_b = -math.expm1(-2.0 * two_pi_beta)
        if term_a <= 0.0 or term_b <= 0.0:
            return -math.inf
        two_pi_delta = math.pi * math.sqrt(d_arg)
        scale = max(a_plus, two_pi_delta)
        den_scaled = (
            math.exp(a_plus - scale)
            + _exp_clamped(-a_plus - scale)
            + math.exp(two_pi_delta - scale)
            + _exp_clamped(-two_pi_delta - scale)
        )
        return min(
            0.0,
            (a_plus - scale) + math.log(term_a) + math.log(term_b) - math.log(den_scaled),
        )

    if a_plus >= 40.0:
        term_a = -math.expm1(-2.0 * two_pi_alpha)
        term_b = -math.expm1(-2.0 * two_pi_beta)
        if term_a <= 0.0 or term_b <= 0.0:
            return -math.inf
        cos_term = 2.0 * math.cos(math.pi * math.sqrt(-d_arg))
        den_scaled = (
            1.0 + _exp_clamped(-2.0 * a_plus) + cos_term * _exp_clamped(-a_plus)
        )
        if den_scaled <= 0.0:
            return -math.inf
        return min(0.0, math.log(term_a) + math.log(term_b) - math.log(den_scaled))

    sinh_a = math.sinh(two_pi_alpha)
    sinh_b = math.sinh(two_pi_beta)
    sinh_half_plus = math.sinh(0.5 * a_plus)
    one_minus_root = s_prod / (1.0 + math.sqrt(max(0.0, 1.0 - s_prod)))
    cos_half_phi = math.sin(0.5 * math.pi * one_minus_root)
    num = 2.0 * sinh_a * sinh_b
    den = 2.0 * (sinh_half_plus * sinh_half_plus + cos_half_phi * cos_half_phi)
    if num <= 0.0 or den <= 0.0:
        return -math.inf
    return min(0.0, math.log(num) - math.log(den))


def _log_thermal_eckart_split(
    v1_j: float,
    v2_j: float,
    imag_cm1: float,
    temperature_k: float,
    energy_grid_points: int,
) -> float:
    """Compute log(kappa_Eckart) via multi-scale log-sum-exp Simpson quadrature."""

    threshold_j = max(0.0, v1_j - v2_j)
    vm_j = v1_j - threshold_j
    if vm_j <= 0.0 or imag_cm1 <= 0.0:
        return 0.0

    kt_j = BOLTZMANN_J_K * temperature_k
    u_star = PLANCK_J_S * LIGHT_SPEED_M_S * 100.0 * abs(imag_cm1)
    beta = 1.0 / kt_j
    log_beta = math.log(beta)
    tail_upper_j = v1_j + 16.0 * kt_j

    # Multi-scale breakpoints resolve deep tunneling [threshold, V1 - 16 kT],
    # thermal tunneling [V1 - 16 kT, V1 - 8 u*], quantum threshold [V1 - 8 u*, V1 + 8 u*],
    # and thermal reflection [V1 + 8 u*, V1 + 16 kT].
    raw_breaks = sorted(
        {
            threshold_j,
            max(threshold_j, min(v1_j, v1_j - 16.0 * kt_j)),
            max(threshold_j, min(v1_j, v1_j - 8.0 * u_star)),
            v1_j,
            min(tail_upper_j, max(v1_j, v1_j + 8.0 * u_star)),
            tail_upper_j,
        }
    )
    intervals = [
        (raw_breaks[i], raw_breaks[i + 1])
        for i in range(len(raw_breaks) - 1)
        if raw_breaks[i + 1] > raw_breaks[i]
    ]
    sub_count = max(40, (energy_grid_points // max(1, len(intervals))))
    sub_count += sub_count % 2

    log_terms: list[float] = [-16.0]

    for left_j, right_j in intervals:
        span_j = right_j - left_j
        step = span_j / sub_count
        log_step_over_3 = math.log(step / 3.0)
        for idx in range(sub_count + 1):
            weight = 1.0 if idx in {0, sub_count} else (2.0 if idx % 2 == 0 else 4.0)
            energy_j = left_j + idx * step
            log_p = _log_eckart_transmission(energy_j, v1_j, v2_j, imag_cm1)
            if math.isfinite(log_p):
                log_terms.append(
                    log_step_over_3
                    + math.log(weight)
                    + log_beta
                    + log_p
                    + beta * (v1_j - energy_j)
                )

    max_log = max(log_terms)
    return max_log + math.log(sum(math.exp(val - max_log) for val in log_terms))


def _eckart_kappa_from_params(
    params: tuple[float, float, float] | None,
    temperature_k: float,
    energy_grid_points: int,
) -> tuple[float, float]:
    """Return ``(kappa_eckart, log_kappa_eckart)`` from precomputed barrier parameters."""

    if params is None:
        return 1.0, 0.0
    v1_j, v2_j, imag_cm1 = params
    kappa = thermal_eckart_kappa(
        v1_j, v2_j, imag_cm1, temperature_k, energy_grid_points
    )
    if 0.0 < kappa < math.inf:
        return kappa, math.log(kappa)

    log_k = _log_thermal_eckart_split(
        v1_j, v2_j, imag_cm1, temperature_k, energy_grid_points
    )
    return _exp_clamped(log_k), log_k


def reaction_eckart_kappa(
    reaction: Reaction,
    temperature_k: float,
    *,
    energy_grid_points: int = 400,
) -> float:
    """Return the thermal Eckart transmission coefficient for a reaction."""

    _validate_temperature(temperature_k)
    if energy_grid_points < 20:
        raise ValueError("energy_grid_points must be at least 20")
    params = _eckart_parameters_j(reaction)
    kappa, _ = _eckart_kappa_from_params(params, temperature_k, energy_grid_points)
    return kappa


def log_reaction_eckart_kappa(
    reaction: Reaction,
    temperature_k: float,
    *,
    energy_grid_points: int = 400,
) -> float:
    """Return natural logarithm of the thermal Eckart transmission coefficient."""

    _validate_temperature(temperature_k)
    if energy_grid_points < 20:
        raise ValueError("energy_grid_points must be at least 20")
    params = _eckart_parameters_j(reaction)
    _, log_kappa = _eckart_kappa_from_params(params, temperature_k, energy_grid_points)
    return log_kappa


def _muomt_from_prepared(
    prep_zct: _PreparedTunnelingProfile,
    prep_sct: _PreparedTunnelingProfile,
    temperature_k: float,
) -> tuple[float, float]:
    _validate_temperature(temperature_k)
    same_potentials = prep_zct.energies_j == prep_sct.energies_j
    threshold_j = (
        prep_zct.threshold_j
        if same_potentials
        else min(prep_zct.threshold_j, prep_sct.threshold_j)
    )
    vmax_j = (
        prep_zct.vmax_j
        if same_potentials
        else max(prep_zct.vmax_j, prep_sct.vmax_j)
    )
    vm_j = vmax_j - threshold_j
    if vm_j <= 0.0:
        return 1.0, 0.0

    grid_points = max(prep_zct.energy_grid_points, prep_sct.energy_grid_points)
    count = grid_points + grid_points % 2
    step_j = vm_j / count
    beta = 1.0 / (BOLTZMANN_J_K * temperature_k)

    def min_gamma(energy_j: float) -> float:
        if same_potentials and threshold_j <= energy_j <= vmax_j:
            return min(prep_zct.wkb_gamma(energy_j), prep_sct.wkb_gamma(energy_j))
        return min(
            prep_zct.effective_kemble_gamma(energy_j),
            prep_sct.effective_kemble_gamma(energy_j),
        )

    def integrand(energy_j: float) -> float:
        delta = max(0.0, beta * (vmax_j - energy_j))
        if delta == 0.0:
            return 0.0
        return _sag_integrand_term(min_gamma(energy_j), delta, beta)

    total = integrand(threshold_j) + integrand(vmax_j)
    for idx in range(1, count):
        term = integrand(threshold_j + idx * step_j)
        if math.isinf(term):
            total = math.inf
            break
        total += (2.0 if idx % 2 == 0 else 4.0) * term

    kappa = 1.0 + step_j * total / 3.0
    if math.isfinite(kappa) and kappa > 0.0:
        return kappa, math.log(kappa)

    log_kappa = _log_simpson_plus_one(threshold_j, vmax_j, count, beta, min_gamma)
    return _exp_clamped(log_kappa), log_kappa


def profile_muomt_kappa(
    zct_profile: TunnelingProfile,
    sct_profile: TunnelingProfile,
    temperature_k: float,
) -> float:
    """Return microcanonical OMT (muOMT) transmission factor integrating max(P_ZCT(E), P_SCT(E))."""

    prep_zct = _PreparedTunnelingProfile.from_profile(zct_profile)
    prep_sct = (
        prep_zct
        if sct_profile is zct_profile
        else _PreparedTunnelingProfile.from_profile(sct_profile)
    )
    kappa, _ = _muomt_from_prepared(prep_zct, prep_sct, temperature_k)
    return kappa


def log_profile_muomt_kappa(
    zct_profile: TunnelingProfile,
    sct_profile: TunnelingProfile,
    temperature_k: float,
) -> float:
    """Return natural logarithm of the muOMT transmission factor without low-T overflow."""

    prep_zct = _PreparedTunnelingProfile.from_profile(zct_profile)
    prep_sct = (
        prep_zct
        if sct_profile is zct_profile
        else _PreparedTunnelingProfile.from_profile(sct_profile)
    )
    _, log_kappa = _muomt_from_prepared(prep_zct, prep_sct, temperature_k)
    return log_kappa
