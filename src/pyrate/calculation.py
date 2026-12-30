"""High-level orchestration for a complete temperature-grid calculation."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from .models import CalculationOptions, Reaction, TunnelingProfile
from .rates import (
    _UNIT_FACTORS_FROM_SI,
    _conventional_tst_with_log,
    _cus_from_path_gibbs,
    _cvt_from_path_gibbs,
    _exp_clamped,
    _muvt_and_us_with_logs,
    _path_activation_gibbs,
    _reactant_gibbs_kj_mol,
    log_reaction_equilibrium_constants,
    normalize_rate_unit,
)
from .tunneling import (
    _compute_cdscsag_effective_masses_amu,
    _eckart_kappa_from_params,
    _eckart_parameters_j,
    _muomt_from_prepared,
    _path_coordinates_angstrom,
    _PreparedPathVag,
    _PreparedTunnelingProfile,
    path_adiabatic_ground_potentials_kj_mol,
    transition_state_wigner_kappa,
)


@dataclass(frozen=True, slots=True)
class RateRow:
    temperature_k: float
    activation_gibbs_tst_kj_mol: float
    k_tst: float
    activation_gibbs_cvt_kj_mol: float | None
    cvt_coordinate: float | None
    cvt_sample_coordinate: float | None
    cvt_fit_points: int | None
    k_cvt: float | None
    tunneling_correction: float
    k_final: float
    rate_unit: str
    k_cus: float | None = None
    k_muvt: float | None = None
    k_us: float | None = None
    cag_tst: float | None = None
    cag_cvt: float | None = None
    kappa_wigner: float | None = None
    kappa_zct: float | None = None
    kappa_sct: float | None = None
    kappa_eckart: float | None = None
    kappa_comt: float | None = None
    kappa_muomt: float | None = None
    equilibrium_kc: float | None = None
    k_reverse_final: float | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "temperature_k": self.temperature_k,
            "activation_gibbs_tst_kj_mol": self.activation_gibbs_tst_kj_mol,
            "k_tst": self.k_tst,
            "activation_gibbs_cvt_kj_mol": self.activation_gibbs_cvt_kj_mol,
            "cvt_coordinate": self.cvt_coordinate,
            "cvt_sample_coordinate": self.cvt_sample_coordinate,
            "cvt_fit_points": self.cvt_fit_points,
            "k_cvt": self.k_cvt,
            "tunneling_correction": self.tunneling_correction,
            "k_final": self.k_final,
            "rate_unit": self.rate_unit,
            "k_cus": self.k_cus,
            "k_muvt": self.k_muvt,
            "k_us": self.k_us,
            "cag_tst": self.cag_tst,
            "cag_cvt": self.cag_cvt,
            "kappa_wigner": self.kappa_wigner,
            "kappa_zct": self.kappa_zct,
            "kappa_sct": self.kappa_sct,
            "kappa_eckart": self.kappa_eckart,
            "kappa_comt": self.kappa_comt,
            "kappa_muomt": self.kappa_muomt,
            "equilibrium_kc": self.equilibrium_kc,
            "k_reverse_final": self.k_reverse_final,
        }


@dataclass(frozen=True, slots=True)
class CalculationResult:
    name: str
    method: str
    tunneling: str
    molecularity: int
    standard_pressure_pa: float
    rows: tuple[RateRow, ...]

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "method": self.method,
            "tunneling": self.tunneling,
            "molecularity": self.molecularity,
            "standard_pressure_pa": self.standard_pressure_pa,
            "rows": [row.as_dict() for row in self.rows],
        }


def _safe_product(
    a: float, b: float, log_a: float, log_b: float
) -> tuple[float, float]:
    """Multiply two non-negative factors using log-space fallback on underflow/overflow."""

    log_prod = log_a + log_b
    if 0.0 < a < math.inf and 0.0 < b < math.inf:
        prod = a * b
        if 0.0 < prod < math.inf:
            return prod, log_prod
    return _exp_clamped(log_prod), log_prod


def _scale_from_si(val_si: float, log_val_si: float, factor: float, log_factor: float) -> float:
    if factor == 1.0:
        return val_si
    if 0.0 < val_si < math.inf:
        scaled = val_si * factor
        if 0.0 < scaled < math.inf:
            return scaled
    if not math.isfinite(log_val_si):
        return 0.0 if log_val_si < 0.0 else math.inf
    return _exp_clamped(log_val_si + log_factor)


def _prepare_profiles(
    reaction: Reaction,
    options: CalculationOptions,
    path_coords_angstrom: tuple[float, ...] | None,
    path_vag_kj: tuple[float, ...] | None,
) -> tuple[
    _PreparedTunnelingProfile | None,
    _PreparedTunnelingProfile | None,
    _PreparedTunnelingProfile | None,
]:
    """Build SI-prepared (zct, sct, wkb) tunneling profiles once outside the T loop."""

    tp = options.tunneling_profile
    if tp is None:
        if reaction.path is None or path_coords_angstrom is None or path_vag_kj is None:
            return None, None, None
        zct_prof = TunnelingProfile(
            coordinates_angstrom=path_coords_angstrom,
            energies_kj_mol=path_vag_kj,
            reduced_mass_amu=reaction.path.reduced_mass_amu,
        )
        sct_prof = TunnelingProfile(
            coordinates_angstrom=path_coords_angstrom,
            energies_kj_mol=path_vag_kj,
            reduced_mass_amu=reaction.path.reduced_mass_amu,
            effective_masses_amu=_compute_cdscsag_effective_masses_amu(reaction.path),
        )
        prep_zct = _PreparedTunnelingProfile.from_profile(zct_prof)
        prep_sct = _PreparedTunnelingProfile.from_profile(sct_prof)
        return prep_zct, prep_sct, prep_zct

    prep_wkb = _PreparedTunnelingProfile.from_profile(tp)
    if tp.effective_masses_amu is None:
        prep_zct = prep_wkb
        if (
            reaction.path is not None
            and path_coords_angstrom is not None
            and path_vag_kj is not None
        ):
            sct_prof = TunnelingProfile(
                coordinates_angstrom=path_coords_angstrom,
                energies_kj_mol=path_vag_kj,
                reduced_mass_amu=reaction.path.reduced_mass_amu,
                energy_grid_points=tp.energy_grid_points,
                effective_masses_amu=_compute_cdscsag_effective_masses_amu(reaction.path),
            )
            prep_sct = _PreparedTunnelingProfile.from_profile(sct_prof)
        else:
            prep_sct = prep_wkb
        return prep_zct, prep_sct, prep_wkb

    zct_const_prof = TunnelingProfile(
        coordinates_angstrom=tp.coordinates_angstrom,
        energies_kj_mol=tp.energies_kj_mol,
        reduced_mass_amu=tp.reduced_mass_amu,
        energy_grid_points=tp.energy_grid_points,
        effective_masses_amu=None,
    )
    return _PreparedTunnelingProfile.from_profile(zct_const_prof), prep_wkb, prep_wkb


def calculate_rates(
    reaction: Reaction,
    options: CalculationOptions,
    *,
    name: str = "PyRate calculation",
) -> CalculationResult:
    """Calculate TST/CVT/CUS/muVT/US rates and tunneling corrections."""

    if options.method in {"cvt", "cus", "muvt", "us", "all"} and reaction.path is None:
        raise ValueError(f"method = {options.method!r} requires a reaction path")
    if (
        options.tunneling in {"zct", "mepsag", "sct", "cd-scsag", "omt", "comt", "muomt"}
        and options.tunneling_profile is None
        and reaction.path is None
    ):
        raise ValueError(
            f"tunneling = {options.tunneling!r} requires either a "
            "tunneling_profile or a reaction path"
        )

    ts_imag = reaction.transition_state.imaginary_frequencies_cm1
    ts_has_one_imag = len(ts_imag) == 1
    if options.tunneling == "wigner" and not ts_has_one_imag:
        raise ValueError(
            "Wigner tunneling requires exactly one imaginary transition-state frequency"
        )

    need_eckart = options.tunneling == "eckart" or (
        options.method == "all" and ts_has_one_imag
    )
    eckart_params = _eckart_parameters_j(reaction) if need_eckart else None

    rate_unit = normalize_rate_unit(options.output_rate_unit, reaction.molecularity)
    unit_factor = _UNIT_FACTORS_FROM_SI[rate_unit]
    log_unit_factor = math.log(unit_factor)

    rev_molecularity = len(reaction.products)
    rev_unit_factor: float | None = None
    log_rev_unit_factor = 0.0
    if rev_molecularity in {1, 2, 3}:
        rev_unit = normalize_rate_unit(
            rate_unit if rev_molecularity == reaction.molecularity else "auto",
            rev_molecularity,
        )
        rev_unit_factor = _UNIT_FACTORS_FROM_SI[rev_unit]
        log_rev_unit_factor = math.log(rev_unit_factor)

    path_coords_angstrom: tuple[float, ...] | None = None
    path_vag_kj: tuple[float, ...] | None = None
    prepared_vag: _PreparedPathVag | None = None
    if reaction.path is not None:
        path_coords_angstrom = _path_coordinates_angstrom(reaction.path)
        path_vag_kj = path_adiabatic_ground_potentials_kj_mol(reaction.path)
        prepared_vag = _PreparedPathVag.from_path(reaction.path, vag_kj_mol=path_vag_kj)

    prep_zct, prep_sct, prep_wkb = _prepare_profiles(
        reaction, options, path_coords_angstrom, path_vag_kj
    )

    rows: list[RateRow] = []

    for temperature in options.temperatures_k:
        r_gibbs = _reactant_gibbs_kj_mol(reaction, temperature)
        delta_g_tst, k_tst_si, log_k_tst_si = _conventional_tst_with_log(
            reaction, temperature, reactant_gibbs_kj_mol=r_gibbs
        )
        k_tst = _scale_from_si(k_tst_si, log_k_tst_si, unit_factor, log_unit_factor)

        delta_g_cvt: float | None = None
        cvt_coordinate: float | None = None
        sample_coordinate: float | None = None
        cvt_fit_points: int | None = None
        k_cvt_si: float | None = None
        log_k_cvt_si: float | None = None
        k_cvt: float | None = None
        k_cus_si: float | None = None
        log_k_cus_si: float | None = None
        k_cus: float | None = None
        k_muvt_si: float | None = None
        log_k_muvt_si: float | None = None
        k_muvt: float | None = None
        k_us_si: float | None = None
        log_k_us_si: float | None = None
        k_us: float | None = None
        cag_tst_val: float | None = None
        log_cag_tst = 0.0
        cag_cvt_val: float | None = None
        log_cag_cvt = 0.0

        if reaction.path is not None and prepared_vag is not None:
            coords, act_gibbs = _path_activation_gibbs(
                reaction, temperature, reactant_gibbs_kj_mol=r_gibbs
            )
            cvt, log_cvt = _cvt_from_path_gibbs(
                coords, act_gibbs, reaction, temperature
            )
            delta_g_cvt = cvt.activation_gibbs_kj_mol
            cvt_coordinate = cvt.coordinate
            sample_coordinate = cvt.sampled_coordinate
            cvt_fit_points = cvt.fit_points
            k_cvt_si = cvt.rate_si
            log_k_cvt_si = log_cvt
            k_cvt = _scale_from_si(k_cvt_si, log_cvt, unit_factor, log_unit_factor)

            cus, log_cus = _cus_from_path_gibbs(
                coords,
                act_gibbs,
                reaction,
                temperature,
                cvt_result=cvt,
                log_k_cvt_si=log_cvt,
            )
            k_cus_si = cus.rate_si
            log_k_cus_si = log_cus
            k_cus = _scale_from_si(k_cus_si, log_cus, unit_factor, log_unit_factor)

            k_muvt_si, k_us_si, log_muvt, log_us = _muvt_and_us_with_logs(
                reaction, temperature, cvt_result=cvt, log_k_cvt_si=log_cvt
            )
            log_k_muvt_si = log_muvt
            log_k_us_si = log_us
            k_muvt = _scale_from_si(k_muvt_si, log_muvt, unit_factor, log_unit_factor)
            k_us = _scale_from_si(k_us_si, log_us, unit_factor, log_unit_factor)

            log_cag_tst = prepared_vag.log_cag(temperature, 0.0)
            cag_tst_val = _exp_clamped(log_cag_tst)
            log_cag_cvt = prepared_vag.log_cag(temperature, cvt_coordinate)
            cag_cvt_val = _exp_clamped(log_cag_cvt)

        kappa_wigner_val: float | None = None
        log_kappa_wigner = 0.0
        if ts_has_one_imag:
            kappa_wigner_val = transition_state_wigner_kappa(
                reaction.transition_state, temperature
            )
            log_kappa_wigner = math.log(kappa_wigner_val)

        kappa_zct_val: float | None = None
        log_kappa_zct = 0.0
        if prep_zct is not None:
            kappa_zct_val = prep_zct.thermal_kappa(temperature)
            log_kappa_zct = (
                math.log(kappa_zct_val)
                if math.isfinite(kappa_zct_val) and kappa_zct_val > 0.0
                else prep_zct.log_thermal_kappa(temperature)
            )

        kappa_sct_val: float | None = None
        log_kappa_sct = 0.0
        if prep_sct is not None:
            if prep_sct is prep_zct and kappa_zct_val is not None:
                kappa_sct_val = kappa_zct_val
                log_kappa_sct = log_kappa_zct
            else:
                kappa_sct_val = prep_sct.thermal_kappa(temperature)
                log_kappa_sct = (
                    math.log(kappa_sct_val)
                    if math.isfinite(kappa_sct_val) and kappa_sct_val > 0.0
                    else prep_sct.log_thermal_kappa(temperature)
                )

        kappa_comt_val: float | None = None
        log_kappa_comt = 0.0
        if kappa_zct_val is not None and kappa_sct_val is not None:
            kappa_comt_val = max(kappa_zct_val, kappa_sct_val)
            log_kappa_comt = max(log_kappa_zct, log_kappa_sct)

        kappa_muomt_val: float | None = None
        log_kappa_muomt = 0.0
        if (
            prep_zct is not None
            and prep_sct is not None
            and (
                options.tunneling in {"omt", "comt", "muomt"}
                or options.method == "all"
            )
        ):
            if prep_sct is prep_zct and kappa_zct_val is not None:
                kappa_muomt_val = kappa_zct_val
                log_kappa_muomt = log_kappa_zct
            else:
                kappa_muomt_val, log_kappa_muomt = _muomt_from_prepared(
                    prep_zct, prep_sct, temperature
                )

        kappa_eckart_val: float | None = None
        log_kappa_eckart = 0.0
        if need_eckart:
            kappa_eckart_val, log_kappa_eckart = _eckart_kappa_from_params(
                eckart_params, temperature, 400
            )

        if options.method == "cvt" and k_cvt_si is not None and log_k_cvt_si is not None:
            base_rate_si = k_cvt_si
            log_base_rate_si = log_k_cvt_si
        elif options.method == "cus" and k_cus_si is not None and log_k_cus_si is not None:
            base_rate_si = k_cus_si
            log_base_rate_si = log_k_cus_si
        elif options.method == "muvt" and k_muvt_si is not None and log_k_muvt_si is not None:
            base_rate_si = k_muvt_si
            log_base_rate_si = log_k_muvt_si
        elif options.method == "us" and k_us_si is not None and log_k_us_si is not None:
            base_rate_si = k_us_si
            log_base_rate_si = log_k_us_si
        elif options.method == "all" and k_cvt_si is not None and log_k_cvt_si is not None:
            base_rate_si = k_cvt_si
            log_base_rate_si = log_k_cvt_si
        else:
            base_rate_si = k_tst_si
            log_base_rate_si = log_k_tst_si

        use_cag = reaction.path is not None and options.tunneling_profile is None
        if use_cag:
            if options.method == "tst":
                cag_active = cag_tst_val if cag_tst_val is not None else 1.0
                log_cag_active = log_cag_tst
            else:
                cag_active = cag_cvt_val if cag_cvt_val is not None else 1.0
                log_cag_active = log_cag_cvt
        else:
            cag_active = 1.0
            log_cag_active = 0.0

        if options.tunneling == "none":
            kappa = 1.0
            log_kappa = 0.0
        elif options.tunneling == "wigner":
            assert kappa_wigner_val is not None
            kappa = kappa_wigner_val
            log_kappa = log_kappa_wigner
        elif options.tunneling == "eckart":
            assert kappa_eckart_val is not None
            kappa = kappa_eckart_val
            log_kappa = log_kappa_eckart
        elif options.tunneling in {"sct", "cd-scsag"}:
            assert kappa_sct_val is not None
            kappa, log_kappa = _safe_product(
                cag_active, kappa_sct_val, log_cag_active, log_kappa_sct
            )
        elif options.tunneling in {"omt", "comt"}:
            assert kappa_comt_val is not None
            kappa, log_kappa = _safe_product(
                cag_active, kappa_comt_val, log_cag_active, log_kappa_comt
            )
        elif options.tunneling == "muomt":
            assert kappa_muomt_val is not None
            kappa, log_kappa = _safe_product(
                cag_active, kappa_muomt_val, log_cag_active, log_kappa_muomt
            )
        elif options.tunneling in {"zct", "mepsag"}:
            assert kappa_zct_val is not None
            kappa, log_kappa = _safe_product(
                cag_active, kappa_zct_val, log_cag_active, log_kappa_zct
            )
        else:
            assert prep_wkb is not None
            if prep_wkb is prep_zct and kappa_zct_val is not None:
                kappa = kappa_zct_val
                log_kappa = log_kappa_zct
            elif prep_wkb is prep_sct and kappa_sct_val is not None:
                kappa = kappa_sct_val
                log_kappa = log_kappa_sct
            else:
                kappa = prep_wkb.thermal_kappa(temperature)
                log_kappa = (
                    math.log(kappa)
                    if math.isfinite(kappa) and kappa > 0.0
                    else prep_wkb.log_thermal_kappa(temperature)
                )

        k_final_si, log_k_final_si = _safe_product(
            base_rate_si, kappa, log_base_rate_si, log_kappa
        )
        k_final = _scale_from_si(
            k_final_si, log_k_final_si, unit_factor, log_unit_factor
        )

        kc_si_val: float | None = None
        k_rev_final: float | None = None
        if reaction.products:
            _, _, log_kc_si = log_reaction_equilibrium_constants(
                reaction, temperature, reactant_gibbs_kj_mol=r_gibbs
            )
            kc_si_val = _exp_clamped(log_kc_si)
            if rev_unit_factor is not None:
                log_k_rev_si = log_k_final_si - log_kc_si
                if 0.0 < k_final_si < math.inf and 0.0 < kc_si_val < math.inf:
                    k_rev_si = k_final_si / kc_si_val
                    if not (0.0 < k_rev_si < math.inf):
                        k_rev_si = _exp_clamped(log_k_rev_si)
                else:
                    k_rev_si = _exp_clamped(log_k_rev_si)
                k_rev_final = _scale_from_si(
                    k_rev_si, log_k_rev_si, rev_unit_factor, log_rev_unit_factor
                )

        rows.append(
            RateRow(
                temperature_k=temperature,
                activation_gibbs_tst_kj_mol=delta_g_tst,
                k_tst=k_tst,
                activation_gibbs_cvt_kj_mol=delta_g_cvt,
                cvt_coordinate=cvt_coordinate,
                cvt_sample_coordinate=sample_coordinate,
                cvt_fit_points=cvt_fit_points,
                k_cvt=k_cvt,
                tunneling_correction=kappa,
                k_final=k_final,
                rate_unit=rate_unit,
                k_cus=k_cus,
                k_muvt=k_muvt,
                k_us=k_us,
                cag_tst=cag_tst_val,
                cag_cvt=cag_cvt_val,
                kappa_wigner=kappa_wigner_val,
                kappa_zct=kappa_zct_val,
                kappa_sct=kappa_sct_val,
                kappa_eckart=kappa_eckart_val,
                kappa_comt=kappa_comt_val,
                kappa_muomt=kappa_muomt_val,
                equilibrium_kc=kc_si_val,
                k_reverse_final=k_rev_final,
            )
        )

    return CalculationResult(
        name=name,
        method=options.method,
        tunneling=options.tunneling,
        molecularity=reaction.molecularity,
        standard_pressure_pa=reaction.standard_pressure_pa,
        rows=tuple(rows),
    )
