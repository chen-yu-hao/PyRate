from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from pyrate.calculation import CalculationResult, RateRow, calculate_rates
from pyrate.constants import AVOGADRO_MOL
from pyrate.input import load_toml
from pyrate.models import (
    CalculationOptions,
    PathPoint,
    Reaction,
    ReactionPath,
    Species,
    TunnelingProfile,
)


def _species(
    name: str,
    energy_kj_mol: float,
    freqs_cm1: tuple[float, ...] = (500.0, 900.0, 1400.0),
    *,
    mass_amu: float = 24.0,
    symmetry_number: int = 1,
) -> Species:
    return Species(
        name=name,
        mass_amu_override=mass_amu,
        rotor_type="nonlinear",
        moments_of_inertia_amu_a2=(8.0, 12.0, 16.0),
        symmetry_number=symmetry_number,
        electronic_energy_kj_mol=energy_kj_mol,
        frequencies_cm1=freqs_cm1,
    )


def _double_well_reaction() -> Reaction:
    r = _species("R", 0.0)
    p = _species("P", -8.0)
    ts = _species("TS", 36.0, (500.0, 900.0, 1400.0, -1100.0))
    coords_energies_curvs = (
        (-1.0, 18.0, (0.20, 0.0, 0.0)),
        (-0.5, 48.0, (0.65, 0.0, 0.0)),
        (0.0, 36.0, (0.40, 0.0, 0.0)),
        (0.5, 46.0, (0.55, 0.0, 0.0)),
        (1.0, 12.0, (0.18, 0.0, 0.0)),
    )
    points = tuple(
        PathPoint(
            coordinate=s,
            dividing_surface=(
                ts if s == 0.0 else _species(f"pt-{idx}", e)
            ),
            curvatures_bohr_inv=curv,
        )
        for idx, (s, e, curv) in enumerate(coords_energies_curvs)
    )
    return Reaction(
        reactants=(r,),
        transition_state=ts,
        products=(p,),
        path=ReactionPath(points, coordinate_unit="bohr", reduced_mass_amu=1.0),
    )


def test_all_method_and_tunneling_combinations_consistency() -> None:
    rxn = _double_well_reaction()
    temps = (200.0, 400.0)

    all_res = calculate_rates(
        rxn,
        CalculationOptions(temperatures_k=temps, method="all", tunneling="none"),
        name="all-suite",
    )
    assert isinstance(all_res, CalculationResult)
    assert all_res.name == "all-suite"
    assert len(all_res.rows) == 2

    for idx, temp in enumerate(temps):
        ref_row = all_res.rows[idx]
        assert isinstance(ref_row, RateRow)
        assert ref_row.k_cvt is not None
        assert ref_row.k_cus is not None
        assert ref_row.k_muvt is not None
        assert ref_row.k_us is not None
        assert ref_row.cag_tst is not None and ref_row.cag_cvt is not None
        assert ref_row.kappa_wigner is not None
        assert ref_row.kappa_zct is not None
        assert ref_row.kappa_sct is not None
        assert ref_row.kappa_comt is not None
        assert ref_row.kappa_muomt is not None
        assert ref_row.kappa_eckart is not None
        # Variational hierarchy on double-well path
        assert 0.0 < ref_row.k_us < ref_row.k_muvt <= ref_row.k_cvt <= ref_row.k_tst
        assert 0.0 < ref_row.k_cus < ref_row.k_cvt

        # Verify each individual method selects the exact matching base rate
        method_expected = {
            "tst": ref_row.k_tst,
            "cvt": ref_row.k_cvt,
            "cus": ref_row.k_cus,
            "muvt": ref_row.k_muvt,
            "us": ref_row.k_us,
            "all": ref_row.k_cvt,
        }
        for method_name, expected_base in method_expected.items():
            res_m = calculate_rates(
                rxn,
                CalculationOptions(
                    temperatures_k=(temp,), method=method_name, tunneling="none"
                ),
            )
            assert math.isclose(res_m.rows[0].k_final, expected_base, rel_tol=1.0e-13)
            assert res_m.rows[0].tunneling_correction == 1.0

    # Verify every path- & TS-based tunneling mode applies the expected kappa * CAG factor
    row0 = all_res.rows[0]
    assert row0.cag_tst is not None and row0.cag_cvt is not None
    assert row0.kappa_wigner is not None and row0.kappa_eckart is not None
    assert row0.kappa_zct is not None and row0.kappa_sct is not None
    assert row0.kappa_comt is not None and row0.kappa_muomt is not None

    expected_tunneling_cvt = {
        "none": 1.0,
        "wigner": row0.kappa_wigner,
        "eckart": row0.kappa_eckart,
        "zct": row0.cag_cvt * row0.kappa_zct,
        "mepsag": row0.cag_cvt * row0.kappa_zct,
        "sct": row0.cag_cvt * row0.kappa_sct,
        "cd-scsag": row0.cag_cvt * row0.kappa_sct,
        "omt": row0.cag_cvt * row0.kappa_comt,
        "comt": row0.cag_cvt * row0.kappa_comt,
        "muomt": row0.cag_cvt * row0.kappa_muomt,
    }
    for tun_name, expected_kappa in expected_tunneling_cvt.items():
        res_t = calculate_rates(
            rxn,
            CalculationOptions(
                temperatures_k=(200.0,), method="cvt", tunneling=tun_name
            ),
        )
        r_t = res_t.rows[0]
        assert math.isclose(r_t.tunneling_correction, expected_kappa, rel_tol=1.0e-12)
        assert r_t.k_cvt is not None
        assert math.isclose(
            r_t.k_final, r_t.k_cvt * r_t.tunneling_correction, rel_tol=1.0e-12
        )

    # Conventional TST with ZCT uses cag_tst (not cag_cvt!)
    res_tst_zct = calculate_rates(
        rxn,
        CalculationOptions(temperatures_k=(200.0,), method="tst", tunneling="zct"),
    )
    assert math.isclose(
        res_tst_zct.rows[0].tunneling_correction,
        row0.cag_tst * row0.kappa_zct,
        rel_tol=1.0e-12,
    )


def test_explicit_tunneling_profiles_constant_and_variable_mass() -> None:
    r = _species("R", 0.0)
    ts = _species("TS", 35.0, (500.0, 900.0, 1400.0, -1000.0))
    rxn = Reaction(reactants=(r,), transition_state=ts)

    const_prof = TunnelingProfile(
        coordinates_angstrom=(-1.0, -0.5, 0.0, 0.5, 1.0),
        energies_kj_mol=(0.0, 16.0, 35.0, 16.0, 0.0),
        reduced_mass_amu=1.0,
        energy_grid_points=200,
    )
    var_prof = TunnelingProfile(
        coordinates_angstrom=(-1.0, -0.5, 0.0, 0.5, 1.0),
        energies_kj_mol=(0.0, 16.0, 35.0, 16.0, 0.0),
        reduced_mass_amu=1.0,
        effective_masses_amu=(0.9, 0.6, 0.45, 0.6, 0.9),
        energy_grid_points=200,
    )

    res_const = calculate_rates(
        rxn,
        CalculationOptions(
            temperatures_k=(250.0,),
            method="tst",
            tunneling="wkb",
            tunneling_profile=const_prof,
        ),
    )
    res_var_wkb = calculate_rates(
        rxn,
        CalculationOptions(
            temperatures_k=(250.0,),
            method="tst",
            tunneling="wkb",
            tunneling_profile=var_prof,
        ),
    )
    res_var_zct = calculate_rates(
        rxn,
        CalculationOptions(
            temperatures_k=(250.0,),
            method="tst",
            tunneling="zct",
            tunneling_profile=var_prof,
        ),
    )
    # Variable smaller effective mass gives larger WKB/SCT transmission than constant-mass ZCT
    assert res_var_wkb.rows[0].tunneling_correction > res_const.rows[0].tunneling_correction > 1.0
    assert math.isclose(
        res_var_zct.rows[0].tunneling_correction,
        res_const.rows[0].tunneling_correction,
        rel_tol=1.0e-12,
    )


def test_end_to_end_detailed_balance_across_molecularities_and_units() -> None:
    # 1. Bimolecular association A + B <-> C (2 <-> 1) with non-SI unit cm^3 molecule^-1 s^-1
    a = _species("A", 0.0, mass_amu=15.0, symmetry_number=2)
    b = _species("B", 0.0, mass_amu=16.0, symmetry_number=2)
    c = _species("C", -25.0, (400.0, 600.0, 900.0, 1300.0), mass_amu=31.0, symmetry_number=1)
    ts = _species(
        "TS", 40.0, (350.0, 700.0, 1100.0, -950.0), mass_amu=31.0, symmetry_number=1
    )
    pts_fwd = (
        PathPoint(-0.8, _species("m1", 20.0, mass_amu=31.0)),
        PathPoint(-0.3, _species("m2", 38.0, mass_amu=31.0)),
        PathPoint(0.0, ts),
        PathPoint(0.4, _species("m3", 42.0, mass_amu=31.0)),
        PathPoint(0.9, _species("m4", 10.0, mass_amu=31.0)),
    )
    pts_rev = tuple(
        PathPoint(-pt.coordinate, pt.dividing_surface) for pt in pts_fwd
    )

    rxn_assoc = Reaction(
        reactants=(a, b),
        transition_state=ts,
        products=(c,),
        path=ReactionPath(pts_fwd, coordinate_unit="bohr", reduced_mass_amu=1.5),
    )
    rxn_dissoc = Reaction(
        reactants=(c,),
        transition_state=ts,
        products=(a, b),
        path=ReactionPath(pts_rev, coordinate_unit="bohr", reduced_mass_amu=1.5),
    )

    for method in ("tst", "cvt", "cus"):
        for tunneling in ("none", "wigner", "eckart", "zct", "sct", "muomt"):
            res_f = calculate_rates(
                rxn_assoc,
                CalculationOptions(
                    temperatures_k=(300.0, 700.0),
                    method=method,
                    tunneling=tunneling,
                    output_rate_unit="cm^3 molecule^-1 s^-1",
                ),
            )
            res_r = calculate_rates(
                rxn_dissoc,
                CalculationOptions(
                    temperatures_k=(300.0, 700.0),
                    method=method,
                    tunneling=tunneling,
                    output_rate_unit="s^-1",
                ),
            )
            for row_f, row_r in zip(res_f.rows, res_r.rows, strict=True):
                assert row_f.k_reverse_final is not None
                assert row_r.k_reverse_final is not None
                assert row_f.equilibrium_kc is not None
                # Forward calculation's k_reverse_final (in s^-1) matches direct reverse k_final!
                assert math.isclose(
                    row_f.k_reverse_final, row_r.k_final, rel_tol=1.0e-10
                )
                # Convert forward rate from cm^3 molecule^-1 s^-1 back to SI m^3 mol^-1 s^-1
                kf_si = row_f.k_final * (AVOGADRO_MOL * 1.0e-6)
                kr_si = row_r.k_final
                assert math.isclose(kf_si / kr_si, row_f.equilibrium_kc, rel_tol=1.0e-10)

    # 2. Bimolecular -> Termolecular products: A + B -> D + E + F (rev_molecularity == 3)
    d = _species("D", 5.0, mass_amu=10.0)
    e = _species("E", 5.0, mass_amu=10.0)
    f = _species("F", 5.0, mass_amu=11.0)
    rxn_2_to_3 = Reaction(reactants=(a, b), transition_state=ts, products=(d, e, f))
    res_2_to_3 = calculate_rates(
        rxn_2_to_3,
        CalculationOptions(temperatures_k=(400.0,), method="tst", tunneling="none"),
    )
    row_23 = res_2_to_3.rows[0]
    assert row_23.equilibrium_kc is not None
    assert row_23.k_reverse_final is not None and row_23.k_reverse_final > 0.0
    assert math.isclose(
        row_23.k_final / row_23.k_reverse_final, row_23.equilibrium_kc, rel_tol=1.0e-12
    )


def test_extreme_low_temperature_50k_log_space_immunity_no_nan() -> None:
    # 1. At T = 50 K with a 380 kJ/mol H-transfer barrier:
    # classical k_tst and k_cvt underflow float64 to 0.0, while kappa_sct overflows to inf.
    # Log-space assembly in calculate_rates MUST yield finite positive k_final
    # (never 0 * inf = NaN)!
    r = _species("R", 0.0)
    p = _species("P", 0.0)
    ts = _species("TS", 380.0, (500.0, 900.0, 1400.0, -1500.0))
    pts = tuple(
        PathPoint(
            coordinate=s,
            dividing_surface=_species(f"p-{i}", e),
            curvatures_bohr_inv=(0.5, 0.0, 0.0),
        )
        for i, (s, e) in enumerate(
            ((-1.0, 0.0), (-0.5, 200.0), (0.0, 380.0), (0.5, 200.0), (1.0, 0.0))
        )
    )
    rxn = Reaction(
        reactants=(r,),
        transition_state=ts,
        products=(p,),
        path=ReactionPath(pts, coordinate_unit="angstrom", reduced_mass_amu=1.0),
    )
    res_50k = calculate_rates(
        rxn,
        CalculationOptions(
            temperatures_k=(50.0,),
            method="cvt",
            tunneling="sct",
        ),
    )
    row = res_50k.rows[0]
    assert row.k_tst == 0.0
    assert row.k_cvt == 0.0
    assert not math.isnan(row.k_final)
    assert math.isfinite(row.k_final) and row.k_final > 0.0
    assert row.k_reverse_final is not None
    assert math.isfinite(row.k_reverse_final) and row.k_reverse_final > 0.0

    # 2. Strongly endothermic reaction at T = 50 K: DeltaE_fwd = 360 kJ/mol,
    # DeltaE_rxn = +350 kJ/mol, so reverse barrier is only 10 kJ/mol! Even though
    # k_final == 0.0 and Kc == 0.0, k_reverse_final MUST match the direct reverse rate.
    p_endo = _species("P_endo", 350.0)
    ts_endo = _species("TS_endo", 360.0)
    rxn_endo_f = Reaction(reactants=(r,), transition_state=ts_endo, products=(p_endo,))
    rxn_endo_r = Reaction(reactants=(p_endo,), transition_state=ts_endo, products=(r,))

    res_endo_f = calculate_rates(
        rxn_endo_f, CalculationOptions(temperatures_k=(50.0,), method="tst", tunneling="none")
    )
    res_endo_r = calculate_rates(
        rxn_endo_r, CalculationOptions(temperatures_k=(50.0,), method="tst", tunneling="none")
    )
    assert res_endo_f.rows[0].k_final == 0.0
    assert res_endo_f.rows[0].equilibrium_kc == 0.0
    assert res_endo_f.rows[0].k_reverse_final is not None
    assert math.isclose(
        res_endo_f.rows[0].k_reverse_final,
        res_endo_r.rows[0].k_final,
        rel_tol=1.0e-12,
    )

    # 3. Regression test for `0.0 or 1.0` truthiness bug when CAG underflows at ultra-low T:
    # V_a^G(0) = 10 kJ/mol while V_a^AG = 360 kJ/mol -> at 50 K, cag_tst = exp(-350 / 0.4157) = 0.0.
    low_ts = _species("TS_low", 10.0)
    cag_pts = (
        PathPoint(-0.5, _species("c1", 5.0)),
        PathPoint(0.0, low_ts),
        PathPoint(0.5, _species("c2", 360.0)),
        PathPoint(1.0, _species("c3", 5.0)),
    )
    rxn_cag = Reaction(
        reactants=(r,),
        transition_state=low_ts,
        path=ReactionPath(cag_pts, coordinate_unit="angstrom", reduced_mass_amu=50.0),
    )
    res_cag = calculate_rates(
        rxn_cag, CalculationOptions(temperatures_k=(50.0,), method="tst", tunneling="zct")
    )
    assert res_cag.rows[0].cag_tst == 0.0
    # Heavy 50 amu mass has negligible sub-barrier tunneling, so k_final must be suppressed << k_tst
    assert res_cag.rows[0].k_final < 1.0e-100 * res_cag.rows[0].k_tst


def test_serialization_examples_and_error_guards() -> None:
    rxn_no_path = Reaction(
        reactants=(_species("R", 0.0),),
        transition_state=_species("TS", 40.0),
    )
    for path_method in ("cvt", "cus", "muvt", "us", "all"):
        with pytest.raises(ValueError, match="requires a reaction path"):
            calculate_rates(
                rxn_no_path,
                CalculationOptions(temperatures_k=(300.0,), method=path_method),
            )

    for path_tun in ("zct", "mepsag", "sct", "cd-scsag", "omt", "comt", "muomt"):
        with pytest.raises(
            ValueError, match="requires either a tunneling_profile or a reaction path"
        ):
            calculate_rates(
                rxn_no_path,
                CalculationOptions(temperatures_k=(300.0,), method="tst", tunneling=path_tun),
            )

    with pytest.raises(ValueError, match="Wigner tunneling requires exactly one imaginary"):
        calculate_rates(
            rxn_no_path,
            CalculationOptions(temperatures_k=(300.0,), method="tst", tunneling="wigner"),
        )
    with pytest.raises(ValueError, match="Eckart tunneling requires exactly one imaginary"):
        calculate_rates(
            rxn_no_path,
            CalculationOptions(temperatures_k=(300.0,), method="tst", tunneling="eckart"),
        )

    # Execute all bundled TOML examples and verify strict JSON serialization
    repo_root = Path(__file__).resolve().parents[1]
    for example_name in ("harmonic_cvt.toml", "wkb_tst.toml", "sct_variational.toml"):
        loaded = load_toml(repo_root / "examples" / example_name)
        result = calculate_rates(loaded.reaction, loaded.options, name=loaded.name)
        payload = result.as_dict()
        encoded = json.dumps(payload, allow_nan=False)
        decoded = json.loads(encoded)
        assert decoded["name"] == loaded.name
        assert len(decoded["rows"]) == len(loaded.options.temperatures_k)
        for row in result.rows:
            assert row.k_final > 0.0 and math.isfinite(row.k_final)

    # Path + explicit constant-mass tunneling_profile + non-SI bimolecular unit at 50 K
    rxn_dw = _double_well_reaction()
    explicit_prof = TunnelingProfile(
        coordinates_angstrom=(-1.0, -0.5, 0.0, 0.5, 1.0),
        energies_kj_mol=(0.0, 20.0, 48.0, 20.0, 0.0),
        reduced_mass_amu=1.0,
        energy_grid_points=100,
    )
    res_combo = calculate_rates(
        rxn_dw,
        CalculationOptions(
            temperatures_k=(300.0,),
            method="cvt",
            tunneling="muomt",
            tunneling_profile=explicit_prof,
        ),
    )
    assert res_combo.rows[0].k_final > 0.0

    # Bimolecular non-SI unit scaling when classical rate underflows to 0.0 at 50 K
    r1 = _species("A", 0.0, mass_amu=12.0)
    r2 = _species("B", 0.0, mass_amu=12.0)
    ts_hi = _species("TS_hi", 380.0)
    res_bi_50 = calculate_rates(
        Reaction(reactants=(r1, r2), transition_state=ts_hi),
        CalculationOptions(
            temperatures_k=(50.0,),
            method="tst",
            tunneling="none",
            output_rate_unit="cm^3 molecule^-1 s^-1",
        ),
    )
    assert res_bi_50.rows[0].k_tst == 0.0
    assert res_bi_50.rows[0].k_final == 0.0
