from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from pyrate.calculation import calculate_rates
from pyrate.constants import (
    BOHR_ANGSTROM,
    CAL_TO_J,
    HARTREE_J,
    HARTREE_KJ_MOL,
    LIGHT_SPEED_M_S,
    PLANCK_J_S,
)
from pyrate.input import (
    LoadedCalculation,
    legacy_to_calculation,
    load_input,
    load_toml,
    parse_toml_data,
)
from pyrate.legacy import LegacyInput, parse_legacy_text


def test_legacy_parser_preserves_sections_blocks_and_unknowns() -> None:
    document = parse_legacy_text(
        """
*General
 TITLE
 H2 + H -> H + H2
 END
 ATOMS
  1 H
  2 H
  3 H
 END
 MYSTERY  17 alpha
*Tunnel
 ZCT
 SCT
*Rate
 TST
 CVT
 TEMP
  200.0
  300.0
 END
"""
    )
    assert document.title == "H2 + H -> H + H2"
    assert document.temperatures_k == (200.0, 300.0)
    assert document.atom_table == ((1, "H"), (2, "H"), (3, "H"))
    general = document.section("GENERAL")
    assert general is not None
    mystery = general.get("MYSTERY")
    assert mystery is not None
    assert mystery.arguments == ("17", "alpha")
    assert document.requested_methods() == ("TST", "CVT", "ZCT", "SCT")
    assert any("SCT" in warning for warning in document.compatibility_warnings())


def test_example_toml_loads(project_root: Path) -> None:
    loaded = load_toml(project_root / "examples" / "harmonic_cvt.toml")
    assert loaded.options.method == "cvt"
    assert loaded.options.tunneling == "wigner"
    assert loaded.reaction.path is not None
    assert len(loaded.reaction.path.points) == 5

    wkb_loaded = load_input(project_root / "examples" / "wkb_tst.toml")
    assert isinstance(wkb_loaded, LoadedCalculation)
    assert wkb_loaded.options.tunneling == "wkb"
    assert wkb_loaded.options.tunneling_profile is not None
    summary = wkb_loaded.summary()
    assert summary["format"] == "pyrate-toml"
    assert summary["molecularity"] == 2

    sct_path = project_root / "examples" / "sct_variational.toml"
    if sct_path.is_file():
        sct_loaded = load_toml(sct_path)
        assert sct_loaded.options.method == "all"
        assert sct_loaded.options.tunneling == "sct"


def test_toml_calculation_defaults_flat_tunneling_and_doc_fields() -> None:
    data: dict[str, object] = {
        "calculation": {
            "name": "Inherited defaults & flat tunneling",
            "temperatures_k": [250.0, 400.0],
            "method": "tst",
            "standard_pressure_bar": 2.0,
            "standard_pressure_pa": 101325.0,
            "mass_convention": "polyrate",
            "frequency_scale": 0.98,
            "frequency_floor_cm1": 50.0,
            "energy_grid_points": 240,
            "state_bin_cm1": 1.0,
            "state_max_energy_kj_mol": 250.0,
        },
        "reactants": [
            {
                "name": "CH4",
                "atoms": [
                    {"symbol": "C", "xyz": [0.0, 0.0, 0.0]},
                    {"symbol": "H", "xyz": [0.63, 0.63, 0.63]},
                    {"symbol": "H", "xyz": [-0.63, -0.63, 0.63]},
                    {"symbol": "H", "xyz": [-0.63, 0.63, -0.63]},
                    {"symbol": "H", "xyz": [0.63, -0.63, -0.63]},
                ],
                "frequencies_cm1": [30.0, 1300.0],
                "hindered_rotors": [
                    {"frequency_cm1": 120.0, "barrier_kj_mol": 8.0, "scheme": "bes0"}
                ],
            }
        ],
        "transition_state": {
            "name": "TS",
            "atoms": [
                {"symbol": "C", "xyz": [0.0, 0.0, 0.0]},
                {"symbol": "H", "xyz": [0.63, 0.63, 0.63]},
                {"symbol": "H", "xyz": [-0.63, -0.63, 0.63]},
                {"symbol": "H", "xyz": [-0.63, 0.63, -0.63]},
                {"symbol": "H", "xyz": [1.40, -0.63, -0.63]},
            ],
            "electronic_energy_kj_mol": 45.0,
            "frequencies_cm1": [1250.0],
            "imaginary_frequency_cm1": 950.0,
        },
        "tunneling": {
            "method": "wkb",
            "coordinates_angstrom": [-1.0, 0.0, 1.0],
            "energies_kj_mol": [0.0, 45.0, 5.0],
            "reduced_mass_amu": 1.007825,
        },
    }
    loaded = parse_toml_data(data)
    # standard_pressure_pa takes precedence over standard_pressure_bar
    assert loaded.reaction.standard_pressure_pa == 101325.0
    r0 = loaded.reaction.reactants[0]
    assert math.isclose(r0.atoms[0].mass_amu, 12.0, rel_tol=1.0e-15)
    assert r0.positive_frequencies_cm1 == (50.0, 1300.0 * 0.98)
    assert loaded.options.tunneling == "wkb"
    assert loaded.options.tunneling_profile is not None
    assert loaded.options.tunneling_profile.energy_grid_points == 240


def test_toml_relative_xyz_file_and_utf8_validation(tmp_path: Path) -> None:
    sub = tmp_path / "nested"
    geom_dir = sub / "geoms"
    geom_dir.mkdir(parents=True)

    (geom_dir / "h2.xyz").write_text(
        "2\nH2 reactant in Angstrom\nH  0.0  0.0 -0.37\nH  0.0  0.0  0.37\n",
        encoding="utf-8",
    )
    (geom_dir / "ts.xyz").write_text(
        "2\n\nH  0.0  0.0 -0.55\nH  0.0  0.0  0.55\n",
        encoding="utf-8",
    )
    toml_file = sub / "calc.toml"
    toml_file.write_text(
        """
[calculation]
name = "UTF-8 transition state — H₂"
temperatures_k = [300.0]
method = "tst"
tunneling = "wigner"

[[reactants]]
name = "H2"
xyz_file = "geoms/h2.xyz"
frequencies_cm1 = [4401.0]
symmetry_number = 2

[transition_state]
name = "H2-stretch-TS"
xyz_file = "geoms/ts.xyz"
electronic_energy_kj_mol = 30.0
imaginary_frequency_cm1 = 800.0
""",
        encoding="utf-8",
    )
    loaded = load_toml(toml_file)
    assert loaded.name == "UTF-8 transition state — H₂"
    assert len(loaded.reaction.reactants[0].atoms) == 2

    # Invalid UTF-8 TOML file raises ValueError
    bad_toml = tmp_path / "bad.toml"
    bad_toml.write_bytes(b"[calculation]\nname = '\xff\xfe'\n")
    with pytest.raises(ValueError, match="UTF-8"):
        load_toml(bad_toml)

    # Truncated XYZ file raises ValueError
    (geom_dir / "trunc.xyz").write_text("3\ncomment\nH 0.0 0.0 0.0\n", encoding="utf-8")
    bad_xyz_toml = sub / "bad_xyz.toml"
    bad_xyz_toml.write_text(
        """
[calculation]
temperatures_k = [300.0]
[[reactants]]
xyz_file = "geoms/trunc.xyz"
[transition_state]
xyz_file = "geoms/ts.xyz"
""",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="truncated XYZ"):
        load_toml(bad_xyz_toml)


def test_toml_schema_unknown_keys_and_invalid_types_diagnostics(tmp_path: Path) -> None:
    base_reactant: dict[str, object] = {
        "name": "R",
        "mass_amu": 20.0,
        "rotor_type": "atomic",
    }
    base_ts: dict[str, object] = {
        "name": "TS",
        "mass_amu": 20.0,
        "rotor_type": "atomic",
        "electronic_energy_kj_mol": 25.0,
        "imaginary_frequency_cm1": 900.0,
    }

    # Misspelled top-level key suggests 'reactants'
    with pytest.raises(ValueError, match="unknown key 'reactant'.*did you mean 'reactants'"):
        parse_toml_data(
            {
                "calculation": {"temperatures_k": [300.0]},
                "reactant": [base_reactant],
                "transition_state": base_ts,
            }
        )

    # Misspelled [calculation] key suggests 'temperatures_k'
    with pytest.raises(ValueError, match="unknown key 'tempratures_k'.*temperatures_k"):
        parse_toml_data(
            {
                "calculation": {"tempratures_k": [300.0]},
                "reactants": [base_reactant],
                "transition_state": base_ts,
            }
        )

    # Misspelled species key suggests 'symmetry_number'
    with pytest.raises(ValueError, match="unknown key 'symetry_number'.*symmetry_number"):
        parse_toml_data(
            {
                "calculation": {"temperatures_k": [300.0]},
                "reactants": [{**base_reactant, "symetry_number": 2}],
                "transition_state": base_ts,
            }
        )

    # Boolean passed for temperature or symmetry_number
    with pytest.raises(ValueError, match="real number"):
        parse_toml_data(
            {
                "calculation": {"temperatures_k": [True]},
                "reactants": [base_reactant],
                "transition_state": base_ts,
            }
        )

    # Conflicting [calculation].tunneling and [tunneling].method
    with pytest.raises(ValueError, match="conflicting tunneling methods"):
        parse_toml_data(
            {
                "calculation": {"temperatures_k": [300.0], "tunneling": "wigner"},
                "reactants": [base_reactant],
                "transition_state": base_ts,
                "tunneling": {"method": "eckart"},
            }
        )

    # Rate unit incompatible with molecularity caught during TOML parsing/validation
    with pytest.raises(ValueError, match="unimolecular rates must use s\\^-1"):
        parse_toml_data(
            {
                "calculation": {
                    "temperatures_k": [300.0],
                    "rate_unit": "cm^3 molecule^-1 s^-1",
                },
                "reactants": [base_reactant],
                "transition_state": base_ts,
            }
        )

    # CVT without [path] caught during TOML validation
    with pytest.raises(ValueError, match="requires a \\[path\\] section"):
        parse_toml_data(
            {
                "calculation": {"temperatures_k": [300.0], "method": "cvt"},
                "reactants": [base_reactant],
                "transition_state": base_ts,
            }
        )

    # SCT without [path] or [tunneling.profile] caught during TOML validation
    with pytest.raises(ValueError, match="requires either \\[tunneling.profile\\] or \\[path\\]"):
        parse_toml_data(
            {
                "calculation": {"temperatures_k": [300.0], "tunneling": "sct"},
                "reactants": [base_reactant],
                "transition_state": base_ts,
            }
        )

    # Wigner without TS imaginary frequency caught during TOML validation
    ts_no_imag = {k: v for k, v in base_ts.items() if k != "imaginary_frequency_cm1"}
    with pytest.raises(ValueError, match="imaginary frequency"):
        parse_toml_data(
            {
                "calculation": {"temperatures_k": [300.0], "tunneling": "wigner"},
                "reactants": [base_reactant],
                "transition_state": ts_no_imag,
            }
        )

    # Combining fu40_path with a .toml file in load_input raises ValueError
    dummy_toml = tmp_path / "dummy.toml"
    dummy_toml.write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="cannot be combined with a TOML"):
        load_input(dummy_toml, fu40_path="other.fu40")


def _collinear_h3_hessian_au(k_sym: float, k_rc: float, k_bend: float) -> np.ndarray:
    """Construct a 9x9 Cartesian Hessian (in Hartree/bohr^2) for collinear H-H-H along z."""

    hess = np.zeros((9, 9), dtype=np.float64)
    # Bending springs along x (indices 0, 3, 6) and y (indices 1, 4, 7): v = x1 - 2*x2 + x3
    bend_vec = np.array([1.0, -2.0, 1.0], dtype=np.float64)
    bend_block = k_bend * np.outer(bend_vec, bend_vec)
    for offset in (0, 1):
        idx = [offset, 3 + offset, 6 + offset]
        hess[np.ix_(idx, idx)] = bend_block

    # Stretching along z (indices 2, 5, 8):
    # symmetric stretch u_s = (z3 - z1)/sqrt(2), reaction coord u_a = (z1 - 2*z2 + z3)/sqrt(6)
    u_s = np.array([-1.0, 0.0, 1.0], dtype=np.float64) / math.sqrt(2.0)
    u_a = np.array([1.0, -2.0, 1.0], dtype=np.float64) / math.sqrt(6.0)
    z_block = k_sym * np.outer(u_s, u_s) + k_rc * np.outer(u_a, u_a)
    z_idx = [2, 5, 8]
    hess[np.ix_(z_idx, z_idx)] = z_block
    return hess


def test_legacy_fu5_and_fu40_hessian_projection_units_and_saddle_insertion(
    tmp_path: Path,
) -> None:
    # Collinear H + H2 -> H2 + H in atomic units with FREQSOURCE HESSIAN (PACKED)
    fu5_text = """
*GENERAL
  TITLE
   Collinear H + H2 unit40 Hessian test
  END
  ATOMS
    1  H  1.007825D+00
    2  H
    3  H
  END
  INPUNIT BOHR
*REACT1
  GEOM
    1   0.0   0.0  -10.0
  END
  ELEC
    2.  0.0D+00
  END
  SPECIES ATOMIC
*REACT2
  GEOM
    2   0.0   0.0   0.0
    3   0.0   0.0   1.401000D+00
  END
  SPECIES LINRP
*PROD1
  GEOM
    1   0.0   0.0  -1.401000D+00
    2   0.0   0.0   0.0
  END
  SPECIES LINRP
*PROD2
  GEOM
    3   0.0   0.0   10.0
  END
  ELEC
    2   0.0
  END
  SPECIES ATOMIC
*START
  GEOM
    1   0.0   0.0  -1.757000D+00
    2   0.0   0.0   0.000000D+00
    3   0.0   0.0   1.757000D+00
  END
  ELEC
    2   0.0
  END
  SPECIES LINTS
*PATH
  SCALEMASS 1.007825D+00
*TUNNEL
  SCT
*RATE
  SIGMAF 2
  SIGMAR 2
  CVT
  TEMP
    300.0, 500.0
  END
"""
    # Diatomic H2 6x6 Hessian along z (bond force constant k = 0.37 Hartree/bohr^2)
    h2_hess = np.zeros((6, 6), dtype=np.float64)
    h2_hess[2, 2] = h2_hess[5, 5] = 0.37
    h2_hess[2, 5] = h2_hess[5, 2] = -0.37
    r2_packed = " ".join(
        f"{h2_hess[r, c]:.8e}" for r in range(6) for c in range(r + 1)
    )

    ts_hess = _collinear_h3_hessian_au(k_sym=0.22, k_rc=-0.08, k_bend=0.025)
    ts_packed = " ".join(
        f"{ts_hess[r, c]:.8e}" for r in range(9) for c in range(r + 1)
    )

    mep_hess = _collinear_h3_hessian_au(k_sym=0.26, k_rc=0.05, k_bend=0.022)
    mep_packed = " ".join(
        f"{mep_hess[r, c]:.8e}" for r in range(9) for c in range(r + 1)
    )

    # Deliberately omit s = 0.0 from *POINT40 so legacy_to_calculation inserts & interpolates s=0
    fu40_text = f"""
*GEN40
  GEOMUNIT AU
  FREQSOURCE HESSIAN
  HESSFORM PACKED
*R140
  VVALUE 0.0
*R240
  VVALUE 0.0
  HESSIAN
  {r2_packed}
  END
*P140
  VVALUE 0.0
  HESSIAN
  {r2_packed}
  END
*P240
  VVALUE 0.0
*SADDLE40
  VVALUE 1.5600D-02
  HESSIAN
  {ts_packed}
  END
*POINT40
  SMEP -0.5000-00
  VMEP  1.2000D-02
  GEOM
    0.0 0.0 -1.95
    0.0 0.0  0.00
    0.0 0.0  1.60
  END
  GRADS
    0.0 0.0 -0.02  0.0 0.0 0.04  0.0 0.0 -0.02
  END
  HESSIAN
  {mep_packed}
  END
*POINT40
  SMEP -0.2500D+00
  VMEP  1.4500D-02
  GEOM
    0.0 0.0 -1.85
    0.0 0.0  0.00
    0.0 0.0  1.68
  END
  GRADS
    0.0 0.0 -0.01  0.0 0.0 0.02  0.0 0.0 -0.01
  END
  HESSIAN
  {mep_packed}
  END
*POINT40
  SMEP  0.2500D+00
  VMEP  1.4500D-02
  GEOM
    0.0 0.0 -1.68
    0.0 0.0  0.00
    0.0 0.0  1.85
  END
  FORCES
    0.0 0.0 -0.01  0.0 0.0 0.02  0.0 0.0 -0.01
  END
  HESSIAN
  {mep_packed}
  END
*POINT40
  SMEP  0.5000D+00
  VMEP  1.2000D-02
  GEOM
    0.0 0.0 -1.60
    0.0 0.0  0.00
    0.0 0.0  1.95
  END
  FORCES
    0.0 0.0 -0.02  0.0 0.0 0.04  0.0 0.0 -0.02
  END
  HESSIAN
  {mep_packed}
  END
"""
    fu5_path = tmp_path / "h3_case.fu5"
    fu40_path = tmp_path / "h3_case.fu40"
    fu5_path.write_text(fu5_text, encoding="utf-8")
    fu40_path.write_text(fu40_text, encoding="utf-8")

    # load_input without fu40_path returns LegacyInput; with fu40_path returns LoadedCalculation
    raw_doc = load_input(fu5_path)
    assert isinstance(raw_doc, LegacyInput)

    # Auto-discovery of sibling .fu40 AND relative fu40_path resolution
    auto_calc = legacy_to_calculation(raw_doc)
    direct_calc = load_input(fu5_path, fu40_path="h3_case.fu40")
    assert isinstance(direct_calc, LoadedCalculation)
    assert auto_calc.options.method == "cvt"
    assert auto_calc.options.tunneling == "sct"
    assert auto_calc.reaction.path is not None
    # 4 POINT40 sections + 1 automatically inserted s=0.0 saddle point = 5 points
    assert len(auto_calc.reaction.path.points) == 5
    assert any(pt.coordinate == 0.0 for pt in auto_calc.reaction.path.points)

    # Verify unit conversions: bohr -> angstrom, Hartree -> kJ/mol
    assert math.isclose(
        auto_calc.reaction.transition_state.atoms[2].z_angstrom,
        1.757 * BOHR_ANGSTROM,
        rel_tol=1.0e-12,
    )
    assert math.isclose(
        auto_calc.reaction.transition_state.electronic_energy_kj_mol,
        1.56e-2 * HARTREE_KJ_MOL,
        rel_tol=1.0e-12,
    )
    assert len(auto_calc.reaction.transition_state.imaginary_frequencies_cm1) == 1

    res = calculate_rates(direct_calc.reaction, direct_calc.options, name=direct_calc.name)
    assert len(res.rows) == 2
    assert all(row.k_final > 0.0 and math.isfinite(row.k_final) for row in res.rows)


def test_legacy_fu5_with_classic_fu30_end_to_end(tmp_path: Path) -> None:
    fu5_text = """
*GENERAL
  TITLE
   H + H2 with companion .fu30
  END
  ATOMS
    1 H
    2 H
    3 H
  END
  INPUNIT AU
*REACT1
  GEOM
    1  0.0  0.0 -10.0
  END
  ELEC
    2  0.0
  END
  SPECIES ATOMIC
*REACT2
  GEOM
    2  0.0  0.0  0.0
    3  0.0  0.0  1.401
  END
  SPECIES LINRP
*START
  GEOM
    1  0.0  0.0 -1.757
    2  0.0  0.0  0.000
    3  0.0  0.0  1.757
  END
  ELEC
    2  0.0
  END
  SPECIES LINTS
*TUNNEL
  ZCT
*RATE
  SIGMAF 2
  CVT
  TEMP
    300.0  600.0
  END
"""
    h1_packed = " ".join("0.0" for _ in range(6))
    h2_hess = np.zeros((6, 6), dtype=np.float64)
    h2_hess[2, 2] = h2_hess[5, 5] = 0.37
    h2_hess[2, 5] = h2_hess[5, 2] = -0.37
    r2_packed = " ".join(f"{h2_hess[r, c]:.6e}" for r in range(6) for c in range(r + 1))

    ts_hess = _collinear_h3_hessian_au(0.22, -0.08, 0.025)
    ts_packed = " ".join(f"{ts_hess[r, c]:.6e}" for r in range(9) for c in range(r + 1))
    mep_hess = _collinear_h3_hessian_au(0.25, 0.05, 0.022)
    mep_packed = " ".join(f"{mep_hess[r, c]:.6e}" for r in range(9) for c in range(r + 1))

    fu30_text = f"""
H + H2 Unit 30 multi-record test
 2  0  0  0  0  0
REACT1
  0.0
  0.0 0.0 -10.0
  {h1_packed}
END
REACT2
  0.0
  0.0 0.0 0.0   0.0 0.0 1.401
  {r2_packed}
END
SADDLE
  1.5600D-02
  0.0 0.0 -1.757  0.0 0.0 0.0  0.0 0.0 1.757
  {ts_packed}
END
POINT -0.40D+00  1.25D-02
  0.0 0.0 -1.90  0.0 0.0 0.0  0.0 0.0 1.62
  0.0 0.0 -0.01  0.0 0.0 0.02 0.0 0.0 -0.01
  {mep_packed}
END
POINT  0.00D+00  1.56D-02
  0.0 0.0 -1.757  0.0 0.0 0.0  0.0 0.0 1.757
  {ts_packed}
END
POINT  0.40D+00  1.25D-02
  0.0 0.0 -1.62  0.0 0.0 0.0  0.0 0.0 1.90
  0.0 0.0  0.01  0.0 0.0 -0.02 0.0 0.0 0.01
  {mep_packed}
END
"""
    fu5_file = tmp_path / "h3_u30.fu5"
    fu30_file = tmp_path / "h3_u30.fu30"
    fu5_file.write_text(fu5_text, encoding="utf-8")
    fu30_file.write_text(fu30_text, encoding="utf-8")

    # Auto-discovers companion .fu30 next to .fu5, and also works via load_input(..., fu30_path=...)
    calc = load_input(fu5_file, fu30_path="h3_u30.fu30")
    assert isinstance(calc, LoadedCalculation)
    assert calc.options.method == "cvt"
    assert calc.options.tunneling == "zct"
    assert calc.reaction.path is not None
    assert len(calc.reaction.path.points) == 3

    result = calculate_rates(calc.reaction, calc.options, name=calc.name)
    assert len(result.rows) == 2
    assert all(r.k_cvt is not None and r.k_cvt <= r.k_tst * 1.0001 for r in result.rows)


def test_legacy_unit_variants_and_malformed_companion_errors() -> None:
    au_to_cm1 = HARTREE_J / (PLANCK_J_S * LIGHT_SPEED_M_S * 100.0)
    dat_ang = parse_legacy_text(
        """
*GENERAL
  ATOMS
    1 H
    2 H
  END
  INPUNIT ANGSTROM
*REACT1
  GEOM
    1  0.0 0.0 0.0
    2  0.0 0.0 0.74
  END
  SPECIES LINRP
*START
  GEOM
    1  0.0 0.0 0.0
    2  0.0 0.0 1.20
  END
  SPECIES LINTS
*TUNNEL
  WIGNER
*RATE
  TST
  TEMP
    300.0
  END
"""
    )
    fu40_au_freq = f"""
*GEN40
  GEOMUNIT ANGSTROM
  FREQSOURCE READ
  FREQUNIT AU
  EUNIT KCAL
*R140
  VVALUE 0.0
  FREQ
    {4400.0 / au_to_cm1:.12e}
  END
*SADDLE40
  VVALUE 10.0
  WSTAR {900.0 / au_to_cm1:.12e}
"""
    calc = legacy_to_calculation(dat_ang, fu40_text=fu40_au_freq)
    assert calc.options.tunneling == "wigner"
    assert math.isclose(calc.reaction.reactants[0].atoms[1].z_angstrom, 0.74, rel_tol=1.0e-12)
    assert math.isclose(
        calc.reaction.transition_state.electronic_energy_kj_mol,
        10.0 * CAL_TO_J,
        rel_tol=1.0e-12,
    )
    assert math.isclose(
        calc.reaction.reactants[0].positive_frequencies_cm1[0], 4400.0, rel_tol=1.0e-9
    )
    assert math.isclose(
        calc.reaction.transition_state.imaginary_frequencies_cm1[0], -900.0, rel_tol=1.0e-9
    )

    # Missing companion .fu40/.fu30
    with pytest.raises(ValueError, match="companion .fu40/.fu30"):
        legacy_to_calculation(dat_ang)

    # Missing *GENERAL / ATOMS
    no_atoms = parse_legacy_text("*GENERAL\n INPUNIT AU\n*RATE\n TEMP\n 300.\n END\n")
    with pytest.raises(ValueError, match="missing \\*GENERAL / ATOMS"):
        legacy_to_calculation(no_atoms, fu40_text=fu40_au_freq)

    # Undeclared atom index in GEOM
    bad_idx_dat = parse_legacy_text(
        "*GENERAL\n ATOMS\n 1 H\n END\n"
        "*REACT1\n GEOM\n 9 0.0 0.0 0.0\n END\n"
        "*START\n GEOM\n 1 0.0 0.0 0.0\n END\n"
        "*RATE\n TEMP\n 300.\n END\n"
    )
    with pytest.raises(ValueError, match="not declared in \\*GENERAL/ATOMS"):
        legacy_to_calculation(
            bad_idx_dat,
            fu40_text="*GEN40\n*R140\n VVALUE 0.0\n*SADDLE40\n VVALUE 0.0\n",
        )

    # Truncated FULL Hessian in .fu40
    trunc_full_fu40 = """
*GEN40
  FREQSOURCE HESSIAN
  HESSFORM FULL
*R140
  VVALUE 0.0
  HESSIAN
    0.1 0.2 0.3
  END
*SADDLE40
  VVALUE 0.0
  HESSIAN
    0.1 0.2 0.3
  END
"""
    with pytest.raises(ValueError, match="full Hessian in \\*R140 requires 36 values, got 3"):
        legacy_to_calculation(dat_ang, fu40_text=trunc_full_fu40)


def test_legacy_full_hessian_indexed_point40_geom_and_method_mappings(
    tmp_path: Path,
) -> None:
    # Headerless XYZ file & calculation validation branches
    hdrless_xyz = tmp_path / "raw.xyz"
    hdrless_xyz.write_text("# raw comment\nH 0.0 0.0 -0.37\nH 0.0 0.0 0.37\n", encoding="utf-8")
    loaded_xyz = parse_toml_data(
        {
            "calculation": {"temperatures_k": [300.0]},
            "reactants": [
                {"name": "H2", "xyz_file": str(hdrless_xyz), "frequencies_cm1": [4400.0]}
            ],
            "transition_state": {
                "name": "TS",
                "xyz_file": str(hdrless_xyz),
                "electronic_energy_kj_mol": 10.0,
            },
        }
    )
    assert len(loaded_xyz.reaction.reactants[0].atoms) == 2

    with pytest.raises(ValueError, match="cannot specify both 'atoms' and 'xyz_file'"):
        parse_toml_data(
            {
                "calculation": {"temperatures_k": [300.0]},
                "reactants": [
                    {
                        "name": "H",
                        "xyz_file": str(hdrless_xyz),
                        "atoms": [{"symbol": "H", "xyz": [0.0, 0.0, 0.0]}],
                    }
                ],
                "transition_state": {"name": "TS", "mass_amu": 1.0, "rotor_type": "atomic"},
            }
        )

    with pytest.raises(ValueError, match="both 'rate_unit' and 'output_rate_unit'"):
        parse_toml_data(
            {
                "calculation": {
                    "temperatures_k": [300.0],
                    "rate_unit": "s^-1",
                    "output_rate_unit": "s^-1",
                },
                "reactants": [{"name": "A", "mass_amu": 10.0, "rotor_type": "atomic"}],
                "transition_state": {"name": "TS", "mass_amu": 10.0, "rotor_type": "atomic"},
            }
        )

    # Full Hessian + 4-column indexed POINT40/GEOM + POINT40 without GEOM + explicit BFS + MUOMT/US
    dat_us = parse_legacy_text(
        """
*GENERAL
  ATOMS
    1 H
    2 H
  END
  INPUNIT ANG
*REACT1
  GEOM
    1 0.0 0.0 0.0
    2 0.0 0.0 0.74
  END
  SPECIES LINRP
*START
  GEOM
    1 0.0 0.0 0.0
    2 0.0 0.0 1.10
  END
  SPECIES LINTS
*TUNNEL
  MUOMT
*RATE
  US
  TEMP
    300.0
  END
"""
    )
    h2_full = np.zeros((6, 6), dtype=np.float64)
    h2_full[2, 2] = h2_full[5, 5] = 0.35
    h2_full[2, 5] = h2_full[5, 2] = -0.35
    full_36 = " ".join(f"{v:.6e}" for v in h2_full.ravel())

    ts_full = np.zeros((6, 6), dtype=np.float64)
    ts_full[2, 2] = ts_full[5, 5] = -0.08
    ts_full[2, 5] = ts_full[5, 2] = 0.08
    ts_36 = " ".join(f"{v:.6e}" for v in ts_full.ravel())

    fu40_full = f"""
*GEN40
  GEOMUNIT ANG
  FREQSOURCE HESSIAN
  HESSFORM FULL
  EUNIT KJ
*R140
  VVALUE 0.0
  HESSIAN
    {full_36}
  END
*SADDLE40
  VVALUE 35.0
  HESSIAN
    {ts_36}
  END
*POINT40
  SMEP -0.3
  VMEP 25.0
  GEOM
    1 0.0 0.0 0.0
    2 0.0 0.0 0.95
  END
  FREQ
    1800.0
  END
  BFS
    0.15
  END
*POINT40
  SMEP 0.0
  VMEP 35.0
  FREQ
    1500.0
  END
  BFS
    0.25
  END
*POINT40
  SMEP 0.3
  VMEP 22.0
  FREQ
    1700.0
  END
  BFS
    0.10
  END
"""
    calc_us = legacy_to_calculation(dat_us, fu40_text=fu40_full)
    assert calc_us.options.method == "us"
    assert calc_us.options.tunneling == "muomt"
    assert calc_us.reaction.path is not None
    assert calc_us.reaction.path.points[0].curvatures_bohr_inv == (0.15,)
    assert math.isclose(
        calc_us.reaction.path.points[0].dividing_surface.atoms[1].z_angstrom, 0.95, rel_tol=1.0e-12
    )
    # Middle point had no GEOM -> falls back to ts.atoms
    assert math.isclose(
        calc_us.reaction.path.points[1].dividing_surface.atoms[1].z_angstrom, 1.10, rel_tol=1.0e-12
    )

    for bad_gen40 in (
        "*GEN40\n FREQSOURCE BOGUS\n",
        "*GEN40\n FREQUNIT BOGUS\n",
        "*GEN40\n EUNIT BOGUS\n",
        "*GEN40\n HESSFORM BOGUS\n",
        "*GEN40\n GEOMUNIT BOGUS\n",
    ):
        with pytest.raises(ValueError, match="unsupported"):
            legacy_to_calculation(dat_us, fu40_text=bad_gen40)


def test_regression_empty_tunneling_profile_diatomic_default_and_fu30_freq_e2e() -> None:
    # 1. Explicit empty [tunneling.profile] must raise ValueError even when tunneling != "wkb"
    for tun_method in ("none", "wigner", "zct"):
        with pytest.raises(ValueError, match="tunneling.profile requires 'coordinates_angstrom'"):
            parse_toml_data(
                {
                    "calculation": {"temperatures_k": [300.0], "tunneling": tun_method},
                    "reactants": [{"name": "R", "mass_amu": 10.0, "rotor_type": "atomic"}],
                    "transition_state": {
                        "name": "TS",
                        "mass_amu": 10.0,
                        "rotor_type": "atomic",
                        "electronic_energy_kj_mol": 20.0,
                        "imaginary_frequency_cm1": 800.0,
                    },
                    "tunneling": {"profile": {}},
                }
            )

    # 2. 2-atom species omitting SPECIES in .dat/.fu5 defaults to linear rotor (LINRP / LINTS)
    dat_diatomic_no_species = parse_legacy_text(
        """
*GENERAL
  ATOMS
    1 H
    2 H
  END
  INPUNIT ANGSTROM
*REACT1
  GEOM
    1  0.0 0.0 0.0
    2  0.0 0.0 0.74
  END
*START
  GEOM
    1  0.0 0.0 0.0
    2  0.0 0.0 1.20
  END
*RATE
  TST
  TEMP
    300.0
  END
"""
    )
    calc_diatomic = legacy_to_calculation(
        dat_diatomic_no_species,
        fu40_text=(
            "*GEN40\n GEOMUNIT ANGSTROM\n FREQSOURCE READ\n"
            "*R140\n VVALUE 0.0\n FREQ\n 4401.0\n END\n"
            "*SADDLE40\n VVALUE 0.02\n WSTAR 900.0\n"
        ),
    )
    assert calc_diatomic.reaction.reactants[0].rotor_type == "linear"
    assert calc_diatomic.reaction.transition_state.rotor_type == "linear"

    # 3. End-to-end .dat + frequency-mode .fu30 (LOPT(4)=2, LOPT(5)=1, no NATOMS, no SPECIES on R2)
    dat_h3 = parse_legacy_text(
        """
*GENERAL
  TITLE
   H + H2 frequency-mode .fu30 SCT test
  END
  ATOMS
    1 H
    2 H
    3 H
  END
  INPUNIT AU
*REACT1
  GEOM
    1 0.0 0.0 -10.0
  END
  ELEC
    2 0.0
  END
*REACT2
  GEOM
    2 0.0 0.0 0.0
    3 0.0 0.0 1.401
  END
*START
  GEOM
    1 0.0 0.0 -1.757
    2 0.0 0.0  0.000
    3 0.0 0.0  1.757
  END
  ELEC
    2 0.0
  END
  SPECIES LINTS
*PATH
  SCALEMASS 1.007825
*TUNNEL
  SCT
*RATE
  SIGMAF 2
  CVT
  TEMP
    300.0  500.0
  END
"""
    )
    fu30_freq_bfs = """
H + H2 frequency-mode .fu30 with BFS curvatures
2 0 0 2 1 0
REACT1
  0.0
  0.0 0.0 -10.0
END
REACT2
  0.0
  0.0 0.0 0.0   0.0 0.0 1.401
  4401.0
END
SADDLE
  0.0156
  0.0 0.0 -1.757  0.0 0.0 0.0  0.0 0.0 1.757
  2050.0 900.0 900.0 -1500.0
END
POINT -0.50  0.0120
  0.0 0.0 -1.95  0.0 0.0 0.0  0.0 0.0 1.60
  0.0 0.0 -0.02  0.0 0.0 0.04 0.0 0.0 -0.02
  2600.0 700.0 700.0
  0.30   0.01  0.01
END
POINT  0.00  0.0156
  0.0 0.0 -1.757  0.0 0.0 0.0  0.0 0.0 1.757
  2050.0 900.0 900.0
  0.55   0.00  0.00
END
POINT  0.50  0.0120
  0.0 0.0 -1.60  0.0 0.0 0.0  0.0 0.0 1.95
  0.0 0.0  0.02  0.0 0.0 -0.04 0.0 0.0 0.02
  2600.0 700.0 700.0
  0.30   0.01  0.01
END
"""
    calc_fu30 = legacy_to_calculation(dat_h3, fu30_text=fu30_freq_bfs)
    assert calc_fu30.reaction.reactants[0].rotor_type == "atomic"
    assert calc_fu30.reaction.reactants[1].rotor_type == "linear"
    assert calc_fu30.reaction.path is not None
    assert len(calc_fu30.reaction.path.points) == 3
    for pt in calc_fu30.reaction.path.points:
        assert len(pt.dividing_surface.positive_frequencies_cm1) == 3
        assert len(pt.curvatures_bohr_inv) == 3
    assert calc_fu30.reaction.path.points[1].curvatures_bohr_inv == (0.55, 0.0, 0.0)

    res = calculate_rates(calc_fu30.reaction, calc_fu30.options, name=calc_fu30.name)
    assert len(res.rows) == 2
    assert all(row.k_final > 0.0 and (row.kappa_sct or 0.0) > 1.0 for row in res.rows)
