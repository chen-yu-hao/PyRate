from __future__ import annotations

import importlib.util
import json
import stat
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from pyrate.constants import AVOGADRO_MOL
from pyrate.head_to_head import (
    PolyrateExecutionError,
    auto_column_map,
    compare_fu15_to_pyrate,
    parse_fu15_tables,
    run_head_to_head,
    run_polyrate,
)

FU15 = """
 Summary of forward rate constants (cm**3/molecule-1 s-1) :
     T(K) TST CVT CVT/ZCT CVT/SCT
   200.0 1.00D-20 1.50D-20 2.00D-20 3.00D-20
   300.0 2.00D-19 2.50D-19 3.00D-19 4.00D-19

 Summary of reverse rate constants (s-1) :
     T(K) TST CVT
   200.0 1.00D+01 1.20D+01
   300.0 2.00D+01 2.20D+01
"""

CH5_DAT_TEXT = """
*General
  TITLE
   CH3 + H-H -> CH4 + H Conventional TST - Data input from Unit 40
  END
  ATOMS
    1 C
    2 H
    3 H
    4 H
    5 H
    6 H
  END
  INPUNIT AU
*ENERGETICS
  POTENTIAL unit40
*REACT1
  GEOM
   1    0.000000   0.000000   0.000000
   2    0.000000   0.000000   2.046574
   3    1.772385   0.000000  -1.023287
   4   -1.772385   0.000000  -1.023287
  END
  ELEC
    2   0.0
  END
*REACT2
  GEOM
   5    0.000000  30.000000   0.000000
   6    0.000000  31.404067   0.000000
  END
  ELEC
    1   0.0
  END
  SPECIES LINRP
*PROD1
  GEOM
   1    0.000000   0.000000   0.000000
   2    0.000000   0.000000   2.065471
   3    1.947372   0.000000  -0.688415
   4   -0.973686  -1.686473  -0.688415
   5   -0.973686   1.686473  -0.688415
  END
  ELEC
    1   0.0
  END
*PROD2
  GEOM
   6  -15.102738  26.158701 -10.677688
  END
  ELEC
    2   0.0
  END
  SPECIES ATOMIC
*START
  GEOM
   1    0.000000   0.000000   0.000000
   2    0.000000   0.000000   2.057913
   3    1.871577   0.000000  -0.855689
   4   -0.935788  -1.620833  -0.855689
   5   -1.275994   2.210086  -0.622108
   6   -2.092979   3.625178  -1.020435
  END
  ELEC
    2   0.0
  END
  SPECIES NONLINTS
*RATE
  BOTHK
  SIGMAF 4
  SIGMAR 4
  TST
  NOCVT
  TEMP
    298. 300. 372. 400. 424. 500. 600. 667. 1000. 1340. 1500. 1550.
  END
"""

CH5_FU40_TEXT = """
*gen40
  geomunit bohr
  freqsource read
  frequnit waven
*r140
  vvalue 0.0
  freq
  3309.974  3309.974  3127.989  1435.989  1435.989  431.997
  end
*r240
  vvalue 0.0
  freq
  4421.966
  end
*p140
  vvalue -0.003984
  freq
  3166.975  3166.975  3166.975  3046.975  1572.988  1572.988
  1366.989  1366.989  1366.989
  end
*p240
  vvalue 0.0
*saddle40
  vvalue 0.018804
  freq
  3235.976  3235.976  3089.977  1763.986  1458.989  1458.550
  1151.991  1151.991  1110.991   533.996   533.996
  end
  wstar 1528.988
"""

CH5_FU15_TEXT = """
 Forward TST rate constants:

      T(K)           TST

     298.00        1.67E-21
     300.00        1.93E-21
     372.00        1.23E-19
     400.00        4.11E-19
     424.00        1.02E-18
     500.00        1.03E-17
     600.00        8.97E-17
     667.00        2.71E-16
    1000.00        8.62E-15
    1340.00        6.12E-14
    1500.00        1.20E-13
    1550.00        1.44E-13
"""


def _result() -> dict[str, Any]:
    factor = 1e-6 * AVOGADRO_MOL
    return {
        "rows": [
            {
                "temperature_k": 200.0,
                "k_tst": 1e-20 * factor,
                "k_cvt": 1.5e-20 * factor,
                "rate_unit": "m^3 mol^-1 s^-1",
            },
            {
                "temperature_k": 300.0,
                "k_tst": 2e-19 * factor,
                "k_cvt": 2.5e-19 * factor,
                "rate_unit": "m^3 mol^-1 s^-1",
            },
        ]
    }


def _load_compare_tool(project_root: Path) -> ModuleType:
    tool_path = project_root / "tools" / "compare_polyrate_rates.py"
    spec = importlib.util.spec_from_file_location("compare_polyrate_rates", tool_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _write_executable(path: Path, body: str) -> Path:
    if sys.platform == "win32":
        py_path = path.with_suffix(".py")
        py_path.write_text(f"{body}\n", encoding="utf-8")
        cmd_path = path.with_suffix(".cmd")
        cmd_path.write_text(
            f'@echo off\r\n"{sys.executable}" "{py_path}" %*\r\n',
            encoding="utf-8",
        )
        return cmd_path
    path.write_text(f"#!{sys.executable}\n{body}\n", encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return path


def test_all_forward_reverse_tables_are_preserved() -> None:
    tables = parse_fu15_tables(FU15)
    assert len(tables) == 2
    assert (tables[0].direction, tables[1].direction) == ("forward", "reverse")
    assert tables[0].column("CVT/SCT") == (3e-20, 4e-19)


def test_units_and_explicit_method_mapping() -> None:
    report = compare_fu15_to_pyrate(parse_fu15_tables(FU15)[0], _result())
    assert report.success
    assert (report.compared, report.passed, report.failed, report.unmapped) == (
        4,
        4,
        0,
        4,
    )
    rel_errors = [
        point.relative_error
        for point in report.points
        if point.relative_error is not None
    ]
    assert max(rel_errors) < 1e-12
    assert not compare_fu15_to_pyrate(
        parse_fu15_tables(FU15)[0], _result(), strict=True
    ).success


def test_mismatch_does_not_pass() -> None:
    result = _result()
    result["rows"][0]["k_tst"] *= 1.5
    report = compare_fu15_to_pyrate(parse_fu15_tables(FU15)[0], result)
    assert not report.success
    assert report.failed == 1


def test_missing_temperature_never_passes() -> None:
    result = _result()
    result["rows"].pop()
    report = compare_fu15_to_pyrate(parse_fu15_tables(FU15)[0], result)
    assert not report.success
    assert report.unavailable == 2


def test_missing_mapped_field_never_passes() -> None:
    result = _result()
    result["rows"][1]["k_cvt"] = None
    report = compare_fu15_to_pyrate(parse_fu15_tables(FU15)[0], result)
    assert not report.success
    assert report.unavailable == 1


def test_mismatched_rate_dimensions_rejected() -> None:
    with pytest.raises(ValueError, match="first-order and second-order"):
        compare_fu15_to_pyrate(parse_fu15_tables(FU15)[1], _result())


def test_no_comparable_columns_is_not_success() -> None:
    report = compare_fu15_to_pyrate(
        parse_fu15_tables(FU15)[0], _result(), column_map={}
    )
    assert report.compared == 0
    assert not report.success


def test_unknown_unit_is_not_silently_assumed() -> None:
    result = _result()
    result["rows"][0]["rate_unit"] = "unknown"
    with pytest.raises(ValueError, match="unrecognized rate unit"):
        compare_fu15_to_pyrate(parse_fu15_tables(FU15)[0], result)


def test_nonfinite_value_fails_with_json_serializable_report() -> None:
    result = _result()
    result["rows"][0]["k_tst"] = float("inf")
    report = compare_fu15_to_pyrate(parse_fu15_tables(FU15)[0], result)
    assert not report.success
    assert report.failed == 1
    assert '"relative_error": null' in json.dumps(report.as_dict(), allow_nan=False)


def test_fortran_overflow_and_division_overflow_are_json_safe() -> None:
    overflow_fu15 = """
 Summary of forward rate constants (s-1) :
   T(K)      TST        CVT       CVT/SCT
  200.0   ********   1.00D-200   ********
  300.0   0.00D+00   2.00D+00    4.00D+00
"""
    table = parse_fu15_tables(overflow_fu15)[0]
    payload = {
        "rows": [
            {
                "temperature_k": 200.0,
                "k_tst": 1.0,
                "k_cvt": 1.0e200,
                "rate_unit": "s⁻¹",
            },
            {
                "temperature_k": 300.0,
                "k_tst": 0.0,
                "k_cvt": 2.0,
                "rate_unit": "s⁻¹",
            },
        ]
    }
    report = compare_fu15_to_pyrate(table, payload)
    assert not report.success
    assert report.passed == 2
    assert report.failed == 2
    serialized = json.dumps(report.as_dict(), allow_nan=False)
    decoded = json.loads(serialized)
    assert any(pt["reference_value"] is None for pt in decoded["points"])


def test_zero_and_near_zero_rates_with_absolute_tolerance() -> None:
    zero_fu15 = """
 Summary of forward rate constants (s-1) :
   T(K)      TST
  100.0   0.00D+00
"""
    table = parse_fu15_tables(zero_fu15)[0]
    payload = {
        "rows": [
            {"temperature_k": 100.0, "k_tst": 1.0e-25, "rate_unit": "s^-1"},
        ]
    }
    assert not compare_fu15_to_pyrate(table, payload).success
    passing = compare_fu15_to_pyrate(table, payload, absolute_tolerance=1.0e-20)
    assert passing.success
    assert passing.passed == 1


def test_validation_guards_on_compare_fu15_to_pyrate() -> None:
    ref = parse_fu15_tables(FU15)[0]
    with pytest.raises(ValueError, match="no Polyrate rate summary"):
        parse_fu15_tables("no summary here")
    with pytest.raises(ValueError, match="relative_tolerance"):
        compare_fu15_to_pyrate(ref, _result(), relative_tolerance=-1.0)
    with pytest.raises(ValueError, match="absolute_tolerance"):
        compare_fu15_to_pyrate(ref, _result(), absolute_tolerance=-1.0)
    with pytest.raises(ValueError, match="temperature_tolerance_k"):
        compare_fu15_to_pyrate(ref, _result(), temperature_tolerance_k=float("nan"))
    with pytest.raises(ValueError, match="unsupported PyRate fields"):
        compare_fu15_to_pyrate(ref, _result(), column_map={"TST": "not_a_field"})
    with pytest.raises(ValueError, match="non-empty rows"):
        compare_fu15_to_pyrate(ref, {"rows": []})
    with pytest.raises(ValueError, match="must be objects"):
        compare_fu15_to_pyrate(ref, {"rows": ["not-a-dict"]})
    with pytest.raises(ValueError, match="require 'temperature_k' and 'rate_unit'"):
        compare_fu15_to_pyrate(ref, {"rows": [{"temperature_k": 300.0}]})
    with pytest.raises(ValueError, match="invalid PyRate temperature"):
        bad_temp = _result()
        bad_temp["rows"][0]["temperature_k"] = -10.0
        compare_fu15_to_pyrate(ref, bad_temp)
    with pytest.raises(ValueError, match="duplicate PyRate temperatures"):
        dup = _result()
        dup["rows"].append(dict(dup["rows"][0]))
        compare_fu15_to_pyrate(ref, dup)

    # Compare rates >= 1.0 with small finite difference
    rev_ref = parse_fu15_tables(FU15)[1]
    rev_payload = {
        "rows": [
            {"temperature_k": 200.0, "k_tst": 10.01, "k_cvt": 12.0, "rate_unit": "s-1"},
            {"temperature_k": 300.0, "k_tst": 20.0, "k_cvt": 22.0, "rate_unit": "s-1"},
        ]
    }
    assert compare_fu15_to_pyrate(rev_ref, rev_payload).success


def test_auto_column_map_forward_and_reverse() -> None:
    fwd = auto_column_map({"method": "cvt", "tunneling": "sct"}, direction="forward")
    assert fwd["TST"] == "k_tst"
    assert fwd["CVT"] == "k_cvt"
    assert fwd["CUS"] == "k_cus"
    assert fwd["UVT"] == "k_muvt"
    assert fwd["US"] == "k_us"
    assert fwd["CVT/SCT"] == "k_final"
    assert fwd["CVT/CD-SCSAG"] == "k_final"
    assert "CVT/ZCT" not in fwd

    rev_tunnel = auto_column_map(
        {"method": "cvt", "tunneling": "sct"}, direction="reverse"
    )
    assert rev_tunnel == {"CVT/SCT": "k_reverse_final", "CVT/CD-SCSAG": "k_reverse_final"}

    rev_plain = auto_column_map(
        {"method": "tst", "tunneling": "none"}, direction="reverse"
    )
    assert rev_plain == {"TST": "k_reverse_final"}

    with pytest.raises(ValueError, match="direction"):
        auto_column_map({}, direction="sideways")


def test_parse_all_three_polyrate_2023_fu15_formats_and_subtables() -> None:
    text = """
 Forward TST rate constants:

      T(K)           TST

     298.00        1.67E-21
     400.00        4.11E-19

 FINAL RATE CONSTANTS IVTST-0 (cm**3/molecule-sec)

   T(K)      TST      CVT     CVT/ZCT  CVT/SCT
  300.0   1.00E-15  9.00E-16  2.50E-15 4.20E-15

   T(K)    CVT/COMT  CVT/mOMT
  300.0   4.20E-15  4.35E-15
"""
    tables = parse_fu15_tables(text)
    assert len(tables) == 2
    assert tables[0].columns == ("TST",)
    assert len(tables[0].rows) == 2
    assert tables[1].columns == (
        "TST",
        "CVT",
        "CVT/ZCT",
        "CVT/SCT",
        "CVT/COMT",
        "CVT/mOMT",
    )
    assert tables[1].column("CVT/mOMT") == (4.35e-15,)


def test_polyrate_2023_ch5fu40tr4_end_to_end_head_to_head() -> None:
    from pyrate.calculation import calculate_rates
    from pyrate.input import legacy_to_calculation
    from pyrate.legacy import parse_legacy_text

    loaded = legacy_to_calculation(
        parse_legacy_text(CH5_DAT_TEXT), fu40_text=CH5_FU40_TEXT
    )
    result = calculate_rates(loaded.reaction, loaded.options, name=loaded.name)
    reference = parse_fu15_tables(CH5_FU15_TEXT)[0]
    report = compare_fu15_to_pyrate(
        reference, result.as_dict(), relative_tolerance=5.0e-3
    )
    assert report.success
    assert report.passed == 12
    assert report.failed == 0


def test_run_polyrate_and_run_head_to_head_subprocess_safety(tmp_path: Path) -> None:
    dat_path = tmp_path / "ch5fu40tr4.dat"
    fu40_path = tmp_path / "ch5fu40tr4.fu40"
    dat_path.write_text(CH5_DAT_TEXT, encoding="utf-8")
    fu40_path.write_text(CH5_FU40_TEXT, encoding="utf-8")

    # 1. Mock external polyrate binary verifying poly.fu5 & poly.fu40 staging
    good_exe = _write_executable(
        tmp_path / "mock_polyrate",
        f"""
from pathlib import Path
assert Path("poly.fu5").is_file()
assert Path("poly.fu40").is_file()
Path("poly.fu15").write_text({CH5_FU15_TEXT!r}, encoding="utf-8")
""",
    )
    report = run_head_to_head(
        dat_path,
        fu40_path=fu40_path,
        executable=good_exe,
        relative_tolerance=5.0e-3,
    )
    assert report.success
    assert report.passed == 12

    # 2. Explicit workdir preserves fu6 output when only poly.fu6 is written
    fu6_exe = _write_executable(
        tmp_path / "mock_polyrate_fu6",
        f"""
from pathlib import Path
Path("poly.fu6").write_text({CH5_FU15_TEXT!r}, encoding="utf-8")
""",
    )
    custom_workdir = tmp_path / "run_workdir"
    run_res = run_polyrate(
        dat_path,
        executable=fu6_exe,
        workdir=custom_workdir,
    )
    assert run_res.returncode == 0
    assert run_res.fu6_path == custom_workdir / "poly.fu6"
    assert len(run_res.tables) == 1

    # 3. Missing executable raises clear PolyrateExecutionError
    with pytest.raises(PolyrateExecutionError, match="not found"):
        run_polyrate(dat_path, executable="definitely_missing_polyrate_binary_xyz")

    with pytest.raises(PolyrateExecutionError, match="not found"):
        run_polyrate(dat_path, executable=tmp_path / "no_such_bin")

    # 4. Non-executable file raises PolyrateExecutionError
    non_exec = tmp_path / "not_executable_bin"
    non_exec.write_text("echo hi\n", encoding="utf-8")
    with pytest.raises(PolyrateExecutionError, match="not executable|failed to execute"):
        run_polyrate(dat_path, executable=non_exec)

    # 5. Non-zero exit code includes status and stderr diagnostic
    fail_exe = _write_executable(
        tmp_path / "fail_polyrate",
        'import sys\nsys.stderr.write("FORTRAN STOP: bad potential\\n")\nsys.exit(7)',
    )
    with pytest.raises(PolyrateExecutionError, match="status 7.*bad potential"):
        run_polyrate(dat_path, executable=fail_exe)

    # 6. Timeout handling
    slow_exe = _write_executable(
        tmp_path / "slow_polyrate",
        "import time\ntime.sleep(1.5)",
    )
    with pytest.raises(PolyrateExecutionError, match="timed out"):
        run_polyrate(dat_path, executable=slow_exe, timeout_s=0.05)

    # 7. Zero exit without summary output
    empty_exe = _write_executable(
        tmp_path / "empty_polyrate",
        "pass",
    )
    with pytest.raises(PolyrateExecutionError, match="no valid fu15/fu6 rate summary"):
        run_polyrate(dat_path, executable=empty_exe)

    # 8. Missing input / fu40 / executable / direction validation & stdout fallback
    stdout_exe = _write_executable(
        tmp_path / "stdout_polyrate",
        f"import sys\nsys.stdout.write({CH5_FU15_TEXT!r})\n",
    )
    stdout_res = run_polyrate(dat_path, executable=stdout_exe)
    assert len(stdout_res.tables) == 1

    with pytest.raises(ValueError, match="expected exactly one reverse summary"):
        run_head_to_head(dat_path, fu40_path=fu40_path, executable=good_exe, direction="reverse")
    with pytest.raises(ValueError, match="direction"):
        run_head_to_head(dat_path, fu40_path=fu40_path, executable=good_exe, direction="invalid")
    with pytest.raises(ValueError, match="cannot be empty"):
        run_polyrate(dat_path, executable="  ")
    with pytest.raises(FileNotFoundError):
        run_polyrate(tmp_path / "missing.dat", executable=good_exe)
    with pytest.raises(FileNotFoundError):
        run_polyrate(dat_path, fu40_path=tmp_path / "missing.fu40", executable=good_exe)
    with pytest.raises(ValueError, match="timeout_s"):
        run_polyrate(dat_path, executable=good_exe, timeout_s=0.0)


def test_compare_polyrate_rates_tool(
    project_root: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    tool = _load_compare_tool(project_root)
    fu15_file = tmp_path / "ref.fu15"
    fu15_file.write_text(FU15, encoding="utf-8")

    factor = 1e-6 * AVOGADRO_MOL
    pyrate_json = {
        "method": "cvt",
        "tunneling": "sct",
        "rows": [
            {
                "temperature_k": 200.0,
                "k_tst": 1.0e-20 * factor,
                "k_cvt": 1.5e-20 * factor,
                "k_final": 3.0e-20 * factor,
                "k_reverse_final": 12.0,
                "rate_unit": "m^3 mol^-1 s^-1",
            },
            {
                "temperature_k": 300.0,
                "k_tst": 2.0e-19 * factor,
                "k_cvt": 2.5e-19 * factor,
                "k_final": 4.0e-19 * factor,
                "k_reverse_final": 22.0,
                "rate_unit": "m^3 mol^-1 s^-1",
            },
        ],
    }
    json_file = tmp_path / "pyrate.json"
    json_file.write_text(json.dumps(pyrate_json), encoding="utf-8")

    # Auto-maps TST, CVT, and CVT/SCT (6 points passed, CVT/ZCT unmapped = 2)
    report_out = tmp_path / "report.json"
    assert (
        int(tool.main([str(fu15_file), str(json_file), "--output", str(report_out)]))
        == 0
    )
    report_data = json.loads(report_out.read_text(encoding="utf-8"))
    assert report_data["passed"] == 6
    assert report_data["unmapped"] == 2

    # Strict mode returns exit code 1 because CVT/ZCT is unmapped
    assert int(tool.main([str(fu15_file), str(json_file), "--strict"])) == 1
    capsys.readouterr()

    # Invalid --column syntax returns exit code 2
    assert (
        int(tool.main([str(fu15_file), str(json_file), "--column", "BAD_MAPPING"]))
        == 2
    )
    assert "comparison error:" in capsys.readouterr().err


