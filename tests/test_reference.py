from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path
from types import ModuleType

import pytest

from pyrate.reference import (
    assert_rates_close,
    load_fu15_summary,
    parse_fu15_summary,
    relative_errors,
)


def _load_tool(project_root: Path, filename: str) -> ModuleType:
    tool_path = project_root / "tools" / filename
    spec = importlib.util.spec_from_file_location(tool_path.stem, tool_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_parse_polyrate_fu15_summary() -> None:
    table = parse_fu15_summary(
        """
 Summary of forward rate constants (cm**3/molecule-1 s-1) :

    T(K)     TST       CVT      CVT/ZCT   CVT/SCT

   200.00  1.54E-20  1.54E-20  5.57E-20  3.05E-19
   300.00  2.84E-17  2.84E-17  4.66E-17  1.02E-16
   600.00  4.66E-14  4.66E-14  5.22E-14  6.39E-14
"""
    )
    assert table.direction == "forward"
    assert table.unit == "cm**3/molecule-1 s-1"
    assert table.columns == ("TST", "CVT", "CVT/ZCT", "CVT/SCT")
    assert table.column("CVT/ZCT") == (5.57e-20, 4.66e-17, 5.22e-14)
    assert table.column("cvt/zct") == (5.57e-20, 4.66e-17, 5.22e-14)
    assert max(relative_errors(table.column("TST"), table.column("CVT"))) == 0.0
    with pytest.raises(KeyError):
        table.column("NONEXISTENT")


def test_parse_fortran_d_exponents_bare_exponents_and_overflow_asterisks() -> None:
    table = parse_fu15_summary(
        """
 Summary of reverse rate constants (s-1) :

   T (K)       TST          CVT        CVT/SCT
  -------   ----------   ----------   ----------
    50.00    1.25-105     9.80-106     **********
   200.00    1.50D-04     1.40d-04     3.20D-03
   500.00    .500D+02     5.00+01      NaN
   800.00    Inf          -Inf         1.00D+05
  1000.00    9.99D+05
  --- end of reverse summary ---
"""
    )
    assert table.direction == "reverse"
    assert table.unit == "s-1"
    assert table.columns == ("TST", "CVT", "CVT/SCT")
    assert len(table.rows) == 4
    assert table.column("TST")[:3] == pytest.approx((1.25e-105, 1.50e-4, 50.0))
    assert math.isinf(table.column("TST")[3]) and table.column("TST")[3] > 0
    assert math.isinf(table.column("CVT")[3]) and table.column("CVT")[3] < 0
    sct = table.column("CVT/SCT")
    assert math.isnan(sct[0])
    assert sct[1] == pytest.approx(3.20e-3)
    assert math.isnan(sct[2])
    assert sct[3] == pytest.approx(1.0e5)


def test_parse_fu6_style_headers_and_mismatched_continuation_grid() -> None:
    table = parse_fu15_summary(
        """
 Forward rate constants (cm**3/molecule-1 s-1):

   T(K)      TST       CVT
  300.0   1.00D-15  9.00D-16
  400.0   5.00D-14  4.50D-14
  End of main block

   T(K)    CVT/SCT
  350.0   2.00D-14
"""
    )
    assert table.direction == "forward"
    assert table.columns == ("TST", "CVT")
    assert [row.temperature_k for row in table.rows] == [300.0, 400.0]


def test_parse_fu15_summary_rejects_missing_or_empty_tables() -> None:
    with pytest.raises(ValueError, match="no Polyrate rate summary found"):
        parse_fu15_summary("just random text without rate headers\n")

    with pytest.raises(ValueError, match="no valid T\\(K\\) subtable"):
        parse_fu15_summary("Summary of forward rate constants (s-1) :\n\n  T(K)  TST\n\n")

    with pytest.raises(ValueError, match="no valid T\\(K\\) subtable"):
        parse_fu15_summary(
            "Summary of forward rate constants (s-1) :\n"
            "Summary of reverse rate constants (s-1) :\n"
            "  T(K)  TST\n  300.0  1.0\n"
        )


def test_load_fu15_summary_handles_latin1_bytes(tmp_path: Path) -> None:
    fu15_path = tmp_path / "latin1.fu15"
    raw = (
        b" Comment with degree \xb0 symbol\n"
        b" Forward TST rate constants:\n"
        b"   T(K)     TST\n"
        b"  298.15  2.50D-18\n"
    )
    fu15_path.write_bytes(raw)
    table = load_fu15_summary(fu15_path)
    assert table.direction == "forward"
    assert table.column("TST") == pytest.approx((2.50e-18,))


def test_relative_errors_zero_near_zero_and_nonfinite_cases() -> None:
    errs = relative_errors([0.0, 1.0e-15, 2.02], [0.0, 0.0, 2.00])
    assert errs[0] == 0.0
    assert math.isinf(errs[1])
    assert errs[2] == pytest.approx(0.01)

    guarded = relative_errors([1.0e-15, 2.0e-16], [0.0, 1.0e-16], zero_threshold=1.0e-14)
    assert guarded == (0.0, 0.0)

    nonfinite = relative_errors([1.0, float("nan"), float("inf")], [1.0, 1.0, float("inf")])
    assert nonfinite[0] == 0.0
    assert math.isnan(nonfinite[1])
    assert math.isnan(nonfinite[2])

    with pytest.raises(ValueError, match="equal length"):
        relative_errors([1.0], [1.0, 2.0])
    with pytest.raises(ValueError, match="zero_threshold"):
        relative_errors([1.0], [1.0], zero_threshold=-1.0)


def test_assert_rates_close_catches_trailing_nan_inf_and_zero_division() -> None:
    assert_rates_close([1.0, 2.004, 0.0], [1.0, 2.0, 0.0], relative_tolerance=5.0e-3)

    # Trailing NaN must never be swallowed by max()!
    with pytest.raises(AssertionError, match="non-finite"):
        assert_rates_close([1.0, float("nan")], [1.0, 2.0], relative_tolerance=0.05)

    with pytest.raises(AssertionError, match="non-finite"):
        assert_rates_close([1.0, 2.0], [1.0, float("nan")], relative_tolerance=0.05)

    with pytest.raises(AssertionError, match="non-finite"):
        assert_rates_close([1.0, float("inf")], [1.0, 2.0], relative_tolerance=0.05)

    # Expected 0.0 with non-zero actual fails unless covered by absolute_tolerance.
    with pytest.raises(AssertionError, match="exceeds"):
        assert_rates_close([1.0e-12], [0.0], relative_tolerance=0.01)

    assert_rates_close(
        [1.0e-12],
        [0.0],
        relative_tolerance=0.01,
        absolute_tolerance=1.0e-11,
    )

    with pytest.raises(AssertionError, match="exceeds"):
        assert_rates_close([1.02], [1.0], relative_tolerance=0.005)

    with pytest.raises(ValueError, match="equal length"):
        assert_rates_close([1.0], [1.0, 2.0], relative_tolerance=0.1)
    with pytest.raises(ValueError, match="relative_tolerance"):
        assert_rates_close([1.0], [1.0], relative_tolerance=-0.1)
    with pytest.raises(ValueError, match="absolute_tolerance"):
        assert_rates_close([1.0], [1.0], relative_tolerance=0.1, absolute_tolerance=float("nan"))


def test_import_polyrate_reference_tool_manifest_and_edge_cases(
    project_root: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    tool = _load_tool(project_root, "import_polyrate_reference.py")
    dist_root = tmp_path / "polyrate2023"
    (dist_root / "testrun" / "ch5").mkdir(parents=True)
    (dist_root / "poten").mkdir(parents=True)
    (dist_root / "util").mkdir(parents=True)

    # Ignored non-test data files under poten/ and util/
    (dist_root / "poten" / "ignored.dat").write_text("raw data\n", encoding="utf-8")
    (dist_root / "util" / "ignored.fu5").write_text("raw data\n", encoding="utf-8")

    # 1. Valid calculation case with Fortran **** overflow in fu15
    (dist_root / "testrun" / "ch5" / "case1.dat").write_text(
        "*GENERAL\n  TITLE\n   Case 1\n  END\n*RATE\n  TST\n  TEMP\n   300.\n  END\n",
        encoding="utf-8",
    )
    (dist_root / "testrun" / "ch5" / "case1.fu15").write_text(
        " Summary of forward rate constants (s-1) :\n"
        "   T(K)      TST       CVT\n"
        "  300.0   1.25D+03   ********\n",
        encoding="utf-8",
    )

    # 2. Auxiliary unit-50 IVTST input + empty fu15
    (dist_root / "testrun" / "ch5" / "aux50.fu5").write_text(
        "*IVTST\n  FLAG\n", encoding="utf-8"
    )
    (dist_root / "testrun" / "ch5" / "aux50.fu15").write_text("", encoding="utf-8")

    # 3. Malformed .dat + malformed .fu15
    (dist_root / "testrun" / "ch5" / "broken.dat").write_text(
        "NO_SECTION_MARKER\n", encoding="utf-8"
    )
    (dist_root / "testrun" / "ch5" / "broken.fu15").write_text(
        "not a valid summary\n", encoding="utf-8"
    )

    out_manifest = tmp_path / "out" / "manifest.json"
    rc = int(tool.main([str(dist_root), "--output", str(out_manifest)]))
    assert rc == 0
    assert "wrote 3 cases" in capsys.readouterr().out

    manifest = json.loads(out_manifest.read_text(encoding="utf-8"))
    assert manifest["schema"] == "pyrate-polyrate-reference-manifest-v1"
    assert manifest["case_count"] == 3
    by_name = {c["name"]: c for c in manifest["cases"]}

    assert by_name["case1"]["role"] == "calculation_input"
    assert by_name["case1"]["reference"]["values"] == [[1250.0, None]]

    assert by_name["aux50"]["role"] == "auxiliary_unit50"
    assert by_name["aux50"]["reference_status"] == "empty_fu15_output"

    assert "parse_error" in by_name["broken"]
    assert "fu15_parse_error" in by_name["broken"]

    # Non-directory root returns exit code 2 cleanly
    bad_rc = int(tool.main([str(tmp_path / "missing_dir"), "--output", str(out_manifest)]))
    assert bad_rc == 2
    assert "not a directory" in capsys.readouterr().err

