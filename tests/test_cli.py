from __future__ import annotations

import csv
import importlib
import io
import json
import subprocess
import sys
from pathlib import Path

import pytest

from pyrate import __version__
from pyrate.calculation import CalculationResult
from pyrate.cli import format_csv, format_table, main

LEGACY_DAT = """\
*General
  TITLE
   CH3 + H2 -> CH4 + H unit40 test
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
  SIGMAF 4
  TST
  NOCVT
  TEMP
    300. 500.
  END
"""

LEGACY_FU40 = """\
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
*saddle40
  vvalue 0.018804
  freq
  3235.976  3235.976  3089.977  1763.986  1458.989  1458.550
  1151.991  1151.991  1110.991   533.996   533.996
  end
  wstar 1528.988
"""


def test_dunder_main_is_import_safe_and_module_entrypoint_works() -> None:
    mod = importlib.import_module("pyrate.__main__")
    assert hasattr(mod, "main")

    process = subprocess.run(
        [sys.executable, "-m", "pyrate", "native-info"],
        check=True,
        capture_output=True,
        text=True,
    )
    payload = json.loads(process.stdout)
    assert "native_available" in payload or "backend" in payload


@pytest.mark.parametrize("flag", ["--version", "-V"])
def test_cli_version_flag(flag: str, capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc_info:
        main([flag])
    assert exc_info.value.code == 0
    captured = capsys.readouterr()
    assert f"pyrate {__version__}" in captured.out


def test_cli_missing_subcommand_exits_2(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc_info:
        main([])
    assert exc_info.value.code == 2
    assert "usage:" in capsys.readouterr().err


def test_cli_run_json_table_and_csv_formats(
    project_root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    example = str(project_root / "examples" / "harmonic_cvt.toml")

    assert main(["run", example, "--format", "json"]) == 0
    json_payload = json.loads(capsys.readouterr().out)
    assert json_payload["method"] == "cvt"
    assert len(json_payload["rows"]) == 4
    assert all(row["k_final"] > 0.0 for row in json_payload["rows"])

    assert main(["run", example, "--format", "table"]) == 0
    table_out = capsys.readouterr().out
    assert "Illustrative unimolecular harmonic CVT" in table_out
    assert "ΔG‡ TST / kJ mol⁻¹" in table_out
    assert "k_CVT" in table_out

    assert main(["run", example, "--format", "csv", "-o", "-"]) == 0
    csv_out = capsys.readouterr().out
    parsed_rows = list(csv.DictReader(io.StringIO(csv_out)))
    assert len(parsed_rows) == 4
    assert float(parsed_rows[0]["temperature_k"]) == 200.0

    wkb_example = str(project_root / "examples" / "wkb_tst.toml")
    assert main(["run", wkb_example, "--format", "table"]) == 0
    wkb_table = capsys.readouterr().out
    assert " - " in wkb_table


def test_cli_run_extended_table_output_and_utf8_file_write(
    project_root: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    src_text = (project_root / "examples" / "harmonic_cvt.toml").read_text(
        encoding="utf-8"
    )
    all_toml = tmp_path / "all_methods.toml"
    all_toml.write_text(
        src_text.replace('name = "Illustrative unimolecular harmonic CVT"', 'name = "反应速率 α→β"')
        .replace('method = "cvt"', 'method = "all"'),
        encoding="utf-8",
    )
    out_file = tmp_path / "nested" / "result_table.txt"
    assert main(["run", str(all_toml), "--format", "table", "-o", str(out_file)]) == 0
    assert capsys.readouterr().out == ""
    written = out_file.read_text(encoding="utf-8")
    assert "反应速率 α→β" in written
    assert "k_CUS" in written
    assert "k_muVT" in written
    assert "k_US" in written


def test_cli_run_rate_unit_override(
    project_root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    wkb_example = str(project_root / "examples" / "wkb_tst.toml")
    assert (
        main(
            [
                "run",
                wkb_example,
                "--format",
                "json",
                "--rate-unit",
                "L mol^-1 s^-1",
            ]
        )
        == 0
    )
    payload = json.loads(capsys.readouterr().out)
    assert all(row["rate_unit"] == "L mol^-1 s^-1" for row in payload["rows"])


def test_cli_legacy_run_inspect_and_validate(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    dat_file = tmp_path / "ch5.dat"
    fu40_file = tmp_path / "ch5.fu40"
    dat_file.write_text(LEGACY_DAT, encoding="utf-8")
    fu40_file.write_text(LEGACY_FU40, encoding="utf-8")

    assert main(["validate", str(dat_file)]) == 0
    val_out = capsys.readouterr().out
    assert "syntax: valid Polyrate-style input" in val_out
    assert "compatibility: supported subset" in val_out

    assert main(["validate", str(dat_file), "--fu40", str(fu40_file)]) == 0
    val_fu40_out = capsys.readouterr().out
    assert "2 temperatures" in val_fu40_out

    assert main(["inspect", str(dat_file)]) == 0
    insp_text = capsys.readouterr().out
    assert "format: polyrate-legacy" in insp_text

    assert main(["inspect", str(dat_file), "--json", "--full"]) == 0
    insp_full = json.loads(capsys.readouterr().out)
    assert "sections" in insp_full
    assert any(sec["name"] == "GENERAL" for sec in insp_full["sections"])

    assert (
        main(
            [
                "run",
                str(dat_file),
                "--fu40",
                str(fu40_file),
                "--format",
                "json",
            ]
        )
        == 0
    )
    run_payload = json.loads(capsys.readouterr().out)
    assert len(run_payload["rows"]) == 2
    assert all(row["k_tst"] > 0.0 for row in run_payload["rows"])


def test_cli_inspect_and_validate_toml_and_warnings(
    project_root: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    toml_path = str(project_root / "examples" / "wkb_tst.toml")
    assert main(["validate", toml_path]) == 0
    assert "syntax: valid PyRate TOML input" in capsys.readouterr().out

    inspect_out_file = tmp_path / "inspect.json"
    assert (
        main(["inspect", toml_path, "--json", "--full", "-o", str(inspect_out_file)])
        == 0
    )
    inspected = json.loads(inspect_out_file.read_text(encoding="utf-8"))
    assert inspected["format"] == "pyrate-toml"
    assert "raw" in inspected

    assert main(["inspect", toml_path]) == 0
    text_summary = capsys.readouterr().out
    assert "format: pyrate-toml" in text_summary
    assert "products: -" in text_summary

    warn_dat = tmp_path / "warn.dat"
    warn_dat.write_text(
        "*GENERAL\n  TITLE\n   only general\n  END\n*IVTST\n  FLAG\n",
        encoding="utf-8",
    )
    assert main(["validate", str(warn_dat)]) == 0
    warn_out = capsys.readouterr().out
    assert "warning:" in warn_out


def test_cli_native_info_in_process(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["native-info"]) == 0
    info = json.loads(capsys.readouterr().out)
    assert isinstance(info, dict)


def test_cli_clean_error_handling_without_tracebacks(
    project_root: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # 1. Missing file
    rc = main(["run", str(tmp_path / "does_not_exist.toml")])
    err = capsys.readouterr().err
    assert rc == 2
    assert err.startswith("pyrate: error:")
    assert "Traceback" not in err

    # 2. Directory instead of file
    rc = main(["inspect", str(tmp_path)])
    err = capsys.readouterr().err
    assert rc == 2
    assert err.startswith("pyrate: error:")
    assert "Traceback" not in err

    # 3. Malformed TOML syntax
    bad_toml = tmp_path / "broken.toml"
    bad_toml.write_text("[calculation\ntemperatures_k = [300.0\n", encoding="utf-8")
    rc = main(["validate", str(bad_toml)])
    err = capsys.readouterr().err
    assert rc == 2
    assert err.startswith("pyrate: error:")
    assert "Traceback" not in err

    # 4. Malformed legacy .dat input
    bad_dat = tmp_path / "broken.dat"
    bad_dat.write_text("NOT_A_SECTION 123\n", encoding="utf-8")
    rc = main(["validate", str(bad_dat)])
    err = capsys.readouterr().err
    assert rc == 2
    assert err.startswith("pyrate: error:")
    assert "Traceback" not in err

    # 5. --fu40 passed with TOML input
    valid_toml = str(project_root / "examples" / "harmonic_cvt.toml")
    rc = main(["run", valid_toml, "--fu40", "dummy.fu40"])
    err = capsys.readouterr().err
    assert rc == 2
    assert "--fu40 can only be used with legacy Polyrate inputs" in err

    rc = main(["validate", valid_toml, "--fu40", "dummy.fu40"])
    err = capsys.readouterr().err
    assert rc == 2
    assert "--fu40 can only be used with legacy Polyrate inputs" in err

    # 6. Incompatible rate unit override
    rc = main(["run", valid_toml, "--rate-unit", "L mol^-1 s^-1"])
    err = capsys.readouterr().err
    assert rc == 2
    assert err.startswith("pyrate: error:")


def test_format_table_and_csv_handle_empty_rows() -> None:
    empty = CalculationResult(
        name="Empty run",
        method="tst",
        tunneling="none",
        molecularity=1,
        standard_pressure_pa=100_000.0,
        rows=(),
    )
    table = format_table(empty)
    assert "Empty run" in table
    assert "unit=-" in table

    csv_text = format_csv(empty)
    reader = csv.reader(io.StringIO(csv_text))
    headers = next(reader)
    assert "temperature_k" in headers
    assert "k_final" in headers
    assert list(reader) == []

