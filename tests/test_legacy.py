from __future__ import annotations

import math
import time
from pathlib import Path

import pytest

from pyrate.legacy import (
    LegacyParseError,
    iter_keywords,
    load_fu30,
    load_legacy,
    parse_fortran_float,
    parse_fu30_text,
    parse_legacy_text,
    tokenize_fortran_floats,
)


def test_parse_fortran_float_and_glued_columns() -> None:
    assert math.isclose(parse_fortran_float("1.234D-05"), 1.234e-5, rel_tol=1.0e-15)
    assert math.isclose(parse_fortran_float("-2.5d+03"), -2500.0, rel_tol=1.0e-15)
    assert math.isclose(parse_fortran_float("+4.0Q-02"), 0.04, rel_tol=1.0e-15)
    assert math.isclose(parse_fortran_float(".5D-02"), 5.0e-3, rel_tol=1.0e-15)
    assert math.isclose(parse_fortran_float("2.D+01,"), 20.0, rel_tol=1.0e-15)

    # Exponentless Fortran 3-digit / fixed-width scientific notation
    assert math.isclose(parse_fortran_float("1.234-05"), 1.234e-5, rel_tol=1.0e-15)
    assert math.isclose(parse_fortran_float("-1.500-102"), -1.5e-102, rel_tol=1.0e-15)
    assert math.isclose(parse_fortran_float("+3.25+02"), 325.0, rel_tol=1.0e-15)
    assert math.isclose(parse_fortran_float(".5-03"), 5.0e-4, rel_tol=1.0e-15)
    assert math.isclose(parse_fortran_float("1.-04"), 1.0e-4, rel_tol=1.0e-15)

    # Fixed-width glued Fortran numbers
    glued = tokenize_fortran_floats(
        [
            "1.250000D-01-2.500000D-02+3.750000D+00",
            "0.125000-0.625000, 1.5-04-2.5-05",
            "= 42.0",
        ]
    )
    expected = [0.125, -0.025, 3.75, 0.125, -0.625, 1.5e-4, -2.5e-5, 42.0]
    assert len(glued) == len(expected)
    for actual, target in zip(glued, expected, strict=True):
        assert math.isclose(actual, target, rel_tol=1.0e-14)

    for bad_token in ("", "********", "1.23*04", "NaN", "Inf", "-Infinity", "1.23D", "abc"):
        with pytest.raises(LegacyParseError):
            parse_fortran_float(bad_token)

    with pytest.raises(LegacyParseError):
        tokenize_fortran_floats(["1.0  ******  2.0"])


def test_fu5_comments_case_insensitivity_key_equals_and_atom_masses(tmp_path: Path) -> None:
    fu5_text = (
        "# Header comment\r\n"
        "*general  ! Fortran inline comment\r\n"
        "  title\r\n"
        "    D + H2 -> HD + H ! exclamation inside title preserved\r\n"
        "  end\r\n"
        "  inpunit = au\r\n"
        "  atoms\r\n"
        "    1  H  2.01410178  ! explicit deuterium mass in ATOMS\r\n"
        "    2, H\r\n"
        "    3  H\r\n"
        "  end\r\n"
        "  mass\r\n"
        "    3  3.01604928\r\n"
        "  end\r\n"
        "*path\r\n"
        "  scalemass=1.007825D+00\r\n"
        "*tunnel\r\n"
        "  wigner\r\n"
        "  cdscsag\r\n"
        "*rate\r\n"
        "  cvt\r\n"
        "  temp\r\n"
        "    2.00D+02, 3.00+02\r\n"
        "    500.0   1.000d+03\r\n"
        "  end\r\n"
    )
    fu5_path = tmp_path / "rxn.fu5"
    fu5_path.write_bytes(fu5_text.encode("utf-8"))

    doc = load_legacy(fu5_path)
    assert doc.title == "D + H2 -> HD + H ! exclamation inside title preserved"
    assert doc.atom_table == ((1, "H"), (2, "H"), (3, "H"))
    assert math.isclose(doc.atom_masses[1], 2.01410178, rel_tol=1.0e-12)
    assert math.isclose(doc.atom_masses[3], 3.01604928, rel_tol=1.0e-12)
    assert 2 not in doc.atom_masses

    gen = doc.section("*General")
    assert gen is not None
    inp = gen.get("inpunit")
    assert inp is not None and inp.arguments == ("au",)
    path_sec = doc.section("PATH")
    assert path_sec is not None
    sm = path_sec.get("SCALEMASS")
    assert sm is not None and sm.arguments == ("1.007825D+00",)

    assert doc.temperatures_k == (200.0, 300.0, 500.0, 1000.0)
    assert doc.requested_methods() == ("CVT", "WIGNER", "CDSCSAG")
    assert len(doc.comments) >= 2

    summary = doc.summary()
    assert summary["format"] == "polyrate-legacy"
    as_dict = doc.as_dict()
    assert as_dict["title"] == doc.title
    kw_names = [kw for _, entry in iter_keywords(doc) for kw in (entry.keyword,)]
    assert "TITLE" in kw_names and "TEMP" in kw_names


def test_parse_legacy_text_malformed_and_truncated_errors(tmp_path: Path) -> None:
    with pytest.raises(LegacyParseError, match="no \\*SECTION markers"):
        parse_legacy_text("   # only a comment\n\n")

    # Regression: bare '*' must raise LegacyParseError rather than IndexError
    with pytest.raises(LegacyParseError, match="empty section marker"):
        parse_legacy_text("*\n")

    with pytest.raises(LegacyParseError, match="empty section marker"):
        parse_legacy_text("*   # trailing comment\n")

    with pytest.raises(LegacyParseError, match="invalid section marker"):
        parse_legacy_text("**BAD\n")

    with pytest.raises(LegacyParseError, match="outside a section"):
        parse_legacy_text("TITLE\n hello\nEND\n")

    with pytest.raises(LegacyParseError, match="unterminated GEOM block"):
        parse_legacy_text("*REACT1\n GEOM\n  1 0.0 0.0 0.0\n")

    # Regression: missing END mid-file before next *SECTION must not swallow later sections
    with pytest.raises(LegacyParseError, match="unterminated GEOM block.*\\*REACT2"):
        parse_legacy_text(
            "*REACT1\n GEOM\n  1 0.0 0.0 0.0\n*REACT2\n GEOM\n  2 0.0 0.0 1.0\n END\n"
        )

    bad_utf8 = tmp_path / "bad.fu5"
    bad_utf8.write_bytes(b"*GENERAL\n\xff\xfe\n")
    with pytest.raises(LegacyParseError, match="UTF-8"):
        load_legacy(bad_utf8)


def test_fu30_classic_untagged_rph_stream_and_sentinel(tmp_path: Path) -> None:
    # 2-atom model (dim = 6, packed Hessian = 6 * 7 // 2 = 21 floats)
    coords_m = "0.0 0.0 -0.70  0.0 0.0 0.70"
    grads_m = "0.0 0.0 -1.2D-02  0.0 0.0 1.2-02"
    hess_21 = " ".join(f"{0.01 * (i + 1):.4f}D+00" for i in range(21))

    fu30_text = f"""# Classic Polyrate Unit 30 MEP file
Diatomic RPH test on unit 30
 2  0  0  0  0  0
 -0.400000D+00  -1.150000D+00
  {coords_m}
  {grads_m}
  {hess_21}
  0.000000D+00  -1.120000D+00
  {coords_m}
  {hess_21}
  0.400000D+00  -1.155000D+00
  {coords_m}
  {grads_m}
  {hess_21}
  9999.0  0.0
"""
    fu30_file = tmp_path / "diatomic.fu30"
    fu30_file.write_text(fu30_text, encoding="utf-8")

    # Auto-infers n_atoms = 2 without passing n_atoms explicitly!
    doc = load_legacy(fu30_file)
    assert doc.title == "Diatomic RPH test on unit 30"
    assert doc.section("GEN30") is not None
    assert doc.section("SADDLE30") is not None
    points = doc.section_all("POINT30")
    assert len(points) == 3
    assert points[0].get("GRADS") is not None
    # At s == 0 with LOPT(3) == 0, no gradient block is present
    assert points[1].get("GRADS") is None
    assert points[2].get("GRADS") is not None
    assert doc.compatibility_warnings() == ()


def test_fu30_tagged_multi_section_and_sectioned_gen30(tmp_path: Path) -> None:
    hess_6 = "0.2 0.0 0.2 0.0 0.0 0.2"  # 1 atom -> dim=3 -> packed=6
    hess_21 = " ".join("0.05" for _ in range(21))  # 2 atoms -> dim=6 -> packed=21
    tagged_fu30 = f"""
Tagged Unit 30 input
2, 0, 0, 0, 1, 0
NATOMS = 2
REACT1
  -0.5000D+00
  0.0 0.0 0.0
  {hess_6}
END
SADDLE
  -0.4800D+00
  0.0 0.0 -0.7  0.0 0.0 0.7
  {hess_21}
END
POINT  -0.25D+00  -0.485D+00
  0.0 0.0 -0.75  0.0 0.0 0.75
  0.0 0.0 -0.01  0.0 0.0 0.01
  {hess_21}
  0.12D+00
END
"""
    doc = parse_fu30_text(tagged_fu30)
    assert doc.section("R130") is not None
    assert doc.section("SADDLE30") is not None
    pts = doc.section_all("POINT30")
    assert len(pts) == 1
    assert pts[0].get("BFS") is not None

    # Sectioned *GEN30 / *POINT30 passed to load_fu30 delegates cleanly
    sec_fu30 = tmp_path / "sec.fu30"
    sec_fu30.write_text(
        "*GEN30\n GEOMUNIT BOHR\n FREQSOURCE READ\n"
        "*POINT30\n SMEP 0.0\n VMEP 0.01\n FREQ\n 1000.0\n END\n",
        encoding="utf-8",
    )
    sec_doc = load_fu30(sec_fu30)
    assert sec_doc.section("GEN30") is not None
    assert len(sec_doc.section_all("POINT30")) == 1


def test_fu30_truncated_and_malformed_errors() -> None:
    with pytest.raises(LegacyParseError, match="empty"):
        parse_fu30_text("   # comment only\n")

    with pytest.raises(LegacyParseError, match="n_atoms must be positive"):
        parse_fu30_text("2 0 0 0\n", n_atoms=0)

    with pytest.raises(LegacyParseError, match="no stationary or MEP records"):
        parse_fu30_text("Title only\n 2 0 0 0 0 0\n")

    with pytest.raises(LegacyParseError, match="LOPT\\(1\\) = 0"):
        parse_fu30_text("0 0 0 0\n 0.0 -1.0\n")

    with pytest.raises(LegacyParseError, match="truncated .fu30 MEP record"):
        parse_fu30_text(
            "Title\n 2 0 0 0 0 0\n -0.5 -1.0\n 0.0 0.0 0.0  0.0 0.0 1.0\n 1.0 2.0\n",
            n_atoms=2,
        )

    with pytest.raises(LegacyParseError, match="truncated Hessian"):
        parse_fu30_text(
            "2 0 0 0 0 0\nNATOMS 2\nSADDLE\n -0.5\n 0.0 0.0 -0.7 0.0 0.0 0.7\n 0.1 0.2\nEND\n"
        )


def test_large_mep_fu40_parsing_speed() -> None:
    # 200 MEP points * (18 coords + 18 grads + 171 packed Hessian entries) > 41,000 floats
    hess_lines = "\n".join(
        "  " + "  ".join(f"{1.0e-3 * (k + 1):.6f}D-01" for k in range(row, min(row + 5, 171)))
        for row in range(0, 171, 5)
    )
    geom_lines = "\n".join(f"  0.000000D+00  0.000000D+00  {0.8 * i:.6f}D+00" for i in range(6))
    grad_lines = "\n".join("  1.0D-03  -1.0D-03  5.0D-04" for _ in range(6))
    blocks = ["*GEN40\n  GEOMUNIT BOHR\n  FREQSOURCE HESSIAN\n  HESSFORM PACKED"]
    for idx in range(200):
        s_val = -2.0 + 0.02 * idx
        blocks.append(
            f"*POINT40\n  SMEP {s_val:.6f}D+00\n  VMEP 1.5000D-02\n"
            f"  GEOM\n{geom_lines}\n  END\n"
            f"  GRADS\n{grad_lines}\n  END\n"
            f"  HESSIAN\n{hess_lines}\n  END"
        )
    large_text = "\n".join(blocks) + "\n"

    t0 = time.perf_counter()
    doc = parse_legacy_text(large_text)
    elapsed = time.perf_counter() - t0

    assert len(doc.section_all("POINT40")) == 200
    assert elapsed < 0.75, f"large .fu40 MEP parse took {elapsed:.3f}s"


def test_legacy_additional_branches_and_fu30_full_and_freq_modes() -> None:
    doc = parse_legacy_text(
        """
*GENERAL
  MYKEY =123
  OPT a
  OPT b
  END
*SECOND
  UNSUPPORTED_BLOCK_TEST 1
*TUNNEL
  LCG3
*RATE
  ICVT
"""
    )
    gen = doc.section("GENERAL")
    assert gen is not None
    assert len(gen.get_all("OPT")) == 2
    mykey = gen.get("MYKEY")
    assert mykey is not None and mykey.arguments == ("123",)
    assert mykey.is_block is False
    end_entry = gen.get("END")
    assert end_entry is not None and end_entry.arguments == ()
    warnings = doc.compatibility_warnings()
    assert any("ICVT" in w and "LCG3" in w for w in warnings)
    assert any("no temperature grid" in w for w in warnings)

    # Tagged .fu30 in frequency mode (LOPT(4) = 2, LOPT(5) = 1) with negative saddle freq -> WSTAR
    fu30_freq = """
Frequency-mode .fu30
2 0 -1 2 1 0
NATOMS 2
GEOMUNIT = ANGSTROM
SADDLE
  0.025
  0.0 0.0 -0.5  0.0 0.0 0.5
  1200.0  -950.0
END
POINT -0.3  0.015
  0.0 0.0 -0.6  0.0 0.0 0.6
  1300.0  0.18
END
"""
    fdoc = parse_fu30_text(fu30_freq)
    gen30 = fdoc.section("GEN30")
    assert gen30 is not None
    gunit = gen30.get("GEOMUNIT")
    assert gunit is not None and gunit.arguments == ("ANGSTROM",)
    sad30 = fdoc.section("SADDLE30")
    assert sad30 is not None
    wstar = sad30.get("WSTAR")
    assert wstar is not None and math.isclose(float(wstar.arguments[0]), 950.0, rel_tol=1.0e-12)
    pt30 = fdoc.section_all("POINT30")[0]
    freq_e = pt30.get("FREQ")
    bfs_e = pt30.get("BFS")
    assert freq_e is not None and math.isclose(float(freq_e.body[0].strip()), 1300.0)
    assert bfs_e is not None and math.isclose(float(bfs_e.body[0].strip()), 0.18)

    # Untagged .fu30 with full Hessian (LOPT(4) = 1): 1 atom -> dim=3 -> full Hessian = 9 floats
    full_hess_9 = " ".join("0.1" for _ in range(9))
    fu30_full = f"1 0 -1 1 0 0\n 0.0  -0.5\n 0.0 0.0 0.0\n {full_hess_9}\nEND\n"
    full_doc = parse_fu30_text(fu30_full)
    assert full_doc.section("SADDLE30") is not None

    with pytest.raises(LegacyParseError, match="unsupported .fu30 LOPT\\(4\\)"):
        parse_fu30_text("2 0 0 9 0 0\n 0.0 -1.0\n")

    with pytest.raises(LegacyParseError, match="cannot infer atom count"):
        parse_fu30_text("2 0 0 0 0 0\n 0.0 -1.0\n 1.0 2.0 3.0 4.0 5.0\n")


def test_fu30_frequency_mode_atom_inference_and_bfs_splitting() -> None:
    # No NATOMS header and n_atoms=None with LOPT(4)=2 (FREQ) and LOPT(5)=1 (BFS on POINT)
    fu30_no_natoms = """
H + H2 -> H2 + H frequency-mode .fu30 without NATOMS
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
PROD1
  -0.002
  0.0 0.0 -0.9  0.0 0.0 0.0  0.0 0.0 0.9
  3200.0 1600.0 900.0
END
SADDLE
  0.0156
  0.0 0.0 -1.757  0.0 0.0 0.0  0.0 0.0 1.757
  2050.0 900.0 900.0 -1500.0
END
POINT -0.40  0.0120
  0.0 0.0 -1.90  0.0 0.0 0.0  0.0 0.0 1.62
  0.0 0.0 -0.01  0.0 0.0 0.02 0.0 0.0 -0.01
  2400.0 750.0 750.0
  0.35   0.02  0.02
END
POINT  0.00  0.0156
  0.0 0.0 -1.757  0.0 0.0 0.0  0.0 0.0 1.757
  2050.0 900.0 900.0
  0.55   0.00  0.00
END
"""
    doc = parse_fu30_text(fu30_no_natoms)
    r130 = doc.section("R130")
    r230 = doc.section("R230")
    p130 = doc.section("P130")
    sad30 = doc.section("SADDLE30")
    pts = doc.section_all("POINT30")
    assert r130 is not None and len(r130.get("GEOM").body) == 1  # type: ignore[union-attr]
    assert r230 is not None and len(r230.get("GEOM").body) == 2  # type: ignore[union-attr]
    assert p130 is not None and len(p130.get("GEOM").body) == 3  # type: ignore[union-attr]
    assert sad30 is not None and len(sad30.get("GEOM").body) == 3  # type: ignore[union-attr]
    assert len(pts) == 2

    for pt, expected_freqs, expected_bfs in zip(
        pts,
        ([2400.0, 750.0, 750.0], [2050.0, 900.0, 900.0]),
        ([0.35, 0.02, 0.02], [0.55, 0.0, 0.0]),
        strict=True,
    ):
        f_entry = pt.get("FREQ")
        b_entry = pt.get("BFS")
        assert f_entry is not None and b_entry is not None
        assert tokenize_fortran_floats(f_entry.body) == pytest.approx(expected_freqs)
        assert tokenize_fortran_floats(b_entry.body) == pytest.approx(expected_bfs)

    # Odd count of FREQ + BFS values when LOPT(4)=2 and LOPT(5)=1 raises LegacyParseError
    odd_freq_bfs = """
2 0 -1 2 1 0
NATOMS 3
POINT -0.3  0.01
  0.0 0.0 -1.0  0.0 0.0 0.0  0.0 0.0 1.0
  2400.0 750.0 750.0  0.35 0.02
END
"""
    with pytest.raises(LegacyParseError, match="equal FREQ and BFS counts"):
        parse_fu30_text(odd_freq_bfs)

