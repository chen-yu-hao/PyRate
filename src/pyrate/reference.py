"""Parsers and comparators for Polyrate fixed-format reference summaries."""

from __future__ import annotations

import math
import re
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

_SIGNIFICAND = r"(?:\d+(?:\.\d*)?|\.\d+)"
_TEMP_TOKEN = rf"[+-]?{_SIGNIFICAND}(?:(?:[DEde][+-]?\d+)|[+-]\d+)?"
_VALUE_TOKEN = (
    rf"(?:{_TEMP_TOKEN}|\*{{2,}}|[+-]?(?:nan|inf(?:inity)?))"
)
_BARE_EXPONENT_RE = re.compile(rf"^([+-]?{_SIGNIFICAND})([+-]\d+)$")
_OVERFLOW_RE = re.compile(r"^\*{2,}$")
_ROW_RE = re.compile(
    rf"^\s*({_TEMP_TOKEN})(?:\s+({_VALUE_TOKEN}))+\s*$",
    re.IGNORECASE,
)


@dataclass(frozen=True, slots=True)
class ReferenceRateRow:
    temperature_k: float
    values: tuple[float, ...]


@dataclass(frozen=True, slots=True)
class ReferenceRateTable:
    direction: str
    unit: str
    columns: tuple[str, ...]
    rows: tuple[ReferenceRateRow, ...]

    def column(self, name: str) -> tuple[float, ...]:
        try:
            index = tuple(column.upper() for column in self.columns).index(name.upper())
        except ValueError as exc:
            raise KeyError(name) from exc
        return tuple(row.values[index] for row in self.rows)


def _fortran_float(token: str) -> float:
    stripped = token.strip()
    if _OVERFLOW_RE.fullmatch(stripped):
        return math.nan
    lowered = stripped.lower()
    if lowered in {"nan", "+nan", "-nan"}:
        return math.nan
    if lowered in {"inf", "+inf", "infinity", "+infinity"}:
        return math.inf
    if lowered in {"-inf", "-infinity"}:
        return -math.inf
    normalized = stripped.replace("D", "E").replace("d", "e")
    if "E" not in normalized and "e" not in normalized:
        bare_exp = _BARE_EXPONENT_RE.fullmatch(normalized)
        if bare_exp is not None:
            normalized = f"{bare_exp.group(1)}E{bare_exp.group(2)}"
    return float(normalized)


_SUMMARY_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (
        re.compile(
            r"Summary\s+of\s+(forward|reverse)\s+rate\s+constants\s*\((.*?)\)",
            re.IGNORECASE,
        ),
        "summary",
    ),
    (
        re.compile(
            r"^\s*(Forward|Reverse)\s+(?:TST\s+)?rate\s+constants\s*\((.*?)\)\s*:?",
            re.IGNORECASE,
        ),
        "directional_unit",
    ),
    (
        re.compile(
            r"^\s*(Forward|Reverse)\s+TST\s+rate\s+constants\s*:",
            re.IGNORECASE,
        ),
        "tst_default_unit",
    ),
    (
        re.compile(
            r"(?:(Forward|Reverse)\s+)?FINAL\s+RATE\s+CONSTANTS(?:\s+IVTST-\d+)?\s*\((.*?)\)",
            re.IGNORECASE,
        ),
        "final_ivtst",
    ),
)


def _match_summary_header(line: str) -> tuple[str, str] | None:
    for pattern, kind in _SUMMARY_PATTERNS:
        match = pattern.search(line)
        if match is None:
            continue
        if kind in {"summary", "directional_unit"}:
            return match.group(1).lower(), match.group(2).strip()
        if kind == "tst_default_unit":
            return match.group(1).lower(), "cm**3/molecule-1 s-1"
        direction = (match.group(1) or "forward").lower()
        return direction, match.group(2).strip()
    return None


def _extract_header_columns(line: str) -> tuple[str, ...] | None:
    tokens = line.split()
    if not tokens:
        return None
    if tokens[0].upper() == "T(K)":
        columns = tuple(tokens[1:])
    elif len(tokens) >= 2 and tokens[0].upper() == "T" and tokens[1].upper() == "(K)":
        columns = tuple(tokens[2:])
    else:
        return None
    return columns if columns else None


def _parse_subtable(
    lines: list[str], start_index: int
) -> tuple[tuple[str, ...], list[ReferenceRateRow], int] | None:
    header_index: int | None = None
    columns: tuple[str, ...] | None = None
    for index in range(start_index, min(len(lines), start_index + 25)):
        if _match_summary_header(lines[index]) is not None:
            return None
        extracted = _extract_header_columns(lines[index])
        if extracted is not None:
            header_index = index
            columns = extracted
            break
    if header_index is None or columns is None:
        return None

    rows: list[ReferenceRateRow] = []
    next_index = len(lines)
    for offset, line in enumerate(lines[header_index + 1 :], start=header_index + 1):
        stripped = line.strip()
        if not stripped:
            if rows:
                next_index = offset + 1
                break
            continue
        if not _ROW_RE.match(line):
            if rows:
                next_index = offset
                break
            continue
        tokens = stripped.split()
        if len(tokens) != len(columns) + 1:
            if rows:
                next_index = offset
                break
            continue
        temperature = _fortran_float(tokens[0])
        if not math.isfinite(temperature) or temperature <= 0.0:
            if rows:
                next_index = offset
                break
            continue
        rows.append(
            ReferenceRateRow(
                temperature_k=temperature,
                values=tuple(_fortran_float(token) for token in tokens[1:]),
            )
        )
    if not rows:
        return None
    return columns, rows, next_index


def parse_fu15_summary(text: str) -> ReferenceRateTable:
    """Parse the first forward/reverse rate table in a Polyrate ``fu15``/``fu6`` file."""

    lines = text.splitlines()
    summary_index: int | None = None
    direction = ""
    unit = ""
    for index, line in enumerate(lines):
        matched = _match_summary_header(line)
        if matched is not None:
            summary_index = index
            direction, unit = matched
            break
    if summary_index is None:
        raise ValueError("no Polyrate rate summary found")

    first = _parse_subtable(lines, summary_index + 1)
    if first is None:
        raise ValueError("rate summary has no valid T(K) subtable")
    columns, rows, next_index = first

    # Polyrate often prints a continuation subtable (e.g. CVT/COMT, CVT/mOMT)
    # immediately below the main table under the same summary header.
    while next_index < len(lines):
        continuation = _parse_subtable(lines, next_index)
        if continuation is None:
            break
        cont_cols, cont_rows, next_index = continuation
        if [r.temperature_k for r in cont_rows] != [r.temperature_k for r in rows]:
            break
        columns = columns + cont_cols
        rows = [
            ReferenceRateRow(
                temperature_k=r1.temperature_k,
                values=r1.values + r2.values,
            )
            for r1, r2 in zip(rows, cont_rows, strict=True)
        ]

    return ReferenceRateTable(
        direction=direction, unit=unit, columns=columns, rows=tuple(rows)
    )


def load_fu15_summary(path: str | Path) -> ReferenceRateTable:
    return parse_fu15_summary(Path(path).read_text(encoding="utf-8", errors="replace"))


def _pair_relative_error(
    actual_value: float, expected_value: float, *, zero_threshold: float = 0.0
) -> float:
    if not (math.isfinite(actual_value) and math.isfinite(expected_value)):
        return math.nan
    if abs(expected_value) <= zero_threshold:
        return 0.0 if abs(actual_value - expected_value) <= zero_threshold else math.inf
    if actual_value == expected_value:
        return 0.0
    if abs(expected_value) >= 1.0:
        return abs(actual_value / expected_value - 1.0)
    return abs(actual_value - expected_value) / abs(expected_value)


def relative_errors(
    actual: Iterable[float],
    expected: Iterable[float],
    *,
    zero_threshold: float = 0.0,
) -> tuple[float, ...]:
    if zero_threshold < 0.0 or not math.isfinite(zero_threshold):
        raise ValueError("zero_threshold must be finite and non-negative")
    actual_values = tuple(float(v) for v in actual)
    expected_values = tuple(float(v) for v in expected)
    if len(actual_values) != len(expected_values):
        raise ValueError("actual and expected sequences must have equal length")
    return tuple(
        _pair_relative_error(a, e, zero_threshold=zero_threshold)
        for a, e in zip(actual_values, expected_values, strict=True)
    )


def assert_rates_close(
    actual: Iterable[float],
    expected: Iterable[float],
    *,
    relative_tolerance: float,
    absolute_tolerance: float = 0.0,
) -> None:
    if relative_tolerance < 0.0 or not math.isfinite(relative_tolerance):
        raise ValueError("relative_tolerance must be finite and non-negative")
    if absolute_tolerance < 0.0 or not math.isfinite(absolute_tolerance):
        raise ValueError("absolute_tolerance must be finite and non-negative")
    actual_values = tuple(float(v) for v in actual)
    expected_values = tuple(float(v) for v in expected)
    if len(actual_values) != len(expected_values):
        raise ValueError("actual and expected sequences must have equal length")

    for index, (a, e) in enumerate(zip(actual_values, expected_values, strict=True)):
        if not (math.isfinite(a) and math.isfinite(e)):
            raise AssertionError(
                f"non-finite rate value at index {index}: actual={a!r}, expected={e!r}"
            )

    worst_error = 0.0
    failed = False
    for a, e in zip(actual_values, expected_values, strict=True):
        allowed = max(relative_tolerance * abs(e), absolute_tolerance)
        diff = abs(a - e)
        rel = _pair_relative_error(a, e)
        if diff > allowed:
            failed = True
            worst_error = max(worst_error, rel)
    if failed:
        raise AssertionError(
            f"maximum relative rate error {worst_error:.6g} exceeds {relative_tolerance:.6g}"
        )

