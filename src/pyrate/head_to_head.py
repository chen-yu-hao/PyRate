"""Conservative, unit-aware Polyrate ``fu15``/``fu6`` vs PyRate JSON comparisons.

This module provides both a deterministic *result comparator* and a safe
subprocess runner for head-to-head checks against an external ``polyrate``
executable. Only named, explicitly mapped columns are tested; missing or
non-finite values never count as passing.
"""

from __future__ import annotations

import math
import os
import re
import shutil
import subprocess
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from .calculation import calculate_rates
from .constants import AVOGADRO_MOL
from .input import legacy_to_calculation, load_input
from .legacy import LegacyInput
from .reference import ReferenceRateTable, _match_summary_header, parse_fu15_summary

# Convert to m^3 mol^-1 s^-1 (or to s^-1 for first-order rates).
_UNIT_FACTORS: dict[str, tuple[str, float]] = {
    "s-1": ("first-order", 1.0),
    "sec-1": ("first-order", 1.0),
    "1s": ("first-order", 1.0),
    "1sec": ("first-order", 1.0),
    "m3mol-1s-1": ("second-order", 1.0),
    "cm3mol-1s-1": ("second-order", 1.0e-6),
    "cm3mol-sec": ("second-order", 1.0e-6),
    "lmol-1s-1": ("second-order", 1.0e-3),
    "dm3mol-1s-1": ("second-order", 1.0e-3),
    "cm3molecule-1s-1": ("second-order", 1.0e-6 * AVOGADRO_MOL),
    "cm3molecule-1sec-1": ("second-order", 1.0e-6 * AVOGADRO_MOL),
    "cm3moleculesec": ("second-order", 1.0e-6 * AVOGADRO_MOL),
    "cm3molecule-sec": ("second-order", 1.0e-6 * AVOGADRO_MOL),
}
DEFAULT_COLUMN_MAP: Mapping[str, str] = {"TST": "k_tst", "CVT": "k_cvt"}
EXTENDED_COLUMN_MAP: Mapping[str, str] = {
    "TST": "k_tst",
    "CVT": "k_cvt",
    "CUS": "k_cus",
    "MUVT": "k_muvt",
    "MCVT": "k_muvt",
    "UVT": "k_muvt",
    "US": "k_us",
}
_ALLOWED_FIELDS = frozenset(
    {
        "k_tst",
        "k_cvt",
        "k_cus",
        "k_muvt",
        "k_us",
        "k_final",
        "k_reverse_final",
    }
)
_METHOD_PREFIXES: dict[str, tuple[str, ...]] = {
    "tst": ("TST",),
    "cvt": ("CVT",),
    "all": ("CVT",),
    "cus": ("CUS",),
    "muvt": ("MUVT", "UVT", "MCVT"),
    "us": ("US",),
}
_TUNNELING_SUFFIXES: dict[str, tuple[str, ...]] = {
    "wigner": ("W", "WIGNER"),
    "zct": ("ZCT", "MEPSAG"),
    "mepsag": ("ZCT", "MEPSAG"),
    "sct": ("SCT", "CD-SCSAG"),
    "cd-scsag": ("SCT", "CD-SCSAG"),
    "eckart": ("ECKART",),
    "omt": ("OMT", "COMT"),
    "comt": ("OMT", "COMT"),
    "muomt": ("MOMT", "MUOMT"),
}


class PolyrateExecutionError(RuntimeError):
    """Raised when an external ``polyrate`` binary cannot be run or fails."""


@dataclass(frozen=True, slots=True)
class PolyrateRunResult:
    command: tuple[str, ...]
    workdir: Path
    returncode: int
    stdout: str
    stderr: str
    fu15_path: Path | None
    fu6_path: Path | None
    tables: tuple[ReferenceRateTable, ...]


def parse_fu15_tables(text: str) -> tuple[ReferenceRateTable, ...]:
    """Find every forward/reverse summary table without losing later blocks."""

    lines = text.splitlines(keepends=True)
    starts = [
        index
        for index, line in enumerate(lines)
        if _match_summary_header(line) is not None
    ]
    if not starts:
        raise ValueError("no Polyrate rate summary found")
    stops = [*starts[1:], len(lines)]
    return tuple(
        parse_fu15_summary("".join(lines[start:stop]))
        for start, stop in zip(starts, stops, strict=True)
    )


def _unit_factor(unit: str) -> tuple[str, float]:
    # Polyrate uses `cm**3/molecule-1 s-1`; PyRate uses
    # `cm^3 molecule^-1 s^-1`. Canonicalize both spellings.
    key = re.sub(r"\s+", "", unit.lower())
    key = (
        key.replace("⁻¹", "-1")
        .replace("−", "-")
        .replace("**", "^")
        .replace("³", "^3")
    )
    key = key.replace("^", "").replace("/", "").replace("·", "")
    try:
        return _UNIT_FACTORS[key]
    except KeyError as exc:
        raise ValueError(f"unrecognized rate unit {unit!r}; refusing comparison") from exc


def auto_column_map(
    pyrate_result: Mapping[str, Any],
    *,
    direction: str = "forward",
) -> dict[str, str]:
    """Build direction- and method-aware reference column mappings for a PyRate JSON payload."""

    direction_norm = direction.strip().lower()
    if direction_norm not in {"forward", "reverse"}:
        raise ValueError(f"direction must be 'forward' or 'reverse', got {direction!r}")
    if not isinstance(pyrate_result, Mapping):
        raise ValueError("PyRate JSON result must be an object")

    method = str(pyrate_result.get("method", "")).strip().lower()
    tunneling = str(pyrate_result.get("tunneling", "")).strip().lower()
    prefixes = _METHOD_PREFIXES.get(method, ())
    suffixes = _TUNNELING_SUFFIXES.get(tunneling, ())

    if direction_norm == "forward":
        mapping = dict(EXTENDED_COLUMN_MAP)
        for prefix in prefixes:
            for suffix in suffixes:
                mapping[f"{prefix}/{suffix}"] = "k_final"
        return mapping

    reverse_map: dict[str, str] = {}
    if tunneling in {"", "none"}:
        for prefix in prefixes:
            reverse_map[prefix] = "k_reverse_final"
    else:
        for prefix in prefixes:
            for suffix in suffixes:
                reverse_map[f"{prefix}/{suffix}"] = "k_reverse_final"
    return reverse_map


@dataclass(frozen=True, slots=True)
class ComparisonPoint:
    reference_column: str
    pyrate_field: str | None
    temperature_k: float
    status: str
    reference_value: float | None
    pyrate_value: float | None = None
    relative_error: float | None = None


@dataclass(frozen=True, slots=True)
class ComparisonReport:
    reference_direction: str
    reference_unit: str
    relative_tolerance: float
    compared: int
    passed: int
    failed: int
    unavailable: int
    unmapped: int
    success: bool
    points: tuple[ComparisonPoint, ...]

    def as_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["points"] = [asdict(point) for point in self.points]
        return payload


def compare_fu15_to_pyrate(
    reference: ReferenceRateTable,
    pyrate_result: Mapping[str, Any],
    *,
    column_map: Mapping[str, str] = DEFAULT_COLUMN_MAP,
    relative_tolerance: float = 5.0e-3,
    absolute_tolerance: float = 0.0,
    temperature_tolerance_k: float = 1.0e-3,
    strict: bool = False,
) -> ComparisonReport:
    """Compare rate columns by matching temperature and physical units.

    `strict` requires every reference column to be mapped and available.
    Even in non-strict mode at least one point must be compared, and any
    mapped-but-unavailable point makes the report unsuccessful.
    `absolute_tolerance` is expressed in ``reference.unit`` and defaults to 0.0.

    `CVT/ZCT` is deliberately *not* mapped by default in ``DEFAULT_COLUMN_MAP``;
    callers may pass ``auto_column_map(pyrate_result)`` or an explicit map.
    """

    if relative_tolerance < 0 or not math.isfinite(relative_tolerance):
        raise ValueError("relative_tolerance must be finite and non-negative")
    if absolute_tolerance < 0 or not math.isfinite(absolute_tolerance):
        raise ValueError("absolute_tolerance must be finite and non-negative")
    if temperature_tolerance_k < 0 or not math.isfinite(temperature_tolerance_k):
        raise ValueError("temperature_tolerance_k must be finite and non-negative")
    if not isinstance(pyrate_result, Mapping):
        raise ValueError("PyRate JSON must be an object")

    reference_kind, reference_factor = _unit_factor(reference.unit)
    rows = pyrate_result.get("rows")
    if not isinstance(rows, list) or not rows:
        raise ValueError("PyRate JSON must contain a non-empty rows array")
    normalized_mapping = {key.upper(): value for key, value in column_map.items()}
    invalid_fields = sorted(set(normalized_mapping.values()) - _ALLOWED_FIELDS)
    if invalid_fields:
        raise ValueError(f"unsupported PyRate fields in column_map: {invalid_fields}")

    by_temperature: list[tuple[float, Mapping[str, Any], float]] = []
    for row in rows:
        if not isinstance(row, Mapping):
            raise ValueError("PyRate rate rows must be objects")
        if "temperature_k" not in row or "rate_unit" not in row:
            raise ValueError("PyRate rate rows require 'temperature_k' and 'rate_unit'")
        temp = float(row["temperature_k"])
        kind, factor = _unit_factor(str(row["rate_unit"]))
        if kind != reference_kind:
            raise ValueError("first-order and second-order rate units cannot be compared")
        if not math.isfinite(temp) or temp <= 0:
            raise ValueError("invalid PyRate temperature")
        if any(
            abs(temp - old_temp) <= temperature_tolerance_k
            for old_temp, _, _ in by_temperature
        ):
            raise ValueError("ambiguous duplicate PyRate temperatures")
        by_temperature.append((temp, row, factor))

    points: list[ComparisonPoint] = []
    for column_index, column in enumerate(reference.columns):
        field = normalized_mapping.get(column.upper())
        for reference_row in reference.rows:
            temperature = reference_row.temperature_k
            expected = reference_row.values[column_index]
            json_expected = expected if math.isfinite(expected) else None
            if field is None:
                points.append(
                    ComparisonPoint(column, None, temperature, "unmapped", json_expected)
                )
                continue
            candidates = [
                (row, factor)
                for temp, row, factor in by_temperature
                if abs(temp - temperature) <= temperature_tolerance_k
            ]
            if len(candidates) != 1:
                points.append(
                    ComparisonPoint(column, field, temperature, "missing", json_expected)
                )
                continue
            row, factor = candidates[0]
            value = row.get(field)
            if value is None:
                points.append(
                    ComparisonPoint(column, field, temperature, "unavailable", json_expected)
                )
                continue
            actual = float(value)
            json_actual = actual if math.isfinite(actual) else None
            unit_scale = factor / reference_factor
            actual_in_ref = actual * unit_scale

            relative_error: float | None
            passed_point = False
            if not math.isfinite(actual_in_ref) or not math.isfinite(expected):
                relative_error = None
            else:
                diff = abs(actual_in_ref - expected)
                allowed = max(relative_tolerance * abs(expected), absolute_tolerance)
                if expected == 0.0:
                    if diff <= allowed:
                        relative_error = 0.0
                        passed_point = True
                    else:
                        relative_error = None
                else:
                    if actual_in_ref == expected:
                        rel = 0.0
                    elif abs(expected) >= 1.0:
                        rel = abs(actual_in_ref / expected - 1.0)
                    else:
                        rel = diff / abs(expected)
                    if math.isfinite(rel):
                        relative_error = rel
                        passed_point = diff <= allowed
                    else:
                        relative_error = None

            status = "pass" if passed_point else "fail"
            points.append(
                ComparisonPoint(
                    column,
                    field,
                    temperature,
                    status,
                    json_expected,
                    json_actual,
                    relative_error,
                )
            )

    passed = sum(point.status == "pass" for point in points)
    failed = sum(point.status == "fail" for point in points)
    unavailable = sum(point.status in {"missing", "unavailable"} for point in points)
    unmapped = sum(point.status == "unmapped" for point in points)
    compared = passed + failed
    return ComparisonReport(
        reference_direction=reference.direction,
        reference_unit=reference.unit,
        relative_tolerance=relative_tolerance,
        compared=compared,
        passed=passed,
        failed=failed,
        unavailable=unavailable,
        unmapped=unmapped,
        success=(
            compared > 0
            and failed == 0
            and unavailable == 0
            and (not strict or unmapped == 0)
        ),
        points=tuple(points),
    )


def _resolve_polyrate_executable(executable: str | Path) -> str:
    raw = os.fspath(executable)
    if not raw.strip():
        raise ValueError("Polyrate executable name cannot be empty")
    candidate = Path(raw)
    if candidate.parent != Path(".") or raw.startswith("."):
        resolved = candidate.resolve()
        if not resolved.is_file():
            raise PolyrateExecutionError(
                f"Polyrate executable not found: {resolved}"
            )
        if not os.access(resolved, os.X_OK):
            raise PolyrateExecutionError(
                f"Polyrate binary is not executable: {resolved}"
            )
        return str(resolved)
    found = shutil.which(raw)
    if found is None:
        raise PolyrateExecutionError(
            f"Polyrate executable {raw!r} not found on PATH"
        )
    return found


def _execute_polyrate_in_dir(
    command: tuple[str, ...],
    *,
    source_input: Path,
    source_fu40: Path | None,
    run_dir: Path,
    timeout_s: float,
    keep_paths: bool,
) -> PolyrateRunResult:
    shutil.copyfile(source_input, run_dir / "poly.fu5")
    if source_fu40 is not None:
        shutil.copyfile(source_fu40, run_dir / "poly.fu40")

    try:
        completed = subprocess.run(
            list(command),
            cwd=run_dir,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_s,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise PolyrateExecutionError(
            f"Polyrate execution timed out after {timeout_s:g}s: {' '.join(command)}"
        ) from exc
    except OSError as exc:
        raise PolyrateExecutionError(
            f"failed to execute Polyrate binary {command[0]!r}: {exc}"
        ) from exc

    if completed.returncode != 0:
        detail = (completed.stderr or completed.stdout).strip()
        snippet = detail.splitlines()[-1] if detail else "no diagnostic output"
        raise PolyrateExecutionError(
            f"Polyrate exited with non-zero status {completed.returncode}: {snippet}"
        )

    fu15_candidates = (
        run_dir / "poly.fu15",
        run_dir / f"{source_input.stem}.fu15",
    )
    fu6_candidates = (
        run_dir / "poly.fu6",
        run_dir / f"{source_input.stem}.fu6",
    )
    found_fu15 = next((p for p in fu15_candidates if p.is_file() and p.stat().st_size > 0), None)
    found_fu6 = next((p for p in fu6_candidates if p.is_file() and p.stat().st_size > 0), None)

    tables: tuple[ReferenceRateTable, ...] | None = None
    for candidate_path in (found_fu15, found_fu6):
        if candidate_path is None:
            continue
        text = candidate_path.read_text(encoding="utf-8", errors="replace")
        try:
            tables = parse_fu15_tables(text)
            break
        except ValueError:
            continue
    if tables is None and completed.stdout.strip():
        try:
            tables = parse_fu15_tables(completed.stdout)
        except ValueError:
            tables = None
    if not tables:
        raise PolyrateExecutionError(
            "Polyrate completed with exit status 0 but produced no valid fu15/fu6 rate summary"
        )

    return PolyrateRunResult(
        command=command,
        workdir=run_dir,
        returncode=completed.returncode,
        stdout=completed.stdout,
        stderr=completed.stderr,
        fu15_path=found_fu15 if keep_paths else None,
        fu6_path=found_fu6 if keep_paths else None,
        tables=tables,
    )


def run_polyrate(
    input_path: str | Path,
    *,
    executable: str | Path = "polyrate",
    fu40_path: str | Path | None = None,
    extra_args: Sequence[str] = (),
    timeout_s: float = 300.0,
    workdir: str | Path | None = None,
) -> PolyrateRunResult:
    """Run an external ``polyrate`` executable safely without invoking a shell."""

    if timeout_s <= 0.0 or not math.isfinite(timeout_s):
        raise ValueError("timeout_s must be finite and positive")
    source_input = Path(input_path).resolve()
    if not source_input.is_file():
        raise FileNotFoundError(f"Polyrate input file not found: {source_input}")

    source_fu40: Path | None = None
    if fu40_path is not None:
        source_fu40 = Path(fu40_path).resolve()
        if not source_fu40.is_file():
            raise FileNotFoundError(f"Polyrate fu40 file not found: {source_fu40}")
    else:
        sibling_fu40 = source_input.with_suffix(".fu40")
        if sibling_fu40.is_file():
            source_fu40 = sibling_fu40.resolve()

    resolved_exe = _resolve_polyrate_executable(executable)
    command = (resolved_exe, *(str(arg) for arg in extra_args))

    if workdir is not None:
        run_dir = Path(workdir).resolve()
        run_dir.mkdir(parents=True, exist_ok=True)
        return _execute_polyrate_in_dir(
            command,
            source_input=source_input,
            source_fu40=source_fu40,
            run_dir=run_dir,
            timeout_s=timeout_s,
            keep_paths=True,
        )

    with TemporaryDirectory(prefix="pyrate_polyrate_") as temp_dir:
        return _execute_polyrate_in_dir(
            command,
            source_input=source_input,
            source_fu40=source_fu40,
            run_dir=Path(temp_dir),
            timeout_s=timeout_s,
            keep_paths=False,
        )


def run_head_to_head(
    input_path: str | Path,
    *,
    fu40_path: str | Path | None = None,
    executable: str | Path = "polyrate",
    direction: str = "forward",
    column_map: Mapping[str, str] | None = None,
    relative_tolerance: float = 5.0e-3,
    absolute_tolerance: float = 0.0,
    temperature_tolerance_k: float = 1.0e-3,
    strict: bool = False,
    timeout_s: float = 300.0,
    workdir: str | Path | None = None,
) -> ComparisonReport:
    """Execute external ``polyrate`` and PyRate on the same input and compare results."""

    direction_norm = direction.strip().lower()
    if direction_norm not in {"forward", "reverse"}:
        raise ValueError(f"direction must be 'forward' or 'reverse', got {direction!r}")

    polyrate_run = run_polyrate(
        input_path,
        executable=executable,
        fu40_path=fu40_path,
        timeout_s=timeout_s,
        workdir=workdir,
    )
    selected = [t for t in polyrate_run.tables if t.direction == direction_norm]
    if len(selected) != 1:
        raise ValueError(
            f"expected exactly one {direction_norm} summary from Polyrate, found {len(selected)}"
        )

    loaded = load_input(input_path)
    if isinstance(loaded, LegacyInput):
        loaded = legacy_to_calculation(loaded, fu40_path=fu40_path)
    pyrate_payload = calculate_rates(
        loaded.reaction, loaded.options, name=loaded.name
    ).as_dict()
    resolved_map = (
        auto_column_map(pyrate_payload, direction=direction_norm)
        if column_map is None
        else column_map
    )
    return compare_fu15_to_pyrate(
        selected[0],
        pyrate_payload,
        column_map=resolved_map,
        relative_tolerance=relative_tolerance,
        absolute_tolerance=absolute_tolerance,
        temperature_tolerance_k=temperature_tolerance_k,
        strict=strict,
    )

