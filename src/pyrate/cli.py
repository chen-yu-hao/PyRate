"""Command-line interface for PyRate."""

from __future__ import annotations

import argparse
import csv
import io
import json
import sys
from collections.abc import Sequence
from dataclasses import fields, replace
from pathlib import Path
from typing import Any

from . import __version__
from .calculation import CalculationResult, RateRow, calculate_rates
from .input import legacy_to_calculation, load_input
from .legacy import LegacyInput
from .native import backend_info


def _format_optional(value: float | int | None, specifier: str = ".6g") -> str:
    if value is None:
        return "-"
    return format(value, specifier)


def format_table(result: CalculationResult) -> str:
    show_extended = result.method in {"cus", "muvt", "us", "all"}
    headers = [
        "T / K",
        "ΔG‡ TST / kJ mol⁻¹",
        "k_TST",
        "s_CVT",
        "ΔG‡ CVT / kJ mol⁻¹",
        "k_CVT",
    ]
    if show_extended:
        headers.extend(["k_CUS", "k_muVT", "k_US"])
    headers.extend(["κ", "k_final"])

    formatted_rows: list[list[str]] = []
    for rate_row in result.rows:
        cells = [
            f"{rate_row.temperature_k:.3f}",
            f"{rate_row.activation_gibbs_tst_kj_mol:.6f}",
            f"{rate_row.k_tst:.8e}",
            _format_optional(rate_row.cvt_coordinate, ".6f"),
            _format_optional(rate_row.activation_gibbs_cvt_kj_mol, ".6f"),
            _format_optional(rate_row.k_cvt, ".8e"),
        ]
        if show_extended:
            cells.extend(
                [
                    _format_optional(rate_row.k_cus, ".8e"),
                    _format_optional(rate_row.k_muvt, ".8e"),
                    _format_optional(rate_row.k_us, ".8e"),
                ]
            )
        cells.extend(
            [
                f"{rate_row.tunneling_correction:.8g}",
                f"{rate_row.k_final:.8e}",
            ]
        )
        formatted_rows.append(cells)

    widths = [len(header) for header in headers]
    for cells in formatted_rows:
        for index, cell in enumerate(cells):
            widths[index] = max(widths[index], len(cell))
    unit = result.rows[0].rate_unit if result.rows else "-"
    lines = [
        f"{result.name}",
        f"method={result.method}; tunneling={result.tunneling}; unit={unit}",
        "  ".join(header.ljust(widths[index]) for index, header in enumerate(headers)),
        "  ".join("-" * width for width in widths),
    ]
    lines.extend(
        "  ".join(cell.rjust(widths[index]) for index, cell in enumerate(cells))
        for cells in formatted_rows
    )
    return "\n".join(lines) + "\n"


def format_csv(result: CalculationResult) -> str:
    stream = io.StringIO()
    fieldnames = (
        list(result.rows[0].as_dict())
        if result.rows
        else [field.name for field in fields(RateRow)]
    )
    writer = csv.DictWriter(stream, fieldnames=fieldnames, lineterminator="\n")
    writer.writeheader()
    for row in result.rows:
        writer.writerow(row.as_dict())
    return stream.getvalue()


def _write_output(text: str, output: str | None) -> None:
    if output is None or output == "-":
        sys.stdout.write(text)
        return
    target = Path(output)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text, encoding="utf-8")


def _run_command(args: argparse.Namespace) -> int:
    loaded = load_input(args.input)
    fu40_arg: str | None = getattr(args, "fu40", None)
    if isinstance(loaded, LegacyInput):
        loaded = legacy_to_calculation(loaded, fu40_path=fu40_arg)
    elif fu40_arg is not None:
        raise ValueError("--fu40 can only be used with legacy Polyrate inputs")
    if args.rate_unit is not None:
        loaded = replace(
            loaded,
            options=replace(loaded.options, output_rate_unit=args.rate_unit),
        )
    result = calculate_rates(
        loaded.reaction,
        loaded.options,
        name=loaded.name,
    )
    if args.format == "json":
        text = json.dumps(result.as_dict(), indent=2, ensure_ascii=False) + "\n"
    elif args.format == "csv":
        text = format_csv(result)
    else:
        text = format_table(result)
    _write_output(text, args.output)
    return 0


def _inspect_command(args: argparse.Namespace) -> int:
    loaded = load_input(args.input)
    if isinstance(loaded, LegacyInput):
        payload: dict[str, Any] = loaded.as_dict() if args.full else loaded.summary()
    else:
        payload = (
            {**loaded.summary(), "raw": dict(loaded.raw)}
            if args.full
            else loaded.summary()
        )
    if args.json:
        text = json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
    else:
        lines: list[str] = []
        for key, value in payload.items():
            if isinstance(value, list):
                rendered = ", ".join(str(item) for item in value) or "-"
            else:
                rendered = str(value)
            lines.append(f"{key}: {rendered}")
        text = "\n".join(lines) + "\n"
    _write_output(text, getattr(args, "output", None))
    return 0


def _validate_command(args: argparse.Namespace) -> int:
    loaded = load_input(args.input)
    fu40_arg: str | None = getattr(args, "fu40", None)
    if isinstance(loaded, LegacyInput):
        warnings = loaded.compatibility_warnings()
        sys.stdout.write("syntax: valid Polyrate-style input\n")
        if warnings:
            for warning in warnings:
                sys.stdout.write(f"warning: {warning}\n")
        else:
            sys.stdout.write("compatibility: supported subset\n")
        if fu40_arg is not None:
            translated = legacy_to_calculation(loaded, fu40_path=fu40_arg)
            sys.stdout.write(
                f"calculation: {translated.name}; "
                f"{len(translated.options.temperatures_k)} temperatures\n"
            )
    else:
        if fu40_arg is not None:
            raise ValueError("--fu40 can only be used with legacy Polyrate inputs")
        # Construction performs all structural and physical validation.
        sys.stdout.write("syntax: valid PyRate TOML input\n")
        sys.stdout.write(
            f"calculation: {loaded.name}; {len(loaded.options.temperatures_k)} temperatures\n"
        )
    return 0


def _native_info_command(_: argparse.Namespace) -> int:
    sys.stdout.write(json.dumps(backend_info(), indent=2) + "\n")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pyrate",
        description="Python/C++ transition-state-theory and variational rate calculations",
    )
    parser.add_argument(
        "-V",
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    run_parser = subparsers.add_parser(
        "run",
        help="run a PyRate TOML or Polyrate .dat+.fu40 calculation",
    )
    run_parser.add_argument("input", help="input TOML or Polyrate .dat file")
    run_parser.add_argument(
        "--fu40", help="companion Polyrate unit-40 (.fu40) electronic-structure file"
    )
    run_parser.add_argument(
        "--format", choices=("table", "json", "csv"), default="table"
    )
    run_parser.add_argument("-o", "--output", help="output path; default is stdout")
    run_parser.add_argument(
        "--rate-unit",
        help="override output unit (SI, L mol^-1 s^-1, cm^3 molecule^-1 s^-1)",
    )
    run_parser.set_defaults(handler=_run_command)

    inspect_parser = subparsers.add_parser(
        "inspect", help="summarize a TOML or legacy Polyrate input"
    )
    inspect_parser.add_argument("input")
    inspect_parser.add_argument("--json", action="store_true", help="emit JSON")
    inspect_parser.add_argument(
        "--full", action="store_true", help="include every parsed legacy entry"
    )
    inspect_parser.add_argument("-o", "--output", help="output path; default is stdout")
    inspect_parser.set_defaults(handler=_inspect_command)

    validate_parser = subparsers.add_parser(
        "validate", help="validate a TOML or legacy Polyrate input"
    )
    validate_parser.add_argument("input")
    validate_parser.add_argument(
        "--fu40",
        help="optional companion Polyrate unit-40 (.fu40) file to validate translation",
    )
    validate_parser.set_defaults(handler=_validate_command)

    native_parser = subparsers.add_parser(
        "native-info", help="show the active numerical backend"
    )
    native_parser.set_defaults(handler=_native_info_command)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    handler = args.handler
    try:
        return int(handler(args))
    except (OSError, ValueError, TypeError, KeyError, NotImplementedError) as exc:
        sys.stderr.write(f"pyrate: error: {exc}\n")
        return 2


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())

