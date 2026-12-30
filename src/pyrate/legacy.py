"""Lossless-enough parser for Polyrate-style sectioned (.dat/.fu5/.fu40) and .fu30 files.

The legacy language is keyword driven and permits many program-specific hooks.
PyRate therefore separates syntactic parsing from semantic support: every
section and keyword is retained, while supported fields are exposed through
small typed accessors.  Unknown input is never silently discarded.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path


class LegacyParseError(ValueError):
    """Raised when a section, record, or block is structurally malformed."""


_BLOCK_KEYWORDS = frozenset(
    {
        "TITLE",
        "ATOMS",
        "GEOM",
        "CONSTANT",
        "VANHAR",
        "ELEC",
        "EXFIRST",
        "EXSECOND",
        "SRANGE",
        "QUAD",
        "TEMP",
        "GSPEC",
        "ANALYSIS",
        "SPECIESDATA",
        "FREQ",
        "FREQUENCIES",
        "MOMENT",
        "MOMENTS",
        "IFREQ",
        "HESSIAN",
        "GRADS",
        "FORCES",
        "GRADSB1",
        "GRADSB2",
        "FORCESB1",
        "FORCESB2",
        "BFS",
        "3RDDERIV",
        "4THDERIV",
        "SCTOPT",
        "EACT",
    }
)

_CONDITIONAL_BLOCK_KEYWORDS = frozenset({"MASS", "MASSES"})

_SUPPORTED_SECTIONS = frozenset(
    {
        "GENERAL",
        "ENERGETICS",
        "SECOND",
        "OPTIMIZATION",
        "REACT1",
        "REACT2",
        "PROD1",
        "PROD2",
        "START",
        "PATH",
        "TUNNEL",
        "RATE",
        "GEN40",
        "R140",
        "R240",
        "P140",
        "P240",
        "SADDLE40",
        "POINT40",
        "GEN30",
        "R130",
        "R230",
        "P130",
        "P230",
        "SADDLE30",
        "POINT30",
    }
)

# Matches Fortran exponentless scientific notation like `1.234-05`, `-1.23+102`, `.5-03`, `1.-04`.
_EXPONENTLESS_FLOAT_RE = re.compile(r"^([+-]?(?:\d+\.?\d*|\.\d+))([+-]\d+)$")
# Splits fixed-width glued Fortran floats where the second number has a decimal point,
# e.g. `1.23456D-01-2.34567D-02`, `0.12345-0.67890`, or `1.234-05-2.345-06`.
_GLUED_FORTRAN_FLOATS_RE = re.compile(r"(?<=[\d.])(?=[+-](?:\d+\.\d*|\.\d+))")
_FORTRAN_EXP_TRANS = str.maketrans({"D": "E", "d": "e", "Q": "E", "q": "e"})

_FU30_TAG_MAP: dict[str, str] = {
    "REACT1": "R130",
    "R1": "R130",
    "R130": "R130",
    "REACT2": "R230",
    "R2": "R230",
    "R230": "R230",
    "PROD1": "P130",
    "P1": "P130",
    "P130": "P130",
    "PROD2": "P230",
    "P2": "P230",
    "P230": "P230",
    "SADDLE": "SADDLE30",
    "SADDLE30": "SADDLE30",
    "START": "SADDLE30",
    "TS": "SADDLE30",
    "POINT": "POINT30",
    "POINT30": "POINT30",
    "MEP": "POINT30",
}


def parse_fortran_float(token: str) -> float:
    """Parse a standard or Fortran floating-point token (including ``D`` and ``1.23-05`` forms)."""

    cleaned = token.strip().rstrip(",")
    if not cleaned or "*" in cleaned:
        raise LegacyParseError(f"invalid Fortran float token {token!r}")
    val: float
    try:
        val = float(cleaned)
    except ValueError:
        translated = cleaned.translate(_FORTRAN_EXP_TRANS)
        try:
            val = float(translated)
        except ValueError:
            match = _EXPONENTLESS_FLOAT_RE.match(translated)
            if match is None:
                raise LegacyParseError(f"invalid Fortran float token {token!r}") from None
            try:
                val = float(f"{match.group(1)}E{match.group(2)}")
            except ValueError as exc:
                raise LegacyParseError(f"invalid Fortran float token {token!r}") from exc
    if not math.isfinite(val):
        raise LegacyParseError(f"non-finite Fortran float token {token!r}")
    return val


def tokenize_fortran_floats(chunks: Iterable[str]) -> list[float]:
    """Extract a list of finite floats from lines/tokens, handling commas and glued columns."""

    values: list[float] = []
    for chunk in chunks:
        normalized = chunk.replace(",", " ") if "," in chunk else chunk
        for raw_tok in normalized.split():
            if raw_tok == "=":
                continue
            if "*" in raw_tok:
                raise LegacyParseError(f"Fortran overflow or invalid float token {raw_tok!r}")
            try:
                val = float(raw_tok)
                if not math.isfinite(val):
                    raise LegacyParseError(f"non-finite Fortran float token {raw_tok!r}")
                values.append(val)
                continue
            except ValueError:
                pass

            parts = (
                _GLUED_FORTRAN_FLOATS_RE.split(raw_tok)
                if ("-" in raw_tok[1:] or "+" in raw_tok[1:])
                else [raw_tok]
            )
            for part in parts:
                values.append(parse_fortran_float(part))
    return values


@dataclass(frozen=True, slots=True)
class LegacyEntry:
    keyword: str
    arguments: tuple[str, ...] = ()
    body: tuple[str, ...] = ()
    line_number: int = 0
    raw_line: str = ""

    @property
    def is_block(self) -> bool:
        return bool(self.body) or self.keyword in _BLOCK_KEYWORDS

    def as_dict(self) -> dict[str, object]:
        return {
            "keyword": self.keyword,
            "arguments": list(self.arguments),
            "body": list(self.body),
            "line_number": self.line_number,
        }


@dataclass(slots=True)
class LegacySection:
    name: str
    entries: list[LegacyEntry] = field(default_factory=list)
    line_number: int = 0

    def get_all(self, keyword: str) -> tuple[LegacyEntry, ...]:
        normalized = keyword.upper()
        return tuple(entry for entry in self.entries if entry.keyword == normalized)

    def get(self, keyword: str) -> LegacyEntry | None:
        normalized = keyword.upper()
        for entry in reversed(self.entries):
            if entry.keyword == normalized:
                return entry
        return None

    def has(self, keyword: str) -> bool:
        return self.get(keyword) is not None

    def as_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "line_number": self.line_number,
            "entries": [entry.as_dict() for entry in self.entries],
        }


@dataclass(slots=True)
class LegacyInput:
    sections: list[LegacySection]
    source: str | None = None
    comments: tuple[tuple[int, str], ...] = ()

    def section_all(self, name: str) -> tuple[LegacySection, ...]:
        normalized = name.upper().lstrip("*")
        return tuple(section for section in self.sections if section.name == normalized)

    def section(self, name: str) -> LegacySection | None:
        normalized = name.upper().lstrip("*")
        for section in reversed(self.sections):
            if section.name == normalized:
                return section
        return None

    @property
    def title(self) -> str | None:
        for sec_name in ("GENERAL", "GEN40", "GEN30"):
            sec = self.section(sec_name)
            if sec is None:
                continue
            entry = sec.get("TITLE")
            if entry is None:
                continue
            if entry.body:
                rendered = " ".join(line.strip() for line in entry.body if line.strip()).strip()
                if rendered:
                    return rendered
            arg_title = " ".join(entry.arguments).strip()
            if arg_title:
                return arg_title
        return None

    @property
    def temperatures_k(self) -> tuple[float, ...]:
        rate = self.section("RATE")
        if rate is None:
            return ()
        entry = rate.get("TEMP")
        if entry is None:
            return ()
        chunks: list[str] = list(entry.arguments)
        chunks.extend(entry.body)
        values: list[float] = []
        for chunk in chunks:
            normalized = chunk.replace(",", " ") if "," in chunk else chunk
            for token in normalized.split():
                if token == "=":
                    continue
                try:
                    values.append(parse_fortran_float(token))
                except LegacyParseError:
                    continue
        return tuple(values)

    @property
    def atom_table(self) -> tuple[tuple[int, str], ...]:
        general = self.section("GENERAL")
        if general is None:
            return ()
        entry = general.get("ATOMS")
        if entry is None:
            return ()
        atoms: list[tuple[int, str]] = []
        for line in entry.body:
            tokens = line.replace(",", " ").split()
            if len(tokens) >= 2:
                try:
                    atoms.append((int(tokens[0]), tokens[1]))
                except ValueError:
                    continue
        return tuple(atoms)

    @property
    def atom_masses(self) -> dict[int, float]:
        """Return optional explicit atomic masses (amu) from ``*GENERAL`` ``ATOMS``/``MASS``."""

        masses: dict[int, float] = {}
        general = self.section("GENERAL")
        if general is not None:
            atoms_entry = general.get("ATOMS")
            if atoms_entry is not None:
                for line in atoms_entry.body:
                    tokens = line.replace(",", " ").split()
                    if len(tokens) >= 3:
                        try:
                            idx = int(tokens[0])
                            mass_val = parse_fortran_float(tokens[2])
                            if mass_val > 0.0:
                                masses[idx] = mass_val
                        except (ValueError, LegacyParseError):
                            continue
            for mass_kw in ("MASS", "MASSES"):
                mass_entry = general.get(mass_kw)
                if mass_entry is not None:
                    for line in mass_entry.body:
                        tokens = line.replace(",", " ").split()
                        if len(tokens) >= 2:
                            try:
                                idx = int(tokens[0])
                                mass_val = parse_fortran_float(tokens[1])
                                if mass_val > 0.0:
                                    masses[idx] = mass_val
                            except (ValueError, LegacyParseError):
                                continue
        return masses

    def requested_methods(self) -> tuple[str, ...]:
        methods: list[str] = []
        rate = self.section("RATE")
        tunnel = self.section("TUNNEL")
        for keyword in ("TST", "CVT", "ICVT", "MUVT", "CUS", "US"):
            if rate is not None and rate.has(keyword):
                methods.append(keyword)
        for keyword in (
            "WIGNER",
            "ZCT",
            "MEPSAG",
            "SCT",
            "CDSCSAG",
            "CD-SCSAG",
            "LCT",
            "LCG3",
            "LCG4",
            "COMT",
            "MUOMT",
            "MOMT",
        ):
            if tunnel is not None and tunnel.has(keyword):
                methods.append(keyword)
        return tuple(methods)

    def compatibility_warnings(self) -> tuple[str, ...]:
        warnings: list[str] = []
        unsupported_sections = sorted(
            {section.name for section in self.sections if section.name not in _SUPPORTED_SECTIONS}
        )
        if unsupported_sections:
            warnings.append(
                "parsed but not executable sections: " + ", ".join(unsupported_sections)
            )
        req = self.requested_methods()
        unsupported_methods = [
            method for method in req if method in {"ICVT", "LCT", "LCG3", "LCG4"}
        ]
        if unsupported_methods:
            warnings.append(
                "requested methods not implemented in the current solver: "
                + ", ".join(unsupported_methods)
            )
        has_path_points = bool(self.section_all("POINT40") or self.section_all("POINT30"))
        if any(m in {"SCT", "CDSCSAG", "CD-SCSAG"} for m in req) and not has_path_points:
            warnings.append("SCT requires reaction-path curvature or unit40 path data")
        is_aux_es_file = (
            self.section("GEN40") is not None
            or self.section("GEN30") is not None
            or has_path_points
        )
        if self.section("RATE") is None and not is_aux_es_file:
            warnings.append("no *RATE section")
        if not self.temperatures_k and not is_aux_es_file:
            warnings.append("no temperature grid found in *RATE/TEMP")
        return tuple(warnings)

    def summary(self) -> dict[str, object]:
        return {
            "format": "polyrate-legacy",
            "source": self.source,
            "title": self.title,
            "sections": [section.name for section in self.sections],
            "atoms": [list(atom) for atom in self.atom_table],
            "temperatures_k": list(self.temperatures_k),
            "requested_methods": list(self.requested_methods()),
            "warnings": list(self.compatibility_warnings()),
        }

    def as_dict(self) -> dict[str, object]:
        return {
            "source": self.source,
            "title": self.title,
            "sections": [section.as_dict() for section in self.sections],
            "comments": [list(item) for item in self.comments],
        }


def _strip_comment(line: str, *, allow_bang: bool = True) -> tuple[str, str | None]:
    hash_pos = line.find("#")
    bang_pos = line.find("!") if allow_bang else -1
    if hash_pos == -1 and bang_pos == -1:
        return line.rstrip(), None
    if hash_pos == -1:
        cut = bang_pos
    elif bang_pos == -1:
        cut = hash_pos
    else:
        cut = min(hash_pos, bang_pos)
    return line[:cut].rstrip(), line[cut + 1 :].rstrip()


def parse_legacy_text(text: str, *, source: str | None = None) -> LegacyInput:
    """Parse a Polyrate-style sectioned input string (``.dat``, ``.fu5``, ``.fu40``, ``*GEN30``)."""

    lines = text.splitlines()
    n_lines = len(lines)
    sections: list[LegacySection] = []
    comments: list[tuple[int, str]] = []
    current: LegacySection | None = None
    index = 0

    while index < n_lines:
        line_number = index + 1
        original = lines[index]
        index += 1

        if "#" in original or "!" in original:
            content, comment = _strip_comment(original, allow_bang=True)
            if comment is not None:
                comments.append((line_number, comment))
        else:
            content = original.rstrip()

        stripped = content.strip()
        if not stripped:
            continue

        if stripped[0] == "*":
            header_parts = stripped[1:].split()
            if not header_parts:
                raise LegacyParseError(f"empty section marker at line {line_number}")
            name = header_parts[0].upper().rstrip(",")
            if not name or name.startswith("*"):
                raise LegacyParseError(
                    f"invalid section marker {stripped!r} at line {line_number}"
                )
            current = LegacySection(name=name, line_number=line_number)
            sections.append(current)
            continue

        if current is None:
            raise LegacyParseError(
                f"keyword outside a section at line {line_number}: {stripped!r}"
            )

        tokens = stripped.split()
        raw_kw = tokens[0]
        rest_tokens = tokens[1:]
        if "=" in raw_kw and not raw_kw.startswith("="):
            kw_part, val_part = raw_kw.split("=", 1)
            keyword = kw_part.upper().rstrip(",")
            if val_part:
                rest_tokens = [val_part, *rest_tokens]
        else:
            keyword = raw_kw.upper().rstrip(",")
            if rest_tokens and rest_tokens[0] == "=":
                rest_tokens = rest_tokens[1:]
            elif rest_tokens and rest_tokens[0].startswith("="):
                rest_tokens = [rest_tokens[0][1:], *rest_tokens[1:]]

        arguments = tuple(tok.rstrip(",") if len(rest_tokens) == 1 else tok for tok in rest_tokens)
        body: list[str] = []
        is_block = keyword in _BLOCK_KEYWORDS or (
            keyword in _CONDITIONAL_BLOCK_KEYWORDS and not arguments
        )
        if is_block:
            is_title = keyword == "TITLE"
            found_end = False
            while index < n_lines:
                body_line_number = index + 1
                body_original = lines[index]
                index += 1

                if "#" in body_original or (not is_title and "!" in body_original):
                    body_content, body_comment = _strip_comment(
                        body_original, allow_bang=not is_title
                    )
                    if body_comment is not None:
                        comments.append((body_line_number, body_comment))
                else:
                    body_content = body_original.rstrip()

                s = body_content.strip()
                if len(s) == 3 and s.upper() == "END":
                    found_end = True
                    break
                if not is_title and s and s[0] == "*":
                    raise LegacyParseError(
                        f"unterminated {keyword} block beginning at line {line_number} "
                        f"(encountered section {s!r} at line {body_line_number})"
                    )
                body.append(body_content)
            if not found_end:
                raise LegacyParseError(
                    f"unterminated {keyword} block beginning at line {line_number}"
                )
        elif keyword == "END":
            # A redundant END outside a recognized block is retained instead of
            # being treated as a section terminator; sections end at the next '*'.
            arguments = ()

        current.entries.append(
            LegacyEntry(
                keyword=keyword,
                arguments=arguments,
                body=tuple(body),
                line_number=line_number,
                raw_line=original,
            )
        )

    if not sections:
        raise LegacyParseError("no *SECTION markers found")
    return LegacyInput(sections=sections, source=source, comments=tuple(comments))


def _infer_fu30_n_atoms(
    record_floats: int,
    *,
    has_grad: bool,
    ihess: int,
    has_bfs: bool = False,
) -> int:
    """Infer ``n_atoms`` from the float count of a single ``.fu30`` record."""

    payload = record_floats - 2
    if payload <= 0:
        raise LegacyParseError(
            f"malformed .fu30 record with {record_floats} floats; cannot infer atom count"
        )
    for n_cand in range(1, 500):
        dim = 3 * n_cand
        grad_count = dim if has_grad else 0
        if ihess == 0:
            hess_counts: tuple[int, ...] = (dim * (dim + 1) // 2,)
        elif ihess == 1:
            hess_counts = (dim * dim,)
        else:
            if n_cand == 1:
                hess_counts = (0,)
            else:
                min_vib = max(0, dim - 7)
                max_vib = dim - 4
                mult = 2 if has_bfs else 1
                hess_counts = tuple(mult * nv for nv in range(min_vib, max_vib + 1))
        base = dim + grad_count
        if any(base + hc == payload for hc in hess_counts):
            return n_cand
        if base + min(hess_counts) > payload:
            break
    raise LegacyParseError(
        f"cannot infer atom count from .fu30 record containing {record_floats} values "
        "(pass companion .dat/.fu5 or n_atoms explicitly)"
    )


def _format_float_lines(values: Iterable[float], per_line: int = 5) -> tuple[str, ...]:
    vals = list(values)
    lines: list[str] = []
    for start in range(0, len(vals), per_line):
        chunk = vals[start : start + per_line]
        lines.append("  " + "  ".join(f"{v:.12e}" for v in chunk))
    return tuple(lines)


def _format_geom_lines(coords: list[float], n_atoms: int) -> tuple[str, ...]:
    return tuple(
        f"  {coords[3 * i]:.12e}  {coords[3 * i + 1]:.12e}  {coords[3 * i + 2]:.12e}"
        for i in range(n_atoms)
    )


def _build_fu30_point_section(
    sec_name: str,
    *,
    s_bohr: float | None,
    v_hartree: float,
    coords: list[float],
    grads: list[float] | None,
    hess_or_freqs: list[float],
    bfs: list[float] | None,
    n_atoms: int,
    ihess: int,
    wstar_cm1: float | None = None,
    line_number: int = 0,
) -> LegacySection:
    entries: list[LegacyEntry] = []
    if sec_name == "POINT30" and s_bohr is not None:
        entries.append(
            LegacyEntry(keyword="SMEP", arguments=(f"{s_bohr:.12e}",), line_number=line_number)
        )
        entries.append(
            LegacyEntry(keyword="VMEP", arguments=(f"{v_hartree:.12e}",), line_number=line_number)
        )
    else:
        entries.append(
            LegacyEntry(
                keyword="VVALUE", arguments=(f"{v_hartree:.12e}",), line_number=line_number
            )
        )
    if coords:
        entries.append(
            LegacyEntry(
                keyword="GEOM",
                body=_format_geom_lines(coords, n_atoms),
                line_number=line_number,
            )
        )
    if grads:
        entries.append(
            LegacyEntry(
                keyword="GRADS",
                body=_format_float_lines(grads),
                line_number=line_number,
            )
        )
    if hess_or_freqs:
        if ihess == 2:
            entries.append(
                LegacyEntry(
                    keyword="FREQ",
                    body=_format_float_lines(hess_or_freqs),
                    line_number=line_number,
                )
            )
        else:
            entries.append(
                LegacyEntry(
                    keyword="HESSIAN",
                    body=_format_float_lines(hess_or_freqs),
                    line_number=line_number,
                )
            )
    if wstar_cm1 is not None:
        entries.append(
            LegacyEntry(
                keyword="WSTAR",
                arguments=(f"{abs(wstar_cm1):.12e}",),
                line_number=line_number,
            )
        )
    if bfs:
        entries.append(
            LegacyEntry(
                keyword="BFS",
                body=_format_float_lines(bfs),
                line_number=line_number,
            )
        )
    return LegacySection(name=sec_name, entries=entries, line_number=line_number)


def _is_int_line(tokens: list[str]) -> bool:
    if not tokens:
        return False
    for tok in tokens:
        cleaned = tok.rstrip(",")
        if not cleaned:
            continue
        if cleaned[0] in "+-":
            cleaned = cleaned[1:]
        if not cleaned.isdigit():
            return False
    return True


def parse_fu30_text(
    text: str,
    *,
    n_atoms: int | None = None,
    source: str | None = None,
) -> LegacyInput:
    """Parse a Polyrate Unit-30 (``.fu30``) reaction-path electronic-structure file.

    Supports:
    - Sectioned ``*GEN30`` / ``*POINT30`` (or ``*GEN40`` / ``*POINT40``) syntax;
    - Tagged multi-record ``.fu30`` files (``REACT1``, ``REACT2``, ``PROD1``,
      ``PROD2``, ``SADDLE``/``START``, ``POINT``/``MEP``);
    - Classic Polyrate ``RPHRD2`` ``LOPT`` header + Fortran float-stream MEP records.
    """

    if n_atoms is not None and n_atoms <= 0:
        raise LegacyParseError("n_atoms must be positive")

    raw_lines = text.splitlines()
    comments: list[tuple[int, str]] = []
    cleaned_lines: list[tuple[int, str]] = []
    has_star_section = False

    for idx, orig in enumerate(raw_lines):
        line_no = idx + 1
        if "#" in orig or "!" in orig:
            content, comment = _strip_comment(orig, allow_bang=True)
            if comment is not None:
                comments.append((line_no, comment))
        else:
            content = orig.rstrip()
        stripped = content.strip()
        if not stripped:
            continue
        if stripped[0] == "*" and len(stripped) > 1 and stripped[1].isalpha():
            has_star_section = True
        cleaned_lines.append((line_no, stripped))

    if not cleaned_lines:
        raise LegacyParseError("empty .fu30 input")

    if has_star_section:
        return parse_legacy_text(text, source=source)

    pos = 0
    title: str | None = None
    lopt: list[int] = []
    inferred_n_atoms = n_atoms
    geomunit = "BOHR"

    # Parse optional header lines: NATOMS, GEOMUNIT, title, and LOPT integer array.
    while pos < len(cleaned_lines):
        line_no, line_text = cleaned_lines[pos]
        tokens = line_text.replace(",", " ").split()
        upper_first = tokens[0].upper().rstrip("=")
        if upper_first in {"NATOM", "NATOMS"}:
            if len(tokens) < 2:
                raise LegacyParseError(f"missing integer after {tokens[0]} at line {line_no}")
            val_tok = tokens[2] if tokens[1] == "=" and len(tokens) >= 3 else tokens[1]
            try:
                parsed_n = int(val_tok)
            except ValueError as exc:
                raise LegacyParseError(
                    f"invalid atom count {val_tok!r} at line {line_no}"
                ) from exc
            if parsed_n <= 0:
                raise LegacyParseError(f"NATOMS must be positive at line {line_no}")
            if inferred_n_atoms is None:
                inferred_n_atoms = parsed_n
            pos += 1
            continue
        if upper_first == "GEOMUNIT" and len(tokens) >= 2:
            geomunit = (tokens[2] if tokens[1] == "=" and len(tokens) >= 3 else tokens[1]).upper()
            pos += 1
            continue
        if upper_first in _FU30_TAG_MAP:
            break
        if _is_int_line(tokens) and not lopt:
            lopt = [int(tok.rstrip(",")) for tok in tokens if tok.rstrip(",")]
            pos += 1
            break
        if title is None and pos == 0:
            # Check if this first line is actually numeric floats (no title, no LOPT).
            try:
                tokenize_fortran_floats([line_text])
                is_numeric = True
            except LegacyParseError:
                is_numeric = False
            if not is_numeric:
                title = line_text
                pos += 1
                continue
        break

    # Check if LOPT immediately follows a title line or NATOMS line.
    while pos < len(cleaned_lines):
        line_no, line_text = cleaned_lines[pos]
        tokens = line_text.replace(",", " ").split()
        upper_first = tokens[0].upper().rstrip("=")
        if upper_first in {"NATOM", "NATOMS"} and len(tokens) >= 2:
            val_tok = tokens[2] if tokens[1] == "=" and len(tokens) >= 3 else tokens[1]
            parsed_n = int(val_tok)
            if parsed_n <= 0:
                raise LegacyParseError(f"NATOMS must be positive at line {line_no}")
            if inferred_n_atoms is None:
                inferred_n_atoms = parsed_n
            pos += 1
            continue
        if upper_first == "GEOMUNIT" and len(tokens) >= 2:
            geomunit = (tokens[2] if tokens[1] == "=" and len(tokens) >= 3 else tokens[1]).upper()
            pos += 1
            continue
        if not lopt and _is_int_line(tokens):
            lopt = [int(tok.rstrip(",")) for tok in tokens if tok.rstrip(",")]
            pos += 1
            continue
        break

    if pos >= len(cleaned_lines):
        raise LegacyParseError("truncated .fu30 file: no stationary or MEP records found")

    if lopt and lopt[0] == 0:
        raise LegacyParseError("invalid .fu30 LOPT(1) = 0 format indicator")

    igrad = lopt[2] if len(lopt) >= 3 else 0
    ihess = lopt[3] if len(lopt) >= 4 else 0
    ibf = lopt[4] if len(lopt) >= 5 else 0
    if ihess not in {0, 1, 2}:
        raise LegacyParseError(f"unsupported .fu30 LOPT(4) Hessian option {ihess}")

    gen_entries: list[LegacyEntry] = []
    if title:
        gen_entries.append(LegacyEntry(keyword="TITLE", body=(title,), line_number=1))
    gen_entries.append(LegacyEntry(keyword="GEOMUNIT", arguments=(geomunit,), line_number=1))
    gen_entries.append(
        LegacyEntry(
            keyword="FREQSOURCE",
            arguments=("READ" if ihess == 2 else "HESSIAN",),
            line_number=1,
        )
    )
    gen_entries.append(
        LegacyEntry(
            keyword="HESSFORM",
            arguments=("FULL" if ihess == 1 else "PACKED",),
            line_number=1,
        )
    )
    if lopt:
        gen_entries.append(
            LegacyEntry(
                keyword="LOPT",
                arguments=tuple(str(v) for v in lopt),
                line_number=1,
            )
        )
    sections: list[LegacySection] = [
        LegacySection(name="GEN30", entries=gen_entries, line_number=1)
    ]

    first_tok = cleaned_lines[pos][1].split()[0].upper()
    if first_tok in _FU30_TAG_MAP:
        # Tagged multi-record .fu30 file.
        idx = pos
        while idx < len(cleaned_lines):
            rec_line_no, rec_header = cleaned_lines[idx]
            header_tokens = rec_header.replace(",", " ").split()
            tag_key = header_tokens[0].upper()
            if tag_key == "END":
                idx += 1
                continue
            if tag_key not in _FU30_TAG_MAP:
                raise LegacyParseError(
                    f"unexpected record header {header_tokens[0]!r} in .fu30 at line {rec_line_no}"
                )
            target_sec = _FU30_TAG_MAP[tag_key]
            inline_rest = " ".join(header_tokens[1:])
            rec_chunks: list[str] = [inline_rest] if inline_rest else []
            idx += 1
            while idx < len(cleaned_lines):
                _, next_line = cleaned_lines[idx]
                next_first = next_line.replace(",", " ").split()[0].upper()
                if next_first == "END":
                    idx += 1
                    break
                if next_first in _FU30_TAG_MAP:
                    break
                rec_chunks.append(next_line)
                idx += 1

            floats = tokenize_fortran_floats(rec_chunks)
            if not floats:
                raise LegacyParseError(
                    f"empty {tag_key} record in .fu30 at line {rec_line_no}"
                )

            cursor = 0
            s_val: float | None = None
            if target_sec == "POINT30":
                if len(floats) < 2:
                    raise LegacyParseError(
                        f"truncated {tag_key} record at line {rec_line_no}: missing (s, V)"
                    )
                s_val = floats[0]
                v_val = floats[1]
                cursor = 2
            else:
                v_val = floats[0]
                cursor = 1

            remaining = len(floats) - cursor
            rec_has_grad = target_sec == "POINT30" and (
                igrad >= 1 or (igrad == 0 and s_val is not None and abs(s_val) > 1.0e-12)
            )
            rec_has_bfs = ibf == 1 and target_sec == "POINT30"
            if target_sec in {"R130", "R230", "P130", "P230"} or inferred_n_atoms is None:
                # Infer species atom count from this record's remaining float count.
                rec_n_atoms = (
                    _infer_fu30_n_atoms(
                        remaining + 2,
                        has_grad=rec_has_grad,
                        ihess=ihess,
                        has_bfs=rec_has_bfs,
                    )
                    if remaining > 0
                    else 1
                )
                if target_sec in {"SADDLE30", "POINT30"} and inferred_n_atoms is None:
                    inferred_n_atoms = rec_n_atoms
            else:
                rec_n_atoms = inferred_n_atoms

            dim = 3 * rec_n_atoms
            if remaining == 0 and rec_n_atoms == 1:
                sections.append(
                    _build_fu30_point_section(
                        target_sec,
                        s_bohr=s_val,
                        v_hartree=v_val,
                        coords=[],
                        grads=None,
                        hess_or_freqs=[],
                        bfs=None,
                        n_atoms=rec_n_atoms,
                        ihess=ihess,
                        line_number=rec_line_no,
                    )
                )
                continue

            if len(floats) < cursor + dim:
                raise LegacyParseError(
                    f"truncated geometry in {tag_key} at line {rec_line_no}: "
                    f"expected {dim} coordinates, got {len(floats) - cursor}"
                )
            coords = floats[cursor : cursor + dim]
            cursor += dim

            grads: list[float] | None = None
            if rec_has_grad:
                if len(floats) < cursor + dim:
                    raise LegacyParseError(
                        f"truncated gradient in {tag_key} at line {rec_line_no}: "
                        f"expected {dim} values, got {len(floats) - cursor}"
                    )
                grads = floats[cursor : cursor + dim]
                cursor += dim

            wstar_val: float | None = None
            bfs_vals: list[float] | None = None
            if ihess == 0:
                h_count = dim * (dim + 1) // 2
            elif ihess == 1:
                h_count = dim * dim
            elif rec_has_bfs:
                rem_freq_bfs = len(floats) - cursor
                if rem_freq_bfs % 2 != 0:
                    raise LegacyParseError(
                        f"expected equal FREQ and BFS counts in {tag_key} at line {rec_line_no}, "
                        f"got {rem_freq_bfs} values"
                    )
                h_count = rem_freq_bfs // 2
            else:
                h_count = len(floats) - cursor

            if len(floats) < cursor + h_count:
                raise LegacyParseError(
                    f"truncated Hessian in {tag_key} at line {rec_line_no}: "
                    f"expected {h_count} values, got {len(floats) - cursor}"
                )
            hess_or_freqs = floats[cursor : cursor + h_count]
            cursor += h_count

            if ihess == 2 and target_sec == "SADDLE30":
                neg = [abs(f) for f in hess_or_freqs if f < 0.0]
                if neg:
                    wstar_val = neg[0]
                    hess_or_freqs = [f for f in hess_or_freqs if f > 0.0]

            if ibf == 1 and cursor < len(floats):
                bfs_vals = floats[cursor:]

            sections.append(
                _build_fu30_point_section(
                    target_sec,
                    s_bohr=s_val,
                    v_hartree=v_val,
                    coords=coords,
                    grads=grads,
                    hess_or_freqs=hess_or_freqs,
                    bfs=bfs_vals,
                    n_atoms=rec_n_atoms,
                    ihess=ihess,
                    wstar_cm1=wstar_val,
                    line_number=rec_line_no,
                )
            )
    else:
        # Classic untagged Polyrate RPHRD2 Fortran float-stream MEP file.
        data_lines: list[tuple[int, list[float]]] = []
        for line_no, line_text in cleaned_lines[pos:]:
            if line_text.upper() == "END":
                break
            vals = tokenize_fortran_floats([line_text])
            if vals:
                data_lines.append((line_no, vals))

        if not data_lines:
            raise LegacyParseError("truncated .fu30 file: no numeric MEP data found")

        if inferred_n_atoms is None:
            # Determine float count of the first record up to the next 2-float (s, V) header line.
            first_s = data_lines[0][1][0]
            first_has_grad = igrad >= 1 or (igrad == 0 and abs(first_s) > 1.0e-12)
            first_count = len(data_lines[0][1])
            for _, row_vals in data_lines[1:]:
                if len(row_vals) == 2 and first_count >= 11:
                    try:
                        _infer_fu30_n_atoms(first_count, has_grad=first_has_grad, ihess=ihess)
                        break
                    except LegacyParseError:
                        pass
                first_count += len(row_vals)
            inferred_n_atoms = _infer_fu30_n_atoms(
                first_count, has_grad=first_has_grad, ihess=ihess
            )

        assert inferred_n_atoms is not None
        dim = 3 * inferred_n_atoms
        if ihess == 0:
            hess_len = dim * (dim + 1) // 2
        elif ihess == 1:
            hess_len = dim * dim
        else:
            raise LegacyParseError(
                "untagged .fu30 frequency stream (LOPT(4)=2) requires tagged POINT records"
            )

        flat_floats: list[float] = []
        for _, row_vals in data_lines:
            flat_floats.extend(row_vals)

        stream_idx = 0
        total_floats = len(flat_floats)
        point_count = 0
        saddle_added = False

        while stream_idx < total_floats:
            if stream_idx + 2 > total_floats:
                raise LegacyParseError(
                    f"truncated .fu30 MEP record #{point_count + 1}: missing (SMEP, VMEP)"
                )
            s_bohr = flat_floats[stream_idx]
            if abs(s_bohr) >= 9999.0:
                break
            v_hartree = flat_floats[stream_idx + 1]
            stream_idx += 2

            has_grad = igrad >= 1 or (igrad == 0 and abs(s_bohr) > 1.0e-12)
            n_vib_approx = max(0, dim - 7) if ibf == 1 else 0
            needed = dim + (dim if has_grad else 0) + hess_len + n_vib_approx
            if stream_idx + needed > total_floats:
                raise LegacyParseError(
                    f"truncated .fu30 MEP record #{point_count + 1} at s={s_bohr}: "
                    f"expected {needed} values after (s, V), got {total_floats - stream_idx}"
                )

            coords = flat_floats[stream_idx : stream_idx + dim]
            stream_idx += dim
            pt_grads: list[float] | None = None
            if has_grad:
                pt_grads = flat_floats[stream_idx : stream_idx + dim]
                stream_idx += dim
            hess_vals = flat_floats[stream_idx : stream_idx + hess_len]
            stream_idx += hess_len
            pt_bfs_vals: list[float] | None = None
            if ibf == 1 and n_vib_approx > 0:
                pt_bfs_vals = flat_floats[stream_idx : stream_idx + n_vib_approx]
                stream_idx += n_vib_approx

            point_count += 1
            sections.append(
                _build_fu30_point_section(
                    "POINT30",
                    s_bohr=s_bohr,
                    v_hartree=v_hartree,
                    coords=coords,
                    grads=pt_grads,
                    hess_or_freqs=hess_vals,
                    bfs=pt_bfs_vals,
                    n_atoms=inferred_n_atoms,
                    ihess=ihess,
                    line_number=data_lines[0][0],
                )
            )
            if abs(s_bohr) <= 1.0e-12 and not saddle_added:
                sections.append(
                    _build_fu30_point_section(
                        "SADDLE30",
                        s_bohr=None,
                        v_hartree=v_hartree,
                        coords=coords,
                        grads=None,
                        hess_or_freqs=hess_vals,
                        bfs=None,
                        n_atoms=inferred_n_atoms,
                        ihess=ihess,
                        line_number=data_lines[0][0],
                    )
                )
                saddle_added = True

        if point_count == 0:
            raise LegacyParseError("no MEP point records found in .fu30 input")

    return LegacyInput(sections=sections, source=source, comments=tuple(comments))


def load_fu30(path: str | Path, *, n_atoms: int | None = None) -> LegacyInput:
    """Load a Polyrate Unit-30 (``.fu30``) file using UTF-8 encoding."""

    source = Path(path).expanduser()
    try:
        text = source.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        raise LegacyParseError(f"legacy input {source} is not valid UTF-8: {exc}") from exc
    return parse_fu30_text(text, n_atoms=n_atoms, source=str(source))


def load_legacy(path: str | Path, *, n_atoms: int | None = None) -> LegacyInput:
    """Load a Polyrate ``.dat``, ``.fu5``, ``.fu30``, ``.fu31``, or ``.fu40`` file."""

    source = Path(path).expanduser()
    try:
        text = source.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        raise LegacyParseError(f"legacy input {source} is not valid UTF-8: {exc}") from exc
    if source.suffix.lower() in {".fu30", ".fu31"}:
        return parse_fu30_text(text, n_atoms=n_atoms, source=str(source))
    return parse_legacy_text(text, source=str(source))


def iter_keywords(document: LegacyInput) -> Iterable[tuple[str, LegacyEntry]]:
    for section in document.sections:
        for entry in section.entries:
            yield section.name, entry
