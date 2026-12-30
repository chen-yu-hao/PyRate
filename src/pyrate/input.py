"""Modern TOML input loading, validation, and Polyrate legacy translation."""

from __future__ import annotations

import sys
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import numpy.typing as npt

from .constants import (
    AMU_KG,
    ANGSTROM_M,
    AVOGADRO_MOL,
    BAR_PA,
    BOHR_ANGSTROM,
    BOHR_M,
    CAL_TO_J,
    HARTREE_J,
    HARTREE_KJ_MOL,
    LIGHT_SPEED_M_S,
    PLANCK_J_S,
    WAVENUMBER_TO_KJ_MOL,
)
from .legacy import (
    LegacyEntry,
    LegacyInput,
    LegacySection,
    load_fu30,
    load_legacy,
    parse_fortran_float,
    parse_fu30_text,
    parse_legacy_text,
    tokenize_fortran_floats,
)
from .models import (
    _PATH_POINT_MAPPING_KEYS,
    _SPECIES_MAPPING_KEYS,
    _TUNNELING_PROFILE_MAPPING_KEYS,
    Atom,
    CalculationOptions,
    ElectronicState,
    PathPoint,
    Reaction,
    ReactionPath,
    Species,
    TunnelingProfile,
    _as_sequence,
    _check_mapping_keys,
    _coerce_finite_float,
    _coerce_int,
    _coerce_str,
)
from .normal_modes import _rigid_basis, normal_modes
from .rates import normalize_rate_unit

_loads_toml: Callable[[str], dict[str, object]]
if sys.version_info >= (3, 11):
    import tomllib

    _loads_toml = tomllib.loads
else:  # pragma: no cover
    import tomli

    _loads_toml = tomli.loads

FloatArray = npt.NDArray[np.float64]

_TOP_LEVEL_KEYS = frozenset(
    {"calculation", "reactants", "transition_state", "products", "path", "tunneling"}
)
_CALCULATION_KEYS = frozenset(
    {
        "name",
        "temperatures_k",
        "method",
        "tunneling",
        "standard_pressure_pa",
        "standard_pressure_bar",
        "rate_unit",
        "output_rate_unit",
        "mass_convention",
        "frequency_scale",
        "frequency_floor_cm1",
        "energy_grid_points",
        "state_bin_cm1",
        "state_max_energy_kj_mol",
    }
)
_PATH_KEYS = frozenset({"points", "coordinate_unit", "reduced_mass_amu"})
_TUNNELING_NESTED_KEYS = frozenset({"method", "profile"})
_TUNNELING_FLAT_KEYS = frozenset({"method"}) | _TUNNELING_PROFILE_MAPPING_KEYS
_SPECIES_WITH_XYZ_KEYS = _SPECIES_MAPPING_KEYS | frozenset({"xyz_file"})
_PATH_POINT_WITH_XYZ_KEYS = _PATH_POINT_MAPPING_KEYS | frozenset({"xyz_file"})

_FORTRAN_FAST_TRANS = str.maketrans({"D": "E", "d": "e", "Q": "E", "q": "e", ",": " "})


@dataclass(frozen=True, slots=True)
class LoadedCalculation:
    name: str
    reaction: Reaction
    options: CalculationOptions
    raw: Mapping[str, object]
    source: str | None = None

    def summary(self) -> dict[str, object]:
        return {
            "format": "pyrate-toml",
            "source": self.source,
            "name": self.name,
            "reactants": [species.name for species in self.reaction.reactants],
            "transition_state": self.reaction.transition_state.name,
            "products": [species.name for species in self.reaction.products],
            "molecularity": self.reaction.molecularity,
            "temperatures_k": list(self.options.temperatures_k),
            "method": self.options.method,
            "tunneling": self.options.tunneling,
            "path_points": len(self.reaction.path.points) if self.reaction.path else 0,
            "standard_pressure_pa": self.reaction.standard_pressure_pa,
        }


def _mapping(value: object, name: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{name} must be a TOML table")
    return value


def _load_xyz_atoms_dicts(xyz_path: Path, context: str) -> list[dict[str, object]]:
    try:
        text = xyz_path.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(f"XYZ geometry file {xyz_path} in {context} is not valid UTF-8") from exc
    lines = [line.strip() for line in text.splitlines()]
    non_empty = [line for line in lines if line]
    if not non_empty:
        raise ValueError(f"XYZ geometry file {xyz_path} in {context} is empty")

    # Standard .xyz format: line 1 = atom count integer, line 2 = comment, lines 3..N+2 = sym x y z
    atom_lines: list[str]
    expected_count: int | None = None
    first_tokens = non_empty[0].split()
    if len(first_tokens) == 1 and first_tokens[0].isdigit():
        raw_lines = text.splitlines()
        # Locate the count line in raw_lines so blank comment line 2 is preserved accurately.
        start_idx = next(i for i, raw in enumerate(raw_lines) if raw.strip())
        expected_count = int(first_tokens[0])
        if expected_count <= 0:
            raise ValueError(f"XYZ atom count must be positive in {xyz_path}")
        if len(raw_lines) < start_idx + 2 + expected_count:
            raise ValueError(
                f"truncated XYZ file {xyz_path}: expected {expected_count} atoms after comment line"
            )
        atom_lines = [
            raw.strip() for raw in raw_lines[start_idx + 2 :] if raw.strip()
        ][:expected_count]
        if len(atom_lines) < expected_count:
            raise ValueError(
                f"truncated XYZ file {xyz_path}: expected {expected_count} atom lines, "
                f"got {len(atom_lines)}"
            )
    else:
        atom_lines = [line for line in non_empty if not line.startswith("#")]

    atoms: list[dict[str, object]] = []
    for row_idx, row in enumerate(atom_lines):
        tokens = row.split()
        if len(tokens) < 4:
            raise ValueError(
                f"malformed XYZ atom line {row_idx + 1} in {xyz_path}: {row!r}"
            )
        coords = [parse_fortran_float(tok) for tok in tokens[1:4]]
        atoms.append({"symbol": tokens[0], "xyz": coords})
    return atoms


def _resolve_relative_path(raw_path: str | Path, base_dir: Path | None) -> Path:
    candidate = Path(raw_path).expanduser()
    if candidate.is_absolute():
        return candidate
    if base_dir is not None:
        rel_to_base = base_dir / candidate
        if rel_to_base.exists() or not candidate.exists():
            return rel_to_base
    return candidate


def _with_calculation_defaults(
    species_table: Mapping[str, object],
    calculation: Mapping[str, object],
    *,
    context: str,
    allow_path_point_keys: bool = False,
    base_dir: Path | None = None,
) -> dict[str, object]:
    allowed = _PATH_POINT_WITH_XYZ_KEYS if allow_path_point_keys else _SPECIES_WITH_XYZ_KEYS
    _check_mapping_keys(species_table, allowed, context)
    merged = dict(species_table)
    if "xyz_file" in merged and merged["xyz_file"] is not None:
        if "atoms" in merged and merged["atoms"] is not None:
            raise ValueError(f"{context} cannot specify both 'atoms' and 'xyz_file'")
        xyz_rel = _coerce_str(merged.pop("xyz_file"), f"{context}.xyz_file")
        xyz_path = _resolve_relative_path(xyz_rel, base_dir)
        merged["atoms"] = _load_xyz_atoms_dicts(xyz_path, context)
    else:
        merged.pop("xyz_file", None)

    for key in ("mass_convention", "frequency_scale", "frequency_floor_cm1"):
        if key not in merged and calculation.get(key) is not None:
            merged[key] = calculation[key]
    return merged


def parse_toml_data(
    data: Mapping[str, object], *, source: str | None = None
) -> LoadedCalculation:
    if not isinstance(data, Mapping):
        raise ValueError("TOML root must be a table/mapping")
    _check_mapping_keys(data, _TOP_LEVEL_KEYS, "top-level TOML")

    base_dir: Path | None = None
    if source is not None:
        source_path = Path(source).expanduser()
        base_dir = source_path.parent

    if "calculation" not in data:
        raise ValueError("input requires a [calculation] table with temperatures_k = [...]")
    calculation = _mapping(data["calculation"], "calculation")
    _check_mapping_keys(calculation, _CALCULATION_KEYS, "[calculation]")

    name = _coerce_str(
        calculation.get("name", "PyRate calculation"), "[calculation].name"
    )

    if calculation.get("energy_grid_points") is not None:
        calc_grid = _coerce_int(
            calculation["energy_grid_points"], "[calculation].energy_grid_points"
        )
        if calc_grid < 20:
            raise ValueError("[calculation].energy_grid_points must be at least 20")
    else:
        calc_grid = None

    if calculation.get("state_bin_cm1") is not None:
        state_bin = _coerce_finite_float(
            calculation["state_bin_cm1"], "[calculation].state_bin_cm1"
        )
        if state_bin <= 0.0:
            raise ValueError("[calculation].state_bin_cm1 must be positive")

    if calculation.get("state_max_energy_kj_mol") is not None:
        state_max = _coerce_finite_float(
            calculation["state_max_energy_kj_mol"], "[calculation].state_max_energy_kj_mol"
        )
        if state_max <= 0.0:
            raise ValueError("[calculation].state_max_energy_kj_mol must be positive")

    reactant_tables = data.get("reactants")
    if not isinstance(reactant_tables, list) or not reactant_tables:
        raise ValueError("input requires one or two [[reactants]] tables")
    reactants = tuple(
        Species.from_mapping(
            _with_calculation_defaults(
                _mapping(table, f"reactants[{index}]"),
                calculation,
                context=f"reactants[{index}]",
                base_dir=base_dir,
            ),
            f"reactant-{index + 1}",
        )
        for index, table in enumerate(reactant_tables)
    )

    if "transition_state" not in data or data["transition_state"] is None:
        raise ValueError("input requires a [transition_state] table")
    transition_table = _mapping(data["transition_state"], "transition_state")
    transition_state = Species.from_mapping(
        _with_calculation_defaults(
            transition_table,
            calculation,
            context="transition_state",
            base_dir=base_dir,
        ),
        "transition-state",
    )

    product_tables = data.get("products", [])
    if not isinstance(product_tables, list):
        raise ValueError("products must use [[products]] array tables")
    products = tuple(
        Species.from_mapping(
            _with_calculation_defaults(
                _mapping(table, f"products[{index}]"),
                calculation,
                context=f"products[{index}]",
                base_dir=base_dir,
            ),
            f"product-{index + 1}",
        )
        for index, table in enumerate(product_tables)
    )

    path_model: ReactionPath | None = None
    path_table = data.get("path")
    if path_table is not None:
        path_mapping = _mapping(path_table, "path")
        _check_mapping_keys(path_mapping, _PATH_KEYS, "[path]")
        point_tables = path_mapping.get("points")
        if not isinstance(point_tables, list) or not point_tables:
            raise ValueError("[path] requires one or more [[path.points]] tables")
        points = tuple(
            PathPoint.from_mapping(
                _with_calculation_defaults(
                    _mapping(table, f"path.points[{index}]"),
                    calculation,
                    context=f"path.points[{index}]",
                    allow_path_point_keys=True,
                    base_dir=base_dir,
                ),
                index,
            )
            for index, table in enumerate(point_tables)
        )
        coord_unit = _coerce_str(
            path_mapping.get("coordinate_unit", "angstrom"), "[path].coordinate_unit"
        ).lower()
        reduced_mass = _coerce_finite_float(
            path_mapping.get("reduced_mass_amu", 1.0), "[path].reduced_mass_amu"
        )
        path_model = ReactionPath(
            points=points,
            coordinate_unit=coord_unit,
            reduced_mass_amu=reduced_mass,
        )

    pressure_pa: float
    if calculation.get("standard_pressure_pa") is not None:
        pressure_pa = _coerce_finite_float(
            calculation["standard_pressure_pa"], "[calculation].standard_pressure_pa"
        )
    else:
        pressure_bar = _coerce_finite_float(
            calculation.get("standard_pressure_bar", 1.0),
            "[calculation].standard_pressure_bar",
        )
        pressure_pa = pressure_bar * BAR_PA

    reaction = Reaction(
        reactants=reactants,
        transition_state=transition_state,
        products=products,
        path=path_model,
        standard_pressure_pa=pressure_pa,
    )

    temperatures_raw = calculation.get("temperatures_k")
    if temperatures_raw is None or isinstance(temperatures_raw, (str, bytes, bytearray, Mapping)):
        raise ValueError("[calculation] requires temperatures_k = [...]")
    temperatures_seq = _as_sequence(temperatures_raw, "[calculation].temperatures_k")
    temperatures = tuple(
        _coerce_finite_float(value, f"[calculation].temperatures_k[{idx}]")
        for idx, value in enumerate(temperatures_seq)
    )

    tunneling_table = _mapping(data.get("tunneling", {}), "tunneling")
    has_nested_profile = "profile" in tunneling_table
    if has_nested_profile:
        _check_mapping_keys(tunneling_table, _TUNNELING_NESTED_KEYS, "[tunneling]")
    else:
        _check_mapping_keys(tunneling_table, _TUNNELING_FLAT_KEYS, "[tunneling]")

    calc_tunnel_raw = calculation.get("tunneling")
    table_tunnel_raw = tunneling_table.get("method")
    if calc_tunnel_raw is not None and table_tunnel_raw is not None:
        calc_t = _coerce_str(calc_tunnel_raw, "[calculation].tunneling").strip().lower()
        tab_t = _coerce_str(table_tunnel_raw, "[tunneling].method").strip().lower()
        if calc_t != tab_t:
            raise ValueError(
                f"conflicting tunneling methods: [calculation].tunneling = {calc_t!r} "
                f"vs [tunneling].method = {tab_t!r}"
            )

    raw_tunnel_method = (
        calc_tunnel_raw
        if calc_tunnel_raw is not None
        else (table_tunnel_raw if table_tunnel_raw is not None else "none")
    )
    tunneling_method = _coerce_str(raw_tunnel_method, "tunneling method").strip().lower()

    tunneling_profile: TunnelingProfile | None = None
    if has_nested_profile:
        profile_mapping = dict(_mapping(tunneling_table["profile"], "tunneling.profile"))
        has_explicit_profile = True
    else:
        profile_mapping = {k: v for k, v in tunneling_table.items() if k != "method"}
        has_explicit_profile = bool(profile_mapping)

    if has_explicit_profile:
        if "energy_grid_points" not in profile_mapping and calc_grid is not None:
            profile_mapping["energy_grid_points"] = calc_grid
        tunneling_profile = TunnelingProfile.from_mapping(profile_mapping)

    if "rate_unit" in calculation and "output_rate_unit" in calculation:
        raise ValueError(
            "[calculation] cannot specify both 'rate_unit' and 'output_rate_unit'"
        )
    raw_rate_unit = calculation.get("rate_unit", calculation.get("output_rate_unit", "auto"))

    options = CalculationOptions(
        temperatures_k=temperatures,
        method=_coerce_str(calculation.get("method", "tst"), "[calculation].method"),
        tunneling=tunneling_method,
        output_rate_unit=_coerce_str(raw_rate_unit, "[calculation].rate_unit"),
        tunneling_profile=tunneling_profile,
    )

    # Validate cross-section compatibility between reaction and calculation options.
    normalize_rate_unit(options.output_rate_unit, reaction.molecularity)
    if options.method in {"cvt", "cus", "muvt", "us", "all"} and reaction.path is None:
        raise ValueError(f"method = {options.method!r} requires a [path] section")
    if (
        options.tunneling in {"zct", "mepsag", "sct", "cd-scsag", "omt", "comt", "muomt"}
        and options.tunneling_profile is None
        and reaction.path is None
    ):
        raise ValueError(
            f"tunneling = {options.tunneling!r} requires either [tunneling.profile] or [path]"
        )
    if (
        options.tunneling in {"wigner", "eckart"}
        and len(reaction.transition_state.imaginary_frequencies_cm1) != 1
    ):
        raise ValueError(
            f"tunneling = {options.tunneling!r} requires transition_state to define "
            "an imaginary frequency"
        )

    return LoadedCalculation(
        name=name, reaction=reaction, options=options, raw=data, source=source
    )


def load_toml(path: str | Path) -> LoadedCalculation:
    source = Path(path).expanduser()
    try:
        text = source.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(f"TOML input {source} is not valid UTF-8: {exc}") from exc
    data = _loads_toml(text)
    return parse_toml_data(data, source=str(source))


def load_input(
    path: str | Path,
    *,
    fu40_path: str | Path | None = None,
    fu30_path: str | Path | None = None,
) -> LoadedCalculation | LegacyInput:
    source = Path(path).expanduser()
    if source.suffix.lower() == ".toml":
        if fu40_path is not None or fu30_path is not None:
            raise ValueError("fu40_path/fu30_path cannot be combined with a TOML input")
        return load_toml(source)
    legacy_doc = load_legacy(source)
    if fu40_path is not None or fu30_path is not None:
        return legacy_to_calculation(legacy_doc, fu40_path=fu40_path, fu30_path=fu30_path)
    return legacy_doc


@lru_cache(maxsize=32)
def _tril_indices(dimension: int) -> tuple[npt.NDArray[np.intp], npt.NDArray[np.intp]]:
    rows, cols = np.tril_indices(dimension)
    return rows, cols


def _entry_floats_array(entry: LegacyEntry, *, expected_min: int | None = None) -> FloatArray:
    """Fast extraction of Fortran floats from a LegacyEntry using C-level ``np.fromstring``."""

    parts: list[str] = []
    if entry.arguments:
        parts.append(" ".join(tok for tok in entry.arguments if tok != "="))
    if entry.body:
        parts.extend(entry.body)
    blob = "\n".join(parts)
    if not blob.strip():
        return np.empty(0, dtype=np.float64)

    # Fast path: translate Fortran D/d/Q/q and commas in C and parse with np.fromstring.
    if "*" not in blob:
        translated = blob.translate(_FORTRAN_FAST_TRANS)
        try:
            arr = np.fromstring(translated, sep=" ", dtype=np.float64)
        except ValueError:
            arr = None
        if arr is not None:
            token_count = len(translated.split())
            if arr.size == token_count and bool(np.all(np.isfinite(arr))):
                if expected_min is None or arr.size >= expected_min:
                    return arr

    # Fallback path: handles exponentless floats (`1.234-05`), glued columns, and strict errors.
    vals = tokenize_fortran_floats(parts)
    return np.asarray(vals, dtype=np.float64)


def _entry_first_float(entry: LegacyEntry, context: str) -> float:
    arr = _entry_floats_array(entry, expected_min=1)
    if arr.size == 0:
        raise ValueError(f"missing numeric value for {entry.keyword} in {context}")
    return float(arr[0])


def _unpack_fu40_hessian(
    section: LegacySection, dimension: int, *, hessform: str
) -> FloatArray:
    entry = section.get("HESSIAN")
    if entry is None:
        raise ValueError(f"missing HESSIAN block in *{section.name}")
    matrix: FloatArray = np.zeros((dimension, dimension), dtype=np.float64)
    if hessform in {"PACKED", "LOWER"}:
        expected = dimension * (dimension + 1) // 2
        values = _entry_floats_array(entry, expected_min=expected)
        if values.size < expected:
            raise ValueError(
                f"packed Hessian in *{section.name} requires {expected} values, "
                f"got {values.size}"
            )
        rows, cols = _tril_indices(dimension)
        packed = values[:expected]
        matrix[rows, cols] = packed
        matrix[cols, rows] = packed
    elif hessform == "FULL":
        expected = dimension * dimension
        values = _entry_floats_array(entry, expected_min=expected)
        if values.size < expected:
            raise ValueError(
                f"full Hessian in *{section.name} requires {expected} values, "
                f"got {values.size}"
            )
        reshaped = values[:expected].reshape((dimension, dimension))
        matrix = 0.5 * (reshaped + reshaped.T)
    else:
        raise ValueError(f"unsupported HESSFORM {hessform!r} in *{section.name}")
    return matrix


def _resolve_geometry_unit_scale(unit_token: str, context: str) -> float:
    normalized = unit_token.strip().upper()
    if normalized in {"AU", "BOHR", "BOHRS"}:
        return BOHR_ANGSTROM
    if normalized in {"ANG", "ANGSTROM", "ANGSTROMS"}:
        return 1.0
    raise ValueError(f"unsupported geometry unit {unit_token!r} in {context}")


def _resolve_energy_unit_scale(unit_token: str, context: str) -> float:
    normalized = unit_token.strip().upper()
    if normalized in {"AU", "HARTREE", "HARTREES"}:
        return HARTREE_KJ_MOL
    if normalized in {"KJ", "KJ/MOL", "KJMOL"}:
        return 1.0
    if normalized in {"KCAL", "KCAL/MOL", "KCALMOL"}:
        return CAL_TO_J
    if normalized in {"CM-1", "CM^-1", "WAVEN", "INVCM"}:
        return WAVENUMBER_TO_KJ_MOL
    raise ValueError(f"unsupported energy unit {unit_token!r} in {context}")


def _resolve_freq_unit_scale(unit_token: str, context: str) -> float:
    normalized = unit_token.strip().upper()
    if normalized in {"WAVEN", "CM-1", "CM^-1", "INVCM"}:
        return 1.0
    if normalized in {"AU", "HARTREE", "HARTREES"}:
        return HARTREE_J / (PLANCK_J_S * LIGHT_SPEED_M_S * 100.0)
    raise ValueError(f"unsupported frequency unit {unit_token!r} in {context}")


def _parse_elec_degeneracy(token: str, context: str) -> int:
    val = parse_fortran_float(token)
    rounded = int(round(val))
    if rounded <= 0 or abs(val - rounded) > 1.0e-9:
        raise ValueError(f"invalid electronic degeneracy {token!r} in {context}")
    return rounded


def _load_companion_es_document(
    companion_path: str | Path,
    *,
    base_dir: Path | None,
    n_atoms: int,
) -> LegacyInput:
    resolved = _resolve_relative_path(companion_path, base_dir)
    if resolved.suffix.lower() in {".fu30", ".fu31"}:
        return load_fu30(resolved, n_atoms=n_atoms)
    return load_legacy(resolved, n_atoms=n_atoms)


def legacy_to_calculation(
    document: LegacyInput,
    *,
    fu40_document: LegacyInput | None = None,
    fu40_path: str | Path | None = None,
    fu40_text: str | None = None,
    fu30_document: LegacyInput | None = None,
    fu30_path: str | Path | None = None,
    fu30_text: str | None = None,
) -> LoadedCalculation:
    """Translate a Polyrate ``.dat``/``.fu5`` document plus companion ``.fu40``/``.fu30`` data."""

    atom_map = dict(document.atom_table)
    if not atom_map:
        raise ValueError("legacy Polyrate input is missing *GENERAL / ATOMS")
    explicit_masses = document.atom_masses
    ordered_atom_indices = sorted(atom_map)
    ordered_elements = [atom_map[idx] for idx in ordered_atom_indices]
    n_total_atoms = len(ordered_elements)

    base_dir: Path | None = None
    if document.source is not None:
        base_dir = Path(document.source).expanduser().parent

    es_document: LegacyInput | None = fu40_document if fu40_document is not None else fu30_document
    if es_document is None:
        if fu40_text is not None:
            es_document = parse_legacy_text(fu40_text, source="inline-fu40")
        elif fu30_text is not None:
            es_document = parse_fu30_text(
                fu30_text, n_atoms=n_total_atoms, source="inline-fu30"
            )
        elif fu40_path is not None:
            es_document = _load_companion_es_document(
                fu40_path, base_dir=base_dir, n_atoms=n_total_atoms
            )
        elif fu30_path is not None:
            es_document = _load_companion_es_document(
                fu30_path, base_dir=base_dir, n_atoms=n_total_atoms
            )
        elif document.source is not None:
            src_path = Path(document.source).expanduser()
            for ext in (".fu40", ".fu30", ".fu31"):
                candidate = src_path.with_suffix(ext)
                if candidate.is_file():
                    es_document = _load_companion_es_document(
                        candidate, base_dir=base_dir, n_atoms=n_total_atoms
                    )
                    break

    if es_document is None:
        raise ValueError(
            "legacy Polyrate input requires a companion .fu40/.fu30 electronic-structure file "
            "or conversion to a PyRate TOML file"
        )

    general = document.section("GENERAL")
    inpunit_entry = general.get("INPUNIT") if general else None
    inpunit = (
        inpunit_entry.arguments[0].upper()
        if inpunit_entry and inpunit_entry.arguments
        else "AU"
    )
    geom_scale = _resolve_geometry_unit_scale(inpunit, "*GENERAL/INPUNIT")
    hartree_to_kj_mol = HARTREE_J * AVOGADRO_MOL / 1000.0

    gen_es = es_document.section("GEN40") or es_document.section("GEN30")
    gen_label = f"*{gen_es.name}" if gen_es is not None else "*GEN40"
    freqsource_entry = gen_es.get("FREQSOURCE") if gen_es else None
    freqsource = (
        freqsource_entry.arguments[0].upper()
        if freqsource_entry and freqsource_entry.arguments
        else "READ"
    )
    if freqsource not in {"READ", "HESSIAN"}:
        raise ValueError(f"unsupported FREQSOURCE {freqsource!r} in {gen_label}")

    frequnit_entry = gen_es.get("FREQUNIT") if gen_es else None
    frequnit = (
        frequnit_entry.arguments[0].upper()
        if frequnit_entry and frequnit_entry.arguments
        else "WAVEN"
    )
    freq_unit_scale = _resolve_freq_unit_scale(frequnit, f"{gen_label}/FREQUNIT")

    eunit_entry = (gen_es.get("EUNIT") or gen_es.get("ENERUNIT")) if gen_es else None
    eunit = (
        eunit_entry.arguments[0].upper()
        if eunit_entry and eunit_entry.arguments
        else "HARTREE"
    )
    energy_es_scale = _resolve_energy_unit_scale(eunit, f"{gen_label}/EUNIT")

    hessform_entry = gen_es.get("HESSFORM") if gen_es else None
    hessform = (
        hessform_entry.arguments[0].upper()
        if hessform_entry and hessform_entry.arguments
        else "PACKED"
    )
    if hessform not in {"PACKED", "LOWER", "FULL"}:
        raise ValueError(f"unsupported HESSFORM {hessform!r} in {gen_label}")

    geomunit40_entry = gen_es.get("GEOMUNIT") if gen_es else None
    geomunit40 = (
        geomunit40_entry.arguments[0].upper()
        if geomunit40_entry and geomunit40_entry.arguments
        else "BOHR"
    )
    geom40_scale = _resolve_geometry_unit_scale(geomunit40, f"{gen_label}/GEOMUNIT")

    rate_sec = document.section("RATE")
    sigma_f = 1
    sigma_r = 1
    if rate_sec is not None:
        sigmaf_entry = rate_sec.get("SIGMAF")
        if sigmaf_entry is not None:
            sigma_f = max(1, int(round(_entry_first_float(sigmaf_entry, "*RATE/SIGMAF"))))
        sigmar_entry = rate_sec.get("SIGMAR")
        if sigmar_entry is not None:
            sigma_r = max(1, int(round(_entry_first_float(sigmar_entry, "*RATE/SIGMAR"))))

    def _build_stationary_species(
        dat_name: str,
        fu40_name: str,
        fu30_name: str,
        *,
        symmetry_number: int = 1,
        is_ts: bool = False,
    ) -> Species | None:
        assert es_document is not None
        dsec = document.section(dat_name)
        fsec = es_document.section(fu40_name) or es_document.section(fu30_name)
        if dsec is None or fsec is None:
            return None
        geom_entry = dsec.get("GEOM")
        if geom_entry is None:
            raise ValueError(f"missing GEOM block in *{dat_name}")
        atoms: list[Atom] = []
        for line in geom_entry.body:
            cleaned = line.replace(",", " ").strip()
            if not cleaned:
                continue
            tokens = cleaned.split()
            if len(tokens) < 4:
                raise ValueError(f"malformed GEOM line in *{dat_name}: {line!r}")
            try:
                atom_idx = int(tokens[0])
            except ValueError as exc:
                raise ValueError(
                    f"invalid atom index {tokens[0]!r} in *{dat_name}/GEOM"
                ) from exc
            if atom_idx not in atom_map:
                raise ValueError(
                    f"atom index {atom_idx} in *{dat_name}/GEOM is not declared in *GENERAL/ATOMS"
                )
            coord_vals = tokenize_fortran_floats(tokens[1:])
            if len(coord_vals) < 3:
                raise ValueError(f"malformed coordinates in *{dat_name}/GEOM: {line!r}")
            atoms.append(
                Atom(
                    symbol=atom_map[atom_idx],
                    x_angstrom=coord_vals[0] * geom_scale,
                    y_angstrom=coord_vals[1] * geom_scale,
                    z_angstrom=coord_vals[2] * geom_scale,
                    mass_amu=explicit_masses.get(atom_idx),
                    mass_convention="polyrate",
                )
            )
        if not atoms:
            raise ValueError(f"empty GEOM block in *{dat_name}")

        v_entry = fsec.get("VVALUE") or fsec.get("VMEP")
        v_kj_mol = (
            _entry_first_float(v_entry, f"*{fsec.name}") * energy_es_scale
            if v_entry is not None
            else 0.0
        )
        sp_entry = dsec.get("SPECIES")
        if sp_entry and sp_entry.arguments:
            sp_type = sp_entry.arguments[0].upper()
        elif len(atoms) == 1:
            sp_type = "ATOMIC"
        elif len(atoms) == 2:
            sp_type = "LINTS" if is_ts else "LINRP"
        else:
            sp_type = "NONLINTS" if is_ts else "NONLINRP"
        if sp_type == "ATOMIC" or len(atoms) == 1:
            rotor_type = "atomic"
        elif sp_type in {"LINRP", "LINTS"}:
            rotor_type = "linear"
        else:
            rotor_type = "nonlinear"

        freqs_cm1: tuple[float, ...]
        freq_entry = fsec.get("FREQ") or fsec.get("FREQUENCIES")
        if len(atoms) == 1:
            freqs_cm1 = ()
        elif freqsource == "READ" or freq_entry is not None:
            real_freqs: list[float] = []
            if freq_entry is not None:
                freq_arr = _entry_floats_array(freq_entry)
                real_freqs = [float(v) * freq_unit_scale for v in freq_arr]
            wstar_entry = fsec.get("WSTAR") or fsec.get("IFREQ")
            if is_ts and wstar_entry is not None:
                wstar_val = _entry_first_float(wstar_entry, f"*{fsec.name}/WSTAR")
                real_freqs.append(-abs(wstar_val * freq_unit_scale))
            freqs_cm1 = tuple(real_freqs)
        else:
            dim = 3 * len(atoms)
            hessian = _unpack_fu40_hessian(fsec, dim, hessform=hessform)
            masses = [atom.mass_amu for atom in atoms]
            nm = normal_modes(
                hessian, masses, remove_rigid_modes=False, zero_threshold_cm1=0.0
            )
            n_vib = (
                3 * len(atoms) - 5 if rotor_type == "linear" else 3 * len(atoms) - 6
            ) - (1 if is_ts else 0)
            all_freqs = nm.frequencies_cm1
            if is_ts:
                min_idx = int(np.argmin(all_freqs))
                imag_freq: float | None = float(all_freqs[min_idx])
                rem_freqs = np.delete(all_freqs, min_idx)
            else:
                imag_freq = None
                rem_freqs = all_freqs
            order = np.argsort(np.abs(rem_freqs))
            vib_freqs = np.sort(rem_freqs[order][-n_vib:])[::-1] if n_vib > 0 else np.empty(0)
            freqs_list = [float(val) for val in vib_freqs]
            if imag_freq is not None:
                freqs_list.append(imag_freq)
            freqs_cm1 = tuple(freqs_list)

        elec_states: list[ElectronicState] = []
        elec_entry = dsec.get("ELEC")
        if elec_entry is not None:
            for line in elec_entry.body:
                cleaned = line.replace(",", " ").strip()
                if not cleaned:
                    continue
                tokens = cleaned.split()
                if len(tokens) < 2:
                    raise ValueError(f"malformed ELEC line in *{dat_name}: {line!r}")
                elec_states.append(
                    ElectronicState(
                        degeneracy=_parse_elec_degeneracy(tokens[0], f"*{dat_name}/ELEC"),
                        energy_kj_mol=parse_fortran_float(tokens[1]) * hartree_to_kj_mol,
                    )
                )
        if not elec_states:
            elec_states.append(ElectronicState())

        return Species(
            name=dat_name.lower(),
            atoms=tuple(atoms),
            electronic_energy_kj_mol=v_kj_mol,
            frequencies_cm1=freqs_cm1,
            symmetry_number=symmetry_number,
            rotor_type=rotor_type,
            electronic_states=tuple(elec_states),
        )

    r1 = _build_stationary_species("REACT1", "R140", "R130", symmetry_number=sigma_f)
    r2 = _build_stationary_species("REACT2", "R240", "R230", symmetry_number=1)
    reactants = tuple(sp for sp in (r1, r2) if sp is not None)
    if not reactants:
        raise ValueError("legacy Polyrate input requires at least *REACT1 / *R140")

    p1 = _build_stationary_species("PROD1", "P140", "P130", symmetry_number=sigma_r)
    p2 = _build_stationary_species("PROD2", "P240", "P230", symmetry_number=1)
    products = tuple(sp for sp in (p1, p2) if sp is not None)

    ts = _build_stationary_species("START", "SADDLE40", "SADDLE30", symmetry_number=1, is_ts=True)
    if ts is None:
        raise ValueError("legacy Polyrate input requires *START / *SADDLE40")

    path_model: ReactionPath | None = None
    point_sections = es_document.section_all("POINT40") or es_document.section_all("POINT30")
    if point_sections:
        path_sec = document.section("PATH")
        scalemass_entry = path_sec.get("SCALEMASS") if path_sec else None
        reduced_mass_amu = (
            _entry_first_float(scalemass_entry, "*PATH/SCALEMASS")
            if scalemass_entry is not None
            else 1.0
        )
        dim_total = 3 * n_total_atoms
        n_vib_path = (
            3 * n_total_atoms - 6 if ts.rotor_type == "linear" else 3 * n_total_atoms - 7
        )

        # Precompute invariant mass vectors and mass-weighting matrix once across all MEP points.
        default_ordered_atoms = tuple(
            Atom(
                symbol=ordered_elements[i],
                x_angstrom=0.0,
                y_angstrom=0.0,
                z_angstrom=0.0,
                mass_amu=explicit_masses.get(ordered_atom_indices[i]),
                mass_convention="polyrate",
            )
            for i in range(n_total_atoms)
        )
        ordered_masses_amu = [atom.mass_amu for atom in default_ordered_atoms]
        masses_amu_arr = np.asarray(ordered_masses_amu, dtype=np.float64)
        masses_kg_arr = masses_amu_arr * AMU_KG
        coord_masses_amu = np.repeat(masses_amu_arr, 3)
        coord_masses_kg = np.repeat(masses_kg_arr, 3)
        hess_to_mw_scale: FloatArray = (HARTREE_J / (BOHR_M**2)) / np.sqrt(
            coord_masses_kg[:, None] * coord_masses_kg[None, :]
        )
        grad_mass_scale: FloatArray = np.sqrt(coord_masses_amu / reduced_mass_amu)
        eye_dim: FloatArray = np.eye(dim_total, dtype=np.float64)
        waven_denom = 2.0 * np.pi * LIGHT_SPEED_M_S * 100.0

        raw_points: list[
            tuple[float, Species, FloatArray | None, FloatArray | None, tuple[float, ...]]
        ] = []
        for idx, pt_sec in enumerate(point_sections):
            s_entry = pt_sec.get("SMEP") or pt_sec.get("SVALUE")
            v_entry = pt_sec.get("VMEP") or pt_sec.get("VVALUE")
            if s_entry is None or v_entry is None:
                raise ValueError(
                    f"*{pt_sec.name} at line {pt_sec.line_number} is missing SMEP or VMEP"
                )
            s_bohr = _entry_first_float(s_entry, f"*{pt_sec.name}/SMEP")
            v_kj = _entry_first_float(v_entry, f"*{pt_sec.name}/VMEP") * energy_es_scale

            geom_entry = pt_sec.get("GEOM")
            pt_coords_ang: FloatArray | None = None
            if geom_entry is not None:
                non_empty_geom_lines = [
                    line.replace(",", " ").strip()
                    for line in geom_entry.body
                    if line.strip()
                ]
                # Check if lines are 4-column `atom_index x y z` rows.
                parsed_indexed = False
                if len(non_empty_geom_lines) == n_total_atoms:
                    split_rows = [row.split() for row in non_empty_geom_lines]
                    if all(len(r) == 4 and r[0].isdigit() for r in split_rows):
                        indexed_coords: dict[int, tuple[float, float, float]] = {}
                        for r in split_rows:
                            a_idx = int(r[0])
                            c_vals = tokenize_fortran_floats(r[1:4])
                            if a_idx in atom_map and len(c_vals) == 3:
                                indexed_coords[a_idx] = (
                                    c_vals[0] * geom40_scale,
                                    c_vals[1] * geom40_scale,
                                    c_vals[2] * geom40_scale,
                                )
                        if len(indexed_coords) == n_total_atoms:
                            pt_coords_ang = np.asarray(
                                [indexed_coords[a_idx] for a_idx in ordered_atom_indices],
                                dtype=np.float64,
                            )
                            parsed_indexed = True

                if not parsed_indexed:
                    coord_arr = _entry_floats_array(geom_entry, expected_min=dim_total)
                    if coord_arr.size < dim_total:
                        raise ValueError(
                            f"GEOM in *{pt_sec.name} at line {pt_sec.line_number} requires "
                            f"{dim_total} coordinates for {n_total_atoms} atoms, "
                            f"got {coord_arr.size}"
                        )
                    pt_coords_ang = (
                        coord_arr[:dim_total].reshape((n_total_atoms, 3)) * geom40_scale
                    )

                assert pt_coords_ang is not None
                pt_atoms = tuple(
                    Atom(
                        symbol=ordered_elements[i],
                        x_angstrom=float(pt_coords_ang[i, 0]),
                        y_angstrom=float(pt_coords_ang[i, 1]),
                        z_angstrom=float(pt_coords_ang[i, 2]),
                        mass_amu=ordered_masses_amu[i],
                        mass_convention="polyrate",
                    )
                    for i in range(n_total_atoms)
                )
            else:
                pt_atoms = ts.atoms
                pt_coords_ang = np.asarray(
                    [atom.coordinates_angstrom for atom in pt_atoms], dtype=np.float64
                )

            bfs_entry = pt_sec.get("BFS")
            explicit_bfs: tuple[float, ...] = ()
            if bfs_entry is not None:
                bfs_arr = _entry_floats_array(bfs_entry)
                explicit_bfs = tuple(float(v) for v in bfs_arr)

            pt_freq_entry = pt_sec.get("FREQ") or pt_sec.get("FREQUENCIES")
            if freqsource == "READ" or pt_freq_entry is not None:
                if pt_freq_entry is not None:
                    f_arr = _entry_floats_array(pt_freq_entry)
                    pt_freqs = tuple(float(v) * freq_unit_scale for v in f_arr)
                else:
                    pt_freqs = ()
                y_vec: FloatArray | None = None
                cof_mat: FloatArray | None = None
            else:
                hessian = _unpack_fu40_hessian(pt_sec, dim_total, hessform=hessform)
                mw_hessian = hessian * hess_to_mw_scale
                coords_m = pt_coords_ang * ANGSTROM_M
                basis, _ = _rigid_basis(masses_kg_arr, coords_m)
                grad_entry = pt_sec.get("GRADS") or pt_sec.get("FORCES")
                y_vec = None
                if grad_entry is not None:
                    grad_arr = _entry_floats_array(grad_entry, expected_min=dim_total)
                    if grad_arr.size < dim_total:
                        raise ValueError(
                            f"{grad_entry.keyword} in *{pt_sec.name} requires {dim_total} "
                            f"values, got {grad_arr.size}"
                        )
                    grad_sign = -1.0 if grad_entry.keyword == "FORCES" else 1.0
                    grads = grad_sign * grad_arr[:dim_total]
                    dx = grads / grad_mass_scale
                    dx_norm = float(np.linalg.norm(dx))
                    if dx_norm > 0.0:
                        dx_unit = dx / dx_norm
                        y_vec = dx_unit if s_bohr <= 0.0 else -dx_unit
                        mw_grad = dx_unit - basis @ (basis.T @ dx_unit)
                        mw_grad_norm = float(np.linalg.norm(mw_grad))
                        if mw_grad_norm > 1.0e-12:
                            basis = np.column_stack([basis, mw_grad / mw_grad_norm])
                projector = eye_dim - basis @ basis.T
                projected_raw = projector @ mw_hessian @ projector
                proj_h = 0.5 * (projected_raw + projected_raw.T)
                evals, evecs = np.linalg.eigh(proj_h)
                all_f = np.sign(evals) * np.sqrt(np.abs(evals)) / waven_denom
                order = np.argsort(np.abs(all_f))
                top_idx = order[-n_vib_path:]
                desc_idx = top_idx[np.argsort(all_f[top_idx])[::-1]]
                pt_freqs = tuple(float(val) for val in all_f[desc_idx])
                cof_mat = evecs[:, desc_idx]

            pt_species = Species(
                name=f"point40-{idx + 1}",
                atoms=pt_atoms,
                electronic_energy_kj_mol=v_kj,
                frequencies_cm1=pt_freqs,
                symmetry_number=1,
                rotor_type=ts.rotor_type,
                electronic_states=ts.electronic_states,
            )
            raw_points.append((s_bohr, pt_species, y_vec, cof_mat, explicit_bfs))

        raw_points.sort(key=lambda item: item[0])
        have_rphb = all(item[2] is not None and item[3] is not None for item in raw_points)
        dyds: FloatArray | None = None
        if have_rphb and len(raw_points) >= 3:
            s_arr = np.asarray([item[0] for item in raw_points], dtype=np.float64)
            y_arr = np.asarray([item[2] for item in raw_points], dtype=np.float64)
            dyds = np.asarray(np.gradient(y_arr, s_arr, axis=0), dtype=np.float64)

        path_points: list[PathPoint] = []
        for idx, (s_bohr, pt_species, _, cof_mat, explicit_bfs) in enumerate(raw_points):
            if explicit_bfs:
                curvatures = explicit_bfs
            elif dyds is not None and cof_mat is not None:
                der = dyds[idx]
                curvatures = tuple(float(val) for val in -(der @ cof_mat))
            else:
                curvatures = ()
            path_points.append(
                PathPoint(
                    coordinate=s_bohr,
                    dividing_surface=pt_species,
                    curvatures_bohr_inv=curvatures,
                )
            )

        if not any(abs(pt.coordinate) <= 1.0e-12 for pt in path_points):
            path_points.append(
                PathPoint(
                    coordinate=0.0,
                    dividing_surface=ts,
                    curvatures_bohr_inv=tuple(0.0 for _ in range(n_vib_path)),
                )
            )
            path_points.sort(key=lambda pt: pt.coordinate)
            idx0 = next(i for i, pt in enumerate(path_points) if pt.coordinate == 0.0)
            if 0 < idx0 < len(path_points) - 1:
                left_b = path_points[idx0 - 1].curvatures_bohr_inv
                right_b = path_points[idx0 + 1].curvatures_bohr_inv
                if left_b and len(left_b) == len(right_b):
                    interp_b = tuple(
                        0.5 * (abs(left_b[m]) + abs(right_b[m]))
                        for m in range(len(left_b))
                    )
                    path_points[idx0] = PathPoint(
                        coordinate=0.0,
                        dividing_surface=ts,
                        curvatures_bohr_inv=interp_b,
                    )

        path_model = ReactionPath(
            points=tuple(path_points),
            coordinate_unit="bohr",
            reduced_mass_amu=reduced_mass_amu,
        )

    requested = set(document.requested_methods())
    if "US" in requested:
        method = "us"
    elif "MUVT" in requested:
        method = "muvt"
    elif "CUS" in requested and path_model is not None:
        method = "cus"
    elif "CVT" in requested and path_model is not None:
        method = "cvt"
    else:
        method = "tst"

    if any(m in requested for m in ("MUOMT", "MOMT")) and path_model is not None:
        tunneling = "muomt"
    elif "COMT" in requested and path_model is not None:
        tunneling = "comt"
    elif any(m in requested for m in ("SCT", "CDSCSAG", "CD-SCSAG")) and path_model is not None:
        tunneling = "sct"
    elif any(m in requested for m in ("ZCT", "MEPSAG")) and path_model is not None:
        tunneling = "zct"
    elif "WIGNER" in requested and len(ts.imaginary_frequencies_cm1) == 1:
        tunneling = "wigner"
    else:
        tunneling = "none"

    rate_unit = "cm^3 molecule^-1 s^-1" if len(reactants) == 2 else "s^-1"
    reaction = Reaction(
        reactants=reactants,
        transition_state=ts,
        products=products,
        path=path_model,
    )
    options = CalculationOptions(
        temperatures_k=document.temperatures_k,
        method=method,
        tunneling=tunneling,
        output_rate_unit=rate_unit,
    )
    return LoadedCalculation(
        name=document.title or "Polyrate unit40 calculation",
        reaction=reaction,
        options=options,
        raw=document.as_dict(),
        source=document.source,
    )
