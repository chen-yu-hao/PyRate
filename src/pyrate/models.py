"""Typed domain models for molecular partition functions and rate calculations."""

from __future__ import annotations

import difflib
import math
import operator
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import SupportsFloat, SupportsIndex

from .constants import DEFAULT_STANDARD_PRESSURE_PA
from .elements import atomic_mass_amu, canonical_symbol

_VALID_MASS_CONVENTIONS = frozenset({"iupac", "polyrate"})
_VALID_ROTOR_TYPES = frozenset({"auto", "atomic", "linear", "nonlinear"})
_VALID_COORDINATE_UNITS = frozenset({"angstrom", "bohr", "dimensionless"})
_VALID_HINDERED_ROTOR_SCHEMES = frozenset({"bes0", "pitzer-gwinn", "pitzer_gwinn"})

_SUPPORTED_METHODS = {"tst", "cvt", "cus", "muvt", "us", "all"}
_SUPPORTED_TUNNELING = {
    "none",
    "wigner",
    "wkb",
    "zct",
    "mepsag",
    "sct",
    "cd-scsag",
    "eckart",
    "omt",
    "comt",
    "muomt",
}
_SUPPORTED_RATE_UNIT_ALIASES = frozenset(
    {
        "auto",
        "si",
        "s-1",
        "s^-1",
        "sec-1",
        "sec^-1",
        "1/s",
        "m3 mol-1 s-1",
        "m^3 mol^-1 s^-1",
        "cm3 mol-1 s-1",
        "cm^3 mol^-1 s^-1",
        "l mol-1 s-1",
        "l mol^-1 s-1",
        "l mol^-1 s^-1",
        "dm3 mol-1 s-1",
        "dm^3 mol^-1 s^-1",
        "cm3 molecule-1 s-1",
        "cm^3 molecule^-1 s^-1",
        "cm3 molecule-1 sec-1",
        "m3 molecule-1 s-1",
        "m^3 molecule^-1 s^-1",
        "m6 mol-2 s-1",
        "m^6 mol^-2 s^-1",
        "cm6 mol-2 s-1",
        "cm^6 mol^-2 s^-1",
        "l2 mol-2 s-1",
        "l^2 mol-2 s-1",
        "l^2 mol^-2 s^-1",
        "dm6 mol-2 s-1",
        "dm^6 mol^-2 s^-1",
        "cm6 molecule-2 s-1",
        "cm^6 molecule^-2 s^-1",
        "m6 molecule-2 s-1",
        "m^6 molecule^-2 s^-1",
    }
)

_ATOM_MAPPING_KEYS = frozenset(
    {
        "symbol",
        "element",
        "label",
        "xyz",
        "coordinates_angstrom",
        "mass_amu",
        "mass_convention",
    }
)
_ELECTRONIC_STATE_MAPPING_KEYS = frozenset({"degeneracy", "multiplicity", "energy_kj_mol"})
_HINDERED_ROTOR_MAPPING_KEYS = frozenset(
    {
        "frequency_cm1",
        "barrier_kj_mol",
        "symmetry_number",
        "moment_amu_angstrom2",
        "replaces_lowest_frequency",
        "scheme",
    }
)
_SPECIES_MAPPING_KEYS = frozenset(
    {
        "name",
        "atoms",
        "mass_amu",
        "mass_convention",
        "electronic_energy_kj_mol",
        "energy_kj_mol",
        "frequencies_cm1",
        "imaginary_frequency_cm1",
        "symmetry_number",
        "electronic_states",
        "electronic_degeneracy",
        "multiplicity",
        "moments_of_inertia_amu_a2",
        "rotor_type",
        "include_zpe",
        "frequency_scale",
        "frequency_floor_cm1",
        "anharmonicities_cm1",
        "hindered_rotors",
        "metadata",
    }
)
_PATH_POINT_ONLY_KEYS = frozenset({"coordinate", "effective_mass_amu", "curvatures_bohr_inv"})
_PATH_POINT_MAPPING_KEYS = _SPECIES_MAPPING_KEYS | _PATH_POINT_ONLY_KEYS
_TUNNELING_PROFILE_MAPPING_KEYS = frozenset(
    {
        "coordinates_angstrom",
        "energies_kj_mol",
        "reduced_mass_amu",
        "energy_grid_points",
        "effective_masses_amu",
    }
)


def _check_mapping_keys(
    data: Mapping[str, object],
    allowed: frozenset[str],
    context: str,
) -> None:
    if not isinstance(data, Mapping):
        raise ValueError(f"{context} must be a mapping/table, got {type(data).__name__}")
    unknown = sorted(set(data.keys()) - allowed)
    if unknown:
        key = unknown[0]
        matches = difflib.get_close_matches(key, sorted(allowed), n=1, cutoff=0.6)
        hint = f" (did you mean {matches[0]!r}?)" if matches else ""
        raise ValueError(
            f"unknown key {key!r} in {context}{hint}; allowed keys are {sorted(allowed)}"
        )


def _coerce_finite_float(value: object, name: str) -> float:
    if isinstance(value, (bool, str, bytes, bytearray)):
        raise ValueError(f"{name} must be a real number, got {type(value).__name__}")
    if not isinstance(value, (int, float, SupportsFloat, SupportsIndex)):
        raise ValueError(f"{name} must be a real number, got {type(value).__name__}")
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a real number, got {value!r}") from exc
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return result


def _coerce_int(value: object, name: str) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be an integer, got bool")
    if not isinstance(value, SupportsIndex):
        raise ValueError(f"{name} must be an integer, got {type(value).__name__}")
    try:
        return operator.index(value)
    except TypeError as exc:
        raise ValueError(f"{name} must be an integer, got {type(value).__name__}") from exc


def _coerce_bool(value: object, name: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be a boolean, got {type(value).__name__}")
    return value


def _coerce_str(value: object, name: str, *, allow_empty: bool = False) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{name} must be a string, got {type(value).__name__}")
    if not allow_empty and not value.strip():
        raise ValueError(f"{name} cannot be empty")
    return value


def _as_sequence(values: object, name: str) -> Sequence[object]:
    if isinstance(values, (str, bytes, bytearray, Mapping)) or not isinstance(values, Sequence):
        raise ValueError(f"{name} must be a list or tuple, got {type(values).__name__}")
    return values


def _as_float_tuple(
    values: Iterable[float] | None,
    name: str = "values",
) -> tuple[float, ...]:
    if values is None:
        return ()
    if isinstance(values, (str, bytes, bytearray, Mapping)) or not isinstance(values, Iterable):
        raise ValueError(f"{name} must be a sequence of numbers, got {type(values).__name__}")
    return tuple(
        _coerce_finite_float(value, f"{name}[{idx}]") for idx, value in enumerate(values)
    )


@dataclass(frozen=True, slots=True, init=False)
class Atom:
    """An atom with Cartesian coordinates in ångström and mass in amu."""

    symbol: str
    x_angstrom: float
    y_angstrom: float
    z_angstrom: float
    mass_amu: float
    label: str | None = None
    mass_convention: str = "iupac"
    _coordinates_angstrom: tuple[float, float, float] = field(
        init=False, repr=False, compare=False, hash=False
    )

    def __init__(
        self,
        symbol: str,
        x_angstrom: float,
        y_angstrom: float,
        z_angstrom: float,
        mass_amu: float | None = None,
        label: str | None = None,
        mass_convention: str = "iupac",
    ) -> None:
        raw_symbol = _coerce_str(symbol, "atom symbol")
        canon_symbol = canonical_symbol(raw_symbol)
        convention = _coerce_str(mass_convention, "mass_convention").strip().lower()
        if convention not in _VALID_MASS_CONVENTIONS:
            raise ValueError(
                f"mass_convention must be 'iupac' or 'polyrate', got {mass_convention!r}"
            )
        if label is not None:
            _coerce_str(label, "atom label")

        x = _coerce_finite_float(x_angstrom, "atom x_angstrom")
        y = _coerce_finite_float(y_angstrom, "atom y_angstrom")
        z = _coerce_finite_float(z_angstrom, "atom z_angstrom")
        resolved_mass = (
            atomic_mass_amu(raw_symbol, mass_convention=convention)
            if mass_amu is None
            else _coerce_finite_float(mass_amu, "atom mass_amu")
        )
        if resolved_mass <= 0.0:
            raise ValueError("atom mass must be positive")

        object.__setattr__(self, "symbol", canon_symbol)
        object.__setattr__(self, "x_angstrom", x)
        object.__setattr__(self, "y_angstrom", y)
        object.__setattr__(self, "z_angstrom", z)
        object.__setattr__(self, "mass_amu", resolved_mass)
        object.__setattr__(self, "label", label)
        object.__setattr__(self, "mass_convention", convention)
        object.__setattr__(self, "_coordinates_angstrom", (x, y, z))

    @property
    def coordinates_angstrom(self) -> tuple[float, float, float]:
        return self._coordinates_angstrom

    @classmethod
    def from_mapping(
        cls,
        data: Mapping[str, object],
        *,
        default_mass_convention: str = "iupac",
    ) -> Atom:
        _check_mapping_keys(data, _ATOM_MAPPING_KEYS, "atom")
        if "xyz" in data and "coordinates_angstrom" in data:
            raise ValueError("atom cannot specify both 'xyz' and 'coordinates_angstrom'")
        raw_xyz = data["xyz"] if "xyz" in data else data.get("coordinates_angstrom")
        if raw_xyz is None:
            raise ValueError("each atom requires xyz = [x, y, z]")
        xyz = _as_sequence(raw_xyz, "atom xyz")
        if len(xyz) != 3:
            raise ValueError("each atom requires xyz = [x, y, z]")

        raw_symbol_obj = (
            data["symbol"]
            if "symbol" in data
            else (data["element"] if "element" in data else data.get("label"))
        )
        if raw_symbol_obj is None:
            raise ValueError("each atom requires a non-empty 'symbol' string")
        raw_symbol = _coerce_str(raw_symbol_obj, "atom symbol")
        label_val = (
            _coerce_str(data["label"], "atom label") if data.get("label") is not None else None
        )
        mass_val = (
            _coerce_finite_float(data["mass_amu"], "atom mass_amu")
            if data.get("mass_amu") is not None
            else None
        )
        convention_obj = data.get("mass_convention", default_mass_convention)
        convention = _coerce_str(convention_obj, "atom mass_convention")
        return cls(
            symbol=raw_symbol,
            label=label_val,
            x_angstrom=_coerce_finite_float(xyz[0], "atom xyz[0]"),
            y_angstrom=_coerce_finite_float(xyz[1], "atom xyz[1]"),
            z_angstrom=_coerce_finite_float(xyz[2], "atom xyz[2]"),
            mass_amu=mass_val,
            mass_convention=convention,
        )


@dataclass(frozen=True, slots=True)
class ElectronicState:
    """An electronic state relative to the ground state."""

    degeneracy: int = 1
    energy_kj_mol: float = 0.0

    def __post_init__(self) -> None:
        deg = _coerce_int(self.degeneracy, "electronic-state degeneracy")
        energy = _coerce_finite_float(self.energy_kj_mol, "electronic-state energy_kj_mol")
        if deg < 1:
            raise ValueError("electronic-state degeneracy (multiplicity) must be positive (>= 1)")
        if energy < 0.0:
            raise ValueError("electronic-state relative energy cannot be negative")
        object.__setattr__(self, "degeneracy", deg)
        object.__setattr__(self, "energy_kj_mol", energy)

    @classmethod
    def from_mapping(cls, data: Mapping[str, object]) -> ElectronicState:
        _check_mapping_keys(data, _ELECTRONIC_STATE_MAPPING_KEYS, "electronic_states entry")
        if "degeneracy" in data and "multiplicity" in data:
            raise ValueError(
                "electronic state cannot specify both 'degeneracy' and 'multiplicity'"
            )
        deg_raw = data.get("degeneracy", data.get("multiplicity", 1))
        energy_raw = data.get("energy_kj_mol", 0.0)
        return cls(
            degeneracy=_coerce_int(deg_raw, "electronic-state degeneracy"),
            energy_kj_mol=_coerce_finite_float(energy_raw, "electronic-state energy_kj_mol"),
        )


@dataclass(frozen=True, slots=True)
class HinderedRotor:
    """One-dimensional hindered internal rotor specification."""

    frequency_cm1: float
    barrier_kj_mol: float
    symmetry_number: int = 1
    moment_amu_angstrom2: float | None = None
    replaces_lowest_frequency: bool = False

    def __post_init__(self) -> None:
        freq = _coerce_finite_float(self.frequency_cm1, "hindered rotor frequency_cm1")
        barrier = _coerce_finite_float(self.barrier_kj_mol, "hindered rotor barrier_kj_mol")
        sym = _coerce_int(self.symmetry_number, "hindered rotor symmetry_number")
        replaces = _coerce_bool(
            self.replaces_lowest_frequency, "hindered rotor replaces_lowest_frequency"
        )
        if freq <= 0.0:
            raise ValueError("hindered rotor frequency_cm1 must be positive")
        if barrier < 0.0:
            raise ValueError("hindered rotor barrier_kj_mol cannot be negative")
        if sym <= 0:
            raise ValueError("hindered rotor symmetry_number must be positive")
        object.__setattr__(self, "frequency_cm1", freq)
        object.__setattr__(self, "barrier_kj_mol", barrier)
        object.__setattr__(self, "symmetry_number", sym)
        object.__setattr__(self, "replaces_lowest_frequency", replaces)
        if self.moment_amu_angstrom2 is not None:
            moment = _coerce_finite_float(
                self.moment_amu_angstrom2, "hindered rotor moment_amu_angstrom2"
            )
            if moment <= 0.0:
                raise ValueError("hindered rotor moment_amu_angstrom2 must be positive")
            object.__setattr__(self, "moment_amu_angstrom2", moment)

    @classmethod
    def from_mapping(cls, data: Mapping[str, object]) -> HinderedRotor:
        _check_mapping_keys(data, _HINDERED_ROTOR_MAPPING_KEYS, "hindered_rotors entry")
        if "frequency_cm1" not in data or data["frequency_cm1"] is None:
            raise ValueError("hindered rotor requires 'frequency_cm1'")
        if "scheme" in data and data["scheme"] is not None:
            scheme = _coerce_str(data["scheme"], "hindered rotor scheme").strip().lower()
            if scheme not in _VALID_HINDERED_ROTOR_SCHEMES:
                raise ValueError("hindered rotor scheme must be 'bes0' or 'pitzer-gwinn'")
        return cls(
            frequency_cm1=_coerce_finite_float(
                data["frequency_cm1"], "hindered rotor frequency_cm1"
            ),
            barrier_kj_mol=_coerce_finite_float(
                data.get("barrier_kj_mol", 0.0), "hindered rotor barrier_kj_mol"
            ),
            symmetry_number=_coerce_int(
                data.get("symmetry_number", 1), "hindered rotor symmetry_number"
            ),
            moment_amu_angstrom2=(
                _coerce_finite_float(
                    data["moment_amu_angstrom2"], "hindered rotor moment_amu_angstrom2"
                )
                if data.get("moment_amu_angstrom2") is not None
                else None
            ),
            replaces_lowest_frequency=_coerce_bool(
                data.get("replaces_lowest_frequency", False),
                "hindered rotor replaces_lowest_frequency",
            ),
        )


@dataclass(frozen=True, slots=True)
class Species:
    """Molecular information required by a rigid-rotor/harmonic-oscillator model.

    ``electronic_energy_kj_mol`` is the potential/electronic energy without
    vibrational zero-point energy.  Positive vibrational frequencies contribute
    zero-point energy when ``include_zpe`` is true.  Negative frequencies are
    excluded from the vibrational partition function and may be used to mark a
    transition-state reaction coordinate.
    """

    name: str
    atoms: tuple[Atom, ...] = ()
    mass_amu_override: float | None = None
    electronic_energy_kj_mol: float = 0.0
    frequencies_cm1: tuple[float, ...] = ()
    symmetry_number: int = 1
    electronic_states: tuple[ElectronicState, ...] = (ElectronicState(),)
    moments_of_inertia_amu_a2: tuple[float, ...] | None = None
    rotor_type: str = "auto"
    include_zpe: bool = True
    frequency_scale: float = 1.0
    frequency_floor_cm1: float | None = None
    anharmonicities_cm1: tuple[float, ...] = ()
    hindered_rotors: tuple[HinderedRotor, ...] = ()
    metadata: Mapping[str, object] = field(default_factory=dict, compare=False, hash=False)
    _mass_amu: float = field(init=False, repr=False, compare=False, hash=False)
    _positive_frequencies_cm1: tuple[float, ...] = field(
        init=False, repr=False, compare=False, hash=False
    )
    _imaginary_frequencies_cm1: tuple[float, ...] = field(
        init=False, repr=False, compare=False, hash=False
    )

    def __post_init__(self) -> None:
        _coerce_str(self.name, "species name")

        if isinstance(self.atoms, (str, bytes, bytearray, Mapping)) or not isinstance(
            self.atoms, Iterable
        ):
            raise ValueError("atoms must be a sequence of Atom objects")
        atoms = tuple(self.atoms)
        if any(not isinstance(atom, Atom) for atom in atoms):
            raise ValueError("atoms must contain only Atom instances")
        object.__setattr__(self, "atoms", atoms)

        energy = _coerce_finite_float(
            self.electronic_energy_kj_mol, f"species {self.name!r} electronic_energy_kj_mol"
        )
        object.__setattr__(self, "electronic_energy_kj_mol", energy)

        freqs = _as_float_tuple(self.frequencies_cm1, f"species {self.name!r} frequencies_cm1")
        object.__setattr__(self, "frequencies_cm1", freqs)

        anharm = _as_float_tuple(
            self.anharmonicities_cm1, f"species {self.name!r} anharmonicities_cm1"
        )
        if any(val < 0.0 for val in anharm):
            raise ValueError("anharmonicities_cm1 values cannot be negative")
        object.__setattr__(self, "anharmonicities_cm1", anharm)

        if isinstance(self.hindered_rotors, (str, bytes, bytearray, Mapping)) or not isinstance(
            self.hindered_rotors, Iterable
        ):
            raise ValueError("hindered_rotors must be a sequence of HinderedRotor objects")
        rotors = tuple(self.hindered_rotors)
        if any(not isinstance(rotor, HinderedRotor) for rotor in rotors):
            raise ValueError("hindered_rotors must contain only HinderedRotor instances")
        object.__setattr__(self, "hindered_rotors", rotors)

        if isinstance(self.electronic_states, (str, bytes, bytearray, Mapping)) or not isinstance(
            self.electronic_states, Iterable
        ):
            raise ValueError("electronic_states must be a sequence of ElectronicState objects")
        states = tuple(self.electronic_states)
        if any(not isinstance(state, ElectronicState) for state in states):
            raise ValueError("electronic_states must contain only ElectronicState instances")
        if not states:
            states = (ElectronicState(),)
        object.__setattr__(self, "electronic_states", states)

        sym = _coerce_int(self.symmetry_number, "symmetry_number")
        if sym <= 0:
            raise ValueError("symmetry_number must be positive")
        object.__setattr__(self, "symmetry_number", sym)

        include_zpe = _coerce_bool(self.include_zpe, "include_zpe")
        object.__setattr__(self, "include_zpe", include_zpe)

        scale = _coerce_finite_float(self.frequency_scale, "frequency_scale")
        if scale <= 0.0:
            raise ValueError("frequency_scale must be positive")
        object.__setattr__(self, "frequency_scale", scale)

        floor: float | None = None
        if self.frequency_floor_cm1 is not None:
            floor = _coerce_finite_float(self.frequency_floor_cm1, "frequency_floor_cm1")
            if floor < 0.0:
                raise ValueError("frequency_floor_cm1 cannot be negative")
            object.__setattr__(self, "frequency_floor_cm1", floor)

        rotor_type = _coerce_str(self.rotor_type, "rotor_type").strip().lower()
        if rotor_type not in _VALID_ROTOR_TYPES:
            raise ValueError("rotor_type must be auto, atomic, linear, or nonlinear")
        object.__setattr__(self, "rotor_type", rotor_type)

        if len(atoms) == 1 and rotor_type in {"linear", "nonlinear"}:
            raise ValueError(
                f"single-atom species {self.name!r} cannot have rotor_type = {rotor_type!r}"
            )
        if len(atoms) >= 2 and rotor_type in {"linear", "nonlinear"}:
            x0, y0, z0 = atoms[0].coordinates_angstrom
            if all(
                (a.x_angstrom - x0) ** 2 + (a.y_angstrom - y0) ** 2 + (a.z_angstrom - z0) ** 2
                < 1.0e-16
                for a in atoms[1:]
            ):
                raise ValueError(
                    f"species {self.name!r} with rotor_type = {rotor_type!r} has coincident "
                    "atoms with zero rotational inertia"
                )
        if len(atoms) == 2 and rotor_type == "nonlinear" and self.moments_of_inertia_amu_a2 is None:
            raise ValueError(
                f"diatomic species {self.name!r} cannot have rotor_type = 'nonlinear'"
            )

        moments: tuple[float, ...] | None = None
        if self.moments_of_inertia_amu_a2 is not None:
            moments = _as_float_tuple(
                self.moments_of_inertia_amu_a2, "moments_of_inertia_amu_a2"
            )
            if len(moments) not in {1, 2, 3}:
                raise ValueError("moments_of_inertia_amu_a2 must contain 1, 2, or 3 values")
            if any(moment < 0.0 for moment in moments):
                raise ValueError("moments of inertia cannot be negative")
            if rotor_type == "nonlinear" and (len(moments) != 3 or any(m <= 0.0 for m in moments)):
                raise ValueError(
                    f"nonlinear species {self.name!r} requires 3 positive moments_of_inertia_amu_a2"
                )
            if rotor_type == "linear" and all(m <= 0.0 for m in moments):
                raise ValueError(
                    f"linear species {self.name!r} requires a positive moment of inertia"
                )
            object.__setattr__(self, "moments_of_inertia_amu_a2", moments)

        mass_override: float | None = None
        if self.mass_amu_override is not None:
            mass_override = _coerce_finite_float(self.mass_amu_override, "mass_amu")
            if mass_override <= 0.0:
                raise ValueError("mass_amu must be positive")
            object.__setattr__(self, "mass_amu_override", mass_override)

        if not atoms and mass_override is None:
            raise ValueError(f"species {self.name!r} requires atoms or mass_amu")
        if not atoms and moments is None and rotor_type != "atomic":
            raise ValueError(
                f"species {self.name!r} without atoms requires moments_of_inertia_amu_a2 "
                "or rotor_type = 'atomic'"
            )

        if not isinstance(self.metadata, Mapping):
            raise ValueError("species metadata must be a mapping")

        # Precompute cached derived quantities for zero-allocation O(1) lookup in hot loops.
        resolved_mass = (
            mass_override
            if mass_override is not None
            else sum(atom.mass_amu for atom in atoms)
        )
        pos_scaled = [value * scale for value in freqs if value > 0.0]
        if floor is not None:
            pos_scaled = [max(value, floor) for value in pos_scaled]
        pos_tuple = tuple(pos_scaled)
        imag_tuple = tuple(value * scale for value in freqs if value < 0.0)

        if anharm and len(anharm) > len(pos_tuple):
            raise ValueError(
                f"species {self.name!r} has {len(anharm)} anharmonicities_cm1 values "
                f"for {len(pos_tuple)} positive frequencies"
            )

        object.__setattr__(self, "_mass_amu", resolved_mass)
        object.__setattr__(self, "_positive_frequencies_cm1", pos_tuple)
        object.__setattr__(self, "_imaginary_frequencies_cm1", imag_tuple)

    @property
    def mass_amu(self) -> float:
        return self._mass_amu

    @property
    def imaginary_frequencies_cm1(self) -> tuple[float, ...]:
        return self._imaginary_frequencies_cm1

    @property
    def positive_frequencies_cm1(self) -> tuple[float, ...]:
        return self._positive_frequencies_cm1

    @classmethod
    def from_mapping(
        cls,
        data: Mapping[str, object],
        default_name: str = "species",
    ) -> Species:
        _check_mapping_keys(data, _SPECIES_MAPPING_KEYS, f"species {default_name!r}")
        name = _coerce_str(data.get("name", default_name), "species name")

        mass_convention = _coerce_str(
            data.get("mass_convention", "iupac"), f"species {name!r} mass_convention"
        )
        raw_atoms = _as_sequence(data.get("atoms", ()), f"species {name!r} atoms")
        atoms = tuple(
            Atom.from_mapping(
                _require_item_mapping(item, f"species {name!r} atoms[{idx}]"),
                default_mass_convention=mass_convention,
            )
            for idx, item in enumerate(raw_atoms)
        )

        state_keys_present = [
            key
            for key in ("electronic_states", "electronic_degeneracy", "multiplicity")
            if key in data and data[key] is not None
        ]
        if len(state_keys_present) > 1:
            raise ValueError(
                f"species {name!r} cannot combine {state_keys_present[0]!r} "
                f"and {state_keys_present[1]!r}"
            )
        states: tuple[ElectronicState, ...]
        if "electronic_states" in data and data["electronic_states"] is not None:
            raw_states = _as_sequence(
                data["electronic_states"], f"species {name!r} electronic_states"
            )
            if not raw_states:
                raise ValueError(f"species {name!r} electronic_states cannot be empty")
            states = tuple(
                ElectronicState.from_mapping(
                    _require_item_mapping(item, f"species {name!r} electronic_states[{idx}]")
                )
                for idx, item in enumerate(raw_states)
            )
        else:
            deg_raw = data.get("electronic_degeneracy", data.get("multiplicity", 1))
            states = (
                ElectronicState(
                    degeneracy=_coerce_int(deg_raw, f"species {name!r} electronic_degeneracy"),
                    energy_kj_mol=0.0,
                ),
            )

        if "electronic_energy_kj_mol" in data and "energy_kj_mol" in data:
            raise ValueError(
                f"species {name!r} cannot specify both 'electronic_energy_kj_mol' "
                "and 'energy_kj_mol'"
            )
        raw_energy = data.get("electronic_energy_kj_mol", data.get("energy_kj_mol", 0.0))

        raw_freqs = _as_sequence(
            data.get("frequencies_cm1", ()), f"species {name!r} frequencies_cm1"
        )
        frequencies = [
            _coerce_finite_float(val, f"species {name!r} frequencies_cm1[{idx}]")
            for idx, val in enumerate(raw_freqs)
        ]
        imaginary = data.get("imaginary_frequency_cm1")
        if imaginary is not None:
            imag_value = _coerce_finite_float(
                imaginary, f"species {name!r} imaginary_frequency_cm1"
            )
            if imag_value == 0.0:
                raise ValueError(f"species {name!r} imaginary_frequency_cm1 must be nonzero")
            frequencies.append(-abs(imag_value))

        raw_rotors = _as_sequence(
            data.get("hindered_rotors", ()), f"species {name!r} hindered_rotors"
        )
        rotors = tuple(
            HinderedRotor.from_mapping(
                _require_item_mapping(item, f"species {name!r} hindered_rotors[{idx}]")
            )
            for idx, item in enumerate(raw_rotors)
        )

        moments_val: tuple[float, ...] | None = None
        if data.get("moments_of_inertia_amu_a2") is not None:
            raw_moments = _as_sequence(
                data["moments_of_inertia_amu_a2"],
                f"species {name!r} moments_of_inertia_amu_a2",
            )
            moments_val = tuple(
                _coerce_finite_float(val, f"species {name!r} moments_of_inertia_amu_a2[{idx}]")
                for idx, val in enumerate(raw_moments)
            )

        raw_anharm = _as_sequence(
            data.get("anharmonicities_cm1", ()), f"species {name!r} anharmonicities_cm1"
        )
        anharm_val = tuple(
            _coerce_finite_float(val, f"species {name!r} anharmonicities_cm1[{idx}]")
            for idx, val in enumerate(raw_anharm)
        )

        raw_metadata = data.get("metadata", {})
        if not isinstance(raw_metadata, Mapping):
            raise ValueError(f"species {name!r} metadata must be a mapping/table")

        return cls(
            name=name,
            atoms=atoms,
            mass_amu_override=(
                _coerce_finite_float(data["mass_amu"], f"species {name!r} mass_amu")
                if data.get("mass_amu") is not None
                else None
            ),
            electronic_energy_kj_mol=_coerce_finite_float(
                raw_energy, f"species {name!r} electronic_energy_kj_mol"
            ),
            frequencies_cm1=tuple(frequencies),
            symmetry_number=_coerce_int(
                data.get("symmetry_number", 1), f"species {name!r} symmetry_number"
            ),
            electronic_states=states,
            moments_of_inertia_amu_a2=moments_val,
            rotor_type=_coerce_str(
                data.get("rotor_type", "auto"), f"species {name!r} rotor_type"
            ).lower(),
            include_zpe=_coerce_bool(
                data.get("include_zpe", True), f"species {name!r} include_zpe"
            ),
            frequency_scale=_coerce_finite_float(
                data.get("frequency_scale", 1.0), f"species {name!r} frequency_scale"
            ),
            frequency_floor_cm1=(
                _coerce_finite_float(
                    data["frequency_floor_cm1"], f"species {name!r} frequency_floor_cm1"
                )
                if data.get("frequency_floor_cm1") is not None
                else None
            ),
            anharmonicities_cm1=anharm_val,
            hindered_rotors=rotors,
            metadata=dict(raw_metadata),
        )


def _require_item_mapping(value: object, context: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{context} must be a mapping/table, got {type(value).__name__}")
    return value


@dataclass(frozen=True, slots=True)
class PathPoint:
    """A generalized transition state located at reaction coordinate ``s``."""

    coordinate: float
    dividing_surface: Species
    effective_mass_amu: float | None = None
    curvatures_bohr_inv: tuple[float, ...] = ()

    def __post_init__(self) -> None:
        coord = _coerce_finite_float(self.coordinate, "path point coordinate")
        object.__setattr__(self, "coordinate", coord)
        if not isinstance(self.dividing_surface, Species):
            raise ValueError("dividing_surface must be a Species instance")
        if self.effective_mass_amu is not None:
            eff_mass = _coerce_finite_float(self.effective_mass_amu, "effective_mass_amu")
            if eff_mass <= 0.0:
                raise ValueError("effective_mass_amu must be positive")
            object.__setattr__(self, "effective_mass_amu", eff_mass)
        object.__setattr__(
            self,
            "curvatures_bohr_inv",
            _as_float_tuple(self.curvatures_bohr_inv, "curvatures_bohr_inv"),
        )

    @classmethod
    def from_mapping(cls, data: Mapping[str, object], index: int) -> PathPoint:
        _check_mapping_keys(data, _PATH_POINT_MAPPING_KEYS, f"path.points[{index}]")
        if "coordinate" not in data or data["coordinate"] is None:
            raise ValueError(f"path.points[{index}] requires 'coordinate'")
        species_data = {k: v for k, v in data.items() if k not in _PATH_POINT_ONLY_KEYS}
        raw_curvatures = _as_sequence(
            data.get("curvatures_bohr_inv", ()),
            f"path.points[{index}] curvatures_bohr_inv",
        )
        return cls(
            coordinate=_coerce_finite_float(
                data["coordinate"], f"path.points[{index}] coordinate"
            ),
            dividing_surface=Species.from_mapping(species_data, default_name=f"path-{index}"),
            effective_mass_amu=(
                _coerce_finite_float(
                    data["effective_mass_amu"], f"path.points[{index}] effective_mass_amu"
                )
                if data.get("effective_mass_amu") is not None
                else None
            ),
            curvatures_bohr_inv=tuple(
                _coerce_finite_float(val, f"path.points[{index}] curvatures_bohr_inv[{c_idx}]")
                for c_idx, val in enumerate(raw_curvatures)
            ),
        )


@dataclass(frozen=True, slots=True)
class ReactionPath:
    """Ordered reaction-path dividing surfaces."""

    points: tuple[PathPoint, ...]
    coordinate_unit: str = "angstrom"
    reduced_mass_amu: float = 1.0

    def __post_init__(self) -> None:
        if isinstance(self.points, (str, bytes, bytearray, Mapping)) or not isinstance(
            self.points, Iterable
        ):
            raise ValueError("reaction-path points must be a sequence of PathPoint objects")
        raw_points = tuple(self.points)
        if any(not isinstance(pt, PathPoint) for pt in raw_points):
            raise ValueError("reaction-path points must contain only PathPoint instances")
        if len(raw_points) < 3:
            raise ValueError("a CVT reaction path requires at least three points")
        points = tuple(sorted(raw_points, key=lambda item: item.coordinate))
        coordinates = [point.coordinate for point in points]
        if len(set(coordinates)) != len(coordinates):
            raise ValueError("reaction-path coordinates must be unique")

        atom_counts = {
            len(pt.dividing_surface.atoms) for pt in points if pt.dividing_surface.atoms
        }
        if len(atom_counts) > 1:
            raise ValueError(
                "all reaction-path points with explicit geometries must have matching atom counts"
            )

        unit = _coerce_str(self.coordinate_unit, "coordinate_unit").strip().lower()
        if unit not in _VALID_COORDINATE_UNITS:
            raise ValueError("coordinate_unit must be angstrom, bohr, or dimensionless")

        reduced_mass = _coerce_finite_float(self.reduced_mass_amu, "reduced_mass_amu")
        if reduced_mass <= 0.0:
            raise ValueError("reduced_mass_amu must be positive")

        object.__setattr__(self, "points", points)
        object.__setattr__(self, "coordinate_unit", unit)
        object.__setattr__(self, "reduced_mass_amu", reduced_mass)


@dataclass(frozen=True, slots=True)
class TunnelingProfile:
    """One-dimensional barrier profile for WKB/ZCT/SCT-style transmission."""

    coordinates_angstrom: tuple[float, ...]
    energies_kj_mol: tuple[float, ...]
    reduced_mass_amu: float
    energy_grid_points: int = 400
    effective_masses_amu: tuple[float, ...] | None = None

    def __post_init__(self) -> None:
        coordinates = _as_float_tuple(self.coordinates_angstrom, "coordinates_angstrom")
        energies = _as_float_tuple(self.energies_kj_mol, "energies_kj_mol")
        if len(coordinates) != len(energies) or len(coordinates) < 3:
            raise ValueError("tunneling profile requires matching arrays with at least 3 points")
        if any(b <= a for a, b in zip(coordinates, coordinates[1:], strict=False)):
            raise ValueError("tunneling coordinates must be strictly increasing")
        reduced_mass = _coerce_finite_float(self.reduced_mass_amu, "reduced_mass_amu")
        if reduced_mass <= 0.0:
            raise ValueError("reduced_mass_amu must be positive")
        grid_points = _coerce_int(self.energy_grid_points, "energy_grid_points")
        if grid_points < 20:
            raise ValueError("energy_grid_points must be at least 20")
        if self.effective_masses_amu is not None:
            eff_masses = _as_float_tuple(self.effective_masses_amu, "effective_masses_amu")
            if len(eff_masses) != len(coordinates):
                raise ValueError("effective_masses_amu must match coordinates_angstrom length")
            if any(m <= 0.0 for m in eff_masses):
                raise ValueError("effective_masses_amu values must be positive")
            object.__setattr__(self, "effective_masses_amu", eff_masses)
        object.__setattr__(self, "coordinates_angstrom", coordinates)
        object.__setattr__(self, "energies_kj_mol", energies)
        object.__setattr__(self, "reduced_mass_amu", reduced_mass)
        object.__setattr__(self, "energy_grid_points", grid_points)

    @classmethod
    def from_mapping(cls, data: Mapping[str, object]) -> TunnelingProfile:
        _check_mapping_keys(data, _TUNNELING_PROFILE_MAPPING_KEYS, "tunneling.profile")
        for req in ("coordinates_angstrom", "energies_kj_mol", "reduced_mass_amu"):
            if req not in data or data[req] is None:
                raise ValueError(f"tunneling.profile requires {req!r}")
        raw_coords = _as_sequence(
            data["coordinates_angstrom"], "tunneling.profile coordinates_angstrom"
        )
        raw_energies = _as_sequence(
            data["energies_kj_mol"], "tunneling.profile energies_kj_mol"
        )
        eff_masses_val: tuple[float, ...] | None = None
        if data.get("effective_masses_amu") is not None:
            raw_eff = _as_sequence(
                data["effective_masses_amu"], "tunneling.profile effective_masses_amu"
            )
            eff_masses_val = tuple(
                _coerce_finite_float(val, f"effective_masses_amu[{idx}]")
                for idx, val in enumerate(raw_eff)
            )
        return cls(
            coordinates_angstrom=tuple(
                _coerce_finite_float(val, f"coordinates_angstrom[{idx}]")
                for idx, val in enumerate(raw_coords)
            ),
            energies_kj_mol=tuple(
                _coerce_finite_float(val, f"energies_kj_mol[{idx}]")
                for idx, val in enumerate(raw_energies)
            ),
            reduced_mass_amu=_coerce_finite_float(
                data["reduced_mass_amu"], "reduced_mass_amu"
            ),
            energy_grid_points=_coerce_int(
                data.get("energy_grid_points", 400), "energy_grid_points"
            ),
            effective_masses_amu=eff_masses_val,
        )


@dataclass(frozen=True, slots=True)
class Reaction:
    """A gas-phase reaction and its transition-state model."""

    reactants: tuple[Species, ...]
    transition_state: Species
    products: tuple[Species, ...] = ()
    path: ReactionPath | None = None
    standard_pressure_pa: float = DEFAULT_STANDARD_PRESSURE_PA

    def __post_init__(self) -> None:
        if isinstance(self.reactants, (str, bytes, bytearray, Mapping, Species)) or not isinstance(
            self.reactants, Iterable
        ):
            raise ValueError("reactants must be a sequence of Species objects")
        if isinstance(self.products, (str, bytes, bytearray, Mapping, Species)) or not isinstance(
            self.products, Iterable
        ):
            raise ValueError("products must be a sequence of Species objects")
        reactants = tuple(self.reactants)
        products = tuple(self.products)
        if not reactants:
            raise ValueError("reaction requires at least one reactant")
        if any(not isinstance(sp, Species) for sp in reactants):
            raise ValueError("reactants must contain only Species instances")
        if any(not isinstance(sp, Species) for sp in products):
            raise ValueError("products must contain only Species instances")
        if len(reactants) > 2:
            raise NotImplementedError("the current public API supports uni- and bimolecular rates")
        if not isinstance(self.transition_state, Species):
            raise ValueError("transition_state must be a Species instance")
        if self.path is not None and not isinstance(self.path, ReactionPath):
            raise ValueError("path must be a ReactionPath instance or None")

        pressure = _coerce_finite_float(self.standard_pressure_pa, "standard_pressure_pa")
        if pressure <= 0.0:
            raise ValueError("standard pressure must be positive")
        if len(self.transition_state.imaginary_frequencies_cm1) > 1:
            raise ValueError("transition state may contain at most one imaginary frequency")

        ts_atoms = self.transition_state.atoms
        if ts_atoms:
            if all(r.atoms for r in reactants):
                n_react_atoms = sum(len(r.atoms) for r in reactants)
                if n_react_atoms != len(ts_atoms):
                    raise ValueError(
                        f"total reactant atom count ({n_react_atoms}) must match "
                        f"transition_state atom count ({len(ts_atoms)})"
                    )
            if products and all(p.atoms for p in products):
                n_prod_atoms = sum(len(p.atoms) for p in products)
                if n_prod_atoms != len(ts_atoms):
                    raise ValueError(
                        f"total product atom count ({n_prod_atoms}) must match "
                        f"transition_state atom count ({len(ts_atoms)})"
                    )
            if self.path is not None:
                for pt in self.path.points:
                    if pt.dividing_surface.atoms and len(pt.dividing_surface.atoms) != len(
                        ts_atoms
                    ):
                        raise ValueError(
                            f"reaction-path point {pt.dividing_surface.name!r} atom count "
                            f"({len(pt.dividing_surface.atoms)}) must match "
                            f"transition_state atom count ({len(ts_atoms)})"
                        )

        object.__setattr__(self, "reactants", reactants)
        object.__setattr__(self, "products", products)
        object.__setattr__(self, "standard_pressure_pa", pressure)

    @property
    def molecularity(self) -> int:
        return len(self.reactants)


@dataclass(frozen=True, slots=True)
class CalculationOptions:
    """Runtime choices independent of molecular data."""

    temperatures_k: tuple[float, ...]
    method: str = "tst"
    tunneling: str = "none"
    output_rate_unit: str = "auto"
    tunneling_profile: TunnelingProfile | None = None

    def __post_init__(self) -> None:
        temperatures = _as_float_tuple(self.temperatures_k, "temperatures_k")
        if not temperatures or any(value <= 0.0 for value in temperatures):
            raise ValueError("temperatures must contain positive values")
        method = _coerce_str(self.method, "method").strip().lower()
        tunneling = _coerce_str(self.tunneling, "tunneling").strip().lower()
        if method not in _SUPPORTED_METHODS:
            raise ValueError(f"method must be one of {sorted(_SUPPORTED_METHODS)}")
        if tunneling not in _SUPPORTED_TUNNELING:
            raise ValueError(f"tunneling must be one of {sorted(_SUPPORTED_TUNNELING)}")

        raw_unit = _coerce_str(self.output_rate_unit, "output_rate_unit").strip()
        normalized_unit_key = " ".join(
            raw_unit.lower()
            .replace("³", "^3")
            .replace("⁶", "^6")
            .replace("⁻", "-")
            .replace("¹", "1")
            .replace("²", "2")
            .replace("·", " ")
            .split()
        )
        if normalized_unit_key not in _SUPPORTED_RATE_UNIT_ALIASES:
            raise ValueError(f"unsupported output_rate_unit {self.output_rate_unit!r}")

        if self.tunneling_profile is not None and not isinstance(
            self.tunneling_profile, TunnelingProfile
        ):
            raise ValueError("tunneling_profile must be a TunnelingProfile instance or None")
        if tunneling == "wkb" and self.tunneling_profile is None:
            raise ValueError("wkb tunneling requires a tunneling profile")

        object.__setattr__(self, "temperatures_k", temperatures)
        object.__setattr__(self, "method", method)
        object.__setattr__(self, "tunneling", tunneling)
        object.__setattr__(self, "output_rate_unit", raw_unit)
