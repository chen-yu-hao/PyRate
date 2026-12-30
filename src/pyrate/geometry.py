"""Geometry utilities for rigid-rotor partition functions."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from .models import Atom, Species

FloatArray = npt.NDArray[np.float64]

_ZERO_MOMENT_AMU_A2 = 1.0e-12


@dataclass(frozen=True, slots=True)
class RotorGeometry:
    """Principal moments and the inferred rotor class."""

    rotor_type: str
    moments_amu_a2: tuple[float, float, float]


def _validated_masses_and_coordinates(atoms: Sequence[Atom]) -> tuple[FloatArray, FloatArray]:
    if not atoms:
        raise ValueError("at least one atom is required")
    masses = np.asarray([atom.mass_amu for atom in atoms], dtype=np.float64)
    if masses.ndim != 1 or np.any(~np.isfinite(masses)) or np.any(masses <= 0.0):
        raise ValueError("all atom masses must be finite and positive")
    coordinates = np.asarray([atom.coordinates_angstrom for atom in atoms], dtype=np.float64)
    if coordinates.shape != (len(atoms), 3) or np.any(~np.isfinite(coordinates)):
        raise ValueError("all atom coordinates must be finite 3D vectors")
    return masses, coordinates


def center_of_mass_angstrom(atoms: Sequence[Atom]) -> FloatArray:
    """Return the Cartesian center of mass in ångström."""

    masses, coordinates = _validated_masses_and_coordinates(atoms)
    total_mass = float(np.sum(masses))
    return np.asarray(np.sum(coordinates * masses[:, None], axis=0) / total_mass, dtype=np.float64)


def inertia_tensor_amu_a2(atoms: Sequence[Atom]) -> FloatArray:
    """Return the symmetric center-of-mass inertia tensor in amu Å²."""

    masses, coordinates = _validated_masses_and_coordinates(atoms)
    total_mass = float(np.sum(masses))
    center = np.sum(coordinates * masses[:, None], axis=0) / total_mass
    rel = coordinates - center[None, :]
    r2_sum = float(np.sum(masses * np.sum(rel * rel, axis=1)))
    tensor = r2_sum * np.eye(3, dtype=np.float64) - (rel.T @ (masses[:, None] * rel))
    return np.asarray(0.5 * (tensor + tensor.T), dtype=np.float64)


def principal_moments_amu_a2(atoms: Sequence[Atom]) -> tuple[float, float, float]:
    """Return sorted non-negative principal moments of inertia ``(I_a, I_b, I_c)`` in amu Å²."""

    values = np.linalg.eigvalsh(inertia_tensor_amu_a2(atoms))
    max_abs = float(np.max(np.abs(values)))
    cutoff = max(_ZERO_MOMENT_AMU_A2, 100.0 * float(np.finfo(np.float64).eps) * max_abs)
    cleaned = np.where(np.abs(values) < cutoff, 0.0, values)
    cleaned = np.maximum(cleaned, 0.0)
    ordered = np.sort(cleaned)
    return (float(ordered[0]), float(ordered[1]), float(ordered[2]))


def classify_rotor(
    moments_amu_a2: tuple[float, float, float], atom_count: int, tolerance: float = 1.0e-7
) -> str:
    """Classify a species as ``'atomic'``, ``'linear'``, or ``'nonlinear'``."""

    if not math.isfinite(tolerance) or tolerance < 0.0:
        raise ValueError("tolerance must be finite and non-negative")
    if len(moments_amu_a2) != 3 or any(
        not math.isfinite(m) or m < 0.0 for m in moments_amu_a2
    ):
        raise ValueError("moments_amu_a2 must contain three non-negative finite values")
    if atom_count <= 1:
        return "atomic"
    smallest, middle, largest = sorted(float(m) for m in moments_amu_a2)
    if largest <= _ZERO_MOMENT_AMU_A2:
        return "atomic"
    if middle / largest <= tolerance:
        raise ValueError(
            "unphysical principal moments: two moments vanish while one is positive"
        )
    if smallest / largest <= tolerance:
        return "linear"
    return "nonlinear"


def rotor_geometry(species: Species) -> RotorGeometry:
    """Resolve principal moments of inertia and rotor classification for ``species``."""

    if species.moments_of_inertia_amu_a2 is None:
        if species.rotor_type == "atomic" and not species.atoms:
            moments = (0.0, 0.0, 0.0)
        else:
            moments = principal_moments_amu_a2(species.atoms)
    else:
        if any(
            not math.isfinite(m) or m < 0.0 for m in species.moments_of_inertia_amu_a2
        ):
            raise ValueError("moments of inertia must be finite and non-negative")
        supplied = sorted(float(m) for m in species.moments_of_inertia_amu_a2)
        if len(supplied) == 1:
            moments = (0.0, supplied[0], supplied[0])
        elif len(supplied) == 2:
            if supplied[0] == 0.0 and supplied[1] > 0.0:
                moments = (0.0, supplied[1], supplied[1])
            else:
                moments = (0.0, supplied[0], supplied[1])
        else:
            moments = (supplied[0], supplied[1], supplied[2])

    rotor_type = species.rotor_type
    if rotor_type == "auto":
        inferred_atom_count = len(species.atoms)
        if inferred_atom_count == 0 and any(moment > _ZERO_MOMENT_AMU_A2 for moment in moments):
            inferred_atom_count = 2
        rotor_type = classify_rotor(moments, inferred_atom_count)
    return RotorGeometry(rotor_type=rotor_type, moments_amu_a2=moments)
