"""PEP 484 type stubs for the compiled C++17 extension module ``pyrate._kernels``."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Any, TypeAlias, overload

import numpy as np

_Float64Array: TypeAlias = np.ndarray[Any, np.dtype[np.float64]]
_KernelIterable: TypeAlias = Iterable[float] | _Float64Array
_KernelSequence: TypeAlias = Sequence[float] | _Float64Array

def harmonic_log_partition(
    frequencies_cm1: _KernelIterable,
    temperature: float,
    /,
) -> float: ...
def wigner_kappa(
    imaginary_frequency_cm1: float,
    temperature: float,
    /,
) -> float: ...
def refine_maximum(
    x: _KernelSequence,
    y: _KernelSequence,
    /,
) -> tuple[float, float, int, int]: ...
def wkb_exponent(
    coordinates_m: _KernelSequence,
    potentials_j: _KernelSequence,
    energy_j: float,
    reduced_mass_kg: float,
    /,
) -> float: ...
def wkb_exponent_profile(
    coordinates_m: _KernelSequence,
    potentials_j: _KernelSequence,
    energy_j: float,
    effective_masses_kg: _KernelSequence,
    /,
) -> float: ...
def thermal_wkb_kappa(
    coordinates_m: _KernelSequence,
    potentials_j: _KernelSequence,
    temperature: float,
    reduced_mass_kg: float,
    energy_grid_points: int = 400,
    /,
) -> float: ...
def thermal_wkb_profile_kappa(
    coordinates_m: _KernelSequence,
    potentials_j: _KernelSequence,
    temperature: float,
    effective_masses_kg: _KernelSequence,
    energy_grid_points: int = 400,
    /,
) -> float: ...
def eckart_transmission(
    energy_j: float,
    barrier_forward_j: float,
    barrier_reverse_j: float,
    imaginary_frequency_cm1: float,
    /,
) -> float: ...
def thermal_eckart_kappa(
    barrier_forward_j: float,
    barrier_reverse_j: float,
    imaginary_frequency_cm1: float,
    temperature: float,
    energy_grid_points: int = 400,
    /,
) -> float: ...
@overload
def beyer_swinehart(
    frequencies_cm1: _KernelIterable,
    grain_cm1: float,
    grain_count: int,
    /,
) -> list[float]: ...
@overload
def beyer_swinehart(
    frequencies_cm1: _KernelIterable,
    grain_cm1: float,
    grain_count: int,
    out: _Float64Array,
    /,
) -> _Float64Array: ...
def native_version() -> str: ...
