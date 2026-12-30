"""Stable Python interface to optional C++ numerical kernels.

The package remains usable from a source checkout when the extension has not
been built.  Production installations compile :mod:`pyrate._kernels`; the
fallbacks below deliberately mirror the native algorithms for reproducibility.
"""

from __future__ import annotations

import math
import operator
import os
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any, Protocol, TypeAlias, overload

import numpy as np

from .constants import BOLTZMANN_J_K, HBAR_J_S, LIGHT_SPEED_M_S, PLANCK_J_S

Float64Array: TypeAlias = np.ndarray[Any, np.dtype[np.float64]]
RealArrayLike: TypeAlias = (
    Sequence[float]
    | np.ndarray[Any, np.dtype[np.floating[Any]]]
    | np.ndarray[Any, np.dtype[np.integer[Any]]]
)
RealIterableLike: TypeAlias = (
    Iterable[float]
    | np.ndarray[Any, np.dtype[np.floating[Any]]]
    | np.ndarray[Any, np.dtype[np.integer[Any]]]
)

_LN2 = 0.693147180559945309417232121458176568
_MIN_ENERGY_GRID_POINTS = 20
_MAX_ENERGY_GRID_POINTS = 10_000_000
_MAX_BEYER_SWINEHART_GRAINS = 100_000_000


class _KernelsModule(Protocol):
    def harmonic_log_partition(
        self, frequencies_cm1: Iterable[float] | Float64Array, temperature: float, /
    ) -> float: ...
    def wigner_kappa(
        self, imaginary_frequency_cm1: float, temperature: float, /
    ) -> float: ...
    def refine_maximum(
        self, x: Sequence[float] | Float64Array, y: Sequence[float] | Float64Array, /
    ) -> tuple[float, float, int, int]: ...
    def wkb_exponent(
        self,
        coordinates_m: Sequence[float] | Float64Array,
        potentials_j: Sequence[float] | Float64Array,
        energy_j: float,
        reduced_mass_kg: float,
        /,
    ) -> float: ...
    def wkb_exponent_profile(
        self,
        coordinates_m: Sequence[float] | Float64Array,
        potentials_j: Sequence[float] | Float64Array,
        energy_j: float,
        effective_masses_kg: Sequence[float] | Float64Array,
        /,
    ) -> float: ...
    def thermal_wkb_kappa(
        self,
        coordinates_m: Sequence[float] | Float64Array,
        potentials_j: Sequence[float] | Float64Array,
        temperature: float,
        reduced_mass_kg: float,
        energy_grid_points: int = 400,
        /,
    ) -> float: ...
    def thermal_wkb_profile_kappa(
        self,
        coordinates_m: Sequence[float] | Float64Array,
        potentials_j: Sequence[float] | Float64Array,
        temperature: float,
        effective_masses_kg: Sequence[float] | Float64Array,
        energy_grid_points: int = 400,
        /,
    ) -> float: ...
    def eckart_transmission(
        self,
        energy_j: float,
        barrier_forward_j: float,
        barrier_reverse_j: float,
        imaginary_frequency_cm1: float,
        /,
    ) -> float: ...
    def thermal_eckart_kappa(
        self,
        barrier_forward_j: float,
        barrier_reverse_j: float,
        imaginary_frequency_cm1: float,
        temperature: float,
        energy_grid_points: int = 400,
        /,
    ) -> float: ...
    @overload
    def beyer_swinehart(
        self,
        frequencies_cm1: Iterable[float] | Float64Array,
        grain_cm1: float,
        grain_count: int,
        /,
    ) -> list[float]: ...
    @overload
    def beyer_swinehart(
        self,
        frequencies_cm1: Iterable[float] | Float64Array,
        grain_cm1: float,
        grain_count: int,
        out: Float64Array,
        /,
    ) -> Float64Array: ...
    def native_version(self) -> str: ...


_DISABLE_NATIVE = os.environ.get("PYRATE_DISABLE_NATIVE", "").strip().lower() in {
    "1",
    "true",
    "yes",
    "on",
}
_cpp: _KernelsModule | None = None

if not _DISABLE_NATIVE:
    try:
        from . import _kernels as _loaded_cpp

        _cpp = _loaded_cpp
    except ImportError:  # pragma: no cover - exercised explicitly through fallback tests
        _cpp = None

HAS_NATIVE: bool = _cpp is not None


@dataclass(frozen=True, slots=True)
class RefinedMaximum:
    coordinate: float
    value: float
    sample_index: int
    fit_points: int


def backend_info() -> dict[str, str | bool]:
    return {
        "native": _cpp is not None,
        "backend": "cpp" if _cpp is not None else "python",
        "version": _cpp.native_version() if _cpp is not None else "python-fallback-0.2",
    }


def _require_finite_float(value: float, name: str) -> float:
    if isinstance(value, (bool, str, bytes, bytearray)):
        raise TypeError(f"{name} must be a real number")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def _require_grid_points(energy_grid_points: int) -> int:
    if isinstance(energy_grid_points, bool):
        raise TypeError("energy_grid_points must be an integer")
    points = operator.index(energy_grid_points)
    if points < _MIN_ENERGY_GRID_POINTS or points > _MAX_ENERGY_GRID_POINTS:
        raise ValueError("energy_grid_points must be between 20 and 10000000")
    return points


def _prepare_native_sequence(
    values: RealArrayLike, name: str
) -> Sequence[float] | Float64Array:
    if isinstance(values, (str, bytes, bytearray)):
        raise TypeError(f"{name} must be a 1-D sequence of real numbers")
    if isinstance(values, np.ndarray):
        if values.dtype.kind not in {"f", "i", "u"}:
            raise TypeError(f"{name} must have a real numeric dtype, got {values.dtype}")
        if values.ndim != 1:
            raise ValueError(f"{name} must be one-dimensional")
        return np.asarray(values, dtype=np.float64)
    if isinstance(values, memoryview):
        if values.format in {"B", "b", "c"} and isinstance(values.obj, (bytes, bytearray)):
            raise TypeError(f"{name} must have a real numeric dtype")
        arr = np.asarray(values)
        if arr.dtype.kind not in {"f", "i", "u"}:
            raise TypeError(f"{name} must have a real numeric dtype")
        if arr.ndim != 1:
            raise ValueError(f"{name} must be one-dimensional")
        return np.asarray(arr, dtype=np.float64)
    if hasattr(values, "__buffer__"):
        arr = np.asarray(values)
        if arr.dtype.kind not in {"f", "i", "u"}:
            raise TypeError(f"{name} must have a real numeric dtype")
        if arr.ndim != 1:
            raise ValueError(f"{name} must be one-dimensional")
        return np.asarray(arr, dtype=np.float64)
    return values


def _prepare_native_iterable(
    values: RealIterableLike, name: str
) -> Iterable[float] | Float64Array:
    if isinstance(values, (str, bytes, bytearray)):
        raise TypeError(f"{name} must be a 1-D iterable of real numbers")
    if isinstance(values, np.ndarray):
        if values.dtype.kind not in {"f", "i", "u"}:
            raise TypeError(f"{name} must have a real numeric dtype, got {values.dtype}")
        if values.ndim != 1:
            raise ValueError(f"{name} must be one-dimensional")
        return np.asarray(values, dtype=np.float64)
    if isinstance(values, memoryview):
        if values.format in {"B", "b", "c"} and isinstance(values.obj, (bytes, bytearray)):
            raise TypeError(f"{name} must have a real numeric dtype")
        arr = np.asarray(values)
        if arr.dtype.kind not in {"f", "i", "u"}:
            raise TypeError(f"{name} must have a real numeric dtype")
        if arr.ndim != 1:
            raise ValueError(f"{name} must be one-dimensional")
        return np.asarray(arr, dtype=np.float64)
    if hasattr(values, "__buffer__"):
        arr = np.asarray(values)
        if arr.dtype.kind not in {"f", "i", "u"}:
            raise TypeError(f"{name} must have a real numeric dtype")
        if arr.ndim != 1:
            raise ValueError(f"{name} must be one-dimensional")
        return np.asarray(arr, dtype=np.float64)
    return values


def _to_1d_float64(values: RealIterableLike, name: str) -> Float64Array:
    if isinstance(values, (str, bytes, bytearray)):
        raise TypeError(f"{name} must be a 1-D sequence of real numbers")
    if isinstance(values, np.ndarray):
        if values.dtype.kind not in {"f", "i", "u"}:
            raise TypeError(f"{name} must have a real numeric dtype, got {values.dtype}")
        if values.ndim != 1:
            raise ValueError(f"{name} must be one-dimensional")
        arr = np.asarray(values, dtype=np.float64)
        if not bool(np.all(np.isfinite(arr))):
            raise ValueError(f"{name} must contain only finite real numbers")
        return arr
    if isinstance(values, memoryview):
        if values.format in {"B", "b", "c"} and isinstance(values.obj, (bytes, bytearray)):
            raise TypeError(f"{name} must have a real numeric dtype")
        raw = np.asarray(values)
        if raw.dtype.kind not in {"f", "i", "u"}:
            raise TypeError(f"{name} must have a real numeric dtype")
        if raw.ndim != 1:
            raise ValueError(f"{name} must be one-dimensional")
        arr = np.asarray(raw, dtype=np.float64)
        if not bool(np.all(np.isfinite(arr))):
            raise ValueError(f"{name} must contain only finite real numbers")
        return arr
    if hasattr(values, "__buffer__"):
        raw = np.asarray(values)
        if raw.dtype.kind not in {"f", "i", "u"}:
            raise TypeError(f"{name} must have a real numeric dtype")
        if raw.ndim != 1:
            raise ValueError(f"{name} must be one-dimensional")
        arr = np.asarray(raw, dtype=np.float64)
        if not bool(np.all(np.isfinite(arr))):
            raise ValueError(f"{name} must contain only finite real numbers")
        return arr

    items: list[float] = []
    for item in values:
        if isinstance(item, (bool, str, bytes, bytearray, list, tuple)):
            raise TypeError(f"{name} must contain only real numbers")
        if isinstance(item, np.ndarray):
            if item.dtype.kind not in {"f", "i", "u"}:
                raise TypeError(f"{name} must contain only real numbers")
            if item.ndim != 0:
                raise ValueError(f"{name} must be one-dimensional")
        elif hasattr(item, "__buffer__") and not isinstance(item, np.generic):
            item_arr = np.asarray(item)
            if item_arr.ndim != 0:
                raise ValueError(f"{name} must be one-dimensional")
        try:
            numeric = float(item)
        except (TypeError, ValueError) as exc:
            raise TypeError(f"{name} must contain only real numbers") from exc
        if not math.isfinite(numeric):
            raise ValueError(f"{name} must contain only finite real numbers")
        items.append(numeric)
    return np.asarray(items, dtype=np.float64)


def _require_strictly_increasing(values: Float64Array, name: str) -> None:
    if values.size > 1 and not bool(np.all(np.diff(values) > 0.0)):
        raise ValueError(f"{name} must be strictly increasing")


def _safe_exp_scalar(exponent: float) -> float:
    if exponent < -745.0:
        return 0.0
    if exponent > 709.0:
        return math.inf
    return math.exp(exponent)


def _safe_exp_array(exponents: Float64Array) -> Float64Array:
    result = np.zeros_like(exponents, dtype=np.float64)
    pos_inf = exponents > 709.0
    if bool(np.any(pos_inf)):
        result[pos_inf] = np.inf
    in_range = (exponents >= -745.0) & (~pos_inf)
    if bool(np.any(in_range)):
        result[in_range] = np.exp(exponents[in_range])
    return result


def harmonic_log_partition(frequencies_cm1: RealIterableLike, temperature_k: float) -> float:
    temp = _require_finite_float(temperature_k, "temperature_k")
    if temp <= 0.0:
        raise ValueError("temperature must be positive")
    if _cpp is not None:
        return float(
            _cpp.harmonic_log_partition(
                _prepare_native_iterable(frequencies_cm1, "frequencies_cm1"), temp
            )
        )

    freqs = _to_1d_float64(frequencies_cm1, "frequencies_cm1")
    pos = freqs[freqs > 0.0]
    if pos.size == 0:
        return 0.0
    hc100_over_kb = (PLANCK_J_S * LIGHT_SPEED_M_S * 100.0) / BOLTZMANN_J_K
    theta_over_t = (hc100_over_kb * pos) / temp
    terms = np.empty_like(theta_over_t)
    zero_mask = theta_over_t <= 0.0
    small_mask = (~zero_mask) & (theta_over_t <= _LN2)
    large_mask = theta_over_t > _LN2
    if bool(np.any(zero_mask)):
        terms[zero_mask] = -(
            math.log(hc100_over_kb) + np.log(pos[zero_mask]) - math.log(temp)
        )
    if bool(np.any(small_mask)):
        terms[small_mask] = -np.log(-np.expm1(-theta_over_t[small_mask]))
    if bool(np.any(large_mask)):
        terms[large_mask] = -np.log1p(-np.exp(-theta_over_t[large_mask]))
    return float(np.sum(terms))


def wigner_kappa(imaginary_frequency_cm1: float, temperature_k: float) -> float:
    freq = _require_finite_float(imaginary_frequency_cm1, "imaginary_frequency_cm1")
    temp = _require_finite_float(temperature_k, "temperature_k")
    if temp <= 0.0:
        raise ValueError("temperature must be positive")
    if _cpp is not None:
        return float(_cpp.wigner_kappa(freq, temp))
    ratio = (
        PLANCK_J_S
        * LIGHT_SPEED_M_S
        * 100.0
        * abs(freq)
        / (BOLTZMANN_J_K * temp)
    )
    return 1.0 + (ratio * ratio) / 24.0


def _solve_small_linear_system(
    matrix: list[list[float]], rhs: list[float]
) -> list[float] | None:
    n = len(rhs)
    for pivot in range(n):
        best = pivot
        for row in range(pivot + 1, n):
            if abs(matrix[row][pivot]) > abs(matrix[best][pivot]):
                best = row
        if abs(matrix[best][pivot]) < 1.0e-14:
            return None
        if best != pivot:
            matrix[best], matrix[pivot] = matrix[pivot], matrix[best]
            rhs[best], rhs[pivot] = rhs[pivot], rhs[best]
        diagonal = matrix[pivot][pivot]
        for col in range(pivot, n):
            matrix[pivot][col] /= diagonal
        rhs[pivot] /= diagonal
        for row in range(n):
            if row == pivot:
                continue
            factor = matrix[row][pivot]
            for col in range(pivot, n):
                matrix[row][col] -= factor * matrix[pivot][col]
            rhs[row] -= factor * rhs[pivot]
    return rhs


def _poly_val(coeffs: list[float], x: float) -> float:
    result = 0.0
    for coeff in reversed(coeffs):
        result = result * x + coeff
    return result


def _poly_der(coeffs: list[float], x: float) -> float:
    if len(coeffs) <= 1:
        return 0.0
    result = 0.0
    for degree in range(len(coeffs) - 1, 0, -1):
        result = result * x + degree * coeffs[degree]
    return result


def refine_maximum(x: RealArrayLike, y: RealArrayLike) -> RefinedMaximum:
    if _cpp is not None:
        coordinate, value, sample_index, fit_points = _cpp.refine_maximum(
            _prepare_native_sequence(x, "x"),
            _prepare_native_sequence(y, "y"),
        )
        return RefinedMaximum(
            float(coordinate), float(value), int(sample_index), int(fit_points)
        )

    x_values = _to_1d_float64(x, "x")
    y_values = _to_1d_float64(y, "y")
    if x_values.size != y_values.size or x_values.size == 0:
        raise ValueError("x and y must have equal, non-zero length")
    _require_strictly_increasing(x_values, "x")

    maximum_index = int(np.argmax(y_values))
    if x_values.size < 3 or maximum_index in {0, x_values.size - 1}:
        return RefinedMaximum(
            float(x_values[maximum_index]), float(y_values[maximum_index]), maximum_index, 1
        )

    can_use_five = bool(x_values.size >= 5 and 1 < maximum_index < x_values.size - 2)
    count = 5 if can_use_five else 3
    start = maximum_index - count // 2
    local_x = x_values[start : start + count]
    local_y = y_values[start : start + count]
    center = float(x_values[maximum_index])
    scale = max(abs(float(local_x[0]) - center), abs(float(local_x[-1]) - center))
    if scale <= 0.0:
        return RefinedMaximum(center, float(y_values[maximum_index]), maximum_index, 1)

    matrix: list[list[float]] = []
    rhs: list[float] = []
    for row in range(count):
        t_val = (float(local_x[row]) - center) / scale
        power = 1.0
        row_vals: list[float] = []
        for _ in range(count):
            row_vals.append(power)
            power *= t_val
        matrix.append(row_vals)
        rhs.append(float(local_y[row]))

    coefficients = _solve_small_linear_system(matrix, rhs)
    if coefficients is None:
        return RefinedMaximum(center, float(y_values[maximum_index]), maximum_index, 1)

    lower = (float(local_x[0]) - center) / scale
    upper = (float(local_x[-1]) - center) / scale
    best_t = 0.0
    best_y = _poly_val(coefficients, best_t)

    def consider(candidate: float) -> None:
        nonlocal best_t, best_y
        if candidate < lower or candidate > upper:
            return
        cand_y = _poly_val(coefficients, candidate)
        if math.isfinite(cand_y) and cand_y > best_y:
            best_y = cand_y
            best_t = candidate

    consider(lower)
    consider(upper)

    if count == 3:
        c2 = coefficients[2]
        if abs(2.0 * c2) > 0.0:
            root = -coefficients[1] / (2.0 * c2)
            if math.isfinite(root):
                consider(root)
    else:
        bounds: list[float] = [lower]
        a = 6.0 * coefficients[4]
        b = 3.0 * coefficients[3]
        c = coefficients[2]
        infl: list[float] = []
        if abs(a) <= 1.0e-30:
            if abs(b) > 1.0e-30:
                r = -c / b
                if math.isfinite(r) and lower < r < upper:
                    infl.append(r)
        else:
            disc = b * b - 4.0 * a * c
            if disc >= 0.0:
                sqrt_disc = math.sqrt(disc)
                q = -0.5 * (b + math.copysign(sqrt_disc, b))
                if abs(q) > 0.0:
                    for r in (q / a, c / q):
                        if math.isfinite(r) and lower < r < upper:
                            infl.append(r)
                else:
                    r = -b / (2.0 * a)
                    if math.isfinite(r) and lower < r < upper:
                        infl.append(r)
        infl.sort()
        for r in infl:
            consider(r)
            if r > bounds[-1]:
                bounds.append(r)
        if upper > bounds[-1]:
            bounds.append(upper)

        for seg in range(len(bounds) - 1):
            left = bounds[seg]
            right = bounds[seg + 1]
            f_left = _poly_der(coefficients, left)
            f_right = _poly_der(coefficients, right)
            if f_left == 0.0:
                consider(left)
            if f_right == 0.0:
                consider(right)
            if (f_left > 0.0 and f_right < 0.0) or (f_left < 0.0 and f_right > 0.0):
                for _ in range(64):
                    mid = 0.5 * (left + right)
                    f_mid = _poly_der(coefficients, mid)
                    if f_mid == 0.0:
                        left = right = mid
                        break
                    if (f_left > 0.0 and f_mid < 0.0) or (f_left < 0.0 and f_mid > 0.0):
                        right = mid
                    else:
                        left = mid
                        f_left = f_mid
                consider(0.5 * (left + right))

    local_span = float(np.max(local_y) - np.min(local_y))
    if not math.isfinite(best_y) or best_y > float(y_values[maximum_index]) + 2.0 * max(
        1.0, local_span
    ):
        return RefinedMaximum(center, float(y_values[maximum_index]), maximum_index, 1)
    return RefinedMaximum(center + scale * best_t, best_y, maximum_index, count)


def refine_minimum(x: RealArrayLike, y: RealArrayLike) -> RefinedMaximum:
    """Refine a sampled minimum using a local 3-point or 5-point fit (by negating y)."""

    y_arr = _to_1d_float64(y, "y")
    refined = refine_maximum(x, -y_arr)
    return RefinedMaximum(
        coordinate=refined.coordinate,
        value=-refined.value,
        sample_index=refined.sample_index,
        fit_points=refined.fit_points,
    )


def _wkb_segment_integrals(u: Float64Array, dx: Float64Array) -> Float64Array:
    """Compute integral_0^1 sqrt(max(u(t), 0)) dt dot dx across 1-D or 2-D batches."""

    u0 = u[..., :-1]
    u1 = u[..., 1:]
    s0 = np.sqrt(np.maximum(0.0, u0))
    s1 = np.sqrt(np.maximum(0.0, u1))
    seg = np.zeros_like(u0, dtype=np.float64)

    both_nonneg = (u0 >= 0.0) & (u1 >= 0.0) & ((u0 > 0.0) | (u1 > 0.0))
    if bool(np.any(both_nonneg)):
        seg[both_nonneg] = (
            (2.0 / 3.0)
            * (u0[both_nonneg] + s0[both_nonneg] * s1[both_nonneg] + u1[both_nonneg])
            / (s0[both_nonneg] + s1[both_nonneg])
        )
    left_pos = (u0 > 0.0) & (u1 < 0.0)
    if bool(np.any(left_pos)):
        seg[left_pos] = (
            (2.0 / 3.0) * (u0[left_pos] * s0[left_pos]) / (u0[left_pos] - u1[left_pos])
        )
    right_pos = (u0 < 0.0) & (u1 > 0.0)
    if bool(np.any(right_pos)):
        seg[right_pos] = (
            (2.0 / 3.0) * (u1[right_pos] * s1[right_pos]) / (u1[right_pos] - u0[right_pos])
        )
    return np.asarray(seg @ dx, dtype=np.float64)


def wkb_exponent(
    coordinates_m: RealArrayLike,
    potentials_j_per_molecule: RealArrayLike,
    energy_j_per_molecule: float,
    reduced_mass_kg: float,
) -> float:
    energy = _require_finite_float(energy_j_per_molecule, "energy_j_per_molecule")
    mass = _require_finite_float(reduced_mass_kg, "reduced_mass_kg")
    if mass <= 0.0:
        raise ValueError("reduced mass must be positive")
    if _cpp is not None:
        return float(
            _cpp.wkb_exponent(
                _prepare_native_sequence(coordinates_m, "coordinates_m"),
                _prepare_native_sequence(potentials_j_per_molecule, "potentials_j_per_molecule"),
                energy,
                mass,
            )
        )
    coords = _to_1d_float64(coordinates_m, "coordinates_m")
    pots = _to_1d_float64(potentials_j_per_molecule, "potentials_j_per_molecule")
    if coords.size != pots.size or coords.size < 2:
        raise ValueError("coordinates and potentials require matching lengths of at least 2")
    _require_strictly_increasing(coords, "coordinates_m")

    dx = np.diff(coords)
    integral = float(_wkb_segment_integrals(pots - energy, dx))
    return (2.0 / HBAR_J_S) * math.sqrt(2.0 * mass) * integral


def wkb_exponent_profile(
    coordinates_m: RealArrayLike,
    potentials_j_per_molecule: RealArrayLike,
    energy_j_per_molecule: float,
    effective_masses_kg: RealArrayLike,
) -> float:
    energy = _require_finite_float(energy_j_per_molecule, "energy_j_per_molecule")
    if _cpp is not None:
        return float(
            _cpp.wkb_exponent_profile(
                _prepare_native_sequence(coordinates_m, "coordinates_m"),
                _prepare_native_sequence(potentials_j_per_molecule, "potentials_j_per_molecule"),
                energy,
                _prepare_native_sequence(effective_masses_kg, "effective_masses_kg"),
            )
        )
    coords = _to_1d_float64(coordinates_m, "coordinates_m")
    pots = _to_1d_float64(potentials_j_per_molecule, "potentials_j_per_molecule")
    masses = _to_1d_float64(effective_masses_kg, "effective_masses_kg")
    if coords.size != pots.size or coords.size != masses.size or coords.size < 2:
        raise ValueError(
            "coordinates, potentials, and effective_masses require matching lengths >= 2"
        )
    _require_strictly_increasing(coords, "coordinates_m")
    if bool(np.any(masses <= 0.0)):
        raise ValueError("effective masses must be positive")

    dx = np.diff(coords)
    integral = float(_wkb_segment_integrals(2.0 * masses * (pots - energy), dx))
    return (2.0 / HBAR_J_S) * integral


def _thermal_sag_integral_vectorized(
    coords: Float64Array,
    pots: Float64Array,
    temperature_k: float,
    energy_grid_points: int,
    *,
    reduced_mass_kg: float | None = None,
    effective_masses_kg: Float64Array | None = None,
) -> float:
    threshold = max(float(pots[0]), float(pots[-1]))
    vmax = float(np.max(pots))
    vm = vmax - threshold
    if vm <= 0.0:
        return 1.0

    count = energy_grid_points + (energy_grid_points % 2)
    beta = 1.0 / (BOLTZMANN_J_K * temperature_k)
    step = vm / count
    dx = np.diff(coords)

    # Evaluate energies threshold + k * step for k = 0 .. count - 1 (k = count has delta == 0).
    indices = np.arange(count, dtype=np.float64)
    energies = threshold + indices * step
    weights = np.where(indices % 2.0 == 0.0, 2.0, 4.0)
    weights[0] = 1.0

    gammas = np.empty(count, dtype=np.float64)
    batch_size = max(1, 262_144 // max(1, int(dx.size)))
    if effective_masses_kg is not None:
        two_masses = 2.0 * effective_masses_kg
        prefactor = 2.0 / HBAR_J_S
        for start in range(0, count, batch_size):
            end = min(count, start + batch_size)
            u_batch = two_masses[None, :] * (pots[None, :] - energies[start:end, None])
            gammas[start:end] = prefactor * _wkb_segment_integrals(u_batch, dx)
    else:
        assert reduced_mass_kg is not None
        prefactor = (2.0 / HBAR_J_S) * math.sqrt(2.0 * reduced_mass_kg)
        for start in range(0, count, batch_size):
            end = min(count, start + batch_size)
            u_batch = pots[None, :] - energies[start:end, None]
            gammas[start:end] = prefactor * _wkb_segment_integrals(u_batch, dx)

    deltas = np.maximum(0.0, beta * (vmax - energies))
    exp_num = _safe_exp_array(deltas - gammas)
    reflection = -np.expm1(-2.0 * deltas)
    kemble_denom = 1.0 + _safe_exp_array(-gammas)
    integrand_vals = np.where(
        (deltas > 0.0) & (exp_num > 0.0),
        exp_num * (reflection / kemble_denom),
        0.0,
    )
    total = float(np.dot(weights, integrand_vals))
    return 1.0 + ((beta * step) / 3.0) * total


def thermal_wkb_kappa(
    coordinates_m: RealArrayLike,
    potentials_j_per_molecule: RealArrayLike,
    temperature_k: float,
    reduced_mass_kg: float,
    energy_grid_points: int = 400,
) -> float:
    temp = _require_finite_float(temperature_k, "temperature_k")
    mass = _require_finite_float(reduced_mass_kg, "reduced_mass_kg")
    points = _require_grid_points(energy_grid_points)
    if temp <= 0.0 or mass <= 0.0:
        raise ValueError("temperature and reduced mass must be positive")
    if _cpp is not None:
        return float(
            _cpp.thermal_wkb_kappa(
                _prepare_native_sequence(coordinates_m, "coordinates_m"),
                _prepare_native_sequence(potentials_j_per_molecule, "potentials_j_per_molecule"),
                temp,
                mass,
                points,
            )
        )
    coords = _to_1d_float64(coordinates_m, "coordinates_m")
    pots = _to_1d_float64(potentials_j_per_molecule, "potentials_j_per_molecule")
    if coords.size != pots.size or coords.size < 3:
        raise ValueError("coordinates and potentials require matching lengths of at least 3")
    _require_strictly_increasing(coords, "coordinates_m")
    return _thermal_sag_integral_vectorized(
        coords, pots, temp, points, reduced_mass_kg=mass
    )


def thermal_wkb_profile_kappa(
    coordinates_m: RealArrayLike,
    potentials_j_per_molecule: RealArrayLike,
    temperature_k: float,
    effective_masses_kg: RealArrayLike,
    energy_grid_points: int = 400,
) -> float:
    temp = _require_finite_float(temperature_k, "temperature_k")
    points = _require_grid_points(energy_grid_points)
    if temp <= 0.0:
        raise ValueError("temperature must be positive")
    if _cpp is not None:
        return float(
            _cpp.thermal_wkb_profile_kappa(
                _prepare_native_sequence(coordinates_m, "coordinates_m"),
                _prepare_native_sequence(potentials_j_per_molecule, "potentials_j_per_molecule"),
                temp,
                _prepare_native_sequence(effective_masses_kg, "effective_masses_kg"),
                points,
            )
        )
    coords = _to_1d_float64(coordinates_m, "coordinates_m")
    pots = _to_1d_float64(potentials_j_per_molecule, "potentials_j_per_molecule")
    masses = _to_1d_float64(effective_masses_kg, "effective_masses_kg")
    if coords.size != pots.size or coords.size != masses.size or coords.size < 3:
        raise ValueError(
            "coordinates, potentials, and effective_masses require matching lengths >= 3"
        )
    _require_strictly_increasing(coords, "coordinates_m")
    if bool(np.any(masses <= 0.0)):
        raise ValueError("effective masses must be positive")
    return _thermal_sag_integral_vectorized(
        coords, pots, temp, points, effective_masses_kg=masses
    )


def _eckart_from_energies_scalar(
    e_reactant_j: float,
    e_product_j: float,
    barrier_forward_j: float,
    barrier_reverse_j: float,
    u_star: float,
) -> float:
    if e_reactant_j <= 0.0 or e_product_j <= 0.0:
        return 0.0
    if u_star <= 0.0:
        return 1.0 if e_reactant_j >= barrier_forward_j else 0.0

    inv_sqrt_sum = (1.0 / math.sqrt(barrier_forward_j)) + (1.0 / math.sqrt(barrier_reverse_j))
    pref = (4.0 * math.pi / u_star) / inv_sqrt_sum
    two_pi_alpha = pref * math.sqrt(e_reactant_j)
    two_pi_beta = pref * math.sqrt(e_product_j)
    a_plus = two_pi_alpha + two_pi_beta

    r1 = (4.0 * barrier_forward_j) / u_star
    r2 = (4.0 * barrier_reverse_j) / u_star
    s_prod = r1 * r2
    d_arg = s_prod - 1.0

    if not math.isfinite(a_plus) or not math.isfinite(d_arg):
        if e_reactant_j > barrier_forward_j:
            return 1.0
        if e_reactant_j < barrier_forward_j:
            return 0.0
        return 0.5

    if d_arg >= 0.0:
        two_pi_delta = math.pi * math.sqrt(d_arg)
        scale = max(a_plus, two_pi_delta)
        factor_alpha = -math.expm1(-2.0 * two_pi_alpha)
        factor_beta = -math.expm1(-2.0 * two_pi_beta)
        num = _safe_exp_scalar(a_plus - scale) * factor_alpha * factor_beta
        den = _safe_exp_scalar(a_plus - scale) * (
            1.0 + _safe_exp_scalar(-2.0 * a_plus)
        ) + _safe_exp_scalar(two_pi_delta - scale) * (
            1.0 + _safe_exp_scalar(-2.0 * two_pi_delta)
        )
        if den <= 0.0:
            return 0.0
        return min(1.0, max(0.0, num / den))

    if a_plus >= 40.0:
        phi = math.pi * math.sqrt(-d_arg)
        cos_term = 2.0 * math.cos(phi)
        num = (-math.expm1(-2.0 * two_pi_alpha)) * (-math.expm1(-2.0 * two_pi_beta))
        den = (1.0 + _safe_exp_scalar(-2.0 * a_plus)) + cos_term * _safe_exp_scalar(-a_plus)
        if den <= 0.0:
            return 0.0
        return min(1.0, max(0.0, num / den))

    sinh_a = math.sinh(two_pi_alpha)
    sinh_b = math.sinh(two_pi_beta)
    sinh_half_plus = math.sinh(0.5 * a_plus)
    one_minus_root = s_prod / (1.0 + math.sqrt(max(0.0, 1.0 - s_prod)))
    cos_half_phi = math.sin(0.5 * math.pi * one_minus_root)
    num = 2.0 * sinh_a * sinh_b
    den = 2.0 * (sinh_half_plus * sinh_half_plus + cos_half_phi * cos_half_phi)
    if den <= 0.0:
        return 0.0
    return min(1.0, max(0.0, num / den))


def eckart_transmission(
    energy_j_per_molecule: float,
    barrier_forward_j_per_molecule: float,
    barrier_reverse_j_per_molecule: float,
    imaginary_frequency_cm1: float,
) -> float:
    energy = _require_finite_float(energy_j_per_molecule, "energy_j_per_molecule")
    v1 = _require_finite_float(barrier_forward_j_per_molecule, "barrier_forward_j_per_molecule")
    v2 = _require_finite_float(barrier_reverse_j_per_molecule, "barrier_reverse_j_per_molecule")
    freq = _require_finite_float(imaginary_frequency_cm1, "imaginary_frequency_cm1")
    if _cpp is not None:
        return float(_cpp.eckart_transmission(energy, v1, v2, freq))

    if v1 <= 0.0 or v2 <= 0.0:
        threshold = max(0.0, v1 - v2)
        return 1.0 if energy >= threshold else 0.0
    threshold = max(0.0, v1 - v2)
    if energy <= threshold:
        return 0.0
    u_star = PLANCK_J_S * LIGHT_SPEED_M_S * 100.0 * abs(freq)
    if u_star <= 0.0:
        return 1.0 if energy >= v1 else 0.0
    e_product = max(0.0, energy - v1 + v2)
    return _eckart_from_energies_scalar(energy, e_product, v1, v2, u_star)


def _log_eckart_from_top_array(
    eps_arr: Float64Array,
    v1: float,
    v2: float,
    u_star: float,
) -> Float64Array:
    e_reactant = v1 + eps_arr
    e_product = v2 + eps_arr
    valid = (e_reactant > 0.0) & (e_product > 0.0)
    log_p = np.full(eps_arr.shape, -np.inf, dtype=np.float64)
    if not bool(np.any(valid)):
        return log_p

    inv_sqrt_sum = (1.0 / math.sqrt(v1)) + (1.0 / math.sqrt(v2))
    pref = (4.0 * math.pi / u_star) / inv_sqrt_sum
    r1 = (4.0 * v1) / u_star
    r2 = (4.0 * v2) / u_star
    s_prod = r1 * r2
    d_arg = s_prod - 1.0

    e1_v = e_reactant[valid]
    e2_v = e_product[valid]
    eps_v = eps_arr[valid]
    two_pi_alpha = pref * np.sqrt(e1_v)
    two_pi_beta = pref * np.sqrt(e2_v)
    a_plus = two_pi_alpha + two_pi_beta

    if not math.isfinite(d_arg) or not bool(np.all(np.isfinite(a_plus))):
        classical = np.where(eps_v > 0.0, 0.0, np.where(eps_v < 0.0, -np.inf, -_LN2))
        log_p[valid] = classical
        return log_p

    if d_arg >= 0.0:
        two_pi_delta = math.pi * math.sqrt(d_arg)
        scale = np.maximum(a_plus, two_pi_delta)
        factor_alpha = -np.expm1(-2.0 * two_pi_alpha)
        factor_beta = -np.expm1(-2.0 * two_pi_beta)
        pos_factors = (factor_alpha > 0.0) & (factor_beta > 0.0)
        den = _safe_exp_array(a_plus - scale) * (
            1.0 + _safe_exp_array(-2.0 * a_plus)
        ) + _safe_exp_array(two_pi_delta - scale) * (
            1.0 + _safe_exp_scalar(-2.0 * two_pi_delta)
        )
        sub_log = np.full(a_plus.shape, -np.inf, dtype=np.float64)
        if bool(np.any(pos_factors)):
            sub_log[pos_factors] = np.minimum(
                0.0,
                (a_plus[pos_factors] - scale[pos_factors])
                + np.log(factor_alpha[pos_factors])
                + np.log(factor_beta[pos_factors])
                - np.log(den[pos_factors]),
            )
        log_p[valid] = sub_log
        return log_p

    probs = np.array(
        [
            _eckart_from_energies_scalar(float(er), float(ep), v1, v2, u_star)
            for er, ep in zip(e1_v, e2_v, strict=True)
        ],
        dtype=np.float64,
    )
    sub_log = np.full(probs.shape, -np.inf, dtype=np.float64)
    pos = probs > 0.0
    if bool(np.any(pos)):
        sub_log[pos] = np.log(probs[pos])
    log_p[valid] = sub_log
    return log_p


def thermal_eckart_kappa(
    barrier_forward_j_per_molecule: float,
    barrier_reverse_j_per_molecule: float,
    imaginary_frequency_cm1: float,
    temperature_k: float,
    energy_grid_points: int = 400,
) -> float:
    v1 = _require_finite_float(barrier_forward_j_per_molecule, "barrier_forward_j_per_molecule")
    v2 = _require_finite_float(barrier_reverse_j_per_molecule, "barrier_reverse_j_per_molecule")
    freq = _require_finite_float(imaginary_frequency_cm1, "imaginary_frequency_cm1")
    temp = _require_finite_float(temperature_k, "temperature_k")
    points = _require_grid_points(energy_grid_points)
    if temp <= 0.0:
        raise ValueError("temperature must be positive")
    if _cpp is not None:
        return float(_cpp.thermal_eckart_kappa(v1, v2, freq, temp, points))

    vm = min(v1, v2)
    abs_freq = abs(freq)
    if vm <= 0.0 or abs_freq <= 0.0:
        return 1.0

    count = points + (points % 2)
    kt = BOLTZMANN_J_K * temp
    beta = 1.0 / kt
    u_star = PLANCK_J_S * LIGHT_SPEED_M_S * 100.0 * abs_freq

    band = 8.0 * min(kt, u_star)
    w_minus = min(vm, band)
    eps_upper = 16.0 * kt
    w_plus = min(eps_upper, band)

    def simpson_segment(a: float, b: float, panels: int) -> float:
        if not (b > a):
            return 0.0
        n_panels = max(2, panels + (panels % 2))
        h = (b - a) / n_panels
        idx = np.arange(n_panels + 1, dtype=np.float64)
        eps_nodes = a + idx * h
        eps_nodes[-1] = b
        weights = np.where(idx % 2.0 == 0.0, 2.0, 4.0)
        weights[0] = 1.0
        weights[-1] = 1.0
        log_p = _log_eckart_from_top_array(eps_nodes, v1, v2, u_star)
        finite = np.isfinite(log_p)
        vals = np.zeros_like(eps_nodes)
        if bool(np.any(finite)):
            vals[finite] = _safe_exp_array(log_p[finite] - beta * eps_nodes[finite])
        return ((beta * h) / 3.0) * float(np.dot(weights, vals))

    band_panels = max(64, count // 4)
    upper_panels = max(64, count // 2)

    integral = 0.0
    if vm > w_minus:
        integral += simpson_segment(-vm, -w_minus, count)
    integral += simpson_segment(-w_minus, 0.0, band_panels if vm > w_minus else count)
    integral += simpson_segment(0.0, w_plus, band_panels if eps_upper > w_plus else upper_panels)
    if eps_upper > w_plus:
        integral += simpson_segment(w_plus, eps_upper, upper_panels)
    return integral + math.exp(-16.0)


def beyer_swinehart(
    frequencies_cm1: RealIterableLike, grain_cm1: float, grain_count: int
) -> Float64Array:
    grain = _require_finite_float(grain_cm1, "grain_cm1")
    if isinstance(grain_count, bool):
        raise TypeError("grain_count must be an integer")
    count = operator.index(grain_count)
    if grain <= 0.0 or count <= 0:
        raise ValueError("grain_cm1 and grain_count must be positive")
    if count > _MAX_BEYER_SWINEHART_GRAINS:
        raise ValueError("grain_count exceeds maximum supported limit")
    if _cpp is not None:
        out = np.empty(count, dtype=np.float64)
        return _cpp.beyer_swinehart(
            _prepare_native_iterable(frequencies_cm1, "frequencies_cm1"),
            grain,
            count,
            out,
        )

    freqs = _to_1d_float64(frequencies_cm1, "frequencies_cm1")
    density = np.zeros(count, dtype=np.float64)
    density[0] = 1.0
    max_grain = float(count)
    for raw_freq in freqs:
        frequency = float(raw_freq)
        if frequency <= 0.0:
            continue
        ratio = frequency / grain
        if not (ratio < max_grain):
            continue
        # Match C++ std::round (round half away from zero) bit-for-bit across IEEE-754.
        floored = math.floor(ratio)
        rounded = int(floored) + (1 if (ratio - floored) >= 0.5 else 0)
        if rounded >= count:
            continue
        step = max(1, rounded)
        if step >= count:
            continue
        if 2 * step >= count:
            density[step:] += density[: count - step]
        else:
            q_max = count // step
            n_full = q_max * step
            block = density[:n_full].reshape(q_max, step)
            np.cumsum(block, axis=0, out=block)
            if n_full < count:
                density[n_full:] += density[n_full - step : count - step]
    return density
