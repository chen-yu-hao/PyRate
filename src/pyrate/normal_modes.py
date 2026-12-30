"""Cartesian Hessian mass weighting, Eckart/gradient projection, and normal-mode analysis."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
import numpy.typing as npt

from .constants import (
    AMU_KG,
    ANGSTROM_M,
    AVOGADRO_MOL,
    BOHR_M,
    HARTREE_J,
    LIGHT_SPEED_M_S,
)

FloatArray = npt.NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class NormalModeResult:
    """Normal-mode frequencies and mass-weighted eigenvectors."""

    frequencies_cm1: FloatArray
    eigenvectors_mass_weighted: FloatArray
    rigid_mode_count: int

    @property
    def imaginary_frequencies_cm1(self) -> FloatArray:
        return self.frequencies_cm1[self.frequencies_cm1 < 0.0]

    @property
    def real_frequencies_cm1(self) -> FloatArray:
        return self.frequencies_cm1[self.frequencies_cm1 > 0.0]


def _hessian_to_si(
    hessian: FloatArray,
    unit: Literal["hartree/bohr^2", "j/m^2", "kj/mol/angstrom^2"],
) -> FloatArray:
    if unit == "hartree/bohr^2":
        return np.asarray(hessian * (HARTREE_J / BOHR_M**2), dtype=np.float64)
    if unit == "j/m^2":
        return np.asarray(hessian.copy(), dtype=np.float64)
    if unit == "kj/mol/angstrom^2":
        factor = 1000.0 / (AVOGADRO_MOL * ANGSTROM_M**2)
        return np.asarray(hessian * factor, dtype=np.float64)
    raise ValueError(f"unsupported Hessian unit {unit!r}")


def _rigid_basis(
    masses_kg: FloatArray,
    coordinates_m: FloatArray,
    *,
    linear_tolerance: float = 1.0e-7,
) -> tuple[FloatArray, int]:
    """Construct an orthonormal mass-weighted Eckart translation/rotation basis.

    Translations and principal-axis rotations are normalized independently in
    mass-weighted coordinates to avoid the ~10^10 meter-scale ill-conditioning
    that arises when raw translation and rotation columns are mixed in one SVD.
    """

    masses_arr = np.asarray(masses_kg, dtype=np.float64)
    coords_arr = np.asarray(coordinates_m, dtype=np.float64)
    if masses_arr.ndim != 1 or masses_arr.size == 0 or np.any(~np.isfinite(masses_arr)) or np.any(
        masses_arr <= 0.0
    ):
        raise ValueError("masses_kg must be a non-empty vector of finite positive masses")
    atom_count = int(masses_arr.size)
    if coords_arr.shape != (atom_count, 3) or np.any(~np.isfinite(coords_arr)):
        raise ValueError(f"coordinates_m must be finite with shape {(atom_count, 3)}")

    total_mass = float(np.sum(masses_arr))
    center = np.sum(coords_arr * masses_arr[:, None], axis=0) / total_mass
    centered = coords_arr - center[None, :]
    sqrt_masses = np.sqrt(masses_arr)
    inv_sqrt_total = 1.0 / math.sqrt(total_mass)

    columns: list[FloatArray] = []
    for alpha in range(3):
        t_vec = np.zeros((atom_count, 3), dtype=np.float64)
        t_vec[:, alpha] = sqrt_masses * inv_sqrt_total
        columns.append(t_vec.reshape(-1))

    if atom_count > 1:
        r2_sum = float(np.sum(masses_arr * np.sum(centered * centered, axis=1)))
        inertia = r2_sum * np.eye(3, dtype=np.float64) - (
            centered.T @ (masses_arr[:, None] * centered)
        )
        inertia = 0.5 * (inertia + inertia.T)
        principal_moments, principal_axes = np.linalg.eigh(inertia)
        max_moment = float(principal_moments[2])
        coord_scale_sq = float(np.sum(masses_arr * np.sum(coords_arr * coords_arr, axis=1)))
        coincident_floor = 100.0 * (float(np.finfo(np.float64).eps) ** 2) * max(coord_scale_sq, 0.0)

        if max_moment > coincident_floor and max_moment > 0.0:
            for k in range(3):
                if float(principal_moments[k]) > linear_tolerance * max_moment:
                    axis = principal_axes[:, k]
                    displacement = np.cross(axis[None, :], centered)
                    r_vec = np.asarray(
                        (sqrt_masses[:, None] * displacement).reshape(-1), dtype=np.float64
                    )
                    for _ in range(2):
                        for col in columns:
                            r_vec = r_vec - float(np.dot(col, r_vec)) * col
                    norm = float(np.linalg.norm(r_vec))
                    if norm > 1.0e-12 * math.sqrt(max_moment):
                        columns.append(np.asarray(r_vec / norm, dtype=np.float64))

    basis = np.asarray(np.column_stack(columns), dtype=np.float64)
    return basis, len(columns)


def normal_modes(
    hessian: Sequence[Sequence[float]] | FloatArray,
    masses_amu: Sequence[float],
    *,
    coordinates_angstrom: Sequence[Sequence[float]] | FloatArray | None = None,
    hessian_unit: Literal[
        "hartree/bohr^2", "j/m^2", "kj/mol/angstrom^2"
    ] = "hartree/bohr^2",
    remove_rigid_modes: bool = True,
    zero_threshold_cm1: float = 10.0,
    gradient: Sequence[float] | Sequence[Sequence[float]] | FloatArray | None = None,
) -> NormalModeResult:
    """Diagonalize a Cartesian Hessian and return signed frequencies in cm⁻¹.

    A negative Hessian eigenvalue is represented by a negative wavenumber, and
    frequencies are ordered algebraically from most negative (imaginary) to
    largest positive wavenumber.  When ``remove_rigid_modes`` is true,
    mass-weighted Eckart translations and rotations are projected out via
    exact internal-subspace reduction.  When ``gradient`` is supplied at a
    non-stationary reaction-path (MEP) point, the mass-weighted gradient
    direction transverse to rigid motions is also projected out (Miller–Handy–Adams).
    """

    if not math.isfinite(zero_threshold_cm1) or zero_threshold_cm1 < 0.0:
        raise ValueError("zero_threshold_cm1 must be finite and non-negative")

    masses = np.asarray(masses_amu, dtype=np.float64)
    if (
        masses.ndim != 1
        or masses.size == 0
        or np.any(~np.isfinite(masses))
        or np.any(masses <= 0.0)
    ):
        raise ValueError("masses_amu must be a non-empty vector of positive masses")

    atom_count = int(masses.size)
    dimension = 3 * atom_count
    matrix = np.asarray(hessian, dtype=np.float64)
    if matrix.shape != (dimension, dimension) or np.any(~np.isfinite(matrix)):
        raise ValueError(f"Hessian must be a finite array with shape {(dimension, dimension)}")
    if not np.allclose(matrix, matrix.T, rtol=1.0e-6, atol=1.0e-8):
        raise ValueError("Hessian must be symmetric")
    matrix = 0.5 * (matrix + matrix.T)

    hessian_si = _hessian_to_si(matrix, hessian_unit)
    inv_sqrt_masses_kg = 1.0 / np.sqrt(np.repeat(masses * AMU_KG, 3))
    mass_weighted = hessian_si * (inv_sqrt_masses_kg[:, None] * inv_sqrt_masses_kg[None, :])
    mass_weighted = 0.5 * (mass_weighted + mass_weighted.T)

    rigid_count = 0
    proj_columns: list[FloatArray] = []
    if remove_rigid_modes:
        if coordinates_angstrom is None:
            raise ValueError("coordinates_angstrom are required to remove rigid modes")
        coordinates = np.asarray(coordinates_angstrom, dtype=np.float64)
        if coordinates.shape != (atom_count, 3) or np.any(~np.isfinite(coordinates)):
            raise ValueError(f"coordinates must be finite with shape {(atom_count, 3)}")
        rigid_basis, rigid_count = _rigid_basis(masses * AMU_KG, coordinates * ANGSTROM_M)
        proj_columns.extend(rigid_basis[:, idx] for idx in range(rigid_count))

    if gradient is not None:
        grad_arr = np.asarray(gradient, dtype=np.float64)
        if grad_arr.shape == (atom_count, 3):
            grad_arr = grad_arr.reshape(dimension)
        if grad_arr.shape != (dimension,) or np.any(~np.isfinite(grad_arr)):
            raise ValueError(
                f"gradient must be finite with shape {(dimension,)} or {(atom_count, 3)}"
            )
        inv_sqrt_amu = 1.0 / np.sqrt(np.repeat(masses, 3))
        mw_grad = grad_arr * inv_sqrt_amu
        grad_norm = float(np.linalg.norm(mw_grad))
        if grad_norm > 0.0:
            g_vec = np.asarray(mw_grad / grad_norm, dtype=np.float64)
            for _ in range(2):
                for col in proj_columns:
                    g_vec = g_vec - float(np.dot(col, g_vec)) * col
            g_perp_norm = float(np.linalg.norm(g_vec))
            if g_perp_norm > 1.0e-10:
                proj_columns.append(np.asarray(g_vec / g_perp_norm, dtype=np.float64))

    if proj_columns:
        proj_basis = np.column_stack(proj_columns)
        proj_rank = int(proj_basis.shape[1])
        if proj_rank >= dimension:
            return NormalModeResult(
                frequencies_cm1=np.empty(0, dtype=np.float64),
                eigenvectors_mass_weighted=np.empty((dimension, 0), dtype=np.float64),
                rigid_mode_count=rigid_count,
            )
        u_full, _, _ = np.linalg.svd(proj_basis, full_matrices=True)
        q_int = u_full[:, proj_rank:]
        reduced_h = q_int.T @ mass_weighted @ q_int
        reduced_h = 0.5 * (reduced_h + reduced_h.T)
        eigenvalues, reduced_evecs = np.linalg.eigh(reduced_h)
        eigenvectors = np.asarray(q_int @ reduced_evecs, dtype=np.float64)
    else:
        eigenvalues, raw_evecs = np.linalg.eigh(mass_weighted)
        eigenvectors = np.asarray(raw_evecs, dtype=np.float64)

    angular_frequencies = np.sign(eigenvalues) * np.sqrt(np.abs(eigenvalues))
    frequencies = np.asarray(
        angular_frequencies / (2.0 * math.pi * LIGHT_SPEED_M_S * 100.0), dtype=np.float64
    )
    if zero_threshold_cm1 > 0.0:
        frequencies = np.where(np.abs(frequencies) < zero_threshold_cm1, 0.0, frequencies)
    else:
        frequencies = np.where(frequencies == 0.0, 0.0, frequencies)

    if remove_rigid_modes and zero_threshold_cm1 > 0.0:
        keep = np.abs(frequencies) >= zero_threshold_cm1
        frequencies = frequencies[keep]
        eigenvectors = eigenvectors[:, keep]

    if eigenvectors.shape[1] > 0:
        pivot_rows = np.argmax(np.abs(eigenvectors), axis=0)
        pivot_vals = eigenvectors[pivot_rows, np.arange(eigenvectors.shape[1])]
        signs = np.where(pivot_vals < 0.0, -1.0, 1.0)
        eigenvectors = np.asarray(eigenvectors * signs[None, :], dtype=np.float64)

    return NormalModeResult(
        frequencies_cm1=np.asarray(frequencies, dtype=np.float64),
        eigenvectors_mass_weighted=eigenvectors,
        rigid_mode_count=rigid_count,
    )
