from __future__ import annotations

import math

import numpy as np
import pytest

from pyrate.constants import (
    AMU_KG,
    ANGSTROM_M,
    AVOGADRO_MOL,
    BOHR_M,
    HARTREE_J,
    LIGHT_SPEED_M_S,
)
from pyrate.normal_modes import _rigid_basis, normal_modes


def _pairwise_spring_hessian_si(
    coords_m: np.ndarray,
    pairs: list[tuple[int, int, float, float]],
) -> tuple[np.ndarray, np.ndarray]:
    """Return exact Cartesian gradient (J/m) and Hessian (J/m^2) for harmonic bond springs.

    Each pair is ``(i, j, k_j_m2, r0_m)`` for ``V = 0.5 * k * (r - r0)^2``.
    """

    n_atoms = coords_m.shape[0]
    dim = 3 * n_atoms
    grad = np.zeros(dim, dtype=np.float64)
    hess = np.zeros((dim, dim), dtype=np.float64)
    for i, j, k_val, r0 in pairs:
        diff = coords_m[i] - coords_m[j]
        r = float(np.linalg.norm(diff))
        u = diff / r
        # dV/dx_i = k * (r - r0) * u
        g_ij = k_val * (r - r0) * u
        grad[3 * i : 3 * i + 3] += g_ij
        grad[3 * j : 3 * j + 3] -= g_ij
        # d^2V/dx_i^2 = k * u u^T + (k * (r - r0) / r) * (I - u u^T)
        uu = np.outer(u, u)
        block = k_val * uu + (k_val * (r - r0) / r) * (np.eye(3) - uu)
        si = slice(3 * i, 3 * i + 3)
        sj = slice(3 * j, 3 * j + 3)
        hess[si, si] += block
        hess[sj, sj] += block
        hess[si, sj] -= block
        hess[sj, si] -= block
    return grad, hess


def test_single_cartesian_oscillator_without_projection() -> None:
    # Three Cartesian coordinates for one atom.  Only x has a force constant
    # chosen to produce 1000 cm^-1; y and z remain zero modes.
    target_cm1 = 1000.0
    omega = 2.0 * math.pi * LIGHT_SPEED_M_S * 100.0 * target_cm1
    force_constant = AMU_KG * omega**2
    hessian = np.diag([force_constant, 0.0, 0.0])
    result = normal_modes(
        hessian,
        [1.0],
        hessian_unit="j/m^2",
        remove_rigid_modes=False,
    )
    assert np.count_nonzero(result.frequencies_cm1) == 1
    assert math.isclose(result.frequencies_cm1[-1], target_cm1, rel_tol=1.0e-12)


def test_diatomic_rigid_projection_has_five_rigid_modes() -> None:
    # The numerical Hessian is zero; this test targets rank detection of the
    # translational/rotational basis for a linear molecule.
    result = normal_modes(
        np.zeros((6, 6)),
        [1.0, 1.0],
        coordinates_angstrom=[[-0.37, 0.0, 0.0], [0.37, 0.0, 0.0]],
        hessian_unit="j/m^2",
        remove_rigid_modes=True,
    )
    assert result.rigid_mode_count == 5
    assert result.frequencies_cm1.size == 0


def test_heteronuclear_diatomic_arbitrary_orientation_and_all_units() -> None:
    m1, m2 = 1.007825, 34.96885
    mu_kg = (m1 * m2 / (m1 + m2)) * AMU_KG
    target_cm1 = 2990.0
    omega = 2.0 * math.pi * LIGHT_SPEED_M_S * 100.0 * target_cm1
    k_si = mu_kg * (omega**2)

    direction = np.array([1.0, -2.0, 2.0]) / 3.0
    bond_a = 1.275
    coords_a = np.vstack([-0.5 * bond_a * direction, 0.5 * bond_a * direction]) + np.array(
        [15.0, -25.0, 8.0]
    )
    coords_m = coords_a * ANGSTROM_M
    _, hess_si = _pairwise_spring_hessian_si(coords_m, [(0, 1, k_si, bond_a * ANGSTROM_M)])

    # Even with zero_threshold_cm1=0.0, subspace reduction removes all 5 rigid modes cleanly.
    res_si = normal_modes(
        hess_si,
        [m1, m2],
        coordinates_angstrom=coords_a,
        hessian_unit="j/m^2",
        remove_rigid_modes=True,
        zero_threshold_cm1=0.0,
    )
    assert res_si.rigid_mode_count == 5
    assert res_si.frequencies_cm1.size == 1
    assert math.isclose(float(res_si.frequencies_cm1[0]), target_cm1, rel_tol=1.0e-12)

    hess_au = hess_si * (BOHR_M**2) / HARTREE_J
    res_au = normal_modes(
        hess_au,
        [m1, m2],
        coordinates_angstrom=coords_a,
        hessian_unit="hartree/bohr^2",
    )
    assert math.isclose(float(res_au.frequencies_cm1[0]), target_cm1, rel_tol=1.0e-12)

    hess_kj = hess_si * (AVOGADRO_MOL * (ANGSTROM_M**2)) / 1000.0
    res_kj = normal_modes(
        hess_kj,
        [m1, m2],
        coordinates_angstrom=coords_a,
        hessian_unit="kj/mol/angstrom^2",
    )
    assert math.isclose(float(res_kj.frequencies_cm1[0]), target_cm1, rel_tol=1.0e-12)


def test_nonlinear_saddle_point_imaginary_ordering_and_eckart_orthogonality() -> None:
    masses = [16.0, 1.0, 1.0]
    coords_a = np.array([[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]])
    coords_m = coords_a * ANGSTROM_M
    r01 = float(np.linalg.norm(coords_m[0] - coords_m[1]))
    r02 = float(np.linalg.norm(coords_m[0] - coords_m[2]))
    r12 = float(np.linalg.norm(coords_m[1] - coords_m[2]))

    # Stationary saddle point (r == r0 everywhere, one negative spring constant)
    _, hess_si = _pairwise_spring_hessian_si(
        coords_m,
        [(0, 1, 500.0, r01), (0, 2, 480.0, r02), (1, 2, -120.0, r12)],
    )
    res = normal_modes(
        hess_si,
        masses,
        coordinates_angstrom=coords_a,
        hessian_unit="j/m^2",
        zero_threshold_cm1=0.0,
    )
    assert res.rigid_mode_count == 6
    assert res.frequencies_cm1.size == 3
    assert res.imaginary_frequencies_cm1.size == 1
    assert res.real_frequencies_cm1.size == 2
    # Ordered algebraically: negative imaginary mode first, ascending real modes next
    assert float(res.frequencies_cm1[0]) < 0.0
    assert float(res.frequencies_cm1[1]) > 0.0
    assert float(res.frequencies_cm1[2]) >= float(res.frequencies_cm1[1])

    evecs = res.eigenvectors_mass_weighted
    assert np.allclose(evecs.T @ evecs, np.eye(3), atol=1.0e-13)
    rigid_u, rank = _rigid_basis(np.asarray(masses) * AMU_KG, coords_m)
    assert rank == 6
    assert np.allclose(rigid_u.T @ rigid_u, np.eye(6), atol=1.0e-14)
    assert np.allclose(rigid_u.T @ evecs, np.zeros((6, 3)), atol=1.0e-13)

    # Deterministic eigenvector sign convention: largest-magnitude entry is positive
    for col in range(evecs.shape[1]):
        pivot = int(np.argmax(np.abs(evecs[:, col])))
        assert float(evecs[pivot, col]) > 0.0


def test_mep_gradient_projection_linear_and_nonlinear() -> None:
    # 1. Nonlinear non-stationary MEP point (3 atoms -> 3N - 7 = 2 transverse modes)
    masses_nl = [12.0, 1.0, 35.0]
    coords_nl = np.array([[0.0, 0.0, 0.0], [1.15, 0.25, 0.0], [-1.85, 0.10, 0.0]])
    coords_nl_m = coords_nl * ANGSTROM_M
    # Displaced from r0 so gradient is non-zero (non-stationary point)
    grad_nl, hess_nl = _pairwise_spring_hessian_si(
        coords_nl_m,
        [
            (0, 1, 350.0, 1.09 * ANGSTROM_M),
            (0, 2, 220.0, 1.78 * ANGSTROM_M),
            (1, 2, 80.0, 2.90 * ANGSTROM_M),
        ],
    )
    assert float(np.linalg.norm(grad_nl)) > 0.0

    res_mep_nl = normal_modes(
        hess_nl,
        masses_nl,
        coordinates_angstrom=coords_nl,
        hessian_unit="j/m^2",
        zero_threshold_cm1=0.0,
        gradient=grad_nl,
    )
    assert res_mep_nl.rigid_mode_count == 6
    assert res_mep_nl.frequencies_cm1.size == 2  # 3*3 - 7 = 2 transverse modes
    # Eigenvectors must be orthogonal to the mass-weighted gradient as well as TR modes
    mw_grad_nl = grad_nl / np.sqrt(np.repeat(np.asarray(masses_nl), 3))
    assert np.allclose(
        res_mep_nl.eigenvectors_mass_weighted.T @ mw_grad_nl, 0.0, atol=1.0e-12
    )

    # Also accepts (N, 3) reshaped gradient identically
    res_mep_nl_2d = normal_modes(
        hess_nl,
        masses_nl,
        coordinates_angstrom=coords_nl,
        hessian_unit="j/m^2",
        zero_threshold_cm1=0.0,
        gradient=grad_nl.reshape(3, 3),
    )
    assert np.allclose(res_mep_nl.frequencies_cm1, res_mep_nl_2d.frequencies_cm1)

    # Zero gradient at a stationary point does not remove an extra mode
    res_zero_grad = normal_modes(
        hess_nl,
        masses_nl,
        coordinates_angstrom=coords_nl,
        hessian_unit="j/m^2",
        zero_threshold_cm1=0.0,
        gradient=np.zeros(9),
    )
    assert res_zero_grad.frequencies_cm1.size == 3

    # 2. Collinear triatomic non-stationary MEP point (3 atoms -> 3N - 6 = 3 transverse modes)
    masses_lin = [1.0, 1.0, 1.0]
    coords_lin = np.array([[-0.85, 0.0, 0.0], [0.0, 0.0, 0.0], [1.10, 0.0, 0.0]])
    coords_lin_m = coords_lin * ANGSTROM_M
    grad_lin, hess_lin = _pairwise_spring_hessian_si(
        coords_lin_m,
        [(0, 1, 300.0, 0.74 * ANGSTROM_M), (1, 2, 250.0, 0.74 * ANGSTROM_M)],
    )
    res_mep_lin = normal_modes(
        hess_lin,
        masses_lin,
        coordinates_angstrom=coords_lin,
        hessian_unit="j/m^2",
        zero_threshold_cm1=0.0,
        gradient=grad_lin,
    )
    assert res_mep_lin.rigid_mode_count == 5
    assert res_mep_lin.frequencies_cm1.size == 3  # 3*3 - 5 - 1 = 3


def test_monoatomic_symmetrization_and_validation_errors() -> None:
    # Monoatomic with rigid-mode projection -> 3 rigid modes, 0 internal modes
    mono = normal_modes(
        np.zeros((3, 3)),
        [12.0],
        coordinates_angstrom=[[0.0, 0.0, 0.0]],
        hessian_unit="j/m^2",
        remove_rigid_modes=True,
    )
    assert mono.rigid_mode_count == 3
    assert mono.frequencies_cm1.size == 0
    assert mono.eigenvectors_mass_weighted.shape == (3, 0)

    # Slight numerical asymmetry is symmetrized as (H + H.T)/2 before eigh
    base = np.array([[400.0, 100.0, 0.0], [100.0, 400.0, 0.0], [0.0, 0.0, 200.0]])
    noisy = base.copy()
    noisy[0, 1] += 1.0e-5
    noisy[1, 0] -= 1.0e-5
    r_sym = normal_modes(base, [1.0], hessian_unit="j/m^2", remove_rigid_modes=False)
    r_noisy = normal_modes(noisy, [1.0], hessian_unit="j/m^2", remove_rigid_modes=False)
    assert np.allclose(r_sym.frequencies_cm1, r_noisy.frequencies_cm1, rtol=1.0e-14)

    with pytest.raises(ValueError, match="positive masses"):
        normal_modes(np.zeros((3, 3)), [])
    with pytest.raises(ValueError, match="positive masses"):
        normal_modes(np.zeros((3, 3)), [0.0])
    with pytest.raises(ValueError, match="positive masses"):
        normal_modes(np.zeros((3, 3)), [float("nan")])
    with pytest.raises(ValueError, match="shape"):
        normal_modes(np.zeros((4, 4)), [1.0])
    with pytest.raises(ValueError, match="symmetric"):
        normal_modes(np.array([[1.0, 2.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]), [1.0])
    with pytest.raises(ValueError, match="coordinates_angstrom are required"):
        normal_modes(np.zeros((3, 3)), [1.0], remove_rigid_modes=True)
    with pytest.raises(ValueError, match="coordinates must be finite"):
        normal_modes(
            np.zeros((3, 3)), [1.0], coordinates_angstrom=[[0.0, 0.0]], remove_rigid_modes=True
        )
    with pytest.raises(ValueError, match="gradient must be finite"):
        normal_modes(
            np.zeros((3, 3)),
            [1.0],
            coordinates_angstrom=[[0.0, 0.0, 0.0]],
            gradient=[1.0, 2.0],
        )
    with pytest.raises(ValueError, match="zero_threshold_cm1"):
        normal_modes(
            np.zeros((3, 3)), [1.0], remove_rigid_modes=False, zero_threshold_cm1=-1.0
        )
    with pytest.raises(ValueError, match="unsupported Hessian unit"):
        normal_modes(
            np.zeros((3, 3)),
            [1.0],
            hessian_unit="ev/angstrom^2",  # type: ignore[arg-type]
            remove_rigid_modes=False,
        )
