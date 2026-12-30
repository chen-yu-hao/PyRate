from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest

from pyrate.geometry import (
    center_of_mass_angstrom,
    classify_rotor,
    inertia_tensor_amu_a2,
    principal_moments_amu_a2,
    rotor_geometry,
)
from pyrate.models import Atom, Species


def test_h2_is_linear() -> None:
    species = Species(
        name="H2",
        atoms=(
            Atom("H", -0.37, 0.0, 0.0),
            Atom("H", 0.37, 0.0, 0.0),
        ),
        frequencies_cm1=(4401.0,),
        symmetry_number=2,
    )
    moments = principal_moments_amu_a2(species.atoms)
    assert moments[0] == 0.0
    assert math.isclose(moments[1], moments[2], rel_tol=1.0e-12)
    assert rotor_geometry(species).rotor_type == "linear"


def test_supplied_moments_without_geometry() -> None:
    species = Species(
        name="model",
        mass_amu_override=28.0,
        moments_of_inertia_amu_a2=(10.0, 15.0, 20.0),
        rotor_type="auto",
    )
    assert rotor_geometry(species).rotor_type == "nonlinear"


def test_atomic_model_without_geometry() -> None:
    species = Species(name="H", mass_amu_override=1.0, rotor_type="atomic")
    geometry = rotor_geometry(species)
    assert geometry.rotor_type == "atomic"
    assert geometry.moments_amu_a2 == (0.0, 0.0, 0.0)


def test_center_of_mass_and_rigid_motion_invariance() -> None:
    # Water-like geometry in xy plane
    atoms = (
        Atom("O", 0.0, 0.0, 0.0, mass_amu=16.0),
        Atom("H", 0.757, 0.586, 0.0, mass_amu=1.0),
        Atom("H", -0.757, 0.586, 0.0, mass_amu=1.0),
    )
    com = center_of_mass_angstrom(atoms)
    assert math.isclose(float(com[0]), 0.0, abs_tol=1.0e-15)
    assert math.isclose(float(com[1]), 2.0 * 0.586 / 18.0, rel_tol=1.0e-14)
    assert math.isclose(float(com[2]), 0.0, abs_tol=1.0e-15)

    # Rotate by an arbitrary SO(3) matrix and translate far from the origin
    q, _ = np.linalg.qr(np.array([[1.2, -0.7, 0.4], [0.5, 1.1, -0.9], [-0.3, 0.8, 1.3]]))
    if np.linalg.det(q) < 0.0:
        q[:, 0] *= -1.0
    shift = np.array([250.0, -410.0, 95.0])

    transformed_list: list[Atom] = []
    for a in atoms:
        pos = q @ np.asarray(a.coordinates_angstrom, dtype=np.float64) + shift
        transformed_list.append(
            Atom(a.symbol, float(pos[0]), float(pos[1]), float(pos[2]), mass_amu=a.mass_amu)
        )
    transformed = tuple(transformed_list)
    ref_moments = principal_moments_amu_a2(atoms)
    rot_moments = principal_moments_amu_a2(transformed)
    for m_ref, m_rot in zip(ref_moments, rot_moments, strict=True):
        assert math.isclose(m_ref, m_rot, rel_tol=1.0e-11)


def test_analytical_co2_and_ch4_principal_moments() -> None:
    r_co = 1.16
    co2 = (
        Atom("O", 0.0, 0.0, -r_co, mass_amu=16.0),
        Atom("C", 0.0, 0.0, 0.0, mass_amu=12.0),
        Atom("O", 0.0, 0.0, r_co, mass_amu=16.0),
    )
    m_co2 = principal_moments_amu_a2(co2)
    expected_co2 = 2.0 * 16.0 * (r_co**2)
    assert m_co2[0] == 0.0
    assert math.isclose(m_co2[1], expected_co2, rel_tol=1.0e-14)
    assert math.isclose(m_co2[2], expected_co2, rel_tol=1.0e-14)

    # Regular tetrahedron CH4: vertices at (+/-a, +/-a, +/-a) with even minus count
    a = 1.09 / math.sqrt(3.0)
    ch4 = (
        Atom("C", 0.0, 0.0, 0.0, mass_amu=12.0),
        Atom("H", a, a, a, mass_amu=1.0),
        Atom("H", a, -a, -a, mass_amu=1.0),
        Atom("H", -a, a, -a, mass_amu=1.0),
        Atom("H", -a, -a, a, mass_amu=1.0),
    )
    tensor = inertia_tensor_amu_a2(ch4)
    assert np.allclose(tensor, tensor.T, atol=1.0e-15)
    m_ch4 = principal_moments_amu_a2(ch4)
    expected_ch4 = (8.0 / 3.0) * 1.0 * (1.09**2)
    for m_val in m_ch4:
        assert math.isclose(m_val, expected_ch4, rel_tol=1.0e-13)


def test_classify_rotor_edge_cases_and_supplied_two_moments() -> None:
    # Unsorted linear tuple must still be recognized as linear
    assert classify_rotor((18.0, 0.0, 18.0), atom_count=3) == "linear"
    # Single atom or all-zero moments -> atomic
    assert classify_rotor((10.0, 10.0, 10.0), atom_count=1) == "atomic"
    assert classify_rotor((0.0, 0.0, 0.0), atom_count=3) == "atomic"
    assert classify_rotor((0.0, 0.0, 1.0e-15), atom_count=2) == "atomic"

    # Coincident multi-atom geometry degrades gracefully to atomic
    coincident = Species(
        name="coincident",
        atoms=(Atom("H", 1.0, 2.0, 3.0), Atom("H", 1.0, 2.0, 3.0)),
    )
    geom_coinc = rotor_geometry(coincident)
    assert geom_coinc.rotor_type == "atomic"
    assert geom_coinc.moments_amu_a2 == (0.0, 0.0, 0.0)

    # Supplied 2 moments: both (0.0, I) and (I, I) represent linear rotor
    sp_zero_i = Species(
        name="lin2a", mass_amu_override=28.0, moments_of_inertia_amu_a2=(0.0, 14.5)
    )
    sp_ii = Species(
        name="lin2b", mass_amu_override=28.0, moments_of_inertia_amu_a2=(14.5, 14.5)
    )
    assert rotor_geometry(sp_zero_i) == rotor_geometry(sp_ii)
    assert rotor_geometry(sp_zero_i).rotor_type == "linear"
    assert rotor_geometry(sp_zero_i).moments_amu_a2 == (0.0, 14.5, 14.5)


def test_geometry_validation_errors() -> None:
    with pytest.raises(ValueError, match="at least one atom"):
        center_of_mass_angstrom(())
    with pytest.raises(ValueError, match="at least one atom"):
        inertia_tensor_amu_a2(())

    bad_mass_atom = SimpleNamespace(mass_amu=0.0, coordinates_angstrom=(0.0, 0.0, 0.0))
    with pytest.raises(ValueError, match="positive"):
        center_of_mass_angstrom((bad_mass_atom,))  # type: ignore[arg-type]

    nan_coord_atom = SimpleNamespace(
        mass_amu=1.0, coordinates_angstrom=(0.0, float("nan"), 0.0)
    )
    with pytest.raises(ValueError, match="finite"):
        inertia_tensor_amu_a2((nan_coord_atom,))  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="tolerance"):
        classify_rotor((0.0, 10.0, 10.0), 2, tolerance=-1.0e-5)
    with pytest.raises(ValueError, match="non-negative finite"):
        classify_rotor((-1.0, 10.0, 10.0), 3)
    with pytest.raises(ValueError, match="non-negative finite"):
        classify_rotor((0.0, float("nan"), 10.0), 3)
    with pytest.raises(ValueError, match="unphysical principal moments"):
        classify_rotor((0.0, 0.0, 10.0), 3)
