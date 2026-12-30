from __future__ import annotations

import math
from dataclasses import FrozenInstanceError, replace

import pytest

from pyrate.models import (
    Atom,
    CalculationOptions,
    ElectronicState,
    HinderedRotor,
    PathPoint,
    Reaction,
    ReactionPath,
    Species,
    TunnelingProfile,
)


def _make_atomic_species(
    name: str = "Ar",
    *,
    energy: float = 0.0,
    freqs: tuple[float, ...] = (),
) -> Species:
    return Species(
        name=name,
        mass_amu_override=40.0,
        rotor_type="atomic",
        electronic_energy_kj_mol=energy,
        frequencies_cm1=freqs,
    )


def test_atom_construction_conventions_isotopes_and_immutability() -> None:
    h_atom = Atom("H'", 1.0, -2.0, 3.5)
    assert h_atom.symbol == "H"
    assert h_atom.coordinates_angstrom == (1.0, -2.0, 3.5)
    assert math.isclose(h_atom.mass_amu, 1.00784, rel_tol=1.0e-12)

    c13 = Atom("13C", 0.0, 0.0, 0.0, mass_convention="POLYRATE")
    assert c13.symbol == "C"
    assert c13.mass_convention == "polyrate"
    assert math.isclose(c13.mass_amu, 13.00335483507, rel_tol=1.0e-12)

    moved = replace(c13, z_angstrom=1.25)
    assert moved.coordinates_angstrom == (0.0, 0.0, 1.25)
    assert math.isclose(moved.mass_amu, c13.mass_amu, rel_tol=1.0e-15)

    with pytest.raises(FrozenInstanceError):
        moved.x_angstrom = 9.0  # type: ignore[misc]


def test_atom_from_mapping_and_validation_errors() -> None:
    from_elem = Atom.from_mapping(
        {"element": "Cl2", "coordinates_angstrom": [0.0, 1.0, 2.0], "label": "Cl_b"},
        default_mass_convention="polyrate",
    )
    assert from_elem.symbol == "Cl"
    assert from_elem.label == "Cl_b"
    assert math.isclose(from_elem.mass_amu, 34.96885, rel_tol=1.0e-12)

    # Regression: missing symbol must not coerce None -> "None" -> "N" (nitrogen)
    with pytest.raises(ValueError, match="symbol"):
        Atom.from_mapping({"xyz": [0.0, 0.0, 0.0]})

    # String of length 3 must not be unpacked as [x, y, z]
    with pytest.raises(ValueError, match="list or tuple"):
        Atom.from_mapping({"symbol": "H", "xyz": "123"})

    with pytest.raises(ValueError, match="both 'xyz' and 'coordinates_angstrom'"):
        Atom.from_mapping(
            {"symbol": "H", "xyz": [0.0, 0.0, 0.0], "coordinates_angstrom": [0.0, 0.0, 0.0]}
        )

    with pytest.raises(ValueError, match=r"xyz = \[x, y, z\]"):
        Atom.from_mapping({"symbol": "H", "xyz": [0.0, 1.0]})

    with pytest.raises(ValueError, match="unknown key 'mass'"):
        Atom.from_mapping({"symbol": "H", "xyz": [0.0, 0.0, 0.0], "mass": 1.0})

    for bad_coord in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError, match="finite"):
            Atom("H", bad_coord, 0.0, 0.0)

    with pytest.raises(ValueError, match="real number"):
        Atom("H", True, 0.0, 0.0)

    for bad_mass in (0.0, -1.5, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="positive|finite"):
            Atom("H", 0.0, 0.0, 0.0, mass_amu=bad_mass)

    with pytest.raises(ValueError, match="mass_convention"):
        Atom("H", 0.0, 0.0, 0.0, mass_amu=1.0, mass_convention="invalid")

    with pytest.raises(ValueError, match="empty"):
        Atom("   ", 0.0, 0.0, 0.0)

    with pytest.raises(ValueError, match="atom label"):
        Atom("H", 0.0, 0.0, 0.0, label="  ")


def test_electronic_state_validation_and_multiplicity_alias() -> None:
    s1 = ElectronicState.from_mapping({"multiplicity": 3, "energy_kj_mol": 12.5})
    assert s1.degeneracy == 3
    assert s1.energy_kj_mol == 12.5

    with pytest.raises(ValueError, match="both 'degeneracy' and 'multiplicity'"):
        ElectronicState.from_mapping({"degeneracy": 2, "multiplicity": 2})

    for bad_deg in (0, -2, True, 1.5):
        with pytest.raises(ValueError, match="degeneracy|integer"):
            ElectronicState(degeneracy=bad_deg)  # type: ignore[arg-type]

    for bad_energy in (-0.1, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="negative|finite"):
            ElectronicState(degeneracy=1, energy_kj_mol=bad_energy)

    with pytest.raises(ValueError, match="unknown key"):
        ElectronicState.from_mapping({"degeneracy": 1, "splitting": 5.0})


def test_hindered_rotor_validation() -> None:
    rotor = HinderedRotor.from_mapping(
        {
            "frequency_cm1": 150.0,
            "barrier_kj_mol": 10.0,
            "symmetry_number": 3,
            "moment_amu_angstrom2": 2.5,
            "replaces_lowest_frequency": True,
            "scheme": "BES0",
        }
    )
    assert rotor.frequency_cm1 == 150.0
    assert rotor.symmetry_number == 3
    assert rotor.replaces_lowest_frequency is True

    with pytest.raises(ValueError, match="frequency_cm1"):
        HinderedRotor.from_mapping({"barrier_kj_mol": 5.0})

    with pytest.raises(ValueError, match="scheme"):
        HinderedRotor.from_mapping({"frequency_cm1": 100.0, "scheme": "unknown"})

    with pytest.raises(ValueError, match="positive"):
        HinderedRotor(frequency_cm1=0.0, barrier_kj_mol=5.0)

    with pytest.raises(ValueError, match="negative"):
        HinderedRotor(frequency_cm1=100.0, barrier_kj_mol=-1.0)

    with pytest.raises(ValueError, match="symmetry_number"):
        HinderedRotor(frequency_cm1=100.0, barrier_kj_mol=5.0, symmetry_number=0)

    with pytest.raises(ValueError, match="moment_amu_angstrom2"):
        HinderedRotor(
            frequency_cm1=100.0,
            barrier_kj_mol=5.0,
            moment_amu_angstrom2=0.0,
        )

    with pytest.raises(ValueError, match="boolean"):
        HinderedRotor.from_mapping(
            {"frequency_cm1": 100.0, "replaces_lowest_frequency": "false"}
        )


def test_species_cached_properties_and_from_mapping() -> None:
    sp = Species.from_mapping(
        {
            "name": "TS-complex",
            "atoms": [
                {"symbol": "H", "xyz": [-0.8, 0.0, 0.0]},
                {"symbol": "H", "xyz": [0.0, 0.0, 0.0]},
                {"symbol": "H", "xyz": [0.8, 0.0, 0.0]},
            ],
            "energy_kj_mol": 40.5,
            "frequencies_cm1": [40.0, 1000.0, 0.0],
            "imaginary_frequency_cm1": 1200.0,
            "frequency_scale": 0.95,
            "frequency_floor_cm1": 80.0,
            "multiplicity": 2,
            "symmetry_number": 2,
            "rotor_type": "LINEAR",
            "anharmonicities_cm1": [5.0, 15.0],
            "metadata": {"level": "CCSD(T)"},
        }
    )
    assert sp.rotor_type == "linear"
    assert sp.electronic_states[0].degeneracy == 2
    assert sp.positive_frequencies_cm1 == (80.0, 950.0)
    assert sp.imaginary_frequencies_cm1 == (-1140.0,)
    assert math.isclose(sp.mass_amu, 3.0 * 1.00784, rel_tol=1.0e-12)
    assert sp.metadata["level"] == "CCSD(T)"

    rescaled = replace(sp, frequency_scale=1.0, frequency_floor_cm1=None)
    assert rescaled.positive_frequencies_cm1 == (40.0, 1000.0)
    assert rescaled.imaginary_frequencies_cm1 == (-1200.0,)


def test_species_validation_invariants() -> None:
    with pytest.raises(ValueError, match="empty"):
        _make_atomic_species("   ")

    with pytest.raises(ValueError, match="coincident atoms"):
        Species(
            name="overlap",
            atoms=(Atom("H", 0.0, 0.0, 0.0), Atom("H", 0.0, 0.0, 0.0)),
            rotor_type="linear",
        )

    with pytest.raises(ValueError, match="single-atom"):
        Species(name="H", atoms=(Atom("H", 0.0, 0.0, 0.0),), rotor_type="linear")

    with pytest.raises(ValueError, match="diatomic"):
        Species(
            name="H2",
            atoms=(Atom("H", 0.0, 0.0, 0.0), Atom("H", 0.0, 0.0, 0.74)),
            rotor_type="nonlinear",
        )

    with pytest.raises(ValueError, match="3 positive moments"):
        Species(
            name="bad-nonlin",
            mass_amu_override=20.0,
            rotor_type="nonlinear",
            moments_of_inertia_amu_a2=(10.0, 15.0),
        )

    with pytest.raises(ValueError, match="positive moment"):
        Species(
            name="bad-lin",
            mass_amu_override=20.0,
            rotor_type="linear",
            moments_of_inertia_amu_a2=(0.0,),
        )

    with pytest.raises(ValueError, match="requires atoms or mass_amu"):
        Species(name="empty-sp")

    with pytest.raises(ValueError, match="moments_of_inertia_amu_a2"):
        Species(name="no-moments", mass_amu_override=12.0)

    with pytest.raises(ValueError, match="sequence of numbers"):
        Species(
            name="str-freq",
            mass_amu_override=10.0,
            rotor_type="atomic",
            frequencies_cm1="1000",  # type: ignore[arg-type]
        )

    with pytest.raises(ValueError, match="anharmonicities_cm1"):
        Species(
            name="too-many-anharm",
            mass_amu_override=10.0,
            rotor_type="atomic",
            frequencies_cm1=(1000.0,),
            anharmonicities_cm1=(10.0, 20.0),
        )

    with pytest.raises(ValueError, match="imaginary_frequency_cm1 must be nonzero"):
        Species.from_mapping(
            {
                "name": "ts",
                "mass_amu": 10.0,
                "rotor_type": "atomic",
                "imaginary_frequency_cm1": 0.0,
            }
        )

    with pytest.raises(ValueError, match="cannot combine"):
        Species.from_mapping(
            {
                "name": "sp",
                "mass_amu": 10.0,
                "rotor_type": "atomic",
                "electronic_degeneracy": 2,
                "multiplicity": 2,
            }
        )

    with pytest.raises(ValueError, match="both 'electronic_energy_kj_mol' and 'energy_kj_mol'"):
        Species.from_mapping(
            {
                "name": "sp",
                "mass_amu": 10.0,
                "rotor_type": "atomic",
                "electronic_energy_kj_mol": 1.0,
                "energy_kj_mol": 1.0,
            }
        )


def test_path_point_and_reaction_path_sorting_and_validation() -> None:
    p_pos = PathPoint(0.5, _make_atomic_species("p+", energy=20.0))
    p_neg = PathPoint(-0.5, _make_atomic_species("p-", energy=15.0))
    p_zero = PathPoint.from_mapping(
        {
            "coordinate": 0.0,
            "name": "p0",
            "mass_amu": 40.0,
            "rotor_type": "atomic",
            "electronic_energy_kj_mol": 30.0,
            "effective_mass_amu": 0.85,
            "curvatures_bohr_inv": [0.1, 0.2],
        },
        index=0,
    )
    path = ReactionPath(points=(p_pos, p_neg, p_zero), coordinate_unit="BOHR", reduced_mass_amu=1.5)
    assert [pt.coordinate for pt in path.points] == [-0.5, 0.0, 0.5]
    assert path.coordinate_unit == "bohr"
    assert path.points[1].effective_mass_amu == 0.85

    with pytest.raises(ValueError, match="at least three points"):
        ReactionPath(points=(p_neg, p_pos))

    with pytest.raises(ValueError, match="unique"):
        ReactionPath(points=(p_neg, PathPoint(-0.5, _make_atomic_species()), p_pos))

    with pytest.raises(ValueError, match="coordinate_unit"):
        ReactionPath(points=(p_neg, p_zero, p_pos), coordinate_unit="nm")

    with pytest.raises(ValueError, match="reduced_mass_amu"):
        ReactionPath(points=(p_neg, p_zero, p_pos), reduced_mass_amu=0.0)

    with pytest.raises(ValueError, match="requires 'coordinate'"):
        PathPoint.from_mapping({"mass_amu": 10.0, "rotor_type": "atomic"}, index=1)

    # Mismatched explicit geometry shapes along path
    sp2 = Species("two", atoms=(Atom("H", 0.0, 0.0, 0.0), Atom("H", 0.0, 0.0, 0.8)))
    sp3 = Species(
        "three",
        atoms=(Atom("H", -0.8, 0.0, 0.0), Atom("H", 0.0, 0.0, 0.0), Atom("H", 0.8, 0.0, 0.0)),
    )
    with pytest.raises(ValueError, match="matching atom counts"):
        ReactionPath(points=(PathPoint(-1.0, sp2), PathPoint(0.0, sp3), PathPoint(1.0, sp3)))


def test_tunneling_profile_validation() -> None:
    prof = TunnelingProfile.from_mapping(
        {
            "coordinates_angstrom": [-1.0, 0.0, 1.0],
            "energies_kj_mol": [0.0, 30.0, 2.0],
            "reduced_mass_amu": 1.008,
            "energy_grid_points": 100,
            "effective_masses_amu": [1.0, 0.75, 1.0],
        }
    )
    assert prof.energy_grid_points == 100
    assert prof.effective_masses_amu == (1.0, 0.75, 1.0)

    with pytest.raises(ValueError, match="at least 3 points"):
        TunnelingProfile((-1.0, 1.0), (0.0, 10.0), reduced_mass_amu=1.0)

    with pytest.raises(ValueError, match="strictly increasing"):
        TunnelingProfile((-1.0, 0.0, 0.0), (0.0, 10.0, 0.0), reduced_mass_amu=1.0)

    with pytest.raises(ValueError, match="at least 20"):
        TunnelingProfile(
            (-1.0, 0.0, 1.0), (0.0, 10.0, 0.0), reduced_mass_amu=1.0, energy_grid_points=10
        )

    with pytest.raises(ValueError, match="effective_masses_amu must match"):
        TunnelingProfile(
            (-1.0, 0.0, 1.0),
            (0.0, 10.0, 0.0),
            reduced_mass_amu=1.0,
            effective_masses_amu=(1.0, 0.8),
        )

    with pytest.raises(ValueError, match="requires 'reduced_mass_amu'"):
        TunnelingProfile.from_mapping(
            {"coordinates_angstrom": [-1.0, 0.0, 1.0], "energies_kj_mol": [0.0, 10.0, 0.0]}
        )


def test_reaction_and_calculation_options_validation() -> None:
    h1 = Species("H", atoms=(Atom("H", 0.0, 0.0, 0.0),))
    h2 = Species("H2", atoms=(Atom("H", 0.0, 0.0, 0.0), Atom("H", 0.0, 0.0, 0.74)))
    h3_ts = Species(
        "H3_TS",
        atoms=(Atom("H", -0.9, 0.0, 0.0), Atom("H", 0.0, 0.0, 0.0), Atom("H", 0.9, 0.0, 0.0)),
        frequencies_cm1=(1000.0, 600.0, 600.0, -1500.0),
    )
    rxn = Reaction(reactants=(h1, h2), transition_state=h3_ts, products=(h2, h1))
    assert rxn.molecularity == 2

    with pytest.raises(ValueError, match="at least one reactant"):
        Reaction(reactants=(), transition_state=h3_ts)

    with pytest.raises(NotImplementedError):
        Reaction(reactants=(h1, h1, h1), transition_state=h3_ts)

    with pytest.raises(ValueError, match="at most one imaginary"):
        Reaction(
            reactants=(_make_atomic_species(),),
            transition_state=_make_atomic_species("ts2", freqs=(-500.0, -300.0)),
        )

    # Atom count mismatch between reactants (1+1=2) and TS (3)
    with pytest.raises(ValueError, match="reactant atom count"):
        Reaction(reactants=(h1, h1), transition_state=h3_ts)

    # Atom count mismatch between products (1) and TS (3)
    with pytest.raises(ValueError, match="product atom count"):
        Reaction(reactants=(h1, h2), transition_state=h3_ts, products=(h1,))

    opts = CalculationOptions(
        temperatures_k=(200.0, 300.0),
        method="CVT",
        tunneling="SCT",
        output_rate_unit="cm³ molecule⁻¹ s⁻¹".replace("⁻¹", "^-1"),
    )
    assert opts.method == "cvt"
    assert opts.tunneling == "sct"

    for bad_temps in ((), (300.0, 0.0), (-100.0,), (float("nan"),), (float("inf"),)):
        with pytest.raises(ValueError, match="positive|finite"):
            CalculationOptions(temperatures_k=bad_temps)

    with pytest.raises(ValueError, match="method must be one of"):
        CalculationOptions(temperatures_k=(300.0,), method="rrkm")

    with pytest.raises(ValueError, match="tunneling must be one of"):
        CalculationOptions(temperatures_k=(300.0,), tunneling="lct")

    with pytest.raises(ValueError, match="unsupported output_rate_unit|cannot be empty"):
        CalculationOptions(temperatures_k=(300.0,), output_rate_unit="fortnights^-1")

    with pytest.raises(ValueError, match="wkb tunneling requires a tunneling profile"):
        CalculationOptions(temperatures_k=(300.0,), tunneling="wkb")


def test_additional_model_branch_validations() -> None:
    # Default electronic_states when empty tuple passed directly
    sp_default_elec = Species(
        name="Ar", mass_amu_override=40.0, rotor_type="atomic", electronic_states=()
    )
    assert sp_default_elec.electronic_states == (ElectronicState(),)

    with pytest.raises(ValueError, match="electronic_states cannot be empty"):
        Species.from_mapping(
            {
                "name": "Ar",
                "mass_amu": 40.0,
                "rotor_type": "atomic",
                "electronic_states": [],
            }
        )

    with pytest.raises(ValueError, match="frequency_scale"):
        Species(name="Ar", mass_amu_override=40.0, rotor_type="atomic", frequency_scale=0.0)

    with pytest.raises(ValueError, match="frequency_floor_cm1"):
        Species(name="Ar", mass_amu_override=40.0, rotor_type="atomic", frequency_floor_cm1=-1.0)

    with pytest.raises(ValueError, match="rotor_type must be"):
        Species(name="Ar", mass_amu_override=40.0, rotor_type="spherical")

    with pytest.raises(ValueError, match="1, 2, or 3 values"):
        Species(
            name="Ar",
            mass_amu_override=40.0,
            moments_of_inertia_amu_a2=(1.0, 2.0, 3.0, 4.0),
        )

    with pytest.raises(ValueError, match="cannot be negative"):
        Species(
            name="Ar",
            mass_amu_override=40.0,
            moments_of_inertia_amu_a2=(-1.0,),
        )

    with pytest.raises(ValueError, match="mass_amu must be positive"):
        Species(name="Ar", mass_amu_override=-5.0, rotor_type="atomic")

    with pytest.raises(ValueError, match="anharmonicities_cm1 values cannot be negative"):
        Species(
            name="Ar",
            mass_amu_override=40.0,
            rotor_type="atomic",
            frequencies_cm1=(1000.0,),
            anharmonicities_cm1=(-5.0,),
        )

    with pytest.raises(ValueError, match="effective_mass_amu must be positive"):
        PathPoint(0.0, sp_default_elec, effective_mass_amu=0.0)

    with pytest.raises(ValueError, match="reduced_mass_amu must be positive"):
        TunnelingProfile((-1.0, 0.0, 1.0), (0.0, 10.0, 0.0), reduced_mass_amu=-1.0)

    with pytest.raises(ValueError, match="effective_masses_amu values must be positive"):
        TunnelingProfile(
            (-1.0, 0.0, 1.0),
            (0.0, 10.0, 0.0),
            reduced_mass_amu=1.0,
            effective_masses_amu=(1.0, 0.0, 1.0),
        )

    with pytest.raises(ValueError, match="standard pressure must be positive"):
        Reaction(
            reactants=(sp_default_elec,),
            transition_state=sp_default_elec,
            standard_pressure_pa=0.0,
        )

    # Path point atom count mismatch against TS
    h1 = Species("H", atoms=(Atom("H", 0.0, 0.0, 0.0),))
    h2 = Species("H2", atoms=(Atom("H", 0.0, 0.0, 0.0), Atom("H", 0.0, 0.0, 0.74)))
    h3_ts = Species(
        "H3",
        atoms=(Atom("H", -0.8, 0.0, 0.0), Atom("H", 0.0, 0.0, 0.0), Atom("H", 0.8, 0.0, 0.0)),
    )
    bad_path = ReactionPath((PathPoint(-1.0, h2), PathPoint(0.0, h2), PathPoint(1.0, h2)))
    with pytest.raises(ValueError, match="reaction-path point .* atom count"):
        Reaction(reactants=(h1, h2), transition_state=h3_ts, path=bad_path)
