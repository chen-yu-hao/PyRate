from __future__ import annotations

import math

import pytest

from pyrate.constants import (
    AMU_ELECTRON_MASS,
    AMU_KG,
    ANGSTROM_M,
    AVOGADRO_MOL,
    BOHR_ANGSTROM,
    BOLTZMANN_J_K,
    CAL_TO_J,
    HARTREE_CM1,
    HARTREE_J,
    HARTREE_KCAL_MOL,
    HARTREE_KJ_MOL,
    KCAL_TO_J,
    KCAL_TO_KJ,
    LIGHT_SPEED_M_S,
    PLANCK_J_S,
    WAVENUMBER_TO_J,
    WAVENUMBER_TO_KJ_MOL,
    standard_concentration_mol_m3,
    standard_volume_per_molecule_m3,
)
from pyrate.elements import atomic_mass_amu, atomic_number, canonical_symbol
from pyrate.models import Atom, ElectronicState, HinderedRotor, Species
from pyrate.partition import (
    _scaled_bessel_i0,
    frequency_energy_j_per_molecule,
    hindered_rotor_log_correction,
    log_electronic_partition,
    log_rotational_partition,
    log_translational_partition,
    log_vibrational_partition,
    molecular_partition_function,
    morse_mode_log_partition,
    partition_components,
    standard_gibbs_energy_kj_mol,
    zero_point_energy_kj_mol,
)


def test_codata_constants_and_standard_state_helpers() -> None:
    assert math.isclose(HARTREE_KJ_MOL, 2625.4996394799, rel_tol=1.0e-11)
    assert math.isclose(HARTREE_KCAL_MOL, 627.5094740631, rel_tol=1.0e-11)
    assert math.isclose(HARTREE_CM1, 219474.63136320, rel_tol=1.0e-11)
    assert math.isclose(BOHR_ANGSTROM, 0.529177210903, rel_tol=1.0e-12)
    assert math.isclose(AMU_ELECTRON_MASS, 1822.888486209, rel_tol=1.0e-10)
    assert KCAL_TO_J == 4184.0
    assert KCAL_TO_KJ == CAL_TO_J
    assert math.isclose(HARTREE_CM1 * WAVENUMBER_TO_J, HARTREE_J, rel_tol=1.0e-15)

    c0 = standard_concentration_mol_m3(298.15)
    v0 = standard_volume_per_molecule_m3(298.15)
    assert math.isclose(c0 * v0 * AVOGADRO_MOL, 1.0, rel_tol=1.0e-15)

    for bad in (0.0, -10.0, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            standard_concentration_mol_m3(bad)
        with pytest.raises(ValueError):
            standard_concentration_mol_m3(300.0, bad)
        with pytest.raises(ValueError):
            standard_volume_per_molecule_m3(bad)
        with pytest.raises(ValueError):
            standard_volume_per_molecule_m3(300.0, bad)


def test_elements_atomic_numbers_heavy_symbols_and_errors() -> None:
    assert canonical_symbol(6) == "C"
    assert canonical_symbol(" 6 ") == "C"
    assert canonical_symbol("17") == "Cl"
    assert canonical_symbol("  cl2 ") == "Cl"
    assert canonical_symbol("h'") == "H"
    assert canonical_symbol("d") == "D"
    assert canonical_symbol("t") == "T"
    assert canonical_symbol("HA") == "H"
    # Two-letter IUPAC elements must never collapse to their first letter
    for two_letter in ("Hf", "Bi", "Os", "Ir", "Ta", "Tl", "U", "Og"):
        assert canonical_symbol(two_letter) == two_letter
        assert atomic_mass_amu(two_letter) > 150.0

    assert atomic_number("C") == 6
    assert atomic_number("13C") == 6
    assert atomic_number("D") == 1
    assert atomic_number(17) == 17
    assert math.isclose(atomic_mass_amu(6, mass_convention="polyrate"), 12.0, rel_tol=1.0e-15)
    assert math.isclose(atomic_mass_amu(" 6 ", mass_convention=" IUPAC "), 12.011, rel_tol=1.0e-12)

    # Custom exotic label works with explicit mass_amu
    muonium = Atom("Mu", 0.0, 0.0, 0.0, mass_amu=0.1134289)
    assert muonium.symbol == "Mu"
    assert math.isclose(muonium.mass_amu, 0.1134289)

    with pytest.raises(ValueError, match="mass_convention"):
        atomic_mass_amu("13C", mass_convention="bogus")
    with pytest.raises(ValueError, match="isotope"):
        atomic_mass_amu("999C")
    with pytest.raises(ValueError, match="unknown element"):
        atomic_mass_amu("13Xx")
    with pytest.raises(ValueError, match="no built-in mass"):
        atomic_mass_amu("Mu")
    with pytest.raises(ValueError, match="between 1 and 118"):
        canonical_symbol(0)
    with pytest.raises(ValueError, match="between 1 and 118"):
        canonical_symbol("119")
    with pytest.raises(ValueError, match="empty"):
        canonical_symbol("   ")
    with pytest.raises(ValueError, match="invalid atom label"):
        canonical_symbol(True)


def test_harmonic_partition_single_mode() -> None:
    species = Species(
        name="oscillator",
        mass_amu_override=10.0,
        rotor_type="atomic",
        frequencies_cm1=(1000.0,),
    )
    temperature = 300.0
    x = PLANCK_J_S * LIGHT_SPEED_M_S * 100.0 * 1000.0 / (BOLTZMANN_J_K * temperature)
    expected = -math.log1p(-math.exp(-x))
    assert math.isclose(
        log_vibrational_partition(species, temperature), expected, rel_tol=1.0e-13
    )


def test_zero_point_energy() -> None:
    species = Species(
        name="two modes",
        mass_amu_override=10.0,
        rotor_type="atomic",
        frequencies_cm1=(500.0, 1000.0, -200.0),
    )
    assert math.isclose(
        zero_point_energy_kj_mol(species),
        0.5 * 1500.0 * WAVENUMBER_TO_KJ_MOL,
        rel_tol=1.0e-14,
    )
    no_zpe = Species(
        name="no-zpe",
        mass_amu_override=10.0,
        rotor_type="atomic",
        frequencies_cm1=(500.0, 1000.0),
        include_zpe=False,
    )
    assert zero_point_energy_kj_mol(no_zpe) == 0.0


def test_rotational_symmetry_number_and_quasi_linear_inertia() -> None:
    asymmetric = Species(
        name="AB",
        mass_amu_override=28.0,
        rotor_type="linear",
        moments_of_inertia_amu_a2=(10.0,),
        symmetry_number=1,
    )
    symmetric = Species(
        name="A2",
        mass_amu_override=28.0,
        rotor_type="linear",
        moments_of_inertia_amu_a2=(10.0,),
        symmetry_number=2,
    )
    difference = log_rotational_partition(asymmetric, 300.0) - log_rotational_partition(
        symmetric, 300.0
    )
    assert math.isclose(difference, math.log(2.0), rel_tol=1.0e-13)

    # Regression test: linear rotor with small residual I_a > 6e-6 amu*A^2 (> 1e-52 kg*m^2)
    # must average only the two perpendicular moments (500.0, 500.0), never I_a.
    ideal_lin = Species(
        name="I2-ideal",
        mass_amu_override=254.0,
        rotor_type="linear",
        moments_of_inertia_amu_a2=(0.0, 500.0, 500.0),
    )
    noisy_lin = Species(
        name="I2-noisy",
        mass_amu_override=254.0,
        rotor_type="auto",
        moments_of_inertia_amu_a2=(2.0e-5, 500.0, 500.0),
    )
    assert math.isclose(
        log_rotational_partition(ideal_lin, 300.0),
        log_rotational_partition(noisy_lin, 300.0),
        rel_tol=1.0e-13,
    )


def test_partition_components_gibbs_and_extreme_temperatures() -> None:
    species = Species(
        name="nonlinear",
        mass_amu_override=30.0,
        rotor_type="nonlinear",
        moments_of_inertia_amu_a2=(10.0, 12.0, 15.0),
        frequencies_cm1=(300.0, 800.0, 1200.0),
    )
    components = partition_components(species, 500.0)
    assert math.isfinite(components.total)
    assert components.translational > 0.0
    as_map = components.as_dict()
    assert math.isclose(as_map["log_q_total"], components.total, rel_tol=1.0e-15)
    assert math.isfinite(standard_gibbs_energy_kj_mol(species, 500.0))
    assert molecular_partition_function(species, 500.0) > 1.0
    # Extreme high T does not raise OverflowError in molecular_partition_function
    assert molecular_partition_function(species, 1.0e60) == math.inf
    assert math.isclose(frequency_energy_j_per_molecule(-1000.0), 1000.0 * WAVENUMBER_TO_J)


def test_electronic_partition_shifted_ground_state_and_extreme_t() -> None:
    # Shifted ground state (minimum energy = 80 kJ/mol > 0) must not underflow at T = 0.5 K
    shifted = Species(
        name="shifted-elec",
        mass_amu_override=35.0,
        rotor_type="atomic",
        electronic_states=(
            ElectronicState(degeneracy=2, energy_kj_mol=95.0),
            ElectronicState(degeneracy=4, energy_kj_mol=80.0),
        ),
    )
    assert math.isclose(
        log_electronic_partition(shifted, 0.5), math.log(4.0), rel_tol=1.0e-14
    )
    assert math.isclose(
        log_electronic_partition(shifted, 1.0e9), math.log(6.0), rel_tol=1.0e-6
    )


def test_polyrate_mass_convention_and_isotopes() -> None:
    assert math.isclose(atomic_mass_amu("C", mass_convention="polyrate"), 12.0, rel_tol=1.0e-15)
    assert math.isclose(atomic_mass_amu("C", mass_convention="iupac"), 12.011, rel_tol=1.0e-12)
    assert math.isclose(atomic_mass_amu("2H"), 2.01410177812, rel_tol=1.0e-12)
    assert math.isclose(atomic_mass_amu("13C"), 13.00335483507, rel_tol=1.0e-12)
    assert math.isclose(atomic_mass_amu("37Cl"), 36.965902602, rel_tol=1.0e-12)

    atom_poly = Atom("Cl", 0.0, 0.0, 0.0, mass_convention="polyrate")
    atom_iupac = Atom("Cl", 0.0, 0.0, 0.0, mass_convention="iupac")
    assert math.isclose(atom_poly.mass_amu, 34.96885, rel_tol=1.0e-12)
    assert math.isclose(atom_iupac.mass_amu, 35.45, rel_tol=1.0e-12)


def test_frequency_scale_floor_and_morse_anharmonicity() -> None:
    harmonic = Species(
        name="harm",
        mass_amu_override=20.0,
        rotor_type="atomic",
        frequencies_cm1=(50.0, 1000.0),
        frequency_scale=0.9,
        frequency_floor_cm1=100.0,
    )
    assert harmonic.positive_frequencies_cm1 == (100.0, 900.0)

    anharmonic = Species(
        name="morse",
        mass_amu_override=20.0,
        rotor_type="atomic",
        frequencies_cm1=(1000.0,),
        anharmonicities_cm1=(25.0,),
    )
    zpe_harm = 0.5 * 1000.0 * WAVENUMBER_TO_KJ_MOL
    zpe_morse = (0.5 * 1000.0 - 0.25 * 25.0) * WAVENUMBER_TO_KJ_MOL
    assert math.isclose(zero_point_energy_kj_mol(anharmonic), zpe_morse, rel_tol=1.0e-13)
    assert zero_point_energy_kj_mol(anharmonic) < zpe_harm
    # Anharmonic spacing lowers excited vibrational levels and increases Q_vib
    harm_single = Species(
        name="harm1", mass_amu_override=20.0, rotor_type="atomic", frequencies_cm1=(1000.0,)
    )
    assert log_vibrational_partition(anharmonic, 800.0) > log_vibrational_partition(
        harm_single, 800.0
    )

    # High-T / tiny anharmonicity (>512 bound levels) approaches harmonic oscillator
    morse_near_harm = morse_mode_log_partition(10.0, 1.0e-6, 5000.0)
    harm_high_t = morse_mode_log_partition(10.0, 0.0, 5000.0)
    assert math.isclose(morse_near_harm, harm_high_t, rel_tol=1.0e-3)


def test_hindered_rotor_pitzer_gwinn_correction() -> None:
    rotor = HinderedRotor(
        frequency_cm1=120.0,
        barrier_kj_mol=8.0,
        symmetry_number=3,
        moment_amu_angstrom2=3.2,
        replaces_lowest_frequency=True,
    )
    species_hr = Species(
        name="ethane-like",
        mass_amu_override=30.0,
        rotor_type="nonlinear",
        moments_of_inertia_amu_a2=(10.0, 25.0, 25.0),
        frequencies_cm1=(120.0, 900.0, 1400.0),
        hindered_rotors=(rotor,),
    )
    species_harm = Species(
        name="ethane-harm",
        mass_amu_override=30.0,
        rotor_type="nonlinear",
        moments_of_inertia_amu_a2=(10.0, 25.0, 25.0),
        frequencies_cm1=(120.0, 900.0, 1400.0),
    )
    corr = hindered_rotor_log_correction(rotor, 500.0)
    assert math.isfinite(corr)
    assert not math.isclose(
        log_vibrational_partition(species_hr, 500.0),
        log_vibrational_partition(species_harm, 500.0),
    )


def test_hindered_rotor_moment_and_frequency_forms_and_limits() -> None:
    """An explicit moment consistent with (frequency, barrier) must change nothing."""

    moment_amu_a2 = 3.0
    sigma = 3
    barrier_kj_mol = 12.0
    inertia = moment_amu_a2 * AMU_KG * ANGSTROM_M**2
    barrier_j = barrier_kj_mol * 1000.0 / AVOGADRO_MOL
    # Harmonic torsion frequency of V = (W / 2)(1 - cos(sigma * phi)).
    frequency_cm1 = (
        (sigma / (2.0 * math.pi)) * math.sqrt(barrier_j / (2.0 * inertia))
    ) / (LIGHT_SPEED_M_S * 100.0)
    with_moment = HinderedRotor(
        frequency_cm1=frequency_cm1,
        barrier_kj_mol=barrier_kj_mol,
        symmetry_number=sigma,
        moment_amu_angstrom2=moment_amu_a2,
    )
    without_moment = HinderedRotor(
        frequency_cm1=frequency_cm1, barrier_kj_mol=barrier_kj_mol, symmetry_number=sigma
    )
    for temperature in (0.01, 20.0, 100.0, 300.0, 1000.0, 5000.0):
        assert math.isclose(
            hindered_rotor_log_correction(with_moment, temperature),
            hindered_rotor_log_correction(without_moment, temperature),
            abs_tol=1.0e-14,
        )
    # Deep in the well the classical hindered rotor reduces to the classical oscillator.
    assert abs(hindered_rotor_log_correction(with_moment, 20.0)) < 0.02
    assert abs(hindered_rotor_log_correction(with_moment, 0.01)) < 1.0e-5

    # High-T free-rotor limit: q_HO(T) * exp(corr) -> Q_fr(T) = sqrt(8 pi^3 I k T) / (sigma h)
    t_high = 2_000_000.0
    sp_single_hr = Species(
        name="hr1",
        mass_amu_override=30.0,
        rotor_type="atomic",
        frequencies_cm1=(frequency_cm1,),
        hindered_rotors=(with_moment,),
    )
    q_hr_high = math.exp(log_vibrational_partition(sp_single_hr, t_high))
    q_fr_high = math.sqrt(8.0 * (math.pi**3) * inertia * BOLTZMANN_J_K * t_high) / (
        sigma * PLANCK_J_S
    )
    assert math.isclose(q_hr_high, q_fr_high, rel_tol=5.0e-4)

    # Truhlar and McClurg (1997; 1999 Erratum) schemes
    pg = hindered_rotor_log_correction(with_moment, 500.0, scheme="bes0")
    tr = hindered_rotor_log_correction(with_moment, 500.0, scheme="truhlar")
    mc = hindered_rotor_log_correction(with_moment, 500.0, scheme="mcclurg")
    assert mc > pg
    assert math.isfinite(tr)

    # McClurg 1999 Erratum verification:
    # 1) Free-rotor limit (r -> 0): (mc - pg) -> +x / 2 (exact harmonic ZPE cancellation)
    free_rotor = HinderedRotor(
        frequency_cm1=200.0,
        barrier_kj_mol=0.0,
        symmetry_number=3,
        moment_amu_angstrom2=3.0,
    )
    x_fr = (WAVENUMBER_TO_J * 200.0) / (BOLTZMANN_J_K * 100.0)
    mc_diff_fr = hindered_rotor_log_correction(
        free_rotor, 100.0, scheme="mcclurg"
    ) - hindered_rotor_log_correction(free_rotor, 100.0, scheme="bes0")
    assert math.isclose(mc_diff_fr, 0.5 * x_fr, rel_tol=1.0e-14)

    # 2) Moderate/deep-well Mathieu benchmark (nu=200 cm^-1, W=4 kJ/mol, sigma=3, T=100 K):
    #    x / (2 + 16*r) == +0.1001... (matching exact ln(Q_Mathieu / Q_PG) ~ +0.0992)
    mathieu_rotor = HinderedRotor(frequency_cm1=200.0, barrier_kj_mol=4.0, symmetry_number=3)
    r_val = (4.0 * 1000.0 / AVOGADRO_MOL) / (WAVENUMBER_TO_J * 200.0)
    mc_diff_well = hindered_rotor_log_correction(
        mathieu_rotor, 100.0, scheme="mcclurg"
    ) - hindered_rotor_log_correction(mathieu_rotor, 100.0, scheme="bes0")
    assert math.isclose(mc_diff_well, x_fr / (2.0 + 16.0 * r_val), rel_tol=1.0e-14)
    assert math.isclose(mc_diff_well, 0.1001, rel_tol=1.0e-3)

    # Double-precision Bessel I0 smoothness across u = 3.75 and u = 30.0
    assert _scaled_bessel_i0(0.0) == 1.0
    assert math.isclose(
        _scaled_bessel_i0(30.0 - 1.0e-9), _scaled_bessel_i0(30.0 + 1.0e-9), rel_tol=1.0e-9
    )


def test_replaces_lowest_frequency_zpe_and_gibbs_consistency() -> None:
    rotor = HinderedRotor(
        frequency_cm1=140.0,
        barrier_kj_mol=10.0,
        symmetry_number=3,
        moment_amu_angstrom2=3.0,
        replaces_lowest_frequency=True,
    )
    # Species where lowest mode in frequencies_cm1 (95.0, with anharmonicity 8.0)
    # differs from rotor.frequency_cm1 (140.0); replacing lowest mode must match
    # a species whose lowest mode was directly 140.0 harmonic with replaces_lowest_frequency=False.
    sp_replaced = Species(
        name="replaced",
        mass_amu_override=30.0,
        rotor_type="nonlinear",
        moments_of_inertia_amu_a2=(10.0, 20.0, 25.0),
        frequencies_cm1=(95.0, 900.0, 1450.0),
        anharmonicities_cm1=(8.0, 12.0, 15.0),
        hindered_rotors=(rotor,),
    )
    rotor_direct = HinderedRotor(
        frequency_cm1=140.0,
        barrier_kj_mol=10.0,
        symmetry_number=3,
        moment_amu_angstrom2=3.0,
        replaces_lowest_frequency=False,
    )
    sp_direct = Species(
        name="direct",
        mass_amu_override=30.0,
        rotor_type="nonlinear",
        moments_of_inertia_amu_a2=(10.0, 20.0, 25.0),
        frequencies_cm1=(140.0, 900.0, 1450.0),
        anharmonicities_cm1=(0.0, 12.0, 15.0),
        hindered_rotors=(rotor_direct,),
    )
    assert math.isclose(
        zero_point_energy_kj_mol(sp_replaced),
        zero_point_energy_kj_mol(sp_direct),
        rel_tol=1.0e-14,
    )
    assert math.isclose(
        standard_gibbs_energy_kj_mol(sp_replaced, 300.0),
        standard_gibbs_energy_kj_mol(sp_direct, 300.0),
        rel_tol=1.0e-14,
    )


def test_partition_validation_errors() -> None:
    sp = Species(name="atom", mass_amu_override=12.0, rotor_type="atomic")
    for bad_t in (0.0, -50.0, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            log_translational_partition(12.0, bad_t)
        with pytest.raises(ValueError):
            log_rotational_partition(sp, bad_t)
        with pytest.raises(ValueError):
            log_vibrational_partition(sp, bad_t)
        with pytest.raises(ValueError):
            log_electronic_partition(sp, bad_t)
        with pytest.raises(ValueError):
            morse_mode_log_partition(1000.0, 10.0, bad_t)

    with pytest.raises(ValueError, match="mass_amu"):
        log_translational_partition(0.0, 300.0)

    bad_lin = Species(
        name="zero-lin",
        mass_amu_override=20.0,
        rotor_type="auto",
        moments_of_inertia_amu_a2=(0.0,),
    )
    object.__setattr__(bad_lin, "rotor_type", "linear")
    with pytest.raises(ValueError, match="zero rotational inertia"):
        log_rotational_partition(bad_lin, 300.0)

    bad_nonlin = Species(
        name="zero-nonlin",
        mass_amu_override=20.0,
        rotor_type="auto",
        moments_of_inertia_amu_a2=(0.0, 10.0, 15.0),
    )
    object.__setattr__(bad_nonlin, "rotor_type", "nonlinear")
    with pytest.raises(ValueError, match="three nonzero moments"):
        log_rotational_partition(bad_nonlin, 300.0)

    rotor = HinderedRotor(frequency_cm1=100.0, barrier_kj_mol=5.0, symmetry_number=3)
    with pytest.raises(ValueError, match="scheme"):
        hindered_rotor_log_correction(rotor, 300.0, scheme="unknown")
