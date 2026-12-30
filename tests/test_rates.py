from __future__ import annotations

import math

import pytest

from pyrate.calculation import calculate_rates
from pyrate.constants import (
    ATM_PA,
    AVOGADRO_MOL,
    BAR_PA,
    BOLTZMANN_J_K,
    DEFAULT_STANDARD_PRESSURE_PA,
    PLANCK_J_S,
    standard_concentration_mol_m3,
)
from pyrate.models import CalculationOptions, PathPoint, Reaction, ReactionPath, Species
from pyrate.rates import (
    canonical_rate_unit,
    conventional_tst_rate_si,
    convert_rate_from_si,
    cus_rate_si,
    cvt_rate_si,
    icvt_rate_si,
    log_reaction_equilibrium_constants,
    log_tst_rate_si,
    muvt_and_us_rates_si,
    normalize_rate_unit,
    reaction_equilibrium_constants,
    tst_rate_from_activation_gibbs_si,
)


def model_species(
    name: str,
    energy: float,
    freqs: tuple[float, ...] = (500.0, 800.0, 1200.0),
    *,
    mass_amu: float = 30.0,
    symmetry_number: int = 1,
    moments: tuple[float, ...] = (10.0, 15.0, 20.0),
) -> Species:
    return Species(
        name=name,
        mass_amu_override=mass_amu,
        rotor_type="nonlinear",
        moments_of_inertia_amu_a2=moments,
        symmetry_number=symmetry_number,
        electronic_energy_kj_mol=energy,
        frequencies_cm1=freqs,
    )


def test_zero_barrier_unimolecular_eyring_prefactor() -> None:
    temperature = 300.0
    rate = tst_rate_from_activation_gibbs_si(
        0.0, temperature, 1, DEFAULT_STANDARD_PRESSURE_PA
    )
    assert math.isclose(
        rate, BOLTZMANN_J_K * temperature / PLANCK_J_S, rel_tol=1.0e-14
    )


def test_zero_barrier_bimolecular_and_termolecular_concentration_factors() -> None:
    temperature = 300.0
    c0 = standard_concentration_mol_m3(temperature, DEFAULT_STANDARD_PRESSURE_PA)
    prefactor = BOLTZMANN_J_K * temperature / PLANCK_J_S

    rate_bi = tst_rate_from_activation_gibbs_si(
        0.0, temperature, 2, DEFAULT_STANDARD_PRESSURE_PA
    )
    assert math.isclose(rate_bi, prefactor / c0, rel_tol=1.0e-14)

    rate_tri = tst_rate_from_activation_gibbs_si(
        0.0, temperature, 3, DEFAULT_STANDARD_PRESSURE_PA
    )
    assert math.isclose(rate_tri, prefactor / (c0 * c0), rel_tol=1.0e-14)

    with pytest.raises(ValueError, match="molecularity must be positive"):
        log_tst_rate_si(0.0, temperature, 0, DEFAULT_STANDARD_PRESSURE_PA)
    with pytest.raises(NotImplementedError):
        log_tst_rate_si(0.0, temperature, 4, DEFAULT_STANDARD_PRESSURE_PA)
    with pytest.raises(ValueError, match="temperature must be positive"):
        log_tst_rate_si(0.0, 0.0, 1, DEFAULT_STANDARD_PRESSURE_PA)
    with pytest.raises(ValueError, match="activation_gibbs_kj_mol must be finite"):
        log_tst_rate_si(float("nan"), temperature, 1, DEFAULT_STANDARD_PRESSURE_PA)


def test_multi_molecularity_rate_unit_normalization_and_conversion() -> None:
    assert canonical_rate_unit(1) == "s^-1"
    assert canonical_rate_unit(2) == "m^3 mol^-1 s^-1"
    assert canonical_rate_unit(3) == "m^6 mol^-2 s^-1"
    with pytest.raises(ValueError, match="molecularity must be positive"):
        canonical_rate_unit(0)

    # Unimolecular
    val1, u1 = convert_rate_from_si(2.5, 1, "sec^-1")
    assert val1 == 2.5 and u1 == "s^-1"
    with pytest.raises(ValueError, match="unimolecular rates must use s\\^-1"):
        normalize_rate_unit("cm^3 mol^-1 s^-1", 1)

    # Bimolecular
    val_cm3, u_cm3 = convert_rate_from_si(1.0, 2, "cm3 mol-1 s-1")
    assert math.isclose(val_cm3, 1.0e6) and u_cm3 == "cm^3 mol^-1 s^-1"
    val_l, u_l = convert_rate_from_si(1.0, 2, "L mol^-1 s^-1")
    assert math.isclose(val_l, 1.0e3) and u_l == "L mol^-1 s^-1"
    val_molc, u_molc = convert_rate_from_si(1.0, 2, "cm^3 molecule^-1 s^-1")
    assert math.isclose(val_molc, 1.0e6 / AVOGADRO_MOL) and u_molc == "cm^3 molecule^-1 s^-1"
    with pytest.raises(ValueError, match="bimolecular rates require a second-order unit"):
        normalize_rate_unit("s^-1", 2)

    # Termolecular
    assert normalize_rate_unit("auto", 3) == "m^6 mol^-2 s^-1"
    val_tri_cm6, u_tri_cm6 = convert_rate_from_si(1.0, 3, "cm^6 mol^-2 s^-1")
    assert math.isclose(val_tri_cm6, 1.0e12) and u_tri_cm6 == "cm^6 mol^-2 s^-1"
    val_tri_l2, u_tri_l2 = convert_rate_from_si(1.0, 3, "L^2 mol^-2 s^-1")
    assert math.isclose(val_tri_l2, 1.0e6) and u_tri_l2 == "L^2 mol^-2 s^-1"
    val_tri_molc, u_tri_molc = convert_rate_from_si(1.0, 3, "cm^6 molecule^-2 s^-1")
    assert (
        math.isclose(val_tri_molc, 1.0e12 / (AVOGADRO_MOL**2))
        and u_tri_molc == "cm^6 molecule^-2 s^-1"
    )
    with pytest.raises(ValueError, match="termolecular rates require a third-order unit"):
        normalize_rate_unit("m^3 mol^-1 s^-1", 3)
    with pytest.raises(ValueError, match="unsupported rate unit"):
        normalize_rate_unit("parsec^3 s^-1", 2)


def test_cvt_finds_refined_free_energy_maximum_and_obeys_variational_bound() -> None:
    reactant = model_species("reactant", 0.0)
    coordinates = (-1.0, -0.5, 0.0, 0.5, 1.0)
    points = tuple(
        PathPoint(
            coordinate=s,
            dividing_surface=model_species("path", 60.0 - 8.0 * (s - 0.25) ** 2),
        )
        for s in coordinates
    )
    # Designated TS at s = 0.0 has energy 60 - 8*(0.25)^2 = 59.5 kJ/mol
    transition_state = model_species("ts", 59.5)
    reaction = Reaction(
        reactants=(reactant,),
        transition_state=transition_state,
        path=ReactionPath(points),
    )
    for temp in (60.0, 200.0, 400.0, 1500.0):
        _, k_tst = conventional_tst_rate_si(reaction, temp)
        result = cvt_rate_si(reaction, temp)
        assert math.isclose(result.coordinate, 0.25, abs_tol=2.0e-3)
        assert result.fit_points == 5
        assert result.activation_gibbs_kj_mol > result.sampled_activation_gibbs_kj_mol
        # Variational bound: k_CVT(T) <= k_TST(T) strictly here and universally <=
        assert result.rate_si < k_tst

    # Even when the true peak is exactly AT s = 0.0, k_CVT <= k_TST holds to 0 ULP
    sym_points = tuple(
        PathPoint(s, model_species("sym", 60.0 - 10.0 * s * s)) for s in coordinates
    )
    sym_rxn = Reaction(
        reactants=(reactant,),
        transition_state=model_species("ts0", 60.0),
        path=ReactionPath(sym_points),
    )
    _, k_tst_sym = conventional_tst_rate_si(sym_rxn, 300.0)
    cvt_sym = cvt_rate_si(sym_rxn, 300.0)
    assert cvt_sym.rate_si <= k_tst_sym
    assert math.isclose(cvt_sym.rate_si, k_tst_sym, rel_tol=1.0e-12)


def test_cus_muvt_us_and_icvt_on_double_barrier_path() -> None:
    reactant = model_species("reactant", 0.0)
    product = model_species("product", -10.0)
    transition_state = model_species("ts", 45.0, (500.0, 800.0, 1200.0, -900.0))
    # Double-peaked profile with an intermediate complex well at s = 0.0
    coords_and_energies = (
        (-1.0, 20.0),
        (-0.5, 50.0),
        (0.0, 35.0),
        (0.5, 48.0),
        (1.0, 15.0),
    )
    points = tuple(
        PathPoint(coordinate=s, dividing_surface=model_species(f"p-{i}", e))
        for i, (s, e) in enumerate(coords_and_energies)
    )
    reaction = Reaction(
        reactants=(reactant,),
        transition_state=transition_state,
        products=(product,),
        path=ReactionPath(points),
    )
    cvt_res = cvt_rate_si(reaction, 400.0)
    cus_res = cus_rate_si(reaction, 400.0)
    assert cus_res.has_intermediate_well
    assert 0.0 < cus_res.rate_si < cvt_res.rate_si

    _, k_tst = conventional_tst_rate_si(reaction, 400.0)
    k_icvt = icvt_rate_si(reaction, 400.0, cvt_result=cvt_res)
    k_muvt, k_us = muvt_and_us_rates_si(reaction, 400.0, cvt_result=cvt_res)
    # On a genuine double-barrier path, Miller's US rate is strictly below muVT!
    assert 0.0 < k_us < k_muvt <= k_icvt <= cvt_res.rate_si <= k_tst

    _, kp, kc = reaction_equilibrium_constants(reaction, 400.0)
    assert kp > 0.0 and kc > 0.0

    calc = calculate_rates(
        reaction,
        CalculationOptions(temperatures_k=(400.0,), method="all", tunneling="muomt"),
    )
    row = calc.rows[0]
    assert row.k_cus is not None and row.k_muvt is not None and row.k_us is not None
    assert row.equilibrium_kc is not None and row.k_reverse_final is not None
    assert math.isclose(row.k_final / row.k_reverse_final, row.equilibrium_kc, rel_tol=1.0e-12)


def test_symmetric_double_barrier_halves_both_cus_and_us_and_handles_50k() -> None:
    reactant = model_species("reactant", 0.0)
    # Well-resolved symmetric double barrier peaking smoothly at s = +-0.6 (320 kJ/mol)
    # with deep intermediate well at s = 0.0 (180 kJ/mol): both CUS and US -> 0.5 * CVT.
    coords_and_energies = (
        (-1.2, 180.0),
        (-0.9, 285.0),
        (-0.6, 320.0),
        (-0.3, 285.0),
        (0.0, 180.0),
        (0.3, 285.0),
        (0.6, 320.0),
        (0.9, 285.0),
        (1.2, 180.0),
    )
    points = tuple(
        PathPoint(coordinate=s, dividing_surface=model_species(f"sym-{i}", e))
        for i, (s, e) in enumerate(coords_and_energies)
    )
    rxn = Reaction(
        reactants=(reactant,),
        transition_state=model_species("ts", 320.0),
        path=ReactionPath(points),
    )
    # At T = 300 K, exp(-(320-180)/RT) ~ 1e-25 << 1, so recrossing factor is 0.5!
    cvt_300 = cvt_rate_si(rxn, 300.0)
    cus_300 = cus_rate_si(rxn, 300.0)
    muvt_300, us_300 = muvt_and_us_rates_si(rxn, 300.0, cvt_result=cvt_300)
    assert math.isclose(cus_300.rate_si / cvt_300.rate_si, 0.5, rel_tol=1.0e-6)
    assert math.isclose(muvt_300 / cvt_300.rate_si, 1.0, rel_tol=1.0e-3)
    assert math.isclose(us_300 / cvt_300.rate_si, 0.5, rel_tol=1.0e-3)

    # At T = 50 K with a 320 kJ/mol barrier, 1/k_max would overflow float64 in naive code,
    # whereas log-space CUS & US stay completely finite and crash/NaN-free!
    cus_50 = cus_rate_si(rxn, 50.0)
    muvt_50, us_50 = muvt_and_us_rates_si(rxn, 50.0)
    assert cus_50.has_intermediate_well
    assert not math.isnan(cus_50.rate_si)
    assert not math.isnan(muvt_50) and not math.isnan(us_50)


def test_cus_rejects_flat_rising_shoulder_and_preserves_reversal_symmetry_on_plateaus() -> None:
    reactant = model_species("reactant", 0.0)
    # Monotonically rising shoulder [20, 50, 50, 54, 30, 10] has ONLY ONE true peak (54)
    shoulder_pts = tuple(
        PathPoint(s, model_species(f"sh-{i}", e))
        for i, (s, e) in enumerate(
            ((-1.0, 20.0), (-0.6, 50.0), (-0.2, 50.0), (0.2, 54.0), (0.6, 30.0), (1.0, 10.0))
        )
    )
    rxn_shoulder = Reaction(
        reactants=(reactant,),
        transition_state=model_species("ts", 54.0),
        path=ReactionPath(shoulder_pts),
    )
    cus_sh = cus_rate_si(rxn_shoulder, 300.0)
    cvt_sh = cvt_rate_si(rxn_shoulder, 300.0)
    assert not cus_sh.has_intermediate_well
    assert math.isclose(cus_sh.rate_si, cvt_sh.rate_si, rel_tol=1.0e-14)

    # Asymmetric flat-top double barrier: reversing s -> -s must preserve CUS rate
    plateau_profile = (
        (-1.4, 15.0),
        (-0.9, 50.0),
        (-0.5, 50.0),
        (0.0, 32.0),
        (0.6, 48.0),
        (1.1, 20.0),
    )
    fwd_pts = tuple(
        PathPoint(s, model_species(f"f-{i}", e)) for i, (s, e) in enumerate(plateau_profile)
    )
    rev_pts = tuple(
        PathPoint(-s, model_species(f"r-{i}", e)) for i, (s, e) in enumerate(plateau_profile)
    )
    rxn_f = Reaction(
        reactants=(reactant,),
        transition_state=model_species("ts", 45.0),
        path=ReactionPath(fwd_pts),
    )
    rxn_r = Reaction(
        reactants=(reactant,),
        transition_state=model_species("ts", 45.0),
        path=ReactionPath(rev_pts),
    )
    assert math.isclose(
        cus_rate_si(rxn_f, 350.0).rate_si,
        cus_rate_si(rxn_r, 350.0).rate_si,
        rel_tol=1.0e-12,
    )

    with pytest.raises(ValueError, match="max_bottlenecks must be at least 1"):
        cus_rate_si(rxn_f, 350.0, max_bottlenecks=0)


def test_entropy_shifted_variational_hierarchy_icvt_and_muvt() -> None:
    # Construct a path where V_a^G peaks at s = 0.0 (tight modes at s = +0.5 shift DeltaG
    # peak at high T, while V_a^G is lower at s = +0.5 -> genuine muVT < ICVT < CVT < TST).
    reactant = model_species("R", 0.0, (400.0, 700.0, 1000.0))
    ts_0 = model_species("TS0", 45.0, (200.0, 300.0, 400.0))
    pts = (
        PathPoint(-0.5, model_species("p-1", 35.0, (300.0, 400.0, 500.0))),
        PathPoint(0.0, ts_0),
        PathPoint(0.5, model_species("p+1", 38.0, (1200.0, 1500.0, 1800.0))),
        PathPoint(1.0, model_species("p+2", 20.0, (400.0, 600.0, 800.0))),
    )
    rxn = Reaction(reactants=(reactant,), transition_state=ts_0, path=ReactionPath(pts))
    _, k_tst = conventional_tst_rate_si(rxn, 1000.0)
    cvt = cvt_rate_si(rxn, 1000.0)
    k_icvt = icvt_rate_si(rxn, 1000.0, cvt_result=cvt)
    k_muvt, k_us = muvt_and_us_rates_si(rxn, 1000.0, cvt_result=cvt)
    assert 0.0 < k_us <= k_muvt <= k_icvt <= cvt.rate_si <= k_tst


def test_detailed_balance_symmetry_numbers_and_pressure_invariance() -> None:
    # Model CH3 (sigma=6) + H2 (sigma=2) <-> [TS (sigma=3)] <-> CH4 (sigma=12) + H (sigma=1)
    ch3 = model_species("CH3", 0.0, (600.0, 1400.0, 3100.0), mass_amu=15.0, symmetry_number=6)
    h2 = Species(
        name="H2",
        mass_amu_override=2.0,
        rotor_type="linear",
        moments_of_inertia_amu_a2=(0.28,),
        symmetry_number=2,
        electronic_energy_kj_mol=0.0,
        frequencies_cm1=(4400.0,),
    )
    ch4 = model_species("CH4", -12.0, (1300.0, 1500.0, 3000.0), mass_amu=16.0, symmetry_number=12)
    h_atom = Species(
        name="H",
        mass_amu_override=1.0,
        rotor_type="atomic",
        electronic_energy_kj_mol=0.0,
    )
    ts_sym3 = model_species(
        "TS", 48.0, (550.0, 1200.0, 1800.0, -1400.0), mass_amu=17.0, symmetry_number=3
    )
    ts_sym1 = model_species(
        "TS1", 48.0, (550.0, 1200.0, 1800.0, -1400.0), mass_amu=17.0, symmetry_number=1
    )

    rxn_fwd = Reaction(reactants=(ch3, h2), transition_state=ts_sym3, products=(ch4, h_atom))
    rxn_rev = Reaction(reactants=(ch4, h_atom), transition_state=ts_sym3, products=(ch3, h2))

    # Reaction symmetry factor check: (6 * 2) / 3 = 4 vs unsymmetrized (1 * 1) / 1 = 1
    rxn_unsym = Reaction(
        reactants=(
            model_species("CH3_u", 0.0, (600.0, 1400.0, 3100.0), mass_amu=15.0, symmetry_number=1),
            Species(
                name="H2_u",
                mass_amu_override=2.0,
                rotor_type="linear",
                moments_of_inertia_amu_a2=(0.28,),
                symmetry_number=1,
                electronic_energy_kj_mol=0.0,
                frequencies_cm1=(4400.0,),
            ),
        ),
        transition_state=ts_sym1,
    )
    _, k_sym = conventional_tst_rate_si(rxn_fwd, 500.0)
    _, k_unsym = conventional_tst_rate_si(rxn_unsym, 500.0)
    assert math.isclose(k_sym / k_unsym, 4.0, rel_tol=1.0e-12)

    # Exact detailed balance k_f / k_r == K_c across temperatures
    for temp in (150.0, 300.0, 1000.0):
        _, kf = conventional_tst_rate_si(rxn_fwd, temp)
        _, kr = conventional_tst_rate_si(rxn_rev, temp)
        _, kp_f, kc_f = reaction_equilibrium_constants(rxn_fwd, temp)
        _, kp_r, kc_r = reaction_equilibrium_constants(rxn_rev, temp)
        assert math.isclose(kf / kr, kc_f, rel_tol=1.0e-12)
        assert math.isclose(kc_f * kc_r, 1.0, rel_tol=1.0e-12)
        assert math.isclose(kp_f, kc_f, rel_tol=1.0e-12)  # delta_nu == 0

    # Association reaction A + B <-> C (delta_nu = -1):
    # K_c and k_f, k_r must be strictly independent of standard_pressure_pa,
    # whereas K_p scales proportionally to p_0!
    rxn_assoc_bar = Reaction(
        reactants=(ch3, h_atom),
        transition_state=ts_sym3,
        products=(ch4,),
        standard_pressure_pa=BAR_PA,
    )
    rxn_assoc_atm = Reaction(
        reactants=(ch3, h_atom),
        transition_state=ts_sym3,
        products=(ch4,),
        standard_pressure_pa=ATM_PA,
    )
    rxn_dissoc_bar = Reaction(
        reactants=(ch4,),
        transition_state=ts_sym3,
        products=(ch3, h_atom),
        standard_pressure_pa=BAR_PA,
    )
    _, kf_bar = conventional_tst_rate_si(rxn_assoc_bar, 600.0)
    _, kf_atm = conventional_tst_rate_si(rxn_assoc_atm, 600.0)
    _, kr_bar = conventional_tst_rate_si(rxn_dissoc_bar, 600.0)
    _, kp_bar, kc_bar = reaction_equilibrium_constants(rxn_assoc_bar, 600.0)
    _, kp_atm, kc_atm = reaction_equilibrium_constants(rxn_assoc_atm, 600.0)

    assert math.isclose(kf_bar, kf_atm, rel_tol=1.0e-12)
    assert math.isclose(kc_bar, kc_atm, rel_tol=1.0e-12)
    assert math.isclose(kp_atm / kp_bar, ATM_PA / BAR_PA, rel_tol=1.0e-12)
    assert math.isclose(kf_bar / kr_bar, kc_bar, rel_tol=1.0e-12)

    # Log-space equilibrium constants at 50 K with huge reaction energy (+/-400 kJ/mol):
    # must NOT clamp to fake exp(+-700)!
    rxn_exo = Reaction(
        reactants=(model_species("R", 0.0),),
        transition_state=model_species("TS", 40.0),
        products=(model_species("P", -400.0),),
    )
    _, log_kp_exo, log_kc_exo = log_reaction_equilibrium_constants(rxn_exo, 50.0)
    _, kp_exo, kc_exo = reaction_equilibrium_constants(rxn_exo, 50.0)
    assert log_kp_exo > 900.0 and math.isclose(log_kp_exo, log_kc_exo)
    assert math.isinf(kp_exo) and math.isinf(kc_exo)

    with pytest.raises(ValueError, match="requires reaction.products"):
        reaction_equilibrium_constants(rxn_unsym, 300.0)


def test_triple_barrier_max_bottlenecks_flat_well_and_standalone_calls() -> None:
    from pyrate.rates import activation_gibbs_kj_mol

    reactant = model_species("R", 0.0)
    ts = model_species("TS", 52.0)
    assert math.isclose(activation_gibbs_kj_mol(Reaction((reactant,), ts), ts, 300.0), 52.0)

    # Triple-peaked profile with a flat-bottom well between peaks 1 and 2
    profile = (
        (-1.6, 15.0),
        (-1.2, 52.0),
        (-0.8, 30.0),
        (-0.5, 30.0),
        (-0.1, 50.0),
        (0.3, 34.0),
        (0.7, 46.0),
        (1.2, 12.0),
    )
    pts = tuple(PathPoint(s, model_species(f"t-{i}", e)) for i, (s, e) in enumerate(profile))
    rxn = Reaction(reactants=(reactant,), transition_state=ts, path=ReactionPath(pts))

    cus_all = cus_rate_si(rxn, 350.0, max_bottlenecks=10)
    cus_two = cus_rate_si(rxn, 350.0, max_bottlenecks=2)
    cus_one = cus_rate_si(rxn, 350.0, max_bottlenecks=1)
    assert len(cus_all.maxima_coordinates) == 3 and len(cus_all.minima_coordinates) == 2
    assert len(cus_two.maxima_coordinates) == 2 and len(cus_two.minima_coordinates) == 1
    assert not cus_one.has_intermediate_well
    assert 0.0 < cus_all.rate_si < cus_two.rate_si < cus_one.rate_si

    # Standalone icvt_rate_si and muvt_and_us_rates_si (with cvt_result=None) + error checks
    k_icvt = icvt_rate_si(rxn, 350.0)
    k_muvt, k_us = muvt_and_us_rates_si(rxn, 350.0)
    assert 0.0 < k_us < k_muvt <= k_icvt <= cus_one.rate_si

    rxn_no_path = Reaction(reactants=(reactant,), transition_state=ts)
    with pytest.raises(ValueError, match="CVT requires reaction.path"):
        cvt_rate_si(rxn_no_path, 300.0)
    with pytest.raises(ValueError, match="CUS requires reaction.path"):
        cus_rate_si(rxn_no_path, 300.0)
    with pytest.raises(ValueError, match="ICVT requires reaction.path"):
        icvt_rate_si(rxn_no_path, 300.0)
    with pytest.raises(ValueError, match="muVT/US requires reaction.path"):
        muvt_and_us_rates_si(rxn_no_path, 300.0)
