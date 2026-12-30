from __future__ import annotations

import math

import pytest

from pyrate.constants import AMU_KG, ANGSTROM_M, AVOGADRO_MOL
from pyrate.models import PathPoint, Reaction, ReactionPath, Species, TunnelingProfile
from pyrate.native import thermal_wkb_kappa, wigner_kappa
from pyrate.tunneling import (
    cag_kappa,
    log_cag_kappa,
    log_profile_muomt_kappa,
    log_profile_wkb_kappa,
    log_reaction_eckart_kappa,
    path_adiabatic_ground_potentials_kj_mol,
    path_tunneling_profile,
    profile_muomt_kappa,
    profile_transmission_probability,
    profile_wkb_kappa,
    reaction_eckart_kappa,
    transition_state_wigner_kappa,
)


def _atomic_species(
    name: str,
    energy_kj_mol: float = 0.0,
    freqs_cm1: tuple[float, ...] = (),
    mass_amu: float = 10.0,
) -> Species:
    return Species(
        name=name,
        mass_amu_override=mass_amu,
        rotor_type="atomic",
        electronic_energy_kj_mol=energy_kj_mol,
        frequencies_cm1=freqs_cm1,
    )


def _linear_surface(
    name: str,
    energy: float,
    freq: float,
    imag: float | None = None,
) -> Species:
    freqs = (freq,) if imag is None else (freq, -abs(imag))
    return Species(
        name=name,
        mass_amu_override=15.0,
        rotor_type="linear",
        moments_of_inertia_amu_a2=(12.0,),
        electronic_energy_kj_mol=energy,
        frequencies_cm1=freqs,
    )


def test_wigner_wrapper_scaling_and_validation() -> None:
    ts = _atomic_species("ts", freqs_cm1=(500.0, -1000.0))
    assert math.isclose(
        transition_state_wigner_kappa(ts, 300.0),
        wigner_kappa(1000.0, 300.0),
        rel_tol=1.0e-14,
    )
    # Monotonic decrease with T and classical high-T limit -> 1
    k_100 = transition_state_wigner_kappa(ts, 100.0)
    k_300 = transition_state_wigner_kappa(ts, 300.0)
    k_5000 = transition_state_wigner_kappa(ts, 5000.0)
    assert k_100 > k_300 > k_5000 > 1.0
    assert math.isclose(k_100 - 1.0, 9.0 * (k_300 - 1.0), rel_tol=1.0e-12)
    assert k_5000 - 1.0 < 5.0e-3

    ts_no_imag = _atomic_species("ts_real", freqs_cm1=(500.0,))
    with pytest.raises(ValueError, match="exactly one imaginary"):
        transition_state_wigner_kappa(ts_no_imag, 300.0)
    with pytest.raises(ValueError, match="temperature must be positive"):
        transition_state_wigner_kappa(ts, 0.0)
    with pytest.raises(ValueError, match="temperature must be positive"):
        transition_state_wigner_kappa(ts, float("nan"))


def test_flat_profile_has_unit_correction() -> None:
    coordinates = (-ANGSTROM_M, 0.0, ANGSTROM_M)
    potentials = (0.0, 0.0, 0.0)
    assert thermal_wkb_kappa(coordinates, potentials, 300.0, AMU_KG, 100) == 1.0

    flat = TunnelingProfile(
        coordinates_angstrom=(-1.0, 0.0, 1.0),
        energies_kj_mol=(5.0, 5.0, 5.0),
        reduced_mass_amu=1.0,
    )
    assert profile_wkb_kappa(flat, 300.0) == 1.0
    assert log_profile_wkb_kappa(flat, 300.0) == 0.0
    assert profile_muomt_kappa(flat, flat, 300.0) == 1.0
    assert log_profile_muomt_kappa(flat, flat, 300.0) == 0.0


def test_barrier_profile_has_tunneling_enhancement_and_kemble_symmetry() -> None:
    profile = TunnelingProfile(
        coordinates_angstrom=(-1.0, -0.5, 0.0, 0.5, 1.0),
        energies_kj_mol=(0.0, 12.0, 25.0, 12.0, 0.0),
        reduced_mass_amu=1.0,
        energy_grid_points=200,
    )
    below_thresh = profile_transmission_probability(profile, -1.0)
    low = profile_transmission_probability(profile, 1.0)
    high = profile_transmission_probability(profile, 20.0)
    top = profile_transmission_probability(profile, 25.0)
    above = profile_transmission_probability(profile, 30.0)
    far_above = profile_transmission_probability(profile, 55.0)

    assert below_thresh == 0.0
    assert 0.0 <= low < high < top < above <= 1.0
    assert far_above == 1.0
    # Kemble uniform semiclassical formula gives P(V_max) = 0.5 and
    # P(V_max - dE) + P(V_max + dE) = 1.0 for dE in [0, V_max - E_0].
    assert math.isclose(top, 0.5, rel_tol=1.0e-12)
    assert math.isclose(high + above, 1.0, rel_tol=1.0e-12)

    with pytest.raises(ValueError, match="energy_kj_mol must be finite"):
        profile_transmission_probability(profile, float("nan"))

    energies_j = tuple(value * 1000.0 / AVOGADRO_MOL for value in profile.energies_kj_mol)
    kappa = thermal_wkb_kappa(
        tuple(value * ANGSTROM_M for value in profile.coordinates_angstrom),
        energies_j,
        300.0,
        AMU_KG,
        200,
    )
    assert kappa > 1.0
    assert math.isfinite(kappa)

    # Isotope scaling: H (1 amu) tunnels more strongly than D (2 amu)
    deuterium_profile = TunnelingProfile(
        coordinates_angstrom=profile.coordinates_angstrom,
        energies_kj_mol=profile.energies_kj_mol,
        reduced_mass_amu=2.0,
        energy_grid_points=200,
    )
    assert profile_wkb_kappa(profile, 200.0) > profile_wkb_kappa(deuterium_profile, 200.0) > 1.0


def test_sct_curvature_reduces_effective_mass_and_enhances_muomt() -> None:
    coords = (-1.0, -0.5, 0.0, 0.5, 1.0)
    energies = (0.0, 18.0, 35.0, 20.0, 2.0)
    curvs = ((0.25,), (0.55,), (0.75,), (0.50,), (0.20,))
    points = tuple(
        PathPoint(
            coordinate=s,
            dividing_surface=_linear_surface(
                f"pt-{i}", e, 1200.0, 1100.0 if s == 0.0 else None
            ),
            curvatures_bohr_inv=b,
        )
        for i, (s, e, b) in enumerate(zip(coords, energies, curvs, strict=True))
    )
    path = ReactionPath(points=points, coordinate_unit="bohr", reduced_mass_amu=1.0)
    zct_prof = path_tunneling_profile(path, method="zct")
    sct_prof = path_tunneling_profile(path, method="sct")
    assert zct_prof.effective_masses_amu is None
    assert sct_prof.effective_masses_amu is not None
    assert any(m < 1.0 for m in sct_prof.effective_masses_amu)

    kappa_zct = profile_wkb_kappa(zct_prof, 300.0)
    kappa_sct = profile_wkb_kappa(sct_prof, 300.0)
    kappa_muomt = profile_muomt_kappa(zct_prof, sct_prof, 300.0)
    assert kappa_sct > kappa_zct > 1.0
    # When mu_eff(s) <= mu_0 everywhere, P_SCT(E) >= P_ZCT(E) at all tunneling energies,
    # so kappa_muomt equals kappa_sct cleanly.
    assert math.isclose(kappa_muomt, kappa_sct, rel_tol=1.0e-12)


def test_muomt_strictly_exceeds_candidates_on_energy_crossover() -> None:
    coords = (-2.0, -1.2, -0.3, 0.0, 0.3, 1.2, 2.0)
    energies = (0.0, 22.0, 26.0, 40.0, 26.0, 22.0, 0.0)
    # Profile A has ultra-light mass across the wide lower wings, heavier right at the narrow apex
    prof_base = TunnelingProfile(
        coordinates_angstrom=coords,
        energies_kj_mol=energies,
        reduced_mass_amu=1.0,
        effective_masses_amu=(0.04, 0.04, 0.90, 0.90, 0.90, 0.04, 0.04),
        energy_grid_points=300,
    )
    # Profile B is heavy across the wide lower wings, light right at the narrow apex (E > 26)
    prof_top = TunnelingProfile(
        coordinates_angstrom=coords,
        energies_kj_mol=energies,
        reduced_mass_amu=1.0,
        effective_masses_amu=(4.0, 4.0, 0.15, 0.15, 0.15, 4.0, 4.0),
        energy_grid_points=300,
    )
    p_base_low = profile_transmission_probability(prof_base, 5.0)
    p_top_low = profile_transmission_probability(prof_top, 5.0)
    p_base_high = profile_transmission_probability(prof_base, 35.0)
    p_top_high = profile_transmission_probability(prof_top, 35.0)
    assert p_base_low > p_top_low
    assert p_top_high > p_base_high

    k_base = profile_wkb_kappa(prof_base, 150.0)
    k_top = profile_wkb_kappa(prof_top, 150.0)
    k_muomt = profile_muomt_kappa(prof_base, prof_top, 150.0)
    assert k_muomt > max(k_base, k_top)


def test_sct_nonuniform_grid_zero_curvature_inflection_and_explicit_masses() -> None:
    # Non-uniform grid with an isolated zero-curvature inflection point at s = 0.0:
    # neighbors at s = +-0.05 bohr must NOT suffer a spurious (0 - tp)/0.05 derivative spike.
    coords = (-0.40, -0.05, 0.0, 0.08, 0.45)
    energies = (0.0, 28.0, 32.0, 27.0, 2.0)
    curvs = ((0.60,), (0.60,), (0.0,), (0.60,), (0.60,))
    pts = tuple(
        PathPoint(
            coordinate=s,
            dividing_surface=_linear_surface(f"p-{i}", e, 1500.0),
            curvatures_bohr_inv=b,
        )
        for i, (s, e, b) in enumerate(zip(coords, energies, curvs, strict=True))
    )
    path = ReactionPath(points=pts, coordinate_unit="bohr", reduced_mass_amu=1.0)
    sct = path_tunneling_profile(path, method="cd-scsag")
    assert sct.effective_masses_amu is not None
    # At s = -0.05 and s = +0.08, constant frequency => turning point is constant => dt/ds = 0,
    # so mu_eff must be strongly reduced below 1.0 (not wiped out to 1.0 by a jump to tp=0 at s=0).
    assert sct.effective_masses_amu[1] < 0.75
    assert math.isclose(sct.effective_masses_amu[2], 1.0, rel_tol=1.0e-12)
    assert sct.effective_masses_amu[3] < 0.75

    # Explicit effective_mass_amu fast path
    explicit_pts = tuple(
        PathPoint(
            coordinate=s,
            dividing_surface=_linear_surface(f"e-{i}", e, 1500.0),
            effective_mass_amu=0.65,
        )
        for i, (s, e) in enumerate(zip((-0.5, 0.0, 0.5), (0.0, 30.0, 0.0), strict=True))
    )
    explicit_sct = path_tunneling_profile(
        ReactionPath(explicit_pts, coordinate_unit="angstrom", reduced_mass_amu=1.0),
        method="sct",
    )
    assert explicit_sct.effective_masses_amu == (0.65, 0.65, 0.65)

    with pytest.raises(ValueError, match="unsupported path tunneling profile method"):
        path_tunneling_profile(path, method="invalid-method")


def test_cag_off_grid_peak_consistency_and_bounds() -> None:
    r = _atomic_species("R", 0.0)
    p = _atomic_species("P", -5.0)
    ts = _atomic_species("TS", 30.0, freqs_cm1=(1000.0, -1200.0))
    pts = (
        PathPoint(-0.5, _atomic_species("p1", 15.0, (1000.0,))),
        PathPoint(0.0, ts),
        PathPoint(0.3, _atomic_species("p2", 32.0, (1000.0,))),
        PathPoint(0.8, _atomic_species("p3", 10.0, (1000.0,))),
    )
    rxn = Reaction(reactants=(r,), transition_state=ts, products=(p,), path=ReactionPath(pts))
    cag_0 = cag_kappa(rxn, 300.0, variational_coordinate=0.0)
    assert 0.0 < cag_0 < 1.0
    assert math.isclose(math.log(cag_0), log_cag_kappa(rxn, 300.0, variational_coordinate=0.0))

    # Pathless reaction has unit CAG
    rxn_no_path = Reaction(reactants=(r,), transition_state=ts, products=(p,))
    assert cag_kappa(rxn_no_path, 300.0) == 1.0
    assert log_cag_kappa(rxn_no_path, 300.0) == 0.0

    # Smooth off-grid quadratic V_a^G(s) = 60 - 8*(s - 0.25)^2 peaking at s = 0.25:
    # CAG at s_* = 0.25 must equal 1.0 even at T = 50 K (no piecewise-linear chord error!).
    parab_coords = (-1.0, -0.5, 0.0, 0.5, 1.0)
    parab_pts = tuple(
        PathPoint(s, _atomic_species(f"q-{i}", 60.0 - 8.0 * (s - 0.25) ** 2, (1000.0,)))
        for i, s in enumerate(parab_coords)
    )
    rxn_parab = Reaction(
        reactants=(r,),
        transition_state=_atomic_species("ts_p", 59.5, (1000.0, -900.0)),
        path=ReactionPath(parab_pts),
    )
    assert math.isclose(
        cag_kappa(rxn_parab, 50.0, variational_coordinate=0.25), 1.0, rel_tol=1.0e-12
    )
    # Clamping outside path bounds
    assert 0.0 <= cag_kappa(rxn_parab, 300.0, variational_coordinate=-5.0) <= 1.0
    assert 0.0 <= cag_kappa(rxn_parab, 300.0, variational_coordinate=5.0) <= 1.0

    with pytest.raises(ValueError, match="temperature must be positive"):
        cag_kappa(rxn, -10.0)
    with pytest.raises(ValueError, match="variational_coordinate must be finite"):
        cag_kappa(rxn, 300.0, variational_coordinate=float("inf"))


def test_eckart_symmetry_classical_limit_and_degenerate_barriers() -> None:
    r = _atomic_species("R", 0.0, freqs_cm1=(800.0,))
    p = _atomic_species("P", -18.0, freqs_cm1=(950.0,))
    ts = _atomic_species("TS", 42.0, freqs_cm1=(850.0, -1150.0))
    rxn_fwd = Reaction(reactants=(r,), transition_state=ts, products=(p,))
    rxn_rev = Reaction(reactants=(p,), transition_state=ts, products=(r,))

    # Microscopic reversibility: forward and reverse thermal Eckart factors are identical
    for temp in (60.0, 150.0, 300.0, 1000.0):
        kf_eck = reaction_eckart_kappa(rxn_fwd, temp)
        kr_eck = reaction_eckart_kappa(rxn_rev, temp)
        assert kf_eck > 1.0
        assert math.isclose(kf_eck, kr_eck, rel_tol=1.0e-10)

    # Near-classical tiny imaginary frequency at T = 50 K and V = 400 kJ/mol must stay ~1.0
    ts_classical = _atomic_species("TS_cl", 400.0, freqs_cm1=(800.0, -1.0))
    rxn_classical = Reaction(
        reactants=(r,),
        transition_state=ts_classical,
        products=(_atomic_species("P_sym", 0.0, freqs_cm1=(800.0,)),),
    )
    eck_50k = reaction_eckart_kappa(rxn_classical, 50.0)
    assert math.isclose(eck_50k, wigner_kappa(1.0, 50.0), rel_tol=1.0e-4)

    # Barrierless / submerged barriers return 1.0 cleanly
    rxn_submerged = Reaction(
        reactants=(_atomic_species("R_hi", 50.0),),
        transition_state=_atomic_species("TS_lo", 30.0, freqs_cm1=(-800.0,)),
        products=(_atomic_species("P_lo", 0.0),),
    )
    assert reaction_eckart_kappa(rxn_submerged, 300.0) == 1.0
    assert log_reaction_eckart_kappa(rxn_submerged, 300.0) == 0.0

    # Endothermic TS below products (V2 <= 0) also returns 1.0
    rxn_v2_neg = Reaction(
        reactants=(_atomic_species("R0", 0.0),),
        transition_state=_atomic_species("TS_mid", 25.0, freqs_cm1=(-800.0,)),
        products=(_atomic_species("P_hi", 40.0),),
    )
    assert reaction_eckart_kappa(rxn_v2_neg, 300.0) == 1.0

    # Path fallback when products are omitted
    pts = (
        PathPoint(-0.5, _atomic_species("a", 5.0)),
        PathPoint(0.0, ts),
        PathPoint(0.5, _atomic_species("b", 12.0)),
    )
    rxn_path_only = Reaction(reactants=(r,), transition_state=ts, path=ReactionPath(pts))
    assert len(path_adiabatic_ground_potentials_kj_mol(ReactionPath(pts))) == 3
    assert reaction_eckart_kappa(rxn_path_only, 300.0) > 1.0

    with pytest.raises(ValueError, match="temperature must be positive"):
        reaction_eckart_kappa(rxn_submerged, -50.0)
    with pytest.raises(ValueError, match="energy_grid_points must be at least 20"):
        reaction_eckart_kappa(rxn_fwd, 300.0, energy_grid_points=10)


def test_low_temperature_high_barrier_log_tunneling_overflow_safety() -> None:
    # At T = 50 K with a 380 kJ/mol barrier and light 1 amu reduced mass,
    # delta = beta * V_max ~ 914 > 709 overflows float64 exp/sinh, while log_kappa stays exact!
    zct = TunnelingProfile(
        coordinates_angstrom=(-1.0, -0.5, 0.0, 0.5, 1.0),
        energies_kj_mol=(0.0, 190.0, 380.0, 190.0, 0.0),
        reduced_mass_amu=1.0,
        energy_grid_points=200,
    )
    sct = TunnelingProfile(
        coordinates_angstrom=(-1.0, -0.5, 0.0, 0.5, 1.0),
        energies_kj_mol=(0.0, 190.0, 380.0, 190.0, 0.0),
        reduced_mass_amu=1.0,
        effective_masses_amu=(0.8, 0.6, 0.5, 0.6, 0.8),
        energy_grid_points=200,
    )
    log_zct = log_profile_wkb_kappa(zct, 50.0)
    log_sct = log_profile_wkb_kappa(sct, 50.0)
    log_muomt = log_profile_muomt_kappa(zct, sct, 50.0)

    assert math.isfinite(log_zct) and log_zct > 700.0
    assert math.isfinite(log_sct) and log_sct > log_zct
    assert math.isclose(log_muomt, log_sct, rel_tol=1.0e-10)

    # Also test moderate 330 kJ/mol barrier with heavier mass where kappa fits in float64
    # even though delta > 700 (verifying muOMT does NOT clamp sinh(delta) at 700!).
    zct_heavy = TunnelingProfile(
        coordinates_angstrom=(-1.0, -0.5, 0.0, 0.5, 1.0),
        energies_kj_mol=(0.0, 165.0, 330.0, 165.0, 0.0),
        reduced_mass_amu=12.0,
        energy_grid_points=200,
    )
    sct_heavy = TunnelingProfile(
        coordinates_angstrom=(-1.0, -0.5, 0.0, 0.5, 1.0),
        energies_kj_mol=(0.0, 165.0, 330.0, 165.0, 0.0),
        reduced_mass_amu=12.0,
        effective_masses_amu=(11.0, 10.0, 9.5, 10.0, 11.0),
        energy_grid_points=200,
    )
    kz_50 = profile_wkb_kappa(zct_heavy, 50.0)
    ks_50 = profile_wkb_kappa(sct_heavy, 50.0)
    km_50 = profile_muomt_kappa(zct_heavy, sct_heavy, 50.0)
    assert math.isfinite(km_50)
    assert km_50 >= max(kz_50, ks_50) * (1.0 - 1.0e-12)
    assert math.isclose(km_50, ks_50, rel_tol=1.0e-10)


def test_pchip_outer_slope_cag_thin_eckart_and_distinct_muomt_profiles() -> None:
    r = _atomic_species("R", 0.0)
    # 7-point path: peak is at s = 0.0 (5-point window [-0.8, 0.8]), so target_s = -1.3
    # exercises monotone PCHIP cubic Hermite interpolation outside the FITMAX peak window.
    coords = (-1.6, -1.2, -0.8, -0.4, 0.0, 0.4, 0.8, 1.2, 1.6)
    energies = (5.0, 12.0, 22.0, 34.0, 40.0, 34.0, 22.0, 12.0, 5.0)
    pts = tuple(
        PathPoint(s, _atomic_species(f"g-{i}", e, (900.0,)))
        for i, (s, e) in enumerate(zip(coords, energies, strict=True))
    )
    rxn7 = Reaction(
        reactants=(r,),
        transition_state=_atomic_species("ts", 40.0, (900.0, -1000.0)),
        path=ReactionPath(pts),
    )
    cag_far_left = cag_kappa(rxn7, 300.0, variational_coordinate=-1.4)
    cag_mid_left = cag_kappa(rxn7, 300.0, variational_coordinate=-1.0)
    cag_peak = cag_kappa(rxn7, 300.0, variational_coordinate=0.0)
    assert 0.0 < cag_far_left < cag_mid_left < cag_peak == 1.0

    # Symmetric Eckart fallback when neither products nor path is supplied,
    # and thin/low barrier case where 16 * V1 * V2 < (h * c * nu*)^2 (d_arg < 0) at T = 50 K.
    rxn_thin = Reaction(
        reactants=(r,),
        transition_state=_atomic_species("ts_thin", 3.0, (900.0, -1800.0)),
    )
    eck_thin = reaction_eckart_kappa(rxn_thin, 50.0)
    log_eck_thin = log_reaction_eckart_kappa(rxn_thin, 50.0)
    assert eck_thin > 1.0 and math.isclose(math.log(eck_thin), log_eck_thin, rel_tol=1.0e-12)

    # muOMT with two profiles having distinct potential arrays (and above-barrier variable mass)
    p1 = TunnelingProfile(
        coordinates_angstrom=(-1.0, -0.5, 0.0, 0.5, 1.0),
        energies_kj_mol=(0.0, 14.0, 28.0, 14.0, 0.0),
        reduced_mass_amu=1.0,
        effective_masses_amu=(0.8, 0.7, 0.6, 0.7, 0.8),
        energy_grid_points=100,
    )
    p2 = TunnelingProfile(
        coordinates_angstrom=(-1.0, -0.5, 0.0, 0.5, 1.0),
        energies_kj_mol=(0.0, 15.0, 30.0, 15.0, 0.0),
        reduced_mass_amu=1.0,
        energy_grid_points=120,
    )
    assert 0.5 < profile_transmission_probability(p1, 31.0) < 1.0
    assert profile_muomt_kappa(p1, p2, 300.0) > 1.0
    assert log_profile_muomt_kappa(p1, p2, 300.0) > 0.0


def test_dimensionless_sct_scale_parity_and_eckart_dispatch_and_thin_barrier() -> None:
    from pyrate.constants import BOHR_ANGSTROM
    from pyrate.native import eckart_transmission, thermal_eckart_kappa
    from pyrate.tunneling import _log_eckart_transmission

    # 1. Regression for #21.1: varying frequencies => nonzero dt/ds; "bohr" (scaled),
    # "angstrom", and "dimensionless" must share the exact same physical length scale!
    s_bohr = (-1.2, -0.6, 0.0, 0.6, 1.2)
    energies = (0.0, 18.0, 36.0, 19.0, 2.0)
    freqs = (2200.0, 1600.0, 1100.0, 1500.0, 2100.0)
    curvs = ((0.35,), (0.70,), (0.95,), (0.65,), (0.30,))

    pts_bohr = tuple(
        PathPoint(s, _linear_surface(f"b-{i}", e, f), curvatures_bohr_inv=c)
        for i, (s, e, f, c) in enumerate(zip(s_bohr, energies, freqs, curvs, strict=True))
    )
    pts_ang = tuple(
        PathPoint(s * BOHR_ANGSTROM, _linear_surface(f"a-{i}", e, f), curvatures_bohr_inv=c)
        for i, (s, e, f, c) in enumerate(zip(s_bohr, energies, freqs, curvs, strict=True))
    )
    prof_bohr = path_tunneling_profile(
        ReactionPath(pts_bohr, coordinate_unit="bohr", reduced_mass_amu=1.0), method="sct"
    )
    prof_ang = path_tunneling_profile(
        ReactionPath(pts_ang, coordinate_unit="angstrom", reduced_mass_amu=1.0), method="sct"
    )
    prof_dim = path_tunneling_profile(
        ReactionPath(pts_ang, coordinate_unit="dimensionless", reduced_mass_amu=1.0), method="sct"
    )
    assert prof_bohr.effective_masses_amu is not None
    assert prof_ang.effective_masses_amu is not None
    assert prof_dim.effective_masses_amu is not None
    for mb, ma, md in zip(
        prof_bohr.effective_masses_amu,
        prof_ang.effective_masses_amu,
        prof_dim.effective_masses_amu,
        strict=True,
    ):
        assert math.isclose(mb, ma, rel_tol=1.0e-13)
        assert math.isclose(ma, md, rel_tol=1.0e-14)
    assert math.isclose(
        profile_wkb_kappa(prof_ang, 250.0),
        profile_wkb_kappa(prof_dim, 250.0),
        rel_tol=1.0e-14,
    )

    # 2. Regression for #21.2: direct dispatch to thermal_eckart_kappa (V1=120, V2=80 kJ/mol,
    # nu*=1800 cm^-1, T=80 K), cryo overflow fallback to _log_thermal_eckart_split, and
    # cancellation-free sum-of-squares denominator for ultra-thin barriers (d_arg -> -1, a_+ -> 0).
    r = _atomic_species("R", 0.0)
    p = _atomic_species("P", 40.0)
    ts_80k = _atomic_species("TS", 120.0, freqs_cm1=(-1800.0,))
    rxn_80k = Reaction(reactants=(r,), transition_state=ts_80k, products=(p,))
    v1_j = 120.0 * 1000.0 / AVOGADRO_MOL
    v2_j = 80.0 * 1000.0 / AVOGADRO_MOL
    assert math.isclose(
        reaction_eckart_kappa(rxn_80k, 80.0, energy_grid_points=400),
        thermal_eckart_kappa(v1_j, v2_j, 1800.0, 80.0, 400),
        rel_tol=1.0e-15,
    )

    # Cryo overflow (T = 20 K, V1 = V2 = 380 kJ/mol, nu* = 2200 cm^-1): kappa overflows float64,
    # while log_reaction_eckart_kappa remains finite via _log_thermal_eckart_split.
    rxn_cryo = Reaction(
        reactants=(r,),
        transition_state=_atomic_species("TS_cryo", 380.0, freqs_cm1=(-2200.0,)),
        products=(_atomic_species("P_sym", 0.0),),
    )
    assert math.isinf(reaction_eckart_kappa(rxn_cryo, 20.0))
    log_cryo = log_reaction_eckart_kappa(rxn_cryo, 20.0)
    assert math.isfinite(log_cryo) and log_cryo > 709.0

    # Ultra-thin barrier (d_arg -> -1, a_plus -> 0): exact parity without cancellation
    v_tiny_j = 1.0e-6 * 1000.0 / AVOGADRO_MOL
    for factor in (0.01, 0.5, 1.0, 2.5):
        e_j = factor * v_tiny_j
        p_ref = eckart_transmission(e_j, v_tiny_j, v_tiny_j, 2500.0)
        log_p = _log_eckart_transmission(e_j, v_tiny_j, v_tiny_j, 2500.0)
        assert math.isfinite(log_p)
        assert math.isclose(math.exp(log_p), p_ref, rel_tol=1.0e-12)
