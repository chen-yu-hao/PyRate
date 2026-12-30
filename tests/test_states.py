from __future__ import annotations

import math
import os
import subprocess
import sys
import warnings

import numpy as np
import pytest

from pyrate.constants import BOLTZMANN_J_K, WAVENUMBER_TO_J
from pyrate.models import ElectronicState, PathPoint, ReactionPath, Species
from pyrate.partition import (
    log_electronic_partition,
    log_rotational_partition,
    log_vibrational_partition,
    zero_point_energy_kj_mol,
)
from pyrate.states import (
    _causal_convolve,
    _unified_statistical_sum_of_states_1d,
    microcanonical_path_factors,
    rovibrational_sum_of_states,
    vibrational_density_of_states,
    vibrational_sum_of_states,
)


def test_vibrational_density_and_sum_combinatorics() -> None:
    # 3 degenerate 100 cm^-1 modes: density at 100*k is C(k+2, 2), sum at 100*K is C(K+3, 3)
    energies, density = vibrational_density_of_states([100.0, 100.0, 100.0], 1.0, 600.0)
    _, sum_states = vibrational_sum_of_states([100.0, 100.0, 100.0], 1.0, 600.0)
    assert energies.size == 601
    for k in range(7):
        idx = 100 * k
        expected_rho = (k + 1) * (k + 2) // 2
        expected_sum = (k + 1) * (k + 2) * (k + 3) // 6
        assert math.isclose(float(density[idx]), float(expected_rho), rel_tol=1.0e-14)
        assert math.isclose(float(sum_states[idx]), float(expected_sum), rel_tol=1.0e-14)

    # Zero and negative (imaginary TS) frequencies are ignored
    _, density_with_imag = vibrational_density_of_states(
        [100.0, 0.0, -850.0, 100.0, 100.0], 1.0, 600.0
    )
    assert np.array_equal(density, density_with_imag)


def test_ieee754_bin_resolution_zero_max_and_empty_frequencies() -> None:
    # In Python float64, 1.0 // 0.1 == 9.0 and 0.3 // 0.1 == 2.0; verify exact bin counts.
    e1, d1 = vibrational_density_of_states([0.1], 0.1, 1.0)
    assert e1.size == 11
    assert math.isclose(float(e1[-1]), 1.0, rel_tol=1.0e-14)
    assert np.allclose(d1, np.ones(11))

    e2, _ = vibrational_density_of_states([0.1], 0.1, 0.3)
    assert e2.size == 4
    assert math.isclose(float(e2[-1]), 0.3, rel_tol=1.0e-14)

    # maximum_energy_cm1 == 0.0 -> 1 bin at E = 0 with ground-state count 1
    e0, s0 = vibrational_sum_of_states([500.0, 1000.0], 5.0, 0.0)
    assert np.array_equal(e0, np.array([0.0]))
    assert np.array_equal(s0, np.array([1.0]))

    # Empty frequencies -> single state at E = 0, cumulative sum == 1 everywhere
    e_empty, d_empty = vibrational_density_of_states((), 10.0, 50.0)
    _, s_empty = vibrational_sum_of_states((), 10.0, 50.0)
    assert e_empty.size == 6
    assert float(d_empty[0]) == 1.0
    assert np.all(d_empty[1:] == 0.0)
    assert np.all(s_empty == 1.0)


def test_rovibrational_laplace_transform_matches_partition_for_all_rotor_classes() -> None:
    """Laplace-Stieltjes transform of N_rovib(E) must recover Q_rot * Q_vib * g_elec."""

    temperature_k = 400.0
    grain_cm1 = 1.0
    max_e_cm1 = 22000.0
    energies_cm1 = np.arange(int(max_e_cm1) + 1, dtype=np.float64) * grain_cm1
    kt_cm1 = (BOLTZMANN_J_K * temperature_k) / WAVENUMBER_TO_J

    models = (
        Species(
            name="atomic-osc",
            mass_amu_override=20.0,
            rotor_type="atomic",
            frequencies_cm1=(400.0, 900.0),
            electronic_states=(ElectronicState(degeneracy=2, energy_kj_mol=0.0),),
        ),
        Species(
            name="linear-rotor",
            mass_amu_override=28.0,
            rotor_type="linear",
            moments_of_inertia_amu_a2=(12.0,),
            symmetry_number=2,
            frequencies_cm1=(500.0, 1100.0),
            electronic_states=(ElectronicState(degeneracy=2, energy_kj_mol=0.0),),
        ),
        Species(
            name="nonlinear-rotor",
            mass_amu_override=32.0,
            rotor_type="nonlinear",
            moments_of_inertia_amu_a2=(8.0, 14.0, 18.0),
            symmetry_number=2,
            frequencies_cm1=(350.0, 750.0, 1300.0),
            electronic_states=(ElectronicState(degeneracy=3, energy_kj_mol=0.0),),
        ),
    )

    for sp in models:
        vag = sp.electronic_energy_kj_mol + zero_point_energy_kj_mol(sp)
        n_rovib = rovibrational_sum_of_states(
            sp, energies_cm1, grain_cm1, reference_vag_kj_mol=vag
        )
        # Discrete Laplace-Stieltjes integral: (dE / kT) * sum_k N(E_k) * exp(-(E_k + 0.5*dE)/kT)
        weights = (grain_cm1 / kt_cm1) * np.exp(-(energies_cm1 + 0.5 * grain_cm1) / kt_cm1)
        q_from_states = float(np.dot(n_rovib, weights))
        q_exact = math.exp(
            log_rotational_partition(sp, temperature_k)
            + log_vibrational_partition(sp, temperature_k)
            + log_electronic_partition(sp, temperature_k)
        )
        assert math.isclose(q_from_states, q_exact, rel_tol=2.5e-3), (
            f"Laplace mismatch for {sp.name}: {q_from_states} vs {q_exact}"
        )


def test_causal_convolve_sparse_and_dense_match_direct_convolve() -> None:
    rng = np.random.default_rng(42)
    # Dense path (> 32 non-zeros)
    for length in (512, 2048):
        a = rng.uniform(0.0, 5.0, size=length)
        b = np.power(np.arange(length, dtype=np.float64) + 0.5, 1.5)
        expected = np.convolve(a, b)[:length]
        actual = _causal_convolve(a, b)
        assert np.allclose(actual, expected, rtol=1.0e-14, atol=1.0e-14)

    # Sparse path (<= 32 non-zeros, typical of few-mode or high-frequency grids)
    a_sparse = np.zeros(1024, dtype=np.float64)
    a_sparse[[0, 37, 120, 415, 900]] = [1.0, 2.0, 3.0, 5.0, 8.0]
    b_sparse = np.power(np.arange(1024, dtype=np.float64) + 0.5, 1.5)
    assert np.allclose(
        _causal_convolve(a_sparse, b_sparse),
        np.convolve(a_sparse, b_sparse)[:1024],
        rtol=1.0e-14,
        atol=1.0e-14,
    )
    assert _causal_convolve(np.array([]), np.array([])).size == 0
    assert np.all(_causal_convolve(np.zeros(16), np.ones(16)) == 0.0)


def test_rovibrational_nonstandard_grids_shifts_and_unsorted_elec() -> None:
    sp = Species(
        name="test-sp",
        mass_amu_override=28.0,
        rotor_type="linear",
        moments_of_inertia_amu_a2=(10.0,),
        electronic_energy_kj_mol=10.0,
        frequencies_cm1=(500.0,),
        electronic_states=(
            ElectronicState(degeneracy=5, energy_kj_mol=30.0),
            ElectronicState(degeneracy=2, energy_kj_mol=0.0),
        ),
    )
    vag = sp.electronic_energy_kj_mol + zero_point_energy_kj_mol(sp)
    full_grid = np.arange(2001, dtype=np.float64) * 1.0
    full_n = rovibrational_sum_of_states(sp, full_grid, 1.0, reference_vag_kj_mol=vag)

    # Arbitrary query subset including negative (sub-threshold) energies
    query = np.array([-50.0, -0.5, 0.0, 500.0, 1250.0])
    queried_n = rovibrational_sum_of_states(sp, query, 1.0, reference_vag_kj_mol=vag)
    assert queried_n[0] == 0.0
    assert queried_n[1] == 0.0
    assert math.isclose(float(queried_n[2]), float(full_n[0]), rel_tol=1.0e-13)
    assert math.isclose(float(queried_n[3]), float(full_n[500]), rel_tol=1.0e-13)
    assert math.isclose(float(queried_n[4]), float(full_n[1250]), rel_tol=1.0e-13)

    # Empty grid returns empty array
    assert rovibrational_sum_of_states(sp, np.array([]), 1.0).size == 0

    # Reference V_a^G higher than species V_a^G (negative shift -> already open at E = 0)
    open_at_zero = rovibrational_sum_of_states(
        sp, np.arange(100, dtype=np.float64), 1.0, reference_vag_kj_mol=vag + 5.0
    )
    assert float(open_at_zero[0]) > float(full_n[0])

    # Regression: fractional sub-grain positive shift (shift_cm1 = 4.0 < 0.5 * grain_cm1 = 5.0)
    # must strictly return N(E) == 0 for E < shift_cm1 and agree across standard & arbitrary grids.
    from pyrate.constants import WAVENUMBER_TO_KJ_MOL

    ref_below_by_4cm1 = vag - 4.0 * WAVENUMBER_TO_KJ_MOL
    std_grid = np.array([0.0, 10.0, 20.0], dtype=np.float64)
    ext_grid = np.array([-10.0, 0.0, 10.0, 20.0], dtype=np.float64)
    n_std = rovibrational_sum_of_states(
        sp, std_grid, 10.0, reference_vag_kj_mol=ref_below_by_4cm1
    )
    n_ext = rovibrational_sum_of_states(
        sp, ext_grid, 10.0, reference_vag_kj_mol=ref_below_by_4cm1
    )
    assert float(n_std[0]) == 0.0
    assert float(n_std[1]) > 0.0
    assert np.allclose(n_std, n_ext[1:], rtol=1.0e-14, atol=1.0e-14)


def test_unified_statistical_symmetric_double_barrier_and_extreme_regimes() -> None:
    def _surf(name: str, energy_kj: float) -> Species:
        return Species(
            name=name,
            mass_amu_override=30.0,
            rotor_type="nonlinear",
            moments_of_inertia_amu_a2=(10.0, 15.0, 20.0),
            electronic_energy_kj_mol=energy_kj,
            frequencies_cm1=(500.0, 900.0, 1400.0),
        )

    # 1. Symmetric double barrier with deep intermediate well -> gamma_us ~ 0.5
    sym_points = tuple(
        PathPoint(s, _surf(f"s{i}", e))
        for i, (s, e) in enumerate(
            ((-1.0, 0.0), (-0.5, 50.0), (0.0, 0.0), (0.5, 50.0), (1.0, 0.0))
        )
    )
    sym_path = ReactionPath(sym_points)
    g_muvt, g_us = microcanonical_path_factors(sym_path, 300.0)
    assert math.isclose(g_muvt, 1.0, abs_tol=1.0e-2)
    assert math.isclose(g_us, 0.5, abs_tol=2.0e-2)

    # 2. Plateau handling in 1D US helper
    assert _unified_statistical_sum_of_states_1d(np.array([10.0, 0.0, 5.0, 0.0, 10.0])) == 0.0
    # Monotonic step is NOT a double bottleneck
    mono_step = np.array([10.0, 6.0, 6.0, 4.0, 10.0])
    assert math.isclose(_unified_statistical_sum_of_states_1d(mono_step), 4.0, rel_tol=1.0e-14)
    # Flat-bottomed double bottleneck separated by well
    flat_double = np.array([10.0, 4.0, 4.0, 100.0, 4.0, 10.0])
    expected_us = 1.0 / (0.25 + 0.25 - 0.01)
    assert math.isclose(
        _unified_statistical_sum_of_states_1d(flat_double), expected_us, rel_tol=1.0e-14
    )

    # 3. Extreme low-T / high-barrier (T=50 K, V=320 kJ/mol) and high-T / high-barrier
    #    (T=5000 K, V=600 kJ/mol) must not emit overflow RuntimeWarnings.
    high_barrier_pts = tuple(
        PathPoint(s, _surf(f"hb{i}", e))
        for i, (s, e) in enumerate(
            ((-1.0, 0.0), (-0.5, 320.0), (0.0, 150.0), (0.5, 320.0), (1.0, 0.0))
        )
    )
    hb_path = ReactionPath(high_barrier_pts)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        gm_low, gu_low = microcanonical_path_factors(hb_path, 50.0)
        assert 0.0 < gu_low < gm_low <= 1.0

        very_high_pts = tuple(
            PathPoint(s, _surf(f"vh{i}", e))
            for i, (s, e) in enumerate(
                ((-1.0, 0.0), (-0.5, 600.0), (0.0, 200.0), (0.5, 600.0), (1.0, 0.0))
            )
        )
        gm_hi, gu_hi = microcanonical_path_factors(ReactionPath(very_high_pts), 5000.0)
        assert 0.0 < gu_hi < gm_hi <= 1.0


def test_states_validation_errors() -> None:
    with pytest.raises(ValueError, match="grain_cm1"):
        vibrational_density_of_states([100.0], 0.0, 500.0)
    with pytest.raises(ValueError, match="grain_cm1"):
        vibrational_density_of_states([100.0], -1.0, 500.0)
    with pytest.raises(ValueError, match="maximum_energy_cm1"):
        vibrational_density_of_states([100.0], 1.0, -10.0)
    with pytest.raises(ValueError, match="maximum_energy_cm1"):
        vibrational_density_of_states([100.0], 1.0, float("inf"))
    with pytest.raises(ValueError, match="finite"):
        vibrational_density_of_states([100.0, float("nan")], 1.0, 500.0)

    sp = Species(name="a", mass_amu_override=10.0, rotor_type="atomic")
    with pytest.raises(ValueError, match="grain_cm1"):
        rovibrational_sum_of_states(sp, np.array([0.0, 1.0]), 0.0)
    with pytest.raises(ValueError, match="1D"):
        rovibrational_sum_of_states(sp, np.zeros((2, 2)), 1.0)
    with pytest.raises(ValueError, match="reference_vag_kj_mol"):
        rovibrational_sum_of_states(sp, np.array([0.0]), 1.0, reference_vag_kj_mol=float("nan"))

    pts = (
        PathPoint(-1.0, sp),
        PathPoint(0.0, sp),
        PathPoint(1.0, sp),
    )
    path = ReactionPath(pts)
    with pytest.raises(ValueError, match="temperature"):
        microcanonical_path_factors(path, 0.0)
    with pytest.raises(ValueError, match="grain_cm1"):
        microcanonical_path_factors(path, 300.0, grain_cm1=-5.0)


def test_states_native_and_python_fallback_parity() -> None:
    code = (
        "import json, numpy as np\n"
        "from pyrate.models import Species\n"
        "from pyrate.states import rovibrational_sum_of_states, vibrational_sum_of_states\n"
        "e, s = vibrational_sum_of_states([135.0, 420.0, 980.0], 2.5, 2500.0)\n"
        "sp = Species(name='m', mass_amu_override=28.0, rotor_type='nonlinear',\n"
        "             moments_of_inertia_amu_a2=(9.0, 14.0, 19.0),\n"
        "             frequencies_cm1=(210.0, 640.0, 1150.0))\n"
        "rv = rovibrational_sum_of_states(sp, e, 2.5, reference_vag_kj_mol=0.0)\n"
        "print(json.dumps([float(s[-1]), float(rv[-1]), float(np.sum(rv))]))\n"
    )
    env_native = dict(os.environ)
    env_native.pop("PYRATE_DISABLE_NATIVE", None)
    env_fallback = {**env_native, "PYRATE_DISABLE_NATIVE": "1"}

    out_native = subprocess.check_output(
        [sys.executable, "-c", code], env=env_native, text=True
    ).strip()
    out_fallback = subprocess.check_output(
        [sys.executable, "-c", code], env=env_fallback, text=True
    ).strip()

    import json

    vals_native = json.loads(out_native)
    vals_fallback = json.loads(out_fallback)
    for v_nat, v_fb in zip(vals_native, vals_fallback, strict=True):
        assert math.isclose(v_nat, v_fb, rel_tol=1.0e-13)
