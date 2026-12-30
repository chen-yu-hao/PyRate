from __future__ import annotations

import concurrent.futures
import gc
import json
import math
import os
import subprocess
import sys
from collections.abc import Callable
from typing import ParamSpec, TypeVar

import numpy as np
import pytest

import pyrate.native as native_mod
from pyrate.constants import (
    AMU_KG,
    ANGSTROM_M,
    AVOGADRO_MOL,
    BOLTZMANN_J_K,
    LIGHT_SPEED_M_S,
    PLANCK_J_S,
)
from pyrate.native import (
    HAS_NATIVE,
    RefinedMaximum,
    backend_info,
    beyer_swinehart,
    eckart_transmission,
    harmonic_log_partition,
    refine_maximum,
    refine_minimum,
    thermal_eckart_kappa,
    thermal_wkb_kappa,
    thermal_wkb_profile_kappa,
    wigner_kappa,
    wkb_exponent,
    wkb_exponent_profile,
)

P = ParamSpec("P")
T = TypeVar("T")


def _eval_both(
    monkeypatch: pytest.MonkeyPatch,
    fn: Callable[P, T],
    *args: P.args,
    **kwargs: P.kwargs,
) -> tuple[T, T]:
    """Evaluate ``fn(*args, **kwargs)`` under the active backend and Python fallback."""

    active = fn(*args, **kwargs)
    with monkeypatch.context() as ctx:
        ctx.setattr(native_mod, "_cpp", None)
        fallback = fn(*args, **kwargs)
    return active, fallback


def test_backend_reports_version() -> None:
    info = backend_info()
    assert info["backend"] in {"cpp", "python"}
    assert isinstance(info["version"], str)


def test_disable_native_env_switches_backend_in_subprocess() -> None:
    env = os.environ.copy()
    env["PYRATE_DISABLE_NATIVE"] = "1"
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import json; from pyrate.native import backend_info; "
            "print(json.dumps(backend_info()))",
        ],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    info = json.loads(proc.stdout.strip())
    assert info == {
        "native": False,
        "backend": "python",
        "version": "python-fallback-0.2",
    }


def test_refine_maximum_uses_local_polynomial() -> None:
    x = np.linspace(-1.0, 1.0, 5)
    y = 3.0 - 2.0 * (x - 0.2) ** 2
    result = refine_maximum(x, y)
    assert math.isclose(result.coordinate, 0.2, abs_tol=2.0e-3)
    assert math.isclose(result.value, 3.0, abs_tol=1.0e-5)
    assert result.fit_points == 5


def test_refine_maximum_near_boundary_uses_three_point_fitmax() -> None:
    # Maximum at index 1 triggers Polyrate FITMAX 3-point parabolic fit
    x = np.array([-1.0, -0.5, 0.0, 0.5, 1.0])
    y = 4.0 - 3.0 * (x - (-0.45)) ** 2
    result = refine_maximum(x, y)
    assert result.fit_points == 3
    assert math.isclose(result.coordinate, -0.45, abs_tol=2.0e-3)
    assert math.isclose(result.value, 4.0, abs_tol=1.0e-4)


def test_refine_minimum_finds_intermediate_well() -> None:
    x = np.linspace(-1.0, 1.0, 5)
    y = 1.5 + 4.0 * (x + 0.15) ** 2
    result = refine_minimum(x, y)
    assert math.isclose(result.coordinate, -0.15, abs_tol=2.0e-3)
    assert math.isclose(result.value, 1.5, abs_tol=1.0e-4)


def test_beyer_swinehart_known_small_case() -> None:
    density = beyer_swinehart((100.0, 200.0), 100.0, 6)
    assert density.tolist() == [1.0, 1.0, 2.0, 2.0, 3.0, 3.0]


def test_harmonic_kernel_ignores_imaginary_frequency() -> None:
    assert math.isclose(
        harmonic_log_partition((500.0, -1000.0), 300.0),
        harmonic_log_partition((500.0,), 300.0),
        rel_tol=1.0e-15,
    )


def test_variable_mass_wkb_profile_enhances_tunneling() -> None:
    coords = tuple(s * ANGSTROM_M for s in (-1.0, -0.5, 0.0, 0.5, 1.0))
    kj_to_j = 1000.0 / AVOGADRO_MOL
    pots = tuple(v * kj_to_j for v in (0.0, 15.0, 30.0, 15.0, 0.0))
    masses_uniform = tuple(AMU_KG for _ in coords)
    masses_reduced = tuple(0.5 * AMU_KG for _ in coords)

    theta_uniform = wkb_exponent_profile(coords, pots, 10.0 * kj_to_j, masses_uniform)
    theta_reduced = wkb_exponent_profile(coords, pots, 10.0 * kj_to_j, masses_reduced)
    assert math.isclose(theta_reduced, theta_uniform / math.sqrt(2.0), rel_tol=1.0e-12)

    kappa_uniform = thermal_wkb_kappa(coords, pots, 300.0, AMU_KG, 200)
    kappa_profile_uniform = thermal_wkb_profile_kappa(coords, pots, 300.0, masses_uniform, 200)
    kappa_profile_reduced = thermal_wkb_profile_kappa(coords, pots, 300.0, masses_reduced, 200)
    assert math.isclose(kappa_uniform, kappa_profile_uniform, rel_tol=1.0e-12)
    assert kappa_profile_reduced > kappa_uniform > 1.0


def test_eckart_transmission_and_thermal_kappa() -> None:
    kj_to_j = 1000.0 / AVOGADRO_MOL
    v1_j = 25.0 * kj_to_j
    v2_j = 30.0 * kj_to_j
    p_low = eckart_transmission(5.0 * kj_to_j, v1_j, v2_j, 1200.0)
    p_top = eckart_transmission(v1_j, v1_j, v2_j, 1200.0)
    p_high = eckart_transmission(60.0 * kj_to_j, v1_j, v2_j, 1200.0)
    assert 0.0 < p_low < p_top < p_high <= 1.0

    kappa = thermal_eckart_kappa(v1_j, v2_j, 1200.0, 300.0, 240)
    assert kappa > 1.0
    assert math.isfinite(kappa)


def test_eckart_matches_parabolic_and_wigner_limits() -> None:
    """Guard the Johnston-Heicklen prefactors against analytic limits."""

    h_c = PLANCK_J_S * LIGHT_SPEED_M_S * 100.0
    barrier_j = 100.0e3 / AVOGADRO_MOL
    frequency_cm1 = 1000.0
    quantum_j = h_c * frequency_cm1

    # Just below a high barrier the Eckart potential is locally parabolic:
    # P(E) -> 1 / (1 + exp(2 pi (V - E) / (h nu*))).
    assert math.isclose(
        eckart_transmission(barrier_j, barrier_j, barrier_j, frequency_cm1), 0.5, rel_tol=5.0e-2
    )
    energy_j = barrier_j - 0.25 * quantum_j
    parabolic = 1.0 / (1.0 + math.exp(2.0 * math.pi * (barrier_j - energy_j) / quantum_j))
    assert math.isclose(
        eckart_transmission(energy_j, barrier_j, barrier_j, frequency_cm1),
        parabolic,
        rel_tol=1.0e-1,
    )

    # High temperature: kappa -> 1 + (h nu* / k_B T)^2 / 24 (Wigner).
    ratio = quantum_j / (BOLTZMANN_J_K * 3000.0)
    kappa_hot = thermal_eckart_kappa(barrier_j, barrier_j, frequency_cm1, 3000.0, 2000)
    assert math.isclose(kappa_hot - 1.0, ratio * ratio / 24.0, rel_tol=0.3)

    # Independent midpoint-rule evaluation of the textbook formula.
    assert math.isclose(
        thermal_eckart_kappa(barrier_j, barrier_j, frequency_cm1, 300.0, 2000),
        3.2462,
        rel_tol=2.0e-3,
    )
    asym = thermal_eckart_kappa(
        40.0e3 / AVOGADRO_MOL, 60.0e3 / AVOGADRO_MOL, 1500.0, 300.0, 2000
    )
    assert math.isclose(asym, 14.521, rel_tol=2.0e-3)


def test_cpp_and_fallback_exact_parity_across_all_kernels(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    kj_to_j = 1000.0 / AVOGADRO_MOL

    # 1. harmonic_log_partition (including generator input & ultra-small theta/T)
    freqs = [0.0, -500.0, 1.0e-14, 120.0, 850.0, 3100.0]
    c_harm, p_harm = _eval_both(
        monkeypatch,
        lambda: harmonic_log_partition((f for f in freqs), 500.0),
    )
    assert math.isfinite(c_harm) and math.isclose(c_harm, p_harm, rel_tol=1.0e-13)

    # 2. wigner_kappa
    c_wig, p_wig = _eval_both(monkeypatch, lambda: wigner_kappa(-1350.0, 250.0))
    assert math.isclose(c_wig, p_wig, rel_tol=1.0e-15)

    # 3. refine_maximum & refine_minimum (5-pt quartic, 3-pt parabolic, singular fallback)
    x_grid = np.linspace(-2.0, 2.0, 9, dtype=np.float64)
    y_quartic = 12.0 - 3.5 * (x_grid - 0.17) ** 2 - 0.4 * (x_grid - 0.17) ** 4
    c_max, p_max = _eval_both(monkeypatch, lambda: refine_maximum(x_grid, y_quartic))
    assert isinstance(c_max, RefinedMaximum)
    assert c_max.fit_points == p_max.fit_points == 5
    assert c_max.sample_index == p_max.sample_index
    assert math.isclose(c_max.coordinate, p_max.coordinate, abs_tol=1.0e-13)
    assert math.isclose(c_max.value, p_max.value, rel_tol=1.0e-13)

    c_min, p_min = _eval_both(monkeypatch, lambda: refine_minimum(x_grid, -y_quartic))
    assert c_min.fit_points == p_min.fit_points == 5
    assert math.isclose(c_min.coordinate, p_min.coordinate, abs_tol=1.0e-13)
    assert math.isclose(c_min.value, p_min.value, rel_tol=1.0e-13)

    x_singular = np.array([0.0, 1.0e-16, 2.0e-16, 3.0e-16, 1.0], dtype=np.float64)
    y_singular = np.array([1.0, 2.0, 5.0, 3.0, 0.0], dtype=np.float64)
    c_sing, p_sing = _eval_both(
        monkeypatch, lambda: refine_maximum(x_singular, y_singular)
    )
    assert c_sing == p_sing
    assert c_sing.fit_points == 1

    # 4. wkb_exponent & wkb_exponent_profile (single-lobe, flat-top, and double-lobe barriers)
    s_m = np.linspace(-1.5, 1.5, 61, dtype=np.float64) * ANGSTROM_M
    v_single = 45.0 * kj_to_j * np.exp(-((s_m / (0.6 * ANGSTROM_M)) ** 2))
    v_double = (
        35.0 * kj_to_j * np.exp(-(((s_m + 0.5 * ANGSTROM_M) / (0.3 * ANGSTROM_M)) ** 2))
        + 38.0 * kj_to_j * np.exp(-(((s_m - 0.5 * ANGSTROM_M) / (0.3 * ANGSTROM_M)) ** 2))
    )
    m_prof = AMU_KG * (0.6 + 0.4 * np.cos(s_m / ANGSTROM_M) ** 2)

    for pot in (v_single, v_double):
        for e_frac in (0.15, 0.5, 0.99):
            e_j = float(np.max(pot)) * e_frac
            c_wkb, p_wkb = _eval_both(monkeypatch, wkb_exponent, s_m, pot, e_j, AMU_KG)
            assert math.isclose(c_wkb, p_wkb, rel_tol=1.0e-13)
            c_prof, p_prof = _eval_both(
                monkeypatch, wkb_exponent_profile, s_m, pot, e_j, m_prof
            )
            assert math.isclose(c_prof, p_prof, rel_tol=1.0e-13)

        c_twkb, p_twkb = _eval_both(
            monkeypatch, thermal_wkb_kappa, s_m, pot, 220.0, AMU_KG, 121
        )
        assert math.isclose(c_twkb, p_twkb, rel_tol=1.0e-12)
        c_tprof, p_tprof = _eval_both(
            monkeypatch, thermal_wkb_profile_kappa, s_m, pot, 220.0, m_prof, 121
        )
        assert math.isclose(c_tprof, p_tprof, rel_tol=1.0e-12)

    # Nearly-flat segment u1 ~= u0 (guards against (u1^1.5 - u0^1.5)/(u1 - u0) cancellation)
    coords_flat = np.array([0.0, 1.0e-10], dtype=np.float64)
    pots_flat = np.array([30.0 * kj_to_j, 30.0 * kj_to_j * (1.0 + 1.0e-10)], dtype=np.float64)
    c_flat, p_flat = _eval_both(
        monkeypatch, wkb_exponent, coords_flat, pots_flat, 10.0 * kj_to_j, AMU_KG
    )
    expected_flat = (
        (2.0 / (PLANCK_J_S / (2.0 * math.pi)))
        * math.sqrt(2.0 * AMU_KG)
        * 1.0e-10
        * math.sqrt(20.0 * kj_to_j * (1.0 + 0.75e-10))
    )
    assert math.isclose(c_flat, p_flat, rel_tol=1.0e-14)
    assert math.isclose(c_flat, expected_flat, rel_tol=1.0e-9)

    # 5. eckart_transmission & thermal_eckart_kappa (thick d_arg >= 0 and thin d_arg < 0)
    for v1_kj, v2_kj, nu_cm1 in ((45.0, 60.0, 1400.0), (1.0, 1.2, 2500.0)):
        v1 = v1_kj * kj_to_j
        v2 = v2_kj * kj_to_j
        for e_kj in (0.2, 0.8, v1_kj, v1_kj + 15.0):
            energy_val = e_kj * kj_to_j
            c_eck, p_eck = _eval_both(
                monkeypatch, eckart_transmission, energy_val, v1, v2, nu_cm1
            )
            assert math.isclose(c_eck, p_eck, rel_tol=1.0e-13, abs_tol=1.0e-15)

        for temp_k in (50.0, 300.0, 2000.0):
            c_teck, p_teck = _eval_both(
                monkeypatch, thermal_eckart_kappa, v1, v2, nu_cm1, temp_k, 200
            )
            assert math.isfinite(c_teck)
            assert math.isclose(c_teck, p_teck, rel_tol=1.0e-12)

    # 6. beyer_swinehart (including half-integer bin ratios 2.5, 1.5, 0.5!)
    half_freqs = (50.0, 150.0, 250.0, 350.0, 0.0, -200.0, 99_999.0)
    c_dos, p_dos = _eval_both(
        monkeypatch, lambda: beyer_swinehart(half_freqs, 100.0, 25)
    )
    np.testing.assert_allclose(c_dos, p_dos, rtol=0.0, atol=0.0)


def test_non_contiguous_numpy_slices_match_contiguous_arrays(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    kj_to_j = 1000.0 / AVOGADRO_MOL
    full_x = np.linspace(-2.0, 2.0, 41, dtype=np.float64)
    full_v = 35.0 * kj_to_j * np.maximum(0.0, 1.0 - (full_x / 1.5) ** 2)
    full_m = AMU_KG * (0.8 + 0.2 * np.sin(full_x) ** 2)

    # Stride-2 slice and column slice of a 2-D array (both non-C-contiguous!)
    x_slice = (full_x * ANGSTROM_M)[::2]
    v_slice = full_v[::2]
    m_slice = full_m[::2]
    assert not x_slice.flags["C_CONTIGUOUS"]
    assert not v_slice.flags["C_CONTIGUOUS"]

    mat = np.column_stack([full_v, 3.0 - 2.0 * (full_x - 0.12) ** 2, full_x])
    y_col = mat[::3, 1]
    x_col = mat[::3, 2]
    assert not y_col.flags["C_CONTIGUOUS"]
    assert not x_col.flags["C_CONTIGUOUS"]

    x_contig = np.ascontiguousarray(x_slice)
    v_contig = np.ascontiguousarray(v_slice)
    m_contig = np.ascontiguousarray(m_slice)

    for disable in (False, True):
        with monkeypatch.context() as ctx:
            if disable:
                ctx.setattr(native_mod, "_cpp", None)
            assert math.isclose(
                wkb_exponent(x_slice, v_slice, 12.0 * kj_to_j, AMU_KG),
                wkb_exponent(x_contig, v_contig, 12.0 * kj_to_j, AMU_KG),
                rel_tol=1.0e-15,
            )
            assert math.isclose(
                wkb_exponent_profile(x_slice, v_slice, 12.0 * kj_to_j, m_slice),
                wkb_exponent_profile(x_contig, v_contig, 12.0 * kj_to_j, m_contig),
                rel_tol=1.0e-15,
            )
            assert math.isclose(
                thermal_wkb_kappa(x_slice, v_slice, 300.0, AMU_KG, 120),
                thermal_wkb_kappa(x_contig, v_contig, 300.0, AMU_KG, 120),
                rel_tol=1.0e-15,
            )
            assert math.isclose(
                thermal_wkb_profile_kappa(x_slice, v_slice, 300.0, m_slice, 120),
                thermal_wkb_profile_kappa(x_contig, v_contig, 300.0, m_contig, 120),
                rel_tol=1.0e-15,
            )
            ref_slice = refine_maximum(x_col, y_col)
            ref_contig = refine_maximum(
                np.ascontiguousarray(x_col), np.ascontiguousarray(y_col)
            )
            assert ref_slice == ref_contig

            freqs_mat = np.column_stack(
                [np.linspace(100.0, 900.0, 9), np.linspace(150.0, 950.0, 9)]
            )
            freqs_slice = freqs_mat[:, 1]
            assert not freqs_slice.flags["C_CONTIGUOUS"]
            assert math.isclose(
                harmonic_log_partition(freqs_slice, 400.0),
                harmonic_log_partition(np.ascontiguousarray(freqs_slice), 400.0),
                rel_tol=1.0e-15,
            )
            np.testing.assert_allclose(
                beyer_swinehart(freqs_slice, 25.0, 200),
                beyer_swinehart(np.ascontiguousarray(freqs_slice), 25.0, 200),
                rtol=0.0,
                atol=0.0,
            )


def test_wrong_dtype_and_dimension_rejection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    good_x = np.array([0.0, 1.0, 2.0, 3.0], dtype=np.float64)
    good_y = np.array([0.0, 2.0, 1.0, 0.0], dtype=np.float64)

    bad_dtypes: list[object] = [
        np.array([1.0 + 2.0j, 2.0 + 0.0j, 3.0 + 0.0j, 4.0 + 0.0j], dtype=np.complex128),
        np.array([1.0 + 0.0j, 2.0 + 0.0j, 3.0 + 0.0j, 4.0 + 0.0j], dtype=np.complex64),
        np.array([True, False, True, False], dtype=np.bool_),
        np.array(["0.0", "1.0", "2.0", "3.0"]),
        np.array([object(), object(), object(), object()], dtype=object),
        b"0123456789abcdef0123456789abcdef",
        "0123",
        [True, False, True, False],
        ["0.0", "1.0", "2.0", "3.0"],
    ]
    bad_dims: list[object] = [
        np.array(1.0, dtype=np.float64),
        np.ones((2, 2), dtype=np.float64),
        np.ones((2, 2, 1), dtype=np.float64),
    ]

    for disable in (False, True):
        with monkeypatch.context() as ctx:
            if disable:
                ctx.setattr(native_mod, "_cpp", None)
            for bad in bad_dtypes:
                with pytest.raises(TypeError):
                    refine_maximum(bad, good_y)  # type: ignore[arg-type]
                with pytest.raises(TypeError):
                    refine_maximum(good_x, bad)  # type: ignore[arg-type]
                with pytest.raises(TypeError):
                    wkb_exponent(bad, good_y, 0.5, AMU_KG)  # type: ignore[arg-type]
                with pytest.raises(TypeError):
                    harmonic_log_partition(bad, 300.0)  # type: ignore[arg-type]
                with pytest.raises(TypeError):
                    beyer_swinehart(bad, 10.0, 20)  # type: ignore[arg-type]

            for bad_nd in bad_dims:
                with pytest.raises(ValueError):
                    refine_maximum(bad_nd, good_y)  # type: ignore[arg-type]
                with pytest.raises(ValueError):
                    refine_maximum(good_x, bad_nd)  # type: ignore[arg-type]
                with pytest.raises(ValueError):
                    wkb_exponent(bad_nd, good_y, 0.5, AMU_KG)  # type: ignore[arg-type]
                with pytest.raises(ValueError):
                    thermal_wkb_kappa(bad_nd, good_y, 300.0, AMU_KG)  # type: ignore[arg-type]
                with pytest.raises(ValueError):
                    harmonic_log_partition(bad_nd, 300.0)  # type: ignore[arg-type]
                with pytest.raises(ValueError):
                    beyer_swinehart(bad_nd, 10.0, 20)  # type: ignore[arg-type]


def test_direct_cpp_buffer_protocol_validation_and_zero_refcount_leaks() -> None:
    if not HAS_NATIVE:
        pytest.skip("compiled pyrate._kernels not active")
    from pyrate import _kernels

    arr_int64 = np.array([1, 2, 3, 4], dtype=np.int64)
    arr_uint64 = np.array([1, 2, 3, 4], dtype=np.uint64)
    arr_f32 = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
    arr_c64 = np.array([1.0 + 0.0j, 2.0 + 0.0j, 3.0 + 0.0j], dtype=np.complex64)
    arr_be = np.array([1.0, 2.0, 3.0, 4.0], dtype=">f8")
    arr_2d = np.ones((2, 2), dtype=np.float64)
    arr_0d = np.array(1.0, dtype=np.float64)
    arr_nan = np.array([0.0, 1.0, float("nan"), 3.0], dtype=np.float64)
    valid_x = np.array([0.0, 1.0, 2.0, 3.0], dtype=np.float64)
    valid_y = np.array([0.0, 2.0, 1.0, 0.0], dtype=np.float64)

    # _kernels must strictly reject non-native-float64 buffers (including 8-byte int64/complex64)
    wrong_buffers: tuple[object, ...] = (arr_int64, arr_uint64, arr_f32, arr_c64, arr_be)
    for wrong_buf in wrong_buffers:
        with pytest.raises(TypeError):
            _kernels.wkb_exponent(wrong_buf, valid_y, 0.5, 1.0)  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            _kernels.beyer_swinehart(wrong_buf, 1.0, 10)  # type: ignore[call-overload]

    for wrong_dim in (arr_0d, arr_2d):
        with pytest.raises(ValueError):
            _kernels.refine_maximum(wrong_dim, valid_y)
        with pytest.raises(ValueError):
            _kernels.harmonic_log_partition(wrong_dim, 300.0)

    # Direct 3-arg beyer_swinehart returns list[float]; 4-arg fills writable contiguous float64 out
    direct_list = _kernels.beyer_swinehart(np.array([100.0, 200.0]), 100.0, 6)
    assert isinstance(direct_list, list)
    assert direct_list == [1.0, 1.0, 2.0, 2.0, 3.0, 3.0]

    bad_out_strided = np.zeros(12, dtype=np.float64)[::2]
    with pytest.raises(ValueError):
        _kernels.beyer_swinehart(valid_x, 1.0, 6, bad_out_strided)

    bad_out_len = np.zeros(5, dtype=np.float64)
    with pytest.raises(ValueError):
        _kernels.beyer_swinehart(valid_x, 1.0, 6, bad_out_len)

    bad_out_readonly = np.zeros(6, dtype=np.float64)
    bad_out_readonly.setflags(write=False)
    with pytest.raises((BufferError, ValueError)):
        _kernels.beyer_swinehart(valid_x, 1.0, 6, bad_out_readonly)

    # Reference-count leak check across 200 error + success cycles
    gc.collect()
    rc_int64_before = sys.getrefcount(arr_int64)
    rc_nan_before = sys.getrefcount(arr_nan)
    rc_valid_before = sys.getrefcount(valid_x)
    for _ in range(200):
        with pytest.raises(TypeError):
            _kernels.wkb_exponent(arr_int64, valid_y, 0.5, 1.0)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            _kernels.refine_maximum(arr_nan, valid_y)
        with pytest.raises(ValueError):
            _kernels.wkb_exponent(valid_x[::-1], valid_y, 0.5, 1.0)
        _ = _kernels.refine_maximum(valid_x, valid_y)
    gc.collect()
    assert sys.getrefcount(arr_int64) == rc_int64_before
    assert sys.getrefcount(arr_nan) == rc_nan_before
    assert sys.getrefcount(valid_x) == rc_valid_before


def test_extreme_numerical_and_validation_edge_cases(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    kj_to_j = 1000.0 / AVOGADRO_MOL

    for disable in (False, True):
        with monkeypatch.context() as ctx:
            if disable:
                ctx.setattr(native_mod, "_cpp", None)

            # 1. NaN / Inf rejection across all kernels
            for nonfinite in (float("nan"), float("inf"), float("-inf")):
                with pytest.raises(ValueError):
                    harmonic_log_partition((500.0,), nonfinite)
                with pytest.raises(ValueError):
                    harmonic_log_partition((500.0, nonfinite), 300.0)
                with pytest.raises(ValueError):
                    wigner_kappa(nonfinite, 300.0)
                with pytest.raises(ValueError):
                    wigner_kappa(1000.0, nonfinite)
                with pytest.raises(ValueError):
                    refine_maximum((0.0, nonfinite, 2.0), (1.0, 2.0, 1.0))
                with pytest.raises(ValueError):
                    eckart_transmission(nonfinite, 1.0e-20, 1.0e-20, 1000.0)
                with pytest.raises(ValueError):
                    thermal_eckart_kappa(1.0e-20, 1.0e-20, 1000.0, nonfinite)
                with pytest.raises(ValueError):
                    beyer_swinehart((100.0,), nonfinite, 10)
                with pytest.raises(ValueError):
                    beyer_swinehart((100.0, nonfinite), 10.0, 10)

            # 2. Bounds, scalar bool/float-to-int rejection, & integer overflow guards
            with pytest.raises(TypeError):
                wigner_kappa(1000.0, True)
            with pytest.raises(TypeError):
                beyer_swinehart((100.0,), 10.0, True)
            with pytest.raises(TypeError):
                beyer_swinehart((100.0,), 10.0, 10.5)  # type: ignore[arg-type]
            with pytest.raises(TypeError):
                thermal_eckart_kappa(1.0e-20, 1.0e-20, 1000.0, 300.0, True)
            with pytest.raises(TypeError):
                thermal_eckart_kappa(1.0e-20, 1.0e-20, 1000.0, 300.0, 40.5)  # type: ignore[arg-type]
            with pytest.raises(ValueError):
                beyer_swinehart((100.0,), 0.0, 10)
            with pytest.raises(ValueError):
                beyer_swinehart((100.0,), -1.0, 10)
            with pytest.raises(ValueError):
                beyer_swinehart((100.0,), 10.0, 0)
            with pytest.raises(ValueError):
                beyer_swinehart((100.0,), 10.0, -5)
            with pytest.raises(ValueError):
                thermal_eckart_kappa(1.0e-20, 1.0e-20, 1000.0, 300.0, 10)
            with pytest.raises(ValueError):
                thermal_eckart_kappa(1.0e-20, 1.0e-20, 1000.0, 300.0, 2**31 - 1)

            # 3. Beyer-Swinehart extreme ratio frequency / grain_cm1 -> inf (no float->size_t UB!)
            dos_huge = beyer_swinehart((1.0e200, 0.2), 1.0e-200, 4)
            assert dos_huge.tolist() == [1.0, 0.0, 0.0, 0.0]
            dos_single_bin = beyer_swinehart((0.1, 100.0), 1.0, 1)
            assert dos_single_bin.tolist() == [1.0]

            # 4. Tiny-barrier thin-Eckart near threshold (d_arg -> -1, a_plus -> 0: no 0/0 or NaN!)
            p_tiny = eckart_transmission(1.0e-45, 1.0e-30, 1.0e-30, 1000.0)
            assert math.isfinite(p_tiny)
            assert 0.0 <= p_tiny <= 1.0

            # 5. Classical tiny-frequency Eckart limit (u_star^2 underflow: no inf - inf = NaN!)
            v_bar = 40.0 * kj_to_j
            assert eckart_transmission(0.5 * v_bar, v_bar, v_bar, 1.0e-200) == 0.0
            assert eckart_transmission(1.5 * v_bar, v_bar, v_bar, 1.0e-200) == 1.0
            assert eckart_transmission(v_bar, v_bar, v_bar, 1.0e-200) == 0.5

            # 6. High-barrier, small-nu*, 50 K Eckart quadrature split accuracy
            v_high = 400.0 * kj_to_j
            kappa_50k = thermal_eckart_kappa(v_high, v_high, 1.0, 50.0, 400)
            wigner_50k = wigner_kappa(1.0, 50.0)
            assert kappa_50k >= 1.0
            assert math.isclose(kappa_50k, wigner_50k, rel_tol=1.0e-5)

            # 7. Deep cryogenic Eckart (15 K, beta*V1 ~ 640: log-space prevents exp overflow!)
            kappa_cryo = thermal_eckart_kappa(80.0 * kj_to_j, 80.0 * kj_to_j, 1500.0, 15.0, 400)
            assert math.isfinite(kappa_cryo) and kappa_cryo > 1.0e100

            # 8. Exact microscopic reversibility / detailed balance of thermal_eckart_kappa
            v_fwd = 35.0 * kj_to_j
            v_rev = 72.0 * kj_to_j
            for temp_k in (50.0, 150.0, 300.0, 1500.0):
                kf = thermal_eckart_kappa(v_fwd, v_rev, 1350.0, temp_k, 400)
                kr = thermal_eckart_kappa(v_rev, v_fwd, 1350.0, temp_k, 400)
                assert math.isclose(kf, kr, rel_tol=1.0e-14)


def test_multithreaded_gil_release_concurrent_execution() -> None:
    kj_to_j = 1000.0 / AVOGADRO_MOL
    coords = np.linspace(-2.0, 2.0, 301, dtype=np.float64) * ANGSTROM_M
    pots = 40.0 * kj_to_j * np.maximum(0.0, 1.0 - (coords / (1.5 * ANGSTROM_M)) ** 2)
    masses = np.full(coords.shape, 0.85 * AMU_KG, dtype=np.float64)
    freqs = (210.0, 430.0, 775.0, 1120.0, 1480.0, 2950.0)

    ref_wkb = thermal_wkb_kappa(coords, pots, 280.0, AMU_KG, 300)
    ref_prof = thermal_wkb_profile_kappa(coords, pots, 280.0, masses, 300)
    ref_eck = thermal_eckart_kappa(40.0 * kj_to_j, 55.0 * kj_to_j, 1300.0, 280.0, 300)
    ref_dos = beyer_swinehart(freqs, 1.0, 10_000)
    ref_harm = harmonic_log_partition(freqs, 280.0)
    ref_max = refine_maximum(coords, pots)

    def worker(worker_id: int) -> bool:
        for step in range(12):
            scale = 1.0 + 0.01 * ((worker_id + step) % 5)
            temp = 280.0 * scale
            if step % 3 == 0:
                val_wkb = thermal_wkb_kappa(coords, pots, 280.0, AMU_KG, 300)
                val_prof = thermal_wkb_profile_kappa(coords, pots, 280.0, masses, 300)
                if not math.isclose(val_wkb, ref_wkb, rel_tol=1.0e-15):
                    return False
                if not math.isclose(val_prof, ref_prof, rel_tol=1.0e-15):
                    return False
            elif step % 3 == 1:
                val_eck = thermal_eckart_kappa(
                    40.0 * kj_to_j, 55.0 * kj_to_j, 1300.0, 280.0, 300
                )
                dos = beyer_swinehart(freqs, 1.0, 10_000)
                if not math.isclose(val_eck, ref_eck, rel_tol=1.0e-15):
                    return False
                if not np.array_equal(dos, ref_dos):
                    return False
            else:
                val_harm = harmonic_log_partition(freqs, 280.0)
                rmax = refine_maximum(coords, pots)
                _ = thermal_eckart_kappa(35.0 * kj_to_j, 50.0 * kj_to_j, 1100.0, temp, 200)
                if not math.isclose(val_harm, ref_harm, rel_tol=1.0e-15):
                    return False
                if rmax != ref_max:
                    return False
        return True

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        futures = [pool.submit(worker, idx) for idx in range(16)]
        results = [future.result() for future in futures]
    assert all(results)
