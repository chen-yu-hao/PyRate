#!/usr/bin/env python3
"""Reproducible benchmark for native C++17 and Python fallback numerical kernels."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import timeit
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run_current_backend(repeats: int) -> None:
    if str(ROOT / "src") not in sys.path:
        sys.path.insert(0, str(ROOT / "src"))
    import numpy as np

    from pyrate.native import (
        backend_info,
        beyer_swinehart,
        harmonic_log_partition,
        thermal_eckart_kappa,
        thermal_wkb_kappa,
        thermal_wkb_profile_kappa,
    )

    coordinates = [index * 1.0e-12 for index in range(401)]
    center = coordinates[len(coordinates) // 2]
    potentials = [
        4.0e-20 * max(0.0, 1.0 - ((x - center) / 2.0e-10) ** 2) for x in coordinates
    ]
    coords_arr = np.asarray(coordinates, dtype=np.float64)
    pots_arr = np.asarray(potentials, dtype=np.float64)
    masses_arr = np.full(coords_arr.shape, 1.67e-27, dtype=np.float64)
    harmonic_freqs = np.linspace(150.0, 3500.0, 60, dtype=np.float64)

    # Single warmup call per kernel before timed repeats.
    beyer_swinehart((300, 450, 700, 1000, 1200, 1500), 1.0, 20_000)
    thermal_wkb_kappa(coordinates, potentials, 300.0, 1.67e-27, 400)
    thermal_wkb_profile_kappa(coords_arr, pots_arr, 300.0, masses_arr, 400)
    thermal_eckart_kappa(6.6e-20, 9.9e-20, 1500.0, 300.0, 400)
    harmonic_log_partition(harmonic_freqs, 300.0)

    dos_time = timeit.timeit(
        lambda: beyer_swinehart((300, 450, 700, 1000, 1200, 1500), 1.0, 20_000),
        number=repeats,
    )
    wkb_time = timeit.timeit(
        lambda: thermal_wkb_kappa(coordinates, potentials, 300.0, 1.67e-27, 400),
        number=repeats,
    )
    wkb_arr_time = timeit.timeit(
        lambda: thermal_wkb_profile_kappa(coords_arr, pots_arr, 300.0, masses_arr, 400),
        number=repeats,
    )
    eckart_time = timeit.timeit(
        lambda: thermal_eckart_kappa(6.6e-20, 9.9e-20, 1500.0, 300.0, 400),
        number=repeats,
    )
    harm_time = timeit.timeit(
        lambda: harmonic_log_partition(harmonic_freqs, 300.0),
        number=repeats,
    )

    print(backend_info())
    print(f"Beyer-Swinehart:     {dos_time / repeats:.6f} s/call")
    print(f"thermal WKB (list):  {wkb_time / repeats:.6f} s/call")
    print(f"thermal WKB (SCT):   {wkb_arr_time / repeats:.6f} s/call")
    print(f"thermal Eckart:      {eckart_time / repeats:.6f} s/call")
    print(f"harmonic log-Q (60): {harm_time / repeats:.6f} s/call")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument(
        "--both", action="store_true", help="run native and fallback in separate processes"
    )
    args = parser.parse_args()
    if args.repeats <= 0:
        parser.error("--repeats must be positive")
    if args.both and os.environ.get("PYRATE_BENCH_CHILD") != "1":
        for disabled in ("0", "1"):
            environment = os.environ.copy()
            environment["PYRATE_BENCH_CHILD"] = "1"
            environment["PYRATE_DISABLE_NATIVE"] = disabled
            subprocess.run(
                [sys.executable, __file__, "--repeats", str(args.repeats)],
                env=environment,
                check=True,
            )
        return 0
    run_current_backend(args.repeats)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
