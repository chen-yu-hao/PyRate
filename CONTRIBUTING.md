# Contributing

## Engineering Principles

1. Keep physical units explicit at all public API and TOML boundaries (`kJ mol^-1`, `cm^-1`, `amu`, `Å`, `Pa`).
2. Put orchestration, input parsing, and domain validation in typed Python; move measured numerical hotspots to C++17 (`cpp/kernels.cpp`).
3. Every native C++ function in `pyrate._kernels` must have a 1:1 pure-Python fallback in `src/pyrate/native.py`, matching PEP 484 stub declarations in `src/pyrate/_kernels.pyi`, and cross-backend parity tests.
4. Do not mark a Polyrate feature `Implemented` in `docs/compatibility.md` without an end-to-end reference regression test.
5. Preserve unknown legacy keywords losslessly in `pyrate.legacy` and report unsupported physical semantics explicitly.

## Development Setup & Quality Gates

```bash
python -m pip install --upgrade pip setuptools wheel
PYRATE_REQUIRE_NATIVE=1 python -m pip install -e ".[test,dev]"

# Lint and strict static type checking
ruff check src tests tools setup.py
mypy

# Native C++ backend tests + coverage
python -m pyrate native-info
pytest --cov=pyrate --cov-report=term-missing

# Pure-Python fallback backend tests
PYRATE_DISABLE_NATIVE=1 pytest -q

# Distribution build check (sdist + wheel)
python -m build
```

## Build & Runtime Environment Variables

- `PYRATE_REQUIRE_NATIVE=1`: Make C++17 compilation failures fatal during installation/wheel builds (enabled in CI `test-native` and `build-distributions`). Without this flag, `setup.py` gracefully falls back to installing the pure-Python backend when no working C++17 toolchain is available.
- `PYRATE_DISABLE_NATIVE=1`: Skip compiling `pyrate._kernels` during installation and force `pyrate.native` to use the pure-Python fallback at runtime.
- `PYRATE_NATIVE_ARCH=1`: Append `-march=native` on POSIX compilers for local machine-specific tuning (off by default to keep wheels portable).

## Adding Polyrate Compatibility Features

For any new compatibility module, update [`docs/compatibility.md`](docs/compatibility.md) in the same pull request and record the reference case, provenance, intermediate physical quantities checked, and numerical tolerance.
