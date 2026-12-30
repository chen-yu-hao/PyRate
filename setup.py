"""Setuptools build script with optional C++17 kernel compilation fallback."""

from __future__ import annotations

import os
import sys
import warnings

from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext
from setuptools.errors import (
    CCompilerError,
    CompileError,
    ExecError,
    LinkError,
    PlatformError,
)

_TRUTHY = {"1", "true", "yes", "on"}
_BUILD_ERRORS = (
    CCompilerError,
    CompileError,
    ExecError,
    LinkError,
    PlatformError,
    OSError,
)


def _env_flag(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in _TRUTHY


class OptionalBuildExt(build_ext):
    """Compile C++17 kernels when possible; fall back cleanly unless required."""

    extensions: list[Extension]

    def run(self) -> None:
        try:
            super().run()
        except _BUILD_ERRORS as exc:
            if _env_flag("PYRATE_REQUIRE_NATIVE"):
                raise
            self._warn_fallback(exc)
            self.extensions = []
            self.distribution.ext_modules = []
            return

        built = [
            ext
            for ext in self.extensions
            if os.path.exists(self.get_ext_fullpath(ext.name))
        ]
        if not built and not _env_flag("PYRATE_REQUIRE_NATIVE"):
            self.extensions = []
            self.distribution.ext_modules = []

    def build_extension(self, ext: Extension) -> None:
        try:
            super().build_extension(ext)
        except _BUILD_ERRORS as exc:
            if _env_flag("PYRATE_REQUIRE_NATIVE"):
                raise
            self._warn_fallback(exc)

    def copy_extensions_to_source(self) -> None:
        build_py = self.get_finalized_command("build_py")
        built_extensions: list[Extension] = []
        for ext in self.extensions:
            _, regular_file = self._get_inplace_equivalent(build_py, ext)
            if os.path.exists(regular_file) or _env_flag("PYRATE_REQUIRE_NATIVE"):
                built_extensions.append(ext)
        self.extensions = built_extensions
        if self.extensions:
            super().copy_extensions_to_source()

    def _warn_fallback(self, exc: BaseException) -> None:
        message = (
            f"Failed to compile optional C++17 extension 'pyrate._kernels' ({exc}); "
            "falling back to the pure-Python backend. "
            "Set PYRATE_REQUIRE_NATIVE=1 to make native compilation failures fatal."
        )
        self.warn(message)
        warnings.warn(message, RuntimeWarning, stacklevel=2)


def _get_compile_args() -> list[str]:
    if sys.platform == "win32":
        return ["/std:c++17", "/O2", "/EHsc", "/W4"]
    args = ["-std=c++17", "-O3", "-Wall", "-Wextra", "-Wpedantic"]
    if _env_flag("PYRATE_NATIVE_ARCH"):
        args.append("-march=native")
    return args


def _get_extensions() -> list[Extension]:
    disable_native = _env_flag("PYRATE_DISABLE_NATIVE")
    require_native = _env_flag("PYRATE_REQUIRE_NATIVE")
    if disable_native and require_native:
        raise RuntimeError(
            "PYRATE_DISABLE_NATIVE and PYRATE_REQUIRE_NATIVE cannot both be enabled"
        )
    if disable_native:
        return []
    return [
        Extension(
            "pyrate._kernels",
            sources=["cpp/kernels.cpp"],
            language="c++",
            extra_compile_args=_get_compile_args(),
            optional=not require_native,
        )
    ]


setup(
    ext_modules=_get_extensions(),
    cmdclass={"build_ext": OptionalBuildExt},
)
