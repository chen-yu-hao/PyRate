"""Shared pytest fixtures for PyRate test suites."""

from __future__ import annotations

from pathlib import Path

import pytest


@pytest.fixture
def project_root() -> Path:
    """Return the repository root directory."""
    return Path(__file__).resolve().parents[1]


@pytest.fixture
def examples_dir(project_root: Path) -> Path:
    """Return the directory containing runnable TOML example inputs."""
    return project_root / "examples"
