"""Helpers for the library tests. ``birn`` may be a source checkout or an installed wheel."""

import importlib.util
from pathlib import Path

import pytest

LESSONS = Path(__file__).resolve().parents[2] / "examples" / "library"


@pytest.fixture
def lesson():
    """Import a lesson script by its file stem."""

    def load(stem):
        spec = importlib.util.spec_from_file_location(f"lesson_{stem}", LESSONS / f"{stem}.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    return load
