"""Shared pytest helpers and fixtures."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType


def load_make_fixtures() -> ModuleType:
    """Dynamically load ``scripts/make_fixtures.py`` without modifying sys.path."""
    script_path = Path(__file__).resolve().parent.parent / "scripts" / "make_fixtures.py"
    spec = importlib.util.spec_from_file_location("make_fixtures", script_path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod
