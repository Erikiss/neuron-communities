"""What the source distribution carries: everything the tests read (the CI builds it and runs them from it)."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

tomllib = pytest.importorskip("tomllib")  # Python 3.11 and later

ROOT = Path(__file__).resolve().parents[1]
TESTS = ("tests", "hive/tests", "omega/tests")


def test_the_sdist_carries_every_file_the_tests_read():
    include = set(
        tomllib.loads((ROOT / "pyproject.toml").read_text("utf-8"))["tool"]["hatch"]["build"]["targets"][
            "sdist"
        ]["include"]
    )
    top = {p.name for p in ROOT.iterdir() if not p.name.startswith((".pytest", ".ruff", "__"))}
    code = "\n".join(p.read_text("utf-8") for d in TESTS for p in (ROOT / d).rglob("*.py"))
    named = {name for name in top if re.search(f"[\"']{re.escape(name)}[\"']", code)}
    assert {"Dockerfile", "docker-compose.yml", ".gitignore", "notebooks"} <= named  # what they read today
    assert named - {"pyproject.toml"} <= include, sorted(named - include)
