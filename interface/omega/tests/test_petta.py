"""The MeTTa half of the Omega plugin, run in PeTTa through omega-default's own plugin loader.

It runs only when three things are at hand, and is skipped otherwise:

- ``OMEGA_SRC``: an omega-default checkout (the plugin is tried in a copy of it, under plugins/),
- ``PETTA_PATH``: a PeTTa checkout (v1.0.4, as in omega-default's Dockerfile), and
- ``swipl`` on the PATH (SWI-Prolog 10.0.2 or later, with its Python bridge janus).

The test file omega/tests/petta/nc_plugin.metta runs the way omega-default's tests/mettatest.sh runs
Omega's own MeTTa tests (from the Omega root, PYTHONPATH there, verdicts from the "is ... should ..."
lines), against an interface that serves the synthetic release of the hive tests.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
PLUGIN_DIR = HERE.parent / "plugins" / "neuron_communities"
METTA_TEST = HERE / "petta" / "nc_plugin.metta"
#: Checks in nc_plugin.metta: the loader, six skills twice (count, arguments), eight answers, the prompt note.
CHECKS = 1 + 6 + 6 + 8 + 1


def _tools() -> tuple[Path, Path]:
    omega = Path(os.environ.get("OMEGA_SRC") or "/nonexistent")
    petta = Path(os.environ.get("PETTA_PATH") or "/nonexistent")
    if not (omega / "src" / "plugin.metta").is_file() or not (omega / "tests" / "lib").is_dir():
        pytest.skip("set OMEGA_SRC to an omega-default checkout to run the plugin in PeTTa")
    if not (petta / "run.sh").is_file():
        pytest.skip("set PETTA_PATH to a PeTTa checkout to run the plugin in PeTTa")
    if not shutil.which("swipl"):
        pytest.skip("swipl (SWI-Prolog with janus) is not on the PATH")
    return omega, petta


def test_the_metta_half_runs_in_petta(tmp_path, interface_url):
    omega, petta = _tools()
    root = tmp_path / "omega"
    shutil.copytree(omega, root, ignore=shutil.ignore_patterns(".git", "__pycache__"))
    shutil.copytree(
        PLUGIN_DIR,
        root / "plugins" / "neuron_communities",
        ignore=shutil.ignore_patterns("__pycache__"),
        dirs_exist_ok=True,
    )
    shutil.copy(METTA_TEST, root / "tests" / "nc_plugin.metta")
    env = {k: v for k, v in os.environ.items() if k not in ("GATEWAY_URL", "NC_API_KEY")}
    env.update(
        LANG="C.UTF-8",  # PeTTa garbles its ✅/❌ verdicts under the POSIX locale
        LC_ALL="C.UTF-8",
        PETTA_PATH=str(petta),
        PYTHONPATH=str(root),
        OMEGA_ncApiUrl=interface_url,
    )
    run = subprocess.run(
        ["sh", str(petta / "run.sh"), "./tests/nc_plugin.metta"],
        cwd=root,
        env=env,
        capture_output=True,
        text=True,
        timeout=900,
    )
    output = run.stdout + run.stderr
    verdicts = [line for line in output.splitlines() if "is " in line and " should " in line]
    assert run.returncode == 0, output[-6000:]
    assert not [line for line in verdicts if "❌" in line], output[-6000:]
    assert sum("✅" in line for line in verdicts) == CHECKS, output[-6000:]
