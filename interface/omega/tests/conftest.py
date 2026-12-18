"""Fixtures for the Omega plugin tests: the synthetic interface and fake server of the hive tests."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "hive" / "tests"))

from nc_hive_support import built_interface, built_release, fake_server, interface_service, interface_url  # noqa: E402, F401
