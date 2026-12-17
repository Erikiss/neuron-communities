"""A whole round trip through a real OmegaHive (needs OMEGAHIVE_SRC): policy, the app and the Omega membrane.

The hive runs in this process on a loopback port with a temporary data folder, with a stand-in supervisor (no
minds are started) and without PeTTa.  A mind's own token calls the app the way the Omega module does, and the
app reads the real interface on the synthetic release.
"""

from __future__ import annotations

import json
import os
import sys
import threading
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from nc_hive_support import APP_DIR, RELEASE_ID, load_membrane, serve_asgi

SKILL = "program:neuron-communities:*"


class _NoPeTTa:
    def run(self, code, timeout=30):
        return []


class _Supervisor:
    """Starts no minds; the hive only needs their tokens."""

    def __init__(self):
        self.locks = {}

    def attach(self, hive):
        self.hive = hive

    def lock(self, agent_id):
        return self.locks.setdefault(agent_id, threading.RLock())

    def prepare(self, agent, token):
        pass

    def reconfigure(self, agent):
        pass

    def start(self, agent_id):
        pass

    def stop(self, agent_id):
        pass

    def logs(self, agent_id, tail=200):
        return []

    def check(self):
        pass


@pytest.fixture
def hive(monkeypatch, tmp_path, interface_url):
    src = os.environ.get("OMEGAHIVE_SRC")
    if not src or not (Path(src) / "hive" / "core" / "app.py").is_file():
        pytest.skip("set OMEGAHIVE_SRC to an OmegaHive checkout to run a round trip through a real hive")
    if src not in sys.path:
        sys.path.insert(0, src)
    monkeypatch.setenv("HIVE_PLUGIN_DIRS", str(APP_DIR))
    monkeypatch.setenv("NEURON_COMMUNITIES_API", interface_url)
    try:
        import hive.spaces.service as spaces
        from hive.core.app import create_app
        from hive.core.config import load_settings

        monkeypatch.setattr(spaces._Interpreter, "get", classmethod(lambda cls, path: _NoPeTTa()))
        settings = load_settings(
            data_dir=tmp_path / "hive", admin_password="pw", petta_path=tmp_path / "no-petta"
        )
        app = create_app(settings, supervisor=_Supervisor(), reconcile_seconds=0)
    except (ImportError, AttributeError, TypeError) as exc:
        pytest.skip(f"this OmegaHive checkout is built differently ({type(exc).__name__}: {exc})")
    with serve_asgi(app) as url:
        yield url


def call(base, method, path, payload=None, token=None):
    headers = {"Content-Type": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    data = json.dumps(payload).encode() if payload is not None else None
    request = urllib.request.Request(base + path, data=data, method=method, headers=headers)
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            return response.status, json.loads(response.read() or b"null")
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read() or b"null")


def test_minds_reach_the_communities_only_with_a_grant(hive, monkeypatch):
    status, login = call(hive, "POST", "/api/auth/login", {"password": "pw"})
    assert status == 200, login
    admin = login["token"]
    status, programs = call(hive, "GET", "/api/programs", token=admin)
    entry = next(p for p in programs if p["id"] == "neuron-communities")
    assert entry["enabled"] and not entry["error"], entry
    _, swarm = call(hive, "POST", "/api/swarms", {"name": "Interpretability"}, token=admin)
    _, mind = call(hive, "POST", "/api/agents", {"name": "Ada", "swarm_id": swarm["id"]}, token=admin)
    nc = load_membrane(monkeypatch, hive, mind["token"])

    # Deny by default.
    refused = nc.search("plural")
    assert refused.startswith("NC-ERROR policy_refused") and SKILL in refused

    status, rule = call(
        hive,
        "POST",
        "/api/policy",
        {"scope": f"swarm:{swarm['id']}", "skill": SKILL, "mode": "allow"},
        token=admin,
    )
    assert status == 200, rule

    # The hive refuses credential-like parameters before the app sees them.
    body = {"action": "search", "items": [], "params": {"q": "x", "api_key": "k"}, "idempotency_key": "k1"}
    status, out = call(hive, "POST", "/api/agent/programs/neuron-communities/act", body, token=mind["token"])
    assert status == 400 and out["error"]["code"] == "credential_in_request"

    search = nc.search('{"q": "plural", "limit": 5}')
    assert search.startswith(f'NC-SEARCH release={RELEASE_ID} q="plural" total=2')
    assert {line.split(" | ")[0] for line in search.splitlines()[1:-1]} == {"900001", "900002"}
    assert search.splitlines()[-1] == nc.FOOTER
    community = nc.community("900001")
    assert community.startswith(f"NC-COMMUNITY 900001 release={RELEASE_ID}")
    assert "neurons (3): L1:5 L2:7 L3:9" in community
    assert nc.neuron("L1:5").startswith(
        f"NC-NEURON L1:5 release={RELEASE_ID} always_on_hub=False communities=2"
    )
    assert nc.similar("tides topic").splitlines()[1].startswith("score=")
    assert "shared=2" in nc.overlap("900002")
    assert nc.community("123456").startswith("NC-REFUSED no community 123456")
    stats = nc.stats()
    assert stats.startswith(f"NC-STATS release={RELEASE_ID} ") and "mirrored: 3 of 4" in stats

    # People get a work graph from the same action.
    status, out = call(
        hive,
        "POST",
        "/api/programs/neuron-communities/act",
        {"swarm_id": swarm["id"], "action": "overlap", "items": ["c-900002"], "params": {}},
        token=admin,
    )
    assert status == 200 and out["status"] == "done", out
    assert {i["id"] for i in out["graph"]["items"]} == {"c-900002", "c-900001"}
