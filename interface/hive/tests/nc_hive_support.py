"""Shared helpers and fixtures for the hive app, Omega module and Omega plugin tests (see the conftest.py files).

Everything here is synthetic: a made-up release of four communities served through ``httpx.MockTransport`` to
the real interface (``nc_interface``), which runs on a loopback port so the app's urllib client talks to it as
it would in a hive.  No Goodfire data is read or needed, and nothing leaves the machine.
"""

from __future__ import annotations

import contextlib
import importlib.util
import json
import socket
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import httpx
import pytest

HIVE = Path(__file__).resolve().parents[1]
APP_DIR = HIVE / "app" / "neuron-communities"
MODULE_DIR = HIVE / "omega-module" / "neuron_communities"

RELEASE_ID = "2099-01-01-hivetest"
RELEASE_URL = f"https://static.goodfire.ai/neuron-communities/{RELEASE_ID}/"
MISSING = b"<?xml version='1.0'?><Error><Code>AccessDenied</Code><Message>Access Denied</Message></Error>"


# --------------------------------------------------------------------------- a synthetic release


def _word(name):
    """The community's own word (" plural", " suppression", " topic"), so searches hit only what they should."""
    return " " + name.split()[1]


def _entry(cid, name, cls, gamma, neurons, n_prompts, nec, suff, curated=None):
    layers = sorted({layer for layer, _ in neurons})
    return {
        "id": cid,
        "name": name,
        "class": cls,
        "gamma": gamma,
        "curated": curated,
        "n_neurons": len(neurons),
        "n_layers": len(layers),
        "layer_min": layers[0],
        "layer_max": layers[-1],
        "n_prompts": n_prompts,
        "main_span": {"layers": layers, "n_prompts": n_prompts},
        "suff_med": suff,
        "nec_med": nec,
        "total": {
            "n_prompts": n_prompts + 5,
            "n_neurons": len(neurons),
            "n_layers": len(layers),
            "layer_min": layers[0],
            "layer_max": layers[-1],
        },
        "example": {
            "prompt": "Synthetic example text where the next word is",
            "cut": False,
            "next": _word(name),
            "base": {"tok": _word(name), "p": 0.9},
            "ablated": {"tok": " single", "p": 0.6},
        },
        "gammas": [gamma],
    }


COMMUNITIES = [
    # (id, name, class, gamma, neurons, prompts, nec, suff, curated)
    (
        "900001",
        "Synthetic plural noun ending",
        "grammar",
        64,
        [(1, 5), (2, 7), (3, 9)],
        1200,
        1.7,
        0.12,
        None,
    ),
    (
        "900002",
        "Synthetic plural verb agreement",
        "grammar",
        256,
        [(1, 5), (2, 7)],
        300,
        1.1,
        0.3,
        "synthetic",
    ),
    ("900003", "Synthetic suppression of a token", "calibration", 1024, [(29, 11)], 900, 1.3, 0.07, None),
    ("900004", "Synthetic topic of tides", "topic", 256, [(12, 40), (14, 41)], 25, 2.0, 1.4, None),
]
#: Communities whose detail file the synthetic release serves (900004 is listed in the index only).
DETAILED = ("900001", "900002", "900003")
HUBS = [(2, 4786), (3, 6390), (20, 3972)]


def _detail(cid, name, cls, gamma, neurons, n_prompts, nec, suff, curated):
    entry = _entry(cid, name, cls, gamma, neurons, n_prompts, nec, suff, curated)
    tokens = [_word(name), " single", " the", " are", ""]
    prompts = [
        {
            "id": f"p{cid}{i}",
            "t": f"Synthetic context number {i} for community {cid}: the cats",
            "x": " are" if i else "",  # the first prompt predicts the end of the document
            "c": 1,
            "f": " are sleeping",
            "n": 1.5 + i / 10,
            "s": 0.1,
            "l": 1.2,
            "b": [[0, 0.9], [2, 0.05], [1, 0.01]],
            "a": [[1, 0.7], [0, 0.2], [2, 0.05]],
            "o": [[0, 0.8], [1, 0.1], [2, 0.05]],
        }
        for i in range(5)
    ]
    return {
        **{
            k: entry[k]
            for k in ("id", "name", "class", "n_prompts", "n_neurons", "n_layers", "total", "gamma")
        },
        "curated": curated,
        "description": f"A synthetic community ({name.lower()}) made up for the hive tests.",
        "taxonomy": {
            "level1": "Z synthetic",
            "primary": "synthetic / test",
            "secondary": None,
            "function": "hive-test",
        },
        "family": {
            "canonical_gamma": gamma,
            "members": [{"gamma": gamma, "id": cid, "n_neurons": len(neurons)}],
        },
        "neurons": [{"layer": layer, "idx": idx} for layer, idx in neurons],
        "always_on": [{"layer": layer, "idx": idx} for layer, idx in HUBS],
        "main_span": {
            "key": ",".join(f"L{layer}" for layer in entry["main_span"]["layers"]),
            "layers": entry["main_span"]["layers"],
            "n_prompts": n_prompts,
            "n_prompts_whole": n_prompts,
            "n_tested": n_prompts + 10,
            "median_nec": nec,
            "median_suff": suff,
            "median_layer_nec": nec,
        },
        "format": "compact-v2",
        "topk": 3,
        "tokens": tokens,
        "prompts": prompts,
    }


def release_files():
    """relpath -> JSON document of the synthetic release."""
    index = {
        "model": "Llama-3.1-8B",
        "stats": {"communities": len(COMMUNITIES), "prompts_explained": 2425, "gammas": [64, 256, 1024]},
        "classes": [
            {"id": "grammar", "name": "Grammar"},
            {"id": "topic", "name": "Topic"},
            {"id": "calibration", "name": "Token suppression"},
        ],
        "communities": [_entry(*c) for c in COMMUNITIES],
    }
    files = {"index.json": index}
    for c in COMMUNITIES:
        if c[0] in DETAILED:
            files[f"communities/{c[0]}.json"] = _detail(*c)
    return files


def mock_transport(files=None):
    files = files if files is not None else release_files()

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if not url.startswith(RELEASE_URL):
            return httpx.Response(403, content=MISSING, headers={"Content-Type": "application/xml"})
        rel = url[len(RELEASE_URL) :].split("?", 1)[0]
        if rel not in files:
            return httpx.Response(403, content=MISSING, headers={"Content-Type": "application/xml"})
        return httpx.Response(200, json=files[rel])

    return httpx.MockTransport(handler)


# --------------------------------------------------------------------------- servers on loopback


def free_port():
    with contextlib.closing(socket.socket()) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def closed_url():
    """A loopback URL nothing listens on."""
    return f"http://127.0.0.1:{free_port()}"


@contextlib.contextmanager
def serve_asgi(app):
    import uvicorn

    port = free_port()
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 20
    while not server.started:
        if time.monotonic() > deadline or not thread.is_alive():
            raise RuntimeError("the test server did not start")
        time.sleep(0.02)
    try:
        yield f"http://127.0.0.1:{port}"
    finally:
        server.should_exit = True
        thread.join(timeout=10)


@pytest.fixture(scope="session")
def interface_service(tmp_path_factory):
    """The real interface service on the synthetic release, with every served detail file mirrored."""
    from nc_interface.config import Settings
    from nc_interface.service import Communities
    from nc_interface.upstream import CommunitySource

    settings = Settings.from_env().with_overrides(
        data_dir=tmp_path_factory.mktemp("nc-data"),
        release_url=RELEASE_URL,
        offline=False,
        requests_per_second=0,
    )
    source = CommunitySource(settings, client=httpx.Client(transport=mock_transport()))
    service = Communities(settings, source=source)
    for cid in DETAILED:
        service.community(cid)  # fetch once: the neuron and overlap look-ups cover mirrored communities only
    yield service
    service.close()


@pytest.fixture(scope="session")
def interface_url(interface_service):
    """Base URL of the interface's REST API on the synthetic release."""
    from nc_interface.api import create_app

    with serve_asgi(create_app(interface_service, mcp=False)) as url:
        yield url


class FakeServer(ThreadingHTTPServer):
    """Answers each request from ``routes`` (exact path, or None for any) and records what it was sent."""

    daemon_threads = True

    def __init__(self):
        super().__init__(("127.0.0.1", 0), _FakeHandler)
        self.routes = {}
        self.requests = []

    @property
    def url(self):
        return f"http://127.0.0.1:{self.server_address[1]}"

    def answer(self, path, status=200, body=None, raw=None, content_type="application/json", headers=None):
        payload = raw if raw is not None else json.dumps(body if body is not None else {}).encode()
        self.routes[path] = (status, payload, content_type, dict(headers or {}))


class _FakeHandler(BaseHTTPRequestHandler):
    def _serve(self):
        parts = urlsplit(self.path)
        length = int(self.headers.get("Content-Length") or 0)
        body = self.rfile.read(length) if length else b""
        self.server.requests.append(
            {
                "method": self.command,
                "path": parts.path,
                "query": {k: v[-1] for k, v in parse_qs(parts.query).items()},
                "headers": {k.lower(): v for k, v in self.headers.items()},
                "body": json.loads(body) if body else None,
            }
        )
        route = self.server.routes.get(parts.path) or self.server.routes.get(None)
        status, payload, content_type, headers = route or (
            404,
            b'{"detail": "no route"}',
            "application/json",
            {},
        )
        if callable(payload):
            status, payload = payload(self.server.requests[-1])
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(payload)))
        for name, value in headers.items():
            self.send_header(name, value)
        self.end_headers()
        self.wfile.write(payload)

    do_GET = do_POST = _serve

    def log_message(self, *args):  # keep test output clean
        pass


@pytest.fixture
def fake_server():
    server = FakeServer()
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server
    finally:
        server.shutdown()
        server.server_close()


# --------------------------------------------------------------------------- loading the app and the membrane


def load_program(monkeypatch, api_url, key=None):
    """A fresh copy of program.py, configured as the hive's process environment would configure it."""
    monkeypatch.setenv("NEURON_COMMUNITIES_API", api_url)
    if key is None:
        monkeypatch.delenv("NEURON_COMMUNITIES_API_KEY", raising=False)
    else:
        monkeypatch.setenv("NEURON_COMMUNITIES_API_KEY", key)
    return _load(APP_DIR / "program.py", "nc_program")


def load_membrane(monkeypatch, hive_url="", token="tok-member-1"):
    """A fresh copy of the Omega module's src/nc_hive.py, with the environment a mind's supervisor sets."""
    for name, value in (("HIVE_API_URL", hive_url), ("HIVE_WS_TOKEN", token)):
        if value:
            monkeypatch.setenv(name, value)
        else:
            monkeypatch.delenv(name, raising=False)
    return _load(MODULE_DIR / "src" / "nc_hive.py", "nc_hive")


def _load(path, prefix):
    spec = importlib.util.spec_from_file_location(f"{prefix}_{uuid.uuid4().hex}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module
