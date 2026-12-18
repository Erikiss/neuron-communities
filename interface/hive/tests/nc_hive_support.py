"""Shared helpers and fixtures for the hive app, Omega module and Omega plugin tests (see the conftest.py files).

Everything here is synthetic: a made-up release of four communities served through ``httpx.MockTransport`` to
the real interface (``nc_interface``), which runs on a loopback port so the app's urllib client talks to it as
it would in a hive; and a local release built by ``communities local build`` from the synthetic pipeline world
of tests/localworld_fixture.py, served the same way.  No Goodfire data is read or needed, and nothing leaves
the machine.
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
#: The synthetic pipeline world of the interface's own tests (numpy and the standard library only).
WORLD_FIXTURE = HIVE.parent / "tests" / "localworld_fixture.py"
PLUGIN_FILE = HIVE.parent / "omega" / "plugins" / "neuron_communities" / "nc_omega.py"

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


# --------------------------------------------------------------------------- a local world, as the REST API serves it

#: A local world as an interface process serves it (``communities --local DIR serve``): the answers of its REST
#: API, made up here (the hive and Omega code only read the API).  It differs from Goodfire's release as the
#: interface's contract says: ``source`` "local:<name>", release id "local-<name>", no release URL, explorer
#: link or community URL, unlabelled communities (name "", class "unlabelled"), fractional gammas and prompts
#: without the model's distributions.
LOCAL_NAME = "smoke"
LOCAL_RELEASE_ID = f"local-{LOCAL_NAME}"
LOCAL_ORIGIN = f"local:{LOCAL_NAME}"
LOCAL_MODEL = "2 layers x 64 MLP neurons"
LOCAL_BUILT_AT = "2026-12-17T10:00:00Z"
#: What a careless or hostile interface might add for a local world; none of it may reach an answer.
LOCAL_PATH = "/srv/worlds/smoke/release"


def _local_summary(cid, name, cls, gamma, neurons, n_prompts, whole=None):
    layers = sorted({layer for layer, _ in neurons})
    whole = whole or neurons
    whole_layers = sorted({layer for layer, _ in whole})
    return {
        "id": cid,
        "name": name,
        "class_id": cls,
        "class_name": "no label yet" if cls == "unlabelled" else cls,
        "gamma": gamma,
        "gammas": [gamma],
        "curated": None,
        "n_neurons": len(neurons),
        "n_layers": len(layers),
        "layer_min": layers[0],
        "layer_max": layers[-1],
        "n_prompts": n_prompts,
        "main_span": {"layers": layers, "n_prompts": n_prompts},
        "nec_med": 1.2,
        "suff_med": 0.1,
        "total": {
            "n_prompts": n_prompts + 2,
            "n_neurons": len(whole),
            "n_layers": len(whole_layers),
            "layer_min": whole_layers[0],
            "layer_max": whole_layers[-1],
        },
        "example": {"prompt": " the cats", "cut": False, "next": " are", "base": None, "ablated": None},
        "url": None,
        "mirrored": True,
        "span_label": f"L{layers[0]}-L{layers[-1]}" if len(layers) > 1 else f"L{layers[0]}",
    }


#: An unlabelled community (gamma 0.5; its main span L1-L2 holds three of its four neurons) and one its
#: operator labelled (gamma 64); they share the neuron L1:5.
LOCAL_UNLABELLED_NEURONS = [(0, 3), (1, 5), (2, 7), (2, 9)]
LOCAL_LABELLED_NEURONS = [(1, 5), (1, 6)]
LOCAL_UNLABELLED = _local_summary(
    "7", "", "unlabelled", 0.5, LOCAL_UNLABELLED_NEURONS[1:], 12, LOCAL_UNLABELLED_NEURONS
)
LOCAL_LABELLED = _local_summary(
    "12", "Plural nouns (operator's label)", "grammar", 64, LOCAL_LABELLED_NEURONS, 40
)


def _local_detail(summary, neurons, description="", taxonomy=None):
    prompts = [
        {
            "id": f"p{20 + i}",
            "text": f"Synthetic local context {i}: the cats",
            "cut": False,
            "target": " are" if i else "",  # the first prompt ends its document
            "after": " are sleeping" if i else "",
            "nec": 3.8 - i,
            "suff": 0.185,
            "layer_nec": 1.66,
            "base": [],
            "ablated": [],
            "only": [],
        }
        for i in range(3)
    ]
    return dict(
        summary,
        description=description,
        taxonomy=taxonomy,
        canonical_gamma=summary["gamma"],
        family=[{"gamma": summary["gamma"], "id": summary["id"], "n_neurons": summary["total"]["n_neurons"]}],
        neurons=[{"layer": layer, "index": idx, "id": f"L{layer}:{idx}"} for layer, idx in neurons],
        always_on=[{"layer": 1, "index": 9, "id": "L1:9"}, {"layer": 3, "index": 17, "id": "L3:17"}],
        tests=None,
        coverage=[],
        topk=0,
        prompts=prompts,
        n_prompts_in_file=len(prompts),
        member_key="a3f1" * 10,
    )


def local_info(**changes):
    """GET /api/v1/info of an interface that serves the local world, with ``changes`` (e.g. a careless one's
    release URL, see LOCAL_PATH)."""
    info = {
        "source": LOCAL_ORIGIN,
        "model": LOCAL_MODEL,
        "release_url": None,
        "release_id": LOCAL_RELEASE_ID,
        "communities": 2,
        "classes": [
            {"id": "unlabelled", "name": "no label yet", "color": None, "count": 1},
            {"id": "grammar", "name": "grammar", "color": None, "count": 1},
        ],
        "gammas": [0.5, 64],
        "layers": [0, 2],
        "curated": 0,
        "neurons_median": 3,
        "neurons_max": 3,
        "stats": {"communities": 2, "prompts_explained": 52, "gammas": [0.5, 64]},
        "explorer_url": None,
        "research_url": "https://example.invalid/paper",
        "mirror": {"communities": 2, "mirrored": 2, "complete": True, "allowed": False},
        "offline": True,
        "remote_fetch": False,
        "network_requests": 0,
        "local": {
            "name": LOCAL_NAME,
            "built_at": LOCAL_BUILT_AT,
            "decoded": True,
            "caps": "local counts are capped by the pipeline's ASSIGN_CAP",
        },
    }
    return dict(info, **changes)


def local_answers():
    """Path -> answer of the REST API of an interface that serves the local world."""
    unlabelled = _local_detail(LOCAL_UNLABELLED, LOCAL_UNLABELLED_NEURONS)
    labelled = _local_detail(
        LOCAL_LABELLED,
        LOCAL_LABELLED_NEURONS,
        description="Marks plural nouns (a label its operator added).",
        taxonomy={"level1": "A grammar", "primary": "morphology", "secondary": None, "function": "plural"},
    )
    neuron = {
        "neuron": {"layer": 1, "index": 5, "id": "L1:5"},
        "always_on": False,
        "communities": [LOCAL_UNLABELLED, LOCAL_LABELLED],
        "indexed": 2,
        "total": 2,
        "note": None,
    }
    return {
        "/api/v1/info": local_info(),
        "/api/v1/search": {
            "total": 2,
            "offset": 0,
            "limit": 8,
            "next_offset": None,
            "notes": [],
            "hits": [
                {"community": LOCAL_UNLABELLED, "snippet": None},
                {"community": LOCAL_LABELLED, "snippet": "\u00abplural\u00bb nouns"},
            ],
        },  # fmt: skip
        "/api/v1/communities/7": unlabelled,
        "/api/v1/communities/12": labelled,
        "/api/v1/communities/7/overlap": {
            "community": LOCAL_UNLABELLED,
            "n_neurons": 3,
            "indexed": 2,
            "total": 2,
            "note": None,
            "neighbours": [
                {
                    "community": LOCAL_LABELLED,
                    "shared": 1,
                    "jaccard": 0.25,
                    "containment": 0.5,
                    "shared_neurons": ["L1:5"],
                }
            ],
        },  # fmt: skip
        "/api/v1/neurons/L1:5": neuron,  # the Omega plugin keeps ":" in the path
        "/api/v1/neurons/L1%3A5": neuron,  # the hive app quotes it
        "/api/v1/similar": [{"community": LOCAL_LABELLED, "score": 0.42}],
    }


def serve_local_world(server, info=None):
    """Make a FakeServer answer like an interface that serves the local world."""
    for path, body in local_answers().items():
        server.answer(path, body=body)
    if info is not None:
        server.answer("/api/v1/info", body=info)
    return server.url


def mock_transport(files=None):
    files = files if files is not None else release_files()
    # The release bucket answers a key it does not have like this (the interface reads it as "absent").
    missing = {"Content-Type": "application/xml", "Server": "AmazonS3"}

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if not url.startswith(RELEASE_URL):
            return httpx.Response(403, content=MISSING, headers=missing)
        rel = url[len(RELEASE_URL) :].split("?", 1)[0]
        if rel not in files:
            return httpx.Response(403, content=MISSING, headers=missing)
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
        requests_per_second=1000.0,  # no waiting in tests (0 is refused: it would switch the limit off)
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


#: Name of the local release built from the synthetic world (release id local-fx, source local:fx).
BUILT_NAME = "fx"


@pytest.fixture(scope="session")
def built_release(tmp_path_factory):
    """A local release that ``communities local build`` compiled from the synthetic pipeline world (numpy
    builds it; serving it needs none)."""
    pytest.importorskip("numpy")
    from nc_interface import localworld

    fixture = _load(WORLD_FIXTURE, "localworld_fixture")
    root = tmp_path_factory.mktemp("built-world")
    fixture.make_world(root)
    out = root / "release"
    localworld.build(
        root / "world", out, name=BUILT_NAME, geometry=fixture.GEOMETRY, min_prompts=1, gammas=None
    )
    return out


@pytest.fixture(scope="session")
def built_interface(built_release, tmp_path_factory):
    """A real interface process serving the built local release on a loopback port: its base URL, the
    release directory and the data directory (neither may show up in an answer)."""
    from types import SimpleNamespace

    from nc_interface.api import create_app
    from nc_interface.config import Settings
    from nc_interface.service import Communities

    data = tmp_path_factory.mktemp("built-data")
    service = Communities(Settings(data_dir=data, local_release=built_release))  # nothing from NC_* variables
    try:
        with serve_asgi(create_app(service, mcp=False)) as url:
            yield SimpleNamespace(url=url, release=built_release, data=data, service=service)
    finally:
        service.close()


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
