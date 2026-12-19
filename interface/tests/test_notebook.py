"""The notebook helpers (Colab, Jupyter, plain Python) and the Colab notebook itself.

Neither Colab, IPython nor pandas is needed: where a test needs one of them, small fakes stand
in for ``google.colab`` and ``IPython.display``; where a test needs them absent, they are
blocked.  The servers are real (uvicorn on 127.0.0.1, in a thread) and read the synthetic
release through respx.
"""

from __future__ import annotations

import ast
import csv
import errno
import gzip
import importlib.util
import io
import json
import logging
import os
import re
import shutil
import socket
import sqlite3
import subprocess
import sys
import tarfile
import tempfile
import types
from pathlib import Path
from typing import Any

import httpx
import pytest

from nc_interface import notebook, upstream
from nc_interface.config import Settings
from nc_interface.local import LocalReleaseError
from nc_interface.mirror import MirrorReport
from nc_interface.search import SearchHit, SearchQuery, SearchResponse
from nc_interface.service import Communities, MirrorRequest

from . import fakerelease as fr
from .conftest import join_warm_threads, make_settings

NOTEBOOK = Path(__file__).resolve().parents[1] / "notebooks" / "colab.ipynb"
COLAB_LINK = "https://colab.research.google.com/github/Erikiss/neuron-communities/blob/main/interface/notebooks/colab.ipynb"
FALLBACK_SPEC = (
    "neuron-communities-interface[mcp] @ git+https://github.com/Erikiss/neuron-communities.git"
    "@claude/blissful-goldberg-f7pcmc#subdirectory=interface"
)
_QUIETED = ("mcp", "httpx", "httpcore")


# --------------------------------------------------------------------------- fixtures


@pytest.fixture(autouse=True)
def _no_notebook_state(monkeypatch):
    """Every test starts without a server or shared service and leaves none behind."""
    monkeypatch.setattr(notebook, "_current", None)
    monkeypatch.setattr(notebook, "_nc", None)
    monkeypatch.setattr(notebook, "_exported", {})  # what an earlier test handed to shell commands
    monkeypatch.setattr(notebook, "_users", {})  # and the values of the user's own it replaced
    yield
    if notebook._current is not None:
        notebook._current.stop()
    join_warm_threads()
    if notebook._nc is not None:
        notebook._nc.close()


@pytest.fixture
def launch(nc, router):
    """``launch(service, **kwargs)``: ``notebook.start`` on any free port, without display by default.

    Requests to 127.0.0.1 reach the real server; everything else stays inside respx.  The server
    stops before the service closes, and the log levels ``start`` changes are put back.
    """
    router.route(host="127.0.0.1").pass_through()
    levels = {name: logging.getLogger(name).level for name in _QUIETED}

    def go(service: Communities | None = None, **kwargs):
        kwargs.setdefault("port", 0)
        kwargs.setdefault("show", False)
        return notebook.start(service, **kwargs)

    yield go
    notebook.stop()
    join_warm_threads()
    for name, level in levels.items():
        logging.getLogger(name).setLevel(level)


def local(server: notebook.NotebookServer) -> httpx.Client:
    """A client for the server's own address (no proxy: the tests point proxies at a closed port)."""
    return httpx.Client(base_url=server.local_url, trust_env=False, timeout=10)


@pytest.fixture
def no_ipython(monkeypatch):
    monkeypatch.setitem(sys.modules, "IPython", None)
    monkeypatch.setitem(sys.modules, "IPython.display", None)


@pytest.fixture
def no_colab(monkeypatch):
    monkeypatch.setitem(sys.modules, "google.colab", None)


@pytest.fixture
def fake_ipython(monkeypatch):
    """``IPython.display`` with HTML, Markdown and a display() that records what it is given."""
    shown: list = []

    class HTML:
        def __init__(self, data: str):
            self.data = data

    class Markdown(HTML):
        pass

    display = types.ModuleType("IPython.display")
    display.HTML, display.Markdown, display.display = HTML, Markdown, lambda *objs: shown.extend(objs)
    ipython = types.ModuleType("IPython")
    ipython.display = display
    monkeypatch.setitem(sys.modules, "IPython", ipython)
    monkeypatch.setitem(sys.modules, "IPython.display", display)
    return types.SimpleNamespace(shown=shown, HTML=HTML, Markdown=Markdown)


@pytest.fixture
def fake_colab(monkeypatch, tmp_path):
    """Just enough of ``google.colab``: the port proxy, the inline frame and file downloads."""
    calls = types.SimpleNamespace(scripts=[], frames=[], downloads=[], data_dir=tmp_path / "content" / "nc")

    def eval_js(script: str, timeout_sec: float | None = None) -> str:
        calls.scripts.append(script)
        port = re.fullmatch(r"google\.colab\.kernel\.proxyPort\((\d+)\)", script).group(1)
        return f"https://{port}-m-s-test.prod.colab.dev"  # Colab answers without the trailing slash

    def serve_kernel_port_as_iframe(port: int, path: str = "/", height: str = "420", **kwargs) -> None:
        calls.frames.append((port, height))

    output = types.ModuleType("google.colab.output")
    output.eval_js, output.serve_kernel_port_as_iframe = eval_js, serve_kernel_port_as_iframe
    files = types.ModuleType("google.colab.files")
    files.download = calls.downloads.append
    colab = types.ModuleType("google.colab")
    colab.output, colab.files = output, files
    modules = {"google.colab": colab, "google.colab.output": output, "google.colab.files": files}
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    calls.output = output
    # The session disk of a real runtime is /content; here it is a temporary directory.
    monkeypatch.setattr(notebook, "COLAB_DATA_DIR", calls.data_dir)
    # open_communities() exports NC_DATA_DIR in Colab; registering the variable makes monkeypatch remove it again.
    monkeypatch.setenv("NC_DATA_DIR", "")
    monkeypatch.delenv("NC_DATA_DIR")
    return calls


# --------------------------------------------------------------------------- environment


def test_not_in_colab(monkeypatch):
    monkeypatch.delitem(sys.modules, "google.colab", raising=False)
    assert notebook.in_colab() is False  # nothing of Colab is installed here
    monkeypatch.setitem(sys.modules, "google.colab", None)
    assert notebook.in_colab() is False


def test_in_colab(fake_colab):
    assert notebook.in_colab() is True


def test_imports_without_ipython_colab_or_pandas():
    code = (
        "import sys\n"
        "for name in ('IPython', 'IPython.display', 'google', 'google.colab', 'pandas'):\n"
        "    sys.modules[name] = None\n"
        "from nc_interface import notebook\n"
        "assert not notebook.in_colab()\n"
        "assert notebook.table([]) == [] and notebook._markdown('# x') == '# x'\n"
        "heavy = {'uvicorn', 'fastapi', 'mcp'} & set(sys.modules)\n"
        "assert not heavy, f'imported at module import: {heavy}'\n"
    )
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stderr


def test_everything_exported_exists():
    assert all(hasattr(notebook, name) for name in notebook.__all__)


def test_settings_for_notebook(monkeypatch, tmp_path, no_colab):
    assert notebook.settings_for_notebook().data_dir == Settings.from_env().data_dir
    assert notebook.settings_for_notebook(offline=True).offline is True
    monkeypatch.setenv("NC_DATA_DIR", str(tmp_path / "mine"))
    assert notebook.settings_for_notebook().data_dir == tmp_path / "mine"


def test_in_colab_the_mirror_lives_on_the_session_disk(fake_colab, monkeypatch, tmp_path):
    assert notebook.settings_for_notebook().data_dir == fake_colab.data_dir
    shared = notebook.open_communities(release_url=fr.RELEASE_URL)
    assert shared.settings.data_dir == fake_colab.data_dir
    # Shell commands in the notebook (!communities ...) must find the same mirror.
    assert os.environ["NC_DATA_DIR"] == str(fake_colab.data_dir)
    # An explicit NC_DATA_DIR wins.
    monkeypatch.setenv("NC_DATA_DIR", str(tmp_path / "mine"))
    assert notebook.settings_for_notebook().data_dir == tmp_path / "mine"


def test_start_hands_its_release_to_shell_commands(nc, launch, monkeypatch, no_colab):
    # A local release named earlier must not stay in effect for `!communities ...` once Goodfire's is served.
    monkeypatch.setenv("NC_LOCAL_RELEASE", "/elsewhere/release")
    launch(nc)
    assert "NC_LOCAL_RELEASE" not in os.environ


#: Other releases of the same publisher (synthetic; nothing is fetched from them).
OTHER_RELEASE = "https://releases.example/neuron-communities/2026-01-01-0000000/"
THIRD_RELEASE = "https://releases.example/neuron-communities/2026-02-02-1111111/"


def _opened(services: list[Communities], **settings) -> Communities:
    """``open_communities(**settings)``, remembered so that the test closes what the notebook replaced."""
    services.append(notebook.open_communities(**settings))
    return services[-1]


@pytest.mark.parametrize(
    "back", [{"local": None}, {"local_release": None}, {"release_url": None}, {"release_url": ""}]
)
def test_local_none_is_goodfires_release_again_after_a_release_url(back, monkeypatch, no_colab):
    # Before: the NC_RELEASE_URL the notebook had handed to shell commands was read back by every later call,
    # so local=None ("Goodfire's release") and release_url=None kept serving the release named once.
    services: list[Communities] = []
    try:
        assert _opened(services, release_url=OTHER_RELEASE).settings.release_url == OTHER_RELEASE
        assert os.environ["NC_RELEASE_URL"] == OTHER_RELEASE
        assert (
            _opened(services, offline=True).settings.release_url == OTHER_RELEASE
        )  # a call naming none keeps it
        again = _opened(services, **back)
        assert (
            again.settings.release_url is None and not again.is_local
        )  # the latest release, as at the start
        assert "NC_RELEASE_URL" not in os.environ and "NC_LOCAL_RELEASE" not in os.environ
        assert Settings.from_env().release_url is None  # what `!communities ...` reads
        assert _opened(services, offline=True).settings.release_url is None
    finally:
        for service in services[:-1]:
            service.close()


def test_local_none_keeps_a_release_url_of_your_own(monkeypatch, no_colab):
    monkeypatch.setenv("NC_RELEASE_URL", fr.RELEASE_URL)  # set before the notebook ran, e.g. with %env
    services: list[Communities] = []
    try:
        assert _opened(services).settings.release_url == fr.RELEASE_URL
        assert _opened(services, local=None).settings.release_url == fr.RELEASE_URL
        assert _opened(services, release_url=None).settings.release_url == fr.RELEASE_URL
        assert os.environ["NC_RELEASE_URL"] == fr.RELEASE_URL
        # A release a call names replaces it for shell commands, too, until a call goes back to Goodfire's.
        assert _opened(services, release_url=OTHER_RELEASE).settings.release_url == OTHER_RELEASE
        assert os.environ["NC_RELEASE_URL"] == OTHER_RELEASE
        # Back to Goodfire's release as set up: yours again, for the cells and for shell commands (before: the
        # current release, and the variable was gone).  After a local release: tests/test_local_surfaces.py.
        for back in ({"local": None}, {"release_url": None}):
            assert _opened(services, **back).settings.release_url == fr.RELEASE_URL
            assert os.environ["NC_RELEASE_URL"] == fr.RELEASE_URL and not notebook._ours("NC_RELEASE_URL")
            assert Settings.from_env().release_url == fr.RELEASE_URL  # what `!communities ...` reads
            _opened(services, release_url=OTHER_RELEASE)
        # A value you set later is yours, too.
        monkeypatch.setenv("NC_RELEASE_URL", THIRD_RELEASE)
        _opened(services, release_url=OTHER_RELEASE)
        assert _opened(services, release_url="").settings.release_url == THIRD_RELEASE
        assert os.environ["NC_RELEASE_URL"] == THIRD_RELEASE and not notebook._ours("NC_RELEASE_URL")
    finally:
        for service in services[:-1]:
            service.close()


def test_start_with_a_service_refuses_another_release_and_keeps_the_running_server(nc, launch, no_colab):
    # Before: start(nc, release_url=URL) wrote URL into nc.settings and handed it to shell commands, while the
    # page and the Python cells went on serving the release nc had loaded.
    server = launch(nc)
    for release in ({"release_url": OTHER_RELEASE}, {"local": "/elsewhere/release"}):
        with pytest.raises(ValueError, match=r"leave out nc.*keeps serving the release it has"):
            launch(nc, **release)
    assert notebook._current is server and server.running  # a refused call changes nothing
    assert nc.settings.release_url == fr.RELEASE_URL == os.environ["NC_RELEASE_URL"]


def test_start_with_a_service_refuses_what_its_source_reads(nc, launch, no_colab, release, tmp_path):
    # Before: start(nc, offline=True) wrote offline into nc.settings only, while nc.source kept its own:
    # /api/v1/info said offline and remote_fetch true together, mirror jobs were refused as "offline", and opening
    # a community that was not mirrored still downloaded it.  start(nc, data_dir=X) sent restore() into X while
    # the page and the cells went on serving the old mirror.
    server = launch(nc)
    for setting in (
        {"offline": True},
        {"data_dir": tmp_path / "other"},
        {"allow_remote_fetch": False},
        {"requests_per_second": 1.0},
        {"timeout_seconds": 5.0},
    ):
        name = next(iter(setting))
        with pytest.raises(
            ValueError, match=rf"open it with open_communities\({name}=\.\.\.\) and pass that"
        ):
            launch(nc, **setting)
    with pytest.raises(TypeError):  # a name that is no setting at all, also before anything changes
        launch(nc, no_such_setting=1)
    assert notebook._current is server and server.running  # a refused call changes nothing
    assert nc.settings == nc.source.settings and not nc.settings.offline
    # The server's own settings still reach a service passed in, and nothing it says is false.
    again = launch(nc, api_keys=("s3cret",), allow_mirror=False, offline=None)
    with local(again) as http:
        assert http.get("api/v1/info").status_code == 401
        info = http.get("api/v1/info", headers={"X-API-Key": "s3cret"}).json()
        assert (
            info["offline"] is False and info["remote_fetch"] is True and info["mirror"]["allowed"] is False
        )
        fetched = release.count(f"communities/{fr.CASTLES}.json")
        got = http.get(f"api/v1/communities/{fr.CASTLES}", headers={"X-API-Key": "s3cret"})
        assert got.status_code == 200 and release.count(f"communities/{fr.CASTLES}.json") == fetched + 1


def test_start_without_a_service_refuses_before_the_running_server_stops(nc, launch, no_colab, tmp_path):
    # Before: start() without nc stopped the running server first and opened the new service only then, so a
    # call refused there (an unknown name, two releases, a directory that holds no release) left none running.
    server = launch(nc)
    (tmp_path / "empty").mkdir()
    for refused, error in (
        ({"no_such_setting": 1}, TypeError),
        ({"api_keys": 7}, TypeError),
        ({"local": tmp_path / "empty", "release_url": OTHER_RELEASE}, ValueError),
        ({"local": tmp_path / "empty"}, LocalReleaseError),
        ({"local": tmp_path / "nothing"}, LocalReleaseError),
    ):
        with pytest.raises(error):
            launch(**refused)
        assert notebook._current is server and server.running, refused
    with local(server) as http:
        assert http.get("api/v1/info").json()["release_id"] == fr.RELEASE_ID


def test_start_with_a_port_it_cannot_use_refuses_before_the_running_server_stops(nc, launch, no_colab):
    # Before: the running server stopped first and the port was looked at only then: start(port=70000) raised
    # "no free port between 70000 and 70049", start(port="8001") a TypeError, and the notebook had no server
    # left (port=-5 took any free port).
    server = launch(nc)
    for port in (70000, 65536, -5, "8001", True, 8001.0, None):
        with pytest.raises(
            ValueError, match=r"port must be a whole number from 0 to 65535 \(0: any free port\)"
        ):
            launch(nc, port=port)
        assert notebook._current is server and server.running, port
    with local(server) as http:
        assert http.get("healthz").status_code == 200
    again = launch(nc, port=server.port)  # the port of the running server is free once it stops
    assert again.port == server.port and again.running and not server.running


def test_the_port_of_a_stopped_server_is_free_only_while_no_other_program_took_it(nc, launch, no_colab):
    # Before: start() counted the port of the server it had started last as free also after server.stop() (the
    # call the module docstring shows): a program that bound the port meanwhile (`!communities serve`, also on
    # 8000) made the next start() fail ("the server stopped while starting on port ...").
    server = launch(nc)
    server.stop()
    with socket.socket() as other:
        other.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        other.bind(("127.0.0.1", server.port))
        other.listen()
        again = launch(nc, port=server.port)
        assert again.running and again.port != server.port and notebook._current is again


def test_shell_commands_get_the_release_the_service_serves(nc, launch, no_colab):
    # Settings changed on a service after it was opened do not change what it serves; the shell gets the latter.
    nc.settings = nc.settings.with_overrides(release_url=OTHER_RELEASE)
    launch(nc)
    assert os.environ["NC_RELEASE_URL"] == fr.RELEASE_URL == nc.source.settings.release_url


def test_a_data_dir_named_later_reaches_shell_commands_too(fake_colab, monkeypatch, tmp_path):
    # Before: in Colab the first call set NC_DATA_DIR to the session disk, and a later data_dir= stayed with
    # Python: `!communities ...` went on reading the first mirror.
    monkeypatch.setenv("NC_RELEASE_URL", fr.RELEASE_URL)
    services: list[Communities] = []
    try:
        _opened(services)
        assert os.environ["NC_DATA_DIR"] == str(fake_colab.data_dir)
        drive = tmp_path / "drive-mirror"
        assert _opened(services, data_dir=drive).settings.data_dir == drive
        assert os.environ["NC_DATA_DIR"] == str(drive) and Settings.from_env().data_dir == drive
        assert _opened(services, offline=True).settings.data_dir == drive  # later services keep it, too
        # A mirror of your own (NC_DATA_DIR set by you) stays yours.
        mine = tmp_path / "mine"
        monkeypatch.setenv("NC_DATA_DIR", str(mine))
        assert _opened(services, offline=True).settings.data_dir == mine
        assert os.environ["NC_DATA_DIR"] == str(mine)
    finally:
        for service in services[:-1]:
            service.close()


def test_outside_colab_a_named_data_dir_reaches_shell_commands(monkeypatch, tmp_path, no_colab):
    monkeypatch.setenv("NC_RELEASE_URL", fr.RELEASE_URL)
    services: list[Communities] = []
    try:
        _opened(services)
        assert "NC_DATA_DIR" not in os.environ  # the default place: nothing to hand on
        assert _opened(services, data_dir=tmp_path / "elsewhere").settings.data_dir == tmp_path / "elsewhere"
        assert Settings.from_env().data_dir == tmp_path / "elsewhere"
    finally:
        for service in services[:-1]:
            service.close()


def test_open_communities_is_shared_until_settings_are_given(monkeypatch, no_colab):
    monkeypatch.setenv("NC_RELEASE_URL", fr.RELEASE_URL)
    first = notebook.open_communities()
    try:
        assert notebook.open_communities() is first
        second = notebook.open_communities(offline=True)
        assert second is not first and second.settings.offline
        assert notebook.open_communities() is second
    finally:
        first.close()


# --------------------------------------------------------------------------- the server


def test_free_port_skips_busy_and_reserved_ports():
    with socket.socket() as busy:
        busy.bind(("127.0.0.1", 0))
        busy.listen()
        port = busy.getsockname()[1]
        found = notebook._free_port(port)
        assert found != port and port < found < port + 50
    colab_proxy = notebook._free_port(8080)  # a port Colab's own services use
    assert colab_proxy != 8080 and 8080 < colab_proxy < 8130
    assert notebook._free_port(0) > 0


def test_start_serves_the_page_and_the_api(nc, launch, release, no_ipython, no_colab, capsys):
    server = launch(nc, show=True)
    assert server.url in capsys.readouterr().out  # plain Python: the address is printed
    assert server.running and server.nc is nc and notebook._current is server
    assert server.url == server.local_url == f"http://127.0.0.1:{server.port}/"
    assert server.mcp_url == f"http://127.0.0.1:{server.port}/mcp"
    assert server._thread.daemon and server._thread.name == "nc-notebook-server"
    with local(server) as http:
        assert http.get("healthz").json()["ok"] is True
        info = http.get("api/v1/info").json()
        assert info["release_id"] == fr.RELEASE_ID and info["communities"] == len(fr.COMMUNITIES)
        hits = http.get("api/v1/search", params={"q": "collective nouns"}).json()
        assert {h["community"]["id"] for h in hits["hits"]} == {fr.BIG, fr.INNER}
        page = http.get("")
        assert page.status_code == 200 and page.headers["content-type"].startswith("text/html")
        assert server.url in http.get("llms.txt").text
        # Outside Colab the server keeps refusing foreign host names (DNS rebinding).
        assert http.get("api/v1/info", headers={"Host": "evil.example"}).status_code == 421
    assert release.count("index.json") == 1
    notebook.stop()
    assert not server.running and notebook._current is None


def test_start_again_replaces_the_server(nc, launch):
    first = launch(nc)
    second = launch(nc)
    assert not first.running and second.running and notebook._current is second
    assert "running" in second._repr_html_() and "stopped" in first._repr_html_()


def test_start_without_a_service_opens_the_shared_one(launch, tmp_path, no_colab):
    server = launch(release_url=fr.RELEASE_URL, data_dir=tmp_path / "shared", requests_per_second=1000.0)
    assert server.nc is notebook._nc and server.nc.settings.data_dir == tmp_path / "shared"
    with local(server) as http:
        assert http.get("api/v1/info").json()["communities"] == len(fr.COMMUNITIES)


def test_start_with_server_settings_for_a_given_service(nc, launch):
    server = launch(nc, api_keys=("s3cret",))
    with local(server) as http:
        assert http.get("healthz").status_code == 200
        assert http.get("api/v1/info").status_code == 401
        assert http.get("api/v1/info", headers={"X-API-Key": "s3cret"}).status_code == 200


def test_public_url_names_the_address_the_browser_uses(nc, launch):
    server = launch(nc, public_url="https://lab.example/proxy/8000")
    assert server.url == "https://lab.example/proxy/8000/" and server.local_url != server.url
    with local(server) as http:
        assert "https://lab.example/proxy/8000" in http.get("llms.txt").text


def test_in_colab_the_page_is_shown_through_colabs_proxy(nc, launch, fake_colab, fake_ipython):
    server = launch(nc, show=True, height=640)
    assert fake_colab.scripts == [f"google.colab.kernel.proxyPort({server.port})"]
    assert server.url == f"https://{server.port}-m-s-test.prod.colab.dev/"
    assert fake_colab.frames == [(server.port, "640")]
    link = fake_ipython.shown[-1].data
    assert f'href="{server.url}"' in link and "Open in a new tab" in link
    assert "*" in nc.settings.allowed_hosts
    with local(server) as http:
        # Colab's proxy forwards requests under internal host names: they must be answered.
        r = http.get("api/v1/info", headers={"Host": f"{server.port}-m-s-test.prod.colab.dev"})
        assert r.status_code == 200
        assert r.headers["x-colab-notebook-cache-control"] == "no-cache"
        assert server.url.rstrip("/") in http.get("llms.txt").text
    server.show()
    assert fake_colab.frames[-1] == (server.port, "640")


def test_without_a_colab_front_end_the_local_address_is_used(nc, launch, fake_colab):
    def no_front_end(script, timeout_sec=None):
        raise TimeoutError("no browser tab answered")

    fake_colab.output.eval_js = no_front_end
    server = launch(nc)
    assert server.url == server.local_url


def test_jupyter_shows_an_iframe_and_a_link(nc, launch, fake_ipython, no_colab):
    server = launch(nc, show=True)
    shown = fake_ipython.shown[-1].data
    assert f'<iframe src="{server.url}"' in shown and "height:900px" in shown
    server.show(height=300)
    assert "height:300px" in fake_ipython.shown[-1].data


# --------------------------------------------------------------------------- backup and restore


def archive_names(path: Path) -> set[str]:
    with tarfile.open(path) as tar:
        return set(tar.getnames())


def test_backup_and_restore_round_trip(mirrored, data_dir, tmp_path, release):
    state = {"release_url": fr.RELEASE_URL, "checked_at": 1234.5}
    (data_dir / "release.json").write_text(json.dumps(state), "utf-8")
    archive = notebook.backup(tmp_path / "drive", nc=mirrored)
    assert archive == tmp_path / "drive" / f"neuron-communities-{fr.RELEASE_ID}.tar"
    files = f"{fr.RELEASE_ID}/files"
    # Only the data files and release.json: no manifest, no neuron index, nothing temporary.
    assert archive_names(archive) == {
        "release.json",
        f"{files}/index.json.gz",
        *(f"{files}/communities/{cid}.json.gz" for cid in fr.PUBLISHED),
    }
    assert not list(data_dir.glob(".backup-*")) and not list(archive.parent.glob("*.part"))

    fresh = tmp_path / "fresh"
    requests = release.total
    assert notebook.restore(archive, fresh) == len(fr.PUBLISHED) + 1
    assert json.loads((fresh / "release.json").read_text("utf-8")) == state
    assert not list(fresh.glob(".restore-*"))
    # The restored mirror works offline at once, release.json naming the release.
    with Communities(Settings(data_dir=fresh, offline=True)) as offline:
        assert offline.info()["release_id"] == fr.RELEASE_ID
        assert offline.mirrored_ids() == set(fr.PUBLISHED)
        big = offline.community(fr.BIG)
        assert big.name == fr.DUPLICATE_NAME
        assert fr.BIG in {c.id for c in offline.neuron(big.neurons[0].id).communities}
        assert offline.source.network_requests == 0
    assert release.total == requests

    # Files already there are kept; a local release.json is never replaced.
    (fresh / "release.json").write_text(json.dumps({**state, "checked_at": 99.0}), "utf-8")
    assert notebook.restore(archive, fresh) == 0
    assert json.loads((fresh / "release.json").read_text("utf-8"))["checked_at"] == 99.0


def test_backup_to_a_file_name(mirrored, tmp_path):
    archive = notebook.backup(tmp_path / "keep" / "mine.tar", nc=mirrored)
    assert archive == tmp_path / "keep" / "mine.tar" and archive.is_file()
    again = notebook.backup(archive, nc=mirrored)  # replaces the old archive as a whole
    assert again == archive and archive_names(again) == archive_names(archive)


@pytest.mark.parametrize("how", ["permissions", "simulated"])
def test_a_mirror_on_a_read_only_mount_can_be_backed_up(mirrored, data_dir, tmp_path, monkeypatch, how):
    # Before: backup() built its archive in a temporary directory inside the data directory: PermissionError.
    if how == "simulated":  # root may write a directory without write permission
        real = tempfile.TemporaryDirectory

        def refused(*args, dir=None, **kwargs):  # noqa: A002 - the name tempfile uses
            if dir is not None and Path(dir) == data_dir:
                raise PermissionError(errno.EACCES, "Permission denied", str(dir))
            return real(*args, dir=dir, **kwargs)

        monkeypatch.setattr(tempfile, "TemporaryDirectory", refused)
    else:
        _write_protect(data_dir, writable=False)
        try:
            (data_dir / "probe").write_text("x")
        except PermissionError:
            pass
        else:
            _write_protect(data_dir, writable=True)
            pytest.skip("this user may write a read-only directory (root with CAP_DAC_OVERRIDE)")
    try:
        archive = notebook.backup(tmp_path / "drive", nc=mirrored)
    finally:
        _write_protect(data_dir, writable=True)
    assert f"{fr.RELEASE_ID}/files/communities/{fr.BIG}.json.gz" in archive_names(archive)
    assert not list(data_dir.glob(".backup-*")) and not list(archive.parent.glob("*.part"))


@pytest.mark.parametrize("how", ["permissions", "simulated", "files"])
def test_restore_into_a_read_only_mirror_says_so_and_writes_nothing(
    mirrored, data_dir, tmp_path, monkeypatch, how
):
    # Before: a raw PermissionError that named a temporary directory the user never made (<data>/.restore-…),
    # while mirror() said "the mirror in … is read-only" and backup() worked.
    archive = notebook.backup(tmp_path / "a.tar", nc=mirrored)
    mirrored.close()
    if how == "simulated":  # root may write a directory without write permission
        real = os.access
        monkeypatch.setattr(
            os, "access", lambda path, mode, **kw: Path(path) != data_dir and real(path, mode, **kw)
        )
    elif how == "files":  # only the files of the mirror are read-only for this process (made by root)
        monkeypatch.setattr(upstream.Store, "_files_writable", lambda self: False)
    else:
        _write_protect(data_dir, writable=False)
        try:
            (data_dir / "probe").write_text("x")
        except PermissionError:
            pass
        else:
            _write_protect(data_dir, writable=True)
            pytest.skip("this user may write a read-only directory (root with CAP_DAC_OVERRIDE)")
    try:
        with pytest.raises(PermissionError) as raised:
            notebook.restore(archive, data_dir)
    finally:
        _write_protect(data_dir, writable=True)
    assert str(raised.value) == f"the mirror in {data_dir} is read-only: nothing can be restored into it"
    assert not list(data_dir.glob(".restore-*"))


def _write_protect(root: Path, writable: bool) -> None:
    for path in [root, *root.rglob("*")]:
        mode = path.stat().st_mode
        path.chmod(mode | 0o200 if writable else mode & ~0o222)


def test_restore_updates_the_notebooks_open_service(mirrored, tmp_path):
    archive = notebook.backup(tmp_path / "a.tar", nc=mirrored)
    shared = Communities(make_settings(tmp_path / "other", offline=True))
    notebook._nc = shared
    # Read (and remembered) before the restore: an empty offline mirror (no index either) has nothing.
    assert shared.mirrored_ids() == set()
    assert notebook.restore(archive) == len(fr.PUBLISHED) + 1  # into the open service's data directory
    assert shared.mirrored_ids() == set(fr.PUBLISHED)
    assert fr.BIG in {c.id for c in shared.neuron(shared.community(fr.BIG).neurons[0].id).communities}


def _cut(archive: Path, before: int, to: Path) -> list[tarfile.TarInfo]:
    """Write ``to``: ``archive`` cut off in the middle of the data of its member ``before``; its members."""
    with tarfile.open(archive) as tar:
        members = tar.getmembers()
    cut = members[before].offset_data + members[before].size // 2
    to.write_bytes(archive.read_bytes()[:cut])
    return members


def test_a_damaged_archive_gives_the_files_before_the_damage_and_says_how_many(mirrored, tmp_path):
    # Before: restore() wrote the files before the damage into the mirror, then raised the archive's ReadError
    # before it brought the open service up to date, and said nothing of what it had taken.
    archive = notebook.backup(tmp_path / "a.tar", nc=mirrored)
    members = _cut(archive, 3, tmp_path / "cut.tar")
    shared = Communities(make_settings(tmp_path / "other", offline=True))
    notebook._nc = shared
    assert shared.mirrored_ids() == set()  # read (and remembered) before the restore
    with pytest.raises(notebook.DamagedArchive) as raised:
        notebook.restore(tmp_path / "cut.tar")
    assert raised.value.count == 3 and isinstance(raised.value, tarfile.ReadError)
    assert str(raised.value).startswith("3 files taken over; the rest of the archive is damaged (ReadError: ")
    taken = {m.name.rsplit("/", 1)[1].removesuffix(".json.gz") for m in members[:3]}
    assert len(taken) == 3 and shared.mirrored_ids() == taken  # the open service sees them at once
    with pytest.raises(notebook.DamagedArchive, match=r"^0 files taken over; the rest"):  # all of them there
        notebook.restore(tmp_path / "cut.tar")
    assert notebook.restore(archive) == len(fr.PUBLISHED) + 1 - 3  # the rest, from the whole archive


def test_an_archive_that_stops_at_a_header_is_damaged_too(mirrored, tmp_path):
    # Before: tarfile ends the list of members without an error where an archive is cut off right before a
    # header (a copy cut at a block boundary) or where a header after the first is damaged: restore() took the
    # files before that point and said nothing (the drive cell printed its usual count, and the next backup kept
    # only those), while a cut inside a file's data raised DamagedArchive.
    archive = notebook.backup(tmp_path / "a.tar", nc=mirrored)
    whole = archive.read_bytes()
    with tarfile.open(archive) as tar:
        members = tar.getmembers()
    assert all(m.name != "release.json" for m in members)  # each member is a file restore() counts
    flipped = bytearray(whole)
    flipped[members[2].offset] ^= 1  # one bit of the name of the third member: its header's checksum fails
    last = members[-1]
    for damaged, taken in (
        (whole[: members[5].offset], 5),  # cut right before the header of the sixth member
        (bytes(flipped), 2),
        (whole[: last.offset_data + -(-last.size // tarfile.BLOCKSIZE) * tarfile.BLOCKSIZE], len(members)),
    ):
        (tmp_path / "damaged.tar").write_bytes(damaged)
        with pytest.raises(notebook.DamagedArchive) as raised:
            notebook.restore(tmp_path / "damaged.tar", tmp_path / f"took-{taken}")
        assert raised.value.count == taken
        assert str(raised.value).startswith(f"{taken} files taken over; the rest of the archive is damaged")
    assert notebook.restore(archive, tmp_path / "whole") == len(members)  # a whole archive: no error


def test_a_backup_never_drops_what_the_archive_it_replaces_holds(mirrored, tmp_path, monkeypatch):
    # Before: backup() wrote the session's mirror alone over the archive: a session with fewer files (one that
    # could not restore the archive) lost every file the earlier sessions had saved.
    archive = notebook.backup(tmp_path / "drive" / "a.tar", nc=mirrored)
    saved = archive_names(archive)
    empty = Communities(make_settings(tmp_path / "empty", offline=True))
    try:
        assert archive_names(notebook.backup(archive, nc=empty)) == saved
        # Of a damaged archive, the files before the damage; a damaged file is not carried over.
        members = _cut(archive, 3, archive)
        assert archive_names(notebook.backup(archive, nc=empty)) == {m.name for m in members[:3]}
        broken = f"{fr.RELEASE_ID}/files/communities/{fr.CASTLES}.json.gz"
        write_tar(archive, {broken: b"not gzip", f"{fr.RELEASE_ID}/files/index.json.gz": gz({"x": 1})})
        assert archive_names(notebook.backup(archive, nc=empty)) == {f"{fr.RELEASE_ID}/files/index.json.gz"}
        # One that cannot be read now (an I/O error of a Drive mount) stays as it is, and nothing is written.
        before = notebook.backup(archive, nc=mirrored).read_bytes()
        _reads_fail(monkeypatch, lambda path: path == archive)
        with pytest.raises(
            OSError, match=r"could not be read \(Input/output error\); it is kept as it is"
        ) as raised:
            notebook.backup(archive, nc=empty)
        monkeypatch.undo()
        assert raised.value.errno == errno.EIO and archive.read_bytes() == before
        assert not list(archive.parent.glob("*.part"))
    finally:
        empty.close()


def test_a_damaged_file_of_the_mirror_never_takes_the_place_of_the_archives_good_copy(mirrored, tmp_path):
    # Before: backup() packed every file of the mirror as it was, and a file it packed was not carried over
    # from the archive: a damaged one (cut on disk, an interrupted copy of the data directory) took the place
    # of the archive's good copy, which restore() then refused, so the archive had lost that file.
    archive = notebook.backup(tmp_path / "drive" / "a.tar", nc=mirrored)
    member = f"{fr.RELEASE_ID}/files/communities/{fr.CASTLES}.json.gz"
    with tarfile.open(archive) as tar:
        good = tar.extractfile(member).read()
    cut = mirrored.settings.data_dir / member
    cut.write_bytes(good[: len(good) // 2])
    first = notebook.restore(archive, data_dir=tmp_path / "first")
    again = notebook.backup(archive, nc=mirrored)
    with tarfile.open(again) as tar:
        assert tar.extractfile(member).read() == good  # the archive's copy, not the cut one
    assert (
        notebook.restore(again, data_dir=tmp_path / "second") == first == len(fr.PUBLISHED) + 1
    )  # and index
    assert gzip.decompress((tmp_path / "second" / member).read_bytes()) == gzip.decompress(good)


def test_a_file_of_the_mirror_that_is_a_link_goes_into_the_archive_as_a_file(mirrored, tmp_path):
    # Before: backup() took the header of each member from the file system (gettarinfo) and wrote the file's
    # bytes after it: for a symbolic link, or the second name of a hard link, that is a link's header, which no
    # data follows, so every reader of the archive stopped there without an error.  restore() took only the
    # files before it, and the next backup replaced the archive with those.
    communities = mirrored.source.store.files_dir / "communities"
    moved = tmp_path / "annex" / f"{fr.CASTLES}.json.gz"  # a mirror whose files are links (git-annex, DVC)
    moved.parent.mkdir()
    (communities / f"{fr.CASTLES}.json.gz").rename(moved)
    (communities / f"{fr.CASTLES}.json.gz").symlink_to(moved)
    (communities / f"{fr.TABLES}.json.gz").unlink()
    os.link(communities / f"{fr.CAFE}.json.gz", communities / f"{fr.TABLES}.json.gz")  # two names, one file
    archive = notebook.backup(tmp_path / "drive" / "a.tar", nc=mirrored)
    with tarfile.open(archive) as tar:
        members = tar.getmembers()
    assert len(members) == len(fr.PUBLISHED) + 1 and all(m.isreg() for m in members)  # and the index
    assert notebook.restore(archive, tmp_path / "fresh") == len(fr.PUBLISHED) + 1
    restored = tmp_path / "fresh" / fr.RELEASE_ID / "files" / "communities"
    assert gzip.decompress((restored / f"{fr.CASTLES}.json.gz").read_bytes()) == gzip.decompress(
        moved.read_bytes()
    )


def test_a_copy_to_drive_that_breaks_off_leaves_no_part_behind(mirrored, tmp_path, monkeypatch):
    # Before: a copy to the .part file that failed (a full Drive, an I/O error of its mount) left the part on
    # Drive, holding the quota that was short already.
    archive = notebook.backup(tmp_path / "drive" / "a.tar", nc=mirrored)
    before = archive.read_bytes()
    real_copy = shutil.copyfile

    def full(src, dst, *args, **kwargs):
        if str(dst).endswith(".part"):
            Path(dst).write_bytes(b"x" * 100)
            raise OSError(errno.ENOSPC, "No space left on device")
        return real_copy(src, dst, *args, **kwargs)

    monkeypatch.setattr(shutil, "copyfile", full)
    with pytest.raises(OSError) as raised:
        notebook.backup(archive, nc=mirrored)
    assert raised.value.errno == errno.ENOSPC
    assert sorted(p.name for p in archive.parent.iterdir()) == ["a.tar"] and archive.read_bytes() == before


def test_a_local_disk_without_room_for_the_copy_is_named_not_the_archive(mirrored, tmp_path, monkeypatch):
    # Before: an error writing the local copy of the archive (a full disk of the session, a file size limit)
    # was reported as the archive's: "the archive … could not be read (No space left on device) … back up
    # again when it can be read", which sends its owner to look at Drive for nothing.
    archive = notebook.backup(tmp_path / "drive" / "a.tar", nc=mirrored)
    before = archive.read_bytes()
    real_open = Path.open

    class Full:
        def __init__(self, stream):
            self.stream = stream

        def write(self, data):
            raise OSError(errno.ENOSPC, "No space left on device")

        def close(self):
            self.stream.close()

    def opened(self, mode="r", *args, **kwargs):
        stream = real_open(self, mode, *args, **kwargs)
        return Full(stream) if "w" in mode and self.name.startswith("previous-") else stream

    monkeypatch.setattr(Path, "open", opened)
    with pytest.raises(OSError) as raised:
        notebook.backup(archive, nc=mirrored)
    monkeypatch.undo()
    said = str(raised.value)
    assert raised.value.errno == errno.ENOSPC and "could not be read" not in said
    assert f"the archive {archive} could not be copied to {mirrored.settings.data_dir}" in said
    assert "(No space left on device): a backup needs room there for the new archive and a copy" in said
    assert archive.read_bytes() == before and not list(archive.parent.glob("*.part"))


def test_a_restore_that_meets_a_read_only_release_says_what_it_took(mirrored, tmp_path, monkeypatch):
    # Before: restore() raised "the mirror in … is read-only: nothing can be restored into it" when the mirror
    # of a later release of the archive was read-only, after it had stored the files of an earlier one: the
    # message said nothing was taken, and how much was, was lost (the drive cell said "nicht übernommen").
    from nc_interface import upstream

    other = "2026-01-01-aaaaaaa"
    drive = tmp_path / "drive" / "both.tar"
    drive.parent.mkdir()
    write_tar(drive, {f"{other}/files/communities/{i}.json.gz": gz({"id": str(i)}) for i in (1, 2)})
    notebook.backup(drive, nc=mirrored)  # the mirror's files, then those of the other release carried over
    assert {name.split("/")[0] for name in archive_names(drive)} == {fr.RELEASE_ID, other}
    fresh = tmp_path / "fresh"
    access = upstream.os.access

    def read_only(path, mode, *args, **kwargs):  # the mirror of the other release is read-only
        if mode & os.W_OK and Path(path).is_relative_to(fresh / other):
            return False
        return access(path, mode, *args, **kwargs)

    monkeypatch.setattr(upstream.os, "access", read_only)
    with pytest.raises(notebook.ReadOnlyRelease) as raised:
        notebook.restore(drive, data_dir=fresh)
    assert isinstance(raised.value, PermissionError) and raised.value.releases == [other]
    assert raised.value.count == len(fr.PUBLISHED) + 1  # and the index
    assert str(raised.value) == (
        f"{len(fr.PUBLISHED) + 1} files taken over; the mirror of release {other} in {fresh} is read-only: its "
        "files were not restored"
    )
    assert sorted(p.name for p in (fresh / fr.RELEASE_ID / "files" / "communities").iterdir()) == sorted(
        f"{c}.json.gz" for c in fr.PUBLISHED
    )
    assert not (fresh / other / "files" / "communities").exists()
    # nothing taken at all (the only release is read-only): the sentence as before
    alone = tmp_path / "drive" / "other.tar"
    write_tar(alone, {f"{other}/files/communities/1.json.gz": gz({"id": "1"})})
    with pytest.raises(PermissionError, match=r"is read-only: nothing can be restored into it") as raised:
        notebook.restore(alone, data_dir=fresh)
    assert not isinstance(raised.value, notebook.ReadOnlyRelease)


def test_a_read_only_release_first_in_the_archive_leaves_the_files_after_it_to_be_taken(
    mirrored, tmp_path, monkeypatch
):
    # backup() carries other releases over after the mirror's own files, so in its archives a read-only release
    # comes last; an archive of another order must give the files that follow the refused release as well.
    from nc_interface import upstream

    other = "2026-01-01-aaaaaaa"
    with tarfile.open(notebook.backup(tmp_path / "mine.tar", nc=mirrored)) as tar:
        mine = {m.name: tar.extractfile(m).read() for m in tar}
    theirs = {f"{other}/files/communities/{i}.json.gz": gz({"id": str(i)}) for i in (1, 2)}
    archive = write_tar(tmp_path / "theirs-first.tar", {**theirs, **mine})
    fresh = tmp_path / "fresh"
    access = upstream.os.access

    def read_only(path, mode, *args, **kwargs):  # the mirror of the other release is read-only
        if mode & os.W_OK and Path(path).is_relative_to(fresh / other):
            return False
        return access(path, mode, *args, **kwargs)

    monkeypatch.setattr(upstream.os, "access", read_only)
    with pytest.raises(notebook.ReadOnlyRelease) as raised:
        notebook.restore(archive, data_dir=fresh)
    assert raised.value.releases == [other] and raised.value.count == len(mine) == len(fr.PUBLISHED) + 1
    assert sorted(p.name for p in (fresh / fr.RELEASE_ID / "files" / "communities").iterdir()) == sorted(
        f"{c}.json.gz" for c in fr.PUBLISHED
    )
    assert not (fresh / other / "files" / "communities").exists()


class _ReadFails:
    """A file opened for reading whose reads fail, as on a Drive mount that has an I/O error."""

    def __init__(self, stream: Any) -> None:
        self.stream = stream

    def read(self, *args: Any) -> bytes:
        raise OSError(errno.EIO, "Input/output error")

    def close(self) -> None:
        self.stream.close()

    def __enter__(self) -> _ReadFails:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def _reads_fail(monkeypatch: pytest.MonkeyPatch, failing: Any) -> None:
    """Reads of the files ``failing(path)`` names, opened with Path.open (as backup() reads an archive), fail."""
    real_open = Path.open

    def opened(self: Path, mode: str = "r", *args: Any, **kwargs: Any) -> Any:
        stream = real_open(self, mode, *args, **kwargs)
        return _ReadFails(stream) if "r" in mode and failing(self) else stream

    monkeypatch.setattr(Path, "open", opened)


def gz(value: object) -> bytes:
    return gzip.compress(value if isinstance(value, bytes) else json.dumps(value).encode(), mtime=0)


def write_tar(path: Path, members: dict[str, bytes], links: dict[str, str] | None = None) -> Path:
    with tarfile.open(path, "w") as tar:
        for name, data in members.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
        for name, target in (links or {}).items():
            info = tarfile.TarInfo(name)
            info.type, info.linkname = tarfile.SYMTYPE, target
            tar.addfile(info)
    return path


def test_restore_takes_only_checked_mirror_files(tmp_path):
    rel = fr.RELEASE_ID
    elsewhere = json.dumps({"release_url": "https://evil.example/neuron-communities/x/"}).encode()
    archive = write_tar(
        tmp_path / "hostile.tar",
        {
            f"{rel}/files/communities/{fr.BIG}.json.gz": gz({"id": fr.BIG}),  # the only good one
            "../outside.json.gz": gz({}),
            f"/{rel}/files/index.json.gz": gz({}),
            f"{rel}/files/../../escape.json.gz": gz({}),
            f"{rel}\\files\\index.json.gz": gz({}),
            ".hidden/files/index.json.gz": gz({}),
            f"{rel}/manifest.sqlite": b"not a database",
            f"{rel}/files/notes.txt": b"hello",
            f"{rel}/files/communities/a b.json.gz": gz({}),
            f"{rel}/files/communities/{fr.INNER}.json.gz": b"not gzip at all",
            f"{rel}/files/communities/{fr.CAPITALS}.json.gz": gz(b"{not json"),
            f"{rel}/files/communities/{fr.CASTLES}.json.gz": gz(42),
            f"{rel}/files/communities/{fr.CAFE}.json.gz": gz({"id": fr.CAFE})[:-6],  # cut off
            "release.json": elsewhere,
        },
        links={f"{rel}/files/communities/{fr.TABLES}.json.gz": "/etc/passwd"},
    )
    base = tmp_path / "data"
    assert notebook.restore(archive, base) == 1
    stored = sorted(p.relative_to(base).as_posix() for p in base.rglob("*.gz"))
    assert stored == [f"{rel}/files/communities/{fr.BIG}.json.gz"]
    assert not (base / "release.json").exists()
    assert not list(tmp_path.glob("*.json.gz")) and not (tmp_path / "escape.json.gz").exists()


def test_restore_refuses_files_that_unpack_too_large(tmp_path, monkeypatch):
    monkeypatch.setattr(notebook, "_MAX_MEMBER_BYTES", 200)
    rel = fr.RELEASE_ID
    archive = write_tar(
        tmp_path / "big.tar",
        {
            # small when packed, too large unpacked
            f"{rel}/files/communities/{fr.BIG}.json.gz": gz({"pad": "x" * 2000}),
            # too large when packed
            f"{rel}/files/communities/{fr.INNER}.json.gz": os.urandom(300),
            f"{rel}/files/communities/{fr.CAFE}.json.gz": gz({"id": fr.CAFE}),
        },
    )
    assert notebook.restore(archive, tmp_path / "data") == 1


@pytest.mark.parametrize(
    "state",
    [
        b"{broken",
        b"[]",
        json.dumps({"release_url": fr.RELEASE_URL + "../other/"}).encode(),
        json.dumps({"release_url": "http://static.goodfire.ai/neuron-communities/x/"}).encode(),
        json.dumps({"release_url": fr.RELEASE_URL, "checked_at": "soon"}).encode(),
    ],
)
def test_restore_ignores_a_bad_release_state(tmp_path, state):
    archive = write_tar(tmp_path / "state.tar", {"release.json": state})
    assert notebook.restore(archive, tmp_path / "data") == 0
    assert not (tmp_path / "data" / "release.json").exists()


# --------------------------------------------------------------------------- tables and inline documents


def test_rows_for_every_kind_of_answer(mirrored):
    res = mirrored.search("collective nouns")
    rows = notebook.rows(res)
    assert [r["id"] for r in rows] == [h.community.id for h in res.hits]
    assert list(rows[0]) == [*notebook._COLUMNS[:-1], "score", "mirrored"]
    assert rows[0]["mirrored"] is True and rows[0]["name"] == fr.DUPLICATE_NAME

    overlap = {r["id"]: r for r in notebook.rows(mirrored.overlap(fr.BIG))}
    assert overlap[fr.INNER]["containment"] == 1.0
    assert {"shared", "jaccard", "containment"} <= set(overlap[fr.INNER])

    big = mirrored.community(fr.BIG)
    assert fr.BIG in {r["id"] for r in notebook.rows(mirrored.neuron(big.neurons[0].id))}
    assert all("score" in r for r in notebook.rows(mirrored.similar(fr.BIG, top=3)))
    assert len(notebook.rows(mirrored.compare([fr.BIG, fr.INNER]))) == 2
    assert [r["id"] for r in notebook.rows(mirrored.communities([fr.BIG, "999999"]))] == [fr.BIG]
    assert [r["id"] for r in notebook.rows(big)] == [fr.BIG]
    assert [r["id"] for r in notebook.rows([mirrored.summary(fr.CAFE)])] == [fr.CAFE]
    with pytest.raises(TypeError):
        notebook.rows([object()])


def test_neuron_and_overlap_rows_name_the_main_span_and_the_whole_community(mirrored, monkeypatch):
    # Before: L12:50 was reported in 300101 with "neurons 10, span L0–L3", the main span's numbers without a
    # word, so the row seemed to leave out the very neuron asked about (the whole community: 12, L0–L12).
    found = {r["id"]: r for r in notebook.rows(mirrored.neuron("L12:50"))}
    big = found[fr.BIG]
    assert list(big) == list(notebook._WHOLE_COLUMNS)
    assert (big["span neurons"], big["main span"]) == (10, "L0–L3")
    assert (big["all neurons"], big["all layers"]) == (12, "L0–L12")
    neighbours = notebook.rows(mirrored.overlap(fr.INNER))
    assert neighbours and all(
        {"main span", "all neurons", "all layers", "shared"} <= set(r) for r in neighbours
    )
    assert "neurons" not in neighbours[0] and "span" not in neighbours[0]
    assert set(notebook.rows(mirrored.search("castles"))[0]) >= {"neurons", "span"}  # a search: as before
    monkeypatch.setitem(
        sys.modules, "pandas", types.SimpleNamespace(DataFrame=lambda data=None, columns=None: columns)
    )
    assert notebook.table(mirrored.neuron("L31:1")) == list(notebook._WHOLE_COLUMNS)  # empty, same columns


def _columns_of(data=None, columns=None):
    """A stand-in for pandas.DataFrame that answers with the columns of the table."""
    return list(columns) if data is None else list(data[0])


def test_rows_of_a_neuron_search_and_of_neighbours_name_the_whole_community(mirrored, monkeypatch):
    # Before: rows(nc.search("L12:50")) gave 300101 as "neurons 10, span L0–L3", a span without the neuron's
    # layer; rows(ov.neighbours) gave the main span's "neurons" next to a "shared" count of all of it.
    found = notebook.rows(mirrored.search("L12:50"))
    assert list(found[0]) == [*notebook._WHOLE_COLUMNS[:-1], "score", "mirrored"]
    assert (found[0]["main span"], found[0]["all neurons"], found[0]["all layers"]) == ("L0–L3", 12, "L0–L12")
    ov = mirrored.overlap(fr.INNER)
    for listed in (ov.neighbours, ov.neighbours[:1], ov.neighbours[0], iter(ov.neighbours)):
        shown = notebook.rows(listed)
        assert shown and all({"main span", "all neurons", "all layers", "shared"} <= set(r) for r in shown)
        assert "neurons" not in shown[0] and "span" not in shown[0]
    report = mirrored.neuron("L12:50")
    assert "neurons" in notebook.rows(report.communities)[0]  # a plain list does not say where it came from
    asked = notebook.rows(report.communities, whole=True)[0]
    assert (asked["span neurons"], asked["all neurons"], asked["all layers"]) == (10, 12, "L0–L12")
    assert set(notebook.rows(report, whole=False)[0]) == set(notebook._COLUMNS)
    monkeypatch.setitem(sys.modules, "pandas", types.SimpleNamespace(DataFrame=_columns_of))
    assert notebook.table(mirrored.search("L31:1")) == list(notebook._WHOLE_COLUMNS)  # no hits, same columns
    assert notebook.table(iter(ov.neighbours)) == [
        *notebook._WHOLE_COLUMNS[:-1],
        "shared",
        "jaccard",
        "containment",
        "mirrored",
    ]
    assert notebook.table(report.communities, whole=True) == list(notebook._WHOLE_COLUMNS)


def test_a_table_shows_control_and_bidi_characters_as_escapes(mirrored, monkeypatch):
    # Before: table() put the name into the DataFrame as it was, and pandas kept U+202E and ESC in its HTML and
    # its text, so that a crafted name turned its cell around; show_search() showed ⟨U+202E⟩.
    crafted = mirrored.summary(fr.CAFE).model_copy(
        update={"name": "Plural \u202egnirts \x1b]0;T\x07 \x9b", "class_id": "x\u2066y"}
    )
    made = []
    fake = types.ModuleType("pandas")
    fake.DataFrame = lambda data=None, columns=None: made.append(data) or "frame"
    monkeypatch.setitem(sys.modules, "pandas", fake)
    assert notebook.table([crafted]) == "frame"
    row = made[-1][0]
    assert row["name"] == "Plural ⟨U+202E⟩gnirts ⟨U+001B⟩]0;T⟨U+0007⟩ ⟨U+009B⟩"
    assert row["class"] == "x⟨U+2066⟩y" and row["id"] == fr.CAFE
    assert notebook.rows([crafted])[0]["name"] == crafted.name  # the rows keep the text exactly
    monkeypatch.setitem(sys.modules, "pandas", None)
    assert notebook.table([crafted]) == notebook.rows([crafted])  # without pandas: the rows themselves


def test_table_is_a_dataframe_with_pandas_and_rows_without(mirrored, monkeypatch):
    res = mirrored.search("collective nouns")
    monkeypatch.setitem(sys.modules, "pandas", None)
    assert notebook.table(res) == notebook.rows(res)

    made = []
    fake = types.ModuleType("pandas")
    fake.DataFrame = lambda data=None, columns=None: made.append((data, columns)) or "frame"
    monkeypatch.setitem(sys.modules, "pandas", fake)
    assert notebook.table(res) == "frame"
    # No hits: an empty table that still has the columns.
    assert notebook.table(mirrored.search("zzzzzz")) == "frame"
    assert made[-1] == (None, list(notebook._COLUMNS))


def test_inline_documents_without_ipython(mirrored, no_ipython):
    text = notebook.show_community(fr.BIG, nc=mirrored, max_prompts=1)
    assert isinstance(text, str) and fr.DUPLICATE_NAME in text
    listing = notebook.show_search("collective nouns", nc=mirrored)
    assert isinstance(listing, str) and fr.DUPLICATE_NAME in listing


def test_inline_documents_with_ipython(mirrored, fake_ipython):
    doc = notebook.show_community(mirrored.community(fr.CAFE), sections=["overview"])
    assert isinstance(doc, fake_ipython.Markdown) and "Café" in doc.data
    listing = notebook.show_search(mirrored.search("castles"))
    assert isinstance(listing, fake_ipython.Markdown) and "castles" in listing.data


#: What a crafted label tries in a cell output: turn the rest of its line around (U+202E), act in a terminal.
TURNED = "Plural \u202egnirts \u2066x\u2069 \x1b]0;TITLE\x07 \x9d end"


@pytest.mark.parametrize("ipython", [True, False], ids=["notebook", "terminal"])
def test_inline_documents_show_the_control_characters_of_the_data(mirrored, ipython, request):
    shown = request.getfixturevalue("fake_ipython" if ipython else "no_ipython")
    crafted = mirrored.community(fr.CAFE).model_copy(update={"name": TURNED, "description": f"desc {TURNED}"})
    hit = SearchHit(community=crafted, score=1.0, matched=["name"], snippet=TURNED)
    found = SearchResponse(query=SearchQuery(q="plural"), total=1, offset=0, limit=10, notes=[], hits=[hit])
    for doc in (notebook.show_community(crafted, sections=["overview"]), notebook.show_search(found)):
        if ipython:
            assert isinstance(doc, shown.Markdown)
        text = doc.data if ipython else doc
        assert isinstance(text, str)
        for raw in ("\u202e", "\u2066", "\u2069", "\x1b", "\x07", "\x9d"):
            assert raw not in text, (raw, text)
        assert "Plural ⟨U+202E⟩gnirts ⟨U+2066⟩x⟨U+2069⟩ ⟨U+001B⟩" in text


# --------------------------------------------------------------------------- mirror, export, download


def test_mirror_fetches_what_is_missing_and_says_so(nc, release, capsys):
    report = notebook.mirror(MirrorRequest(ids=[fr.BIG, fr.CAPITALS]), nc=nc)
    out = capsys.readouterr().out
    assert report.fetched == 2 and report.failed == 0
    assert nc.is_mirrored(fr.BIG) and nc.is_mirrored(fr.CAPITALS)
    assert "Goodfire" in out and "2 zu laden" in out and "2 geladen" in out
    assert "NC_MAX_MIRROR_COMMUNITIES" not in out  # well within the per-job limit of the page, API and MCP
    assert release.count(f"communities/{fr.BIG}.json") == 1

    again = notebook.mirror(MirrorRequest(ids=[fr.BIG]), nc=nc)  # nothing left to fetch
    assert again.fetched == 0 and release.count(f"communities/{fr.BIG}.json") == 1


def test_mirror_above_the_jobs_limit_is_the_users_decision(settings, router, release, capsys):
    with Communities(settings.with_overrides(max_mirror_communities=3)) as nc:
        report = notebook.mirror(MirrorRequest(all=True), nc=nc)  # like the command line: not refused
    out = " ".join(capsys.readouterr().out.split())
    assert report.fetched == len(fr.PUBLISHED)
    assert (
        "More than 3 communities: the page, the API and MCP refuse such a job (NC_MAX_MIRROR_COMMUNITIES)"
        in out
    )
    assert "a full mirror needs Goodfire's consent" in out and "Goodfires Zustimmung" in out


def test_mirror_offline_fetches_nothing(nc, settings, release, capsys):
    nc.catalog  # noqa: B018 - loads index.json while online
    with Communities(settings.with_overrides(offline=True)) as offline:
        report = notebook.mirror(MirrorRequest(ids=[fr.CAPITALS]), nc=offline)
    assert report.requested == 1 and report.fetched == 0
    assert "Offline" in capsys.readouterr().out
    assert release.count(f"communities/{fr.CAPITALS}.json") == 0


def test_mirror_on_a_read_only_mount_fetches_nothing(nc, settings, release, monkeypatch, capsys):
    # Before: a mirror the runtime may not write was downloaded into anyway, and every file failed to be kept.
    nc.catalog  # noqa: B018 - loads index.json
    nc.close()
    prepare = upstream.Store._prepare

    def read_only_disk(db: sqlite3.Connection) -> None:  # what SQLite says on a read-only mount
        if db.execute("PRAGMA database_list").fetchone()[2]:
            raise sqlite3.OperationalError("attempt to write a readonly database")
        prepare(db)

    monkeypatch.setattr(upstream.Store, "_prepare", staticmethod(read_only_disk))
    with Communities(settings) as read_only:
        report = notebook.mirror(MirrorRequest(ids=[fr.CAPITALS]), nc=read_only)
    assert report.requested == 1 and report.fetched == 0
    assert "read-only: nothing fetched" in capsys.readouterr().out
    assert release.count(f"communities/{fr.CAPITALS}.json") == 0


def test_mirror_can_be_stopped(nc, monkeypatch, capsys):
    def interrupted(plan, on_progress=None, **kwargs):
        on_progress(MirrorReport(requested=2, fetched=1), None)
        raise KeyboardInterrupt

    monkeypatch.setattr(nc, "mirror", interrupted)
    report = notebook.mirror(MirrorRequest(ids=[fr.BIG, fr.CAPITALS]), nc=nc)
    assert report.cancelled and report.fetched == 1
    assert "Angehalten" in capsys.readouterr().out


def test_mirror_by_a_query_says_what_its_hits_cover(nc, release, capsys):
    # Before: mirror() printed its estimate alone.  On a partial mirror the plan of a neuron filter ("0 zu laden ·
    # to fetch") looked complete although the filter saw only the mirrored communities, and a random order did not
    # name its seed, while the command line, REST and MCP say both.
    nc.mirror(MirrorRequest(ids=[fr.BIG]))
    notebook.mirror(MirrorRequest(query="L1:77"), nc=nc)
    lines = capsys.readouterr().out.splitlines()
    assert "· 0 zu laden · to fetch" in lines[0]
    assert lines[1].startswith(
        "Hinweis · note: neuron filters cover only the 1 of 14 communities whose detail files are mirrored"
    )
    report = notebook.mirror(MirrorRequest(query="sort:random", top=2), nc=nc)
    seed = re.search(r"\nHinweis · note: random order, seed (\d+);", capsys.readouterr().out)
    assert seed is not None and report.failed == 0
    again = nc.plan_mirror(MirrorRequest(query=f"sort:random seed:{seed.group(1)}", top=2))
    assert again.estimate()["files_to_fetch"] == 0  # the seed it named repeats what it mirrored


def test_mirror_names_the_ids_that_are_no_community_of_the_release(nc, release, capsys):
    # Before: they were left out without a word (REST, MCP and the command line name them): a typo such as 30101
    # for 300101 read as mirrored.
    report = notebook.mirror(MirrorRequest(ids=[fr.BIG, "30101", "999999"]), nc=nc, progress=False)
    lines = capsys.readouterr().out.splitlines()
    assert report.fetched == 1 and lines[0].startswith("1 Communities · ")
    assert lines[1] == "Hinweis · note: not in this release: 30101, 999999 (no such community)"
    notebook.mirror(MirrorRequest(ids=[str(900_000 + i) for i in range(25)]), nc=nc)
    assert "900019 and 5 more (no such community)" in capsys.readouterr().out
    notebook.mirror(MirrorRequest(ids=[fr.BIG]), nc=nc)
    assert "not in this release" not in capsys.readouterr().out


def test_export_csv_ndjson_and_markdown(mirrored, tmp_path):
    every = notebook.export("", tmp_path / "all.csv", nc=mirrored)
    assert every == (tmp_path / "all.csv", len(fr.COMMUNITIES))
    with open(every.path, encoding="utf-8", newline="") as fh:
        table = list(csv.DictReader(fh))
    assert len(table) == len(fr.COMMUNITIES) and {r["id"] for r in table} == {c.id for c in fr.COMMUNITIES}

    plural = notebook.export("collective nouns", tmp_path / "p.jsonl", details=True, prompts=1, nc=mirrored)
    records = [json.loads(line) for line in plural.path.read_text("utf-8").splitlines()]
    assert plural.count == len(records) == 2
    assert all(r["neurons"] and len(r["prompts"]) <= 1 for r in records)

    md = notebook.export("class:topic", tmp_path / "topics.md", details=True, nc=mirrored)
    text = md.path.read_text("utf-8")
    assert text.startswith("# Neuron communities export") and "Café" in text
    assert not list(tmp_path.glob("*.part"))
    # a hit found through a neuron outside its main span names the whole community, as show_search does
    by_neuron = notebook.export("L12:50", tmp_path / "n.md", nc=mirrored).path.read_text("utf-8")
    assert "L0–L3 (main span; whole community: 12 neurons · L0–L12)" in by_neuron


def test_export_csv_keeps_spreadsheets_from_computing_labels(nc, release, tmp_path):
    index = fr.index()
    index["communities"][1]["name"] = '=HYPERLINK("https://evil.example","agreement")'
    index["communities"][1]["example"]["next"] = "-three"
    release.put("index.json", index)
    out = notebook.export("agreement", tmp_path / "a.csv", nc=nc)
    with open(out.path, encoding="utf-8", newline="") as fh:
        (row,) = [r for r in csv.DictReader(fh) if r["id"] == fr.BIG]
    assert row["name"].startswith("'=HYPERLINK(") and row["example_next"] == "'-three"
    plain = notebook.export("agreement", tmp_path / "a.ndjson", nc=nc)
    (record,) = [r for r in map(json.loads, plain.path.read_text("utf-8").splitlines()) if r["id"] == fr.BIG]
    assert record["name"].startswith("=HYPERLINK(") and record["example"]["next"] == "-three"


def test_export_needs_no_download(nc, release, tmp_path):
    out = notebook.export("collective nouns", tmp_path / "p.ndjson", details=True, nc=nc)
    assert out.count == 2
    assert all(release.count(f"communities/{cid}.json") == 0 for cid in fr.PUBLISHED)


def test_export_mistakes_leave_no_file(mirrored, tmp_path):
    out = tmp_path / "exports"
    with pytest.raises(ValueError, match="format"):
        notebook.export("", out / "x.xlsx", nc=mirrored)
    with pytest.raises(ValueError, match="gamma"):  # a bad query fails before the file is created
        notebook.export("gamma:lots", out / "bad.csv", nc=mirrored)
    assert not out.exists()


def test_download_outside_colab_names_the_file(tmp_path, capsys, no_colab):
    f = tmp_path / "x.csv"
    f.write_text("id\n", "utf-8")
    notebook.download(f)
    assert str(f.resolve()) in capsys.readouterr().out
    with pytest.raises(FileNotFoundError):
        notebook.download(tmp_path / "missing.csv")


def test_download_in_colab_sends_the_file(tmp_path, fake_colab):
    f = tmp_path / "x.csv"
    f.write_text("id\n", "utf-8")
    notebook.download(f)
    assert fake_colab.downloads == [str(f)]


# --------------------------------------------------------------------------- MCP


def test_mcp_info_without_a_server(capsys, no_colab):
    info = notebook.mcp_info()
    assert info["http"] is None and info["browser"] is None and info["reachable_from_outside"] is False
    assert info["stdio"] == {"command": "communities", "args": ["mcp"]}
    assert info["client_config"] == {"mcpServers": {"neuron-communities": info["stdio"]}}
    assert notebook.INSTALL_SPEC in info["install"]
    out = capsys.readouterr().out
    assert "notebook.start()" in out and "communities mcp" in out and "Tunnel" not in out


def test_mcp_info_in_colab_explains_why_outside_cannot_reach_it(nc, launch, fake_colab, capsys):
    server = launch(nc, api_keys=("k",))
    info = notebook.mcp_info(server)
    assert info["http"] == f"http://127.0.0.1:{server.port}/mcp" and info["browser"] == server.url + "mcp"
    assert info["api_key_header"] == "X-API-Key"
    out = capsys.readouterr().out
    assert "Tunnel" in out and "NC_API_KEYS" in out and info["http"] in out
    assert notebook.mcp_info(show=False)["http"] == info["http"]  # the running server by default


def test_mcp_tools_and_calls_reach_the_running_server(mirrored, launch):
    pytest.importorskip("mcp")
    launch(mirrored)
    assert {"search_communities", "get_community", "communities_for_neuron"} <= set(notebook.mcp_tools())
    found = notebook.mcp_call("search_communities", query="collective nouns", limit=5)
    assert found["total"] == 2
    doc = notebook.mcp_call("get_community", {"id": fr.BIG})
    assert isinstance(doc, str) and fr.DUPLICATE_NAME in doc
    with pytest.raises(RuntimeError):
        notebook.mcp_call("get_community", id="999999")


def test_mcp_calls_carry_the_key(nc, launch):
    pytest.importorskip("mcp")
    server = launch(nc, api_keys=("s3cret",))
    assert "search_communities" in notebook.mcp_tools(server)
    with local(server) as http:
        body = {"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}}
        assert http.post("mcp", json=body, headers=notebook._MCP_HEADERS).status_code == 401


def test_settings_that_list_names_take_text_as_a_list_not_as_letters(nc, launch):
    # Before: start(nc, api_keys="k-secret-1") kept the text, and the gate took each of its letters for a key:
    # "k" (or "-") let a caller in.  Hosts and origins given as text were letters too.
    server = launch(
        nc,
        api_keys="k-secret-1",
        allowed_hosts="communities.internal",
        cors_origins="https://app.example, https://b.example",
    )
    settings = server.nc.settings
    assert settings.api_keys == ("k-secret-1",) and settings.allowed_hosts == ("communities.internal",)
    assert settings.cors_origins == ("https://app.example", "https://b.example")
    with local(server) as http:
        for key in ("k", "-", "1", "k-secret"):
            assert http.get("api/v1/info", headers={"X-API-Key": key}).status_code == 401, key
        assert http.get("api/v1/info", headers={"X-API-Key": "k-secret-1"}).status_code == 200
        named = {"X-API-Key": "k-secret-1", "host": "communities.internal"}
        assert http.get("api/v1/info", headers=named).status_code == 200
        assert http.get("api/v1/info", headers={**named, "host": "c"}).status_code == 421
        preflight = {"Origin": "https://app.example", "Access-Control-Request-Method": "POST"}
        allowed = http.options("api/v1/search", headers=preflight)
        assert allowed.headers.get("access-control-allow-origin") == "https://app.example"
        other = http.options("api/v1/search", headers={**preflight, "Origin": "h"})
        assert "access-control-allow-origin" not in other.headers


def test_mcp_needs_a_running_server():
    with pytest.raises(RuntimeError, match="no server is running"):
        notebook.mcp_tools()


def test_mcp_missing_endpoint_is_explained(nc, launch, monkeypatch):
    monkeypatch.setitem(sys.modules, "nc_interface.mcp_server", None)  # as without the optional mcp package
    launch(nc)
    with pytest.raises(RuntimeError, match="no MCP endpoint"):
        notebook.mcp_tools()


# --------------------------------------------------------------------------- the Colab notebook


def notebook_json() -> dict:
    return json.loads(NOTEBOOK.read_text("utf-8"))


def cell_text(cell: dict) -> str:
    source = cell["source"]
    return source if isinstance(source, str) else "".join(source)


def test_the_colab_notebook_is_clean():
    nb = notebook_json()
    assert nb["nbformat"] == 4 and nb["nbformat_minor"] >= 5
    assert nb["metadata"]["kernelspec"]["name"] == "python3"
    ids = [cell["id"] for cell in nb["cells"]]
    assert len(set(ids)) == len(ids) and all(re.fullmatch(r"[A-Za-z0-9_-]{1,64}", i) for i in ids)
    for cell in nb["cells"]:
        assert cell["cell_type"] in ("markdown", "code") and isinstance(cell["metadata"], dict)
        if cell["cell_type"] == "code":
            assert cell["outputs"] == [] and cell["execution_count"] is None, cell["id"]
        else:
            assert "outputs" not in cell and "execution_count" not in cell
    text = NOTEBOOK.read_text("utf-8")
    assert not re.search(r"gh[pousr]_[A-Za-z0-9]{20,}|github_pat_", text)  # no token ever


def test_the_colab_notebook_installs_this_package():
    nb = notebook_json()
    first = cell_text(nb["cells"][0])
    assert COLAB_LINK in first and "colab-badge.svg" in first
    code = "\n".join(cell_text(c) for c in nb["cells"] if c["cell_type"] == "code")
    assert notebook.INSTALL_SPEC in code and FALLBACK_SPEC in code
    assert "GIT_CONFIG_VALUE_0" in code and "http.https://github.com/.extraheader" in code
    assert "importlib.invalidate_caches()" in code and "returncode" in code


def test_the_colab_notebook_code_matches_the_package():
    nb = notebook_json()
    code = [cell_text(c) for c in nb["cells"] if c["cell_type"] == "code"]
    for source in code:  # shell lines (!communities ...) are IPython syntax, everything else must parse
        ast.parse("\n".join(line for line in source.splitlines() if not line.lstrip().startswith(("!", "%"))))
    joined = "\n".join(code)
    used = set(re.findall(r"\bnotebook\.([A-Za-z_]+)", joined))
    assert used and all(hasattr(notebook, name) for name in used), used - set(dir(notebook))
    methods = set(re.findall(r"\bnc\.([A-Za-z_]+)\(", joined))
    assert methods and all(hasattr(Communities, name) for name in methods), methods
    imported = set(re.findall(r"from nc_interface import (\w+)", joined))
    import nc_interface

    assert all(hasattr(nc_interface, name) for name in imported), imported
    # The install cell checks exactly these names on the package it installed (see run_install_cell).
    assert install_needs() == used


def install_cell() -> str:
    return cell_text(next(c for c in notebook_json()["cells"] if c["id"] == "install"))


def install_needs() -> set[str]:
    tree = ast.parse(install_cell())
    found = [n.value for n in tree.body if isinstance(n, ast.Assign) and n.targets[0].id == "NEEDS"]
    return set(ast.literal_eval(found[0]))


def run_install_cell(
    monkeypatch,
    installed: str | None,
    lacks: dict[str, list[str]],
    broken: frozenset[str] = frozenset(),
    unimportable: dict[str, str] | None = None,
    done: list[str] | None = None,
) -> list[str]:
    """Run the install cell against a fake pip; ``lacks`` maps an installed revision to the names it lacks,
    ``broken`` names the refs that pip cannot install (a deleted branch, no access), ``unimportable`` maps a
    revision to the error its import ends with.

    Returns what was done, in order: ``probe <revision>``, ``install <ref>``, ``uninstall`` (also in ``done``,
    for a cell that raises).
    """
    state = {"installed": installed}
    done = [] if done is None else done

    def run(args, **kwargs):
        if args[1] == "-c":  # the probe in a fresh process: which of NEEDS the package lacks
            done.append(f"probe {state['installed']}")
            assert args[3] == str(notebook.NOTEBOOK_API) and set(args[4:]) == install_needs()
            if state["installed"] is None:
                return subprocess.CompletedProcess(args, 1, "", "ModuleNotFoundError: nc_interface")
            error = (unimportable or {}).get(state["installed"])
            if error:
                return subprocess.CompletedProcess(
                    args, 1, "", f"Traceback (most recent call last):\n  ...\n{error}\n"
                )
            return subprocess.CompletedProcess(
                args, 0, " ".join(lacks.get(state["installed"], [])) + "\n", ""
            )
        if "uninstall" in args:
            done.append("uninstall")
            state["installed"] = None
            return subprocess.CompletedProcess(args, 0, "", "")
        ref = re.search(r"\.git@([^#]+)#", args[-1]).group(1)
        done.append(f"install {ref}")
        if ref in broken:
            return subprocess.CompletedProcess(
                args, 1, "", f"ERROR: Failed to build when running git checkout -q {ref}\n"
            )
        if state["installed"] is None:  # pip installs only into an empty place (same version number)
            state["installed"] = ref
        return subprocess.CompletedProcess(
            args, 0, "Successfully installed neuron-communities-interface-0.1\n", ""
        )

    fake = types.ModuleType("subprocess")
    fake.run, fake.CompletedProcess = run, subprocess.CompletedProcess
    monkeypatch.setitem(sys.modules, "subprocess", fake)
    monkeypatch.setitem(sys.modules, "google.colab", None)  # no Colab secret: no token
    real_find_spec = importlib.util.find_spec
    monkeypatch.setattr(
        importlib.util,
        "find_spec",
        lambda name, *a: (
            (object() if state["installed"] else None) if name == "nc_interface" else real_find_spec(name, *a)
        ),
    )
    exec(compile(install_cell(), "install-cell", "exec"), {"__name__": "__main__"})
    return done


BRANCH = "claude/blissful-goldberg-f7pcmc"


def test_the_install_cell_takes_the_branch_when_main_lacks_what_the_notebook_uses(monkeypatch, capsys):
    # Before the merge: main's package has no notebook.status, so the branch of this notebook is installed.
    done = run_install_cell(monkeypatch, None, {"main": ["status"]})
    assert done == ["install main", "probe main", "uninstall", f"install {BRANCH}", f"probe {BRANCH}"]
    out = capsys.readouterr().out
    assert "too old for this notebook, lacks: status" in out and "Successfully installed" in out
    # An older package of this runtime goes first (pip alone would keep it: same version), then main is probed.
    done = run_install_cell(monkeypatch, "old", {"old": ["status"], "main": ["status"]})
    assert done == [
        "probe old",
        "uninstall",
        "install main",
        "probe main",
        "uninstall",
        f"install {BRANCH}",
        f"probe {BRANCH}",
    ]


def test_an_old_package_of_the_runtime_gives_way_to_main_after_the_merge(monkeypatch, capsys):
    # Before: main's install was a no-op (same version number), the old package's probe sent the cell on to the
    # deleted branch, and it ended uninstalled, with a hint about private repositories.
    done = run_install_cell(monkeypatch, "old", {"old": ["status"]}, broken=frozenset({BRANCH}))
    assert done == ["probe old", "uninstall", "install main", "probe main"]
    out = capsys.readouterr().out
    assert "Successfully installed" in out and "GITHUB_TOKEN" not in out
    # this process imported nc_interface already: the cell says to restart (before: never for the package)
    assert "replaced while in use: nc_interface" in out and "restart the session" in out


def test_the_install_cell_keeps_to_main_when_it_has_everything(monkeypatch, capsys):
    assert run_install_cell(monkeypatch, None, {}) == ["install main", "probe main"]
    assert run_install_cell(monkeypatch, "main", {}) == ["probe main"]
    assert "Schon installiert · already installed" in capsys.readouterr().out


def test_a_failed_install_says_why(monkeypatch, capsys):
    # installed, but too old everywhere: no word about tokens (nothing failed to download)
    with pytest.raises(RuntimeError, match="Installation fehlgeschlagen") as too_old:
        run_install_cell(monkeypatch, None, {"main": ["status"], BRANCH: ["status"]})
    assert "main: ohne · lacks nc_interface.notebook.status" in str(too_old.value)
    assert "GITHUB_TOKEN" not in str(too_old.value)
    # pip or git failed: perhaps a private repository
    with pytest.raises(RuntimeError, match="GITHUB_TOKEN") as unreachable:
        run_install_cell(monkeypatch, None, {}, broken=frozenset({"main", BRANCH}))
    assert f"{BRANCH}: pip/git fehlgeschlagen" in str(unreachable.value)
    assert f"git checkout -q {BRANCH}" in capsys.readouterr().out


def install_probe() -> str:
    """The script the install cell runs in a fresh process to probe the package it installed."""
    tree = ast.parse(install_cell())
    missing = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "missing")
    probe = next(n for n in ast.walk(missing) if isinstance(n, ast.Assign) and n.targets[0].id == "probe")
    return ast.literal_eval(probe.value)


def test_the_install_cell_requires_the_behaviour_the_notebook_relies_on(tmp_path):
    # Before: the probe checked names only; main's package had them all before this notebook's branch was
    # merged, so the cell kept it, and its tables and views behaved otherwise than the notebook says.
    tree = ast.parse(install_cell())
    api = next(n.value for n in tree.body if isinstance(n, ast.Assign) and n.targets[0].id == "API")
    assert ast.literal_eval(api) == notebook.NOTEBOOK_API  # raised together with the package's number
    args = [sys.executable, "-c", install_probe(), str(notebook.NOTEBOOK_API), *sorted(install_needs())]
    assert subprocess.run(args, capture_output=True, text=True, check=True).stdout.split() == []
    old = tmp_path / "old" / "nc_interface"  # every name, but from before the marker
    old.mkdir(parents=True)
    (old / "__init__.py").write_text("")
    (old / "notebook.py").write_text("".join(f"{name} = None\n" for name in install_needs()))
    env = {**os.environ, "PYTHONPATH": str(old.parent)}
    lacking = subprocess.run(args, capture_output=True, text=True, check=True, env=env).stdout.split()
    assert lacking == [f"NOTEBOOK_API>={notebook.NOTEBOOK_API}"]


def test_a_package_that_installs_but_does_not_import_says_why(monkeypatch, capsys):
    # Before: any failure of the probe read as "too old, lacks: nc_interface": the package just installed was
    # uninstalled, the branch tried next, and the error ended with a hint about private repositories; the
    # ImportError itself was never shown.
    error = "ImportError: cannot import name 'TypeAdapter' from 'pydantic'"
    done: list[str] = []
    with pytest.raises(RuntimeError) as raised:
        run_install_cell(monkeypatch, None, {}, unimportable={"main": error}, done=done)
    said = str(raised.value)
    assert f"installed, but `from nc_interface import notebook` fails: {error}" in said
    assert "GITHUB_TOKEN" not in said and "lacks" not in said
    assert error in capsys.readouterr().out
    assert done == ["install main", "probe main"]  # kept installed; no other version tried (none would help)


def test_the_colab_notebook_states_the_rules_and_the_examples():
    cells = {c["id"]: cell_text(c) for c in notebook_json()["cells"]}
    mirror = " ".join(cells["mirror-md"].split())
    limit = Settings().max_mirror_communities
    assert f"höchstens {limit} Communities (`NC_MAX_MIRROR_COMMUNITIES`)" in mirror
    assert f"at most {limit} communities (`NC_MAX_MIRROR_COMMUNITIES`)" in mirror
    assert "Goodfires Zustimmung" in mirror and "needs Goodfire's consent" in mirror
    assert 'nc.neuron("L2:1857")' in cells["neuron"]  # a neuron of 228121; L2:4786 only as the hub
    assert all("hub" in line.lower() for line in cells["neuron"].splitlines() if "L2:4786" in line)
    assert "Apostroph" in cells["export-md"] and "leading apostrophe" in cells["export-md"]
    # A local release: opened with local=DIR, named by status(); restore, mirror and backup do not apply.
    start = " ".join(cells["start-md"].split())
    assert 'notebook.open_communities(local="/content/…/release")' in start
    assert "Die Schritte 3, 6 und 9 entfallen" in start and "`notebook.status(nc)`" in start
    # Its examples name Goodfire's ids; shell commands read the same release as the cells.
    assert "Die Beispiele der Schritte 5, 7 und 8 nennen Goodfires Ids und Klassen" in start
    assert "(`!communities …`) liest dann ebenfalls die eigene Welt" in start
    assert "dasselbe Release und denselben Spiegel" in " ".join(cells["cli-md"].split())
    install = " ".join(cells["install-md"].split())
    assert "noch nicht enthält" not in install and "noch kein interface/" not in cells["install"]
    steps = [cells[i].split(".")[0] for i in ("drive-md", "mirror-md", "backup-md")]
    assert steps == ["## 3", "## 6", "## 9"]
    assert "notebook.status(nc)" in cells["start"] and "open_communities(local=" in cells["start"]


def test_the_drive_cell_takes_what_it_can_and_keeps_drive_for_the_backup(
    mirrored, tmp_path, monkeypatch, capsys
):
    # Before: one `except Exception` around the mount and every restore: a damaged archive read as "Google Drive
    # nicht verfügbar" and switched USE_DRIVE off, so step 9 skipped the backup that would have replaced it.
    drive_dir = tmp_path / "MyDrive"
    good = notebook.backup(drive_dir / "neuron-communities-a.tar", nc=mirrored)
    damaged = drive_dir / "neuron-communities-b.tar"
    damaged.write_bytes(good.read_bytes()[: good.stat().st_size // 2])
    mounted: list[str] = []
    drive = types.ModuleType("google.colab.drive")
    drive.mount = mounted.append
    colab = types.ModuleType("google.colab")
    colab.drive = drive
    monkeypatch.setitem(sys.modules, "google.colab", colab)
    monkeypatch.setitem(sys.modules, "google.colab.drive", drive)
    monkeypatch.setenv("NC_DATA_DIR", str(tmp_path / "session"))  # the session disk: an empty mirror
    code = compile(
        cell_text(next(c for c in notebook_json()["cells"] if c["id"] == "drive")), "drive", "exec"
    )
    cell = {"USE_DRIVE": True, "DRIVE_DIR": str(drive_dir), "notebook": notebook}
    exec(code, cell)  # noqa: S102 - the notebook's own cell
    out = capsys.readouterr().out
    assert cell["USE_DRIVE"] is True and mounted == ["/content/drive"]  # step 9 still writes a fresh archive
    assert f"{good} -> {len(fr.PUBLISHED) + 1} Dateien übernommen · files taken over" in out
    assert (
        f"{damaged} -> 0 Dateien übernommen, Rest beschädigt · files taken over, the rest is damaged: ReadError: "
        in out
    )
    assert "nicht verfügbar" not in out

    # Drive itself not there: that switches it off.
    def unavailable(where: str) -> None:
        raise OSError("mount failed")

    drive.mount = unavailable
    cell = {"USE_DRIVE": True, "DRIVE_DIR": str(drive_dir), "notebook": notebook}
    exec(code, cell)  # noqa: S102
    assert cell["USE_DRIVE"] is False
    assert capsys.readouterr().out == "Google Drive nicht verfügbar · not available: mount failed\n"


def test_the_drive_cell_says_what_it_took_before_a_read_only_release(mirrored, tmp_path, monkeypatch, capsys):
    # Before: restore() said "nothing can be restored" after it had taken the files of the first release, and
    # the cell printed "nicht übernommen · not restored" for an archive whose files were in the mirror.
    from nc_interface import upstream

    other = "2026-01-01-aaaaaaa"
    drive_dir = tmp_path / "MyDrive"
    drive_dir.mkdir()
    archive = drive_dir / "neuron-communities-both.tar"
    write_tar(archive, {f"{other}/files/communities/1.json.gz": gz({"id": "1"})})
    notebook.backup(archive, nc=mirrored)  # this release's files, then the other's carried over
    session = tmp_path / "session"
    access = upstream.os.access

    def read_only(path, mode, *args, **kwargs):
        if mode & os.W_OK and Path(path).is_relative_to(session / other):
            return False
        return access(path, mode, *args, **kwargs)

    monkeypatch.setattr(upstream.os, "access", read_only)
    drive = types.ModuleType("google.colab.drive")
    drive.mount = lambda where: None
    colab = types.ModuleType("google.colab")
    colab.drive = drive
    monkeypatch.setitem(sys.modules, "google.colab", colab)
    monkeypatch.setitem(sys.modules, "google.colab.drive", drive)
    monkeypatch.setenv("NC_DATA_DIR", str(session))
    cell = {"USE_DRIVE": True, "DRIVE_DIR": str(drive_dir), "notebook": notebook}
    code = cell_text(next(c for c in notebook_json()["cells"] if c["id"] == "drive"))
    exec(compile(code, "drive", "exec"), cell)  # noqa: S102 - the notebook's own cell
    assert capsys.readouterr().out == (
        f"{archive} -> {len(fr.PUBLISHED) + 1} Dateien übernommen; schreibgeschützt, nicht übernommen · files "
        f"taken over; read-only, not restored: {other}\n"
    )
    assert cell["USE_DRIVE"] is True


def test_a_drive_that_fails_once_loses_no_file_of_the_backup(mirrored, tmp_path, monkeypatch, capsys):
    # Before: when step 3 could not read a good archive (an I/O error of the Drive mount, which happens now and
    # then), it said "nicht übernommen" and left USE_DRIVE on; step 9 then replaced the archive with one of the
    # session's mirror alone (here: nothing), and every file the earlier sessions had saved was gone.
    drive_dir = tmp_path / "MyDrive"
    good = notebook.backup(drive_dir, nc=mirrored)
    saved = archive_names(good)
    mirrored.close()
    unmounted: list[bool] = []
    drive = types.ModuleType("google.colab.drive")
    drive.mount, drive.flush_and_unmount = (lambda where: None), (lambda: unmounted.append(True))
    colab = types.ModuleType("google.colab")
    colab.drive = drive
    monkeypatch.setitem(sys.modules, "google.colab", colab)
    monkeypatch.setitem(sys.modules, "google.colab.drive", drive)
    for key, value in {
        "NC_DATA_DIR": tmp_path / "session",
        "NC_RELEASE_URL": fr.RELEASE_URL,
        "NC_OFFLINE": 1,
    }.items():
        monkeypatch.setenv(key, str(value))  # a new session: an empty mirror of the same release
    real_copy, failed = shutil.copyfile, []

    def flaky(src, dst, *args, **kwargs):  # reading from Drive fails: once, then for ever
        if Path(src).parent == drive_dir and (not failed or unreadable):
            failed.append(src)
            raise OSError(errno.EIO, "Input/output error")
        return real_copy(src, dst, *args, **kwargs)

    unreadable = False
    monkeypatch.setattr(shutil, "copyfile", flaky)  # restore() copies the archive with shutil.copyfile
    _reads_fail(monkeypatch, lambda path: path.parent == drive_dir and unreadable)  # backup() reads it itself
    cells = {c["id"]: cell_text(c) for c in notebook_json()["cells"]}
    ns = {"USE_DRIVE": True, "DRIVE_DIR": str(drive_dir), "notebook": notebook}
    exec(compile(cells["drive"], "drive", "exec"), ns)  # noqa: S102 - the notebook's own cell
    out = capsys.readouterr().out
    assert ns["USE_DRIVE"] is True and list(map(str, failed)) == [str(good)]
    assert f"{good} nicht übernommen · not restored: OSError: [Errno 5] Input/output error" in out
    exec(compile(cells["backup"], "backup", "exec"), ns)  # noqa: S102
    assert archive_names(good) == saved and unmounted == [True]
    assert "Gesichert, Drive getrennt · saved, Drive unmounted" in capsys.readouterr().out
    # Drive cannot be read in step 9 either: the archive stays as it is, and the cell says so.
    before = good.read_bytes()
    unreadable = True
    notebook._nc.close()
    notebook._nc = None
    shutil.rmtree(tmp_path / "session")
    exec(compile(cells["backup"], "backup", "exec"), ns)  # noqa: S102
    out = capsys.readouterr().out
    unreadable = False
    assert good.read_bytes() == before and unmounted == [True, True]
    assert out.startswith(f"Nicht gesichert · not saved: [Errno 5] the archive {good} could not be read")
    assert out.endswith("Drive getrennt · Drive unmounted\n")


def test_the_code_the_notebooks_texts_name_runs(nc):
    # Before: the start text named `nc.search("").hits[0].id` for a community of one's own world; a SearchHit
    # has no id (it is hit.community.id), so the hint raised AttributeError.
    spans = [
        span
        for cell in notebook_json()["cells"]
        if cell["cell_type"] == "markdown"
        for span in re.findall(r"`(nc\.[^`\n]+)`", cell_text(cell))
        if "…" not in span and "..." not in span
    ]
    assert 'nc.search("").hits[0].community.id' in spans
    for span in spans:
        value = eval(compile(span, "<markdown>", "eval"), {"nc": nc, "notebook": notebook})  # noqa: S307
        assert value is not None, span


def test_the_colab_notebook_passes_nbformat_validation():
    nbformat = pytest.importorskip("nbformat")
    nbformat.validate(nbformat.reads(NOTEBOOK.read_text("utf-8"), as_version=4))
