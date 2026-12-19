"""The interface inside a notebook: Google Colab or a local Jupyter.

::

    from nc_interface import notebook

    nc = notebook.open_communities()           # the notebook's Communities (settings from NC_* variables)
    notebook.status(nc)                        # which release: Goodfire's, or a local one (local=DIR)
    server = notebook.start(nc)                # web page, REST API and MCP endpoint in the background
    notebook.table(nc.search("plural class:grammar"))
    notebook.show_community("228121")
    notebook.mcp_info()                        # how chatbots and agents reach the MCP endpoint
    notebook.backup("/content/drive/MyDrive/neuron-communities")
    server.stop()

The server runs in a thread of the notebook's own Python process, so the page
and the Python cells share one :class:`~nc_interface.service.Communities` (one
mirror, one search index, one set of mirror jobs).

Where the page appears:

* **Colab**: inside the cell output, through Colab's port proxy (an iframe; copying,
  printing, downloads and links work there), plus a link that opens it in a tab of
  its own.  Colab's proxy lets only the signed-in notebook user in, and only while
  the notebook is open; the address changes with every runtime.
* **Jupyter** on your own computer: an iframe of ``http://127.0.0.1:<port>/`` plus a
  link.  On a remote Jupyter server, pass the address under which your browser
  reaches that port (``start(public_url=...)``, e.g. a jupyter-server-proxy path).
* **Plain Python**: the address is printed.

Host names: the server normally answers only to ``localhost`` - that protects a
server on your own computer from web pages that point a domain of theirs at it
(DNS rebinding).  In Colab the server runs on Google's machine, is reached only
through that authenticated proxy, and sees an internal Google host name
(``....colab-user-runtimes.internal``), so the protection does not apply there and
every host name is accepted.

The server always listens on 127.0.0.1 only: agents running in the same runtime
reach the MCP endpoint at ``http://127.0.0.1:<port>/mcp``; nothing outside does.

A local release (built with ``communities local build`` from a run of the
pipeline) is served instead of Goodfire's with ``open_communities(local=DIR)`` or
``start(local=DIR)`` (or ``NC_LOCAL_RELEASE=DIR``); it is read from that directory
and is complete, so :func:`mirror`, :func:`backup` and :func:`restore` refuse it
with one line: back it up by copying the directory.

Shell commands in the notebook (``!communities ...``) are processes of their own
that read the ``NC_*`` variables, so :func:`open_communities` and :func:`start`
hand them the release they serve: ``NC_LOCAL_RELEASE`` names a local release (and
is removed for Goodfire's), ``NC_RELEASE_URL`` a release URL given to them, and
``NC_DATA_DIR`` a ``data_dir`` given to them (in Colab also the session disk).

IPython and ``google.colab`` are imported only when needed, so this module also
imports in plain Python (and in the tests).
"""

from __future__ import annotations

import contextlib
import errno
import gzip
import html
import io
import json
import os
import shutil
import socket
import sys
import tarfile
import tempfile
import threading
import time
import zlib
from collections.abc import Iterable
from dataclasses import dataclass, field, fields, replace
from pathlib import Path
from typing import Any, NamedTuple

from .config import Settings, release_id
from .local import LOCAL_MIRROR_REFUSAL
from .mirror import MirrorReport
from .models import CommunitySummary
from .search import SearchHit, SearchQuery, SearchResponse
from .service import (
    BatchResult,
    Communities,
    CompareReport,
    MirrorRequest,
    Neighbour,
    NeuronReport,
    OverlapReport,
    SimilarHit,
)

__all__ = [
    "ARCHIVE_PREFIX",
    "COLAB_DATA_DIR",
    "DRIVE_DIR",
    "INSTALL_SPEC",
    "NOTEBOOK_API",
    "DamagedArchive",
    "Exported",
    "NotebookServer",
    "ReadOnlyRelease",
    "backup",
    "download",
    "export",
    "in_colab",
    "mcp_call",
    "mcp_info",
    "mcp_tools",
    "mirror",
    "open_communities",
    "restore",
    "rows",
    "settings_for_notebook",
    "show_community",
    "show_search",
    "start",
    "status",
    "stop",
    "table",
]

#: What the Colab notebook may rely on beyond the names it uses: raised whenever the notebook comes to need a
#: new behaviour of these helpers (its install cell requires at least its own number, so that it does not keep
#: an older package that has every name but behaves otherwise).  4: tables of a neuron, an overlap and a
#: neuron search name the main span and the whole community; tables and views show control characters as
#: escapes; a read-only mirror is said to be one.  5: :func:`backup` keeps what the archive it replaces holds
#: (one it cannot read for an I/O error stays as it is); :func:`restore` keeps what a damaged archive holds before
#: the damage and raises :class:`DamagedArchive`, which says how much it took.  6: :func:`backup` never puts a
#: damaged file of the mirror in place of the archive's good copy (an archive never shrinks); :func:`restore`
#: leaves out a release whose mirror is read-only, takes the others and says how much it took
#: (:class:`ReadOnlyRelease`); :func:`start` refuses a port it cannot use before the running server stops.
NOTEBOOK_API = 6
#: Where Colab keeps the mirror unless NC_DATA_DIR says otherwise (the local disk of the session).
COLAB_DATA_DIR = Path("/content/neuron-communities")
#: Folder on Google Drive (mounted at /content/drive) that the Colab notebook keeps its backup archive in.
DRIVE_DIR = Path("/content/drive/MyDrive/neuron-communities")
#: A backup archive is called ``neuron-communities-<release>.tar``.
ARCHIVE_PREFIX = "neuron-communities-"
#: The package with its MCP server, straight from GitHub (for your own computer).
INSTALL_SPEC = (
    "neuron-communities-interface[mcp] @ "
    "git+https://github.com/Erikiss/neuron-communities.git@main#subdirectory=interface"
)

#: Ports Colab's own services use inside the runtime (Node proxy, Jupyter, kernel manager, file shim).
_RESERVED_PORTS = frozenset({8080, 9000, 6000, 3453})
#: What a client of the MCP endpoint must accept (streamable HTTP; this server answers with JSON).
_MCP_HEADERS = {"Accept": "application/json, text/event-stream", "Content-Type": "application/json"}
#: Table columns of :func:`rows` (an empty table keeps them too).
_COLUMNS = ("id", "name", "class", "gamma", "neurons", "span", "prompts", "nec", "suff", "mirrored")
#: The same for a neuron or overlap report, which counts every neuron of a community: the main span's columns
#: say so, and all of the community follows (as on the command line and the web page).
_WHOLE_COLUMNS = (
    "id",
    "name",
    "class",
    "gamma",
    "span neurons",
    "main span",
    "all neurons",
    "all layers",
    "prompts",
    "nec",
    "suff",
    "mirrored",
)
#: Largest file :func:`restore` takes from an archive (compressed, and once unpacked).  The biggest
#: file of a release, index.json, is about 0.4 MB packed and 2 MB unpacked.
_MAX_MEMBER_BYTES = 64 * 1024 * 1024
#: What :func:`backup` and :func:`restore` say for a local release (its directory is the whole release).
LOCAL_BACKUP_REFUSAL = (
    "a local release is the directory you built: copy that directory instead (backup and restore keep "
    "a mirror of Goodfire's release)"
)
#: What an archive that is damaged (cut off, not a tar, a broken gzip stream) raises while it is read.  Any other
#: OSError (an I/O error of a Drive mount) says nothing about the archive: it may read well the next time.
_DAMAGED = (tarfile.TarError, EOFError, zlib.error, gzip.BadGzipFile)


class DamagedArchive(tarfile.ReadError):
    """:func:`restore` met a damaged archive: ``count`` files of it, those before the damage, were taken over."""

    def __init__(self, count: int, cause: BaseException) -> None:
        self.count = count
        super().__init__(
            f"{count:,} file{'' if count == 1 else 's'} taken over; the rest of the archive is damaged "
            f"({type(cause).__name__}: {cause})"
        )


class ReadOnlyRelease(PermissionError):
    """:func:`restore` took ``count`` files, but the mirror of another release of the archive (``releases``) is
    read-only for this process: the files of that release were not taken."""

    def __init__(self, count: int, releases: list[str], base: Path) -> None:
        self.count = count
        self.releases = list(releases)
        super().__init__(
            f"{count:,} file{'' if count == 1 else 's'} taken over; the mirror of "
            f"{'release' if len(releases) == 1 else 'releases'} {', '.join(releases)} in {base} is read-only: "
            f"{'its' if len(releases) == 1 else 'their'} files were not restored"
        )


# --------------------------------------------------------------------------- environment


def in_colab() -> bool:
    """True inside a Google Colab runtime."""
    if "google.colab" in sys.modules:
        return sys.modules["google.colab"] is not None
    try:
        import importlib.util

        return importlib.util.find_spec("google.colab") is not None
    except (ImportError, ValueError):
        return False


#: What this notebook put into the environment for shell commands (variable -> value).  A variable that still
#: holds that value is the notebook's own, not the user's: a later call may change or drop it.
_exported: dict[str, str] = {}
#: The user's own value of a variable this notebook replaced or removed (variable -> value): Goodfire's release
#: "as you set it up" is still the one the user's NC_RELEASE_URL named, and it goes back to them as theirs.
_users: dict[str, str] = {}


def _ours(key: str) -> bool:
    """The environment variable ``key`` holds what this notebook put there itself."""
    value = os.environ.get(key)
    return value is not None and _exported.get(key) == value


def settings_for_notebook(**overrides: Any) -> Settings:
    """Settings from the environment, with a data directory that suits the notebook host.

    In Colab the mirror lives on the session's own disk (:data:`COLAB_DATA_DIR`)
    unless ``NC_DATA_DIR`` names another place.  ``local=DIR`` (or
    ``local_release=DIR``) serves the local release in that directory, and
    ``release_url=URL`` Goodfire's release at that address.  ``local=None`` (or
    ``release_url=None``) is Goodfire's release as you set it up: the one your own
    ``NC_RELEASE_URL`` names (also after a call named another release or a local one,
    which replaced it for shell commands; it is handed back to them), else the current
    one (as without settings); a release an earlier call left in the environment for
    shell commands counts no more then.  The release a call names wins over the one in
    the environment; a call that names none keeps it.
    """
    if "local" in overrides:
        overrides["local_release"] = overrides.pop("local")
    local = str(overrides.get("local_release") or "").strip()
    url = str(overrides.get("release_url") or "").strip()
    if local and url:
        raise ValueError(
            "local= and release_url= name two releases, and one process serves one: give only one of them "
            "(local=None: Goodfire's release)"
        )
    named = bool({"local_release", "release_url"} & overrides.keys())
    settings = Settings.from_env(local_release=not named)
    goodfires = named and not local and not url  # local=None, release_url=None or "": Goodfire's release
    if goodfires:
        overrides.pop("release_url", None)  # "" too: which of Goodfire's releases is decided here
        if _ours("NC_RELEASE_URL") or not os.environ.get("NC_RELEASE_URL", "").strip():
            # Goodfire's release as set up: the release URL this notebook left in the environment for shell
            # commands gives way to the user's own that an earlier call replaced or removed, else the current one.
            own = _users.get("NC_RELEASE_URL", "").strip()
            settings = (
                settings.with_overrides(release_url=own) if own else replace(settings, release_url=None)
            )
    elif settings.release_url and local:  # a release URL of the environment gives way to a local release
        settings = replace(settings, release_url=None)
    if in_colab() and not os.environ.get("NC_DATA_DIR", "").strip():
        settings = settings.with_overrides(data_dir=COLAB_DATA_DIR)
    return settings.with_overrides(**overrides) if overrides else settings


# --------------------------------------------------------------------------- the shared service


@dataclass
class NotebookServer:
    """A running server; ``stop()`` ends it (it also ends with the notebook's Python process)."""

    nc: Communities
    port: int
    #: Where the page is: Colab's proxy address (valid for you while the notebook is open) or this machine.
    url: str
    height: int = 900
    _server: Any = field(repr=False, default=None)
    _thread: threading.Thread | None = field(repr=False, default=None)

    @property
    def local_url(self) -> str:
        """The address inside this runtime, for code and agents running next to the notebook."""
        return f"http://127.0.0.1:{self.port}/"

    @property
    def mcp_url(self) -> str:
        """The MCP endpoint inside this runtime (streamable HTTP)."""
        return self.local_url + "mcp"

    @property
    def running(self) -> bool:
        return bool(self._thread and self._thread.is_alive())

    def stop(self, timeout: float = 10.0) -> None:
        if self._server is not None:
            self._server.should_exit = True
        if self._thread is not None:
            self._thread.join(timeout)

    def show(self, height: int | None = None) -> None:
        """Show the page again (after reconnecting, or in another cell)."""
        _show(self.port, self.url, height or self.height)

    def _repr_html_(self) -> str:  # pragma: no cover - notebook display
        state = "läuft · running" if self.running else "gestoppt · stopped"
        url = html.escape(self.url)
        return (
            f"Neuron Communities Interface ({state}; {html.escape(_source_text(self.nc))}): "
            f'<a href="{url}" target="_blank" rel="noopener">{url}</a>'
        )


def _source_text(nc: Communities) -> str:
    """Which release ``nc`` serves, in German and English (known without loading the release)."""
    if nc.is_local:
        return f"lokale Welt · local world {nc.local_name}"
    return "Goodfires Release · Goodfire's release"


_current: NotebookServer | None = None
_nc: Communities | None = None

#: What :func:`start` changes on a service passed in: settings that only the server and the service read (who
#: may call, how much one call may ask for, whether callers may start mirror jobs).  Every other setting is read
#: by the service's source too (its release, data directory and downloads), which keeps its own: the server
#: would then say one thing about itself and do another.
SERVER_SETTINGS = frozenset(
    {
        "api_keys",
        "allowed_hosts",
        "cors_origins",
        "client_rate_per_minute",
        "max_page_size",
        "max_batch_size",
        "allow_regex",
        "regex_seconds",
        "allow_mirror",
        "max_mirror_communities",
        "in_container",
    }
)
_SETTING_NAMES = frozenset(f.name for f in fields(Settings))


def open_communities(**settings: Any) -> Communities:
    """The notebook's :class:`Communities`: created on first use, then shared.

    Keyword arguments override settings (``open_communities(offline=True)``) and
    create a fresh service; a running server keeps the one it was started with
    until :func:`start` is called again.  :func:`start` serves this same object,
    so the page and the Python cells see one mirror and one search index.
    ``open_communities(local=DIR)`` serves the local release in ``DIR`` instead
    of Goodfire's (read-only; nothing is downloaded).

    Shell commands in the notebook (``!communities search ...``) get the same
    release and mirror: ``NC_LOCAL_RELEASE`` is set for this process to a local
    release and removed for Goodfire's, ``NC_RELEASE_URL`` names a release URL
    given here, and ``NC_DATA_DIR`` a ``data_dir`` given here (in Colab also the
    session disk, unless you set ``NC_DATA_DIR`` yourself).  Later services, too,
    keep them until a call names another (``local=None``: Goodfire's release).
    """
    global _nc
    if _nc is None or settings:
        _nc = Communities(settings_for_notebook(**settings))
        _hand_to_shell(_nc.source.settings, data_dir=settings.get("data_dir") is not None)
    return _nc


def _export(key: str, value: str) -> None:
    """Hand ``value`` to shell commands; a variable that already holds it stays as it is (perhaps the user's).

    A value of the user's own that it replaces is remembered (:data:`_users`); handed back later, it is
    theirs again, not this notebook's.
    """
    if os.environ.get(key) == value:
        return
    _remember_users(key)
    os.environ[key] = value
    if _users.get(key) == value:
        del _users[key]
        _exported.pop(key, None)
    else:
        _exported[key] = value


def _unexport(key: str) -> None:
    _remember_users(key)
    os.environ.pop(key, None)
    _exported.pop(key, None)


def _remember_users(key: str) -> None:
    """Before this notebook replaces or removes ``key``: keep the value if it is the user's own."""
    value = os.environ.get(key)
    if value is not None and not _ours(key):
        _users[key] = value


def _hand_to_shell(settings: Settings, *, data_dir: bool = False) -> None:
    """Shell commands read the environment: name the release and the mirror this notebook serves.

    ``NC_DATA_DIR`` is set when the call named ``data_dir``, and in Colab also when it
    is unset or still holds what this notebook set; a value of your own stays otherwise.
    """
    current = os.environ.get("NC_DATA_DIR", "").strip()
    if data_dir or (in_colab() and (not current or _ours("NC_DATA_DIR"))):
        _export("NC_DATA_DIR", str(settings.data_dir))
    if settings.local_release is not None:
        _export("NC_LOCAL_RELEASE", str(settings.local_release))
        _unexport("NC_RELEASE_URL")  # a local release excludes a release URL
    else:
        _unexport("NC_LOCAL_RELEASE")
        if settings.release_url:  # as `communities serve` hands on --release-url
            _export("NC_RELEASE_URL", settings.release_url)
        else:
            _unexport("NC_RELEASE_URL")


def _service(nc: Communities | None) -> Communities:
    return nc or (_current.nc if _current is not None else None) or open_communities()


def status(nc: Communities | None = None, *, show: bool = True) -> dict[str, Any]:
    """Which release the notebook serves and how much of it is here; printed in German and English.

    Returns ``source`` (``goodfire`` or ``local:<name>``), ``release_id``, ``model``,
    ``communities`` and ``mirrored``, and for a local release ``local`` (name,
    built_at, decoded, caps: its counts are capped and not comparable with
    Goodfire's release).  No file path is part of it.
    """
    nc = _service(nc)
    info = nc.info()
    out: dict[str, Any] = {key: info.get(key) for key in ("source", "release_id", "model", "communities")}
    out["mirrored"] = (info.get("mirror") or {}).get("mirrored", 0)
    if info.get("local"):
        out["local"] = info["local"]
    if show:
        print(_status_text(out))
    return out


def _status_text(facts: dict[str, Any]) -> str:
    count = f"{facts.get('communities') or 0:,} Communities"
    local = facts.get("local")
    if not local:
        return (
            f"Quelle · source: Goodfire · Release {facts.get('release_id')} · {count} · "
            f"{facts.get('mirrored') or 0:,} gespiegelt · mirrored"
        )
    if local.get("decoded"):
        prompts = "Prompts als Text · prompts as text"
    else:
        prompts = "Prompts als Token-Nummern · prompts as token ids"
    return (
        f"Quelle · source: lokale Welt · local world {local.get('name')} · Release {facts.get('release_id')} · "
        f"{count} · {prompts}\n"
        f"Gekappte Zahlen, nicht mit Goodfire vergleichbar · capped counts, not comparable: {local.get('caps')}"
    )


# --------------------------------------------------------------------------- the server


def _free_port(preferred: int, host: str = "127.0.0.1", free: int | None = None) -> int:
    """``preferred`` or the next port after it that can be bound (0 = any free port).  ``free``: a port that
    counts as free although it is bound now (that of the running server, which stops before the new one starts)."""
    candidates = [0] if preferred == 0 else [preferred, *range(preferred + 1, preferred + 50)]
    for port in candidates:
        if port in _RESERVED_PORTS or not 0 <= port < 65536:
            continue
        if port == free:
            return port
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            # As uvicorn binds: a port that only lingers in TIME_WAIT counts as free.
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                s.bind((host, port))
            except OSError:
                continue
            return int(s.getsockname()[1])
    raise RuntimeError(f"no free port between {preferred} and {preferred + 49}")


def start(
    nc: Communities | None = None,
    *,
    port: int = 8000,
    show: bool = True,
    height: int = 900,
    timeout: float = 60.0,
    public_url: str | None = None,
    **settings: Any,
) -> NotebookServer:
    """Start the web page, the REST API and the MCP endpoint in the background and show the page.

    ``nc`` is shared with the server (the notebook's :func:`open_communities` when
    omitted).  Keyword arguments override settings, e.g. ``start(offline=True)``;
    a service you pass in takes only the server's own settings (:data:`SERVER_SETTINGS`:
    ``api_keys``, ``allowed_hosts``, ``cors_origins``, ``client_rate_per_minute``, ...).
    Any other (``offline``, ``data_dir``, ``allow_remote_fetch``, the download rates, ...)
    belongs to its release, data directory and downloads, which it keeps: such a call is
    refused (open the service with that setting and pass it, or leave out ``nc``).
    ``port`` is the first port tried (the next free one is taken; 0 = any); one that is no port
    (outside 0-65535, not a whole number) is refused, as are 50 ports in a row that are taken.
    ``public_url`` is the address your browser reaches the server under, when it is
    neither Colab's proxy nor this machine.  Calling ``start()`` again stops the
    previous server first.  ``start(local=DIR)`` serves the local release in ``DIR``
    and ``start(release_url=URL)`` the release at that address (a new service each;
    not together with ``nc``, which keeps serving the release it has).
    """
    global _current
    import logging

    import uvicorn

    from .api import create_app

    # A call that is refused is refused before anything changes (a running server keeps running): its port and
    # its settings are checked, and without nc its service is opened (an unknown name, two releases, a directory
    # that holds no release raise there), before the running server stops.
    host = "127.0.0.1"
    if isinstance(port, bool) or not isinstance(port, int) or not 0 <= port <= 65535:
        raise ValueError(f"port must be a whole number from 0 to 65535 (0: any free port), not {port!r}")
    # the running server's own port counts as free: it stops before the new one starts (a stopped one's port is
    # free only if no other program took it meanwhile)
    port = _free_port(port, host, free=_current.port if _current is not None and _current.running else None)
    changed: Settings | None = None
    if nc is None:
        nc = open_communities(**settings)
    else:
        release = sorted({"local", "local_release", "release_url"} & set(settings))
        if release:
            raise ValueError(
                f"start({release[0]}=...) opens a service of its own: leave out nc, or open it with "
                f"open_communities({release[0]}=...); a service passed in keeps serving the release it has"
            )
        kept = sorted(
            name
            for name, value in settings.items()
            if value is not None and name not in SERVER_SETTINGS and name in _SETTING_NAMES
        )
        if kept:
            raise ValueError(
                f"start({kept[0]}=...) is a setting of the release, data directory or downloads of the service "
                f"passed in, which keeps its own (the server would say one thing and do another): open it with "
                f"open_communities({kept[0]}=...) and pass that, or leave out nc"
            )
        changed = nc.settings.with_overrides(**settings) if settings else None  # an unknown name raises here
    if _current is not None:
        _current.stop()
        _current = None
    colab = in_colab()
    if changed is not None:
        nc.settings = changed
    if colab and "*" not in nc.settings.allowed_hosts:
        # Reached only through Colab's authenticated proxy, under internal host names (see the module docstring).
        nc.settings = nc.settings.with_overrides(allowed_hosts=(*nc.settings.allowed_hosts, "*"))
    # Shell commands in the notebook see the release and the mirror the page shows: those of the service's
    # source (settings given here for a service passed in reach only the server).
    _hand_to_shell(nc.source.settings)

    # Library chatter at INFO level (the MCP session manager, every HTTP request) is only noise in a notebook.
    for name in ("mcp", "httpx", "httpcore"):
        logging.getLogger(name).setLevel(logging.WARNING)
    app = create_app(nc)
    config = uvicorn.Config(
        app,
        host=host,
        port=port,
        log_level="warning",
        access_log=False,
        lifespan="on",
        timeout_graceful_shutdown=2,
    )
    server = uvicorn.Server(config)
    # A thread of its own: a notebook cell already runs an event loop, so uvicorn.run() cannot be used here.
    thread = threading.Thread(target=server.run, name="nc-notebook-server", daemon=True)
    thread.start()
    deadline = time.monotonic() + timeout
    while not server.started:
        if not thread.is_alive():
            raise RuntimeError(f"the server stopped while starting on port {port}; see the messages above")
        if time.monotonic() > deadline:
            server.should_exit = True
            raise TimeoutError(f"the server did not start within {timeout:.0f} s")
        time.sleep(0.05)

    url = public_url or (_proxy_url(port) if colab else None) or f"http://{host}:{port}/"
    url = url if url.endswith("/") else url + "/"
    app.state.public_url = url  # /llms.txt names this address instead of the internal one
    _current = NotebookServer(nc=nc, port=port, url=url, height=height, _server=server, _thread=thread)
    if show:
        _show(port, url, height)
    return _current


def stop() -> None:
    """Stop the server started by :func:`start`."""
    global _current
    if _current is not None:
        _current.stop()
        _current = None


def _proxy_url(port: int) -> str | None:
    """The address under which Colab's proxy serves ``port`` to this notebook's user (None outside Colab).

    Needs the browser tab of the notebook (it asks the Colab page); without one
    it gives up after the time-out instead of waiting for ever.
    """
    try:
        from google.colab.output import eval_js  # type: ignore[import-not-found]

        url = eval_js(f"google.colab.kernel.proxyPort({int(port)})", timeout_sec=30)
    except Exception:  # noqa: BLE001 - no Colab front end attached (a headless run, a closed tab)
        return None
    return str(url) if url else None


def _show(port: int, url: str, height: int = 900) -> None:
    """Show the page: inside the cell output with a link to a tab of its own, or print its address."""
    try:
        from IPython.display import HTML, display
    except ImportError:  # plain Python
        print(f"Neuron Communities Interface: {url}")
        return
    safe = html.escape(url, quote=True)
    try:
        from google.colab import output  # type: ignore[import-not-found]
    except ImportError:
        output = None
    if output is not None:
        # The inline view is the reliable one: a new tab needs the proxy's cookie, which browsers that
        # block or partition third-party cookies do not send there.
        output.serve_kernel_port_as_iframe(port, height=str(int(height)))
        display(
            HTML(
                f'<a href="{safe}" target="_blank" rel="noopener">In neuem Tab öffnen · Open in a new tab</a> '
                "<small>(nur für dich, solange dieses Notebook offen ist · only for you, while this notebook is "
                "open. Bleibt der Tab leer oder meldet 403: die eingebettete Ansicht nutzen oder "
                "Drittanbieter-Cookies für colab.dev erlauben · if the tab stays empty or says 403, use the "
                "embedded view or allow third-party cookies for colab.dev)</small>"
            )
        )
        return
    display(
        HTML(
            f'<iframe src="{safe}" title="Neuron Communities Interface" '
            f'style="width:100%;height:{int(height)}px;border:1px solid #ccc;border-radius:4px"></iframe>'
            f'<div><a href="{safe}" target="_blank" rel="noopener">'
            f"Neuron Communities Interface öffnen · open</a> <code>{safe}</code></div>"
        )
    )


# --------------------------------------------------------------------------- keeping the mirror between sessions


def backup(target: str | Path, nc: Communities | None = None) -> Path:
    """Pack the mirrored files of the current release into one archive (e.g. on Google Drive); returns its path.

    Only the data files go in (they are gzip already, so the archive is a plain
    tar), each checked as :func:`restore` checks it (a damaged file of the mirror
    stays out): one big file copies to Drive far faster than two thousand small ones,
    and the SQLite manifest and the neuron index are not copied while they are in
    use - :func:`restore` rebuilds them.  The archive is built on the local disk
    first and then copied as one file (``.part``, then renamed), so a broken copy
    never replaces a good archive (and leaves no ``.part`` behind).  An archive
    already there never shrinks: the files it holds that the mirror lacks (a session
    that could not restore it has fewer) or has damaged go into the new one, and of a
    damaged archive those before the damage; one that cannot be read for an I/O
    error stays as it is (OSError, nothing written), and so does every archive when
    the local disk has no room for the new one and a copy of the old one (OSError
    that names the local directory).
    ``target`` is a directory (the archive is
    named ``neuron-communities-<release>.tar``) or a file name.  On Colab, call
    ``google.colab.drive.flush_and_unmount()`` afterwards: Drive uploads in the
    background and loses what is not uploaded when the runtime ends.
    """
    nc = _service(nc)
    if nc.is_local:
        raise PermissionError(LOCAL_BACKUP_REFUSAL)
    store = nc.source.store
    release = store.root.name
    data_dir = nc.settings.data_dir
    target = Path(target).expanduser()
    path = target / f"{ARCHIVE_PREFIX}{release}.tar" if target.is_dir() or not target.suffix else target
    path.parent.mkdir(parents=True, exist_ok=True)
    files = sorted(p for p in store.files_dir.rglob("*.gz") if p.is_file() and not p.name.startswith("."))
    try:
        work = tempfile.TemporaryDirectory(dir=data_dir, prefix=".backup-")
    except OSError:  # a mirror on a read-only mount: the archive is built in the default temporary directory
        work = tempfile.TemporaryDirectory(prefix="nc-backup-")
    with work as tmp:
        local = Path(tmp) / path.name
        with tarfile.open(local, "w") as tar:
            names: set[str] = set()
            for f in files:
                arcname = f"{release}/files/{f.relative_to(store.files_dir).as_posix()}"
                data = _mirror_file(f)
                if data is None:
                    # damaged (a cut copy, a disk fault): restore would not take it, and the archive's own copy
                    # of it, if any, is carried over below instead of being replaced by this one
                    continue
                info = tar.gettarinfo(f, arcname)  # as tar.add() makes it, for the bytes that were checked
                # always a file: a link's header (a symbolic link, the second name of a hard link) is followed by
                # no data, so its bytes after it would end the archive for every reader, without an error
                info.type, info.linkname, info.size = tarfile.REGTYPE, "", len(data)
                tar.addfile(info, io.BytesIO(data))
                names.add(arcname)
            state = data_dir / "release.json"
            if state.is_file():
                tar.add(state, arcname="release.json", recursive=False)
                names.add("release.json")
            _carry_over(path, Path(tmp) / f"previous-{path.name}", tar, names)
        part = path.with_name(path.name + ".part")
        try:
            shutil.copyfile(local, part)
            os.replace(part, path)
        except BaseException:
            # a copy that broke off (a full Drive, an I/O error of its mount) leaves no part of itself behind
            with contextlib.suppress(OSError):
                part.unlink()
            raise
    return path


def _mirror_file(path: Path) -> bytes | None:
    """The bytes of a file of the mirror as :func:`restore` would take them, or None when it would not (damaged,
    too large): a backup holds only files that restore takes."""
    if path.stat().st_size > _MAX_MEMBER_BYTES:
        return None
    data = path.read_bytes()
    return data if _checked_file(data) is not None else None


def _carry_over(previous: Path, copy: Path, tar: tarfile.TarFile, names: set[str]) -> None:
    """Add to ``tar`` the files of the archive ``previous`` (which the new one replaces) that it lacks.

    Only what :func:`restore` would take is carried over, each file checked; a damaged archive gives what it
    holds before the damage.  An archive that cannot be read for another reason (an I/O error of a Drive mount)
    raises OSError: replacing it could lose what it holds.
    """
    try:
        previous.stat()
    except FileNotFoundError:
        return
    except OSError as exc:
        raise _kept(previous, exc) from exc
    _copy_archive(previous, copy)  # read from Drive as one file: far faster than member by member
    try:
        with tarfile.open(copy, "r") as old:
            for member in old:
                if member.name in names:
                    continue
                where = _archive_member(member)
                if where is None:
                    continue
                source = old.extractfile(member)
                if source is None:
                    continue
                with source:
                    data = source.read(_MAX_MEMBER_BYTES + 1)
                if where[0] is not None and _checked_file(data) is None:
                    continue  # a damaged file: restore would not take it either
                info = tarfile.TarInfo(member.name)
                info.size, info.mtime, info.mode = len(data), member.mtime, 0o644
                tar.addfile(info, io.BytesIO(data))
                names.add(member.name)
    except _DAMAGED:
        pass  # what it held before the damage is in; the rest cannot be read by anyone
    finally:
        with contextlib.suppress(OSError):
            copy.unlink()


def _kept(previous: Path, exc: OSError) -> OSError:
    return OSError(
        exc.errno,
        f"the archive {previous} could not be read ({exc.strerror or exc}); it is kept as it is, as replacing it "
        "could lose files the mirror lacks: back up again when it can be read",
    )


def _copy_archive(previous: Path, copy: Path) -> None:
    """Copy the archive ``previous`` (on Drive) to ``copy`` on the local disk.  An error reading it is the
    archive's (:func:`_kept`); one writing the copy (a full disk) is the local disk's, and says so: blaming the
    archive would send its owner to look at Drive for nothing."""
    try:
        source = previous.open("rb")
    except OSError as exc:
        raise _kept(previous, exc) from exc
    with source:
        try:
            target = copy.open("wb")
        except OSError as exc:
            raise _no_room(previous, copy, exc) from exc
        try:
            while True:
                try:
                    chunk = source.read(1 << 20)
                except OSError as exc:
                    raise _kept(previous, exc) from exc
                if not chunk:
                    break
                try:
                    target.write(chunk)
                except OSError as exc:
                    raise _no_room(previous, copy, exc) from exc
            try:
                target.close()  # flushes: a disk that is full shows here too
            except OSError as exc:
                raise _no_room(previous, copy, exc) from exc
        finally:
            with contextlib.suppress(OSError):  # after an error (the copy goes with its temporary directory)
                target.close()


def _no_room(previous: Path, copy: Path, exc: OSError) -> OSError:
    size = ""
    with contextlib.suppress(OSError):
        size = f" ({previous.stat().st_size / 1e6:,.1f} MB)"
    return OSError(
        exc.errno,
        f"the archive {previous} could not be copied to {copy.parent} on this machine ({exc.strerror or exc}): "
        f"a backup needs room there for the new archive and a copy of the old one{size}; the archive is kept as "
        "it is: make room there and back up again",
    )


def restore(archive: str | Path, data_dir: str | Path | None = None) -> int:
    """Take the files of an archive made by :func:`backup` into the mirror; returns how many were added.

    The archive is copied to the local disk first (reading it straight from Google
    Drive is slow).  Every file is checked (gzip that unpacks to JSON) and then
    stored through the mirror's own store, so the manifest knows it at once and
    neuron look-ups, overlaps and prompt search see it without a single download.
    Files the mirror already has are kept.  Members that would land outside the
    data directory, links, oversized files and anything but the mirror's
    ``<release>/files/*.json.gz`` and ``release.json`` are skipped; a
    ``release.json`` is taken only when the data directory has none and it names
    a release on Goodfire's host.  The notebook's open service is brought up to
    date afterwards.  A damaged archive (cut off, say) gives the files before the
    damage and then raises :class:`DamagedArchive`, whose ``count`` says how many
    were taken.  Without ``data_dir``, a notebook that serves a local release
    refuses (:data:`LOCAL_BACKUP_REFUSAL`): there is no mirror to fill.  A mirror
    this process may not write (a read-only mount) raises PermissionError with a
    sentence that says so, when nothing was taken; the files of a release whose
    mirror is read-only are left out, and when files of another release were
    taken, :class:`ReadOnlyRelease` (a PermissionError) says how many and names it.
    """
    from .upstream import PRESENT, Store

    if data_dir is None:
        nc = _current.nc if _current is not None else _nc
        if nc is not None and nc.is_local:
            raise PermissionError(LOCAL_BACKUP_REFUSAL)
    base = Path(data_dir).expanduser() if data_dir is not None else _default_data_dir()
    # A mirror this notebook may not write takes nothing: said as mirror() says it, before the temporary
    # copy of the archive would fail in it.
    read_only = PermissionError(f"the mirror in {base} is read-only: nothing can be restored into it")
    try:
        base.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        if exc.errno in (errno.EACCES, errno.EPERM, errno.EROFS):
            raise read_only from None
        raise
    if not os.access(base, os.W_OK | os.X_OK):
        raise read_only
    stores: dict[str, Store] = {}
    refused: list[str] = []  # releases whose mirror this process may not write: their files are left out
    count = 0
    damage: BaseException | None = None
    try:
        with tempfile.TemporaryDirectory(dir=base, prefix=".restore-") as tmp:
            local = Path(tmp) / "archive.tar"
            shutil.copyfile(Path(archive).expanduser(), local)
            try:
                with tarfile.open(local, "r") as tar:
                    for member in tar:
                        where = _archive_member(member)
                        if where is None:
                            continue
                        source = tar.extractfile(member)
                        if source is None:
                            continue
                        with source:
                            data = source.read(_MAX_MEMBER_BYTES + 1)
                        release, relpath = where
                        if release is None:
                            _restore_state(base / "release.json", data)
                            continue
                        raw = _checked_file(data)
                        if raw is None:
                            continue
                        store = stores.get(release)
                        if store is None:
                            if release in refused:
                                continue
                            store = Store(base / release)
                            if not store.can_store:  # its manifest or files are read-only for this process
                                store.close()
                                refused.append(release)
                                continue
                            stores[release] = store
                        if store.status(relpath) == PRESENT:
                            continue
                        store.write(relpath, raw)
                        count += 1
                    # tarfile ends the members without an error at a header that is cut off or damaged (after the
                    # first): only the end-of-archive marker, a block of zeros, says that the archive was whole
                    tar.fileobj.seek(tar.offset)
                    if tar.fileobj.read(tarfile.BLOCKSIZE) != bytes(tarfile.BLOCKSIZE):
                        raise tarfile.ReadError("cut off or damaged before its end marker")
            except _DAMAGED as exc:  # cut off or broken: the files before the damage are taken, and counted
                damage = exc
    finally:
        for store in stores.values():
            store.close()
        if count:  # also when the archive ended early or a write failed: the open service sees what was taken
            _refresh(base)
    if damage is not None:
        raise DamagedArchive(count, damage) from damage
    if refused:  # said with what was taken, if anything was (files of another release of the archive)
        raise ReadOnlyRelease(count, refused, base) if count else read_only
    return count


def _default_data_dir() -> Path:
    nc = _current.nc if _current is not None else _nc
    return nc.settings.data_dir if nc is not None else settings_for_notebook().data_dir


def _archive_member(member: Any) -> tuple[str | None, str] | None:
    """``(release, relpath)`` of an archive member the mirror can take, ``(None, "release.json")``, or None."""
    from .upstream import check_relpath

    name = str(member.name)
    if not member.isfile() or member.size > _MAX_MEMBER_BYTES or "\\" in name or name.startswith("/"):
        return None
    if name == "release.json":
        return None, name
    parts = name.split("/")
    if len(parts) < 3 or parts[1] != "files" or not name.endswith(".json.gz") or ".." in parts:
        return None
    release = parts[0]
    if not release or release.startswith(".") or release_id(release) != release:
        return None
    relpath = "/".join(parts[2:])[: -len(".gz")]
    try:
        check_relpath(relpath)
    except ValueError:
        return None
    return release, relpath


def _checked_file(data: bytes) -> bytes | None:
    """The JSON inside a gzip member, or None when it is damaged, too large or not JSON."""
    from .upstream import parse_json

    if len(data) > _MAX_MEMBER_BYTES:
        return None
    unpack = zlib.decompressobj(16 + zlib.MAX_WBITS)  # gzip framing
    try:
        raw = unpack.decompress(data, _MAX_MEMBER_BYTES)
        if unpack.unconsumed_tail or not unpack.eof:
            return None  # larger than the limit, or cut off
        value = parse_json(raw)
    except (zlib.error, ValueError):
        return None
    return raw if isinstance(value, (dict, list)) else None


def _restore_state(path: Path, data: bytes) -> None:
    """Keep a backed-up release.json when there is none yet and it names a release on Goodfire's host.

    The file tells an offline service which release to read, so a tampered one must
    not point it anywhere else.
    """
    from .upstream import CommunitiesError, release_base

    if path.exists():
        return
    try:
        state = json.loads(data.decode("utf-8"))
        url = state.get("release_url") if isinstance(state, dict) else None
        if not isinstance(url, str) or release_base(url) != url:
            return
        checked = float(state.get("checked_at") or 0)
    except (UnicodeDecodeError, ValueError, TypeError, CommunitiesError):
        return
    tmp = path.with_name(f".{path.name}.restore.tmp")
    tmp.write_text(json.dumps({"release_url": url, "checked_at": checked}), "utf-8")
    os.replace(tmp, path)


def _refresh(base: Path) -> None:
    """Bring the notebook's open services that use ``base`` up to date with restored files."""
    seen: set[int] = set()
    for nc in (_nc, _current.nc if _current is not None else None):
        if nc is None or id(nc) in seen:
            continue
        seen.add(id(nc))
        if nc.settings.data_dir.resolve() == base.resolve():
            nc.index_mirrored()


# --------------------------------------------------------------------------- inline views and tables


def _markdown(text: str) -> Any:
    """IPython's Markdown display object, or the text itself without IPython (for a terminal).  Either way the
    control and bidi characters of the data are shown as ``⟨U+202E⟩``, as on the web page: a raw U+202E would
    turn a label and the rest of its line around, an escape code would act in a terminal."""
    from .render import show_controls, terminal_safe

    try:
        from IPython.display import Markdown
    except ImportError:
        return terminal_safe(text)
    return Markdown(show_controls(text))


def show_community(
    ref: str | CommunitySummary,
    *,
    sections: Iterable[str] | None = None,
    max_prompts: int | None = 5,
    nc: Communities | None = None,
) -> Any:
    """A community as a Markdown document in the cell output (the document of ``?format=md&gfm=true``, its
    control and bidi characters shown as ``⟨U+202E⟩``).

    ``ref`` is an id (fetched once if it is not mirrored yet) or what
    ``nc.community(...)`` returned; ``sections`` picks some of overview, tests,
    neurons, family, coverage, prompts.
    """
    from .render import community_markdown

    detail = (
        ref if isinstance(ref, CommunitySummary) else _service(nc).community(ref, max_prompts=max_prompts)
    )
    return _markdown(community_markdown(detail, sections=sections, max_prompts=max_prompts))


def show_search(
    query: str | SearchQuery | SearchResponse,
    *,
    limit: int = 10,
    examples: bool = False,
    nc: Communities | None = None,
) -> Any:
    """Search hits as a compact Markdown list (``examples`` adds each hit's example prompt)."""
    from .render import search_markdown

    if isinstance(query, SearchResponse):
        res = query
    else:
        q = query if isinstance(query, SearchQuery) else SearchQuery(q=query, limit=limit)
        res = _service(nc).search(q)
    return _markdown(search_markdown(res, examples=examples))


def _items(result: Any) -> list[Any]:
    if isinstance(result, SearchResponse):
        return list(result.hits)
    if isinstance(result, (NeuronReport, CompareReport)):
        return list(result.communities)
    if isinstance(result, OverlapReport):
        return list(result.neighbours)
    if isinstance(result, BatchResult):
        return list(result.found)
    if isinstance(result, (SearchHit, SimilarHit, Neighbour, CommunitySummary)):
        return [result]
    return list(result)


def rows(result: Any, *, whole: bool | None = None) -> list[dict[str, Any]]:
    """One flat row per community, for tables.

    ``result`` is what the service answers: a search (or its hits), similar
    communities, a neuron report, an overlap report (adds ``shared``,
    ``jaccard`` and ``containment``), a comparison, a batch of details or a list
    of communities.  Columns: id, name, class, gamma, neurons and span (of the
    main span), prompts explained, median KL of the necessity and sufficiency
    tests, ``score`` where there is one, and whether the detail file is mirrored.

    A neuron or overlap report counts every neuron of a community, also those outside its main span: its
    rows name the main span's columns ``span neurons`` and ``main span`` and add ``all neurons`` and
    ``all layers`` (the whole community), so that a row never seems to leave out the neuron asked about.
    So do the rows of a search whose query names neurons (``L22:13659``) and of overlapping communities
    however they come (``ov.neighbours``, one of them).  ``whole=True`` asks for these columns for any
    rows (``rows(report.communities, whole=True)``: a plain list does not say where it came from),
    ``whole=False`` for the plain ones.
    """
    return _rows(result, whole)[0]


def _rows(result: Any, whole: bool | None) -> tuple[list[dict[str, Any]], bool]:
    """:func:`rows`, and whether they have the whole community's columns."""
    from .render import span_text

    items = _items(result)
    if whole is None:
        whole = _whole(result, items)
    out: list[dict[str, Any]] = []
    for item in items:
        extra: dict[str, Any] = {}
        c = item
        if isinstance(item, (SearchHit, SimilarHit)):
            c = item.community
            extra["score"] = item.score
        elif isinstance(item, Neighbour):
            c = item.community
            extra.update(shared=item.shared, jaccard=item.jaccard, containment=item.containment)
        if not isinstance(c, CommunitySummary):
            raise TypeError(f"cannot make a table row of {type(item).__name__}")
        span = span_text(c.layer_min, c.layer_max)
        if whole:
            total = c.total
            reach = None if total.layer_min is None else span_text(total.layer_min, total.layer_max)
            counts = {
                "span neurons": c.n_neurons,
                "main span": span,
                "all neurons": total.n_neurons,
                "all layers": reach,
            }
        else:
            counts = {"neurons": c.n_neurons, "span": span}
        out.append(
            {
                "id": c.id,
                "name": c.name,
                "class": c.class_id,
                "gamma": c.gamma,
                **counts,
                "prompts": c.n_prompts,
                "nec": c.nec_med,
                "suff": c.suff_med,
                **extra,
                "mirrored": c.mirrored,
            }
        )
    return out, whole


def _whole(result: Any, items: list[Any]) -> bool:
    """Whether the rows of ``result`` (its ``items``) count every neuron of their communities: those of a
    neuron or overlap report, of a search whose query names neurons, and overlapping communities
    (:class:`Neighbour`) also in a list of their own."""
    if isinstance(result, (NeuronReport, OverlapReport)):
        return True
    if isinstance(result, SearchResponse):
        return bool(result.query.neurons)
    return any(isinstance(item, Neighbour) for item in items)


#: The text columns of a table that come from the release (shown, not acted on: see :func:`table`).
_TEXT_COLUMNS = ("name", "class")


def table(result: Any, *, whole: bool | None = None) -> Any:
    """:func:`rows` as a pandas DataFrame (Colab has pandas); without pandas, the rows themselves.

    A table is for reading: control and bidi characters in a name show as ``⟨U+202E⟩`` (as in
    :func:`show_search`), where pandas would hand them to the page or the terminal as they are.
    :func:`rows` keeps the text exactly.
    """
    from .render import show_controls

    data, whole = _rows(result, whole)
    try:
        import pandas as pd
    except ImportError:
        return data
    if not data:
        return pd.DataFrame(columns=list(_WHOLE_COLUMNS if whole else _COLUMNS))
    shown = [
        {k: show_controls(v) if k in _TEXT_COLUMNS and isinstance(v, str) else v for k, v in r.items()}
        for r in data
    ]
    return pd.DataFrame(shown)


# --------------------------------------------------------------------------- mirror, export, download


POLITENESS = (
    "Gedrosselt und fortsetzbar; jede Datei wird höchstens einmal geholt. Die Daten gehören Goodfire AI: "
    "nur für persönliche, nicht-kommerzielle Forschung; vor einem Komplett-Spiegel und vor jeder Weitergabe "
    "Goodfire fragen (https://www.goodfire.com/legal/websitetos). · Rate limited and resumable; every file "
    "is fetched at most once. The data belongs to Goodfire AI: personal, non-commercial research only; ask "
    "Goodfire before a full mirror or any redistribution."
)


def mirror(request: MirrorRequest, *, nc: Communities | None = None, progress: bool = True) -> MirrorReport:
    """Download what ``request`` still lacks, politely, with one progress line; returns the report.

    Like the command line, this runs in your own runtime and has no per-job limit; mirror
    jobs started from the page, the API or MCP cover at most ``NC_MAX_MIRROR_COMMUNITIES``
    communities (200 by default).  A run above that limit says so; a full mirror of the
    release (``MirrorRequest(all=True)``) needs Goodfire's consent.

    Colab's stop button (or Ctrl-C) ends the run at once; what arrived stays and
    is indexed, and the same call later continues where it stopped.  A local
    release has nothing to download: PermissionError (:data:`~nc_interface.local.LOCAL_MIRROR_REFUSAL`).
    """
    nc = _service(nc)
    if nc.is_local:
        raise PermissionError(LOCAL_MIRROR_REFUSAL)
    plan = nc.plan_mirror(request)
    est = plan.estimate()
    print(
        f"{est['communities']:,} Communities · {est['files_present']:,} schon da · already here · "
        f"{est['files_to_fetch']:,} zu laden · to fetch (≈ {est['estimated_download_bytes'] / 1e6:,.1f} MB)"
    )
    unknown = nc.unknown_ids(request)
    if unknown:  # left out of the plan: named, as API and MCP name them (a typo would read as mirrored)
        more = f" and {len(unknown) - 20:,} more" if len(unknown) > 20 else ""
        print(f"Hinweis · note: not in this release: {', '.join(unknown[:20])}{more} (no such community)")
    for note in plan.notes:  # a query's hits: only the mirrored communities (a neuron filter), the seed drawn
        print(f"Hinweis · note: {note}")
    if est["files_to_fetch"] == 0:
        nc.index_mirrored(plan.communities)
        return MirrorReport()
    if not nc.source.can_fetch(remote=True):
        if nc.settings.offline:
            print("Offline (NC_OFFLINE=1): nichts geladen · nothing fetched")
        else:  # a mirror this runtime may not write: nothing downloaded could be kept
            print(
                f"Der Spiegel in {nc.settings.data_dir} ist schreibgeschützt: nichts geladen · "
                f"the mirror in {nc.settings.data_dir} is read-only: nothing fetched"
            )
        return MirrorReport(requested=est["files_to_fetch"])
    rate = nc.source.settings.requests_per_second
    limit = nc.settings.max_mirror_communities
    if plan.size > limit:
        print(
            f"Mehr als {limit:,} Communities: Seite, API und MCP lehnen so einen Auftrag ab "
            "(NC_MAX_MIRROR_COMMUNITIES); hier entscheidest du, und ein Komplett-Spiegel braucht Goodfires "
            f"Zustimmung. · More than {limit:,} communities: the page, the API and MCP refuse such a job "
            "(NC_MAX_MIRROR_COMMUNITIES); here it is your decision, and a full mirror needs Goodfire's consent."
        )
    print(POLITENESS)
    if rate > 0:
        print(f"≥ {est['files_to_fetch'] / rate / 60:,.1f} min bei · at {rate:g}/s")
    last: dict[str, Any] = {"report": None, "shown": 0.0}

    def on_progress(report: MirrorReport, _result: Any) -> None:
        last["report"] = report
        now = time.monotonic()
        if progress and now - last["shown"] >= 1.0:
            last["shown"] = now
            done = report.fetched + report.skipped + report.absent + report.failed + report.not_attempted
            print(f"\r{done:,}/{est['files_to_fetch']:,} Dateien · files", end="", flush=True)

    try:
        report = nc.mirror(plan, on_progress=on_progress)
    except KeyboardInterrupt:
        nc.index_mirrored(plan.communities)
        report = last["report"] or MirrorReport(requested=est["files_to_fetch"])
        report.cancelled = True
        print(
            "\nAngehalten · stopped - dieselbe Zelle setzt später fort · run the same cell again to continue"
        )
        return report
    if progress:
        print()
    print(
        f"{report.fetched:,} geladen · fetched, {report.failed:,} fehlgeschlagen · failed, "
        f"{report.seconds:,.0f} s" + (f" - {report.stopped}" if report.stopped else "")
    )
    return report


class _Written(NamedTuple):
    path: Path
    #: Communities written.
    count: int


class Exported(_Written):
    """The file :func:`export` wrote and how many communities it holds (``path, count = export(...)``), and
    ``notes``: what qualifies the list, as the notes of a search do (neuron filters and ``in:prompts`` that see
    only the mirrored communities, the seed of a random order).  :func:`export` prints them, and a Markdown
    export holds them under its query."""

    notes: tuple[str, ...] = ()

    def __new__(cls, path: Path, count: int, notes: Iterable[str] = ()) -> Exported:
        self = super().__new__(cls, path, count)
        self.notes = tuple(notes)
        return self

    def __repr__(self) -> str:
        return f"Exported(path={self.path!r}, count={self.count!r}, notes={list(self.notes)!r})"


def export(
    query: str = "",
    path: str | Path = "neuron-communities.csv",
    *,
    fmt: str | None = None,
    details: bool = False,
    prompts: int = 3,
    nc: Communities | None = None,
) -> Exported:
    """Every hit of a search (empty = all communities) as a CSV, NDJSON or Markdown file.

    The format follows the file name (``.csv``, ``.ndjson``/``.jsonl``, ``.md``) unless
    ``fmt`` says otherwise.  ``details`` adds, for NDJSON and Markdown, the detail of
    communities that are already mirrored (with ``prompts`` prompts each); nothing is
    downloaded for an export.  A bad query fails before the file is created.  In CSV, a
    text cell that starts with ``=``, ``+``, ``-``, ``@`` (or a tab) gets a leading
    apostrophe, so that a spreadsheet shows it instead of computing it; NDJSON keeps
    every value as it is.  What qualifies the list (an export that sees only the mirrored
    communities: neuron filters, ``in:prompts``) is printed, kept in ``notes`` of the
    result and, in Markdown, written under the query.
    """
    from . import render

    nc = _service(nc)
    path = Path(path).expanduser()
    kind = (fmt or path.suffix.lstrip(".") or "csv").lower()
    kind = {"jsonl": "ndjson", "markdown": "md"}.get(kind, kind)
    if kind not in ("csv", "ndjson", "md"):
        raise ValueError(f"format must be one of csv, ndjson, md (got {kind!r})")
    q = SearchQuery(q=query, facets=False)
    # matched once: a bad (or too slow) query is an error here, not a broken file
    found, parsed, notes = nc.matching_parsed(q)
    whole = bool(parsed.neurons)  # hits found by a neuron: name the whole community, as a search does
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    count = 0
    try:
        with open(part, "w", encoding="utf-8", newline="") as fh:
            if kind == "csv":
                fh.write(render.csv_header())
            elif kind == "md":
                fh.write(render.export_head(query or "(all)", notes))
            for c in found:
                count += 1
                if kind == "csv":
                    fh.write(render.csv_line(c))
                    continue
                d = None
                if details:
                    try:
                        d = nc.community(c.id, max_prompts=prompts, remote=False)
                    except Exception:  # noqa: BLE001 - not mirrored (or damaged): the summary is exported
                        d = None
                if kind == "ndjson":
                    fh.write(render.ndjson_line(d or c))
                elif d is not None:
                    fh.write(
                        "#"
                        + render.community_markdown(d, max_prompts=prompts).replace("\n## ", "\n### ")
                        + "\n"
                    )
                else:
                    fh.write(f"- {render.summary_line(c, whole=whole)}\n")
        os.replace(part, path)
    except BaseException:
        part.unlink(missing_ok=True)
        raise
    for note in notes:  # the file alone would look like the complete answer
        print(f"Hinweis · note: {note}")
    return Exported(path, count, notes)


def download(path: str | Path) -> None:
    """Send a file to your browser (Colab); elsewhere, say where it is."""
    path = Path(path).expanduser()
    if not path.is_file():
        raise FileNotFoundError(str(path))
    try:
        from google.colab import files  # type: ignore[import-not-found]
    except ImportError:
        files = None
    if files is not None:
        files.download(str(path))
        return
    print(f"Datei · file: {path.resolve()} ({path.stat().st_size:,} Bytes)")


# --------------------------------------------------------------------------- MCP


def mcp_info(server: NotebookServer | None = None, *, show: bool = True) -> dict[str, Any]:
    """Where chatbots and agents find the MCP tools: in this runtime, in your browser, on your computer.

    Returns the facts as a dict and, with ``show``, prints them (German and English).  For a
    local release, ``local`` is its name, and the commands for your own computer read it from
    a copy of its directory (``communities --local DIR ...``, ``DIR`` to be filled in).
    """
    import importlib.util

    server = server or _current
    colab = in_colab()
    served = server.nc if server is not None else _nc
    local = served.local_name if served is not None and served.is_local else None
    stdio = {"command": "communities", "args": ["--local", "DIR", "mcp"] if local else ["mcp"]}
    info: dict[str, Any] = {
        "mcp_installed": importlib.util.find_spec("mcp") is not None,
        # In this runtime only: the server listens on 127.0.0.1.
        "http": server.mcp_url if server is not None else None,
        # Where your browser reaches it (Colab's proxy, a public_url), when that is not this machine.
        "browser": server.url + "mcp" if server is not None and server.url != server.local_url else None,
        "api_key_header": "X-API-Key" if server is not None and server.nc.settings.api_keys else None,
        "reachable_from_outside": False,
        "install": f'pip install "{INSTALL_SPEC}"',
        "stdio": stdio,
        "client_config": {"mcpServers": {"neuron-communities": stdio}},
        "local_http": "http://127.0.0.1:8000/mcp",
        "local_rest": "http://127.0.0.1:8000/api/v1/",
        "local": local,
    }
    if show:
        print(_mcp_text(info, colab))
    return info


def _mcp_text(info: dict[str, Any], colab: bool) -> str:
    lines: list[str] = []
    if not info["mcp_installed"]:
        lines += [
            'MCP fehlt · MCP SDK missing: pip install "neuron-communities-interface[mcp]", dann den Server neu '
            "starten · then start the server again",
            "",
        ]
    if info["http"]:
        lines += [
            "In dieser Laufzeit · in this runtime (Code und Agenten neben dem Notebook · code and agents next to "
            "the notebook):",
            f"  {info['http']}   (streamable HTTP, JSON)",
        ]
        if info["api_key_header"]:
            lines.append("  mit Schlüssel · with a key: Header X-API-Key oder · or Authorization: Bearer ...")
    else:
        lines.append("Kein Server läuft · no server running: notebook.start()")
    if info["browser"]:
        lines += [
            "Im Browser · in the browser"
            + (" (über Colabs Proxy, nur für dich · through Colab's proxy, only for you):" if colab else ":"),
            f"  {info['browser']}",
        ]
    local = info.get("local")
    if colab:
        tunnel = (
            "Ein Tunnel würde die lokale Welt öffentlich erreichbar machen und braucht NC_API_KEYS. · The server "
            "listens on 127.0.0.1 only and Colab's proxy lets only you in, in your browser; chatbots and agent "
            "swarms elsewhere cannot reach it. A tunnel would make the local world publicly reachable and needs "
            "NC_API_KEYS."
            if local
            else "Ein Tunnel würde die Daten öffentlich machen: das ist Weitergabe (vorher Goodfire fragen) und "
            "braucht NC_API_KEYS. · The server listens on 127.0.0.1 only and Colab's proxy lets only you in, in "
            "your browser; chatbots and agent swarms elsewhere cannot reach it. A tunnel would make the data "
            "public: that is redistribution (ask Goodfire first) and needs NC_API_KEYS."
        )
        lines += [
            "",
            "Von außen nicht erreichbar · not reachable from outside: der Server lauscht nur auf 127.0.0.1, und "
            "Colabs Proxy lässt nur dich im Browser durch - Chatbots und Agenten-Schwärme anderswo erreichen ihn "
            "nicht. " + tunnel,
        ]
    run = "communities --local DIR" if local else "communities"
    lines += [
        "",
        "Auf deinem Rechner · on your own computer:",
        f"  {info['install']}",
    ]
    if local:
        lines.append(
            f"  # DIR: eine Kopie des Release-Verzeichnisses der lokalen Welt {local} · a copy of the release "
            f"directory of the local world {local}"
        )
    lines += [
        f"  {run} mcp       # stdio, für MCP-Clients auf dem Desktop · for desktop MCP clients",
        f"  {run} serve     # dann · then MCP {info['local_http']}, REST {info['local_rest']} (/docs)",
        "  " + json.dumps(info["client_config"]),
        "Agenten in Docker-Containern: siehe docker-compose.yml (host.docker.internal oder das Compose-Netz) "
        "· agents in Docker containers: see docker-compose.yml.",
    ]
    return "\n".join(lines)


def _mcp(method: str, params: dict[str, Any] | None, server: NotebookServer | None, timeout: float) -> Any:
    """One JSON-RPC call to the MCP endpoint of the running server (stateless: no session needed)."""
    import httpx

    server = server or _current
    if server is None or not server.running:
        raise RuntimeError("no server is running; start one with notebook.start()")
    headers = dict(_MCP_HEADERS)
    keys = server.nc.settings.api_keys
    if keys:
        headers["X-API-Key"] = keys[0]
    body = {"jsonrpc": "2.0", "id": 1, "method": method, "params": params or {}}
    # trust_env=False: a proxy configured for the internet must not get requests meant for this machine.
    with httpx.Client(trust_env=False, timeout=timeout) as client:
        resp = client.post(server.mcp_url, json=body, headers=headers)
    if resp.status_code == 404:
        raise RuntimeError(
            'this server has no MCP endpoint: pip install "neuron-communities-interface[mcp]", then start it again'
        )
    if resp.status_code != 200:
        raise RuntimeError(f"the MCP endpoint answered HTTP {resp.status_code}: {resp.text[:300]}")
    data = resp.json()
    if data.get("error"):
        raise RuntimeError(f"MCP error: {data['error'].get('message', data['error'])}")
    return data.get("result") or {}


def mcp_tools(server: NotebookServer | None = None, *, timeout: float = 30.0) -> list[str]:
    """Names of the tools the running server offers over MCP."""
    return [tool["name"] for tool in _mcp("tools/list", None, server, timeout).get("tools", [])]


def mcp_call(
    tool: str,
    arguments: dict[str, Any] | None = None,
    *,
    server: NotebookServer | None = None,
    timeout: float = 120.0,
    **kwargs: Any,
) -> Any:
    """Call one MCP tool of the running server the way an agent in this runtime would (JSON-RPC over HTTP).

    ``mcp_call("search_communities", query="plural", limit=5)``.  Returns the
    answer as JSON (dict) where it is JSON, else as text (Markdown documents);
    a tool error raises RuntimeError with the tool's message.
    """
    result = _mcp("tools/call", {"name": tool, "arguments": {**(arguments or {}), **kwargs}}, server, timeout)
    text = "".join(part.get("text", "") for part in result.get("content", []) if part.get("type") == "text")
    if result.get("isError"):
        raise RuntimeError(text or f"the tool {tool} failed")
    if text[:1] in ("{", "["):
        try:
            return json.loads(text)
        except ValueError:
            pass
    return text
