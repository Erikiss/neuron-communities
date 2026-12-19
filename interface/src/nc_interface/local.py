"""A local release: communities built from a pipeline world, served read-only from a directory.

``communities local build`` (:mod:`nc_interface.localworld`) compiles a world of the
``neuron_communities`` pipeline into a directory with the shapes of Goodfire's release::

    DIR/index.json                  all communities (what a list needs)
    DIR/communities/<id>.json       one detail file per community (format compact-v2)
    DIR/local-release.json          what was built, from what, with which limits

:class:`LocalSource` serves such a directory in place of
:class:`~nc_interface.upstream.CommunitySource` (``NC_LOCAL_RELEASE=DIR`` or the command line's
``--local DIR``).  It reads only ``index.json`` and ``communities/<id>.json`` of that directory,
never writes into it and never makes a network request: there is nothing to download or mirror,
so :class:`~nc_interface.service.Communities` refuses mirror jobs and plans for it.  The only
file it writes is the cache of the deep index, in the data directory (``NC_DATA_DIR``), as for
Goodfire's release.

Every file name is checked before a path is made from it (community ids as in
:func:`~nc_interface.upstream.community_path`), and a file whose real location lies outside the
release (a symbolic link that leaves ``communities/``) is not read.  Messages name the file
within the release and the release's name, never a path of the filesystem.

:func:`check_release` (``communities local check DIR``) validates a directory against the models
of :mod:`nc_interface.models`.  Nothing here needs numpy.
"""

from __future__ import annotations

import contextlib
import hashlib
import math
import os
import re
import stat
import threading
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

from .config import Settings
from .upstream import (
    ABSENT,
    DAMAGED,
    INDEX_FILES,
    PRESENT,
    CommunitiesError,
    DamagedFile,
    FetchResult,
    FileInfo,
    _Lru,
    check_relpath,
    community_path,
    parse_json,
)

#: ``format`` of ``local-release.json``.
LOCAL_FORMAT = "nc-local-release/1"
#: The file that makes a directory a local release.
MANIFEST_FILE = "local-release.json"
#: Name of a local release (``local-<name>`` is its release id): letters, digits, ``_`` and ``-``.
NAME_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}")
#: Control characters (C0, DEL and C1) that no one-line text of a local release holds: they could move a
#: terminal's cursor or set its title, link or clipboard where the text is printed.
CONTROL_LINE = re.compile(r"[\x00-\x1f\x7f-\x9f]")
#: The same for a longer text (a description, a prompt), which may hold tabs and line breaks.
CONTROL_TEXT = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]")
#: The refusal of every mirror job and plan while a local release is served.
LOCAL_MIRROR_REFUSAL = (
    "a local release is served from its directory and has nothing to download (no mirror jobs or plans)"
)
#: Why nothing is fetched for a local release (completes messages that ask for a download).
LOCAL_NO_FETCH_REASON = "a local release is served from its directory: nothing is downloaded"


def serve_command(directory: str | os.PathLike[str], *, windows: bool | None = None) -> str:
    """The command that serves the local release in ``directory``, quoted for this system's shell, so that
    it can be copied as it is (a path with a space or a quote stays one argument).

    On Windows (``windows``, by default this system) the path always stands in double quotes, in which cmd.exe
    and PowerShell take a space and ``& | < > ^ ( ) ;`` as they are (a backslash at its end is doubled, so it
    does not escape the closing quote); a path with ``%``, ``$`` or a backtick needs a note
    (:func:`serve_command_note`)."""
    path = os.fspath(directory)
    if os.name == "nt" if windows is None else windows:
        # a Windows path holds no double quote; the C runtime reads \" as a quote, \\" as \ and the end
        return 'communities --local "' + re.sub(r"(\\+)$", r"\1\1", path) + '" serve'
    import shlex

    return f"communities --local {shlex.quote(path)} serve"


def serve_command_note(directory: str | os.PathLike[str], *, windows: bool | None = None) -> str | None:
    """What :func:`serve_command` cannot quote away on Windows: cmd.exe reads ``%NAME%`` and PowerShell ``$`` and
    the backtick inside double quotes.  None where nothing needs saying."""
    if not (os.name == "nt" if windows is None else windows):
        return None
    if not re.search(r"[%$`]", os.fspath(directory)):
        return None
    return (
        "the path holds %, $ or `, which cmd.exe (%NAME%) or PowerShell ($, `) still read inside double quotes: "
        "in PowerShell put the path in single quotes instead, in cmd.exe make sure no %NAME% in it names a variable"
    )


#: Largest files read (a local release of the whole model has an index of a few MB and detail files
#: of well under one MB each).
MAX_INDEX_BYTES = 256 * 1024 * 1024
MAX_DETAIL_BYTES = 64 * 1024 * 1024
MAX_MANIFEST_BYTES = 1024 * 1024

_DETAIL_PREFIX = "communities/"
_INDEX = INDEX_FILES["index"]


class LocalReleaseError(CommunitiesError):
    """A directory is no local release that can be served (missing, not built, another format)."""


# --------------------------------------------------------------------------- the manifest


def _positive_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def validate_manifest(raw: Any) -> list[str]:
    """Problems of a decoded ``local-release.json`` (empty when it can be served)."""
    if not isinstance(raw, dict):
        return [f"{MANIFEST_FILE} is not a JSON object"]
    problems = []
    if raw.get("format") != LOCAL_FORMAT:
        problems.append(f"{MANIFEST_FILE}: format is {raw.get('format')!r}, expected {LOCAL_FORMAT!r}")
    name = raw.get("name")
    if not isinstance(name, str) or not NAME_RE.fullmatch(name):
        problems.append(
            f"{MANIFEST_FILE}: name {name!r} is no release name ([A-Za-z0-9][A-Za-z0-9_-]{{0,63}})"
        )
    elif raw.get("release_id") != f"local-{name}":
        problems.append(f"{MANIFEST_FILE}: release_id {raw.get('release_id')!r} is not 'local-{name}'")
    if not isinstance(raw.get("built_at"), str) or not raw["built_at"]:
        problems.append(f"{MANIFEST_FILE}: built_at is missing")
    for key, pattern in (("built_at", CONTROL_LINE), ("model", CONTROL_LINE), ("caps", CONTROL_TEXT)):
        if isinstance(raw.get(key), str) and pattern.search(raw[key]):
            problems.append(f"{MANIFEST_FILE}: {key} holds control characters (`local build` writes none)")
    geometry = raw.get("geometry")
    if (
        not isinstance(geometry, dict)
        or not _positive_int(geometry.get("n_layers"))
        or not _positive_int(geometry.get("d_mlp"))
    ):
        problems.append(f"{MANIFEST_FILE}: geometry needs positive whole n_layers and d_mlp")
    if not isinstance(raw.get("decoded"), bool):
        problems.append(f"{MANIFEST_FILE}: decoded must be true or false")
    if not isinstance(raw.get("caps"), str):
        problems.append(f"{MANIFEST_FILE}: caps (the note on capped counts) is missing")
    thresholds = raw.get("thresholds")
    if thresholds is not None and (
        not isinstance(thresholds, dict)
        or any(
            not isinstance(v, (int, float)) or isinstance(v, bool) or not math.isfinite(v)
            for v in thresholds.values()
        )
    ):
        problems.append(f"{MANIFEST_FILE}: thresholds must map names to numbers")
    return problems


def read_release_manifest(root: Path) -> dict[str, Any]:
    """The checked ``local-release.json`` of the directory ``root``; raises :class:`LocalReleaseError`.

    These messages go to the operator who named the directory (the command line, the server's start),
    so they name it.
    """
    if not root.is_dir():
        raise LocalReleaseError(
            f"{root} is no directory (a local release is the directory `local build` wrote)"
        )
    path = root / MANIFEST_FILE
    try:
        with open(path, "rb") as fh:
            data = fh.read(MAX_MANIFEST_BYTES + 1)
    except FileNotFoundError:
        raise LocalReleaseError(
            f"{root} is no local release: it has no {MANIFEST_FILE} (build one with "
            "`communities local build --world W --out DIR`)"
        ) from None
    except OSError as exc:
        raise LocalReleaseError(f"{path} cannot be read: {exc.strerror or exc}") from None
    if len(data) > MAX_MANIFEST_BYTES:
        raise LocalReleaseError(f"{path} is larger than {MAX_MANIFEST_BYTES // 1024} kB")
    try:
        raw = parse_json(data)
    except ValueError as exc:
        raise LocalReleaseError(f"{path} is not valid JSON: {exc}") from None
    problems = validate_manifest(raw)
    if problems:
        raise LocalReleaseError(f"{root} is no local release this version can serve: " + "; ".join(problems))
    return raw


def _fingerprint(st: os.stat_result) -> str:
    """Stands in for a checksum: what the deep index compares to see whether a file changed."""
    return f"stat:{st.st_size}:{st.st_mtime_ns}:{st.st_ino}"


# --------------------------------------------------------------------------- the store


class LocalStore:
    """What :class:`~nc_interface.upstream.Store` answers, for the files of a local release.

    Every file of the release is there or not: ``present`` or ``absent`` (``damaged`` for a file
    that leads outside the release or is no regular file).  ``root`` is a directory in the data
    directory for the cache of the deep index; the release's own directory is never written to.
    """

    def __init__(self, source: LocalSource, cache_root: Path):
        self._source = source
        self.root = cache_root
        with contextlib.suppress(OSError):  # no cache, then: the deep index reads the files each start
            self.root.mkdir(parents=True, exist_ok=True)

    def close(self) -> None:
        """Nothing to close (no manifest database)."""

    def info(self, relpath: str) -> FileInfo:
        return self._source.file_info(relpath)

    def status(self, relpath: str) -> str:
        return self.info(relpath).status

    def statuses(self, relpaths: Iterable[str]) -> dict[str, str]:
        return {relpath: self.status(relpath) for relpath in relpaths}

    def list(self, prefix: str = "", status: str | None = PRESENT) -> list[FileInfo]:
        return self._source.files(prefix, status)

    def present_files(self, prefix: str) -> list[FileInfo]:
        return self.list(prefix, PRESENT)

    def read(self, relpath: str) -> bytes:
        data = self._source.get_bytes(relpath)
        if data is None:
            raise FileNotFoundError(relpath)
        return data

    def summary(self) -> dict[str, Any]:
        infos = self.list("", None)
        present = [i for i in infos if i.status == PRESENT]
        size = sum(i.raw_bytes for i in present)
        return {
            "files": len(present),
            "raw_bytes": size,
            "stored_bytes": size,
            "absent": 0,
            "damaged": sum(1 for i in infos if i.status == DAMAGED),
        }


# --------------------------------------------------------------------------- the source


class LocalSource:
    """A local release, read-only from its directory: the parts of
    :class:`~nc_interface.upstream.CommunitySource` the service uses, without any network."""

    kind = "local"
    #: Local communities have no page in Goodfire's explorer: summaries and details carry ``url`` null.
    explorer_links = False

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        root: str | os.PathLike[str] | None = None,
        json_cache_size: int = 48,
    ):
        self.settings = settings or Settings.from_env()
        where = root if root is not None else self.settings.local_release
        if where is None:
            raise LocalReleaseError("no local release given (NC_LOCAL_RELEASE=DIR or --local DIR)")
        #: The release directory (resolved).  Never part of an answer of the server.
        self.root = Path(where).expanduser().resolve()
        self.manifest = read_release_manifest(self.root)
        self.name: str = self.manifest["name"]
        self._release_id: str = self.manifest["release_id"]
        self._json = _Lru(json_cache_size)
        self._store: LocalStore | None = None
        self._store_lock = threading.Lock()
        #: Always 0: a local release never makes a request.
        self.network_requests = 0

    # ------------------------------------------------------------------ identity

    def close(self) -> None:
        if self._store is not None:
            self._store.close()

    def __enter__(self) -> LocalSource:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    @property
    def release_url(self) -> None:
        """None: the release has no URL, and its directory does not leave the server."""
        return None

    @property
    def release_id(self) -> str:
        return self._release_id

    @property
    def source_name(self) -> str:
        """``source`` of ``GET /api/v1/info``: ``local:<name>``."""
        return f"local:{self.name}"

    def explorer_url(self) -> None:
        return None

    @property
    def geometry(self) -> tuple[int, int]:
        """``(n_layers, d_mlp)`` of the model the world was built from."""
        g = self.manifest["geometry"]
        return int(g["n_layers"]), int(g["d_mlp"])

    @property
    def thresholds(self) -> dict[str, float] | None:
        """The thresholds of the tests the release was built with (``tau_nec``, ``tau_suff``, ``tau_layer``)."""
        t = self.manifest.get("thresholds")
        return dict(t) if isinstance(t, dict) and t else None

    def local_info(self) -> dict[str, Any]:
        """The ``local`` object of ``GET /api/v1/info``."""
        return {
            "name": self.name,
            "built_at": self.manifest["built_at"],
            "decoded": self.manifest["decoded"],
            "caps": self.manifest["caps"],
        }

    @property
    def store(self) -> LocalStore:
        if self._store is None:
            with self._store_lock:
                if self._store is None:
                    digest = hashlib.sha1(str(self.root).encode("utf-8", "surrogateescape")).hexdigest()[:12]
                    cache = Path(self.settings.data_dir) / "local" / f"{self._release_id}-{digest}"
                    self._store = LocalStore(self, cache)
        return self._store

    # ------------------------------------------------------------------ files

    def _path(self, relpath: str) -> tuple[Path, Path]:
        """``(path, directory it must lie in)`` of a release file; ValueError for any other name."""
        check_relpath(relpath)
        if relpath == _INDEX:
            return self.root / _INDEX, self.root
        if relpath.startswith(_DETAIL_PREFIX) and relpath.endswith(".json"):
            cid = relpath[len(_DETAIL_PREFIX) : -len(".json")]
            if community_path(cid) == relpath:  # raises ValueError for an id that is none
                return self.root / "communities" / f"{cid}.json", self.root / "communities"
        raise ValueError(f"illegal release path: {relpath!r}")

    def _outside(self, relpath: str) -> DamagedFile:
        return DamagedFile(
            relpath,
            f"{relpath} of the local release {self.name!r} leads outside the release (a symbolic link) "
            "or is no regular file; it is not read",
        )

    def _real(self, relpath: str) -> Path | None:
        """The real location of a release file (None when it is not there); refuses one outside the release."""
        path, home = self._path(relpath)
        try:
            real = path.resolve(strict=True)
        except FileNotFoundError:
            return None
        except PermissionError:  # this server's user may not enter the directory: storage trouble, no link
            raise
        except (OSError, RuntimeError) as exc:  # a loop of links
            raise self._outside(relpath) from exc
        if real.parent != home:
            raise self._outside(relpath)
        return real

    def _stat(self, relpath: str) -> os.stat_result | None:
        real = self._real(relpath)
        if real is None:
            return None
        try:
            st = os.stat(real, follow_symlinks=False)
        except FileNotFoundError:
            return None
        if not stat.S_ISREG(st.st_mode):
            raise self._outside(relpath)
        return st

    def _read(self, relpath: str) -> tuple[bytes, str] | None:
        """``(bytes, fingerprint)`` of a release file, None when it is not there."""
        real = self._real(relpath)
        if real is None:
            return None
        limit = MAX_INDEX_BYTES if relpath == _INDEX else MAX_DETAIL_BYTES
        flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0)
        try:
            fd = os.open(real, flags)
        except FileNotFoundError:
            return None
        except PermissionError:  # this server's user may not read it (in Docker: uid 10001): storage trouble
            raise
        except OSError as exc:  # ELOOP: replaced by a link since it was resolved
            raise self._outside(relpath) from exc
        with os.fdopen(fd, "rb") as fh:
            st = os.fstat(fh.fileno())
            if not stat.S_ISREG(st.st_mode):
                raise self._outside(relpath)
            if st.st_size > limit:
                raise DamagedFile(
                    relpath,
                    f"{relpath} of the local release {self.name!r} is larger than "
                    f"{limit // (1024 * 1024)} MB; it is not read",
                )
            data = fh.read(limit + 1)
        if len(data) > limit:
            raise DamagedFile(relpath, f"{relpath} of the local release {self.name!r} grew while it was read")
        return data, _fingerprint(st)

    def file_info(self, relpath: str) -> FileInfo:
        """``present`` (size, a fingerprint of its version in ``sha256``) / ``absent`` / ``damaged`` (leads
        outside the release or is no regular file)."""
        check_relpath(relpath)
        try:
            st = self._stat(relpath)
        except DamagedFile:
            return FileInfo(relpath, DAMAGED)
        except ValueError:  # a path the release never has
            return FileInfo(relpath, ABSENT)
        if st is None:
            return FileInfo(relpath, ABSENT)
        return FileInfo(relpath, PRESENT, st.st_size, st.st_size, _fingerprint(st), st.st_mtime)

    def _relpaths(self) -> list[str]:
        """``index.json`` and every file in ``communities/`` whose name is a community id."""
        out = [_INDEX]
        try:
            with os.scandir(self.root / "communities") as entries:
                names = sorted(entry.name for entry in entries)
        except OSError:
            names = []
        for name in names:
            if not name.endswith(".json"):
                continue
            try:
                out.append(community_path(name[: -len(".json")]))
            except ValueError:
                continue  # a temporary file or another name that is no community
        return out

    def files(self, prefix: str = "", status: str | None = PRESENT) -> list[FileInfo]:
        """The release's files below ``prefix`` with the status ``status`` (None: any)."""
        out = []
        for relpath in self._relpaths():
            if relpath.startswith(prefix):
                info = self.file_info(relpath)
                if status is None or info.status == status:
                    out.append(info)
        return out

    def status(self, relpath: str) -> str:
        """``present`` / ``absent`` (``damaged``: leads outside the release)."""
        return self.file_info(relpath).status

    def can_fetch(self, remote: bool | None = None) -> bool:
        return False

    def no_fetch_reason(self, remote: bool | None = None) -> str:
        return LOCAL_NO_FETCH_REASON

    def get_bytes(
        self,
        relpath: str,
        *,
        remote: bool | None = None,
        refresh: bool = False,
        stop: threading.Event | None = None,
    ) -> bytes | None:
        """Raw bytes of a release file, None when the release has no such file (``remote``, ``refresh``
        and ``stop`` are accepted for the service's sake and change nothing: nothing is downloaded)."""
        found = self._read(relpath)
        if found is None:
            return self._missing(relpath)
        return found[0]

    def _missing(self, relpath: str) -> None:
        """None for a detail file the release does not have; a release without its index is damaged."""
        if relpath == _INDEX:
            raise DamagedFile(
                relpath,
                f"the local release {self.name!r} has no {_INDEX}; build it again "
                "(`communities local build ... --force`)",
            )
        return None

    def get_json(self, relpath: str, *, remote: bool | None = None, refresh: bool = False) -> Any:
        """Parsed JSON of a release file (read again when it changed on disk), None when it is not there."""
        cached = None if refresh else self._json.get(relpath)
        if cached is not None:
            fingerprint, value = cached
            try:
                st = self._stat(relpath)
            except DamagedFile:
                st = None
            if st is not None and _fingerprint(st) == fingerprint:
                return value
            self._json.drop(relpath)
        found = self._read(relpath)
        if found is None:
            return self._missing(relpath)
        data, fingerprint = found
        try:
            value = parse_json(data)
        except ValueError as exc:
            raise DamagedFile(
                relpath,
                f"{relpath} of the local release {self.name!r} is not valid JSON ({exc}); build the release again",
            ) from None
        self._json.put(relpath, (fingerprint, value))
        return value

    def get_index(self, name: str, *, remote: bool | None = None, refresh: bool = False) -> Any:
        return self.get_json(INDEX_FILES[name], refresh=refresh)

    def get_community_file(self, cid: str, *, remote: bool | None = None) -> Any:
        return self.get_json(community_path(cid))

    def fetch_many(
        self,
        relpaths: Iterable[str],
        *,
        refresh: bool = False,
        workers: int | None = None,
        on_result: Callable[[FetchResult], None] | None = None,
        should_stop: Callable[[], bool] | None = None,
    ) -> list[FetchResult]:
        """What is there (``present``) and what is not (``absent``); nothing is fetched."""
        out = []
        for relpath in dict.fromkeys(relpaths):
            try:
                status = self.status(relpath)
            except ValueError as exc:
                res = FetchResult(relpath, "error", error=str(exc))
            else:
                res = (
                    FetchResult(relpath, "error", error=str(self._outside(relpath)))
                    if status == DAMAGED
                    else FetchResult(relpath, status)
                )
            out.append(res)
            if on_result:
                on_result(res)
        return out


# --------------------------------------------------------------------------- checking a directory


#: What a detail file says about its community that its entry in index.json says too: `local build` writes both
#: from one record, so a difference means files of two builds (a release moved into --out in parts).
_SHARED_WITH_INDEX = ("name", "class", "gamma", "n_neurons")
#: How a release of files of two builds is to be put together again.
_TWO_BUILDS = (
    f"files of two builds (a release moves into a directory whole: {_INDEX}, communities/ and {MANIFEST_FILE} "
    "together)"
)


def _listed(names: list[str]) -> str:
    return ", ".join(names[:3]) + (f" and {len(names) - 3:,} more" if len(names) > 3 else "")


def check_release(root: str | os.PathLike[str], *, max_problems: int = 50) -> dict[str, Any]:
    """Validate a local release directory (``communities local check DIR``).

    Reads ``local-release.json``, ``index.json`` and every detail file and checks them against the
    models of :mod:`nc_interface.models` (what the server, the MCP server and the surfaces parse), and each
    detail file against its entry in the index: a file of another build (its ``build`` stamp, or for a
    release built before the stamps its name, class, gamma or neuron count) is a problem.
    The answer: ``ok``, ``problems`` (at most ``max_problems``, then a count of the rest),
    ``warnings``, and what was found (name, release id, communities, detail files, decoded).
    """
    from .catalog import Catalog
    from .models import CommunityDetail

    base = Path(root).expanduser()
    problems: list[str] = []
    warnings: list[str] = []
    report: dict[str, Any] = {"ok": False, "problems": problems, "warnings": warnings}

    def problem(text: str) -> None:
        problems.append(text)

    try:
        source = LocalSource(Settings(), root=base)
    except LocalReleaseError as exc:
        problem(str(exc))
        return report
    manifest = source.manifest
    report.update(name=source.name, release_id=source.release_id, decoded=manifest["decoded"])
    try:
        index = source.get_index("index")
    except DamagedFile as exc:
        problem(str(exc))
        return report
    except OSError as exc:  # no permission: what the server would report as storage trouble
        problem(f"{_INDEX} cannot be read: {exc.strerror or exc}")
        return report
    if not isinstance(index, dict) or not isinstance(index.get("communities"), list):
        problem(f"{_INDEX} has no 'communities' list")
        return report
    catalog = Catalog.from_index(index, release_url=None, release_id=source.release_id, explorer_links=False)
    entries = {str(e.get("id")): e for e in index["communities"] if isinstance(e, dict)}
    report["communities"] = len(catalog)
    if isinstance(index.get("model"), str) and CONTROL_LINE.search(index["model"]):
        problem(f"{_INDEX}: model holds control characters (`local build` writes none)")
    if catalog.skipped:
        problem(f"{_INDEX}: {catalog.skipped} entries cannot be read")
    if len(catalog) != len(index["communities"]) - catalog.skipped:
        problem(f"{_INDEX}: some ids appear more than once")
    listed = manifest.get("communities")
    if isinstance(listed, int) and listed != len(catalog):
        problem(f"{MANIFEST_FILE} counts {listed} communities, {_INDEX} has {len(catalog)}")
    stats = index.get("stats") if isinstance(index.get("stats"), dict) else {}
    if stats.get("communities") not in (None, len(catalog)):
        problem(f"{_INDEX}: stats.communities is {stats.get('communities')}, the list has {len(catalog)}")
    # Every file of one build carries its stamp (none: a release built before the stamps).
    stamp = index.get("build")
    if manifest.get("build") != stamp:
        problem(f"{MANIFEST_FILE} and {_INDEX} are {_TWO_BUILDS}")
    other_build: list[str] = []
    n_layers, d_mlp = source.geometry
    hubs = {
        (h.get("layer"), h.get("idx"))
        for h in manifest.get("hubs") or []
        if isinstance(h, dict) and h.get("layer") is not None
    }
    try:
        files = {info.relpath: info for info in source.files(_DETAIL_PREFIX, None)}
    except OSError as exc:
        problem(f"{_DETAIL_PREFIX} cannot be read: {exc.strerror or exc}")
        return report
    for info in files.values():
        if info.status == DAMAGED:
            problem(str(source._outside(info.relpath)))
    detail_ids = {relpath[len(_DETAIL_PREFIX) : -len(".json")] for relpath in files}
    for extra in sorted(detail_ids - {c.id for c in catalog}, key=lambda c: (len(c), c)):
        warnings.append(f"communities/{extra}.json is not in {_INDEX}")
    keys: dict[str, str] = {}
    read = 0
    prompts_with_controls = 0
    for summary in catalog:
        relpath = community_path(summary.id)
        try:
            raw = source.get_json(relpath)
        except DamagedFile as exc:
            problem(str(exc))
            continue
        except OSError as exc:
            problem(f"{relpath} cannot be read: {exc.strerror or exc}")
            continue
        if raw is None:
            problem(f"{relpath} is missing (the community is in {_INDEX})")
            continue
        if not isinstance(raw, dict):
            problem(f"{relpath} is not a JSON object")
            continue
        read += 1
        if str(raw.get("id")) != summary.id:
            problem(f"{relpath}: id is {raw.get('id')!r}")
        try:
            detail = CommunityDetail.from_files(summary, raw, catalog.class_names, explorer=False)
        except Exception as exc:  # noqa: BLE001 - any failure of the models is what the check reports
            problem(f"{relpath} does not fit the detail model: {type(exc).__name__}: {exc}"[:500])
            continue
        if raw.get("format") != "compact-v2":
            problem(f"{relpath}: format is {raw.get('format')!r}, expected 'compact-v2'")
        entry = entries.get(summary.id) or {}
        differs = [k for k in _SHARED_WITH_INDEX if k in entry and k in raw and entry[k] != raw[k]]
        if raw.get("build") != stamp:
            other_build.append(relpath)
        elif differs:
            what = " and ".join([", ".join(differs[:-1]), differs[-1]] if len(differs) > 1 else differs)
            problem(f"{relpath} and its entry in {_INDEX} differ in {what}: {_TWO_BUILDS}")
        key = raw.get("member_key")
        if not isinstance(key, str) or not key:
            problem(f"{relpath}: member_key is missing")
        elif key in keys:
            problem(f"{relpath}: the same members as community {keys[key]} (member_key {key[:12]})")
        else:
            keys[key] = summary.id
        tax = detail.taxonomy
        texts = [("name", detail.name, CONTROL_LINE), ("description", detail.description, CONTROL_TEXT)]
        if tax is not None:
            texts += [
                (f"taxonomy.{k}", getattr(tax, k), CONTROL_LINE)
                for k in ("level1", "primary", "secondary", "function")
            ]
        for what, text, pattern in texts:
            if text and pattern.search(text):
                problem(
                    f"{relpath}: {what} holds control characters (a labels file of `local build` may not)"
                )
        # Corpus text may hold them (Goodfire's release does too); every surface shows them as ⟨U+…⟩.
        prompts_with_controls += sum(1 for p in detail.prompts if CONTROL_TEXT.search(p.text or ""))
        for n in detail.neurons:
            if not (0 <= n.layer < n_layers and 0 <= n.index < d_mlp):
                problem(f"{relpath}: neuron {n.id} lies outside the geometry {n_layers}x{d_mlp}")
                break
            if (n.layer, n.index) in hubs:
                problem(f"{relpath}: neuron {n.id} is an always-on hub, which no community contains")
                break
        if len(problems) > max_problems:
            break
    if other_build:
        verb = "is" if len(other_build) == 1 else "are"
        problem(f"{_listed(other_build)} {verb} of another build than {_INDEX}: {_TWO_BUILDS}")
    report["detail_files"] = read
    if prompts_with_controls:
        warnings.append(
            f"{prompts_with_controls:,} prompts hold control characters (from the corpus); the surfaces show "
            "them as ⟨U+…⟩ and the command line never prints them raw"
        )
    if len(problems) > max_problems:
        rest = len(problems) - max_problems
        del problems[max_problems:]
        problems.append(f"... and {rest} more")
    report["ok"] = not problems
    return report


__all__ = [
    "LOCAL_FORMAT",
    "LOCAL_MIRROR_REFUSAL",
    "LOCAL_NO_FETCH_REASON",
    "MANIFEST_FILE",
    "LocalReleaseError",
    "LocalSource",
    "LocalStore",
    "check_release",
    "read_release_manifest",
    "validate_manifest",
]
