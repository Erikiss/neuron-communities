"""Access to the published community files: a polite HTTP client in front of a local mirror.

The published community explorer is a static site.  Every piece of data is a JSON file
below one immutable *release* prefix, so a file that was fetched once never
has to be fetched again.  :class:`CommunitySource` therefore works read-through:

* a file that is in the local store is served from disk,
* a file that is not is fetched once (rate limited), stored gzip-compressed
  and served,
* a file that upstream does not have is remembered as absent.

The class is synchronous and thread-safe; the API server calls it from its
worker threads and the mirror tool from a small thread pool.
"""

from __future__ import annotations

import contextlib
import errno
import gzip
import hashlib
import html
import json
import logging
import math
import os
import re
import sqlite3
import threading
import time
import zlib
from collections import OrderedDict
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass, replace
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import httpx

from .config import ALLOWED_RELEASE_HOSTS, KNOWN_RELEASE_URL, PAGE_URL, Settings, release_id

_log = logging.getLogger("nc_interface")

# --------------------------------------------------------------------------- paths

#: Global files (one per release).
INDEX_FILES: dict[str, str] = {
    "index": "index.json",
}

#: Per-community file, keyed by community id (a string of digits such as ``228121``).
COMMUNITY_FILE = "communities/{cid}.json"

_SAFE_RELPATH = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_./-]*\.json")
_SAFE_CID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}")
#: The global index files: never remembered as absent on disk (a stray answer must not disable the installation).
_INDEX_PATHS = frozenset(INDEX_FILES.values())
#: ``<div id="community-explorer" data-assets="https://static.goodfire.ai/neuron-communities/<release>/">``
_ASSETS_ATTR = re.compile(r'data-assets="([^"]+)"')


def community_path(cid: str) -> str:
    """Relative path of a community's detail file; rejects ids that could leave the release."""
    if not isinstance(cid, str) or not _SAFE_CID.fullmatch(cid):
        raise ValueError(f"illegal community id: {cid!r}")
    return COMMUNITY_FILE.format(cid=cid)


def check_relpath(relpath: str) -> str:
    """Reject anything that is not a plain relative JSON path inside the release."""
    if (
        not isinstance(relpath, str)
        or not _SAFE_RELPATH.fullmatch(relpath)
        or ".." in relpath
        or "//" in relpath
    ):
        raise ValueError(f"illegal release path: {relpath!r}")
    return relpath


# --------------------------------------------------------------------------- errors


class CommunitiesError(Exception):
    """Base class of everything this package raises on purpose."""


class UpstreamError(CommunitiesError):
    """The upstream server could not be reached or answered unexpectedly."""


class UpstreamBusy(UpstreamError):
    """Upstream asked us to wait longer than we are willing to (or the shared pause is still running).

    ``retry_after`` is how many seconds the pause still runs, where that is known (the REST API sends it on
    as Retry-After): every request of this source waits for that pause, so asking sooner is in vain.
    """

    def __init__(self, message: str, retry_after: float | None = None):
        super().__init__(message)
        self.retry_after = retry_after


class DamagedFile(CommunitiesError):
    """A mirrored file is cut off or unreadable, and fetching a fresh copy is not possible now."""

    def __init__(self, relpath: str, message: str | None = None):
        super().__init__(
            message
            or f"{relpath} is damaged in the local mirror (cut off or unreadable) and cannot be fetched "
            "again while offline; it is replaced by the next online download"
        )
        self.relpath = relpath


class Refused(PermissionError):
    """A request this server refuses on purpose (mirror jobs switched off, offline, a local release that has
    nothing to download): HTTP 403 ``forbidden``.

    The operating system's PermissionError (a file or directory the server may not read or write) is no
    refusal but trouble with the data directory: the server logs it with its path and answers
    :data:`STORAGE_TROUBLE` (HTTP 503 ``storage``), which names no path.
    """


#: What a client learns when the server cannot read or write its data directory, or the directory of the local
#: release it serves (the path goes to the log).
STORAGE_TROUBLE = "the server cannot read or write its data directory or local release; see the server log"


class Cancelled(CommunitiesError):
    """A transfer was stopped on request (Ctrl-C, a cancelled job) before it finished."""

    def __init__(self) -> None:
        super().__init__("cancelled")


#: Why a file that is not mirrored is not fetched (see :meth:`CommunitySource.no_fetch_reason`).
OFFLINE_REASON = "offline mode is on (NC_OFFLINE=1 / --offline): nothing is downloaded"
NO_REMOTE_FETCH_REASON = "fetching files on demand is switched off on this server (NC_ALLOW_REMOTE_FETCH=0)"
MIRROR_ONLY_REASON = "this request reads only the local mirror (it downloads nothing)"
#: A finished mirror on a read-only mount (see :attr:`Store.read_only`): a download could not be kept, so none
#: is made (it would be repeated on every request).  Names no path; the log does.
READ_ONLY_REASON = "the data directory is read-only for this server: nothing fetched could be kept"


class NotMirrored(CommunitiesError):
    """The file is not in the local mirror and fetching it is not allowed; ``reason`` says why not."""

    def __init__(self, relpath: str, reason: str = NO_REMOTE_FETCH_REASON):
        super().__init__(f"{relpath} is not in the local mirror and {reason}")
        self.relpath = relpath
        self.reason = reason


# --------------------------------------------------------------------------- rate limiting


class RateLimiter:
    """Token bucket shared by all threads: at most ``rate`` acquisitions per second.

    ``burst`` (default 1) is how many may go at once after a quiet spell: with 1, acquisitions are
    ``1 / rate`` apart from the very first on, also at the start of a mirror and after a pause, so
    "4 requests per second" never means four at once.  A rate of 0 or less does not limit (a building
    block for tests; :class:`~nc_interface.config.Settings` refuses such a rate for upstream requests).
    """

    def __init__(self, rate: float, burst: int | None = None):
        self.rate = float(rate)
        self.capacity = float(burst if burst is not None else 1)
        self._tokens = self.capacity
        self._stamp = time.monotonic()
        self._lock = threading.Lock()

    def acquire(self) -> None:
        if self.rate <= 0:
            return
        while True:
            with self._lock:
                now = time.monotonic()
                self._tokens = min(self.capacity, self._tokens + (now - self._stamp) * self.rate)
                self._stamp = now
                if self._tokens >= 1.0:
                    self._tokens -= 1.0
                    return
                wait = (1.0 - self._tokens) / self.rate
            time.sleep(wait)


# --------------------------------------------------------------------------- local store

PRESENT = "present"
ABSENT = "absent"
UNKNOWN = "unknown"
#: A file that was mirrored but is cut off or unreadable.  It stays until a fresh copy replaces it.
DAMAGED = "damaged"


@dataclass(frozen=True)
class FileInfo:
    relpath: str
    status: str
    raw_bytes: int = 0
    stored_bytes: int = 0
    sha256: str = ""
    fetched_at: float = 0.0


#: Errors that mean the content of a stored file is damaged (cut short, not gzip, bad checksum).  Other
#: OS errors (too many open files, I/O trouble) are passing troubles of this moment, not of the file.
_DAMAGED = (EOFError, zlib.error, gzip.BadGzipFile)


def _read_only(exc: sqlite3.OperationalError) -> bool:
    """Whether SQLite refused to write because the database (or its directory) is read-only."""
    name = getattr(exc, "sqlite_errorname", "")  # Python 3.11+
    return name.startswith("SQLITE_READONLY") if name else "readonly" in str(exc).lower()


#: What the operating system answers when a file may not be written at all (not a passing trouble like a full
#: disk): permissions, a read-only file system.
_REFUSED = frozenset({errno.EACCES, errno.EPERM, errno.EROFS})


def _json_like(raw: bytes) -> bool:
    """A cheap test that ``raw`` is a JSON object or array (catches HTML pages and cut-off bodies)."""
    body = raw.strip().removeprefix(b"\xef\xbb\xbf").strip()
    return bool(body) and body[:1] in (b"{", b"[") and body[-1:] in (b"}", b"]")


def _dirs_writable(files_dir: Path) -> bool:
    """Whether this process may store files in ``files_dir`` and in each directory in it."""
    dirs = [files_dir]
    with contextlib.suppress(OSError), os.scandir(files_dir) as entries:
        dirs += [Path(e.path) for e in entries if e.is_dir(follow_symlinks=False)]
    return all(os.access(d, os.W_OK | os.X_OK) for d in dirs)


def _manifest_writable(root: Path, path: Path) -> bool:
    """Whether this process may write the manifest ``path`` in ``root``: the directory (where SQLite keeps the
    -wal and -shm files of a manifest in WAL mode) and those of its files that exist."""
    if not os.access(root, os.W_OK):
        return False
    return all(
        os.access(p, os.W_OK)
        for p in (Path(f"{path}{suffix}") for suffix in ("", "-wal", "-shm"))
        if p.exists()
    )


class Store:
    """Gzip-compressed files of one release plus a small SQLite manifest.

    The manifest is a cache of what is on disk, not the truth: a file it calls
    present is checked against its recorded size before it is trusted, a file
    on disk that it does not know is checked and adopted, and a damaged
    manifest is set aside and rebuilt.

    A directory this process may not write (a finished mirror on a read-only mount) is read through a copy
    of its manifest in memory (``read_only``): what the process learns stays in memory, and storing a file
    fails as the directory says (:class:`CommunitySource` therefore fetches nothing for it).  That is decided
    before the manifest is opened, from the permissions of the directory and of the manifest's files, and
    again whenever SQLite refuses a write as read-only (a manifest whose -wal and -shm files were left
    behind reads fine and fails only at its first write).  The files may be the only part this process may
    not write (``files_read_only``: a mirror that root made in a container, files protected on purpose):
    decided when the store opens, from files/ and the directories in it, and again when a file write is
    refused.  Either way nothing fetched could be kept (``can_store``).
    """

    def __init__(self, root: Path):
        self.root = Path(root)
        self.files_dir = self.root / "files"
        self.files_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self.rebuilt_from: str | None = None  # name of a damaged manifest that was set aside
        self.read_only = False  # the manifest is a copy in memory (see :meth:`_manifest_in_memory`)
        #: Files cannot be stored: files/ or a directory in it is read-only for this process (see :meth:`write`).
        self.files_read_only = False
        self._adopting: dict[str, threading.Lock] = {}
        self._db = self._open_manifest()
        self.files_read_only = not self._files_writable()
        if self.files_read_only and not self.read_only:  # a read-only manifest has said so already
            _log.warning(
                "files cannot be stored in %s: a directory there is read-only for this process",
                self.files_dir,
            )

    @property
    def can_store(self) -> bool:
        """Whether a file fetched now could be kept: neither the manifest nor the directories of the files are
        read-only for this process."""
        return not (self.read_only or self.files_read_only)

    def _files_writable(self) -> bool:
        """Whether this process may store files: in files/ and in each directory in it (where a file is written
        next to its final name and moved there)."""
        return _dirs_writable(self.files_dir)

    def _writable(self, path: Path) -> bool:
        """Whether this process may write the manifest ``path``: its directory (where SQLite keeps the -wal and
        -shm files of a manifest in WAL mode) and those of its files that exist."""
        return _manifest_writable(self.root, path)

    @staticmethod
    def could_store(root: Path) -> bool:
        """:attr:`can_store` of a store in ``root`` as far as it shows without opening one (nothing is made or
        written there): the manifest and the directories of the files are writable for this process, or not
        made yet in a directory that is.  A manifest that SQLite refuses to write shows only when it opens."""
        if not root.is_dir():
            path = root
            while not path.exists() and path.parent != path:
                path = path.parent
            return os.access(path, os.W_OK | os.X_OK)
        if not _manifest_writable(root, root / "manifest.sqlite"):
            return False
        files = root / "files"
        return _dirs_writable(files) if files.is_dir() else os.access(root, os.W_OK | os.X_OK)

    def _open_manifest(self) -> sqlite3.Connection:
        path = self.root / "manifest.sqlite"
        if not self._writable(path):
            # Decided before SQLite opens it: a manifest whose -wal and -shm files were left behind (a copy of
            # a mirror that was in use, a volume another container writes) opens and reads fine and fails only
            # at the first write, in the middle of a request.
            return self._manifest_in_memory(
                path, "the directory or the manifest is read-only for this process"
            )
        try:
            db = sqlite3.connect(path, check_same_thread=False, timeout=30)
        except sqlite3.OperationalError as exc:  # there is none, and it cannot be made here
            if path.exists() or os.access(self.root, os.W_OK):
                raise
            return self._manifest_in_memory(path, exc)
        try:
            self._prepare(db)
            return db
        except sqlite3.OperationalError as exc:
            db.close()
            if _read_only(exc):  # a manifest in WAL mode is written even to be read, unless it is immutable
                return self._manifest_in_memory(path, exc)
            raise  # locked, disk full, I/O trouble: a problem of the moment, not of the manifest
        except (
            sqlite3.DatabaseError
        ) as exc:  # not a database, malformed, failed check: the manifest is damaged
            db.close()
            damaged: Exception = exc
        # Keep the damaged manifest for inspection and start a new one; the files are adopted again on demand.
        stamp = time.strftime("%Y%m%d-%H%M%S")
        for suffix in ("", "-wal", "-shm"):
            old = Path(f"{path}{suffix}")
            if old.exists():
                old.replace(old.with_name(f"{old.name}.damaged-{stamp}"))
        self.rebuilt_from = f"manifest.sqlite.damaged-{stamp} ({damaged})"
        db = sqlite3.connect(path, check_same_thread=False, timeout=30)
        self._prepare(db)
        return db

    def _manifest_in_memory(
        self, path: Path, why: object, current: sqlite3.Connection | None = None
    ) -> sqlite3.Connection:
        """A copy in memory of the manifest of a directory this process may not write.

        Copied from ``current`` (the connection that was just refused a write: it reads the -wal file too), or
        else read from the file: read-only first, which takes in what a -wal file left behind holds (it needs
        the -shm file next to it), then as immutable, which SQLite reads without writing anything next to the
        file but without the -wal file.  Without a usable manifest the copy starts empty and the files are
        adopted on demand.
        """
        sources: list[Callable[[], sqlite3.Connection]] = []
        if current is not None:
            sources.append(lambda: current)
        if path.exists():
            uri = path.resolve().as_uri()
            sources += [
                lambda: sqlite3.connect(f"{uri}?mode=ro", uri=True),
                lambda: sqlite3.connect(f"{uri}?mode=ro&immutable=1", uri=True),
            ]
        db = None
        for opened in sources:
            copy = sqlite3.connect(":memory:", check_same_thread=False)
            try:
                source = opened()
                try:
                    source.backup(copy)
                finally:
                    if source is not current:
                        source.close()
                self._prepare(copy)
            except sqlite3.DatabaseError as exc:  # unreadable this way (CANTOPEN without -shm), or damaged
                _log.warning("the manifest %s cannot be copied this way (%s)", path, exc)
                copy.close()
                continue
            db = copy
            break
        if db is None:
            if sources:
                _log.warning("the manifest %s cannot be read: its files are adopted again", path)
            db = sqlite3.connect(":memory:", check_same_thread=False)
            self._prepare(db)
        _log.warning(
            "the manifest %s cannot be written (%s): it is read from a copy in memory, and files cannot be "
            "stored in %s",
            path,
            why,
            self.root,
        )
        self.read_only = True
        return db

    def _commit_write(self, sql: str, args: Sequence[Any]) -> sqlite3.Cursor:
        """Run one writing statement on the manifest and commit it (the caller holds ``_lock``).

        A manifest that SQLite turns out unable to write (read-only, also one that opened fine because its
        -wal and -shm files were there) gives way to a copy in memory, once, and the statement runs there:
        the request goes on as on a read-only mount, instead of failing on bookkeeping.
        """
        try:
            cursor = self._db.execute(sql, args)
            self._db.commit()
            return cursor
        except sqlite3.OperationalError as exc:
            if self.read_only or not _read_only(exc):
                raise
            with contextlib.suppress(sqlite3.Error):
                self._db.rollback()
            current = self._db
            self._db = self._manifest_in_memory(self.root / "manifest.sqlite", exc, current)
            with contextlib.suppress(sqlite3.Error):
                current.close()
        cursor = self._db.execute(sql, args)
        self._db.commit()
        return cursor

    @staticmethod
    def _prepare(db: sqlite3.Connection) -> None:
        deadline = time.monotonic() + 30
        while True:  # several processes opening a fresh store at once: the WAL switch may meet a lock
            try:
                db.execute("PRAGMA journal_mode=WAL")
                break
            except sqlite3.OperationalError as exc:
                if "locked" not in str(exc).lower() or time.monotonic() > deadline:
                    raise
                time.sleep(0.05)
        db.execute("PRAGMA synchronous=NORMAL")
        db.execute(
            """CREATE TABLE IF NOT EXISTS files(
                   relpath TEXT PRIMARY KEY,
                   status TEXT NOT NULL,
                   raw_bytes INTEGER NOT NULL DEFAULT 0,
                   stored_bytes INTEGER NOT NULL DEFAULT 0,
                   sha256 TEXT NOT NULL DEFAULT '',
                   fetched_at REAL NOT NULL DEFAULT 0)"""
        )
        db.commit()
        check = db.execute("PRAGMA quick_check").fetchone()
        if not check or check[0] != "ok":
            raise sqlite3.DatabaseError(f"manifest check failed: {check[0] if check else 'no answer'}")

    def close(self) -> None:
        with self._lock:
            self._db.close()

    def _file(self, relpath: str) -> Path:
        return self.files_dir / (check_relpath(relpath) + ".gz")

    def _check(self, relpath: str, stored_bytes: int) -> str:
        """State of the file behind a present row: present, damaged (other size) or unknown (gone).

        Other OS errors (no descriptors, I/O trouble) are raised: they say nothing about the file.
        """
        try:
            size = self._file(relpath).stat().st_size
        except FileNotFoundError:
            return UNKNOWN
        return PRESENT if stored_bytes <= 0 or size == stored_bytes else DAMAGED

    def _row(self, relpath: str) -> FileInfo | None:
        with self._lock:
            row = self._db.execute(
                "SELECT relpath,status,raw_bytes,stored_bytes,sha256,fetched_at FROM files WHERE relpath=?",
                (relpath,),
            ).fetchone()
        return FileInfo(*row) if row else None

    def _adopt(self, relpath: str) -> FileInfo:
        """A file on disk that the manifest does not know (a rebuilt manifest, a copied data dir): record it.

        Only the file's size is taken now (cheap enough for 30,000 files); its
        content is checked when it is first read, where a damaged copy is marked
        and replaced (see :meth:`CommunitySource.get_bytes`), and the raw size and
        checksum are filled in then.  One caller at a time per file.
        """
        with self._lock:
            lock = self._adopting.setdefault(relpath, threading.Lock())
        try:
            with lock:
                known = self._row(relpath)
                if known is not None:
                    return known
                try:
                    stat = self._file(relpath).stat()
                except FileNotFoundError:
                    return FileInfo(relpath, UNKNOWN)
                info = FileInfo(relpath, PRESENT, 0, stat.st_size, "", stat.st_mtime)
                self._record(info)
                return info
        finally:
            with self._lock:
                self._adopting.pop(relpath, None)

    def complete(self, relpath: str, raw: bytes) -> None:
        """Fill in the raw size and checksum of an adopted file once its content has been read."""
        with self._lock:
            self._commit_write(
                "UPDATE files SET raw_bytes=?, sha256=? WHERE relpath=? AND status=? AND sha256=''",
                (len(raw), hashlib.sha256(raw).hexdigest(), relpath, PRESENT),
            )

    def record_damage(self, info: FileInfo) -> bool:
        """The file behind the present row ``info`` is damaged (another size than recorded, cut short,
        unreadable): remember it as damaged.  Whether the row was marked.

        Only that very row changes, so a fresh copy that another thread or process recorded
        meanwhile stays present (and False is returned).  The file stays until a fresh copy replaces it.
        """
        with self._lock:
            cursor = self._commit_write(
                "UPDATE files SET status=? WHERE relpath=? AND status=? AND stored_bytes=? AND sha256=?",
                (DAMAGED, info.relpath, PRESENT, info.stored_bytes, info.sha256),
            )
            return cursor.rowcount > 0

    def info(self, relpath: str) -> FileInfo:
        info = self._row(relpath)
        if info is None:
            return self._adopt(relpath) if self._file(relpath).exists() else FileInfo(relpath, UNKNOWN)
        if info.status == PRESENT:
            state = self._check(relpath, info.stored_bytes)
            if state == UNKNOWN:
                self._drop_row(relpath)  # deleted behind our back
                return FileInfo(relpath, UNKNOWN)
            if state == DAMAGED:
                self.record_damage(info)
                return replace(info, status=DAMAGED)
        return info

    def status(self, relpath: str) -> str:
        return self.info(relpath).status

    def statuses(self, relpaths: Iterable[str]) -> dict[str, str]:
        """Status of many files at once (present rows are checked against the files on disk)."""
        wanted = list(relpaths)
        out = dict.fromkeys(wanted, UNKNOWN)
        rows: dict[str, FileInfo] = {}
        with self._lock:
            for i in range(0, len(wanted), 500):
                chunk = wanted[i : i + 500]
                marks = ",".join("?" * len(chunk))
                for row in self._db.execute(
                    "SELECT relpath,status,raw_bytes,stored_bytes,sha256,fetched_at FROM files "
                    f"WHERE relpath IN ({marks})",
                    chunk,
                ):
                    rows[row[0]] = FileInfo(*row)
        for relpath in wanted:
            info = rows.get(relpath)
            if info is None:
                if self._file(relpath).exists():
                    out[relpath] = self._adopt(relpath).status
            elif info.status == PRESENT:
                state = self._check(relpath, info.stored_bytes)
                if state == UNKNOWN:
                    self._drop_row(relpath)
                elif state == DAMAGED:
                    self.record_damage(info)
                out[relpath] = state
            else:
                out[relpath] = info.status
        return out

    def present_files(self, prefix: str) -> list[FileInfo]:
        """The stored files below the directory ``prefix`` (e.g. ``communities/``) that are really there.

        The manifest is not taken on trust: a present row whose file is gone loses its row, one
        whose file has another size is recorded as damaged, and files on disk that the manifest
        does not know (a copied data directory, a volume filled by copying, a rebuilt manifest)
        are adopted.  That takes a directory scan and one ``stat`` per file, cheap for the few
        thousand files of a release; adopted files are checked when they are first read.
        """
        rows = {info.relpath: info for info in self.list(prefix, None)}
        out: list[FileInfo] = []
        for relpath, info in rows.items():
            if info.status != PRESENT:
                continue
            try:
                state = self._check(relpath, info.stored_bytes)
            except OSError:  # no descriptors, I/O trouble: says nothing about the file
                state = PRESENT  # trust the row this time
            if state == PRESENT:
                out.append(info)
            elif state == UNKNOWN:
                self._drop_row(relpath)
            else:
                self.record_damage(info)
        for relpath in self._on_disk(prefix):
            if relpath in rows:  # known: checked above (a damaged or absent mark stays as it is)
                continue
            try:
                info = self._adopt(relpath)
            except OSError:
                continue
            if info.status == PRESENT:
                out.append(info)
        return sorted(out, key=lambda info: info.relpath)

    def _on_disk(self, prefix: str) -> list[str]:
        """Release paths of the files stored directly in the directory ``prefix``, in the manifest or not."""
        out = []
        try:
            with os.scandir(self.files_dir / prefix) as entries:
                for entry in entries:
                    if not entry.name.endswith(".json.gz"):
                        continue
                    relpath = prefix + entry.name[: -len(".gz")]
                    try:
                        # leaves out temporary files and other names that are no release path
                        check_relpath(relpath)
                        if entry.is_file():
                            out.append(relpath)
                    except (ValueError, OSError):
                        continue
        except OSError:  # nothing stored there yet, or not readable now
            return []
        return out

    def read(self, relpath: str) -> bytes:
        with gzip.open(self._file(relpath), "rb") as fh:
            return fh.read()

    def write(self, relpath: str, raw: bytes) -> FileInfo:
        """Store a file.  A write the operating system refuses for good (permissions, a read-only file system)
        makes the store read-only for files (``files_read_only``): nothing more is fetched to be stored here."""
        path = self._file(relpath)
        tmp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            with open(tmp, "wb") as fh:
                with gzip.GzipFile(fileobj=fh, mode="wb", compresslevel=6, mtime=0) as gz:
                    gz.write(raw)
                fh.flush()
                os.fsync(fh.fileno())  # a power cut must not leave a cut-off file behind a "present" row
            os.replace(tmp, path)
        except BaseException as exc:
            with contextlib.suppress(OSError):
                tmp.unlink()
            if isinstance(exc, OSError) and exc.errno in _REFUSED and not self.files_read_only:
                self.files_read_only = True
                _log.warning(
                    "files cannot be stored in %s (%s): nothing more is fetched to be kept",
                    self.files_dir,
                    exc,
                )
            raise
        info = FileInfo(
            relpath, PRESENT, len(raw), path.stat().st_size, hashlib.sha256(raw).hexdigest(), time.time()
        )
        self._record(info)
        return info

    def mark_absent(self, relpath: str) -> None:
        self._record(FileInfo(check_relpath(relpath), ABSENT, fetched_at=time.time()))

    def mark_damaged(self, relpath: str, *, sha256: str | None = None) -> bool:
        """Remember that the stored copy is unusable; the file stays until a fresh copy replaces it.

        With ``sha256`` (the checksum of the content found unusable) only a present row with that
        checksum is marked, so a fresh copy recorded meanwhile stays present.  Whether a row was marked.
        """
        check_relpath(relpath)
        if sha256 is None:
            self._record(FileInfo(relpath, DAMAGED, fetched_at=time.time()))
            return True
        with self._lock:
            cursor = self._commit_write(
                "UPDATE files SET status=? WHERE relpath=? AND status=? AND sha256=?",
                (DAMAGED, relpath, PRESENT, sha256),
            )
            return cursor.rowcount > 0

    def _drop_row(self, relpath: str) -> None:
        with self._lock:
            self._commit_write("DELETE FROM files WHERE relpath=?", (relpath,))

    def forget(self, relpath: str) -> None:
        """Remove the row and the file."""
        self._drop_row(relpath)
        self._file(relpath).unlink(missing_ok=True)

    def _record(self, info: FileInfo) -> None:
        with self._lock:
            self._commit_write(
                "INSERT OR REPLACE INTO files(relpath,status,raw_bytes,stored_bytes,sha256,fetched_at) "
                "VALUES(?,?,?,?,?,?)",
                (info.relpath, info.status, info.raw_bytes, info.stored_bytes, info.sha256, info.fetched_at),
            )

    def list(self, prefix: str = "", status: str | None = PRESENT) -> list[FileInfo]:
        sql = "SELECT relpath,status,raw_bytes,stored_bytes,sha256,fetched_at FROM files WHERE relpath LIKE ? ESCAPE '\\'"
        like = prefix.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_") + "%"
        args: list[Any] = [like]
        if status:
            sql += " AND status=?"
            args.append(status)
        with self._lock:
            rows = self._db.execute(sql + " ORDER BY relpath", args).fetchall()
        return [FileInfo(*r) for r in rows]

    def summary(self) -> dict[str, Any]:
        with self._lock:
            rows = self._db.execute(
                "SELECT status,COUNT(*),COALESCE(SUM(raw_bytes),0),COALESCE(SUM(stored_bytes),0) "
                "FROM files GROUP BY status"
            ).fetchall()
        out: dict[str, Any] = {"files": 0, "raw_bytes": 0, "stored_bytes": 0, "absent": 0, "damaged": 0}
        for status, count, raw, stored in rows:
            if status == PRESENT:
                out.update(files=count, raw_bytes=raw, stored_bytes=stored)
            elif status in (ABSENT, DAMAGED):
                out[status] = count
        if self.rebuilt_from:
            out["manifest_rebuilt_from"] = self.rebuilt_from
        return out


# --------------------------------------------------------------------------- the source

#: A bulk fetch stops when this many files in a row failed (upstream down, blocking us, or a portal in the way).
BREAKER_FAILURES = 12
#: Longest pause honoured when upstream asks to slow down (Retry-After); a longer request ends the run.
MAX_PAUSE_SECONDS = 600.0
#: Longest pause a single read (an API request) waits for before it answers "try again later".
_READ_PAUSE_SECONDS = 10.0
#: A file whose fresh upstream copy did not parse either is not downloaded again for this long (seconds).
UNPARSEABLE_HOLD_SECONDS = 3600.0
#: Local errors after which no further file is requested in a bulk fetch (the disk cannot take more).
_FATAL_DISK = frozenset(
    code
    for code in (errno.ENOSPC, errno.EROFS, errno.EACCES, errno.EPERM, getattr(errno, "EDQUOT", None))
    if code
)


def _os_error(exc: OSError) -> str:
    """An error of the operating system without the path it names (``Permission denied``, ``No space left on
    device``): what a client of the server may read; the whole error goes to the log."""
    return exc.strerror or type(exc).__name__


def _wait(seconds: float, stop: threading.Event | None) -> None:
    """Sleep, but give up at once with :class:`Cancelled` when ``stop`` is set."""
    if seconds <= 0:
        return
    if stop is None:
        time.sleep(seconds)
    elif stop.wait(seconds):
        raise Cancelled()


def _retry_after(resp: httpx.Response) -> float | None:
    """Seconds a Retry-After header asks for (number or HTTP date), if any."""
    value = resp.headers.get("retry-after", "").strip()
    if not value:
        return None
    # ASCII digits only: str.isdigit() also holds for "²" (the header byte 0xB2), which float() refuses.
    if value.isascii() and value.isdigit():
        return float(value)
    try:
        return max(0.0, parsedate_to_datetime(value).timestamp() - time.time())
    except (TypeError, ValueError, OverflowError):
        return None


def release_base(assets_url: str) -> str:
    """The release prefix a page names, e.g. ``https://static.goodfire.ai/neuron-communities/<release>/``.

    The explorer page names the release directory itself (``data-assets``); a file
    inside it (``…/index.json``) is accepted too.  Only an https URL on an allowed
    host, below at least one directory and without ``.``/``..`` segments, user
    names, odd ports, queries or fragments is accepted, so a tampered page cannot
    point the client at an arbitrary server.
    """
    try:
        parts = urlsplit(assets_url.strip())
        port = parts.port
    except ValueError as exc:
        raise UpstreamError(f"unexpected data location {assets_url!r}") from exc
    path = parts.path
    last = path.rsplit("/", 1)[-1]
    if last.endswith((".json", ".html")):
        path = path[: -len(last)]
    elif last and "." not in last:  # the release directory named without its trailing slash
        path += "/"
    segments = path.split("/")
    if (
        parts.scheme != "https"
        or parts.hostname not in ALLOWED_RELEASE_HOSTS
        or parts.username is not None
        or parts.password is not None
        or port not in (None, 443)
        or parts.query
        or parts.fragment
        or not path.endswith("/")
        or len(segments) < 3
        or segments[0] != ""
        or any(seg in ("", ".", "..") for seg in segments[1:-1])
    ):
        raise UpstreamError(f"unexpected data location {assets_url!r}")
    return f"https://{parts.hostname}{path}"


@dataclass(frozen=True)
class FetchResult:
    relpath: str
    #: ``present`` / ``absent`` after the call, or ``error``.
    status: str
    #: True when the network was used.
    fetched: bool = False
    raw_bytes: int = 0
    error: str = ""


class _Lru:
    def __init__(self, size: int):
        self.size = size
        self._data: OrderedDict[str, Any] = OrderedDict()
        self._lock = threading.Lock()

    def get(self, key: str) -> Any:
        with self._lock:
            if key in self._data:
                self._data.move_to_end(key)
                return self._data[key]
        return None

    def put(self, key: str, value: Any) -> None:
        if self.size <= 0:
            return
        with self._lock:
            self._data[key] = value
            self._data.move_to_end(key)
            while len(self._data) > self.size:
                self._data.popitem(last=False)

    def drop(self, key: str) -> None:
        with self._lock:
            self._data.pop(key, None)


class CommunitySource:
    """Read-through access to one release of the published communities."""

    #: What a process serves: Goodfire's published release (this class) or ``"local"``
    #: (:class:`nc_interface.local.LocalSource`, a release built from a pipeline world).
    kind = "goodfire"
    #: ``source`` of ``GET /api/v1/info``.
    source_name = "goodfire"
    #: The communities have pages in Goodfire's explorer (summaries and details carry their ``url``).
    explorer_links = True

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        client: httpx.Client | None = None,
        json_cache_size: int = 48,
    ):
        self.settings = settings or Settings.from_env()
        self.settings.data_dir.mkdir(parents=True, exist_ok=True)
        self._client = client
        self._owns_client = client is None
        self._client_lock = threading.Lock()
        self._limiter = RateLimiter(self.settings.requests_per_second)
        self._slots = threading.BoundedSemaphore(max(1, self.settings.max_concurrency))
        self._release_url: str | None = None
        self._release_lock = threading.Lock()
        self._store: Store | None = None
        self._json = _Lru(json_cache_size)
        self._inflight: dict[str, threading.Lock] = {}
        self._inflight_lock = threading.Lock()
        #: Index files upstream did not have, remembered for this process only (see _INDEX_PATHS).
        self._absent_now: set[str] = set()
        #: Files whose fresh upstream copy did not parse either -> time.monotonic() of that
        #: (this process only; see UNPARSEABLE_HOLD_SECONDS).
        self._unparseable: dict[str, float] = {}
        #: Until this time (monotonic) no request goes out: upstream asked every client to slow down.
        self._pause_until = 0.0
        self._pause_lock = threading.Lock()
        self.network_requests = 0

    # ------------------------------------------------------------------ plumbing

    def close(self) -> None:
        if self._store is not None:
            self._store.close()
            self._store = None
        if self._client is not None and self._owns_client:
            self._client.close()
            self._client = None

    def __enter__(self) -> CommunitySource:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    @property
    def http(self) -> httpx.Client:
        with self._client_lock:
            if self._client is None:
                limits = httpx.Limits(
                    max_connections=max(2, self.settings.max_concurrency * 2),
                    max_keepalive_connections=max(2, self.settings.max_concurrency),
                )
                self._client = httpx.Client(
                    headers={"User-Agent": self.settings.user_agent, "Accept": "application/json, */*"},
                    timeout=self.settings.timeout_seconds,
                    follow_redirects=True,
                    limits=limits,
                )
            return self._client

    # ------------------------------------------------------------------ release

    @property
    def release_url(self) -> str:
        if self._release_url is None:
            with self._release_lock:
                if self._release_url is None:
                    self._release_url = self._resolve_release()
        return self._release_url

    @property
    def release_id(self) -> str:
        return release_id(self.release_url)

    @property
    def store(self) -> Store:
        if self._store is None:
            url = self.release_url
            with self._release_lock:
                if self._store is None:
                    self._store = Store(self.settings.data_dir / release_id(url))
        return self._store

    def explorer_url(self) -> str:
        """Human-facing page of the original explorer."""
        return PAGE_URL

    def _state_file(self) -> Path:
        return self.settings.data_dir / "release.json"

    def _remembered_release(self) -> tuple[str | None, float]:
        """``(release, checked_at)`` from ``release.json`` in the data directory, or ``(None, 0)``.

        The file lives in a directory that may have been copied or tampered with, so it is held to
        the same rule as the explorer page (:func:`release_base`): a release anywhere else counts as
        no remembered release at all.
        """
        try:
            state = json.loads(self._state_file().read_text("utf-8"))
        except (OSError, ValueError):
            return None, 0.0
        if not isinstance(state, dict):
            return None, 0.0
        url = state.get("release_url")
        try:
            last = release_base(url) if isinstance(url, str) else None
        except UpstreamError:
            last = None
        try:
            checked = float(state.get("checked_at") or 0)
        except (TypeError, ValueError):
            checked = 0.0
        return last, checked if math.isfinite(checked) else 0.0

    def _release_without_asking(self) -> str | None:
        """The release :attr:`release_url` names, where that is known without asking upstream (None: it asks)."""
        if self._release_url is not None:
            return self._release_url
        s = self.settings
        if s.release_url:
            return s.release_url
        last, checked_at = self._remembered_release()
        if s.offline or not s.discover_release:
            return last or KNOWN_RELEASE_URL
        if last and time.time() - checked_at < 24 * 3600:
            return last
        return None

    def _resolve_release(self) -> str:
        known = self._release_without_asking()
        if known is not None:
            return known
        last, _checked_at = self._remembered_release()
        try:
            found = self.discover_release()
        except CommunitiesError:
            return last or KNOWN_RELEASE_URL
        with contextlib.suppress(OSError):
            self._state_file().write_text(
                json.dumps({"release_url": found, "checked_at": time.time()}), "utf-8"
            )
        return found

    def discover_release(self) -> str:
        """Ask goodfire.com which release the public community explorer currently embeds."""
        try:
            self._limiter.acquire()
            self.network_requests += 1
            resp = self.http.get(PAGE_URL, headers={"Accept": "text/html"})
        except httpx.HTTPError as exc:
            raise UpstreamError(f"could not load {PAGE_URL}: {exc}") from exc
        if resp.status_code != 200:
            raise UpstreamError(f"{PAGE_URL} answered HTTP {resp.status_code}")
        m = _ASSETS_ATTR.search(resp.text)
        if not m:
            raise UpstreamError("the explorer page no longer names a data location (data-assets)")
        return release_base(html.unescape(m.group(1)))

    # ------------------------------------------------------------------ reading

    def url_for(self, relpath: str) -> str:
        return self.release_url + check_relpath(relpath)

    def status(self, relpath: str) -> str:
        """``present`` / ``absent`` / ``unknown`` in the local mirror (no network)."""
        return self.store.status(relpath)

    @property
    def read_only(self) -> bool:
        """The mirror of this release cannot be written (a finished mirror on a read-only mount, or files this
        process may not write): nothing is fetched for it, since nothing fetched could be kept (it would be
        fetched again on every request)."""
        return not self.store.can_store

    def read_only_now(self) -> bool:
        """:attr:`read_only` as far as it shows without opening the mirror, which may first ask upstream which
        release is current: the open mirror's own answer; for a release known without asking (named in the
        settings, remembered, or offline) or else the release remembered however long ago (the one this server
        served last, which it serves again unless upstream names another, and falls back to when it cannot ask)
        the mirror's own checks on its directory (:meth:`Store.could_store`: also files/ or a directory in it
        that is read-only); with no release remembered, whether this process may not write the data directory
        (or, while there is none, the nearest directory above it that it would be made in)."""
        if self._store is not None:
            return self.read_only
        known = self._release_without_asking() or self._remembered_release()[0]
        if known is not None:
            return not Store.could_store(self.settings.data_dir / release_id(known))
        path = Path(self.settings.data_dir)
        while not path.exists() and path.parent != path:
            path = path.parent
        return not os.access(path, os.W_OK | os.X_OK)

    def can_fetch(self, remote: bool | None = None) -> bool:
        if self.settings.offline:
            return False
        allowed = self.settings.allow_remote_fetch if remote is None else remote
        return allowed and not self.read_only

    def no_fetch_reason(self, remote: bool | None = None) -> str:
        """Why :meth:`can_fetch` says no for ``remote`` (completes :class:`NotMirrored` messages)."""
        if self.settings.offline:
            return OFFLINE_REASON
        if remote is False:
            return MIRROR_ONLY_REASON
        if remote is None and not self.settings.allow_remote_fetch:
            return NO_REMOTE_FETCH_REASON
        return READ_ONLY_REASON if self.read_only else NO_REMOTE_FETCH_REASON

    def _damaged(self, relpath: str, remote: bool | None) -> DamagedFile:
        """A damaged stored copy that cannot be replaced now: say why (offline keeps the familiar wording)."""
        reason = self.no_fetch_reason(remote)
        if reason == OFFLINE_REASON:
            return DamagedFile(relpath)
        return DamagedFile(
            relpath,
            f"{relpath} is damaged in the local mirror (cut off or unreadable) and cannot be fetched again "
            f"now: {reason}",
        )

    def get_bytes(
        self,
        relpath: str,
        *,
        remote: bool | None = None,
        refresh: bool = False,
        stop: threading.Event | None = None,
    ) -> bytes | None:
        """Raw JSON bytes of ``relpath`` or ``None`` when upstream has no such file.

        ``remote`` overrides :attr:`Settings.allow_remote_fetch` for this call;
        ``refresh`` re-downloads even when the file is mirrored; ``stop`` cancels
        waits (back-off, pauses) when it is set.  A damaged stored copy is
        replaced by a fresh one; while that is not possible (offline) the call
        raises :class:`DamagedFile` and the copy stays where it is.
        """
        check_relpath(relpath)
        state = UNKNOWN
        if not refresh:
            raw, state = self._stored(relpath)
            if state in (PRESENT, ABSENT):
                return raw
        if not self.can_fetch(remote):
            if state == DAMAGED:
                raise self._damaged(relpath, remote)
            raise NotMirrored(relpath, self.no_fetch_reason(remote))
        self._check_unparseable(relpath)
        with self._inflight_guard(relpath):
            if not refresh:  # another thread may have fetched it meanwhile
                raw, state = self._stored(relpath)
                if state in (PRESENT, ABSENT):
                    return raw
            raw = self._download(relpath, stop)
            store = self.store
            if raw is None:
                if relpath in _INDEX_PATHS:
                    self._absent_now.add(relpath)
                else:
                    store.mark_absent(relpath)
                self._json.drop(relpath)
                return None
            self._absent_now.discard(relpath)
            store.write(relpath, raw)  # replaces a damaged copy only now that a good one is here
            self._json.drop(relpath)
            return raw

    def _stored(self, relpath: str) -> tuple[bytes | None, str]:
        """``(bytes, present)``, ``(None, absent)``, ``(None, damaged)`` or ``(None, unknown)`` from the mirror."""
        store = self.store
        if relpath in self._absent_now:
            return None, ABSENT
        for _ in range(2):  # a second look when a fresh copy replaced the one found damaged
            info = store.info(relpath)
            status = info.status
            if status == ABSENT and relpath not in _INDEX_PATHS:
                return None, ABSENT
            if status != PRESENT:
                return None, (DAMAGED if status == DAMAGED else UNKNOWN)
            try:
                raw: bytes | None = store.read(relpath)
            except FileNotFoundError:
                store.forget(relpath)  # gone between the check and the read
                return None, UNKNOWN
            except _DAMAGED:
                raw = None  # cut short or overwritten
            if raw is not None and (info.sha256 or _json_like(raw)):
                if not info.sha256:  # adopted without reading it: its content was checked just now
                    store.complete(relpath, raw)
                return raw, PRESENT
            self._json.drop(relpath)
            # Only the row that was read is marked (a fresh copy is fetched when possible).  When the
            # mark does not take, another writer stored a fresh copy meanwhile: that one is read instead.
            if store.record_damage(info):
                return None, DAMAGED
        return None, DAMAGED

    def get_json(self, relpath: str, *, remote: bool | None = None, refresh: bool = False) -> Any:
        """Parsed JSON of ``relpath`` or ``None`` when upstream has no such file."""
        if not refresh:
            cached = self._json.get(relpath)
            if cached is not None:
                return cached
        for attempt in range(2):
            raw = self.get_bytes(relpath, remote=remote, refresh=refresh)
            if raw is None:
                return None
            try:
                value = parse_json(raw)
                break
            except ValueError as exc:
                self._json.drop(relpath)
                # Only the copy that was read is marked: a fresh copy stored meanwhile stays present.
                marked = self.store.mark_damaged(relpath, sha256=hashlib.sha256(raw).hexdigest())
                if refresh:
                    # Upstream's own copy is unusable: asking again on every read would cost two requests
                    # each time, so it is left alone for a while (see _check_unparseable).
                    self._unparseable[relpath] = time.monotonic()
                    raise UpstreamError(f"{relpath} is not valid JSON: {exc}") from exc
                if marked or attempt:
                    if not self.can_fetch(remote):
                        raise self._damaged(relpath, remote) from exc
                    return self.get_json(relpath, remote=remote, refresh=True)  # one fresh copy
                # not marked: the copy that was read is no longer the stored one; read the stored one
        self._unparseable.pop(relpath, None)
        self._json.put(relpath, value)
        return value

    def _check_unparseable(self, relpath: str) -> None:
        """Raise :class:`DamagedFile` while upstream's copy of ``relpath`` is known not to parse."""
        since = self._unparseable.get(relpath)
        if since is None:
            return
        left = since + UNPARSEABLE_HOLD_SECONDS - time.monotonic()
        if left <= 0:
            self._unparseable.pop(relpath, None)
            return
        raise DamagedFile(
            relpath,
            f"{relpath} is damaged: the stored copy did not parse and upstream's copy is not valid JSON "
            f"either; it is not fetched again for another {math.ceil(left / 60)} min",
        )

    def get_index(self, name: str, *, remote: bool | None = None, refresh: bool = False) -> Any:
        return self.get_json(INDEX_FILES[name], remote=remote, refresh=refresh)

    def get_community_file(self, cid: str, *, remote: bool | None = None) -> Any:
        return self.get_json(community_path(cid), remote=remote)

    # ------------------------------------------------------------------ bulk

    def fetch_many(
        self,
        relpaths: Iterable[str],
        *,
        refresh: bool = False,
        workers: int | None = None,
        on_result: Callable[[FetchResult], None] | None = None,
        should_stop: Callable[[], bool] | None = None,
    ) -> list[FetchResult]:
        """Make sure many files are mirrored.  Never raises for a single file.

        This is the explicit mirror path, so it fetches even where
        ``allow_remote_fetch`` forbids read-through (never in offline mode).
        Files that are not tried come back as errors: ``cancelled`` when
        ``should_stop()`` turned true, ``not attempted: …`` when the run stopped
        on its own - after :data:`BREAKER_FAILURES` failures in a row (upstream
        down, blocking us, a portal in the way) or when the disk refuses files.
        An exception in the calling thread (Ctrl-C) cancels everything that has
        not started and is raised again at once.
        """
        todo = list(dict.fromkeys(relpaths))
        known = {} if refresh else self.store.statuses(todo)
        results: list[FetchResult] = []
        stop = threading.Event()
        lock = threading.Lock()
        state: dict[str, Any] = {"failures": 0, "reason": ""}
        online = self.can_fetch(remote=True)
        not_fetched = (
            "offline mode: not fetched"
            if online or self.settings.offline
            else f"not fetched: {self.no_fetch_reason(remote=True)}"
        )

        def halt(reason: str) -> None:
            with lock:
                state["reason"] = state["reason"] or reason
            stop.set()

        def skipped(relpath: str) -> FetchResult:
            reason = state["reason"]
            return FetchResult(relpath, "error", error=f"not attempted: {reason}" if reason else "cancelled")

        def one(relpath: str) -> FetchResult:
            before = known.get(relpath, UNKNOWN)
            if before in (PRESENT, ABSENT) and not refresh:
                return FetchResult(relpath, before)  # a damaged copy is fetched again below
            if not online:
                return FetchResult(relpath, "error", error=not_fetched)
            if not stop.is_set() and should_stop and should_stop():
                stop.set()
            if stop.is_set():
                return skipped(relpath)
            try:
                raw = self.get_bytes(relpath, refresh=refresh, remote=True, stop=stop)
            except Cancelled:
                return skipped(relpath)
            except UpstreamBusy as exc:  # upstream asked everybody to wait: stop the run, do not keep asking
                halt(str(exc))
                return FetchResult(relpath, "error", error=str(exc))
            except CommunitiesError as exc:
                failure = str(exc)
            except OSError as exc:
                # The client reads why (a job's errors reach API and MCP clients); the path goes to the log.
                _log.error("could not store %s: %s", relpath, exc)
                failure = f"could not store the file ({_os_error(exc)})"
                if exc.errno in _FATAL_DISK:
                    halt(f"the local disk refuses new files ({_os_error(exc)})")
            except Exception as exc:  # noqa: BLE001 - one odd file must not end the run
                failure = f"{type(exc).__name__}: {exc}"
            else:
                with lock:
                    state["failures"] = 0
                if raw is None:
                    return FetchResult(relpath, ABSENT, fetched=True)
                return FetchResult(relpath, PRESENT, fetched=True, raw_bytes=len(raw))
            with lock:
                state["failures"] += 1
                tripped = state["failures"] >= BREAKER_FAILURES
            if tripped:
                halt(f"{BREAKER_FAILURES} files in a row failed, the last with: {failure}")
            return FetchResult(relpath, "error", error=failure)

        n = max(1, workers or self.settings.max_concurrency)
        # A small window of submitted files instead of all of them: waiting on 32,000 futures at a
        # time would make every wait() cost as much as the whole plan.
        window = 4 * n
        upcoming = iter(todo)
        pending: set[Any] = set()
        pool = ThreadPoolExecutor(max_workers=n, thread_name_prefix="nc-fetch")
        try:
            while True:
                for relpath in upcoming:
                    pending.add(pool.submit(one, relpath))
                    if len(pending) >= window:
                        break
                if not pending:
                    break
                done, pending = wait(pending, timeout=0.5, return_when=FIRST_COMPLETED)
                for fut in done:
                    res = fut.result()
                    results.append(res)
                    if on_result:
                        on_result(res)
                if should_stop and not stop.is_set() and should_stop():
                    stop.set()  # also wakes workers that wait for a retry or a pause
        except BaseException:
            stop.set()
            pool.shutdown(wait=False, cancel_futures=True)
            raise
        pool.shutdown(wait=True)
        return results

    # ------------------------------------------------------------------ network

    def _inflight_guard(self, relpath: str) -> threading.Lock:
        with self._inflight_lock:
            lock = self._inflight.get(relpath)
            if lock is None:
                lock = self._inflight[relpath] = threading.Lock()
                if len(self._inflight) > 4096:  # keep the table from growing without bound
                    for key in [k for k, v in self._inflight.items() if not v.locked() and k != relpath][
                        :2048
                    ]:
                        del self._inflight[key]
        return lock

    def _pause(self, seconds: float) -> None:
        """Hold back every request of this source for ``seconds`` (upstream asked to slow down)."""
        with self._pause_lock:
            self._pause_until = max(self._pause_until, time.monotonic() + seconds)

    def _paused(self) -> bool:
        with self._pause_lock:
            return self._pause_until > time.monotonic()

    def _wait_for_pause(self, stop: threading.Event | None) -> None:
        """Wait out a pause upstream asked for.  A single read (no ``stop``) waits at most a few seconds."""
        while True:
            with self._pause_lock:
                left = self._pause_until - time.monotonic()
            if left <= 0:
                return
            if left > MAX_PAUSE_SECONDS or (stop is None and left > _READ_PAUSE_SECONDS):
                raise UpstreamBusy(f"upstream asked for a pause; try again in {left:.0f} s", retry_after=left)
            _wait(min(left, 5.0), stop)

    def _download(self, relpath: str, stop: threading.Event | None = None) -> bytes | None:
        url = self.url_for(relpath)
        retries = max(0, self.settings.max_retries)
        last = ""
        for attempt in range(retries + 1):
            if attempt:
                _wait(min(30.0, 0.75 * 2 ** (attempt - 1)), stop)
            self._wait_for_pause(stop)
            if stop is not None and stop.is_set():
                raise Cancelled()
            with self._slots:
                self._limiter.acquire()
                # A pause upstream asked for while this request waited for its slot and token holds it
                # too; after the pause the requests go one token at a time again.
                while self._paused():
                    self._wait_for_pause(stop)
                    if stop is not None and stop.is_set():
                        raise Cancelled()
                    self._limiter.acquire()
                self.network_requests += 1
                try:
                    resp = self.http.get(url)
                except httpx.HTTPError as exc:
                    last = f"{type(exc).__name__}: {exc}"
                    continue
            code = resp.status_code
            if code == 200:
                if not _json_like(resp.content) or "html" in resp.headers.get("content-type", "").lower():
                    raise UpstreamError(
                        f"{url} answered 200 without JSON ({resp.headers.get('content-type', 'no content type')}); "
                        "a proxy or login portal in the way?"
                    )
                return resp.content
            if code in (403, 404) and _is_s3_missing(resp):
                return None
            if code in (408, 425, 429, 500, 502, 503, 504):
                last = f"HTTP {code}"
                if code in (429, 503):  # a request to every client of ours: pause them all
                    delay = _retry_after(resp)
                    if delay is not None and delay > MAX_PAUSE_SECONDS:
                        self._pause(delay)  # every later request of this source respects it too
                        raise UpstreamBusy(
                            f"{url}: upstream asks to wait {delay:.0f} s (HTTP {code}); try again later",
                            retry_after=delay,
                        )
                    self._pause(delay if delay is not None else min(60.0, 2.0 * 2**attempt))
                continue
            raise UpstreamError(f"{url} answered HTTP {code}")
        raise UpstreamError(f"{url} failed after {retries + 1} attempts ({last})")


_SURROGATE_ESCAPE = re.compile(rb"\\u[dD][89a-fA-F]")


def parse_json(raw: bytes) -> Any:
    """Parse upstream JSON so that every string in it can be written out again as UTF-8.

    The corpus text is raw web data cut into tokens.  A token boundary can fall
    inside a character, and files that escape non-ASCII text can then carry
    *half* of a surrogate pair - a string Python accepts but cannot encode.
    Such halves (and undecodable bytes) are replaced by U+FFFD.  A leading byte order mark is
    skipped, as the download check (:func:`_json_like`) skips it.  Whatever is no valid JSON,
    nesting too deep for the parser included, raises ValueError.
    """
    try:
        value = json.loads(raw.decode("utf-8-sig", errors="replace"))
        if _SURROGATE_ESCAPE.search(raw):
            value = _without_lone_surrogates(value)
    except RecursionError:  # "[[[[...": as unusable as any other invalid JSON
        raise ValueError("JSON nested too deeply") from None
    return value


def _without_lone_surrogates(value: Any) -> Any:
    if isinstance(value, str):
        try:
            value.encode("utf-8")
        except UnicodeEncodeError:
            return value.encode("utf-16", "surrogatepass").decode("utf-16", "replace")
        return value
    if isinstance(value, list):
        return [_without_lone_surrogates(v) for v in value]
    if isinstance(value, dict):
        return {_without_lone_surrogates(k): _without_lone_surrogates(v) for k, v in value.items()}
    return value


def _is_s3_missing(resp: httpx.Response) -> bool:
    """The release bucket answers 403 *AccessDenied* (404 *NoSuchKey* where listing is allowed) for missing keys.

    A 403 or 404 from anything else (a proxy, a WAF, a portal, a CDN error page)
    must not be mistaken for "absent": that mark is kept.
    """
    if "amazons3" not in resp.headers.get("server", "").lower():
        return False
    head = resp.content[:2048]
    return b"<Code>AccessDenied</Code>" in head or b"<Code>NoSuchKey</Code>" in head
