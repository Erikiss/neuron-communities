import dataclasses
import errno
import gzip
import json
import os
import shutil
import sqlite3
import threading
import time

import httpx
import pytest

from nc_interface import upstream as upstream_module
from nc_interface.config import DEFAULT_USER_AGENT, KNOWN_RELEASE_URL
from nc_interface.upstream import (
    ABSENT,
    BREAKER_FAILURES,
    DAMAGED,
    PRESENT,
    UNKNOWN,
    CommunitySource,
    DamagedFile,
    NotMirrored,
    RateLimiter,
    Store,
    UpstreamBusy,
    UpstreamError,
    check_relpath,
    community_path,
    parse_json,
    release_base,
)

from . import fakerelease as fr
from .conftest import make_settings

DETAIL = f"communities/{fr.BIG}.json"


@pytest.fixture
def source(settings, router):
    with CommunitySource(settings) as src:
        yield src


def discovering(data_dir, **changes):
    """Settings that find the release on the explorer page instead of naming it."""
    return dataclasses.replace(make_settings(data_dir, **changes), release_url=None)


# --------------------------------------------------------------------------- release locations


@pytest.mark.parametrize(
    ("given", "expected"),
    [
        (fr.RELEASE_URL, fr.RELEASE_URL),
        (fr.RELEASE_URL.rstrip("/"), fr.RELEASE_URL),
        (fr.RELEASE_URL + "index.json", fr.RELEASE_URL),
        (fr.RELEASE_URL + "explorer.html", fr.RELEASE_URL),
        ("  https://static.goodfire.ai:443/neuron-communities/2099-01-01-testrel/  ", fr.RELEASE_URL),
        ("https://static.goodfire.ai/one-level/", "https://static.goodfire.ai/one-level/"),
    ],
)
def test_release_base_normalises(given, expected):
    assert release_base(given) == expected


@pytest.mark.parametrize(
    "given",
    [
        "http://static.goodfire.ai/neuron-communities/r/",  # not https
        "https://evil.example/neuron-communities/r/",  # another host
        "https://static.goodfire.ai.evil.example/neuron-communities/r/",
        "https://user:pw@static.goodfire.ai/neuron-communities/r/",  # credentials
        "https://static.goodfire.ai:8443/neuron-communities/r/",  # odd port
        "https://static.goodfire.ai:99999/neuron-communities/r/",  # not a port at all
        "https://static.goodfire.ai/neuron-communities/r/?x=1",  # query
        "https://static.goodfire.ai/neuron-communities/r/#top",  # fragment
        "https://static.goodfire.ai/",  # no release directory
        "https://static.goodfire.ai/neuron-communities/../r/",
        "https://static.goodfire.ai/neuron-communities/./r/",
        "https://static.goodfire.ai/neuron-communities//r/",
        "https://static.goodfire.ai/neuron-communities/r.v2",  # a file that is not .json/.html
        "javascript:alert(1)",
        "",
    ],
)
def test_release_base_rejects_anything_else(given):
    with pytest.raises(UpstreamError, match="unexpected data location"):
        release_base(given)


def test_community_paths_cannot_leave_the_release():
    assert community_path("228121") == "communities/228121.json"
    assert community_path("abc-1_2") == "communities/abc-1_2.json"
    for bad in ("", "../etc", "a/b", ".hidden", "-1", "a b", "x" * 65, 228121):
        with pytest.raises(ValueError, match="illegal community id"):
            community_path(bad)  # type: ignore[arg-type]
    assert check_relpath("communities/1.json") == "communities/1.json"
    for bad in ("../x.json", "a//b.json", "/abs.json", "x.txt", "communities/../../x.json", ".x.json"):
        with pytest.raises(ValueError, match="illegal release path"):
            check_relpath(bad)


# --------------------------------------------------------------------------- discovery


def test_the_release_is_discovered_from_the_explorer_page(data_dir, router, release):
    settings = discovering(data_dir)
    with CommunitySource(settings) as src:
        assert src.release_url == fr.RELEASE_URL and src.release_id == fr.RELEASE_ID
        assert release.page_requests == 1
    remembered = json.loads((data_dir / "release.json").read_text("utf-8"))
    assert remembered["release_url"] == fr.RELEASE_URL
    with CommunitySource(settings) as again:  # checked less than a day ago: no second look
        assert again.release_url == fr.RELEASE_URL
    assert release.page_requests == 1


def test_a_stale_remembered_release_is_checked_again(data_dir, router, release):
    data_dir.mkdir(parents=True)
    old = {"release_url": KNOWN_RELEASE_URL, "checked_at": time.time() - 3 * 24 * 3600}
    (data_dir / "release.json").write_text(json.dumps(old), "utf-8")
    with CommunitySource(discovering(data_dir)) as src:
        assert src.release_url == fr.RELEASE_URL
    assert release.page_requests == 1


def test_html_entities_in_the_page_are_resolved(data_dir, router, release):
    release.page_html = fr.explorer_page(fr.RELEASE_URL[:-1] + "&#47;")
    with CommunitySource(discovering(data_dir)) as src:
        assert src.discover_release() == fr.RELEASE_URL


@pytest.mark.parametrize(
    ("page", "status", "message"),
    [
        (fr.explorer_page("https://evil.example/neuron-communities/r/"), 200, "unexpected data location"),
        ("<html><body>redesigned</body></html>", 200, "no longer names a data location"),
        ("oops", 500, "answered HTTP 500"),
    ],
)
def test_discovery_failures_fall_back_to_the_known_release(data_dir, router, release, page, status, message):
    release.page_html, release.page_status = page, status
    with CommunitySource(discovering(data_dir)) as src:
        with pytest.raises(UpstreamError, match=message):
            src.discover_release()
        assert src.release_url == KNOWN_RELEASE_URL
    assert not (data_dir / "release.json").exists()  # a failed look is not remembered


@pytest.mark.parametrize(
    "remembered",
    [
        {"release_url": "https://evil.example/neuron-communities/r/"},
        {"release_url": "http://static.goodfire.ai/neuron-communities/r/"},
        {"release_url": "https://static.goodfire.ai/neuron-communities/../r/"},
        {"release_url": 42},
        {"release_url": fr.RELEASE_URL, "checked_at": "yesterday"},  # unreadable time: checked again
        ["not", "an", "object"],
    ],
)
def test_a_tampered_release_json_is_not_trusted(data_dir, router, release, remembered):
    data_dir.mkdir(parents=True)
    if isinstance(remembered, dict):
        remembered = {"checked_at": time.time(), **remembered}
    (data_dir / "release.json").write_text(json.dumps(remembered), "utf-8")
    expected_offline = (
        fr.RELEASE_URL
        if isinstance(remembered, dict) and remembered["release_url"] == fr.RELEASE_URL
        else None
    )
    with CommunitySource(discovering(data_dir, offline=True)) as src:
        assert src.release_url == (expected_offline or KNOWN_RELEASE_URL)
    with CommunitySource(discovering(data_dir)) as src:  # online: looked up again on the explorer page
        assert src.release_url == fr.RELEASE_URL
    assert release.page_requests == 1
    assert json.loads((data_dir / "release.json").read_text("utf-8"))["release_url"] == fr.RELEASE_URL


def test_offline_or_without_discovery_no_page_is_loaded(data_dir, router, release):
    with CommunitySource(discovering(data_dir, offline=True)) as src:
        assert src.release_url == KNOWN_RELEASE_URL
    with CommunitySource(discovering(data_dir, discover_release=False)) as src:
        assert src.release_url == KNOWN_RELEASE_URL
    data_dir.mkdir(parents=True, exist_ok=True)
    stale = {"release_url": fr.RELEASE_URL, "checked_at": 0}
    (data_dir / "release.json").write_text(json.dumps(stale), "utf-8")
    with CommunitySource(discovering(data_dir, offline=True)) as src:
        assert src.release_url == fr.RELEASE_URL  # offline: the last known release, however old
    assert release.page_requests == 0


# --------------------------------------------------------------------------- reading through the mirror


def test_each_file_is_fetched_at_most_once(settings, router, release):
    with CommunitySource(settings) as src:
        first = src.get_json("index.json")
        assert src.get_json("index.json") == first
        assert src.get_bytes("index.json") == release.files["index.json"]
        assert src.get_community_file(fr.BIG)["id"] == fr.BIG
        assert src.get_community_file(fr.BIG)["id"] == fr.BIG
        assert src.status(DETAIL) == PRESENT and src.network_requests == 2
    with CommunitySource(settings) as again:  # a new process: everything comes from the disk
        assert again.get_json("index.json") == first and again.get_community_file(fr.BIG)
        assert again.network_requests == 0
    assert release.count("index.json") == 1 and release.count(DETAIL) == 1
    assert release.headers[0]["user-agent"] == DEFAULT_USER_AGENT


def test_concurrent_readers_share_one_download(source, release):
    gate = release.hold(DETAIL)
    results: list[bytes | None] = []
    threads = [threading.Thread(target=lambda: results.append(source.get_bytes(DETAIL))) for _ in range(8)]
    for t in threads:
        t.start()
    time.sleep(0.05)
    gate.set()
    for t in threads:
        t.join(5)
    assert len(results) == 8 and len(set(results)) == 1 and results[0] == release.files[DETAIL]
    assert release.count(DETAIL) == 1


def test_the_store_keeps_gzip_files_and_a_manifest(tmp_path):
    store = Store(tmp_path / "rel")
    raw = json.dumps({"id": "1", "name": "Ünïcode ✓"}, ensure_ascii=False).encode()
    info = store.write("communities/1.json", raw)
    on_disk = tmp_path / "rel" / "files" / "communities" / "1.json.gz"
    assert on_disk.exists() and gzip.decompress(on_disk.read_bytes()) == raw
    assert info.status == PRESENT and info.raw_bytes == len(raw) and len(info.sha256) == 64
    assert info.stored_bytes == on_disk.stat().st_size
    assert store.read("communities/1.json") == raw
    store.mark_absent("communities/2.json")
    assert store.statuses(["communities/1.json", "communities/2.json", "communities/3.json"]) == {
        "communities/1.json": PRESENT,
        "communities/2.json": ABSENT,
        "communities/3.json": UNKNOWN,
    }
    assert [f.relpath for f in store.list("communities/")] == ["communities/1.json"]
    assert [f.relpath for f in store.list("communities/", ABSENT)] == ["communities/2.json"]
    summary = store.summary()
    assert summary["files"] == 1 and summary["absent"] == 1 and summary["raw_bytes"] == len(raw)
    on_disk.unlink()  # deleted behind the manifest's back
    assert store.status("communities/1.json") == UNKNOWN
    store.close()


def test_a_store_adopts_files_its_manifest_does_not_know(tmp_path):
    raw = b'{"id": "7"}'
    first = Store(tmp_path / "rel")
    first.write("communities/7.json", raw)
    first.close()
    for leftover in (tmp_path / "rel").glob("manifest.sqlite*"):
        leftover.unlink()
    second = Store(tmp_path / "rel")
    adopted = second.info("communities/7.json")
    assert adopted.status == PRESENT and adopted.sha256 == ""  # content is checked on first read
    assert second.read("communities/7.json") == raw
    second.close()


def test_a_damaged_manifest_is_set_aside_and_rebuilt(tmp_path):
    root = tmp_path / "rel"
    store = Store(root)
    store.write("communities/7.json", b'{"id": "7"}')
    store.close()
    (root / "manifest.sqlite").write_bytes(b"this is not a database" * 100)
    for extra in ("manifest.sqlite-wal", "manifest.sqlite-shm"):
        (root / extra).unlink(missing_ok=True)
    rebuilt = Store(root)
    assert rebuilt.rebuilt_from and "damaged" in rebuilt.summary()["manifest_rebuilt_from"]
    assert list(root.glob("manifest.sqlite.damaged-*"))
    assert rebuilt.status("communities/7.json") == PRESENT  # adopted again
    rebuilt.close()


def test_a_finished_mirror_in_a_directory_it_may_not_write_is_read_through_a_copy_of_its_manifest(
    tmp_path, monkeypatch
):
    # Before: SQLite has to write next to a manifest in WAL mode even to read it, so a cleanly closed mirror
    # (no -wal/-shm files) on a read-only mount failed on every statement: /healthz and every route said 503.
    root = tmp_path / "rel"
    first = Store(root)
    first.write("communities/7.json", b'{"id": "7"}')
    first.mark_absent("communities/8.json")
    first.close()
    assert not list(root.glob("manifest.sqlite-*"))
    prepare = Store._prepare

    def read_only_disk(db: sqlite3.Connection) -> None:  # what SQLite says in a directory it may not write
        if db.execute("PRAGMA database_list").fetchone()[2]:  # a file, not a database in memory
            raise sqlite3.OperationalError("attempt to write a readonly database")
        prepare(db)

    with monkeypatch.context() as m:
        m.setattr(Store, "_prepare", staticmethod(read_only_disk))
        store = Store(root)
        assert store.read_only
        statuses = store.statuses(["communities/7.json", "communities/8.json", "communities/9.json"])
        assert statuses == {
            "communities/7.json": PRESENT,
            "communities/8.json": ABSENT,
            "communities/9.json": UNKNOWN,
        }
        assert store.read("communities/7.json") == b'{"id": "7"}'
        store.mark_absent("communities/9.json")  # remembered while the process runs
        assert store.status("communities/9.json") == ABSENT
        store.close()

        def locked(db: sqlite3.Connection) -> None:
            raise sqlite3.OperationalError("database is locked")

        # other trouble is still raised: a lock is a problem of the moment, not a read-only directory
        m.setattr(Store, "_prepare", staticmethod(locked))
        with pytest.raises(sqlite3.OperationalError, match="locked"):
            Store(root)
    again = Store(root)  # the file itself was never changed
    assert not again.read_only and again.status("communities/9.json") == UNKNOWN
    again.close()


def _copy_of_an_open_mirror(tmp_path):
    """A copy of a mirror taken while its manifest was open (a server that crashed, or still runs): the rows
    are in manifest.sqlite-wal, the -shm file is next to it, and one stored file has no row at all."""
    root = tmp_path / "rel"
    store = Store(root)
    store.write("communities/7.json", b'{"id": "7"}')
    store.mark_absent("communities/8.json")
    other = Store(tmp_path / "other")
    other.write("communities/9.json", b'{"id": "9"}')
    other.close()
    (tmp_path / "other" / "files" / "communities" / "9.json.gz").replace(
        root / "files" / "communities" / "9.json.gz"
    )
    copy = tmp_path / "copy"
    shutil.copytree(root, copy)
    store.close()
    assert (copy / "manifest.sqlite-wal").stat().st_size > 0 and (copy / "manifest.sqlite-shm").is_file()
    return copy


def _write_protect(root, writable: bool) -> None:
    for path in [root, *root.rglob("*")]:
        mode = path.stat().st_mode
        path.chmod(mode | 0o200 if writable else mode & ~0o222)


@pytest.mark.parametrize("how", ["permissions", "simulated"])
def test_a_manifest_left_with_its_wal_in_a_read_only_directory_is_read_with_the_wal(
    tmp_path, monkeypatch, how
):
    # Before: such a manifest opened fine (SQLite needs to write nothing to open it with its -wal and -shm) and
    # failed at its first write, here adopting the file without a row: the release did not load, every data
    # route answered 503 storage.  The copy in memory was made as immutable, which leaves the -wal file out.
    copy = _copy_of_an_open_mirror(tmp_path)
    if how == "simulated":  # root may write a directory without write permission
        monkeypatch.setattr(Store, "_writable", lambda self, path: False)
    else:
        _write_protect(copy, writable=False)
        try:
            (copy / "probe").write_text("x")
        except PermissionError:
            pass
        else:
            _write_protect(copy, writable=True)
            pytest.skip("this user may write a read-only directory (root with CAP_DAC_OVERRIDE)")
    try:
        store = Store(copy)
        assert store.read_only
        assert store.status("communities/7.json") == PRESENT  # rows of the -wal file are kept
        assert store.status("communities/8.json") == ABSENT
        assert store.status("communities/9.json") == PRESENT  # adopted, in memory
        assert store.read("communities/9.json") == b'{"id": "9"}'
        store.close()
        if how == "permissions":
            # without the -shm file SQLite cannot read the -wal file read-only: the manifest itself is read
            _write_protect(copy, writable=True)
            (copy / "manifest.sqlite-shm").unlink()
            _write_protect(copy, writable=False)
            bare = Store(copy)
            assert bare.read_only and bare.status("communities/9.json") == PRESENT
            bare.close()
    finally:
        _write_protect(copy, writable=True)


def test_a_manifest_that_turns_out_read_only_at_a_write_goes_on_in_memory(tmp_path):
    # The permissions said yes, SQLite says no at the first write (a read-only mount the permissions do not
    # show): the copy in memory takes over there, instead of the request failing on bookkeeping.
    root = tmp_path / "rel"
    first = Store(root)
    first.write("communities/7.json", b'{"id": "7"}')
    first.close()
    store = Store(root)
    real = store._db

    class Refusing:  # a connection that reads, but whose every write SQLite refuses
        def execute(self, sql, args=()):
            if not sql.lstrip().upper().startswith("SELECT"):
                raise sqlite3.OperationalError("attempt to write a readonly database")
            return real.execute(sql, args)

        def __getattr__(self, name):
            return getattr(real, name)

    store._db = Refusing()
    assert not store.read_only
    store.mark_absent("communities/8.json")
    assert store.read_only and store.status("communities/8.json") == ABSENT
    assert store.status("communities/7.json") == PRESENT  # copied from the refused connection
    store.close()
    again = Store(root)  # the file was never changed
    assert not again.read_only and again.status("communities/8.json") == UNKNOWN
    again.close()


def test_files_that_cannot_be_stored_make_the_store_read_only_for_files(tmp_path, monkeypatch):
    # Before: only the release directory and the manifest decided "read-only"; with files/ the only part this
    # process may not write, every request fetched again what it could not keep.
    root = tmp_path / "rel"
    store = Store(root)
    store.write("communities/7.json", b'{"id": "7"}')
    assert store.can_store and not store.files_read_only
    real_replace = upstream_module.os.replace

    def refused(src, dst):
        if "communities" in str(dst):
            raise PermissionError(errno.EACCES, "Permission denied", str(dst))
        return real_replace(src, dst)

    with monkeypatch.context() as m:
        m.setattr(upstream_module.os, "replace", refused)
        with pytest.raises(PermissionError):
            store.write("communities/8.json", b'{"id": "8"}')
    assert store.files_read_only and not store.can_store
    assert not store.read_only  # the manifest is still written: it remembers what it learns
    assert not list((root / "files" / "communities").glob(".*.tmp"))  # nothing half written is left
    store.close()
    again = Store(root)  # a new process looks at the directories again
    assert again.can_store
    again.close()


def test_a_directory_of_files_this_process_may_not_write_is_found_when_the_store_opens(tmp_path):
    root = tmp_path / "rel"
    store = Store(root)
    store.write("communities/7.json", b'{"id": "7"}')
    store.close()
    communities = root / "files" / "communities"
    communities.chmod(0o555)  # a directory another user made (root in a container), or protected on purpose
    try:
        protected = Store(root)
        if not protected.files_read_only and os.access(communities, os.W_OK):
            protected.close()
            pytest.skip("this user may write a read-only directory (root with CAP_DAC_OVERRIDE)")
        assert protected.files_read_only and not protected.can_store and not protected.read_only
        assert protected.read("communities/7.json") == b'{"id": "7"}'  # what is there is read
        protected.close()
    finally:
        communities.chmod(0o755)


def test_missing_files_are_remembered_as_absent(settings, router, release):
    missing = f"communities/{fr.PERCENT}.json"
    with CommunitySource(settings) as src:
        assert src.get_community_file(fr.PERCENT) is None
        assert src.get_community_file(fr.PERCENT) is None
        assert src.status(missing) == ABSENT
    with CommunitySource(settings) as again:
        assert again.get_community_file(fr.PERCENT) is None
    assert release.count(missing) == 1


def test_the_bucket_may_also_answer_no_such_key(source, release):
    release.fail(DETAIL, fr.s3_missing("NoSuchKey", 404))
    assert source.get_bytes(DETAIL) is None and source.status(DETAIL) == ABSENT


def test_a_missing_index_is_remembered_for_this_process_only(settings, router, release):
    release.drop("index.json")
    with CommunitySource(settings) as src:
        assert src.get_index("index") is None
        assert src.get_index("index") is None
        assert src.status("index.json") != ABSENT  # never written down: a stray answer must not stick
    with CommunitySource(settings) as again:
        assert again.get_index("index") is None
    assert release.count("index.json") == 2


def test_a_403_from_something_else_is_an_error_not_a_missing_file(source, release):
    release.fail(DETAIL, fr.proxy_forbidden())
    with pytest.raises(UpstreamError, match="answered HTTP 403"):
        source.get_bytes(DETAIL)
    assert source.status(DETAIL) == UNKNOWN
    assert source.get_bytes(DETAIL) == release.files[DETAIL]  # the next try succeeds


def test_html_instead_of_json_is_refused(source, release):
    release.fail(DETAIL, fr.portal_page())
    with pytest.raises(UpstreamError, match="without JSON"):
        source.get_bytes(DETAIL)
    assert source.status(DETAIL) == UNKNOWN


def test_server_errors_are_retried(source, release):
    release.fail(DETAIL, 503, 502)
    assert source.get_bytes(DETAIL) == release.files[DETAIL]
    assert release.count(DETAIL) == 3


def test_persistent_errors_give_up_after_the_retries(source, release):
    release.fail(DETAIL, 500, 500, 500)
    with pytest.raises(UpstreamError, match=r"failed after 3 attempts \(HTTP 500\)"):
        source.get_bytes(DETAIL)
    assert release.count(DETAIL) == 3


def _refused(request: httpx.Request) -> httpx.Response:
    raise httpx.ConnectError("connection refused", request=request)


def test_network_errors_are_retried_too(source, release):
    release.fail(DETAIL, _refused, _refused)
    assert source.get_json(DETAIL)["id"] == fr.BIG
    release.fail(f"communities/{fr.INNER}.json", _refused, _refused, _refused)
    with pytest.raises(UpstreamError, match=r"failed after 3 attempts \(ConnectError: connection refused\)"):
        source.get_community_file(fr.INNER)


def test_other_statuses_are_not_retried(source, release):
    release.fail(DETAIL, 410)
    with pytest.raises(UpstreamError, match=r"answered HTTP 410"):
        source.get_bytes(DETAIL)
    assert release.count(DETAIL) == 1 and source.status(DETAIL) == UNKNOWN


def test_an_adopted_file_that_is_not_json_is_fetched_again(settings, router, release):
    with CommunitySource(settings) as src:
        stored = src.store.root / "files" / (DETAIL + ".gz")
    stored.parent.mkdir(parents=True, exist_ok=True)
    # put there by hand, unknown to the manifest
    stored.write_bytes(gzip.compress(b"<html>not the file</html>"))
    with CommunitySource(settings) as src:
        assert src.get_json(DETAIL)["id"] == fr.BIG
        assert src.status(DETAIL) == PRESENT
    assert release.count(DETAIL) == 1


def test_a_long_retry_after_pauses_every_request(source, release):
    release.fail(DETAIL, fr.server_error(429, retry_after="3600"))
    with pytest.raises(UpstreamBusy, match="asks to wait 3600 s"):
        source.get_bytes(DETAIL)
    with pytest.raises(UpstreamBusy, match="asked for a pause"):
        source.get_bytes(f"communities/{fr.INNER}.json")
    assert release.total == 1  # the second file was never asked for


@pytest.mark.parametrize(
    ("raw", "seconds"),
    [
        (b"120", 120.0),
        (b" 7 ", 7.0),
        (b"Wed, 21 Oct 2015 07:28:00 GMT", 0.0),  # a date in the past: no wait
        # digits that are no ASCII digits (header bytes read as Latin-1: "²", "¹²³") are no number of seconds:
        # an unknown wait (the default back-off), not a ValueError that would blame the client with a 400
        (b"\xb2", None),
        (b"\xb9\xb2\xb3", None),
        ("١٢".encode(), None),
        (b"soon", None),
    ],
)
def test_retry_after_reads_ascii_seconds_or_a_date(raw, seconds):
    resp = httpx.Response(503, headers=[(b"retry-after", raw)])
    assert upstream_module._retry_after(resp) == seconds


def test_an_odd_retry_after_is_an_unknown_wait_not_a_bad_request(source, release, monkeypatch):
    paused: list[float] = []
    monkeypatch.setattr(source, "_pause", paused.append)  # no real pause in a test
    release.fail(DETAIL, httpx.Response(503, headers=[(b"retry-after", b"\xb2")]))
    assert source.get_bytes(DETAIL) == release.files[DETAIL]  # retried after the default back-off
    assert paused == [2.0] and release.count(DETAIL) == 2


def test_offline_and_disabled_remote_fetch(settings, router, release):
    with CommunitySource(settings.with_overrides(offline=True)) as src:
        with pytest.raises(NotMirrored, match="not in the local mirror"):
            src.get_community_file(fr.BIG)
        with pytest.raises(NotMirrored):
            src.get_bytes(DETAIL, remote=True)  # offline wins over an explicit remote=True
    with CommunitySource(settings.with_overrides(allow_remote_fetch=False)) as src:
        with pytest.raises(NotMirrored, match="NC_ALLOW_REMOTE_FETCH=0"):
            src.get_community_file(fr.BIG)
        assert src.get_json(DETAIL, remote=True)["id"] == fr.BIG  # the mirror path may still fetch
        assert src.get_community_file(fr.BIG)["id"] == fr.BIG  # and then it is mirrored
    assert release.count(DETAIL) == 1


def test_not_mirrored_names_the_setting_that_stops_the_download(settings, router, release):
    with CommunitySource(settings.with_overrides(offline=True)) as src:
        with pytest.raises(NotMirrored) as exc:
            src.get_community_file(fr.BIG)
        assert exc.value.reason == upstream_module.OFFLINE_REASON
        assert "NC_OFFLINE=1" in str(exc.value) and "NC_ALLOW_REMOTE_FETCH" not in str(exc.value)
    with CommunitySource(settings.with_overrides(allow_remote_fetch=False)) as src:
        with pytest.raises(NotMirrored) as exc:
            src.get_community_file(fr.BIG)
        assert exc.value.reason == upstream_module.NO_REMOTE_FETCH_REASON
        assert "NC_ALLOW_REMOTE_FETCH=0" in str(exc.value) and "NC_OFFLINE" not in str(exc.value)
    with CommunitySource(settings) as src:  # fetching is allowed, but this request reads only the mirror
        with pytest.raises(NotMirrored) as exc:
            src.get_community_file(fr.BIG, remote=False)
        assert exc.value.reason == upstream_module.MIRROR_ONLY_REASON
        assert (
            str(exc.value) == f"{DETAIL} is not in the local mirror and {upstream_module.MIRROR_ONLY_REASON}"
        )
    assert release.total == 0


def test_a_damaged_copy_is_replaced_online_and_reported_offline(settings, router, release):
    with CommunitySource(settings) as src:
        src.get_bytes(DETAIL)
        stored = src.store.root / "files" / (DETAIL + ".gz")
    stored.write_bytes(stored.read_bytes()[:20])  # cut off
    with CommunitySource(settings.with_overrides(offline=True)) as off:
        with pytest.raises(DamagedFile, match="damaged in the local mirror"):
            off.get_bytes(DETAIL)
        assert off.status(DETAIL) == DAMAGED
    with CommunitySource(settings) as src:
        assert src.get_bytes(DETAIL) == release.files[DETAIL]
        assert src.status(DETAIL) == PRESENT
    assert release.count(DETAIL) == 2


def test_a_fresh_copy_written_while_a_cut_one_is_read_stays_present(settings, router, release, monkeypatch):
    """A reader that finds the old copy cut short must not mark the fresh copy another writer stored meanwhile."""
    with CommunitySource(settings) as src:
        good = src.get_bytes(DETAIL)
    fresh = good + b"\n"  # another checksum and size: a different copy of the same file
    read = Store.read

    def read_the_old_copy(self, relpath):
        if self.status(relpath) == PRESENT and self.info(relpath).raw_bytes == len(good):
            self.write(relpath, fresh)  # the other writer replaces the file ...
            raise gzip.BadGzipFile("cut short")  # ... while this reader still has the old, cut-off one open
        return read(self, relpath)

    monkeypatch.setattr(Store, "read", read_the_old_copy)
    with CommunitySource(settings.with_overrides(offline=True)) as off:
        assert off.get_bytes(DETAIL) == fresh  # read again, not "damaged in the local mirror"
        assert off.status(DETAIL) == PRESENT and off.store.summary()["damaged"] == 0
    assert release.count(DETAIL) == 1


def test_a_fresh_copy_written_while_an_unparseable_one_is_read_is_served(
    settings, router, release, monkeypatch
):
    with CommunitySource(settings) as src:
        src.store.write(DETAIL, b"{not json}")  # a stored copy that does not parse
    read = Store.read

    def read_then_replace(self, relpath):
        data = read(self, relpath)
        if data == b"{not json}":
            self.write(relpath, release.files[DETAIL])  # a fresh copy arrives right after this read
        return data

    monkeypatch.setattr(Store, "read", read_then_replace)
    with CommunitySource(settings.with_overrides(offline=True)) as off:
        assert off.get_json(DETAIL)["id"] == fr.BIG
        assert off.status(DETAIL) == PRESENT and off.store.summary()["damaged"] == 0
    assert release.count(DETAIL) == 0


def test_invalid_json_is_fetched_once_more_then_reported(source, release):
    release.put(DETAIL, b"{this is not json}")
    with pytest.raises(UpstreamError, match="is not valid JSON"):
        source.get_json(DETAIL)
    assert release.count(DETAIL) == 2


@pytest.mark.parametrize(
    "body",
    [b"{this is not json}", b"[" * 100_000 + b"]" * 100_000],  # the second: too deep for the parser
    ids=["broken", "nested-too-deeply"],
)
def test_a_file_upstream_cannot_serve_as_json_is_not_fetched_again_for_an_hour(
    settings, router, release, monkeypatch, body
):
    release.put(DETAIL, body)
    with CommunitySource(settings) as src:
        with pytest.raises(UpstreamError, match="is not valid JSON"):
            src.get_json(DETAIL)
        assert release.count(DETAIL) == 2  # the stored copy, then one fresh copy
        for _ in range(3):  # every later read is answered from what is known: no request
            with pytest.raises(DamagedFile, match="upstream's copy is not valid JSON either"):
                src.get_json(DETAIL)
            with pytest.raises(DamagedFile):
                src.get_bytes(DETAIL)
        (result,) = src.fetch_many([DETAIL])  # a mirror run does not ask either
        assert result.status == "error" and "not valid JSON either" in result.error
        assert release.count(DETAIL) == 2
        assert src.status(DETAIL) == DAMAGED and src.store.summary()["damaged"] == 1  # reported as damaged
        release.put(DETAIL, fr.build_files()[DETAIL])  # upstream repaired the file
        monkeypatch.setattr(upstream_module, "UNPARSEABLE_HOLD_SECONDS", 0.0)  # an hour later
        assert src.get_json(DETAIL)["id"] == fr.BIG
        assert release.count(DETAIL) == 3 and src.status(DETAIL) == PRESENT


def test_a_byte_order_mark_is_no_reason_to_fetch_again(source, release):
    release.put(DETAIL, b"\xef\xbb\xbf" + release.files[DETAIL])
    assert source.get_json(DETAIL)["id"] == fr.BIG
    assert source.get_json(DETAIL)["id"] == fr.BIG
    assert release.count(DETAIL) == 1 and source.status(DETAIL) == PRESENT
    assert parse_json(b'\xef\xbb\xbf  {"a": 1}') == {"a": 1}


def test_json_nested_too_deeply_is_invalid_json():
    with pytest.raises(ValueError, match="nested too deeply"):  # not a RecursionError (that would be a 500)
        parse_json(b'{"a": ' + b"[" * 100_000 + b"]" * 100_000 + b"}")


def test_parse_json_repairs_cut_surrogate_pairs():
    value = parse_json(b'{"t": "half \\ud83d pair", "ok": "\\ud83d\\ude80", "k\\udc00": 1}')
    assert value["t"] == "half \ufffd pair" and value["ok"] == "🚀"
    assert json.dumps(value, ensure_ascii=False).encode("utf-8")  # writable as UTF-8 again
    assert parse_json(b'{"bad": "\xff"}')["bad"] == "\ufffd"


# --------------------------------------------------------------------------- bulk fetching


def test_fetch_many_reports_every_file(source, release):
    paths = ["index.json", DETAIL, f"communities/{fr.PERCENT}.json", "communities/404404.json"]
    release.fail("communities/404404.json", fr.proxy_forbidden())
    seen = []
    results = {r.relpath: r for r in source.fetch_many(paths, on_result=seen.append)}
    assert len(seen) == 4
    assert results["index.json"].status == PRESENT and results["index.json"].fetched
    assert results[DETAIL].raw_bytes == len(release.files[DETAIL])
    assert results[f"communities/{fr.PERCENT}.json"].status == ABSENT
    assert results["communities/404404.json"].status == "error"
    assert "HTTP 403" in results["communities/404404.json"].error
    again = {r.relpath: r for r in source.fetch_many(paths)}
    assert not again[DETAIL].fetched and again[DETAIL].status == PRESENT  # already there: skipped


def test_fetch_many_stops_when_upstream_keeps_failing(source, release):
    paths = [f"communities/{n}.json" for n in range(100000, 100020)]
    release.fail("*", *([500] * 200))
    results = source.fetch_many(paths, workers=1)
    failed = [r for r in results if r.status == "error" and not r.error.startswith("not attempted")]
    skipped = [r for r in results if r.error.startswith("not attempted")]
    assert len(results) == 20 and len(failed) == BREAKER_FAILURES and len(skipped) == 8
    assert f"{BREAKER_FAILURES} files in a row failed" in skipped[0].error


def test_fetch_many_can_be_cancelled(source, release):
    paths = [f"communities/{cid}.json" for cid in fr.PUBLISHED]
    results = source.fetch_many(paths, workers=1, should_stop=lambda: True)
    assert all(r.status == "error" and r.error == "cancelled" for r in results)
    assert release.total == 0


def test_fetch_many_offline_fetches_nothing(settings, router, release):
    with CommunitySource(settings.with_overrides(offline=True)) as src:
        src.store.mark_absent(f"communities/{fr.PERCENT}.json")
        results = {r.relpath: r for r in src.fetch_many([DETAIL, f"communities/{fr.PERCENT}.json"])}
    assert results[DETAIL].error == "offline mode: not fetched"
    assert results[f"communities/{fr.PERCENT}.json"].status == ABSENT
    assert release.total == 0


def test_the_rate_limiter_spaces_requests():
    free = RateLimiter(0)
    started = time.monotonic()
    for _ in range(100):
        free.acquire()
    assert time.monotonic() - started < 0.1
    limited = RateLimiter(50, burst=1)
    started = time.monotonic()
    for _ in range(4):
        limited.acquire()
    assert time.monotonic() - started >= 0.05  # three waits of 20 ms after the first token


def test_the_rate_is_kept_from_the_first_request_on():
    """No burst at the start: "20 requests per second" never sends several at once."""
    limiter = RateLimiter(20)
    started = time.monotonic()
    for _ in range(4):
        limiter.acquire()
    assert time.monotonic() - started >= 0.14  # three waits of 50 ms after the first token
    time.sleep(0.3)  # a quiet spell saves up no burst either
    started = time.monotonic()
    for _ in range(3):
        limiter.acquire()
    assert time.monotonic() - started >= 0.09


def test_a_pause_that_begins_while_a_request_waits_for_its_token_holds_it_too(source, release, monkeypatch):
    acquire, sent = source._limiter.acquire, []

    def acquire_while_upstream_asks_for_a_pause() -> None:
        acquire()
        if not sent:
            source._pause(0.4)  # another request of this source got a 503 with Retry-After meanwhile
        sent.append(None)

    get = source.http.get
    times: list[float] = []

    def timed_get(*args, **kwargs):
        times.append(time.monotonic())
        return get(*args, **kwargs)

    monkeypatch.setattr(source._limiter, "acquire", acquire_while_upstream_asks_for_a_pause)
    monkeypatch.setattr(source.http, "get", timed_get)
    started = time.monotonic()
    assert source.get_bytes(DETAIL) == release.files[DETAIL]
    assert len(times) == 1 and times[0] - started >= 0.35  # sent after the pause, not into it
