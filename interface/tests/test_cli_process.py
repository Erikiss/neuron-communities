"""The command line as a shell starts it: a process of its own on a mirror of the fake release (offline), whose
standard output and error are files, pipes, a full device or closed, block-buffered as in any shell or
unbuffered (PYTHONUNBUFFERED, which the container image sets).  typer's CliRunner calls the command inside
the test process with a buffer for each stream, so it sees none of this."""

from __future__ import annotations

import contextlib
import json
import os
import shutil
import signal
import socket
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

import httpx
import pytest
import respx

from nc_interface.service import Communities, MirrorRequest

from . import fakerelease as fr
from .conftest import make_settings

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="descriptors, /dev/full and sh are POSIX")

CLI = [sys.executable, "-c", "from nc_interface.cli import app; app()"]
BUFFERING = pytest.mark.parametrize("buffered", [True, False], ids=["buffered", "unbuffered"])
NEEDS_DEV_FULL = pytest.mark.skipif(not os.path.exists("/dev/full"), reason="needs /dev/full (always full)")


def _mirror(root: Path, request: MirrorRequest) -> Path:
    data = root / "data"
    release = fr.FakeRelease()
    with respx.mock(assert_all_called=False, assert_all_mocked=True) as mock:
        release.mount(mock)
        nc = Communities(make_settings(data))
        try:
            report = nc.mirror(request)
            assert report.failed == 0, report
            nc.deep.save()
        finally:
            nc.close()
        release.release_all()
    return data


@pytest.fixture(scope="module")
def whole(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A data directory with every published detail file of the fake release."""
    return _mirror(tmp_path_factory.mktemp("whole"), MirrorRequest(all=True))


@pytest.fixture(scope="module")
def partial(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A data directory with the detail file of BIG alone: neuron filters and in:prompts come with a note."""
    return _mirror(tmp_path_factory.mktemp("partial"), MirrorRequest(ids=[fr.BIG]))


def _env(data: Path, *, buffered: bool = True, **more: str) -> dict[str, str]:
    """The environment of a ``communities`` process on ``data``, offline, as a shell gives it (no COLUMNS: 80
    columns into a pipe or a file)."""
    dropped = ("PYTHONUNBUFFERED", "PYTHONIOENCODING", "COLUMNS")
    env = {k: v for k, v in os.environ.items() if not k.startswith("NC_") and k not in dropped}
    env.update(NC_DATA_DIR=str(data), NC_RELEASE_URL=fr.RELEASE_URL, NC_OFFLINE="1", **more)
    if not buffered:
        env["PYTHONUNBUFFERED"] = "1"
    return env


def _run(command: tuple[str, ...] | list[str], env: dict[str, str], **kw) -> subprocess.CompletedProcess:
    kw.setdefault("stdout", subprocess.PIPE)
    kw.setdefault("stderr", subprocess.PIPE)
    return subprocess.run([*CLI, *command], env=env, timeout=120, **kw)


# --------------------------------------------------------------------------- -o /dev/fd/N


@pytest.mark.parametrize("command", [("export", "plural"), ("show", fr.BIG, "-f", "raw")])
def test_a_descriptor_this_command_was_not_given_is_refused_not_written(whole, tmp_path, command):
    # Before: -o /dev/fd/N wrote into descriptor N whoever had opened it.  On a mirror, export and show -f raw
    # hold the manifest of the store and its journal at 3, 4 and 5 while they write: -o /dev/fd/3 (a forgotten
    # 3> FILE, a calling program without pass_fds) wrote the export into the manifest, ended with status 0 and
    # gave the caller nothing; the next command set the manifest aside as damaged and rebuilt it, without what
    # only the manifest knew (files known to be absent upstream).
    data = shutil.copytree(whole, tmp_path / "data")
    env = _env(data)
    names = ["/dev/fd/3", "/dev/fd/4", "/dev/fd/5"]
    if Path("/proc/self/fd").is_dir():
        names.append("/proc/self/fd/3")
    for name in names:
        done = _run([*command, "-o", name], env, text=True)
        n = name.rsplit("/", 1)[1]
        assert done.returncode == 1, (name, done.stderr)
        assert done.stdout == ""
        assert done.stderr.splitlines() in (
            [f"error: cannot write {name}: descriptor {n} was not passed to this command"],
            [f"error: cannot write {name}: Bad file descriptor"],  # not open at that moment
        ), done.stderr
    manifest = next(data.glob("*/manifest.sqlite"))
    with contextlib.closing(sqlite3.connect(manifest)) as db:
        assert db.execute("pragma integrity_check").fetchall() == [("ok",)]
    status = _run(["status", "--json"], env, text=True)
    assert status.returncode == 0, status.stderr
    assert not [p.name for p in data.rglob("*") if "damaged" in p.name]  # nothing set aside
    # a descriptor that the caller passes on is written as before (3> FILE)
    passed = tmp_path / "passed"
    with passed.open("wb") as target:
        fd = target.fileno()
        done = _run([*command, "-o", f"/dev/fd/{fd}"], env, pass_fds=(fd,))
    assert done.returncode == 0 and done.stderr == b"", done.stderr
    expected = tmp_path / "expected"
    assert _run([*command, "-o", str(expected)], env).returncode == 0
    assert passed.read_bytes() == expected.read_bytes() != b""


# --------------------------------------------------------------------------- a standard output that fails


@NEEDS_DEV_FULL
@BUFFERING
@pytest.mark.parametrize(
    "command",
    [
        ("search", "", "--json"),  # 22 KB of JSON at once, more than the buffer holds
        ("export", "", "-f", "ndjson"),  # 12 KB, a line at a time
        ("show", fr.BIG, "-f", "json"),
        ("show", fr.BIG),  # the rich console
        ("random", "-n", "14", "--seed", "1", "--json"),
        ("glossary",),
        ("--help",),
    ],
)
def test_a_standard_output_on_a_full_disk_is_one_red_line(whole, command, buffered):
    # Before: only what was still in the buffer at the end of a command was reported as one line.  A write
    # during the command (an output bigger than the buffer, or any output with PYTHONUNBUFFERED) ended in a
    # traceback, block-buffered with status 120 and "Exception ignored ... flushing sys.stdout".
    with open("/dev/full", "wb") as full:
        done = _run(command, _env(whole, buffered=buffered), stdout=full, text=True)
    assert done.returncode == 1
    assert done.stderr.splitlines() == ["error: cannot write the standard output: No space left on device"]


#: Sets a size limit for the files the command writes (RLIMIT_FSIZE) and starts it: a write that crosses the
#: limit is cut short (as on a disk that fills up), the next one fails with EFBIG (Python ignores SIGXFSZ).
LIMITED = (
    "import os, resource, sys; resource.setrlimit(resource.RLIMIT_FSIZE, (int(sys.argv[1]),) * 2); "
    "os.execv(sys.executable, [sys.executable, *sys.argv[2:]])"
)


@pytest.mark.skipif(not hasattr(os, "execv"), reason="needs resource limits")
@BUFFERING
@pytest.mark.parametrize(
    "command", [("show", fr.BIG, "-f", "json"), ("search", "", "--json"), ("show", fr.BIG)]
)
def test_a_file_that_reaches_its_size_limit_is_one_red_line_not_a_short_file(
    whole, tmp_path, command, buffered
):
    # Before: with PYTHONUNBUFFERED (the container image sets it) the text went straight to the descriptor and
    # what a short write left out was dropped: on a disk that filled up during a write, `show 300101 -f json >
    # FILE` left a cut file and ended with status 0 and no word.
    pytest.importorskip("resource")
    limit = 8 * 1024 * 1024
    target = tmp_path / "out"
    target.write_bytes(b"\0" * (limit - 1000))  # room for 1,000 more bytes, less than any of these outputs
    with target.open("ab") as out:
        done = subprocess.run(
            [sys.executable, "-c", LIMITED, str(limit), *CLI[1:], *command],
            stdout=out,
            stderr=subprocess.PIPE,
            text=True,
            env=_env(whole, buffered=buffered),
            timeout=120,
        )
    assert done.returncode == 1
    assert done.stderr.splitlines() == ["error: cannot write the standard output: File too large"]


@BUFFERING
@pytest.mark.parametrize(
    "command",
    [
        ("search", "plural"),
        ("export", "plural"),
        ("show", fr.BIG),
        ("show", fr.BIG, "-f", "raw"),
        ("status", "--json"),
    ],
)
def test_a_command_started_without_a_standard_output_says_so(whole, command, buffered):
    # Before: started with >&- (sys.stdout is None), export, show and status --json ended in a traceback
    # ("'NoneType' object has no attribute 'write'"), and search ended with status 0, printing into nothing.
    done = subprocess.run(
        ["sh", "-c", 'exec "$@" >&-', "sh", *CLI, *command],
        stderr=subprocess.PIPE,
        text=True,
        env=_env(whole, buffered=buffered),
        timeout=120,
    )
    assert done.returncode == 1
    assert done.stderr.splitlines() == ["error: cannot write the standard output: Bad file descriptor"]


@BUFFERING
def test_a_server_started_without_a_standard_output_logs_to_stderr(whole, buffered):
    # Before: `communities serve >&-` stopped at its start with a traceback (uvicorn could not set up the log
    # format of a standard output that is None); with a standard output that fails every write, each request
    # would have printed a logging error instead of its line.  The access log goes to stderr now.  And descriptor
    # 1 stayed free: the event loop (uvloop) took it, and at the end of a server stopped with Ctrl-C libuv aborted
    # the process ("uv__close: Assertion `fd > STDERR_FILENO' failed", SIGABRT instead of status 0).
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    server = subprocess.Popen(
        ["sh", "-c", 'exec "$@" >&-', "sh", *CLI, "serve", "--port", str(port)],
        stderr=subprocess.PIPE,
        text=True,
        env=_env(whole, buffered=buffered),
    )
    try:
        with httpx.Client(base_url=f"http://127.0.0.1:{port}", trust_env=False, timeout=5) as client:
            for _ in range(300):
                assert server.poll() is None, server.stderr.read() if server.stderr else ""
                with contextlib.suppress(httpx.TransportError):
                    if client.get("/healthz").status_code == 200:
                        break
                time.sleep(0.1)
            assert client.get("/api/v1/info").status_code == 200
    finally:
        server.send_signal(signal.SIGINT)  # Ctrl-C
        try:
            _, said = server.communicate(timeout=30)
        except subprocess.TimeoutExpired:
            server.kill()
            _, said = server.communicate()
    assert '"GET /api/v1/info HTTP/1.1" 200' in said, said
    assert "Traceback" not in said and "Logging error" not in said, said
    assert server.returncode == 0 and "Assertion" not in said, (server.returncode, said)


def test_an_mcp_server_started_without_a_standard_output_says_so(whole):
    # Before: `communities mcp >&-` ended in a traceback ("'NoneType' object has no attribute 'buffer'").
    done = subprocess.run(
        ["sh", "-c", 'exec "$@" >&-', "sh", *CLI, "mcp"],
        stdin=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
        env=_env(whole),
        timeout=120,
    )
    assert done.returncode == 1
    assert done.stderr.splitlines() == ["error: cannot write the standard output: Bad file descriptor"]


# --------------------------------------------------------------------------- the notes of an export


@BUFFERING
@pytest.mark.parametrize(
    "command",
    [
        ("export", "L1:77"),
        ("export", "in:prompts plural", "-f", "ndjson"),
        ("export", "in:prompts plural", "-f", "md", "-o", "-"),
    ],
)
def test_the_notes_of_an_export_follow_its_data_and_a_closed_stderr_ends_it_quietly(
    partial, command, buffered
):
    # Before: the notes went to stderr at once while the data waited in the buffer of stdout: with 2>&1 the
    # first line a reader got was a note, not the CSV header.  And when stderr's reader was gone, rich pointed
    # the standard OUTPUT at os.devnull, Python's flush of stderr at exit failed again: status 120.
    env = _env(partial, buffered=buffered)
    alone = _run(command, env)
    assert alone.returncode == 0 and alone.stdout and b"note: " in alone.stderr, alone.stderr
    merged = _run(command, env, stderr=subprocess.STDOUT)
    assert merged.returncode == 0
    assert merged.stdout == alone.stdout + alone.stderr  # the data first, then the notes
    read, write = os.pipe()
    os.close(read)  # stderr's reader is gone (2>&1 | head -1 after its line)
    try:
        closed = _run(command, env, stderr=write)
    finally:
        os.close(write)
    assert closed.returncode == 1  # quietly, as for a standard output whose reader is gone
    assert closed.stdout == alone.stdout


@pytest.mark.parametrize(
    "command",
    [
        ("export", "L1:77"),
        ("export", "in:prompts plural", "-f", "ndjson"),
        ("export", "L1:77", "-f", "md"),
        ("export", "plural", "-f", "md", "--details"),  # "summary only" for the community not mirrored
    ],
)
@pytest.mark.parametrize("name", ["/dev/stderr", "/dev/fd/2", "/dev/fd/N"])
def test_an_export_into_the_standard_error_gets_no_note_lines(partial, tmp_path, command, name):
    # Before: `export ... -o /dev/stderr 2>> LOG` (the README's way to add an export to a log) left out the
    # "wrote" line, but the notes and the "summary only" lines still followed the data into LOG, wrapped at 80
    # columns; a Markdown export carried its notes twice.
    env = _env(partial)
    reference = tmp_path / "reference"
    done = _run([*command, "-o", str(reference)], env, text=True)
    assert done.returncode == 0 and ("note: " in done.stderr or "summary only" in done.stderr), done.stderr
    log = tmp_path / "log"
    log.write_bytes(b"what the log held\n")
    with log.open("ab") as appended:
        if name == "/dev/fd/N":  # 3>&2 2>> LOG: another descriptor of the same file
            fd = appended.fileno()
            done = _run([*command, "-o", f"/dev/fd/{fd}"], env, stderr=appended, pass_fds=(fd,))
        else:
            done = _run([*command, "-o", name], env, stderr=appended)
    assert done.returncode == 0 and done.stdout == b""
    assert log.read_bytes() == b"what the log held\n" + reference.read_bytes()


# --------------------------------------------------------------------------- a standard output not in UTF-8


@pytest.mark.parametrize("encoding", ["cp1252", "ascii"])
def test_a_standard_output_in_another_encoding_gets_every_answer(whole, tmp_path, encoding):
    # Before: with a standard output in another encoding than UTF-8 (PYTHONIOENCODING, a locale, a code page on
    # Windows) search, show and info stopped at the first character it lacks (γ, ·, —, ≥) with a traceback,
    # status 1 and an empty or partial file; only `export > FILE` wrote UTF-8.
    env = _env(whole)
    commands = [
        ("search", "plural"),
        ("search", "plural", "--md"),
        ("search", "plural", "--json"),
        ("show", fr.BIG),
        ("show", fr.BIG, "-f", "json"),
        ("info",),
    ]
    for command in commands:
        utf8 = _run(command, {**env, "PYTHONIOENCODING": "utf-8"})
        assert utf8.returncode == 0, utf8.stderr
        # into a file: UTF-8, the same bytes as from a UTF-8 standard output
        files = {}
        for name, enc in (("utf8", "utf-8"), ("other", encoding)):
            files[name] = tmp_path / f"{name}.out"
            with files[name].open("wb") as out:
                done = _run(command, {**env, "PYTHONIOENCODING": enc}, stdout=out)
            assert done.returncode == 0, (command, done.stderr)
        assert files["other"].read_bytes() == files["utf8"].read_bytes(), command
        assert any(ord(c) > 127 for c in files["other"].read_text("utf-8")), command
        # into a pipe (or a terminal): its encoding, with \u escapes for what it lacks; JSON stays the same JSON
        piped = _run(command, {**env, "PYTHONIOENCODING": encoding})
        assert piped.returncode == 0, (command, piped.stderr)
        if "json" in command or "--json" in command:
            assert json.loads(piped.stdout.decode(encoding)) == json.loads(utf8.stdout), command
        else:
            assert piped.stdout == utf8.stdout.decode("utf-8").encode(encoding, "backslashreplace"), command
