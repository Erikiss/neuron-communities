"""Command line: ``nc-interface`` (alias ``communities``).

Every command is a thin layer over :class:`nc_interface.service.Communities`,
the same object the HTTP API, the MCP server and the hive bridge use.

``communities local build`` compiles a world of the ``neuron_communities`` pipeline into a local
release (:mod:`nc_interface.localworld`, needs numpy), ``communities local check DIR`` validates one,
and ``communities --local DIR <command>`` (or ``NC_LOCAL_RELEASE=DIR``) serves it instead of
Goodfire's release.
"""

from __future__ import annotations

import codecs
import contextlib
import errno
import io
import json
import os
import re
import sqlite3
import stat
import sys
from pathlib import Path
from typing import Annotated, Any

import typer
from pydantic import ValidationError
from rich.cells import cell_len
from rich.console import Console, Group, RenderableType
from rich.markup import escape as _markup_escape
from rich.measure import Measurement
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    TextColumn,
    TimeElapsedColumn,
    TimeRemainingColumn,
)
from rich.table import Table
from rich.text import Text

from .catalog import NotFound
from .config import Settings
from .local import LOCAL_MIRROR_REFUSAL, serve_command, serve_command_note
from .models import TAU_LAYER, CommunitySummary, display_name, fmt_gamma
from .render import terminal_safe
from .search import SearchQuery
from .service import NO_DETAIL_FILE, Communities, MirrorRequest
from .upstream import CommunitiesError, NotMirrored


class _Cli(typer.Typer):
    """The command line's app.  Before a command it sets up the standard output so that every failure to write
    it is seen (:func:`_prepare_stdout`) and reported as one red line (:class:`_OutputFailed`); after every
    command (``--help`` and a refusal too) it writes out what is still in the buffers of the standard output
    and error, while it can still say how that went (:func:`_settle_stdout`, :func:`_settle_stderr`)."""

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        stdout = sys.stdout
        coding = (stdout.encoding, stdout.errors) if isinstance(stdout, io.TextIOWrapper) else None
        _prepare_stdout()
        try:
            return self._run(*args, **kwargs)
        finally:
            # A caller in the same process (a notebook) gets its own stream back, in the encoding it had there.
            sys.stdout = stdout
            if coding is not None and (stdout.encoding, stdout.errors) != coding:
                with contextlib.suppress(OSError, ValueError):  # it flushes: what failed was said already
                    stdout.reconfigure(encoding=coding[0], errors=coding[1])

    def _run(self, *args: Any, **kwargs: Any) -> Any:
        try:
            try:
                result = super().__call__(*args, **kwargs)
            except _OutputFailed as exc:
                raise _output_failed(exc) from None
        except SystemExit as end:
            failed = _settle_stdout()
            failed = _settle_stderr() or failed
            if failed and not end.code:  # the command went well, its output did not
                raise SystemExit(1) from None
            raise
        failed = _settle_stdout()
        if _settle_stderr() or failed:
            raise SystemExit(1)
        return result


class _OutputFailed(Exception):
    """A write into the standard output failed for another reason than a reader that is gone: a full disk, a
    file size limit, a descriptor that is not open.  :class:`_Cli` reports it as one red line and status 1."""

    def __init__(self, cause: OSError) -> None:
        super().__init__(cause.strerror or _message(cause))
        self.cause = cause


class _Stdout:
    """The standard output of a command (``sys.stdout``): a failure to write it raises :class:`_OutputFailed`
    instead of an OSError, which would end in a traceback, as would Python's own flush at exit (status 120).
    A reader that is gone (EPIPE) stays an OSError: typer ends a closed pipe quietly with status 1."""

    def __init__(self, stream: Any) -> None:
        self.stream = stream

    def write(self, text: str) -> int:
        try:
            written = self.stream.write(text)
        except OSError as exc:
            if exc.errno == errno.EPIPE:
                raise
            raise _OutputFailed(exc) from exc
        return len(text) if written is None else int(written)  # a tee or ipykernel 5's stream returns None

    def writelines(self, lines: Any) -> None:
        for line in lines:
            self.write(line)

    def flush(self) -> None:
        try:
            self.stream.flush()
        except OSError as exc:
            if exc.errno == errno.EPIPE:
                raise
            raise _OutputFailed(exc) from exc

    def __getattr__(self, name: str) -> Any:  # fileno, isatty, encoding, buffer ...: the stream's
        return getattr(self.stream, name)


class _NoStdout:
    """The standard output of a command started without one (``>&-``: ``sys.stdout`` is None): every write fails
    as a write into a descriptor that is not open does, so the command says so instead of printing into nothing
    (rich) or failing with an AttributeError (``sys.stdout.write``)."""

    encoding = "utf-8"
    errors = "strict"
    closed = False

    def write(self, text: str) -> int:
        raise OSError(errno.EBADF, os.strerror(errno.EBADF))

    def fileno(self) -> int:
        raise OSError(errno.EBADF, os.strerror(errno.EBADF))

    def flush(self) -> None:
        pass

    def isatty(self) -> bool:
        return False


def _no_stdout() -> bool:
    """Whether this command was started without a standard output (``>&-``, see :class:`_NoStdout`)."""
    return isinstance(getattr(sys.stdout, "stream", None), _NoStdout)


def _utf8(encoding: str | None) -> bool:
    try:
        return codecs.lookup(encoding or "").name == "utf-8"
    except LookupError:
        return False


def _prepare_stdout() -> None:
    """Set up the standard output of a command line run (once):

    - every write goes through :class:`_Stdout`, which reports a failure as one red line;
    - started with ``>&-`` it is :class:`_NoStdout` (descriptor 1 then points at os.devnull:
      :func:`_hold_descriptor_1`);
    - with PYTHONUNBUFFERED (``python -u``, which the container image sets) Python writes the text straight to
      the descriptor and drops what a short write leaves (a disk that fills up, a file size limit): the text
      then goes through a buffer, which writes all of it or fails (each line at once, as before);
    - in another encoding than UTF-8 (PYTHONIOENCODING, a locale, Windows) a file gets UTF-8, as ``export >
      FILE`` does, and a terminal or a pipe keeps its encoding with ``\\u`` escapes for what it cannot hold
      (JSON: :func:`_json_out`) instead of stopping with a UnicodeEncodeError.
    """
    stream = sys.stdout
    if isinstance(stream, _Stdout):
        return
    if stream is None:
        _hold_descriptor_1()
        sys.stdout = _Stdout(_NoStdout())  # type: ignore[assignment]
        return
    if isinstance(stream, io.TextIOWrapper):
        encoding, errors = stream.encoding, stream.errors
        if not _utf8(encoding):
            if _regular_file(stream):
                encoding = "utf-8"
            else:
                errors = "backslashreplace"
        if type(stream.buffer) is io.FileIO:  # unbuffered: nothing between the text and the descriptor
            raw = io.FileIO(stream.fileno(), "w", closefd=False)
            stream = io.TextIOWrapper(
                io.BufferedWriter(raw), encoding=encoding, errors=errors, newline="\n", line_buffering=True
            )
        elif (encoding, errors) != (stream.encoding, stream.errors):
            stream.reconfigure(encoding=encoding, errors=errors)
    sys.stdout = _Stdout(stream)  # type: ignore[assignment]


def _hold_descriptor_1() -> None:
    """Point descriptor 1 at os.devnull when it is not open (``>&-``).  The next descriptor the process opened
    would get its number and be taken for the standard output: the event loop of ``serve`` (uvloop) got it, and
    libuv aborted the server at its end, as it never closes a standard descriptor.  The command still has no
    standard output (:class:`_NoStdout`)."""
    try:
        os.fstat(1)
    except OSError:
        with contextlib.suppress(OSError):
            held = os.open(os.devnull, os.O_WRONLY)  # the lowest free descriptor: 1, unless 0 is closed too
            if held != 1:
                try:
                    os.dup2(held, 1, inheritable=False)
                finally:
                    os.close(held)


app = _Cli(
    name="nc-interface",
    help="Search, read, export and mirror Goodfire's neuron communities of Llama-3.1-8B.",
    no_args_is_help=True,
    add_completion=False,
    rich_markup_mode="rich",
)


class _ErrConsole(Console):
    """The console of the standard error.  A reader of it that is gone ends the command quietly with status 1,
    as one of the standard output does: rich's own handler points the standard output's descriptor at
    os.devnull, so Python's flush of the standard error at exit failed again (status 120)."""

    def on_broken_pipe(self) -> None:
        self.quiet = True
        _to_devnull(sys.stderr)
        raise SystemExit(1)


out = Console()
err = _ErrConsole(stderr=True)


# Everything this module prints to the terminal goes through terminal_safe: text of the release or of a
# local-release.json (and what a user typed) shows its control characters as ⟨U+001B⟩ instead of moving
# the cursor, erasing lines or setting a title, a link or the clipboard.  --json and -o FILE stay exact.
def _esc(text: object) -> str:
    """Text for a Rich markup string: control characters made visible, then markup escaped."""
    return _markup_escape(terminal_safe(str(text)))


def _text(text: object = "", *args: Any, **kwargs: Any) -> Text:
    """A Rich ``Text`` (never read as markup) of terminal-safe text."""
    return Text(terminal_safe(str(text)), *args, **kwargs)


#: What JSON keeps raw inside its strings although a terminal acts on it (C0 is escaped by JSON itself).
_JSON_RAW = re.compile("[\x7f-\x9f\u061c\u200e\u200f\u202a-\u202e\u2066-\u2069]")


def _json_safe(text: str) -> str:
    """JSON text with those characters written as ``\\u`` escapes: the same JSON for every parser."""
    return _JSON_RAW.sub(lambda m: f"\\u{ord(m.group()):04x}", text)


_state: dict[str, Any] = {}

POLITENESS = (
    "Downloads are rate limited and resumable. The data belongs to Goodfire AI and is subject to Goodfire's "
    "terms of use (https://www.goodfire.com/legal/websitetos): keep mirrors for personal, non-commercial "
    "research; a full mirror and any redistribution need Goodfire's consent."
)


@app.callback()
def main(
    data_dir: Annotated[
        Path | None, typer.Option("--data-dir", help="Where the mirror lives.", envvar="NC_DATA_DIR")
    ] = None,
    offline: Annotated[
        bool, typer.Option("--offline", help="Never touch the network; use only what is mirrored.")
    ] = False,
    release_url: Annotated[
        str | None,
        typer.Option("--release-url", help="Pin a release instead of discovering the current one."),
    ] = None,
    rps: Annotated[
        float | None, typer.Option("--rps", help="Upstream requests per second (politeness).")
    ] = None,
    concurrency: Annotated[
        int | None, typer.Option("--concurrency", help="Upstream requests in flight at once.")
    ] = None,
    local: Annotated[
        Path | None,
        typer.Option(
            "--local",
            help="Serve this local release (a directory `communities local build` wrote) instead of "
            "Goodfire's release; nothing is downloaded. Also NC_LOCAL_RELEASE.",
        ),
    ] = None,
) -> None:
    if local is not None and release_url:
        raise _fail("give --local or --release-url, not both: one process serves one release")
    # An explicit choice on the command line wins over the other kind of release in the environment.
    if local is not None:
        os.environ.pop("NC_RELEASE_URL", None)
    elif release_url:
        os.environ.pop("NC_LOCAL_RELEASE", None)
    settings = _guard(
        lambda: Settings.from_env().with_overrides(
            data_dir=data_dir,
            release_url=release_url,
            requests_per_second=rps,
            max_concurrency=concurrency,
            offline=True if offline else None,
            local_release=local,
        )
    )
    _state["settings"] = settings


def _settings() -> Settings:
    return _state.get("settings") or _guard(Settings.from_env)


def _service() -> Communities:
    # A local release is opened here: a directory that is none is one red line, not a traceback.
    return _guard(lambda: Communities(_settings()))


def _message(exc: BaseException) -> str:
    """An error as one readable line; pydantic's validation errors as ``field: problem; …``."""
    if isinstance(exc, ValidationError):
        parts = []
        for e in exc.errors():
            where = ".".join(str(x) for x in e.get("loc", ()))
            what = str(e.get("msg", "")).removeprefix("Value error, ")
            parts.append(f"{where}: {what}" if where else what)
        text = "; ".join(parts)
    else:
        text = str(exc)
    return _one_line(text) or type(exc).__name__


def _one_line(text: str) -> str:
    """``text`` on one line: a run of white space with a line break or a tab in it becomes one space.  A run of
    plain spaces stays as it is: it may be part of a path that a message quotes for the shell."""
    return re.sub(r"\s+", lambda m: m.group() if m.group().strip(" ") == "" else " ", text).strip()


def _say_error(message: str) -> None:
    # after what the standard output holds (2>&1 keeps the order), on one line that rich does not break
    _flush_stdout()
    err.print(f"[red]error:[/red] {_esc(_one_line(message))}", soft_wrap=True)


def _fail(message: str, code: int = 1) -> typer.Exit:
    _say_error(message)
    return typer.Exit(code)


def _flush_stdout() -> None:
    """Write out what the standard output holds, so that a line printed on the standard error next comes after
    it where both go to one file or pipe (``2>&1``).  A failure is left for :func:`_settle_stdout` to report."""
    stream = getattr(sys.stdout, "rich_proxied_file", sys.stdout)  # under a progress bar: the stream itself
    with contextlib.suppress(AttributeError, OSError, ValueError, _OutputFailed):
        stream.flush()


def _to_devnull(stream: Any) -> None:
    """Point the descriptor of ``stream`` at os.devnull: what is left for it can go nowhere."""
    with contextlib.suppress(AttributeError, OSError, ValueError):
        fd = stream.fileno()
        devnull = os.open(os.devnull, os.O_WRONLY)
        try:
            os.dup2(devnull, fd)
        finally:
            os.close(devnull)


def _output_failed(exc: _OutputFailed) -> SystemExit:
    """One red line for a standard output that cannot be written; its descriptor then points at os.devnull."""
    _to_devnull(sys.stdout)
    with contextlib.suppress(OSError, SystemExit):  # the standard error may be gone as well
        _say_error(f"cannot write the standard output: {exc}")
    return SystemExit(1)


def _settle_stdout() -> bool:
    """Write out what is still in the buffer of the standard output at the end of a command; True if that
    failed (the command then ends with status 1).

    Into a pipe or a file the standard output is block-buffered, so a reader that stopped early (``| head``)
    or a full disk often shows only at this flush; Python's own flush at exit would end the process with status
    120 and an "Exception ignored ... BrokenPipeError" on stderr.  A reader gone ends the command quietly, as
    typer ends one that is seen earlier; any other failure is one red line.  Either way the descriptor then
    points at os.devnull, since what is left can go nowhere."""
    stream = sys.stdout
    stream = getattr(stream, "wrapped", stream)  # click's PacifyFlushWrapper, once typer saw the pipe close
    stream = stream.stream if isinstance(stream, _Stdout) else stream
    try:
        stream.flush()
        return False
    except (AttributeError, ValueError):  # no stream, or a closed one: nothing is left to write
        return False
    except OSError as exc:
        if exc.errno != errno.EPIPE:
            with contextlib.suppress(OSError, SystemExit):  # the standard error may be gone as well
                _say_error(f"cannot write the standard output: {exc.strerror or _message(exc)}")
    _to_devnull(stream)
    return True


def _settle_stderr() -> bool:
    """Write out what is still in the buffer of the standard error at the end of a command; True if that failed
    (a reader that is gone, a full disk: the command then ends with status 1, not with Python's 120 at exit).
    The descriptor then points at os.devnull."""
    stream = sys.stderr
    stream = getattr(stream, "wrapped", stream)  # click's PacifyFlushWrapper
    try:
        stream.flush()
        return False
    except (AttributeError, ValueError):
        return False
    except OSError:
        _to_devnull(stream)
        return True


#: ``-o`` names of a descriptor this process already has: ``-`` (standard output), /dev/stdin, /dev/stdout,
#: /dev/stderr, /dev/fd/N and /proc/self/fd/N.  Such an output is written byte for byte to that descriptor.
#: Opened by name, the path would be a file of its own (Linux reopens what the descriptor points to): it would
#: truncate a file that ``>>`` or ``2>>`` appends to, start at offset 0 of one that another descriptor shares
#: (``> f 2>&1``) and fail on a socket (a service's journal, a program that runs this one).
_STANDARD_NAMES = {"-": 1, "/dev/stdin": 0, "/dev/stdout": 1, "/dev/stderr": 2}
_FD_NAME = re.compile(r"/(?:dev|proc/self)/fd/(\d{1,9})")


def _descriptor(output: Path | None) -> int | None:
    """The descriptor that the ``-o`` name ``output`` stands for (``-``: 1), or None for a file."""
    if output is None:
        return None
    name = str(output)
    if name in _STANDARD_NAMES:
        return _STANDARD_NAMES[name]
    found = _FD_NAME.fullmatch(name)
    return int(found.group(1)) if found else None


def _is_stdout(output: Path | None) -> bool:
    """``output`` is a descriptor (standard output, standard error, /dev/fd/N), not a file: written as it is,
    with no "wrote" line (it would land in the same file or pipe, ``> f 2>&1``, or in the data itself)."""
    return _descriptor(output) is not None


def _open_output(output: Path) -> Any:
    """A text stream that writes ``output`` byte for byte as UTF-8: the file (made with its directory), or for
    ``-``, /dev/stdout, /dev/stderr and /dev/fd/N the descriptor as it is (its offset, ``>>``, a pipe or a
    socket).  A path or descriptor that cannot be written is one red line, and so is a descriptor that this
    command was not given (:func:`_given`)."""
    try:
        fd = _descriptor(output)
        if fd is not None:
            stream = {1: sys.stdout, 2: sys.stderr}.get(fd)
            if stream is not None:  # what was written there before goes first
                stream.flush()
                try:
                    fd = stream.fileno()
                except (AttributeError, ValueError):  # io.UnsupportedOperation too
                    # no descriptor (a test runner's buffer, a notebook): the stream itself
                    return _Unclosed(stream)
            elif not _given(fd):
                raise _fail(f"cannot write {output}: descriptor {fd} was not passed to this command")
            # a descriptor that is not open (or only for reading) is a red line, here or at the first write
            return open(fd, "w", encoding="utf-8", closefd=False)  # noqa: SIM115 - the caller closes it
        output.parent.mkdir(parents=True, exist_ok=True)
        return open(output, "w", encoding="utf-8")  # noqa: SIM115 - the caller closes it
    except OSError as exc:
        if _reader_gone(exc, output):
            raise
        raise _fail(f"cannot write {output}: {exc.strerror or _message(exc)}") from None


def _given(fd: int) -> bool:
    """Whether the descriptor ``fd`` came from whoever started this command (``3> FILE``, a pipe that a calling
    program passes on), not from the command itself: what the process inherited is inheritable, while Python
    and SQLite open their own files close-on-exec (the manifest of the mirror and its journal often sit at 3, 4
    and 5).  A descriptor that is not open raises OSError (EBADF)."""
    return os.get_inheritable(fd)


def _reader_gone(exc: OSError, output: Path | None) -> bool:
    """A write into a descriptor whose reader stopped reading (``-o - | head``): such an error is raised as it
    is, and typer ends quietly with status 1, as for anything else written into a pipe that closed early."""
    return exc.errno == errno.EPIPE and (output is None or _is_stdout(output))


class _Unclosed:
    """``stream`` (standard output or error without a descriptor), whose close() only flushes it."""

    def __init__(self, stream: Any) -> None:
        self.write = stream.write
        self.close = stream.flush


def _close_quietly(stream: Any) -> None:
    """Close a stream that already failed (its error is the one to report)."""
    with contextlib.suppress(OSError):
        stream.close()


def _write(text: str, output: Path | None, *, json_text: bool = False) -> None:
    """Text to stdout, or byte for byte to the file ``output`` (``-`` or /dev/stdout: to stdout, /dev/stderr
    and /dev/fd/N: to that descriptor, byte for byte).  On stdout control characters are made visible
    (:func:`terminal_safe`); JSON (``json_text``) keeps its meaning with ``\\u`` escapes instead."""
    if output is None:
        text = _json_out(text) if json_text else terminal_safe(text)
        sys.stdout.write(text if text.endswith("\n") else text + "\n")
        return
    stream = _open_output(output)
    try:
        stream.write(text)
        stream.close()  # flushes: a disk that is full fails here
    except OSError as exc:
        _close_quietly(stream)
        if _reader_gone(exc, output):
            raise
        raise _fail(f"cannot write {output}: {exc.strerror or _message(exc)}") from None
    if not _is_stdout(output):  # on a descriptor the line would land in the same file or pipe (> f 2>&1)
        err.print(f"wrote {_esc(str(output))} ({len(text.encode('utf-8')):,} bytes)")


def _regular_file(stream: Any) -> bool:
    """Whether ``stream`` writes into a regular file (``> FILE``): only there does every byte stay as it is,
    since a terminal or a pipe (``| head``, ``| less``, which end in a terminal) would act on control codes."""
    try:
        return stat.S_ISREG(os.fstat(stream.fileno()).st_mode)
    except (AttributeError, OSError, ValueError):  # no descriptor: a test runner's buffer, a notebook
        return False


def _json(obj: Any) -> None:
    data = obj.model_dump(mode="json") if hasattr(obj, "model_dump") else obj
    sys.stdout.write(_json_out(json.dumps(data, ensure_ascii=False, indent=2)) + "\n")


_NON_ASCII = re.compile(r"[^\x00-\x7f]")


def _json_out(text: str) -> str:
    """JSON text for the standard output (:func:`_json_safe`).  Where the standard output is not UTF-8 (a
    terminal or a pipe in another encoding, see :func:`_prepare_stdout`) every other non-ASCII character is a
    ``\\u`` escape as well: the same JSON, which that encoding can hold."""
    text = _json_safe(text)
    if not _utf8(getattr(sys.stdout, "encoding", None)):
        text = _NON_ASCII.sub(lambda m: json.dumps(m.group())[1:-1], text)
    return text


def _csv(value: str | None) -> list[str] | None:
    return [v.strip() for v in value.split(",") if v.strip()] if value else None


def _kl(value: float | None) -> str:
    from .render import kl

    return kl(value)


#: Below this terminal width a hit list is printed as two lines per community instead of a table.
WIDE = 118
#: A table needs room for this much of the name column (or for the longest name, if shorter): with less, the
#: names would come out a few letters per line, so the hits are listed as lines instead.
NAME_MIN = 20


def _whole(rows: list[CommunitySummary]) -> dict[str, list[str]]:
    """Columns for all of each community, next to its main span: a neuron look-up or an overlap counts every
    neuron of a community, also those outside the main span (which the columns neurons and span describe)."""

    def layers(c: CommunitySummary) -> str:
        t = c.total
        if t.layer_min is None or t.layer_max is None:
            return "?"
        return f"L{t.layer_min}" if t.layer_min == t.layer_max else f"L{t.layer_min}-L{t.layer_max}"

    return {
        "all neurons": [str(c.total.n_neurons) if c.total.n_neurons is not None else "?" for c in rows],
        "all layers": [layers(c) for c in rows],
    }


def _table(
    rows: list[CommunitySummary],
    *,
    title: str | None = None,
    extra: dict[str, list[str]] | None = None,
    whole: bool = False,
) -> RenderableType:
    """Hits as a table on a wide terminal, else as two readable lines each (the name never gets cut).

    A table is drawn only where every column fits whole beside :data:`NAME_MIN` characters of the name: the
    columns other than the name are never cut (an id is what a reader copies), and the more columns a view
    adds, the wider the terminal it needs.

    ``whole``: the columns neurons and span are named as the main span's, followed by all of the community
    (:func:`_whole`), for views that count every neuron of a community.
    """
    if whole:
        extra = {**_whole(rows), **(extra or {})}
    if out.width < WIDE:
        return _listing(rows, title=title, extra=extra, whole=whole)
    columns: list[tuple[str, list[str], dict[str, Any]]] = [
        ("id", [c.id + (" ★" if c.curated else "") for c in rows], {"style": "cyan"}),
        ("class", [c.class_id for c in rows], {}),
        ("γ", [fmt_gamma(c.gamma) for c in rows], {"justify": "right"}),
        ("span neurons" if whole else "neurons", [str(c.n_neurons) for c in rows], {"justify": "right"}),
        ("main span" if whole else "span", [c.span_label for c in rows], {}),
        ("prompts", [f"{c.n_prompts:,}" for c in rows], {"justify": "right"}),
        ("nec", [_kl(c.nec_med) for c in rows], {"justify": "right"}),
        ("suff", [_kl(c.suff_med) for c in rows], {"justify": "right"}),
        *((name, vals, {"justify": "right"}) for name, vals in (extra or {}).items()),
    ]
    names = [display_name(c) for c in rows]
    # Text objects throughout: a title (the user's query) or a cell (the release's data) is never read as markup.
    table = Table(title=_text(title) if title else None, show_lines=False, header_style="bold")
    for header, cells, style in columns:
        widest = max((cell_len(terminal_safe(v)) for v in [header, *cells]), default=1)
        table.add_column(header, no_wrap=True, min_width=widest, **style)
    longest = max((cell_len(terminal_safe(n)) for n in names), default=1)
    table.add_column("name", ratio=1, overflow="fold", min_width=min(NAME_MIN, max(longest, 4)))
    for i, name in enumerate(names):
        table.add_row(*(_text(cells[i]) for _, cells, _ in columns), _text(name))
    if Measurement.get(out, out.options.update_width(10_000), table).minimum > out.width:
        return _listing(rows, title=title, extra=extra, whole=whole)
    return table


def _listing(
    rows: list[CommunitySummary],
    *,
    title: str | None = None,
    extra: dict[str, list[str]] | None = None,
    whole: bool = False,
) -> RenderableType:
    lines: list[RenderableType] = [_text(title, style="bold")] if title else []
    for i, c in enumerate(rows):
        head = _text(f"{c.id:>7}", style="cyan")
        head.append("  " + terminal_safe(display_name(c)), style="bold")
        if c.curated:
            head.append(" ★")
        facts = [
            c.class_id,
            f"γ{fmt_gamma(c.gamma)}" if c.gamma else "",
            f"{c.n_neurons} neuron{'' if c.n_neurons == 1 else 's'}{' in the main span' if whole else ''}",
            f"main span {c.span_label}" if whole else c.span_label,
            f"{c.n_prompts:,} prompts",
            f"nec {_kl(c.nec_med)}",
            f"suff {_kl(c.suff_med)}",
        ]
        facts += [f"{name} {vals[i]}" for name, vals in (extra or {}).items()]
        lines.append(head)
        for line in _pack([f for f in facts if f], max(20, out.width - 10)):  # a label stays with its value
            lines.append(_text(" " * 9 + line, style="dim", no_wrap=True, overflow="ellipsis"))
    return Group(*lines)


def _pack(parts: list[str], width: int, sep: str = " · ") -> list[str]:
    """Join ``parts`` into lines of at most ``width`` characters, never splitting a part."""
    lines: list[str] = []
    for part in parts:
        if lines and len(lines[-1]) + len(sep) + len(part) <= width:
            lines[-1] += sep + part
        else:
            lines.append(part)
    return lines


#: The errors a command reports as one red line (pydantic's ValidationError is a ValueError).
_EXPECTED = (NotFound, CommunitiesError, ValueError, PermissionError)
#: Trouble with the data directory (its files, the manifest database): one red line as well, with its cause.
_STORAGE = (OSError, sqlite3.OperationalError)


def _guard(fn: Any) -> Any:
    """Turn the expected errors (bad options and settings, the service's errors) into one red line, exit 1."""
    try:
        return fn()
    except _EXPECTED as exc:
        raise _fail(_message(exc)) from None
    except _STORAGE as exc:
        raise _fail(f"cannot read or write the data directory: {_message(exc)}") from None


def _by_reason(reasons: dict[str, str]) -> list[tuple[list[str], str]]:
    """Community ids grouped by why they were left out (offline, every file has the same reason)."""
    groups: dict[str, list[str]] = {}
    for cid, reason in reasons.items():
        groups.setdefault(reason.replace(f"communities/{cid}.json", "communities/<id>.json"), []).append(cid)
    return [(cids, reasons[cids[0]] if len(cids) == 1 else reason) for reason, cids in groups.items()]


def _ids_text(ids: list[str], most: int = 20) -> str:
    return ", ".join(ids[:most]) + (f" and {len(ids) - most:,} more" if len(ids) > most else "")


# --------------------------------------------------------------------------- reading


@app.command()
def info(as_json: Annotated[bool, typer.Option("--json", help="Print JSON.")] = False) -> None:
    """The release: model, number of communities, classes, gammas, what is mirrored."""
    with _service() as nc:
        data = _guard(nc.info)
        where = getattr(nc.source, "root", None) if nc.is_local else None
    if as_json:
        _json(data)
        return
    stats = data.get("stats") or {}
    # Everything below comes from the release's index: printed as text, never read as markup.
    out.print(
        Text.assemble(
            (terminal_safe(str(data.get("model", "?"))), "bold"),
            terminal_safe(f" · release {data.get('release_id', '?')}"),
        )
    )
    layers = data.get("layers") or ["?", "?"]
    out.print(
        _text(
            f"{data.get('communities', 0):,} communities · gammas {', '.join(fmt_gamma(g) for g in data.get('gammas', []))} · "
            f"layers {layers[0]}–{layers[-1]} · {data.get('curated', 0):,} curated"
        )
    )
    if stats:
        out.print(
            _text(
                f"prompts explained {stats.get('prompts_explained', 0) or 0:,} · coverage any {_pct(stats, 'coverage_any')} "
                f"· ≥4 layers {_pct(stats, 'coverage_4')} · ≥12 layers {_pct(stats, 'coverage_12')}"
            )
        )
    for c in data.get("classes", []):
        out.print(_text(f"  {c['id']:<12} {c['count']:>5,}  {c['name']}"))
    local = data.get("local")
    if isinstance(local, dict):
        decoded = (
            "prompts decoded"
            if local.get("decoded")
            else "prompts shown as token ids (built without a tokenizer)"
        )
        out.print(_text(f"local release {local.get('name')} · built {local.get('built_at')} · {decoded}"))
        out.print(_text(f"served read-only from {where} · nothing is downloaded"))
        out.print(_text(f"note: {local.get('caps', '')}", style="dim"))
        return
    m = data.get("mirror") or {}
    out.print(
        _text(
            f"mirrored: {m.get('mirrored', 0):,} of {m.get('communities', 0):,} detail files · "
            f"data dir {_settings().data_dir}"
        )
    )


def _pct(stats: dict[str, Any], key: str) -> str:
    """A coverage figure of the release's stats (``10.4 %``); ``n/a`` where it was not computed (null)."""
    value = stats.get(key, "?")
    return "n/a" if value is None else f"{value} %"


@app.command()
def search(
    query: Annotated[
        str,
        typer.Argument(
            help='Words, "phrases", -exclusions, ids, neurons (L2:1857) and filters like class:grammar.'
        ),
    ] = "",
    limit: Annotated[int, typer.Option("--limit", "-n")] = 20,
    offset: int = 0,
    sort: Annotated[
        str | None,
        typer.Option(
            help="relevance (the default) | prompts | neurons | layers | layer | nec | suff | gamma | name | id "
            "| random; seed:N in the query with no --sort means random"
        ),
    ] = None,
    as_json: Annotated[bool, typer.Option("--json", help="Print JSON.")] = False,
    as_md: Annotated[bool, typer.Option("--md", help="Print Markdown.")] = False,
    examples: Annotated[
        bool, typer.Option("--examples", help="With --md: add each hit's example prompt.")
    ] = False,
) -> None:
    """Search the communities (query syntax: see `nc-interface search --help` or /llms.txt)."""
    with _service() as nc:
        res = _guard(lambda: nc.search(SearchQuery(q=query, limit=limit, offset=offset, sort=sort)))
    if as_json:
        _json(res)
        return
    if as_md:
        from .render import search_markdown

        _write(search_markdown(res, examples=examples), None)
        return
    shown = f"{res.offset + 1}–{res.offset + len(res.hits)} of " if res.hits else ""
    out.print(
        _table(
            [h.community for h in res.hits],
            title=f"{shown}{res.total:,} communities for {query or '(all)'}",
            # a community found by a neuron may hold it outside its main span: show the whole community too
            whole=bool(res.query.neurons),
        )
    )
    for h in res.hits:
        if h.snippet and h.matched and h.matched[0] != "name":
            out.print(_text(f"{h.community.id}: {h.snippet}", style="dim"))
    if res.next_offset is not None:
        err.print(f"[dim]more: --offset {res.next_offset}[/dim]")
    for note in res.notes:
        err.print(f"[yellow]note:[/yellow] {_esc(note)}")


@app.command()
def show(
    ref: Annotated[str, typer.Argument(help="Community id (228121, #c/228121 or an explorer link).")],
    prompts: Annotated[int, typer.Option("--prompts", "-p", help="Prompts to show.")] = 5,
    sections: Annotated[
        str | None, typer.Option(help="Comma list of overview, tests, neurons, family, coverage, prompts.")
    ] = None,
    fmt: Annotated[str, typer.Option("--format", "-f", help="md | txt | json | html | raw")] = "md",
    output: Annotated[
        Path | None,
        typer.Option("--output", "-o", help="Write to a file instead of the terminal (-: stdout, as it is)."),
    ] = None,
    lang: Annotated[str, typer.Option(help="Language of the html page: en | de")] = "en",
) -> None:
    """One community as Markdown, text, JSON, a printable HTML page or the raw upstream file."""
    from . import render

    with _service() as nc:
        if fmt == "raw":
            raw = _guard(lambda: nc.raw(ref))
            _write(json.dumps(raw, ensure_ascii=False, indent=2), output, json_text=True)
            return
        detail = _guard(lambda: nc.community(ref))
        source = nc.source_name
    chosen = _csv(sections)
    if fmt == "json":
        detail.prompts = detail.prompts[: max(0, prompts)]
        _write(detail.model_dump_json(indent=2), output, json_text=True)
    elif fmt == "md":
        _write(
            _guard(lambda: render.community_markdown(detail, sections=chosen, max_prompts=prompts)), output
        )
    elif fmt == "txt":
        _write(_guard(lambda: render.community_text(detail, sections=chosen, max_prompts=prompts)), output)
    elif fmt == "html":
        # A file of its own: no links into a site that is not there (only out to Goodfire's explorer).
        page = render.community_html(detail, max_prompts=prompts, lang=lang, links=None, source=source)
        _write(page, output)
    else:
        raise _fail("format must be one of md, txt, json, html, raw")


@app.command()
def neuron(
    ref: Annotated[
        str,
        typer.Argument(help="Neuron as L<layer>:<index>, e.g. L2:1857 (L2:4786 is an always-on hub)."),
    ],
    as_json: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    """Communities that contain a neuron (searches the mirrored detail files)."""
    with _service() as nc:
        rep = _guard(lambda: nc.neuron(ref))
    if as_json:
        _json(rep)
        return
    hub = " · [bold]always-on hub[/bold]" if rep.always_on else ""
    out.print(f"[bold]{_esc(rep.neuron.id)}[/bold]: {len(rep.communities)} communities{hub}")
    if rep.communities:
        out.print(_table(rep.communities, whole=True))  # the neuron may lie outside the main span
    if rep.note:
        err.print(f"[yellow]note:[/yellow] {_esc(rep.note)}")


@app.command()
def overlap(
    ref: Annotated[str, typer.Argument(help="Community id.")],
    top: int = 15,
    as_json: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    """Communities that share neurons with this one (mirrored detail files)."""
    with _service() as nc:
        rep = _guard(lambda: nc.overlap(ref, top=top))
    if as_json:
        _json(rep)
        return
    out.print(f"[bold]{_esc(rep.community.id)}[/bold] {_esc(rep.community.name)} · {rep.n_neurons} neurons")
    if rep.neighbours:
        extra = {
            "shared": [str(n.shared) for n in rep.neighbours],
            "jaccard": [f"{n.jaccard:.2f}" for n in rep.neighbours],
            "contained": [f"{n.containment:.2f}" for n in rep.neighbours],
        }
        out.print(_table([n.community for n in rep.neighbours], extra=extra, whole=True))
    else:
        out.print("no mirrored community shares a neuron with it")
    if rep.note:
        err.print(f"[yellow]note:[/yellow] {_esc(rep.note)}")


@app.command()
def compare(
    refs: Annotated[list[str], typer.Argument(help="2 to 12 community ids.")],
    as_json: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    """Shared neurons and layers of several communities."""
    with _service() as nc:
        rep = _guard(lambda: nc.compare(refs))
    if as_json:
        _json(rep)
        return
    out.print(_table(rep.communities))
    for p in rep.pairs:
        out.print(_text(f"{p['a']} × {p['b']}: {p['shared']} shared neurons (Jaccard {p['jaccard']:.2f})"))
    if rep.shared_by_all:
        out.print(
            _text(
                "in all: " + ", ".join(rep.shared_by_all[:40]) + (" …" if len(rep.shared_by_all) > 40 else "")
            )
        )
    if rep.missing:
        err.print(f"[yellow]not compared:[/yellow] {_esc(', '.join(rep.missing))} (no such community)")
    for cids, reason in _by_reason(rep.unavailable):
        err.print(f"[yellow]not compared:[/yellow] {_esc(_ids_text(cids))} ({_esc(reason)})")
    if rep.note:
        err.print(f"[yellow]note:[/yellow] {_esc(rep.note)}")


@app.command()
def similar(
    ref: Annotated[str | None, typer.Argument(help="Community id (or use --text).")] = None,
    text: Annotated[str | None, typer.Option("--text", "-t", help="Free text (English).")] = None,
    top: int = 10,
    as_json: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    """Communities whose label and description read alike (an empty answer says why on stderr)."""
    with _service() as nc:
        hits, note = _guard(lambda: nc.similar_with_note(ref, text=text, top=top))
        # Labels of a local release come only from its build: say how, to the one who builds it.
        unlabelled_local = nc.is_local and not any(c.name for c in nc.catalog)
    if note:
        hint = (
            " (labels come into a local release with communities local build --labels)"
            if unlabelled_local
            else ""
        )
        err.print(f"[yellow]note:[/yellow] {_esc(note)}{hint}")
    if as_json:
        _json([h.model_dump(mode="json") for h in hits])
        return
    out.print(_table([h.community for h in hits], extra={"score": [f"{h.score:.3f}" for h in hits]}))


@app.command("random")
def random_(
    n: Annotated[int, typer.Option("--n", "-n")] = 5,
    seed: Annotated[
        int | None,
        typer.Option(help="Draw the same communities again (without one, one is drawn and named)."),
    ] = None,
    query: Annotated[
        str | None, typer.Option("--query", "-q", help="Pick among the hits of this search.")
    ] = None,
    as_json: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    """A few random communities (a note on stderr says when the hits of --query come only from the mirror)."""
    with _service() as nc:
        picks, used, notes = _guard(lambda: nc.draw_with_notes(n, seed=seed, query=query))
    if seed is None:
        err.print(f"[dim]seed {used}: --seed {used} draws the same communities again[/dim]")
    for note in notes:  # e.g. a neuron filter sees only the mirrored communities: an empty draw says why
        err.print(f"[yellow]note:[/yellow] {_esc(note)}")
    if as_json:
        _json([c.model_dump(mode="json") for c in picks])
        return
    out.print(_table(picks))


@app.command()
def glossary(lang: Annotated[str, typer.Option(help="en | de")] = "en") -> None:
    """What the words mean."""
    from .glossary import glossary as words

    for term in words(lang)["terms"]:
        out.print(f"[bold]{_esc(term['term'])}[/bold]: {_esc(term['text'])}")


@app.command()
def export(
    query: Annotated[str, typer.Argument(help="Search query; empty = all communities.")] = "",
    fmt: Annotated[
        str,
        typer.Option(
            "--format",
            "-f",
            help="csv | ndjson | md. In CSV, a text cell that starts with = + - @ (or a tab) gets a leading "
            "apostrophe, so that spreadsheets do not read tokens such as '-three' as formulas; NDJSON keeps "
            "every value as it is.",
        ),
    ] = "csv",
    output: Annotated[
        Path | None, typer.Option("--output", "-o", help="Write to a file (-: stdout, as it is).")
    ] = None,
    details: Annotated[
        bool, typer.Option("--details", help="ndjson/md: add the detail of mirrored communities.")
    ] = False,
    prompts: Annotated[int, typer.Option(help="With --details: prompts per community.")] = 3,
) -> None:
    """Every hit of a search as CSV, NDJSON or Markdown (no downloads: details only from the mirror).

    CSV cells that a spreadsheet would compute (starting with = + - @ or a tab) start with an apostrophe.
    -o FILE and stdout sent into a file (> FILE, >> FILE) get the text as it is, in UTF-8; a terminal or a
    pipe gets its control characters made visible (NDJSON: the same JSON with \\u escapes). For the text as
    it is on stdout, also in a pipe to another program, use -o - (or -o /dev/stdout). Notes that qualify the
    export (neuron filters and in:prompts see only the mirrored communities) go to stderr after the data, and
    into a Markdown export under its query; when the data itself goes to stderr (-o /dev/stderr), they are
    left out of it.
    """
    from . import render

    if fmt not in ("csv", "ndjson", "md"):
        raise _fail("format must be one of csv, ndjson, md")
    with _service() as nc:
        q = _guard(lambda: SearchQuery(q=query, facets=False))
        # matched once: a bad or too slow query writes nothing
        found, parsed, notes = _guard(lambda: nc.matching_parsed(q))
        whole = bool(parsed.neurons)  # hits found by a neuron: name the whole community, as a search does
        # A file gets every byte as it is, in UTF-8 (-o FILE, -o -, or stdout sent to a file: > FILE is written
        # through the descriptor as -o - is, whatever encoding sys.stdout has, e.g. a Windows code page).
        target = output if output else (Path("-") if _regular_file(sys.stdout) else None)
        stream = _open_output(target) if target else None
        if stream is not None:
            write = stream.write
        elif fmt == "ndjson":  # a terminal, or a pipe (| head) that ends in one
            write = lambda text: sys.stdout.write(_json_out(text))  # noqa: E731 - the same JSON
        else:
            write = lambda text: sys.stdout.write(terminal_safe(text))  # noqa: E731
        n = 0
        summary_only: dict[str, str] = {}  # with --details: community -> why its detail is not in the export
        try:
            if fmt == "csv":
                write(render.csv_header())
            elif fmt == "md":
                write(render.export_head(query or "(all)", notes))
            for c in found:
                n += 1
                if fmt == "csv":
                    write(render.csv_line(c))
                    continue
                d = None
                if details:
                    try:
                        d = nc.community(c.id, max_prompts=prompts, remote=False)
                    except NotFound:  # in the index, but the release has no detail file for it
                        summary_only[c.id] = NO_DETAIL_FILE
                    except NotMirrored:
                        summary_only[c.id] = "not mirrored (an export reads only the local mirror)"
                    except Exception as exc:  # noqa: BLE001 - damaged, an odd shape: export the summary
                        summary_only[c.id] = _message(exc)
                if fmt == "ndjson":
                    write(render.ndjson_line(d or c))
                elif d is not None:
                    write(
                        "#"
                        + render.community_markdown(d, max_prompts=prompts).replace("\n## ", "\n### ")
                        + "\n"
                    )
                else:
                    write(f"- {render.summary_line(c, whole=whole)}\n")
            if stream is not None:
                stream.close()  # flushes: a disk that is full fails here
        except _EXPECTED as exc:  # one red line, as everywhere (the query itself was matched before)
            raise _fail(_message(exc)) from None
        except OSError as exc:
            if stream is None or _reader_gone(exc, target):  # typer ends a closed pipe quietly (status 1)
                raise
            where = output or "the standard output"
            raise _fail(f"cannot write {where}: {exc.strerror or _message(exc)}") from None
        finally:
            if stream is not None:
                _close_quietly(stream)
    if output and not _is_stdout(output):  # on a descriptor the line would land in the same file (> f 2>&1)
        err.print(f"wrote {n:,} communities to {_esc(str(output))}")
    if _on_stderr(output):
        # the data itself went to the standard error (-o /dev/stderr 2>> FILE): a line there would land in the
        # data, as the "wrote" line would (a Markdown export carries the notes under its query)
        return
    _flush_stdout()  # the data first, where both go to one file or pipe (2>&1)
    for cids, reason in _by_reason(summary_only):
        err.print(f"[yellow]summary only, no detail:[/yellow] {_esc(_ids_text(cids))} ({_esc(reason)})")
    for note in notes:  # as a search says them: the file alone would look like the complete answer
        err.print(f"[yellow]note:[/yellow] {_esc(note)}")


def _on_stderr(output: Path | None) -> bool:
    """Whether ``-o output`` writes into the standard error: /dev/stderr, or another descriptor than the
    standard output that is the same file or pipe (``-o /dev/fd/3 3>&2``).  The standard output merged with the
    standard error (``-o - 2>&1``) is not: there the lines on the standard error follow the data."""
    fd = _descriptor(output)
    if fd is None or fd == 1:
        return False
    if fd == 2:
        return True
    try:
        mine, theirs = os.fstat(fd), os.fstat(2)
    except OSError:
        return False
    return (mine.st_dev, mine.st_ino) == (theirs.st_dev, theirs.st_ino)


# --------------------------------------------------------------------------- mirror


@app.command()
def mirror(
    ids: Annotated[list[str] | None, typer.Argument(help="Community ids to mirror.")] = None,
    everything: Annotated[
        bool,
        typer.Option(
            "--all",
            help="Every detail file of the release (1,941 files, about 28 MB download, 73 MB of JSON). "
            "A full mirror needs Goodfire's consent.",
        ),
    ] = False,
    query: Annotated[
        str | None, typer.Option("--query", "-q", help="All communities this search finds.")
    ] = None,
    top: Annotated[int | None, typer.Option(help="Only the first N of the selection.")] = None,
    dry_run: Annotated[bool, typer.Option("--dry-run", help="Only show what would be downloaded.")] = False,
    yes: Annotated[bool, typer.Option("--yes", "-y", help="Do not ask before large downloads.")] = False,
) -> None:
    """Download detail files into the local mirror (resumable). Neuron look-ups, overlaps and prompt search need them.

    The command line has no per-job limit (mirror jobs started through the API or MCP have one,
    NC_MAX_MIRROR_COMMUNITIES). Exit status: 0 = done, 2 = some files failed (run the same command
    again to retry them), 1 = nothing could be fetched or the run stopped early.
    """
    if _settings().local_release is not None:
        raise _fail(LOCAL_MIRROR_REFUSAL)
    if not (ids or everything or query is not None):
        raise _fail("choose what to mirror: ids, --query or --all")
    request = _guard(lambda: MirrorRequest(ids=ids or None, query=query, all=everything, top=top))
    with _service() as nc:
        plan = _guard(lambda: nc.plan_mirror(request))
        est = plan.estimate()
        out.print(
            f"[bold]{est['communities']:,}[/bold] communities · {est['files_total']:,} files, "
            f"{est['files_present']:,} already mirrored, [bold]{est['files_to_fetch']:,}[/bold] to fetch "
            f"(about {est['estimated_download_bytes'] / 1e6:,.1f} MB download)"
        )
        unknown = nc.unknown_ids(request)
        if unknown:  # left out of the plan: named, as API and MCP name them (a typo would read as mirrored)
            err.print(f"[yellow]not in this release:[/yellow] {_esc(_ids_text(unknown))} (no such community)")
        for note in plan.notes:  # the hits of --query: a neuron filter sees only the mirrored communities
            err.print(f"[yellow]note:[/yellow] {_esc(note)}")
        if dry_run:
            return
        if est["files_to_fetch"] == 0:
            out.print("nothing to download")
            nc.index_mirrored(plan.communities)
            return
        if nc.settings.offline:
            raise _fail("offline (--offline / NC_OFFLINE=1): nothing can be downloaded")
        read_only = (
            f"the mirror in {nc.settings.data_dir} is read-only for this process: nothing downloaded could be "
            "kept; mirror into a directory it may write (--data-dir / NC_DATA_DIR)"
        )
        if getattr(nc.source, "read_only", False):
            # nothing downloaded could be stored: refused before the first request, not after each file
            raise _fail(read_only)
        rate = nc.settings.requests_per_second  # above 0: Settings refuses anything else
        seconds = est["files_to_fetch"] / rate
        duration = f"{seconds / 60:,.0f} min" if seconds >= 90 else f"{max(1, round(seconds))} s"
        err.print(f"[dim]{POLITENESS}[/dim]")
        err.print(f"[dim]at {rate:g} requests/s this takes at least {duration}[/dim]")
        if (
            est["files_to_fetch"] > 300
            and not yes
            and not typer.confirm("Start the download?", default=False, err=True)
        ):
            raise typer.Exit(1)
        progress = Progress(
            TextColumn("{task.description}"), BarColumn(), MofNCompleteColumn(), TimeElapsedColumn(), TimeRemainingColumn(),
            console=err,
        )  # fmt: skip
        with progress:
            task = progress.add_task("fetching", total=est["files_to_fetch"])
            try:
                report = nc.mirror(
                    plan,
                    on_progress=lambda rep, _res: progress.update(
                        task,
                        completed=rep.fetched + rep.skipped + rep.absent + rep.failed + rep.not_attempted,
                    ),
                )
            except KeyboardInterrupt:
                err.print("\ninterrupted - run the same command again to continue")
                raise typer.Exit(130) from None
        out.print(
            f"fetched {report.fetched:,} files ({report.bytes_fetched / 1e6:,.1f} MB of JSON) in {report.seconds:,.0f} s"
            + (f", {report.absent:,} not present upstream" if report.absent else "")
            + (f", [red]{report.failed:,} failed[/red]" if report.failed else "")
        )
        for line in report.errors[:5]:
            err.print(f"[red]{_esc(line)}[/red]")
        if getattr(nc.source, "read_only", False):
            # a write was refused for good (a directory of the mirror this process may not write): running
            # the same command again cannot help
            err.print(
                f"[red]{_esc(read_only)}[/red]"
                + (f"\n{report.not_attempted:,} files were not tried" if report.not_attempted else "")
            )
        elif report.stopped:
            err.print(
                f"[red]stopped early: {_esc(report.stopped)}[/red]\n"
                f"{report.not_attempted:,} files were not tried; run the same command again later to continue"
            )
        elif report.failed:
            err.print(
                f"{report.failed:,} files failed; run the same command again later to fetch them "
                "(files already mirrored are not fetched again)"
            )
        if report.nothing_worked or report.stopped:
            raise typer.Exit(1)
        if report.failed:
            raise typer.Exit(2)  # partly done: what arrived is mirrored, the rest can be fetched again


@app.command()
def status(as_json: Annotated[bool, typer.Option("--json")] = False) -> None:
    """How much of the release is mirrored, and where (a local release: where it is served from)."""
    with _service() as nc:
        data = _guard(nc.mirror_status)
        data["data_dir"] = str(nc.settings.data_dir)
        data["release_url"] = nc.catalog.release_url
        local = nc.is_local
        if local:
            data["release_id"] = nc.catalog.release_id
            data["release_dir"] = str(getattr(nc.source, "root", ""))
    if as_json:
        _json(data)
        return
    per_job = data.pop("max_per_job", None)
    allowed = data.pop("allowed", None)
    refusal = data.pop("refusal", None)
    for key, value in data.items():
        if value is None:  # e.g. the release URL of a local release (JSON keeps it as null)
            continue
        shown = f"{value:,}" if isinstance(value, int) and not isinstance(value, bool) else str(value)
        out.print(_text(f"{key:>16}: {shown}"))  # paths and addresses are text, not markup
    if per_job is not None:
        # What a server with these settings lets the API and MCP do; `mirror` here is not limited.
        if local:
            jobs = "none (a local release has nothing to download)"
        else:
            jobs = f"at most {per_job:,} communities per job" if allowed else f"none: {refusal or 'refused'}"
        out.print(_text(f"{'API/MCP jobs':>16}: {jobs}"))


# --------------------------------------------------------------------------- servers


def _export_settings(settings: Settings) -> None:
    """The server builds its service from the environment, so hand the command-line options on that way."""
    os.environ["NC_DATA_DIR"] = str(settings.data_dir)
    if settings.local_release is not None:
        os.environ["NC_LOCAL_RELEASE"] = str(settings.local_release)
        os.environ.pop("NC_RELEASE_URL", None)
    else:
        os.environ.pop("NC_LOCAL_RELEASE", None)
    if settings.release_url:
        os.environ["NC_RELEASE_URL"] = settings.release_url
    if settings.offline:
        os.environ["NC_OFFLINE"] = "1"
    os.environ["NC_REQUESTS_PER_SECOND"] = str(settings.requests_per_second)
    os.environ["NC_MAX_CONCURRENCY"] = str(settings.max_concurrency)


@app.command()
def serve(
    host: Annotated[
        str, typer.Option(help="Interface to bind; 0.0.0.0 makes the server reachable from other machines.")
    ] = "127.0.0.1",
    port: int = 8000,
    reload: Annotated[bool, typer.Option(help="Restart on code changes (development).")] = False,
    log_level: str = "info",
) -> None:
    """Run the web page, the HTTP API and the MCP endpoint (one process; download jobs and limits live in it).

    In a container (NC_IN_CONTAINER=1, set by the image) the server must bind 0.0.0.0; who can reach it
    is then decided by the published port, so the warning about other machines becomes a short note.
    """
    import uvicorn

    from .api import mcp_available

    settings = _settings()
    in_container = settings.in_container
    local_name = None
    if settings.local_release is not None:
        from .local import LocalSource

        local_name = _guard(lambda: LocalSource(settings).name)  # a wrong directory fails here, readably
    _export_settings(settings)
    if host not in ("127.0.0.1", "localhost", "::1"):
        if not settings.allowed_hosts:
            err.print(
                "[yellow]note:[/yellow] the server answers only to the names localhost, 127.0.0.1 and ::1. "
                "To reach it under another name or address (e.g. from hive containers), list that name: "
                "NC_ALLOWED_HOSTS=communities.internal,host.docker.internal (or * for any; not advisable without an API key)."
            )
        if not settings.api_keys and in_container:
            err.print(
                "[yellow]note:[/yellow] in a container the published port decides who can reach the server "
                "(docker-compose.yml publishes it on 127.0.0.1 unless NC_BIND says otherwise). Set NC_API_KEYS if "
                "you publish it beyond 127.0.0.1; serving the data to others needs Goodfire's permission."
            )
        elif not settings.api_keys:
            err.print(
                "[yellow]warning:[/yellow] the server is reachable from other machines and has no API key "
                "(set NC_API_KEYS)."
                + ("" if local_name else " Re-serving the data publicly needs Goodfire's permission.")
            )
    # The app mounts /mcp only when the MCP SDK imports (see api.create_app).
    endpoints = "API docs: /docs, " + ("MCP: /mcp, " if mcp_available() else "") + "guide: /llms.txt"
    err.print(f"Neuron Communities Interface on http://{_esc(host)}:{port}  ({endpoints})")
    if local_name:
        err.print(f"serving the local release {_esc(local_name)} (read-only; nothing is downloaded)")
    if _no_stdout():  # started with >&-: the access log, which uvicorn writes there, goes to stderr instead
        sys.stdout = sys.stderr
    uvicorn.run(
        "nc_interface.api:create_app", factory=True, host=host, port=port, reload=reload, log_level=log_level
    )


@app.command()
def mcp() -> None:
    """Run the MCP server on stdin/stdout (for desktop MCP clients and other programs that start it)."""
    if _no_stdout():  # it answers there: one red line, as for any command whose output cannot be written
        raise _output_failed(_OutputFailed(OSError(errno.EBADF, os.strerror(errno.EBADF))))
    try:
        from .mcp_server import run_stdio
    except ImportError:
        raise _fail(
            'the MCP SDK is missing (it belongs to the base install): pip install "mcp>=1.10"'
        ) from None
    run_stdio(_service())


# --------------------------------------------------------------------------- local releases

local_app = typer.Typer(
    name="local",
    help="Local releases: compile a world of the neuron_communities pipeline (`local build`), check one "
    "(`local check`); serve it with `communities --local DIR serve`.",
    no_args_is_help=True,
    add_completion=False,
    rich_markup_mode="rich",
)
app.add_typer(local_app, name="local")


def _localworld() -> Any:
    """The builder, imported only here: it needs numpy (the extra ``local``)."""
    try:
        from . import localworld
    except ImportError as exc:  # numpy is missing
        raise _fail(
            f"`communities local build` needs numpy ({exc}): pip install 'neuron-communities-interface[local]'"
        ) from None
    return localworld


@local_app.command("build")
def local_build(
    world: Annotated[
        Path, typer.Option("--world", help="The world of the pipeline (e.g. $WORLD/heldout/world).")
    ],
    out_dir: Annotated[Path, typer.Option("--out", help="Directory to write the local release to.")],
    spanlocal: Annotated[
        Path | None,
        typer.Option("--spanlocal", help="The span-local world (default: the world's path + _spanlocal)."),
    ] = None,
    name: Annotated[
        str | None,
        typer.Option(help="Name of the release (release id local-<name>; default: from the world's path)."),
    ] = None,
    tokenizer: Annotated[
        Path | None,
        typer.Option(
            "--tokenizer",
            help="tokenizer.json of the model (or a directory holding one) to show the prompts as text; "
            "needs the package tokenizers 0.x (pip install 'tokenizers>=0.15,<1'). Without it the prompts show "
            "token ids.",
        ),
    ] = None,
    dataset_root: Annotated[
        Path | None,
        typer.Option(
            "--dataset-root",
            help="Where the tokens dataset the world records is (the directory the pipeline ran in).",
        ),
    ] = None,
    geometry: Annotated[
        str | None,
        typer.Option(
            "--geometry",
            help="Model geometry <n_layers>x<d_mlp> (default: NEURON_COMMUNITIES_GEOMETRY, else 32x14336).",
        ),
    ] = None,
    min_prompts: Annotated[
        int, typer.Option("--min-prompts", help="Keep communities with at least this many prompts.")
    ] = 10,
    gammas: Annotated[
        str,
        typer.Option("--gammas", help="Keep communities found at these gammas (comma-separated, or all)."),
    ] = "64,256,1024",
    max_prompts: Annotated[
        int, typer.Option("--max-prompts", help="Prompts stored per community (the most necessary first).")
    ] = 100,
    continuation: Annotated[
        int,
        typer.Option(
            "--continuation",
            help="Tokens of the original text shown after each prompt (0: none; the next token is always kept).",
        ),
    ] = 5,
    labels: Annotated[
        Path | None,
        typer.Option(
            "--labels",
            help='JSON file {"<id>": {"name", "class", "description", "taxonomy"?}} with labels to merge in.',
        ),
    ] = None,
    force: Annotated[
        bool,
        typer.Option(
            "--force",
            help="Replace the local release already in --out (refused when --out holds anything else).",
        ),
    ] = False,
    tau_layer: Annotated[
        float,
        typer.Option(
            "--tau-layer",
            help="Layer-necessity threshold the run used (the pipeline's TAU_LAYER; a world does not record "
            "it): the pass fraction of that test and thresholds.tau_layer of the release.",
        ),
    ] = TAU_LAYER,
) -> None:
    """Compile a world of the neuron_communities pipeline into a local release (index.json, communities/,
    local-release.json) that `communities --local DIR serve` serves without any download.  A server that
    serves --out already keeps what it read: restart it after `--force`."""
    lw = _localworld()
    gamma_list = _guard(lambda: lw.parse_gammas(gammas))
    progress = Progress(
        TextColumn("{task.description}"), BarColumn(), MofNCompleteColumn(), TimeElapsedColumn(), console=err,
        transient=True,
    )  # fmt: skip
    tasks: dict[str, Any] = {}

    def on_progress(stage: str, done: int, total: int) -> None:
        if stage not in tasks:
            tasks[stage] = progress.add_task(stage, total=max(total, 1))
        progress.update(tasks[stage], completed=done, total=max(total, 1))

    kept: list[Path] = []  # a release built but kept aside (--out changed while it was built)

    def run() -> Any:
        try:
            return lw.build(
                world,
                out_dir,
                spanlocal=spanlocal,
                name=name,
                tokenizer=tokenizer,
                dataset_root=dataset_root,
                geometry=geometry,
                min_prompts=min_prompts,
                gammas=gamma_list,
                max_prompts=max_prompts,
                continuation=continuation,
                labels=labels,
                force=force,
                progress=on_progress,
                tau_layer=tau_layer,
            )
        except lw.BuildError as exc:
            if exc.kept is not None:
                kept.append(exc.kept)
            raise

    with progress:
        try:
            result = _guard(run)
        except KeyboardInterrupt:
            err.print("\ninterrupted - nothing was written to --out")
            raise typer.Exit(130) from None
        except OSError as exc:
            raise _fail(f"could not write the release: {exc}") from None
        except typer.Exit:
            for directory in kept:  # the command on a line of its own, whole, to be copied
                _say_serve(directory, err)
            raise
    gamma_text = ", ".join(fmt_gamma(g) for g in result.gammas) or "none recorded"
    out.print(
        _text(
            f"built the local release {result.name} ({result.release_id}) in {result.out} "
            f"({result.seconds:,.1f} s)"
        )
    )
    out.print(
        _text(
            f"{result.communities:,} communities (of {result.candidates:,} in the dictionary) · gamma {gamma_text} · "
            f"{result.prompts_explained:,} prompts explained · geometry {result.geometry[0]}x{result.geometry[1]}"
        )
    )
    if result.decoded:
        out.print(_text("prompts decoded with the tokenizer"))
    else:
        out.print(_text("prompts shown as token ids (not decoded: give --tokenizer to show them as text)"))
    out.print(_text(f"labels: {result.labelled:,} of {result.communities:,} communities" if result.labelled else
                   "no labels: the communities are 'unlabelled' (merge labels with --labels FILE)"))  # fmt: skip
    for note in result.notes[:10]:
        err.print(_text(f"note: {note}", style="yellow"))
    err.print(_text(f"note: {result.caps}", style="dim"))
    _say_serve(result.out, out)


def _say_serve(directory: Path, console: Console) -> None:
    """``serve it: <command>`` on one line that rich does not break (at 80 columns in a pipe, or in the middle of
    a path), so that it can be copied as it is; on Windows a note follows where the shell still reads the path."""
    console.print(_text(f"serve it: {serve_command(directory)}"), soft_wrap=True)
    note = serve_command_note(directory)
    if note:
        err.print(_text(f"note: {note}", style="yellow"), soft_wrap=True)


@local_app.command("check")
def local_check(
    directory: Annotated[Path, typer.Argument(help="The local release (a directory `local build` wrote).")],
    as_json: Annotated[bool, typer.Option("--json", help="Print the report as JSON.")] = False,
) -> None:
    """Validate a local release against the models the server reads it with. Exit status 1 on problems."""
    from .local import check_release

    report = check_release(directory)
    if as_json:
        _json(report)
    else:
        if report.get("name"):
            out.print(
                _text(
                    f"local release {report['name']} ({report.get('release_id')}): "
                    f"{report.get('communities', 0):,} communities, {report.get('detail_files', 0):,} detail files read, "
                    f"prompts {'decoded' if report.get('decoded') else 'as token ids'}"
                )
            )
        for warning in report["warnings"]:
            err.print(_text(f"warning: {warning}", style="yellow"))
        for problem in report["problems"]:
            err.print(_text(f"problem: {problem}", style="red"))
        out.print(_text("ok" if report["ok"] else f"{len(report['problems'])} problems"))
    if not report["ok"]:
        raise typer.Exit(1)


if __name__ == "__main__":  # pragma: no cover
    app()
