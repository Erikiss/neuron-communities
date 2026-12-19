"""Compile a world of the ``neuron_communities`` pipeline into a local release (``communities local build``).

The pipeline evaluates its community dictionary on held-out prompts and leaves the results in two
directories, ``W`` (the evaluation world, e.g. ``$WORLD/heldout/world``) and ``S`` (``W`` + ``_spanlocal``)::

    W/candidates/candidates.json.gz      the dictionary after the hubs stage; community id = index in this list
    W/candidates/candidates_stats.json   "hubs": the always-on neurons removed from every community
    W/manifest.npz, W/dedup_kept.npz     prompt p (a kept row) -> document row and position in the tokens dataset
    W/dedup_drop.npz                     kept rows left out of the evaluation
    W/meta.json                          "dataset": the tokens dataset, as typed on the pipeline's command line
    W/screen/subspan_table.json.gz       per community and sub-span: counts under whole-community necessity
    W/subspan/rows_sorted.npz            every tested (prompt, community, sub-span) row: sufficiency, layer necessity
    W/assignments/meta.json              the cap on prompts tested per community
    S/meta.json                          the thresholds of the span-local test
    S/subspan/nec_span.npz               span-local necessity of every row of W/subspan/rows_sorted.npz
    S/subspan/rows_sorted.npz            the rows certified under span-local necessity
    S/screen/subspan_table.json.gz       per community and sub-span: counts under span-local necessity

:func:`build` turns them, with the prompt texts from the tokens dataset, into a directory in the shapes
of Goodfire's release - ``index.json`` and ``communities/<id>.json`` (format compact-v2, see
:mod:`nc_interface.models`) - plus ``local-release.json`` (:data:`~nc_interface.local.LOCAL_FORMAT`),
which :class:`~nc_interface.local.LocalSource` serves read-only.

A community's id is its index in the dictionary (a decimal string); every detail file also carries
``member_key``, the SHA-1 of its members (:func:`member_key`), which stays the same when the dictionary
is rebuilt and the index changes.  Communities have no label unless a labels file is given
(``--labels``): their class is ``unlabelled`` and name and description are empty.  A world holds no
model distributions, so the prompts have no top-k predictions (``topk`` 0, empty ``b``/``a``/``o``).

Counts are capped: the pipeline tests at most ``ASSIGN_CAP`` prompts per community (20,000 / 2,000 / 500
by size, unless the run used larger caps), Goodfire's release is not capped; ``local-release.json``
says so (``caps``).

Only numpy and the standard library are needed (``pip install 'neuron-communities-interface[local]'``);
``tokenizers`` is imported only for ``--tokenizer``.  Without a tokenizer the prompt texts show the
token ids (``⟨1234⟩⟨567⟩``) and ``local-release.json`` says ``decoded: false``.  Large arrays are never
loaded whole: stored ``.npz`` members are read through memory maps, compressed ones in slices.  The
output is the same for the same inputs (``built_at`` follows ``SOURCE_DATE_EPOCH`` when it is set),
and it is written next to ``--out`` first and moved into place only when complete.  ``index.json``, every
detail file and ``local-release.json`` carry the same ``build`` stamp, a hash of the whole release (except
``built_at``): ``communities local check`` names files of two builds by it.
"""

from __future__ import annotations

import bisect
import contextlib
import datetime as _dt
import gzip
import hashlib
import json
import math
import os
import re
import shutil
import sqlite3
import struct
import time
import zipfile
from collections import OrderedDict
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from . import __version__
from .local import (
    CONTROL_LINE,
    CONTROL_TEXT,
    LOCAL_FORMAT,
    MANIFEST_FILE,
    NAME_RE,
    check_release,
    serve_command,
)
from .models import TAU_LAYER, TAU_NEC, TAU_SUFF, UNLABELLED, UNLABELLED_NAME, as_gamma, fmt_gamma

# --------------------------------------------------------------------------- constants

#: The pipeline reads its model geometry from this variable (``<n_layers>x<d_mlp>``), so the builder does too.
GEOMETRY_ENV = "NEURON_COMMUNITIES_GEOMETRY"
#: The pipeline's default geometry and always-on hubs (``neuron_communities/config.py``).
PIPELINE_GEOMETRY = (32, 14336)
PIPELINE_HUBS = {2: 4786, 3: 6390, 5: 7012, 6: 5866, 7: 6673, 9: 4255, 10: 11570, 11: 11321,
                 12: 13860, 13: 4208, 16: 1241, 18: 7417, 20: 3972, 23: 306, 24: 5326, 27: 8140, 29: 12010}  # fmt: skip
#: Layer-necessity threshold of the pipeline (TAU_LAYER; not recorded in a world): ``--tau-layer`` names
#: another one when the run used it.
DEFAULT_TAU_LAYER = TAU_LAYER

DEFAULT_MIN_PROMPTS = 10
DEFAULT_GAMMAS: tuple[int, ...] = (64, 256, 1024)
DEFAULT_MAX_PROMPTS = 100
#: Tokens of the original text shown after a prompt (``f``), starting with the target; Goodfire's release has 5.
DEFAULT_CONTINUATION = 5
#: Characters of context a prompt shows (``t``); longer contexts are cut (``c``: 1), as in Goodfire's release.
CONTEXT_CHARS = 200
#: Rows per slice when the row files are read.
ROWS_PER_SLICE = 1 << 22
#: Sub-span key of a row: ``a * SPAN_BASE + b`` (a and b index the member layers; at most 24 of them).
SPAN_BASE = 32

#: Histograms of a detail file's ``tests``: bin width (log10) and number of bins; the threshold lies on a
#: bin edge and values beyond the ends are counted in the end bins (as in Goodfire's release).
HIST_SPEC = {"nec": (0.1, 45), "suff": (0.25, 18), "layer_nec": (0.25, 18)}
HIST_LO, HIST_HI = -3.0, 1.5

#: The classes of Goodfire's release, in its order and with its names (used for labelled communities).
KNOWN_CLASSES: tuple[tuple[str, str], ...] = (
    ("grammar", "Grammar"),
    ("retrieval", "Retrieval and computation"),
    ("topic", "Topic"),
    ("formatting", "Formatting"),
    ("lexical", "Common phrases"),
    ("calibration", "Token suppression"),
)

CAPS_NOTE = (
    "Counts of a local release (n_tested, n_prompts) are capped: the pipeline tests at most 20,000 prompts "
    "per community of up to 64 neurons, 2,000 up to 256 neurons and 500 above (ASSIGN_CAP), unless the run "
    "used larger caps. Goodfire's release is not capped (n_tested up to 163,190), so counts are not "
    "comparable across sources."
)
STATS_NOTE = (
    "prompts_explained counts the prompts of the world (the held-out prompts, for a world built from them) "
    "that at least one community of this release explains (span-local test, on any sub-span); coverage_any "
    "is their share of the {n_live:,} prompts the world evaluated; per_gamma counts the same for the "
    "communities of each gamma; coverage_4 and coverage_12 are not computed (null)."
)

#: Labels file: what an entry may hold, and the limits of its texts.
LABEL_KEYS = ("name", "class", "description", "taxonomy")
TAXONOMY_KEYS = ("level1", "primary", "secondary", "function")
CLASS_RE = re.compile(r"[A-Za-z0-9_-]{1,64}")
MAX_NAME_CHARS = 200
MAX_DESCRIPTION_CHARS = 4000
MAX_LABELS_BYTES = 32 * 1024 * 1024
_CONTROL = CONTROL_LINE  # C0, DEL and C1: no terminal control code in a label
_CONTROL_TEXT = CONTROL_TEXT  # the same, but a description may have \t \n \r


class BuildError(ValueError):
    """The world cannot be compiled as asked; the message says why and what to do.

    ``kept``: where a release that was built but could not go into --out was kept aside, whole (the command
    line prints the command that serves it on a line of its own, so that it can be copied)."""

    def __init__(self, message: str, *, kept: Path | None = None) -> None:
        super().__init__(message)
        self.kept = kept


Progress = Callable[[str, int, int], None]


# --------------------------------------------------------------------------- small readers


def _read_json(path: Path) -> Any:
    try:
        if path.name.endswith(".gz"):
            with gzip.open(path, "rt", encoding="utf-8") as fh:
                return json.load(fh)
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)
    except FileNotFoundError:
        raise
    except (OSError, ValueError, EOFError) as exc:
        raise BuildError(f"{path} cannot be read: {exc}") from None


def _read_exact(fh: Any, size: int) -> bytes:
    parts = []
    left = size
    while left > 0:
        chunk = fh.read(left)
        if not chunk:
            break
        parts.append(chunk)
        left -= len(chunk)
    data = b"".join(parts)
    if len(data) != size:
        raise BuildError("an array file ends early (cut off)")
    return data


@dataclass(frozen=True)
class _Member:
    info: zipfile.ZipInfo
    dtype: np.dtype
    length: int
    #: Offset of the array data inside the member (after the ``.npy`` header).
    start: int


class Npz:
    """The 1-D arrays of an ``.npz`` file, read without loading them whole.

    Members stored uncompressed (``np.savez``, the pipeline's large row files) are memory-mapped;
    compressed ones (``np.savez_compressed``) are decompressed in slices.
    """

    def __init__(self, path: Path):
        self.path = path
        try:
            self._zf = zipfile.ZipFile(path)
        except FileNotFoundError:
            raise
        except (OSError, zipfile.BadZipFile) as exc:
            raise BuildError(f"{path} is no readable .npz file: {exc}") from None
        self._infos = {i.filename[:-4]: i for i in self._zf.infolist() if i.filename.endswith(".npy")}
        self._members: dict[str, _Member] = {}
        self._maps: dict[str, np.ndarray] = {}

    def close(self) -> None:
        self._maps.clear()
        self._zf.close()

    def __enter__(self) -> Npz:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def __contains__(self, name: object) -> bool:
        return name in self._infos

    def _member(self, name: str) -> _Member:
        m = self._members.get(name)
        if m is not None:
            return m
        info = self._infos.get(name)
        if info is None:
            raise BuildError(f"{self.path} has no array {name!r}")
        with self._zf.open(info) as fh:
            version = np.lib.format.read_magic(fh)
            if version == (1, 0):
                shape, _fortran, dtype = np.lib.format.read_array_header_1_0(fh)
            elif version == (2, 0):
                shape, _fortran, dtype = np.lib.format.read_array_header_2_0(fh)
            else:  # 3.0: the same header in UTF-8 (only a private reader exists)
                shape, _fortran, dtype = np.lib.format._read_array_header(fh, version)  # type: ignore[attr-defined]
            start = fh.tell()
        if dtype.hasobject:
            raise BuildError(f"{self.path}: {name} holds Python objects; it is not read")
        if len(shape) != 1:
            raise BuildError(f"{self.path}: {name} has the shape {shape}, expected one dimension")
        m = _Member(info, np.dtype(dtype), int(shape[0]), start)
        if m.start + m.length * m.dtype.itemsize > info.file_size:
            raise BuildError(f"{self.path}: {name} is cut off")
        self._members[name] = m
        return m

    def length(self, name: str) -> int:
        return self._member(name).length

    def dtype(self, name: str) -> np.dtype:
        return self._member(name).dtype

    def _memmap(self, name: str) -> np.ndarray | None:
        m = self._member(name)
        if m.info.compress_type != zipfile.ZIP_STORED or m.info.flag_bits & 0x1:
            return None
        if name in self._maps:
            return self._maps[name]
        if m.length == 0:
            arr: np.ndarray = np.zeros(0, m.dtype)
        else:
            with open(self.path, "rb") as fh:
                fh.seek(m.info.header_offset)
                local = fh.read(30)
            if local[:4] != b"PK\x03\x04":
                raise BuildError(f"{self.path}: damaged zip entry for {name}")
            n_name, n_extra = struct.unpack("<HH", local[26:30])
            offset = m.info.header_offset + 30 + n_name + n_extra + m.start
            arr = np.memmap(self.path, dtype=m.dtype, mode="r", offset=offset, shape=(m.length,))
        self._maps[name] = arr
        return arr

    def slices(self, name: str, step: int = ROWS_PER_SLICE) -> Iterator[np.ndarray]:
        """The array in consecutive slices of ``step`` values (the last one shorter)."""
        m = self._member(name)
        mapped = self._memmap(name)
        if mapped is not None:
            for s in range(0, m.length, step):
                yield mapped[s : s + step]
            return
        size = m.dtype.itemsize
        with self._zf.open(m.info) as fh:
            fh.seek(m.start)
            left = m.length
            while left > 0:
                k = min(step, left)
                yield np.frombuffer(_read_exact(fh, k * size), dtype=m.dtype)
                left -= k

    def take(self, name: str, idx: np.ndarray) -> np.ndarray:
        """The values at the positions ``idx`` (sorted, without repeats)."""
        m = self._member(name)
        idx = np.asarray(idx, np.int64)
        if len(idx) and (idx[0] < 0 or idx[-1] >= m.length):
            raise BuildError(
                f"{self.path}: {name} has {m.length:,} values, position {int(idx[-1]):,} was asked for"
            )
        mapped = self._memmap(name)
        if mapped is not None:
            return np.asarray(mapped[idx])
        out = np.empty(len(idx), m.dtype)
        start = 0
        for part in self.slices(name):
            end = start + len(part)
            lo, hi = np.searchsorted(idx, [start, end])
            if hi > lo:
                out[lo:hi] = part[idx[lo:hi] - start]
            start = end
        return out

    def read(self, name: str) -> np.ndarray:
        """A small array, whole."""
        mapped = self._memmap(name)
        if mapped is not None:
            return np.array(mapped)
        parts = list(self.slices(name))
        return np.concatenate(parts) if parts else np.zeros(0, self.dtype(name))


def _lockstep(sources: Sequence[tuple[Npz, str]], step: int = ROWS_PER_SLICE) -> Iterator[list[np.ndarray]]:
    """Aligned slices of several arrays of the same length."""
    lengths = {npz.length(name) for npz, name in sources}
    if len(lengths) > 1:
        shown = ", ".join(f"{npz.path.name}:{name} {npz.length(name):,}" for npz, name in sources)
        raise BuildError(f"the row files do not have the same number of rows ({shown}): the world is damaged")
    iters = [npz.slices(name, step) for npz, name in sources]
    yield from (list(parts) for parts in zip(*iters, strict=True))


# --------------------------------------------------------------------------- tokens


_SAFETENSORS_DTYPES = {"I32": "<i4", "I64": "<i8", "U32": "<u4", "I16": "<i2", "U16": "<u2", "U8": "u1"}


def _safetensors_tokens(path: Path) -> np.ndarray:
    """The tensor ``token_ids`` of a ``.safetensors`` chunk as a memory map (no safetensors package needed)."""
    try:
        with open(path, "rb") as fh:
            head = fh.read(8)
            if len(head) != 8:
                raise BuildError(f"{path} is no safetensors file (cut off)")
            n = struct.unpack("<Q", head)[0]
            if n > 64 * 1024 * 1024:
                raise BuildError(f"{path} has a header of {n:,} bytes; not a token chunk")
            header = json.loads(_read_exact(fh, n))
    except OSError as exc:
        raise BuildError(f"{path} cannot be read: {exc.strerror or exc}") from None
    except ValueError as exc:
        raise BuildError(f"{path} is no safetensors file: {exc}") from None
    info = header.get("token_ids") if isinstance(header, dict) else None
    dtype = _SAFETENSORS_DTYPES.get(info.get("dtype")) if isinstance(info, dict) else None
    if dtype is None:
        raise BuildError(f"{path} has no integer tensor token_ids")
    lo, hi = (int(x) for x in info["data_offsets"])
    dt = np.dtype(dtype)
    count = (hi - lo) // dt.itemsize
    if count <= 0:
        return np.zeros(0, dt)
    return np.memmap(path, dtype=dt, mode="r", offset=8 + n + lo, shape=(count,))


class _Locations:
    """``(chunk_id, offset, count)`` of a document row, from ``index.sqlite`` (rowid order = row order)."""

    def __init__(self, dataset: Path):
        db = (dataset / "index.sqlite").resolve()
        try:
            self._con = sqlite3.connect(
                f"{db.as_uri()}?mode=ro&immutable=1", uri=True, check_same_thread=False
            )
            lo, hi, n = self._con.execute(
                "SELECT MIN(rowid), MAX(rowid), COUNT(*) FROM sequence_locations"
            ).fetchone()
        except sqlite3.Error as exc:
            raise BuildError(f"{db} cannot be read as a tokens index: {exc}") from None
        self.count = int(n or 0)
        self._direct = self.count == 0 or (lo == 1 and hi == self.count)
        self._all: np.ndarray | None = None
        if not self._direct:  # rowids with gaps: read the table once, in row order
            self._all = np.array(
                self._con.execute(
                    "SELECT chunk_id, offset, count FROM sequence_locations ORDER BY rowid"
                ).fetchall(),
                np.int64,
            ).reshape(-1, 3)

    def get(self, row: int) -> tuple[int, int, int]:
        if not 0 <= row < self.count:
            raise IndexError(row)
        if self._all is not None:
            c, o, n = self._all[row]
            return int(c), int(o), int(n)
        found = self._con.execute(
            "SELECT chunk_id, offset, count FROM sequence_locations WHERE rowid = ?", (row + 1,)
        ).fetchone()
        return int(found[0]), int(found[1]), int(found[2])

    def close(self) -> None:
        self._con.close()


class TokenStore:
    """Token ids by document row, over one tokens dataset or several laid end to end ``[(row_offset, dir)]``."""

    def __init__(self, segments: Sequence[tuple[int, Path]]):
        self._segs: list[tuple[int, Path, _Locations]] = []
        for off, ds in sorted(segments, key=lambda s: s[0]):
            site = sorted(p.name for p in (ds / "layers").iterdir() if p.is_dir())[0]
            self._segs.append((int(off), ds / "layers" / site, _Locations(ds)))
        self._offsets = [s[0] for s in self._segs]
        self._chunks: OrderedDict[tuple[int, int], np.ndarray] = OrderedDict()

    def close(self) -> None:
        self._chunks.clear()
        for _, _, loc in self._segs:
            loc.close()

    @property
    def rows(self) -> int:
        last = self._segs[-1]
        return last[0] + last[2].count

    def doc(self, row: int) -> np.ndarray:
        i = bisect.bisect_right(self._offsets, row) - 1
        off, site_dir, loc = self._segs[max(i, 0)]
        if i < 0 or row - off >= loc.count:
            # A row the corpus does not have: a corpus of another (or a cut) dataset, not a damaged index.
            where = (
                f"beyond corpus {i + 1} of {len(self._segs)}, which has {loc.count:,} documents from row {off:,}"
                if i >= 0
                else f"before its first corpus, which starts at row {off:,}"
            )
            raise BuildError(
                f"document row {row:,} lies {where}: it is not the dataset of this world (--dataset-root)"
            )
        cid, o, n = loc.get(row - off)
        key = (i, cid)
        chunk = self._chunks.get(key)
        if chunk is None:
            chunk = _safetensors_tokens(site_dir / f"chunk_{cid:06d}.safetensors")
            self._chunks[key] = chunk
            while len(self._chunks) > 32:
                self._chunks.popitem(last=False)
        else:
            self._chunks.move_to_end(key)
        if o < 0 or o + n > len(chunk):
            raise BuildError(
                f"document row {row:,} lies outside its chunk file {cid}: the tokens index is damaged"
            )
        return np.asarray(chunk[o : o + n])


def _dataset_problem(ds: Path) -> str | None:
    """Why ``ds`` is no usable tokens dataset (None when it is one)."""
    if not (ds / "index.sqlite").is_file():
        return "no index.sqlite"
    try:
        sites = sorted(p for p in (ds / "layers").iterdir() if p.is_dir())
    except OSError:
        return "no layers/ directory"
    if not sites:
        return "no layers/<site> directory"
    chunks = sorted(sites[0].glob("chunk_*.safetensors"))
    if not chunks:
        return f"no chunk files in layers/{sites[0].name}"
    broken = [c.name for c in chunks if not c.is_file()]  # a dangling link of a moved combined dataset
    if broken:
        return f"{len(broken)} of its chunk files are missing or broken links (e.g. {broken[0]})"
    return None


def _places(recorded: str, bases: Sequence[Path]) -> list[Path]:
    """Where a path recorded by the pipeline may be now: as recorded when absolute, else below each base;
    an absolute path that moved is also looked for by its last one to three parts below each base."""
    p = Path(recorded).expanduser()
    out: list[Path] = []
    if p.is_absolute():
        out.append(p)
        parts = p.parts[1:]
        tails = [Path(*parts[-k:]) for k in range(min(3, len(parts)), 0, -1)]
    else:
        tails = [p]
    for tail in tails:
        out.extend(base / tail for base in bases)
    seen: dict[str, Path] = {}
    for x in out:
        seen.setdefault(str(x), x)
    return list(seen.values())


def resolve_dataset(
    world: Path, meta: dict[str, Any], dataset_root: Path | None = None
) -> list[tuple[int, Path]]:
    """``[(row_offset, tokens dataset)]`` of a world.

    The pipeline records the dataset as typed on its command line, often relative to the directory it
    ran in.  It is looked for as recorded (when absolute), then below ``dataset_root``, the working
    directory, the world and every parent of the world.  A combined world whose dataset is a directory of
    links that no longer resolve is read from its corpora instead (``meta.sources``: each corpus's manifest
    names its own dataset).  Raises :class:`BuildError` naming the places tried.
    """
    world_abs = world.absolute()
    bases = [b for b in (dataset_root, Path.cwd(), world_abs, *world_abs.parents) if b is not None]
    tried: list[str] = []

    def find(recorded: Any, extra: Sequence[Path] = (), docs: int | None = None) -> Path | None:
        if not isinstance(recorded, str) or not recorded.strip():
            return None
        for place in _places(recorded, [*extra, *bases]):
            problem = _dataset_problem(place)
            if problem is None and docs is not None:
                problem = _documents_problem(place, docs)
            if problem is None:
                return place
            if place.exists():
                tried.append(f"{place} ({problem})")
        return None

    found = find(meta.get("dataset"))
    if found is not None:
        return [(0, found)]
    sources = meta.get("sources")
    if isinstance(sources, dict) and sources:
        segments: list[tuple[int, Path]] = []
        for tag, src in sorted(
            sources.items(), key=lambda kv: _int(kv[1], "row_offset", "dataset_row_offset")
        ):
            if not isinstance(src, dict):
                break
            offset = _int(src, "row_offset", "dataset_row_offset")
            # The size `combine` recorded: a corpus of another size is another corpus.
            docs = _int(src, "n_docs") or None
            ds = find(src.get("dataset"), docs=docs) if src.get("dataset") else None
            if ds is None and isinstance(src.get("manifest"), str):
                for place in _places(src["manifest"], bases):
                    if (place / "meta.json").is_file():
                        sub = _read_json(place / "meta.json")
                        ds = find(sub.get("dataset") if isinstance(sub, dict) else None, [place], docs)
                        break
            if ds is None:
                tried.append(f"corpus {tag!r}: not found")
                break
            segments.append((offset, ds))
        else:
            return segments
    fallback = world_abs.parent / "tokens"
    if _dataset_problem(fallback) is None:
        return [(0, fallback)]
    shown = "; ".join(tried[:8]) + (f"; and {len(tried) - 8} more" if len(tried) > 8 else "")
    found_text = f" Found but not usable: {shown}." if shown else ""
    raise BuildError(
        f"the tokens dataset of the world (recorded as {meta.get('dataset')!r}) was not found as recorded, "
        f"below the working directory, the world or its parent directories.{found_text} Give the directory "
        "the pipeline ran in (or the one holding the dataset): --dataset-root DIR"
    )


def _documents_problem(ds: Path, expected: int) -> str | None:
    """Why the dataset ``ds`` is not the corpus of ``expected`` documents a combined world recorded."""
    try:
        loc = _Locations(ds)
    except BuildError as exc:
        return str(exc)
    loc.close()
    if loc.count == expected:
        return None
    return f"{loc.count:,} documents, but the world's corpus had {expected:,}"


def _int(src: Any, *keys: str) -> int:
    for key in keys:
        value = src.get(key) if isinstance(src, dict) else None
        if isinstance(value, int) and not isinstance(value, bool):
            return value
    return 0


# --------------------------------------------------------------------------- tokenizer


@dataclass
class Decoder:
    """Token ids -> text, and the number of ids the tokenizer knows (None: not known)."""

    decode: Callable[[list[int]], str]
    vocab_size: int | None = None


def load_tokenizer(path: str | os.PathLike[str]) -> Decoder:
    """A ``tokenizer.json`` (or a directory holding one), read with the ``tokenizers`` package.

    Special tokens (the begin-of-text marker) are left out of the texts, as in Goodfire's release.
    """
    p = Path(path).expanduser()
    file = p / "tokenizer.json" if p.is_dir() else p
    if not file.is_file():
        raise BuildError(f"--tokenizer {path}: no tokenizer.json there")
    try:
        from tokenizers import Tokenizer
    except ImportError:
        raise BuildError(
            "--tokenizer needs the package 'tokenizers': pip install 'neuron-communities-interface[local]' "
            "(or pip install 'tokenizers>=0.15,<1': tokenizers 1.0 has another API); without --tokenizer the "
            "prompts show token ids"
        ) from None
    try:
        tok = Tokenizer.from_file(str(file))
    except Exception as exc:  # noqa: BLE001 - the package raises its own exception types
        raise BuildError(f"{file} cannot be read as a tokenizer: {exc}") from None
    # Checked before any data is read: tokenizers 1.0 has another API (no Tokenizer.decode).
    decode = getattr(tok, "decode", None)
    problem = None if callable(decode) else "it has no Tokenizer.decode"
    if problem is None:
        try:
            decode([], skip_special_tokens=True)
        except Exception as exc:  # noqa: BLE001 - the package raises its own exception types
            problem = f"Tokenizer.decode fails ({exc})"
    if problem is not None:
        raise BuildError(
            f"--tokenizer needs the API of tokenizers 0.x, but the installed version "
            f"{_installed_version('tokenizers')} differs: {problem}; pip install 'tokenizers>=0.15,<1'"
        )
    try:
        size = int(tok.get_vocab_size(with_added_tokens=True))
    except Exception:  # noqa: BLE001
        size = None
    return Decoder(lambda ids: decode(ids, skip_special_tokens=True), size)


def _installed_version(package: str) -> str:
    try:
        from importlib.metadata import version

        return version(package)
    except Exception:  # noqa: BLE001 - not installed as a distribution (a stand-in in a test)
        return "?"


def _ids_text(ids: Sequence[int], limit: int = CONTEXT_CHARS) -> tuple[str, bool]:
    """Token ids shown as ``⟨id⟩``: as many whole ids from the end as fit into ``limit`` characters."""
    parts: list[str] = []
    size = 0
    for i in reversed(ids):
        piece = f"⟨{int(i)}⟩"
        if size + len(piece) > limit:
            return "".join(reversed(parts)), True
        parts.append(piece)
        size += len(piece)
    return "".join(reversed(parts)), False


def _context_text(
    ids: Sequence[int], decode: Callable[[list[int]], str], limit: int = CONTEXT_CHARS
) -> tuple[str, bool]:
    """The last ``limit`` characters of the decoded context, and whether it was longer (cut).

    Decodes ever longer tails (64 tokens, doubling) until the text is longer than ``limit``; a character
    cut in half at the start of the window (U+FFFD) is dropped.
    """
    n = len(ids)
    k = 64
    while True:
        k = min(k, n)
        text = decode([int(i) for i in ids[n - k :]])
        if len(text) > limit:
            return text[-limit:].lstrip("\ufffd"), True
        if k >= n:
            return text, False
        k *= 2


#: Tokens of the context that the target and the continuation are decoded after.
_TAIL_TOKENS = 64


def _decode_after(tail: list[int], ids: list[int], decode: Callable[[list[int]], str]) -> str:
    """The text of ``ids`` as it reads after the context ``tail``.

    Decoded on their own, tokenizers of the SentencePiece kind (Llama-2, Mistral: Metaspace and a decoder
    that strips a leading space) drop the space of a word-start token, so ``▁the`` would read ``the``;
    decoded after the context it keeps it, also after a ``�`` that the text itself has.  Where the context
    ends inside a character (byte-level BPE, as Llama-3's, splits one into several tokens: the ids then
    continue it, and decoded alone they start with ``�``) or its text is no prefix of the longer text, the
    ids are decoded on their own: ``�`` for a piece of a character, as in Goodfire's release, never an empty
    text (which every surface shows as the end of the document).
    """
    base = decode(tail)
    whole = decode(tail + ids)
    if whole.startswith(base) and len(whole) > len(base):
        if base.endswith("\ufffd"):
            # The context's last "�" is the text's own, or the start of a character the ids go on with
            alone = decode(ids)
            if alone.startswith("\ufffd"):
                return alone
        return whole[len(base) :]
    return decode(ids)


# --------------------------------------------------------------------------- geometry


@dataclass(frozen=True)
class Geometry:
    n_layers: int
    d_mlp: int
    #: Where the geometry came from (named in error messages).
    source: str
    hubs: tuple[tuple[int, int], ...] = ()


def parse_geometry(spec: str, source: str = "--geometry") -> tuple[int, int]:
    m = re.fullmatch(r"\s*(\d{1,6})\s*[xX]\s*(\d{1,9})\s*", spec or "")
    if not m or int(m.group(1)) <= 0 or int(m.group(2)) <= 0:
        raise BuildError(f"{source} {spec!r}: expected <n_layers>x<d_mlp>, e.g. 2x64 or 32x14336")
    return int(m.group(1)), int(m.group(2))


def d_mlp_bounds(cands: Sequence[dict[str, Any]]) -> tuple[int, int | None]:
    """The layer widths consistent with every record's ``span`` (``[first member // D, last member // D]``)."""
    lo, hi = 1, None
    for c in cands:
        members, span = c.get("members"), c.get("span")
        if not members or not isinstance(span, (list, tuple)) or len(span) != 2:
            continue
        for gid, layer in ((members[0], span[0]), (members[-1], span[1])):
            gid, layer = int(gid), int(layer)
            lo = max(lo, gid // (layer + 1) + 1)
            if layer > 0:
                hi = gid // layer if hi is None else min(hi, gid // layer)
    return lo, hi


def resolve_geometry(world: Path, cands: Sequence[dict[str, Any]], spec: str | None = None) -> Geometry:
    """The geometry: ``spec`` (``--geometry``), else ``$NEURON_COMMUNITIES_GEOMETRY``, else the pipeline's
    default (32x14336), checked against the dictionary, the world's layer files and its hubs."""
    env = os.environ.get(GEOMETRY_ENV, "").strip()
    if spec:
        source = f"--geometry {spec}"
        n_layers, d_mlp = parse_geometry(spec, "--geometry")
    elif env:
        source = f"{GEOMETRY_ENV}={env}"
        n_layers, d_mlp = parse_geometry(env, GEOMETRY_ENV)
    else:
        source = "the pipeline's default"
        n_layers, d_mlp = PIPELINE_GEOMETRY
    hint = f"give the geometry the pipeline ran with: --geometry <n_layers>x<d_mlp> (or {GEOMETRY_ENV})"
    lo, hi = d_mlp_bounds(cands)
    if d_mlp < lo or (hi is not None and d_mlp > hi):
        if hi is None:
            need = f"at least {lo:,}"
        else:
            need = f"exactly {lo:,}" if lo == hi else f"between {lo:,} and {hi:,}"
        raise BuildError(
            f"the geometry {n_layers}x{d_mlp} ({source}) does not fit this world: the layers its dictionary "
            f"records need {need} neurons per layer; {hint}"
        )
    top = max((int(c["members"][-1]) // d_mlp for c in cands if c.get("members")), default=-1)
    if top >= n_layers:
        raise BuildError(
            f"the geometry {n_layers}x{d_mlp} ({source}) has {n_layers} layers, but the dictionary has neurons "
            f"in layer {top}; {hint}"
        )
    merged = world / "merged"
    n_merged = len(list(merged.glob("L*.npz"))) if merged.is_dir() else 0
    if n_merged and n_merged != n_layers:
        raise BuildError(
            f"the geometry {n_layers}x{d_mlp} ({source}) has {n_layers} layers, but the world has "
            f"{n_merged} layer files (merged/L*.npz); {hint}"
        )
    stats = world / "candidates" / "candidates_stats.json"
    gids = _read_json(stats).get("hubs") if stats.is_file() else None
    if isinstance(gids, list):  # written by the hubs stage, in this world's geometry
        hubs = sorted({(int(g) // d_mlp, int(g) % d_mlp) for g in gids})
    elif (n_layers, d_mlp) == PIPELINE_GEOMETRY:
        hubs = sorted(PIPELINE_HUBS.items())
    else:
        hubs = []
    bad = [h for h in hubs if not 0 <= h[0] < n_layers]
    if bad:
        raise BuildError(
            f"the hubs of the world lie outside the geometry {n_layers}x{d_mlp} ({source}); {hint}"
        )
    return Geometry(n_layers, d_mlp, source, tuple(hubs))


# --------------------------------------------------------------------------- small helpers


def member_key(neurons: Iterable[tuple[int, int]]) -> str:
    """SHA-1 (hex) of a community's members: ``layer:index`` pairs sorted by layer, then index, joined by
    commas.  The same members give the same key in every build, whatever their id in the dictionary."""
    text = ",".join(f"{layer}:{idx}" for layer, idx in sorted((int(a), int(b)) for a, b in neurons))
    return hashlib.sha1(text.encode("ascii")).hexdigest()


def gammas_of(rec: dict[str, Any]) -> list[int | float]:
    """The resolutions a record was found at, from its ``found`` tags ``<lo>-<hi>@cpm<gamma>``, ascending."""
    out: set[int | float] = set()
    for tag in rec.get("found") or []:
        if isinstance(tag, str) and "@" in tag:
            method = tag.split("@", 1)[1]
            if method.startswith("cpm"):
                g = as_gamma(method[3:])
                if g is not None:
                    out.add(g)
    return sorted(out)


def parse_gammas(text: str | None) -> list[int | float] | None:
    """``64,256,1024`` -> the list; ``all`` (or nothing) -> None: no filter."""
    if text is None or text.strip().lower() in ("", "all", "*"):
        return None
    out: list[int | float] = []
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        g = as_gamma(part)
        if g is None or g <= 0:
            raise BuildError(f"--gammas: {part!r} is not a positive number (e.g. 64,256,1024 or all)")
        out.append(g)
    if not out:
        raise BuildError("--gammas: no value given (e.g. 64,256,1024 or all)")
    return sorted(set(out))


def default_name(world: Path) -> str:
    """A release name from the world's path: ``$WORLD`` for ``$WORLD/heldout/world``, else the directory's name."""
    w = world.absolute()
    if w.name == "world" and w.parent.name in ("heldout", "train", "eval") and w.parent.parent.name:
        raw = w.parent.parent.name
    elif w.name == "world" and w.parent.name:
        raw = w.parent.name
    else:
        raw = w.name
    name = re.sub(r"[^A-Za-z0-9_-]+", "-", raw).strip("-_")[:64].strip("-_")
    return name if NAME_RE.fullmatch(name) else "world"


def _r3(x: Any) -> float | None:
    if x is None:
        return None
    x = float(x)
    return round(x, 3) if math.isfinite(x) else None


def _median(values: np.ndarray) -> float | None:
    v = np.asarray(values, np.float64)
    v = v[np.isfinite(v)]
    return _r3(np.median(v)) if len(v) else None


def histogram(values: np.ndarray, tau: float, kind: str, lower_passes: bool) -> dict[str, Any]:
    """A histogram of a detail file's ``tests``: log10 bins with the threshold on a bin edge, values beyond the
    ends counted in the end bins; values <= 0 or not finite are left out (KLs that round to 0 in float16)."""
    width, nbins = HIST_SPEC[kind]
    v = np.asarray(values, np.float64)
    v = v[np.isfinite(v) & (v > 0)]
    if tau > 0 and math.isfinite(tau):
        lt = math.log10(tau)
        log_min = lt - math.floor((lt - HIST_LO) / width + 1e-9) * width
    else:  # a relaxed threshold (a test world): no edge to align to
        log_min = HIST_LO
    if len(v):
        idx = np.clip(np.floor((np.log10(v) - log_min) / width).astype(np.int64), 0, nbins - 1)
    else:
        idx = np.zeros(0, np.int64)
    counts = np.bincount(idx, minlength=nbins)
    passed = v[v <= tau] if lower_passes else v[v >= tau]
    return {
        "counts": [int(c) for c in counts],
        "n": int(len(v)),
        "log_min": round(log_min, 4),
        "log_max": round(log_min + nbins * width, 4),
        "tau": tau,
        "median": _r3(np.median(v)) if len(v) else None,
        "n_pass": int(len(passed)),
        "median_pass": _r3(np.median(passed)) if len(passed) else None,
        "pass": round(len(passed) / len(v), 4) if len(v) else None,
    }


def _dump(obj: Any) -> bytes:
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")


def _build_stamp(index: dict[str, Any], details: Sequence[dict[str, Any]], manifest: dict[str, Any]) -> str:
    """What every file of one build carries (``build``): a hash of what the build writes, ``built_at`` aside.

    The same for the same inputs and options (the build stays reproducible), and different for two builds
    that differ in any file: a release made of files of two builds is found by it, however alike they are.
    """
    digest = hashlib.sha256(_dump(index))
    for detail in details:
        digest.update(b"\n" + _dump(detail))
    digest.update(b"\n" + _dump({k: v for k, v in manifest.items() if k != "built_at"}))
    return digest.hexdigest()[:24]


def _built_at() -> str:
    epoch = os.environ.get("SOURCE_DATE_EPOCH", "").strip()
    if epoch.isdigit():
        moment = _dt.datetime.fromtimestamp(int(epoch), tz=_dt.timezone.utc)
    else:
        moment = _dt.datetime.now(tz=_dt.timezone.utc)
    return moment.strftime("%Y-%m-%dT%H:%M:%SZ")


def _looks_like_path(text: str) -> bool:
    return text.startswith(("/", "~", ".", "\\")) or "\\" in text or bool(re.match(r"[A-Za-z]:", text))


def model_description(meta: dict[str, Any], n_layers: int, d_mlp: int) -> str:
    """The world's model when its ``meta.json`` names it, else ``<n_layers> layers x <d_mlp> MLP neurons``."""
    for key in ("model", "model_name", "model_id"):
        value = meta.get(key)
        if isinstance(value, str):
            text = " ".join(value.split())
            if text and len(text) <= 200 and not _looks_like_path(text) and not _CONTROL.search(text):
                return text
    return f"{n_layers} layers x {d_mlp} MLP neurons"


# --------------------------------------------------------------------------- labels


def read_labels(path: str | os.PathLike[str]) -> dict[str, dict[str, Any]]:
    """A labels file: ``{"<id>": {"name", "class", "description", "taxonomy"?}}``, checked (not yet against ids).

    The texts are kept as they are (no markup is interpreted anywhere); all problems are named at once.
    """
    p = Path(path).expanduser()
    try:
        with open(p, "rb") as fh:
            data = fh.read(MAX_LABELS_BYTES + 1)
    except OSError as exc:
        raise BuildError(f"--labels {path}: {exc.strerror or exc}") from None
    if len(data) > MAX_LABELS_BYTES:
        raise BuildError(f"--labels {path}: larger than {MAX_LABELS_BYTES // (1024 * 1024)} MB")
    try:
        raw = json.loads(data.decode("utf-8-sig"))
    except (UnicodeDecodeError, ValueError) as exc:
        raise BuildError(f"--labels {path} is not valid JSON: {exc}") from None
    if not isinstance(raw, dict):
        raise BuildError(
            f'--labels {path}: expected a JSON object {{"<id>": {{"name", "class", "description"}}}}'
        )
    problems: list[str] = []
    out: dict[str, dict[str, Any]] = {}
    for cid, entry in raw.items():
        where = f"labels[{cid!r}]"
        if not re.fullmatch(r"\d{1,12}", cid):
            problems.append(f"{where}: ids are community ids (decimal numbers)")
            continue
        if not isinstance(entry, dict):
            problems.append(f"{where}: expected an object with name, class, description")
            continue
        unknown = sorted(set(entry) - set(LABEL_KEYS))
        if unknown:
            problems.append(f"{where}: unknown keys {', '.join(unknown)} (allowed: {', '.join(LABEL_KEYS)})")
        missing = [k for k in ("name", "class", "description") if k not in entry]
        if missing:
            problems.append(f"{where}: missing {', '.join(missing)}")
            continue
        name, cls, desc = entry["name"], entry["class"], entry["description"]
        if not isinstance(name, str) or not name.strip():
            problems.append(f"{where}.name: a non-empty text")
        elif len(name) > MAX_NAME_CHARS or _CONTROL.search(name):
            problems.append(f"{where}.name: at most {MAX_NAME_CHARS} characters, one line")
        if not isinstance(cls, str) or not CLASS_RE.fullmatch(cls) or cls == UNLABELLED:
            problems.append(
                f"{where}.class: an id of letters, digits, '_' and '-' (1-64), not '{UNLABELLED}'"
            )
        if not isinstance(desc, str):
            problems.append(f"{where}.description: a text (may be empty)")
        elif len(desc) > MAX_DESCRIPTION_CHARS or _CONTROL_TEXT.search(desc):
            problems.append(
                f"{where}.description: at most {MAX_DESCRIPTION_CHARS} characters, no control characters"
            )
        tax = entry.get("taxonomy")
        taxonomy: dict[str, str | None] | None = None
        if tax is not None:
            if not isinstance(tax, dict) or set(tax) - set(TAXONOMY_KEYS):
                problems.append(
                    f"{where}.taxonomy: an object with {', '.join(TAXONOMY_KEYS)} (texts or null)"
                )
            else:
                taxonomy = {}
                for k in TAXONOMY_KEYS:
                    v = tax.get(k)
                    if v is not None and (
                        not isinstance(v, str) or len(v) > MAX_NAME_CHARS or _CONTROL.search(v)
                    ):
                        problems.append(
                            f"{where}.taxonomy.{k}: a one-line text of at most {MAX_NAME_CHARS} characters"
                        )
                    taxonomy[k] = v
        out[cid] = {"name": name, "class": cls, "description": desc, "taxonomy": taxonomy}
    if problems:
        shown = "; ".join(problems[:20]) + (f"; and {len(problems) - 20} more" if len(problems) > 20 else "")
        raise BuildError(f"--labels {path}: {shown}")
    return out


# --------------------------------------------------------------------------- the build


@dataclass
class _Community:
    cid: int
    members: list[int]
    layers: list[int]
    cells: list[list[int]]
    main: list[int]
    whole_best: list[int]
    gamma: int | float | None
    # filled by the passes
    nec: np.ndarray = field(default_factory=lambda: np.zeros(0, np.float32))
    only: np.ndarray = field(default_factory=lambda: np.zeros(0, np.float32))
    off: np.ndarray = field(default_factory=lambda: np.zeros(0, np.float32))
    prompts: list[tuple[int, float, float, float]] = field(default_factory=list)
    n_main_rows: int = 0
    total_prompts: int = 0


@dataclass
class BuildResult:
    """What :func:`build` wrote."""

    out: Path
    name: str
    release_id: str
    communities: int
    candidates: int
    decoded: bool
    labelled: int
    prompts_explained: int
    gammas: list[int | float]
    geometry: tuple[int, int]
    caps: str
    #: The tokens dataset(s) the prompts were read from (shown on the command line; never served).
    dataset: list[Path] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    seconds: float = 0.0


def _best(cells: Sequence[list[int]], col: int) -> list[int] | None:
    """The cell with the largest value in ``col``; ties -> the wider span, then the lower start."""
    return max(cells, key=lambda c: (c[col], c[1] - c[0], -c[0])) if cells else None


def _table(path: Path) -> dict[int, list[list[Any]]]:
    raw = _read_json(path)
    if not isinstance(raw, dict):
        raise BuildError(f"{path}: expected an object of communities")
    return {int(k): v for k, v in raw.items() if isinstance(v, list)}


def _cells(layers: list[int], whole: list[list[Any]], local: list[list[Any]]) -> list[list[int]]:
    """Coverage cells ``[a, b, n_prompts (span-local), n_tested, n_prompts_whole]``; a and b index the member layers."""
    pos = {layer: i for i, layer in enumerate(layers)}
    w = {(int(r[0]), int(r[1])): r for r in whole if len(r) >= 6}
    s = {(int(r[0]), int(r[1])): r for r in local if len(r) >= 6}
    out = []
    for lo, hi in sorted(set(w) | set(s), key=lambda t: (pos.get(t[0], -1), pos.get(t[1], -1))):
        if lo not in pos or hi not in pos:
            continue
        wr, sr = w.get((lo, hi)), s.get((lo, hi))
        n_tested = int(sr[2]) if sr else (int(wr[5]) if wr else 0)
        out.append([pos[lo], pos[hi], int(sr[3]) if sr else 0, n_tested, int(wr[3]) if wr else 0])
    return out


def _required(world: Path, spanlocal: Path) -> None:
    need = [
        world / "candidates" / "candidates.json.gz",
        world / "manifest.npz",
        world / "dedup_kept.npz",
        world / "meta.json",
        world / "screen" / "subspan_table.json.gz",
        world / "subspan" / "rows_sorted.npz",
        spanlocal / "screen" / "subspan_table.json.gz",
        spanlocal / "subspan" / "rows_sorted.npz",
        spanlocal / "subspan" / "nec_span.npz",
    ]
    if not world.is_dir():
        raise BuildError(
            f"--world {world} is no directory (expected a world of the pipeline, e.g. $WORLD/heldout/world)"
        )
    if not spanlocal.is_dir():
        raise BuildError(
            f"the span-local world {spanlocal} is missing (the span-local stage writes it next to the world; "
            "name it with --spanlocal)"
        )
    missing = [str(p) for p in need if not p.is_file()]
    if missing:
        raise BuildError(
            "the world is not complete (has the pipeline finished its evaluation stages?): missing "
            + ", ".join(missing)
        )


#: What a local release directory holds: ``--force`` replaces that and nothing else.
_RELEASE_ENTRIES = frozenset({"index.json", "communities", MANIFEST_FILE})
#: Files an operating system writes into a folder it shows (Finder, Explorer): they go with a previous release
#: like its own files and never stop a build (opening --out while the build runs would otherwise do that).
_OS_METADATA = frozenset({".DS_Store", "Thumbs.db", "desktop.ini"})
_DETAIL_FILE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}\.json")


def _check_out(out: Path, force: bool, inputs: Sequence[tuple[str, Path | None]]) -> None:
    """``out`` may be written: missing, empty, or (with ``force``) a local release and nothing else.

    ``inputs`` (what, path) are what the build reads; none of them may lie in ``out``, which the build
    replaces as a whole.
    """
    if out.is_symlink():
        raise BuildError(f"--out {out} is a symbolic link; give the directory itself")
    resolved = out.resolve()
    for what, d in inputs:
        if d is None:
            continue
        r = d.resolve()
        if resolved == r or resolved in r.parents:
            raise BuildError(f"--out {out} would replace {what} ({d}); give an --out outside it")
    if not out.exists():
        return
    if not out.is_dir():
        raise BuildError(f"--out {out} is a file")
    if not _holds_anything(out):
        return
    if not force:
        raise BuildError(f"--out {out} is not empty; give --force to replace the local release in it")
    if not _is_local_release(out):
        raise BuildError(
            f"--out {out} holds files that are no local release; --force replaces only a local release "
            f"(a directory with {MANIFEST_FILE})"
        )
    # --force replaces the whole directory: anything else in it (notes, a labels file, results) would go too
    extra = _not_of_a_release(out)
    if extra:
        raise BuildError(
            f"--out {out} holds more than a local release ({_shown(extra)}); --force replaces the whole "
            "directory, so move them out of --out first"
        )


def _holds_anything(out: Path) -> bool:
    """Whether the directory ``out`` holds more than an operating system's own files (:data:`_OS_METADATA`)."""
    return any(p.name not in _OS_METADATA for p in out.iterdir())


def _is_local_release(out: Path) -> bool:
    manifest = out / MANIFEST_FILE
    try:
        return manifest.is_file() and _read_json(manifest).get("format") == LOCAL_FORMAT
    except (BuildError, AttributeError):
        return False


def _not_of_a_release(out: Path) -> list[str]:
    """What the directory ``out`` holds besides the files of a local release (names relative to ``out``)."""
    extra = sorted(
        p.name + ("/" if p.is_dir() else "")
        for p in out.iterdir()
        if p.name not in _RELEASE_ENTRIES and p.name not in _OS_METADATA
    )
    details = out / "communities"
    if details.is_dir() and not details.is_symlink():
        extra += sorted(
            f"communities/{p.name}"
            for p in details.iterdir()
            if p.name not in _OS_METADATA
            and not (p.is_file() and not p.is_symlink() and _DETAIL_FILE.fullmatch(p.name))
        )
    return extra


def _swap_problem(out: Path, force: bool) -> str | None:
    """Why the release just built may not replace what ``out`` holds now: :func:`_check_out` again, because
    something (a file saved there, another build) may have written into ``out`` while this build ran."""
    if not out.exists():
        return None
    if not out.is_dir():
        return f"--out {out} became a file while the release was built"
    extra = _not_of_a_release(out)
    if extra:
        return (
            f"--out {out} changed while the release was built: it now holds {_shown(extra)}, which replacing "
            "it would delete; move them out of --out"
        )
    if not _holds_anything(out):
        return None
    if not force:
        return (
            f"--out {out} is not empty any more (another build wrote into it while this one ran); give --force "
            "to replace the local release in it"
        )
    if not _is_local_release(out):
        return (
            f"--out {out} changed while the release was built: it holds files that are no local release; "
            f"--force replaces only a local release (a directory with {MANIFEST_FILE})"
        )
    return None


def _keep_aside(staging: Path, out: Path) -> Path:
    """Move the release built in ``staging`` next to ``out`` under a name of its own, and return that path."""
    kept = out.parent / f"{out.name}.built-{os.getpid()}"
    n = 1
    while kept.exists() or kept.is_symlink():
        n += 1
        kept = out.parent / f"{out.name}.built-{os.getpid()}-{n}"
    os.rename(staging, kept)
    return kept


def _shown(names: list[str]) -> str:
    return ", ".join(names[:5]) + (f" and {len(names) - 5} more" if len(names) > 5 else "")


class _Builder:
    def __init__(
        self,
        world: Path,
        spanlocal: Path,
        *,
        name: str,
        geometry: str | None,
        dataset_root: Path | None,
        decoder: Decoder | None,
        min_prompts: int,
        gammas: list[int | float] | None,
        max_prompts: int,
        continuation: int,
        labels: dict[str, dict[str, Any]] | None,
        progress: Progress | None,
        tau_layer: float = DEFAULT_TAU_LAYER,
    ):
        self.world, self.spanlocal = world, spanlocal
        #: The layer-necessity threshold of the run (a world does not record it).
        self.tau_layer = float(tau_layer)
        self.name = name
        self.geometry_spec = geometry
        self.dataset_root = dataset_root
        self.decoder = decoder
        self.min_prompts, self.gamma_filter = min_prompts, gammas
        self.max_prompts, self.continuation = max_prompts, continuation
        self.labels = labels or {}
        self._progress = progress
        self.notes: list[str] = []
        self.dataset: list[Path] = []

    def progress(self, stage: str, done: int, total: int) -> None:
        if self._progress is not None:
            self._progress(stage, done, total)

    # ------------------------------------------------------------------ inputs

    def read_inputs(self) -> None:
        W, S = self.world, self.spanlocal
        self.progress("reading the dictionary", 0, 1)
        cands = _read_json(W / "candidates" / "candidates.json.gz")
        if not isinstance(cands, list) or not all(isinstance(c, dict) for c in cands):
            raise BuildError(f"{W / 'candidates' / 'candidates.json.gz'}: expected a list of records")
        self.cands = cands
        self.geometry = resolve_geometry(W, cands, self.geometry_spec)
        self.meta = _read_json(W / "meta.json")
        if not isinstance(self.meta, dict):
            raise BuildError(f"{W / 'meta.json'}: expected an object")
        smeta = _read_json(S / "meta.json") if (S / "meta.json").is_file() else {}
        span_local = smeta.get("span_local_necessity") if isinstance(smeta, dict) else None
        span_local = span_local if isinstance(span_local, dict) else {}
        self.tau_nec = self._tau(span_local.get("tau_n"), TAU_NEC, "tau_n")
        self.tau_suff = self._tau(span_local.get("tau_s"), TAU_SUFF, "tau_s")
        self.whole_table = _table(W / "screen" / "subspan_table.json.gz")
        self.local_table = _table(S / "screen" / "subspan_table.json.gz")
        assign = W / "assignments" / "meta.json"
        self.assign_meta = _read_json(assign) if assign.is_file() else None
        self.progress("reading the dictionary", 1, 1)

    @staticmethod
    def _tau(value: Any, default: float, what: str) -> float:
        if value is None:
            return default
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise BuildError(f"the span-local world records {what}={value!r}, which is no number")
        return float(value)

    # ------------------------------------------------------------------ selection

    def select(self) -> list[_Community]:
        d = self.geometry.d_mlp
        chosen: list[_Community] = []
        passing_any_gamma = 0
        all_gammas: set[int | float] = set()
        for ci in sorted(self.local_table):
            if not 0 <= ci < len(self.cands):
                continue
            rec = self.cands[ci]
            members = sorted(int(g) for g in rec.get("members") or [])
            if not members:
                continue
            layers = sorted({g // d for g in members})
            cells = _cells(layers, self.whole_table.get(ci, []), self.local_table.get(ci, []))
            main = _best(cells, 2)
            if main is None or main[2] < self.min_prompts:
                continue
            found = gammas_of(rec)
            all_gammas.update(found)
            passing_any_gamma += 1
            if self.gamma_filter is not None:
                picked = [g for g in found if g in self.gamma_filter]
                if not picked:
                    continue
                gamma: int | float | None = picked[0]
            else:
                gamma = found[0] if found else None
            if len(layers) > SPAN_BASE:
                continue  # spans are kept as a * SPAN_BASE + b (a, b index the member layers)
            chosen.append(
                _Community(ci, members, layers, cells, main, _best(cells, 4) or main, gamma)  # type: ignore[arg-type]
            )
        if not chosen:
            wanted = ", ".join(fmt_gamma(g) for g in self.gamma_filter or [])
            seen = ", ".join(fmt_gamma(g) for g in sorted(all_gammas)) or "none recorded"
            if passing_any_gamma and self.gamma_filter is not None:
                raise BuildError(
                    f"no community of this world was found at gamma {wanted}: {passing_any_gamma} communities have "
                    f"at least {self.min_prompts} prompts, at gamma {seen}; choose them with --gammas "
                    f"(e.g. --gammas {seen.replace(', ', ',')} or --gammas all)"
                )
            raise BuildError(
                f"no community of this world explains at least {self.min_prompts} prompts on its main span "
                "(--min-prompts); lower it to see the smaller ones"
            )
        if self.labels:
            ids = {str(c.cid) for c in chosen}
            unknown = sorted((cid for cid in self.labels if cid not in ids), key=lambda x: (len(x), x))
            if unknown:
                shown = ", ".join(unknown[:20]) + (
                    f" and {len(unknown) - 20} more" if len(unknown) > 20 else ""
                )
                raise BuildError(
                    f"--labels names communities this build does not contain: {shown} "
                    "(ids are indices in the world's dictionary; check --min-prompts and --gammas)"
                )
        return chosen

    # ------------------------------------------------------------------ the row passes

    def _main_table(self, chosen: Sequence[_Community]) -> np.ndarray:
        table = np.full(len(self.cands), -1, np.int16)
        for c in chosen:
            table[c.cid] = c.main[0] * SPAN_BASE + c.main[1]
        return table

    def pass_tested(self, chosen: Sequence[_Community]) -> None:
        """All tested rows of each community's main span (W rows + span-local necessity): tests and medians."""
        W, S = self.world, self.spanlocal
        main = self._main_table(chosen)
        n_cand = len(self.cands)
        stage = "rows of the world"
        parts: list[tuple[np.ndarray, ...]] = []
        with Npz(W / "subspan" / "rows_sorted.npz") as rows, Npz(S / "subspan" / "nec_span.npz") as ns:
            n = rows.length("cand")
            if ns.length("kl") != n:
                raise BuildError(
                    f"{S / 'subspan' / 'nec_span.npz'} has {ns.length('kl'):,} rows, "
                    f"{W / 'subspan' / 'rows_sorted.npz'} has {n:,}: the span-local world was not made from this world"
                )
            done = 0
            self.progress(stage, 0, n)
            cols = [(rows, "cand"), (rows, "a"), (rows, "b"), (rows, "only"), (rows, "off"), (ns, "kl")]
            for cand, a, b, only, off, kl in _lockstep(cols):
                cand = np.asarray(cand, np.int64)
                ok = (cand >= 0) & (cand < n_cand)
                span = np.asarray(a, np.int16) * SPAN_BASE + np.asarray(b, np.int16)
                hit = np.flatnonzero(ok & (main[np.where(ok, cand, 0)] == span))
                if len(hit):
                    parts.append(
                        (
                            cand[hit].astype(np.int32),
                            np.asarray(kl[hit], np.float32),
                            np.asarray(only[hit], np.float32),
                            np.asarray(off[hit], np.float32),
                        )
                    )
                done += len(cand)
                self.progress(stage, done, n)
        by_id = {c.cid: c for c in chosen}
        if not parts:
            return
        cand_all, nec_all, only_all, off_all = (np.concatenate([p[i] for p in parts]) for i in range(4))
        order = np.argsort(cand_all, kind="stable")
        cand_all, nec_all, only_all, off_all = (
            cand_all[order],
            nec_all[order],
            only_all[order],
            off_all[order],
        )
        bounds = np.flatnonzero(np.diff(cand_all)) + 1
        for lo, hi in zip(np.r_[0, bounds], np.r_[bounds, len(cand_all)], strict=True):
            c = by_id[int(cand_all[lo])]
            c.nec, c.only, c.off = nec_all[lo:hi], only_all[lo:hi], off_all[lo:hi]

    def pass_certified(self, chosen: Sequence[_Community], n_kept: int) -> dict[str, Any]:
        """The certified rows (S): each community's main-span prompts, its prompts on any sub-span, and the
        prompts the release explains (all together and per gamma)."""
        S = self.spanlocal
        main = self._main_table(chosen)
        n_cand = len(self.cands)
        selected = np.zeros(n_cand, bool)
        gamma_list = sorted({c.gamma for c in chosen if c.gamma is not None})
        gamma_index = np.full(n_cand, -1, np.int16)
        for c in chosen:
            selected[c.cid] = True
            if c.gamma is not None:
                gamma_index[c.cid] = gamma_list.index(c.gamma)
        covered = np.zeros(n_kept, bool)
        per_gamma = [np.zeros(n_kept, bool) for _ in gamma_list]
        pair_parts: list[np.ndarray] = []
        main_parts: list[tuple[np.ndarray, ...]] = []
        stage = "certified rows"
        with Npz(S / "subspan" / "rows_sorted.npz") as rows:
            n = rows.length("cand")
            done = 0
            self.progress(stage, 0, n)
            cols = [(rows, k) for k in ("cand", "a", "b", "prompt", "nec", "only", "off")]
            for cand, a, b, prompt, nec, only, off in _lockstep(cols):
                cand = np.asarray(cand, np.int64)
                ok = (cand >= 0) & (cand < n_cand)
                sel = np.flatnonzero(ok & selected[np.where(ok, cand, 0)])
                done += len(cand)
                if not len(sel):
                    self.progress(stage, done, n)
                    continue
                c = cand[sel]
                p = np.asarray(prompt[sel], np.int64)
                if p.min() < 0 or p.max() >= n_kept:
                    raise BuildError(
                        f"{S / 'subspan' / 'rows_sorted.npz'} names prompt {int(p.max()):,}, but the world keeps "
                        f"{n_kept:,} prompts: the span-local world was not made from this world"
                    )
                covered[p] = True
                gi = gamma_index[c]
                for k in range(len(gamma_list)):
                    per_gamma[k][p[gi == k]] = True
                pair_parts.append(np.unique(c * n_kept + p))
                span = np.asarray(a[sel], np.int16) * SPAN_BASE + np.asarray(b[sel], np.int16)
                m = np.flatnonzero(main[c] == span)
                if len(m):
                    main_parts.append(
                        (
                            c[m].astype(np.int32),
                            p[m],
                            np.asarray(nec[sel][m], np.float32),
                            np.asarray(only[sel][m], np.float32),
                            np.asarray(off[sel][m], np.float32),
                        )
                    )
                self.progress(stage, done, n)
        pairs = np.unique(np.concatenate(pair_parts)) if pair_parts else np.zeros(0, np.int64)
        totals = np.bincount(pairs // n_kept, minlength=n_cand) if len(pairs) else np.zeros(n_cand, np.int64)
        by_id = {c.cid: c for c in chosen}
        for c in chosen:
            c.total_prompts = int(totals[c.cid])
        if main_parts:
            cand_all, p_all, nec_all, only_all, off_all = (
                np.concatenate([part[i] for part in main_parts]) for i in range(5)
            )
            key = np.where(np.isfinite(nec_all), -nec_all.astype(np.float64), np.inf)
            # by community, then necessity (largest first), then the order of the file
            order = np.lexsort((np.arange(len(cand_all)), key, cand_all))
            cand_all, p_all = cand_all[order], p_all[order]
            nec_all, only_all, off_all = nec_all[order], only_all[order], off_all[order]
            bounds = np.flatnonzero(np.diff(cand_all)) + 1
            for lo, hi in zip(np.r_[0, bounds], np.r_[bounds, len(cand_all)], strict=True):
                c = by_id[int(cand_all[lo])]
                c.n_main_rows = int(hi - lo)
                top = slice(lo, min(hi, lo + self.max_prompts))
                c.prompts = list(
                    zip(
                        p_all[top].tolist(),
                        nec_all[top].tolist(),
                        only_all[top].tolist(),
                        off_all[top].tolist(),
                        strict=True,
                    )
                )
        return {
            "prompts_explained": int(covered.sum()),
            "per_gamma": {
                fmt_gamma(g): {
                    "communities": sum(1 for c in chosen if c.gamma == g),
                    "prompts_explained": int(per_gamma[k].sum()),
                }
                for k, g in enumerate(gamma_list)
            },
        }

    # ------------------------------------------------------------------ prompt texts

    def texts(
        self, chosen: Sequence[_Community], kept: Npz, manifest: Npz
    ) -> dict[int, tuple[str, bool, str, str]]:
        """``prompt -> (context text, cut, target, continuation)`` of every prompt shown."""
        wanted = np.unique(np.array([p for c in chosen for p, *_ in c.prompts], np.int64))
        stage = "prompt texts"
        self.progress(stage, 0, len(wanted))
        if not len(wanted):
            return {}
        mi = kept.take("kept", wanted).astype(np.int64)
        uniq, inv = np.unique(mi, return_inverse=True)
        if len(uniq) and (uniq[0] < 0 or uniq[-1] >= manifest.length("row_index")):
            raise BuildError("dedup_kept.npz points outside manifest.npz: the world is damaged")
        rows = manifest.take("row_index", uniq).astype(np.int64)[inv]
        pos = manifest.take("position", uniq).astype(np.int64)[inv]
        segments = resolve_dataset(self.world, self.meta, self.dataset_root)
        self.dataset = [d for _, d in segments]
        store = TokenStore(segments)
        out: dict[int, tuple[str, bool, str, str]] = {}
        decoder = self.decoder
        try:
            total_rows = store.rows
            for done, i in enumerate(np.lexsort((pos, rows)).tolist(), start=1):
                p, row, t = int(wanted[i]), int(rows[i]), int(pos[i])
                if not 0 <= row < total_rows:
                    raise BuildError(
                        f"prompt {p} lies in document row {row:,}, but the tokens dataset has {total_rows:,} "
                        "documents: it is not the dataset of this world (--dataset-root)"
                    )
                doc = store.doc(row)
                if not 0 <= t < len(doc):
                    raise BuildError(
                        f"prompt {p} ends at token {t:,} of document row {row:,}, which has {len(doc):,} tokens: "
                        "the tokens dataset is not the one of this world (--dataset-root)"
                    )
                ctx = doc[: t + 1]
                # the next token is the target whatever --continuation says (0 shows no text after it)
                nxt = [int(x) for x in doc[t + 1 : t + 2].tolist()]
                after = [int(x) for x in doc[t + 1 : t + 1 + self.continuation].tolist()]
                if decoder is None:
                    text, cut = _ids_text(ctx.tolist())
                    target = f"⟨{nxt[0]}⟩" if nxt else ""
                    cont = "".join(f"⟨{x}⟩" for x in after)
                else:
                    top = max([int(ctx.max()), *nxt, *after])
                    if decoder.vocab_size is not None and top >= decoder.vocab_size:
                        raise BuildError(
                            f"the tokenizer knows {decoder.vocab_size:,} tokens, but the dataset uses token {top:,}: "
                            "it is not the tokenizer of the model this world was made with"
                        )
                    text, cut = _context_text(ctx.tolist(), decoder.decode)
                    tail = [int(i) for i in ctx[-_TAIL_TOKENS:].tolist()]
                    target = _decode_after(tail, nxt, decoder.decode) if nxt else ""
                    cont = _decode_after(tail, after, decoder.decode) if after else ""
                out[p] = (text, cut, target, cont)
                if done % 256 == 0 or done == len(wanted):
                    self.progress(stage, done, len(wanted))
        finally:
            store.close()
        return out

    # ------------------------------------------------------------------ records

    def records(
        self, chosen: Sequence[_Community], texts: dict[int, tuple[str, bool, str, str]]
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """``(index entries, detail records)``, in id order."""
        geo = self.geometry
        d = geo.d_mlp
        always_on = [{"layer": layer, "idx": idx} for layer, idx in geo.hubs]
        entries, details = [], []
        for c in sorted(chosen, key=lambda c: c.cid):
            cid = str(c.cid)
            label = self.labels.get(cid)
            name = label["name"] if label else ""
            cls = label["class"] if label else UNLABELLED
            description = label["description"] if label else ""
            taxonomy = label["taxonomy"] if label else None
            layers = c.layers
            a, b = c.main[0], c.main[1]
            span_layers = layers[a : b + 1]
            in_span = sum(1 for g in c.members if span_layers[0] <= g // d <= span_layers[-1])
            neurons = [(g // d, g % d) for g in c.members]

            def key(cell: Sequence[int], layers: list[int] = layers) -> str:
                return ",".join(f"L{layer}" for layer in layers[cell[0] : cell[1] + 1])

            total = {
                "n_prompts": c.total_prompts,
                "n_neurons": len(c.members),
                "n_layers": len(layers),
                "layer_min": layers[0],
                "layer_max": layers[-1],
            }
            span_nec = np.isfinite(c.nec) & (c.nec >= self.tau_nec)
            tests = {
                "bins": {"log_min": HIST_LO, "log_max": HIST_HI, "n": 18},
                "n_tested": int(len(c.nec)),
                "n_necessary_whole": int(len(c.nec)),
                "n_necessary_span": int(span_nec.sum()),
                "nec": histogram(c.nec[span_nec], self.tau_nec, "nec", lower_passes=False),
                "suff": histogram(c.only[span_nec], self.tau_suff, "suff", lower_passes=True),
                "layer_nec": histogram(c.off[span_nec], self.tau_layer, "layer_nec", lower_passes=False),
            }
            prompts = []
            for p, nec, only, off in c.prompts:
                text, cut, target, cont = texts.get(p, ("", False, "", ""))
                rec: dict[str, Any] = {"id": f"p{p}", "t": text, "x": target}
                if cut:
                    rec["c"] = 1
                if cont:
                    rec["f"] = cont
                rec.update(n=_r3(nec), s=_r3(only), l=_r3(off), b=[], a=[], o=[])
                prompts.append(rec)
            example = None
            if prompts:
                example = {"prompt": prompts[0]["t"], "cut": "c" in prompts[0], "next": prompts[0]["x"]}
            gammas = [c.gamma] if c.gamma is not None else []
            entries.append(
                {
                    "id": cid,
                    "name": name,
                    "class": cls,
                    "gamma": c.gamma,
                    "curated": None,
                    "n_neurons": in_span,
                    "n_layers": len(span_layers),
                    "layer_min": span_layers[0],
                    "layer_max": span_layers[-1],
                    "n_prompts": c.main[2],
                    "main_span": {"layers": span_layers, "n_prompts": c.main[2]},
                    "suff_med": tests["suff"]["median"],
                    "nec_med": tests["nec"]["median"],
                    "total": total,
                    "example": example,
                    "gammas": gammas,
                }
            )
            wb = c.whole_best
            details.append(
                {
                    "id": cid,
                    "name": name,
                    "class": cls,
                    "description": description,
                    "taxonomy": taxonomy,
                    "n_prompts": c.main[2],
                    "n_neurons": in_span,
                    "n_layers": len(span_layers),
                    "total": total,
                    "gamma": c.gamma,
                    "curated": None,
                    "family": {
                        "canonical_gamma": c.gamma,
                        "members": [
                            {
                                "gamma": c.gamma,
                                "id": cid,
                                "n_neurons": len(c.members),
                                "n_prompts": c.total_prompts,
                            }
                        ],
                    },
                    "neurons": [{"layer": layer, "idx": idx} for layer, idx in neurons],
                    "always_on": always_on,
                    "member_key": member_key(neurons),
                    "main_span": {
                        "key": key(c.main),
                        "layers": span_layers,
                        "n_prompts": c.main[2],
                        "n_prompts_whole": c.main[4],
                        "n_tested": c.main[3],
                        "median_nec": _median(c.nec),
                        "median_suff": _median(c.only),
                        "median_layer_nec": _median(c.off),
                        "whole_best": {"key": key(wb), "n_prompts_whole": wb[4], "n_prompts": wb[2]},
                    },
                    "n_spans_evaluated": len(c.cells),
                    "tests": tests,
                    "coverage": [
                        {
                            "gamma": c.gamma,
                            "id": cid,
                            "layers": layers,
                            "n_neurons": len(c.members),
                            "cells": c.cells,
                        }
                    ],
                    "format": "compact-v2",
                    "topk": 0,
                    "tokens": [],
                    "prompts": prompts,
                }
            )
            if c.n_main_rows != c.main[2]:
                self.notes.append(
                    f"community {cid}: the span-local table counts {c.main[2]} prompts on the main span, the "
                    f"certified rows {c.n_main_rows}"
                )
        return entries, details

    def classes(self, entries: Sequence[dict[str, Any]]) -> list[dict[str, str]]:
        used = {e["class"] for e in entries}
        out = [{"id": cid, "name": name} for cid, name in KNOWN_CLASSES if cid in used]
        known = {cid for cid, _ in KNOWN_CLASSES}
        out += [{"id": cid, "name": cid} for cid in sorted(used - known - {UNLABELLED})]
        if UNLABELLED in used:
            out.append({"id": UNLABELLED, "name": UNLABELLED_NAME})
        return out

    def caps(self) -> tuple[str, dict[str, int] | None]:
        meta = self.assign_meta if isinstance(self.assign_meta, dict) else None
        cap, capped = (meta or {}).get("cap"), (meta or {}).get("capped_candidates")
        if isinstance(cap, int) and isinstance(capped, int) and not isinstance(cap, bool):
            note = (
                f"{CAPS_NOTE} This run tested at most {cap:,} prompts per community of up to 64 neurons; "
                f"{capped:,} of the {len(self.cands):,} communities of the dictionary reached their cap."
            )
            return note, {"cap": cap, "capped_communities": capped}
        return CAPS_NOTE, None


def build(
    world: str | os.PathLike[str],
    out: str | os.PathLike[str],
    *,
    spanlocal: str | os.PathLike[str] | None = None,
    name: str | None = None,
    tokenizer: str | os.PathLike[str] | None = None,
    decoder: Decoder | None = None,
    dataset_root: str | os.PathLike[str] | None = None,
    geometry: str | None = None,
    min_prompts: int = DEFAULT_MIN_PROMPTS,
    gammas: Sequence[int | float] | None = DEFAULT_GAMMAS,
    max_prompts: int = DEFAULT_MAX_PROMPTS,
    continuation: int = DEFAULT_CONTINUATION,
    labels: str | os.PathLike[str] | None = None,
    force: bool = False,
    progress: Progress | None = None,
    tau_layer: float = DEFAULT_TAU_LAYER,
) -> BuildResult:
    """Compile the world ``world`` (and its span-local world) into the local release ``out``.

    ``gammas`` keeps the communities found at these resolutions (None: all); each community's gamma is the
    smallest of them it was found at.  ``tau_layer`` is the layer-necessity threshold the run used (the
    pipeline's TAU_LAYER, 0.7, unless it was changed; a world does not record it): it sets the pass
    fraction of the layer-necessity test in the detail files and ``thresholds.tau_layer`` of the release.
    ``tokenizer`` (a ``tokenizer.json`` or a directory holding one) or
    ``decoder`` turns the prompts into text; without either they show token ids.  ``out`` must be empty or
    missing, or (with ``force``) a local release, which is replaced once the new one is complete.
    ``progress(stage, done, total)`` is called while the rows are read.  Raises :class:`BuildError`.
    """
    started = time.monotonic()
    # Absolute first: the span-local world, the staging directory and the name are derived from these
    # (``--world .`` or ``--out .`` has no name of its own).
    world_p = _absolute(world)
    span_p = _absolute(spanlocal) if spanlocal else world_p.with_name(world_p.name + "_spanlocal")
    out_p = _absolute(out)
    release_name = name if name is not None else default_name(world_p)
    if not NAME_RE.fullmatch(release_name):
        raise BuildError(
            f"--name {release_name!r}: letters, digits, '_' and '-' (up to 64, starting with a letter or digit)"
        )
    if not isinstance(min_prompts, int) or min_prompts < 1:
        raise BuildError("--min-prompts must be at least 1")
    if not isinstance(max_prompts, int) or not 1 <= max_prompts <= 10_000:
        raise BuildError("--max-prompts must lie between 1 and 10,000")
    if not isinstance(continuation, int) or not 0 <= continuation <= 64:
        raise BuildError("--continuation must lie between 0 and 64 tokens")
    if (
        isinstance(tau_layer, bool)
        or not isinstance(tau_layer, (int, float))
        or not math.isfinite(tau_layer)
        or tau_layer <= 0
    ):
        raise BuildError(
            f"--tau-layer must be a positive number (the run's layer-necessity threshold, default "
            f"{DEFAULT_TAU_LAYER:g}), not {tau_layer!r}"
        )
    if tokenizer is not None and decoder is not None:
        raise BuildError("give a tokenizer or a decoder, not both")
    gamma_filter = None if gammas is None else sorted({g for g in map(as_gamma, gammas) if g is not None})
    _required(world_p, span_p)
    _check_out(
        out_p,
        force,
        [
            ("the world it is built from", world_p),
            ("the span-local world", span_p),
            ("the --labels file", Path(labels).expanduser() if labels is not None else None),
            ("the --tokenizer", Path(tokenizer).expanduser() if tokenizer is not None else None),
            ("the --dataset-root", Path(dataset_root).expanduser() if dataset_root else None),
        ],
    )
    label_map = read_labels(labels) if labels is not None else None
    if tokenizer is not None:
        decoder = load_tokenizer(tokenizer)

    b = _Builder(
        world_p,
        span_p,
        name=release_name,
        geometry=geometry,
        dataset_root=Path(dataset_root).expanduser() if dataset_root else None,
        decoder=decoder,
        min_prompts=min_prompts,
        gammas=gamma_filter,
        max_prompts=max_prompts,
        continuation=continuation,
        labels=label_map,
        progress=progress,
        tau_layer=tau_layer,
    )
    b.read_inputs()
    chosen = b.select()
    with Npz(world_p / "dedup_kept.npz") as kept, Npz(world_p / "manifest.npz") as manifest:
        n_kept = kept.length("kept")
        drop = world_p / "dedup_drop.npz"
        n_drop = 0
        if drop.is_file():
            with Npz(drop) as dz:
                n_drop = len(np.unique(dz.read("drop"))) if "drop" in dz else 0
        b.pass_tested(chosen)
        stats = b.pass_certified(chosen, n_kept)
        texts = b.texts(chosen, kept, manifest)
    entries, details = b.records(chosen, texts)
    n_live = max(n_kept - n_drop, 0)
    caps, assign_cap = b.caps()
    geo = b.geometry
    index = {
        "model": model_description(b.meta, geo.n_layers, geo.d_mlp),
        "stats": {
            "communities": len(entries),
            "prompts_explained": stats["prompts_explained"],
            "coverage_any": round(100 * stats["prompts_explained"] / n_live, 1) if n_live else None,
            "coverage_4": None,
            "coverage_12": None,
            "gammas": sorted({c.gamma for c in chosen if c.gamma is not None}),
            "per_gamma": stats["per_gamma"],
        },
        "classes": b.classes(entries),
        "communities": entries,
    }
    manifest_doc = {
        "format": LOCAL_FORMAT,
        "name": release_name,
        "release_id": f"local-{release_name}",
        "built_at": _built_at(),
        "builder": f"nc_interface {__version__}",
        "model": index["model"],
        "geometry": {"n_layers": geo.n_layers, "d_mlp": geo.d_mlp},
        "hubs": [{"layer": layer, "idx": idx} for layer, idx in geo.hubs],
        "thresholds": {"tau_nec": b.tau_nec, "tau_suff": b.tau_suff, "tau_layer": b.tau_layer},
        "decoded": decoder is not None,
        "communities": len(entries),
        "candidates": len(b.cands),
        "filters": {
            "min_prompts": min_prompts,
            "gammas": gamma_filter,
            "max_prompts": max_prompts,
            "continuation": continuation,
        },
        "labelled": sum(1 for e in entries if e["class"] != UNLABELLED),
        "assign_cap": assign_cap,
        "caps": caps,
        "stats_note": STATS_NOTE.format(n_live=n_live),
    }
    stamp = _build_stamp(index, details, manifest_doc)
    index["build"] = manifest_doc["build"] = stamp
    for detail in details:
        detail["build"] = stamp
    _write_release(out_p, index, details, manifest_doc, progress, force=force)
    return BuildResult(
        out=out_p,
        name=release_name,
        release_id=manifest_doc["release_id"],
        communities=len(entries),
        candidates=len(b.cands),
        decoded=decoder is not None,
        labelled=manifest_doc["labelled"],
        prompts_explained=stats["prompts_explained"],
        gammas=index["stats"]["gammas"],
        geometry=(geo.n_layers, geo.d_mlp),
        caps=caps,
        dataset=b.dataset,
        notes=b.notes,
        seconds=time.monotonic() - started,
    )


def _absolute(path: str | os.PathLike[str]) -> Path:
    """``path`` with ``~`` expanded, made absolute without resolving links (``.`` and ``..`` are taken out)."""
    return Path(os.path.abspath(Path(path).expanduser()))


def _write_release(
    out: Path,
    index: dict[str, Any],
    details: Sequence[dict[str, Any]],
    manifest: dict[str, Any],
    progress: Progress | None,
    *,
    force: bool = False,
) -> None:
    """Write next to ``out``, check the result, then move it into place (replacing a previous release).

    Should ``out`` have changed meanwhile so that the release may not replace what it holds (see
    :func:`_swap_problem`), the release stays whole next to ``out`` (``<out>.built-<pid>``) and the error
    names it: a long build need not run again.
    """
    out.parent.mkdir(parents=True, exist_ok=True)
    staging = out.parent / f".{out.name}.building-{os.getpid()}"
    if staging.exists():
        shutil.rmtree(staging)
    try:
        (staging / "communities").mkdir(parents=True)
        stage = "writing"
        for i, d in enumerate(details, start=1):
            (staging / "communities" / f"{d['id']}.json").write_bytes(_dump(d))
            if progress is not None and (i % 64 == 0 or i == len(details)):
                progress(stage, i, len(details))
        (staging / "index.json").write_bytes(_dump(index))
        (staging / MANIFEST_FILE).write_bytes(
            json.dumps(manifest, ensure_ascii=False, indent=1).encode("utf-8")
        )
        report = check_release(staging)
        if not report["ok"]:
            raise BuildError(
                "the release that was built does not pass its check: " + "; ".join(report["problems"][:5])
            )
        # Checked again: a file saved into --out while the build ran would go with the previous release, and a
        # release another build wrote there needs --force as it would have at the start.
        problem = _swap_problem(out, force)
    except BaseException:
        with contextlib.suppress(OSError):
            shutil.rmtree(staging)
        raise
    if problem is not None:
        try:
            kept = _keep_aside(staging, out)
        except OSError:
            with contextlib.suppress(OSError):
                shutil.rmtree(staging)
            raise BuildError(f"{problem}; then build again") from None
        # The steps in full: `mv KEPT/* OUT/` would fail on communities/ and leave a release of two builds.
        raise BuildError(
            f"{problem}; the release that was built is kept, checked and whole, in {kept}: serve it from there "
            f"({serve_command(kept)}), or put it into --out yourself: remove the previous release "
            f"from --out ({MANIFEST_FILE} first, then index.json and communities/), then move communities/ and "
            f"index.json from {kept} into --out, and {MANIFEST_FILE} last; or build again",
            kept=kept,
        )
    try:
        if out.exists():
            _move_into(staging, out)
            staging.rmdir()
        else:
            os.rename(staging, out)
    except BaseException:
        with contextlib.suppress(OSError):
            shutil.rmtree(staging)
        raise


def _move_into(staging: Path, out: Path) -> None:
    """Move the release in ``staging`` into the directory ``out``, which stays the same directory.

    ``out`` may be a shell's working directory (``--out .``): replacing the directory itself would leave
    that shell in a deleted one.  What ``out`` holds (a previous release and nothing else, see
    :func:`_check_out`) moves aside first and comes back if the move fails.  The manifest leaves first and
    arrives last, so a directory with a manifest holds a whole release.
    """
    old = out.parent / f".{out.name}.old-{os.getpid()}"
    if old.exists():
        shutil.rmtree(old)
    old.mkdir()
    previous = sorted((p.name for p in out.iterdir()), key=lambda n: n != MANIFEST_FILE)
    incoming = sorted((p.name for p in staging.iterdir()), key=lambda n: n == MANIFEST_FILE)
    moved_out: list[str] = []
    moved_in: list[str] = []
    try:
        for entry in previous:
            os.rename(out / entry, old / entry)
            moved_out.append(entry)
        for entry in incoming:
            os.rename(staging / entry, out / entry)
            moved_in.append(entry)
    except BaseException:
        for entry in reversed(moved_in):
            os.rename(out / entry, staging / entry)
        for entry in reversed(moved_out):  # the previous release stays where it was
            os.rename(old / entry, out / entry)
        with contextlib.suppress(OSError):
            old.rmdir()
        raise
    shutil.rmtree(old, ignore_errors=True)


__all__ = [
    "BuildError",
    "BuildResult",
    "Decoder",
    "Geometry",
    "Npz",
    "TokenStore",
    "build",
    "d_mlp_bounds",
    "default_name",
    "gammas_of",
    "histogram",
    "load_tokenizer",
    "member_key",
    "model_description",
    "parse_gammas",
    "parse_geometry",
    "read_labels",
    "resolve_dataset",
    "resolve_geometry",
]
