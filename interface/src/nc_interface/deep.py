"""What the mirrored detail files add to the index: texts, neurons and prompts.

``index.json`` alone cannot answer "which communities contain neuron L5:1234?"
or "which communities share neurons with this one?" - that needs the neuron
lists of the detail files.  :class:`DeepIndex` reads every mirrored detail file
once, keeps a compact summary of it (description, taxonomy, neurons, family,
predicted tokens) and saves that summary next to the mirror, so the next start
does not have to parse two thousand files again.  Prompt texts are only loaded
when a search asks for them (``in:prompts``).

The summary is checked against the files on disk (see :meth:`Store.present_files`):
a detail file that was replaced (different checksum) is read again, one that
disappeared or was cut short is dropped, and one the manifest does not know
(a copied data directory) is found and read.
"""

from __future__ import annotations

import contextlib
import gzip
import io
import json
import os
import threading
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .upstream import CommunitySource, FileInfo, community_path, parse_json

PREFIX = "communities/"
_CACHE_VERSION = 2


@dataclass
class DeepEntry:
    cid: str
    sha: str = ""
    description: str = ""
    taxonomy: str = ""
    #: Tokens the model predicts on the community's prompts (targets and top predictions), unique.
    tokens: str = ""
    neurons: list[tuple[int, int]] = field(default_factory=list)
    always_on: list[tuple[int, int]] = field(default_factory=list)
    family: list[str] = field(default_factory=list)

    def to_json(self) -> dict[str, Any]:
        return {
            "sha": self.sha,
            "d": self.description,
            "t": self.taxonomy,
            "k": self.tokens,
            "n": self.neurons,
            "h": self.always_on,
            "f": self.family,
        }

    @classmethod
    def from_json(cls, cid: str, raw: dict[str, Any]) -> DeepEntry:
        return cls(
            cid=cid,
            sha=str(raw.get("sha") or ""),
            description=str(raw.get("d") or ""),
            taxonomy=str(raw.get("t") or ""),
            tokens=str(raw.get("k") or ""),
            neurons=[(int(a), int(b)) for a, b in raw.get("n") or []],
            always_on=[(int(a), int(b)) for a, b in raw.get("h") or []],
            family=[str(x) for x in raw.get("f") or []],
        )


def _list(value: Any) -> list[Any]:
    """``value`` if it is a list, else an empty one: the files come from upstream and are not trusted."""
    return value if isinstance(value, list) else []


def entry_from_detail(cid: str, raw: dict[str, Any], sha: str = "") -> DeepEntry:
    """The compact summary of one decoded-from-JSON detail file (parts of the wrong type are left out)."""
    tax = raw.get("taxonomy") if isinstance(raw.get("taxonomy"), dict) else {}
    tax_text = " · ".join(str(tax[k]) for k in ("level1", "primary", "secondary", "function") if tax.get(k))
    tokens_table = [str(t) for t in _list(raw.get("tokens"))]
    seen: dict[str, None] = {}
    for p in _list(raw.get("prompts")):
        if not isinstance(p, dict):
            continue
        target = p.get("x")
        if isinstance(target, str) and target.strip():
            seen.setdefault(target.strip(), None)
        for key in ("b", "a", "o"):
            for pair in _list(p.get(key))[:1]:
                if (
                    isinstance(pair, (list, tuple))
                    and pair
                    and isinstance(pair[0], int)
                    and 0 <= pair[0] < len(tokens_table)
                ):
                    tok = tokens_table[pair[0]].strip()
                    if tok:
                        seen.setdefault(tok, None)
    fam = raw.get("family") if isinstance(raw.get("family"), dict) else {}
    return DeepEntry(
        cid=cid,
        sha=sha,
        description=str(raw.get("description") or ""),
        taxonomy=tax_text,
        tokens=" ".join(list(seen)[:200]),
        neurons=_pairs(raw.get("neurons")),
        always_on=_pairs(raw.get("always_on")),
        family=[
            str(m.get("id"))
            for m in _list(fam.get("members"))
            if isinstance(m, dict) and m.get("id") is not None
        ],
    )


def prompts_from_detail(raw: dict[str, Any]) -> list[tuple[str, str]]:
    """``(prompt id, context + predicted token + continuation)`` of every prompt of a detail file."""
    out = []
    for p in _list(raw.get("prompts")):
        if isinstance(p, dict):
            text = f"{p.get('t') or ''}{p.get('f') or p.get('x') or ''}"
            out.append((str(p.get("id") or ""), text))
    return out


def _is_detail_path(cid: str, relpath: str) -> bool:
    """``relpath`` is the detail file of a community id (and not some other file below ``communities/``)."""
    try:
        return community_path(cid) == relpath
    except ValueError:
        return False


def _pairs(raw: Any) -> list[tuple[int, int]]:
    """``(layer, index)`` pairs of a neuron list; entries that are no such pair are left out."""
    out = []
    for n in _list(raw):
        try:
            if isinstance(n, dict):
                out.append((int(n["layer"]), int(n["idx"])))
            elif isinstance(n, (list, tuple)) and len(n) == 2:
                out.append((int(n[0]), int(n[1])))
        except (KeyError, TypeError, ValueError, OverflowError):  # OverflowError: Infinity
            continue
    return out


class DeepIndex:
    """Compact summaries of all mirrored detail files of one release, plus a neuron -> communities map."""

    def __init__(self, source: CommunitySource):
        self.source = source
        self._entries: dict[str, DeepEntry] = {}
        self._by_neuron: dict[tuple[int, int], set[str]] = {}
        self._hubs: set[tuple[int, int]] = set()
        self._prompts: dict[str, list[tuple[str, str]]] = {}
        self._prompts_loaded = False
        self._lock = threading.RLock()
        self._loaded = False
        self._dirty = False

    # ------------------------------------------------------------------ persistence

    @property
    def cache_file(self) -> Path:
        return self.source.store.root / "deep-index.json.gz"

    def _read_cache(self) -> dict[str, DeepEntry]:
        """The saved summaries.  A cache that cannot be read for any reason (missing, cut off, damaged
        compressed data, another version or shape) counts as no cache: everything is read from the mirror
        again and the next save replaces it."""
        try:
            with gzip.open(self.cache_file, "rt", encoding="utf-8") as fh:
                raw = json.load(fh)
        except Exception:  # noqa: BLE001 - zlib.error, RecursionError, ...: never let a cache break the index
            return {}
        if (
            not isinstance(raw, dict)
            or raw.get("version") != _CACHE_VERSION
            or not isinstance(raw.get("entries"), dict)
        ):
            return {}
        out = {}
        for cid, e in raw["entries"].items():
            if isinstance(e, dict):
                with contextlib.suppress(Exception):  # an odd entry is read from its detail file instead
                    out[str(cid)] = DeepEntry.from_json(str(cid), e)
        return out

    def save(self) -> None:
        """Write the summaries next to the mirror, atomically and durably; errors are ignored (a cache)."""
        with self._lock:
            if not self._dirty:
                return
            data = {
                "version": _CACHE_VERSION,
                "entries": {cid: e.to_json() for cid, e in self._entries.items()},
            }
            self._dirty = False
        path = self.cache_file
        tmp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
        try:
            with open(tmp, "wb") as fh:
                with (
                    gzip.GzipFile(fileobj=fh, mode="wb", compresslevel=6, mtime=0) as gz,
                    io.TextIOWrapper(gz, encoding="utf-8") as text,
                ):
                    json.dump(data, text, separators=(",", ":"))
                # on disk before the rename: a power cut must not leave an empty or cut-off cache behind
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp, path)
        except BaseException as exc:
            with contextlib.suppress(OSError):
                tmp.unlink()
            with self._lock:
                self._dirty = True  # not saved: the next save tries again
            if not isinstance(exc, Exception):
                raise

    # ------------------------------------------------------------------ building

    def load(self, force: bool = False) -> None:
        """Bring the summaries in line with the mirror (reads only files that are new or changed).

        Which detail files are there comes from the disk, not from the manifest alone: files that
        are gone or cut short are dropped (a cut one is recorded as damaged), and files the manifest
        does not know are adopted, checked when read, and indexed.
        """
        with self._lock:
            if self._loaded and not force:
                return
            cached = self._read_cache() if not self._entries else dict(self._entries)
            files: dict[str, FileInfo] = {}
            for info in self.source.store.present_files(PREFIX):
                cid = info.relpath[len(PREFIX) : -len(".json")]
                if _is_detail_path(cid, info.relpath):
                    files[cid] = info
            entries: dict[str, DeepEntry] = {}
            changed = False
            for cid, info in files.items():
                old = cached.get(cid)
                if old is not None and old.sha and old.sha == info.sha256:
                    entries[cid] = old
                    continue
                raw = self._read_detail(cid)
                if raw is None:
                    continue
                sha = self.source.store.info(PREFIX + cid + ".json").sha256 or info.sha256
                try:
                    entries[cid] = entry_from_detail(cid, raw, sha)
                except Exception:  # noqa: BLE001 - one odd file must not stop the index of all the others
                    continue
                if self._prompts_loaded:  # files mirrored after the prompt texts were read
                    self._prompts[cid] = prompts_from_detail(raw)
                changed = True
            if set(cached) - set(entries):
                changed = True
            self._entries = entries
            self._prompts = {cid: texts for cid, texts in self._prompts.items() if cid in entries}
            self._rebuild_neurons()
            self._loaded = True
            self._dirty = self._dirty or changed
        self.save()

    def _read_detail(self, cid: str) -> dict[str, Any] | None:
        try:
            raw = self.source.get_json(PREFIX + cid + ".json", remote=False)
        except Exception:  # noqa: BLE001 - a damaged file must not stop the index; it is fetched again later
            return None
        return raw if isinstance(raw, dict) else None

    def _rebuild_neurons(self) -> None:
        by: dict[tuple[int, int], set[str]] = {}
        hubs: set[tuple[int, int]] = set()
        for cid, e in self._entries.items():
            for n in e.neurons:
                by.setdefault(n, set()).add(cid)
            hubs.update(e.always_on)
        self._by_neuron = by
        self._hubs = hubs

    def add(self, cid: str, raw: dict[str, Any]) -> DeepEntry:
        """Take in a detail file that was just fetched (or read) by the service."""
        with self._lock:
            self.load()
            sha = self.source.store.info(PREFIX + cid + ".json").sha256
            entry = entry_from_detail(cid, raw, sha)
            old = self._entries.get(cid)
            if old is not None:
                for n in old.neurons:
                    self._by_neuron.get(n, set()).discard(cid)
            self._entries[cid] = entry
            for n in entry.neurons:
                self._by_neuron.setdefault(n, set()).add(cid)
            self._hubs.update(entry.always_on)
            if self._prompts_loaded:
                self._prompts[cid] = prompts_from_detail(raw)
            self._dirty = True
            return entry

    def load_prompts(self) -> None:
        """Read the prompt texts of every mirrored community (once; kept in memory)."""
        with self._lock:
            self.load()
            if self._prompts_loaded:
                return
            for cid in list(self._entries):
                raw = self._read_detail(cid)
                if raw is not None:
                    self._prompts[cid] = prompts_from_detail(raw)
            self._prompts_loaded = True

    # ------------------------------------------------------------------ queries

    def __len__(self) -> int:
        self.load()
        return len(self._entries)

    def ids(self) -> set[str]:
        self.load()
        return set(self._entries)

    def entries(self) -> dict[str, DeepEntry]:
        """The summaries by community id (a copy of the mapping; an entry read again is a new object)."""
        with self._lock:
            self.load()
            return dict(self._entries)

    def entry(self, cid: str) -> DeepEntry | None:
        self.load()
        return self._entries.get(cid)

    def prompts(self, cid: str) -> list[tuple[str, str]]:
        return self._prompts.get(cid, [])

    @property
    def loaded(self) -> bool:
        """The summaries are in line with the mirror (:meth:`load` ran to its end)."""
        return self._loaded

    @property
    def prompts_loaded(self) -> bool:
        return self._prompts_loaded

    # The neuron map and the hub set change in place when a detail file is taken in (add), so whatever
    # iterates them does so under the lock.

    def members(self, layer: int, index: int) -> set[str]:
        """Ids of the mirrored communities that contain neuron ``layer``/``index``."""
        self.load()
        with self._lock:
            return set(self._by_neuron.get((int(layer), int(index)), ()))

    def is_hub(self, layer: int, index: int) -> bool:
        self.load()
        with self._lock:
            return (int(layer), int(index)) in self._hubs

    def hubs(self) -> list[tuple[int, int]]:
        self.load()
        with self._lock:
            return sorted(self._hubs)

    def neurons_of(self, cid: str) -> set[tuple[int, int]]:
        e = self.entry(cid)
        return set(e.neurons) if e else set()

    def overlaps(self, cid: str) -> list[tuple[str, int]]:
        """Other mirrored communities sharing neurons with ``cid``: ``(id, shared count)``, most shared first."""
        mine = self.neurons_of(cid)
        counts: dict[str, int] = {}
        with self._lock:
            for n in mine:
                for other in self._by_neuron.get(n, ()):
                    if other != cid:
                        counts[other] = counts.get(other, 0) + 1
        return sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))

    def neuron_stats(self) -> dict[str, Any]:
        self.load()
        with self._lock:
            shared = sum(1 for s in self._by_neuron.values() if len(s) > 1)
            return {
                "communities_indexed": len(self._entries),
                "distinct_neurons": len(self._by_neuron),
                "neurons_in_several_communities": shared,
                "always_on_hubs": len(self._hubs),
            }


def read_details(source: CommunitySource, cids: Iterable[str]) -> dict[str, dict[str, Any]]:
    """Raw detail files of the given mirrored communities (missing ones are left out)."""
    out = {}
    for cid in cids:
        with contextlib.suppress(Exception):
            raw = source.get_json(PREFIX + cid + ".json", remote=False)
            if isinstance(raw, dict):
                out[cid] = raw
    return out


__all__ = ["DeepEntry", "DeepIndex", "entry_from_detail", "parse_json", "prompts_from_detail", "read_details"]
