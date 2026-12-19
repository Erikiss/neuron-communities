"""All communities of one release, from ``index.json``.

The index is small (about 1.8 MB, 380 kB on the wire) and holds everything a list
needs: name, class, size, span, medians and one example per community.  It is
fetched once per release and kept in the local store like every other file; a
local release (:mod:`nc_interface.local`) reads it from its directory.
"""

from __future__ import annotations

import re
import threading
from collections import Counter
from collections.abc import Iterable, Iterator
from typing import Any
from urllib.parse import unquote

from .models import CLASS_COLORS, UNLABELLED, ClassInfo, CommunitySummary, as_gamma
from .upstream import CommunitiesError, CommunitySource, UpstreamError

#: ``228121``, ``#228121``, ``c/228121``, ``#c/228121`` or an explorer link ``…/neuron-communities#c/228121``.
_REF = re.compile(r"^(?:.*#)?(?:c/)?#?(?P<cid>[A-Za-z0-9][A-Za-z0-9_-]{0,63})$")


class NotFound(KeyError):
    """No community (or neuron, job, …) of that name."""

    def __init__(self, what: str):
        super().__init__(what)
        self.what = what

    def __str__(self) -> str:
        return self.what


def community_ref(ref: str) -> str:
    """The bare community id of a reference (does not check that it exists)."""
    text = unquote(str(ref or "")).strip()
    m = _REF.match(text)
    if not m:
        raise ValueError(f"not a community id: {ref!r} (expected e.g. 228121 or #c/228121)")
    return m.group("cid")


class Catalog:
    """The parsed ``index.json`` of one release."""

    def __init__(
        self,
        *,
        model: str,
        stats: dict[str, Any],
        classes: list[ClassInfo],
        communities: list[CommunitySummary],
        release_url: str | None = "",
        release_id: str = "",
        skipped: int = 0,
        explorer_links: bool = True,
    ):
        self.model = model
        self.stats = stats
        self.classes = classes
        self.communities = communities
        #: ``None`` for a local release: no filesystem path leaves the server.
        self.release_url = release_url
        self.release_id = release_id
        #: Whether the communities have pages in Goodfire's explorer (``False`` for a local release).
        self.explorer_links = explorer_links
        #: Entries of the index that could not be read (no id, or values of the wrong type) and were left out.
        self.skipped = skipped
        self._by_id = {c.id: c for c in communities}
        self.class_names = {c.id: c.name for c in classes}

    # ------------------------------------------------------------------ construction

    @classmethod
    def from_index(
        cls,
        raw: Any,
        *,
        release_url: str | None = "",
        release_id: str = "",
        explorer_links: bool = True,
    ) -> Catalog:
        """The catalog of a decoded ``index.json``.

        The file comes from upstream and is not trusted: an entry with values of the wrong type
        is left out (and counted in :attr:`skipped`) instead of failing the whole release.
        Without ``explorer_links`` (a local release) the summaries have no explorer ``url`` (``None``).
        """
        if not isinstance(raw, dict) or not isinstance(raw.get("communities"), list):
            raise UpstreamError("index.json has an unexpected shape (no 'communities' list)")
        class_names: dict[str, str] = {}
        listed_classes = raw.get("classes")
        for c in listed_classes if isinstance(listed_classes, list) else []:
            if isinstance(c, dict) and c.get("id") is not None:
                class_names[str(c["id"])] = str(c.get("name") or c["id"])
        communities: list[CommunitySummary] = []
        seen: set[str] = set()
        skipped = 0
        for entry in raw["communities"]:
            if not isinstance(entry, dict) or entry.get("id") is None:
                skipped += 1
                continue
            try:
                summary = CommunitySummary.from_index(entry, class_names, explorer=explorer_links)
            except (ValueError, TypeError, AttributeError, KeyError, IndexError, OverflowError):
                skipped += 1  # e.g. layers ["L1"]: this entry cannot be shown, the others can
                continue
            if summary.id in seen:  # never two entries under one id
                continue
            seen.add(summary.id)
            communities.append(summary)
        counts = Counter(c.class_id for c in communities)
        # Classes the index lists, in its order, then any class only the communities name.
        order = list(class_names) + sorted(set(counts) - set(class_names))
        classes = [
            ClassInfo(
                id=k,
                name=class_names.get(k, k),
                color=CLASS_COLORS.get(k, CLASS_COLORS["other"]),
                count=counts.get(k, 0),
            )
            for k in order
        ]
        stats = raw.get("stats") if isinstance(raw.get("stats"), dict) else {}
        return cls(
            model=str(raw.get("model") or "Llama-3.1-8B"),
            stats=stats,
            classes=classes,
            communities=communities,
            release_url=release_url,
            release_id=release_id,
            skipped=skipped,
            explorer_links=explorer_links,
        )

    @classmethod
    def load(cls, source: CommunitySource, *, remote: bool | None = True, refresh: bool = False) -> Catalog:
        """The catalog of a source: Goodfire's release (:class:`CommunitySource`) or a local one."""
        raw = source.get_index("index", remote=remote, refresh=refresh)
        if raw is None:
            raise UpstreamError(f"the release {source.release_url or source.release_id} has no index.json")
        return cls.from_index(
            raw,
            release_url=source.release_url,
            release_id=source.release_id,
            explorer_links=getattr(source, "explorer_links", True),
        )

    # ------------------------------------------------------------------ access

    def __len__(self) -> int:
        return len(self.communities)

    def __iter__(self) -> Iterator[CommunitySummary]:
        return iter(self.communities)

    def __contains__(self, cid: object) -> bool:
        return isinstance(cid, str) and cid in self._by_id

    def get(self, cid: str) -> CommunitySummary | None:
        return self._by_id.get(cid)

    def resolve(self, ref: str) -> str:
        """The id of an existing community, from any accepted spelling of a reference."""
        cid = community_ref(ref)
        if cid not in self._by_id:
            raise NotFound(f"no community {cid!r} in this release")
        return cid

    def resolve_many(self, refs: Iterable[str]) -> tuple[list[str], list[str]]:
        """``(found ids in order without repeats, references that are unknown or malformed)``."""
        found: list[str] = []
        missing: list[str] = []
        seen: set[str] = set()
        for ref in refs:
            try:
                cid = self.resolve(ref)
            except (NotFound, ValueError):
                missing.append(str(ref))
                continue
            if cid not in seen:
                seen.add(cid)
                found.append(cid)
        return found, missing

    def class_id(self, value: str) -> str | None:
        """A class id from an id or a (case-insensitive) display name: ``calibration`` / ``Token suppression``."""
        v = value.strip().lower()
        for c in self.classes:
            if v in (c.id.lower(), c.name.lower()):
                return c.id
        aliases = {
            "suppression": "calibration",
            "token-suppression": "calibration",
            "phrases": "lexical",
            "common-phrases": "lexical",
            "computation": "retrieval",
            "grammatik": "grammar",
            "thema": "topic",
            "themen": "topic",
            "formatierung": "formatting",
            "unterdrückung": "calibration",
            "abruf": "retrieval",
            "phrasen": "lexical",
            # communities of a local release built without labels
            "unlabeled": UNLABELLED,
            "no-label": UNLABELLED,
            "nolabel": UNLABELLED,
            "ohne-label": UNLABELLED,
        }
        alias = aliases.get(v.replace(" ", "-"))
        return alias if alias and any(c.id == alias for c in self.classes) else None

    def gammas(self) -> list[int | float]:
        """The Leiden resolutions of the release: whole ones as ``int`` (64), fractional ones as ``float`` (0.5)."""
        listed = self.stats.get("gammas")
        found: set[int | float] = set()
        for g in listed if isinstance(listed, list) else []:
            number = as_gamma(g)
            if number is not None:  # upstream data: a value that is no number is left out
                found.add(number)
        return sorted(found or {c.gamma for c in self.communities if c.gamma is not None})

    def layer_range(self) -> tuple[int, int]:
        lows = [c.total.layer_min for c in self.communities if c.total.layer_min is not None]
        highs = [c.total.layer_max for c in self.communities if c.total.layer_max is not None]
        return (min(lows) if lows else 0, max(highs) if highs else 31)

    def info(self) -> dict[str, Any]:
        """Counts and the release's own statistics (coverage of held-out prompts etc.)."""
        sizes = sorted(c.n_neurons for c in self.communities)
        out = {
            "model": self.model,
            "release_url": self.release_url,
            "release_id": self.release_id,
            "communities": len(self.communities),
            "classes": [c.model_dump() for c in self.classes],
            "gammas": self.gammas(),
            "layers": list(self.layer_range()),
            "curated": sum(1 for c in self.communities if c.curated),
            "neurons_median": sizes[len(sizes) // 2] if sizes else None,
            "neurons_max": sizes[-1] if sizes else None,
            "stats": self.stats,
        }
        if self.skipped:
            out["skipped_entries"] = self.skipped  # unreadable entries of index.json, left out above
        return out


class CatalogHolder:
    """The catalog of the current release, loaded on first use and replaceable by :meth:`reload`."""

    def __init__(self, source: CommunitySource):
        self.source = source
        self._catalog: Catalog | None = None
        self._lock = threading.Lock()

    def get(self, *, remote: bool | None = True) -> Catalog:
        """The catalog, loaded on first use (``remote=False``: only from the local data, never downloaded)."""
        if self._catalog is None:
            with self._lock:
                if self._catalog is None:
                    self._catalog = Catalog.load(self.source, remote=remote)
        return self._catalog

    def loaded(self) -> bool:
        return self._catalog is not None

    def reload(self, refresh: bool = False) -> Catalog:
        with self._lock:
            try:
                self._catalog = Catalog.load(self.source, refresh=refresh)
            except CommunitiesError:
                if self._catalog is None:
                    raise
            return self._catalog
