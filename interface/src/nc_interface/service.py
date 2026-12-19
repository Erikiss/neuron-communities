"""The one facade the REST API, the MCP server, the command line, the notebook and the hive bridge share.

::

    from nc_interface import Communities

    with Communities() as nc:                      # settings from NC_* environment variables
        hits = nc.search(SearchQuery(q="plural class:grammar", limit=5))
        detail = nc.community("228121", max_prompts=5)
        nc.neuron("L2:1857")                       # communities that contain a neuron (mirrored details)

Everything here is synchronous and thread-safe.  Network access goes through
:class:`~nc_interface.upstream.CommunitySource` (polite, cached, resumable).  A process that serves
a local release (``NC_LOCAL_RELEASE`` / ``--local``) reads it through
:class:`~nc_interface.local.LocalSource` instead, which never makes a request; mirror jobs and plans
are refused for it (:data:`~nc_interface.local.LOCAL_MIRROR_REFUSAL`).
"""

from __future__ import annotations

import contextlib
import logging
import math
import random as _random
import re
import secrets
import threading
from collections import Counter
from collections.abc import Callable, Iterable, Iterator
from typing import Any, NamedTuple

from pydantic import BaseModel, ConfigDict, Field

from .catalog import Catalog, CatalogHolder, NotFound, community_ref
from .config import PAGE_URL, RESEARCH_URL, Settings
from .deep import DeepIndex, prompts_from_detail
from .glossary import glossary
from .local import LOCAL_MIRROR_REFUSAL, LocalSource
from .mirror import MirrorJob, MirrorJobs, MirrorPlan, MirrorReport, make_plan, run_plan
from .models import (
    TAU_LAYER,
    TAU_NEC,
    TAU_SUFF,
    UNLABELLED,
    CommunityDetail,
    CommunitySummary,
    NeuronRef,
    parse_neuron,
)
from .search import (
    Doc,
    ParsedQuery,
    RegexBudget,
    SearchHit,
    SearchIndex,
    SearchQuery,
    SearchResponse,
    _id_key,
    facets,
    filter_communities,
    fold,
    parse_query,
    random_order_note,
    sort_hits,
)
from .upstream import (
    ABSENT,
    STORAGE_TROUBLE,
    CommunitiesError,
    CommunitySource,
    FetchResult,
    Refused,
    UpstreamError,
)

__all__ = [
    "Communities",
    "open_source",
    "NotFound",
    "MirrorRequest",
    "NeuronReport",
    "OverlapReport",
    "SimilarHit",
    "CompareReport",
    "MirrorTooLarge",
]


# --------------------------------------------------------------------------- result models


class MirrorRequest(BaseModel):
    """Which communities to mirror: explicit ids, the hits of a search, or everything."""

    #: A misspelt field ({"all": true, "topp": 2}) is refused instead of silently widening the request.
    model_config = ConfigDict(extra="forbid")

    ids: list[str] | None = None
    query: str | None = Field(
        default=None, description="search query in the usual syntax; its hits are mirrored"
    )
    all: bool = False
    #: At most this many communities (of the query's hits, in ranking order).
    top: int | None = Field(default=None, ge=1)


class NeuronReport(BaseModel):
    neuron: NeuronRef
    #: The neuron is one of the always-on hub neurons (kept alive in every sufficiency test).
    always_on: bool = False
    communities: list[CommunitySummary] = Field(default_factory=list)
    #: How many communities' neuron lists were available (mirrored) for this answer.
    indexed: int = 0
    total: int = 0
    note: str | None = None


class Neighbour(BaseModel):
    community: CommunitySummary
    shared: int
    #: shared / union of the two neuron sets.
    jaccard: float
    #: shared / size of the smaller set: 1.0 = one community lies inside the other (e.g. the same
    #: behaviour found at another gamma).
    containment: float = 0.0
    shared_neurons: list[str] = Field(default_factory=list)


class OverlapReport(BaseModel):
    community: CommunitySummary
    n_neurons: int
    neighbours: list[Neighbour] = Field(default_factory=list)
    indexed: int = 0
    total: int = 0
    note: str | None = None


class SimilarHit(BaseModel):
    community: CommunitySummary
    score: float


class CompareReport(BaseModel):
    communities: list[CommunitySummary]
    #: Neurons that every compared community contains.
    shared_by_all: list[str] = Field(default_factory=list)
    #: Pairwise shared neuron counts and Jaccard overlap: ``[{a, b, shared, jaccard}]``.
    pairs: list[dict[str, Any]] = Field(default_factory=list)
    #: Layers covered by each community (from its neuron list).
    layers: dict[str, list[int]] = Field(default_factory=dict)
    #: References that name no community of this release.
    missing: list[str] = Field(default_factory=list)
    #: Communities of the release that could not be compared -> reason (e.g. no detail file in the release).
    unavailable: dict[str, str] = Field(default_factory=dict)
    note: str | None = None


class _Matched(NamedTuple):
    """Every hit of one search in its order, with what makes their snippets (:meth:`Communities._match`)."""

    query: SearchQuery
    parsed: ParsedQuery
    index: SearchIndex
    ordered: list[tuple[CommunitySummary, float | None, list[str]]]
    notes: list[str]
    with_prompts: bool
    #: The notes of ``notes`` that say which communities the hits could come from at all (neuron filters and
    #: prompt search see only those whose detail files are mirrored), whatever the order.
    coverage: list[str]


class Matching(NamedTuple):
    """Every community a query matches, in its order (:meth:`Communities.matching_parsed`)."""

    found: list[CommunitySummary]
    #: The query as parsed (its inline filters applied).
    query: SearchQuery
    #: What qualifies the list, as a search's ``notes`` do: neuron filters and prompt search that see only the
    #: communities whose detail files are mirrored, a seed that orders nothing, the seed drawn for sort:random.
    notes: list[str]


class BatchResult(NamedTuple):
    found: list[CommunityDetail]
    #: Ids that are not in this release.
    missing: list[str]
    #: Known ids whose detail file cannot be read (none in the release, not mirrored while offline,
    #: upstream unavailable, an unexpected shape) -> reason.
    unavailable: dict[str, str]


#: Reason given for a community of the index that upstream publishes no detail file for.
NO_DETAIL_FILE = "no detail file in the release"

_log = logging.getLogger("nc_interface")


def storage_trouble(exc: Exception, what: str) -> str:
    """Log an error of the operating system (with its path, for the operator) and return what a client
    learns about it: :data:`~nc_interface.upstream.STORAGE_TROUBLE`, which names no path."""
    _log.error("cannot read or write the data directory or local release (%s): %s", what, exc)
    return STORAGE_TROUBLE


#: (layers, MLP neurons per layer) of Llama-3.1-8B, the model of Goodfire's release (the glossary says so too).
GOODFIRE_GEOMETRY = (32, 14336)


class MirrorTooLarge(ValueError):
    """A mirror job would cover more communities than this server takes per job (NC_MAX_MIRROR_COMMUNITIES)."""


#: What parsing a file of the wrong shape raises (pydantic's ValidationError is a ValueError).
_SHAPE_ERRORS = (ValueError, TypeError, AttributeError, KeyError, IndexError, OverflowError)


def _shape_error(what: str, exc: Exception) -> UpstreamError:
    """Upstream data that is valid JSON but not of the published shape: upstream's fault (502), not the
    caller's."""
    errors = getattr(exc, "errors", None)
    reason = ""
    if callable(errors):  # pydantic: field and message, without echoing the (untrusted) value
        with contextlib.suppress(Exception):
            reason = "; ".join(
                f"{'.'.join(str(p) for p in err.get('loc', ()))}: {err.get('msg', '')}"
                for err in errors()[:3]
            )
    reason = reason or f"{type(exc).__name__}: {exc}"
    if len(reason) > 200:
        reason = reason[:199] + "…"
    return UpstreamError(f"{what} has an unexpected shape ({reason})")


# --------------------------------------------------------------------------- text similarity


_SIM_WORD = re.compile(r"[a-z][a-z0-9'-]{1,}")
_STOP = frozenset(
    [
        "the",
        "a",
        "an",
        "of",
        "to",
        "in",
        "and",
        "or",
        "for",
        "on",
        "at",
        "by",
        "with",
        "from",
        "as",
        "is",
        "are",
        "be",
        "that",
        "this",
        "it",
        "its",
        "into",
        "after",
        "before",
        "word",
        "words",
        "token",
        "tokens",
        "say",
        "says",
        "next",
    ]
)


def _sim_tokens(text: str) -> list[str]:
    return [w.strip("'-") for w in _SIM_WORD.findall(fold(text)) if w.strip("'-") not in _STOP]


class _TfIdf:
    """Sparse TF-IDF vectors (sublinear tf, smooth idf, unit length) of every community's texts."""

    def __init__(self, docs: dict[str, str]):
        tfs = {cid: Counter(_sim_tokens(text)) for cid, text in docs.items()}
        df: Counter[str] = Counter()
        for tf in tfs.values():
            df.update(tf.keys())
        n = max(1, len(tfs))
        self.idf = {w: math.log((1 + n) / (1 + c)) + 1.0 for w, c in df.items()}
        self.vectors = {cid: self._vector(tf) for cid, tf in tfs.items()}

    def _vector(self, tf: Counter[str]) -> dict[str, float]:
        v = {w: (1 + math.log(c)) * self.idf.get(w, 0.0) for w, c in tf.items() if self.idf.get(w)}
        norm = math.sqrt(sum(x * x for x in v.values())) or 1.0
        return {w: x / norm for w, x in v.items()}

    def query(self, text: str) -> dict[str, float]:
        return self._vector(Counter(_sim_tokens(text)))

    def rank(self, vec: dict[str, float], skip: str | None = None) -> list[tuple[str, float]]:
        scores = []
        for cid, other in self.vectors.items():
            if cid == skip:
                continue
            small, large = (vec, other) if len(vec) < len(other) else (other, vec)
            s = sum(x * large.get(w, 0.0) for w, x in small.items())
            if s > 0:
                scores.append((cid, s))
        scores.sort(key=lambda kv: (-kv[1], kv[0]))
        return scores


# --------------------------------------------------------------------------- the facade


def open_source(settings: Settings) -> CommunitySource | LocalSource:
    """The source a process serves: the local release of ``settings.local_release`` when one is set
    (:class:`~nc_interface.local.LocalSource`), else Goodfire's release."""
    if settings.local_release is not None:
        return LocalSource(settings)
    return CommunitySource(settings)


class Communities:
    """Read-only access to one release: Goodfire's neuron communities, or a local release."""

    def __init__(
        self, settings: Settings | None = None, *, source: CommunitySource | LocalSource | None = None
    ):
        self.settings = settings or (source.settings if source is not None else Settings.from_env())
        self.source = source or open_source(self.settings)
        self._holder = CatalogHolder(self.source)
        self._deep: DeepIndex | None = None
        self._search: SearchIndex | None = None
        self._search_catalog: Catalog | None = None  # the catalog the search index was made from
        #: Communities whose texts changed since the search index was made: the next search takes them
        #: in (:meth:`SearchIndex.updated`) instead of making the whole index anew.
        self._search_stale: set[str] = set()
        self._tfidf: _TfIdf | None = None
        self._tfidf_version = -1
        self._version = 0  # bumped whenever a detail file is added to the deep index
        self._mirrored: set[str] | None = None
        self._lock = threading.RLock()
        self._jobs: MirrorJobs | None = None

    # ------------------------------------------------------------------ lifecycle

    def close(self) -> None:
        self.stop_jobs()
        if self._deep is not None:
            self._deep.save()
        self.source.close()

    def stop_jobs(self) -> None:
        if self._jobs is not None:
            self._jobs.shutdown()

    def __enter__(self) -> Communities:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def warm(self, *, local_only: bool = False) -> None:
        """Load everything a first request would load (catalog, mirrored details, search index).

        ``local_only``: the index only from the data this server already has, never downloaded (a warm-up
        that /healthz tries again, see :func:`nc_interface.api.create_app`, must not fetch Goodfire's index
        again and again while the storage cannot keep it)."""
        if local_only:
            self._holder.get(remote=False)
        self.catalog  # noqa: B018 - property with side effects
        self.deep.load()
        self._search_index()

    # ------------------------------------------------------------------ parts

    @property
    def catalog(self) -> Catalog:
        return self._holder.get()

    @property
    def catalog_loaded(self) -> bool:
        """The index of the release is loaded: no request has to fetch or read it first."""
        return self._holder.loaded()

    @property
    def warmed(self) -> bool:
        """Everything :meth:`warm` loads is loaded: the index, the mirrored details and the search index."""
        return (
            self.catalog_loaded and self._deep is not None and self._deep.loaded and self._search is not None
        )

    @property
    def is_local(self) -> bool:
        """This process serves a local release (built from a pipeline world), not Goodfire's."""
        return getattr(self.source, "kind", "goodfire") == "local"

    @property
    def source_name(self) -> str:
        """``source`` of ``GET /api/v1/info``: ``goodfire`` or ``local:<name>`` (known without a request)."""
        return getattr(self.source, "source_name", "goodfire")

    @property
    def local_name(self) -> str | None:
        """The name of the local release this process serves (None for Goodfire's release)."""
        return getattr(self.source, "name", None) if self.is_local else None

    @property
    def deep(self) -> DeepIndex:
        if self._deep is None:
            with self._lock:
                if self._deep is None:
                    self._deep = DeepIndex(self.source)
        return self._deep

    @property
    def jobs(self) -> MirrorJobs:
        if self._jobs is None:
            with self._lock:
                if self._jobs is None:
                    self._jobs = MirrorJobs(self.source, after=self._after_mirror)
        return self._jobs

    def _after_mirror(self, job: MirrorJob) -> None:
        self.index_mirrored(job.plan.communities)

    def index_mirrored(self, cids: Iterable[str] | None = None) -> int:
        """Bring mirrored detail files into the deep index and the search (after a mirror run)."""
        with self._lock:
            before = self.deep.entries()
            self._mirrored = None
            self.deep.load(force=True)
            after = self.deep.entries()
            # An entry that was read again is a new object; one that stayed as it was is the same one.
            self._search_stale.update(
                c for c in before.keys() | after.keys() if before.get(c) is not after.get(c)
            )
            self._version += 1
        self.deep.save()
        return len(self.deep)

    def _doc(self, c: CommunitySummary) -> Doc:
        e = self.deep.entry(c.id)
        ex = c.example
        fields = {
            "name": c.name,
            "class": f"{c.class_name} {c.class_id}",
            "example": f"{ex.prompt}{ex.next} {ex.base.token if ex and ex.base else ''} {ex.ablated.token if ex and ex.ablated else ''}"
            if ex
            else "",
        }
        if e is not None:
            fields["description"] = e.description
            fields["taxonomy"] = e.taxonomy
            fields["tokens"] = e.tokens
        return Doc(cid=c.id, fields=fields, prompts=self.deep.prompts(c.id))

    def _search_index(self, with_prompts: bool = False) -> SearchIndex:
        """The search index, brought up to date with the mirrored detail files.

        A detail file that arrives changes the texts of one community: the index takes in just those
        (as a new index object; searches still running on the old one are not disturbed).  It is made
        anew only on first use, when the prompt texts are loaded, or when most communities changed.
        """
        with self._lock:
            if with_prompts and not self.deep.prompts_loaded:
                self.deep.load_prompts()
                self._version += 1
                self._search = None  # every mirrored community gains its prompt texts
            catalog = self.catalog
            stale = self._search_stale
            if self._search is None or self._search_catalog is not catalog or 2 * len(stale) > len(catalog):
                self._search = SearchIndex(self._doc(c) for c in catalog)
                self._search_catalog = catalog
            elif stale:
                changed = (catalog.get(cid) for cid in sorted(stale))
                self._search = self._search.updated([self._doc(c) for c in changed if c is not None])
            stale.clear()
            return self._search

    def _similarity(self) -> _TfIdf:
        with self._lock:
            if self._tfidf is None or self._tfidf_version != self._version:
                docs = {}
                for c in self.catalog:
                    e = self.deep.entry(c.id)
                    # The name counts twice: it is the label.  A community without a label (a local
                    # release) has no class name to compare either ("no label yet" is shared by all).
                    parts = [c.name, c.name, "" if c.class_id == UNLABELLED else c.class_name]
                    if e is not None:
                        parts += [e.description, e.taxonomy]
                    docs[c.id] = " ".join(parts)
                self._tfidf = _TfIdf(docs)
                self._tfidf_version = self._version
            return self._tfidf

    # ------------------------------------------------------------------ lookups

    def mirrored_ids(self) -> set[str]:
        with self._lock:
            if self._mirrored is None:
                self._mirrored = self.deep.ids()
            return set(self._mirrored)

    def _mirrored_in(self, catalog: Catalog) -> set[str]:
        """Mirrored communities of this release, what coverage counts (a stray file of another id is not)."""
        return {cid for cid in self.mirrored_ids() if cid in catalog}

    def is_mirrored(self, cid: str) -> bool:
        return cid in self.mirrored_ids()

    def _with_flag(self, c: CommunitySummary) -> CommunitySummary:
        mirrored = self.is_mirrored(c.id)
        return c if c.mirrored == mirrored else c.model_copy(update={"mirrored": mirrored})

    def resolve(self, ref: str) -> str:
        return self.catalog.resolve(ref)

    def summary(self, ref: str) -> CommunitySummary:
        return self._with_flag(self.catalog.get(self.resolve(ref)))  # type: ignore[arg-type]

    def summaries(self, refs: Iterable[str]) -> tuple[list[CommunitySummary], list[str]]:
        found, missing = self.catalog.resolve_many(refs)
        return [self._with_flag(self.catalog.get(cid)) for cid in found], missing  # type: ignore[misc]

    def raw(self, ref: str, *, remote: bool | None = None) -> dict[str, Any]:
        """The unchanged detail file of a community (fetched once, then served from the mirror)."""
        cid = self.resolve(ref)
        was_mirrored = self.is_mirrored(cid)
        raw = self.source.get_community_file(cid, remote=remote)
        if raw is None:
            raise NotFound(f"the release has no detail file for community {cid}")
        if not isinstance(raw, dict):  # there, but not what upstream publishes: not the caller's fault
            raise UpstreamError(f"the detail file of community {cid} is not a JSON object")
        if not was_mirrored:
            self.deep.add(cid, raw)
            with self._lock:
                self._mirrored = None
                self._version += 1
                self._search_stale.add(cid)
        return raw

    def community(
        self, ref: str, *, max_prompts: int | None = None, remote: bool | None = None
    ) -> CommunityDetail:
        """Summary and detail of one community; ``max_prompts`` keeps only the first prompts."""
        cid = self.resolve(ref)
        raw = self.raw(cid, remote=remote)
        try:
            detail = CommunityDetail.from_files(
                self.catalog.get(cid), raw, self.catalog.class_names, explorer=self.catalog.explorer_links
            )
        except _SHAPE_ERRORS as exc:  # e.g. "name": 12345 or layers ["L1"] in the file
            raise _shape_error(f"the detail file of community {cid}", exc) from exc
        if max_prompts is not None and max_prompts >= 0:
            detail.prompts = detail.prompts[:max_prompts]
        return detail

    def communities(
        self, refs: Iterable[str], *, max_prompts: int | None = None, remote: bool | None = None
    ) -> BatchResult:
        """Several communities.  Ids that are not in this release come back in ``missing``; ids of the
        release whose detail file cannot be read (the release has none, not mirrored while offline,
        upstream unavailable) in ``unavailable`` with the reason."""
        found, missing = self.catalog.resolve_many(refs)
        out: list[CommunityDetail] = []
        unavailable: dict[str, str] = {}
        for cid in found:
            try:
                out.append(self.community(cid, max_prompts=max_prompts, remote=remote))
            except NotFound:  # in the index, but upstream publishes no detail file for it
                unavailable[cid] = NO_DETAIL_FILE
            except CommunitiesError as exc:
                unavailable[cid] = str(exc)
            except OSError as exc:  # a file the server may not read: the path goes to the log only
                unavailable[cid] = storage_trouble(exc, f"community {cid}")
        return BatchResult(out, missing, unavailable)

    # ------------------------------------------------------------------ search

    def _clamp(self, query: SearchQuery) -> SearchQuery:
        limit = min(max(0, query.limit), self.settings.max_page_size)
        return query if limit == query.limit else query.model_copy(update={"limit": limit})

    def _match(self, query: SearchQuery | str, regex_budget: RegexBudget | None) -> _Matched:
        """Every hit of ``query`` in its order (paging aside): parsed, filtered, text-matched and sorted once.

        The regular expressions share ``regex_budget``, or a budget of ``Settings.regex_seconds`` of their
        own, with the snippets later made from the result.
        """
        if isinstance(query, str):
            query = SearchQuery(q=query)
        catalog = self.catalog
        parsed = parse_query(
            query,
            catalog.class_id,
            lambda cid: cid in catalog,
            regex_seconds=self.settings.regex_seconds,
            regex_budget=regex_budget,
        )
        q = parsed.query
        if q.match == "regex" and not self.settings.allow_regex:
            raise ValueError("regex search is switched off on this server (NC_ALLOW_REGEX=0)")
        for ref in q.neurons or ():
            # a neuron the model cannot have is a mistake, not a question more mirroring could answer
            self._check_neuron(parse_neuron(ref), ref)
        coverage: list[str] = []
        with_prompts = "prompts" in (q.scopes or [])
        index = self._search_index(with_prompts=with_prompts)
        mirrored = self._mirrored_in(catalog)
        if q.neurons or with_prompts:
            absent = len(self._absent_in(catalog))
            for asked, what in ((q.neurons, "neuron filters cover"), (with_prompts, "prompt search covers")):
                note = self._coverage_note(len(mirrored), len(catalog), what, absent) if asked else ""
                if note:
                    coverage.append(note)
        notes = [*parsed.notes, *coverage]  # e.g. the seed drawn for sort:random, then what the filters see
        candidates = filter_communities(
            catalog,
            q,
            mirrored=lambda cid: cid in mirrored,
            neuron_members=lambda n: self.deep.members(n.layer, n.index),
        )
        matched = index.run(parsed, candidates, prompts=with_prompts)
        return _Matched(query, parsed, index, sort_hits(matched, q), notes, with_prompts, coverage)

    def _hit(self, m: _Matched, c: CommunitySummary, score: float | None, fields: list[str]) -> SearchHit:
        hit = SearchHit(
            community=self._with_flag(c),
            score=round(score, 4) if score is not None else None,
            matched=fields,
            snippet=m.index.snippet(c.id, m.parsed, fields),
        )
        if m.with_prompts and "prompts" in fields:
            hit.prompts = m.index.prompt_matches(c.id, m.parsed)
        return hit

    def search(self, query: SearchQuery | str, *, regex_budget: RegexBudget | None = None) -> SearchResponse:
        """One page of hits.  Regular expressions may match for ``Settings.regex_seconds`` in total;
        ``regex_budget`` shares that time with other searches (a batch)."""
        if isinstance(query, str):
            query = SearchQuery(q=query)
        query = self._clamp(query)
        m = self._match(query, regex_budget)
        q, ordered = m.parsed.query, m.ordered
        total = len(ordered)
        page = ordered[q.offset : q.offset + q.limit]
        hits = [self._hit(m, c, score, fields) for c, score, fields in page]
        end = q.offset + len(page)
        return SearchResponse(
            query=q.model_copy(update={"q": query.q}),
            total=total,
            offset=q.offset,
            limit=q.limit,
            # A page of 0 never gets further: pointing at the same offset again would loop a client forever.
            next_offset=end if end < total and q.limit > 0 else None,
            hits=hits,
            facets=facets(c for c, _, _ in ordered) if q.facets else {},
            notes=[n for n in m.notes if n],
        )

    def batch_search(self, queries: Iterable[SearchQuery | str]) -> list[SearchResponse]:
        queries = list(queries)
        if len(queries) > self.settings.max_batch_size:
            raise ValueError(f"at most {self.settings.max_batch_size} queries per batch")
        # The regular expressions of the whole batch share one search's matching time.
        budget = RegexBudget(self.settings.regex_seconds, per="one batch of searches")
        return [self.search(q, regex_budget=budget) for q in queries]

    def iter_search(
        self, query: SearchQuery | str, *, regex_budget: RegexBudget | None = None
    ) -> Iterator[SearchHit]:
        """Every hit of a query from its offset on, with snippets (not limited by max_page_size).

        The query is matched once, when this is called: a bad query (or regular expressions that run out of
        their time) raises here, before the first hit.  Its regular expressions share one budget of
        ``Settings.regex_seconds`` (or ``regex_budget``) with the snippets of every hit, as in one search;
        ``sort:random`` keeps one order (one seed) for every hit.
        """
        m = self._match(query, regex_budget)
        return (self._hit(m, c, score, fields) for c, score, fields in m.ordered[m.parsed.query.offset :])

    def matching(
        self, query: SearchQuery | str, *, regex_budget: RegexBudget | None = None
    ) -> list[CommunitySummary]:
        """Every community a query matches, in its order, without snippets (paging is ignored).

        For exports, random draws and mirror plans: matched once, its regular expressions within one budget
        of ``Settings.regex_seconds`` (or ``regex_budget``) as in one search, so a bad or slow query fails
        before anything is written.
        """
        return self.matching_parsed(query, regex_budget=regex_budget)[0]

    def matching_parsed(
        self, query: SearchQuery | str, *, regex_budget: RegexBudget | None = None
    ) -> Matching:
        """:meth:`matching`, the query as parsed (its inline filters applied: an export's Markdown names the
        whole community of a hit when the query names neurons, as a search's does) and the notes that qualify
        the list, as a search's do (an export that sees only the mirrored communities must say so too)."""
        m = self._match_all(query, regex_budget)
        drawn = m.parsed.drawn_seed
        notes = [
            # every hit at once: the drawn seed repeats the order, there are no pages to go through
            random_order_note(drawn, paged=False)
            if drawn is not None and n == random_order_note(drawn)
            else n
            for n in m.notes
            if n
        ]
        return Matching([self._with_flag(c) for c, _, _ in m.ordered], m.parsed.query, notes)

    def _match_all(self, query: SearchQuery | str, regex_budget: RegexBudget | None) -> _Matched:
        """:meth:`_match` of every hit at once (paging and facets aside)."""
        if isinstance(query, str):
            query = SearchQuery(q=query)
        return self._match(query.model_copy(update={"offset": 0, "facets": False}), regex_budget)

    def random(
        self, n: int = 5, *, seed: int | None = None, query: SearchQuery | str | None = None
    ) -> list[CommunitySummary]:
        """A few random communities (among the hits of ``query``); :meth:`draw` also names the seed."""
        return self.draw(n, seed=seed, query=query)[0]

    def draw(
        self, n: int = 5, *, seed: int | None = None, query: SearchQuery | str | None = None
    ) -> tuple[list[CommunitySummary], int]:
        """``n`` random communities (among the hits of ``query``) and the seed that draws them again
        (:meth:`draw_with_notes` also says what qualifies the hits drawn from)."""
        picks, used, _notes = self.draw_with_notes(n, seed=seed, query=query)
        return picks, used

    def draw_with_notes(
        self, n: int = 5, *, seed: int | None = None, query: SearchQuery | str | None = None
    ) -> tuple[list[CommunitySummary], int, list[str]]:
        """``n`` random communities (among the hits of ``query``), the seed that draws them again, and the notes
        that qualify the hits they are drawn from, as a search's do: neuron filters and in:prompts see only the
        communities whose detail files are mirrored (on a partial mirror, a draw by a neuron draws from those
        only, or from nothing).

        The draw is made from the hits in id order, whatever the query sorts by (its ``sort:`` and ``seed:``
        do not matter, nor do their notes) and however the mirrored descriptions change the ranking: the same
        seed and query give the same picks as long as the hits stay the same.  Without a seed one is drawn and
        returned.
        """
        if seed is None:
            seed = secrets.randbelow(1_000_000)
        pool: list[CommunitySummary]
        notes: list[str] = []
        if query:
            m = self._match_all(query, None)
            pool = [self._with_flag(c) for c, _, _ in m.ordered]
            notes = list(m.coverage)
        else:
            pool = [self._with_flag(c) for c in self.catalog]
        pool.sort(key=lambda c: _id_key(c.id))
        rnd = _random.Random(seed)
        return rnd.sample(pool, min(max(0, n), len(pool))), seed, notes

    # ------------------------------------------------------------------ neurons

    def _coverage_note(self, indexed: int, total: int, what: str, absent: int = 0) -> str:
        """Why an answer that reads the detail files may be incomplete ("" when it is complete).

        ``what`` names the answer with its verb (``neuron look-ups cover``).  Communities whose detail file the
        release does not publish (``absent``, known from an earlier request) are complete as they are.
        """
        if indexed + absent >= total:
            return ""
        if self.is_local:
            return (
                f"{what} only the {indexed:,} of {total:,} communities whose detail files can be read in this local "
                "release; the others need the release built again (`communities local build`)"
            )
        missing = f" ({absent:,} more have no detail file in the release)" if absent else ""
        return (
            f"{what} only the {indexed:,} of {total:,} communities whose detail files are mirrored{missing}; "
            "a complete answer needs the detail files of all communities, and mirroring all of them is the "
            "operator's decision (on the command line) and needs Goodfire's consent"
        )

    def _absent_in(self, catalog: Catalog) -> set[str]:
        """Communities of this release whose detail file the release does not publish (an earlier request
        found none): there is nothing to mirror for them.  A local release has none (a detail file missing
        there is a fault of its build)."""
        if self.is_local:
            return set()
        prefix = "communities/"
        out = set()
        for info in self.source.store.list(prefix, ABSENT):
            cid = info.relpath[len(prefix) :].removesuffix(".json")
            if cid in catalog:
                out.add(cid)
        return out

    def neuron(self, ref: str) -> NeuronReport:
        """Communities that contain an MLP neuron (``L2:1857``), from the mirrored detail files."""
        n = parse_neuron(ref)
        self._check_neuron(n, ref)
        members = self.deep.members(n.layer, n.index)
        cat = self.catalog
        comms = sorted(
            (self._with_flag(cat.get(cid)) for cid in members if cid in cat),
            key=lambda c: (-c.n_prompts, c.id),
        )
        indexed = len(self._mirrored_in(cat))
        hub = self.deep.is_hub(n.layer, n.index)
        if hub and not comms:
            # Complete as it is: more detail files cannot change it, so no advice to fetch any.
            note = (
                f"{n.id} is an always-on hub neuron: hubs stay active in every test and are removed from "
                "every community, so no community contains it"
            )
        else:
            note = (
                self._coverage_note(indexed, len(cat), "neuron look-ups cover", len(self._absent_in(cat)))
                or None
            )
        return NeuronReport(
            neuron=n,
            always_on=hub,
            communities=comms,
            indexed=indexed,
            total=len(cat),
            note=note,
        )

    def _check_neuron(self, n: NeuronRef, ref: str) -> None:
        """ValueError (400) for a neuron the model of this release cannot have (``L40:5`` in Llama-3.1-8B)."""
        max_layer, max_index = self._neuron_bounds()
        if not (0 <= n.layer < max_layer and 0 <= n.index < max_index):
            raise ValueError(
                f"neuron {ref!r} is out of range: the model of this release has {max_layer} layers "
                f"(L0-L{max_layer - 1}) of {max_index:,} MLP neurons each (0-{max_index - 1})"
            )

    def _neuron_bounds(self) -> tuple[int, int]:
        """Upper bounds (exclusive) of layer and index of a neuron reference: the model's geometry, as a
        local release names it; Goodfire's release is Llama-3.1-8B (:data:`GOODFIRE_GEOMETRY`)."""
        geometry = getattr(self.source, "geometry", None)
        if self.is_local and geometry:
            return geometry
        return GOODFIRE_GEOMETRY

    def overlap(self, ref: str, *, top: int = 20) -> OverlapReport:
        """Communities sharing neurons with ``ref`` (both need mirrored details), most shared first."""
        cid = self.resolve(ref)
        self.raw(cid)  # makes sure its own neuron list is known
        mine = self.deep.neurons_of(cid)
        cat = self.catalog
        out = []
        for other, shared in self.deep.overlaps(cid)[: max(0, top)]:
            theirs = self.deep.neurons_of(other)
            union = len(mine | theirs) or 1
            common = sorted(mine & theirs)
            if other not in cat:
                continue
            out.append(
                Neighbour(
                    community=self._with_flag(cat.get(other)),  # type: ignore[arg-type]
                    shared=shared,
                    jaccard=round(shared / union, 4),
                    containment=round(shared / (min(len(mine), len(theirs)) or 1), 4),
                    shared_neurons=[f"L{a}:{b}" for a, b in common[:12]],
                )
            )
        indexed = len(self._mirrored_in(cat))
        return OverlapReport(
            community=self.summary(cid),
            n_neurons=len(mine),
            neighbours=out,
            indexed=indexed,
            total=len(cat),
            note=self._coverage_note(indexed, len(cat), "overlaps cover", len(self._absent_in(cat))) or None,
        )

    def compare(self, refs: Iterable[str], *, remote: bool | None = None) -> CompareReport:
        found, missing = self.catalog.resolve_many(refs)
        if len(found) < 2:
            raise ValueError("compare needs at least two known communities")
        if len(found) > 12:
            raise ValueError("compare at most 12 communities at once")
        sets: dict[str, set[tuple[int, int]]] = {}
        unavailable: dict[str, str] = {}
        for cid in found:
            try:
                self.raw(cid, remote=remote)
            except NotFound:  # in the release, but upstream publishes no detail file for it
                unavailable[cid] = NO_DETAIL_FILE
                continue
            except CommunitiesError as exc:  # not mirrored while offline, upstream unavailable, damaged
                unavailable[cid] = str(exc)
                continue
            except OSError as exc:  # a file the server may not read: the path goes to the log only
                unavailable[cid] = storage_trouble(exc, f"community {cid}")
                continue
            sets[cid] = self.deep.neurons_of(cid)
        ids = [cid for cid in found if cid in sets]
        pairs = []
        for i, a in enumerate(ids):
            for b in ids[i + 1 :]:
                shared = len(sets[a] & sets[b])
                union = len(sets[a] | sets[b]) or 1
                smaller = min(len(sets[a]), len(sets[b])) or 1
                pairs.append(
                    {
                        "a": a,
                        "b": b,
                        "shared": shared,
                        "jaccard": round(shared / union, 4),
                        "containment": round(shared / smaller, 4),
                    }
                )
        # Shared by all needs two at least: one community alone shares nothing with anyone.
        common = set.intersection(*(sets[c] for c in ids)) if len(ids) >= 2 else set()
        note = None
        if len(ids) < 2:
            note = "nothing was compared: fewer than two of these communities have a detail file that can be read"
        return CompareReport(
            communities=[self.summary(c) for c in ids],
            shared_by_all=[f"L{a}:{b}" for a, b in sorted(common)],
            pairs=pairs,
            layers={c: sorted({layer for layer, _ in sets[c]}) for c in ids},
            missing=missing,
            unavailable=unavailable,
            note=note,
        )

    # ------------------------------------------------------------------ similarity

    def similar(self, ref: str | None = None, *, text: str | None = None, top: int = 10) -> list[SimilarHit]:
        """Communities whose label (and, when mirrored, description) reads most like ``ref``'s or ``text``."""
        return self.similar_with_note(ref, text=text, top=top)[0]

    def similar_with_note(
        self, ref: str | None = None, *, text: str | None = None, top: int = 10
    ) -> tuple[list[SimilarHit], str | None]:
        """:meth:`similar`, and why the answer is empty when it is (None otherwise): an agent that gets no
        communities learns whether the anchor has no words to compare or no other label shares one."""
        if (ref is None) == (text is None):
            raise ValueError("give either a community id or a text")
        sim = self._similarity()
        skip = None
        if ref is not None:
            cid = self.resolve(ref)
            vec = sim.vectors.get(cid, {})
            skip = cid
        else:
            vec = sim.query(text or "")
        cat = self.catalog
        hits = (
            [
                SimilarHit(community=self._with_flag(cat.get(cid)), score=round(score, 4))  # type: ignore[arg-type]
                for cid, score in sim.rank(vec, skip)[: max(0, top)]
                if cid in cat
            ]
            if vec
            else []
        )
        if hits or top <= 0:
            return hits, None
        if skip is not None and not vec:
            note = (
                f"community {skip} has no label or description to compare (similarity compares their words)"
            )
        elif skip is not None:
            note = f"no other community's label or description shares a word with those of community {skip}"
        else:
            note = "no community's label or description shares a word with this text"
        if not any(c.name for c in cat):
            note += "; the communities of this release are unlabelled, so there is nothing to compare yet"
        return hits, note

    # ------------------------------------------------------------------ mirror

    def unknown_ids(self, request: MirrorRequest) -> list[str]:
        """The ``ids`` of a mirror request that are no community of this release (a plan leaves them out)."""
        if request.all or not request.ids:
            return []
        return self.catalog.resolve_many(request.ids)[1]

    def select(self, request: MirrorRequest) -> list[str]:
        """Community ids of a mirror request, in order, without repeats."""
        return self._select(request)[0]

    def _select(self, request: MirrorRequest) -> tuple[list[str], list[str]]:
        """:meth:`select` and, for a query, the notes of its hits (:meth:`matching_parsed`)."""
        notes: list[str] = []
        if request.all:
            ids = [c.id for c in self.catalog]
        elif request.ids:
            ids, _missing = self.catalog.resolve_many(request.ids)
        elif request.query:
            found = self.matching_parsed(request.query)
            ids, notes = [c.id for c in found.found], found.notes
        else:
            raise ValueError("say what to mirror: ids, a query, or all")
        if request.top is not None:
            ids = ids[: request.top]
        return ids, notes

    def plan_mirror(self, request: MirrorRequest) -> MirrorPlan:
        """What a mirror of ``request`` would fetch; a local release has nothing to download
        (:class:`~nc_interface.upstream.Refused`, :data:`~nc_interface.local.LOCAL_MIRROR_REFUSAL`).

        A plan by a query carries the notes of its hits (``plan.notes``): a neuron filter or in:prompts sees only
        the communities whose detail files are mirrored, so on a partial mirror such a plan holds only those (or
        none), and the seed sort:random drew for an order that ``top`` cuts."""
        if self.is_local:
            raise Refused(LOCAL_MIRROR_REFUSAL)
        ids, notes = self._select(request)
        plan = make_plan(self.catalog, self.source, ids)
        plan.notes = notes
        return plan

    def mirror(
        self,
        request: MirrorRequest | MirrorPlan,
        *,
        on_progress: Callable[[MirrorReport, FetchResult], None] | None = None,
        should_stop: Callable[[], bool] | None = None,
    ) -> MirrorReport:
        """Download what a request still lacks (in this thread; for the command line).  A local release
        has nothing to download (:class:`~nc_interface.upstream.Refused`,
        :data:`~nc_interface.local.LOCAL_MIRROR_REFUSAL`)."""
        if self.is_local:
            raise Refused(LOCAL_MIRROR_REFUSAL)
        plan = request if isinstance(request, MirrorPlan) else self.plan_mirror(request)
        report = run_plan(plan, self.source, on_progress=on_progress, should_stop=should_stop)
        self.index_mirrored(plan.communities)
        return report

    @property
    def mirror_jobs_allowed(self) -> bool:
        """Whether this server runs mirror jobs for the API and MCP (NC_ALLOW_MIRROR, not offline, a mirror it
        may write, not a local release)."""
        return self.mirror_job_refusal() is None

    def mirror_job_refusal(self) -> str | None:
        """Why this server runs no mirror job for the API and MCP (one sentence, no path), or None."""
        if self.is_local:
            return LOCAL_MIRROR_REFUSAL
        if not self.settings.allow_mirror:
            return "mirror jobs are switched off on this server (NC_ALLOW_MIRROR=0)"
        if self.settings.offline:
            return "the server is offline (NC_OFFLINE=1); nothing can be downloaded"
        if self.source.read_only:  # type: ignore[union-attr] - not a local release (above)
            return (
                "the data directory of this server is read-only: nothing downloaded could be kept "
                "(a finished mirror on a read-only mount is served as it is)"
            )
        if self.settings.max_mirror_communities < 1:
            return "a mirror job may cover no community on this server (NC_MAX_MIRROR_COMMUNITIES is below 1)"
        return None

    def mirror_job_plan(self, request: MirrorRequest) -> MirrorPlan:
        """The plan of a mirror job for the API or MCP, or the refusal this server gives such a job.

        The job, the REST plan and the MCP tool all ask here, so they answer alike.  Raises
        :class:`~nc_interface.upstream.Refused` (a PermissionError) when mirror jobs are switched off
        (NC_ALLOW_MIRROR=0), the server is offline, its data directory is read-only or a job may cover no
        community (NC_MAX_MIRROR_COMMUNITIES below 1) (:meth:`mirror_job_refusal`), and :class:`MirrorTooLarge` (a ValueError that says "per job") when the job would
        cover more than ``max_mirror_communities`` communities, however they were chosen (ids, the
        hits of a search, ``all``); a request that says nothing to mirror is a plain ValueError.
        The command line (:meth:`mirror`) is not limited.  A local release refuses every job and plan
        (:class:`~nc_interface.upstream.Refused`, :data:`~nc_interface.local.LOCAL_MIRROR_REFUSAL`): it has
        nothing to download.
        """
        refusal = self.mirror_job_refusal()
        if refusal is not None:
            raise Refused(refusal)
        plan = self.plan_mirror(request)
        limit = self.settings.max_mirror_communities
        if plan.size > limit:
            raise MirrorTooLarge(
                f"{plan.size:,} communities requested; this server mirrors at most {limit:,} per job "
                "(NC_MAX_MIRROR_COMMUNITIES); a larger mirror is the operator's decision (on the command line, "
                "which is not limited: `communities mirror`, or with a higher NC_MAX_MIRROR_COMMUNITIES), and "
                "a full mirror of the release needs Goodfire's consent"
            )
        return plan

    def mirror_in_background(
        self, request: MirrorRequest, label: str = "", plan: MirrorPlan | None = None
    ) -> MirrorJob:
        """Queue a mirror job (API / MCP), refused as :meth:`mirror_job_plan` says; a full queue of
        waiting jobs raises :class:`~nc_interface.mirror.QueueFull`.  ``label`` must be one short line
        (:data:`LABEL_RE`): every agent that asks for the progress of mirror jobs reads it.  ``plan``: the
        plan :meth:`mirror_job_plan` just made for ``request``, which the job then mirrors (a second plan
        of ``sort:random`` without a seed would draw other communities than the first one shows)."""
        check_label(label)
        if plan is None:
            plan = self.mirror_job_plan(request)
        return self.jobs.submit(plan, label or _label(request))

    def mirror_status(self) -> dict[str, Any]:
        catalog = self.catalog
        total = len(catalog)
        have = len(self._mirrored_in(catalog))
        absent = len(self._absent_in(catalog))
        store = self.source.store.summary()
        refusal = self.mirror_job_refusal()
        return {
            "communities": total,
            "mirrored": have,
            # detail files the release does not publish: nothing to mirror, so they count as complete
            "no_detail_file": absent,
            "complete": have + absent >= total,
            "stored_bytes": store.get("stored_bytes", 0),
            "raw_bytes": store.get("raw_bytes", 0),
            "damaged_files": store.get("damaged", 0),
            # What a mirror job of the API or MCP may do here (the command line is not limited); a local
            # release has nothing to download, so no job may fetch anything.
            "max_per_job": 0 if self.is_local else self.settings.max_mirror_communities,
            "allowed": refusal is None,
            **({"refusal": refusal} if refusal is not None else {}),
        }

    # ------------------------------------------------------------------ meta

    def info(self) -> dict[str, Any]:
        """What this process serves.  ``source`` is ``goodfire`` or ``local:<name>``; a local release
        has no ``release_url`` and no ``explorer_url`` (null), the thresholds it was built with, and a
        ``local`` object (name, built_at, decoded, caps)."""
        cat = self.catalog
        local = self.is_local
        thresholds = {"tau_nec": TAU_NEC, "tau_suff": TAU_SUFF, "tau_layer": TAU_LAYER}
        if local:
            thresholds = {**thresholds, **(getattr(self.source, "thresholds", None) or {})}
        out: dict[str, Any] = {"source": self.source_name}
        out.update(cat.info())
        out.update(
            explorer_url=None if local else PAGE_URL,
            research_url=RESEARCH_URL,
            thresholds=thresholds,
            mirror=self.mirror_status(),
            neurons=self.deep.neuron_stats(),
            offline=self.settings.offline,
            # whether a community that is not mirrored is fetched when it is opened (not offline, allowed,
            # a mirror this server may write; a local release fetches nothing)
            remote_fetch=self.source.can_fetch(),
            network_requests=self.source.network_requests,
        )
        if local:
            out["local"] = self.source.local_info()  # type: ignore[union-attr]
        return out

    def glossary(self, lang: str = "en") -> dict[str, Any]:
        return glossary(lang)

    def prompts_of(self, ref: str) -> list[tuple[str, str]]:
        """``(prompt id, text)`` of a community's prompts (fetches the detail file if needed)."""
        return prompts_from_detail(self.raw(ref))


#: What a mirror job's label may hold: one short line of plain characters.
LABEL_RE = re.compile(r"[\w .:,/()+#-]{0,80}")


def check_label(label: str) -> None:
    """Refuse (ValueError) a mirror job's ``label`` that is not one short line (:data:`LABEL_RE`)."""
    if not LABEL_RE.fullmatch(label):
        raise ValueError(
            "label: at most 80 letters, digits, spaces and . : , / ( ) + # - on one line (agents that ask "
            "for the progress of mirror jobs read it)"
        )


def _label(request: MirrorRequest) -> str:
    """The label of a job its client did not name: one line, a search cut short (agents read it)."""
    if request.all:
        return "all communities"
    if request.ids:
        return f"{len(request.ids)} communities"
    query = " ".join("".join(ch if ch.isprintable() else " " for ch in request.query or "").split())
    return f"search: {query if len(query) <= 60 else query[:60].rstrip() + ' …'}"


def ensure_ref(ref: str) -> str:
    """Validate the spelling of a community reference without loading anything."""
    return community_ref(ref)
