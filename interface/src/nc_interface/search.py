"""Search over the communities: query language, filters, ranking, facets, paging.

Everything runs in memory: the release has under two thousand communities, so a
small BM25 index over their texts answers in milliseconds and needs no database.

Query syntax (the search box of the web page, ``GET /api/v1/search?q=…``, the
``search`` command and the MCP tool ``search_communities`` all accept it):

==========================  ===========================================================
``plural``                  ranked word search; whole words weigh more than word starts
``"for the first time"``    exact phrase, on word boundaries (``"art"`` does not find "start")
``plural -verb``            must contain "plural", must not contain "verb"
``suffix* OR ending``       prefix, OR (operators in capitals; ``or`` is an ordinary word)
``NOT german``              exclude
``'s'``, ``%``, ``->``      text with punctuation is searched as a substring
``228121``, ``#c/228121``   open one community directly (``id:1,2,3`` for several)
``L2:1857``, ``L2/N1857``   communities that contain this neuron (needs mirrored details)
``class:grammar,topic``     filter by class (id or name: ``class:suppression``)
``-class:topic``            leave classes out (also ``NOT class:topic``; only ``class`` can be negated)
``class:unlabelled``        communities without a label (a local release built without labels)
``gamma:64,256``            Leiden resolution(s); a local release may have fractional ones (``gamma:0.5``)
``neurons:<=16``            size of the main span (alias ``size:``); ``4..16``, ``>8``
``layers:>=3``              number of layers in the main span
``layer:10..14``            main span overlaps these layers (``span:`` = lies inside them)
``prompts:>=1000``          held-out prompts explained
``nec:>=1.5`` ``suff:<0.1`` median KL of the necessity / sufficiency test
``curated:yes``             only the hand-curated topic communities
``has:detail``              detail file is mirrored (``lacks:detail`` = not yet)
``in:prompts``              also search the prompt texts of mirrored communities
``in:labels``               the default: the labels, with the example prompt of the index
``sort:prompts``            relevance, prompts, neurons, layers, layer, nec, suff, gamma, name, id, random
``seed:7``                  the order of ``sort:random`` (alone, it means ``sort:random``); without it a
                            seed is drawn and named in the notes
``match:substring``         how bare terms match: words (default), substring or regex
==========================  ===========================================================

Filters must be written without a space after the colon; inside quotes they are text.  An unknown
filter (``frobnicate:1``), a reversed range (``layer:14..10``) and a filter that names nothing
(``class:,``, ``nec:..``, ``nec:nan``) are errors, not empty results or no filter.  In ranges ``>`` and
``<`` are strict, ``>=`` and ``<=`` include the bound.  Two bounds of the same range
(``neurons:>=4 neurons:<=16``, or an inline filter next to a structured ``min_neurons``) both hold; bounds
with nothing in common are an error, and so is ``layer:`` next to ``span:``.  The yes/no filters
(``curated:``, ``has:``/``lacks:``) narrow alike: next to one that says the opposite (in the query or the
structured ``curated``/``mirrored``) they are an error.  The list filters ``class:``, ``gamma:`` and
``id:`` add alternatives instead: ``class:grammar`` next to a structured ``classes=["topic"]`` keeps either
class (every neuron named, by contrast, must be in the community).  ``OR`` joins the word or phrase before
it with the one after it: next to a filter, a neuron, an id or an excluded term (``NOT x``, ``-x``) it is an
error instead of joining nothing or the next word (at the very start or end of a query it joins nothing and
changes nothing).  ``sort:``, ``seed:`` and ``match:`` keep no community out: OR and NOT do not see them
(``plural OR seed:5`` is ``plural OR``, ``plural NOT seed:5 verb`` is ``plural NOT verb``, each in the order
of seed 5).  ``match:`` applies to the whole query, wherever it stands; a regular expression matches
the original text (ignoring case only), words, phrases and substrings match without accents and case.  The
word joiners that Markdown for GFM views puts into addresses (U+2060) mean nothing in a query.
``sort:random`` without ``seed:`` shuffles anew on every call: to page through one random order, keep the
seed the first page names in the query (``seed:N`` with no sort given means ``sort:random``; next to a sort
that was given, in the query or as the parameter or field ``sort``, even ``relevance``, it orders nothing,
and the notes say so).

Limits keep every search cheap: a query has at most 1,000 characters and 64 different terms, a filter
value at most 200 characters, and the regular expressions of one search (of a whole batch of
searches, of an export, a random draw or a mirror plan by query) may match for
``Settings.regex_seconds`` (``NC_REGEX_SECONDS``, 2 s) in total.
"""

from __future__ import annotations

import bisect
import copy
import math
import random as _random
import re
import secrets
import time
import unicodedata
from collections import Counter
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from typing import Annotated, Any, Literal

import regex
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    PrivateAttr,
    ValidationInfo,
    field_validator,
    model_validator,
)

from .models import CommunitySummary, NeuronRef, as_gamma, fmt_gamma, parse_neuron

try:  # the parser of the standard re module (private since Python 3.11), used to vet regex patterns
    from re import _parser as _re_parser
except ImportError:  # pragma: no cover - Python 3.10
    import sre_parse as _re_parser  # type: ignore[no-redef]

SortKey = Literal[
    "relevance", "prompts", "neurons", "layers", "layer", "nec", "suff", "gamma", "name", "id", "random"
]
SORT_KEYS: tuple[str, ...] = (
    "relevance",
    "prompts",
    "neurons",
    "layers",
    "layer",
    "nec",
    "suff",
    "gamma",
    "name",
    "id",
    "random",
)
SCOPES: tuple[str, ...] = ("labels", "prompts")
MATCH_MODES: tuple[str, ...] = ("words", "substring", "regex")

#: Natural direction of each sort key (True = largest first).
_DESC_DEFAULT = {
    "relevance": True,
    "prompts": True,
    "neurons": True,
    "layers": True,
    "layer": False,
    "nec": True,
    "suff": False,
    "gamma": False,
    "name": False,
    "id": False,
    "random": False,
}

#: Limits of one search, so that no request can keep a worker busy for long.
MAX_QUERY_CHARS = 1000
#: Different text terms (words, phrases, prefixes, ...) in one query; repeated terms count once.
MAX_TERMS = 64
#: Length of one filter value (``class:…``) and of every text in the structured fields.
MAX_VALUE_CHARS = 200
#: Entries of the structured lists: ids, neuron references, and classes / gammas / scopes.
MAX_IDS = 2000
MAX_NEURON_REFS = 200
MAX_LIST_ITEMS = 64
#: Length of one regular expression.
MAX_REGEX_CHARS = 200
#: Items the regex engine may lay out for counted repeats when it compiles a pattern: it writes
#: ``(?:a{100}){100}`` out as 10,000 items, which costs memory.
MAX_REGEX_UNROLL = 2000
#: Matching time the regular expressions of one search may take in total, unless the caller passes
#: its own (the service passes ``Settings.regex_seconds``, which has the same default).
DEFAULT_REGEX_SECONDS = 2.0

_Value = Annotated[str, Field(max_length=MAX_VALUE_CHARS)]
#: How each list of a request body is written, for the message when it holds blank items only.
_LIST_EXAMPLES = {
    "ids": '["228121", "213330"]',
    "classes": '["grammar", "topic"]',
    "exclude_classes": '["topic"]',
    "neurons": '["L2:1857"]',
    "scopes": '["prompts"]',
}

#: Structured lower / upper bounds that must not be reversed.
_RANGES = (
    ("min_neurons", "max_neurons"),
    ("min_layers", "max_layers"),
    ("layer_from", "layer_to"),
    ("min_prompts", "max_prompts"),
    ("min_nec", "max_nec"),
    ("min_suff", "max_suff"),
)


# --------------------------------------------------------------------------- the request


class SearchQuery(BaseModel):
    """One search: free text plus structured filters.  Inline filters in ``q`` fill the same fields.

    Unknown fields are refused (a misspelt field must not silently widen the search), and every text
    and list has a maximum length, so a request stays small.
    """

    model_config = ConfigDict(extra="forbid")

    q: str = Field(
        default="",
        max_length=MAX_QUERY_CHARS,
        description="free text, ids, neurons and inline filters (at most 1,000 characters, 64 terms)",
    )
    ids: list[_Value] | None = Field(default=None, max_length=MAX_IDS)
    classes: list[_Value] | None = Field(default=None, max_length=MAX_LIST_ITEMS)
    exclude_classes: list[_Value] | None = Field(
        default=None,
        max_length=MAX_LIST_ITEMS,
        description="classes to leave out (id or name), like -class: in the query",
    )
    gammas: list[int | float] | None = Field(
        default=None,
        max_length=MAX_LIST_ITEMS,
        description="Leiden resolutions (64, 256, 1024; a local release may have fractional ones such as 0.5)",
    )
    min_neurons: int | None = None
    max_neurons: int | None = None
    min_layers: int | None = None
    max_layers: int | None = None
    #: The main span overlaps ``layer_from``..``layer_to`` (``span_within``: lies inside it).
    layer_from: int | None = None
    layer_to: int | None = None
    span_within: bool = False
    min_prompts: int | None = None
    max_prompts: int | None = None
    #: Median KL bounds: finite numbers (``nan`` would match nothing and ``inf`` bounds nothing, as in ``nec:``).
    min_nec: float | None = Field(default=None, allow_inf_nan=False)
    max_nec: float | None = Field(default=None, allow_inf_nan=False)
    min_suff: float | None = Field(default=None, allow_inf_nan=False)
    max_suff: float | None = Field(default=None, allow_inf_nan=False)
    curated: bool | None = None
    mirrored: bool | None = None
    neurons: list[_Value] | None = Field(
        default=None,
        max_length=MAX_NEURON_REFS,
        description="neuron references the community must contain, e.g. L2:1857",
    )
    scopes: list[_Value] | None = Field(
        default=None,
        max_length=8,
        description="labels (the default: names, classes, descriptions, taxonomy, top tokens and the example "
        "prompt of the index) or prompts: prompts also searches the prompt texts of mirrored communities, "
        "besides the labels",
    )
    match: str = Field(default="words", max_length=MAX_VALUE_CHARS)
    #: Whether the caller gave a sort counts: seed:N with no sort means sort:random, next to a sort that was
    #: given (also relevance) it orders nothing and a note says so.  A blank or null sort is not given.
    sort: str = Field(
        default="relevance",
        max_length=MAX_VALUE_CHARS,
        description="relevance (the default), prompts, neurons, layers, layer, nec, suff, gamma, name, id or "
        "random; with seed and no sort given the order is random",
    )
    desc: bool | None = None
    limit: int = Field(default=20, ge=0)
    offset: int = Field(default=0, ge=0)
    #: Order of ``sort=random``; without one the search draws a seed and names it in its notes.
    seed: int | None = None
    facets: bool = True
    #: Each bound of a range as an inline filter wrote it (``min_nec`` -> ``>1.5``), for messages: ``>1.5``
    #: reads as the float right after 1.5, which prints otherwise.  Not part of the request or its echo.
    _spelled: dict[str, str] = PrivateAttr(default_factory=dict)

    @model_validator(mode="before")
    @classmethod
    def _sort_not_given(cls, data: Any) -> Any:
        """A blank or null sort is no sort given (as an empty parameter is not given), not an order asked for."""
        if isinstance(data, dict) and "sort" in data:
            sort = data["sort"]
            if sort is None or (isinstance(sort, str) and not sort.strip()):
                data = {k: v for k, v in data.items() if k != "sort"}
        return data

    @field_validator("ids", "classes", "exclude_classes", "neurons", "scopes")
    @classmethod
    def _items(cls, v: list[str] | None, info: ValidationInfo) -> list[str] | None:
        """Items without surrounding spaces, blank ones left out.  A list of blank items only names nothing
        and is refused, as ``class:,`` is (read as no filter, it would widen the search to everything); an
        empty list counts as not given."""
        if not v:
            return v
        items = [s.strip() for s in v if s.strip()]
        if not items:
            raise ValueError(f"no value given (e.g. {_LIST_EXAMPLES[info.field_name or '']})")
        return items

    @field_validator("gammas")
    @classmethod
    def _gammas(cls, v: list[int | float] | None) -> list[int | float] | None:
        """Whole gammas as ``int`` (64.0 -> 64), fractions as ``float``; only positive finite numbers."""
        if v is None:
            return None
        out: list[int | float] = []
        for g in v:
            number = as_gamma(g)
            if number is None or number <= 0:
                raise ValueError(f"gamma: {g!r} is not a positive number")
            out.append(number)
        return out

    @field_validator("sort")
    @classmethod
    def _sort(cls, v: str) -> str:
        v = (v or "relevance").strip().lower()
        if v not in SORT_KEYS:
            raise ValueError(f"unknown sort {v!r}; use one of {', '.join(SORT_KEYS)}")
        return v

    @field_validator("match")
    @classmethod
    def _match(cls, v: str) -> str:
        v = (v or "words").strip().lower()
        if v not in MATCH_MODES:
            raise ValueError(f"unknown match mode {v!r}; use one of {', '.join(MATCH_MODES)}")
        return v

    @field_validator("scopes")
    @classmethod
    def _scopes(cls, v: list[str] | None) -> list[str] | None:
        """``labels`` = the labels (with the example prompt of the index); ``prompts`` = the prompt texts of
        mirrored communities as well as the labels."""
        if v is None:
            return None
        out = []
        for s in v:
            s = s.strip().lower()
            if s not in SCOPES:
                raise ValueError(f"unknown search scope {s!r}; use labels and/or prompts")
            if s not in out:
                out.append(s)
        if "prompts" in out:
            return ["labels", "prompts"]  # the prompt texts are searched in addition to the labels
        return out or None

    @model_validator(mode="after")
    def _no_reversed_ranges(self) -> SearchQuery:
        for low, high in _RANGES:
            lo, hi = getattr(self, low), getattr(self, high)
            if lo is not None and hi is not None and lo > hi:
                raise ValueError(f"{low} ({lo}) is larger than {high} ({hi}); nothing could match")
        return self


class PromptMatch(BaseModel):
    prompt_id: str
    snippet: str


class SearchHit(BaseModel):
    community: CommunitySummary
    score: float | None = None
    #: Fields the text matched in (name, description, taxonomy, class, example, prompts).
    matched: list[str] = Field(default_factory=list)
    #: A piece of the best matching text with the match marked «like this».
    snippet: str | None = None
    prompts: list[PromptMatch] = Field(default_factory=list)


class SearchResponse(BaseModel):
    query: SearchQuery
    total: int
    offset: int
    limit: int
    next_offset: int | None = None
    hits: list[SearchHit] = Field(default_factory=list)
    #: Counts over all matches (not only this page): class id -> n, gamma -> n.
    facets: dict[str, dict[str, int]] = Field(default_factory=dict)
    notes: list[str] = Field(default_factory=list)


# --------------------------------------------------------------------------- texts


@dataclass
class Doc:
    """The searchable texts of one community, by field."""

    cid: str
    fields: dict[str, str]
    #: Prompt texts (only for mirrored communities, only when the prompts scope is used).
    prompts: list[tuple[str, str]] = field(default_factory=list)


#: Weight of each field in the ranking.
FIELD_WEIGHTS: dict[str, float] = {
    "name": 3.0,
    "taxonomy": 1.5,
    "description": 1.5,
    "class": 1.0,
    "tokens": 0.7,
    "example": 0.5,
}

_WORD = re.compile(r"\w+", re.UNICODE)
#: Invisible characters that only join: the word joiner (U+2060) that the Markdown of this project puts into
#: the addresses of the data for GFM views, and the zero width no-break space (U+FEFF).  Matching ignores
#: them in the data and in a query, so a phrase copied from such Markdown still finds its text.
_JOINERS = re.compile("[\u2060\ufeff]")
#: A character that the Markdown of this project escapes in the text of the data (``\&``, ``\_``, ``\$``; see
#: ``render._MD_SPECIAL``), and what a block quote of a description escapes at the start of a line, where it
#: would open a list or a heading (``\-``, ``\+``, ``\=``, ``1\.``, ``2\)``; ``render._MD_LINE_START``): the set
#: that ``render._MD_MARKUP`` takes back.  A word or phrase of the query that holds such escapes also matches
#: without them, so that a phrase quoted from that Markdown (MCP, ``format=md``) still finds its text; the form
#: as written matches too, for data that holds the backslash itself (LaTeX in the prompts: ``a \\ b``).
_MD_ESCAPED = re.compile(r"\\([\\`*_\[\]<>|#&~$+=.)-])")


def _ends_in_escaped_star(tok: str) -> bool:
    """Whether the word ``tok`` ends in a star that Markdown escaped (``bold\\*``, not ``a\\\\*``)."""
    escapes = list(_MD_ESCAPED.finditer(tok))
    return bool(escapes) and escapes[-1].end() == len(tok) and escapes[-1].group(1) == "*"


def fold(text: str) -> str:
    """Lower case, accents and joiners removed, whitespace collapsed: the form all matching works on."""
    text = unicodedata.normalize("NFKD", _JOINERS.sub("", text))
    text = "".join(c for c in text if not unicodedata.combining(c))
    return " ".join(text.lower().split())


def words(text: str) -> list[str]:
    return _WORD.findall(fold(text))


# --------------------------------------------------------------------------- regular expressions


class RegexBudget:
    """The matching time the regular expressions of one search may take, shared by all of its regex calls.

    Every call gets the time that is left as its timeout; a call that runs out raises ValueError.
    ``per`` names what shares the budget in that message (a batch shares one between its searches).
    """

    def __init__(self, seconds: float = DEFAULT_REGEX_SECONDS, *, per: str = "one search") -> None:
        self.seconds = float(seconds)
        self.spent = 0.0
        self.per = per

    def search(self, rx: regex.Pattern[str], text: str) -> regex.Match[str] | None:
        left = self.seconds - self.spent
        if left <= 0:
            raise self._too_slow(rx)
        started = time.perf_counter()
        try:
            return rx.search(text, timeout=left)
        except TimeoutError:
            raise self._too_slow(rx) from None
        finally:
            self.spent += time.perf_counter() - started

    def _too_slow(self, rx: regex.Pattern[str]) -> ValueError:
        return ValueError(
            f"regex: {rx.pattern!r} is too slow on this data ({self.per} may match for {self.seconds:g} s "
            "in total); simplify it, e.g. avoid nested repeats such as (a+)+ or (a|aa)+"
        )


_REGEX_CACHE: dict[str, regex.Pattern[str]] = {}


def _regex(pattern: str) -> regex.Pattern[str]:
    """Compile a user's pattern (standard ``re`` syntax) for matching with a timeout."""
    rx = _REGEX_CACHE.get(pattern)
    if rx is None:
        if len(pattern) > MAX_REGEX_CHARS:
            raise ValueError(f"regex: pattern longer than {MAX_REGEX_CHARS} characters")
        try:
            tree = _re_parser.parse(pattern)
        except re.error as exc:
            raise ValueError(f"regex: {exc}") from None
        except RecursionError:
            raise ValueError("regex: the pattern nests too deeply") from None
        if _unrolled(tree) > MAX_REGEX_UNROLL:
            raise ValueError(
                f"regex: the counted repeats ({{m}}, {{m,n}}) of {pattern!r} are too large; "
                f"they may add up to {MAX_REGEX_UNROLL:,} repetitions"
            )
        try:
            rx = regex.compile(pattern, regex.IGNORECASE, cache_pattern=False)
        except regex.error as exc:
            raise ValueError(f"regex: {exc}") from None
        if len(_REGEX_CACHE) >= 64:
            _REGEX_CACHE.clear()
        _REGEX_CACHE[pattern] = rx
    return rx


def _unrolled(items: Any) -> int:
    """How many items the regex engine lays out for a parsed pattern: a counted repeat writes its body out
    once per required repetition (``{m}``, ``{m,n}``, ``{m,}``: m times), nested repeats multiply."""
    total = 0
    for op, av in items:
        name = str(op)
        if name in ("MAX_REPEAT", "MIN_REPEAT", "POSSESSIVE_REPEAT"):
            low, _high, body = av
            total += (low + 1) * _unrolled(body)
        elif name == "SUBPATTERN":
            total += _unrolled(av[-1])
        elif name == "BRANCH":
            total += sum(_unrolled(b) for b in av[1])
        elif name in ("ASSERT", "ASSERT_NOT"):
            total += _unrolled(av[1])
        elif name == "ATOMIC_GROUP":
            total += _unrolled(av)
        elif name == "GROUPREF_EXISTS":
            total += sum(_unrolled(b) for b in av[1:] if b is not None)
        else:
            total += 1
        if total > MAX_REGEX_UNROLL:
            break
    return total


# --------------------------------------------------------------------------- parsing


@dataclass
class Term:
    text: str
    kind: str  # word | prefix | phrase | substring | regex
    negate: bool = False

    @property
    def key(self) -> tuple[str, str]:
        """What makes two terms the same term."""
        return self.kind, self.text


@dataclass
class ParsedQuery:
    #: Groups of alternatives: every group must match (AND), inside a group one term is enough (OR).
    groups: list[list[Term]] = field(default_factory=list)
    excluded: list[Term] = field(default_factory=list)
    query: SearchQuery = field(default_factory=SearchQuery)
    #: Remarks for the caller's notes, e.g. the seed drawn for ``sort:random``.
    notes: list[str] = field(default_factory=list)
    #: The seed drawn for ``sort:random`` when the query gave none (its note is :func:`random_order_note`).
    drawn_seed: int | None = None
    #: The matching time that the regular expressions of this search may still take.
    regex: RegexBudget = field(default_factory=RegexBudget)

    @property
    def has_text(self) -> bool:
        return bool(self.groups)

    @property
    def terms(self) -> list[Term]:
        """Every term of the groups (not the excluded ones), each once."""
        return list({t.key: t for g in self.groups for t in g}.values())


def _number(text: str, cast: Callable[[str], Any]) -> Any:
    x = cast(text)
    if isinstance(x, float) and not math.isfinite(x):  # nan is never in range, inf no bound
        raise ValueError(text)
    return x


def _split_range(v: str) -> tuple[str, str] | None:
    """``a..b``, ``a–b`` or ``a-b`` (either side may be empty) -> the two sides; None when ``v`` is no range."""
    for sep in ("..", "–"):
        i = v.find(sep)
        if i >= 0:
            return v[:i].strip(), v[i + len(sep) :].strip()
    i = v.find("-", 1)  # a leading "-" is the sign of the first number
    while i > 0:
        # "1e-3" is one number: the "-" of an exponent separates nothing
        if v[i + 1 : i + 2].isdigit() and not (v[i - 1] in "eE" and v[i - 2 : i - 1].isdigit()):
            return v[:i].strip(), v[i + 1 :].strip()
        i = v.find("-", i + 1)
    return None


def _bounds(value: str, name: str, cast: Callable[[str], Any] = int) -> tuple[Any, Any]:
    """``>=3``, ``<5``, ``3..8``, ``3-8``, ``..8``, ``4`` -> (low, high), both inclusive.

    ``>`` and ``<`` are strict: a whole-number bound moves by one, a decimal bound to the next float, so
    ``nec:>1.5`` leaves out a median of exactly 1.5.  A reversed range is an error.
    """
    v = value.strip()
    try:
        for op in (">=", "<=", ">", "<", "="):
            if v.startswith(op):
                x = _number(v[len(op) :], cast)
                if op == ">=":
                    return x, None
                if op == "<=":
                    return None, x
                if op == ">":
                    return (x + 1 if cast is int else math.nextafter(x, math.inf)), None
                if op == "<":
                    return None, (x - 1 if cast is int else math.nextafter(x, -math.inf))
                return x, x
        sides = _split_range(v)
        if sides is None:
            x = _number(v, cast)
            return x, x
        if not sides[0] and not sides[1]:  # "..": a range without either end is no filter
            raise ValueError(v)
        lo = _number(sides[0], cast) if sides[0] else None
        hi = _number(sides[1], cast) if sides[1] else None
    except ValueError:
        raise ValueError(f"{name}: cannot read {value!r} (use e.g. 8, >=8, <8 or 4..16)") from None
    if lo is not None and hi is not None and lo > hi:
        raise ValueError(f"{name}: the range {value!r} is reversed; write {sides[1]}..{sides[0]}")
    return lo, hi


def _spelling(value: str) -> tuple[str | None, str | None]:
    """The two sides of a range filter as written (``>5e-324`` -> (``>5e-324``, None), ``1.5..3`` ->
    (``>=1.5``, ``<=3``), ``4`` -> (``>=4``, ``<=4``)), for messages; call it on a value :func:`_bounds` read."""
    v = value.strip()
    for op in (">=", "<=", ">", "<", "="):
        if v.startswith(op):
            x = v[len(op) :].strip()
            if op == "=":
                return f">={x}", f"<={x}"
            return (f"{op}{x}", None) if op.startswith(">") else (None, f"{op}{x}")
    sides = _split_range(v)
    if sides is None:
        return f">={v}", f"<={v}"
    return (f">={sides[0]}" if sides[0] else None), (f"<={sides[1]}" if sides[1] else None)


def _fmt_bound(x: Any) -> str:
    """A bound as written in a query: ``2``, ``1.5``, ``0.1`` (the shortest form that reads back the same)."""
    if isinstance(x, float):
        text = repr(x + 0.0)  # + 0.0: -0.0 is 0
        return text[:-2] if text.endswith(".0") else text
    return str(x)


def _fmt_side(x: Any, inclusive: str, strict: str, towards: float) -> str:
    """One bound of a range: ``>=1.5``, or ``>1.5`` for the float that :func:`_bounds` made of ``>1.5``.

    ``>x`` is kept as the float right after ``x`` (``math.nextafter``); a bound whose neighbour (``towards``
    the other side) is written shorter is shown in the strict form, which means exactly the same.
    """
    if isinstance(x, float) and math.isfinite(x):
        before = math.nextafter(x, towards)
        if len(_fmt_bound(before)) < len(_fmt_bound(x)):
            return f"{strict}{_fmt_bound(before)}"
    return f"{inclusive}{_fmt_bound(x)}"


def _fmt_range(lo: Any, hi: Any, spelled: tuple[str | None, str | None] = (None, None)) -> str:
    """A range as a filter value: ``4``, ``4..16``, ``>=4``, ``<=16``, ``>1.5`` or ``>1.5 <3`` (strict ends).

    ``spelled`` holds the sides as a filter wrote them (:func:`_spelling`); the others are written anew.
    """
    low = (spelled[0] or _fmt_side(lo, ">=", ">", -math.inf)) if lo is not None else None
    high = (spelled[1] or _fmt_side(hi, "<=", "<", math.inf)) if hi is not None else None
    if low is not None and high is not None:
        if low.startswith(">=") and high.startswith("<="):
            return low[2:] if lo == hi and low[2:] == high[2:] else f"{low[2:]}..{high[2:]}"
        return f"{low} {high}"
    return low or high or ""


def _narrow(
    q: SearchQuery,
    low: str,
    high: str,
    value: str,
    bounds: tuple[Any, Any],
    what: str,
    empty: str = "every bound must hold, so nothing could match",
) -> None:
    """Intersect the range ``low``..``high`` of ``q`` with ``bounds`` (read from ``value`` of the filter
    ``what``).

    A second bound of the same range (``neurons:>=4 neurons:<=16``) or an inline filter next to a structured
    field (``min_neurons=4`` with ``neurons:<=16``) narrows the range; it never replaces the earlier bound.
    Bounds with nothing in common are an error, not an empty result, which names the earlier bounds as they
    were written.  (For ``layer:``, which keeps main spans that touch the layers, the intersection is exact
    too: a span touches both ranges exactly when it touches their common part; two ranges without a common
    part are refused rather than read as "spans both".)
    """
    lo, hi = bounds
    old_lo, old_hi = getattr(q, low), getattr(q, high)
    take_lo = lo is not None and (old_lo is None or lo >= old_lo)
    take_hi = hi is not None and (old_hi is None or hi <= old_hi)
    new_lo, new_hi = (lo if take_lo else old_lo), (hi if take_hi else old_hi)
    if new_lo is not None and new_hi is not None and new_lo > new_hi:
        raise ValueError(
            f"{what} has nothing in common with the other bounds of this search "
            f"({_fmt_range(old_lo, old_hi, _spelled_as(q, low, high))}); {empty}"
        )
    spelling = _spelling(value)
    for name, taken, side in ((low, take_lo, spelling[0]), (high, take_hi, spelling[1])):
        if taken and side:
            q._spelled[name] = side
    setattr(q, low, new_lo)
    setattr(q, high, new_hi)


def _spelled_as(q: SearchQuery, low: str, high: str) -> tuple[str | None, str | None]:
    """The bounds ``low`` and ``high`` of ``q`` as inline filters wrote them (None: not by a filter)."""
    return q._spelled.get(low), q._spelled.get(high)


def _agree(q: SearchQuery, field_name: str, value: bool, what: str, spelled: tuple[str, str]) -> None:
    """Set the yes/no field ``field_name`` of ``q`` to ``value`` (from the filter ``what``).

    Like a range, a yes/no filter narrows the search: next to an earlier one of the same field in the query,
    or the structured field (``curated=true``, the filter bar of the web page), it must agree; ``curated:no``
    after ``curated:yes`` could match nothing and is an error instead of replacing it.  ``spelled`` writes
    the field's yes and no as filters.
    """
    before = getattr(q, field_name)
    if before is not None and before != value:
        raise ValueError(
            f"{what} contradicts {spelled[0] if before else spelled[1]}, which this search already asks for "
            f"(in the query or the {field_name} parameter); nothing could match"
        )
    setattr(q, field_name, value)


#: How each list filter is written, for the message when one lists nothing (``class:,``).
_EXAMPLES = {
    "id": "id:228121,213330",
    "in": "in:prompts",
    "class": "class:grammar,topic",
    "cls": "cls:grammar,topic",
}


def _yes(value: str, name: str) -> bool:
    v = value.strip().lower()
    if v in ("1", "yes", "y", "true", "on", "ja"):
        return True
    if v in ("0", "no", "n", "false", "off", "nein"):
        return False
    raise ValueError(f"{name}: use yes or no, not {value!r}")


def _gamma_list(value: str, name: str) -> list[int | float]:
    """``64,256`` or ``0.5``: whole gammas as ``int``, fractional ones (a local release) as ``float``."""
    out: list[int | float] = []
    for part in value.split(","):
        part = part.strip()
        if not part:
            continue
        number = as_gamma(part)
        if number is None or number <= 0:
            raise ValueError(f"{name}: {part!r} is not a number")
        out.append(number)
    if not out:
        raise ValueError(f"{name}: no value given")
    return out


def _resolve_classes(values: Iterable[str], class_id: Callable[[str], str | None] | None) -> list[str]:
    """Class ids for ids, names or aliases (``grammar``, ``Token suppression``, ``suppression``)."""
    out: list[str] = []
    for v in values:
        v = v.strip()
        if not v:
            continue
        cid = class_id(v) if class_id else v
        if cid is None:
            raise ValueError(f"class: unknown class {v!r}")
        if cid not in out:
            out.append(cid)
    return out


def _extend(q: SearchQuery, name: str, values: list[Any]) -> None:
    """Append to a list field of ``q`` in place (a long query must not copy the list again for every token)."""
    current = getattr(q, name)
    if current is None:
        setattr(q, name, list(values))
    else:
        current.extend(values)


FILTER_KEYS = (
    "id",
    "class",
    "cls",
    "gamma",
    "neurons",
    "size",
    "layers",
    "layer",
    "span",
    "prompts",
    "nec",
    "suff",
    "curated",
    "has",
    "lacks",
    "neuron",
    "in",
    "sort",
    "seed",
    "match",
)
#: The only filter that can be negated (``-class:topic``, ``NOT class:topic``).
_NEGATABLE = ("class", "cls")
#: Filters that keep no community out: they order the hits or say how the terms match, wherever they stand.
#: OR and NOT do not see them (``plural OR seed:5`` is ``plural OR`` and ``plural NOT seed:5`` is ``plural NOT``,
#: each in the order of seed 5), so that a seed added to a query to page through it (as its notes say) never
#: meets an operator at the end of the query; ``-seed:5`` is still an error.
OPTION_KEYS = frozenset({"sort", "seed", "match"})

_TOKEN = re.compile(r'(-?)"([^"]*)"|(\S+)')
_NEURON_SHAPE = re.compile(r"^L\d{1,3}(?::|/N|_N|\.)\d{1,6}$", re.IGNORECASE)
_ID_SHAPE = re.compile(r"^(?:#c/|#|c/)?(\d{1,10})$")
#: ``key:value`` or ``-key:value`` where the key is a word of letters: a filter, or a mistyped one.
_FILTER_SHAPE = re.compile(r"(-?)([^\W\d_]+):(.*)", re.DOTALL)


def plain_id(ref: str) -> str:
    """A community id as written in a query (``228121``, ``#228121``, ``c/228121``, ``#c/228121``) -> ``228121``."""
    v = ref.strip()
    v = v[1:] if v.startswith("#") else v
    return v[2:] if v.startswith("c/") else v


def _unknown_filter(key: str, val: str) -> bool:
    """``frobnicate:1`` reads as a filter; ``http://x``, ``std::map``, ``Q:A`` and ``note:`` read as text."""
    return len(key) > 1 and bool(val) and not val.startswith(("/", ":", "\\"))


def apply_filter(
    q: SearchQuery,
    key: str,
    val: str,
    class_id: Callable[[str], str | None] | None = None,
    *,
    negate: bool = False,
) -> None:
    """Set the field of ``q`` that the inline filter ``key:val`` names (raises ValueError on a bad value).

    ``negate`` (``-key:val``, ``NOT key:val``) leaves the named classes out; no other filter can be negated.
    """
    key = key.lower()
    if negate and key not in _NEGATABLE:
        raise ValueError(f"-{key}: only class can be negated (e.g. -class:grammar)")
    if not val:
        raise ValueError(f"{key}: no value given (write the value right after the colon, e.g. {key}:…)")
    if len(val) > MAX_VALUE_CHARS:
        raise ValueError(f"{key}: the value is longer than {MAX_VALUE_CHARS} characters")
    if key in ("id", "in", *_NEGATABLE) and not any(v.strip() for v in val.split(",")):
        # "class:," lists nothing: silently read as no filter, it would widen the search to everything
        raise ValueError(f"{key}: no value given (e.g. {_EXAMPLES[key]})")
    if key == "id":
        _extend(q, "ids", [plain_id(v) for v in val.split(",") if v.strip()])
    elif key in _NEGATABLE:
        _extend(q, "exclude_classes" if negate else "classes", _resolve_classes(val.split(","), class_id))
    elif key == "gamma":
        _extend(q, "gammas", _gamma_list(val, "gamma"))
    elif key in ("neurons", "size"):
        _narrow(q, "min_neurons", "max_neurons", val, _bounds(val, key), f"{key}:{val}")
    elif key == "layers":
        _narrow(q, "min_layers", "max_layers", val, _bounds(val, key), f"{key}:{val}")
    elif key in ("layer", "span"):
        within = key == "span"
        bounds = _bounds(val, key)
        if (q.layer_from is not None or q.layer_to is not None) and q.span_within != within:
            raise ValueError(
                f"{key}:{val} cannot be combined with {'layer:' if within else 'span:'} "
                f"({_fmt_range(q.layer_from, q.layer_to, _spelled_as(q, 'layer_from', 'layer_to'))}): layer: "
                "keeps communities whose main span touches the layers, span: those whose main span lies inside "
                "them; use one of the two"
            )
        q.span_within = within
        _narrow(
            q,
            "layer_from",
            "layer_to",
            val,
            bounds,
            f"{key}:{val}",
            "every bound must hold, so nothing could match" if within else "write one layer: range",
        )
    elif key == "prompts":
        _narrow(q, "min_prompts", "max_prompts", val, _bounds(val, key), f"{key}:{val}")
    elif key == "nec":
        _narrow(q, "min_nec", "max_nec", val, _bounds(val, key, float), f"{key}:{val}")
    elif key == "suff":
        _narrow(q, "min_suff", "max_suff", val, _bounds(val, key, float), f"{key}:{val}")
    elif key == "curated":
        _agree(q, "curated", _yes(val, key), f"{key}:{val}", ("curated:yes", "curated:no"))
    elif key in ("has", "lacks"):
        if val.lower() not in ("detail", "details", "mirrored", "mirror"):
            raise ValueError(f"{key}: only 'detail' is known (has:detail = detail file is mirrored)")
        _agree(q, "mirrored", key == "has", f"{key}:{val}", ("has:detail", "lacks:detail"))
    elif key == "neuron":
        parse_neuron(val)  # validates
        _extend(q, "neurons", [val])
    elif key == "in":
        q.scopes = SearchQuery._scopes([s for s in val.split(",") if s.strip()])
    elif key == "sort":
        q.sort = SearchQuery._sort(val)
    elif key == "seed":
        try:
            q.seed = int(val)
        except ValueError:
            raise ValueError(f"seed: {val!r} is not a whole number") from None
    elif key == "match":
        q.match = SearchQuery._match(val)
    else:  # pragma: no cover - guarded by FILTER_KEYS
        raise ValueError(f"unknown filter {key!r}")


def _or_refused(what: str) -> ValueError:
    """The error for an OR next to something it cannot join (``what`` says what that is)."""
    return ValueError(f"OR joins words and phrases; {what}")


def parse_query(
    query: SearchQuery,
    class_id: Callable[[str], str | None] | None = None,
    is_id: Callable[[str], bool] | None = None,
    *,
    regex_seconds: float | None = None,
    regex_budget: RegexBudget | None = None,
) -> ParsedQuery:
    """Split ``query.q`` into text terms and inline filters (the filters are applied to a copy of ``query``).

    ``#228121`` and ``c/228121`` always name a community; a bare number does only when ``is_id`` says
    such a community exists (otherwise it is searched as text).  Repeated terms count once.

    ``regex_seconds`` is the matching time the regular expressions of this search may take in total
    (default :data:`DEFAULT_REGEX_SECONDS`); pass ``regex_budget`` instead to share one budget between
    several searches.  ``sort:random`` without a seed draws one and names it in ``notes``.
    """
    text = query.q or ""
    if len(text) > MAX_QUERY_CHARS:
        raise ValueError(f"the query has {len(text):,} characters; at most {MAX_QUERY_CHARS:,} are allowed")
    # A query pasted from Markdown for GFM views may hold its word joiners ("https:\u2060//…"): they are
    # nothing, also where they would split a filter or a regular expression.
    text = _JOINERS.sub("", text)
    q = query.model_copy(deep=True)
    q.q = ""
    if class_id is not None:
        # structured classes (REST ``class=``, request bodies) take ids, names and aliases like ``class:``
        if q.classes:
            q.classes = _resolve_classes(q.classes, class_id)
        if q.exclude_classes:
            q.exclude_classes = _resolve_classes(q.exclude_classes, class_id)
    budget = regex_budget or RegexBudget(DEFAULT_REGEX_SECONDS if regex_seconds is None else regex_seconds)
    parsed = ParsedQuery(query=q, regex=budget)
    _apply_match(q, text)
    pending_or = False
    pending_not = False
    #: The token before, for an OR right after it: None at the start of the query, "" a word or phrase that OR
    #: joins with the next one, otherwise why OR cannot join it (a filter, a neuron, an id, an excluded term).
    before: str | None = None
    counted: set[tuple[str, str]] = set()  # the terms as written (their unescaped forms are not counted)
    sort_named = False  # the query text names its order (sort:…), even the default one

    def not_joinable(what: str) -> None:
        """A token that OR cannot join: refused right after an OR, and remembered for an OR right after it.
        Read silently, such an OR would join nothing, or the next word instead (``a OR class:x b``)."""
        nonlocal before
        if pending_or:
            raise _or_refused(what)
        before = what

    for m in _TOKEN.finditer(text):
        neg_quote, quoted, bare = m.group(1), m.group(2), m.group(3)
        if bare == "OR":
            if before or pending_not:
                raise _or_refused(before or "NOT stands right before the word or phrase it leaves out")
            # at the start of the query (and at its end, below) an OR joins nothing and changes nothing
            pending_or = pending_or or before == ""
            continue
        if bare == "NOT":
            pending_not = True
            continue
        term: Term | None = None
        plain: Term | None = None  # the term without Markdown's escapes, as an alternative
        if quoted is not None:
            folded = fold(quoted)
            if not folded:
                continue  # an empty phrase is nothing (a NOT before it waits for the next term)
            by_not, pending_not = pending_not, False
            negate = bool(neg_quote) or by_not
            if q.match == "regex":
                term = Term(quoted, "regex", negate=negate)
            else:
                kind = "substring" if q.match == "substring" else "phrase"
                term = Term(folded, kind, negate=negate)
                unescaped = fold(_MD_ESCAPED.sub(r"\1", quoted))
                if unescaped and unescaped != folded:
                    plain = Term(unescaped, kind, negate=negate)
        else:
            tok = bare
            # inline filter key:value (no space after the colon); -class:… and NOT class:… leave classes out
            fm = None if _NEURON_SHAPE.match(tok) else _FILTER_SHAPE.fullmatch(tok)
            # An option (OPTION_KEYS) keeps no community out: a NOT before it waits for the next term, as an OR
            # joins across it (``plural NOT seed:5 verb`` leaves verb out, in the order of seed 5).
            option = fm is not None and not fm.group(1) and fm.group(2).lower() in OPTION_KEYS
            by_not, pending_not = (False, pending_not) if option else (pending_not, False)
            negate = by_not
            if fm is not None:
                minus, key, val = fm.groups()
                is_filter = key.lower() in FILTER_KEYS
                if is_filter and not (key.lower() in OPTION_KEYS and not (negate or minus)):
                    not_joinable(
                        f"{tok} is a filter, and every filter applies to the whole search (class:, gamma: and "
                        "id: take alternatives themselves: class:grammar,topic)"
                    )
                if key.lower() == "match" and not (negate or minus):
                    continue  # applied to the whole query by _apply_match
                if is_filter:
                    apply_filter(q, key, val, class_id, negate=negate or bool(minus))
                    sort_named = sort_named or key.lower() == "sort"
                    continue
                if q.match != "regex" and _unknown_filter(key, val):
                    raise ValueError(
                        f"unknown filter {key + ':'!r} in {tok!r}; the filters are "
                        f"{', '.join(k + ':' for k in FILTER_KEYS)} (to search for the text itself, "
                        "put it in quotes)"
                    )
            if not negate:  # a negated neuron or id is text, like -L2:1857
                if _NEURON_SHAPE.match(tok):
                    not_joinable(
                        f"{tok} is a neuron, and every neuron named must be in the community (search for each "
                        "neuron on its own)"
                    )
                    _extend(q, "neurons", [tok])
                    continue
                idm = _ID_SHAPE.match(tok)
                if idm and (tok.startswith(("#", "c/")) or (is_id is not None and is_id(idm.group(1)))):
                    not_joinable(
                        f"{tok} names a community, and ids keep only the communities they name (several ids "
                        "find any of them without OR: id:228121,213330)"
                    )
                    _extend(q, "ids", [idm.group(1)])
                    continue
            if tok.startswith("-") and len(tok) > 1 and (tok[1].isalnum() or tok[1] == '"'):
                negate, tok = True, tok[1:]
            if q.match == "regex":
                term = Term(tok, "regex", negate)
            else:
                term = _bare_term(tok, q.match, negate)
                unescaped = _MD_ESCAPED.sub(r"\1", tok)
                if unescaped != tok:
                    # Markdown writes a star of the text as \*: unescaped, it is that character (a substring),
                    # not the prefix operator (bold\* must not find every word that starts with "bold")
                    plain = (
                        Term(fold(unescaped), "substring", negate)
                        if _ends_in_escaped_star(tok)
                        else _bare_term(unescaped, q.match, negate)
                    )
        if term is None or not term.text:
            continue
        terms = [term] if plain is None or not plain.text or plain.key == term.key else [term, plain]
        counted.add(term.key)
        if term.negate:
            not_joinable(f"{'NOT ' if by_not else ''}{m.group(0)} leaves a term out, which OR cannot join")
            parsed.excluded.extend(terms)
            continue
        if pending_or and parsed.groups:
            parsed.groups[-1].extend(terms)
        else:
            parsed.groups.append(terms)  # the unescaped form is an alternative: either may match
        pending_or = False
        before = ""
    _merge_repeats(parsed)
    if len(counted) > MAX_TERMS:
        raise ValueError(
            f"the query has {len(counted)} different search terms; at most {MAX_TERMS} are allowed"
        )
    if q.seed is not None and q.sort != "random":
        if q.sort == "relevance" and not sort_named and "sort" not in query.model_fields_set:
            # A seed orders nothing but sort:random: a query that keeps the seed of a random order (as every
            # page of one says to) and asks for no other order goes on in that order, also where the order was
            # a parameter of the first page that the next one does not repeat.  A sort the caller gave (the
            # parameter or field sort, even sort=relevance) is an order asked for: the note below says so.
            q.sort = "random"
        else:  # another order was asked for: the seed does nothing, and the answer says so
            parsed.notes.append(
                f"seed:{q.seed} orders only sort:random; this answer is sorted by {q.sort} (leave out the "
                "other sort, or add sort:random, to page through the random order)"
            )
    if q.sort == "random" and q.seed is None:
        q.seed = parsed.drawn_seed = secrets.randbelow(1_000_000)
        parsed.notes.append(random_order_note(q.seed))
    return parsed


def random_order_note(seed: int, *, paged: bool = True) -> str:
    """The note on the seed drawn for ``sort:random``: how to page through or repeat its order (``paged``), or
    for an answer that holds every hit at once (an export) how to repeat it."""
    again = "page through or repeat this order" if paged else "repeat this order"
    return f"random order, seed {seed}; add seed:{seed} to the query to {again}"


def _bare_term(tok: str, match: str, negate: bool) -> Term:
    """The term of a word of the query outside quotes (not a filter): a word, a prefix (``plur*``) or, for
    anything that is no plain word or with ``match:substring``, a substring."""
    if match == "substring" or not _WORD.fullmatch(tok.rstrip("*")):
        if tok.endswith("*") and _WORD.fullmatch(tok[:-1] or "-"):
            return Term(fold(tok[:-1]), "prefix", negate)
        return Term(fold(tok), "substring", negate)
    if tok.endswith("*"):
        return Term(fold(tok[:-1]), "prefix", negate)
    return Term(fold(tok), "word", negate)


def _apply_match(q: SearchQuery, text: str) -> None:
    """Set ``q.match`` from the query's ``match:`` filters before any term is read.

    ``match:`` says how every bare term of the query matches, so ``s.ppress match:regex`` must read
    ``s.ppress`` as a regular expression just like ``match:regex s.ppress``; the last ``match:`` wins.
    A NOT before it does not negate it but waits for the next term (:data:`OPTION_KEYS`); ``-match:…`` is
    left to the main pass, which refuses it.
    """
    for m in _TOKEN.finditer(text):
        tok = m.group(3)
        if tok is None or _NEURON_SHAPE.match(tok):  # a quoted phrase, or a neuron
            continue
        fm = _FILTER_SHAPE.fullmatch(tok)
        if fm is not None and not fm.group(1) and fm.group(2).lower() == "match":
            apply_filter(q, "match", fm.group(3))


def _merge_repeats(parsed: ParsedQuery) -> None:
    """Count a repeated term once: inside a group, as a whole group, and among the excluded terms."""
    groups: list[list[Term]] = []
    seen: set[frozenset[tuple[str, str]]] = set()
    for group in parsed.groups:
        unique = list({t.key: t for t in group}.values())
        signature = frozenset(t.key for t in unique)
        if signature not in seen:
            seen.add(signature)
            groups.append(unique)
    parsed.groups = groups
    parsed.excluded = list({t.key: t for t in parsed.excluded}.values())


# --------------------------------------------------------------------------- matching one term


def _is_word(ch: str) -> bool:
    """The character class ``\\w`` of the re module (letters, digits and the underscore of any script)."""
    return ch.isalnum() or ch == "_"


def _bounded(needle: str, *, end: bool = True) -> Callable[[str], bool]:
    """Does a text contain ``needle`` beginning (and, with ``end``, stopping) on a word boundary wherever its
    first (last) character is part of a word?  ``art`` is not found in ``start``, ``'s`` is in ``team's``.

    The same as the pattern ``(?<!\\w)needle(?!\\w)``, but it jumps from one occurrence to the next with
    ``str.find``, which stays fast on long texts.
    """
    n = len(needle)
    check_start = _is_word(needle[0])
    check_end = end and _is_word(needle[-1])

    def test(text: str) -> bool:
        i = text.find(needle)
        while i >= 0:
            if (not check_start or i == 0 or not _is_word(text[i - 1])) and (
                not check_end or i + n == len(text) or not _is_word(text[i + n])
            ):
                return True
            i = text.find(needle, i + 1)
        return False

    return test


def _term_test(term: Term, budget: RegexBudget) -> Callable[[str], bool]:
    """Does a text contain ``term``?  Words and phrases on word boundaries, prefixes at word starts.

    A regular expression is tested on the original text (it ignores case, nothing else: its accents,
    line breaks and spaces mean what they say); every other kind on the folded text (see :func:`fold`).
    """
    needle = term.text
    if term.kind == "regex":
        rx = _regex(needle)
        return lambda text: budget.search(rx, text) is not None
    if term.kind == "substring":
        return lambda text: needle in text
    return _bounded(needle, end=term.kind != "prefix")


@dataclass
class _Prepared:
    """A term made ready for one search: looked up, expanded and compiled once, not once per community."""

    term: Term
    #: Does a text (a label field, a prompt; folded unless the term is a regular expression) contain the term?
    test: Callable[[str], bool]
    #: Word and prefix terms: community id -> (BM25 score over the labels, bit mask of the fields matched).
    scores: dict[str, tuple[float, int]] | None = None


# --------------------------------------------------------------------------- the index


class SearchIndex:
    """BM25 over the texts of every community, plus filters, sorting and facets.

    Word and prefix terms are looked up in an inverted index (word -> communities), so a search costs time
    in proportion to the matches of its words, not to the number of communities times its terms.
    """

    k1 = 1.2
    b = 0.75

    def __init__(self, docs: Iterable[Doc]):
        self.docs: dict[str, Doc] = {}
        self._len: dict[str, float] = {}
        self._df: Counter[str] = Counter()
        self._folded: dict[str, dict[str, str]] = {}
        #: word -> {community id: (field-weighted term frequency, bit mask of the fields it occurs in)}
        self._postings: dict[str, dict[str, tuple[float, int]]] = {}
        #: field name -> its bit in those masks (in the order the fields first appear)
        self._bits: dict[str, int] = {}
        #: Prompt texts of a community, each filled when a search first needs it:
        #: folded and joined by newlines (a folded text has none, so no phrase or substring matches across two
        #: prompts), and their distinct words as " word word … " (for word and prefix terms).  Regular
        #: expressions read the original texts one by one.
        self._prompt_blob: dict[str, str] = {}
        self._prompt_words: dict[str, str] = {}
        #: Words whose postings this index may change in place: all of them (None) in an index made from
        #: scratch; in a copy made by :meth:`updated` only those it copied (it shares the others).
        self._own: set[str] | None = None
        for d in docs:
            self._add(d)
        self._refresh()

    def _refresh(self) -> None:
        self._avg = (sum(self._len.values()) / len(self._len)) if self._len else 1.0
        self._vocab = sorted(self._df)
        self._norm = {
            cid: self.k1 * (1 - self.b + self.b * length / self._avg) for cid, length in self._len.items()
        }

    def _add(self, d: Doc) -> None:
        self.docs[d.cid] = d
        folded: dict[str, str] = {}
        found: dict[str, list[Any]] = {}  # word -> [weighted term frequency, field mask]
        length = 0.0
        for name, text in d.fields.items():
            if not text:
                continue
            f = fold(text)
            folded[name] = f
            ws = _WORD.findall(f)
            weight = FIELD_WEIGHTS.get(name, 1.0)
            bit = self._bits.setdefault(name, 1 << len(self._bits))
            for w, count in Counter(ws).items():
                entry = found.get(w)
                if entry is None:
                    found[w] = [weight * count, bit]
                else:
                    entry[0] += weight * count
                    entry[1] |= bit
            length += weight * len(ws)
        self._folded[d.cid] = folded
        self._len[d.cid] = max(length, 1.0)
        for w, (wtf, mask) in found.items():
            self._posting(w)[d.cid] = (wtf, mask)
        self._df.update(found.keys())

    def _posting(self, word: str) -> dict[str, tuple[float, int]]:
        """The posting of ``word`` to change, copied first while it is shared with another index."""
        posting = self._postings.get(word)
        if posting is None or (self._own is not None and word not in self._own):
            posting = self._postings[word] = dict(posting or {})
            if self._own is not None:
                self._own.add(word)
        return posting

    def _remove(self, cid: str) -> None:
        """Take one community's texts out (part of :meth:`updated`)."""
        old = self._folded.pop(cid, None)
        if old is not None:
            for w in {w for text in old.values() for w in _WORD.findall(text)}:
                if w in self._postings:
                    posting = self._posting(w)
                    posting.pop(cid, None)
                    if not posting:
                        del self._postings[w]
                self._df[w] -= 1
                if self._df[w] <= 0:
                    del self._df[w]
        self.docs.pop(cid, None)
        self._len.pop(cid, None)
        for cache in (self._prompt_blob, self._prompt_words):
            cache.pop(cid, None)

    def updated(self, docs: Iterable[Doc]) -> SearchIndex:
        """A copy in which ``docs`` replace the texts of their communities (after detail files arrived).

        This index stays as it is, so searches that run on it meanwhile are not disturbed; the copy
        shares the postings of every word the change leaves alone.  That costs time in proportion to
        the vocabulary and the changed texts, not to every text of every community.
        """
        new = copy.copy(self)
        new.docs = dict(self.docs)
        new._len = dict(self._len)
        new._df = Counter(self._df)
        new._folded = dict(self._folded)
        new._postings = dict(self._postings)
        new._bits = dict(self._bits)
        new._prompt_blob = dict(self._prompt_blob)
        new._prompt_words = dict(self._prompt_words)
        new._own = set()
        for d in docs:
            new._remove(d.cid)
            new._add(d)
        new._refresh()
        return new

    # ------------------------------------------------------------------ term matching

    def _idf(self, word: str) -> float:
        n = len(self._len) or 1
        df = self._df.get(word, 0)
        return math.log(1 + (n - df + 0.5) / (df + 0.5))

    def _expand(self, term: Term) -> list[tuple[str, float]]:
        """Index words a word/prefix term stands for, with a weight (whole word 1.0, word start 0.5)."""
        if term.kind == "word":
            out = [(term.text, 1.0)] if term.text in self._df else []
            if len(term.text) >= 3:
                out += [(w, 0.5) for w in self._prefixed(term.text) if w != term.text]
            return out
        if term.kind == "prefix":
            return [(w, 1.0) for w in self._prefixed(term.text)]
        return []

    def _prefixed(self, prefix: str) -> list[str]:
        i = bisect.bisect_left(self._vocab, prefix)
        out = []
        while i < len(self._vocab) and self._vocab[i].startswith(prefix):
            out.append(self._vocab[i])
            i += 1
            if len(out) >= 500:
                break
        return out

    def _prepare(self, term: Term, budget: RegexBudget) -> _Prepared:
        prepared = _Prepared(term, _term_test(term, budget))
        if term.kind in ("word", "prefix"):
            scores: dict[str, tuple[float, int]] = {}
            factor = self.k1 + 1
            for word, weight in self._expand(term):
                posting = self._postings.get(word)
                if not posting:
                    continue
                w = weight * self._idf(word)
                for cid, (wtf, mask) in posting.items():
                    s = w * wtf * factor / (wtf + self._norm[cid])
                    before = scores.get(cid)
                    scores[cid] = (s, mask) if before is None else (before[0] + s, before[1] | mask)
            prepared.scores = scores
        return prepared

    def _in_prompts(self, cid: str, p: _Prepared) -> bool:
        """Does one of the community's prompt texts contain the term?  (Each text is folded once per index.)"""
        doc = self.docs.get(cid)
        if doc is None or not doc.prompts:
            return False
        if p.term.kind == "regex":  # on the original texts, one by one
            return any(p.test(t) for _, t in doc.prompts)
        blob = self._prompt_blob.get(cid)
        if blob is None:
            blob = self._prompt_blob[cid] = "\n".join(fold(t) for _, t in doc.prompts)
        kind, needle = p.term.kind, p.term.text
        if kind in ("word", "prefix", "phrase") and _WORD.fullmatch(needle):
            # a whole word (a one-word phrase is one too) or a word start: look it up among the distinct words
            vocab = self._prompt_words.get(cid)
            if vocab is None:
                vocab = self._prompt_words[cid] = f" {' '.join(set(_WORD.findall(blob)))} "
            return (f" {needle}" if kind == "prefix" else f" {needle} ") in vocab
        return p.test(blob)

    def _score(self, cid: str, p: _Prepared, prompts: bool) -> tuple[float, list[str]]:
        """Score of one prepared term in one community and the fields it matched in (0 = no match)."""
        matched: list[str] = []
        score = 0.0
        if p.scores is not None:
            hit = p.scores.get(cid)
            if hit is not None:
                score, mask = hit
                matched = [name for name, bit in self._bits.items() if mask & bit]
        else:
            if p.term.kind == "regex":  # the original texts (see _term_test)
                doc = self.docs.get(cid)
                texts = {n: t for n, t in doc.fields.items() if t} if doc is not None else {}
            else:
                texts = self._folded.get(cid, {})
            for name, text in texts.items():
                if p.test(text):
                    score += FIELD_WEIGHTS.get(name, 1.0)
                    matched.append(name)
        if prompts and self._in_prompts(cid, p):
            score += 0.3
            matched.append("prompts")
        return score, matched

    # ------------------------------------------------------------------ search

    def run(
        self,
        parsed: ParsedQuery,
        candidates: list[CommunitySummary],
        *,
        prompts: bool = False,
    ) -> list[tuple[CommunitySummary, float | None, list[str]]]:
        """Text-match ``candidates`` (already filtered).  Without text every candidate matches (score None).

        The labels are always searched; with the ``prompts`` scope (and ``prompts=True``: the prompt texts
        are loaded) the prompt texts of mirrored communities count as well.
        """
        with_prompts = prompts and "prompts" in (parsed.query.scopes or ())
        prepared: dict[tuple[str, str], _Prepared] = {}
        for t in [*parsed.excluded, *(t for g in parsed.groups for t in g)]:
            if t.key not in prepared:
                prepared[t.key] = self._prepare(t, parsed.regex)
        excluded = [prepared[t.key] for t in parsed.excluded]
        groups = [[prepared[t.key] for t in g] for g in parsed.groups]
        out: list[tuple[CommunitySummary, float | None, list[str]]] = []
        for c in candidates:
            # excluded terms: any match anywhere removes the community
            if any(self._score(c.id, p, with_prompts)[0] > 0 for p in excluded):
                continue
            if not groups:
                out.append((c, None, []))
                continue
            total = 0.0
            fields: list[str] = []
            ok = True
            for group in groups:
                best = 0.0
                for p in group:
                    s, m = self._score(c.id, p, with_prompts)
                    if s > 0:
                        best = max(best, s)
                        fields.extend(x for x in m if x not in fields)
                if best <= 0:
                    ok = False
                    break
                total += best
            if ok:
                out.append((c, total, fields))
        return out

    def snippet(self, cid: str, parsed: ParsedQuery, fields: list[str], width: int = 160) -> str | None:
        """The first matching field (in ranking order) cut around the first match, the match marked «…»."""
        if not parsed.has_text:
            return None
        doc = self.docs.get(cid)
        if doc is None:
            return None
        order = sorted((f for f in fields if f in doc.fields), key=lambda f: -FIELD_WEIGHTS.get(f, 1.0))
        terms = parsed.terms
        folded = self._folded.get(cid, {})
        for name in order:
            text = doc.fields[name]
            span = _find(text, terms, parsed.regex, folded.get(name))
            if span is None:
                continue
            return _mark(text, span, width)
        return None

    def prompt_matches(self, cid: str, parsed: ParsedQuery, limit: int = 3) -> list[PromptMatch]:
        doc = self.docs.get(cid)
        if doc is None or not parsed.has_text:
            return []
        terms = parsed.terms
        # the folded prompts that matching used (the blob has one line per prompt): a prompt without a match
        # is passed over at once
        blob = self._prompt_blob.get(cid)
        folded: list[str | None] = blob.split("\n") if blob is not None else []
        if len(folded) != len(doc.prompts):
            folded = [None] * len(doc.prompts)
        out = []
        for (pid, text), quick in zip(doc.prompts, folded, strict=True):
            span = _find(text, terms, parsed.regex, quick)
            if span is not None:
                out.append(PromptMatch(prompt_id=pid, snippet=_mark(text, span, 160)))
                if len(out) >= limit:
                    break
        return out


def _find(
    text: str, terms: list[Term], budget: RegexBudget | None = None, folded: str | None = None
) -> tuple[int, int] | None:
    """Position of the first match of any term in the original ``text``.

    A regular expression is searched in the original text (as in matching); every other kind of term in the
    folded text, as matching does, and its position is then mapped back to the original text: ``zurich``
    marks «Zürich».  ``folded`` (``fold(text)``, when the caller has it) skips that work for a text that
    contains none of the terms.
    """
    best: tuple[int, int] | None = None
    for t in terms:
        if t.kind == "regex":
            m = (budget or RegexBudget()).search(_regex(t.text), text)
            if m and (best is None or m.start() < best[0]):
                best = (m.start(), m.end())
    plain = [t for t in terms if t.kind != "regex"]
    if plain:
        span = _find_folded(text, plain, folded)
        if span is not None and (best is None or span[0] < best[0]):
            best = span
    return best


def _first(text: str, terms: list[Term], flags: int = 0) -> tuple[int, int] | None:
    """Span of the first match of any (word, prefix, phrase or substring) term in ``text``."""
    best: tuple[int, int] | None = None
    for t in terms:
        if t.kind == "word":
            m = re.search(r"(?<!\w)" + re.escape(t.text) + r"(?!\w)", text, flags) or (
                re.search(r"(?<!\w)" + re.escape(t.text), text, flags) if len(t.text) >= 3 else None
            )
        elif t.kind == "prefix":
            m = re.search(r"(?<!\w)" + re.escape(t.text), text, flags)
        else:
            pattern = r"\s+".join(re.escape(p) for p in t.text.split())
            if t.kind == "phrase":  # on word boundaries, as in matching
                if _WORD.match(t.text[:1]):
                    pattern = r"(?<!\w)" + pattern
                if _WORD.match(t.text[-1:]):
                    pattern += r"(?!\w)"
            m = re.search(pattern, text, flags)
        if m and (best is None or m.start() < best[0]):
            best = (m.start(), m.end())
    return best


def _find_folded(text: str, terms: list[Term], folded: str | None) -> tuple[int, int] | None:
    """Where the (folded) ``terms`` match the folded ``text``, as a span of the original ``text``."""
    if text.isascii():  # folding only lowers it and collapses its whitespace: search the text itself
        return _first(text, terms, re.IGNORECASE)
    if folded is not None and _first(folded, terms) is None:
        return None  # none of the terms is in this text: no need to map it
    chars, where = _fold_positions(text)
    span = _first(chars, [Term(t.text.replace("ς", "σ"), t.kind) for t in terms])
    if span is None:
        return None
    start, end = where[span[0]], where[span[1] - 1] + 1
    while end < len(text) and unicodedata.combining(text[end]):  # the accents of the last letter go with it
        end += 1
    return start, end


def _fold_positions(text: str) -> tuple[str, list[int]]:
    """``fold(text)`` (a final ς written σ) and, for each of its characters, the index of the character of
    ``text`` it comes from, so that a match in the folded text can be marked in the original one.

    Folded one character at a time, which gives :func:`fold`'s text: the decomposition of each character,
    without its accents, lower-cased (only the final sigma of a word depends on the next character).
    """
    out: list[str] = []
    where: list[int] = []
    gap = -1  # where a run of whitespace began that is not written yet
    for i, ch in enumerate(text):
        if _JOINERS.match(ch):
            continue
        for c in unicodedata.normalize("NFKD", ch):
            if unicodedata.combining(c):
                continue
            for low in c.lower():
                if low.isspace():
                    if gap < 0:
                        gap = i
                    continue
                if gap >= 0 and out:  # whitespace inside the text becomes one space
                    out.append(" ")
                    where.append(gap)
                gap = -1
                out.append("σ" if low == "ς" else low)
                where.append(i)
    return "".join(out), where


def _mark(text: str, span: tuple[int, int], width: int) -> str:
    a, b = span
    start = max(0, a - width // 2)
    end = min(len(text), b + width // 2)
    piece = text[start:a] + "«" + text[a:b] + "»" + text[b:end]
    piece = " ".join(piece.split())
    return ("…" if start > 0 else "") + piece + ("…" if end < len(text) else "")


# --------------------------------------------------------------------------- filters and sorting


def filter_communities(
    communities: Iterable[CommunitySummary],
    q: SearchQuery,
    *,
    mirrored: Callable[[str], bool],
    neuron_members: Callable[[NeuronRef], set[str]] | None = None,
) -> list[CommunitySummary]:
    """The communities that pass every structured filter of ``q`` (text is matched later)."""
    ids = {plain_id(str(i)) for i in q.ids} if q.ids else None
    classes = set(q.classes) if q.classes else None
    left_out = set(q.exclude_classes) if q.exclude_classes else None
    gammas = set(q.gammas) if q.gammas else None
    need: set[str] | None = None
    if q.neurons:
        if neuron_members is None:
            need = set()
        else:
            for ref in q.neurons:
                members = neuron_members(parse_neuron(ref))
                need = members if need is None else need & members
    out = []
    for c in communities:
        if ids is not None and c.id not in ids:
            continue
        if classes is not None and c.class_id not in classes:
            continue
        if left_out is not None and c.class_id in left_out:
            continue
        if gammas is not None and not (set(c.gammas or [c.gamma]) & gammas):
            continue
        if not _within(c.n_neurons, q.min_neurons, q.max_neurons):
            continue
        if not _within(c.n_layers, q.min_layers, q.max_layers):
            continue
        if not _within(c.n_prompts, q.min_prompts, q.max_prompts):
            continue
        if not _within(c.nec_med, q.min_nec, q.max_nec):
            continue
        if not _within(c.suff_med, q.min_suff, q.max_suff):
            continue
        if q.layer_from is not None or q.layer_to is not None:
            lo = c.layer_min if c.layer_min is not None else c.total.layer_min
            hi = c.layer_max if c.layer_max is not None else c.total.layer_max
            if lo is None or hi is None:
                continue
            a = q.layer_from if q.layer_from is not None else -(10**9)
            b = q.layer_to if q.layer_to is not None else 10**9
            if q.span_within:
                if lo < a or hi > b:
                    continue
            elif hi < a or lo > b:
                continue
        if q.curated is not None and bool(c.curated) != q.curated:
            continue
        if q.mirrored is not None and mirrored(c.id) != q.mirrored:
            continue
        if need is not None and c.id not in need:
            continue
        out.append(c)
    return out


def _within(value: float | int | None, lo: float | int | None, hi: float | int | None) -> bool:
    if lo is None and hi is None:
        return True
    if value is None:
        return False
    return (lo is None or value >= lo) and (hi is None or value <= hi)


def _id_key(cid: str) -> tuple[int, int | str]:
    return (0, int(cid)) if cid.isdigit() else (1, cid)


def sort_hits(
    hits: list[tuple[CommunitySummary, float | None, list[str]]], q: SearchQuery
) -> list[tuple[CommunitySummary, float | None, list[str]]]:
    key = q.sort
    if key == "relevance" and not any(score is not None for _, score, _ in hits):
        key = "prompts"  # nothing to rank by: most explained prompts first, as in the original explorer
    desc = _DESC_DEFAULT[key] if q.desc is None else q.desc
    if key == "random":
        # parse_query has drawn a seed when the query named none; without one the order is not repeatable
        rnd = _random.Random(q.seed)
        out = list(hits)
        rnd.shuffle(out)
        return out

    def value(h: tuple[CommunitySummary, float | None, list[str]]) -> Any:
        c, score, _ = h
        return {
            "relevance": score or 0.0,
            "prompts": c.n_prompts,
            "neurons": c.n_neurons,
            "layers": c.n_layers,
            "layer": c.layer_min if c.layer_min is not None else 99,
            "nec": c.nec_med if c.nec_med is not None else -1.0,
            "suff": c.suff_med if c.suff_med is not None else 1e9,
            # no gamma: last in the natural (ascending) order
            "gamma": c.gamma if c.gamma is not None else math.inf,
            # unlabelled communities (no name, a local release) after the named ones, by id
            "name": (0, fold(c.name), ()) if c.name else (1, "", _id_key(c.id)),
            "id": _id_key(c.id),
        }[key]

    # Ties: more prompts first, then id - so pages are stable.
    out = sorted(hits, key=lambda h: (-h[0].n_prompts, _id_key(h[0].id)))
    return sorted(out, key=value, reverse=desc)


def facets(items: Iterable[CommunitySummary]) -> dict[str, dict[str, int]]:
    """Counts by class and by gamma (keys written like ``64`` or ``0.5``, in numeric order)."""
    classes: Counter[str] = Counter()
    gammas: Counter[str] = Counter()
    for c in items:
        classes[c.class_id] += 1
        for g in c.gammas or ([c.gamma] if c.gamma is not None else []):
            gammas[fmt_gamma(g)] += 1
    return {
        "classes": dict(classes.most_common()),
        "gammas": dict(sorted(gammas.items(), key=lambda kv: float(kv[0]))),
    }
