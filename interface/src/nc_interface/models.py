"""Normalised data model of the published neuron communities.

Goodfire publishes two kinds of files per release (their fields: the docstrings of the classes below):

* ``index.json`` - one summary per community (name, class, size, span, medians, one example),
* ``communities/<id>.json`` - the full record in a compact encoding (``format: "compact-v2"``):
  description, taxonomy, neurons, gamma family, test histograms, sub-span coverage and up to
  100 prompts whose top-k predictions point into a shared ``tokens`` table.

The classes below give every field a readable name and decode the compact encoding, so the
API, the MCP tools, the command line and the hive bridge all speak the same vocabulary.
Unknown or missing upstream fields never raise: a release that adds fields still loads, and a
field that is missing becomes ``None`` / empty.

A *local release* (built from a pipeline world by ``communities local build``) has the same shape,
with three differences the models carry: a gamma can be fractional (CPM gamma 0.25, 0.5; whole
gammas stay ``int``, so 64 is never 64.0), a community without a label has the class
``unlabelled`` and an empty name (see :func:`display_name`), and there is no explorer page, so
``url`` is ``None``.
"""

from __future__ import annotations

import math
import re
from typing import Any

from pydantic import BaseModel, Field, computed_field

#: Page of a community in Goodfire's own explorer.
EXPLORER_URL = "https://www.goodfire.com/demos/neuron-communities#c/{cid}"

#: Colours of the community classes in Goodfire's explorer (used by the web page and the print page).
CLASS_COLORS: dict[str, str] = {
    "lexical": "#C4650D",
    "calibration": "#D07533",
    "formatting": "#31362E",
    "grammar": "#2E6E4E",
    "subword": "#A66E0E",
    "topic": "#7B7B7B",
    "retrieval": "#8C3A2C",
    "other": "#B4B4B4",
    "unlabelled": "#A9A9A9",
}

#: Class of a community of a local release that has no label (yet), and its display name.
UNLABELLED = "unlabelled"
UNLABELLED_NAME = "no label yet"

#: Certification thresholds of the paper (KL divergences in nats): a community is *necessary*
#: when ablating it moves the next-token distribution by at least TAU_NEC, *sufficient* when
#: keeping only it (plus the always-on hubs) inside its span stays within TAU_SUFF, and its
#: layers are *necessary* when the hubs alone move it by at least TAU_LAYER.
TAU_NEC = 0.7
TAU_SUFF = 0.2
TAU_LAYER = 0.7

#: Longest neuron reference :func:`parse_neuron` reads ("layer 31 neuron 14335" has 21 characters).
MAX_NEURON_REF_CHARS = 40

#: A neuron reference without surrounding spaces (used with ``fullmatch``): an optional "L" or
#: "layer", the layer, one separator - a punctuation mark with optional spaces around it, spaces,
#: or nothing before an "N" - an optional "N" or "neuron" and the index.  No two quantifiers can
#: share a run of spaces, so a failed match costs linear time.
_NEURON_RE = re.compile(
    r"(?:layer|l)?\s*(?P<layer>\d{1,3})(?:\s*[:/_.,]\s*|\s+|(?=n))(?:n(?:euron)?\s*)?(?P<idx>\d{1,6})",
    re.IGNORECASE,
)


def _f(value: Any) -> float | None:
    try:
        return None if value is None else float(value)
    except (TypeError, ValueError):
        return None


def _i(value: Any, default: int | None = None) -> int | None:
    try:
        return default if value is None else int(value)
    except (TypeError, ValueError):
        return default


def _s(value: Any) -> str | None:
    return None if value is None else str(value)


def as_gamma(value: Any) -> int | float | None:
    """A gamma from upstream data: whole numbers as ``int`` (64, also from 64.0 or "64"), fractions as
    ``float`` (0.5); anything that is no finite number (``"x"``, ``None``, ``True``, ``nan``) is None."""
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    if not math.isfinite(number):
        return None
    return int(number) if number.is_integer() else number


def fmt_gamma(value: int | float | None) -> str:
    """A gamma as people read it: ``64``, ``0.5`` (``:g``); empty for no gamma."""
    return "" if value is None else f"{value:g}"


def display_name(c: Any, lang: str = "en") -> str:
    """The name to show for a community: its label, or for one without a label (a local release)
    ``unlabelled community <id>`` / German ``Community <id> ohne Label``."""
    name = str(getattr(c, "name", "") or "").strip()
    if name:
        return name
    cid = getattr(c, "id", "?")
    return (
        f"Community {cid} ohne Label" if str(lang).lower().startswith("de") else f"unlabelled community {cid}"
    )


def is_unlabelled(c: Any) -> bool:
    """The community has no label: class ``unlabelled`` or an empty name."""
    return getattr(c, "class_id", None) == UNLABELLED or not str(getattr(c, "name", "") or "").strip()


# --------------------------------------------------------------------------- small parts


class TokenProb(BaseModel):
    """One entry of a top-k prediction: the token text and its probability."""

    token: str
    p: float


class NeuronRef(BaseModel):
    """An MLP neuron of Llama-3.1-8B: layer (0-31) and index inside the layer (0-14335)."""

    layer: int
    index: int

    @computed_field  # type: ignore[prop-decorator]
    @property
    def id(self) -> str:
        return neuron_id(self.layer, self.index)


def neuron_id(layer: int, index: int) -> str:
    """Display form used by Goodfire's explorer: ``L2:1857``."""
    return f"L{int(layer)}:{int(index)}"


def parse_neuron(ref: str) -> NeuronRef:
    """``L2:1857``, ``L2/N1857``, ``L2_N1857``, ``2:1857``, ``layer 2 neuron 1857`` -> :class:`NeuronRef`.

    Surrounding spaces are ignored; a reference longer than :data:`MAX_NEURON_REF_CHARS` is refused
    before it is matched.
    """
    text = str(ref).strip()
    m = _NEURON_RE.fullmatch(text) if len(text) <= MAX_NEURON_REF_CHARS else None
    if not m:
        shown = text if len(text) <= MAX_NEURON_REF_CHARS else text[:MAX_NEURON_REF_CHARS] + "..."
        raise ValueError(f"not a neuron reference: {shown!r} (expected e.g. L2:1857 or L2/N1857)")
    return NeuronRef(layer=int(m.group("layer")), index=int(m.group("idx")))


class Example(BaseModel):
    """The example shown on a community's card.

    ``prompt`` is the end of a prompt (``cut`` when it was longer), ``next`` the token that follows it
    in the document (empty at the end of a document), ``base`` the model's top prediction with its
    probability and ``ablated`` the top prediction once the community is ablated.
    """

    prompt: str = ""
    cut: bool = False
    next: str = ""
    base: TokenProb | None = None
    ablated: TokenProb | None = None


class Totals(BaseModel):
    """The whole community (all of its layers), as opposed to its main span."""

    n_prompts: int | None = None
    n_neurons: int | None = None
    n_layers: int | None = None
    layer_min: int | None = None
    layer_max: int | None = None


class BestSpan(BaseModel):
    key: str | None = None
    n_prompts_whole: int | None = None
    n_prompts: int | None = None


class MainSpan(BaseModel):
    """The contiguous run of the community's layers that explains the most prompts.

    The index has ``layers`` and ``n_prompts`` only; the detail file adds the rest.
    """

    key: str | None = None
    layers: list[int] = Field(default_factory=list)
    n_prompts: int | None = None
    n_prompts_whole: int | None = None
    n_tested: int | None = None
    median_nec: float | None = None
    median_suff: float | None = None
    median_layer_nec: float | None = None
    whole_best: BestSpan | None = None


class ClassInfo(BaseModel):
    id: str
    name: str
    color: str | None = None
    count: int = 0


# --------------------------------------------------------------------------- summary (index.json)


class CommunitySummary(BaseModel):
    """One entry of ``index.json``."""

    id: str
    name: str = ""
    class_id: str = "other"
    class_name: str = ""
    gamma: int | float | None = None
    gammas: list[int | float] = Field(default_factory=list)
    curated: str | None = None
    #: Neurons / layers / prompts of the main span (the explorer's card numbers).
    n_neurons: int = 0
    n_layers: int = 0
    layer_min: int | None = None
    layer_max: int | None = None
    n_prompts: int = 0
    main_span: MainSpan = Field(default_factory=MainSpan)
    #: Median KL (nats) when the community is ablated (necessity) / kept alone (sufficiency), over
    #: the prompts where the community is necessary on its main span - the same prompts as the
    #: test histograms of the detail file (``tests.n_necessary_span`` of them).
    nec_med: float | None = None
    suff_med: float | None = None
    total: Totals = Field(default_factory=Totals)
    example: Example | None = None
    #: The community's page in Goodfire's explorer; None for a local release (it has no explorer).
    url: str | None = ""
    #: The detail file is in the local mirror.
    mirrored: bool = False

    @classmethod
    def from_index(
        cls, raw: dict[str, Any], class_names: dict[str, str] | None = None, *, explorer: bool = True
    ) -> CommunitySummary:
        """One entry of ``index.json``; ``explorer=False`` (a local release) leaves ``url`` None."""
        cid = str(raw.get("id"))
        class_id = str(raw.get("class") or "other")
        span = raw.get("main_span") or {}
        total = raw.get("total") or {}
        ex = raw.get("example") or None
        gammas = [g for g in map(as_gamma, raw.get("gammas") or []) if g is not None]
        gamma = as_gamma(raw.get("gamma"))
        if gamma is None and gammas:
            gamma = gammas[0]
        return cls(
            id=cid,
            name=str(raw.get("name") or ""),
            class_id=class_id,
            class_name=(class_names or {}).get(class_id, class_id),
            gamma=gamma,
            gammas=gammas or ([gamma] if gamma is not None else []),
            curated=_s(raw.get("curated")),
            n_neurons=_i(raw.get("n_neurons"), 0) or 0,
            n_layers=_i(raw.get("n_layers"), 0) or 0,
            layer_min=_i(raw.get("layer_min")),
            layer_max=_i(raw.get("layer_max")),
            n_prompts=_i(raw.get("n_prompts"), 0) or 0,
            main_span=MainSpan(
                layers=[int(x) for x in span.get("layers") or []],
                n_prompts=_i(span.get("n_prompts")),
            ),
            nec_med=_f(raw.get("nec_med")),
            suff_med=_f(raw.get("suff_med")),
            total=Totals(**{k: _i(total.get(k)) for k in Totals.model_fields}),
            example=_example(ex),
            url=EXPLORER_URL.format(cid=cid) if explorer else None,
        )

    @computed_field  # type: ignore[prop-decorator]
    @property
    def span_label(self) -> str:
        if self.layer_min is None:
            return "?"
        return (
            f"L{self.layer_min}"
            if self.layer_min == self.layer_max
            else f"L{self.layer_min}-L{self.layer_max}"
        )


def _tokprob(value: Any) -> TokenProb | None:
    if not isinstance(value, dict) or value.get("tok") is None:
        return None
    return TokenProb(token=str(value.get("tok")), p=_f(value.get("p")) or 0.0)


def _example(ex: Any) -> Example | None:
    if not isinstance(ex, dict):
        return None
    return Example(
        prompt=str(ex.get("prompt") or ""),
        cut=bool(ex.get("cut")),
        next=str(ex.get("next") or ""),
        base=_tokprob(ex.get("base")),
        ablated=_tokprob(ex.get("ablated")),
    )


# --------------------------------------------------------------------------- detail (communities/<id>.json)


class Taxonomy(BaseModel):
    level1: str | None = None
    primary: str | None = None
    secondary: str | None = None
    function: str | None = None


class FamilyMember(BaseModel):
    """The same community found at another Leiden resolution (gamma)."""

    gamma: int | float | None = None
    id: str
    n_neurons: int | None = None
    n_prompts: int | None = None
    canonical: bool = False


class Histogram(BaseModel):
    """Distribution of one test's KL values (log10 bins).

    It covers the prompts where the community is necessary on its main span: ``n`` equals
    ``Tests.n_necessary_span`` (the sufficiency histogram can count a few prompts fewer).
    """

    counts: list[int] = Field(default_factory=list)
    n: int | None = None
    log_min: float | None = None
    log_max: float | None = None
    tau: float | None = None
    median: float | None = None
    n_pass: int | None = None
    median_pass: float | None = None
    #: Share of the ``n`` prompts that pass the threshold (``n_pass / n``, 0-1).
    pass_rate: float | None = None

    @classmethod
    def from_raw(cls, raw: Any) -> Histogram | None:
        if not isinstance(raw, dict):
            return None
        return cls(
            counts=[int(c) for c in raw.get("counts") or []],
            n=_i(raw.get("n")),
            log_min=_f(raw.get("log_min")),
            log_max=_f(raw.get("log_max")),
            tau=_f(raw.get("tau")),
            median=_f(raw.get("median")),
            n_pass=_i(raw.get("n_pass")),
            median_pass=_f(raw.get("median_pass")),
            pass_rate=_f(raw.get("pass")),
        )


class Tests(BaseModel):
    """The causal tests behind the certification.

    ``n_tested`` prompts were tested; the community as a whole is necessary on
    ``n_necessary_whole`` of them and on its main span alone on ``n_necessary_span``.  The three
    histograms cover those ``n_necessary_span`` prompts, not all tested prompts.
    """

    n_tested: int | None = None
    n_necessary_whole: int | None = None
    n_necessary_span: int | None = None
    bins: dict[str, float] = Field(default_factory=dict)
    necessity: Histogram | None = None
    sufficiency: Histogram | None = None
    layer_necessity: Histogram | None = None


class CoverageCell(BaseModel):
    """Prompts explained when the community is restricted to the sub-span ``first``..``last`` (layer numbers)."""

    first: int
    last: int
    n_prompts: int = 0
    n_tested: int | None = None
    n_prompts_whole: int | None = None


class Coverage(BaseModel):
    gamma: int | float | None = None
    id: str
    layers: list[int] = Field(default_factory=list)
    n_neurons: int | None = None
    cells: list[CoverageCell] = Field(default_factory=list)


class Prompt(BaseModel):
    """One held-out prompt the community explains.

    ``text`` is the end of the context (about the last 200 characters; ``cut`` when the context was
    longer), ``target`` the token that actually follows in the document (compact key ``x``; empty at
    the end of a document) and ``after`` how the original text goes on from there, starting with
    ``target``.  ``base`` / ``ablated`` / ``only`` are the model's top-k next tokens with the full model,
    with the community ablated, and with only the community (plus the always-on hubs) kept inside its
    span; the model's own top prediction ``base[0]`` can differ from ``target``.
    """

    id: str
    text: str = ""
    cut: bool = False
    target: str = ""
    after: str = ""
    #: KL (nats) of the three tests on this prompt.
    nec: float | None = None
    suff: float | None = None
    layer_nec: float | None = None
    base: list[TokenProb] = Field(default_factory=list)
    ablated: list[TokenProb] = Field(default_factory=list)
    only: list[TokenProb] = Field(default_factory=list)


class CommunityDetail(CommunitySummary):
    """Summary plus everything in ``communities/<id>.json``."""

    description: str | None = None
    taxonomy: Taxonomy | None = None
    canonical_gamma: int | float | None = None
    family: list[FamilyMember] = Field(default_factory=list)
    neurons: list[NeuronRef] = Field(default_factory=list)
    always_on: list[NeuronRef] = Field(default_factory=list)
    n_spans_evaluated: int | None = None
    tests: Tests | None = None
    coverage: list[Coverage] = Field(default_factory=list)
    topk: int | None = None
    prompts: list[Prompt] = Field(default_factory=list)
    #: Number of prompts in the file before a caller limited them (``max_prompts``).
    n_prompts_in_file: int = 0

    @classmethod
    def from_files(
        cls,
        summary: CommunitySummary | None,
        raw: dict[str, Any],
        class_names: dict[str, str] | None = None,
        *,
        explorer: bool = True,
    ) -> CommunityDetail:
        """Combine an index entry (may be ``None``) with the decoded detail file.

        ``explorer=False`` (a local release) leaves ``url`` None when there is no index entry.
        """
        base = (
            summary.model_dump()
            if summary is not None
            else CommunitySummary.from_index(raw, class_names, explorer=explorer).model_dump()
        )
        base["mirrored"] = True
        cid = str(raw.get("id") or base["id"])
        # Fields the detail file carries more precisely than the index.
        for key in ("name", "curated"):
            if raw.get(key) is not None:
                base[key] = raw[key]
        if raw.get("class"):
            base["class_id"] = str(raw["class"])
            base["class_name"] = (class_names or {}).get(
                base["class_id"], base["class_name"] or base["class_id"]
            )
        for key in ("n_prompts", "n_neurons", "n_layers"):
            if _i(raw.get(key)) is not None:
                base[key] = int(raw[key])
        if isinstance(raw.get("total"), dict):
            base["total"] = {k: _i(raw["total"].get(k)) for k in Totals.model_fields}
        span = raw.get("main_span")
        if isinstance(span, dict):
            wb = span.get("whole_best")
            base["main_span"] = MainSpan(
                key=_s(span.get("key")),
                layers=[int(x) for x in span.get("layers") or []],
                n_prompts=_i(span.get("n_prompts")),
                n_prompts_whole=_i(span.get("n_prompts_whole")),
                n_tested=_i(span.get("n_tested")),
                median_nec=_f(span.get("median_nec")),
                median_suff=_f(span.get("median_suff")),
                median_layer_nec=_f(span.get("median_layer_nec")),
                whole_best=BestSpan(
                    key=_s(wb.get("key")),
                    n_prompts_whole=_i(wb.get("n_prompts_whole")),
                    n_prompts=_i(wb.get("n_prompts")),
                )
                if isinstance(wb, dict)
                else None,
            ).model_dump()
        tax = raw.get("taxonomy")
        fam = raw.get("family") or {}
        canonical = as_gamma(fam.get("canonical_gamma")) if isinstance(fam, dict) else None
        members = []
        for m in (fam.get("members") or []) if isinstance(fam, dict) else []:
            if not isinstance(m, dict) or m.get("id") is None:
                continue
            g = as_gamma(m.get("gamma"))
            members.append(
                FamilyMember(
                    gamma=g,
                    id=str(m["id"]),
                    n_neurons=_i(m.get("n_neurons")),
                    n_prompts=_i(m.get("n_prompts")),
                    canonical=g is not None and g == canonical,
                )
            )
        tokens = [str(t) for t in raw.get("tokens") or []]
        prompts = [_prompt(p, tokens) for p in raw.get("prompts") or [] if isinstance(p, dict)]
        tests_raw = raw.get("tests") if isinstance(raw.get("tests"), dict) else None
        return cls(
            **base,
            description=_s(raw.get("description")),
            taxonomy=Taxonomy(**{k: _s(tax.get(k)) for k in Taxonomy.model_fields})
            if isinstance(tax, dict)
            else None,
            canonical_gamma=canonical,
            family=members,
            neurons=_neurons(raw.get("neurons")),
            always_on=_neurons(raw.get("always_on")),
            n_spans_evaluated=_i(raw.get("n_spans_evaluated")),
            tests=Tests(
                n_tested=_i(tests_raw.get("n_tested")),
                n_necessary_whole=_i(tests_raw.get("n_necessary_whole")),
                n_necessary_span=_i(tests_raw.get("n_necessary_span")),
                bins={k: float(v) for k, v in (tests_raw.get("bins") or {}).items() if _f(v) is not None},
                necessity=Histogram.from_raw(tests_raw.get("nec")),
                sufficiency=Histogram.from_raw(tests_raw.get("suff")),
                layer_necessity=Histogram.from_raw(tests_raw.get("layer_nec")),
            )
            if tests_raw is not None
            else None,
            coverage=[_coverage(c, cid) for c in raw.get("coverage") or [] if isinstance(c, dict)],
            topk=_i(raw.get("topk")),
            prompts=prompts,
            n_prompts_in_file=len(prompts),
        )

    @property
    def layers(self) -> list[int]:
        """Layers that hold at least one of the community's neurons."""
        return sorted({n.layer for n in self.neurons})

    def neurons_by_layer(self) -> dict[int, list[int]]:
        out: dict[int, list[int]] = {}
        for n in self.neurons:
            out.setdefault(n.layer, []).append(n.index)
        return {k: sorted(v) for k, v in sorted(out.items())}


def _neurons(raw: Any) -> list[NeuronRef]:
    out = []
    for n in raw or []:
        if isinstance(n, dict) and _i(n.get("layer")) is not None and _i(n.get("idx")) is not None:
            out.append(NeuronRef(layer=int(n["layer"]), index=int(n["idx"])))
        elif isinstance(n, (list, tuple)) and len(n) == 2:
            out.append(NeuronRef(layer=int(n[0]), index=int(n[1])))
    return out


def _topk(pairs: Any, tokens: list[str]) -> list[TokenProb]:
    out = []
    for pair in pairs or []:
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            continue
        idx, p = pair
        if isinstance(idx, int) and 0 <= idx < len(tokens):
            tok = tokens[idx]
        else:  # an older, uncompressed file names the token itself
            tok = str(idx)
        out.append(TokenProb(token=tok, p=_f(p) or 0.0))
    return out


def _prompt(p: dict[str, Any], tokens: list[str]) -> Prompt:
    if "t" not in p and "text" in p:  # already decoded (e.g. a local world written by this package)
        return Prompt(**{k: v for k, v in p.items() if k in Prompt.model_fields})
    return Prompt(
        id=str(p.get("id") or ""),
        text=str(p.get("t") or ""),
        cut=p.get("c") == 1 or p.get("c") is True,
        target=str(p.get("x") or ""),
        after=str(p.get("f") or ""),
        nec=_f(p.get("n")),
        suff=_f(p.get("s")),
        layer_nec=_f(p.get("l")),
        base=_topk(p.get("b"), tokens),
        ablated=_topk(p.get("a"), tokens),
        only=_topk(p.get("o"), tokens),
    )


def _coverage(c: dict[str, Any], cid: str) -> Coverage:
    layers = [int(x) for x in c.get("layers") or []]
    cells = []
    for cell in c.get("cells") or []:
        if not isinstance(cell, (list, tuple)) or len(cell) < 3:
            continue
        a, b = int(cell[0]), int(cell[1])
        if not (0 <= a < len(layers) and 0 <= b < len(layers)):
            continue
        cells.append(
            CoverageCell(
                first=layers[a],
                last=layers[b],
                n_prompts=int(cell[2] or 0),
                n_tested=_i(cell[3]) if len(cell) > 3 else None,
                n_prompts_whole=_i(cell[4]) if len(cell) > 4 else None,
            )
        )
    return Coverage(
        gamma=as_gamma(c.get("gamma")),
        id=str(c.get("id") or cid),
        layers=layers,
        n_neurons=_i(c.get("n_neurons")),
        cells=cells,
    )
