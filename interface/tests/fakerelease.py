"""A small synthetic release of neuron communities, in the exact shape Goodfire publishes.

Everything here is invented: names, descriptions, prompt texts, neurons and numbers.  Only the
*shape* follows the published files, so the tests exercise the real parsers without shipping any
of Goodfire's data:

* ``index.json`` - ``{model, stats, classes, communities}``, one 16-key summary per community
  (``id name class gamma gammas curated n_neurons n_layers layer_min layer_max n_prompts
  main_span total nec_med suff_med example``),
* ``communities/<id>.json`` - the detail file in the ``compact-v2`` encoding (prompts whose top-k
  predictions point into a shared ``tokens`` table).

The release holds 14 communities over all six classes and the three gammas:

=======  ===========  =====  ======================================================================
id       class        gamma  what it is good for in the tests
=======  ===========  =====  ======================================================================
300101   grammar        64   the big one: 12 neurons over 6 layers, prompts in every variant
300102   grammar       256   same name as 300101 and lies inside it (containment 1.0)
300701   grammar      1024   shares one neuron with 300101; ``'s'`` in its name
300201   retrieval    1024   capitals; a prompt mentions "Ouagadougou" (prompt search only)
52017    retrieval     256   five-digit id
300301   topic         256   curated; main span with a gap (L20, L22, L23)
300302   topic          64   curated; accents in its name (Café, Zürich)
300401   formatting     64   Markdown/HTML special characters and whitespace tokens
300801   formatting    256   German compound (Über…)
300501   lexical       256   shares two neurons with 300502
300502   lexical      1024   curated; "once in a blue moon"
300601   calibration   256   same name as 300602
300602   calibration  1024   index example ends the document (next token "")
9001     calibration    64   four-digit id; upstream has NO detail file (S3 AccessDenied)
=======  ===========  =====  ======================================================================

:class:`FakeRelease` serves the files through respx at :data:`RELEASE_URL` (plus the explorer
page that names the release in ``data-assets``), counts the requests per file and can answer
with S3's "missing key" 403, server errors and rate limits on demand.
"""

from __future__ import annotations

import json
import threading
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import httpx
import respx

from nc_interface.config import PAGE_URL

#: Release id and prefix of the synthetic release (on the real host: discovery only accepts that one).
RELEASE_ID = "2099-01-01-testrel"
RELEASE_URL = f"https://static.goodfire.ai/neuron-communities/{RELEASE_ID}/"
EXPLORER_PAGE = PAGE_URL

MODEL = "Llama-3.1-8B"
END = "<|end_of_text|>"

CLASSES: list[dict[str, str]] = [
    {"id": "grammar", "name": "Grammar"},
    {"id": "retrieval", "name": "Retrieval and computation"},
    {"id": "topic", "name": "Topic"},
    {"id": "formatting", "name": "Formatting"},
    {"id": "lexical", "name": "Common phrases"},
    {"id": "calibration", "name": "Token suppression"},
]
CLASS_NAMES = {c["id"]: c["name"] for c in CLASSES}

#: The always-on hub neurons: listed in every detail file, never inside a community.
HUBS: tuple[tuple[int, int], ...] = ((0, 17), (1, 2048), (2, 4000), (15, 777), (31, 12))

# Community ids by role.
BIG = "300101"
INNER = "300102"
POSSESSIVE = "300701"
CAPITALS = "300201"
FOUNDED = "52017"
CASTLES = "300301"
CAFE = "300302"
TABLES = "300401"
COMPOUND = "300801"
PHRASE = "300501"
IDIOM = "300502"
SUPPRESS = "300601"
SUPPRESS_TWIN = "300602"
PERCENT = "9001"

DUPLICATE_NAME = "Plural verb agreement after collective nouns"
TWIN_NAME = "Suppress ' the' after bar"


# --------------------------------------------------------------------------- the invented communities


@dataclass(frozen=True)
class FakePrompt:
    id: str
    text: str
    #: The token that actually follows in the document (the model's own top-3 predictions are in
    #: ``base``); ``""`` = the document ends here.
    target: str
    #: How the text goes on after the target; ``None`` leaves ``f`` out (end of the document).
    #: Upstream's ``f`` starts with the target itself: ``f = target + after``.
    after: str | None
    cut: bool
    base: tuple[tuple[str, float], ...]
    ablated: tuple[tuple[str, float], ...]
    only: tuple[tuple[str, float], ...]
    nec: float
    suff: float
    layer_nec: float


@dataclass(frozen=True)
class FakeCommunity:
    id: str
    name: str
    cls: str
    gamma: int
    #: The whole community as (layer, index), hubs excluded.
    neurons: tuple[tuple[int, int], ...]
    #: Layers of the main span that hold neurons (may have gaps, as upstream).
    span: tuple[int, ...]
    n_prompts: int
    total_prompts: int
    nec_med: float
    suff_med: float
    description: str
    taxonomy: tuple[str | None, str | None, str | None, str | None]
    prompts: tuple[FakePrompt, ...]
    curated: str | None = None
    #: Further members of the family: (gamma, id).
    relatives: tuple[tuple[int, str], ...] = ()
    #: False: upstream has no detail file for this community.
    published: bool = True

    # derived numbers ------------------------------------------------------------------

    @property
    def span_neurons(self) -> int:
        return sum(1 for layer, _ in self.neurons if layer in self.span)

    @property
    def layers(self) -> list[int]:
        return sorted({layer for layer, _ in self.neurons})

    @property
    def key(self) -> str:
        return ",".join(f"L{layer}" for layer in self.span)


def _p(
    pid: str,
    text: str,
    target: str,
    after: str | None,
    base: tuple[tuple[str, float], ...],
    ablated: tuple[tuple[str, float], ...],
    only: tuple[tuple[str, float], ...] | None = None,
    *,
    cut: bool = True,
    kl: tuple[float, float, float] = (1.9, 0.08, 2.2),
) -> FakePrompt:
    return FakePrompt(pid, text, target, after, cut, base, ablated, only or base, *kl)


_LONG_CONTEXT = (
    "the committee met again on Tuesday evening to review the budget for the new library wing, and "
    "after a long debate about the roof, the windows and the reading room, the whole team"
)

COMMUNITIES: tuple[FakeCommunity, ...] = (
    FakeCommunity(
        id=PHRASE,
        name="Common phrase 'in spite of'",
        cls="lexical",
        gamma=256,
        neurons=((8, 10), (8, 20), (8, 30), (9, 40)),
        span=(8, 9),
        n_prompts=650,
        total_prompts=700,
        nec_med=0.88,
        suff_med=0.05,
        description="Completes the fixed phrase 'in spite of' once 'in spite' has been written.",
        taxonomy=("lexical", "fixed phrases", None, "completes a multi-word phrase"),
        prompts=(
            _p(
                "p500101",
                "She kept smiling in spite",
                " of",
                " the rain.",
                ((" of", 0.97), (" the", 0.01), (",", 0.01)),
                ((" the", 0.4), (" of", 0.3), (",", 0.1)),
                cut=False,
            ),
            _p(
                "p500102",
                "They finished the race in spite",
                " of",
                " a broken shoe.",
                ((" of", 0.95), (" all", 0.02), (" the", 0.01)),
                ((" all", 0.3), (" of", 0.2), (" the", 0.2)),
            ),
        ),
    ),
    FakeCommunity(
        id=BIG,
        name=DUPLICATE_NAME,
        cls="grammar",
        gamma=64,
        neurons=(
            (0, 11),
            (0, 205),
            (0, 3001),
            (1, 77),
            (1, 4096),
            (2, 12),
            (2, 4321),
            (3, 999),
            (3, 1500),
            (3, 14000),
            (9, 1234),
            (12, 50),
        ),
        span=(0, 1, 2, 3),
        n_prompts=19000,
        total_prompts=25000,
        nec_med=1.68,
        suff_med=0.121,
        description=(
            "Raises the plural form of a verb (are, were, have) when the subject is a collective noun "
            "such as 'team', 'family' or 'committee'."
        ),
        taxonomy=("grammar", "agreement", "number agreement", "selects plural verb forms"),
        relatives=((256, INNER),),
        prompts=(
            _p(
                "p1000001",
                _LONG_CONTEXT,
                " are",
                " ready to vote on the final plan next week.",
                ((" are", 0.81), (" is", 0.12), (" were", 0.03)),
                ((" is", 0.64), (" are", 0.21), (" was", 0.05)),
                ((" are", 0.78), (" is", 0.15), (" were", 0.02)),
                kl=(2.104, 0.083, 2.39),
            ),
            _p(
                "p1000002",
                "The family",
                " have",
                " lived in this valley for three generations.",
                ((" have", 0.55), (" has", 0.4), (" is", 0.02)),
                ((" has", 0.7), (" have", 0.2), (" was", 0.05)),
                cut=False,
                kl=(1.2, 0.15, 1.4),
            ),
            _p(
                "p1000003",
                "Comments are closed. Posted by the editorial staff",
                "",
                None,
                ((END, 0.93), ("\n", 0.04), (".", 0.01)),
                ((".", 0.5), ("\n", 0.3), (END, 0.1)),
                kl=(0.9, 0.11, 1.0),
            ),
            _p(
                "p1000004",
                "In the end the orchestra",
                " are",
                " tuning their violins.",
                # two token ids that decode to the same text: the index repeats in the top-3 list
                ((" are", 0.55), (" are", 0.25), (" were", 0.1)),
                ((" is", 0.6), (" was", 0.2), (" are", 0.1)),
                kl=(1.5, 0.05, 1.7),
            ),
            _p(
                "p1000005",
                "Die Mannschaft „Grüne Löwen“ aus München — 東京のチーム 🚀 —",
                " sind",
                " heute dran.",
                ((" sind", 0.6), (" ist", 0.3), (" war", 0.05)),
                ((" ist", 0.7), (" sind", 0.1), (" war", 0.1)),
                kl=(1.8, 0.09, 2.0),
            ),
            _p(
                "p1000006",
                "<b>Crew</b> | *members* _of_ the #1 [team] `squad` & co",
                " are",
                " on deck.",
                ((" are", 0.7), (" is", 0.2), (" were", 0.05)),
                ((" is", 0.5), (" are", 0.3), (" was", 0.1)),
                kl=(1.1, 0.12, 1.3),
            ),
        ),
    ),
    FakeCommunity(
        id=SUPPRESS_TWIN,
        name=TWIN_NAME,
        cls="calibration",
        gamma=1024,
        neurons=((29, 100), (30, 5)),
        span=(29, 30),
        n_prompts=40,
        total_prompts=45,
        nec_med=12.5,
        suff_med=0.01,
        description="Keeps ' the' from following the word 'bar' at the end of a sentence.",
        taxonomy=("calibration", "token suppression", None, "lowers ' the'"),
        prompts=(
            _p(
                "p6020001",
                "We met at the bar",
                "",
                None,
                ((END, 1.0), (".", 0.0), ("\n", 0.0)),
                ((" the", 0.6), (".", 0.2), (END, 0.1)),
            ),
            _p(
                "p6020002",
                "Drinks at the bar",
                ".",
                " Then home.",
                ((".", 0.8), (" and", 0.1), (",", 0.05)),
                ((" the", 0.5), (".", 0.3), (",", 0.1)),
            ),
        ),
    ),
    FakeCommunity(
        id=INNER,
        name=DUPLICATE_NAME,
        cls="grammar",
        gamma=256,
        neurons=((1, 77), (1, 4096), (2, 4321)),
        span=(1, 2),
        n_prompts=7000,
        total_prompts=7400,
        nec_med=1.21,
        suff_med=0.143,
        description="The plural-verb behaviour of collective nouns at a finer resolution.",
        taxonomy=("grammar", "agreement", None, "selects plural verb forms"),
        prompts=(
            _p(
                "p2000001",
                "The staff",
                " were",
                " told to wait.",
                ((" were", 0.6), (" was", 0.35), (" are", 0.02)),
                ((" was", 0.7), (" were", 0.2), (" is", 0.05)),
                cut=False,
            ),
        ),
    ),
    FakeCommunity(
        id=CAPITALS,
        name="Retrieve capital cities from country names",
        cls="retrieval",
        gamma=1024,
        neurons=((14, 100), (14, 200), (15, 300), (16, 400), (16, 500), (16, 600), (17, 700), (20, 800)),
        span=(14, 15, 16, 17),
        n_prompts=4200,
        total_prompts=5000,
        nec_med=2.35,
        suff_med=0.088,
        description="Recalls the capital city of a country named just before.",
        taxonomy=("retrieval", "geography", "capitals", "recalls a fact"),
        prompts=(
            _p(
                "p3000001",
                "After two days in the desert we flew on to the capital of Kenya,",
                " Nairobi",
                " where it rained.",
                ((" Nairobi", 0.9), (" Mombasa", 0.04), (" the", 0.02)),
                ((" the", 0.3), (" Mombasa", 0.2), (" a", 0.1)),
            ),
            # The only place "Ouagadougou" occurs: a prompt that is not the index example.
            _p(
                "p3000002",
                "Bus tickets from Ouagadougou cost little; the capital of Peru is",
                " Lima",
                ".",
                ((" Lima", 0.95), (" a", 0.01), (" the", 0.01)),
                ((" a", 0.2), (" the", 0.2), (" Lima", 0.1)),
                cut=False,
            ),
        ),
    ),
    FakeCommunity(
        id=TABLES,
        name='Close Markdown tables: "|" after <td> & *cells*',
        cls="formatting",
        gamma=64,
        neurons=((5, 1), (5, 2), (5, 3), (6, 4)),
        span=(5, 6),
        n_prompts=800,
        total_prompts=900,
        nec_med=1.2,
        suff_med=0.15,
        description="Predicts the closing pipe `|` of a Markdown table row; also fires on <td> tags & __bold__ cells [sic] #hash.",
        taxonomy=("formatting", "tables", "markdown", "closes a table row"),
        prompts=(
            _p(
                "p4000001",
                "| a | b |\n|---|---|\n| 1 | 2",
                " |",
                "\n| 3 | 4 |",
                ((" |", 0.7), ("\n", 0.2), ("\t", 0.05)),
                (("  ", 0.4), (" `", 0.3), ("|", 0.1)),
            ),
            _p(
                "p4000002",
                "<table><tr><td>x</td>\t",
                "<td>",
                "y</td>",
                (("<td>", 0.6), ("  ", 0.2), ("\n", 0.1)),
                (("\n", 0.5), ("<td>", 0.2), (" ", 0.1)),
                cut=False,
            ),
        ),
    ),
    FakeCommunity(
        id=CASTLES,
        name="Medieval castles, moats and drawbridges",
        cls="topic",
        gamma=256,
        neurons=((20, 11), (20, 22), (22, 33), (23, 44)),
        span=(20, 22, 23),
        n_prompts=12,
        total_prompts=15,
        nec_med=0.95,
        suff_med=0.18,
        description="Fires in texts about medieval castles and their defences.",
        taxonomy=("topic", "history", "architecture", "keeps the topic going"),
        curated="≥10 prompts, test label 3 (topic)",
        prompts=(
            _p(
                "p3010001",
                "The knights raised the",
                " draw",
                "bridge at dusk.",
                ((" draw", 0.8), (" gate", 0.1), (" flag", 0.05)),
                ((" flag", 0.4), (" gate", 0.3), (" draw", 0.1)),
            ),
        ),
    ),
    FakeCommunity(
        id=CAFE,
        name="Café culture in Vienna and Zürich",
        cls="topic",
        gamma=64,
        neurons=((18, 5), (18, 6)),
        span=(18,),
        n_prompts=10,
        total_prompts=10,
        nec_med=0.81,
        suff_med=0.2,
        description="Coffee houses, Melange and cake in Vienna and Zürich.",
        taxonomy=("topic", "food and drink", None, "keeps the topic going"),
        curated="≥10 prompts, test label 9 (topic)",
        prompts=(
            _p(
                "p3020001",
                "Im Kaffeehaus bestellte sie eine",
                " Melange",
                " und Kuchen.",
                ((" Melange", 0.7), (" Tasse", 0.2), (" Torte", 0.05)),
                ((" Tasse", 0.5), (" Torte", 0.2), (" Melange", 0.1)),
            ),
        ),
    ),
    FakeCommunity(
        id=POSSESSIVE,
        name="Predict 's' after names (possessive)",
        cls="grammar",
        gamma=1024,
        neurons=((3, 999), (4, 1)),
        span=(3, 4),
        n_prompts=75,
        total_prompts=80,
        nec_med=0.92,
        suff_med=0.19,
        description="Predicts the possessive 's after a personal name, never the plural s.",
        taxonomy=("grammar", "possessives", None, "adds a possessive"),
        prompts=(
            _p(
                "p7000001",
                "We borrowed Anna",
                "'s",
                " bicycle.",
                (("'s", 0.9), (" and", 0.05), (",", 0.02)),
                ((" and", 0.4), (",", 0.3), ("'s", 0.1)),
                cut=False,
            ),
        ),
    ),
    FakeCommunity(
        id=FOUNDED,
        name="Add the year after 'founded in'",
        cls="retrieval",
        gamma=256,
        neurons=((12, 7), (12, 8), (12, 9)),
        span=(12,),
        n_prompts=150,
        total_prompts=150,
        nec_med=1.05,
        suff_med=0.11,
        description="Completes 'founded in' with a plausible year.",
        taxonomy=("retrieval", "dates", None, "recalls a year"),
        prompts=(
            _p(
                "p5201701",
                "The rowing club was founded in",
                " 18",
                "92 by students.",
                ((" 18", 0.6), (" 19", 0.3), (" the", 0.05)),
                ((" the", 0.5), (" 19", 0.2), (" 18", 0.1)),
            ),
        ),
    ),
    FakeCommunity(
        id=COMPOUND,
        name="Über-long German compound words (Donaudampfschifffahrt)",
        cls="formatting",
        gamma=256,
        neurons=((7, 8),),
        span=(7,),
        n_prompts=3,
        total_prompts=3,
        nec_med=0.75,
        suff_med=0.2,
        description="Continues very long German compound nouns verbatim.",
        taxonomy=("formatting", "long words", None, "continues a word"),
        prompts=(
            _p(
                "p8000001",
                "Die Donaudampfschiff",
                "fahrt",
                "sgesellschaft",
                (("fahrt", 0.9), ("s", 0.05), ("er", 0.02)),
                (("s", 0.4), ("er", 0.3), ("fahrt", 0.1)),
            ),
        ),
    ),
    FakeCommunity(
        id=IDIOM,
        name="Finish the idiom 'once in a blue moon'",
        cls="lexical",
        gamma=1024,
        neurons=((8, 10), (8, 20), (10, 55)),
        span=(8, 10),
        n_prompts=300,
        total_prompts=340,
        nec_med=1.4,
        suff_med=0.07,
        description="Completes 'once in a blue' with ' moon'.",
        taxonomy=("lexical", "idioms", None, "completes an idiom"),
        curated="≥10 prompts, test label 12 (lexical)",
        prompts=(
            _p(
                "p5020001",
                "We only see them once in a blue",
                " moon",
                ", sadly.",
                ((" moon", 0.98), (" sky", 0.01), (" while", 0.0)),
                ((" sky", 0.3), (" while", 0.2), (" moon", 0.1)),
            ),
        ),
    ),
    FakeCommunity(
        id=SUPPRESS,
        name=TWIN_NAME,
        cls="calibration",
        gamma=256,
        neurons=((29, 100), (29, 101)),
        span=(29,),
        n_prompts=2500,
        total_prompts=2600,
        nec_med=3.1,
        suff_med=0.03,
        description="Lowers the probability of ' the' right after 'bar'.",
        taxonomy=("calibration", "token suppression", None, "lowers ' the'"),
        prompts=(
            _p(
                "p6010001",
                "She ordered a drink at the bar",
                ".",
                " It was late.",
                ((".", 0.7), (" and", 0.2), (",", 0.05)),
                ((" the", 0.4), (".", 0.3), (",", 0.1)),
            ),
        ),
    ),
    FakeCommunity(
        id=PERCENT,
        name="Suppress '%' after numbers -> percent signs",
        cls="calibration",
        gamma=64,
        neurons=((30, 900), (31, 901)),
        span=(30, 31),
        n_prompts=100,
        total_prompts=120,
        nec_med=0.71,
        suff_med=0.199,
        description="Never published as a detail file.",
        taxonomy=(None, None, None, None),
        published=False,
        prompts=(
            _p(
                "p9001001",
                "Prices rose by 5",
                " percent",
                ".",
                ((" percent", 0.6), ("%", 0.3), (" per", 0.05)),
                (("%", 0.7), (" percent", 0.2), (" per", 0.05)),
            ),
        ),
    ),
)

BY_ID: dict[str, FakeCommunity] = {c.id: c for c in COMMUNITIES}
#: Communities whose detail file upstream publishes.
PUBLISHED: tuple[str, ...] = tuple(c.id for c in COMMUNITIES if c.published)


# --------------------------------------------------------------------------- the files


def _example(c: FakeCommunity) -> dict[str, Any]:
    p = c.prompts[0]
    return {
        "prompt": p.text[-200:],
        "cut": p.cut,
        "next": p.target,
        "base": {"tok": p.base[0][0], "p": p.base[0][1]},
        "ablated": {"tok": p.ablated[0][0], "p": p.ablated[0][1]},
    }


def _total(c: FakeCommunity) -> dict[str, int]:
    return {
        "n_prompts": c.total_prompts,
        "n_neurons": len(c.neurons),
        "n_layers": len(c.layers),
        "layer_min": c.layers[0],
        "layer_max": c.layers[-1],
    }


def summary(c: FakeCommunity) -> dict[str, Any]:
    """One entry of ``index.json`` (the 16 keys, in upstream's order)."""
    return {
        "id": c.id,
        "name": c.name,
        "class": c.cls,
        "gamma": c.gamma,
        "curated": c.curated,
        "n_neurons": c.span_neurons,
        "n_layers": len(c.span),
        "layer_min": min(c.span),
        "layer_max": max(c.span),
        "n_prompts": c.n_prompts,
        "main_span": {"layers": list(c.span), "n_prompts": c.n_prompts},
        "suff_med": c.suff_med,
        "nec_med": c.nec_med,
        "total": _total(c),
        "example": _example(c),
        "gammas": [c.gamma],
    }


def index() -> dict[str, Any]:
    per_gamma: dict[str, dict[str, int]] = {}
    for c in COMMUNITIES:
        g = per_gamma.setdefault(str(c.gamma), {"communities": 0, "prompts_explained": 0})
        g["communities"] += 1
        g["prompts_explained"] += c.n_prompts
    return {
        "model": MODEL,
        "stats": {
            "communities": len(COMMUNITIES),
            "prompts_explained": sum(c.n_prompts for c in COMMUNITIES),
            "coverage_any": 12.5,
            "coverage_4": 9.5,
            "coverage_12": 2.5,
            "gammas": [64, 256, 1024],
            "per_gamma": {k: per_gamma[k] for k in ("64", "256", "1024")},
        },
        "classes": [dict(c) for c in CLASSES],
        "communities": [summary(c) for c in COMMUNITIES],
    }


def _histogram(n: int, median: float, tau: float, passing: float, bins: int) -> dict[str, Any]:
    counts = [0] * bins
    for i in range(n):
        counts[(i * 7) % bins] += 1
    n_pass = round(n * passing)
    return {
        "counts": counts,
        "n": n,
        "log_min": -2.95,
        "log_max": 1.55,
        "tau": tau,
        "median": median,
        "n_pass": n_pass,
        "median_pass": median,
        "pass": round(passing, 4),
    }


def _coverage(c: FakeCommunity) -> dict[str, Any]:
    layers = c.layers
    lo, hi = layers.index(min(c.span)), layers.index(max(c.span))
    cells = []
    for a in range(len(layers)):
        for b in range(a, len(layers)):
            best = (a, b) == (lo, hi)
            explained = c.n_prompts if best else c.n_prompts // (2 + abs(a - lo) + abs(b - hi))
            cells.append([a, b, explained, c.n_prompts * 3 + 10, explained + 1])
    return {"gamma": c.gamma, "id": c.id, "layers": layers, "n_neurons": len(c.neurons), "cells": cells}


def _compact_prompts(c: FakeCommunity) -> tuple[list[str], list[dict[str, Any]]]:
    tokens: list[str] = []
    where: dict[str, int] = {}

    def ref(pairs: tuple[tuple[str, float], ...]) -> list[list[Any]]:
        out = []
        for tok, p in pairs:
            if tok not in where:
                where[tok] = len(tokens)
                tokens.append(tok)
            out.append([where[tok], p])
        return out

    prompts = []
    for p in c.prompts:
        item: dict[str, Any] = {"id": p.id, "t": p.text, "x": p.target}
        if p.cut:
            item["c"] = 1
        if p.after is not None:
            item["f"] = p.target + p.after  # as upstream: the original text from the end of the context on
        item.update(n=p.nec, s=p.suff, l=p.layer_nec, b=ref(p.base), a=ref(p.ablated), o=ref(p.only))
        prompts.append(item)
    return tokens, prompts


def detail(c: FakeCommunity) -> dict[str, Any]:
    """``communities/<id>.json`` in the compact-v2 encoding (keys in upstream's order)."""
    tokens, prompts = _compact_prompts(c)
    n_tested = c.n_prompts * 3 + 10
    members = [{"gamma": c.gamma, "id": c.id, "n_neurons": len(c.neurons), "n_prompts": c.total_prompts}]
    for gamma, rid in c.relatives:
        other = BY_ID[rid]
        members.append(
            {"gamma": gamma, "id": rid, "n_neurons": len(other.neurons), "n_prompts": other.total_prompts}
        )
    level1, primary, secondary, function = c.taxonomy
    coverage = _coverage(c)
    return {
        "id": c.id,
        "name": c.name,
        "class": c.cls,
        "description": c.description,
        "taxonomy": {"level1": level1, "primary": primary, "secondary": secondary, "function": function},
        "n_prompts": c.n_prompts,
        "n_neurons": c.span_neurons,
        "n_layers": len(c.span),
        "total": _total(c),
        "gamma": c.gamma,
        "curated": c.curated,
        "family": {"canonical_gamma": c.gamma, "members": members},
        "neurons": [{"layer": layer, "idx": idx} for layer, idx in sorted(c.neurons)],
        "always_on": [{"layer": layer, "idx": idx} for layer, idx in HUBS],
        "main_span": {
            "key": c.key,
            "layers": list(c.span),
            "n_prompts": c.n_prompts,
            "n_prompts_whole": c.n_prompts - 1,
            "n_tested": n_tested,
            "median_nec": round(c.nec_med * 0.9, 3),
            "median_suff": round(c.suff_med * 3, 3),
            "median_layer_nec": round(c.nec_med * 1.1, 3),
            "whole_best": {
                "key": f"L{c.layers[0]}",
                "n_prompts_whole": c.n_prompts // 2,
                "n_prompts": c.n_prompts // 2,
            },
        },
        "n_spans_evaluated": len(coverage["cells"]),
        "tests": {
            "bins": {"log_min": -3.0, "log_max": 1.5, "n": 18},
            "n_tested": n_tested,
            "n_necessary_whole": n_tested - 5,
            "n_necessary_span": n_tested - 7,
            "nec": _histogram(n_tested - 7, round(c.nec_med * 1.2, 3), 0.7, 0.9, 45),
            "suff": _histogram(n_tested - 7, round(c.suff_med * 2, 3), 0.2, 0.35, 18),
            "layer_nec": _histogram(n_tested - 7, round(c.nec_med * 1.3, 3), 0.7, 0.75, 18),
        },
        "coverage": [coverage],
        "format": "compact-v2",
        "topk": 3,
        "tokens": tokens,
        "prompts": prompts,
    }


def build_files() -> dict[str, bytes]:
    """``relative path -> JSON bytes`` of the whole synthetic release."""
    files: dict[str, Any] = {"index.json": index()}
    for c in COMMUNITIES:
        if c.published:
            files[f"communities/{c.id}.json"] = detail(c)
    return {path: json.dumps(data, ensure_ascii=False).encode("utf-8") for path, data in files.items()}


def explorer_page(release_url: str = RELEASE_URL) -> str:
    """The explorer page on goodfire.com: the release is named by ``data-assets``."""
    return (
        "<!DOCTYPE html><html><head><title>Neuron communities (test page)</title></head><body>"
        f'<main><div id="community-explorer" data-assets="{release_url}"></div></main>'
        f'<script type="module" src="{release_url}explorer.js"></script></body></html>'
    )


# --------------------------------------------------------------------------- canned answers


def s3_missing(code: str = "AccessDenied", status: int = 403) -> httpx.Response:
    """What the release bucket answers for a key it does not have."""
    body = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        f"<Error><Code>{code}</Code><Message>Access Denied</Message><RequestId>TEST</RequestId></Error>"
    )
    return httpx.Response(
        status, content=body.encode(), headers={"server": "AmazonS3", "content-type": "application/xml"}
    )


def proxy_forbidden() -> httpx.Response:
    """A 403 from something that is not the bucket (a proxy, a firewall): must not count as missing."""
    return httpx.Response(403, text="<html>Forbidden by policy</html>", headers={"content-type": "text/html"})


def portal_page() -> httpx.Response:
    """A login portal or captive page answering 200 with HTML instead of the file."""
    return httpx.Response(
        200, text="<html><body>Please sign in</body></html>", headers={"content-type": "text/html"}
    )


def server_error(status: int = 503, retry_after: str | None = "0") -> httpx.Response:
    headers = {"content-type": "text/plain"}
    if retry_after is not None:
        headers["retry-after"] = retry_after
    return httpx.Response(status, text="temporary trouble", headers=headers)


Answer = httpx.Response | int | Callable[[httpx.Request], httpx.Response]


@dataclass
class FakeRelease:
    """Serves the synthetic release (and the explorer page) through a respx router.

    ``requests`` lists every relative path asked for, in order; :meth:`count` counts one of them.
    :meth:`fail` queues answers (status codes or responses) that a file gets before its real one,
    :meth:`drop` removes a file (it is then answered like a missing S3 key).
    """

    release_url: str = RELEASE_URL
    files: dict[str, bytes] = field(default_factory=build_files)
    page_html: str = ""
    page_status: int = 200
    requests: list[str] = field(default_factory=list)
    page_requests: int = 0
    headers: list[httpx.Headers] = field(default_factory=list)
    _queued: dict[str, list[Answer]] = field(default_factory=dict)
    _held: dict[str, threading.Event] = field(default_factory=dict)
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def __post_init__(self) -> None:
        if not self.page_html:
            self.page_html = explorer_page(self.release_url)

    # ----------------------------------------------------------------- wiring

    def mount(self, router: respx.MockRouter) -> respx.MockRouter:
        """Add the explorer page and the release prefix to ``router``."""
        router.get(EXPLORER_PAGE).mock(side_effect=self._page)
        router.route(url__startswith=self.release_url).mock(side_effect=self._file)
        return router

    # ----------------------------------------------------------------- knobs

    def count(self, relpath: str) -> int:
        with self._lock:
            return Counter(self.requests)[relpath]

    @property
    def total(self) -> int:
        with self._lock:
            return len(self.requests)

    def fail(self, relpath: str, *answers: Answer) -> None:
        """Answer the next requests of ``relpath`` (``*`` = any file) with ``answers`` first."""
        with self._lock:
            self._queued.setdefault(relpath, []).extend(answers)

    def drop(self, relpath: str) -> None:
        self.files.pop(relpath, None)

    def put(self, relpath: str, data: Any) -> None:
        self.files[relpath] = (
            data if isinstance(data, bytes) else json.dumps(data, ensure_ascii=False).encode()
        )

    def hold(self, relpath: str) -> threading.Event:
        """Requests of ``relpath`` wait until the returned event is set (to observe running jobs)."""
        event = threading.Event()
        with self._lock:
            self._held[relpath] = event
        return event

    def release_all(self) -> None:
        with self._lock:
            held = list(self._held.values())
            self._held.clear()
        for event in held:
            event.set()

    # ----------------------------------------------------------------- answers

    def _page(self, request: httpx.Request) -> httpx.Response:
        with self._lock:
            self.page_requests += 1
        return httpx.Response(self.page_status, text=self.page_html, headers={"content-type": "text/html"})

    def _file(self, request: httpx.Request) -> httpx.Response:
        relpath = str(request.url)[len(self.release_url) :].split("?", 1)[0]
        with self._lock:
            self.requests.append(relpath)
            self.headers.append(request.headers)
            held = self._held.get(relpath)
            queue = self._queued.get(relpath) or self._queued.get("*")
            answer = queue.pop(0) if queue else None
        if held is not None:
            held.wait(10)
        if answer is not None:
            if isinstance(answer, int):
                return server_error(answer) if answer >= 500 or answer == 429 else httpx.Response(answer)
            return answer(request) if callable(answer) else answer
        body = self.files.get(relpath)
        if body is None:
            return s3_missing()
        return httpx.Response(
            200, content=body, headers={"content-type": "application/json", "server": "AmazonS3"}
        )


__all__ = [
    "BIG",
    "BY_ID",
    "CAFE",
    "CAPITALS",
    "CASTLES",
    "CLASSES",
    "CLASS_NAMES",
    "COMMUNITIES",
    "COMPOUND",
    "DUPLICATE_NAME",
    "END",
    "EXPLORER_PAGE",
    "FOUNDED",
    "FakeCommunity",
    "FakePrompt",
    "FakeRelease",
    "HUBS",
    "IDIOM",
    "INNER",
    "PERCENT",
    "PHRASE",
    "POSSESSIVE",
    "PUBLISHED",
    "RELEASE_ID",
    "RELEASE_URL",
    "SUPPRESS",
    "SUPPRESS_TWIN",
    "TABLES",
    "TWIN_NAME",
    "build_files",
    "detail",
    "explorer_page",
    "index",
    "portal_page",
    "proxy_forbidden",
    "s3_missing",
    "server_error",
    "summary",
]
