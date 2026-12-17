import copy
import time

import pytest

from nc_interface.models import (
    _NEURON_RE,
    EXPLORER_URL,
    MAX_NEURON_REF_CHARS,
    CommunityDetail,
    CommunitySummary,
    NeuronRef,
    neuron_id,
    parse_neuron,
)

from . import fakerelease as fr


def summary_of(cid: str) -> CommunitySummary:
    return CommunitySummary.from_index(fr.summary(fr.BY_ID[cid]), fr.CLASS_NAMES)


def detail_of(cid: str, raw: dict | None = None, with_summary: bool = True) -> CommunityDetail:
    raw = raw if raw is not None else fr.detail(fr.BY_ID[cid])
    return CommunityDetail.from_files(summary_of(cid) if with_summary else None, raw, fr.CLASS_NAMES)


# --------------------------------------------------------------------------- neurons


@pytest.mark.parametrize(
    "text",
    [
        "L2:1857",
        "l2:1857",
        "L2/N1857",
        "L2_N1857",
        "L2N1857",
        "L2.1857",
        "L2,1857",
        "L2 1857",
        "2:1857",
        "2/1857",
        " L2 : 1857 ",
        "L2 : N 1857",
        "layer 2 neuron 1857",
        "Layer2 Neuron1857",
        "\tlayer   2   neuron   1857\n",
    ],
)
def test_parse_neuron_accepts_the_usual_spellings(text):
    n = parse_neuron(text)
    assert (n.layer, n.index, n.id) == (2, 1857, "L2:1857")


@pytest.mark.parametrize(
    "text",
    [
        "",
        "L2",
        "1857",
        "21857",
        "Lx:1",
        "L1234:1",
        "L2:1234567",
        "L2:-1",
        "neuron 5",
        "L2:18 57",
        "N2:4",
        "L2::1857",
        "L2:N:1857",
    ],
)
def test_parse_neuron_rejects_everything_else(text):
    with pytest.raises(ValueError, match="not a neuron reference") as err:
        parse_neuron(text)
    assert "expected e.g. L2:1857" in str(err.value)


def test_a_long_neuron_reference_is_refused_before_it_is_matched():
    # The old pattern backtracked cubically over a run of spaces: this input took seconds.
    padded = "L1" + " " * 1200 + "x"
    started = time.perf_counter()
    with pytest.raises(ValueError, match="not a neuron reference") as err:
        parse_neuron(padded)
    assert time.perf_counter() - started < 0.5
    assert len(str(err.value)) < 150  # the reference is shortened in the message
    padded_but_valid = "layer" + " " * MAX_NEURON_REF_CHARS + "2:1857"
    with pytest.raises(ValueError, match="not a neuron reference"):
        parse_neuron(padded_but_valid)


@pytest.mark.parametrize("filler", [" ", " :", ": ", " N", "L"])
def test_the_neuron_pattern_fails_in_linear_time(filler):
    # Without the length cap, too: no two quantifiers of the pattern share a run of spaces.
    for text in ("L1" + " " * 1200 + "x", "L1" + filler + " " * 1200 + "x", "layer" + " " * 1200 + "x"):
        started = time.perf_counter()
        assert _NEURON_RE.fullmatch(text) is None
        assert time.perf_counter() - started < 0.5


def test_neuron_ids_match_the_explorer():
    assert neuron_id(31, 14335) == "L31:14335"
    assert NeuronRef(layer=0, index=7).model_dump() == {"layer": 0, "index": 7, "id": "L0:7"}


# --------------------------------------------------------------------------- index entries


def test_a_summary_decodes_every_index_field():
    s = summary_of(fr.BIG)
    assert (s.id, s.name, s.class_id, s.class_name) == (fr.BIG, fr.DUPLICATE_NAME, "grammar", "Grammar")
    assert (s.gamma, s.gammas, s.curated) == (64, [64], None)
    assert (s.n_neurons, s.n_layers, s.layer_min, s.layer_max, s.n_prompts) == (10, 4, 0, 3, 19000)
    assert s.main_span.layers == [0, 1, 2, 3] and s.main_span.n_prompts == 19000
    assert (s.nec_med, s.suff_med) == (1.68, 0.121)
    assert s.total.model_dump() == {
        "n_prompts": 25000,
        "n_neurons": 12,
        "n_layers": 6,
        "layer_min": 0,
        "layer_max": 12,
    }
    assert s.example.cut is True and s.example.next == " are"
    assert s.example.prompt.endswith("the whole team")
    assert (s.example.base.token, s.example.base.p) == (" are", 0.81)
    assert (s.example.ablated.token, s.example.ablated.p) == (" is", 0.64)
    assert (
        s.url
        == EXPLORER_URL.format(cid=fr.BIG)
        == "https://www.goodfire.com/demos/neuron-communities#c/300101"
    )
    assert s.span_label == "L0-L3" and s.mirrored is False
    assert summary_of(fr.CAFE).span_label == "L18"
    assert summary_of(fr.CASTLES).curated == "≥10 prompts, test label 3 (topic)"
    assert "span_label" in s.model_dump()


def test_the_index_example_of_a_document_end():
    ex = summary_of(fr.SUPPRESS_TWIN).example
    assert ex.next == "" and ex.base.token == fr.END and ex.base.p == 1.0


def test_a_sparse_or_odd_index_entry_still_loads():
    s = CommunitySummary.from_index({"id": 42})
    assert (s.id, s.name, s.class_id, s.class_name, s.gamma, s.gammas) == (
        "42",
        "",
        "other",
        "other",
        None,
        [],
    )
    assert (s.n_neurons, s.n_prompts, s.layer_min, s.span_label, s.example) == (0, 0, None, "?", None)
    odd = CommunitySummary.from_index(
        {
            "id": "7",
            "class": "lexical",
            "gammas": [256, "x", 1024],
            "n_neurons": "12",
            "n_layers": "many",
            "nec_med": "1.5",
            "suff_med": "n/a",
            "curated": 1,
            "total": {"n_neurons": "3", "layer_min": None},
            "example": {"prompt": "abc", "base": {"p": 0.5}, "ablated": "nope"},
            "unknown_new_field": {"ignored": True},
        }
    )
    assert odd.class_name == "lexical"  # no class names given: the id stands in
    assert (odd.gamma, odd.gammas) == (256, [256, 1024])
    assert (odd.n_neurons, odd.n_layers, odd.nec_med, odd.suff_med, odd.curated) == (12, 0, 1.5, None, "1")
    assert odd.total.n_neurons == 3 and odd.total.layer_min is None
    assert odd.example.prompt == "abc" and odd.example.base is None and odd.example.ablated is None
    assert CommunitySummary.from_index({"id": 1, "example": ["not", "a", "dict"]}).example is None


# --------------------------------------------------------------------------- detail files


def test_a_detail_file_decodes_every_field():
    d = detail_of(fr.BIG)
    assert d.mirrored is True and d.description.startswith("Raises the plural form")
    assert d.taxonomy.model_dump() == {
        "level1": "grammar",
        "primary": "agreement",
        "secondary": "number agreement",
        "function": "selects plural verb forms",
    }
    assert d.canonical_gamma == 64
    assert [(m.gamma, m.id, m.canonical) for m in d.family] == [(64, fr.BIG, True), (256, fr.INNER, False)]
    assert d.family[1].n_neurons == 3 and d.family[1].n_prompts == 7400
    assert len(d.neurons) == 12 and d.neurons[0].id == "L0:11"
    assert [(n.layer, n.index) for n in d.always_on] == list(fr.HUBS)
    assert d.layers == [0, 1, 2, 3, 9, 12]
    assert d.neurons_by_layer() == {
        0: [11, 205, 3001],
        1: [77, 4096],
        2: [12, 4321],
        3: [999, 1500, 14000],
        9: [1234],
        12: [50],
    }
    ms = d.main_span
    assert (ms.key, ms.layers, ms.n_prompts, ms.n_prompts_whole) == (
        "L0,L1,L2,L3",
        [0, 1, 2, 3],
        19000,
        18999,
    )
    assert ms.n_tested == 57010 and ms.median_nec == 1.512 and ms.whole_best.key == "L0"
    t = d.tests
    assert (t.n_tested, t.n_necessary_whole, t.n_necessary_span) == (57010, 57005, 57003)
    assert t.bins == {"log_min": -3.0, "log_max": 1.5, "n": 18.0}
    assert len(t.necessity.counts) == 45 and len(t.sufficiency.counts) == 18
    assert (t.necessity.tau, t.sufficiency.tau, t.layer_necessity.tau) == (0.7, 0.2, 0.7)
    assert t.sufficiency.pass_rate == 0.35 and t.necessity.n == 57003
    assert d.n_spans_evaluated == 21 and len(d.coverage) == 1
    cov = d.coverage[0]
    assert (cov.gamma, cov.id, cov.layers, cov.n_neurons) == (64, fr.BIG, [0, 1, 2, 3, 9, 12], 12)
    assert len(cov.cells) == 21
    best = max(cov.cells, key=lambda c: c.n_prompts)
    assert (best.first, best.last, best.n_prompts, best.n_tested, best.n_prompts_whole) == (
        0,
        3,
        19000,
        57010,
        19001,
    )
    assert d.topk == 3 and d.n_prompts_in_file == len(d.prompts) == 6


def test_compact_prompts_decode_in_every_variant():
    p1, p2, p3, p4, p5, p6 = detail_of(fr.BIG).prompts
    assert (p1.id, p1.cut, p1.target, p1.after) == (
        "p1000001",
        True,
        " are",
        " are ready to vote on the final plan next week.",
    )
    assert (p1.nec, p1.suff, p1.layer_nec) == (2.104, 0.083, 2.39)
    assert [(t.token, t.p) for t in p1.base] == [(" are", 0.81), (" is", 0.12), (" were", 0.03)]
    assert [t.token for t in p1.ablated] == [" is", " are", " was"]
    assert [t.token for t in p1.only] == [" are", " is", " were"]
    assert p2.cut is False and p2.text == "The family"  # "c" left out: not cut
    assert (p3.target, p3.after, p3.base[0].token) == ("", "", fr.END)  # end of the document
    assert [t.token for t in p4.base] == [" are", " are", " were"]  # one token index used twice
    assert p5.text == "Die Mannschaft „Grüne Löwen“ aus München — 東京のチーム 🚀 —"
    assert p6.text.startswith("<b>Crew</b> | *members*")


def test_whitespace_tokens_survive_decoding():
    p = detail_of(fr.TABLES).prompts[0]
    assert p.target == " |" and p.text.startswith("| a | b |\n")
    assert [t.token for t in p.base] == [" |", "\n", "\t"]
    assert [t.token for t in p.ablated] == ["  ", " `", "|"]


def test_compact_encoding_edge_cases():
    raw = {
        "id": "5",
        "tokens": ["a", "b"],
        "prompts": [
            {"id": "x", "t": "ctx", "c": True, "b": [[0, 0.5], [7, 0.2], [1, None], [0], "junk", [0, 1, 2]]},
            {"id": "y", "t": "ctx", "c": 0, "x": "z", "f": "after", "a": [["old", 0.3]]},
            "not a prompt",
            {
                "id": "z",
                "text": "already decoded",
                "target": " t",
                "cut": True,
                "base": [{"token": "q", "p": 1}],
            },
        ],
        "neurons": [{"layer": 1, "idx": 2}, [3, 4], {"layer": "x"}, [5], "L6:7"],
        "always_on": None,
        "coverage": [{"layers": [4, 6], "cells": [[0, 1, 5], [0, 2, 9], [1, 1], [1, 1, None, 3, 4]]}],
        "tests": {"bins": {"n": 18, "label": "x"}, "nec": "broken"},
        "family": {"members": [{"gamma": 64}, {"id": 5, "gamma": "x"}]},
        "taxonomy": "not a dict",
    }
    d = CommunityDetail.from_files(None, raw)
    first, second, third = d.prompts
    assert first.cut is True and [(t.token, t.p) for t in first.base] == [("a", 0.5), ("7", 0.2), ("b", 0.0)]
    assert second.cut is False and (second.target, second.after) == ("z", "after")
    assert [(t.token, t.p) for t in second.ablated] == [("old", 0.3)]  # uncompressed: the token itself
    assert third.text == "already decoded" and third.cut and third.base[0].token == "q"
    assert [(n.layer, n.index) for n in d.neurons] == [(1, 2), (3, 4)] and d.always_on == []
    cells = d.coverage[0].cells
    assert [(c.first, c.last, c.n_prompts) for c in cells] == [(4, 6, 5), (6, 6, 0)]
    assert cells[1].n_tested == 3 and cells[1].n_prompts_whole == 4
    assert d.coverage[0].id == "5"  # no id in the coverage entry: the community's own
    assert d.tests.bins == {"n": 18.0} and d.tests.necessity is None
    assert [(m.id, m.gamma, m.canonical) for m in d.family] == [
        ("5", None, False)
    ] and d.canonical_gamma is None
    assert d.taxonomy is None and d.description is None and d.topk is None


def test_without_an_index_entry_the_detail_file_stands_alone():
    d = detail_of(fr.CAPITALS, with_summary=False)
    assert (d.id, d.name, d.class_id, d.class_name) == (
        fr.CAPITALS,
        fr.BY_ID[fr.CAPITALS].name,
        "retrieval",
        "Retrieval and computation",
    )
    assert (d.n_neurons, d.n_layers, d.n_prompts, d.gamma) == (7, 4, 4200, 1024)
    assert d.main_span.key == "L14,L15,L16,L17" and d.total.layer_max == 20
    assert d.layer_min is None and d.span_label == "?"  # only the index carries the span's first/last layer


def test_the_detail_file_wins_over_the_index_entry():
    raw = copy.deepcopy(fr.detail(fr.BY_ID[fr.BIG]))
    raw.update(
        name="Renamed in the detail file", curated="by hand", n_prompts=5, n_neurons="6", n_layers=None
    )
    raw["class"] = "lexical"
    del raw["main_span"]
    d = detail_of(fr.BIG, raw)
    assert (d.name, d.curated, d.class_id, d.class_name) == (
        "Renamed in the detail file",
        "by hand",
        "lexical",
        "Common phrases",
    )
    assert (d.n_prompts, d.n_neurons, d.n_layers) == (5, 6, 4)  # n_layers missing: the index value stays
    assert d.main_span.layers == [0, 1, 2, 3] and d.main_span.key is None  # the index's span
    assert (d.layer_min, d.layer_max, d.url) == (0, 3, EXPLORER_URL.format(cid=fr.BIG))
