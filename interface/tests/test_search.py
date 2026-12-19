import dataclasses
import math
import random
import re
import time

import pytest

from nc_interface import search
from nc_interface.config import Settings
from nc_interface.models import CommunitySummary
from nc_interface.search import (
    DEFAULT_REGEX_SECONDS,
    MAX_IDS,
    MAX_TERMS,
    Doc,
    RegexBudget,
    SearchIndex,
    SearchQuery,
    _bounds,
    fold,
    parse_query,
)
from nc_interface.service import Communities

from . import fakerelease as fr

GRAMMAR = {fr.BIG, fr.INNER, fr.POSSESSIVE}
CALIBRATION = {fr.SUPPRESS, fr.SUPPRESS_TWIN, fr.PERCENT}
ALL = {c.id for c in fr.COMMUNITIES}


def ids(nc: Communities, query: str | SearchQuery, **fields) -> list[str]:
    q = SearchQuery(q=query, limit=100, **fields) if isinstance(query, str) else query
    return [h.community.id for h in nc.search(q).hits]


# --------------------------------------------------------------------------- text


def test_whole_words_rank_before_word_starts(mirrored):
    res = mirrored.search("verb")
    found = [h.community.id for h in res.hits]
    assert set(found[:2]) == {fr.BIG, fr.INNER} and found[2:] == [fr.COMPOUND]  # "verbatim"
    by_id = {h.community.id: h for h in res.hits}
    assert by_id[fr.COMPOUND].matched == ["description"]
    assert by_id[fr.COMPOUND].score < min(by_id[fr.BIG].score, by_id[fr.INNER].score)
    assert "name" in by_id[fr.BIG].matched


def test_a_word_start_is_found_even_without_a_star(mirrored):
    assert set(ids(mirrored, "plur")) == set(ids(mirrored, "plural")) == {fr.BIG, fr.INNER, fr.POSSESSIVE}
    assert ids(mirrored, "pl") == []  # two letters: whole words only


def test_exact_phrases(mirrored):
    assert ids(mirrored, '"once in a blue moon"') == [fr.IDIOM]
    assert ids(mirrored, '"blue once"') == []
    assert ids(mirrored, '"cafe culture"') == [fr.CAFE]  # accents do not matter
    assert ids(mirrored, '""') == ids(mirrored, "")  # an empty phrase is ignored


def test_phrases_match_on_word_boundaries(mirrored):
    assert set(ids(mirrored, '"verb"')) == {fr.BIG, fr.INNER}  # not COMPOUND's "verbatim"
    assert ids(mirrored, '"astl"') == []  # inside "castles"
    assert ids(mirrored, '"lue moo"') == []
    assert ids(mirrored, '"blue moon"') == [fr.IDIOM]
    assert ids(mirrored, '"astl"', match="substring") == [fr.CASTLES]  # quotes in substring mode
    assert mirrored.search('"verb"').hits[0].snippet.count("«verb»") == 1


def test_exclusions(mirrored):
    assert set(ids(mirrored, "plural")) == {fr.BIG, fr.INNER, fr.POSSESSIVE}
    assert ids(mirrored, "plural -verb") == [fr.POSSESSIVE]
    assert ids(mirrored, 'plural -"collective nouns"') == [fr.POSSESSIVE]
    assert ids(mirrored, "suppress NOT bar") == [fr.PERCENT]
    not_german = ids(mirrored, "NOT german")
    assert len(not_german) == 13 and fr.COMPOUND not in not_german


def test_prefixes_and_or(mirrored):
    assert set(ids(mirrored, "suppress* OR castles")) == CALIBRATION | {fr.CASTLES}
    assert ids(mirrored, "castles OR moats") == [fr.CASTLES]
    assert ids(mirrored, "castles or moats") == []  # lower-case "or" is a word that must occur too
    assert set(ids(mirrored, "castles OR")) == {fr.CASTLES}  # a trailing OR changes nothing
    assert set(ids(mirrored, "OR castles")) == {fr.CASTLES}  # nor does a leading one


@pytest.mark.parametrize(
    ("query", "what"),
    [
        ("L1:77 OR L3:999", "L1:77 is a neuron, and every neuron named must be in the community"),
        ("castles OR L3:999", "L3:999 is a neuron"),
        (
            "castles OR class:grammar plural",
            "class:grammar is a filter, and every filter applies to the whole",
        ),
        ("castles class:grammar OR plural", "class:grammar is a filter"),
        ("castles OR -sort:name plural", "-sort:name is a filter"),  # an option left out is none (an error)
        ("castles OR #300101", "#300101 names a community, and ids keep only the communities they name"),
        (f"castles OR {fr.BIG}", f"{fr.BIG} names a community"),  # a bare number that is an id
        ("castles OR -plural", "-plural leaves a term out, which OR cannot join"),
        ("-plural OR castles", "-plural leaves a term out"),
        ('castles OR -"collective nouns"', '-"collective nouns" leaves a term out'),
        ("castles OR NOT plural", "NOT plural leaves a term out"),
        ("castles NOT OR plural", "NOT stands right before the word or phrase it leaves out"),
    ],
)
def test_or_next_to_what_it_cannot_join_is_an_error(mirrored, query, what):
    # Before: an OR next to a neuron, an id, a filter or an excluded term was dropped or joined the next word,
    # without a word: "L1:77 OR L3:999" needed both neurons, "castles OR class:grammar plural" searched
    # (castles OR plural) in grammar, "castles OR -plural" left plural out of every hit.
    with pytest.raises(ValueError, match=re.escape(what)) as info:
        mirrored.search(SearchQuery(q=query))
    assert str(info.value).startswith("OR joins words and phrases; ")


def test_or_joins_words_and_phrases_with_filters_neurons_and_ids_elsewhere(mirrored):
    grammar = set(ids(mirrored, "castles OR plural class:grammar"))
    assert grammar == set(ids(mirrored, "class:grammar castles OR plural")) == GRAMMAR
    assert set(ids(mirrored, "L1:77 castles OR plural")) == {fr.BIG, fr.INNER}
    assert ids(mirrored, '#300301 castles OR "blue moon"') == [fr.CASTLES]
    assert set(ids(mirrored, "castles OR plural -verb")) == {fr.CASTLES, fr.POSSESSIVE}


@pytest.mark.parametrize("option", ["seed:5", "sort:name", "sort:random", "match:substring", "match:words"])
def test_or_does_not_see_the_options_of_a_search(mirrored, option):
    # sort:, seed: and match: keep no community out and apply wherever they stand.  Before, an OR next to one
    # was refused as next to a filter that "applies to the whole search": also the seed that every page of a
    # random order says to add ("add seed:N to the query"), behind a query that ends in OR (accepted as it is).
    same = set if option == "sort:random" else list  # each random order draws a seed of its own
    plain = same(ids(mirrored, f"castles OR plural {option}"))
    assert set(plain) == set(ids(mirrored, "castles OR plural")) and len(plain) > 1
    for q in (f"castles OR {option} plural", f"castles {option} OR plural", f"{option} OR castles OR plural"):
        assert same(ids(mirrored, q)) == plain, q
    assert same(ids(mirrored, f"castles OR {option}")) == same(
        ids(mirrored, f"castles {option}")
    )  # OR at the end


@pytest.mark.parametrize("option", ["seed:5", "sort:name", "match:substring", "match:words"])
def test_not_does_not_see_the_options_of_a_search_either(mirrored, option):
    # A NOT before sort:, seed: or match: waits for the next term, as an OR joins across them.  Before, a seed
    # added to page through a query that ends in NOT ("plural NOT seed:5"; a NOT at the end is accepted as it
    # is) was the 400 "-seed: only class can be negated", and "NOT match:words verb" refused the match.
    left_out = ids(mirrored, f"castles OR plural -verb {option}")
    assert left_out and set(left_out) < set(ids(mirrored, f"castles OR plural {option}"))
    for q in (f"castles OR plural NOT {option} verb", f"{option} castles OR plural NOT verb"):
        assert ids(mirrored, q) == left_out, q
    assert ids(mirrored, f"castles OR plural NOT {option}") == ids(mirrored, f"castles OR plural {option}")
    key = option.split(":")[0]
    with pytest.raises(ValueError, match=f"-{key}: only class can be negated"):
        mirrored.search(SearchQuery(q=f"castles -{option}"))  # an option left out is still an error


def test_a_random_order_that_ends_in_or_pages_on_with_the_seed_its_note_names(mirrored):
    first = mirrored.search(SearchQuery(q="sort:random plural OR", limit=1))
    (note,) = first.notes
    seed = first.query.seed
    assert f"add seed:{seed} to the query" in note
    order = [h.community.id for h in mirrored.search(SearchQuery(q=f"seed:{seed} plural", limit=50)).hits]
    paged = []
    for offset in range(first.total):  # as the note says: the seed appended, the query as it was
        page = mirrored.search(SearchQuery(q=f"sort:random plural OR seed:{seed}", limit=1, offset=offset))
        assert page.notes == [] and page.total == first.total
        paged += [h.community.id for h in page.hits]
    assert paged == order and order[0] == first.hits[0].community.id


def test_a_star_that_markdown_escaped_is_text_not_a_prefix(nc, release):
    # Markdown writes a star of the text as \* (bold\*).  Before, bold\* copied from it also searched the prefix
    # bold* (every word that starts with "bold"): the escape turned back into the operator it was meant to stop.
    index = fr.index()
    names = {fr.BIG: "Predicts bold* markers", fr.INNER: "Boldface headings"}
    for entry in index["communities"]:
        if entry["id"] in names:
            entry["name"] = names[entry["id"]]
    release.put("index.json", index)
    assert set(ids(nc, "bold*")) == {fr.BIG, fr.INNER}  # the prefix
    assert (
        ids(nc, "bold\\*") == ids(nc, '"bold*"') == [fr.BIG]
    )  # the text, as written in Markdown or in quotes
    assert ids(nc, "-bold\\* bold*") == [fr.INNER]
    parsed = parse_query(SearchQuery(q="a\\*"))
    assert [[(t.kind, t.text) for t in g] for g in parsed.groups] == [
        [("substring", "a\\*"), ("substring", "a*")]
    ]


def test_a_phrase_quoted_from_a_line_start_that_markdown_escaped_finds_its_text(nc, release):
    # A description quoted in Markdown escapes what would open a list or a heading at the start of a line
    # (\- \+ \= 1\. 2\)).  Before, a phrase quoted from such a line found nothing: only the special characters
    # (\* \_ \& ...) were taken back.
    from nc_interface import render

    text = (
        "Intro line\n1. Fires on castles today\n- dash item here\n+ plus line\n= equals line\n2) paren item"
    )
    detail = fr.detail(fr.BY_ID[fr.BIG])
    detail["description"] = text  # a local release may have descriptions of several lines (a list)
    release.put(f"communities/{fr.BIG}.json", detail)
    quoted = render._md_quote(nc.community(fr.BIG).description).splitlines()  # fetched: now it is searched
    assert quoted[1:] == [
        "> 1\\. Fires on castles today", "> \\- dash item here", "> \\+ plus line", "> \\= equals line",
        "> 2\\) paren item",
    ]  # fmt: skip
    for line in quoted[1:]:
        phrase = line.removeprefix("> ")
        assert ids(nc, f'"{phrase}"') == [fr.BIG], phrase  # as the Markdown writes it
        assert ids(nc, phrase.split()[0] + " " + phrase.split()[1]) == [fr.BIG], phrase  # bare words too
    assert ids(nc, '"1. Fires on castles"') == ids(nc, '"- dash item"') == [fr.BIG]  # and as the text has it


def test_punctuation_is_searched_as_a_substring(mirrored):
    assert ids(mirrored, "'s'") == [fr.POSSESSIVE]
    assert ids(mirrored, "%") == [fr.PERCENT]
    assert ids(mirrored, "->") == [fr.PERCENT]
    pipes = ids(mirrored, "|")  # <|end_of_text|> (a predicted token of 300101 and 300602) has pipes too
    assert pipes[0] == fr.TABLES and set(pipes) == {fr.TABLES, fr.BIG, fr.SUPPRESS_TWIN}
    assert ids(mirrored, '"| a |"') == [fr.TABLES]
    assert ids(mirrored, '"foo:bar"') == []  # quoted: text, never a filter


def test_accents_and_case_fold(mirrored):
    for query in ("Zürich", "zurich", "ZURICH", "cafe", "Café"):
        assert ids(mirrored, query) == [fr.CAFE], query
    assert ids(mirrored, "uber") == [fr.COMPOUND]
    assert fold("  Über\tCAFÉ ") == "uber cafe"


def test_match_modes(mirrored, settings):
    assert ids(mirrored, "astl") == []  # inside a word: not a word start
    assert ids(mirrored, "astl", match="substring") == [fr.CASTLES]
    assert ids(mirrored, "bl(ue|ack) moon", match="regex") == [fr.IDIOM]
    assert ids(mirrored, "match:regex ^suppress") == ids(mirrored, "^suppress", match="regex")
    assert set(ids(mirrored, "match:regex ^suppress")) == CALIBRATION
    with pytest.raises(ValueError, match="regex: "):
        mirrored.search(SearchQuery(q="(", match="regex"))
    with pytest.raises(ValueError, match="longer than 200"):
        mirrored.search(SearchQuery(q="a" * 201, match="regex"))
    mirrored.settings = settings.with_overrides(allow_regex=False)
    with pytest.raises(ValueError, match="NC_ALLOW_REGEX=0"):
        mirrored.search(SearchQuery(q="moon", match="regex"))


def test_match_applies_to_the_whole_query_wherever_it_stands(mirrored):
    # before, match: changed only the terms after it, while the echoed query named it for all of them
    assert ids(mirrored, "s.ppress match:regex") == ids(mirrored, "match:regex s.ppress") != []
    assert mirrored.search("s.ppress match:regex").query.match == "regex"
    assert ids(mirrored, "astl match:substring") == ids(mirrored, "match:substring astl") == [fr.CASTLES]
    # the check for unknown filters reads the mode of the whole query as well
    assert ids(mirrored, "foo:bar match:regex") == ids(mirrored, "match:regex foo:bar") == []
    with pytest.raises(ValueError, match="unknown filter 'foo:'"):
        mirrored.search("foo:bar match:words")
    assert mirrored.search("match:regex astl match:substring").query.match == "substring"  # the last one wins
    assert ids(mirrored, '"match:regex" castles') == []  # in quotes it is text
    with pytest.raises(ValueError, match="only class can be negated"):
        mirrored.search("-match:regex castles")
    # a NOT before match: waits for the next term (match: keeps no community out, as sort: and seed: do)
    assert mirrored.search("NOT match:regex castles").query.match == "regex"
    left_out = ids(mirrored, "NOT match:regex castles")
    assert left_out == ids(mirrored, "match:regex -castles") and left_out and fr.CASTLES not in left_out


def test_a_regular_expression_reads_the_original_text(mirrored):
    # accents, line breaks and spaces mean what they say; only case is ignored (words still fold accents)
    assert ids(mirrored, "match:regex Café") == ids(mirrored, "match:regex zürich") == [fr.CAFE]
    assert ids(mirrored, "match:regex ZÜRICH") == [fr.CAFE]
    assert ids(mirrored, "match:regex zurich") == [] and ids(mirrored, "zurich") == [fr.CAFE]
    assert set(ids(mirrored, "match:regex [üé]")) == {fr.CAFE, fr.COMPOUND}
    assert mirrored.search("match:regex Zürich").hits[0].snippet.count("«Zürich»") == 1
    # a prompt text keeps its line breaks: \n finds one, a space does not stand in for it
    assert ids(mirrored, r"in:prompts match:regex \|\n\|---") == [fr.TABLES]
    assert ids(mirrored, r"in:prompts match:regex \|\x20\|---") == []
    assert ids(mirrored, r"match:regex in:prompts München") == [fr.BIG]


def test_snippets_mark_the_first_match(mirrored):
    hit = mirrored.search("defences").hits[0]
    assert hit.matched == ["description"]
    assert hit.snippet == "Fires in texts about medieval castles and their «defences»."
    assert mirrored.search("drawbridges").hits[0].snippet == "Medieval castles, moats and «drawbridges»"
    assert mirrored.search("class:topic").hits[0].snippet is None  # no text, no snippet


@pytest.mark.parametrize("query", ["zurich", "Zürich", "ZURICH", '"vienna and zurich"', "zur*"])
def test_a_snippet_marks_an_accented_word_found_without_its_accents(mirrored, query):
    # matching folds the accents away; the snippet must still find the word in the original text (before: none)
    hit = mirrored.search(query).hits[0]
    assert hit.community.id == fr.CAFE
    assert hit.snippet is not None and re.search("«[^»]*Zür", hit.snippet), hit.snippet  # (zur* marks «Zür»)


@pytest.mark.parametrize("query", ["munchen", "München", '"grune lowen"', "LÖW*", "mannschaft grune"])
def test_a_prompt_found_through_an_accented_word_is_shown(mirrored, query):
    # before: matched ["prompts"] but no prompt and no snippet, the evidence for the hit missing
    hit = next(h for h in mirrored.search(f"in:prompts {query}").hits if h.community.id == fr.BIG)
    assert hit.matched == ["prompts"]
    assert [p.prompt_id for p in hit.prompts] == ["p1000005"]
    marked = re.search("«(.*?)»", hit.prompts[0].snippet).group(1)
    assert fold(marked) in fold("Die Mannschaft „Grüne Löwen“ aus München") and marked[-1] != " "


def test_snippets_mark_the_original_text_whatever_folding_does():
    text = "Le Cha\u0302teau de Montrichard · ΟΔΟΣ ﬁnal · Oslo, Tōkyō"
    for needle, kind, shown in [
        ("chateau", "word", "Cha\u0302teau"),  # the accent written as a mark of its own goes with its letter
        ("οδος", "word", "ΟΔΟΣ"),  # a final sigma
        ("final", "word", "ﬁnal"),  # a ligature
        ("tokyo", "prefix", "Tōkyō"),
        ("oslo, tokyo", "substring", "Oslo, Tōkyō"),
    ]:
        span = search._find(text, [search.Term(fold(needle), kind)])
        assert span is not None and text[span[0] : span[1]] == shown, needle


# --------------------------------------------------------------------------- ids and neurons


def test_ids_open_communities_directly(mirrored):
    assert ids(mirrored, fr.BIG) == [fr.BIG]
    assert ids(mirrored, "#c/9001") == [fr.PERCENT]
    assert ids(mirrored, "c/52017") == [fr.FOUNDED]
    assert ids(mirrored, "#52017") == [fr.FOUNDED]
    assert ids(mirrored, "id:9001,300101") == [fr.BIG, fr.PERCENT]  # ranked by prompts
    assert ids(mirrored, "id:#300102") == [fr.INNER]
    # id: takes every form a bare id takes
    assert ids(mirrored, "id:c/300102,#c/52017") == [fr.INNER, fr.FOUNDED]
    assert ids(mirrored, SearchQuery(ids=["c/300102"], limit=50)) == [fr.INNER]
    assert ids(mirrored, "#999999") == []
    assert ids(mirrored, "#c/300101 plural") == [fr.BIG]
    assert ids(mirrored, "1000") == []  # a number that is no id is searched as text
    assert ids(mirrored, SearchQuery(ids=[fr.CAFE, "#300301"], limit=50)) == [fr.CASTLES, fr.CAFE]


def test_neuron_filters_before_anything_is_mirrored(nc):
    res = nc.search("L1:77")
    assert res.total == 0
    assert res.notes and "neuron filters cover only the 0 of 14 communities" in res.notes[0]


@pytest.mark.parametrize("spelling", ["L1:77", "L1/N77", "L1_N77", "L1.77", "neuron:L1:77", "neuron:1:77"])
def test_neuron_filters(mirrored, spelling):
    assert ids(mirrored, spelling) == [fr.BIG, fr.INNER]


def test_several_neurons_must_all_be_contained(mirrored):
    assert ids(mirrored, "L1:77 L3:999") == [fr.BIG]
    assert ids(mirrored, SearchQuery(neurons=["L8:10", "L10:55"], limit=10)) == [fr.IDIOM]
    assert ids(mirrored, "L0:17") == []  # a hub belongs to no community
    res = mirrored.search("L8:10")
    assert [h.community.id for h in res.hits] == [fr.PHRASE, fr.IDIOM]
    assert res.notes == []  # 9001 has no detail file upstream: the mirror is complete


# --------------------------------------------------------------------------- structured filters


def test_class_filters(mirrored):
    assert set(ids(mirrored, "class:grammar,topic")) == GRAMMAR | {fr.CASTLES, fr.CAFE}
    assert set(ids(mirrored, "class:suppression")) == CALIBRATION
    assert set(ids(mirrored, "class:Grammatik")) == GRAMMAR
    assert set(ids(mirrored, "cls:lexical")) == {fr.PHRASE, fr.IDIOM}
    assert set(ids(mirrored, "class:Token-Suppression")) == CALIBRATION
    assert set(ids(mirrored, SearchQuery(classes=["topic"], limit=50))) == {fr.CASTLES, fr.CAFE}


def test_structured_classes_accept_names_and_aliases_like_inline_ones(mirrored):
    assert set(ids(mirrored, SearchQuery(classes=["Topic"], limit=50))) == {fr.CASTLES, fr.CAFE}
    assert set(ids(mirrored, SearchQuery(classes=["suppression"], limit=50))) == CALIBRATION
    with pytest.raises(ValueError, match="class: unknown class 'purple'"):
        mirrored.search(SearchQuery(classes=["purple"]))


def test_classes_can_be_left_out(mirrored):
    assert set(ids(mirrored, "-class:grammar")) == ALL - GRAMMAR
    assert set(ids(mirrored, "NOT class:grammar")) == ALL - GRAMMAR
    assert set(ids(mirrored, "-class:grammar -cls:Token-Suppression")) == ALL - GRAMMAR - CALIBRATION
    assert set(ids(mirrored, "-class:grammar,calibration")) == ALL - GRAMMAR - CALIBRATION
    assert set(ids(mirrored, "class:grammar,topic -class:topic")) == GRAMMAR
    assert ids(mirrored, "plural -class:grammar") == []
    left_out = SearchQuery(exclude_classes=["Topic"], limit=50)  # names and aliases, like -class:
    assert set(ids(mirrored, left_out)) == ALL - {fr.CASTLES, fr.CAFE}
    res = mirrored.search("-class:grammar")
    assert res.query.exclude_classes == ["grammar"] and res.query.classes is None
    with pytest.raises(ValueError, match="class: unknown class 'purple'"):
        mirrored.search("-class:purple")


@pytest.mark.parametrize("query", ["-gamma:64", "NOT gamma:64", "-id:9001", "-sort:id", "NOT in:prompts"])
def test_only_class_can_be_negated(mirrored, query):
    with pytest.raises(ValueError, match="only class can be negated"):
        mirrored.search(query)


@pytest.mark.parametrize("query", ["frobnicate:1", "-frobnicate:1", "NOT colour:red", "plural shape:round"])
def test_unknown_filters_are_errors(mirrored, query):
    with pytest.raises(ValueError, match=r"unknown filter '[a-z]+:' in .*the filters are id:, class:"):
        mirrored.search(query)


@pytest.mark.parametrize(
    "query",
    ["http://x", "https://example.com/a:b", "std::map", "Q:A", "note:", "12:30", "L2:1857", '"frobnicate:1"'],
)
def test_text_that_only_looks_like_a_filter_still_works(mirrored, query):
    res = mirrored.search(query)
    if query == "L2:1857":
        assert res.query.neurons == ["L2:1857"]
    else:
        assert res.total == 0 and not res.query.neurons


def test_inline_ranges_must_not_be_reversed(mirrored):
    with pytest.raises(ValueError, match=r"layer: the range '14\.\.10' is reversed; write 10\.\.14"):
        mirrored.search("layer:14..10")
    for query in ("neurons:16-4", "span:20–3", "nec:2..1.5", "prompts:1000..10"):
        with pytest.raises(ValueError, match="is reversed"):
            mirrored.search(query)
    assert set(ids(mirrored, "layer:10..10")) == set(ids(mirrored, "layer:10"))


def test_structured_ranges_must_not_be_reversed():
    for low, high in (("min_neurons", "max_neurons"), ("layer_from", "layer_to"), ("min_nec", "max_nec")):
        with pytest.raises(ValueError, match=rf"{low} \(8(\.0)?\) is larger than {high} \(2(\.0)?\)"):
            SearchQuery(**{low: 8, high: 2})
    assert SearchQuery(min_nec=1.5, max_nec=1.5).min_nec == 1.5


def test_gamma_filters(mirrored):
    assert len(ids(mirrored, "gamma:64,256")) == 10
    assert set(ids(mirrored, "gamma:1024")) == {fr.CAPITALS, fr.IDIOM, fr.SUPPRESS_TWIN, fr.POSSESSIVE}
    assert set(ids(mirrored, SearchQuery(gammas=[64], limit=50))) == {fr.BIG, fr.CAFE, fr.TABLES, fr.PERCENT}


def test_size_and_layer_count_filters(mirrored):
    small = {fr.CAFE, fr.COMPOUND, fr.SUPPRESS, fr.SUPPRESS_TWIN, fr.PERCENT, fr.POSSESSIVE}
    assert set(ids(mirrored, "neurons:<=2")) == small
    assert set(ids(mirrored, "size:4..16")) == {fr.BIG, fr.CAPITALS, fr.CASTLES, fr.TABLES, fr.PHRASE}
    assert ids(mirrored, "neurons:>8") == [fr.BIG]
    assert set(ids(mirrored, "neurons:3")) == {fr.INNER, fr.FOUNDED, fr.IDIOM}
    assert set(ids(mirrored, SearchQuery(min_neurons=4, max_neurons=7, limit=50))) == {
        fr.CAPITALS,
        fr.CASTLES,
        fr.TABLES,
        fr.PHRASE,
    }
    assert set(ids(mirrored, "layers:>=3")) == {fr.BIG, fr.CAPITALS, fr.CASTLES}


def test_layer_overlap_and_span_within(mirrored):
    assert set(ids(mirrored, "layer:10..14")) == {fr.CAPITALS, fr.FOUNDED, fr.IDIOM}
    assert set(ids(mirrored, "span:8..12")) == {fr.PHRASE, fr.IDIOM, fr.FOUNDED}
    assert set(ids(mirrored, "layer:29")) == {fr.SUPPRESS, fr.SUPPRESS_TWIN}
    assert set(ids(mirrored, "layer:..0")) == {fr.BIG}
    q = SearchQuery(layer_from=20, layer_to=31, span_within=True, limit=50)
    assert set(ids(mirrored, q)) == {fr.CASTLES, fr.SUPPRESS, fr.SUPPRESS_TWIN, fr.PERCENT}


@pytest.mark.parametrize(
    ("combined", "single"),
    [
        ("neurons:>=4 neurons:<=7", "neurons:4..7"),
        ("size:>3 neurons:<8", "neurons:4..7"),
        ("neurons:1..7 neurons:3..10", "neurons:3..7"),
        ("layers:>=2 layers:<=3", "layers:2..3"),
        ("prompts:>=100 prompts:<1000", "prompts:100..999"),
        ("nec:>=1 nec:<=2", "nec:1..2"),
        ("suff:>0.1 suff:<=0.15", "suff:>0.1 suff:..0.15"),
        ("layer:10..14 layer:12..20", "layer:12..14"),
        ("layer:>=10 layer:<=14", "layer:10..14"),
        ("span:0..20 span:10..31", "span:10..20"),
    ],
)
def test_two_bounds_of_one_range_both_hold(mirrored, combined, single):
    # the second bound narrows the range; before, it replaced the first one, which was silently lost
    res, expected = (
        mirrored.search(SearchQuery(q=combined, limit=50)),
        mirrored.search(SearchQuery(q=single, limit=50)),
    )
    assert [h.community.id for h in res.hits] == [h.community.id for h in expected.hits]
    for low, high in search._RANGES:
        assert (getattr(res.query, low), getattr(res.query, high)) == (
            getattr(expected.query, low),
            getattr(expected.query, high),
        )
    assert res.query.span_within == expected.query.span_within


def test_inline_ranges_narrow_the_structured_ones(mirrored):
    # the web page's filter panel sends min_layers next to the typed query, an agent may send both too
    pairs = [
        (SearchQuery(q="layers:<=3", min_layers=2, limit=50), "layers:2..3"),
        (SearchQuery(q="neurons:<=7", min_neurons=4, limit=50), "neurons:4..7"),
        (SearchQuery(q="neurons:>=3", max_neurons=4, limit=50), "neurons:3..4"),
        (SearchQuery(q="nec:<2", min_nec=1.0, limit=50), "nec:>=1 nec:<2"),
        (SearchQuery(q="layer:12..20", layer_from=10, layer_to=14, limit=50), "layer:12..14"),
    ]
    for structured, inline in pairs:
        assert ids(mirrored, structured) == ids(mirrored, inline), structured
    two_or_three = {c.id for c in fr.COMMUNITIES if len(c.span) in (2, 3)}
    assert set(ids(mirrored, pairs[0][0])) == two_or_three != set(ids(mirrored, "layers:<=3"))


@pytest.mark.parametrize(
    ("query", "message"),
    [
        (
            "neurons:>=8 neurons:<=4",
            r"neurons:<=4 has nothing in common with the other bounds of this search \(>=8\)",
        ),
        ("layers:1 layers:3", r"layers:3 has nothing in common .* \(1\); every bound must hold"),
        # a strict float bound reads as it was written (it is kept as the float next to it), not as "<=1"
        ("nec:<1 nec:>2", r"nec:>2 has nothing in common .* \(<1\)"),
        ("nec:>1.5 nec:<1.5", r"nec:<1.5 has nothing in common .* \(>1.5\)"),
        ("suff:>0.1 suff:<=0.1", r"suff:<=0.1 has nothing in common .* \(>0.1\)"),
        ("nec:>1.5 nec:<3 nec:>=4", r"nec:>=4 has nothing in common .* \(>1.5 <3\)"),
        ("nec:>=0.25 nec:<=0.75 nec:>1", r"nec:>1 has nothing in common .* \(0.25..0.75\)"),
        ("neurons:>5 neurons:<6", r"neurons:<6 has nothing in common .* \(>5\)"),
        # as written also where the float next to the bound is written as long, and at zero (before: "<-0",
        # ">=1e-323")
        ("nec:<0 nec:>0", r"nec:>0 has nothing in common .* \(<0\)"),
        ("suff:<-0 suff:>0", r"suff:>0 has nothing in common .* \(<-0\)"),
        ("nec:>5e-324 nec:<1e-323", r"nec:<1e-323 has nothing in common .* \(>5e-324\)"),
        ("nec:4..4 nec:>5", r"nec:>5 has nothing in common .* \(4\)"),
        ("span:0..5 span:10..20", r"span:10..20 has nothing in common .* \(0..5\)"),
        (
            "layer:0..2 layer:10..12",
            r"layer:10..12 has nothing in common .* \(0..2\); write one layer: range",
        ),
        ("span:0..6 layer:0..31", r"layer:0..31 cannot be combined with span: \(0..6\)"),
        ("layer:0..31 span:0..6", r"span:0..6 cannot be combined with layer: \(0..31\)"),
    ],
)
def test_bounds_that_cannot_both_hold_are_errors(mirrored, query, message):
    with pytest.raises(ValueError, match=message):
        mirrored.search(query)
    with pytest.raises(ValueError, match="nothing in common"):
        mirrored.search(SearchQuery(q="neurons:<=3", min_neurons=4))
    # a bound of a parameter is written anew, -0.0 as 0
    with pytest.raises(ValueError, match=r"nec:>0.5 has nothing in common .* \(<=0\);"):
        mirrored.search(SearchQuery(q="nec:>0.5", max_nec=-0.0))


def test_prompt_and_kl_filters(mirrored):
    assert set(ids(mirrored, "prompts:>=1000")) == {fr.BIG, fr.INNER, fr.CAPITALS, fr.SUPPRESS}
    assert set(ids(mirrored, "prompts:<12")) == {fr.CAFE, fr.COMPOUND}
    assert set(ids(mirrored, "nec:>=1.5")) == {fr.BIG, fr.CAPITALS, fr.SUPPRESS, fr.SUPPRESS_TWIN}
    assert set(ids(mirrored, "suff:<0.1")) == {
        fr.CAPITALS,
        fr.PHRASE,
        fr.IDIOM,
        fr.SUPPRESS,
        fr.SUPPRESS_TWIN,
    }
    assert set(ids(mirrored, "nec:>=1.5 suff:<0.1")) == {fr.CAPITALS, fr.SUPPRESS, fr.SUPPRESS_TWIN}
    assert set(ids(mirrored, SearchQuery(min_nec=3.0, limit=50))) == {fr.SUPPRESS, fr.SUPPRESS_TWIN}


def test_curated_filter(mirrored):
    assert set(ids(mirrored, "curated:yes")) == {fr.CASTLES, fr.CAFE, fr.IDIOM}
    assert set(ids(mirrored, "curated:ja")) == {fr.CASTLES, fr.CAFE, fr.IDIOM}
    assert len(ids(mirrored, "curated:no")) == 11


def test_has_and_lacks_detail(nc):
    nc.community(fr.BIG)
    assert ids(nc, "has:detail") == [fr.BIG]
    assert len(ids(nc, "lacks:details")) == 13 and fr.BIG not in ids(nc, "lacks:detail")
    assert ids(nc, SearchQuery(mirrored=True, limit=50)) == [fr.BIG]


@pytest.mark.parametrize(
    ("query", "fields", "message"),
    [
        ("curated:yes curated:no", {}, "curated:no contradicts curated:yes"),
        ("curated:no", {"curated": True}, "curated:no contradicts curated:yes"),
        ("curated:yes", {"curated": False}, "curated:yes contradicts curated:no"),
        ("has:detail lacks:detail", {}, "lacks:detail contradicts has:detail"),
        ("lacks:detail has:detail", {}, "has:detail contradicts lacks:detail"),
        ("lacks:detail", {"mirrored": True}, "lacks:detail contradicts has:detail"),
    ],
)
def test_yes_no_filters_narrow_like_ranges(mirrored, query, fields, message):
    # before, the last one won: curated=true (the toggle of the web page) with curated:no gave the 11 others
    with pytest.raises(
        ValueError, match=f"{message}, which this search already asks for .* nothing could match"
    ):
        mirrored.search(SearchQuery(q=query, **fields))


def test_yes_no_filters_that_agree_are_one_filter(mirrored):
    curated = {fr.CASTLES, fr.CAFE, fr.IDIOM}
    assert set(ids(mirrored, "curated:yes curated:ja")) == curated
    assert set(ids(mirrored, "curated:yes", curated=True)) == curated
    assert set(ids(mirrored, "has:detail has:details", mirrored=True)) == set(ids(mirrored, "has:detail"))
    # list filters add alternatives (README): class=topic with class:grammar is either class
    both = set(ids(mirrored, "class:grammar", classes=["topic"]))
    assert both == set(ids(mirrored, "class:grammar")) | set(ids(mirrored, "class:topic"))


def test_inline_filters_combine_with_text_and_are_echoed(mirrored):
    res = mirrored.search("class:grammar gamma:64,1024 plural")
    assert {h.community.id for h in res.hits} == {fr.BIG, fr.POSSESSIVE}
    assert res.query.q == "class:grammar gamma:64,1024 plural"
    assert res.query.classes == ["grammar"] and res.query.gammas == [64, 1024]


@pytest.mark.parametrize(
    ("query", "message"),
    [
        ("class:purple", "class: unknown class 'purple'"),
        ("class:", "class: no value given"),
        ("gamma:sixty", "gamma: 'sixty' is not a number"),
        ("gamma:,", "gamma: no value given"),
        ("neurons:many", "neurons: cannot read 'many'"),
        ("layers:3.5", "layers: cannot read '3.5'"),
        ("layer:abc", "layer: cannot read 'abc'"),
        ("prompts:>=lots", "prompts: cannot read '>=lots'"),
        ("nec:>=high", "nec: cannot read '>=high'"),
        ("curated:maybe", "curated: use yes or no, not 'maybe'"),
        ("has:wings", "has: only 'detail' is known"),
        ("neuron:L2", "not a neuron reference"),
        ("in:everything", "unknown search scope 'everything'"),
        ("sort:weird", "unknown sort 'weird'"),
        ("match:fuzzy", "unknown match mode 'fuzzy'"),
        ("seed:abc", "seed: 'abc' is not a whole number"),
        ("nec:>=nan", "nec: cannot read '>=nan'"),
        ("frobnicate:1", "unknown filter 'frobnicate:'"),
        ("layer:14..10", "the range '14..10' is reversed"),
        ("-gamma:64", "only class can be negated"),
        ("class:" + "x" * 201, "class: the value is longer than 200 characters"),
    ],
)
def test_filter_mistakes_are_readable_value_errors(mirrored, query, message):
    with pytest.raises(ValueError, match=message) as err:
        mirrored.search(query)
    assert "pydantic" not in str(err.value) and "Traceback" not in str(err.value)


def test_bad_structured_fields_are_value_errors():
    for fields in ({"sort": "weird"}, {"match": "fuzzy"}, {"scopes": ["everything"]}, {"limit": -1}):
        with pytest.raises(ValueError):
            SearchQuery(**fields)


@pytest.mark.parametrize(
    ("query", "message"),
    [
        # before, each of these was no filter at all: every community matched
        ("class:,", "class: no value given"),
        ("-class:,", "class: no value given"),
        ("id:,", "id: no value given"),
        ("in:,", "in: no value given"),
        ("nec:..", "nec: cannot read '..'"),
        ("neurons:..", "neurons: cannot read '..'"),
        ("layer:..", "layer: cannot read '..'"),
        ("prompts:–", "prompts: cannot read '–'"),
        ("nec:inf", "nec: cannot read 'inf'"),
        ("suff:<-inf", "suff: cannot read '<-inf'"),
    ],
)
def test_filters_that_name_nothing_are_errors_not_every_community(mirrored, query, message):
    with pytest.raises(ValueError, match=message):
        mirrored.search(query)


@pytest.mark.parametrize("field", ["min_nec", "max_nec", "min_suff", "max_suff"])
@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf])
def test_structured_kl_bounds_must_be_finite_like_inline_ones(field, value):
    # before, min_nec=nan matched nothing (and was echoed as null), while nec:nan was refused
    with pytest.raises(ValueError, match="finite number"):
        SearchQuery(**{field: value})


# --------------------------------------------------------------------------- prompt search


def test_prompt_texts_are_searched_only_when_asked(mirrored):
    assert ids(mirrored, "ouagadougou") == []
    res = mirrored.search("ouagadougou in:prompts")
    assert [h.community.id for h in res.hits] == [fr.CAPITALS]
    hit = res.hits[0]
    assert hit.matched == ["prompts"] and hit.prompts[0].prompt_id == "p3000002"
    assert "«Ouagadougou»" in hit.prompts[0].snippet
    assert not any("prompt search" in n for n in res.notes)  # complete: 9001 has no detail file upstream
    both = mirrored.search("ouagadougou OR castles in:labels,prompts")
    assert {h.community.id for h in both.hits} == {fr.CAPITALS, fr.CASTLES}
    assert ids(mirrored, SearchQuery(q="München", scopes=["prompts"], limit=50)) == [fr.BIG]


def test_the_prompt_scope_adds_the_prompts_to_the_labels(mirrored):
    assert ids(mirrored, SearchQuery(q="castles", scopes=["prompts"], limit=50)) == [fr.CASTLES]
    assert ids(mirrored, "castles in:prompts") == [fr.CASTLES]
    assert ids(mirrored, "castles in:labels") == [fr.CASTLES]
    assert ids(mirrored, "ouagadougou in:labels") == []  # labels only
    assert set(ids(mirrored, "ouagadougou OR castles in:prompts")) == {fr.CAPITALS, fr.CASTLES}
    assert SearchQuery(scopes=["prompts"]).scopes == ["labels", "prompts"]
    assert SearchQuery(scopes=["labels"]).scopes == ["labels"]
    assert mirrored.search("castles in:prompts").query.scopes == ["labels", "prompts"]


def test_prompt_search_sees_a_community_fetched_later(nc):
    assert ids(nc, "ouagadougou in:prompts") == []
    nc.community(fr.CAPITALS)
    assert ids(nc, "ouagadougou in:prompts") == [fr.CAPITALS]


# --------------------------------------------------------------------------- order, pages, facets


BY_PROMPTS = [
    fr.BIG, fr.INNER, fr.CAPITALS, fr.SUPPRESS, fr.TABLES, fr.PHRASE, fr.IDIOM,
    fr.FOUNDED, fr.PERCENT, fr.POSSESSIVE, fr.SUPPRESS_TWIN, fr.CASTLES, fr.CAFE, fr.COMPOUND,
]  # fmt: skip


def test_sorting(mirrored):
    assert ids(mirrored, "") == BY_PROMPTS  # no text: most explained prompts first, as in the explorer
    assert ids(mirrored, "sort:relevance") == BY_PROMPTS
    assert ids(mirrored, "", sort="prompts", desc=False) == BY_PROMPTS[::-1]
    by_id = ids(mirrored, "sort:id")
    assert by_id[:3] == [fr.PERCENT, fr.FOUNDED, fr.BIG] and by_id[-1] == fr.COMPOUND
    assert ids(mirrored, "", sort="id", desc=True) == by_id[::-1]
    by_name = [mirrored.summary(c).name for c in ids(mirrored, "sort:name")]
    assert by_name == sorted(by_name, key=fold)
    assert ids(mirrored, "sort:neurons")[:2] == [fr.BIG, fr.CAPITALS]
    assert ids(mirrored, "sort:layers")[:3] == [fr.BIG, fr.CAPITALS, fr.CASTLES]  # ties: more prompts first
    assert ids(mirrored, "sort:layer")[:3] == [fr.BIG, fr.INNER, fr.POSSESSIVE]
    assert ids(mirrored, "sort:nec")[:2] == [fr.SUPPRESS_TWIN, fr.SUPPRESS]
    assert ids(mirrored, "sort:suff")[:2] == [fr.SUPPRESS_TWIN, fr.SUPPRESS]
    assert ids(mirrored, "", sort="suff", desc=True)[0] == fr.CAFE


def test_random_order_is_reproducible(mirrored):
    first = ids(mirrored, "", sort="random", seed=7)
    assert sorted(first) == sorted(ALL) and first == ids(mirrored, "", sort="random", seed=7)
    assert first != ids(mirrored, "", sort="random", seed=8)
    assert ids(mirrored, "sort:random seed:7") == first  # the inline form


def test_random_order_without_a_seed_draws_one_and_names_it(monkeypatch):
    monkeypatch.setattr(search.secrets, "randbelow", lambda n: 4242)
    parsed = parse_query(SearchQuery(q="sort:random"))
    assert parsed.query.seed == 4242
    assert parsed.notes == [
        "random order, seed 4242; add seed:4242 to the query to page through or repeat this order"
    ]
    seeded = parse_query(SearchQuery(q="sort:random seed:9"))
    assert (seeded.query.seed, seeded.notes) == (9, [])
    assert parse_query(SearchQuery(sort="random", seed=0)).query.seed == 0  # 0 is a seed too
    assert parse_query(SearchQuery(q="plural")).query.seed is None  # other orders draw none


def test_a_seed_without_another_order_goes_on_in_the_random_order(mirrored):
    # Before: "add seed:N to the query" (every surface's hint) gave the relevance order with no word once the
    # next page left out the sort parameter of the first: seed: was echoed and ignored.
    first = mirrored.search(SearchQuery(q="", sort="random", limit=4))
    seed = first.query.seed
    following = mirrored.search(SearchQuery(q=f"seed:{seed}", offset=4, limit=50))
    assert following.query.sort == "random" and following.notes == []
    assert [h.community.id for h in first.hits + following.hits] == ids(
        mirrored, "", sort="random", seed=seed
    )
    assert parse_query(SearchQuery(seed=5)).query.sort == "random"  # a structured seed alike
    # another order, named as a parameter or in the query (also relevance, written out): the seed does nothing,
    # and the answer says so
    for query, order in (
        (SearchQuery(q="seed:5", sort="prompts"), "prompts"),
        (SearchQuery(q="sort:relevance seed:5"), "relevance"),
    ):
        parsed = parse_query(query)
        assert parsed.query.sort == order and parsed.notes == [
            f"seed:5 orders only sort:random; this answer is sorted by {order} (leave out the other sort, or "
            "add sort:random, to page through the random order)"
        ]
    assert parse_query(SearchQuery(q="sort:random seed:5")).notes == []


def test_a_seed_next_to_a_sort_that_was_given_orders_nothing_even_relevance():
    # Before: the parameter or field sort=relevance could not be told from no sort at all, so seed:N turned
    # the order random without a word, although README and llms.txt promise the note next to any sort given.
    note = (
        "seed:5 orders only sort:random; this answer is sorted by relevance (leave out the other sort, or "
        "add sort:random, to page through the random order)"
    )
    for given in (
        SearchQuery(q="plural seed:5", sort="relevance"),
        SearchQuery(q="plural", seed=5, sort="relevance"),
        SearchQuery.model_validate({"q": "plural seed:5", "sort": " Relevance "}),
    ):
        parsed = parse_query(given)
        assert (parsed.query.sort, parsed.notes) == ("relevance", [note])
    # no sort given (left out, null or blank, as an empty parameter is): seed:N alone means random
    for not_given in (
        SearchQuery(q="plural seed:5"),
        SearchQuery(q="plural seed:5", sort=None),
        SearchQuery.model_validate({"q": "plural seed:5", "sort": " "}),
    ):
        parsed = parse_query(not_given)
        assert (parsed.query.sort, parsed.notes) == ("random", [])
    assert SearchQuery(sort=None).sort == SearchQuery(sort="").sort == "relevance"  # the default order


def test_a_drawn_seed_repeats_its_order(mirrored):
    assert len({parse_query(SearchQuery(sort="random")).query.seed for _ in range(5)}) > 1  # drawn
    res = mirrored.search(SearchQuery(sort="random", limit=50))
    assert res.query.seed is not None
    assert [h.community.id for h in res.hits] == ids(mirrored, "", sort="random", seed=res.query.seed)


def test_relevance_order_with_text(mirrored):
    res = mirrored.search("suppress")
    scores = [h.score for h in res.hits]
    assert scores == sorted(scores, reverse=True) and all(s > 0 for s in scores)


def test_paging(mirrored):
    page = mirrored.search(SearchQuery(limit=5))
    assert (page.total, page.offset, page.limit, page.next_offset, len(page.hits)) == (14, 0, 5, 5, 5)
    last = mirrored.search(SearchQuery(limit=5, offset=10))
    assert [h.community.id for h in last.hits] == BY_PROMPTS[10:] and last.next_offset is None
    beyond = mirrored.search(SearchQuery(limit=5, offset=50))
    assert beyond.hits == [] and beyond.total == 14 and beyond.next_offset is None
    empty = mirrored.search(SearchQuery(limit=0))
    assert empty.hits == [] and empty.total == 14
    every = [h.community.id for h in mirrored.iter_search(SearchQuery(q="", limit=3))]
    assert every == BY_PROMPTS  # every hit, whatever the limit
    assert [h.community.id for h in mirrored.iter_search(SearchQuery(q="", offset=10))] == BY_PROMPTS[10:]
    assert [c.id for c in mirrored.matching(SearchQuery(q="", limit=3, offset=10))] == BY_PROMPTS


def test_the_page_size_is_capped(mirrored, settings):
    mirrored.settings = settings.with_overrides(max_page_size=3)
    res = mirrored.search(SearchQuery(limit=50))
    assert res.limit == 3 and len(res.hits) == 3 and res.next_offset == 3
    assert len(list(mirrored.iter_search(""))) == 14  # exports are not limited


def test_batches_are_limited(mirrored, settings):
    assert [r.total for r in mirrored.batch_search(["plural", SearchQuery(q="class:topic")])] == [3, 2]
    mirrored.settings = settings.with_overrides(max_batch_size=2)
    with pytest.raises(ValueError, match="at most 2 queries per batch"):
        mirrored.batch_search(["a", "b", "c"])


def test_facets_count_every_match(mirrored):
    res = mirrored.search(SearchQuery(q="class:grammar,topic", limit=1))
    assert res.facets["classes"] == {"grammar": 3, "topic": 2}
    assert res.facets["gammas"] == {"64": 2, "256": 2, "1024": 1}
    assert list(res.facets["gammas"]) == ["64", "256", "1024"]  # numeric order
    assert mirrored.search(SearchQuery(q="class:grammar", facets=False)).facets == {}


# --------------------------------------------------------------------------- the parts


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("8", (8, 8)),
        ("=8", (8, 8)),
        (">=8", (8, None)),
        ("<=8", (None, 8)),
        (">8", (9, None)),
        ("<8", (None, 7)),
        ("4..16", (4, 16)),
        ("4-16", (4, 16)),
        ("4–16", (4, 16)),
        ("..8", (None, 8)),
        ("8..", (8, None)),
    ],
)
def test_integer_bounds(text, expected):
    assert _bounds(text, "neurons") == expected


def test_float_bounds_are_strict_for_greater_and_less():
    # ">" and "<" leave the bound itself out (the next float), ">=" and "<=" keep it
    assert _bounds(">1.5", "nec", float) == (math.nextafter(1.5, math.inf), None)
    assert _bounds("<0.1", "suff", float) == (None, math.nextafter(0.1, -math.inf))
    assert _bounds(">=1.5", "nec", float) == (1.5, None)
    assert _bounds("<=0.1", "suff", float) == (None, 0.1)
    assert _bounds("0.5..1.5", "nec", float) == (0.5, 1.5)
    assert _bounds("1.5", "nec", float) == (1.5, 1.5)


def test_numbers_read_alike_in_every_range_form(mirrored):
    # the "-" of an exponent separates nothing: "1e-3" is one number, as it is after ">="
    assert _bounds("1e-3", "nec", float) == (0.001, 0.001)
    assert _bounds("1e-3..2e-1", "nec", float) == _bounds("1e-3-2e-1", "nec", float) == (0.001, 0.2)
    assert _bounds("-1e-3", "nec", float) == (-0.001, -0.001)
    assert _bounds("5-8", "neurons") == (5, 8)
    assert ids(mirrored, "suff:1e-2..5e-2") == ids(mirrored, "suff:0.01..0.05") != []
    assert ids(mirrored, "nec:1e-3") == ids(mirrored, "nec:0.001") == []


def test_strict_kl_filters_leave_the_bound_out(mirrored):
    assert set(ids(mirrored, "nec:>1.68")) == {fr.CAPITALS, fr.SUPPRESS, fr.SUPPRESS_TWIN}  # BIG has 1.68
    assert fr.BIG in ids(mirrored, "nec:>=1.68")
    assert fr.PERCENT not in ids(mirrored, "nec:<0.71") and fr.PERCENT in ids(mirrored, "nec:<=0.71")


def test_range_parsing_takes_linear_time():
    started = time.perf_counter()
    for text in ("." * 50_000 + "x", "1" + "." * 50_000 + "2", "-" * 50_000 + "1", "–" * 50_000):
        with pytest.raises(ValueError, match="cannot read"):
            _bounds(text, "layer")
    assert time.perf_counter() - started < 1.0


def _reference(needle: str, end: bool) -> re.Pattern[str]:
    pattern = re.escape(needle)
    if re.match(r"\w", needle[0]):
        pattern = r"(?<!\w)" + pattern
    if end and re.match(r"\w", needle[-1]):
        pattern += r"(?!\w)"
    return re.compile(pattern)


def test_word_boundary_matching_agrees_with_the_regex_definition():
    rng = random.Random(5)
    alphabet = "ab _'-é1"
    for _ in range(5000):
        needle = "".join(rng.choice(alphabet) for _ in range(rng.randint(1, 3)))
        text = "".join(rng.choice(alphabet) for _ in range(rng.randint(0, 12)))
        for end in (True, False):
            expected = _reference(needle, end).search(text) is not None
            assert search._bounded(needle, end=end)(text) == expected, (needle, text, end)


def test_the_query_parser_groups_terms():
    parsed = parse_query(SearchQuery(q='alpha "beta gamma" -delta eps* OR zeta NOT eta %'))
    assert [[(t.kind, t.text) for t in g] for g in parsed.groups] == [
        [("word", "alpha")],
        [("phrase", "beta gamma")],
        [("prefix", "eps"), ("word", "zeta")],
        [("substring", "%")],
    ]
    assert [(t.kind, t.text, t.negate) for t in parsed.excluded] == [
        ("word", "delta", True),
        ("word", "eta", True),
    ]
    assert parsed.query.q == "" and parse_query(SearchQuery(q="")).has_text is False
    assert parsed.notes == []
    bare = parse_query(SearchQuery(q="228121"))  # without a catalog a bare number is text
    assert bare.query.ids is None and bare.groups[0][0].text == "228121"
    known = parse_query(SearchQuery(q="228121"), is_id=lambda cid: cid == "228121")
    assert known.query.ids == ["228121"] and not known.has_text


# --------------------------------------------------------------------------- limits


def test_queries_are_limited_in_length():
    with pytest.raises(ValueError, match="at most 1000 characters"):
        SearchQuery(q="a" * 1001)
    with pytest.raises(ValueError, match="the query has 1,200 characters; at most 1,000 are allowed"):
        parse_query(SearchQuery.model_construct(q="a " * 600))  # built without validation
    assert parse_query(SearchQuery(q="the " * 250)).has_text  # 1,000 characters are fine


def test_queries_are_limited_in_distinct_terms():
    terms = " ".join(f"w{i}" for i in range(MAX_TERMS))
    assert len(parse_query(SearchQuery(q=terms)).groups) == MAX_TERMS
    with pytest.raises(ValueError, match="the query has 65 different search terms; at most 64 are allowed"):
        parse_query(SearchQuery(q=terms + " extra"))
    with pytest.raises(ValueError, match="65 different search terms"):
        parse_query(SearchQuery(q=terms + " -extra"))  # excluded terms count too
    assert len(parse_query(SearchQuery(q=terms + " " + terms)).groups) == MAX_TERMS  # repeats count once


def test_repeated_terms_count_once(mirrored):
    parsed = parse_query(SearchQuery(q="the " * 240))
    assert [[t.key for t in g] for g in parsed.groups] == [[("word", "the")]]
    parsed = parse_query(SearchQuery(q="a OR b b OR a plural plural -x -x"))
    assert [[t.text for t in g] for g in parsed.groups] == [["a", "b"], ["plural"]]
    assert [t.text for t in parsed.excluded] == ["x"]
    once = {h.community.id: h.score for h in mirrored.search("plural verb").hits}
    twice = {h.community.id: h.score for h in mirrored.search("plural plural verb OR verb").hits}
    assert once == twice


def test_each_term_is_looked_up_once_per_search(mirrored, monkeypatch):
    calls = []
    expand = SearchIndex._expand

    def counting(self, term):
        calls.append(term.key)
        return expand(self, term)

    monkeypatch.setattr(SearchIndex, "_expand", counting)
    assert set(ids(mirrored, "plural OR verb* -german plural")) == {fr.BIG, fr.INNER, fr.POSSESSIVE}
    assert sorted(calls) == [("prefix", "verb"), ("word", "german"), ("word", "plural")]


def test_many_ids_and_neurons_in_one_query(mirrored):
    assert ids(mirrored, " ".join(["#300101"] * 120)) == [fr.BIG]
    res = mirrored.search(" ".join(["L1:77"] * 120))
    assert [h.community.id for h in res.hits] == [fr.BIG, fr.INNER] and len(res.query.neurons) == 120


@pytest.mark.parametrize(
    "fields",
    [
        {"ids": ["1"] * (MAX_IDS + 1)},
        {"ids": ["1" * 201]},
        {"classes": ["grammar"] * 65},
        {"classes": ["x" * 201]},
        {"exclude_classes": ["grammar"] * 65},
        {"gammas": [64] * 65},
        {"neurons": ["L2:1857"] * 201},
        {"scopes": ["labels"] * 9},
        {"match": "x" * 201},
    ],
)
def test_structured_fields_have_maximum_lengths(fields):
    with pytest.raises(ValueError, match="at most"):
        SearchQuery.model_validate(fields)


def test_unknown_fields_are_refused():
    with pytest.raises(ValueError, match="Extra inputs are not permitted"):
        SearchQuery.model_validate({"q": "plural", "class": "grammar"})
    with pytest.raises(ValueError, match="Extra inputs are not permitted"):
        SearchQuery(q="plural", clases=["grammar"])


def test_the_default_regex_budget_is_the_settings_default():
    default = {f.name: f.default for f in dataclasses.fields(Settings)}["regex_seconds"]
    assert default == DEFAULT_REGEX_SECONDS
    assert parse_query(SearchQuery(q="x", match="regex")).regex.seconds == default
    assert parse_query(SearchQuery(q="x", match="regex"), regex_seconds=0.5).regex.seconds == 0.5
    shared = RegexBudget(3.0)
    assert parse_query(SearchQuery(q="x", match="regex"), regex_budget=shared).regex is shared


def test_a_slow_regex_is_stopped_by_the_time_budget():
    # (a|aa)+b backtracks exponentially on a run of a's: without a limit this search would not end
    index = SearchIndex([Doc("1", {"name": "a" * 40})])
    parsed = parse_query(SearchQuery(q="(a|aa)+b", match="regex"), regex_seconds=0.05)
    started = time.perf_counter()
    with pytest.raises(ValueError, match=r"regex: '\(a\|aa\)\+b' is too slow on this data .* simplify it"):
        index.run(parsed, [CommunitySummary(id="1")])
    assert time.perf_counter() - started < 1.5


def test_the_regex_budget_is_shared_by_every_call_of_a_search():
    budget = RegexBudget(0.05)
    rx = search._regex("(a|aa)+b")
    started = time.perf_counter()
    for _ in range(5):
        with pytest.raises(ValueError, match="too slow"):
            budget.search(rx, "a" * 40)
    assert time.perf_counter() - started < 1.0  # the later calls had no time left
    assert RegexBudget(1.0).search(rx, "aab").group() == "aab"


@pytest.mark.parametrize("pattern", ["(?:a{100}){100}", "a{3000}", "((a{20}){20}){20}", "(?:b{2001})?c"])
def test_large_counted_repeats_are_refused_before_compiling(pattern):
    # the regex engine writes counted repeats out when it compiles: (?:a{65535}){65535} would exhaust memory
    with pytest.raises(ValueError, match="counted repeats"):
        search._regex(pattern)


def test_ordinary_patterns_still_compile(mirrored):
    for pattern in (r"\d{4}", "[a-z]{2,40}", "(?:ab){3}c", "x{0,1000}", "(a|b){10}", r"(?i)\bmoon\b"):
        assert search._regex(pattern).pattern == pattern
    assert ids(mirrored, "mo{2}n", match="regex") == [fr.IDIOM]
    with pytest.raises(ValueError, match="regex: "):
        search._regex(r"\p{L}")  # standard re syntax only, as before


# --------------------------------------------------------------------------- an index brought up to date


def _results(index: SearchIndex, query: str, ids: list[str], prompts: bool = False) -> list[tuple]:
    parsed = parse_query(SearchQuery(q=query))
    hits = index.run(parsed, [CommunitySummary(id=cid) for cid in ids], prompts=prompts)
    return [(c.id, None if s is None else round(s, 9), sorted(f)) for c, s, f in hits]


def test_an_updated_index_answers_like_a_new_one_and_leaves_the_old_one_alone():
    first = [
        Doc("1", {"name": "Plural nouns", "description": "agreement of verbs after plural nouns"}),
        Doc("2", {"name": "Capital cities", "description": "recalls the capital of a country"}),
        Doc("3", {"name": "Markdown tables"}, prompts=[("p1", "a | b | c")]),
    ]
    changed = [
        Doc("3", {"name": "Markdown tables", "description": "the closing pipe of a table row, plural cells"}),
        Doc("4", {"name": "Fresh community", "taxonomy": "grammar · capital letters"}),
    ]
    old = SearchIndex(first)
    queries = [
        "plural",
        "capital",
        "pipe",
        "tab*",
        "agreement OR closing",
        "markdown -pipe",
        '"capital cities"',
    ]
    before = {q: _results(old, q, ["1", "2", "3", "4"]) for q in queries}
    updated = old.updated(changed)
    fresh = SearchIndex([first[0], first[1], *changed])
    for q in queries:
        assert _results(updated, q, ["1", "2", "3", "4"]) == _results(fresh, q, ["1", "2", "3", "4"]), q
        assert _results(old, q, ["1", "2", "3", "4"]) == before[q], q  # untouched: a running search is safe
    assert "pipe" not in old._df and old._df["plural"] == 1 and updated._df["plural"] == 2
    assert updated._postings["capital"] is not old._postings["capital"]  # changed words are copies ...
    assert updated._postings["agreement"] is old._postings["agreement"]  # ... the others are shared
    assert old.docs["3"].prompts and not updated.docs["3"].prompts
    again = updated.updated([Doc("3", {"name": "Markdown tables"})])  # and back: shared postings stay intact
    assert _results(again, "pipe", ["1", "2", "3", "4"]) == [] and _results(updated, "pipe", ["3"]) != []
    assert _results(again, "plural", ["1", "2", "3", "4"]) == _results(
        SearchIndex([*first[:2], Doc("3", {"name": "Markdown tables"}), changed[1]]),
        "plural",
        ["1", "2", "3", "4"],
    )


def test_a_shared_regex_budget_says_what_shares_it():
    budget = RegexBudget(0, per="one batch of searches")
    with pytest.raises(ValueError, match=r"one batch of searches may match for 0 s in total"):
        budget.search(search._regex("a+"), "aaa")
    with pytest.raises(ValueError, match=r"one search may match for 0 s in total"):
        RegexBudget(0).search(search._regex("a+"), "aaa")
