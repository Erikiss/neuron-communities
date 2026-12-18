import base64
import csv
import hashlib
import html
import io
import json
import re
from urllib.parse import urljoin

import pytest
from markdown_it import MarkdownIt

from nc_interface import render
from nc_interface.models import CommunityDetail, CommunitySummary, TokenProb
from nc_interface.search import SearchHit, SearchQuery, SearchResponse

from . import fakerelease as fr

#: A CommonMark renderer that passes raw HTML through, as Jupyter does for the output of the running kernel.
MARKDOWN = MarkdownIt("commonmark", {"html": True}).enable("table")
#: What hostile labels try to bring into a page.
HOSTILE = '<img src=x onerror="alert(1)">'
HOSTILE_CLASSES = {**fr.CLASS_NAMES, "grammar": "<b onmouseover=alert(2)>Grammar</b>"}


def summary_of(cid: str) -> CommunitySummary:
    return CommunitySummary.from_index(fr.summary(fr.BY_ID[cid]), fr.CLASS_NAMES)


def detail_of(cid: str) -> CommunityDetail:
    return CommunityDetail.from_files(summary_of(cid), fr.detail(fr.BY_ID[cid]), fr.CLASS_NAMES)


def hostile_detail(**changes) -> CommunityDetail:
    """The detail of BIG with labels (and anything else in ``changes``) replaced by hostile text."""
    raw = {
        **fr.detail(fr.BY_ID[fr.BIG]),
        "name": f"Plural {HOSTILE}",
        "curated": f"by hand {HOSTILE}",
        "description": f"First line.\n\n{HOSTILE}\n- not a list\n---\n<div onclick=alert(3)>block</div>",
        "taxonomy": {
            "level1": "grammar\n# not a heading",
            "primary": HOSTILE,
            "secondary": None,
            "function": "x",
        },
        **changes,
    }
    summary = CommunitySummary.from_index(
        {**fr.summary(fr.BY_ID[fr.BIG]), "name": raw["name"]}, HOSTILE_CLASSES
    )
    return CommunityDetail.from_files(summary, raw, HOSTILE_CLASSES)


def raw_html_tags(markdown: str) -> list[str]:
    """Tags of the rendered Markdown that came from the text rather than from the Markdown syntax."""
    rendered = MARKDOWN.render(markdown)
    made = {"p", "h1", "h2", "ul", "ol", "li", "blockquote", "strong", "em", "code", "a", "table", "thead",
            "tbody", "tr", "th", "td", "hr"}  # fmt: skip
    return [t for t in re.findall(r"<([a-zA-Z][a-zA-Z0-9]*)", rendered) if t.lower() not in made]


# --------------------------------------------------------------------------- small formatters


def test_numbers_and_kl_values():
    assert (render.num(None), render.num(19000), render.num(0.121), render.num(2.0)) == (
        "—",
        "19,000",
        "0.121",
        "2",
    )
    assert [render.kl(v) for v in (None, 12.5, 1.68, 0.121, 0.0123)] == [
        "—",
        "12.5",
        "1.68",
        "0.121",
        "0.012",
    ]
    assert (render.pct(0.35), render.pct(None)) == ("35%", "—")


def test_whitespace_in_tokens_is_made_visible():
    assert render.visible(" a\n\tb") == "␣a↵⇥b"
    assert render.visible(None) == ""


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("x", "`x`"),
        ("a`b", "``a`b``"),
        ("`x", "`` `x ``"),
        ("``", "``` `` ```"),  # LaTeX quotes: the fence must be longer than the run inside
        ("```", "```` ``` ````"),
        ("a``b`c", "```a``b`c```"),
    ],
)
def test_inline_code_survives_backticks(text, expected):
    assert render.code(text) == expected


def test_layer_spans_and_top_tokens():
    assert render.span_text(None, None) == "?"
    assert render.span_text(3, 3) == "L3"
    assert render.span_text(0, 3, 4) == "L0–L3 (4 layers)"
    assert render.span_text(18, 18, 1) == "L18"
    assert render.topk([]) == "—"
    assert (
        render.topk([TokenProb(token=" are", p=0.5), TokenProb(token="\n", p=0.25)])
        == "`␣are` 0.50 · `↵` 0.25"
    )


def test_markdown_specials_are_escaped():
    assert render._md_escape(r"a*b_c[d]<e>|f#g\h") == r"a\*b\_c\[d\]\<e\>\|f\#g\\h"
    # code spans, entities (&lt;img …&gt; would show as a tag), strike-through and math
    assert render._md_escape("`x` &lt; ~~y~~ $z$") == r"\`x\` \&lt; \~\~y\~\~ \$z\$"
    assert render._md_line(" a\r\nb\n\n\tc ") == "a b c"
    assert render._md_quote("one\r\ntwo\n\n- three\n1. four\n---\n=") == (
        "> one\n> two\n>\n> \\- three\n> 1\\. four\n> \\---\n> \\="
    )


def test_inline_code_never_spans_lines():
    assert render.code("a\r\nb\rc\nd") == "`a↵b↵c↵d`"


# --------------------------------------------------------------------------- one-liners


def test_summary_lines():
    assert render.summary_line(summary_of(fr.BIG)) == (
        "300101 · Grammar · γ64 · 10 neurons · L0–L3 · 19,000 prompts · nec 1.68 · suff 0.121"
        " — Plural verb agreement after collective nouns"
    )
    castles = render.summary_line(summary_of(fr.CASTLES))
    assert castles.startswith(
        "300301 · Topic · γ256 · 4 neurons · L20–L23 · 12 prompts · nec 0.950 · suff 0.180"
    )
    assert castles.endswith(" · curated — Medieval castles, moats and drawbridges")


def test_example_lines():
    line = render.example_line(summary_of(fr.BIG))
    assert line.startswith("…") and "the whole team → next `␣are`;" in line
    assert line.endswith("full model `␣are` 0.81, community ablated `␣is` 0.64")
    end = render.example_line(summary_of(fr.SUPPRESS_TWIN))
    assert (
        end
        == "We met at the bar → end of the document; full model `<|end_of_text|>` 1.00, community ablated `␣the` 0.60"
    )
    assert "``" not in end


# --------------------------------------------------------------------------- prompts and documents


def test_a_prompt_in_markdown():
    p1, _p2, p3, _p4, _p5, p6 = detail_of(fr.BIG).prompts
    lines = render.prompt_markdown(p1, 1).split("\n")
    assert lines[0].startswith("1. …the committee met again") and lines[0].endswith("the whole «team»")
    assert (
        lines[1] == "   - next token `␣are` (text goes on: ` are ready to vote on the final plan next week.`)"
    )
    assert lines[2] == "   - full model: `␣are` 0.81 · `␣is` 0.12 · `␣were` 0.03"
    assert lines[3] == "   - community ablated: `␣is` 0.64 · `␣are` 0.21 · `␣was` 0.05"
    assert lines[4] == "   - only the community: `␣are` 0.78 · `␣is` 0.15 · `␣were` 0.02"
    assert lines[5] == "   - KL: necessity 2.10 · sufficiency 0.083 · layer necessity 2.39 · id `p1000001`"
    ended = render.prompt_markdown(p3)
    assert "   - next: end of the document" in ended and "text goes on" not in ended
    assert "`<|end_of_text|>` 0.93" in ended
    special = render.prompt_markdown(p6).split("\n")[0]
    assert special == r"- …\<b\>Crew\</b\> \| \*members\* \_of\_ the \#1 \[team\] \`squad\` \& «co»"


def test_a_community_as_markdown():
    md = render.community_markdown(detail_of(fr.BIG))
    assert md.startswith(
        "# Plural verb agreement after collective nouns\n\n`300101` · Grammar · γ 64 · [explorer]("
    )
    assert "(https://www.goodfire.com/demos/neuron-communities#c/300101)" in md
    assert "> Raises the plural form of a verb (are, were, have)" in md
    assert "**Taxonomy:** grammar · agreement · number agreement · selects plural verb forms" in md
    assert "| neurons | 10 | 12 |" in md
    assert "| layers | L0–L3 (4 layers) | L0–L12 (6 layers) |" in md
    assert "| prompts explained | 19,000 | 25,000 |" in md
    assert (
        "Main span `L0,L1,L2,L3`: 19,000 prompts explained (18,999 with whole-community necessity) of 57,010 tested"
        in md
    )
    assert "Best span by whole-community necessity: `L0` (9,500 prompts)." in md
    assert "- **necessity**: median 2.02 nats over 57,003 prompts; 90% ≥ τ=0.700" in md
    assert "## Neurons (12 in 6 layers)\n\n- L0: 11, 205, 3001\n- L1: 77, 4096\n" in md
    assert (
        "Always-on hubs in these layers (kept alive in the sufficiency test): L0:17, L1:2048, L2:4000" in md
    )
    assert (
        "- γ64: `300101` · 12 neurons · 25,000 prompts (canonical)\n- γ256: `300102` · 3 neurons · 7,400 prompts"
        in md
    )
    assert (
        "## Sub-span coverage (best 8 of 21 sub-spans)" in md and "| L0–L3 | 19,000 | 19,001 | 57,010 |" in md
    )
    assert "## Prompts (5 of 6 in the file; 19,000 explained in all)" in md
    assert "**Example:**" not in md  # the prompts are shown instead
    assert md.endswith("\n") and not md.endswith("\n\n")


def test_sections_and_limits():
    d = detail_of(fr.BIG)
    overview = render.community_markdown(d, sections=["overview"])
    assert "## " not in overview and "**Example:** …" in overview
    neurons = render.community_markdown(d, sections=["neurons"], max_neurons=4)
    assert "- L0: 11, 205, 3001\n- L1: 77 (+1)\n- … 8 more" in neurons
    assert "## Prompts" not in neurons and "> Raises" not in neurons
    prompts = render.community_markdown(d, sections=["prompts"], max_prompts=1)
    assert "## Prompts (1 of 6 in the file" in prompts and "\n2. " not in prompts
    with pytest.raises(ValueError, match="unknown section"):
        render.community_markdown(d, sections=["overview", "bogus"])
    assert "## Family" not in render.community_markdown(detail_of(fr.CAFE))  # a family of one


def test_a_summary_alone_says_that_the_detail_is_missing():
    md = render.community_markdown(summary_of(fr.PERCENT))
    assert md.startswith(r"# Suppress '%' after numbers -\> percent signs")
    assert "_Only the index entry is available (the detail file is not mirrored)._" in md
    assert "**Example:** Prices rose by 5 → next `␣percent`" in md


def test_markdown_specials_in_names_and_descriptions():
    md = render.community_markdown(detail_of(fr.TABLES), sections=["overview"])
    assert md.startswith(r'# Close Markdown tables: "\|" after \<td\> \& \*cells\*')
    assert r"> Predicts the closing pipe \`\|\` of a Markdown table row" in md
    assert r"\_\_bold\_\_ cells \[sic\] \#hash" in md


def test_plain_text_drops_the_markup():
    text = render.community_text(detail_of(fr.TABLES))
    assert text.startswith('Close Markdown tables: "|" after <td> & *cells*\n')
    assert "explorer <https://www.goodfire.com/demos/neuron-communities#c/300401>" in text
    assert "**" not in text and "\n#" not in text and "\\" not in text
    assert "`300401`" not in text and "300401 · Formatting" in text  # code spans lose their fences
    # backticks and asterisks of the data itself are text, not markup
    assert "the closing pipe `|` of a Markdown table" in text and "__bold__ cells [sic] #hash" in text
    assert "community ablated: ␣␣ 0.40 · ␣` 0.30 · | 0.10" in text


def test_hostile_labels_bring_no_html_into_markdown():
    d = hostile_detail()
    md = render.community_markdown(d)
    assert raw_html_tags(md) == [], md
    head = md.split("\n")[2]
    assert r"Grammar\</b\>" in head and r"curated (by hand \<img src=x" in head
    assert raw_html_tags(render.summary_line(d)) == []
    assert render.summary_line(d).startswith(r"300101 · \<b onmouseover=alert(2)\>Grammar\</b\> · γ64")
    hit = SearchHit(community=d, score=1.0, matched=["description"], snippet=f"a «{HOSTILE}»")
    resp = SearchResponse(
        query=SearchQuery(q=HOSTILE), total=1, offset=0, limit=10, hits=[hit], notes=[HOSTILE]
    )
    listing = render.search_markdown(resp, examples=True)
    assert raw_html_tags(listing) == [], listing


#: Addresses as hostile data could carry them, with a real top-level domain (linkifiers ignore .example).
LURE = "Log in at https://evil.com/login or www.evil.com, or mail me@evil.com (also ftp://evil.com/x)"
#: The part of the lure every place shows as it is (a prompt marks its last token: «ftp://evil.com/x)»).
LURE_HEAD = LURE.split(" (also")[0]
#: A link to the lure's host in rendered HTML.
LURE_LINK = re.compile(r'<a [^>]*href="[^"]*evil\.com')


def lured() -> CommunityDetail:
    """BIG with the lure as its name, its description and the text of its first prompt."""
    d = hostile_detail(name=LURE, description=LURE)
    return d.model_copy(update={"prompts": [d.prompts[0].model_copy(update={"text": LURE})]})


def test_addresses_in_the_data_become_no_links_in_a_gfm_view():
    cmarkgfm = pytest.importorskip("cmarkgfm")  # GitHub's own renderer (dev extra); Jupyter autolinks alike
    gfm = cmarkgfm.github_flavored_markdown_to_html
    d = lured()
    md = render.community_markdown(d)  # Markdown for people: for a GFM view by default
    assert "evil.com" in gfm(md) and not LURE_LINK.search(gfm(md))
    joined = LURE_HEAD.replace("://", ":\u2060//").replace("www.", "www\u2060.").replace("@", "@\u2060")
    assert md.count(joined) == 3
    # without the joiners GFM links every address of the three places (what the joiners are there for)
    assert len(LURE_LINK.findall(gfm(render.community_markdown(d, gfm=False)))) >= 9
    listing = render.search_markdown(
        SearchResponse(
            query=SearchQuery(q="evil"), total=1, offset=0, limit=10, notes=[],
            hits=[SearchHit(community=d, score=1.0, matched=["description"], snippet=LURE)],
        )
    )  # fmt: skip
    assert "evil.com" in gfm(listing) and not LURE_LINK.search(gfm(listing))


def test_markdown_for_agents_and_plain_text_keep_the_text_of_the_release():
    # Before: every Markdown got the joiners, also the answers agents quote (MCP, REST format=md), and the
    # plain text dropped every U+2060, also those of the data.
    d = lured()
    for exact in (render.community_markdown(d, gfm=False), render.community_text(d)):
        assert "\u2060" not in exact and exact.count(LURE_HEAD) == 3
    own = hostile_detail(name="Ratio\u2060Scale words", description="Joins Ratio\u2060Scale.")
    text = render.community_text(own)
    assert text.splitlines()[0].endswith("Ratio\u2060Scale words") and "Joins Ratio\u2060Scale." in text
    assert render.community_markdown(own, gfm=True).count("Ratio\u2060Scale") == 2  # the data's own, kept
    # the setting holds only for the call that names it
    assert "\u2060" in render.community_markdown(d) and "\u2060" in render.summary_line(d)
    assert "\u2060" not in render.summary_line(d, gfm=False)


def test_the_print_page_shows_control_and_bidi_characters():
    label = "Plural <b>endings</b> \u202egnirts"
    d = hostile_detail(name=label, description="desc \x1b]0;TITLE\x07 \u2066x\u2069 \x9d")
    d = d.model_copy(update={"prompts": [d.prompts[0].model_copy(update={"text": "abc \u202edef ghi"})]})
    page = render.community_html(d)
    for raw in ("\u202e", "\x1b", "\x07", "\u2066", "\x9d"):
        assert raw not in page
    assert "<title>Plural &lt;b&gt;endings&lt;/b&gt; ⟨U+202E⟩gnirts · 300101</title>" in page
    assert "<h1>Plural &lt;b&gt;endings&lt;/b&gt; ⟨U+202E⟩gnirts</h1>" in page
    assert "desc ⟨U+001B⟩]0;TITLE⟨U+0007⟩ ⟨U+2066⟩x⟨U+2069⟩ ⟨U+009D⟩" in page
    assert '<div class="ctx bidi-iso" dir="ltr">…abc ⟨U+202E⟩def <span class="last">ghi</span></div>' in page
    assert render.show_controls("a\tb\nc\u202ed") == "a\tb\nc⟨U+202E⟩d"  # tab and line break stay
    assert render.terminal_safe("a\rb\x1b[2Kc\x9dd\x08") == "a⟨U+000D⟩b⟨U+001B⟩[2Kc⟨U+009D⟩d⟨U+0008⟩"


def test_a_multi_line_description_stays_inside_its_quote():
    md = render.community_markdown(hostile_detail(), sections=["overview"])
    rendered = MARKDOWN.render(md)
    assert rendered.count("<blockquote>") == 1 and "<ul>" not in rendered and "<hr" not in rendered
    quote = rendered.split("<blockquote>")[1].split("</blockquote>")[0]
    assert "First line." in quote and "not a list" in quote and "block" in quote
    assert "<h1>" in rendered and rendered.count("<h1>") == 1  # the name; the taxonomy line made none


def test_ids_and_tokens_cannot_leave_their_code_spans():
    d = hostile_detail()
    # A backtick in an id closed the span early; a line break let the next line open an HTML block.
    script = "<script>alert(4)</script>"
    p = d.prompts[0].model_copy(
        update={"id": f"p1`{HOSTILE}", "target": f"\r{script}", "after": f"\r{script}"}
    )
    text = render.prompt_markdown(p, 1)
    assert raw_html_tags(text) == [], text
    assert "\r" not in text and text.count("\n") == 5


def test_unsafe_addresses_are_never_links():
    d = detail_of(fr.BIG).model_copy(update={"url": "javascript:alert(document.domain)"})
    md = render.community_markdown(d, sections=["overview"])
    assert "javascript" not in md and "[explorer]" not in md
    page = render.community_html(d, links="page")
    assert "javascript" not in page and "Neuron Community Explorer" in page
    spaced = detail_of(fr.BIG).model_copy(update={"url": "https://example.org/a (b)<c>"})
    assert "[explorer](https://example.org/a%20%28b%29%3Cc%3E)" in render.community_markdown(spaced)


def test_the_median_columns_name_the_prompts_they_cover():
    md = render.community_markdown(detail_of(fr.BIG), sections=["overview"])
    assert (
        "| median KL ablated (necessity; prompts where the community is necessary on its main span) | 1.68 | |"
        in md
    )
    assert "| median KL only community (sufficiency; same prompts) | 0.121 | |" in md
    assert "explained prompts" not in md


def test_search_results_in_markdown(mirrored):
    md = render.search_markdown(mirrored.search(SearchQuery(q="defences OR plural", limit=2)))
    lines = md.split("\n")
    assert lines[0] == "**4** communities for `defences OR plural` — showing 1–2"
    assert lines[2].startswith("- 300301 · Topic · γ256") and lines[2].endswith(
        "· mirrored — Medieval castles, moats and drawbridges"
    )
    assert lines[3] == "  - match: Fires in texts about medieval castles and their «defences»."
    assert lines[4].startswith(("- 300101 · Grammar", "- 300102 · Grammar"))
    assert "More: offset=2" in md
    castles = render.search_markdown(mirrored.search("defences"), examples=True)
    assert "  - match: Fires in texts about medieval castles and their «defences»." in castles
    assert "  - example: The knights raised «the» → next" not in castles  # the example is plain text
    assert "  - example: The knights raised the → next `␣draw`" in castles
    prompts = render.search_markdown(mirrored.search("ouagadougou in:prompts"))
    assert "  - prompt `p3000002`: Bus tickets from «Ouagadougou» cost little" in prompts
    assert "_Note:" not in prompts  # every published detail file is mirrored (9001 has none)
    assert render.search_markdown(mirrored.search("nothing-like-this")).startswith("**0** communities for")


def test_a_partial_answer_carries_its_note_in_markdown(nc):
    partial = render.search_markdown(nc.search("ouagadougou in:prompts"))
    assert (
        "_Note: prompt search covers only the 0 of 14 communities whose detail files are mirrored" in partial
    )


# --------------------------------------------------------------------------- tables and pages


def test_csv_rows_round_trip():
    text = render.csv_header() + render.csv_line(summary_of(fr.TABLES)) + render.csv_line(summary_of(fr.CAFE))
    rows = list(csv.DictReader(io.StringIO(text)))
    assert list(rows[0]) == render.CSV_COLUMNS
    assert rows[0]["name"] == 'Close Markdown tables: "|" after <td> & *cells*'
    assert (rows[0]["id"], rows[0]["n_neurons"], rows[0]["mirrored"]) == (fr.TABLES, "4", "0")
    assert rows[0]["example_next"] == " |" and rows[0]["example_ablated"] == "  "
    assert rows[1]["name"] == "Café culture in Vienna and Zürich"
    assert rows[1]["curated"] == "≥10 prompts, test label 9 (topic)"
    assert rows[1]["url"] == "https://www.goodfire.com/demos/neuron-communities#c/300302"


def test_csv_cells_that_a_spreadsheet_would_compute_start_with_an_apostrophe():
    raw = fr.summary(fr.BY_ID[fr.BIG])
    example = {
        **raw["example"],
        "next": "-three",
        "base": {"tok": "+", "p": 0.5},
        "ablated": {"tok": "@x", "p": 0.25},
    }
    hostile = {**raw, "name": '=HYPERLINK("https://evil.example","click")', "example": example}
    c = CommunitySummary.from_index(hostile, {**fr.CLASS_NAMES, "grammar": "\tGrammar"})
    (row,) = csv.DictReader(io.StringIO(render.csv_header() + render.csv_line(c)))
    assert row["name"] == '\'=HYPERLINK("https://evil.example","click")'
    assert (row["example_next"], row["example_base"], row["example_ablated"]) == ("'-three", "'+", "'@x")
    assert row["class_name"] == "'\tGrammar"
    assert (row["id"], row["example_base_p"], row["url"]) == (fr.BIG, "0.5", c.url)  # the rest stays
    for text in ("=1", "+1", "-1", "@a", "\t1", "\r1", "＝1"):
        assert render.csv_cell(text) == "'" + text
    kept = (-1, -0.5, " -", "a-b", "", None)  # numbers, and texts that cannot start a formula
    assert [render.csv_cell(v) for v in kept] == list(kept)
    # NDJSON and JSON keep the values as they are
    assert json.loads(render.ndjson_line(c))["name"].startswith("=HYPERLINK")


def test_ndjson_lines_keep_unicode():
    line = render.ndjson_line(summary_of(fr.CAFE))
    assert line.endswith("\n") and line.count("\n") == 1 and "Zürich" in line
    assert json.loads(line)["id"] == fr.CAFE
    assert json.loads(render.ndjson_line({"a": "ü"})) == {"a": "ü"}


def test_the_printable_page():
    page = render.community_html(detail_of(fr.BIG))
    assert page.startswith("<!DOCTYPE html>") and '<html lang="en">' in page
    assert "<h1>Plural verb agreement after collective nouns</h1>" in page
    assert page.count('<div class="prompt">') == 6
    assert "(end of document)" in page and "München — 東京のチーム 🚀" in page
    assert "&lt;b&gt;Crew&lt;/b&gt;" in page and "<b>Crew</b>" not in page
    assert '<span class="last">team</span>' in page
    assert "L0:17, L1:2048, L2:4000" in page
    assert 'href="https://www.goodfire.com/demos/neuron-communities#c/300101"' in page


def test_the_printable_page_in_german_and_with_few_prompts():
    page = render.community_html(detail_of(fr.BIG), max_prompts=1, lang="de")
    assert (
        '<html lang="de">' in page and "Drucken" in page and "Neuronen" in page and "erklärte Prompts" in page
    )
    assert "Prompts (1 / 6)" in page and page.count('<div class="prompt">') == 1
    assert "inoffizielles Interface" in page


def test_the_printable_page_escapes_names():
    page = render.community_html(detail_of(fr.TABLES))
    assert "<h1>Close Markdown tables: &quot;|&quot; after &lt;td&gt; &amp; *cells*</h1>" in page
    assert (
        "<title>Close Markdown tables: &quot;|&quot; after &lt;td&gt; &amp; *cells* · 300401</title>" in page
    )


def hrefs(page: str) -> list[str]:
    return [html.unescape(h) for h in re.findall(r'href="([^"]*)"', page)]


def test_family_members_that_are_not_community_ids_are_never_links():
    raw = fr.detail(fr.BY_ID[fr.BIG])
    raw["family"]["members"].append({"gamma": 1024, "id": "javascript:alert(document.domain)"})
    raw["family"]["members"].append({"gamma": 1024, "id": '"><script>alert(1)</script>'})
    d = CommunityDetail.from_files(summary_of(fr.BIG), raw, fr.CLASS_NAMES)
    for links in (None, "page", "api"):
        page = render.community_html(d, links=links)
        assert not [h for h in hrefs(page) if "javascript" in h.lower() or "script" in h.lower()], links
        assert "<li>γ1024: javascript:alert(document.domain) · — neurons" in page
        assert (
            page.count("<script>") == 1 and f"<script>{render._PAGE_SCRIPT}</script>" in page
        )  # its own only
        assert "&lt;script&gt;alert(1)&lt;/script&gt;" in page


@pytest.mark.parametrize(
    ("links", "where"),
    [
        ("page", "https://nc.example/c/300101"),
        ("page", "https://nc.example/proxy/8000/c/300101?max_prompts=5"),  # behind a path prefix
        ("api", "https://nc.example/api/v1/communities/300101?format=html"),
        ("api", "https://nc.example/proxy/8000/api/v1/communities/300101?format=html&lang=de"),
    ],
)
def test_the_printable_page_links_work_where_it_is_served(links, where):
    site = where.split("/c/")[0].split("/api/v1/")[0] + "/"
    page = render.community_html(detail_of(fr.BIG), links=links, lang="de")
    targets = [urljoin(where, h) for h in hrefs(page)]
    assert targets[:3] == [
        site,
        f"{site}api/v1/communities/300101?format=md&gfm=true",
        f"{site}api/v1/communities/300101",
    ]
    family = [t for t in targets if t.endswith(("300102?lang=de", "300102?format=html&lang=de"))]
    assert family == (
        [f"{site}c/300102?lang=de"]
        if links == "page"
        else [f"{site}api/v1/communities/300102?format=html&lang=de"]
    )
    assert all(not h.startswith("/") for h in hrefs(page))  # relative: works behind any prefix


def test_a_page_saved_as_a_file_links_only_outside():
    page = render.community_html(detail_of(fr.BIG))  # e.g. `communities show 300101 -f html -o x.html`
    assert set(hrefs(page)) == {"https://www.goodfire.com/demos/neuron-communities#c/300101"}
    assert "<li>γ256: 300102 · 3 neurons" in page and "Markdown</a>" not in page
    with pytest.raises(ValueError, match="links must be one of page, api or None"):
        render.community_html(detail_of(fr.BIG), links="/c/")


def test_the_page_runs_under_its_content_security_policy():
    # no inline event handler and no style attribute: the policy allows the page's own style and script only
    page = render.community_html(detail_of(fr.BIG), links="page")
    assert "onclick" not in page and "style=" not in page
    assert '<span class="badge c-grammar">' in page and '<button type="button" id="print">' in page
    style = re.search(r"<style>(.*?)</style>", page, re.S).group(1)
    script = re.search(r"<script>(.*?)</script>", page, re.S).group(1)
    for text, directive in ((style, "style-src"), (script, "script-src")):
        digest = base64.b64encode(hashlib.sha256(text.encode()).digest()).decode()
        assert f"{directive} 'sha256-{digest}'" in render.PAGE_CSP
    assert "default-src 'none'" in render.PAGE_CSP and "unsafe-inline" not in render.PAGE_CSP
    unknown = detail_of(fr.BIG).model_copy(update={"class_id": 'x" onmouseover="alert(1)'})
    assert '<span class="badge c-other">' in render.community_html(unknown, links="page")
