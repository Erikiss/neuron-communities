"""Communities as Markdown, plain text, CSV, NDJSON and a printable HTML page.

The Markdown is written for people *and* language models: one fact per line,
ids and tokens in backticks, whitespace inside tokens made visible (``␣`` for a
space, ``↵`` for a newline, ``⇥`` for a tab, as in Goodfire's explorer), the
end of each prompt's context marked «like this».

Labels, descriptions, prompt texts and ids come from the release and are
treated as untrusted text: in Markdown every character with a meaning there is
escaped (no HTML, link, code span or heading of Markdown's own syntax can come
from the data), in HTML everything is escaped, control and bidi characters are
shown as ``⟨U+202E⟩`` (as the web UI shows them) and only checked ids and http(s)
addresses become links, and in CSV a cell that a spreadsheet would read as a
formula starts with an apostrophe.  :func:`terminal_safe` makes text safe for a
terminal (the command line uses it).

GFM renderers (GitHub's cmark-gfm, JupyterLab) also make links of plain text by
themselves (``https://…``, ``www.…``, e-mail addresses).  The Markdown that people
read (``gfm=True``, the default: the command line, the notebook, files) puts an
invisible word joiner (U+2060) into such addresses of the data, so that a GFM view
makes no link of them; renderers with a looser link finder (markdown-it with its
linkify option, as in VS Code's preview) may still link a bare domain or an e-mail
address.  Markdown read as data (``gfm=False``: MCP, the REST API unless it is asked
for ``gfm=true``) has no such joiners: it is the text of the release with only
Markdown's special characters (``\\ ` * _ [ ] < > | # & ~ $``) escaped by a backslash,
and a query matches a phrase quoted from it with or without those backslashes (the
plain text, :func:`community_text`, and JSON have the text exactly).
"""

from __future__ import annotations

import base64
import csv
import hashlib
import html
import io
import json
import re
from collections.abc import Callable, Iterable
from contextvars import ContextVar
from typing import Any, TypeVar
from urllib.parse import quote, urlsplit

from .models import (
    CLASS_COLORS,
    UNLABELLED,
    UNLABELLED_NAME,
    CommunityDetail,
    CommunitySummary,
    Histogram,
    Prompt,
    TokenProb,
    display_name,
    fmt_gamma,
)
from .search import SearchResponse

# --------------------------------------------------------------------------- small formatters


def num(value: int | float | None) -> str:
    if value is None:
        return "—"
    if isinstance(value, float) and not value.is_integer():
        return f"{value:,.3g}"
    return f"{int(value):,}"


def kl(value: float | None) -> str:
    """A KL value the way the explorer prints it: 3 significant digits, small values with more decimals."""
    if value is None:
        return "—"
    if value >= 10:
        return f"{value:.1f}"
    if value >= 1:
        return f"{value:.2f}"
    return f"{value:.3f}"


def pct(value: float | None) -> str:
    return "—" if value is None else f"{100 * value:.0f}%"


#: Control and bidi characters a reader must see rather than have act on the text around them: C0 but tab,
#: line feed and carriage return, DEL and C1, the Arabic letter mark, the bidi marks, embeddings, overrides
#: and isolates.  The web UI's rule (web/js/dom.js ``CONTROLS``): a label with U+202E would otherwise read
#: backwards on the page and reorder the title around it.
_CONTROLS = re.compile("[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f\u061c\u200e\u200f\u202a-\u202e\u2066-\u2069]")
#: The same for a terminal, where a carriage return acts as well (back to the start of the line).
_TERMINAL_CONTROLS = re.compile("[\x00-\x08\x0b-\x1f\x7f-\x9f\u061c\u200e\u200f\u202a-\u202e\u2066-\u2069]")


def _escape_of(m: re.Match[str]) -> str:
    return f"⟨U+{ord(m.group()):04X}⟩"


def show_controls(text: str | None) -> str:
    """Control and bidi characters as visible escapes: ``"a\u202eb"`` -> ``"a⟨U+202E⟩b"`` (as the web UI)."""
    return _CONTROLS.sub(_escape_of, text or "")


def terminal_safe(text: str | None) -> str:
    """Text for a terminal: every control character but line feed and tab as a visible escape (ESC, the C1
    codes, carriage return, backspace, bidi overrides), so that text of a release can neither move the
    cursor, erase or hide lines nor set a title, a link or the clipboard."""
    return _TERMINAL_CONTROLS.sub(_escape_of, text or "")


def visible(token: str | None) -> str:
    """Whitespace inside a token made visible: ``␣`` space, ``↵`` newline, ``⇥`` tab."""
    return (token or "").replace(" ", "␣").replace("\n", "↵").replace("\t", "⇥")


_LINE_BREAK = re.compile(r"\r\n|\r|\n")


def code(text: str) -> str:
    """Inline code that survives backticks and line breaks inside the text."""
    # A line break inside the span would let the next line open a block of its own (raw HTML, a heading).
    text = _LINE_BREAK.sub("↵", text or "")
    # one backtick more than the longest run inside, so that a run such as `` cannot close the span early
    fence = "`" * (max((len(run) for run in re.findall(r"`+", text)), default=0) + 1)
    pad = " " if text.startswith("`") or text.endswith("`") else ""
    return f"{fence}{pad}{text}{pad}{fence}"


def span_text(
    layer_min: int | None, layer_max: int | None, n_layers: int | None = None, layers: str = "layers"
) -> str:
    """``L0–L3 (2 layers)``; ``layers`` is the word for the count (German pages: ``Layer``)."""
    if layer_min is None:
        return "?"
    base = f"L{layer_min}" if layer_min == layer_max else f"L{layer_min}–L{layer_max}"
    return f"{base} ({n_layers} {layers})" if n_layers and n_layers > 1 else base


#: A context given as token ids (a local release built without a tokenizer): ``⟨1⟩⟨57⟩⟨71⟩``.
_TOKEN_IDS = re.compile(r"(?:⟨\d+⟩)+")


def split_last(text: str) -> tuple[str, str, str] | None:
    """A context as ``(head, last, tail)``: its last word (the last token id for a context of token ids),
    marked where the next token is predicted; None for a context without one."""
    if _TOKEN_IDS.fullmatch(text):
        cut = text.rindex("⟨")
        return text[:cut], text[cut:], ""
    m = re.match(r"^([\s\S]*?)(\S+)(\s*)\Z", text)
    return (m.group(1), m.group(2), m.group(3)) if m else None


def topk(items: list[TokenProb], k: int = 3) -> str:
    return " · ".join(f"{code(visible(t.token))} {t.p:.2f}" for t in items[:k]) or "—"


#: Characters with a meaning in Markdown (CommonMark, GitHub's tables and strike-through, the math of
#: Jupyter and GitHub): escaped in text from the data, so that a label can neither format the document
#: nor bring HTML (``<img onerror=…>``, ``&lt;``), a link, a code span or a heading into it.
_MD_SPECIAL = re.compile(r"([\\`*_\[\]<>|#&~$])")
#: What would open a list, a heading underline or a rule at the start of a line of a block quote.
_MD_LINE_START = re.compile(r"^(?:([-+=])|(\d{1,9})([.)]))")
#: The way back: an escaped character (plain text), a code span made by :func:`code`, bold, a stray fence.
_MD_MARKUP = re.compile(r"\\([\\`*_\[\]<>|#&~$+=.)-])|(?<!`)(`+)(?!`)(.*?[^`])\2(?!`)|\*\*|`+")


#: Where a GFM renderer (GitHub, Jupyter) would make a link of plain text by itself: after the colon of a
#: scheme (``https://``), inside ``www.`` and after the ``@`` of an e-mail address.
_AUTOLINK = re.compile(r"(?<=[A-Za-z0-9]:)(?=//)|(?<=[Ww][Ww][Ww])(?=\.)|(?<=[\w.+-]@)(?=[\w-])")
#: An invisible word joiner: put there, it stops the link and the text reads the same.
_WORD_JOINER = "\u2060"
#: Whether :func:`_md_escape` puts word joiners into the addresses of the data (Markdown for GFM views),
#: set by the ``gfm`` argument of the documents below for everything they write.
_GFM: ContextVar[bool] = ContextVar("nc_markdown_gfm", default=True)

_T = TypeVar("_T")


def _with_gfm(gfm: bool | None, make: Callable[[], _T]) -> _T:
    """``make()``, its Markdown written for a GFM view (``True``), as exact text (``False``) or as the caller's
    (``None``)."""
    if gfm is None:
        return make()
    token = _GFM.set(gfm)
    try:
        return make()
    finally:
        _GFM.reset(token)


def _md_escape(text: str) -> str:
    """Text with every Markdown special character escaped (line breaks are kept: see :func:`_md_line`); for a
    GFM view (see the module doc) also no address or e-mail that the renderer would link by itself."""
    escaped = _MD_SPECIAL.sub(r"\\\1", text or "")
    return _AUTOLINK.sub(_WORD_JOINER, escaped) if _GFM.get() else escaped


def _md_line(text: str | None) -> str:
    """Text for one line of Markdown: escaped, line breaks and runs of white space folded into one space."""
    return _md_escape(" ".join((text or "").split()))


def _md_quote(text: str | None) -> str:
    """A block quote of the text: every line escaped and quoted, so that no line can leave the quote
    (nor turn into a list, a heading or a rule inside it)."""
    lines = [_md_line(line) for line in _LINE_BREAK.split((text or "").strip())]
    lines = [_MD_LINE_START.sub(lambda m: f"\\{m[1]}" if m[1] else f"{m[2]}\\{m[3]}", x) for x in lines]
    return "\n".join(f"> {line}" if line else ">" for line in lines)


def _web_url(url: str | None) -> str | None:
    """``url`` if it is an absolute http(s) address, else None: nothing else (``javascript:``) becomes a link."""
    url = (url or "").strip()
    try:
        parts = urlsplit(url)
    except ValueError:
        return None
    if parts.scheme.lower() not in ("http", "https") or not parts.hostname:
        return None
    # Percent-encode what could end the link early: spaces, quotes, brackets of Markdown and HTML.
    return re.sub(r"[^A-Za-z0-9\-._~:/?#@!$&'*+,;=%]", lambda m: quote(m.group(0)), url)


#: A community id as releases spell it (``228121``); only such an id becomes part of a link.
_CID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}")


# --------------------------------------------------------------------------- one-liners


def summary_line(c: CommunitySummary, *, gfm: bool | None = None, whole: bool = False) -> str:
    """One line of Markdown (the data in it escaped):

    ``228121 · Grammar · γ64 · 10 neurons · L0–L3 · 19,755 prompts · nec 1.68 · suff 0.121 — name``

    A community without a label (a local release) ends ``— unlabelled community <id>``.  ``gfm``: see the
    module doc (``None``: as the document it is part of, else for a GFM view).  ``whole``: where the community
    reaches beyond its main span, the span says so and names all of it (``L0–L3 (main span; whole community:
    12 neurons · L0–L12)``), as for a hit found by a neuron.
    """
    return _with_gfm(gfm, lambda: _summary_line(c, whole))


def _summary_line(c: CommunitySummary, whole: bool = False) -> str:
    span = span_text(c.layer_min, c.layer_max)
    t = c.total
    beyond = (t.n_neurons, t.layer_min, t.layer_max) != (c.n_neurons, c.layer_min, c.layer_max)
    if whole and beyond and t.layer_min is not None:
        span += (
            f" (main span; whole community: {t.n_neurons} neurons · {span_text(t.layer_min, t.layer_max)})"
        )
    parts = [
        _md_line(c.id),
        _md_line(c.class_name or c.class_id),
        f"γ{fmt_gamma(c.gamma)}" if c.gamma is not None else None,
        f"{c.n_neurons} neurons",
        span,
        f"{num(c.n_prompts)} prompts",
        f"nec {kl(c.nec_med)}",
        f"suff {kl(c.suff_med)}",
        "curated" if c.curated else None,
        "mirrored" if c.mirrored else None,
    ]
    return " · ".join(p for p in parts if p) + f" — {_md_line(display_name(c))}"


def example_line(c: CommunitySummary, width: int = 120) -> str | None:
    """The index example as one line of Markdown: the end of its context (escaped), then the tokens."""
    ex = c.example
    if ex is None or not ex.prompt:
        return None
    context = _LINE_BREAK.sub("↵", ex.prompt)
    if len(context) > width:
        context = "…" + context[-width:]
    nxt = f"next {code(visible(ex.next))}" if ex.next else "end of the document"
    if ex.base is None and ex.ablated is None:  # a release without the model's predictions (a local one)
        return f"{_md_line(context)} → {nxt}"
    base = f"{code(visible(ex.base.token))} {ex.base.p:.2f}" if ex.base else "—"
    abl = f"{code(visible(ex.ablated.token))} {ex.ablated.p:.2f}" if ex.ablated else "—"
    return f"{_md_line(context)} → {nxt}; full model {base}, community ablated {abl}"


# --------------------------------------------------------------------------- Markdown documents


SECTIONS = ("overview", "tests", "neurons", "family", "coverage", "prompts")


def _hist_line(name: str, h: Histogram | None, op: str) -> str:
    if h is None:
        return f"- **{name}**: —"
    share = pct(h.pass_rate)
    tau = kl(h.tau) if h.tau is not None else "?"
    return (
        f"- **{name}**: median {kl(h.median)} nats over {num(h.n)} prompts; "
        f"{share} {op} τ={tau} (median of those {kl(h.median_pass)})"
    )


def prompt_markdown(p: Prompt, n: int | None = None, k: int = 3) -> str:
    context = p.text.replace("\r", "")
    parts = split_last(context)
    if parts:
        head, last, tail = parts
        shown = f"{'…' if p.cut else ''}{head}«{last}»{tail}"
    else:
        shown = ("…" if p.cut else "") + context
    shown = " ".join(shown.split())
    lead = f"{n}. " if n is not None else "- "
    after = _LINE_BREAK.sub("↵", p.after) if p.after else ""
    lines = [
        f"{lead}{_md_line(shown)}",
        (f"   - next token {code(visible(p.target))}" if p.target else "   - next: end of the document")
        + (f" (text goes on: {code(after[:60])})" if after else ""),
    ]
    if has_predictions(p):  # a release without the model's predictions (a local one) leaves them out
        lines += [
            f"   - full model: {topk(p.base, k)}",
            f"   - community ablated: {topk(p.ablated, k)}",
            f"   - only the community: {topk(p.only, k)}",
        ]
    lines.append(
        f"   - KL: necessity {kl(p.nec)} · sufficiency {kl(p.suff)} · layer necessity {kl(p.layer_nec)} · id {code(p.id)}"
    )
    return "\n".join(lines)


def has_predictions(p: Prompt) -> bool:
    """The prompt carries the model's top predictions (Goodfire's release does; a local one may not)."""
    return bool(p.base or p.ablated or p.only)


def community_markdown(
    d: CommunityDetail | CommunitySummary,
    *,
    sections: Iterable[str] | None = None,
    max_prompts: int | None = 5,
    max_neurons: int | None = 200,
    gfm: bool | None = None,
) -> str:
    """The whole community as one Markdown document (sections can be chosen).

    ``gfm=False`` writes the text of the data without word joiners (for agents, who quote it; Markdown's
    special characters carry their backslash, which a query ignores); the default writes it for a GFM view
    (see the module doc).
    """
    return _with_gfm(gfm, lambda: _community_markdown(d, sections, max_prompts, max_neurons))


def _community_markdown(
    d: CommunityDetail | CommunitySummary,
    sections: Iterable[str] | None,
    max_prompts: int | None,
    max_neurons: int | None,
) -> str:
    want = set(sections) if sections else set(SECTIONS)
    unknown = want - set(SECTIONS)
    if unknown:
        raise ValueError(
            f"unknown section(s) {', '.join(sorted(unknown))}; choose from {', '.join(SECTIONS)}"
        )
    out: list[str] = [f"# {_md_line(display_name(d))}", ""]
    head = [code(d.id), _md_line(d.class_name or d.class_id)]
    if d.gamma is not None:
        head.append(f"γ {fmt_gamma(d.gamma)}")
    if d.curated:
        head.append(f"curated ({_md_line(d.curated)})")
    explorer = _web_url(d.url)
    if explorer:
        head.append(f"[explorer]({explorer})")
    out += [" · ".join(head), ""]
    detail = d if isinstance(d, CommunityDetail) else None
    if "overview" in want:
        if detail and detail.description and detail.description.strip():
            out += [_md_quote(detail.description), ""]
        if detail and detail.taxonomy:
            t = detail.taxonomy
            tax = " · ".join(x for x in (t.level1, t.primary, t.secondary, t.function) if x)
            if tax:
                out += [f"**Taxonomy:** {_md_line(tax)}", ""]
        tot = d.total
        # The index medians cover the prompts where the community is necessary on its main span
        # (tests.n_necessary_span of them), not all tested prompts and not only the explained ones.
        out += [
            "| | main span | whole community |",
            "|---|---|---|",
            f"| neurons | {num(d.n_neurons)} | {num(tot.n_neurons)} |",
            f"| layers | {span_text(d.layer_min, d.layer_max, d.n_layers)} | {span_text(tot.layer_min, tot.layer_max, tot.n_layers)} |",
            f"| prompts explained | {num(d.n_prompts)} | {num(tot.n_prompts)} |",
            f"| median KL ablated (necessity; prompts where the community is necessary on its main span) | {kl(d.nec_med)} | |",
            f"| median KL only community (sufficiency; same prompts) | {kl(d.suff_med)} | |",
            "",
        ]
        ex = example_line(d)
        if ex and not (detail and detail.prompts and "prompts" in want):
            out += [f"**Example:** {ex}", ""]
        if detail is None:
            out += ["_Only the index entry is available (the detail file is not mirrored)._", ""]
    if detail is None:
        return "\n".join(out).rstrip() + "\n"
    if "tests" in want and detail.tests is not None:
        t = detail.tests
        ms = detail.main_span
        out += ["## Tests", ""]
        if ms.key:
            out.append(
                f"Main span {code(ms.key)}: {num(ms.n_prompts)} prompts explained "
                f"({num(ms.n_prompts_whole)} with whole-community necessity) of {num(ms.n_tested)} tested; "
                f"medians over all tested prompts: nec {kl(ms.median_nec)} · suff {kl(ms.median_suff)} · "
                f"layer nec {kl(ms.median_layer_nec)}."
            )
            if ms.whole_best and ms.whole_best.key and ms.whole_best.key != ms.key:
                out.append(
                    f"Best span by whole-community necessity: {code(ms.whole_best.key)} "
                    f"({num(ms.whole_best.n_prompts_whole)} prompts)."
                )
            out.append("")
        out += [
            f"Tested prompts {num(t.n_tested)} · necessary as a whole {num(t.n_necessary_whole)} · "
            f"necessary within the span {num(t.n_necessary_span)}",
            _hist_line("necessity", t.necessity, "≥"),
            _hist_line("sufficiency", t.sufficiency, "≤"),
            _hist_line("layer necessity (hubs only)", t.layer_necessity, "≥"),
            "",
        ]
    if "neurons" in want:
        by = detail.neurons_by_layer()
        out += [f"## Neurons ({len(detail.neurons)} in {len(by)} layers)", ""]
        shown = 0
        for layer, idxs in by.items():
            if max_neurons is not None and shown >= max_neurons:
                out.append(f"- … {len(detail.neurons) - shown} more")
                break
            keep = idxs if max_neurons is None else idxs[: max(0, max_neurons - shown)]
            shown += len(keep)
            more = f" (+{len(idxs) - len(keep)})" if len(keep) < len(idxs) else ""
            out.append(f"- L{layer}: " + ", ".join(str(i) for i in keep) + more)
        layers = set(by)
        hubs = [n.id for n in detail.always_on if n.layer in layers]
        if hubs:
            out += [
                "",
                f"Always-on hubs in these layers (kept alive in the sufficiency test): {', '.join(hubs)}",
            ]
        out.append("")
    if "family" in want and len(detail.family) > 1:
        out += ["## Family (same community at other gammas)", ""]
        for m in detail.family:
            star = " (canonical)" if m.canonical else ""
            out.append(
                f"- γ{fmt_gamma(m.gamma)}: {code(m.id)} · {num(m.n_neurons)} neurons · {num(m.n_prompts)} prompts{star}"
            )
        out.append("")
    if "coverage" in want and detail.coverage:
        cov = detail.coverage[0]
        cells = sorted(cov.cells, key=lambda c: -c.n_prompts)[:8]
        if cells:
            out += [
                f"## Sub-span coverage (best {len(cells)} of {len(cov.cells)} sub-spans)",
                "",
                "| sub-span | prompts explained | whole-community necessity | tested |",
                "|---|---|---|---|",
            ]
            for c in cells:
                label = f"L{c.first}" if c.first == c.last else f"L{c.first}–L{c.last}"
                out.append(f"| {label} | {num(c.n_prompts)} | {num(c.n_prompts_whole)} | {num(c.n_tested)} |")
            out.append("")
    if "prompts" in want and detail.prompts:
        keep = detail.prompts if max_prompts is None else detail.prompts[: max(0, max_prompts)]
        total = detail.n_prompts_in_file or len(detail.prompts)
        out += [
            f"## Prompts ({len(keep)} of {total} in the file; {num(detail.n_prompts)} explained in all)",
            "",
        ]
        out += [prompt_markdown(p, i + 1, detail.topk or 3) for i, p in enumerate(keep)]
        out.append("")
    return "\n".join(out).rstrip() + "\n"


def _unmark(m: re.Match[str]) -> str:
    if m.group(1) is not None:  # an escaped character: the character itself
        return m.group(1)
    if m.group(2) is not None:  # a code span: its text, without the padding code() adds
        inner = m.group(3)
        return inner[1:-1] if len(inner) > 2 and inner[0] == inner[-1] == " " and inner.strip() else inner
    return ""  # bold, or the fence of an empty code span


def community_text(d: CommunityDetail | CommunitySummary, **kwargs: Any) -> str:
    """Plain text: the Markdown without its markup (backticks and asterisks of the data stay).  It is no
    Markdown, so it gets no word joiners; those of the data stay."""
    md = community_markdown(d, gfm=False, **kwargs)
    text = re.sub(r"(?<!\\)\[([^\]]+)\]\(([^)\s]+)\)", r"\1 <\2>", md)
    text = re.sub(r"^#+\s*", "", text, flags=re.M)
    return _MD_MARKUP.sub(_unmark, text)


def search_markdown(resp: SearchResponse, *, examples: bool = False, gfm: bool | None = None) -> str:
    """A page of hits as a compact Markdown list (``gfm``: as :func:`community_markdown`)."""
    return _with_gfm(gfm, lambda: _search_markdown(resp, examples))


def _search_markdown(resp: SearchResponse, examples: bool) -> str:
    q = resp.query.q or "(all)"
    out = [
        f"**{num(resp.total)}** communities for {code(q)}"
        + (f" — showing {resp.offset + 1}–{resp.offset + len(resp.hits)}" if resp.hits else ""),
        "",
    ]
    # A community found by a neuron may hold it outside its main span: its line names all of the community.
    whole = bool(resp.query.neurons)
    for h in resp.hits:
        out.append(f"- {summary_line(h.community, whole=whole)}")
        if h.snippet and "name" not in h.matched[:1]:
            out.append(f"  - match: {_md_line(h.snippet)}")
        for pm in h.prompts:
            out.append(f"  - prompt {code(pm.prompt_id)}: {_md_line(pm.snippet)}")
        if examples:
            ex = example_line(h.community)
            if ex:
                out.append(f"  - example: {ex}")
    if resp.next_offset is not None:
        out += ["", f"More: offset={resp.next_offset}"]
    for n in resp.notes:
        out += ["", note_line(n)]
    return "\n".join(out).rstrip() + "\n"


def note_line(note: str) -> str:
    """A note of the service (``notes`` of a search or an export) as one line of Markdown."""
    return f"_Note: {_md_line(note)}_"


def export_head(query: str, notes: Iterable[str] = ()) -> str:
    """The start of a Markdown export: its title, the query (as inline code) and the notes that qualify the list
    (e.g. that neuron filters cover only the mirrored communities), each a paragraph of its own."""
    return f"# Neuron communities export\n\nQuery: {code(query)}\n\n" + "".join(
        f"{note_line(n)}\n\n" for n in notes
    )


# --------------------------------------------------------------------------- tables


CSV_COLUMNS = [
    "id",
    "name",
    "class_id",
    "class_name",
    "gamma",
    "curated",
    "n_neurons",
    "n_layers",
    "layer_min",
    "layer_max",
    "n_prompts",
    "nec_med",
    "suff_med",
    "total_neurons",
    "total_layers",
    "total_layer_min",
    "total_layer_max",
    "total_prompts",
    "example_next",
    "example_base",
    "example_base_p",
    "example_ablated",
    "example_ablated_p",
    "mirrored",
    "url",
]


def csv_row(c: CommunitySummary) -> dict[str, Any]:
    ex = c.example
    return {
        "id": c.id,
        "name": c.name,
        "class_id": c.class_id,
        "class_name": c.class_name,
        "gamma": c.gamma,
        "curated": c.curated or "",
        "n_neurons": c.n_neurons,
        "n_layers": c.n_layers,
        "layer_min": c.layer_min,
        "layer_max": c.layer_max,
        "n_prompts": c.n_prompts,
        "nec_med": c.nec_med,
        "suff_med": c.suff_med,
        "total_neurons": c.total.n_neurons,
        "total_layers": c.total.n_layers,
        "total_layer_min": c.total.layer_min,
        "total_layer_max": c.total.layer_max,
        "total_prompts": c.total.n_prompts,
        "example_next": ex.next if ex else "",
        "example_base": ex.base.token if ex and ex.base else "",
        "example_base_p": ex.base.p if ex and ex.base else "",
        "example_ablated": ex.ablated.token if ex and ex.ablated else "",
        "example_ablated_p": ex.ablated.p if ex and ex.ablated else "",
        "mirrored": int(c.mirrored),
        "url": c.url,
    }


#: First characters that make a spreadsheet read a cell as a formula (the full-width forms included,
#: which some spreadsheets take as well).  Real tokens start like this (``-three``, ``+``, ``@``).
FORMULA_START = ("=", "+", "-", "@", "\t", "\r", "＝", "＋", "－", "＠")


def csv_cell(value: Any) -> Any:
    """A CSV cell: text a spreadsheet would read as a formula gets a leading apostrophe; numbers stay."""
    if isinstance(value, str) and value.startswith(FORMULA_START):
        return "'" + value
    return value


def csv_header() -> str:
    buf = io.StringIO()
    csv.DictWriter(buf, fieldnames=CSV_COLUMNS, lineterminator="\n").writeheader()
    return buf.getvalue()


def csv_line(c: CommunitySummary) -> str:
    """One CSV row (text cells guarded with :func:`csv_cell`; NDJSON and JSON keep the raw values)."""
    buf = io.StringIO()
    row = {key: csv_cell(value) for key, value in csv_row(c).items()}
    csv.DictWriter(buf, fieldnames=CSV_COLUMNS, lineterminator="\n").writerow(row)
    return buf.getvalue()


def ndjson_line(obj: Any) -> str:
    data = obj.model_dump(mode="json") if hasattr(obj, "model_dump") else obj
    return json.dumps(data, ensure_ascii=False) + "\n"


# --------------------------------------------------------------------------- printable page


_PAGE_CSS = """
:root { --ink:#1f2420; --muted:#5b625c; --line:#d8dbd5; --paper:#fbfaf7; --accent:#2e6e4e; }
* { box-sizing: border-box; }
body { margin: 0; background: var(--paper); color: var(--ink); font: 15px/1.55 system-ui, -apple-system, "Segoe UI", sans-serif; }
main { max-width: 920px; margin: 0 auto; padding: 32px 28px 64px; }
h1 { font-size: 26px; line-height: 1.25; margin: 0 0 6px; }
h2 { font-size: 18px; margin: 28px 0 8px; border-bottom: 1px solid var(--line); padding-bottom: 4px; }
.meta { color: var(--muted); margin-bottom: 14px; }
.badge { display: inline-block; padding: 1px 8px; border-radius: 10px; color: #fff; font-size: 13px; }
blockquote { margin: 12px 0; padding: 8px 14px; border-left: 3px solid var(--accent); background: #f1f2ee; }
table { border-collapse: collapse; margin: 8px 0; font-variant-numeric: tabular-nums; }
th, td { border-bottom: 1px solid var(--line); padding: 4px 12px 4px 0; text-align: left; vertical-align: top; }
code, .tok { font-family: ui-monospace, "SFMono-Regular", Menlo, Consolas, monospace; font-size: 13px; }
.tok { background: #ecefe9; border-radius: 3px; padding: 0 3px; white-space: pre; }
.prompt { border: 1px solid var(--line); border-radius: 6px; padding: 10px 12px; margin: 10px 0; break-inside: avoid; background: #fff; }
.ctx { white-space: pre-wrap; word-break: break-word; font-family: ui-monospace, Menlo, Consolas, monospace; font-size: 13px; }
.bidi-iso { unicode-bidi: isolate; }
.last { background: #f6e3cf; border-radius: 3px; }
.preds { display: grid; grid-template-columns: repeat(3, 1fr); gap: 8px; margin-top: 8px; font-size: 13px; }
.preds div b { display: block; font-weight: 600; color: var(--muted); font-size: 12px; }
.small { color: var(--muted); font-size: 13px; }
.neurons { font-family: ui-monospace, Menlo, Consolas, monospace; font-size: 12.5px; }
.toolbar { margin: 0 0 18px; }
.toolbar a, .toolbar button { margin-right: 10px; font-size: 13px; }
@media print { .toolbar { display: none; } body { background: #fff; } main { padding: 0; } }
"""
#: The page's whole style: the rules above and a badge colour per class (a class attribute, as the policy below
#: allows no style attribute).
_PAGE_STYLE = _PAGE_CSS + "".join(
    f".badge.c-{key} {{ background: {color}; }}\n" for key, color in CLASS_COLORS.items()
)
#: The page's only script: the print button (an inline event handler would need 'unsafe-inline').
_PAGE_SCRIPT = 'document.getElementById("print").addEventListener("click", function () { window.print(); });'


def _csp_hash(text: str) -> str:
    return "'sha256-" + base64.b64encode(hashlib.sha256(text.encode("utf-8")).digest()).decode("ascii") + "'"


#: Content-Security-Policy of a page of :func:`community_html` when the server sends it: its own style and
#: script and nothing else, so that no other script could run even if a text of the release slipped through
#: the escaping.
PAGE_CSP = (
    f"default-src 'none'; script-src {_csp_hash(_PAGE_SCRIPT)}; style-src {_csp_hash(_PAGE_STYLE)}; "
    "img-src 'self' data:; base-uri 'none'; form-action 'none'"
)


def _h(text: str | None) -> str:
    """Text of the release for the page: escaped, its control and bidi characters shown (:func:`show_controls`)."""
    return html.escape(show_controls(text))


def _tok(token: str) -> str:
    # whitespace made visible, every other control character (a carriage return too) as an escape
    return f'<span class="tok" dir="ltr">{html.escape(terminal_safe(visible(token)))}</span>'


def _preds(title: str, items: list[TokenProb]) -> str:
    rows = "".join(f"<div>{_tok(t.token)} {t.p:.2f}</div>" for t in items[:3]) or "<div>—</div>"
    return f"<div><b>{html.escape(title)}</b>{rows}</div>"


#: Where :func:`community_html` can be served, and the way from there back to the root of the site.
#: Relative, so that the links also work behind a path prefix (a reverse proxy, Colab's port proxy).
PAGE_LINKS: dict[str, str] = {
    "page": "../",  # /c/<id>
    "api": "../../../",  # /api/v1/communities/<id>?format=html
}


def community_html(
    d: CommunityDetail,
    *,
    max_prompts: int | None = 25,
    lang: str = "en",
    links: str | None = None,
    source: str | None = None,
) -> str:
    """A standalone page for one community, good for reading, saving and printing.

    ``links`` says where the page is served, so that its links to the start page,
    to the Markdown and JSON forms and to the other members of the family work
    from there: ``"page"`` for ``/c/<id>``, ``"api"`` for
    ``/api/v1/communities/<id>?format=html``, ``None`` (a file of its own) for no
    links inside the site at all.  Only ids that look like community ids and
    http(s) addresses ever become links.  ``source`` is the ``source`` of the
    release (``goodfire``, the default, or ``local:<name>``): it names where the
    data comes from at the foot of the page.
    """
    if links is not None and links not in PAGE_LINKS:
        raise ValueError(f"links must be one of {', '.join(PAGE_LINKS)} or None, not {links!r}")
    root = PAGE_LINKS.get(links) if links else None
    de = lang.startswith("de")
    L = lambda en, de_: de_ if de else en  # noqa: E731
    lang_query = "lang=de" if de else ""
    explorer = _web_url(d.url)

    def member(cid: str) -> str:
        """A member of the family: a link to its page where this page has a place in the site, else text."""
        text = _h(cid)
        if root is None or not _CID.fullmatch(cid):
            return text
        if links == "api":
            href = f"{cid}?format=html" + (f"&amp;{lang_query}" if lang_query else "")
        else:
            href = cid + (f"?{lang_query}" if lang_query else "")
        return f'<a href="{href}">{text}</a>'

    tools = []
    if root is not None:
        tools.append(f'<a href="{root}">← ' + L("all communities", "alle Communities") + "</a>")
        if _CID.fullmatch(d.id):
            api = f"{root}api/v1/communities/{d.id}"
            # Markdown for people (GFM views): the addresses of the data get their word joiners
            tools += [f'<a href="{api}?format=md&amp;gfm=true">Markdown</a>', f'<a href="{api}">JSON</a>']
    if explorer:
        tools.append(f'<a href="{html.escape(explorer)}" rel="noopener">Goodfire</a>')
    tools.append('<button type="button" id="print">' + L("Print", "Drucken") + "</button>")
    color = d.class_id if d.class_id in CLASS_COLORS else "other"
    title = d.name if (d.name or "").strip() else display_name(d, lang)
    badge = (
        L(UNLABELLED_NAME, "noch ohne Label") if d.class_id == UNLABELLED else (d.class_name or d.class_id)
    )
    tot = d.total
    rows = [
        (L("neurons", "Neuronen"), num(d.n_neurons), num(tot.n_neurons)),
        (
            L("layers", "Layer"),
            span_text(d.layer_min, d.layer_max, d.n_layers, L("layers", "Layer")),
            span_text(tot.layer_min, tot.layer_max, tot.n_layers, L("layers", "Layer")),
        ),
        (L("prompts explained", "erklärte Prompts"), num(d.n_prompts), num(tot.n_prompts)),
        (L("median KL ablated (necessity)", "Median-KL ohne Community (notwendig)"), kl(d.nec_med), ""),
        (
            L("median KL only community (sufficiency)", "Median-KL nur Community (hinreichend)"),
            kl(d.suff_med),
            "",
        ),
    ]
    table = "".join(
        f"<tr><th>{html.escape(a)}</th><td>{html.escape(b)}</td><td>{html.escape(c)}</td></tr>"
        for a, b, c in rows
    )
    parts = [
        "<!DOCTYPE html>",
        f'<html lang="{"de" if de else "en"}"><head><meta charset="utf-8">',
        '<meta name="viewport" content="width=device-width, initial-scale=1">',
        f"<title>{_h(title)} · {_h(d.id)}</title>",
        f"<style>{_PAGE_STYLE}</style></head><body><main>",
        '<div class="toolbar">' + "".join(tools) + "</div>",
        f"<h1>{_h(title)}</h1>",
        f'<div class="meta"><span class="badge c-{color}">{_h(badge)}</span> '
        f"<code>{_h(d.id)}</code> · γ {fmt_gamma(d.gamma) if d.gamma is not None else '—'}"
        + (f" · {L('curated', 'kuratiert')}" if d.curated else "")
        + "</div>",
    ]
    if d.description:
        parts.append(f"<blockquote>{_h(d.description)}</blockquote>")
    if d.taxonomy:
        t = d.taxonomy
        tax = " · ".join(x for x in (t.level1, t.primary, t.secondary, t.function) if x)
        if tax:
            parts.append(f'<p class="small">{L("Taxonomy", "Taxonomie")}: {_h(tax)}</p>')
    parts.append(
        f"<table><tr><th></th><th>{L('main span', 'Haupt-Bereich')}</th><th>{L('whole community', 'ganze Community')}</th></tr>{table}</table>"
    )
    if d.tests:
        t = d.tests
        parts.append(f"<h2>{L('Tests', 'Tests')}</h2><table>")
        for name, h, op in (
            (L("necessity", "notwendig"), t.necessity, "≥"),
            (L("sufficiency", "hinreichend"), t.sufficiency, "≤"),
            (L("layer necessity (hubs only)", "Layer notwendig (nur Hubs)"), t.layer_necessity, "≥"),
        ):
            if h is None:
                continue
            parts.append(
                f"<tr><th>{html.escape(name)}</th><td>{L('median', 'Median')} {kl(h.median)}</td><td>{pct(h.pass_rate)} {op} τ={kl(h.tau)}</td>"
                f"<td>{num(h.n)} {L('prompts', 'Prompts')}</td></tr>"
            )
        parts.append("</table>")
    by = d.neurons_by_layer()
    if by:
        parts.append(f"<h2>{L('Neurons', 'Neuronen')} ({len(d.neurons)})</h2><div class='neurons'>")
        parts.extend(f"<div>L{layer}: {', '.join(str(i) for i in idxs)}</div>" for layer, idxs in by.items())
        parts.append("</div>")
        hubs = [n.id for n in d.always_on if n.layer in by]
        if hubs:
            parts.append(
                f'<p class="small">{L("Always-on hubs in these layers", "Always-on-Hubs in diesen Layern")}: {", ".join(hubs)}</p>'
            )
    if len(d.family) > 1:
        parts.append(f"<h2>{L('Family', 'Familie')}</h2><ul>")
        for m in d.family:
            parts.append(
                f"<li>γ{fmt_gamma(m.gamma)}: {member(m.id)} · {num(m.n_neurons)} "
                f"{L('neurons', 'Neuronen')} · {num(m.n_prompts)} {L('prompts', 'Prompts')}{' ★' if m.canonical else ''}</li>"
            )
        parts.append("</ul>")
    prompts = d.prompts if max_prompts is None else d.prompts[:max_prompts]
    if prompts:
        parts.append(
            f"<h2>{L('Prompts', 'Prompts')} ({len(prompts)} / {d.n_prompts_in_file or len(d.prompts)})</h2>"
        )
        for p in prompts:
            parts_of = split_last(p.text)
            if parts_of:
                ctx = _h(parts_of[0]) + f'<span class="last">{_h(parts_of[1])}</span>' + _h(parts_of[2])
            else:
                ctx = _h(p.text)
            # A release without the model's predictions (a local one) has no columns to show.
            preds = (
                '<div class="preds">'
                + _preds(L("full model", "volles Modell"), p.base)
                + _preds(L("community ablated", "Community entfernt"), p.ablated)
                + _preds(L("only the community", "nur die Community"), p.only)
                + "</div>"
                if has_predictions(p)
                else ""
            )
            parts.append(
                '<div class="prompt">'
                f'<div class="ctx bidi-iso" dir="ltr">{"…" if p.cut else ""}{ctx}</div>'
                f'<div class="small">{L("next token", "nächstes Token")} {_tok(p.target) if p.target else L("(end of document)", "(Ende des Dokuments)")} · KL nec {kl(p.nec)} · suff {kl(p.suff)} · '
                f"{L('layer', 'Layer')} {kl(p.layer_nec)} · <code>{_h(p.id)}</code></div>" + preds + "</div>"
            )
    local = (source or "").startswith("local:")
    if local:
        name = source.partition(":")[2]  # type: ignore[union-attr]
        parts.append(
            f'<p class="small">{L("Data", "Daten")}: '
            + L(
                f"local world {_h(name)}, built from a pipeline run (not Goodfire's release)",
                f"lokale Welt {_h(name)}, aus einem eigenen Pipeline-Lauf gebaut (nicht Goodfires Release)",
            )
            + "</p>"
        )
    else:
        origin = (
            f'<a href="{html.escape(explorer)}">Neuron Community Explorer</a>'
            if explorer
            else "Neuron Community Explorer"
        )
        parts.append(
            f'<p class="small">{L("Data", "Daten")}: Goodfire AI, {origin} · '
            f"{L('unofficial interface', 'inoffizielles Interface')}</p>"
        )
    parts.append(f"</main><script>{_PAGE_SCRIPT}</script></body></html>")
    return "\n".join(parts)
