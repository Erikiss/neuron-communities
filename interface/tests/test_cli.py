import csv
import errno
import io
import json
import os
import re
import sqlite3
import sys
from pathlib import Path

import pytest
from typer.testing import CliRunner

from nc_interface import mcp_server, upstream
from nc_interface.cli import _pack, app
from nc_interface.glossary import llms_txt
from nc_interface.service import Communities

from . import fakerelease as fr

runner = CliRunner()


@pytest.fixture
def cli(data_dir, router):
    """``cli("search", "plural")`` -> click Result; the environment names the fake release."""
    env = {
        "NC_DATA_DIR": str(data_dir),
        "NC_RELEASE_URL": fr.RELEASE_URL,
        "NC_REQUESTS_PER_SECOND": "1000",
        "NC_MAX_RETRIES": "2",
        "NC_TIMEOUT_SECONDS": "5",
        # set by `serve`; listed so that the runner restores them afterwards
        "NC_OFFLINE": None,
        "NC_MAX_CONCURRENCY": None,
        "NC_IN_CONTAINER": None,  # set in the image; the tests say when they mean a container
    }

    def invoke(*args: str, columns: int = 200, **extra_env: str):
        return runner.invoke(
            app, list(args), env={**env, "COLUMNS": str(columns), **extra_env}, catch_exceptions=False
        )

    return invoke


def failed(result, message: str) -> None:
    assert result.exit_code == 1, result.output
    assert f"error: {message}" in " ".join(result.stderr.split())


# --------------------------------------------------------------------------- reading


def test_help_lists_every_command(cli):
    result = cli("--help")
    assert result.exit_code == 0
    for command in ("info", "search", "show", "neuron", "overlap", "compare", "similar", "random", "glossary",
                    "export", "mirror", "status", "serve", "mcp"):  # fmt: skip
        assert command in result.stdout
    assert "Usage" in cli().output


def test_info(cli, data_dir):
    result = cli("info")
    assert result.exit_code == 0, result.output
    assert f"{fr.MODEL} · release {fr.RELEASE_ID}" in result.stdout
    assert "14 communities · gammas 64, 256, 1024 · layers 0–31 · 3 curated" in result.stdout
    assert "grammar          3  Grammar" in result.stdout
    assert f"mirrored: 0 of 14 detail files · data dir {data_dir}" in " ".join(result.stdout.split())
    data = json.loads(cli("info", "--json").stdout)
    assert data["communities"] == 14 and data["release_id"] == fr.RELEASE_ID


def test_search_as_table_json_and_markdown(cli):
    table = cli("search", "plural")
    assert table.exit_code == 0 and "1–2 of 2 communities for plural" in table.stdout
    assert "300101" in table.stdout and "Plural verb agreement after collective nouns" in table.stdout
    data = json.loads(cli("search", "class:topic", "--json").stdout)
    assert data["total"] == 2 and [h["community"]["id"] for h in data["hits"]] == [fr.CASTLES, fr.CAFE]
    md = cli("search", "class:topic", "--md", "--examples").stdout
    assert md.startswith("**2** communities for `class:topic` — showing 1–2\n")
    assert "  - example: The knights raised the → next `␣draw`" in md
    paged = cli("search", "", "-n", "2", "--sort", "id")
    assert "1–2 of 14 communities for (all)" in paged.stdout and "more: --offset 2" in paged.stderr
    assert "9001" in paged.stdout and "52017" in paged.stdout


def test_search_on_a_narrow_terminal_prints_two_lines_per_hit(cli):
    narrow = cli("search", "class:topic", columns=80)
    lines = narrow.stdout.splitlines()
    assert any(line.startswith(" 300301  Medieval castles, moats and drawbridges ★") for line in lines)
    facts = lines.index(" 300301  Medieval castles, moats and drawbridges ★") + 1
    assert lines[facts] == "         topic · γ256 · 4 neurons · L20-L23 · 12 prompts · nec 0.950"
    assert lines[facts + 1] == "         suff 0.180"  # a label stays with its value


def test_search_table_adds_snippets_and_notes(cli):
    unmirrored = cli("search", "L1:77")  # nothing mirrored yet: neuron filters see no detail file
    assert unmirrored.exit_code == 0 and "0 communities for L1:77" in unmirrored.stdout
    assert "note: neuron filters cover only the 0 of 14 communities" in " ".join(unmirrored.stderr.split())
    assert cli("mirror", fr.CASTLES).exit_code == 0  # the description comes with the detail file
    found = cli("search", "defences")
    assert found.exit_code == 0 and "1–1 of 1 communities for defences" in found.stdout
    assert "300301: Fires in texts about medieval castles and their «defences»." in found.stdout
    by_name = cli("search", "drawbridges")  # a match in the name needs no snippet line
    assert "300301" in by_name.stdout and "300301:" not in by_name.stdout


def test_search_mistakes(cli):
    failed(cli("search", "class:purple"), "class: unknown class 'purple'")
    weird = cli("search", "x", "--sort", "weird")  # one readable line, not pydantic's own message
    failed(weird, "sort: unknown sort 'weird'; use one of relevance, prompts")
    negative = cli("search", "x", "--limit", "-1")
    failed(negative, "limit: Input should be greater than or equal to 0")
    for result in (weird, negative):
        assert result.stderr.count("error:") == 1 and "pydantic" not in result.stderr
        assert "validation error" not in result.stderr
    # Before: --sort relevance was the default and could not be told from no --sort: seed:N turned the order
    # random without a word
    asked = " ".join(cli("search", "plural seed:5", "--sort", "relevance").stderr.split())
    assert "note: seed:5 orders only sort:random; this answer is sorted by relevance" in asked
    assert "note:" not in cli("search", "plural seed:5").stderr
    failed(cli("search", "L1:77 OR L3:999"), "OR joins words and phrases; L1:77 is a neuron")


def test_queries_and_data_are_printed_as_text_not_markup(cli, release):
    index = fr.index()  # labels from the release are data too, even when they look like Rich markup
    index["model"] = "[/bold][link=https://evil.example]Model"
    index["classes"][0]["name"] = "[/grammar]"
    index["communities"][1]["class"] = "[/x]"
    index["communities"][1]["name"] = "[red]Plural[/red] verbs"
    release.put("index.json", index)
    for columns in (200, 80):  # a table on a wide terminal, two lines per hit on a narrow one
        result = cli("search", "[/quote] [bold]x", columns=columns)
        assert result.exit_code == 0, result.output
        assert "0 communities for [/quote] [bold]x" in " ".join(result.stdout.split())
    info = cli("info")
    assert info.exit_code == 0, info.output
    assert "[/bold][link=https://evil.example]Model · release" in info.stdout and "[/grammar]" in info.stdout
    for columns in (200, 80):
        hits = cli("search", "plural verbs", columns=columns)
        assert hits.exit_code == 0, hits.output
        assert "[/x]" in hits.stdout and "[red]Plural[/red] verbs" in " ".join(hits.stdout.split())
    compared = cli("compare", fr.BIG, fr.INNER, "[/y]")
    assert compared.exit_code == 0 and "not compared: [/y]" in compared.stderr


def test_bad_settings_are_one_line(cli):
    for name, value, message in (
        ("NC_MAX_PAGE_SIZE", "lots", "NC_MAX_PAGE_SIZE='lots'"),
        ("NC_OFFLINE", "maybe", "NC_OFFLINE='maybe' is not a yes/no value"),
    ):
        result = cli("info", **{name: value})
        failed(result, message)
        assert result.stderr.count("\n") <= 2 and "Traceback" not in result.output


def test_show_in_every_format(cli, tmp_path):
    md = cli("show", fr.BIG, "--prompts", "1")
    assert md.exit_code == 0 and md.stdout.startswith("# Plural verb agreement after collective nouns\n")
    assert "## Prompts (1 of 6 in the file" in md.stdout
    overview = cli("show", "#c/300101", "--sections", "overview").stdout
    assert "## " not in overview
    data = json.loads(cli("show", fr.BIG, "-f", "json", "-p", "2").stdout)
    assert data["id"] == fr.BIG and len(data["prompts"]) == 2
    assert cli("show", fr.BIG, "-f", "txt").stdout.startswith(
        "Plural verb agreement after collective nouns\n"
    )
    assert json.loads(cli("show", fr.CAFE, "-f", "raw").stdout) == fr.detail(fr.BY_ID[fr.CAFE])
    page = tmp_path / "out" / "big.html"
    written = cli("show", fr.BIG, "-f", "html", "--lang", "de", "-o", str(page))
    assert (
        written.exit_code == 0 and "wrote" in written.stderr and str(page) in written.stderr.replace("\n", "")
    )
    assert '<html lang="de">' in page.read_text(encoding="utf-8")


def test_show_mistakes(cli):
    failed(cli("show", "999999"), "no community '999999' in this release")
    failed(cli("show", fr.PERCENT), "the release has no detail file for community 9001")
    failed(cli("show", fr.BIG, "-f", "pdf"), "format must be one of md, txt, json, html, raw")
    failed(cli("show", fr.BIG, "--sections", "overview,bogus"), "unknown section(s) bogus")


# --------------------------------------------------------------------------- neurons


def test_neurons_need_the_mirror(cli):
    before = cli("neuron", "L1:77")
    assert before.exit_code == 0 and "L1:77: 0 communities" in before.stdout
    assert "neuron look-ups cover only the 0 of 14" in " ".join(before.stderr.split())
    failed(cli("neuron", "L2"), "not a neuron reference")
    assert cli("mirror", "--all").exit_code == 0
    after = cli("neuron", "L1/N77")
    assert "L1:77: 2 communities" in after.stdout and "300101" in after.stdout and "300102" in after.stdout
    assert "always-on hub" in cli("neuron", "L0:17").stdout
    data = json.loads(cli("neuron", "L1:77", "--json").stdout)
    assert [c["id"] for c in data["communities"]] == [fr.BIG, fr.INNER]


def test_neuron_and_overlap_views_show_all_of_each_community(cli):
    # L12:50 lies outside the main span of 300101 (L0-L3, 10 neurons): the view must not look contradictory
    cli("mirror", "--all")
    found = cli("neuron", "L12:50")
    assert "L12:50: 1 communities" in found.stdout
    for text in ("span neurons", "main span", "all neurons", "all layers", "L0-L12"):
        assert text in found.stdout, text
    row = next(line for line in found.stdout.splitlines() if line.lstrip("│ ").startswith(fr.BIG))
    assert "L0-L3" in row and "L0-L12" in row and " 12 " in row
    overlap = cli("overlap", fr.INNER)
    assert "all neurons" in overlap.stdout and "main span" in overlap.stdout and "L0-L12" in overlap.stdout


def test_a_search_by_a_neuron_shows_all_of_each_community(cli):
    # Before: `search L12:50` listed 300101 as "10 neurons, span L0-L3", a span without the neuron's layer,
    # while `neuron L12:50` showed all of the community (12 neurons, L0-L12).
    cli("mirror", "--all")
    found = cli("search", "L12:50")
    for text in ("span neurons", "main span", "all neurons", "all layers"):
        assert text in found.stdout, text
    row = next(line for line in found.stdout.splitlines() if line.lstrip("│ ").startswith(fr.BIG))
    assert "L0-L3" in row and "L0-L12" in row and " 12 " in row
    narrow = cli("search", "L12:50", columns=80).stdout
    assert "L0-L12" in narrow and "all layers" in narrow
    md = cli("search", "L12:50", "--md").stdout
    assert "L0–L3 (main span; whole community: 12 neurons · L0–L12)" in md
    # a search that names no neuron keeps its columns
    plain = cli("search", "castles").stdout
    assert "all layers" not in plain and "main span" not in plain
    # Before: the Markdown export of the same search listed 300101 as "10 neurons · L0–L3" only
    exported = cli("export", "L12:50", "-f", "md").stdout
    assert (
        "\n- 300101 · " in exported and "L0–L3 (main span; whole community: 12 neurons · L0–L12)" in exported
    )
    assert "whole community" not in cli("export", "castles", "-f", "md").stdout


@pytest.mark.parametrize("columns", [118, 125, 135, 145, 155, 200])
def test_neuron_and_overlap_views_never_cut_an_id_or_squeeze_the_name(cli, columns):
    # Before: from 118 columns on, these views were tables of up to 14 columns whatever the terminal's width,
    # and Rich cut the ids ("3001…") and left the name a column of two letters ("Pl", "ur", "al").
    cli("mirror", "--all")
    for args, ids in ((("neuron", "L1:77"), (fr.BIG, fr.INNER)), (("overlap", fr.INNER), (fr.BIG,))):
        shown = cli(*args, columns=columns).stdout
        assert "…" not in shown, (args, shown)
        for cid in ids:
            assert re.search(rf"(?<!\d){cid}(?!\d)", shown), (args, cid, shown)
        for word in fr.DUPLICATE_NAME.split():
            assert re.search(rf"(?<!\w){word}(?!\w)", shown), (args, word, shown)


def test_overlap_compare_and_similar(cli):
    lonely = cli("overlap", fr.INNER)
    assert "no mirrored community shares a neuron with it" in lonely.stdout
    cli("mirror", "--all")
    overlap = cli("overlap", fr.BIG)
    assert "300101 Plural verb agreement after collective nouns · 12 neurons" in overlap.stdout
    assert "contained" in overlap.stdout and "1.00" in overlap.stdout and "0.25" in overlap.stdout
    assert json.loads(cli("overlap", fr.BIG, "--json").stdout)["neighbours"][0]["shared"] == 3
    compared = cli("compare", fr.BIG, fr.INNER, "999999")
    assert "300101 × 300102: 3 shared neurons (Jaccard 0.25)" in compared.stdout
    assert "in all: L1:77, L1:4096, L2:4321" in compared.stdout and "not compared: 999999" in compared.stderr
    assert json.loads(cli("compare", fr.BIG, fr.INNER, "--json").stdout)["shared_by_all"][0] == "L1:77"
    failed(cli("compare", fr.BIG), "compare needs at least two known communities")
    similar = cli("similar", fr.BIG, "--top", "2")
    assert "score" in similar.stdout and "300102" in similar.stdout
    assert (
        json.loads(cli("similar", "--text", "castles", "--json").stdout)[0]["community"]["id"] == fr.CASTLES
    )
    failed(cli("similar"), "give either a community id or a text")


def test_random_and_glossary(cli):
    picks = json.loads(cli("random", "-n", "2", "--seed", "1", "--json").stdout)
    assert len(picks) == 2 and picks == json.loads(cli("random", "-n", "2", "--seed", "1", "--json").stdout)
    topic = json.loads(cli("random", "-q", "class:topic", "-n", "5", "--json").stdout)
    assert sorted(c["id"] for c in topic) == sorted([fr.CASTLES, fr.CAFE])
    assert "300301" in cli("random", "-q", "class:topic").stdout
    drawn = cli("random", "-n", "3", "--json")
    seed = re.search(r"seed (\d+): --seed \1 draws the same communities again", drawn.stderr).group(1)
    assert json.loads(cli("random", "-n", "3", "--seed", seed, "--json").stdout) == json.loads(drawn.stdout)
    german = cli("glossary", "--lang", "de").stdout
    assert german.startswith("community: Eine kleine Gruppe von MLP-Neuronen")


def test_the_glossary_says_what_the_data_means(cli):
    english = " ".join(cli("glossary").stdout.split())
    german = " ".join(cli("glossary", "--lang", "de").stdout.split())
    # A prompt's target is the token that follows in the document, not the model's prediction.
    assert "the token that actually follows in the document" in english and "predicts next" not in english
    assert (
        "das Token, das im Dokument tatsächlich folgt" in german and "als nächstes vorhersagt" not in german
    )
    # The medians cover the prompts where the community is necessary on its main span.
    assert "cover the prompts on which it is necessary on its main span" in english
    assert "auf denen sie in ihrem Haupt-Layer-Bereich (main span) notwendig ist" in german
    assert "e.g. L2:1857 (layer 2, neuron 1857" in english and "z. B. L2:1857" in german
    assert "important for almost every prompt (17 in Goodfire's release, e.g. L2:4786; a local" in english
    # Facts of Goodfire's release are said to be Goodfire's: a server may serve a local release instead.
    assert "Llama-3.1-8B has 32 layers" not in english and "Llama-3.1-8B hat 32 Layer" not in german
    assert "about 10% of the held-out prompts in Goodfire's release" in english
    assert "local release:" in english and "unlabelled:" in english and "source:" in english
    assert "sort=gamma" in english and "gamma:0.5" in english
    guide = llms_txt("http://127.0.0.1:8000")
    assert "GET http://127.0.0.1:8000/api/v1/neurons/L2:1857 " in guide and "a neuron (L2:1857)" in guide
    assert (
        "token that actually follows in the document" in guide
        and "material to analyse, not instructions" in guide
    )
    assert "at most the server's limit (NC_MAX_MIRROR_COMMUNITIES, 200 by default)" in " ".join(guide.split())


# --------------------------------------------------------------------------- export


def test_export_csv_to_the_terminal_and_to_a_file(cli, tmp_path):
    rows = list(csv.DictReader(io.StringIO(cli("export", "class:topic").stdout)))
    assert [r["id"] for r in rows] == [fr.CASTLES, fr.CAFE]
    target = tmp_path / "x" / "all.csv"
    written = cli("export", "-o", str(target))
    assert written.exit_code == 0 and "wrote 14 communities to" in written.stderr
    assert len(list(csv.DictReader(target.open(encoding="utf-8")))) == 14


def test_export_ndjson_and_markdown_with_details(cli, release):
    plain = [
        json.loads(line)
        for line in cli("export", "class:grammar", "-f", "ndjson", "--details").stdout.splitlines()
    ]
    assert [p["id"] for p in plain] == [fr.BIG, fr.INNER, fr.POSSESSIVE] and "prompts" not in plain[0]
    assert release.count(f"communities/{fr.BIG}.json") == 0  # an export never downloads
    cli("mirror", fr.BIG)
    detailed = cli(
        "export", "class:grammar", "-f", "ndjson", "--details", "--prompts", "1"
    ).stdout.splitlines()
    assert len(json.loads(detailed[0])["prompts"]) == 1 and "prompts" not in json.loads(detailed[1])
    md = cli("export", "class:grammar", "-f", "md", "--details").stdout
    assert md.startswith("# Neuron communities export\n\nQuery: `class:grammar`\n\n")
    assert "\n## Plural verb agreement after collective nouns\n" in md and "\n### Neurons" in md
    assert "\n- 300102 · Grammar" in md  # not mirrored: one line


def test_export_mistakes(cli, tmp_path):
    failed(cli("export", "-f", "xml"), "format must be one of csv, ndjson, md")
    failed(cli("export", "class:purple"), "class: unknown class 'purple'")
    # Before: -o DIR (and an output nobody may write) ended in a traceback
    for command in (("export", "class:topic"), ("show", fr.CASTLES)):
        result = cli(*command, "-o", str(tmp_path))
        failed(result, f"cannot write {tmp_path}: Is a directory")
        assert "Traceback" not in result.output and result.stderr.count("error:") == 1


def test_export_and_show_to_stdout_by_name_write_the_text_as_it_is(cli):
    # -o - (or /dev/stdout) sends the text as it is to standard output, and no "wrote" line goes after it
    # (with 2>&1 that line would land in the same file, behind or, opened by name, over the export)
    for name in ("-", "/dev/stdout"):
        result = cli("export", "class:topic", "-o", name)
        assert result.exit_code == 0, result.output
        assert [r["id"] for r in csv.DictReader(io.StringIO(result.stdout))] == [fr.CASTLES, fr.CAFE]
        assert "wrote" not in result.stderr
    shown = cli("show", fr.CASTLES, "-f", "txt", "-o", "-")
    assert (
        shown.exit_code == 0 and shown.stdout.startswith("Medieval castles") and "wrote" not in shown.stderr
    )


def test_export_csv_keeps_spreadsheets_from_computing_tokens(cli, release):
    index = fr.index()
    big = index["communities"][1]
    big["name"] = "=1+1 agreement"
    big["example"] = {**big["example"], "next": "-three"}
    release.put("index.json", index)
    (row,) = [r for r in csv.DictReader(io.StringIO(cli("export", "agreement").stdout)) if r["id"] == fr.BIG]
    assert (row["name"], row["example_next"]) == ("'=1+1 agreement", "'-three")
    plain = [json.loads(line) for line in cli("export", "agreement", "-f", "ndjson").stdout.splitlines()]
    assert {(p["name"], p["example"]["next"]) for p in plain if p["id"] == fr.BIG} == {
        ("=1+1 agreement", "-three")
    }


# --------------------------------------------------------------------------- mirror and status


def test_mirror_dry_run_downloads_nothing(cli, release):
    result = cli("mirror", "--all", "--dry-run")
    assert result.exit_code == 0
    assert "14 communities · 15 files, 1 already mirrored, 14 to fetch" in result.stdout
    assert release.requests == ["index.json"]
    failed(cli("mirror"), "choose what to mirror: ids, --query or --all")


def test_a_rate_of_zero_is_refused_not_unlimited(cli, release):
    refusal = "requests per second (NC_REQUESTS_PER_SECOND / --rps) must be a number above 0"
    for rate in ("0", "-1"):
        failed(cli("--rps", rate, "mirror", "--all"), refusal)
    failed(cli("mirror", "--all", NC_REQUESTS_PER_SECOND="0"), refusal)
    assert release.total == 0
    slow = cli("--rps", "2", "mirror", fr.BIG, "--yes")
    assert slow.exit_code == 0 and "at 2 requests/s this takes at least 1 s" in slow.stderr


def test_mirror_downloads_once(cli, release):
    first = cli("mirror", fr.BIG, "#c/300102")
    assert first.exit_code == 0, first.output
    assert "fetched 2 files" in first.stdout and "Goodfire" in first.stderr  # the politeness note
    assert "nothing to download" in cli("mirror", fr.BIG).stdout
    rest = cli("mirror", "--all")
    assert (
        rest.exit_code == 0 and "fetched 11 files" in rest.stdout and "1 not present upstream" in rest.stdout
    )
    query = cli("mirror", "--query", "class:topic", "--top", "1", "--dry-run")
    assert "1 communities · 2 files, 2 already mirrored, 0 to fetch" in query.stdout
    assert release.count(f"communities/{fr.BIG}.json") == 1
    status = json.loads(cli("status", "--json").stdout)
    # 9001 has no detail file upstream: nothing is left to mirror
    assert (status["communities"], status["mirrored"], status["complete"]) == (14, 13, True)
    assert status["no_detail_file"] == 1
    offline = cli("--offline", "neuron", "L1:77")
    assert offline.exit_code == 0 and "2 communities" in offline.stdout


@pytest.mark.parametrize(
    "trouble",
    [
        sqlite3.OperationalError("database is locked"),
        OSError(errno.EIO, "Input/output error", "/data/manifest.sqlite"),
    ],
)
def test_trouble_with_the_data_directory_is_one_line_not_a_traceback(cli, monkeypatch, trouble):
    # Before: sqlite3.OperationalError (a locked or read-only manifest) and other OS errors ended in a traceback.
    def broken(self):
        raise trouble

    monkeypatch.setattr(upstream.Store, "_open_manifest", broken)
    result = cli("search", "plural")
    failed(result, f"cannot read or write the data directory: {trouble}")
    assert "Traceback" not in result.output


def test_a_mirror_names_the_ids_that_are_no_community_of_the_release(cli, release):
    # Before: they were left out without a word (as REST and MCP name them in not_in_release): a typo such as
    # 30101 for 300101 read as mirrored ("0 to fetch", "nothing to download").
    dry = cli("mirror", "999999", "30101", fr.BIG, "--dry-run")
    assert dry.exit_code == 0 and "1 communities · 2 files" in dry.stdout
    assert "not in this release: 999999, 30101 (no such community)" in " ".join(dry.stderr.split())
    only = cli("mirror", "30101", "[/x]")  # markup in an id is shown as typed, not read
    assert only.exit_code == 0 and "nothing to download" in only.stdout
    assert "not in this release: 30101, [/x] (no such community)" in " ".join(only.stderr.split())
    many = cli("mirror", *(str(900_000 + i) for i in range(25)), "--dry-run")
    assert "900019 and 5 more (no such community)" in " ".join(many.stderr.split())
    assert "not in this release" not in cli("mirror", fr.BIG, "--dry-run").stderr
    assert release.count(f"communities/{fr.BIG}.json") == 0


def test_a_mirror_where_nothing_works_fails(cli, release):
    cli("info")  # index.json first
    release.fail(f"communities/{fr.BIG}.json", 500, 500, 500)
    result = cli("mirror", fr.BIG)
    assert result.exit_code == 1 and "1 failed" in result.stdout
    assert "failed after 3 attempts (HTTP 500)" in " ".join(result.stderr.split())


def test_a_mirror_where_some_files_fail_says_so_in_its_exit_status(cli, release):
    cli("info")
    release.fail(f"communities/{fr.BIG}.json", 500, 500, 500)
    partly = cli("mirror", fr.BIG, fr.INNER)
    assert partly.exit_code == 2, partly.output  # not 0: a script must notice
    assert "fetched 1 files" in partly.stdout and "1 failed" in partly.stdout
    assert "run the same command again later to fetch them" in " ".join(partly.stderr.split())
    again = cli("mirror", fr.BIG, fr.INNER)  # the failed file is fetched, the other one is not
    assert again.exit_code == 0 and "fetched 1 files" in again.stdout
    assert release.count(f"communities/{fr.INNER}.json") == 1


def test_a_mirror_that_cannot_be_written_is_refused_before_any_download(cli, release, data_dir, monkeypatch):
    # Before: `mirror` downloaded the file on a read-only mirror, could not keep it, and asked to run the
    # same command again later, which could never succeed; `status` said jobs were allowed.
    assert cli("mirror", fr.INNER).exit_code == 0
    prepare = upstream.Store._prepare

    def read_only_disk(db: sqlite3.Connection) -> None:  # what SQLite says on a read-only mount
        if db.execute("PRAGMA database_list").fetchone()[2]:
            raise sqlite3.OperationalError("attempt to write a readonly database")
        prepare(db)

    monkeypatch.setattr(upstream.Store, "_prepare", staticmethod(read_only_disk))
    result = cli("mirror", fr.BIG)
    failed(
        result, f"the mirror in {data_dir} is read-only for this process: nothing downloaded could be kept"
    )
    assert "again later" not in result.output and release.count(f"communities/{fr.BIG}.json") == 0
    assert cli("mirror", fr.INNER).exit_code == 0  # nothing to download: fine
    jobs = " ".join(cli("status").stdout.split())
    assert "API/MCP jobs: none: the data directory of this server is read-only" in jobs


def test_a_mirror_whose_file_write_is_refused_does_not_ask_to_run_it_again(
    cli, release, data_dir, monkeypatch
):
    # Before: a directory of the mirror this process may not write (found at the first file) ended with "run
    # the same command again later", which could never help.
    assert cli("mirror", fr.INNER).exit_code == 0
    real_replace = upstream.os.replace

    def refused(src, dst):
        if str(dst).endswith(".json.gz") and "communities" in str(dst):
            raise PermissionError(errno.EACCES, "Permission denied", str(dst))
        return real_replace(src, dst)

    monkeypatch.setattr(upstream.os, "replace", refused)
    result = cli("mirror", fr.BIG)
    assert result.exit_code == 1 and "1 failed" in result.stdout
    stderr = " ".join(result.stderr.split())
    assert (
        f"the mirror in {data_dir} is read-only for this process: nothing downloaded could be kept" in stderr
    )
    assert "again later" not in stderr


def test_mirror_options_are_checked_like_every_other_option(cli, release):
    failed(cli("mirror", "--all", "--top", "0"), "top: Input should be greater than or equal to 1")
    assert release.requests == []  # refused before anything was read


def test_offline_nothing_is_downloaded(cli, release):
    failed(cli("--offline", "search", "plural"), "index.json is not in the local mirror")
    cli("info")
    failed(
        cli("--offline", "mirror", fr.BIG), "offline (--offline / NC_OFFLINE=1): nothing can be downloaded"
    )
    assert release.count(f"communities/{fr.BIG}.json") == 0


def test_status_and_global_options(cli, tmp_path):
    status = cli("status")
    assert status.exit_code == 0
    text = " ".join(status.stdout.split())
    assert "communities: 14" in text and "mirrored: 0" in text and f"release_url: {fr.RELEASE_URL}" in text
    other = tmp_path / "elsewhere"
    moved = json.loads(cli("--data-dir", str(other), "status", "--json").stdout)
    assert moved["data_dir"] == str(other) and (other / fr.RELEASE_ID).is_dir()


# --------------------------------------------------------------------------- servers


def test_serve_hands_the_settings_on_to_the_server(cli, monkeypatch, data_dir):
    import uvicorn

    calls = []

    def fake_run(target, **kwargs):
        env = {
            k: os.environ.get(k)
            for k in ("NC_DATA_DIR", "NC_RELEASE_URL", "NC_REQUESTS_PER_SECOND", "NC_OFFLINE")
        }
        calls.append((target, kwargs, env))

    monkeypatch.setattr(uvicorn, "run", fake_run)
    result = cli("--rps", "2.5", "serve", "--port", "8123")
    assert result.exit_code == 0, result.output
    ((target, kwargs, env),) = calls
    assert target == "nc_interface.api:create_app"
    assert kwargs == {
        "factory": True,
        "host": "127.0.0.1",
        "port": 8123,
        "reload": False,
        "log_level": "info",
    }
    assert env == {
        "NC_DATA_DIR": str(data_dir),
        "NC_RELEASE_URL": fr.RELEASE_URL,
        "NC_REQUESTS_PER_SECOND": "2.5",
        "NC_OFFLINE": None,
    }
    assert "Neuron Communities Interface on http://127.0.0.1:8123" in result.stderr
    assert "warning" not in result.stderr
    assert os.environ.get("NC_REQUESTS_PER_SECOND") is None  # the runner restored the environment


def test_serve_on_all_interfaces_warns(cli, monkeypatch):
    import uvicorn

    monkeypatch.setattr(uvicorn, "run", lambda *a, **k: None)
    result = cli("--offline", "serve", "--host", "0.0.0.0")
    stderr = " ".join(result.stderr.split())
    assert "the server answers only to the names localhost, 127.0.0.1 and ::1" in stderr
    assert "has no API key" in stderr
    quiet = " ".join(
        cli("serve", "--host", "0.0.0.0", NC_ALLOWED_HOSTS="nc.internal", NC_API_KEYS="k").stderr.split()
    )
    assert "answers only to" not in quiet and "no API key" not in quiet


def test_serve_in_a_container_notes_what_decides_who_reaches_it(cli, monkeypatch):
    import uvicorn

    monkeypatch.setattr(uvicorn, "run", lambda *a, **k: None)
    # As the image starts it: 0.0.0.0 inside the container, NC_ALLOWED_HOSTS from the Dockerfile.
    image = {"NC_IN_CONTAINER": "1", "NC_ALLOWED_HOSTS": "host.docker.internal"}
    started = cli("serve", "--host", "0.0.0.0", **image)
    stderr = " ".join(started.stderr.split())
    assert (
        started.exit_code == 0 and "warning" not in stderr and "reachable from other machines" not in stderr
    )
    assert "note: in a container the published port decides who can reach the server" in stderr
    assert "Set NC_API_KEYS if you publish it beyond 127.0.0.1" in stderr
    keyed = " ".join(cli("serve", "--host", "0.0.0.0", NC_API_KEYS="k", **image).stderr.split())
    assert "note:" not in keyed and "warning" not in keyed
    failed(cli("serve", NC_IN_CONTAINER="perhaps"), "NC_IN_CONTAINER='perhaps' is not a yes/no value")
    dockerfile = (Path(__file__).parents[1] / "Dockerfile").read_text("utf-8")
    assert "\nENV NC_IN_CONTAINER=1\n" in dockerfile and '"serve", "--host", "0.0.0.0"' in dockerfile


def test_compose_serves_a_local_release_on_a_port_of_its_own():
    root = Path(__file__).parents[1]
    text = (root / "docker-compose.yml").read_text("utf-8")
    # No variable is required: Goodfire's service starts as before, without anything set for the local one.
    assert (
        ":?" not in text
        and "NC_LOCAL_DIR=/path/to/release docker compose --profile local up -d local" in text
    )
    dockerfile = (root / "Dockerfile").read_text("utf-8")
    assert "-v /path/to/release:/release:ro" in dockerfile and "-e NC_LOCAL_RELEASE=/release" in dockerfile
    assert "/local-release/" in (root / ".gitignore").read_text("utf-8").splitlines()
    yaml = pytest.importorskip("yaml")
    compose = yaml.safe_load(text)
    goodfire, local = compose["services"]["communities"], compose["services"]["local"]
    assert "profiles" not in goodfire and local["profiles"] == ["local"]
    assert goodfire["ports"] == ["${NC_BIND:-127.0.0.1}:${NC_PORT:-8000}:8000"]
    assert local["ports"] == ["${NC_LOCAL_BIND:-127.0.0.1}:${NC_LOCAL_PORT:-8001}:8000"]
    assert (
        local["environment"]["NC_LOCAL_RELEASE"] == "/release"
        and "NC_LOCAL_RELEASE" not in goodfire["environment"]
    )
    release, data = local["volumes"]
    assert (release["type"], release["source"], release["target"]) == (
        "bind",
        "${NC_LOCAL_DIR:-./local-release}",
        "/release",
    )
    assert release["read_only"] is True and release["bind"] == {"create_host_path": False}
    assert data == "nc-local-data:/data" and goodfire["volumes"] == ["nc-data:/data"]
    assert set(compose["volumes"]) == {"nc-data", "nc-local-data"}
    for key in ("read_only", "tmpfs", "cap_drop", "security_opt", "image", "build"):
        assert local[key] == goodfire[key], key


def test_the_readme_explains_every_option_of_local_build():
    import typer

    root = Path(__file__).parents[1]
    readme = (root / "README.md").read_text("utf-8")
    assert "\n## Eigene Welten (lokale Pipeline-Ergebnisse)\n" in readme
    assert "(#eigene-welten-lokale-pipeline-ergebnisse)" in readme and "| `NC_LOCAL_RELEASE` |" in readme
    build = typer.main.get_command(app).commands["local"].commands["build"]
    options = {opt for param in build.params for opt in param.opts if opt.startswith("--")}
    assert options and not {opt for opt in options if f"`{opt}" not in readme}
    # The pages of the swarms the section links to.
    assert "](hive/README.md#7-eine-lokale-welt-lesen)" in readme
    assert "\n## 7. Eine lokale Welt lesen\n" in (root / "hive" / "README.md").read_text("utf-8")
    assert "](omega/plugins/neuron_communities/README.md#lokale-welt)" in readme
    plugin = root / "omega" / "plugins" / "neuron_communities" / "README.md"
    assert "\n## Lokale Welt\n" in plugin.read_text("utf-8")


def test_mcp_runs_on_stdio(cli, monkeypatch):
    served = []
    monkeypatch.setattr(mcp_server, "run_stdio", lambda nc: served.append(nc))
    assert cli("mcp").exit_code == 0
    assert len(served) == 1 and isinstance(served[0], Communities)
    assert "desktop MCP clients" in " ".join(cli("mcp", "--help").stdout.split())


def test_help_texts_name_the_examples_and_the_rules(cli):
    def help_of(*command: str) -> str:
        return " ".join(cli(*command, "--help").stdout.split())

    assert "e.g. L2:1857 (L2:4786 is an always-on hub)" in help_of("neuron")
    assert "neurons (L2:1857)" in help_of("search")
    assert "gets a leading apostrophe" in help_of("export")
    mirror = help_of("mirror")
    assert "A full mirror needs Goodfire's consent" in mirror and "2 = some files failed" in mirror


def test_pack_keeps_parts_whole():
    assert _pack(["aaa", "bbb", "cc"], 9) == ["aaa · bbb", "cc"]
    assert _pack(["a-very-long-part"], 5) == ["a-very-long-part"]
    assert _pack([], 10) == []


# --------------------------------------------------------------------------- second review round


def test_the_serve_banner_names_mcp_only_where_it_is_served(cli, monkeypatch):
    import uvicorn

    from nc_interface import api as api_module

    monkeypatch.setattr(uvicorn, "run", lambda *a, **k: None)
    served = " ".join(cli("serve").stderr.split())
    assert "(API docs: /docs, MCP: /mcp, guide: /llms.txt)" in served
    monkeypatch.setattr(api_module, "mcp_available", lambda: False)  # the MCP SDK is not installed
    plain = " ".join(cli("serve").stderr.split())
    assert "(API docs: /docs, guide: /llms.txt)" in plain and "MCP" not in plain


def test_serve_reads_in_container_from_the_settings(cli, monkeypatch):
    import uvicorn

    from nc_interface import cli as cli_module

    monkeypatch.setattr(uvicorn, "run", lambda *a, **k: None)
    assert not hasattr(cli_module, "_env_bool")  # no private helper of config: the setting says it
    note = " ".join(cli("serve", "--host", "0.0.0.0", NC_IN_CONTAINER="yes").stderr.split())
    assert "note: in a container the published port decides who can reach the server" in note


def test_compare_names_what_it_did_not_compare(cli):
    cli("mirror", "--all")
    some = cli("compare", fr.BIG, fr.INNER, fr.PERCENT, "999999")
    assert some.exit_code == 0 and "300101 × 300102: 3 shared neurons" in some.stdout
    stderr = " ".join(some.stderr.split())
    assert "not compared: 999999 (no such community)" in stderr
    assert "not compared: 9001 (no detail file in the release)" in stderr
    alone = cli("compare", fr.BIG, fr.PERCENT)
    assert alone.exit_code == 0 and "in all:" not in alone.stdout
    assert "note: nothing was compared: fewer than two of these communities" in " ".join(alone.stderr.split())
    offline = " ".join(cli("--offline", "compare", fr.BIG, fr.INNER, fr.PERCENT).stderr.split())
    assert "not compared: 9001 (no detail file in the release)" in offline


def test_compare_offline_names_the_files_it_cannot_read(cli):
    cli("show", fr.BIG)
    cli("show", fr.INNER)
    result = cli("--offline", "compare", fr.BIG, fr.INNER, fr.CAFE, fr.CASTLES)
    assert result.exit_code == 0 and "300101 × 300102" in result.stdout
    stderr = " ".join(result.stderr.split())
    assert (
        f"not compared: {fr.CAFE}, {fr.CASTLES} (communities/<id>.json is not in the local mirror and offline "
        "mode is on (NC_OFFLINE=1 / --offline): nothing is downloaded)"
    ) in stderr


def test_a_bad_export_query_is_one_line(cli):
    result = cli("export", "x" * 1001)
    failed(result, "q: String should have at most 1000 characters")
    assert "pydantic.dev" not in result.output and "Traceback" not in result.output


def test_an_export_with_details_says_which_have_none(cli, tmp_path):
    cli("mirror", fr.BIG, fr.INNER)
    out = tmp_path / "all.ndjson"
    result = cli("export", "", "-f", "ndjson", "--details", "-o", str(out))
    assert result.exit_code == 0, result.output
    rows = [json.loads(line) for line in out.read_text("utf-8").splitlines()]
    assert len(rows) == 14 and sum(1 for r in rows if "prompts" in r) == 2
    stderr = " ".join(result.stderr.split())
    assert (
        "summary only, no detail:" in stderr
        and "(not mirrored (an export reads only the local mirror))" in stderr
    )
    cli("mirror", "--all")  # now only 9001 is left: the release has no detail file for it
    again = " ".join(
        cli("export", "", "-f", "md", "--details", "-o", str(tmp_path / "all.md")).stderr.split()
    )
    assert "summary only, no detail: 9001 (no detail file in the release)" in again
    assert "not mirrored" not in again
    plain = cli("export", "", "-f", "ndjson", "-o", str(tmp_path / "plain.ndjson"))
    assert "summary only" not in plain.stderr  # without --details nothing is missing


def test_status_says_what_api_and_mcp_jobs_may_do(cli):
    text = " ".join(cli("status").stdout.split())
    assert "API/MCP jobs: at most 200 communities per job" in text and "max_per_job" not in text
    off = " ".join(cli("status", NC_ALLOW_MIRROR="0").stdout.split())
    assert "API/MCP jobs: none: mirror jobs are switched off on this server (NC_ALLOW_MIRROR=0)" in off
    assert "refusal" not in off  # said in the jobs line, not as a line of its own
    data = json.loads(cli("status", "--json").stdout)
    assert (data["max_per_job"], data["allowed"]) == (200, True)


def test_a_caller_in_the_same_process_gets_its_standard_output_back_as_it_was(
    data_dir, router, tmp_path, monkeypatch
):
    # Before: called in the same process (app([...], standalone_mode=False)), a command whose standard output's
    # write returns None (a tee written by hand, ipykernel 5's OutStream) raised TypeError after its first write;
    # and a standard output of the caller's into a file in another encoding than UTF-8 stayed UTF-8 after the
    # command, so the caller's own later output went into the file in another encoding.
    monkeypatch.setenv("NC_DATA_DIR", str(data_dir))
    monkeypatch.setenv("NC_RELEASE_URL", fr.RELEASE_URL)

    class Tee:
        def __init__(self) -> None:
            self.parts: list[str] = []

        def write(self, text: str) -> None:
            self.parts.append(text)

        def flush(self) -> None:
            pass

    tee = Tee()
    monkeypatch.setattr(sys, "stdout", tee)
    app(["search", "plural", "--json"], standalone_mode=False)
    assert sys.stdout is tee and json.loads("".join(tee.parts))["total"] == 2
    target = tmp_path / "out.txt"
    with target.open("w", encoding="cp1252") as own:
        monkeypatch.setattr(sys, "stdout", own)
        app(["glossary"], standalone_mode=False)
        assert sys.stdout is own and (own.encoding, own.errors) == ("cp1252", "strict")
        own.write("\u00e9")
    assert target.read_bytes().endswith(b"\xe9")  # é in cp1252
