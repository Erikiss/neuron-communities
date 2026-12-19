"""The page shows the server's notes in German where it knows their wording (web/js/i18n.js serverNote).

serverNote translates a note of the service only when the whole wording matches (the coverage notes, the seed
of a random order, why no community is similar); any other wording stays the server's English sentence.  So a
wording changed on one side only would put English sentences on German pages while every test of each side
still passes.  Here the wordings come from the service's own code, every variant the page translates, and
tests/web_notes.mjs runs them through the page's serverNote.  Skipped where Node is missing or older than
the page's scripts need (tests.conftest.NODE_MINIMUM).
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from nc_interface.search import SORT_KEYS, SearchQuery
from nc_interface.service import Communities, MirrorRequest

from . import fakerelease as fr
from .conftest import node_problem, serve
from .test_api import _read_only_mount

WEB = Path(__file__).resolve().parents[1] / "src" / "nc_interface" / "web"
SCRIPT = Path(__file__).with_name("web_notes.mjs")
NODE = shutil.which("node")
NODE_PROBLEM = node_problem(NODE)

needs_node = pytest.mark.skipif(
    NODE_PROBLEM is not None, reason=f"{NODE_PROBLEM} (it runs the page's own translation)"
)


def run_notes(
    notes: list[str] | dict[str, list[str]], tmp_path: Path, web: Path = WEB
) -> subprocess.CompletedProcess[str]:
    """Run tests/web_notes.mjs on ``notes``: a list of notes, or {"notes": [...], "reasons": [...]}."""
    path = tmp_path / "notes.json"
    path.write_text(json.dumps(notes, ensure_ascii=False), "utf-8")
    return subprocess.run(
        [NODE or "node", "--no-warnings", str(SCRIPT), str(path), str(web)],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )


def coverage_notes(nc: Communities) -> list[str]:
    """Every coverage note: each answer that reads the detail files, in Goodfire's and in a local release's
    wording, with no detail file, one, many (written 1,234) and some the release does not publish."""
    nc.mirror(MirrorRequest(ids=[fr.BIG, fr.PERCENT]))  # 9001 has no detail file in the release
    said = [
        *nc.search(SearchQuery(q="L1:77")).notes,
        *nc.search(SearchQuery(q="plural in:prompts")).notes,
        nc.neuron("L1:77").note,
        nc.overlap(fr.BIG).note,
    ]
    assert all(said) and all("(1 more have no detail file in the release)" in note for note in said), said
    # The answers name themselves ("neuron look-ups cover"); every wording is made by the service's own method.
    answers = sorted({note.split(" only the ", 1)[0] for note in said})
    assert len(answers) == 4, said
    made = [
        Communities._coverage_note(SimpleNamespace(is_local=local), indexed, total, what, absent)  # type: ignore[arg-type]
        for local in (False, True)
        for what in answers
        for indexed, total, absent in ((0, 14, 0), (1, 14, 0), (2, 14, 1), (1234, 5678, 0), (1, 1941, 25))
    ]
    return said + made


class _Similarity:
    """Words of community 7 (and of the text asked about) that no other community shares."""

    vectors = {"7": {"word": 1.0}}

    def query(self, text: str) -> dict[str, float]:
        return {"word": 1.0}

    def rank(self, vec: dict[str, float], skip: str | None) -> list[tuple[str, float]]:
        return []


def similar_notes(nc: Communities) -> list[str]:
    """Why nothing is similar: the three reasons, in a labelled release and in an unlabelled one."""
    hits, said = nc.similar_with_note(text="zzyzx qwertz")
    assert hits == [] and said
    notes = [said]
    for labelled in (True, False):
        service = SimpleNamespace(
            _similarity=_Similarity,
            resolve=str,
            catalog=[SimpleNamespace(name="A label" if labelled else "")],
            _with_flag=lambda c: c,
        )
        for ref, text in (("8", None), ("7", None), (None, "some words")):
            hits, note = Communities.similar_with_note(service, ref, text=text)  # type: ignore[arg-type]
            assert hits == [] and note
            notes.append(note)
    return notes


def seed_notes(nc: Communities) -> list[str]:
    notes = [n for n in nc.search(SearchQuery(q="sort:random")).notes if "seed" in n]
    assert len(notes) == 1, notes
    # a seed next to another order: the note names that order, whichever it is
    for order in (key for key in SORT_KEYS if key != "random"):
        other = [n for n in nc.search(SearchQuery(q=f"seed:5 sort:{order}")).notes if "seed" in n]
        assert len(other) == 1, (order, other)
        notes += other
    return notes


@needs_node
def test_the_page_says_every_note_of_the_server_in_german(nc, tmp_path):
    notes = list(dict.fromkeys(coverage_notes(nc) + similar_notes(nc) + seed_notes(nc)))
    run = run_notes(notes, tmp_path)
    assert run.returncode == 0 and "server note check ok" in run.stdout, run.stdout + run.stderr


def reason_texts(nc: Communities, settings, monkeypatch) -> list[str]:
    """Why the server downloads nothing, as the page gets it: the detail of a not_mirrored error (409, for a
    community whose detail file is not mirrored) and the refusal of mirror jobs (GET api/v1/mirror), on a
    server that is offline, one whose downloads are switched off and one whose data directory is read-only,
    and the refusal of a server whose mirror jobs may cover no community."""
    assert len(nc.catalog) > 1  # the index is kept: the servers below may not download it
    nc.close()
    with Communities(settings.with_overrides(max_mirror_communities=0)) as service, serve(service) as c:
        mirror = c.get("/api/v1/mirror").json()  # a server whose jobs may cover no community runs none
        assert mirror["allowed"] is False and mirror["max_per_job"] == 0, mirror
        said = [mirror["refusal"]]
    for case in ({"offline": True}, {"allow_remote_fetch": False, "allow_mirror": False}, "read-only"):
        if case == "read-only":
            _read_only_mount(settings.data_dir, monkeypatch, "simulated")
        changes = case if isinstance(case, dict) else {}
        with Communities(settings.with_overrides(**changes)) as service, serve(service) as c:
            answer = c.get(f"/api/v1/communities/{fr.CASTLES}")
            assert answer.status_code == 409 and answer.json()["error"] == "not_mirrored", answer.text
            mirror = c.get("/api/v1/mirror").json()
            assert mirror["allowed"] is False, mirror
            said += [answer.json()["detail"], mirror["refusal"]]
    assert len(set(said)) == 7, said
    return said


@needs_node
def test_the_page_says_every_reason_for_downloading_nothing_in_german(nc, settings, monkeypatch, tmp_path):
    # The page translates these wordings whole (js/i18n.js serverReason); changed here only, they would show in
    # English on German pages, and the cause (a setting the operator changes) half translated or not at all.
    run = run_notes({"reasons": reason_texts(nc, settings, monkeypatch)}, tmp_path)
    assert run.returncode == 0 and "server note check ok: 7 notes" in run.stdout, run.stdout + run.stderr


@needs_node
def test_a_reason_the_page_does_not_know_fails_the_check(tmp_path):
    run = run_notes(
        {"reasons": ["communities/1.json is not in the local mirror and the moon is full"]}, tmp_path
    )
    assert run.returncode == 1 and "not translated" in run.stdout, run.stdout + run.stderr


def test_the_page_shows_its_own_words_for_a_hub_note(nc):
    # The note of a hub that no community holds is the one the page never translates: it shows its own notice
    # for always_on and leaves the note out (web/js/neuron.js); so a hub note comes only with always_on and no
    # communities.
    nc.mirror(MirrorRequest(ids=[fr.BIG]))  # the hubs are listed in every detail file
    layer, index = fr.HUBS[0]
    report = nc.neuron(f"L{layer}:{index}")
    assert report.always_on and report.communities == []
    assert report.note and report.note.startswith(f"L{layer}:{index} is an always-on hub neuron")


@needs_node
@pytest.mark.parametrize(
    ("note", "expected"),
    [
        ("neuron look-ups cover all communities now", "not translated"),  # a wording the page does not know
        ("random order, seed 12; add seed:12 to the query to page through or repeat this order", None),
    ],
)
def test_a_wording_the_page_does_not_know_fails_the_check(tmp_path, note, expected):
    run = run_notes([note], tmp_path)
    if expected is None:
        assert run.returncode == 0, run.stdout + run.stderr
    else:
        assert run.returncode == 1 and expected in run.stdout, run.stdout + run.stderr


#: A stand-in for js/i18n.js whose German text of every note is the one a test gives.
FAKE_I18N = """let lang = 'en';
export function setLang(next) { lang = next; }
export function serverNote(text) { return lang === 'de' ? GERMAN : text; }
"""


@needs_node
@pytest.mark.parametrize(
    ("german", "expected"),
    [
        ("Zufällige Reihenfolge mit dem Startwert 12.", "server note check ok"),
        # a translation that keeps English words of the note is caught as well as a missing one
        ("Zufällige Reihenfolge, seed 12; add seed:12 to the query to page through.", "in part English"),
        ("Zufällige Reihenfolge.", "leaves out 12"),  # nothing of a note is left out
    ],
)
def test_a_note_translated_in_part_fails_the_check(tmp_path, german, expected):
    web = tmp_path / "web"
    (web / "js").mkdir(parents=True)
    (web / "js" / "i18n.js").write_text(FAKE_I18N.replace("GERMAN", json.dumps(german)), "utf-8")
    run = run_notes(
        ["random order, seed 12; add seed:12 to the query to page through or repeat this order"],
        tmp_path,
        web,
    )
    assert expected in run.stdout and run.returncode == (0 if expected.endswith("ok") else 1), (
        run.stdout + run.stderr
    )


@pytest.mark.skipif(os.name == "nt", reason="the stand-in node is a shell script")
def test_a_node_too_old_for_the_pages_scripts_skips_the_checks_and_says_which(tmp_path):
    # Before: only a missing node skipped them; Node 12 (Ubuntu 22.04's) failed them with a TypeError in i18n.js
    # (Object.hasOwn) or a SyntaxError (??, top-level await), as if the page were broken.
    def node(version: str) -> str:
        path = tmp_path / f"node-{version}"
        path.write_text(f"#!/bin/sh\necho {version}\n", "utf-8")
        path.chmod(0o755)
        return str(path)

    assert node_problem(node("v12.22.9")) == (
        "needs Node 18 or newer (the page's scripts use Object.hasOwn, ?? and top-level await); "
        "this is Node v12.22.9"
    )
    assert "this is Node v16.20.2" in str(node_problem(node("v16.20.2")))
    assert node_problem(node("v18.0.0")) is None and node_problem(node("v22.23.5")) is None
    assert node_problem(None) == "needs Node (it runs the page's own scripts)"
