"""The page shows the server's notes in German where it knows their wording (web/js/i18n.js serverNote).

serverNote translates a note of the service only when the whole wording matches (the coverage notes, the seed
of a random order, why no community is similar); any other wording stays the server's English sentence.  So a
wording changed on one side only would put English sentences on German pages while every test of each side
still passes.  Here the wordings come from the service's own code, every variant the page translates, and
tests/web_notes.mjs runs them through the page's serverNote.  Skipped where Node is missing.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from nc_interface.search import SORT_KEYS, SearchQuery
from nc_interface.service import Communities, MirrorRequest

from . import fakerelease as fr

WEB = Path(__file__).resolve().parents[1] / "src" / "nc_interface" / "web"
SCRIPT = Path(__file__).with_name("web_notes.mjs")
NODE = shutil.which("node")

needs_node = pytest.mark.skipif(NODE is None, reason="needs Node (it runs the page's own translation)")


def run_notes(notes: list[str], tmp_path: Path, web: Path = WEB) -> subprocess.CompletedProcess[str]:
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
