"""``communities local build``: a synthetic pipeline world (tests/localworld_fixture.py) compiled into a local release.

Nothing here comes from Goodfire or from a real run: the world is written by code, with random numbers.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shlex
import shutil
import sqlite3
import subprocess
import sys
import types
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")

from typer.testing import CliRunner  # noqa: E402

from nc_interface import localworld as lw  # noqa: E402
from nc_interface.catalog import Catalog  # noqa: E402
from nc_interface.cli import app  # noqa: E402
from nc_interface.local import LOCAL_FORMAT, check_release  # noqa: E402
from nc_interface.models import CommunityDetail, CommunitySummary  # noqa: E402

from .localworld_fixture import BOS, D_MLP, GEOMETRY, HUBS, VOCAB, make_world, piece, toy_decode  # noqa: E402

runner = CliRunner()
DETAIL_KEYS = [
    "id", "name", "class", "description", "taxonomy", "n_prompts", "n_neurons", "n_layers", "total", "gamma",
    "curated", "family", "neurons", "always_on", "member_key", "main_span", "n_spans_evaluated", "tests",
    "coverage", "format", "topk", "tokens", "prompts", "build",
]  # fmt: skip
INDEX_KEYS = [
    "id", "name", "class", "gamma", "curated", "n_neurons", "n_layers", "layer_min", "layer_max", "n_prompts",
    "main_span", "suff_med", "nec_med", "total", "example", "gammas",
]  # fmt: skip


@pytest.fixture(scope="module")
def fixture_root(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("lwfx")
    make_world(root)
    return root


@pytest.fixture
def world(fixture_root: Path) -> Path:
    return fixture_root / "world"


@pytest.fixture(autouse=True)
def _no_geometry(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(lw.GEOMETRY_ENV, raising=False)
    monkeypatch.delenv("SOURCE_DATE_EPOCH", raising=False)


def build(world: Path, out: Path, **kw):
    kw.setdefault("name", "fx")
    kw.setdefault("geometry", GEOMETRY)
    kw.setdefault("min_prompts", 1)
    kw.setdefault("gammas", None)
    return lw.build(world, out, **kw)


def load(out: Path) -> tuple[dict, dict[str, dict], dict]:
    index = json.loads((out / "index.json").read_text("utf-8"))
    details = {p.stem: json.loads(p.read_text("utf-8")) for p in sorted((out / "communities").glob("*.json"))}
    manifest = json.loads((out / "local-release.json").read_text("utf-8"))
    return index, details, manifest


def certified_rows(fixture_root: Path) -> dict[str, np.ndarray]:
    with np.load(fixture_root / "world_spanlocal" / "subspan" / "rows_sorted.npz") as z:
        return {k: z[k] for k in z.files}


# --------------------------------------------------------------------------- geometry and inputs


def test_the_pipelines_default_geometry_is_refused_with_a_hint(world, tmp_path):
    with pytest.raises(lw.BuildError) as err:
        lw.build(world, tmp_path / "out", name="fx", min_prompts=1, gammas=None)
    text = str(err.value)
    assert "32x14336" in text and "does not fit this world" in text and "exactly 32" in text
    assert "--geometry" in text and lw.GEOMETRY_ENV in text
    assert not (tmp_path / "out").exists()


def test_geometry_from_the_environment(world, tmp_path, monkeypatch):
    monkeypatch.setenv(lw.GEOMETRY_ENV, GEOMETRY)
    result = lw.build(world, tmp_path / "out", name="fx", min_prompts=1, gammas=None)
    assert result.geometry == (4, 32)


@pytest.mark.parametrize(
    ("spec", "words"),
    [("3x32", "neurons in layer 3"), ("4x33", "exactly 32"), ("5x32", "layer files"), ("4by32", "expected")],
)
def test_wrong_geometries_are_refused(world, tmp_path, spec, words):
    if spec == "5x32":  # a world with layer files says how many layers the model has
        (world / "merged").mkdir(exist_ok=True)
        for layer in range(4):
            (world / "merged" / f"L{layer:02d}.npz").write_bytes(b"")
    try:
        with pytest.raises(lw.BuildError, match=words):
            build(world, tmp_path / "out", geometry=spec)
    finally:
        shutil.rmtree(world / "merged", ignore_errors=True)


def test_the_dataset_is_found_from_a_foreign_working_directory(world, fixture_root, tmp_path, monkeypatch):
    # meta.json records "tokens", relative to the directory the pipeline ran in (the fixture's root)
    monkeypatch.chdir(tmp_path)
    result = build(world, tmp_path / "out")
    assert result.dataset == [fixture_root / "tokens"]


def test_a_dataset_elsewhere_needs_dataset_root(fixture_root, tmp_path):
    copy = tmp_path / "copy"
    shutil.copytree(fixture_root, copy, symlinks=True)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    shutil.move(str(copy / "tokens"), str(elsewhere / "tokens"))
    with pytest.raises(lw.BuildError, match="--dataset-root") as err:
        build(copy / "world", tmp_path / "out")
    assert "'tokens'" in str(err.value)
    result = build(copy / "world", tmp_path / "out", dataset_root=elsewhere)
    assert result.dataset == [elsewhere / "tokens"]


def test_a_broken_link_in_the_dataset_is_not_used(fixture_root, tmp_path):
    copy = tmp_path / "copy"
    shutil.copytree(fixture_root, copy, symlinks=True)
    chunk = copy / "tokens" / "layers" / "tokens" / "chunk_000000.safetensors"
    chunk.unlink()
    chunk.symlink_to(tmp_path / "gone.safetensors")
    with pytest.raises(lw.BuildError, match="broken links"):
        build(copy / "world", tmp_path / "out")


def combined_copy(fixture_root: Path, tmp_path: Path, docs_recorded: bool) -> Path:
    """A combined world whose own dataset is gone: read from its corpora a (cut to 4 documents) and b."""
    copy = tmp_path / "comb"
    shutil.copytree(fixture_root, copy, symlinks=True)
    shutil.copytree(copy / "tokens", copy / "tokB")
    shutil.move(str(copy / "tokens"), str(copy / "tokA"))
    con = sqlite3.connect(str(copy / "tokA" / "index.sqlite"))
    con.execute("DELETE FROM sequence_locations WHERE rowid > 4")
    con.commit()
    con.close()
    meta = json.loads((copy / "world" / "meta.json").read_text())
    meta["dataset"] = "tokC"  # the directory of links `combine` made: not here
    meta["sources"] = {
        tag: {
            "dataset": f"tok{tag.upper()}",
            "row_offset": offset,
            **({"n_docs": 40} if docs_recorded else {}),
        }
        for tag, offset in (("a", 0), ("b", 40))
    }
    (copy / "world" / "meta.json").write_text(json.dumps(meta))
    return copy


def test_a_corpus_of_another_size_is_not_the_one_of_the_world(fixture_root, tmp_path):
    # `combine` records each corpus's size: a corpus of 4 documents is not the one of 40 the world was made of
    copy = combined_copy(fixture_root, tmp_path, docs_recorded=True)
    with pytest.raises(lw.BuildError, match="4 documents, but the world's corpus had 40"):
        build(copy / "world", tmp_path / "out")
    # without the record, the first row the corpus lacks says the same (not an IndexError)
    copy = combined_copy(fixture_root, tmp_path / "unrecorded", docs_recorded=False)
    with pytest.raises(
        lw.BuildError, match=r"lies beyond corpus 1 of 2, which has 4 documents from row 0: it is not"
    ):
        build(copy / "world", tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_missing_world_files_are_named(fixture_root, tmp_path):
    copy = tmp_path / "copy"
    shutil.copytree(fixture_root, copy, symlinks=True)
    (copy / "world_spanlocal" / "subspan" / "nec_span.npz").unlink()
    with pytest.raises(lw.BuildError, match="nec_span.npz"):
        build(copy / "world", tmp_path / "out")
    with pytest.raises(lw.BuildError, match="span-local world"):
        build(copy / "world", tmp_path / "out", spanlocal=tmp_path / "nowhere")
    with pytest.raises(lw.BuildError, match="no directory"):
        build(tmp_path / "nowhere", tmp_path / "out")


# --------------------------------------------------------------------------- what is written


def test_prompts_are_the_certified_rows_of_the_main_span(world, fixture_root, tmp_path):
    build(world, tmp_path / "out")
    index, details, _ = load(tmp_path / "out")
    rows = certified_rows(fixture_root)
    assert len(details) == len(index["communities"]) == 7
    for cid, d in details.items():
        layers = d["coverage"][0]["layers"]
        span = d["main_span"]["layers"]
        a, b = layers.index(span[0]), layers.index(span[-1])
        sel = (rows["cand"] == int(cid)) & (rows["a"] == a) & (rows["b"] == b)
        assert {int(p["id"][1:]) for p in d["prompts"]} == set(rows["prompt"][sel].tolist()), cid
        assert len(d["prompts"]) == d["n_prompts"] == d["main_span"]["n_prompts"]
        necs = [p["n"] for p in d["prompts"]]
        assert necs == sorted(necs, reverse=True)  # the most necessary first
        assert d["tests"]["n_necessary_span"] >= d["n_prompts"]
        assert d["tests"]["nec"]["n"] == d["tests"]["n_necessary_span"]
        assert d["tests"]["n_tested"] == d["main_span"]["n_tested"]
        # total.n_prompts: prompts certified on any sub-span
        assert d["total"]["n_prompts"] == len(set(rows["prompt"][rows["cand"] == int(cid)].tolist()))


def test_max_prompts_keeps_the_most_necessary(world, tmp_path):
    build(world, tmp_path / "all")
    build(world, tmp_path / "two", max_prompts=2)
    _, full, _ = load(tmp_path / "all")
    _, short, _ = load(tmp_path / "two")
    for cid, d in short.items():
        assert d["prompts"] == full[cid]["prompts"][:2]
        assert d["n_prompts"] == full[cid]["n_prompts"]  # the count is the community's, not the file's


def test_the_output_has_goodfires_shapes_and_validates(world, tmp_path):
    out = tmp_path / "out"
    build(world, out, decoder=lw.Decoder(toy_decode, VOCAB))
    report = check_release(out)
    assert report["ok"], report["problems"]
    assert report["communities"] == report["detail_files"] == 7
    index, details, manifest = load(out)
    catalog = Catalog.from_index(index, release_url=None, release_id="local-fx", explorer_links=False)
    assert len(catalog) == 7 and catalog.skipped == 0
    assert index["classes"] == [{"id": "unlabelled", "name": "no label yet"}]
    for entry in index["communities"]:
        assert list(entry) == INDEX_KEYS
        assert entry["name"] == "" and entry["class"] == "unlabelled"
        assert entry["gammas"] == [entry["gamma"]]
        summary = CommunitySummary.from_index(entry, catalog.class_names, explorer=False)
        assert summary.url is None
        d = details[entry["id"]]
        assert list(d) == DETAIL_KEYS
        assert d["description"] == "" and d["taxonomy"] is None and d["curated"] is None
        assert d["format"] == "compact-v2" and d["topk"] == 0 and d["tokens"] == []
        assert d["always_on"] == [{"layer": layer, "idx": idx} for layer, idx in sorted(HUBS.items())]
        members = sorted((n["layer"], n["idx"]) for n in d["neurons"])
        text = ",".join(f"{layer}:{idx}" for layer, idx in members)
        assert d["member_key"] == hashlib.sha1(text.encode()).hexdigest()
        assert d["family"] == {
            "canonical_gamma": d["gamma"],
            "members": [
                {
                    "gamma": d["gamma"],
                    "id": d["id"],
                    "n_neurons": len(members),
                    "n_prompts": d["total"]["n_prompts"],
                }
            ],
        }
        for p in d["prompts"]:
            assert list(p) == [k for k in ("id", "t", "x", "c", "f", "n", "s", "l", "b", "a", "o") if k in p]
            assert p["b"] == p["a"] == p["o"] == []
            assert p.get("c", 1) == 1
        detail = CommunityDetail.from_files(summary, d, catalog.class_names, explorer=False)
        assert detail.url is None and detail.prompts and detail.prompts[0].text
        assert entry["example"] == {
            "prompt": d["prompts"][0]["t"],
            "cut": "c" in d["prompts"][0],
            "next": d["prompts"][0]["x"],
        }
    # gammas: whole ones are numbers without a fraction, the fractional one stays 0.5
    raw = (out / "index.json").read_text("utf-8")
    assert '"gamma":64,' in raw and '"gamma":0.5,' in raw and "64.0" not in raw
    assert index["stats"]["gammas"] == [0.5, 64, 256, 1024]
    assert manifest["format"] == LOCAL_FORMAT and manifest["release_id"] == "local-fx"
    assert manifest["decoded"] is True and manifest["labelled"] == 0
    assert manifest["geometry"] == {"n_layers": 4, "d_mlp": D_MLP}
    assert "ASSIGN_CAP" in manifest["caps"] and "163,190" in manifest["caps"]
    assert "at most 30 prompts" in manifest["caps"]
    assert manifest["assign_cap"] == {"cap": 30, "capped_communities": 1}
    assert str(tmp_path) not in json.dumps(manifest)  # no path of the build machine


def test_stats_are_unions_over_the_communities_written(world, fixture_root, tmp_path):
    rows = certified_rows(fixture_root)
    for kw in ({}, {"min_prompts": 6}, {"gammas": [64]}):
        out = tmp_path / f"out{len(kw)}{kw.get('min_prompts', '')}"
        build(world, out, **kw)
        index, details, _ = load(out)
        ids = [int(c) for c in details]
        union = set(rows["prompt"][np.isin(rows["cand"], ids)].tolist())
        stats = index["stats"]
        assert stats["communities"] == len(ids)
        assert stats["prompts_explained"] == len(union)
        for g, per in stats["per_gamma"].items():
            mine = [int(c) for c, d in details.items() if lw.fmt_gamma(d["gamma"]) == g]
            assert per["communities"] == len(mine)
            assert per["prompts_explained"] == len(set(rows["prompt"][np.isin(rows["cand"], mine)].tolist()))
        assert stats["coverage_4"] is None and stats["coverage_12"] is None


def test_gamma_filter_and_the_assigned_gamma(world, tmp_path):
    build(world, tmp_path / "default", gammas=lw.DEFAULT_GAMMAS)
    index, _, manifest = load(tmp_path / "default")
    by_id = {e["id"]: e for e in index["communities"]}
    assert by_id["4"]["gamma"] == 64  # found at 0.5 and 64: 0.5 is filtered out
    assert manifest["filters"]["gammas"] == [64, 256, 1024]
    build(world, tmp_path / "half", gammas=[0.5])
    index, _, _ = load(tmp_path / "half")
    assert [(e["id"], e["gamma"]) for e in index["communities"]] == [("4", 0.5)]
    with pytest.raises(lw.BuildError, match=r"gamma 2048.*0\.5, 64, 256, 1024.*--gammas"):
        build(world, tmp_path / "none", gammas=[2048])
    with pytest.raises(lw.BuildError, match="--min-prompts"):
        build(world, tmp_path / "none", min_prompts=10_000)
    assert lw.parse_gammas("all") is None and lw.parse_gammas("256, 64,64") == [64, 256]
    assert lw.parse_gammas("0.5") == [0.5]
    with pytest.raises(lw.BuildError, match="'x'"):
        lw.parse_gammas("64,x")


def test_the_build_is_deterministic(world, tmp_path, monkeypatch):
    monkeypatch.setenv("SOURCE_DATE_EPOCH", "1700000000")
    build(world, tmp_path / "a", decoder=lw.Decoder(toy_decode, VOCAB))
    build(world, tmp_path / "b", decoder=lw.Decoder(toy_decode, VOCAB))
    files_a = sorted(p.relative_to(tmp_path / "a") for p in (tmp_path / "a").rglob("*") if p.is_file())
    files_b = sorted(p.relative_to(tmp_path / "b") for p in (tmp_path / "b").rglob("*") if p.is_file())
    assert files_a == files_b
    for rel in files_a:
        assert (tmp_path / "a" / rel).read_bytes() == (tmp_path / "b" / rel).read_bytes(), rel
    assert load(tmp_path / "a")[2]["built_at"] == "2023-11-14T22:13:20Z"


# --------------------------------------------------------------------------- prompt texts


def test_without_a_tokenizer_the_prompts_show_token_ids(world, tmp_path):
    build(world, tmp_path / "out")
    _, details, manifest = load(tmp_path / "out")
    assert manifest["decoded"] is False
    p = next(iter(details.values()))["prompts"][0]
    assert p["t"].startswith("⟨") and p["t"].endswith("⟩") and p["x"].startswith("⟨")
    assert p["f"].startswith(p["x"])


def test_decoded_prompts_match_the_documents(world, fixture_root, tmp_path):
    build(world, tmp_path / "out", decoder=lw.Decoder(toy_decode, VOCAB), continuation=2)
    _, details, _ = load(tmp_path / "out")
    with np.load(world / "dedup_kept.npz") as z:
        kept = z["kept"]
    with np.load(world / "manifest.npz") as z:
        row_index, position = z["row_index"], z["position"]
    store = lw.TokenStore([(0, fixture_root / "tokens")])
    try:
        for d in details.values():
            for p in d["prompts"]:
                mi = kept[int(p["id"][1:])]
                doc = store.doc(int(row_index[mi]))
                pos = int(position[mi])
                context = toy_decode(doc[: pos + 1].tolist())
                assert p["t"] == context[-200:]
                assert ("c" in p) == (len(context) > 200)
                assert p["x"] == piece(int(doc[pos + 1])) if pos + 1 < len(doc) else p["x"] == ""
                assert p.get("f", "") == toy_decode(doc[pos + 1 : pos + 3].tolist())
    finally:
        store.close()


def test_the_cut_is_exact():
    ids = [BOS] + [100 + (i % 90) for i in range(400)]  # " w100".." w189": five characters each
    text, cut = lw._context_text(ids, toy_decode)
    assert cut and len(text) == 200 and text == toy_decode(ids)[-200:]
    text, cut = lw._context_text(ids[:30], toy_decode)
    assert not cut and text == toy_decode(ids[:30])
    # a character cut in half at the start of the window is dropped
    text, cut = lw._context_text(list(range(300)), lambda xs: "\ufffd" + "a" * len(xs))
    assert cut and not text.startswith("\ufffd")
    shown, cut = lw._ids_text(list(range(1000)))
    assert cut and len(shown) <= 200 and shown.endswith("⟨999⟩") and shown.startswith("⟨")


class _FakeTokenizer:
    """Stands in for ``tokenizers.Tokenizer`` with the fixture's toy vocabulary."""

    def __init__(self, vocab: dict[int, str]):
        self.vocab = vocab

    @classmethod
    def from_file(cls, path: str) -> _FakeTokenizer:
        raw = json.loads(Path(path).read_text("utf-8"))
        return cls({int(k): v for k, v in raw["toy_vocab"].items()})

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        return "".join(self.vocab[i] for i in ids if not (skip_special_tokens and i == BOS))

    def get_vocab_size(self, with_added_tokens: bool = True) -> int:
        return len(self.vocab)


def test_a_tokenizer_file_or_directory(world, fixture_root, tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "tokenizers", types.SimpleNamespace(Tokenizer=_FakeTokenizer))
    build(world, tmp_path / "file", tokenizer=fixture_root / "tokenizer.json")
    build(world, tmp_path / "dir", tokenizer=fixture_root)
    a, b = load(tmp_path / "file"), load(tmp_path / "dir")
    assert a[2]["decoded"] is b[2]["decoded"] is True
    assert a[1] == b[1]
    assert next(iter(a[1].values()))["prompts"][0]["t"].startswith(" w")


def test_a_tokenizer_too_small_for_the_dataset_is_refused(world, tmp_path):
    with pytest.raises(lw.BuildError, match="not the tokenizer"):
        build(world, tmp_path / "out", decoder=lw.Decoder(toy_decode, 50))


def test_without_the_tokenizers_package_the_error_says_what_to_install(
    world, fixture_root, tmp_path, monkeypatch
):
    monkeypatch.setitem(sys.modules, "tokenizers", None)
    with pytest.raises(lw.BuildError, match=r"tokenizers.*\[local\]"):
        build(world, tmp_path / "out", tokenizer=fixture_root / "tokenizer.json")
    with pytest.raises(lw.BuildError, match="no tokenizer.json"):
        build(world, tmp_path / "out", tokenizer=tmp_path)


class _TokenizerWithout1xDecode:
    """Stands in for ``tokenizers.Tokenizer`` of tokenizers 1.0, which has no ``decode``."""

    @classmethod
    def from_file(cls, path: str) -> _TokenizerWithout1xDecode:
        return cls()


def test_a_tokenizers_version_without_decode_is_one_line_before_any_data_is_read(
    world, fixture_root, tmp_path, monkeypatch
):
    # Before: tokenizers 1.0 (which pip picks on Python 3.11+ for "tokenizers>=0.15") was accepted, the build
    # read the whole world and died at the first prompt with "AttributeError: ... no attribute 'decode'".
    monkeypatch.setitem(sys.modules, "tokenizers", types.SimpleNamespace(Tokenizer=_TokenizerWithout1xDecode))
    read: list[str] = []
    with pytest.raises(lw.BuildError, match=r"no Tokenizer\.decode; pip install 'tokenizers>=0\.15,<1'"):
        build(
            world, tmp_path / "out", tokenizer=fixture_root / "tokenizer.json",
            progress=lambda stage, done, total: read.append(stage),
        )  # fmt: skip
    assert read == [] and not (tmp_path / "out").exists()
    result = runner.invoke(
        app,
        ["local", "build", "--world", str(world), "--out", str(tmp_path / "cli"), "--tokenizer",
         str(fixture_root / "tokenizer.json"), "--geometry", GEOMETRY],
        catch_exceptions=False,
    )  # fmt: skip
    assert result.exit_code == 1 and "Traceback" not in result.output
    assert "pip install 'tokenizers>=0.15,<1'" in " ".join(result.stderr.split())


def test_without_tokenizers_the_hint_names_a_version_with_the_api_of_0x(
    world, fixture_root, tmp_path, monkeypatch
):
    # Before: "(or pip install tokenizers)", which gives tokenizers 1.0 on Python 3.11 and later, and the next
    # build stops at once asking for 'tokenizers>=0.15,<1'; the help of --tokenizer did not say 0.x either.
    monkeypatch.setitem(sys.modules, "tokenizers", None)  # not installed
    with pytest.raises(lw.BuildError) as raised:
        build(world, tmp_path / "out", tokenizer=fixture_root / "tokenizer.json")
    said = str(raised.value)
    assert "pip install 'neuron-communities-interface[local]'" in said
    assert "(or pip install 'tokenizers>=0.15,<1'" in said and "pip install tokenizers)" not in said
    shown = " ".join(runner.invoke(app, ["local", "build", "--help"], env={"COLUMNS": "200"}).output.split())
    assert "needs the package tokenizers 0.x (pip install 'tokenizers>=0.15,<1')" in shown


def test_every_extra_keeps_tokenizers_below_1():
    # tokenizers 1.0 has another API; "tokenizers>=0.15" alone let pip pick it on Python 3.11 and later
    pyproject = (Path(__file__).resolve().parents[1] / "pyproject.toml").read_text("utf-8")
    pins = [line.strip() for line in pyproject.splitlines() if line.strip().startswith('"tokenizers')]
    assert len(pins) == 3 and all(pin == '"tokenizers>=0.15,<1",' for pin in pins), pins


def test_a_real_tokenizer(world, tmp_path):
    tokenizers = pytest.importorskip("tokenizers")
    from tokenizers.models import WordLevel

    vocab = {f"w{i}": i for i in range(2, VOCAB)} | {"<bos>": BOS, "<unk>": 0}
    tok = tokenizers.Tokenizer(WordLevel(vocab, unk_token="<unk>"))
    tok.add_special_tokens(["<bos>"])
    tok.save(str(tmp_path / "tokenizer.json"))
    build(world, tmp_path / "out", tokenizer=tmp_path / "tokenizer.json")
    _, details, manifest = load(tmp_path / "out")
    assert manifest["decoded"] is True
    assert "w" in next(iter(details.values()))["prompts"][0]["t"]


# --------------------------------------------------------------------------- labels


def write_labels(path: Path, labels: object) -> Path:
    path.write_text(json.dumps(labels), "utf-8")
    return path


def test_labels_are_merged(world, tmp_path):
    labels = write_labels(
        tmp_path / "labels.json",
        {
            "4": {
                "name": "Plural <b>endings</b>",
                "class": "grammar",
                "description": "Line one\nline two",
                "taxonomy": {"level1": "A grammar", "function": "plural"},
            },
            "5": {"name": "Something new", "class": "my-class", "description": ""},
        },
    )
    build(world, tmp_path / "out", labels=labels)
    index, details, manifest = load(tmp_path / "out")
    assert manifest["labelled"] == 2
    assert index["classes"] == [
        {"id": "grammar", "name": "Grammar"},
        {"id": "my-class", "name": "my-class"},
        {"id": "unlabelled", "name": "no label yet"},
    ]
    by_id = {e["id"]: e for e in index["communities"]}
    assert by_id["4"]["name"] == "Plural <b>endings</b>" and by_id["4"]["class"] == "grammar"  # kept as text
    assert details["4"]["description"] == "Line one\nline two"
    assert details["4"]["taxonomy"] == {
        "level1": "A grammar",
        "primary": None,
        "secondary": None,
        "function": "plural",
    }
    assert details["5"]["taxonomy"] is None and by_id["0"]["class"] == "unlabelled"
    assert check_release(tmp_path / "out")["ok"]


@pytest.mark.parametrize(
    ("labels", "words"),
    [
        ({"77": {"name": "x", "class": "grammar", "description": ""}}, "does not contain: 77"),
        ({"4": {"name": "x", "class": "grammar", "description": "", "colour": "red"}}, "unknown keys colour"),
        ({"4": {"name": "x", "class": "no spaces", "description": ""}}, "class"),
        ({"4": {"name": "x", "class": "unlabelled", "description": ""}}, "class"),
        ({"4": {"name": "", "class": "grammar", "description": ""}}, "name"),
        ({"4": {"name": "x" * 201, "class": "grammar", "description": ""}}, "200 characters"),
        ({"4": {"name": "a\x07b", "class": "grammar", "description": ""}}, "one line"),
        ({"4": {"name": "a\x9db", "class": "grammar", "description": ""}}, "one line"),  # C1: OSC
        ({"4": {"name": "x", "class": "grammar", "description": "a\x90b"}}, "no control characters"),  # DCS
        ({"4": {"name": "x", "class": "grammar", "description": "y" * 4001}}, "4000 characters"),
        ({"4": {"name": "x", "class": "grammar"}}, "missing description"),
        (
            {"4": {"name": "x", "class": "grammar", "description": "", "taxonomy": {"kingdom": "x"}}},
            "taxonomy",
        ),
        ({"c4": {"name": "x", "class": "grammar", "description": ""}}, "decimal"),
        (["not", "an", "object"], "JSON object"),
    ],
)
def test_labels_are_checked(world, tmp_path, labels, words):
    path = write_labels(tmp_path / "labels.json", labels)
    with pytest.raises(lw.BuildError, match=words):
        build(world, tmp_path / "out", labels=path)
    assert not (tmp_path / "out").exists()


# --------------------------------------------------------------------------- the output directory


def test_force_replaces_only_a_local_release(world, tmp_path, monkeypatch):
    out = tmp_path / "out"
    build(world, out)
    with pytest.raises(lw.BuildError, match="--force"):
        build(world, out)
    (out / "stray.txt").write_text("left from before")
    with pytest.raises(lw.BuildError, match=r"holds more than a local release \(stray.txt\)"):
        build(world, out, force=True, max_prompts=1)
    assert (out / "stray.txt").read_text() == "left from before"  # --force never deletes it
    (out / "stray.txt").unlink()
    build(world, out, force=True, max_prompts=1)
    assert load(out)[2]["filters"]["max_prompts"] == 1
    assert not [p for p in tmp_path.iterdir() if p.name.startswith(".out.")]  # no staging left behind
    other = tmp_path / "home"
    other.mkdir()
    (other / "notes.txt").write_text("mine")
    with pytest.raises(lw.BuildError, match="no local release"):
        build(world, other, force=True)
    assert (other / "notes.txt").read_text() == "mine"
    empty = tmp_path / "empty"
    empty.mkdir()
    build(world, empty)
    assert (empty / "index.json").is_file()
    with pytest.raises(lw.BuildError, match="replace the world"):
        build(world, world.parent, force=True)
    link = tmp_path / "link"
    link.symlink_to(out, target_is_directory=True)
    with pytest.raises(lw.BuildError, match="symbolic link"):
        build(world, link, force=True)


def test_force_keeps_what_is_not_part_of_the_release(world, tmp_path):
    out = tmp_path / "out"
    build(world, out)
    labels = write_labels(
        out / "labels.json", {"0": {"name": "mine", "class": "topic", "description": "only here"}}
    )
    with pytest.raises(lw.BuildError, match="would replace the --labels file"):
        build(world, out, labels=labels, force=True)
    (out / "analysis").mkdir()
    (out / "analysis" / "run1.csv").write_text("x")
    (out / "communities" / "notes.txt").write_text("y")
    with pytest.raises(
        lw.BuildError, match=r"\(analysis/, labels.json, communities/notes.txt\); --force replaces"
    ):
        build(world, out, force=True)
    assert labels.is_file() and (out / "analysis" / "run1.csv").is_file()
    assert (out / "communities" / "notes.txt").is_file() and (out / "index.json").is_file()
    with pytest.raises(lw.BuildError, match="would replace the --tokenizer"):
        build(world, out, tokenizer=out / "tokenizer.json", force=True)


@pytest.mark.parametrize("start", ["a release", "missing", "empty"])
def test_a_file_saved_into_out_during_the_build_is_never_deleted(world, tmp_path, start):
    # Before: --out was checked only before the build; the swap moved everything in it aside and deleted it.
    out = tmp_path / "out"
    if start == "a release":
        build(world, out)
    elif start == "empty":
        out.mkdir()

    def save_notes(stage: str, done: int, total: int) -> None:
        if not (out / "NOTES.md").exists():  # after the check of --out, while the build runs
            out.mkdir(exist_ok=True)
            (out / "NOTES.md").write_text("mine")

    with pytest.raises(
        lw.BuildError, match=r"changed while the release was built: it now holds NOTES\.md"
    ) as raised:
        build(world, out, force=True, progress=save_notes)
    assert (out / "NOTES.md").read_text() == "mine"
    assert not [p for p in tmp_path.iterdir() if p.name.startswith(".out.")]  # no staging left behind
    if start == "a release":
        assert load(out)[2]["format"] == lw.LOCAL_FORMAT  # the previous release is still there
    # Before: the finished release was deleted with the staging, and the build had to run again.
    kept = tmp_path / f"out.built-{os.getpid()}"
    assert f"the release that was built is kept, checked and whole, in {kept}:" in str(raised.value)
    assert lw.check_release(kept)["ok"] and load(kept)[2]["format"] == lw.LOCAL_FORMAT


def test_a_kept_release_moved_in_as_the_message_says_is_whole_and_one_of_two_builds_is_found(world, tmp_path):
    # Before: "move its files into --out by hand": `mv KEPT/* OUT/` moved index.json and local-release.json and
    # failed on communities/, and `local check` passed the release of two builds it left (the list showed the
    # new names, every community the old detail).
    out = tmp_path / "out"
    build(world, out)
    labels = write_labels(
        tmp_path / "labels.json", {"0": {"name": "new name 0", "class": "topic", "description": "new"}}
    )

    def save_notes(stage: str, done: int, total: int) -> None:
        if not (out / "NOTES.md").exists():
            (out / "NOTES.md").write_text("mine")

    with pytest.raises(lw.BuildError) as raised:
        build(world, out, labels=labels, force=True, progress=save_notes)
    kept = tmp_path / f"out.built-{os.getpid()}"
    assert str(raised.value).endswith(
        f"the release that was built is kept, checked and whole, in {kept}: serve it from there (communities "
        f"--local {kept} serve), or put it into --out yourself: remove the previous release from --out "
        "(local-release.json first, then index.json and communities/), then move communities/ and index.json "
        f"from {kept} into --out, and local-release.json last; or build again"
    )
    (out / "NOTES.md").rename(tmp_path / "NOTES.md")
    # What `mv KEPT/* OUT/` leaves when it fails on communities/: the new index and manifest, the old details.
    mixed = tmp_path / "mixed"
    shutil.copytree(out, mixed)
    for name in ("index.json", lw.MANIFEST_FILE):
        shutil.copy2(kept / name, mixed / name)
    report = check_release(mixed)
    assert not report["ok"] and report["problems"] == [
        "communities/0.json, communities/1.json, communities/2.json and 4 more are of another build than "
        "index.json: files of two builds (a release moves into a directory whole: index.json, communities/ and "
        "local-release.json together)"
    ]
    # The steps the message names give the new release, whole.
    for name in (lw.MANIFEST_FILE, "index.json"):
        (out / name).unlink()
    shutil.rmtree(out / "communities")
    for name in ("communities", "index.json", lw.MANIFEST_FILE):
        os.rename(kept / name, out / name)
    assert check_release(out)["ok"] and load(out)[1]["0"]["name"] == "new name 0"


def test_the_commands_a_build_names_keep_a_path_with_a_space_whole(world, tmp_path):
    # Before: "serve it: communities --local /x/my world's release serve" (and the same in the message of a kept
    # release) named the path as it is: pasted into a shell, a space or a quote split it or left the line open.
    out = tmp_path / "my world's release"
    args = ["local", "build", "--world", str(world), "--out", str(out), "--geometry", GEOMETRY]
    result = runner.invoke(
        app, [*args, "--gammas", "all", "--min-prompts", "1"], env={"COLUMNS": "1000"}, catch_exceptions=False
    )
    assert result.exit_code == 0, result.output
    line = next(line for line in result.stdout.splitlines() if line.startswith("serve it: "))
    assert shlex.split(line.removeprefix("serve it: ")) == ["communities", "--local", str(out), "serve"]

    def save_notes(stage: str, done: int, total: int) -> None:
        if not (out / "NOTES.md").exists():
            (out / "NOTES.md").write_text("mine")

    with pytest.raises(lw.BuildError) as raised:
        build(world, out, force=True, progress=save_notes)
    kept = tmp_path / f"{out.name}.built-{os.getpid()}"
    command = re.search(r"serve it from there \((.+?)\), or put it into --out", str(raised.value))
    assert command and shlex.split(command.group(1)) == ["communities", "--local", str(kept), "serve"]
    assert lw.check_release(kept)["ok"]


def test_the_serve_command_of_a_build_is_one_line_to_copy_at_any_width(world, tmp_path):
    # Before: rich broke "serve it: communities --local <path> serve" at the width of the terminal, 80 columns
    # in a pipe, a Colab cell or a CI log: in the middle of a long path, or at a space inside its quotes, so
    # the line copied from there named another directory or left the quote open.
    out = tmp_path / ("neuron  communities " + "w" * 60) / "my world's release"
    command = [sys.executable, "-c", "from nc_interface.cli import app; app()", "local", "build"]
    args = [
        "--world",
        str(world),
        "--out",
        str(out),
        "--geometry",
        GEOMETRY,
        "--gammas",
        "all",
        "--min-prompts",
        "1",
    ]
    env = {k: v for k, v in os.environ.items() if not k.startswith("NC_") and k != "COLUMNS"}
    done = subprocess.run([*command, *args], capture_output=True, text=True, env=env, timeout=300)
    assert done.returncode == 0, done.stderr
    lines = [line for line in done.stdout.splitlines() if line.startswith("serve it")]
    assert len(lines) == 1 and lines[0].startswith("serve it: "), done.stdout
    assert shlex.split(lines[0].removeprefix("serve it: ")) == ["communities", "--local", str(out), "serve"]


def test_a_release_kept_aside_names_its_serve_command_whole(world, tmp_path, monkeypatch):
    # Before: the message of a release kept aside went through the one-line error text, which turned every run
    # of white space into one space (the directory "two  spaces" became "two spaces"), and rich broke it at 80
    # columns: the command in it named a directory that does not exist.
    out = tmp_path / ("neuron  communities " + "w" * 60) / "two  spaces"
    monkeypatch.setattr(
        lw, "_swap_problem", lambda out, force: f"--out {out} changed while the release was built"
    )
    args = [
        "--world",
        str(world),
        "--out",
        str(out),
        "--geometry",
        GEOMETRY,
        "--gammas",
        "all",
        "--min-prompts",
        "1",
    ]
    result = runner.invoke(app, ["local", "build", *args], env={"COLUMNS": "80"}, catch_exceptions=False)
    assert result.exit_code == 1
    kept = out.with_name(f"{out.name}.built-{os.getpid()}")
    assert lw.check_release(kept)["ok"]
    expected = ["communities", "--local", str(kept), "serve"]
    error, serve = [line for line in result.stderr.splitlines() if line]  # a blank line ends the progress
    assert error.startswith("error: --out ") and error.endswith("or build again"), result.stderr
    command = re.search(r"serve it from there \((.+?)\), or put it into --out", error)
    assert command and shlex.split(command.group(1)) == expected
    assert serve.startswith("serve it: ") and shlex.split(serve.removeprefix("serve it: ")) == expected


def test_the_serve_command_for_windows_keeps_the_path_whole_for_cmd_and_powershell():
    # Before: subprocess.list2cmdline left a path without a space bare, so cmd.exe cut "C:\Users\R&D\world" at
    # the "&"; and in "my world$1", which it put in double quotes, PowerShell read $1 as a variable, unsaid.
    from nc_interface.local import serve_command, serve_command_note

    assert (
        serve_command(r"C:\Users\R&D\world", windows=True)
        == r'communities --local "C:\Users\R&D\world" serve'
    )
    assert serve_command(r"C:\x^y (copy)", windows=True) == r'communities --local "C:\x^y (copy)" serve'
    # a backslash at the end is doubled: \" would be a quote inside the path, \\" is a backslash and the end
    assert serve_command("D:\\worlds\\", windows=True) == 'communities --local "D:\\worlds\\\\" serve'
    assert serve_command_note(r"C:\Users\R&D\world", windows=True) is None
    for path in (r"C:\Users\ann\my world$1", r"C:\%TEMP%\w", r"C:\a`b"):
        note = serve_command_note(path, windows=True)
        assert note and "PowerShell" in note and "cmd.exe" in note
        assert serve_command_note(path, windows=False) is None
    assert serve_command("/x/my world's", windows=False) == "communities --local '/x/my world'\"'\"'s' serve"


def test_a_release_of_two_builds_that_agree_in_name_and_class_is_found(world, tmp_path):
    # Before: `local check` compared only name, class, gamma and neuron count of a detail file with its entry in
    # index.json: two builds that differ in a description or in their prompts (--max-prompts) passed as one, and
    # the server served the index of one build with the detail files of the other.
    labels = {"0": {"name": "plural nouns", "class": "grammar", "description": "the old description"}}
    build(world, tmp_path / "a", labels=write_labels(tmp_path / "a.json", labels))
    labels["0"]["description"] = "a new description"
    build(world, tmp_path / "b", labels=write_labels(tmp_path / "b.json", labels), max_prompts=2)
    for name in ("index.json", lw.MANIFEST_FILE):  # b's index and manifest, a's detail files
        mixed = tmp_path / "mixed"
        shutil.rmtree(mixed, ignore_errors=True)
        shutil.copytree(tmp_path / "a", mixed)
        shutil.copy2(tmp_path / "b" / name, mixed / name)
        report = check_release(mixed)
        assert not report["ok"], name
        if name == "index.json":
            assert report["problems"] == [
                "local-release.json and index.json are files of two builds (a release moves into a directory "
                "whole: index.json, communities/ and local-release.json together)",
                "communities/0.json, communities/1.json, communities/2.json and 4 more are of another build than "
                "index.json: files of two builds (a release moves into a directory whole: index.json, communities/ "
                "and local-release.json together)",
            ]
        else:
            assert report["problems"] == [
                "local-release.json and index.json are files of two builds (a release moves into a directory "
                "whole: index.json, communities/ and local-release.json together)"
            ]
    one = tmp_path / "one"  # a detail file of the other build among the rest
    shutil.copytree(tmp_path / "a", one)
    shutil.copy2(tmp_path / "b" / "communities" / "0.json", one / "communities" / "0.json")
    assert check_release(one)["problems"] == [
        "communities/0.json is of another build than index.json: files of two builds (a release moves into a "
        "directory whole: index.json, communities/ and local-release.json together)"
    ]
    assert check_release(tmp_path / "a")["ok"] and check_release(tmp_path / "b")["ok"]
    stamps = {load(tmp_path / "a")[0]["build"], load(tmp_path / "b")[0]["build"]}
    assert len(stamps) == 2 and all(re.fullmatch(r"[0-9a-f]{24}", s) for s in stamps)


def test_a_release_another_build_wrote_meanwhile_needs_force_as_at_the_start(world, tmp_path):
    # Before: a build without --force into an empty --out replaced a release that another build wrote there
    # while it ran; the same command started a moment later refused with "give --force".
    out = tmp_path / "out"
    out.mkdir()
    build(world, tmp_path / "other", name="first")

    def other_build(stage: str, done: int, total: int) -> None:  # another process's build finishes meanwhile
        if stage == "writing" and not (out / lw.MANIFEST_FILE).exists():
            shutil.copytree(tmp_path / "other", out, dirs_exist_ok=True)

    with pytest.raises(lw.BuildError, match=r"is not empty any more \(another build wrote into it") as raised:
        build(world, out, name="second", progress=other_build)
    assert "give --force to replace the local release in it" in str(raised.value)
    assert load(out)[2]["name"] == "first"  # the other build's release stays
    kept = tmp_path / f"out.built-{os.getpid()}"
    assert load(kept)[2]["name"] == "second" and str(kept) in str(raised.value)
    with pytest.raises(lw.BuildError, match="is not empty; give --force"):
        build(world, out, name="third")
    build(world, out, name="third", force=True)  # with --force, as asked
    assert load(out)[2]["name"] == "third"


def test_files_an_operating_system_writes_into_out_never_stop_a_build(world, tmp_path):
    # Opening --out in Finder while the build runs writes a .DS_Store there: before, that stopped the build at
    # the swap and deleted the finished release.
    out = tmp_path / "out"
    build(world, out)

    def finder(stage: str, done: int, total: int) -> None:
        (out / ".DS_Store").write_bytes(b"\0\0\0\1Bud1")
        (out / "communities" / "Thumbs.db").write_bytes(b"x")

    build(world, out, name="again", force=True, progress=finder)
    assert load(out)[2]["name"] == "again" and lw.check_release(out)["ok"]
    assert not [p for p in tmp_path.iterdir() if p.name != "out"]  # nothing left beside --out
    (out.parent / "fresh").mkdir()
    (out.parent / "fresh" / ".DS_Store").write_bytes(b"x")  # an "empty" folder Finder has shown
    build(world, out.parent / "fresh", name="fresh")
    assert load(out.parent / "fresh")[2]["name"] == "fresh"


def test_the_next_token_is_kept_without_a_continuation(world, tmp_path):
    build(world, tmp_path / "two", continuation=2)
    build(world, tmp_path / "none", continuation=0)

    def targets(out: Path) -> dict[tuple[str, str], str]:
        return {(cid, p["id"]): p["x"] for cid, d in load(out)[1].items() for p in d["prompts"]}

    none = targets(tmp_path / "none")
    assert none == targets(tmp_path / "two") and sum(bool(x) for x in none.values()) > len(none) // 2
    assert not any("f" in p for d in load(tmp_path / "none")[1].values() for p in d["prompts"])
    assert all(e["example"]["next"] for e in load(tmp_path / "none")[0]["communities"] if e.get("example"))


def sp_decode(ids: list[int]) -> str:
    """A decoder of the SentencePiece kind (Llama-2, Mistral): it strips the leading space of what it decodes."""
    return toy_decode(ids).removeprefix(" ")


def test_a_word_start_keeps_its_space_after_the_context(world, fixture_root, tmp_path):
    build(world, tmp_path / "out", decoder=lw.Decoder(sp_decode, VOCAB), continuation=2)
    _, details, _ = load(tmp_path / "out")
    with np.load(world / "dedup_kept.npz") as z:
        kept = z["kept"]
    with np.load(world / "manifest.npz") as z:
        row_index, position = z["row_index"], z["position"]
    store = lw.TokenStore([(0, fixture_root / "tokens")])
    checked = 0
    try:
        for d in details.values():
            for p in d["prompts"]:
                mi = kept[int(p["id"][1:])]
                doc = store.doc(int(row_index[mi]))
                pos = int(position[mi])
                if pos + 1 >= len(doc):
                    continue
                # " w12", not "w12": the token starts a word, as it does in the text
                assert p["x"] == piece(int(doc[pos + 1])) and p["x"].startswith(" ")
                assert p["f"] == toy_decode(doc[pos + 1 : pos + 3].tolist())
                checked += 1
    finally:
        store.close()
    assert checked > 10


def _byte_decode(ids: list[int]) -> str:
    """A byte-level decoder (each id one byte, as GPT-2/Llama-3 tokenizers without merges): pieces of a
    character read as U+FFFD, as ``String::from_utf8_lossy`` in the tokenizers package makes them."""
    return bytes(ids).decode("utf-8", errors="replace")


def test_a_character_split_between_context_and_target_is_no_end_of_the_document():
    # Before: decode(tail) and decode(tail + next) both ended in one U+FFFD, so the target was "": every
    # surface showed "end of the document" although the text went on.
    data = list("the ratio \U0001f600 of".encode())
    start = data.index(0xF0)
    for t in range(start, start + 3):  # the context ends inside the emoji (after its 1st, 2nd, 3rd byte)
        tail, nxt, after = data[: t + 1], data[t + 1 : t + 2], data[t + 1 : t + 5]
        target = lw._decode_after(tail, nxt, _byte_decode)
        cont = lw._decode_after(tail, after, _byte_decode)
        assert target == "\ufffd" and cont.startswith("\ufffd"), (t, target, cont)
    # a whole character after the context still keeps what the context's text leads into
    end = start + 3
    assert lw._decode_after(data[: end + 1], data[end + 1 : end + 2], _byte_decode) == " "


def test_a_byte_level_tokenizer_splitting_a_character(tmp_path):
    tokenizers = pytest.importorskip("tokenizers")
    from tokenizers import decoders, models, pre_tokenizers

    alphabet = pre_tokenizers.ByteLevel.alphabet()
    tok = tokenizers.Tokenizer(models.BPE({c: i for i, c in enumerate(sorted(alphabet))}, []))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    tok.save(str(tmp_path / "tokenizer.json"))
    decoder = lw.load_tokenizer(tmp_path / "tokenizer.json")
    ids = tok.encode("the ratio \U0001f600 of").ids
    assert decoder.decode(ids) == "the ratio \U0001f600 of" and len(ids) == len("the ratio  of") + 4
    start = len("the ratio ")
    for t in range(start, start + 3):
        tail, nxt = ids[: t + 1], ids[t + 1 : t + 2]
        assert lw._decode_after(tail, nxt, decoder.decode) == "\ufffd", t
        assert lw._decode_after(tail, ids[t + 1 :], decoder.decode).startswith("\ufffd"), t


def test_a_replacement_character_of_the_text_keeps_the_next_word_start_space():
    # Before: a context that ended in a "�" of its own (mojibake, common in web text) was taken for a split
    # character, so the next tokens were decoded alone, and a SentencePiece word start lost its space ("the").
    pieces = ["▁ratio", "▁\ufffd", "▁the", "▁cat"]

    def sp(ids: list[int]) -> str:  # the SentencePiece kind: Metaspace, and the leading space stripped
        return "".join(pieces[i] for i in ids).replace("▁", " ").removeprefix(" ")

    assert lw._decode_after([0, 1], [2], sp) == " the" and lw._decode_after([0, 1], [2, 3], sp) == " the cat"
    # Byte level: the same "�" (EF BF BD) split between context and target is still a piece of a character
    # ("�" for each piece, as in Goodfire's release); after all of it, the target is the text that follows.
    data = list("ratio \ufffd the".encode())
    start = data.index(0xEF)
    assert lw._decode_after(data[: start + 1], data[start + 1 :], _byte_decode) == "\ufffd\ufffd the"
    assert lw._decode_after(data[: start + 2], data[start + 2 :], _byte_decode) == "\ufffd the"
    assert lw._decode_after(data[: start + 3], data[start + 3 :], _byte_decode) == " the"


def test_a_llama2_style_tokenizer_after_a_replacement_character_of_the_text(tmp_path):
    tokenizers = pytest.importorskip("tokenizers")
    from tokenizers import decoders, models

    vocab = {"<unk>": 0, "▁ratio": 1, "▁\ufffd": 2, "▁the": 3, "▁cat": 4, "<0xE2>": 5}
    tok = tokenizers.Tokenizer(models.BPE(vocab, [], unk_token="<unk>", byte_fallback=True))
    # Llama-2's decoder chain: "▁" to a space, bytes back to text, the leading space of the text stripped
    tok.decoder = decoders.Sequence(
        [decoders.Replace("▁", " "), decoders.ByteFallback(), decoders.Fuse(), decoders.Strip(" ", 1, 0)]
    )
    tok.save(str(tmp_path / "tokenizer.json"))
    decoder = lw.load_tokenizer(tmp_path / "tokenizer.json")
    ids = [1, 2, 3, 4]
    assert decoder.decode(ids) == "ratio \ufffd the cat" and decoder.decode([3]) == "the"
    assert lw._decode_after(ids[:2], ids[2:3], decoder.decode) == " the"
    assert lw._decode_after(ids[:2], ids[2:], decoder.decode) == " the cat"


def test_a_failed_build_leaves_the_previous_release(world, tmp_path, monkeypatch):
    out = tmp_path / "out"
    build(world, out)
    before = (out / "index.json").read_bytes()

    def broken(*args, **kwargs):
        raise OSError("disk full")

    real_check = lw.check_release
    monkeypatch.setattr(lw, "check_release", broken)
    with pytest.raises(OSError, match="disk full"):
        build(world, out, force=True, max_prompts=1)
    assert (out / "index.json").read_bytes() == before
    assert not [p for p in tmp_path.iterdir() if p.name.startswith(".out.")]
    monkeypatch.setattr(lw, "check_release", real_check)

    # the new release cannot be moved into place (its manifest, the last part): the previous one is put back
    real_rename = os.rename
    manifest = (out / lw.MANIFEST_FILE).read_bytes()

    def rename(src, dst):
        if Path(src).parent.name.startswith(".out.building-") and Path(src).name == lw.MANIFEST_FILE:
            raise OSError("cross-device link")
        real_rename(src, dst)

    monkeypatch.setattr(lw.os, "rename", rename)
    with pytest.raises(OSError, match="cross-device"):
        build(world, out, force=True, max_prompts=1)
    assert (out / "index.json").read_bytes() == before and (out / lw.MANIFEST_FILE).read_bytes() == manifest
    assert sorted(p.name for p in out.iterdir()) == ["communities", "index.json", lw.MANIFEST_FILE]
    assert not [p for p in tmp_path.iterdir() if p.name.startswith(".out.")]


def test_dot_names_the_working_directory(world, tmp_path, monkeypatch):
    # --world . : its span-local world and the release name come from the directory's own path
    monkeypatch.chdir(world)
    args = ["local", "build", "--world", ".", "--geometry", GEOMETRY, "--gammas", "all", "--min-prompts", "1"]
    result = runner.invoke(app, [*args, "--out", str(tmp_path / "from_dot")], catch_exceptions=False)
    assert result.exit_code == 0, result.output
    assert load(tmp_path / "from_dot")[2]["name"] == lw.default_name(world)
    # --out . : the release lands in the working directory, which stays the same directory, so that a
    # shell standing in it sees the release (also when --force replaces it)
    here = tmp_path / "here"
    here.mkdir()
    monkeypatch.chdir(here)
    inode = os.stat(".").st_ino
    assert build(world, Path(".")).out == here
    assert Path("index.json").is_file() and os.stat(".").st_ino == inode
    build(world, Path("."), force=True, max_prompts=1)
    assert load(here)[2]["filters"]["max_prompts"] == 1
    assert Path("index.json").is_file() and os.stat(".").st_ino == inode
    assert not [p for p in tmp_path.iterdir() if p.name.startswith(".here.")]


def test_names(world, tmp_path):
    assert lw.default_name(Path("/data/worlds/run_7b/heldout/world")) == "run_7b"
    assert lw.default_name(Path("/x/nc_smoke/world")) == "nc_smoke"
    assert lw.default_name(Path("/x/my world!")) == "my-world"
    assert lw.default_name(Path("/x/!!!")) == "world"
    with pytest.raises(lw.BuildError, match="--name"):
        build(world, tmp_path / "out", name="../evil")


# --------------------------------------------------------------------------- the readers


def test_npz_is_read_in_slices(tmp_path):
    values = np.arange(1000, dtype=np.int32) * 7
    np.savez(tmp_path / "stored.npz", v=values, f=values.astype(np.float16))
    np.savez_compressed(tmp_path / "packed.npz", v=values)
    for name in ("stored.npz", "packed.npz"):
        with lw.Npz(tmp_path / name) as npz:
            parts = list(npz.slices("v", 64))
            assert [len(p) for p in parts[:2]] == [64, 64] and len(parts) == 16
            assert np.array_equal(np.concatenate(parts), values)
            idx = np.array([0, 5, 63, 64, 999])
            assert np.array_equal(npz.take("v", idx), values[idx])
            assert npz.length("v") == 1000
            with pytest.raises(lw.BuildError, match="no array"):
                npz.length("missing")
    with lw.Npz(tmp_path / "stored.npz") as npz:
        assert isinstance(npz._memmap("v"), np.memmap)  # stored: memory-mapped, not loaded


def test_hist_and_member_key():
    h = lw.histogram(np.array([0.0, 1.0, 2.0, 100.0, np.nan]), 0.7, "nec", lower_passes=False)
    assert h["n"] == 3 and h["log_min"] == -2.9549 and len(h["counts"]) == 45 and h["counts"][-1] == 1
    assert h["n_pass"] == 3 and h["pass"] == 1.0
    relaxed = lw.histogram(np.array([0.5]), -1.0, "nec", lower_passes=False)
    assert relaxed["log_min"] == -3.0 and relaxed["n_pass"] == 1
    assert lw.member_key([(2, 1), (0, 9)]) == hashlib.sha1(b"0:9,2:1").hexdigest()


# --------------------------------------------------------------------------- the command line


def test_local_build_and_check_on_the_command_line(world, tmp_path):
    out = tmp_path / "rel"
    args = [
        "local",
        "build",
        "--world",
        str(world),
        "--out",
        str(out),
        "--geometry",
        GEOMETRY,
        "--gammas",
        "all",
    ]
    result = runner.invoke(app, [*args, "--min-prompts", "1", "--name", "fx"], catch_exceptions=False)
    assert result.exit_code == 0, result.output
    text = " ".join(result.stdout.split())
    assert "built the local release fx (local-fx)" in text
    assert "7 communities (of 7 in the dictionary)" in text and "gamma 0.5, 64, 256, 1024" in text
    assert "token ids (not decoded" in text and f"communities --local {out} serve" in text
    assert "ASSIGN_CAP" in result.stderr
    result = runner.invoke(app, [*args, "--min-prompts", "1"], catch_exceptions=False)
    assert result.exit_code == 1 and "--force" in result.stderr
    check = runner.invoke(app, ["local", "check", str(out)], catch_exceptions=False)
    assert check.exit_code == 0 and "ok" in check.stdout
    (out / "communities" / "3.json").write_text("{not json", "utf-8")
    check = runner.invoke(app, ["local", "check", str(out), "--json"], catch_exceptions=False)
    assert check.exit_code == 1
    report = json.loads(check.stdout)
    assert not report["ok"] and any("3.json" in p and "not valid JSON" in p for p in report["problems"])


def test_tau_layer_sets_the_layer_necessity_pass_fraction(world, tmp_path):
    build(world, tmp_path / "default")
    build(world, tmp_path / "strict", tau_layer=5.0)
    _, usual, manifest = load(tmp_path / "default")
    _, strict, strict_manifest = load(tmp_path / "strict")
    assert manifest["thresholds"]["tau_layer"] == lw.DEFAULT_TAU_LAYER == 0.7
    assert strict_manifest["thresholds"]["tau_layer"] == 5.0
    assert set(usual) == set(strict)
    lowered = 0
    for cid, detail in usual.items():
        a, b = detail["tests"]["layer_nec"], strict[cid]["tests"]["layer_nec"]
        # the same prompts and values; only what passes follows the threshold
        assert (a["n"], a["median"], b["tau"]) == (b["n"], b["median"], 5.0)
        assert b["n_pass"] <= a["n_pass"] and (b["pass"] or 0) <= (a["pass"] or 0)
        lowered += b["n_pass"] < a["n_pass"]
        # the other tests keep the thresholds the span-local world records
        assert detail["tests"]["nec"] == strict[cid]["tests"]["nec"]
        assert detail["tests"]["suff"] == strict[cid]["tests"]["suff"]
    assert lowered  # the fixture has layer-necessity KLs between 0.7 and 5
    for bad in (0, -1.0, float("nan"), float("inf"), True, "0.7"):
        with pytest.raises(lw.BuildError, match="--tau-layer must be a positive number"):
            build(world, tmp_path / f"bad-{len(str(bad))}", tau_layer=bad)


def test_tau_layer_on_the_command_line(world, tmp_path):
    out = tmp_path / "rel"
    args = ["local", "build", "--world", str(world), "--out", str(out), "--geometry", GEOMETRY]
    result = runner.invoke(
        app, [*args, "--gammas", "all", "--min-prompts", "1", "--tau-layer", "1.5"], catch_exceptions=False
    )
    assert result.exit_code == 0, result.output
    assert json.loads((out / "local-release.json").read_text("utf-8"))["thresholds"]["tau_layer"] == 1.5
    result = runner.invoke(app, [*args, "--out", str(tmp_path / "o2"), "--tau-layer", "-1"])
    error = " ".join(result.stderr.split())
    assert result.exit_code == 1 and "--tau-layer must be a positive number" in error


def test_command_line_errors_are_one_readable_line(world, tmp_path):
    result = runner.invoke(
        app, ["local", "build", "--world", str(tmp_path / "w"), "--out", str(tmp_path / "o")]
    )
    assert result.exit_code == 1 and "error:" in result.stderr and "Traceback" not in result.output
    result = runner.invoke(
        app, ["local", "build", "--world", str(world), "--out", str(tmp_path / "o"), "--min-prompts", "1"]
    )
    assert result.exit_code == 1 and "does not fit this world" in " ".join(result.stderr.split())
    result = runner.invoke(app, ["local", "check", str(tmp_path)])
    assert result.exit_code == 1 and "no local-release.json" in " ".join(result.stderr.split())


def test_no_network_and_no_pipeline_imports():
    """The builder needs numpy and the standard library only (torch, safetensors and the pipeline stay out)."""
    source = Path(lw.__file__).read_text("utf-8")
    for name in (
        "import torch",
        "import safetensors",
        "neuron_communities.",
        "from neuron_communities",
        "httpx",
    ):
        assert name not in source
    assert os.environ.get(lw.GEOMETRY_ENV) is None


# --------------------------------------------------------------------------- a world of the real pipeline

#: A Python with torch and the pipeline (``neuron_communities``) for the slow test; read here because the
#: tests' fixtures clear every NC_* variable.
PIPELINE_PYTHON = os.environ.get("NC_TEST_PIPELINE_PYTHON") or sys.executable


@pytest.mark.slow
def test_a_world_of_the_pipelines_smoke_test(tmp_path):
    """The pipeline's own smoke test (a random two-layer model, CPU) leaves a world; build and serve it.

    Run with ``pytest -m slow``; ``NC_TEST_PIPELINE_PYTHON`` names a Python that has torch and the pipeline
    when this one has not.
    """
    import subprocess

    from nc_interface.config import Settings
    from nc_interface.search import SearchQuery
    from nc_interface.service import Communities

    repo = Path(__file__).resolve().parents[2]
    smoke = repo / "tests" / "test_smoke.py"
    probe = subprocess.run(
        [PIPELINE_PYTHON, "-c", "import torch, neuron_communities"], cwd=repo, capture_output=True
    )
    if probe.returncode != 0 or not smoke.is_file():
        pytest.skip("needs a Python with torch and neuron_communities (NC_TEST_PIPELINE_PYTHON)")
    base = tmp_path / "smoke"
    done = subprocess.run(
        [PIPELINE_PYTHON, "-m", "pytest", "-q", "-p", "no:cacheprovider", str(smoke), "-k", "not tokens_stage",
         f"--basetemp={base}"],
        cwd=repo, capture_output=True, text=True, timeout=3600,
    )  # fmt: skip
    assert done.returncode == 0, done.stdout[-3000:] + done.stderr[-3000:]
    world = base / "nc_smoke0" / "world"
    out = tmp_path / "release"
    result = lw.build(world, out, geometry="2x64", gammas=None, min_prompts=1, name="smoke")
    assert result.communities > 0 and result.gammas
    report = check_release(out)
    assert report["ok"], report["problems"]
    nc = Communities(Settings(data_dir=tmp_path / "data", local_release=out))
    try:
        info = nc.info()
        assert info["source"] == "local:smoke" and info["communities"] == result.communities
        assert info["local"]["decoded"] is False and info["network_requests"] == 0
        first = nc.search(SearchQuery(q="class:unlabelled", limit=1)).hits[0].community
        detail = nc.community(first.id)
        assert detail.prompts and detail.neurons and detail.url is None
    finally:
        nc.close()
