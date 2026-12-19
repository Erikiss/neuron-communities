"""A local release served through :class:`~nc_interface.local.LocalSource`: the service, the REST API and
the command line, without any network.

The release is built once from the synthetic world of tests/localworld_fixture.py (numpy is needed to
build it; serving it needs no numpy, which :func:`test_serving_needs_no_numpy` checks).
"""

from __future__ import annotations

import errno
import json
import logging
import os
import shutil
import socket
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path

import pytest
import respx
from typer.testing import CliRunner

from nc_interface.catalog import NotFound
from nc_interface.cli import app
from nc_interface.config import RESEARCH_URL, Settings
from nc_interface.local import (
    LOCAL_MIRROR_REFUSAL,
    LocalReleaseError,
    LocalSource,
    check_release,
    validate_manifest,
)
from nc_interface.models import display_name
from nc_interface.search import SearchQuery
from nc_interface.service import Communities, MirrorRequest, open_source
from nc_interface.upstream import ABSENT, DAMAGED, PRESENT, STORAGE_TROUBLE, DamagedFile

from .conftest import serve

np = pytest.importorskip("numpy")  # to build the release only

from nc_interface import localworld as lw  # noqa: E402

from .localworld_fixture import GEOMETRY, make_world  # noqa: E402

runner = CliRunner()
#: Communities of the fixture's release: id -> gamma (``--gammas all``).
GAMMAS = {"0": 64, "1": 64, "2": 64, "3": 256, "4": 0.5, "5": 1024, "6": 256}


@pytest.fixture(scope="module")
def built(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("localsource")
    make_world(root)
    out = root / "release"
    lw.build(root / "world", out, name="fx", geometry=GEOMETRY, min_prompts=1, gammas=None)
    return out


def snapshot(directory: Path) -> dict[str, tuple[int, int, bytes]]:
    return {
        str(p.relative_to(directory)): (p.stat().st_size, p.stat().st_mtime_ns, p.read_bytes())
        for p in sorted(directory.rglob("*"))
        if p.is_file()
    }


@pytest.fixture
def no_http() -> Iterator[respx.MockRouter]:
    """Every request of httpx fails here; the test ends by checking that none was even tried."""
    with respx.mock(assert_all_mocked=True, assert_all_called=False) as mock:
        yield mock
        assert mock.calls.call_count == 0


@pytest.fixture
def lnc(built: Path, tmp_path: Path, no_http: respx.MockRouter) -> Iterator[Communities]:
    service = Communities(Settings(data_dir=tmp_path / "data", local_release=built))
    yield service
    service.close()


def copy_of(built: Path, tmp_path: Path) -> Path:
    target = tmp_path / "copy"
    shutil.copytree(built, target)
    return target


def service_on(release: Path, tmp_path: Path) -> Communities:
    return Communities(Settings(data_dir=tmp_path / "data", local_release=release))


# --------------------------------------------------------------------------- settings


def test_a_local_release_is_offline_and_alone(built, tmp_path, monkeypatch):
    s = Settings(data_dir=tmp_path, local_release=built)
    assert s.is_local and s.local_release == built.resolve()
    assert s.offline and not s.allow_remote_fetch and not s.allow_mirror and not s.discover_release
    with pytest.raises(ValueError, match="one process serves one release"):
        Settings(release_url="https://example.org/release/", local_release=built)
    monkeypatch.setenv("NC_LOCAL_RELEASE", str(built))
    assert Settings.from_env().local_release == built.resolve()
    assert isinstance(open_source(Settings.from_env()), LocalSource)
    monkeypatch.setenv("NC_RELEASE_URL", "https://example.org/release/")
    with pytest.raises(ValueError, match="NC_LOCAL_RELEASE"):
        Settings.from_env()
    monkeypatch.delenv("NC_LOCAL_RELEASE")
    assert not Settings.from_env().is_local


def test_what_is_no_local_release_is_refused(tmp_path, built):
    with pytest.raises(LocalReleaseError, match="no local-release.json"):
        LocalSource(root=tmp_path)
    with pytest.raises(LocalReleaseError, match="is no directory"):
        LocalSource(root=tmp_path / "missing")
    with pytest.raises(LocalReleaseError, match="no local-release.json"):
        Communities(Settings(data_dir=tmp_path / "data", local_release=tmp_path))
    release = copy_of(built, tmp_path)
    manifest = json.loads((release / "local-release.json").read_text())
    (release / "local-release.json").write_text(json.dumps({**manifest, "format": "nc-local-release/9"}))
    with pytest.raises(LocalReleaseError, match="format"):
        LocalSource(root=release)
    assert validate_manifest(manifest) == []
    assert any("release_id" in p for p in validate_manifest({**manifest, "release_id": "local-other"}))
    assert any("geometry" in p for p in validate_manifest({**manifest, "geometry": {"n_layers": 0}}))


# --------------------------------------------------------------------------- the service


def test_info_of_a_local_release(lnc, built):
    info = lnc.info()
    manifest = json.loads((built / "local-release.json").read_text())
    assert list(info)[0] == "source"
    assert info["source"] == "local:fx" and info["release_id"] == "local-fx"
    assert info["release_url"] is None and info["explorer_url"] is None
    assert info["research_url"] == RESEARCH_URL
    assert info["model"] == "4 layers x 32 MLP neurons"
    assert info["local"] == {
        "name": "fx",
        "built_at": manifest["built_at"],
        "decoded": False,
        "caps": manifest["caps"],
    }
    assert info["thresholds"] == manifest["thresholds"]
    assert (info["offline"], info["remote_fetch"], info["network_requests"]) == (True, False, 0)
    assert info["mirror"]["allowed"] is False
    assert info["mirror"]["complete"] is True and info["mirror"]["mirrored"] == 7
    assert info["communities"] == 7 and info["gammas"] == [0.5, 64, 256, 1024] and info["layers"] == [0, 3]
    assert [c["id"] for c in info["classes"]] == ["unlabelled"]
    assert info["classes"][0]["name"] == "no label yet" and info["classes"][0]["count"] == 7
    assert info["neurons"]["always_on_hubs"] == 2 and info["neurons"]["communities_indexed"] == 7
    text = json.dumps(info)
    assert str(built.parent) not in text and "pytest-" not in text  # no path of the server's filesystem


def test_unlabelled_communities_are_named_by_their_id(lnc):
    c = lnc.community("4")
    assert (c.id, c.name, c.class_id, c.class_name, c.description) == (
        "4",
        "",
        "unlabelled",
        "no label yet",
        "",
    )
    assert c.gamma == 0.5 and isinstance(lnc.community("0").gamma, int)
    assert c.url is None and lnc.catalog.get("4").url is None
    assert display_name(c) == "unlabelled community 4"
    assert display_name(c, "de") == "Community 4 ohne Label"
    assert c.prompts and all(p.text for p in c.prompts)
    raw = lnc.raw("4")
    assert len(raw["member_key"]) == 40 and raw["format"] == "compact-v2"


def test_search_filters_of_a_local_release(lnc):
    def ids(q: str, **kw: object) -> list[str]:
        return [h.community.id for h in lnc.search(SearchQuery(q=q, limit=100, **kw)).hits]

    assert ids("gamma:0.5") == ["4"]
    assert sorted(ids("gamma:64")) == ["0", "1", "2"]
    assert sorted(ids("class:unlabelled"), key=int) == list(GAMMAS)
    assert ids("class:ohne-label") == ids("class:unlabelled")
    in_layer_3 = sorted(
        (c.id for c in lnc.catalog if c.main_span.layers[0] <= 3 <= c.main_span.layers[-1]), key=int
    )
    assert sorted(ids("layer:3"), key=int) == in_layer_3 and in_layer_3
    by_gamma = ids("", sort="gamma")
    assert [GAMMAS[i] for i in by_gamma] == sorted(GAMMAS[i] for i in by_gamma)
    facets = lnc.search(SearchQuery(q="", facets=True)).facets
    assert facets["classes"] == {"unlabelled": 7}
    assert list(facets["gammas"].items()) == [("0.5", 1), ("64", 3), ("256", 2), ("1024", 1)]


def test_neurons_within_the_geometry(lnc, built):
    report = lnc.neuron("L0:7")
    assert [c.id for c in report.communities] == ["4"] and not report.always_on
    assert lnc.neuron("L1:5").always_on  # one of the fixture's two hubs
    for ref in ("L4:0", "L0:32"):  # the model has 4 layers of 32 neurons
        with pytest.raises(ValueError, match="out of range"):
            lnc.neuron(ref)
    overlap = lnc.overlap("4")
    assert overlap.community.id == "4"


def test_mirror_jobs_and_plans_are_refused(lnc):
    assert not lnc.mirror_jobs_allowed
    for call in (lnc.plan_mirror, lnc.mirror_job_plan, lnc.mirror_in_background, lnc.mirror):
        with pytest.raises(PermissionError) as err:
            call(MirrorRequest(all=True))
        assert str(err.value) == LOCAL_MIRROR_REFUSAL
    assert lnc.jobs.list() == []


def test_the_deep_index_is_cached_in_the_data_directory(built, tmp_path, no_http):
    before = snapshot(built)
    nc = service_on(built, tmp_path)
    try:
        assert nc.neuron("L0:7").communities
        nc.deep.save()
    finally:
        nc.close()
    caches = list((tmp_path / "data" / "local").iterdir())
    assert len(caches) == 1 and caches[0].name.startswith("local-fx-")
    assert (caches[0] / "deep-index.json.gz").is_file()
    assert snapshot(built) == before  # the release itself is never written to
    again = service_on(built, tmp_path)
    try:
        assert [c.id for c in again.neuron("L0:7").communities] == ["4"]
    finally:
        again.close()


# --------------------------------------------------------------------------- files of the release


def test_only_files_of_the_release_are_read(lnc):
    source = lnc.source
    for bad in ("local-release.json", "communities/../local-release.json", "../index.json",
                "communities/x/../4.json", "/etc/passwd", "communities/4.txt", "deep-index.json.gz"):  # fmt: skip
        with pytest.raises(ValueError):
            source.get_bytes(bad)
    for bad in ("../4", "4/../5", "..", "4.json", "", "a b"):
        with pytest.raises(ValueError):
            source.get_community_file(bad)
    assert source.status("communities/4.json") == PRESENT
    assert source.status("communities/77.json") == ABSENT
    assert source.get_community_file("77") is None
    assert source.can_fetch() is False and "nothing is downloaded" in source.no_fetch_reason()
    with pytest.raises(ValueError, match="not a community id"):
        lnc.community("../local-release")
    with pytest.raises(NotFound):
        lnc.community("77")


def test_a_link_out_of_the_release_is_not_read(built, tmp_path, no_http):
    release = copy_of(built, tmp_path)
    secret = tmp_path / "outside.json"
    secret.write_text(json.dumps({"id": "3", "secret": True}))
    (release / "communities" / "3.json").unlink()
    (release / "communities" / "3.json").symlink_to(secret)
    nc = service_on(release, tmp_path)
    try:
        assert nc.source.status("communities/3.json") == DAMAGED
        with pytest.raises(DamagedFile, match="leads outside the release"):
            nc.community("3")
        with serve(nc) as client:
            r = client.get("/api/v1/communities/3")
            assert r.status_code == 503 and r.json()["error"] == "damaged"
            assert str(tmp_path) not in r.text and "secret" not in r.text
        assert any("leads outside" in p for p in check_release(release)["problems"])
    finally:
        nc.close()
    # the directory communities/ itself linked elsewhere
    other = tmp_path / "other"
    shutil.move(str(release / "communities"), str(other))
    (release / "communities").symlink_to(other, target_is_directory=True)
    assert LocalSource(root=release).status("communities/4.json") == DAMAGED


def _unreadable(monkeypatch: pytest.MonkeyPatch, *paths: Path) -> None:
    """The operating system refuses to open these files, as for a file of another user with mode 600."""
    real_open = os.open
    refused = {str(p.resolve()) for p in paths}

    def guarded(path, flags, *args, **kwargs):
        if os.fspath(path) in refused:
            raise PermissionError(errno.EACCES, "Permission denied", os.fspath(path))
        return real_open(path, flags, *args, **kwargs)

    monkeypatch.setattr(os, "open", guarded)


def test_a_file_this_server_may_not_read_is_storage_trouble_not_a_link(
    built, tmp_path, no_http, monkeypatch, caplog
):
    # Before: EACCES was reported as 503 damaged "leads outside the release (a symbolic link)", /healthz said
    # 200 and nothing was logged, so the operator went looking for links that were never there.
    release = copy_of(built, tmp_path)
    _unreadable(monkeypatch, release / "communities" / "4.json")
    nc = service_on(release, tmp_path)
    try:
        with serve(nc) as client, caplog.at_level(logging.ERROR, logger="nc_interface"):
            r = client.get("/api/v1/communities/4")
            assert (r.status_code, r.json()) == (503, {"error": "storage", "detail": STORAGE_TROUBLE})
            assert "communities/4.json" in caplog.text and str(release) not in r.text
            assert client.get("/healthz").status_code == 200  # one file: the release itself is served
            assert client.get("/api/v1/communities/3").status_code == 200
    finally:
        nc.close()
    assert "communities/4.json cannot be read: Permission denied" in check_release(release)["problems"]
    _unreadable(monkeypatch, release / "index.json")
    caplog.clear()
    nc = service_on(release, tmp_path)
    try:
        with serve(nc) as client, caplog.at_level(logging.ERROR, logger="nc_interface"):
            r = client.get("/api/v1/search", params={"q": "x"})
            assert (r.status_code, r.json()) == (503, {"error": "storage", "detail": STORAGE_TROUBLE})
            health = client.get("/healthz")
            assert health.status_code == 503 and health.json()["error"] == "storage"
            assert f"{release.resolve() / 'index.json'}" in caplog.text
    finally:
        nc.close()
    assert check_release(release)["problems"] == ["index.json cannot be read: Permission denied"]


def test_a_directory_this_server_may_not_enter_is_storage_trouble(built, tmp_path, no_http):
    release = copy_of(built, tmp_path)
    communities = release / "communities"
    communities.chmod(0o600)  # listed, but not entered
    try:
        try:
            (communities / "4.json").stat()
        except PermissionError:
            pass
        else:
            pytest.skip("this user may enter any directory (root with CAP_DAC_READ_SEARCH)")
        nc = service_on(release, tmp_path)
        try:
            with serve(nc) as client:
                r = client.get("/api/v1/communities/4")
                assert (r.status_code, r.json()["error"]) == (503, "storage")
                # The index loads, but not the details the warm-up reads: no data route can answer, so the
                # health check fails as well (README, 503 storage).
                health = client.get("/healthz")
                assert (health.status_code, health.json()["error"]) == (503, "storage")
        finally:
            nc.close()
    finally:
        communities.chmod(0o755)


def test_missing_damaged_and_absent_files(built, tmp_path, no_http):
    release = copy_of(built, tmp_path)
    (release / "communities" / "2.json").unlink()
    (release / "communities" / "5.json").write_text("{not json")
    nc = service_on(release, tmp_path)
    try:
        with serve(nc) as client:
            r = client.get("/api/v1/communities/2")
            assert r.status_code == 404 and "no detail file" in r.json()["detail"]
            r = client.get("/api/v1/communities/5")
            assert r.status_code == 503 and r.json()["error"] == "damaged"
            assert "communities/5.json" in r.json()["detail"] and "'fx'" in r.json()["detail"]
            assert str(release) not in r.text
            assert client.get("/api/v1/communities/4").status_code == 200
        # a local release mirrors nothing: the note says to build it again, not to mirror with consent
        note = nc.neuron("L0:1").note
        assert note.startswith(
            "neuron look-ups cover only the 5 of 7 communities whose detail files can be read"
        )
        assert "communities local build" in note and "Goodfire" not in note and "mirror" not in note
        assert nc.mirror_status()["complete"] is False
    finally:
        nc.close()
    report = check_release(release)
    assert not report["ok"]
    assert any("2.json is missing" in p for p in report["problems"])
    assert any("5.json" in p and "not valid JSON" in p for p in report["problems"])
    (release / "index.json").unlink()
    nc = service_on(release, tmp_path)
    try:
        with pytest.raises(DamagedFile, match="has no index.json; build it again"):
            nc.info()
    finally:
        nc.close()


def test_similarity_in_an_unlabelled_release_says_why_it_is_empty(lnc):
    hits, note = lnc.similar_with_note("4")
    assert hits == [] and note.startswith("community 4 has no label or description to compare")
    assert note.endswith("the communities of this release are unlabelled, so there is nothing to compare yet")
    with serve(lnc) as client:
        r = client.get("/api/v1/similar", params={"community": "4"})
        assert r.json() == [] and r.headers["x-nc-note"] == note
        r = client.get("/api/v1/similar", params={"text": "plural nouns"})
        assert r.json() == [] and r.headers["x-nc-note"].startswith("no community's label or description")


def test_the_command_line_says_why_nothing_is_similar(built, tmp_path, no_http):
    # An empty table is no answer at all: stderr says why, and how a local release gets labels.
    for args, why in (
        (["similar", "4"], "community 4 has no label or description to compare"),
        (
            ["similar", "--text", "plural nouns"],
            "no community's label or description shares a word with this text",
        ),
    ):
        result = cli("--local", str(built), *args, data_dir=tmp_path / "data")
        said = " ".join(result.stderr.split())
        assert result.exit_code == 0 and why in said, result.output
        assert "the communities of this release are unlabelled" in said
        assert "labels come into a local release with communities local build --labels" in said
    result = cli("--local", str(built), "similar", "4", "--json", data_dir=tmp_path / "data")
    assert result.exit_code == 0 and json.loads(result.stdout) == []


def test_a_changed_file_is_read_again(built, tmp_path, no_http):
    release = copy_of(built, tmp_path)
    nc = service_on(release, tmp_path)
    try:
        assert nc.raw("4")["name"] == ""
        path = release / "communities" / "4.json"
        raw = json.loads(path.read_text())
        raw["description"] = "changed on disk"
        path.write_text(json.dumps(raw))
        os.utime(path, ns=(1, 1))
        assert nc.source.get_community_file("4")["description"] == "changed on disk"
    finally:
        nc.close()


# --------------------------------------------------------------------------- the REST API


def test_rest_api_on_a_local_release(lnc, built):
    with serve(lnc) as client:
        info = client.get("/api/v1/info").json()
        assert info["source"] == "local:fx" and info["release_id"] == "local-fx"
        assert info["release_url"] is None and info["explorer_url"] is None
        assert info["local"]["name"] == "fx" and info["research_url"] == RESEARCH_URL
        assert str(built.parent) not in json.dumps(info)

        def hits(**params: str) -> list[str]:
            r = client.get("/api/v1/search", params={"limit": "100", **params})
            assert r.status_code == 200, r.text
            return [h["community"]["id"] for h in r.json()["hits"]]

        assert hits(q="gamma:0.5") == ["4"]
        assert sorted(hits(q="class:unlabelled"), key=int) == list(GAMMAS)
        assert hits(q="layer:0..3") and set(hits(q="layer:3")) <= set(GAMMAS)
        assert [GAMMAS[i] for i in hits(sort="gamma")] == sorted(GAMMAS.values())

        c = client.get("/api/v1/communities/4").json()
        assert (c["name"], c["class_id"], c["url"], c["gamma"]) == ("", "unlabelled", None, 0.5)
        assert client.get("/api/v1/communities/0").json()["gamma"] == 64
        assert client.get("/api/v1/communities/4/summary").json()["url"] is None
        assert len(client.get("/api/v1/communities/4/raw").json()["member_key"]) == 40

        r = client.get("/api/v1/neurons/L0:7")
        assert [x["id"] for x in r.json()["communities"]] == ["4"]
        assert client.get("/api/v1/neurons/L4:0").status_code == 400
        assert client.get("/api/v1/communities/..%2F..%2Fetc%2Fpasswd").status_code == 404

        lines = client.get("/api/v1/export", params={"q": "class:unlabelled", "format": "ndjson"}).text
        rows = [json.loads(line) for line in lines.splitlines()]
        assert len(rows) == 7 and all(row["url"] is None for row in rows)
        csv_text = client.get("/api/v1/export", params={"format": "csv"}).text
        assert "None" not in csv_text and str(built) not in csv_text

        assert client.get("/api/v1/mirror").json()["allowed"] is False
        for path in ("/api/v1/mirror", "/api/v1/mirror/plan"):
            r = client.post(path, json={"all": True})
            assert r.status_code == 403, r.text
            assert r.json() == {"error": "forbidden", "detail": LOCAL_MIRROR_REFUSAL}
        assert client.get("/api/v1/mirror/jobs").json() == {"jobs": []}


def test_the_list_pages_request_while_the_reader_types_is_answered(lnc):
    # The list page searches while the reader types and sends the text as it is, every gamma in the gamma
    # parameter (web/js/state.js apiParams, tests/web_state.mjs): "plural OR" on the way to "plural OR verb" with
    # gamma 0.5 selected.  Added to the text as gamma:0.5, the gamma made it a 400 about a filter never typed.
    with serve(lnc) as client:
        for q in ("plural OR", "OR plural", "plural NOT", "NOT", "OR"):
            r = client.get("/api/v1/search", params={"q": q, "gamma": "0.5", "limit": "100"})
            assert r.status_code == 200, (q, r.text)
        r = client.get("/api/v1/search", params={"q": "OR", "gamma": "0.5,64", "limit": "100"})
        assert sorted(h["community"]["id"] for h in r.json()["hits"]) == ["0", "1", "2", "4"]
        assert client.get("/api/v1/search", params={"q": "plural OR gamma:0.5"}).status_code == 400


# --------------------------------------------------------------------------- the command line


def cli(*args: str, data_dir: Path, **env: str | None):
    base = {"NC_DATA_DIR": str(data_dir), "NC_RELEASE_URL": None, "NC_LOCAL_RELEASE": None}
    return runner.invoke(app, list(args), env={**base, **env}, catch_exceptions=False)


#: What a crafted release tries to do to a terminal: erase and fake lines, a hidden link (OSC 8), a write to
#: the clipboard (OSC 52), a full reset; C1 codes (OSC, DCS) and a backspace as in Goodfire's own text.
ESCAPES = (
    "\x1b[2K\x1b[1A\x1b[31mFAKE\x1b[0m \x1b]8;;https://evil.example/\x1b\\click\x1b]8;;\x1b\\ "
    "\x1b]52;c;ZWNobyBwd25lZA==\x07 \x9d\x90+\x08eta \x1bc end"
)


def crafted(built: Path, tmp_path: Path) -> Path:
    """A copy of the release whose community 4 carries terminal control codes in its name and description."""
    release = copy_of(built, tmp_path)
    index_path = release / "index.json"
    index = json.loads(index_path.read_text())
    for entry in index["communities"]:
        if entry["id"] == "4":
            entry["name"] = f"Plural {ESCAPES}"
    index_path.write_text(json.dumps(index))
    detail_path = release / "communities" / "4.json"
    raw = json.loads(detail_path.read_text())
    raw.update(name=f"Plural {ESCAPES}", description=f"desc {ESCAPES}")
    detail_path.write_text(json.dumps(raw))
    return release


def test_the_command_line_never_prints_the_control_codes_of_a_release(built, tmp_path, no_http):
    release = crafted(built, tmp_path)
    env = {"NC_LOCAL_RELEASE": str(release), "data_dir": tmp_path / "data"}
    for args in (
        ("show", "4", "--format", "txt"),
        ("show", "4", "--format", "md"),
        ("show", "4", "--format", "json"),
        ("show", "4", "--format", "raw"),
        ("search", "Plural"),
        ("search", "Plural", "--md"),
        ("search", "Plural", "--json"),
        ("export", "Plural", "--format", "ndjson"),
        ("export", "Plural", "--format", "csv"),  # stdout is no file here: a pipe such as | head, a terminal
        ("export", "Plural", "--format", "md"),
    ):
        result = cli(*args, **env)
        assert result.exit_code == 0, result.output
        for code in ("\x1b", "\x9d", "\x90", "\x08", "\x07"):
            assert code not in result.output, (args, result.output)
    shown = cli("show", "4", "--format", "txt", **env).stdout
    assert (
        "Plural ⟨U+001B⟩[2K⟨U+001B⟩[1A⟨U+001B⟩[31mFAKE" in shown and "⟨U+009D⟩⟨U+0090⟩+⟨U+0008⟩eta" in shown
    )
    # JSON keeps its meaning (escapes instead of raw codes), a file keeps every byte
    assert json.loads(cli("show", "4", "--format", "json", **env).stdout)["name"] == f"Plural {ESCAPES}"
    target = tmp_path / "4.txt"
    assert cli("show", "4", "--format", "txt", "-o", str(target), **env).exit_code == 0
    assert ESCAPES in target.read_text(encoding="utf-8")
    exported = tmp_path / "plural.csv"
    assert cli("export", "Plural", "-o", str(exported), **env).exit_code == 0
    assert ESCAPES in exported.read_text(encoding="utf-8")
    # `local check` names the codes instead of saying ok
    check = cli("local", "check", str(release), data_dir=tmp_path / "data")
    assert check.exit_code == 1 and "communities/4.json: name holds control characters" in check.stderr


@pytest.mark.parametrize(
    ("fmt", "kept", "piped_as"),
    [
        ("csv", ESCAPES, "Plural ⟨U+001B⟩[2K"),
        ("ndjson", "\x9d\x90", "\\u009d\\u0090"),  # JSON itself escapes C0 codes; C1 codes stay as they are
        ("md", "\x9d\x90", "⟨U+009D⟩⟨U+0090⟩"),
    ],
)
def test_an_export_redirected_into_a_file_keeps_every_byte(built, tmp_path, fmt, kept, piped_as):
    """`export > FILE` is a file like -o FILE: the text of the release as it is, control codes included."""
    # Before: NDJSON on stdout always had \u escapes, also in a file: `> FILE` and -o FILE differed.
    release = crafted(built, tmp_path)
    env = {k: v for k, v in os.environ.items() if not k.startswith("NC_")}
    env.update(NC_DATA_DIR=str(tmp_path / "data"), NC_LOCAL_RELEASE=str(release), NC_OFFLINE="1")
    run = [sys.executable, "-c", "from nc_interface.cli import app; app()", "export", "Plural", "-f", fmt]
    run += ["--details"] if fmt != "csv" else []
    exported, written = tmp_path / f"redirected.{fmt}", tmp_path / f"written.{fmt}"
    with exported.open("wb") as stdout:
        done = subprocess.run(run, stdout=stdout, stderr=subprocess.PIPE, text=True, env=env, timeout=120)
    assert done.returncode == 0, done.stderr
    assert kept in exported.read_text(encoding="utf-8")
    to_file = subprocess.run([*run, "-o", str(written)], capture_output=True, text=True, env=env, timeout=120)
    assert to_file.returncode == 0, to_file.stderr
    assert exported.read_bytes() == written.read_bytes()  # byte for byte
    # the same export into a pipe (| head, | cat) shows the codes instead of sending them on
    piped = subprocess.run(run, capture_output=True, text=True, env=env, timeout=120)
    assert piped.returncode == 0, piped.stderr
    assert piped_as in piped.stdout
    for code in ("\x1b", "\x07", "\x9d", "\x90"):
        assert code not in piped.stdout, code
    if fmt == "ndjson":  # the same JSON, written with escapes
        assert [json.loads(line) for line in piped.stdout.splitlines()] == [
            json.loads(line) for line in exported.read_text(encoding="utf-8").splitlines()
        ]


@pytest.mark.skipif(sys.platform == "win32", reason="/dev/stdout and a socket as stdout are POSIX")
@pytest.mark.parametrize("name", ["-", "/dev/stdout"])
def test_an_export_to_stdout_by_name_goes_where_stdout_goes(built, tmp_path, name):
    # Before: -o /dev/stdout opened the file behind stdout anew (Linux, with O_TRUNC and an offset of its own):
    # `>> log` lost what the log held, with `> f 2>&1` the closing "wrote ..." line overwrote the start of the
    # export, and a socket as stdout (a service's journal, a program that runs this one) ended in a traceback.
    release = crafted(built, tmp_path)  # control codes stay as they are (exact bytes)
    env = {k: v for k, v in os.environ.items() if not k.startswith("NC_")}
    env.update(NC_DATA_DIR=str(tmp_path / "data"), NC_LOCAL_RELEASE=str(release), NC_OFFLINE="1")
    run = [sys.executable, "-c", "from nc_interface.cli import app; app()", "export", "Plural", "-f", "csv"]
    reference = tmp_path / "reference.csv"
    done = subprocess.run([*run, "-o", str(reference)], capture_output=True, env=env, timeout=120)
    assert done.returncode == 0, done.stderr
    expected = reference.read_bytes()
    assert ESCAPES.encode() in expected
    log = tmp_path / "log.csv"  # >> log
    log.write_bytes(b"what the log held\n")
    with log.open("ab") as out:
        done = subprocess.run([*run, "-o", name], stdout=out, stderr=subprocess.PIPE, env=env, timeout=120)
    assert done.returncode == 0, done.stderr
    assert log.read_bytes() == b"what the log held\n" + expected
    both = tmp_path / "both.csv"  # > both 2>&1
    with both.open("wb") as out:
        done = subprocess.run([*run, "-o", name], stdout=out, stderr=subprocess.STDOUT, env=env, timeout=120)
    assert done.returncode == 0 and both.read_bytes() == expected
    ours, theirs = socket.socketpair()  # a socket
    with ours:
        with theirs:
            child = subprocess.Popen([*run, "-o", name], stdout=theirs, stderr=subprocess.PIPE, env=env)
        received = b""
        while chunk := ours.recv(1 << 16):
            received += chunk
        _, errors = child.communicate(timeout=120)
    assert child.returncode == 0, errors
    assert received == expected


def _export_run(built: Path, tmp_path: Path, fmt: str = "csv") -> tuple[list[str], dict[str, str], bytes]:
    """The command of a CSV export of the crafted release (control codes stay as they are), its environment and
    the bytes that -o FILE writes for it."""
    release = crafted(built, tmp_path)
    env = {k: v for k, v in os.environ.items() if not k.startswith(("NC_", "PYTHONIOENCODING"))}
    env.update(NC_DATA_DIR=str(tmp_path / "data"), NC_LOCAL_RELEASE=str(release), NC_OFFLINE="1")
    run = [sys.executable, "-c", "from nc_interface.cli import app; app()", "export", "Plural", "-f", fmt]
    reference = tmp_path / f"reference.{fmt}"
    done = subprocess.run([*run, "-o", str(reference)], capture_output=True, env=env, timeout=120)
    assert done.returncode == 0, done.stderr
    return run, env, reference.read_bytes()


@pytest.mark.skipif(sys.platform == "win32", reason="/dev/stderr and /dev/fd/N are POSIX")
@pytest.mark.parametrize(
    "name", ["/dev/stderr", "/dev/fd/2", "/proc/self/fd/2", "/dev/fd/N", "/proc/self/fd/N"]
)
def test_an_export_to_another_descriptor_by_name_goes_where_it_goes(built, tmp_path, name):
    # Before: only the names of standard output were written to their descriptor; -o /dev/stderr, /dev/fd/2
    # or /dev/fd/3 opened the file behind it anew (Linux, with O_TRUNC): `2>> log` lost what the log held, and
    # the closing "wrote ..." line landed in the data.
    if name.startswith("/proc/") and not Path("/proc/self/fd").is_dir():
        pytest.skip("no /proc")
    run, env, expected = _export_run(built, tmp_path)
    log = tmp_path / "log.csv"
    log.write_bytes(b"what the log held\n")
    with log.open("ab") as appended:
        if name.endswith("/N"):  # a descriptor of its own, e.g. 3>> log
            fd = appended.fileno()
            done = subprocess.run(
                [*run, "-o", name[:-1] + str(fd)], capture_output=True, pass_fds=(fd,), env=env, timeout=120
            )
            assert done.stderr == b""
        else:  # 2>> log
            done = subprocess.run(
                [*run, "-o", name], stdout=subprocess.PIPE, stderr=appended, env=env, timeout=120
            )
            assert done.stdout == b""
    assert done.returncode == 0
    assert log.read_bytes() == b"what the log held\n" + expected  # appended, and no "wrote" line in it
    # a descriptor that is not open is one red line, as a path that cannot be written
    closed = subprocess.run([*run, "-o", "/dev/fd/9"], capture_output=True, text=True, env=env, timeout=120)
    assert closed.returncode == 1 and closed.stdout == ""
    assert " ".join(closed.stderr.split()) == "error: cannot write /dev/fd/9: Bad file descriptor"


def _cli_env(built: Path, tmp_path: Path, *, buffered: bool) -> dict[str, str]:
    """The environment of a ``communities`` process on a crafted local release.  ``buffered``: its standard
    output is block-buffered, as in any shell (PYTHONUNBUFFERED, which some environments set, unset)."""
    release = crafted(built, tmp_path)
    env = {k: v for k, v in os.environ.items() if not k.startswith("NC_") and k != "PYTHONUNBUFFERED"}
    env.update(NC_DATA_DIR=str(tmp_path / "data"), NC_LOCAL_RELEASE=str(release), NC_OFFLINE="1")
    if not buffered:
        env["PYTHONUNBUFFERED"] = "1"
    return env


@pytest.mark.skipif(sys.platform == "win32", reason="a pipe closed early (EPIPE) is POSIX")
@pytest.mark.parametrize("buffered", [True, False], ids=["buffered", "unbuffered"])
@pytest.mark.parametrize(
    "args",
    [
        ("export", "Plural", "-o", "-"),
        ("export", "Plural", "-o", "/dev/stdout"),
        ("export", "Plural", "-f", "md", "-o", "-"),
        ("export", "Plural"),  # as without -o
        ("export", "Plural", "-f", "ndjson"),
        ("show", "4", "-f", "txt", "-o", "-"),
        ("show", "4", "-f", "txt"),
        ("search", "Plural"),
        ("--help",),
    ],
)
def test_a_reader_that_stops_early_ends_the_command_quietly(built, tmp_path, args, buffered):
    # Before: `export -o - | head` (the way the README and the help name for the text as it is in a pipe) ended
    # with a red "error: cannot write -: Broken pipe".  And with the standard output block-buffered, as in any
    # shell, a plain `export | head` or `search … | head` noticed the closed pipe only at Python's own flush at
    # exit: status 120 and "Exception ignored … BrokenPipeError" on stderr.
    env = _cli_env(built, tmp_path, buffered=buffered)
    read, write = os.pipe()
    os.close(read)  # the reader is gone before the first byte (as `| head -1` after its line)
    try:
        done = subprocess.run(
            [sys.executable, "-c", "from nc_interface.cli import app; app()", *args],
            stdout=write,
            stderr=subprocess.PIPE,
            text=True,
            env=env,
            timeout=120,
        )
    finally:
        os.close(write)
    assert done.returncode == 1
    assert done.stderr == ""  # no red line, no traceback


@pytest.mark.skipif(not os.path.exists("/dev/full"), reason="needs /dev/full (a disk that is always full)")
@pytest.mark.parametrize(
    "args", [("export", "Plural"), ("export", "Plural", "-f", "md"), ("show", "4", "-f", "txt")]
)
def test_a_standard_output_that_fails_at_its_last_flush_is_one_red_line(built, tmp_path, args):
    # Before: with the text still in the buffer when the command ended (`show 4 -f txt > FILE` on a full disk, or
    # an export into a full device), the process ended with status 120 and "Exception ignored … OSError: [Errno
    # 28] No space left on device" on stderr, which reads like a crash.
    env = _cli_env(built, tmp_path, buffered=True)
    with open("/dev/full", "w") as full:
        done = subprocess.run(
            [sys.executable, "-c", "from nc_interface.cli import app; app()", *args],
            stdout=full,
            stderr=subprocess.PIPE,
            text=True,
            env=env,
            timeout=120,
        )
    assert done.returncode == 1
    said = " ".join(done.stderr.split())
    assert said.startswith("error: cannot write the standard output: No space left on device"), done.stderr
    assert "Traceback" not in done.stderr and "Exception ignored" not in done.stderr


@pytest.mark.parametrize("encoding", ["ascii", "cp1252"])
@pytest.mark.parametrize("fmt", ["csv", "ndjson", "md"])
def test_an_export_redirected_into_a_file_is_utf8_whatever_stdout_encodes(built, tmp_path, fmt, encoding):
    # Before: `export > FILE` wrote through sys.stdout in its encoding (PYTHONIOENCODING, a locale, or a code
    # page on Windows): it stopped at the first character that encoding lacks, with a partial file and status
    # 1, where -o FILE and -o - write UTF-8 and finish.
    run, env, expected = _export_run(built, tmp_path, fmt)
    exported = tmp_path / f"redirected.{fmt}"
    with exported.open("wb") as stdout:
        done = subprocess.run(
            run, stdout=stdout, stderr=subprocess.PIPE, env={**env, "PYTHONIOENCODING": encoding}, timeout=120
        )
    assert done.returncode == 0, done.stderr
    assert exported.read_bytes() == expected


def test_a_manifest_with_control_codes_is_refused(built, tmp_path, no_http):
    release = copy_of(built, tmp_path)
    manifest = json.loads((release / "local-release.json").read_text())
    for key, value in (
        ("built_at", "2026-12-17\x1b[1A\x1b[2Kok: verified"),
        ("caps", "caps \x1b]52;c;cm0=\x07"),
    ):
        assert any(
            f"{key} holds control characters" in p for p in validate_manifest({**manifest, key: value})
        )
    (release / "local-release.json").write_text(json.dumps({**manifest, "built_at": "2026\x9d"}))
    result = cli("--local", str(release), "info", data_dir=tmp_path / "data")
    assert result.exit_code == 1 and "built_at holds control characters" in result.stderr
    assert "\x9d" not in result.output


def test_command_line_on_a_local_release(built, tmp_path, no_http):
    data = tmp_path / "data"
    result = cli("--local", str(built), "info", data_dir=data)
    assert result.exit_code == 0, result.output
    text = " ".join(result.stdout.split())
    assert "4 layers x 32 MLP neurons · release local-fx" in text
    assert "local release fx" in text and "token ids (built without a tokenizer)" in text
    assert f"served read-only from {built} · nothing is downloaded" in text
    assert "coverage any" in text and "≥4 layers n/a" in text and "ASSIGN_CAP" in text
    as_json = json.loads(cli("--local", str(built), "info", "--json", data_dir=data).stdout)
    assert as_json["source"] == "local:fx" and as_json["release_url"] is None

    result = cli("search", "gamma:0.5", data_dir=data, NC_LOCAL_RELEASE=str(built))
    assert result.exit_code == 0 and "unlabelled community 4" in result.stdout

    result = cli("--local", str(built), "mirror", "--all", data_dir=data)
    assert result.exit_code == 1 and LOCAL_MIRROR_REFUSAL in " ".join(result.stderr.split())

    result = cli("--local", str(built), "status", data_dir=data)
    text = " ".join(result.stdout.split())
    assert result.exit_code == 0 and "release_id: local-fx" in text
    assert "none (a local release has nothing to download)" in text
    assert "release_url" not in text and "None" not in text  # a local release has no URL to show
    assert (
        json.loads(cli("--local", str(built), "status", "--json", data_dir=data).stdout)["release_url"]
        is None
    )

    result = cli("--local", str(built), "--release-url", "https://example.org/r/", "info", data_dir=data)
    assert result.exit_code == 1 and "give --local or --release-url, not both" in result.stderr

    result = cli("--local", str(tmp_path), "info", data_dir=data)
    assert result.exit_code == 1 and "no local-release.json" in " ".join(result.stderr.split())
    assert "Traceback" not in result.output


def test_serving_needs_no_numpy(built, tmp_path):
    """A built local release is served by the interface alone: numpy is only the builder's."""
    code = (
        "import sys\n"
        "sys.modules['numpy'] = None\n"  # importing numpy now fails
        "from nc_interface.config import Settings\n"
        "from nc_interface.service import Communities\n"
        "from nc_interface.search import SearchQuery\n"
        "from pathlib import Path\n"
        f"nc = Communities(Settings(data_dir=Path({str(tmp_path / 'd')!r}), local_release={str(built)!r}))\n"
        "assert nc.info()['source'] == 'local:fx'\n"
        "assert [h.community.id for h in nc.search(SearchQuery(q='gamma:0.5')).hits] == ['4']\n"
        "assert nc.neuron('L0:7').communities\n"
        "print('ok')\n"
    )
    env = {k: v for k, v in os.environ.items() if not k.startswith("NC_")}
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, timeout=120)
    assert done.returncode == 0 and done.stdout.strip() == "ok", done.stderr
