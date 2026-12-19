import gzip
import json
import os
import re
import shutil
import threading

import pytest
from pydantic import ValidationError

from nc_interface import deep as deep_module
from nc_interface import search as search_module
from nc_interface import service as service_module
from nc_interface.catalog import NotFound
from nc_interface.mirror import TYPICAL_DETAIL_BYTES, MirrorJobs
from nc_interface.search import SearchQuery
from nc_interface.service import NO_DETAIL_FILE, Communities, MirrorRequest, MirrorTooLarge
from nc_interface.upstream import PRESENT, UNKNOWN, DamagedFile, NotMirrored, UpstreamError

from . import fakerelease as fr
from .conftest import make_settings, wait_for

BIG_FILE = f"communities/{fr.BIG}.json"


def cids(items) -> list[str]:
    return [getattr(x, "community", x).id for x in items]


# --------------------------------------------------------------------------- one community


def test_a_community_is_fetched_once_and_then_read_from_the_mirror(nc, release):
    detail = nc.community(fr.BIG)
    assert (detail.id, detail.name, detail.class_name) == (fr.BIG, fr.DUPLICATE_NAME, "Grammar")
    assert detail.mirrored is True and len(detail.prompts) == detail.n_prompts_in_file == 6
    short = nc.community("#c/300101", max_prompts=2)
    assert [p.id for p in short.prompts] == ["p1000001", "p1000002"] and short.n_prompts_in_file == 6
    assert nc.community(fr.BIG, max_prompts=0).prompts == []
    assert nc.raw(fr.BIG)["format"] == "compact-v2"
    assert release.count(BIG_FILE) == 1
    assert nc.is_mirrored(fr.BIG) and nc.summary(fr.BIG).mirrored is True
    assert nc.summary(fr.INNER).mirrored is False


def test_what_cannot_be_found_is_said_plainly(nc, release):
    with pytest.raises(NotFound, match="no community '999999' in this release"):
        nc.community("999999")
    with pytest.raises(NotFound, match="the release has no detail file for community 9001"):
        nc.community(fr.PERCENT)
    release.put(BIG_FILE, [1, 2, 3])
    # The file is there but has the wrong shape: upstream's fault (502), not "not found", not a bad request.
    with pytest.raises(UpstreamError, match="the detail file of community 300101 is not a JSON object"):
        nc.community(fr.BIG)
    with pytest.raises(ValueError, match="not a community id"):
        nc.summary("no such thing!")


@pytest.mark.parametrize(
    "damage",
    [
        {"name": 12345},
        {"main_span": {"layers": ["L1"]}},
        {"tests": {"bins": [1, 2]}},
        {"tokens": 7},
        {"prompts": [{"id": "p1", "t": "x", "b": 5}]},
        {"family": {"members": 3}, "neurons": "L1:77"},
        {"neurons": 7},
        {"always_on": True},
        {"neurons": [[float("inf"), 1]]},  # Infinity in the file
    ],
)
def test_a_malformed_detail_file_is_an_upstream_error_not_a_bad_request(nc, release, damage):
    broken = {**json.loads(release.files[BIG_FILE]), **damage}
    release.put(BIG_FILE, broken)
    with pytest.raises(UpstreamError, match="the detail file of community 300101 has an unexpected shape"):
        nc.community(fr.BIG)
    assert nc.raw(fr.BIG) == broken  # the unchanged file is still served as it is
    res = nc.communities([fr.BIG, fr.INNER])  # one broken file does not spoil a batch
    assert [d.id for d in res.found] == [fr.INNER]
    assert "unexpected shape" in res.unavailable[fr.BIG]
    assert nc.search("plural").total >= 1  # nor the search
    nc.deep.load(force=True)  # nor the neuron index built from the mirror (as at the next start)
    assert (
        fr.INNER in cids(nc.neuron("L1:77").communities)
        and nc.deep.neuron_stats()["communities_indexed"] == 2
    )


def test_a_summary_never_downloads_a_detail_file(nc, release):
    assert nc.summary(fr.CAFE).name == "Café culture in Vienna and Zürich"
    assert release.requests == ["index.json"]


def test_several_communities_report_missing_and_unavailable_ones(nc, release):
    release.fail(f"communities/{fr.CAPITALS}.json", 500, 500, 500)
    res = nc.communities([fr.BIG, "999999", fr.PERCENT, "#c/300102", fr.BIG, fr.CAPITALS], max_prompts=1)
    assert [d.id for d in res.found] == [fr.BIG, fr.INNER]
    assert all(len(d.prompts) == 1 for d in res.found)
    assert res.missing == ["999999"]  # not in this release
    assert list(res.unavailable) == [fr.PERCENT, fr.CAPITALS]  # in the release, but no detail to read
    assert res.unavailable[fr.PERCENT] == "no detail file in the release"
    assert "failed after 3 attempts (HTTP 500)" in res.unavailable[fr.CAPITALS]


def test_offline_only_the_mirror_is_read(nc, settings, release):
    nc.community(fr.BIG)
    nc.deep.save()
    before = release.total
    with Communities(settings.with_overrides(offline=True)) as offline:
        res = offline.communities([fr.BIG, fr.INNER])
        assert [d.id for d in res.found] == [fr.BIG]
        assert "not in the local mirror" in res.unavailable[fr.INNER]
        with pytest.raises(NotMirrored):
            offline.community(fr.INNER)
        assert offline.info()["remote_fetch"] is False
    assert release.total == before


def test_prompts_of_a_community(nc):
    prompts = dict(nc.prompts_of(fr.CAPITALS))
    assert prompts["p3000002"] == "Bus tickets from Ouagadougou cost little; the capital of Peru is Lima."
    big = dict(nc.prompts_of(fr.BIG))
    assert big["p1000003"] == "Comments are closed. Posted by the editorial staff"  # the document ends there
    assert big["p1000001"].endswith("the whole team are ready to vote on the final plan next week.")


# --------------------------------------------------------------------------- neurons


def test_communities_of_a_neuron(mirrored):
    report = mirrored.neuron("L1:77")
    assert cids(report.communities) == [fr.BIG, fr.INNER]
    assert (report.neuron.layer, report.neuron.index, report.always_on) == (1, 77, False)
    assert (report.indexed, report.total) == (13, 14)
    assert report.note is None  # 9001 has no detail file upstream: the answer is complete
    assert cids(mirrored.neuron("L2/N4321").communities) == [fr.BIG, fr.INNER]
    assert cids(mirrored.neuron("L29:100").communities) == [fr.SUPPRESS, fr.SUPPRESS_TWIN]
    assert mirrored.neuron("L4:2").communities == []


def test_hub_neurons_are_marked_and_belong_to_no_community(mirrored):
    for layer, index in fr.HUBS:
        report = mirrored.neuron(f"L{layer}:{index}")
        assert report.always_on is True and report.communities == []
        # No advice to mirror more: no detail file can ever list a hub as a member.
        assert report.note and "removed from every community" in report.note
        assert "no community contains it" in report.note and "mirror" not in report.note.lower()
    # an ordinary neuron: every published detail file is searched (9001 has none), so no note either
    assert mirrored.neuron("L1:77").note is None


def test_bad_neurons_are_value_errors(nc):
    with pytest.raises(ValueError, match="not a neuron reference"):
        nc.neuron("L2")
    with pytest.raises(ValueError, match="out of range"):
        nc.neuron("L99:1")


@pytest.mark.parametrize("ref", ["L32:0", "L40:5", "L2:14336", "L2:20000"])
def test_neurons_outside_llama_are_refused_for_goodfires_release(mirrored, ref):
    # Llama-3.1-8B has 32 layers of 14,336 MLP neurons: no answer (and no advice to mirror more) for others
    with pytest.raises(
        ValueError, match=r"out of range: the model of this release has 32 layers \(L0-L31\) of "
    ):
        mirrored.neuron(ref)
    assert mirrored.neuron("L31:14335").communities == []


def test_without_a_mirror_a_neuron_look_up_says_so(nc):
    report = nc.neuron("L1:77")
    assert report.communities == [] and report.indexed == 0
    assert "neuron look-ups cover only the 0 of 14" in report.note


def test_overlaps_measure_shared_neurons(mirrored):
    report = mirrored.overlap(fr.BIG)
    assert report.community.id == fr.BIG and report.n_neurons == 12
    inner, possessive = report.neighbours
    assert (inner.community.id, inner.shared, inner.jaccard, inner.containment) == (fr.INNER, 3, 0.25, 1.0)
    assert inner.shared_neurons == ["L1:77", "L1:4096", "L2:4321"]
    assert (possessive.community.id, possessive.shared) == (fr.POSSESSIVE, 1)
    assert (possessive.jaccard, possessive.containment) == (0.0769, 0.5)
    assert possessive.shared_neurons == ["L3:999"]
    assert cids(mirrored.overlap(fr.BIG, top=1).neighbours) == [fr.INNER]
    assert mirrored.overlap(fr.BIG, top=0).neighbours == []
    phrase = mirrored.overlap(fr.PHRASE).neighbours
    assert [(n.community.id, n.jaccard, n.containment) for n in phrase] == [(fr.IDIOM, 0.4, 0.6667)]
    assert mirrored.overlap(fr.CAFE).neighbours == []


def test_an_overlap_fetches_the_community_itself_first(nc, release):
    report = nc.overlap(fr.INNER)
    assert report.neighbours == [] and report.n_neurons == 3  # the others are not mirrored yet
    assert release.count(f"communities/{fr.INNER}.json") == 1
    with pytest.raises(NotFound, match="no detail file"):
        nc.overlap(fr.PERCENT)


def test_compare_communities(nc):
    report = nc.compare([fr.BIG, fr.INNER, fr.POSSESSIVE])
    assert cids(report.communities) == [fr.BIG, fr.INNER, fr.POSSESSIVE]
    assert report.shared_by_all == []
    assert report.pairs == [
        {"a": fr.BIG, "b": fr.INNER, "shared": 3, "jaccard": 0.25, "containment": 1.0},
        {"a": fr.BIG, "b": fr.POSSESSIVE, "shared": 1, "jaccard": 0.0769, "containment": 0.5},
        {"a": fr.INNER, "b": fr.POSSESSIVE, "shared": 0, "jaccard": 0.0, "containment": 0.0},
    ]
    assert report.layers == {fr.BIG: [0, 1, 2, 3, 9, 12], fr.INNER: [1, 2], fr.POSSESSIVE: [3, 4]}
    pair = nc.compare([fr.BIG, "#c/300102", fr.PERCENT, "999999"])
    assert pair.shared_by_all == ["L1:77", "L1:4096", "L2:4321"]
    assert pair.missing == ["999999"]
    assert pair.unavailable == {fr.PERCENT: "no detail file in the release"}
    assert nc.compare([fr.BIG, fr.INNER]).unavailable == {}


def test_compare_needs_two_to_twelve_known_communities(nc):
    with pytest.raises(ValueError, match="at least two known communities"):
        nc.compare([fr.BIG])
    with pytest.raises(ValueError, match="at least two known communities"):
        nc.compare([fr.BIG, "999999", fr.BIG])
    with pytest.raises(ValueError, match="at most 12"):
        nc.compare([c.id for c in fr.COMMUNITIES][:13])


# --------------------------------------------------------------------------- similarity and chance


def test_similar_communities_by_id_and_by_text(mirrored):
    by_id = mirrored.similar(fr.BIG, top=3)
    assert by_id[0].community.id == fr.INNER and fr.BIG not in cids(by_id)
    assert all(a.score >= b.score for a, b in zip(by_id, by_id[1:], strict=False))
    assert mirrored.similar(text="castles and moats")[0].community.id == fr.CASTLES
    assert mirrored.similar(text="Kaffeehaus in Zürich")[0].community.id == fr.CAFE
    assert mirrored.similar(text="the and of") == []  # nothing but stop words
    assert mirrored.similar(text="xylophone") == []
    assert len(mirrored.similar(fr.BIG, top=1)) == 1


def test_similar_needs_either_an_id_or_a_text(nc):
    with pytest.raises(ValueError, match="either a community id or a text"):
        nc.similar()
    with pytest.raises(ValueError, match="either a community id or a text"):
        nc.similar(fr.BIG, text="plural")
    with pytest.raises(NotFound):
        nc.similar("999999")


def test_similar_reads_descriptions_once_they_are_mirrored(nc):
    assert nc.similar(text="defences") == []
    nc.community(fr.CASTLES)
    assert cids(nc.similar(text="defences")) == [fr.CASTLES]


def test_random_picks(nc):
    first = nc.random(3, seed=1)
    assert len({c.id for c in first}) == 3 and cids(first) == cids(nc.random(3, seed=1))
    assert len(nc.random(50, seed=2)) == 14
    assert nc.random(0) == [] and nc.random(-3) == []
    topic = nc.random(5, seed=3, query="class:topic")
    assert sorted(cids(topic)) == sorted([fr.CASTLES, fr.CAFE])


def test_a_seed_draws_the_same_communities_whatever_order_the_search_gives(nc, monkeypatch):
    # sort:random orders the hits anew on every call: the draw does not follow that order
    picks = cids(nc.random(4, seed=7, query="sort:random"))
    assert all(cids(nc.random(4, seed=7, query="sort:random")) == picks for _ in range(6))
    # nor any other order of the same hits (the ranking changes as descriptions are mirrored)
    assert picks == cids(nc.random(4, seed=7)) == cids(nc.random(4, seed=7, query=SearchQuery(sort="name")))
    assert picks == cids(nc.random(4, seed=7, query=SearchQuery(sort="prompts", desc=False)))
    # without a seed one is drawn and named, so the draw can be repeated
    monkeypatch.setattr(service_module.secrets, "randbelow", lambda _: 4242)
    drawn, seed = nc.draw(4, query="class:grammar")
    assert seed == 4242 and cids(drawn) == cids(nc.random(4, seed=4242, query="class:grammar"))


def test_search_sees_details_fetched_on_demand(nc):
    assert nc.search("defences").total == 0  # descriptions come with the detail file
    nc.community(fr.CASTLES)
    assert cids(nc.search("defences").hits) == [fr.CASTLES]


def test_a_page_of_no_hits_has_no_next_page(nc):
    """A client that follows next_offset must come to an end, also when it asks for pages of 0."""
    empty = nc.search(SearchQuery(q="class:grammar", limit=0))
    assert (empty.total, empty.hits, empty.next_offset) == (3, [], None)
    first = nc.search(SearchQuery(q="class:grammar", limit=2))
    assert first.next_offset == 2 and nc.search(SearchQuery(q="class:grammar", offset=2)).next_offset is None


# --------------------------------------------------------------------------- mirror


def test_select_what_to_mirror(nc):
    assert nc.select(MirrorRequest(all=True)) == [c.id for c in fr.COMMUNITIES]
    assert nc.select(MirrorRequest(ids=[fr.BIG, "999999", "#c/300102", fr.BIG])) == [fr.BIG, fr.INNER]
    assert nc.select(MirrorRequest(query="class:topic")) == [fr.CASTLES, fr.CAFE]
    assert nc.select(MirrorRequest(query="class:grammar", top=2)) == [fr.BIG, fr.INNER]
    with pytest.raises(ValueError, match="say what to mirror"):
        nc.select(MirrorRequest())
    with pytest.raises(ValueError, match="unknown class"):
        nc.select(MirrorRequest(query="class:purple"))


def test_a_mirror_plan_skips_what_is_there(nc, release):
    plan = nc.plan_mirror(MirrorRequest(ids=[fr.BIG, fr.PERCENT, "999999"]))
    assert plan.communities == [fr.BIG, fr.PERCENT] and plan.size == 2
    assert plan.files == {"index.json": "index", BIG_FILE: "detail", "communities/9001.json": "detail"}
    assert (plan.present, plan.absent, sorted(plan.missing)) == (1, 0, [BIG_FILE, "communities/9001.json"])
    estimate = plan.estimate()
    assert estimate["files_to_fetch"] == 2 and estimate["files_present"] == 1
    assert estimate["estimated_download_bytes"] == 2 * TYPICAL_DETAIL_BYTES[0]
    seen = []
    report = nc.mirror(plan, on_progress=lambda _report, res: seen.append(res.relpath))
    assert (report.requested, report.fetched, report.absent, report.failed) == (2, 1, 1, 0)
    assert sorted(seen) == [BIG_FILE, "communities/9001.json"] and report.bytes_fetched > 0
    again = nc.plan_mirror(MirrorRequest(ids=[fr.BIG, fr.PERCENT]))
    assert (again.present, again.absent, again.missing) == (2, 1, [])
    assert nc.mirror(again).requested == 0
    assert release.count("communities/9001.json") == 1  # the absence is remembered
    assert nc.is_mirrored(fr.BIG) and not nc.is_mirrored(fr.PERCENT)


def test_a_mirror_can_be_stopped(nc, release):
    report = nc.mirror(MirrorRequest(ids=[fr.BIG, fr.INNER]), should_stop=lambda: True)
    assert report.cancelled is True and report.fetched == 0
    assert release.count(BIG_FILE) == 0


def test_mirror_status(mirrored):
    status = mirrored.mirror_status()
    # 9001 has no detail file upstream: nothing is left to mirror, so the mirror is complete
    assert (status["communities"], status["mirrored"], status["complete"]) == (14, 13, True)
    assert status["no_detail_file"] == 1
    assert 0 < status["stored_bytes"] < status["raw_bytes"] and status["damaged_files"] == 0


def test_a_background_job_mirrors_and_makes_everything_searchable(nc, release):
    assert nc.search("ouagadougou in:prompts").total == 0  # loads the (still empty) prompt texts
    job = nc.mirror_in_background(MirrorRequest(query="class:retrieval"))
    assert job.label == "search: class:retrieval"
    wait_for(lambda: job.state == "done", what="the mirror job")
    state = job.as_dict()
    assert (state["communities"], state["files_to_fetch"], state["files_done"], state["progress"]) == (
        2,
        2,
        2,
        1.0,
    )
    assert state["report"]["fetched"] == 2 and state["error"] == "" and state["finished_at"]
    assert nc.mirrored_ids() == {fr.CAPITALS, fr.FOUNDED}
    assert cids(nc.neuron("L12:8").communities) == [fr.FOUNDED]
    assert cids(nc.search("ouagadougou in:prompts").hits) == [fr.CAPITALS]
    assert nc.jobs.get(job.id) is job and nc.jobs.list() == [job]


def test_the_same_files_asked_again_share_one_job(nc, release):
    gate = release.hold(BIG_FILE)
    first = nc.mirror_in_background(MirrorRequest(ids=[fr.BIG]), label="first")
    again = nc.mirror_in_background(MirrorRequest(ids=["#c/300101"]))
    assert again is first
    gate.set()
    wait_for(lambda: first.state == "done", what="the mirror job")
    assert first.label == "first" and release.count(BIG_FILE) == 1
    assert nc.mirror_in_background(MirrorRequest(ids=[fr.INNER])).label == "1 communities"


def test_a_plan_with_nothing_to_fetch_is_not_handed_an_unrelated_job(nc, release):
    nc.community(fr.INNER)  # mirrored already
    gate = release.hold(BIG_FILE)
    running = nc.mirror_in_background(MirrorRequest(ids=[fr.BIG]))
    wait_for(lambda: release.count(BIG_FILE) == 1, what="the download to start")
    nothing = nc.mirror_in_background(MirrorRequest(ids=[fr.INNER]))
    assert nothing is not running and nothing.plan.missing == [] and nothing.plan.communities == [fr.INNER]
    gate.set()
    wait_for(lambda: nothing.state == "done" and running.state == "done", what="both jobs")
    assert nothing.report.fetched == 0 and running.report.fetched == 1


def test_a_job_that_fetches_the_files_no_more_is_not_handed_back(router, release, data_dir):
    # Before: a request whose files a running job had planned got that job even while it was being cancelled
    # (it stays "running" until its downloads end) or after it had given up one of them: the request was never
    # acted on, its files stayed missing, and the answer named the other job.
    with Communities(make_settings(data_dir, max_concurrency=1)) as nc:  # one file after the other
        nc.catalog  # noqa: B018 - index.json first: the jobs plan detail files only
        gate = release.hold(BIG_FILE)
        cancelled = nc.mirror_in_background(MirrorRequest(ids=[fr.BIG, fr.INNER]))
        wait_for(lambda: release.count(BIG_FILE) == 1, what="the first download")
        assert nc.jobs.cancel(cancelled.id) is True and cancelled.state == "running"
        inner = nc.mirror_in_background(MirrorRequest(ids=[fr.INNER]), label="inner")
        assert inner is not cancelled and inner.label == "inner"
        gate.set()
        wait_for(lambda: inner.state == "done", what="the job of its own")
        assert cancelled.state == "cancelled" and nc.is_mirrored(fr.INNER)

        capitals, founded = f"communities/{fr.CAPITALS}.json", f"communities/{fr.FOUNDED}.json"
        release.fail(capitals, 500, 500, 500)  # every attempt of one run (max_retries 2)
        gate = release.hold(founded)
        failing = nc.mirror_in_background(MirrorRequest(ids=[fr.CAPITALS, fr.FOUNDED]))
        wait_for(lambda: failing.report.failed == 1 and release.count(founded) == 1, what="the failed file")
        retry = nc.mirror_in_background(MirrorRequest(ids=[fr.CAPITALS]), label="retry")
        assert retry is not failing and retry.label == "retry"
        gate.set()
        wait_for(lambda: retry.state == "done", what="the retry")
        assert failing.state == "done" and nc.is_mirrored(fr.CAPITALS) and release.count(capitals) == 4

        gate = release.hold(f"communities/{fr.CASTLES}.json")  # still handed back: a job that fetches them
        first = nc.mirror_in_background(MirrorRequest(ids=[fr.CASTLES, fr.CAFE]), label="first")
        assert nc.mirror_in_background(MirrorRequest(ids=[fr.CAFE])) is first
        gate.set()
        wait_for(lambda: first.state == "done" and nc.is_mirrored(fr.CAFE), what="the shared job")


def test_what_a_cancelled_job_fetched_is_indexed(nc, release):
    capitals = f"communities/{fr.CAPITALS}.json"
    assert nc.mirrored_ids() == set()  # the deep index is loaded (and empty) before the job
    gate = release.hold(BIG_FILE)
    job = nc.mirror_in_background(MirrorRequest(ids=[fr.CAPITALS, fr.BIG]))
    wait_for(lambda: nc.source.store.status(capitals) == PRESENT, what="the first file")
    assert nc.jobs.cancel(job.id) is True
    gate.set()
    wait_for(lambda: job.state == "cancelled", what="the cancelled job")
    assert fr.CAPITALS in nc.mirrored_ids()  # without a restart or index_mirrored()
    assert cids(nc.neuron("L14:100").communities) == [fr.CAPITALS]
    assert cids(nc.search("ouagadougou in:prompts").hits) == [fr.CAPITALS]


def test_a_running_job_can_be_cancelled(nc, release):
    gate = release.hold(BIG_FILE)
    job = nc.mirror_in_background(MirrorRequest(ids=[fr.BIG, fr.INNER]))
    wait_for(lambda: release.count(BIG_FILE) == 1, what="the download to start")
    assert job.state == "running"
    assert nc.jobs.cancel(job.id) is True
    gate.set()
    wait_for(lambda: job.state == "cancelled", what="the cancelled job")
    assert job.finished_at is not None
    assert nc.jobs.cancel(job.id) is False and nc.jobs.cancel("nope") is False


def test_a_job_where_nothing_came_through_fails(nc, release):
    nc.catalog  # noqa: B018 - index.json first: only the detail file fails
    release.fail(BIG_FILE, 500, 500, 500)
    job = nc.mirror_in_background(MirrorRequest(ids=[fr.BIG]))
    wait_for(lambda: job.state not in ("queued", "running"), what="the mirror job")
    assert job.state == "failed" and job.report.failed == 1
    assert job.error.startswith(f"{BIG_FILE}: ") and job.error.endswith("failed after 3 attempts (HTTP 500)")
    assert not nc.is_mirrored(fr.BIG)


def test_server_limits_on_mirror_jobs(nc, settings):
    nc.settings = settings.with_overrides(allow_mirror=False)
    with pytest.raises(PermissionError, match=r"NC_ALLOW_MIRROR=0"):
        nc.mirror_in_background(MirrorRequest(all=True))
    nc.settings = settings.with_overrides(offline=True)
    with pytest.raises(PermissionError, match=r"offline \(NC_OFFLINE=1\)"):
        nc.mirror_in_background(MirrorRequest(all=True))
    nc.settings = settings.with_overrides(max_mirror_communities=2)
    with pytest.raises(ValueError, match="14 communities requested; this server mirrors at most 2 per job"):
        nc.mirror_in_background(MirrorRequest(all=True))
    assert nc.mirror_in_background(MirrorRequest(ids=[fr.BIG, fr.INNER])).plan.size == 2
    with pytest.raises(ValueError, match="say what to mirror"):
        nc.mirror_in_background(MirrorRequest())


def test_a_refused_mirror_job_says_why_and_what_to_do(nc, settings):
    nc.settings = settings.with_overrides(max_mirror_communities=2)
    with pytest.raises(ValueError, match="per job") as refused:
        nc.mirror_in_background(MirrorRequest(query="class:grammar"))  # the hits of a search count too
    text = str(refused.value)
    assert text.startswith("3 communities requested; this server mirrors at most 2 per job")
    assert "command line, which is not limited" in text and "communities mirror" in text
    assert "Goodfire's consent" in text and "a higher NC_MAX_MIRROR_COMMUNITIES" in text
    assert nc.mirror_in_background(MirrorRequest(query="class:grammar", top=2)).plan.size == 2
    assert nc.jobs.list()[0].plan.communities == [fr.BIG, fr.INNER]
    with pytest.raises(ValueError, match="14 communities requested"):
        nc.mirror_in_background(MirrorRequest(ids=[fr.BIG], all=True))  # all wins over a short id list
    nc.settings = settings  # the default limit (200) covers this whole synthetic release
    assert nc.mirror_in_background(MirrorRequest(all=True)).plan.size == 14


def test_a_mirror_request_names_only_known_fields():
    with pytest.raises(ValidationError, match="topp"):
        MirrorRequest.model_validate({"all": True, "topp": 2})
    assert MirrorRequest.model_validate({"query": "class:topic", "top": 2}).top == 2


def test_the_queue_of_waiting_jobs_is_limited(nc, release):
    jobs = MirrorJobs(nc.source, max_queued=1)
    try:
        gate = release.hold(BIG_FILE)
        running = jobs.submit(nc.plan_mirror(MirrorRequest(ids=[fr.BIG])))
        wait_for(lambda: running.state == "running", what="the first job")
        waiting = jobs.submit(nc.plan_mirror(MirrorRequest(ids=[fr.INNER])))
        assert waiting.state == "queued"
        with pytest.raises(ValueError, match="1 downloads are already waiting"):
            jobs.submit(nc.plan_mirror(MirrorRequest(ids=[fr.CAPITALS])))
        gate.set()
        wait_for(lambda: waiting.state == "done", what="the second job")
        assert [j.id for j in jobs.list()] == [waiting.id, running.id]  # newest first
        assert running.state == "done"
    finally:
        jobs.shutdown()


def test_shutdown_cancels_jobs_and_refuses_new_ones(nc, release):
    jobs = MirrorJobs(nc.source)
    gate = release.hold(BIG_FILE)
    running = jobs.submit(nc.plan_mirror(MirrorRequest(ids=[fr.BIG])))
    wait_for(lambda: running.state == "running", what="the first job")
    queued = jobs.submit(nc.plan_mirror(MirrorRequest(ids=[fr.INNER])))
    opener = threading.Timer(0.05, gate.set)
    opener.start()
    jobs.shutdown(timeout=10)
    opener.join()
    assert (running.state, queued.state) == ("cancelled", "cancelled")
    late = jobs.submit(nc.plan_mirror(MirrorRequest(ids=[fr.CAPITALS])))
    assert late.state == "cancelled" and late.error == "the server is shutting down"
    assert release.count(f"communities/{fr.INNER}.json") == 0


def test_the_deep_index_is_kept_between_runs(mirrored, settings, monkeypatch):
    mirrored.deep.save()
    assert mirrored.deep.cache_file.is_file()
    parsed = []
    original = deep_module.entry_from_detail

    def counting(cid, raw, sha=""):
        parsed.append(cid)
        return original(cid, raw, sha)

    monkeypatch.setattr(deep_module, "entry_from_detail", counting)
    with Communities(settings.with_overrides(offline=True)) as again:
        assert again.deep.ids() == set(fr.PUBLISHED)
        assert cids(again.neuron("L1:77").communities) == [fr.BIG, fr.INNER]
        assert cids(again.search("defences").hits) == [fr.CASTLES]
    assert parsed == []  # nothing was parsed again: the summaries came from deep-index.json.gz


def _gzip_json(value) -> bytes:
    return gzip.compress(json.dumps(value).encode())


@pytest.mark.parametrize(
    "damage",
    [
        lambda packed: packed[:20] + bytes(b ^ 0xFF for b in packed[20:60]) + packed[60:],  # bad deflate data
        lambda packed: packed[: len(packed) // 2],  # cut off
        lambda packed: _gzip_json({"version": 2, "entries": ["not", "a", "mapping"]}),
        lambda packed: _gzip_json({"version": 2, "entries": {fr.BIG: "not an object", fr.INNER: {"n": 5}}}),
        lambda packed: _gzip_json([1, 2, 3]),
        lambda packed: gzip.compress(b"[" * 100_000),  # nested too deep for the parser
    ],
)
def test_a_damaged_deep_index_cache_is_rebuilt_from_the_mirror(mirrored, settings, damage):
    cache = mirrored.deep.cache_file
    cache.write_bytes(damage(cache.read_bytes()))
    for _ in range(2):  # and the next start finds a good cache again
        with Communities(settings.with_overrides(offline=True)) as again:
            assert again.mirrored_ids() == set(fr.PUBLISHED)
            assert cids(again.neuron("L1:77").communities) == [fr.BIG, fr.INNER]
            assert again.info()["neurons"]["communities_indexed"] == 13
            assert cids(again.search("defences").hits) == [fr.CASTLES]
    with gzip.open(cache, "rt", encoding="utf-8") as fh:
        assert set(json.load(fh)["entries"]) == set(fr.PUBLISHED)


def test_the_deep_index_cache_reaches_the_disk_before_it_replaces_the_old_one(mirrored, monkeypatch):
    deep = mirrored.deep
    deep.add("777777", {"neurons": [{"layer": 7, "idx": 7}]})  # something new to save
    events = []
    real_fsync, real_replace = os.fsync, os.replace

    def fsync(fd):
        events.append(("fsync", os.fstat(fd).st_ino))
        real_fsync(fd)

    def replace(src, dst):
        events.append(("replace", os.path.basename(dst)))
        real_replace(src, dst)

    monkeypatch.setattr(deep_module.os, "fsync", fsync)
    monkeypatch.setattr(deep_module.os, "replace", replace)
    deep.save()
    written = ("fsync", deep.cache_file.stat().st_ino)  # the renamed file keeps the inode it was written to
    assert written in events and events.index(written) < events.index(("replace", deep.cache_file.name))
    with gzip.open(deep.cache_file, "rt", encoding="utf-8") as fh:
        assert "777777" in json.load(fh)["entries"]


def _add_while_iterating(deep, item_type, cid, neurons):
    """A container type that lets another thread take in a new detail file while it is iterated.

    The other thread gets 0.3 s: a reader that holds the deep index's lock makes it wait (and then
    its own view stays consistent); a reader that does not sees the container change under it.
    """
    adders: list[threading.Thread] = []
    newcomer = {"neurons": [{"layer": layer, "idx": idx} for layer, idx in neurons]}

    def meanwhile() -> None:
        if not adders:
            adders.append(threading.Thread(target=deep.add, args=(cid, newcomer)))
            adders[0].start()
            adders[0].join(0.3)

    class Racing(item_type):
        def __iter__(self):
            for item in item_type.__iter__(self):
                yield item
                meanwhile()

        def values(self):
            for item in item_type.values(self):
                yield item
                meanwhile()

    return Racing, adders


def test_readers_of_the_deep_index_never_see_it_change_under_them(mirrored):
    deep = mirrored.deep
    deep.load()
    racing_set, adders = _add_while_iterating(deep, set, "777777", [(1, 77), (7, 7)])
    deep._by_neuron[(1, 77)] = racing_set(deep._by_neuron[(1, 77)])  # one of fr.BIG's neurons
    overlaps = deep.overlaps(fr.BIG)
    assert overlaps[0] == (fr.INNER, 3) and "777777" not in dict(overlaps)
    adders[0].join(5)
    assert "777777" in dict(deep.overlaps(fr.BIG))  # the other thread got its turn afterwards

    racing_dict, adders = _add_while_iterating(deep, dict, "777776", [(8, 8)])  # a neuron nobody had
    deep._by_neuron = racing_dict(deep._by_neuron)
    stats = deep.neuron_stats()
    assert (stats["communities_indexed"], stats["neurons_in_several_communities"]) == (14, 7)
    adders[0].join(5)
    assert deep.neuron_stats()["communities_indexed"] == 15


def test_detail_files_on_disk_are_found_without_a_manifest(mirrored, settings, tmp_path):
    """A copied data directory or a volume filled by copying: the files are there, the manifest is not."""
    copy = tmp_path / "copied"
    shutil.copytree(settings.data_dir, copy, ignore=shutil.ignore_patterns("manifest.sqlite*"))
    folder = copy / fr.RELEASE_ID / "files" / "communities"
    (folder / "777777.json.gz").write_bytes(gzip.compress(b"<html>not a detail file</html>"))
    stray = {"id": "777776", "neurons": [{"layer": 1, "idx": 77}], "description": "defences elsewhere"}
    (folder / "777776.json.gz").write_bytes(_gzip_json(stray))  # a valid file of no community in the index
    (folder / ".300101.json.gz.123.456.tmp").write_bytes(b"left over from a crash")
    with Communities(settings.with_overrides(data_dir=copy, offline=True)) as again:
        assert again.mirrored_ids() - {"777776"} == set(fr.PUBLISHED)
        status = again.mirror_status()  # the stray file of no community does not count as coverage
        assert (status["mirrored"], status["complete"], status["damaged_files"]) == (13, False, 1)
        report = again.neuron("L1:77")
        assert cids(report.communities) == [fr.BIG, fr.INNER] and report.indexed == 13
        assert cids(again.search("defences").hits) == [fr.CASTLES]
        assert "13 of 14" in again.search("L1:77").notes[0]
        assert again.community(fr.BIG).mirrored is True
    without_cache = tmp_path / "without-cache"
    shutil.copytree(copy, without_cache, ignore=shutil.ignore_patterns("manifest.sqlite*", "deep-index*"))
    with Communities(settings.with_overrides(data_dir=without_cache, offline=True)) as fresh:
        assert fresh.mirror_status()["mirrored"] == 13 and fr.PUBLISHED[0] in fresh.mirrored_ids()
        assert cids(fresh.neuron("L29:100").communities) == [fr.SUPPRESS, fr.SUPPRESS_TWIN]


def test_the_deep_index_drops_files_that_are_gone_or_cut_short(mirrored, settings):
    folder = mirrored.source.store.files_dir / "communities"
    (folder / f"{fr.CAFE}.json.gz").unlink()
    cut = folder / f"{fr.CASTLES}.json.gz"
    cut.write_bytes(cut.read_bytes()[:30])
    with Communities(settings.with_overrides(offline=True)) as again:
        assert again.mirrored_ids() == set(fr.PUBLISHED) - {fr.CAFE, fr.CASTLES}
        status = again.mirror_status()
        assert (status["mirrored"], status["damaged_files"]) == (11, 1)
        assert again.search("defences").total == 0  # the castles' description went with the file
        assert again.source.status(f"communities/{fr.CAFE}.json") == UNKNOWN
        with pytest.raises(DamagedFile):
            again.community(fr.CASTLES)
        with pytest.raises(NotMirrored):
            again.community(fr.CAFE)
    (folder / f"{fr.TABLES}.json.gz").unlink()  # while a service runs: the next indexing notices
    mirrored.index_mirrored()
    assert not mirrored.is_mirrored(fr.TABLES) and not mirrored.is_mirrored(fr.CAFE)
    assert mirrored.community(fr.CASTLES).mirrored is True  # online, a fresh copy replaces the damaged one


def test_info_describes_release_mirror_and_neurons(mirrored):
    info = mirrored.info()
    assert list(info)[0] == "source" and info["source"] == "goodfire" and "local" not in info
    assert (info["model"], info["release_id"], info["release_url"]) == (
        fr.MODEL,
        fr.RELEASE_ID,
        fr.RELEASE_URL,
    )
    assert (info["communities"], info["curated"], info["gammas"], info["layers"]) == (
        14,
        3,
        [64, 256, 1024],
        [0, 31],
    )
    assert info["thresholds"] == {"tau_nec": 0.7, "tau_suff": 0.2, "tau_layer": 0.7}
    assert info["mirror"]["mirrored"] == 13
    assert info["neurons"] == {
        "communities_indexed": 13,
        "distinct_neurons": 43,
        "neurons_in_several_communities": 7,
        "always_on_hubs": 5,
    }
    assert info["offline"] is False and info["remote_fetch"] is True
    assert info["network_requests"] == 1 + len(fr.PUBLISHED) + 1  # index, details, 9001's AccessDenied
    assert info["explorer_url"].startswith("https://www.goodfire.com/")


def test_glossary_in_both_languages(nc):
    en, de = nc.glossary("en"), nc.glossary("de")
    assert (en["lang"], de["lang"], nc.glossary("fr")["lang"]) == ("en", "de", "en")
    assert [t["term"] for t in en["terms"]] == [t["term"] for t in de["terms"]]
    assert "community" in [t["term"] for t in en["terms"]]
    assert all(t["text"] for t in en["terms"] + de["terms"])


def test_upstream_failures_reach_the_caller(nc, release):
    nc.catalog  # noqa: B018
    release.fail(BIG_FILE, 502, 502, 502)
    with pytest.raises(UpstreamError, match="HTTP 502"):
        nc.community(fr.BIG)
    assert nc.community(fr.BIG).id == fr.BIG  # the next try works


# --------------------------------------------------------------------------- second review round

#: The answer a coverage note of Goodfire's release names and its counts (only the start of the wording).  The web
#: page translates a note only when its whole wording matches (web/js/i18n.js serverNote): a change of a wording
#: in service.py (_coverage_note, similar_with_note) needs the same change there, which tests/test_web_notes.py
#: checks for every wording the page translates.
NOTE_RE = re.compile(
    r"^(.+?) cover(?:s)? only the ([\d,.]+) of ([\d,.]+) communities whose detail files are mirrored", re.I
)


def test_coverage_notes_leave_a_full_mirror_to_the_operator(nc):
    nc.mirror(MirrorRequest(ids=[fr.BIG, fr.INNER]))
    note = nc.neuron("L1:77").note
    assert NOTE_RE.match(note).groups() == ("neuron look-ups", "2", "14")
    assert note.endswith(
        "; a complete answer needs the detail files of all communities, and mirroring all of them is the "
        "operator's decision (on the command line) and needs Goodfire's consent"
    )
    for advice in ("POST", "/api/v1/mirror", "MCP", "mirror_communities", "--all"):
        assert advice not in note  # no person or agent is told to mirror everything through the API or MCP
    prompt_note = nc.search(SearchQuery(q="plural in:prompts")).notes[0]
    assert NOTE_RE.match(prompt_note).groups() == ("prompt search", "2", "14")
    assert prompt_note.startswith("prompt search covers only")  # one search, so "covers"


def test_detail_files_the_release_does_not_publish_leave_nothing_to_mirror(nc):
    nc.mirror(MirrorRequest(ids=[fr.BIG, fr.PERCENT]))  # 9001 has no detail file upstream
    note = nc.neuron("L1:77").note
    assert NOTE_RE.match(note).groups() == ("neuron look-ups", "1", "14")
    assert "(1 more have no detail file in the release)" in note
    assert (nc.mirror_status()["no_detail_file"], nc.mirror_status()["complete"]) == (1, False)
    nc.mirror(MirrorRequest(all=True))
    assert nc.neuron("L1:77").note is None and nc.overlap(fr.BIG).note is None
    assert nc.search("plural in:prompts").notes == [] and nc.search("L1:77").notes == []
    assert (nc.mirror_status()["mirrored"], nc.mirror_status()["complete"]) == (13, True)


def test_the_mirror_status_says_what_a_mirror_job_may_do(nc, settings):
    status = nc.mirror_status()
    assert (status["max_per_job"], status["allowed"]) == (200, True)
    assert nc.info()["mirror"]["max_per_job"] == 200
    nc.settings = settings.with_overrides(allow_mirror=False, max_mirror_communities=7)
    assert (nc.mirror_status()["max_per_job"], nc.mirror_status()["allowed"]) == (7, False)
    nc.settings = settings.with_overrides(offline=True)
    assert nc.mirror_status()["allowed"] is False and nc.info()["mirror"]["allowed"] is False


def test_one_method_decides_about_mirror_jobs(nc, settings, release, monkeypatch):
    nc.settings = settings.with_overrides(max_mirror_communities=2)
    with pytest.raises(
        MirrorTooLarge, match="14 communities requested; this server mirrors at most 2 per job"
    ):
        nc.mirror_job_plan(MirrorRequest(all=True))
    assert issubclass(MirrorTooLarge, ValueError)  # callers that catch ValueError keep working
    assert nc.mirror_job_plan(MirrorRequest(ids=[fr.BIG, fr.INNER])).communities == [fr.BIG, fr.INNER]
    nc.settings = settings.with_overrides(allow_mirror=False)
    with pytest.raises(PermissionError, match=r"NC_ALLOW_MIRROR=0"):
        nc.mirror_job_plan(MirrorRequest(ids=[fr.BIG]))
    nc.settings = settings.with_overrides(offline=True)
    with pytest.raises(PermissionError, match=r"offline \(NC_OFFLINE=1\)"):
        nc.mirror_job_plan(MirrorRequest(ids=[fr.BIG]))
    nc.settings = settings

    def refused(request):
        raise PermissionError("decided in one place")

    monkeypatch.setattr(nc, "mirror_job_plan", refused)  # the job asks the same method
    with pytest.raises(PermissionError, match="decided in one place"):
        nc.mirror_in_background(MirrorRequest(ids=[fr.BIG]))
    assert release.count(BIG_FILE) == 0


def test_compare_with_one_readable_community_compares_nothing(nc):
    rep = nc.compare([fr.BIG, fr.PERCENT])  # the release has no detail file for 9001
    assert [c.id for c in rep.communities] == [fr.BIG] and rep.unavailable == {fr.PERCENT: NO_DETAIL_FILE}
    # one community alone shares nothing with anyone: not its whole neuron list
    assert rep.shared_by_all == [] and rep.pairs == []
    assert rep.note == (
        "nothing was compared: fewer than two of these communities have a detail file that can be read"
    )
    both = nc.compare([fr.BIG, fr.INNER])
    assert both.note is None and both.shared_by_all and both.unavailable == {}


def test_compare_names_the_communities_it_cannot_read_instead_of_failing(nc, settings):
    nc.community(fr.BIG)
    nc.community(fr.INNER)
    nc.deep.save()
    with Communities(settings.with_overrides(offline=True)) as off:
        rep = off.compare([fr.BIG, fr.INNER, fr.CAFE])  # CAFE is not mirrored, and offline nothing is fetched
        assert [c.id for c in rep.communities] == [fr.BIG, fr.INNER] and rep.shared_by_all
        assert rep.unavailable[fr.CAFE].startswith(f"communities/{fr.CAFE}.json is not in the local mirror")
        assert "NC_OFFLINE=1" in rep.unavailable[fr.CAFE] and rep.note is None
        # the same reason as the batch read gives
        assert off.communities([fr.CAFE]).unavailable == {fr.CAFE: rep.unavailable[fr.CAFE]}


def test_search_takes_the_servers_regex_time(nc, settings):
    nc.settings = settings.with_overrides(regex_seconds=0)
    with pytest.raises(ValueError, match=r"too slow on this data \(one search may match for 0 s in total\)"):
        nc.search(SearchQuery(q="plural", match="regex"))
    nc.settings = settings
    assert nc.search(SearchQuery(q="plural", match="regex")).total == 2


def test_a_random_order_says_its_seed(nc, monkeypatch):
    monkeypatch.setattr(search_module.secrets, "randbelow", lambda _n: 4242)
    res = nc.search("sort:random")
    assert res.query.seed == 4242
    assert res.notes == [
        "random order, seed 4242; add seed:4242 to the query to page through or repeat this order"
    ]
    assert nc.search("sort:random seed:7").notes == []  # a given seed needs no note


def test_an_export_that_sees_only_the_mirrored_communities_says_so_on_every_surface(nc, tmp_path, capsys):
    # Before: the search of a query said that its neuron filter (or in:prompts) sees only the mirrored
    # communities; the export of the same query (REST, command line, notebook) said nothing in any format,
    # and its file, the answer people take away, looked complete.
    from typer.testing import CliRunner

    from nc_interface import notebook
    from nc_interface.cli import app

    from .conftest import serve

    nc.mirror(MirrorRequest(ids=[fr.BIG]))
    neurons = "neuron filters cover only the 1 of 14 communities whose detail files are mirrored"
    prompts = "prompt search covers only the 1 of 14 communities whose detail files are mirrored"
    assert [n[: len(neurons)] for n in nc.search("L1:77").notes] == [neurons]
    found = nc.matching_parsed("L1:77")
    assert [c.id for c in found.found] == [fr.BIG] and [n[: len(neurons)] for n in found.notes] == [neurons]
    assert [n[: len(prompts)] for n in nc.matching_parsed("in:prompts plural").notes] == [prompts]
    assert nc.matching_parsed("plural").notes == []  # the labels of every community are there
    with serve(nc) as client:  # REST: a header in every format, the Markdown also under its query
        for fmt in ("csv", "ndjson", "md"):
            got = client.get("/api/v1/export", params={"q": "L1:77", "format": fmt})
            posted = client.post("/api/v1/export", params={"format": fmt}, json={"q": "in:prompts plural"})
            assert got.status_code == posted.status_code == 200
            assert got.headers["x-nc-note"] == found.notes[0]
            assert posted.headers["x-nc-note"].startswith(prompts)
        md = client.get("/api/v1/export", params={"q": "L1:77", "format": "md"}).text
        assert md.startswith(
            '# Neuron communities export\n\nQuery: `{"q": "L1:77", "facets": false}`\n\n'
            f"_Note: {found.notes[0]}_\n\n- 300101 · "
        )
        assert (
            "x-nc-note" not in client.get("/api/v1/export", params={"q": "plural", "format": "csv"}).headers
        )
    exported = notebook.export("L1:77", tmp_path / "n.md", nc=nc)  # the notebook: printed, kept and written
    path, count = exported  # still a pair
    assert count == 1 and exported.notes == tuple(found.notes) and neurons in repr(exported)
    assert f"_Note: {found.notes[0]}_" in path.read_text("utf-8")
    assert f"Hinweis · note: {found.notes[0]}" in capsys.readouterr().out
    assert notebook.export("plural", tmp_path / "p.csv", nc=nc).notes == ()
    assert "Hinweis" not in capsys.readouterr().out
    nc.deep.save()
    env = {"NC_DATA_DIR": str(nc.settings.data_dir), "NC_RELEASE_URL": fr.RELEASE_URL, "NC_OFFLINE": "1"}
    for args, note in (
        (["export", "L1:77"], neurons),
        (["export", "in:prompts plural", "-f", "ndjson", "-o", str(tmp_path / "p.ndjson")], prompts),
        (["export", "L1:77", "-f", "md", "-o", str(tmp_path / "c.md")], neurons),
    ):
        out = CliRunner().invoke(app, args, env=env, catch_exceptions=False)
        assert out.exit_code == 0, out.output
        assert f"note: {note}" in " ".join(out.stderr.split()), args  # as a search says it
    assert f"_Note: {found.notes[0]}_" in (tmp_path / "c.md").read_text("utf-8")
    plain = CliRunner().invoke(app, ["export", "plural"], env=env, catch_exceptions=False)
    assert plain.exit_code == 0 and "note:" not in plain.stderr


def test_a_random_draw_and_a_mirror_plan_that_see_only_the_mirrored_communities_say_so(nc, capsys):
    # Before: draw() and plan_mirror() by a query used matching(), which dropped the notes of the hits: on a
    # partial mirror `random -q L1:77` drew from the mirrored communities alone (or from nothing) and `mirror
    # --query L1:77 --dry-run` planned them without a word, which reads as "no other community has this
    # neuron"; GET /api/v1/random, the mirror plan and the MCP tools random_communities and mirror_communities
    # said nothing either.
    from typer.testing import CliRunner

    from nc_interface.cli import app

    from .conftest import serve
    from .test_mcp import ok

    nc.mirror(MirrorRequest(ids=[fr.BIG]))
    neurons = "neuron filters cover only the 1 of 14 communities whose detail files are mirrored"
    prompts = "prompt search covers only the 1 of 14 communities whose detail files are mirrored"
    picks, seed, notes = nc.draw_with_notes(3, seed=1, query="L1:77")
    assert [c.id for c in picks] == [fr.BIG] and seed == 1
    assert [n[: len(neurons)] for n in notes] == [neurons]
    assert nc.draw(3, seed=1, query="L1:77") == (picks, 1)  # draw() answers as before
    assert [n[: len(prompts)] for n in nc.draw_with_notes(2, seed=1, query="in:prompts plural")[2]] == [
        prompts
    ]
    for plain in (
        "plural",
        "sort:random",
        "seed:5 class:topic",
        None,
    ):  # no coverage, and the order is no matter
        assert nc.draw_with_notes(2, seed=1, query=plain)[2] == [], plain
    plan = nc.plan_mirror(MirrorRequest(query="L1:77"))
    assert plan.communities == [fr.BIG] and plan.notes == notes
    assert nc.plan_mirror(MirrorRequest(query="plural")).notes == []
    assert nc.plan_mirror(MirrorRequest(ids=[fr.INNER])).notes == []
    with serve(nc) as client:
        drawn = client.get("/api/v1/random", params={"q": "L1:77", "n": 3, "seed": 1}).json()
        assert [c["id"] for c in drawn["communities"]] == [fr.BIG] and drawn["notes"] == notes
        assert client.get("/api/v1/random", params={"q": "plural", "seed": 1}).json()["notes"] == []
        planned = client.post("/api/v1/mirror/plan", json={"query": "L1:77"})
        assert planned.status_code == 200 and planned.json()["notes"] == notes
        assert "notes" not in client.post("/api/v1/mirror/plan", json={"query": "plural"}).json()
        tool = ok(client, "random_communities", n=3, seed=1, query="L1:77")
        assert [c["id"] for c in tool["communities"]] == [fr.BIG] and tool["notes"] == notes
        assert "notes" not in ok(client, "random_communities", n=3, seed=1, query="plural")
        assert ok(client, "mirror_communities", query="L1:77")["notes"] == notes
        assert "notes" not in ok(client, "mirror_communities", query="plural")
    nc.deep.save()
    env = {"NC_DATA_DIR": str(nc.settings.data_dir), "NC_RELEASE_URL": fr.RELEASE_URL, "NC_OFFLINE": "1"}
    for args, note in (
        (["random", "-q", "L1:77", "--seed", "1"], neurons),
        (["random", "-q", "in:prompts plural", "--seed", "1", "--json"], prompts),
        (["mirror", "--query", "L1:77", "--dry-run"], neurons),
    ):
        out = CliRunner().invoke(app, args, env=env, catch_exceptions=False)
        assert out.exit_code == 0, out.output
        assert f"note: {note}" in " ".join(out.stderr.split()), args  # as a search says it
    for args in (["random", "-q", "plural", "--seed", "1"], ["mirror", "--query", "plural", "--dry-run"]):
        out = CliRunner().invoke(app, args, env=env, catch_exceptions=False)
        assert out.exit_code == 0 and "note:" not in out.stderr, args


def test_an_export_names_the_seed_of_its_random_order_to_repeat_it(nc, monkeypatch):
    monkeypatch.setattr(search_module.secrets, "randbelow", lambda _n: 4242)
    # every hit at once: no pages to go through, but the order can be repeated
    assert nc.matching_parsed("sort:random").notes == [
        "random order, seed 4242; add seed:4242 to the query to repeat this order"
    ]
    assert nc.matching_parsed("sort:random seed:7").notes == []
    assert nc.matching_parsed(SearchQuery(q="seed:7", sort="name")).notes == [
        "seed:7 orders only sort:random; this answer is sorted by name (leave out the other sort, or add "
        "sort:random, to page through the random order)"
    ]


def test_every_page_of_a_random_export_keeps_one_order(nc, monkeypatch):
    seeds = iter(range(100, 200))
    monkeypatch.setattr(search_module.secrets, "randbelow", lambda _n: next(seeds))
    ids = [h.community.id for h in nc.iter_search("sort:random")]
    assert len(ids) == len(set(ids)) == 14  # no community twice, none left out
    one_page = nc.search(SearchQuery(q="sort:random", seed=100, limit=100))
    assert ids == [h.community.id for h in one_page.hits]  # the order of the first page's seed


def test_a_batch_shares_one_regex_time(nc, settings, monkeypatch):
    def charged(self, rx, text):  # every match costs one "second", whatever it really takes
        if self.seconds - self.spent <= 0:
            raise self._too_slow(rx)
        self.spent += 1.0
        return rx.search(text)

    monkeypatch.setattr(search_module.RegexBudget, "search", charged)
    query = SearchQuery(q="plural", match="regex", ids=[fr.BIG])
    nc.settings = settings.with_overrides(regex_seconds=10_000)
    nc.search(query)  # the index is made: the next search counts only the matching
    budget = search_module.RegexBudget(10_000)
    nc.search(query, regex_budget=budget)
    one = int(budget.spent)
    assert one >= 2
    nc.settings = settings.with_overrides(regex_seconds=one + 0.5)
    assert nc.search(query).total == 1 and nc.batch_search([query])[0].total == 1  # one search fits
    with pytest.raises(ValueError, match=r"one batch of searches may match for"):
        nc.batch_search([query, query])  # two do not: the batch shares one search's time


def test_exports_draws_and_mirror_plans_match_once_within_one_regex_time(mirrored, monkeypatch, tmp_path):
    # before, every 500-hit page of an export, a draw or a plan by query matched the whole release again with
    # a regex budget of its own (and an export ran a search of its own first): several times NC_REGEX_SECONDS
    from typer.testing import CliRunner

    from nc_interface import notebook
    from nc_interface.cli import app

    from .conftest import serve

    budgets: list[object] = []
    runs: list[object] = []
    made = search_module.RegexBudget.__init__
    run = search_module.SearchIndex.run

    def counted_budget(self, *args, **kwargs):
        budgets.append(self)
        made(self, *args, **kwargs)

    def counted_run(self, *args, **kwargs):
        runs.append(self)
        return run(self, *args, **kwargs)

    monkeypatch.setattr(search_module.RegexBudget, "__init__", counted_budget)
    monkeypatch.setattr(search_module.SearchIndex, "run", counted_run)
    query = "match:regex ^(plural|suppress|medieval)"

    def once(what, action):
        budgets.clear()
        runs.clear()
        result = action()
        assert (len(budgets), len(runs)) == (1, 1), what
        return result

    hits = once("iter_search", lambda: list(mirrored.iter_search(query)))
    assert len(hits) == 6 and all(h.snippet for h in hits)  # the snippets share that one budget
    assert [c.id for c in once("matching", lambda: mirrored.matching(query))] == [
        h.community.id for h in hits
    ]
    picks, _seed = once("draw", lambda: mirrored.draw(3, seed=1, query=query))
    assert len(picks) == 3
    once("plan", lambda: mirrored.select(MirrorRequest(query=query)))
    once("notebook export", lambda: notebook.export(query, tmp_path / "x.csv", nc=mirrored))
    with serve(mirrored) as client:
        text = once(
            "REST export", lambda: client.get("/api/v1/export", params={"q": query, "format": "csv"}).text
        )
    assert len(text.splitlines()) == 7
    mirrored.deep.save()
    env = {
        "NC_DATA_DIR": str(mirrored.settings.data_dir),
        "NC_RELEASE_URL": fr.RELEASE_URL,
        "NC_OFFLINE": "1",
    }
    out = once(
        "CLI export", lambda: CliRunner().invoke(app, ["export", query], env=env, catch_exceptions=False)
    )
    assert out.exit_code == 0 and len(out.stdout.splitlines()) == 7


def test_a_regex_export_that_runs_out_of_time_fails_before_it_starts(mirrored, settings, monkeypatch):
    def charged(self, rx, text):  # every match costs one "second", whatever it really takes
        if self.seconds - self.spent <= 0:
            raise self._too_slow(rx)
        self.spent += 1.0
        return rx.search(text)

    monkeypatch.setattr(search_module.RegexBudget, "search", charged)
    mirrored.settings = settings.with_overrides(regex_seconds=3)
    with pytest.raises(ValueError, match="one search may match for 3 s in total"):
        mirrored.matching("match:regex plural")  # 14 communities, several fields each: far more than 3
    with pytest.raises(ValueError, match="one search may match for 3 s in total"):
        mirrored.iter_search("match:regex plural")  # raises when called, not after the first hits


@pytest.mark.parametrize("query", ["L40:5", "neuron:L2:99999", "L31:14336", "plural L63:999999"])
def test_a_search_for_a_neuron_the_model_cannot_have_is_refused(nc, query):
    # before: 0 hits and the advice that mirroring more detail files might find it
    with pytest.raises(ValueError, match="is out of range: the model of this release has 32 layers"):
        nc.search(query)
    with pytest.raises(ValueError, match="out of range"):
        nc.search(SearchQuery(neurons=["L40:5"]))
    assert nc.search("L31:14335").total == 0  # the last neuron of Llama-3.1-8B is a question, not a mistake


def test_a_new_detail_file_joins_the_search_without_a_rebuild(nc, monkeypatch):
    assert nc.search("coffee").total == 0  # the word is in the description of 300302 only
    made = []
    plain_init = service_module.SearchIndex.__init__

    def counting(self, docs):
        made.append(1)
        plain_init(self, docs)

    monkeypatch.setattr(service_module.SearchIndex, "__init__", counting)
    before = nc._search
    nc.community(fr.CAFE)  # fetched now: its description becomes searchable
    assert [h.community.id for h in nc.search("coffee").hits] == [fr.CAFE]
    assert made == [] and nc._search is not before  # taken in, not made anew
    nc.mirror(MirrorRequest(ids=[fr.CASTLES]))  # a mirror run: the same
    assert [h.community.id for h in nc.search("defences").hits] == [fr.CASTLES]
    assert made == []
    rebuilt = Communities(nc.settings)  # a fresh service makes the index once, with the same answers
    try:
        for q in ("coffee", "defences", "plural", "castles OR cake", "medieval*", "zurich -coffee"):
            assert [h.community.id for h in rebuilt.search(q).hits] == [
                h.community.id for h in nc.search(q).hits
            ]
    finally:
        rebuilt.close()
