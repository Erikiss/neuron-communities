"""A few checks against the real, published release.

Deselected by default (``addopts = -m 'not live'``); run them on purpose with ``pytest -m live``.
They are polite: one connection, at most one request per second, and three requests in all
(the explorer page, ``index.json`` and one detail file), each fetched once into a temporary mirror.
"""

import dataclasses

import pytest

from nc_interface.catalog import Catalog
from nc_interface.config import KNOWN_RELEASE_URL, Settings
from nc_interface.models import CommunityDetail
from nc_interface.upstream import CommunitySource

pytestmark = pytest.mark.live

CLASS_IDS = {"grammar", "retrieval", "topic", "formatting", "lexical", "calibration"}
INDEX_KEYS = {
    "id", "name", "class", "gamma", "curated", "n_neurons", "n_layers", "layer_min", "layer_max", "n_prompts",
    "main_span", "suff_med", "nec_med", "total", "example", "gammas",
}  # fmt: skip


@pytest.fixture(scope="module")
def polite(tmp_path_factory) -> Settings:
    return Settings(
        data_dir=tmp_path_factory.mktemp("live-mirror"),
        release_url=KNOWN_RELEASE_URL,
        requests_per_second=1.0,
        max_concurrency=1,
        max_retries=2,
        timeout_seconds=30.0,
    )


@pytest.fixture(scope="module")
def source(polite):
    with CommunitySource(polite) as src:
        yield src


def test_the_explorer_page_names_a_release(polite):
    discovering = dataclasses.replace(polite, release_url=None, data_dir=polite.data_dir / "discovery")
    with CommunitySource(discovering) as src:
        assert src.release_url.startswith("https://static.goodfire.ai/neuron-communities/")
        assert src.release_url.endswith("/") and src.release_id


def test_the_index_has_the_known_shape(source):
    raw = source.get_index("index")
    assert {"model", "stats", "classes", "communities"} <= set(raw)
    assert {c["id"] for c in raw["classes"]} == CLASS_IDS
    assert len(raw["communities"]) > 1000
    assert all(set(entry) >= INDEX_KEYS for entry in raw["communities"])
    catalog = Catalog.from_index(raw, release_url=source.release_url, release_id=source.release_id)
    assert set(catalog.gammas()) == {64, 256, 1024}
    assert catalog.layer_range()[0] >= 0 and catalog.layer_range()[1] <= 31


def test_one_detail_file_decodes(source):
    catalog = Catalog.load(source)  # index.json from the mirror: no second request
    first = next(iter(catalog))
    raw = source.get_community_file(first.id)
    assert raw["format"] == "compact-v2" and raw["id"] in (first.id, int(first.id))
    detail = CommunityDetail.from_files(first, raw, catalog.class_names)
    assert detail.prompts and detail.neurons and detail.tests is not None
    for prompt, compact in zip(detail.prompts, raw["prompts"], strict=True):
        if "f" in compact:  # the continuation starts with the predicted token
            assert compact["f"].startswith(compact["x"])
        else:  # the document ends here
            assert compact["x"] == "" and prompt.target == ""
