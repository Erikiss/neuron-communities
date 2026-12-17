import pytest

from nc_interface.catalog import Catalog, CatalogHolder, NotFound, community_ref
from nc_interface.models import CLASS_COLORS
from nc_interface.upstream import CommunitySource, UpstreamError

from . import fakerelease as fr


@pytest.fixture
def catalog() -> Catalog:
    return Catalog.from_index(fr.index(), release_url=fr.RELEASE_URL, release_id=fr.RELEASE_ID)


@pytest.mark.parametrize(
    "ref",
    [
        "228121",
        "  228121 ",
        "#228121",
        "c/228121",
        "#c/228121",
        "c/#228121",
        "https://www.goodfire.com/demos/neuron-communities#c/228121",
        "https://www.goodfire.com/demos/neuron-communities#228121",
        "%23c%2F228121",
    ],
)
def test_community_references_in_every_accepted_form(ref):
    assert community_ref(ref) == "228121"


@pytest.mark.parametrize(
    "ref", ["", "   ", "a b", "foo/bar", "../x", "#", "c/", "x" * 65, "-1", "228121?x=1"]
)
def test_malformed_community_references(ref):
    with pytest.raises(ValueError, match="not a community id"):
        community_ref(ref)


def test_catalog_from_the_index(catalog):
    assert len(catalog) == 14 and catalog.model == "Llama-3.1-8B"
    assert [c.id for c in catalog] == [c.id for c in fr.COMMUNITIES]  # the index's order
    assert [c.id for c in catalog.classes] == [c["id"] for c in fr.CLASSES]
    counts = {c.id: c.count for c in catalog.classes}
    assert counts == {
        "grammar": 3,
        "retrieval": 2,
        "topic": 2,
        "formatting": 2,
        "lexical": 2,
        "calibration": 3,
    }
    assert all(c.color == CLASS_COLORS[c.id] for c in catalog.classes)
    assert catalog.class_names["calibration"] == "Token suppression"
    assert fr.BIG in catalog and "999999" not in catalog and 300101 not in catalog
    assert catalog.get(fr.BIG).class_name == "Grammar" and catalog.get("999999") is None
    assert catalog.release_id == fr.RELEASE_ID and catalog.stats["coverage_any"] == 12.5


def test_odd_index_shapes(catalog):
    for bad in (None, [], {"communities": "no"}, {"model": "x"}):
        with pytest.raises(UpstreamError, match="unexpected shape"):
            Catalog.from_index(bad)
    odd = Catalog.from_index(
        {
            "classes": [{"id": "grammar", "name": "Grammar"}, {"name": "no id"}],
            "communities": [
                {"id": "1", "class": "grammar", "name": "first"},
                {"id": "1", "class": "grammar", "name": "duplicate id: dropped"},
                {"name": "no id"},
                "not an entry",
                {"id": "2", "class": "brand-new"},
                {"id": "3"},
            ],
        }
    )
    assert [c.id for c in odd] == ["1", "2", "3"] and odd.get("1").name == "first"
    assert odd.model == "Llama-3.1-8B" and odd.stats == {}
    assert [(c.id, c.count, c.color) for c in odd.classes] == [
        ("grammar", 1, CLASS_COLORS["grammar"]),
        ("brand-new", 1, CLASS_COLORS["other"]),
        ("other", 1, CLASS_COLORS["other"]),
    ]
    assert odd.gammas() == [] and odd.layer_range() == (0, 31)
    assert odd.info()["neurons_median"] == 0


def test_malformed_entries_of_the_index_are_left_out(catalog):
    raw = fr.index()
    raw["communities"][0]["main_span"] = {"layers": ["L1"]}
    raw["communities"][1]["total"] = ["not", "an", "object"]
    raw["communities"][2]["main_span"] = "L8-L9"
    raw["communities"][3]["name"] = 12345  # a number where a text belongs is still readable
    raw["stats"]["gammas"] = [64, "lots", None, 256.0]
    odd = Catalog.from_index(raw)
    assert [c.id for c in odd] == [c.id for c in fr.COMMUNITIES[3:]]
    assert odd.get(fr.COMMUNITIES[3].id).name == "12345"
    assert odd.gammas() == [64, 256]
    assert odd.info()["skipped_entries"] == 3
    assert "skipped_entries" not in catalog.info()


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("grammar", "grammar"),
        ("GRAMMAR", "grammar"),
        (" Grammar ", "grammar"),
        ("Token suppression", "calibration"),
        ("token suppression", "calibration"),
        ("suppression", "calibration"),
        ("token-suppression", "calibration"),
        ("Common phrases", "lexical"),
        ("common-phrases", "lexical"),
        ("phrases", "lexical"),
        ("Retrieval and computation", "retrieval"),
        ("computation", "retrieval"),
        ("Grammatik", "grammar"),
        ("thema", "topic"),
        ("Themen", "topic"),
        ("Formatierung", "formatting"),
        ("Unterdrückung", "calibration"),
        ("abruf", "retrieval"),
        ("Phrasen", "lexical"),
        ("purple", None),
        ("", None),
    ],
)
def test_class_ids_from_ids_names_and_aliases(catalog, value, expected):
    assert catalog.class_id(value) == expected


def test_an_alias_needs_its_class_in_the_release():
    only_grammar = Catalog.from_index(
        {"classes": [{"id": "grammar", "name": "Grammar"}], "communities": [{"id": "1", "class": "grammar"}]}
    )
    assert only_grammar.class_id("suppression") is None and only_grammar.class_id("grammatik") == "grammar"


def test_resolving_references(catalog):
    assert catalog.resolve("#c/300101") == fr.BIG
    assert catalog.resolve("https://www.goodfire.com/demos/neuron-communities#c/9001") == fr.PERCENT
    with pytest.raises(NotFound, match="no community '999999' in this release") as err:
        catalog.resolve("999999")
    assert isinstance(err.value, KeyError) and str(err.value) == "no community '999999' in this release"
    with pytest.raises(ValueError):
        catalog.resolve("a b")
    found, missing = catalog.resolve_many([fr.BIG, "#c/300101", "nope!", "999999", fr.PERCENT, "c/300102"])
    assert found == [fr.BIG, fr.PERCENT, fr.INNER] and missing == ["nope!", "999999"]


def test_numbers_of_the_release(catalog):
    assert catalog.gammas() == [64, 256, 1024]
    without_stats = Catalog.from_index({**fr.index(), "stats": None})
    assert without_stats.gammas() == [64, 256, 1024] and without_stats.stats == {}
    assert catalog.layer_range() == (0, 31)
    info = catalog.info()
    assert (info["communities"], info["curated"], info["gammas"], info["layers"]) == (
        14,
        3,
        [64, 256, 1024],
        [0, 31],
    )
    assert (info["neurons_median"], info["neurons_max"]) == (3, 10)
    assert info["release_url"] == fr.RELEASE_URL and len(info["classes"]) == 6


def test_loading_and_reloading_through_the_source(settings, router, release):
    with CommunitySource(settings) as source:
        holder = CatalogHolder(source)
        assert not holder.loaded()
        catalog = holder.get()
        assert holder.loaded() and holder.get() is catalog and len(catalog) == 14
        assert catalog.release_url == fr.RELEASE_URL and catalog.release_id == fr.RELEASE_ID
        release.fail("index.json", 500, 500, 500)
        assert holder.reload(refresh=True) is catalog  # a failed refresh keeps what was there
        assert holder.reload() is not catalog  # from the mirror: a new, equal catalog
        assert release.count("index.json") == 4
        release.drop("index.json")
    elsewhere = settings.with_overrides(data_dir=settings.data_dir / "other")
    with CommunitySource(elsewhere) as empty, pytest.raises(UpstreamError, match="has no index.json"):
        CatalogHolder(empty).get()
