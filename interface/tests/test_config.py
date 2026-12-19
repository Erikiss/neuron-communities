from pathlib import Path

import pytest

from nc_interface.config import (
    DEFAULT_USER_AGENT,
    KNOWN_RELEASE_URL,
    Settings,
    default_data_dir,
    release_id,
)


def test_settings_from_env_reads_every_kind_of_value(monkeypatch, tmp_path):
    env = {
        "NC_DATA_DIR": str(tmp_path / "mirror"),
        "NC_RELEASE_URL": "https://static.goodfire.ai/neuron-communities/2099-01-01-x/index.json",
        "NC_DISCOVER_RELEASE": "no",
        "NC_OFFLINE": "yes",
        "NC_REQUESTS_PER_SECOND": "2.5",
        "NC_MAX_CONCURRENCY": "2",
        "NC_API_KEYS": " k1, k2 ,,",
        "NC_CORS_ORIGINS": "https://a.example,https://b.example",
        "NC_ALLOWED_HOSTS": "communities.internal, host.docker.internal",
        "NC_CLIENT_RATE_PER_MINUTE": "60",
        "NC_MAX_PAGE_SIZE": "7",
        "NC_ALLOW_REMOTE_FETCH": "off",
        "NC_ALLOW_REGEX": "0",
        "NC_ALLOW_MIRROR": "false",
        "NC_MAX_MIRROR_COMMUNITIES": "3",
        "NC_USER_AGENT": "test-agent/1",
    }
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    s = Settings.from_env()
    assert s.data_dir == tmp_path / "mirror"
    assert s.release_url == "https://static.goodfire.ai/neuron-communities/2099-01-01-x/"
    assert (s.discover_release, s.offline) == (False, True)
    assert (s.requests_per_second, s.max_concurrency) == (2.5, 2)
    assert s.api_keys == ("k1", "k2")
    assert s.cors_origins == ("https://a.example", "https://b.example")
    assert s.allowed_hosts == ("communities.internal", "host.docker.internal")
    assert (s.client_rate_per_minute, s.max_page_size, s.max_mirror_communities) == (60, 7, 3)
    assert (s.allow_remote_fetch, s.allow_regex, s.allow_mirror) == (False, False, False)
    assert s.user_agent == "test-agent/1"


def test_defaults_and_blank_variables(monkeypatch):
    monkeypatch.setenv("NC_OFFLINE", "  ")  # blank = not set
    s = Settings.from_env()
    assert s.offline is False and s.release_url is None and s.discover_release is True
    assert s.user_agent == DEFAULT_USER_AGENT and s.api_keys == () and s.allowed_hosts == ()


def test_settings_that_list_names_take_text_as_a_comma_separated_list():
    s = Settings().with_overrides(
        api_keys="k-secret-1", allowed_hosts=" a.example, ,b.example ", cors_origins=""
    )
    assert (s.api_keys, s.allowed_hosts, s.cors_origins) == (("k-secret-1",), ("a.example", "b.example"), ())
    assert Settings(api_keys=["k1", "k2"]).api_keys == ("k1", "k2")  # any list of texts, as given
    assert Settings(cors_origins=None).cors_origins == ()
    for odd in (b"k-secret-1", 7, ["k1", 7], [b"k1"]):
        with pytest.raises(TypeError, match="api_keys takes text or a list of texts"):
            Settings(api_keys=odd)


@pytest.mark.parametrize("setting", ["api_keys", "cors_origins", "allowed_hosts"])
def test_a_list_setting_takes_each_item_as_the_text_form_takes_it(setting):
    # Before: a None item passed the check for "no text" (next(..., None) could not tell it from "no bad item"):
    # api_keys=["k1", None] (e.g. [os.getenv("KEY")] with the variable unset) was kept, and the server failed at
    # its first request with an AttributeError.  Items were also kept as given: [" k1 "] never matched the key
    # k1 (a presented key is stripped), and [""] asked for a key that nobody can give.
    with pytest.raises(
        TypeError, match=f"{setting} takes text or a list of texts, not a list that holds NoneType"
    ):
        Settings(**{setting: ["k1", None]})
    with pytest.raises(TypeError, match="holds NoneType"):
        Settings().with_overrides(**{setting: [None]})
    assert getattr(Settings(**{setting: [" k1 ", "k2\t"]}), setting) == ("k1", "k2")  # as " k1 , k2" gives
    for blank in ([""], ["k1", "  "]):
        with pytest.raises(ValueError, match=f"{setting}: a list item is blank"):
            Settings(**{setting: blank})


def test_a_key_given_in_a_list_with_spaces_is_the_key(tmp_path):
    from nc_interface.service import Communities

    from .conftest import serve

    settings = Settings(data_dir=tmp_path / "data", offline=True, api_keys=[" k1 "])
    with Communities(settings) as nc, serve(nc) as client:
        assert client.get("/api/v1/glossary", headers={"X-API-Key": "k1"}).status_code == 200
        assert client.get("/api/v1/glossary", headers={"X-API-Key": "k2"}).status_code == 401


def test_a_bad_yes_no_value_names_the_variable(monkeypatch):
    monkeypatch.setenv("NC_OFFLINE", "maybe")
    with pytest.raises(ValueError, match="NC_OFFLINE='maybe' is not a yes/no value"):
        Settings.from_env()


@pytest.mark.parametrize(
    ("name", "value", "message"),
    [
        ("NC_MAX_PAGE_SIZE", "lots", "NC_MAX_PAGE_SIZE='lots' is not a whole number"),
        ("NC_MAX_MIRROR_COMMUNITIES", "2.5", "NC_MAX_MIRROR_COMMUNITIES='2.5' is not a whole number"),
        ("NC_REQUESTS_PER_SECOND", "fast", "NC_REQUESTS_PER_SECOND='fast' is not a number"),
        ("NC_REGEX_SECONDS", "nan", "NC_REGEX_SECONDS='nan' is not a number"),
        ("NC_TIMEOUT_SECONDS", "inf", "NC_TIMEOUT_SECONDS='inf' is not a number"),
    ],
)
def test_a_bad_number_names_the_variable_and_the_value(monkeypatch, name, value, message):
    monkeypatch.setenv(name, value)
    with pytest.raises(ValueError, match=message):
        Settings.from_env()


@pytest.mark.parametrize("rate", ["0", "-2", "0.0"])
def test_a_rate_that_would_switch_the_politeness_limit_off_is_refused(monkeypatch, rate, tmp_path):
    monkeypatch.setenv("NC_REQUESTS_PER_SECOND", rate)
    with pytest.raises(ValueError, match="must be a number above 0"):
        Settings.from_env()
    with pytest.raises(ValueError, match="NC_REQUESTS_PER_SECOND / --rps"):
        Settings(data_dir=tmp_path).with_overrides(requests_per_second=float(rate))
    monkeypatch.setenv("NC_REQUESTS_PER_SECOND", "0.5")
    assert Settings.from_env().requests_per_second == 0.5


def test_numbers_from_the_environment(monkeypatch):
    monkeypatch.setenv("NC_MAX_PAGE_SIZE", " 42 ")
    monkeypatch.setenv("NC_REGEX_SECONDS", "0.5")
    s = Settings.from_env()
    assert (s.max_page_size, s.regex_seconds) == (42, 0.5)
    assert Settings().max_mirror_communities == 200  # a full mirror is the operator's decision


def test_default_data_dir(monkeypatch, tmp_path):
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "xdg"))
    assert default_data_dir() == tmp_path / "xdg" / "neuron-communities"
    monkeypatch.setenv("NC_DATA_DIR", "~/somewhere")
    assert default_data_dir() == Path("~/somewhere").expanduser()


def test_with_overrides_ignores_none_and_normalises(tmp_path):
    s = Settings(data_dir=tmp_path)
    changed = s.with_overrides(
        offline=None,
        requests_per_second=9.0,
        data_dir="~/x",
        release_url="https://static.goodfire.ai/neuron-communities/r1",
    )
    assert changed.offline is False and changed.requests_per_second == 9.0
    assert changed.data_dir == Path("~/x").expanduser()
    assert changed.release_url == "https://static.goodfire.ai/neuron-communities/r1/"
    assert s.requests_per_second == 4.0  # the original is untouched (frozen dataclass)
    with pytest.raises(AttributeError):
        s.offline = True  # type: ignore[misc]


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        (KNOWN_RELEASE_URL, "2026-11-12-4c7e9dd"),
        ("https://static.goodfire.ai/neuron-communities/2099-01-01-testrel", "2099-01-01-testrel"),
        ("https://x.example/a b/", "a_b"),
        ("https://x.example/../", "release"),
        ("https://x.example/.hidden/", "hidden"),
        ("https://x.example/Ünïcode/", "_n_code"),
    ],
)
def test_release_id_is_a_safe_directory_name(url, expected):
    assert release_id(url) == expected


def test_in_container_is_a_setting(monkeypatch):
    monkeypatch.delenv("NC_IN_CONTAINER", raising=False)
    assert Settings.from_env().in_container is False
    monkeypatch.setenv("NC_IN_CONTAINER", "1")
    assert Settings.from_env().in_container is True
    monkeypatch.setenv("NC_IN_CONTAINER", "perhaps")
    with pytest.raises(ValueError, match="NC_IN_CONTAINER='perhaps' is not a yes/no value"):
        Settings.from_env()
