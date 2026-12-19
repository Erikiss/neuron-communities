"""Runtime configuration.

Everything can be set through environment variables (prefix ``NC_``) or by
constructing :class:`Settings` directly.  Nothing here talks to the network.

One process serves one release: Goodfire's published release (the default), or a *local release*
that ``communities local build`` compiled from a pipeline world (``NC_LOCAL_RELEASE=DIR`` or the
command line's ``--local DIR``).  A local release is served read-only from its directory, so the
settings that concern downloads do not apply to it: :class:`Settings` switches them off
(offline, no fetching on demand, no mirror jobs) whatever else was set.
"""

from __future__ import annotations

import math
import os
from collections.abc import Iterable
from dataclasses import dataclass, field, replace
from pathlib import Path

#: Page on goodfire.com that embeds the community explorer; the current release is read from it
#: (``<div id="community-explorer" data-assets="https://static.goodfire.ai/neuron-communities/<release>/">``).
PAGE_URL = "https://www.goodfire.com/demos/neuron-communities"
#: The research post behind the explorer.
RESEARCH_URL = "https://www.goodfire.com/research/neuron-communities"

#: Release that was current when this code was written.  Used when discovery is
#: switched off or fails (the release prefix is immutable upstream).
KNOWN_RELEASE_URL = "https://static.goodfire.ai/neuron-communities/2026-11-12-4c7e9dd/"

#: Hosts a release may be served from.  Discovery refuses anything else, so a
#: tampered page cannot point the client at an arbitrary server.
ALLOWED_RELEASE_HOSTS = ("static.goodfire.ai",)

DEFAULT_USER_AGENT = "neuron-communities-interface/0.1 (personal research tool)"


def _env(name: str, default: str | None = None) -> str | None:
    value = os.environ.get(f"NC_{name}")
    if value is None or value.strip() == "":
        return default
    return value.strip()


_TRUE = {"1", "true", "yes", "y", "on"}
_FALSE = {"0", "false", "no", "n", "off"}


def _env_bool(name: str, default: bool) -> bool:
    value = _env(name)
    if value is None:
        return default
    if value.lower() in _TRUE:
        return True
    if value.lower() in _FALSE:
        return False
    raise ValueError(f"NC_{name}={value!r} is not a yes/no value (use 1/0, true/false, yes/no, on/off)")


def _env_int(name: str, default: int) -> int:
    value = _env(name)
    if value is None:
        return default
    try:
        return int(value)
    except ValueError:
        raise ValueError(f"NC_{name}={value!r} is not a whole number") from None


def _env_float(name: str, default: float) -> float:
    value = _env(name)
    if value is None:
        return default
    try:
        number = float(value)
    except ValueError:
        number = math.nan
    if not math.isfinite(number):  # nan or inf would only fail later, far from the variable that caused it
        raise ValueError(f"NC_{name}={value!r} is not a number")
    return number


def default_data_dir() -> Path:
    """``$NC_DATA_DIR``, else the user's data directory (``~/.local/share/neuron-communities``).

    A data directory rather than a cache directory on purpose: a mirror took
    thousands of polite requests to build and should not be swept away by a
    cache cleaner.
    """
    explicit = _env("DATA_DIR")
    if explicit:
        return Path(explicit).expanduser()
    xdg = os.environ.get("XDG_DATA_HOME")
    base = Path(xdg).expanduser() if xdg else Path.home() / ".local" / "share"
    return base / "neuron-communities"


@dataclass(frozen=True)
class Settings:
    """All tunables of the client, the mirror and the server."""

    #: Where the local mirror, the manifest and the search index live.
    data_dir: Path = field(default_factory=default_data_dir)

    #: Base URL of the release (ends with ``/``).  ``None`` = discover it from
    #: :data:`PAGE_URL`, falling back to :data:`KNOWN_RELEASE_URL`.
    release_url: str | None = None
    #: Skip discovery and use :data:`KNOWN_RELEASE_URL` when ``release_url`` is unset.
    discover_release: bool = True

    #: Never touch the network; serve only what is already mirrored.
    offline: bool = False

    #: Politeness: requests per second towards the upstream CDN (above 0; requests go ``1 / rate``
    #: apart, with no burst) and the number of requests that may be in flight at once.
    requests_per_second: float = 4.0
    max_concurrency: int = 4
    timeout_seconds: float = 60.0
    max_retries: int = 4
    user_agent: str = DEFAULT_USER_AGENT

    #: Server side.
    api_keys: tuple[str, ...] = ()
    cors_origins: tuple[str, ...] = ()
    #: Requests per minute allowed per client by the API itself (0 = unlimited).
    client_rate_per_minute: int = 0
    #: Largest ``limit`` a single search page may ask for.
    max_page_size: int = 500
    #: Largest number of queries / ids in one batch call.
    max_batch_size: int = 200
    #: May API callers trigger upstream fetches for communities that are not mirrored yet?
    allow_remote_fetch: bool = True
    #: Regular-expression search, and the matching time one search may take in total (seconds).
    allow_regex: bool = True
    regex_seconds: float = 2.0
    #: May API / MCP callers start mirror jobs, and how many communities may one such job cover?
    #: The default allows targeted mirrors but not the whole release (1,941 files) in one job:
    #: a full mirror is the operator's decision (command line, or raise this limit), see the README.
    #: The command line is not limited.
    allow_mirror: bool = True
    max_mirror_communities: int = 200
    #: Host names the MCP endpoint answers to (DNS-rebinding protection).  Empty = this
    #: machine only (localhost, 127.0.0.1, ::1); ``*`` = any host.
    allowed_hosts: tuple[str, ...] = ()
    #: The server runs in a container (NC_IN_CONTAINER=1, set by the image): it binds 0.0.0.0 there,
    #: and the published port decides who can reach it (``serve`` says so instead of warning).
    in_container: bool = False
    #: Serve this local release (a directory built by ``communities local build``) instead of
    #: Goodfire's release.  When set, nothing is ever downloaded: ``offline`` becomes True and
    #: ``allow_remote_fetch`` / ``allow_mirror`` become False, whatever they were set to.
    local_release: Path | None = None

    def __post_init__(self) -> None:
        # Text names a comma-separated list, as NC_API_KEYS does: one string must never become its characters
        # (api_keys="k-secret-1" would have let in every key of one character, among them "k").
        for name in ("api_keys", "cors_origins", "allowed_hosts"):
            object.__setattr__(self, name, _names(getattr(self, name), name))
        rate = self.requests_per_second
        if not (isinstance(rate, (int, float)) and math.isfinite(rate) and rate > 0):
            raise ValueError(
                f"requests per second (NC_REQUESTS_PER_SECOND / --rps) must be a number above 0, not {rate!r}: "
                "it is how politely the release is fetched (0 or less would switch the limit off)"
            )
        if self.local_release is None:
            return
        if self.release_url:
            raise ValueError(
                "a local release (NC_LOCAL_RELEASE / --local) and a release URL (NC_RELEASE_URL / "
                "--release-url) are both set; one process serves one release, so give only one of them"
            )
        # A local release is read from its directory: nothing to fetch, nothing to mirror.
        object.__setattr__(self, "local_release", _local_path(self.local_release))
        object.__setattr__(self, "offline", True)
        object.__setattr__(self, "allow_remote_fetch", False)
        object.__setattr__(self, "allow_mirror", False)
        object.__setattr__(self, "discover_release", False)

    @property
    def is_local(self) -> bool:
        """This process serves a local release (see :attr:`local_release`)."""
        return self.local_release is not None

    @classmethod
    def from_env(cls, *, local_release: bool = True) -> Settings:
        """Settings from the ``NC_*`` variables; ``local_release=False`` leaves ``NC_LOCAL_RELEASE`` out."""
        keys = tuple(k.strip() for k in (_env("API_KEYS") or "").split(",") if k.strip())
        cors = tuple(o.strip() for o in (_env("CORS_ORIGINS") or "").split(",") if o.strip())
        return cls(
            data_dir=default_data_dir(),
            release_url=_normalise_release(_env("RELEASE_URL")),
            discover_release=_env_bool("DISCOVER_RELEASE", True),
            offline=_env_bool("OFFLINE", False),
            requests_per_second=_env_float("REQUESTS_PER_SECOND", 4.0),
            max_concurrency=_env_int("MAX_CONCURRENCY", 4),
            timeout_seconds=_env_float("TIMEOUT_SECONDS", 60.0),
            max_retries=_env_int("MAX_RETRIES", 4),
            user_agent=_env("USER_AGENT", DEFAULT_USER_AGENT) or DEFAULT_USER_AGENT,
            api_keys=keys,
            cors_origins=cors,
            client_rate_per_minute=_env_int("CLIENT_RATE_PER_MINUTE", 0),
            max_page_size=_env_int("MAX_PAGE_SIZE", 500),
            max_batch_size=_env_int("MAX_BATCH_SIZE", 200),
            allow_remote_fetch=_env_bool("ALLOW_REMOTE_FETCH", True),
            allow_regex=_env_bool("ALLOW_REGEX", True),
            regex_seconds=_env_float("REGEX_SECONDS", 2.0),
            allow_mirror=_env_bool("ALLOW_MIRROR", True),
            max_mirror_communities=_env_int("MAX_MIRROR_COMMUNITIES", 200),
            allowed_hosts=tuple(h.strip() for h in (_env("ALLOWED_HOSTS") or "").split(",") if h.strip()),
            in_container=_env_bool("IN_CONTAINER", False),
            local_release=_local_path(_env("LOCAL_RELEASE")) if local_release else None,
        )

    def with_overrides(self, **changes: object) -> Settings:
        """Copy with the given fields replaced; ``None`` values are ignored."""
        clean = {k: v for k, v in changes.items() if v is not None}
        if "data_dir" in clean:
            clean["data_dir"] = Path(str(clean["data_dir"])).expanduser()
        if "release_url" in clean:
            clean["release_url"] = _normalise_release(str(clean["release_url"]))
        if "local_release" in clean:
            clean["local_release"] = _local_path(clean["local_release"])  # type: ignore[arg-type]
        return replace(self, **clean)  # type: ignore[arg-type]


def _names(value: object, setting: str) -> tuple[str, ...]:
    """A setting that lists names (API keys, origins, host names) as a tuple of texts.

    Text is a comma-separated list, as in the ``NC_*`` variables (blanks dropped); any other iterable is
    taken item by item, each of which must be text (None too is no text: ``[os.getenv("KEY")]`` with the
    variable unset is refused, not kept).  Items are stripped, as the text form and a presented key are; a
    blank item is refused: dropped, it could leave an empty list, which asks for no key at all.
    """
    if value is None:
        return ()
    if isinstance(value, str):
        return tuple(item.strip() for item in value.split(",") if item.strip())
    if isinstance(value, (bytes, bytearray)) or not isinstance(value, Iterable):
        raise TypeError(f"{setting} takes text or a list of texts, not {type(value).__name__}")
    items = tuple(value)
    odd = [item for item in items if not isinstance(item, str)]
    if odd:
        raise TypeError(
            f"{setting} takes text or a list of texts, not a list that holds {type(odd[0]).__name__}"
        )
    names = tuple(item.strip() for item in items)
    if "" in names:
        raise ValueError(f"{setting}: a list item is blank (each item names one {_ITEM[setting]})")
    return names


#: What one item of each list setting names (for the message about a blank one).
_ITEM = {"api_keys": "API key", "cors_origins": "origin", "allowed_hosts": "host name"}


def _local_path(value: str | os.PathLike[str] | None) -> Path | None:
    """The directory of a local release as an absolute path (``~`` expanded), or None."""
    if value is None or str(value).strip() == "":
        return None
    return Path(str(value).strip()).expanduser().resolve()


def _normalise_release(url: str | None) -> str | None:
    if not url:
        return None
    url = url.strip()
    # Accept a file of the release (…/index.json) as well as the release directory itself.
    if url.endswith((".html", ".json")):
        url = url.rsplit("/", 1)[0]
    return url.rstrip("/") + "/"


def release_id(release_url: str) -> str:
    """Stable directory name for a release, e.g. ``2026-11-12-4c7e9dd``."""
    tail = release_url.rstrip("/").rsplit("/", 1)[-1]
    safe = "".join(c if (c.isascii() and c.isalnum()) or c in "-_." else "_" for c in tail)
    # No ".", ".." or hidden names: the id becomes a directory inside the data directory.
    return safe.strip(".") or "release"
