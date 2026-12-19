"""Shared fixtures: the synthetic release of :mod:`tests.fakerelease` served through respx.

No test touches the network.  Every test runs with the NC_* environment cleared, a private
data directory and the HTTP(S) proxy pointed at a closed local port, so a request that slipped
past respx fails at once instead of reaching goodfire.com (tests marked ``live`` excepted).

Fixtures
--------
``release``   the :class:`~tests.fakerelease.FakeRelease` (files, request counts, failure knobs)
``router``    an active ``respx.mock`` router with the release mounted on it
``settings``  :class:`~nc_interface.config.Settings` for a fresh data directory and the fake release
``nc``        a :class:`~nc_interface.service.Communities` on ``settings`` (nothing mirrored yet)
``mirrored``  the same service after mirroring every published detail file
``offline``   a second service on the same data directory, offline (needs ``mirrored`` first)
``client``    a Starlette ``TestClient`` on ``create_app(nc)`` with base URL http://localhost
``app_client`` factory: ``app_client(service, **setting_overrides)`` -> context-managed TestClient

Helpers (import them from ``tests.conftest``): :func:`make_settings`, :func:`serve` (a TestClient on
``create_app(service)``), :func:`wait_for` (poll a background job), :func:`join_warm_threads` and
:func:`node_problem` (why the checks that run the page's scripts in Node cannot run here).
"""

from __future__ import annotations

import contextlib
import os
import re
import subprocess
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest
import respx
from starlette.testclient import TestClient

from nc_interface import upstream
from nc_interface.api import create_app
from nc_interface.config import Settings
from nc_interface.service import Communities, MirrorRequest

from . import fakerelease
from .fakerelease import FakeRelease

#: The oldest Node that runs the page's scripts in the tests (they use Object.hasOwn, from Node 16.9, and ?? and
#: top-level await; 18 is the oldest line Node still looked after when this was written).
NODE_MINIMUM = 18


def node_problem(node: str | None) -> str | None:
    """Why the checks that run the page's own scripts cannot run with ``node`` (None: they can).

    An older Node fails on the page's syntax with errors that point at the page's files, as if the page were
    broken; such a Node skips these checks, as a missing one does, and the reason names the version found.
    """
    if node is None:
        return "needs Node (it runs the page's own scripts)"
    try:
        said = subprocess.run(
            [node, "--version"], capture_output=True, text=True, timeout=60, check=False
        ).stdout
    except (OSError, subprocess.SubprocessError) as exc:
        return f"needs Node {NODE_MINIMUM} or newer; `{node} --version` failed ({exc})"
    found = re.match(r"v(\d+)\.", said.strip())
    if found is None or int(found.group(1)) < NODE_MINIMUM:
        return (
            f"needs Node {NODE_MINIMUM} or newer (the page's scripts use Object.hasOwn, ?? and top-level await); "
            f"this is Node {said.strip() or 'of unknown version'}"
        )
    return None


#: Where a stray request would go: a closed port on this machine.
_NOWHERE = "http://127.0.0.1:9"
_PROXY_VARS = ("HTTPS_PROXY", "https_proxy", "HTTP_PROXY", "http_proxy", "ALL_PROXY", "all_proxy")


def _quick_wait(seconds: float, stop: threading.Event | None) -> None:
    """Back-off without the waiting: retries in tests take milliseconds, cancelling still works."""
    if seconds <= 0:
        return
    if stop is None:
        threading.Event().wait(min(seconds, 0.005))
    elif stop.wait(min(seconds, 0.005)):
        raise upstream.Cancelled()


@pytest.fixture(autouse=True)
def _isolated(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, request: pytest.FixtureRequest
) -> Iterator[None]:
    for key in list(os.environ):
        if key.startswith("NC_"):
            monkeypatch.delenv(key)
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "xdg"))
    monkeypatch.setenv("COLUMNS", "200")  # rich tables in CLI output stay on one line
    if request.node.get_closest_marker("live") is None:
        for var in _PROXY_VARS:
            monkeypatch.setenv(var, _NOWHERE)
        monkeypatch.delenv("NO_PROXY", raising=False)
        monkeypatch.delenv("no_proxy", raising=False)
        monkeypatch.setattr(upstream, "_wait", _quick_wait)
    yield
    # A setting the code under test wrote itself (the notebook hands its release to shell commands through
    # the environment) does not outlive the test: monkeypatch then puts back only what was there before.
    for key in [key for key in os.environ if key.startswith("NC_")]:
        del os.environ[key]


def make_settings(data_dir: Path, **changes: object) -> Settings:
    """Settings for the fake release in ``data_dir``: no politeness delay, few retries."""
    base = Settings(
        data_dir=data_dir,
        release_url=fakerelease.RELEASE_URL,
        requests_per_second=1000.0,
        max_concurrency=4,
        max_retries=2,
        timeout_seconds=5.0,
    )
    return base.with_overrides(**changes) if changes else base


@pytest.fixture
def data_dir(tmp_path: Path) -> Path:
    return tmp_path / "data"


@pytest.fixture
def settings(data_dir: Path) -> Settings:
    return make_settings(data_dir)


@pytest.fixture
def release() -> FakeRelease:
    return FakeRelease()


@pytest.fixture
def router(release: FakeRelease) -> Iterator[respx.MockRouter]:
    with respx.mock(assert_all_called=False, assert_all_mocked=True) as mock:
        release.mount(mock)
        yield mock
        release.release_all()


@pytest.fixture
def nc(settings: Settings, router: respx.MockRouter) -> Iterator[Communities]:
    service = Communities(settings)
    yield service
    service.close()


@pytest.fixture
def mirrored(nc: Communities) -> Communities:
    """``nc`` with every published detail file mirrored and indexed."""
    report = nc.mirror(MirrorRequest(all=True))
    # index.json is already there (the plan needed the catalog); 9001 has no detail file upstream.
    assert (report.fetched, report.absent, report.failed) == (len(fakerelease.PUBLISHED), 1, 0), report
    return nc


@pytest.fixture
def offline(mirrored: Communities, settings: Settings) -> Iterator[Communities]:
    """A second service on the mirrored data directory that may not touch the network."""
    mirrored.deep.save()
    service = Communities(settings.with_overrides(offline=True))
    yield service
    service.close()


def wait_for(predicate: Callable[[], bool], timeout: float = 10.0, what: str = "the condition") -> None:
    """Poll ``predicate`` (state of a background job) until it holds; fail the test after ``timeout`` s."""
    deadline = time.monotonic() + timeout
    while not predicate():
        if time.monotonic() > deadline:
            raise AssertionError(f"timed out waiting for {what}")
        time.sleep(0.005)


def join_warm_threads(timeout: float = 10.0) -> None:
    """Wait for the background warm-up the app starts, so that it never outlives the respx mock."""
    for thread in threading.enumerate():
        if thread.name == "nc-warm":
            thread.join(timeout)


@contextlib.contextmanager
def serve(service: Communities, **app_kwargs: object) -> Iterator[TestClient]:
    with TestClient(create_app(service, **app_kwargs), base_url="http://localhost") as test_client:
        join_warm_threads()
        yield test_client
    join_warm_threads()


@pytest.fixture
def client(nc: Communities) -> Iterator[TestClient]:
    with serve(nc) as test_client:
        yield test_client


@pytest.fixture
def app_client(nc: Communities) -> Callable[..., contextlib.AbstractContextManager[TestClient]]:
    """``with app_client(api_keys=("k",)) as c:`` - the app on ``nc`` with changed settings."""

    def factory(service: Communities | None = None, **changes: object):
        target = service or nc
        if changes:
            target.settings = target.settings.with_overrides(**changes)
        return serve(target)

    return factory
