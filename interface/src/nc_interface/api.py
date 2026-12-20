"""The HTTP API (FastAPI), the web page and the MCP endpoint in one application.

``create_app()`` returns an ASGI app:

* ``/``                 the search page (static files, no build step)
* ``/c/{id}``           one community as a printable page
* ``/api/v1/...``       the JSON API (OpenAPI at ``/openapi.json``; ``/docs`` lists and tries it)
* ``/mcp``              the same functions as MCP tools (streamable HTTP), for chatbots and agent swarms
* ``/llms.txt``         a plain-text guide for language models

All handlers are thin wrappers around :class:`nc_interface.service.Communities`.
"""

# No ``from __future__ import annotations`` here: FastAPI has to see the real
# annotation objects of the handlers, which refer to names local to create_app().

import contextlib
import json
import math
import sqlite3
import threading
import time
from collections.abc import Iterator
from http import HTTPStatus
from pathlib import Path
from typing import Annotated, Any

from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import (
    FileResponse,
    HTMLResponse,
    JSONResponse,
    PlainTextResponse,
    RedirectResponse,
    Response,
    StreamingResponse,
)
from fastapi.security import APIKeyHeader
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, field_validator
from starlette.exceptions import HTTPException as StarletteHTTPException

from . import __version__
from .catalog import NotFound
from .config import Settings
from .gate import Gate, redact_access_log
from .glossary import llms_txt
from .mirror import MirrorPlan, QueueFull
from .models import ClassInfo, CommunityDetail, CommunitySummary, as_gamma
from .render import SECTIONS
from .search import MAX_QUERY_CHARS, SearchQuery, SearchResponse
from .service import (
    Communities,
    CompareReport,
    MirrorRequest,
    MirrorTooLarge,
    NeuronReport,
    OverlapReport,
    SimilarHit,
    check_label,
    storage_trouble,
)
from .upstream import STORAGE_TROUBLE, DamagedFile, NotMirrored, Refused, UpstreamBusy, UpstreamError

WEB_DIR = Path(__file__).parent / "web"

TAGS = [
    {"name": "search", "description": "Find communities by text, id, neuron and structured filters."},
    {
        "name": "communities",
        "description": "Everything about one community: tests, neurons, family, prompts.",
    },
    {
        "name": "neurons",
        "description": "Which communities contain a neuron; which communities share neurons.",
    },
    {"name": "export", "description": "Whole result sets as a stream (NDJSON, CSV, Markdown)."},
    {"name": "mirror", "description": "Download detail files into the local mirror."},
    {"name": "meta", "description": "What this server is and what the words mean."},
]


# --------------------------------------------------------------------------- request / response bodies


class ErrorBody(BaseModel):
    """Every error answer: what kind of error, and one readable line on what went wrong."""

    error: str = Field(
        description="bad_request, unauthorized, cross_site, forbidden, not_found, method_not_allowed, "
        "not_mirrored, conflict, too_large, misdirected, rate_limited, upstream, upstream_busy or damaged"
    )
    detail: str = Field(description="what went wrong, in one readable line")


#: When each error answer happens (OpenAPI documentation of the routes).
ERRORS: dict[int, str] = {
    400: "An unknown parameter or body field, or a value that is not allowed (`bad_request`).",
    401: "A missing or wrong API key, when the server sets NC_API_KEYS (`unauthorized`).",
    403: "A request that a web page of another origin made (`cross_site`; see NC_CORS_ORIGINS), or something "
    "this server does not do (`forbidden`).",
    404: "No such community, detail file, job or route (`not_found`).",
    409: "The detail file is not in the local mirror, and this server may not download it (`not_mirrored`).",
    413: "The request body is too large (`too_large`).",
    421: "The server does not answer to this host name (`misdirected`; see NC_ALLOWED_HOSTS).",
    429: "Too many requests from this client (`rate_limited`; see Retry-After).",
    502: "The release could not be read upstream, or one of its files has an unexpected shape (`upstream`).",
    503: "Upstream asks to wait (`upstream_busy`; see Retry-After), a mirrored file is damaged (`damaged`), or "
    "the server cannot read or write its data directory or local release (`storage`; the server log names "
    "the path).",
}


#: Content-Security-Policy of the start page: only this server's own scripts, styles and requests run there.
SPA_CSP = (
    "default-src 'none'; script-src 'self'; style-src 'self'; img-src 'self' data:; connect-src 'self'; "
    "base-uri 'none'; form-action 'none'"
)
#: A window that a page of another site opened keeps no handle on the HTML pages (frames are not affected, so
#: Colab and Jupyter still show the start page).
ISOLATED = {"Cross-Origin-Opener-Policy": "same-origin"}
#: Why an answer that is a plain list came back empty (``/api/v1/similar``), or what qualifies an export (its
#: notes, joined by " | "; e.g. neuron filters that see only the mirrored communities): one line of ASCII.
NOTE_HEADER = "X-NC-Note"
#: Most unknown ids a mirror plan names in ``not_in_release`` (``not_in_release_more`` counts the rest).
MAX_UNKNOWN = 100
#: The ``gfm`` parameter of the Markdown answers.  Without it they hold no word joiners, so that a phrase quoted
#: from them finds its text again (a query also ignores the backslashes that escape Markdown's special
#: characters); the page asks for it where people copy Markdown.
GFM_HELP = (
    "For md: Markdown for a GFM view (GitHub, Jupyter) that people read: an invisible word joiner (U+2060) "
    "goes into each address and e-mail address of the data, so that the view makes no link of it. Off by "
    "default: the text is then the release's, with Markdown's special characters escaped by a backslash "
    "(a query ignores those backslashes and the joiners, so a quoted phrase finds its text either way)."
)


def _page_headers() -> dict[str, str]:
    from .render import PAGE_CSP

    return {"Content-Security-Policy": PAGE_CSP, **ISOLATED}


def _errors(*codes: int) -> dict[int | str, dict[str, Any]]:
    """OpenAPI ``responses`` for error answers (all of them :class:`ErrorBody`)."""
    return {code: {"model": ErrorBody, "description": ERRORS[code]} for code in codes}


def _query_or_text(schema: dict[str, Any]) -> None:
    """OpenAPI: an entry of ``queries`` is a query object or a plain query string."""
    items = schema.get("items")
    if isinstance(items, dict):
        schema["items"] = {"anyOf": [items, {"type": "string", "maxLength": MAX_QUERY_CHARS}]}


class BatchSearchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    queries: list[SearchQuery] = Field(
        description="search queries (objects or plain query strings)", json_schema_extra=_query_or_text
    )

    @field_validator("queries", mode="before")
    @classmethod
    def _texts_are_queries(cls, value: Any) -> Any:
        """A plain string is the query text (``"plural"`` = ``{"q": "plural"}``), so that a mistake in
        either form is named at its place (``queries.2.q: …``)."""
        if isinstance(value, list):
            return [{"q": item} if isinstance(item, str) else item for item in value]
        return value


class BatchSearchResponse(BaseModel):
    results: list[SearchResponse]
    took_ms: float


class BatchCommunitiesRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    ids: list[str] = Field(description="community ids (also accepted: #c/228121 or explorer links)")
    max_prompts: int | None = Field(default=5, ge=0, le=100)


class BatchCommunitiesResponse(BaseModel):
    communities: list[CommunityDetail]
    #: Ids that are not in this release.
    missing: list[str] = Field(default_factory=list)
    #: Known ids whose detail file cannot be read -> reason: "no detail file in the release", or why not
    #: now (not mirrored while offline, upstream unavailable, damaged).
    unavailable: dict[str, str] = Field(default_factory=dict)


class RandomResponse(BaseModel):
    communities: list[CommunitySummary]
    seed: int | None = Field(
        default=None,
        description="the seed of this draw (the one given, or one drawn here): give it as `seed` to draw the "
        "same communities again",
    )
    notes: list[str] = Field(
        default_factory=list,
        description="what qualifies the hits of `q` drawn from, as a search's notes do: a neuron filter or "
        "in:prompts sees only the communities whose detail files are mirrored",
    )


class LocalReleaseInfo(BaseModel):
    """The ``local`` object of ``GET /api/v1/info`` (only when a local release is served)."""

    name: str = Field(
        description="the release's name (`source` is `local:<name>`, `release_id` `local-<name>`)"
    )
    built_at: str = Field(description="when `communities local build` wrote the release (UTC, ISO 8601)")
    decoded: bool = Field(
        description="whether prompts are text (a tokenizer was given) or token ids such as ⟨1⟩"
    )
    caps: str = Field(
        description="the note on capped counts: the pipeline tests at most so many prompts per community "
        "(ASSIGN_CAP), so `n_tested` and `n_prompts` are not comparable with Goodfire's release"
    )


class ServerInfo(BaseModel):
    """``GET /api/v1/info``: what this process serves.  One process serves one release: Goodfire's
    (``source`` ``goodfire``) or a local release built from a pipeline world (``local:<name>``)."""

    model_config = ConfigDict(extra="allow")

    source: str = Field(
        description="`goodfire` (Goodfire's published release) or `local:<name>` (a local release built "
        "with `communities local build` from a pipeline world)"
    )
    model: str = Field(description="the model whose MLP neurons the communities group")
    release_url: str | None = Field(
        description="where Goodfire's release is read from; null for a local release (its directory is "
        "never part of an answer)"
    )
    release_id: str = Field(description="Goodfire's release id, or `local-<name>`")
    communities: int
    classes: list[ClassInfo] = Field(
        description="the classes with counts and colours; a local release without labels has the class "
        "`unlabelled`"
    )
    gammas: list[int | float] = Field(
        description="the Leiden resolutions of the release: whole (64) or fractional (0.5) numbers"
    )
    layers: list[int] = Field(description="the lowest and highest layer that communities reach")
    curated: int
    neurons_median: int | None = None
    neurons_max: int | None = None
    stats: dict[str, Any] = Field(
        description="the release's own statistics; `coverage_4` and `coverage_12` are null for a local "
        "release, and coverage is never compared across sources"
    )
    explorer_url: str | None = Field(description="Goodfire's explorer; null for a local release (no links)")
    research_url: str
    thresholds: dict[str, float] = Field(
        description="the thresholds of the tests (`tau_nec`, `tau_suff`, `tau_layer`); a local release "
        "names the ones it was built with"
    )
    mirror: dict[str, Any] = Field(
        description="how much of the release is here and what a mirror job may do (as `GET /api/v1/mirror`); "
        "a local release is complete and refuses every mirror job"
    )
    neurons: dict[str, Any]
    offline: bool
    remote_fetch: bool
    network_requests: int
    local: LocalReleaseInfo | None = Field(
        default=None,
        description="only when a local release is served: its name, build time, decoding and caps",
    )
    version: str = Field(description="the version of this interface")
    mcp: bool = Field(description="whether `/mcp` serves the MCP endpoint")


#: How each comma-list parameter is written, for the message when one lists nothing (``class=,``).
_CSV_EXAMPLES = {
    "ids": "ids=228121,213330",
    "class": "class=grammar,topic",
    "exclude_class": "exclude_class=topic",
    "gamma": "gamma=64,256",
    "neuron": "neuron=L2:1857",
    "scope": "scope=prompts",
    "sections": "sections=overview,prompts",
}


def _csv(value: str | None, name: str) -> list[str] | None:
    """A comma-list parameter: its items, or None when it is not given or empty (``class=``).

    A value that lists no item (``class=,``) is refused, as the inline ``class:,`` is: read as no filter, it
    would widen the search to everything.
    """
    if value is None or not value.strip():
        return None
    items = [v.strip() for v in value.split(",") if v.strip()]
    if not items:
        raise HTTPException(400, f"{name}: no value given (e.g. {_CSV_EXAMPLES.get(name, name + '=…')})")
    return items


def _csv_gamma(value: str | None) -> list[int | float] | None:
    """The ``gamma`` parameter: whole (64) and fractional (0.5) resolutions; the search checks the rest."""
    items = _csv(value, "gamma")
    if items is None:
        return None
    gammas = [as_gamma(v) for v in items]
    if any(g is None or g <= 0 for g in gammas):
        raise HTTPException(
            400, f"gamma: expected a comma list of positive numbers (64,256 or 0.5), got {value!r}"
        )
    return gammas  # type: ignore[return-value]


#: Where FastAPI says a request value came from (the first part of an error's location).
_SOURCES = frozenset({"query", "path", "body", "header", "cookie"})


def _validation_message(exc: Exception, *, fields: list[str] | None = None, most: int = 5) -> str:
    """One readable line for a validation error: ``where: what`` for each problem.

    For FastAPI's request errors the source (query, body, ...) is left out of the place
    named; ``fields`` are the fields of the request body, named after an unknown one.
    """
    errors = getattr(exc, "errors", None)
    if not callable(errors):
        return str(exc)
    items = list(errors())
    parts = []
    for err in items[:most]:
        loc = [str(x) for x in err.get("loc", ())]
        source = loc.pop(0) if isinstance(exc, RequestValidationError) and loc and loc[0] in _SOURCES else ""
        kind = err.get("type")
        if kind == "json_invalid":
            parts.append(f"body: not valid JSON ({(err.get('ctx') or {}).get('error', 'cannot be read')})")
            continue
        if kind == "extra_forbidden":
            msg = "unknown field" + (f"; known: {', '.join(fields)}" if fields and len(loc) == 1 else "")
        else:
            msg = str(err.get("msg", "invalid value")).removeprefix("Value error, ")
        where = ".".join(loc) or source
        parts.append(f"{where}: {msg}" if where else msg)
    if len(items) > most:
        parts.append(f"and {len(items) - most} more")
    return "; ".join(parts) or str(exc)


def _body_fields(request: Request) -> list[str]:
    """The fields of the route's request body (a pydantic model), for naming them after an unknown one."""
    field = getattr(request.scope.get("route"), "body_field", None)
    model = getattr(getattr(field, "field_info", None), "annotation", None)
    fields = getattr(model, "model_fields", None)
    if not isinstance(fields, dict):
        return []
    return sorted(f.alias or name for name, f in fields.items())


def mcp_available() -> bool:
    """Whether this installation can serve the MCP endpoint (the MCP SDK imports)."""
    try:
        from .mcp_server import build_server  # noqa: F401
    except ImportError:
        return False
    return True


def _app_summary(nc: Communities) -> str:
    if nc.is_local:
        return f"Search, read and export the neuron communities of the local release {nc.local_name}."
    return "Search, read and export Goodfire's neuron communities of Llama-3.1-8B."


def _app_description(nc: Communities, *, mcp: bool) -> str:
    """The OpenAPI description: what this process serves (known without loading the release)."""
    errors = (
        'Every error answers `{"error": …, "detail": …}` (schema ErrorBody): `error` names the kind, '
        "`detail` says what went wrong in one line.\n\n"
    )
    guide = "Language models: see `/llms.txt`" + (" or connect to `/mcp`" if mcp else "") + ".\n\n"
    if nc.is_local:
        name = nc.local_name
        return (
            f"Interface to the local release `{name}` (`source` `local:{name}`, `release_id` `local-{name}`): "
            "neuron communities that a run of the neuron-communities pipeline found in a model of its own "
            "(`GET /api/v1/info` names it), each with necessity/sufficiency tests and the prompts of its world. "
            "Communities without a label are in the class `unlabelled`; gammas may be fractional (0.5); there "
            "are no explorer links (`url` is null); counts are capped (`local.caps` of `GET /api/v1/info`) and "
            "are not comparable with Goodfire's release.\n\n"
            "Start with `GET /api/v1/search?q=…` (or `sort=gamma`), open a hit with "
            "`GET /api/v1/communities/{id}`, find the communities of a neuron with "
            "`GET /api/v1/neurons/L<layer>:<index>`, and read `GET /api/v1/glossary` for the vocabulary. "
            + guide
            + errors
            + "The data comes from the operator's own pipeline run; this service reads the release directory "
            "read-only and never downloads anything."
        )
    return (
        "Unofficial interface to the [neuron communities](https://www.goodfire.com/research/neuron-communities) "
        "published by Goodfire: 1,941 labelled groups of MLP neurons of Llama-3.1-8B that together carry one "
        "next-token behaviour, each with necessity/sufficiency tests and held-out prompts.\n\n"
        "Start with `GET /api/v1/search?q=…`, open a hit with `GET /api/v1/communities/{id}`, find the "
        "communities of a neuron with `GET /api/v1/neurons/L2:1857`, and read `GET /api/v1/glossary` for the "
        "vocabulary. "
        + guide
        + errors
        + "The data belongs to Goodfire AI; this service reads the published files and caches them locally."
    )


def create_app(
    service: Communities | None = None, settings: Settings | None = None, *, mcp: bool = True
) -> FastAPI:
    """Build the application.  Pass a :class:`Communities` to share one, or settings to create one."""
    owned = service is None
    nc = service or Communities(settings)
    settings = nc.settings
    redact_access_log()  # keys sent as ?api_key= must not end up in log files
    #: "storage": the release could not be loaded because the data directory is not usable (see /healthz)
    health: dict[str, bool] = {"storage": False}
    #: The warm-up /healthz tries again in the background (the operator may have fixed the storage; a probe
    #: sends no search that would load the rest): from the local data only, one at a time, at most every
    #: HEALTH_RETRY_SECONDS.
    retry: dict[str, Any] = {"at": None, "thread": None}
    retry_lock = threading.Lock()

    def warm_again() -> None:
        with retry_lock:
            now = time.monotonic()
            running = retry["thread"] is not None and retry["thread"].is_alive()
            if running or (retry["at"] is not None and now - retry["at"] < HEALTH_RETRY_SECONDS):
                return
            retry["at"] = now
            thread = threading.Thread(
                target=_warm, args=(nc, health), kwargs={"local_only": True}, name="nc-warm", daemon=True
            )
            retry["thread"] = thread
        thread.start()

    mcp_server = None
    mcp_app = None
    if mcp:
        try:
            from .mcp_server import build_server, http_app

            mcp_server = build_server(nc)
            mcp_app = http_app(mcp_server, settings)
        except ImportError:
            mcp_server = mcp_app = None  # the optional "mcp" package is not installed

    @contextlib.asynccontextmanager
    async def lifespan(_app: FastAPI):  # noqa: ANN202
        warm = threading.Thread(target=_warm, args=(nc, health), name="nc-warm", daemon=True)
        warm.start()
        try:
            if mcp_server is not None:
                async with mcp_server.session_manager.run():
                    yield
            else:
                yield
        finally:
            # Stop background downloads so that the process can exit promptly.
            if owned:
                nc.close()
            else:
                nc.stop_jobs()

    app = FastAPI(
        title="Neuron Communities Interface",
        version=__version__,
        summary=_app_summary(nc),
        description=_app_description(nc, mcp=mcp_app is not None),
        openapi_tags=TAGS,
        lifespan=lifespan,
        # /docs is this package's own page (web/docs.html): it loads nothing from other sites and works
        # behind a path prefix.  FastAPI's pages load their scripts from a CDN.
        docs_url=None,
        redoc_url=None,
        # Answers the gate gives on every route (see gate.py), and unknown parameters (rejected everywhere).
        responses=_errors(400, 401, 403, 421, 429),
    )
    app.state.service = nc
    app.state.mcp = mcp_app is not None

    default_openapi = app.openapi

    def openapi() -> dict[str, Any]:
        """The OpenAPI document without FastAPI's 422 answers: this API answers 400 with an ErrorBody."""
        if app.openapi_schema is None:
            schema = default_openapi()
            for item in schema.get("paths", {}).values():
                for operation in item.values():
                    if isinstance(operation, dict):
                        operation.get("responses", {}).pop("422", None)
            for name in ("HTTPValidationError", "ValidationError"):
                schema.get("components", {}).get("schemas", {}).pop(name, None)
        return app.openapi_schema  # type: ignore[return-value]

    app.openapi = openapi  # type: ignore[method-assign]
    # Middleware added last runs first: CORS answers preflights, then the gate checks host, key,
    # rate and body size before anything else runs (see gate.py).
    app.add_middleware(GZipMiddleware, minimum_size=1024)
    app.add_middleware(Gate, settings=settings)
    if settings.cors_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=list(settings.cors_origins),
            allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
            allow_headers=["*"],
            expose_headers=["Retry-After", "Mcp-Session-Id", NOTE_HEADER],
        )

    # The gate enforces the key; this only tells /docs and the OpenAPI document how to send it.
    api = Depends(
        APIKeyHeader(
            name="X-API-Key", auto_error=False, description="Needed when the server sets NC_API_KEYS."
        )
    )
    cache_scope = "private" if settings.api_keys else "public"

    def _known(*names: str):  # noqa: ANN202 - FastAPI dependency
        """Reject query parameters an endpoint does not know (a typo would otherwise be ignored silently)."""
        allowed = set(names) | {"api_key"}

        def check(request: Request) -> None:
            unknown = sorted(set(request.query_params) - allowed)
            if unknown:
                raise HTTPException(
                    400,
                    f"unknown parameter(s): {', '.join(unknown)}; known: {', '.join(sorted(allowed - {'api_key'}))}",
                )

        return Depends(check)

    # ------------------------------------------------------------------ errors

    # Starlette's HTTPException: the routes' own and the router's (no such route 404, wrong method 405).
    @app.exception_handler(StarletteHTTPException)
    async def _http_error(_request: Request, exc: StarletteHTTPException) -> JSONResponse:
        names = {
            400: "bad_request", 401: "unauthorized", 403: "forbidden", 404: "not_found", 405: "method_not_allowed",
            409: "conflict", 413: "too_large", 429: "rate_limited", 503: "busy",
        }  # fmt: skip
        name = names.get(exc.status_code)
        if name is None:
            try:
                name = HTTPStatus(exc.status_code).phrase.lower().replace(" ", "_").replace("-", "_")
            except ValueError:
                name = "error"
        body = {"error": name, "detail": exc.detail}
        return JSONResponse(body, status_code=exc.status_code, headers=exc.headers)

    @app.exception_handler(RequestValidationError)
    async def _invalid_request(request: Request, exc: RequestValidationError) -> JSONResponse:
        # A parameter or body value of the wrong type or out of range: 400 with one readable line, like
        # every other mistake in a request (FastAPI's default would be 422 with a list of objects).
        detail = _validation_message(exc, fields=_body_fields(request))
        return JSONResponse({"error": "bad_request", "detail": detail}, status_code=400)

    @app.exception_handler(NotFound)
    async def _not_found(_request: Request, exc: NotFound) -> JSONResponse:
        return JSONResponse({"error": "not_found", "detail": str(exc)}, status_code=404)

    @app.exception_handler(NotMirrored)
    async def _not_mirrored(_request: Request, exc: NotMirrored) -> JSONResponse:
        return JSONResponse({"error": "not_mirrored", "detail": str(exc)}, status_code=409)

    @app.exception_handler(UpstreamBusy)
    async def _upstream_busy(_request: Request, exc: UpstreamBusy) -> JSONResponse:
        # Retry-After is what is left of the pause upstream asked for: every request waits for it, so a
        # client that asks sooner asks in vain (60 s where that is not known).
        wait = exc.retry_after
        known = wait is not None and math.isfinite(wait) and wait > 0
        return JSONResponse(
            {"error": "upstream_busy", "detail": str(exc)},
            status_code=503,
            headers={"Retry-After": str(math.ceil(wait)) if known else "60"},
        )

    @app.exception_handler(UpstreamError)
    async def _upstream(_request: Request, exc: UpstreamError) -> JSONResponse:
        return JSONResponse({"error": "upstream", "detail": str(exc)}, status_code=502)

    @app.exception_handler(DamagedFile)
    async def _damaged(_request: Request, exc: DamagedFile) -> JSONResponse:
        return JSONResponse({"error": "damaged", "detail": str(exc)}, status_code=503)

    @app.exception_handler(Refused)
    async def _forbidden(_request: Request, exc: Refused) -> JSONResponse:
        return JSONResponse({"error": "forbidden", "detail": str(exc)}, status_code=403)

    # The operating system refused a file or directory of the data directory (or the manifest database cannot
    # be opened): trouble of this server, not a refusal and not the client's mistake.  The path goes to the log.
    async def _storage(request: Request, exc: Exception) -> JSONResponse:
        storage_trouble(exc, f"{request.method} {request.url.path}")
        if not nc.warmed:
            health["storage"] = True  # /healthz says so until the release loads
        return JSONResponse({"error": "storage", "detail": STORAGE_TROUBLE}, status_code=503)

    app.add_exception_handler(OSError, _storage)
    app.add_exception_handler(sqlite3.OperationalError, _storage)

    @app.exception_handler(MirrorTooLarge)
    async def _too_large_a_job(_request: Request, exc: MirrorTooLarge) -> JSONResponse:
        # More than this server takes per job: refused for good, like a switched-off mirror.
        return JSONResponse({"error": "forbidden", "detail": str(exc)}, status_code=403)

    @app.exception_handler(QueueFull)
    async def _queue_full(_request: Request, exc: QueueFull) -> JSONResponse:
        return JSONResponse(
            {"error": "rate_limited", "detail": str(exc)}, status_code=429, headers={"Retry-After": "60"}
        )

    @app.exception_handler(ValueError)
    async def _bad_request(_request: Request, exc: ValueError) -> JSONResponse:
        return JSONResponse({"error": "bad_request", "detail": _validation_message(exc)}, status_code=400)

    # ------------------------------------------------------------------ meta

    @app.get("/healthz", include_in_schema=False, response_model=None)
    async def healthz() -> Any:
        # async on purpose: it must answer even when every worker thread is busy.  It fails while the
        # release cannot be loaded because the server may not read or write its data directory (a read-only
        # directory that holds a mirror is fine); other failures (Goodfire unreachable) show on the routes.
        # "Loaded" is all of the warm-up (the index, the mirrored details, the search index): a release whose
        # index loads while the rest fails on its storage answers every data route with 503 as well.  The
        # warm-up is tried again in the background (from the local data only), so that a probe sees the
        # server recover once the storage is fixed, without a search or a restart.
        if health["storage"] and not nc.warmed:
            warm_again()
            return JSONResponse(
                {"ok": False, "error": "storage", "detail": STORAGE_TROUBLE, "version": __version__},
                status_code=503,
            )
        return {"ok": True, "version": __version__}

    #: Errors of routes that read the release (the index is fetched on first use).
    DATA = _errors(502, 503)

    @app.get(
        "/api/v1/info", tags=["meta"], dependencies=[api, _known()], response_model=None,
        responses={200: {"model": ServerInfo}, **DATA},
        summary="About this server and the release",
        description="`source` says which release this process serves: `goodfire` or `local:<name>` (a local "
        "release, with the object `local`).  No answer of this server names a directory or a file path.",
    )  # fmt: skip
    def info() -> dict[str, Any]:
        out = nc.info()
        out["version"] = __version__
        out["mcp"] = mcp_app is not None
        return out

    @app.get(
        "/api/v1/classes",
        tags=["meta"],
        dependencies=[api, _known()],
        responses=DATA,
        summary="The classes with counts and colours",
        description="Goodfire's release has six classes; a local release without labels has only "
        "`unlabelled` (no label yet), and a labels file may add classes of its own.",
    )
    def classes() -> dict[str, Any]:
        return {"classes": [c.model_dump() for c in nc.catalog.classes]}

    @app.get(
        "/api/v1/glossary", tags=["meta"], dependencies=[api, _known("lang")], summary="What the words mean"
    )
    def glossary(lang: Annotated[str, Query(description="en | de")] = "en") -> dict[str, Any]:
        return nc.glossary(lang)

    @app.get("/llms.txt", include_in_schema=False, response_class=PlainTextResponse)
    def llms(request: Request) -> str:
        # Behind a proxy that does not pass the public host on (Colab), the request only knows an internal
        # name; whoever starts the server can set the public address (see nc_interface.notebook).
        public = getattr(request.app.state, "public_url", None)
        manifest = (getattr(nc.source, "manifest", None) or {}) if nc.is_local else {}
        return llms_txt(
            str(public or request.base_url).rstrip("/"),
            mcp=mcp_app is not None,
            local=nc.local_name,
            model=str(manifest.get("model") or ""),
        )

    # ------------------------------------------------------------------ search

    def _query_from_params(
        q: Annotated[
            str,
            Query(description="Free text, an id, a neuron and/or inline filters such as `class:grammar`."),
        ] = "",
        ids: Annotated[str | None, Query(description="Comma list of community ids to restrict to.")] = None,
        cls: Annotated[
            str | None, Query(alias="class", description="Comma list of classes (id or name).")
        ] = None,
        exclude_class: Annotated[
            str | None, Query(description="Comma list of classes to leave out (id or name).")
        ] = None,
        gamma: Annotated[
            str | None,
            Query(
                description="Comma list of gammas: whole (64, 256, 1024) or, in a local release, fractional (0.5)."
            ),
        ] = None,
        min_neurons: Annotated[int | None, Query(ge=0)] = None,
        max_neurons: Annotated[int | None, Query(ge=0)] = None,
        min_layers: Annotated[int | None, Query(ge=0)] = None,
        max_layers: Annotated[int | None, Query(ge=0)] = None,
        layer_from: Annotated[
            int | None, Query(ge=0, description="Main span overlaps layer_from..layer_to.")
        ] = None,
        layer_to: Annotated[int | None, Query(ge=0)] = None,
        span_within: Annotated[
            bool, Query(description="Main span must lie inside layer_from..layer_to.")
        ] = False,
        min_prompts: Annotated[int | None, Query(ge=0)] = None,
        max_prompts: Annotated[int | None, Query(ge=0)] = None,
        min_nec: float | None = None,
        max_nec: float | None = None,
        min_suff: float | None = None,
        max_suff: float | None = None,
        curated: bool | None = None,
        mirrored: Annotated[
            bool | None, Query(description="Only communities whose detail file is (not) mirrored.")
        ] = None,
        neuron: Annotated[
            str | None, Query(description="Comma list of neurons the community must contain (L2:1857).")
        ] = None,
        scope: Annotated[str | None, Query(description="Comma list of labels, prompts.")] = None,
        match: Annotated[str, Query(description="words | substring | regex")] = "words",
        sort: Annotated[
            str | None,
            Query(
                description="relevance (the default) | prompts | neurons | layers | layer | nec | suff | gamma | "
                "name | id | random.  seed:N with no sort given means random; next to a sort given here, even "
                "relevance, the seed orders nothing (a note says so)."
            ),
        ] = None,
        desc: Annotated[
            bool | None, Query(description="Largest first (default depends on the sort key).")
        ] = None,
        limit: Annotated[int, Query(ge=0, le=5000)] = 20,
        offset: Annotated[int, Query(ge=0)] = 0,
        seed: int | None = None,
        facets: bool = True,
    ) -> SearchQuery:
        data: dict[str, Any] = {
            "q": q, "ids": _csv(ids, "ids"), "classes": _csv(cls, "class"),
            "exclude_classes": _csv(exclude_class, "exclude_class"),
            "gammas": _csv_gamma(gamma),
            "min_neurons": min_neurons, "max_neurons": max_neurons, "min_layers": min_layers, "max_layers": max_layers,
            "layer_from": layer_from, "layer_to": layer_to, "span_within": span_within,
            "min_prompts": min_prompts, "max_prompts": max_prompts, "min_nec": min_nec, "max_nec": max_nec,
            "min_suff": min_suff, "max_suff": max_suff, "curated": curated, "mirrored": mirrored,
            "neurons": _csv(neuron, "neuron"), "scopes": _csv(scope, "scope"), "match": match, "sort": sort,
            "desc": desc,
            "limit": limit, "offset": offset, "seed": seed, "facets": facets,
        }  # fmt: skip
        try:
            return SearchQuery.model_validate({k: v for k, v in data.items() if v is not None})
        except Exception as exc:  # pydantic.ValidationError -> 400 with a readable message
            raise HTTPException(400, _validation_message(exc)) from None

    SEARCH_PARAMS = (
        "q", "ids", "class", "exclude_class", "gamma", "min_neurons", "max_neurons", "min_layers", "max_layers",
        "layer_from",
        "layer_to", "span_within", "min_prompts", "max_prompts", "min_nec", "max_nec", "min_suff", "max_suff",
        "curated", "mirrored", "neuron", "scope", "match", "sort", "desc", "limit", "offset", "seed", "facets",
    )  # fmt: skip

    @app.get(
        "/api/v1/search", tags=["search"], dependencies=[api, _known(*SEARCH_PARAMS, "format", "gfm")],
        response_model=SearchResponse, summary="Search the communities",
        responses={200: {"content": {"text/markdown": {}}}, **DATA},
    )  # fmt: skip
    def search_get(
        query: Annotated[SearchQuery, Depends(_query_from_params)],
        format: Annotated[str, Query(description="json | md (a compact Markdown list)")] = "json",
        gfm: Annotated[bool, Query(description=GFM_HELP)] = False,
    ) -> Any:
        res = nc.search(query)
        fmt = format.lower()
        if fmt == "json":
            return res
        if fmt in ("md", "markdown"):
            from .render import search_markdown

            return PlainTextResponse(search_markdown(res, gfm=gfm), media_type="text/markdown; charset=utf-8")
        raise HTTPException(400, "format must be json or md")

    @app.post(
        "/api/v1/search",
        tags=["search"],
        dependencies=[api, _known()],
        response_model=SearchResponse,
        responses={**_errors(413), **DATA},
        summary="Search (JSON body)",
    )
    def search_post(query: SearchQuery) -> SearchResponse:
        return nc.search(query)

    @app.post(
        "/api/v1/search/batch", tags=["search"], dependencies=[api, _known()], response_model=BatchSearchResponse,
        responses={**_errors(413), **DATA}, summary="Run many searches in one request",
    )  # fmt: skip
    def search_batch(request: BatchSearchRequest) -> BatchSearchResponse:
        started = time.perf_counter()
        results = nc.batch_search(request.queries)
        return BatchSearchResponse(results=results, took_ms=round((time.perf_counter() - started) * 1000, 2))

    @app.get(
        "/api/v1/similar", tags=["search"], dependencies=[api, _known("community", "text", "top")],
        response_model=list[SimilarHit], responses={**_errors(404), **DATA},
        summary="Communities whose label and description read alike",
        description=f"An empty list names its reason in the `{NOTE_HEADER}` header (a community without a "
        "label or description has nothing to compare; an unlabelled local release has no labels at all).",
    )  # fmt: skip
    def similar(
        response: Response,
        community: Annotated[str | None, Query(description="Community id to start from.")] = None,
        text: Annotated[str | None, Query(description="Or: free text (English).")] = None,
        top: Annotated[int, Query(ge=1, le=200)] = 10,
    ) -> list[SimilarHit]:
        hits, note = nc.similar_with_note(community, text=text, top=top)
        if note:  # an empty list says why in a header (the body stays a list)
            response.headers[NOTE_HEADER] = note.encode("ascii", "replace").decode()
        return hits

    @app.get(
        "/api/v1/random", tags=["search"], dependencies=[api, _known("n", "seed", "q")],
        response_model=RandomResponse, responses=DATA,
        summary="A few random communities (optionally among the hits of a search)",
    )  # fmt: skip
    def random_communities(
        n: Annotated[int, Query(ge=1, le=50)] = 5,
        seed: Annotated[
            int | None,
            Query(
                description="Give a seed to get the same picks again; without one, one is drawn and returned."
            ),
        ] = None,
        q: Annotated[
            str | None,
            Query(description="Pick among the hits of this search (its order and `sort:` do not matter)."),
        ] = None,
    ) -> RandomResponse:
        picks, used, notes = nc.draw_with_notes(n, seed=seed, query=q or None)
        return RandomResponse(communities=picks, seed=used, notes=notes)

    # ------------------------------------------------------------------ communities

    def _sections(value: str | None) -> list[str] | None:
        items = _csv(value, "sections")
        if items is None or items == ["all"]:
            return None
        unknown = sorted(set(items) - set(SECTIONS))
        if unknown:
            raise HTTPException(
                400, f"unknown section(s) {', '.join(unknown)}; choose from {', '.join(SECTIONS)} or all"
            )
        return items

    @app.get(
        "/api/v1/communities/{ref}", tags=["communities"], dependencies=[api, _known("max_prompts", "format", "sections", "lang", "gfm")],
        response_model=CommunityDetail, summary="One community: tests, neurons, family, coverage and prompts",
        responses={200: {"content": {"text/markdown": {}, "text/plain": {}, "text/html": {}}}, **_errors(404, 409), **DATA},
    )  # fmt: skip
    def community(
        ref: str,
        max_prompts: Annotated[
            int | None,
            Query(ge=0, le=100, description="Keep only the first prompts (default: all, up to 100)."),
        ] = None,
        format: Annotated[str, Query(description="json | md | txt | html (print-ready page)")] = "json",
        sections: Annotated[
            str | None,
            Query(
                description="For md/txt: comma list of overview, tests, neurons, family, coverage, prompts."
            ),
        ] = None,
        lang: Annotated[str, Query(description="For html: en | de")] = "en",
        gfm: Annotated[bool, Query(description=GFM_HELP)] = False,
    ) -> Any:
        fmt = format.lower()
        if fmt not in ("json", "md", "markdown", "txt", "text", "html"):
            raise HTTPException(400, "format must be one of json, md, txt, html")
        chosen = _sections(sections)
        detail = nc.community(ref, max_prompts=max_prompts)
        if fmt == "json":
            return detail
        from . import render

        if fmt in ("md", "markdown"):
            text = render.community_markdown(detail, sections=chosen, max_prompts=None, gfm=gfm)
            return PlainTextResponse(text, media_type="text/markdown; charset=utf-8")
        if fmt in ("txt", "text"):
            return PlainTextResponse(render.community_text(detail, sections=chosen, max_prompts=None))
        # links: the page's own links (start page, Markdown, JSON, family) lead from where it is served
        return HTMLResponse(
            render.community_html(detail, max_prompts=None, lang=lang, links="api", source=nc.source_name),
            headers=_page_headers(),
        )

    @app.get(
        "/api/v1/communities/{ref}/summary", tags=["communities"], dependencies=[api, _known()],
        response_model=CommunitySummary, responses={**_errors(404), **DATA},
        summary="The index entry of a community (never downloads anything)",
    )  # fmt: skip
    def community_summary(ref: str) -> CommunitySummary:
        return nc.summary(ref)

    @app.get(
        "/api/v1/communities/{ref}/raw", tags=["communities"], dependencies=[api, _known()],
        responses={**_errors(404, 409), **DATA}, summary="The untouched upstream detail file (format compact-v2)",
    )  # fmt: skip
    def community_raw(ref: str) -> Any:
        return JSONResponse(nc.raw(ref), headers={"Cache-Control": f"{cache_scope}, max-age=86400"})

    @app.post(
        "/api/v1/communities/batch", tags=["communities"], dependencies=[api, _known()], response_model=BatchCommunitiesResponse,
        responses={**_errors(413), **DATA}, summary="Several communities in one request",
    )  # fmt: skip
    def communities_batch(request: BatchCommunitiesRequest) -> BatchCommunitiesResponse:
        if len(request.ids) > settings.max_batch_size:
            raise HTTPException(400, f"at most {settings.max_batch_size} ids per request")
        res = nc.communities(request.ids, max_prompts=request.max_prompts)
        return BatchCommunitiesResponse(
            communities=res.found, missing=res.missing, unavailable=res.unavailable
        )

    @app.get(
        "/api/v1/communities/{ref}/overlap", tags=["neurons"], dependencies=[api, _known("top")],
        response_model=OverlapReport, responses={**_errors(404, 409), **DATA},
        summary="Communities that share neurons with this one",
    )  # fmt: skip
    def overlap(ref: str, top: Annotated[int, Query(ge=1, le=500)] = 20) -> OverlapReport:
        return nc.overlap(ref, top=top)

    @app.get(
        "/api/v1/neurons/{ref:path}", tags=["neurons"], dependencies=[api, _known()],
        response_model=NeuronReport, responses=DATA,
        summary="Communities that contain a neuron (L2:1857, L2/N1857, …)",
        description="Always-on hub neurons ("
        + ("their number: `neurons.always_on_hubs` of `GET /api/v1/info`" if nc.is_local else "e.g. L2:4786")
        + ") are removed from every community: no community contains them, and the answer says `always_on`.",
    )  # fmt: skip
    def neuron(ref: str) -> NeuronReport:
        return nc.neuron(ref)

    @app.get(
        "/api/v1/compare", tags=["neurons"], dependencies=[api, _known("ids")],
        response_model=CompareReport, responses={**_errors(409), **DATA},
        summary="Shared neurons and layers of 2 to 12 communities",
    )  # fmt: skip
    def compare(
        ids: Annotated[str, Query(description="Comma list of 2 to 12 community ids.")],
    ) -> CompareReport:
        return nc.compare(_csv(ids, "ids") or [])

    # ------------------------------------------------------------------ export

    def _export(
        query: SearchQuery, fmt: str, details: bool, per_community: int, gfm: bool = False
    ) -> StreamingResponse:
        from . import render

        fmt = fmt.lower()
        if fmt not in ("ndjson", "csv", "md"):
            raise HTTPException(400, "format must be one of ndjson, csv, md")
        query = query.model_copy(update={"facets": False, "offset": 0})
        # Match the query before the response starts (once, within one search's regex time), so that a bad
        # or too slow query is a 400 and not a broken file that arrived with status 200.
        found, parsed, notes = nc.matching_parsed(query)
        whole = bool(parsed.neurons)  # hits found by a neuron: name the whole community, as a search does

        def detail_of(cid: str) -> CommunityDetail | None:
            # Exports never trigger upstream downloads: details come from the mirror only.
            if not details:
                return None
            try:
                return nc.community(cid, max_prompts=per_community, remote=False)
            except Exception:  # noqa: BLE001 - not mirrored, damaged: the summary is exported instead
                return None

        def lines() -> Iterator[str]:
            if fmt == "csv":
                yield render.csv_header()
            elif fmt == "md":  # the notes (an export that sees only the mirrored communities) under the query
                shown = json.dumps(query.model_dump(exclude_defaults=True), ensure_ascii=False)
                yield render.export_head(shown, notes)
            for c in found:
                if fmt == "csv":
                    yield render.csv_line(c)
                    continue
                d = detail_of(c.id)
                if fmt == "ndjson":
                    yield render.ndjson_line(d or c)
                elif d is not None:
                    text = render.community_markdown(d, max_prompts=per_community, gfm=gfm)
                    yield "#" + text.replace("\n## ", "\n### ") + "\n"
                else:
                    yield f"- {render.summary_line(c, gfm=gfm, whole=whole)}\n"

        media = {
            "ndjson": "application/x-ndjson",
            "csv": "text/csv; charset=utf-8",
            "md": "text/markdown; charset=utf-8",
        }[fmt]
        headers = {
            "Content-Disposition": f'attachment; filename="neuron-communities.{fmt}"',
            # A stream: proxies should pass it on as it comes instead of collecting it first.
            "Cache-Control": "no-cache, no-transform",
            "X-Accel-Buffering": "no",
        }
        if notes:  # in every format (a CSV or NDJSON file has no place for them): one line of ASCII
            headers[NOTE_HEADER] = " | ".join(notes).encode("ascii", "replace").decode()
        return StreamingResponse(lines(), media_type=media, headers=headers)

    #: What both export routes say about their notes.
    EXPORT_NOTES = (
        "What qualifies the export, as the `notes` of a search do (neuron filters and `in:prompts` that see "
        "only the communities whose detail files are mirrored, a seed that orders nothing, the seed drawn for "
        f"`sort:random`), comes in the `{NOTE_HEADER}` header (one line, the notes joined by ` | `) and, for md, "
        "under the query."
    )

    @app.get(
        "/api/v1/export", tags=["export"], dependencies=[api, _known(*SEARCH_PARAMS, "format", "details", "prompts_per_community", "gfm")],
        responses=DATA, summary="Stream every hit of a search (paging parameters are ignored: everything is exported)",
        description=EXPORT_NOTES,
    )  # fmt: skip
    def export_get(
        query: Annotated[SearchQuery, Depends(_query_from_params)],
        format: Annotated[str, Query(description="ndjson | csv | md")] = "ndjson",
        details: Annotated[
            bool, Query(description="Add the detail of communities that are already mirrored (ndjson, md).")
        ] = False,
        prompts_per_community: Annotated[
            int, Query(ge=0, le=100, description="With details: prompts per community (not a search filter).")
        ] = 3,
        gfm: Annotated[bool, Query(description=GFM_HELP)] = False,
    ) -> StreamingResponse:
        return _export(query, format, details, prompts_per_community, gfm)

    @app.post(
        "/api/v1/export",
        tags=["export"],
        dependencies=[api, _known("format", "details", "prompts_per_community", "gfm")],
        responses={**_errors(413), **DATA},
        summary="Stream every hit of a search (JSON body)",
        description=EXPORT_NOTES,
    )
    def export_post(
        query: SearchQuery,
        format: Annotated[str, Query(description="ndjson | csv | md")] = "ndjson",
        details: bool = False,
        prompts_per_community: Annotated[
            int, Query(ge=0, le=100, description="With details: prompts per community (not a search filter).")
        ] = 3,
        gfm: Annotated[bool, Query(description=GFM_HELP)] = False,
    ) -> StreamingResponse:
        return _export(query, format, details, prompts_per_community, gfm)

    # ------------------------------------------------------------------ mirror

    limit = settings.max_mirror_communities
    if nc.is_local:
        MIRROR_LIMIT = (
            "This server serves a local release from its directory: it has nothing to download, so every "
            "mirror job and plan is refused with 403 (`GET /api/v1/mirror` says `allowed` false)."
        )
    else:
        MIRROR_LIMIT = (
            "A job may cover at most NC_MAX_MIRROR_COMMUNITIES communities (default 200; this server: "
            f"{limit:,}); a request for more is refused with 403, and so is every job while mirror jobs are "
            "switched off (NC_ALLOW_MIRROR=0, or NC_MAX_MIRROR_COMMUNITIES below 1), the server is offline or its "
            "data directory is read-only "
            "(`GET /api/v1/mirror` says `allowed`, `refusal` and `max_per_job`). A full mirror of the release is "
            "the operator's decision (command line `communities mirror --all`, or a higher limit) and needs "
            "Goodfire's consent."
        )

    @app.get(
        "/api/v1/mirror", tags=["mirror"], dependencies=[api, _known()], responses=DATA,
        summary="How much of the release is mirrored",
        description="Also what a mirror job may do here: `allowed` (mirror jobs are switched on, the server is "
        "online and may write its data directory; a local release: never), `refusal` (only where `allowed` is "
        "false: why, in one sentence) and `max_per_job` (NC_MAX_MIRROR_COMMUNITIES).",
    )  # fmt: skip
    def mirror_status() -> dict[str, Any]:
        return nc.mirror_status()

    def _with_notes(out: dict[str, Any], request: MirrorRequest, plan: MirrorPlan) -> dict[str, Any]:
        """``out`` (a plan's numbers, or the job of a plan) with what qualifies the plan of ``request``: the
        ``notes`` of a query's hits and the requested ids that name no community of this release."""
        if plan.notes:
            out["notes"] = plan.notes
        unknown = nc.unknown_ids(request)
        if unknown:  # left out of the plan: named rather than planned away without a word
            out["not_in_release"] = unknown[:MAX_UNKNOWN]
            if len(unknown) > MAX_UNKNOWN:  # the same shape as MCP's mirror_communities, which names fewer
                out["not_in_release_more"] = len(unknown) - MAX_UNKNOWN
        return out

    @app.post(
        "/api/v1/mirror/plan",
        tags=["mirror"],
        dependencies=[api, _known()],
        responses={**_errors(413), **DATA},
        summary="What a mirror request would download",
        description="Answers like a mirror job would: a request this server would refuse is refused. The answer: "
        "`estimate` (communities of the plan, its files, how many are present, known to be absent or still "
        "to fetch, and the estimated bytes), `sample` (the first 20 communities of the plan), for a `query` "
        "`notes` that qualify its hits as a search's do (a neuron filter or in:prompts sees only the communities "
        "whose detail files are mirrored, so such a plan holds only those) and, when some "
        "requested ids name no community of this release, `not_in_release` (the first 100 of them, left out "
        f"of the plan; `not_in_release_more` counts the rest). {MIRROR_LIMIT}",
    )
    def mirror_plan(request: MirrorRequest) -> dict[str, Any]:
        # The refusals of a job (switched off, offline, too large: 403) come from the same place.
        plan = nc.mirror_job_plan(request)
        return _with_notes({"estimate": plan.estimate(), "sample": plan.communities[:20]}, request, plan)

    @app.post(
        "/api/v1/mirror",
        tags=["mirror"],
        dependencies=[api, _known("label")],
        responses={**_errors(413), **DATA},
        summary="Start downloading detail files in the background",
        description="The answer: the job (as `GET /api/v1/mirror/jobs/{job_id}` shows it), which fetches "
        "what this request's plan lacks, with the `sample`, `notes` and `not_in_release` of that plan as "
        "`POST /api/v1/mirror/plan` gives them (`sample`: the first 20 communities of the plan; for a "
        "`query`: a neuron filter or in:prompts sees only the communities whose detail files are mirrored, "
        "so such a plan holds only those; sort:random names the seed it drew, with which the query selects "
        "the same communities again as long as its hits stay the same: those of lacks:detail change once the "
        "job has mirrored its communities). A queued or running job that already fetches every file the plan "
        "lacks is the answer itself, with its own id, label and counts, unless it is being cancelled, has "
        "given up a file or stopped early. Answers 429 when too many jobs are waiting already. "
        f"{MIRROR_LIMIT}",
    )
    def mirror_start(
        request: MirrorRequest,
        label: Annotated[
            str,
            Query(
                max_length=80,
                description="A name for the job: one line of letters, digits, spaces and . : , / ( ) + # - "
                "(agents that ask for the progress of mirror jobs read it).",
            ),
        ] = "",
    ) -> dict[str, Any]:
        # A bad label: 400 before any refusal; switched off, offline, too large: 403; too many jobs
        # waiting: 429; a bad request: 400 (handlers).  Planned once: the answer's sample and notes are those
        # of this request's plan, which a new job was given or whose missing files the job handed back
        # already fetches (a second plan of sort:random without a seed would draw other communities).  The
        # sample names them where the seed cannot: after lacks:detail the query has other hits once the job
        # has mirrored them.
        check_label(label)
        plan = nc.mirror_job_plan(request)
        job = nc.mirror_in_background(request, label, plan=plan)
        return _with_notes({**job.as_dict(), "sample": plan.communities[:20]}, request, plan)

    @app.get(
        "/api/v1/mirror/jobs",
        tags=["mirror"],
        dependencies=[api, _known()],
        summary="Mirror jobs of this server",
    )
    def mirror_jobs() -> dict[str, Any]:
        return {"jobs": [job.as_dict() for job in nc.jobs.list()]}

    @app.get(
        "/api/v1/mirror/jobs/{job_id}",
        tags=["mirror"],
        dependencies=[api, _known()],
        responses=_errors(404),
        summary="Progress of one mirror job",
    )
    def mirror_job(job_id: str) -> dict[str, Any]:
        job = nc.jobs.get(job_id)
        if job is None:
            raise HTTPException(404, "no such job")
        return job.as_dict()

    @app.delete(
        "/api/v1/mirror/jobs/{job_id}", tags=["mirror"], dependencies=[api, _known()],
        responses={
            **_errors(404), 409: {"model": ErrorBody, "description": "The job has already ended (`conflict`)."},
        },
        summary="Cancel a mirror job",
        description="A job that has already ended (done, failed, cancelled) answers 409 `conflict` and says how "
        "it ended; an unknown id answers 404.",
    )  # fmt: skip
    def mirror_cancel(job_id: str) -> dict[str, Any]:
        job = nc.jobs.get(job_id)
        if job is None:
            raise HTTPException(404, "no such job")
        if not nc.jobs.cancel(job_id):
            raise HTTPException(
                409, f"mirror job {job_id} has already ended ({job.state}); there is nothing to cancel"
            )
        return {"cancelled": job_id}

    # ------------------------------------------------------------------ pages

    @app.get(
        "/c/{ref}", include_in_schema=False, response_class=HTMLResponse,
        dependencies=[_known("max_prompts", "lang")],
    )  # fmt: skip
    def print_page(
        ref: str,
        max_prompts: Annotated[int, Query(ge=0, le=100)] = 25,
        lang: str = "en",
    ) -> HTMLResponse:
        from . import render

        page = render.community_html(
            nc.community(ref), max_prompts=max_prompts, lang=lang, links="page", source=nc.source_name
        )
        return HTMLResponse(page, headers=_page_headers())

    if WEB_DIR.is_dir():
        app.mount("/static", _RevalidatedStatic(directory=WEB_DIR), name="static")

        @app.api_route("/", methods=["GET", "HEAD"], include_in_schema=False)
        def index() -> Response:
            return FileResponse(
                WEB_DIR / "index.html",
                headers={"Cache-Control": "no-cache", "Content-Security-Policy": SPA_CSP, **ISOLATED},
            )

        @app.api_route("/docs", methods=["GET", "HEAD"], include_in_schema=False)
        def api_docs() -> Response:
            # Lists and tries the operations of openapi.json; loads only this server's own files.  It keeps
            # the API key, so a window another site opened keeps no handle on it either (no tabnabbing).
            return FileResponse(
                WEB_DIR / "docs.html",
                headers={"Cache-Control": "no-cache", "Content-Security-Policy": SPA_CSP, **ISOLATED},
            )

        @app.api_route("/docs/", methods=["GET", "HEAD"], include_in_schema=False)
        def api_docs_slash() -> Response:
            # The page's links are relative to /docs: from /docs/ they would miss.  A relative
            # redirect also finds the page behind a path prefix.
            return RedirectResponse("../docs", status_code=307)

    else:  # pragma: no cover - the web directory ships with the package

        @app.api_route("/", methods=["GET", "HEAD"], include_in_schema=False)
        def index_missing() -> dict[str, Any]:
            return {"name": "Neuron Communities Interface", "openapi": "/openapi.json", "api": "/api/v1/info"}

    if mcp_app is not None:
        # The gate serves POST /mcp in place, so no redirect to /mcp/ is needed.
        app.mount("/mcp", mcp_app)

    return app


class _RevalidatedStatic(StaticFiles):
    """Static files that browsers must revalidate (ETag), so an upgrade never mixes old and new modules."""

    def file_response(self, *args: Any, **kwargs: Any) -> Response:
        response = super().file_response(*args, **kwargs)
        response.headers["Cache-Control"] = "no-cache"
        return response


#: How often /healthz may try the warm-up again while the storage keeps the release from loading (seconds).
HEALTH_RETRY_SECONDS = 30.0


def _warm(nc: Communities, health: dict[str, bool], *, local_only: bool = False) -> None:
    # A failure here is not fatal: the first request will report the real problem.  When the server may not
    # read or write its data directory, /healthz fails as well (until the release loads, see create_app).
    try:
        nc.warm(local_only=local_only)
    except (OSError, sqlite3.OperationalError) as exc:
        storage_trouble(exc, "loading the release")
        health["storage"] = True
    except Exception:  # noqa: BLE001 - reported by the first request
        if local_only:
            # The storage no longer failed (a new data directory has no index yet: NotMirrored, as the retry
            # downloads nothing): the server is where a fresh start is whose first load failed for another
            # reason, and /healthz says what it says there.  The next request loads the release.
            health["storage"] = False
    else:
        health["storage"] = False
