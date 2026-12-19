"""The front door of the HTTP application.

One small ASGI middleware does, for every request and before any route or
request body is touched:

* **Host check** - only host names this server is meant to answer to
  (DNS-rebinding protection for a server on ``localhost``).
* **Cross-site check** - a request that a web page of another origin makes is
  refused (``Sec-Fetch-Site``, else ``Origin`` against ``Host``), unless that
  origin is listed in NC_CORS_ORIGINS or the request follows a link.  Otherwise
  any page the user visits could make a server on ``localhost`` download the
  whole release (``<img src=http://127.0.0.1:8000/c/ID>``).  Programs (curl,
  agents, the hive app) send neither header and pass.
* **API key** - on ``/api/``, ``/mcp`` and ``/c/`` when keys are configured.
* **Rate limit** - per client (a valid key, otherwise the client address).
* **Body size** - requests larger than the limit are refused.
* ``/mcp`` without a trailing slash is served in place (no redirect).

Doing this in one place, below the routing, means a mounted application or a
``--root-path`` cannot slip past it.
"""

from __future__ import annotations

import contextlib
import hmac
import json
import logging
import re
import threading
import time
from collections import OrderedDict
from collections.abc import Awaitable, Callable, MutableMapping
from typing import Any
from urllib.parse import parse_qs, unquote_plus, urlsplit

from .config import Settings

Scope = MutableMapping[str, Any]
Message = MutableMapping[str, Any]
Receive = Callable[[], Awaitable[Message]]
Send = Callable[[Message], Awaitable[None]]
ASGIApp = Callable[[Scope, Receive, Send], Awaitable[None]]

#: Host names a server answers to when NC_ALLOWED_HOSTS is not set: this machine only.
LOCAL_HOSTS = ("localhost", "127.0.0.1", "::1")
#: Paths that carry community data and therefore need the key (when keys are set) and count against the rate.
PROTECTED = ("/api/", "/mcp", "/c/")
#: Largest request body accepted (batch requests included).
MAX_BODY_BYTES = 2 * 1024 * 1024
#: Sec-Fetch-Site values of requests a page makes to its own origin, or a person makes (typed address, bookmark).
#: Not ``same-site``: every other port of 127.0.0.1 or localhost is the same site, so a page of any other local
#: web server would count as one of ours.
FRIENDLY_SITES = frozenset({"same-origin", "none"})
#: Sent with every response: no URL (which may carry ?api_key=) leaks to other sites; no type sniffing;
#: and Colab's older port proxy must not store answers inside the notebook file.
SECURITY_HEADERS = (
    (b"referrer-policy", b"no-referrer"),
    (b"x-content-type-options", b"nosniff"),
    (b"x-colab-notebook-cache-control", b"no-cache"),
)


class ClientLimiter:
    """Per-client sliding budget (requests per minute); in-memory, per process.

    The table is kept in order of each client's latest request.  Clients idle for a
    minute are forgotten from its front at most about once a second (only those, not
    the whole table), and beyond ``max_clients`` the longest-idle ones are evicted,
    so a flood of new addresses costs neither time per request nor memory without bound.
    """

    def __init__(
        self, per_minute: int, *, max_clients: int = 50_000, clock: Callable[[], float] = time.monotonic
    ):
        self.per_minute = per_minute
        self.max_clients = max(1, max_clients)
        self.clock = clock
        self._hits: OrderedDict[str, list[float]] = OrderedDict()
        self._lock = threading.Lock()
        self._swept = float("-inf")

    def __len__(self) -> int:
        """How many clients the table holds."""
        return len(self._hits)

    def allow(self, client: str) -> tuple[bool, int]:
        if self.per_minute <= 0:
            return True, 0
        now = self.clock()
        with self._lock:
            if now - self._swept >= 1.0:
                self._swept = now
                self._forget_idle(now)
            hits = self._hits.get(client)
            if hits is None:
                hits = self._hits[client] = []
            else:
                self._hits.move_to_end(client)
            expired = 0
            while expired < len(hits) and now - hits[expired] >= 60.0:
                expired += 1
            del hits[:expired]
            if len(hits) >= self.per_minute:
                return False, max(1, int(60.0 - (now - hits[0])) + 1)
            hits.append(now)
            while len(self._hits) > self.max_clients:
                self._hits.popitem(last=False)
        return True, 0

    def _forget_idle(self, now: float) -> None:
        """Drop clients without a request in the last minute (they sit at the front of the table)."""
        while self._hits:
            client, hits = next(iter(self._hits.items()))
            if hits and now - hits[-1] < 60.0:
                return
            del self._hits[client]


def host_name(host_header: str) -> str:
    """``Example.org:8000`` -> ``example.org``; ``[::1]:8000`` -> ``::1``."""
    host = host_header.strip().lower()
    if host.startswith("["):
        return host[1 : host.find("]")] if "]" in host else host
    return host.rsplit(":", 1)[0] if host.count(":") == 1 else host


def host_port(host_header: str) -> int | None:
    """``example.org:8000`` -> ``8000``; ``[::1]`` or ``example.org`` -> ``None``."""
    host = host_header.strip()
    tail = host[host.find("]") + 1 :] if host.startswith("[") else (host if host.count(":") == 1 else "")
    port = tail.rpartition(":")[2] if ":" in tail else ""
    return int(port) if port.isdigit() else None


def origin_key(origin: str) -> str:
    """An Origin header or an NC_CORS_ORIGINS entry in the form they are compared in."""
    return origin.strip().rstrip("/").lower()


def same_host(origin: str, host_header: str) -> bool:
    """Whether an Origin header names the host and port of the Host header.

    A port left out on either side is the default port of the origin's scheme, so
    ``https://example.org`` matches ``Host: example.org`` behind a TLS proxy.
    """
    try:
        parts = urlsplit(origin.strip())
        name, port = parts.hostname, parts.port
    except ValueError:  # not a URL, or a port out of range
        return False
    if parts.scheme not in ("http", "https") or not name or not host_header.strip():
        return False
    default = 443 if parts.scheme == "https" else 80
    return name == host_name(host_header) and (port or default) == (host_port(host_header) or default)


class _TooLarge(Exception):
    pass


#: Where a query parameter starts: what comes before it and its name (possibly percent-encoded), up to the "=".
#: Only that much is matched, so a parameter may start inside the value of another (``/x/a=b?api_key=…``).
_PARAM = re.compile(r"(?P<lead>^|[?&;\s])(?P<name>[^=&;#?\s\"']+)=")
#: The value of a parameter as the gate reads it (``parse_qs`` ends it only at "&"; a log line at a space).
_VALUE = re.compile(r"[^&\s]*")


def redact(text: str) -> str:
    """``text`` with the value of every ``api_key`` parameter masked, however its name is spelt or encoded.

    The gate reads the key from the decoded query (``api%5Fkey=…`` counts), so the log has to recognise
    every spelling that decodes to ``api_key``; and it reads the value up to the next "&", so the mask
    covers it that far (a key may hold ``?``, ``;``, ``'``, ``"`` or ``#``).
    """
    if "=" not in text:
        return text
    out: list[str] = []
    done = 0
    for m in _PARAM.finditer(text):
        if m.start("name") < done or unquote_plus(m.group("name")).lower() != "api_key":
            continue
        value = _VALUE.match(text, m.end())
        if value is None or not value.group(0):
            continue
        out.append(text[done : m.end()])
        out.append("***")
        done = value.end()
    out.append(text[done:])
    return "".join(out)


class RedactKeys(logging.Filter):
    """Masks API keys sent as query parameters in log lines (uvicorn's access log prints the full request path)."""

    def filter(self, record: logging.LogRecord) -> bool:
        if isinstance(record.msg, str):
            record.msg = redact(record.msg)
        if isinstance(record.args, tuple):
            record.args = tuple(redact(a) if isinstance(a, str) else a for a in record.args)
        elif isinstance(record.args, dict):
            record.args = {k: redact(v) if isinstance(v, str) else v for k, v in record.args.items()}
        return True


def redact_access_log() -> None:
    """Install :class:`RedactKeys` on uvicorn's access logger (once per process)."""
    log = logging.getLogger("uvicorn.access")
    if not any(isinstance(f, RedactKeys) for f in log.filters):
        log.addFilter(RedactKeys())


class Gate:
    def __init__(self, app: ASGIApp, settings: Settings, *, max_body: int = MAX_BODY_BYTES):
        self.app = app
        self.settings = settings
        self.max_body = max_body
        self.limiter = ClientLimiter(settings.client_rate_per_minute)
        hosts = [host_name(h) for h in (*LOCAL_HOSTS, *settings.allowed_hosts) if h]
        self.any_host = "*" in settings.allowed_hosts
        self.hosts = frozenset(hosts)
        origins = {origin_key(o) for o in settings.cors_origins if o.strip()}
        self.any_origin = "*" in origins
        self.origins = frozenset(origins - {"*"})
        self.keys = tuple(k.encode() for k in settings.api_keys)

    # -------------------------------------------------------------- helpers

    def origin_allowed(self, origin: str) -> bool:
        """Whether NC_CORS_ORIGINS lets pages of ``origin`` call this server (``*``: every origin)."""
        return bool(origin.strip()) and (self.any_origin or origin_key(origin) in self.origins)

    def cross_site(self, scope: Scope, headers: dict[str, str], relative: str) -> bool:
        """Whether this is a request that a web page of another site makes, and it is not let in.

        Browsers say where a request comes from in ``Sec-Fetch-Site``: requests of a
        page to its own origin (``same-origin``, even behind a proxy that serves the page
        under another host name, as Colab's does) and those a person starts (``none``)
        pass.  ``same-site`` counts as another site: on 127.0.0.1 every other port is the
        same site.  A cross-site request passes when NC_CORS_ORIGINS lists
        its origin, or when it is a navigation (GET or HEAD).  Pages without community
        data may be navigated to in any way, frames included (Colab and Jupyter show the
        start page in one).  Paths with community data only take a link the person
        followed in the window itself: not a frame, a prefetch, or a navigation a script
        starts without the person (it could walk a window through every community).
        Browsers without ``Sec-Fetch-Site`` are judged by ``Origin``, which must name
        this server's own host and port.  Requests with neither header (programs) pass.
        """
        origin = headers.get("origin", "")
        site = headers.get("sec-fetch-site", "").strip().lower()
        if not site:
            return (
                bool(origin)
                and not self.origin_allowed(origin)
                and not same_host(origin, headers.get("host", ""))
            )
        if site in FRIENDLY_SITES or self.origin_allowed(origin):
            return False
        mode = headers.get("sec-fetch-mode", "").strip().lower()
        if mode not in ("navigate", "nested-navigate") or scope.get("method") not in ("GET", "HEAD"):
            return True
        if not relative.startswith(PROTECTED):
            return False
        purpose = f"{headers.get('sec-purpose', '')} {headers.get('purpose', '')}".lower()
        followed = (
            mode == "navigate"
            and headers.get("sec-fetch-dest", "document").strip().lower() == "document"
            and headers.get("sec-fetch-user", "").strip() == "?1"
            and "prefetch" not in purpose
        )
        return not followed

    def key_ok(self, key: str) -> bool:
        presented = key.encode()
        return bool(key) and any(hmac.compare_digest(presented, k) for k in self.keys)

    @staticmethod
    def presented_key(scope: Scope) -> str:
        headers = {k.decode("latin-1").lower(): v.decode("latin-1") for k, v in scope.get("headers") or []}
        auth = headers.get("authorization", "")
        if auth.lower().startswith("bearer "):
            return auth[7:].strip()
        if headers.get("x-api-key"):
            return headers["x-api-key"].strip()
        query = parse_qs((scope.get("query_string") or b"").decode("latin-1"))
        return (query.get("api_key") or [""])[0]

    @staticmethod
    async def reply(
        send: Send, status: int, error: str, detail: str, headers: dict[str, str] | None = None
    ) -> None:
        body = json.dumps({"error": error, "detail": detail}).encode()
        raw = [
            (b"content-type", b"application/json"),
            (b"content-length", str(len(body)).encode()),
            *SECURITY_HEADERS,
        ]
        raw += [(k.lower().encode(), v.encode()) for k, v in (headers or {}).items()]
        await send({"type": "http.response.start", "status": status, "headers": raw})
        await send({"type": "http.response.body", "body": body})

    # -------------------------------------------------------------- the gate

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        headers = {k.decode("latin-1").lower(): v.decode("latin-1") for k, v in scope.get("headers") or []}

        root = scope.get("root_path") or ""
        path = scope.get("path") or ""
        # As Starlette routes: the root path counts only when a "/" (or the end) follows it.
        if root and (path == root or path.startswith(root.rstrip("/") + "/")):
            relative = path[len(root.rstrip("/")) :] or "/"
        else:
            relative = path

        # The liveness probe answers to any name: it carries no data, and probes often use the bare address.
        if (
            not self.any_host
            and relative != "/healthz"
            and host_name(headers.get("host", "")) not in self.hosts
        ):
            await self.reply(
                send,
                421,
                "misdirected",
                "this server does not answer to that host name (see NC_ALLOWED_HOSTS)",
            )
            return

        if self.cross_site(scope, headers, relative):
            await self.reply(
                send,
                403,
                "cross_site",
                "a web page of another origin (another site, or another port of this host) may not call "
                "this server; list that origin in NC_CORS_ORIGINS to allow it",
            )
            return

        if relative == "/mcp":
            # Serve the MCP endpoint in place instead of redirecting POST /mcp to /mcp/.
            prefix = path[: len(path) - len(relative)]
            scope = dict(scope, path=prefix + "/mcp/", raw_path=(prefix + "/mcp/").encode())
            relative = "/mcp/"

        if relative.startswith(PROTECTED) and scope.get("method") != "OPTIONS":
            key = self.presented_key(scope)
            valid = self.key_ok(key)
            # Count every request, refused ones too, so that guessing keys is as slow as using one.
            client = scope.get("client")
            who = f"key:{key}" if valid else (client[0] if client else "unknown")
            ok, wait = self.limiter.allow(who)
            if not ok:
                await self.reply(
                    send, 429, "rate_limited", "too many requests; slow down", {"Retry-After": str(wait)}
                )
                return
            if self.keys and not valid:
                await self.reply(
                    send, 401, "unauthorized", "missing or wrong API key (send it as 'X-API-Key' or 'Authorization: Bearer …')",
                    {"WWW-Authenticate": "Bearer"},
                )  # fmt: skip
                return

        length = headers.get("content-length", "")
        if length.isdigit() and int(length) > self.max_body:
            await self.reply(send, 413, "too_large", f"request body larger than {self.max_body:,} bytes")
            return

        received = 0
        started = False
        replied = False

        async def limited_receive() -> Message:
            nonlocal received, replied
            message = await receive()
            if message.get("type") == "http.request":
                received += len(message.get("body") or b"")
                if received > self.max_body:
                    # Answer here: the framework may catch the exception below and answer 400 itself.
                    if not started and not replied:
                        replied = True
                        await self.reply(
                            send, 413, "too_large", f"request body larger than {self.max_body:,} bytes"
                        )
                    raise _TooLarge
            return message

        async def tracking_send(message: Message) -> None:
            nonlocal started
            if replied:
                return  # the 413 is out; whatever the application answers to the cut-off body is dropped
            if message.get("type") == "http.response.start":
                started = True
                present = {k.lower() for k, _v in message.get("headers") or []}
                extra = [h for h in SECURITY_HEADERS if h[0] not in present]
                if extra:
                    message = dict(message, headers=[*(message.get("headers") or []), *extra])
            await send(message)

        # _TooLarge was answered in limited_receive (or the response had begun and ends incomplete).
        with contextlib.suppress(_TooLarge):
            await self.app(scope, limited_receive, tracking_send)
