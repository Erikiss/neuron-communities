"""neuron-communities: read-only access to neuron communities for an OmegaHive.

The communities are whatever release the interface serves: Goodfire's published neuron communities of
Llama-3.1-8B, or a local world compiled from one's own pipeline run (``communities local build``).  One
interface process serves one release, and this app reads one interface; every answer names the release and
where it comes from (``origin``: ``goodfire`` or ``local:<name>``).

A thin adapter (OmegaHive program contract 0.2).  The data, the search and the caching live in the
neuron-communities interface (``nc-interface serve``; its REST API, by default http://127.0.0.1:8000).

* Minds call ``POST /api/agent/programs/neuron-communities/act`` with their own hive token.  Every action is
  ``"agents": true`` and ``"effect": "read"``: the hive stores no result (only a digest), runs a repeated
  request again under the grants in force, and gives this code a read-only ``ctx``.  Minds get a compact
  ``detail`` (schema ``nc-hive/1``), which the Omega module ``neuron_communities`` turns into text.
* People use the same actions from the app frame and get a work graph as well.
* Access is deny-by-default: an admin grants ``program:neuron-communities:*`` (mode ``allow``) to a swarm,
  the hive, one mind or a role.

Configuration (the hive process's environment; never passed to minds, never taken from a request):

  NEURON_COMMUNITIES_API      base URL of the interface, without /api/v1 (default http://127.0.0.1:8000); for
                              a local world, the interface process that serves it (e.g. http://127.0.0.1:8001)
  NEURON_COMMUNITIES_API_KEY  optional key for that API (when the interface runs with NC_API_KEYS)
  NEURON_COMMUNITIES_SWARMS   optional comma-separated home swarms (advertised homes, not authority: the
                              hive's policy decides who may act)

Blocking HTTP runs in a worker thread (``asyncio.to_thread``) with a short timeout, because the host puts no
time limit on ``act`` and must not block its event loop.  All requests of one action together get ``DEADLINE``
seconds, less than the mind's membrane waits for the whole round trip through the hive.

Every text from the release (names, classes, ids, taxonomy, prompts) reaches a mind as one line: line
breaks in the data cannot add lines of their own to what the mind reads.

A local world differs from Goodfire's release in what it lacks, and the answers leave those parts out rather
than fill them with placeholders: no explorer links or release URLs (no path of the server leaves it), no
labels unless its operator added them (an unlabelled community is named "unlabelled community <id>"), and no
model distributions in the prompts.  Its gammas can be fractional (0.5).  Its counts are capped by the
pipeline run, which the stats answer says.
"""

import asyncio
import hashlib
import http.client
import json
import logging
import math
import os
import re
import urllib.error
import urllib.parse
import urllib.request

CONTRACT = "0.2"
SCHEMA = "nc-hive/1"
GOODFIRE = "goodfire"  # the origin of Goodfire's published release; a local world's is "local:<name>"
#: Why the counts of a local world and of Goodfire's release do not compare (said by the stats answer).
LOCAL_CAVEAT = (
    "local counts are capped by the run's ASSIGN_CAP (default 20,000/2,000/500 prompts per community "
    "by size), Goodfire's are not: not comparable"
)
API = os.environ.get("NEURON_COMMUNITIES_API", "http://127.0.0.1:8000").rstrip("/")
TIMEOUT = 8.0  # one request: given up after this long without data (urllib times each socket operation)
DEADLINE = 12.0  # all requests of one action (a mind's membrane waits 15 s for the round trip)
MAX_WIRE = 4 * 1024 * 1024  # never read more than this from the interface
#: Where the hive logs what a mind is not told (the interface's address, for one).
LOG = logging.getLogger("omegahive.neuron-communities")
#: Why an empty similarity answer is empty: the interface says it in this header (the body stays a list).
NOTE_HEADER = "X-NC-Note"
#: What a 404 of a route the interface has, or an info answer that names no release, means: the URL is wrong.
MISPLACED = (
    "the interface did not answer as the neuron-communities interface: NEURON_COMMUNITIES_API must be its "
    "base URL (e.g. http://127.0.0.1:8000), without /api/v1"
)

INFO = "/api/v1/info"
SEARCH = "/api/v1/search"
COMMUNITY = "/api/v1/communities/{cid}"
OVERLAP = "/api/v1/communities/{cid}/overlap"
NEURON = "/api/v1/neurons/{ref}"
SIMILAR = "/api/v1/similar"

LIMIT_DEFAULT, LIMIT_MAX = 8, 20
NEURONS_SHOWN, PROMPTS_SHOWN, TEXT_CHARS = 48, 3, 240
#: A community id, bare or in a form the interface also accepts: #228121, c/228121, #c/228121 or an
#: explorer link ending in #c/228121.  The id itself never holds "/": it has to fit one path segment of the
#: interface's routes (the server decodes %2F before routing, so "228121/raw" would reach another route).
CID = re.compile(r"(?:.{0,200}#)?(?:c/)?#?([A-Za-z0-9][A-Za-z0-9_-]{0,63})")
#: A neuron reference such as L2:1857, L2/N1857 or "layer 2 neuron 1857" (the interface's route takes a path).
NEURON_REF = re.compile(r"[A-Za-z0-9:/_. -]{1,40}")


def home_swarms():
    """Where the app is set up (advertised to the hive; the policy, not this list, grants access)."""
    return sorted(
        {s.strip() for s in os.environ.get("NEURON_COMMUNITIES_SWARMS", "").split(",") if s.strip()}
    )


def describe():
    def action(aid, label, applies_to, params):
        return {
            "id": aid,
            "label": label,
            "applies_to": applies_to,
            "agents": True,
            "effect": "read",
            "params": params,
        }

    return {
        "contract": CONTRACT,
        "kinds": [
            {"id": "search", "label": "Search", "role": "question"},
            {"id": "community", "label": "Neuron community", "role": "evidence"},
            {"id": "neuron", "label": "Neuron", "role": "source"},
        ],
        "relations": [
            {"id": "matches", "label": "matches", "polarity": "neutral"},
            {"id": "contains", "label": "contains", "polarity": "neutral"},
            {"id": "resembles", "label": "reads like", "polarity": "neutral"},
            {"id": "shares", "label": "shares neurons with", "polarity": "neutral"},
        ],
        "actions": [
            action(
                "search",
                "Search communities",
                ["search"],
                {
                    "q": "words, ids, neurons and filters, e.g. plural class:grammar layer:0..6 neurons:<=16 "
                    "(sort random: keep the seed the answer names as seed:N in q while paging; seed:N with "
                    "no sort given means random)",
                    "limit": f"hits to return, 1-{LIMIT_MAX} (default {LIMIT_DEFAULT})",
                    "offset": "hits to skip",
                    "sort": "relevance | prompts | neurons | layers | layer | nec | suff | gamma | name | id | random",
                },
            ),
            action("community", "Open community", ["community"], {"id": "a community id, e.g. 228121"}),
            action("neuron", "Communities of a neuron", ["neuron"], {"neuron": "a neuron, e.g. L2:1857"}),
            action(
                "similar",
                "Similar communities",
                ["community", "search"],
                {"id": "a community id", "text": "or free text (English)", "limit": "1-20"},
            ),
            action(
                "overlap",
                "Communities sharing neurons",
                ["community"],
                {"id": "a community id", "limit": "1-20"},
            ),
            action("stats", "About the release", ["search"], {}),
        ],
    }


# --------------------------------------------------------------------------- the interface's REST API


class Unavailable(Exception):
    """The interface could not answer (down, misconfigured, overloaded); the message is safe to show."""


class Refused(Exception):
    """The interface understood the request and refused it (bad filter, unknown id, not mirrored)."""


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """A redirect is answered as an error, never followed: urllib would carry the API key to its target."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


_OPENER = urllib.request.build_opener(_NoRedirect)


def _error_body(exc):
    """The interface's ``{"error", "detail"}`` of an HTTP error, each as one short line ("" if absent)."""
    try:
        body = json.loads(exc.read(65536).decode("utf-8", "replace"))
    except (ValueError, OSError, AttributeError):
        body = None
    body = body if isinstance(body, dict) else {}
    return (
        " ".join(str(body.get("error") or "").split())[:40],
        " ".join(str(body.get("detail") or "").split())[:300],
    )


def _get(path, query=None, note=False):
    """GET one JSON document from the interface.  Returns None for an id the release does not have.

    With ``note``, returns ``(document, note)``: the interface's :data:`NOTE_HEADER` ("" without one).
    """
    url = API + path + ("?" + urllib.parse.urlencode(query) if query else "")
    headers = {"Accept": "application/json", "User-Agent": "omegahive-neuron-communities/0.1"}
    key = os.environ.get("NEURON_COMMUNITIES_API_KEY")
    if key:
        headers["Authorization"] = "Bearer " + key
    try:
        with _OPENER.open(urllib.request.Request(url, headers=headers), timeout=TIMEOUT) as response:
            wire = response.read(MAX_WIRE + 1)
            said = " ".join(str(response.headers.get(NOTE_HEADER) or "").split())[:300]
    except urllib.error.HTTPError as exc:
        error, detail = _error_body(exc)
        if exc.code == 404:
            # The interface's own "not_found" names what is missing; a route it does not have ("Not Found")
            # or another server's 404 means NEURON_COMMUNITIES_API is not the interface's base URL.
            if error != "not_found" or not detail or detail == "Not Found":
                raise Unavailable(MISPLACED) from None
            if detail.startswith("no community "):
                return (None, "") if note else None  # an id the release does not have: the action says so
            raise Refused(detail) from None  # e.g. "the release has no detail file for community 900004"
        if exc.code in (400, 409):
            raise Refused(detail or f"the interface refused the request (HTTP {exc.code})") from None
        if exc.code == 401:
            raise Unavailable(
                "the interface refused the API key (check NEURON_COMMUNITIES_API_KEY of the hive)"
                if key
                else "the interface needs an API key (set NEURON_COMMUNITIES_API_KEY for the hive)"
            ) from None
        if exc.code == 421:
            raise Unavailable(
                "the interface does not answer to this host name (set NC_ALLOWED_HOSTS there)"
            ) from None
        if exc.code == 503 and error == "damaged":
            raise Unavailable(
                "a data file on the interface is damaged (not a mistake in this call); tell the operator: "
                + (detail or "see the interface's log")
            ) from None
        if exc.code == 503 and error == "storage":
            raise Unavailable(
                "the interface cannot read or write its data directory or local release (not a mistake in "
                "this call); tell the operator"
            ) from None
        # The interface runs; the server of the release it reads through (Goodfire's) did not answer as it
        # should, or asked for a pause.  A gateway's own 502 or 503 says neither and keeps the generic words.
        if exc.code == 502 and error == "upstream":
            raise Unavailable(
                "the release server (Goodfire's) cannot be read right now (the interface runs; not a mistake "
                "in this call); try again later" + (f": {detail}" if detail else "")
            ) from None
        if exc.code == 503 and error == "upstream_busy":
            # The detail names the wait (upstream's pause runs from seconds to many minutes).
            raise Unavailable(
                "the release server (Goodfire's) asks to wait (the interface runs; not a mistake in this "
                "call); try again later" + (f": {detail}" if detail else "")
            ) from None
        if exc.code in (429, 503):
            raise Unavailable(f"the interface is busy (HTTP {exc.code}); try again in a minute") from None
        if 300 <= exc.code < 400:
            raise Unavailable(
                f"the interface answered with a redirect (HTTP {exc.code}), which is not followed; "
                "NEURON_COMMUNITIES_API must name the interface itself"
            ) from None
        raise Unavailable(
            f"the interface answered HTTP {exc.code}" + (f": {detail}" if detail else "")
        ) from None
    except TimeoutError:
        # Connected, but no answer in time (a connection that never opens is a URLError: unreachable).  The
        # interface may be reading a file through from the release server, retrying a while if that fails.
        raise Unavailable(
            f"the interface did not answer within {TIMEOUT:g} s (it may be waiting for the release server; "
            "not a mistake in this call); try again in a minute"
        ) from None
    except (OSError, ValueError, http.client.HTTPException) as exc:
        # The address stays in the hive's log (without a password in it): configuration, never passed to minds.
        LOG.warning(
            "neuron-communities: the interface at %s is unreachable: %r",
            re.sub(r"(?<=//)[^/?#]*@", "", API),
            exc,
        )
        raise Unavailable(
            f"the neuron-communities interface is unreachable ({type(exc).__name__}); ask the operator"
        ) from None
    if len(wire) > MAX_WIRE:
        raise Unavailable("the interface's answer is too large")
    try:
        data = json.loads(wire)
    except ValueError:
        raise Unavailable("the interface did not answer JSON") from None
    return (data, said) if note else data


async def _fetch(path, query=None, note=False):
    return await asyncio.to_thread(_get, path, query, note)  # never block the hive's event loop


async def _info():
    """``GET /api/v1/info``; an answer that names no release is not the interface's (:data:`MISPLACED`)."""
    info = await _fetch(INFO)
    if not isinstance(info, dict) or not any(info.get(k) for k in ("release_id", "release_url", "source")):
        raise Unavailable(MISPLACED)
    return info


# --------------------------------------------------------------------------- shaping


def _int(value, default, low, high):
    try:
        return max(low, min(high, int(value)))
    except (TypeError, ValueError, OverflowError):  # OverflowError: JSON's Infinity, e.g. "limit": 1e999
        return default


def _short(text, n=TEXT_CHARS):
    """Release text as one line of at most n characters (white space, line breaks too, becomes one space)."""
    text = " ".join(str(text or "").split())
    return text if len(text) <= n else text[: n - 1] + "\u2026"


def _field(value, n=80):
    """A short release value (class, URL, model) as one line; a missing one stays None."""
    return None if value is None else _short(value, n)


def _gamma(value):
    """A Leiden resolution as a JSON number: an integer stays an int (64, never 64.0), 0.5 stays 0.5.

    A local world's gammas can be fractional; anything else that is not a number is kept as short text.
    """
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            return None
        return int(value) if value.is_integer() else value
    return _short(value, 20) or None


def _name(name, cid):
    """A community's name; one without a label (a local world's, unless its operator added labels) is named
    after its id, so that no answer shows an empty name."""
    return _short(name, 120) or (f"unlabelled community {cid}" if cid else "")


def _neuron_id(n):
    return _short(n.get("id") or f"L{n.get('layer')}:{n.get('index')}", 24)


def _span(c):
    if c.get("span_label"):
        return _short(c["span_label"], 40)
    lo, hi = c.get("layer_min"), c.get("layer_max")
    return "?" if lo is None else _short(f"L{lo}" if lo == hi else f"L{lo}-L{hi}", 40)


def _summary(c, release, snippet=None):
    """The fields of a community summary a mind needs to decide what to open."""
    cid = _short(c.get("id"), 80)
    url = _field(c.get("url"), 500)
    if not url or not url.startswith("https://") or release.local:
        url = None  # only the explorer's web link; a local world has none, and no path of its server is passed on
    out = {
        "id": cid,
        "name": _name(c.get("name"), cid),
        "class": _field(c.get("class_id"), 40),
        "gamma": _gamma(c.get("gamma")),
        "span": _span(c),
        "neurons": c.get("n_neurons"),
        "layers": c.get("n_layers"),
        "prompts": c.get("n_prompts"),
        "nec": c.get("nec_med"),
        "suff": c.get("suff_med"),
        "url": url,
    }
    # span and neurons are the main span's; a neuron look-up or an overlap counts every neuron of a community,
    # also those outside it, so the whole community's layers and neurons go with them where they differ
    total = c.get("total") if isinstance(c.get("total"), dict) else {}
    if isinstance(total.get("n_neurons"), int) and total["n_neurons"] != c.get("n_neurons"):
        out["neurons_whole"] = total["n_neurons"]
    low, high = total.get("layer_min"), total.get("layer_max")
    if isinstance(low, int) and isinstance(high, int):
        whole = _span({"layer_min": low, "layer_max": high})
        if whole != out["span"]:
            out["span_whole"] = whole
    if c.get("curated"):
        out["curated"] = True
    # The snippet marks the matched words with «»; it adds nothing when it is just the name again.
    if snippet and str(snippet).replace("\u00ab", "").replace("\u00bb", "") != c.get("name"):
        out["snippet"] = _short(snippet)
    return out


class Release:
    """The release the interface serves, as its ``GET /api/v1/info`` describes it.

    Goodfire's published release (``source`` "goodfire", or no ``source`` from an older interface), a local
    world (``source`` "local:<name>" and a ``local`` object), or, when the interface did not answer, unknown
    (``origin`` None).  A local world's answers name ``local:<name>`` as their source: no URL or path of its
    server is passed on, even if the interface sent one.
    """

    def __init__(self, info=None, release_id=None, known=True):
        info = info if isinstance(info, dict) else {}
        local = info.get("local") if isinstance(info.get("local"), dict) else {}
        source = _short(info.get("source"), 80)
        url = _short(info.get("release_url"), 500)
        if url and not url.endswith("/"):
            url += "/"
        self.id = (
            release_id
            or _short(info.get("release_id"), 80)
            or url.rstrip("/").rsplit("/", 1)[-1]
            or "unknown"
        )
        self.model = _field(info.get("model"), 80)
        self.local = None
        if local or source.startswith("local:"):
            decoded = local.get("decoded")
            self.local = {
                "name": _short(local.get("name") or source[len("local:") :] or self.id, 64),
                "built_at": _field(local.get("built_at"), 40),
                "decoded": decoded if isinstance(decoded, bool) else None,
            }
            url = ""
        self.url = url
        self.origin = None if not known else f"local:{self.local['name']}" if self.local else GOODFIRE

    @classmethod
    def unknown(cls, release_id="offline"):
        return cls(release_id=release_id, known=False)

    def file_url(self, path):
        """The URL of a file of Goodfire's release (None for a local world, or when the URL is unknown)."""
        return f"{self.url}{path}" if self.url else None

    def where(self, path):
        """Where an answer comes from: a file of Goodfire's release, or ``local:<name>`` for a local world."""
        return self.origin if self.local else self.file_url(path)

    def note(self):
        """The caveat a work graph always shows."""
        if self.local:
            model = f" ({self.model})" if self.model else ""
            return _short(
                f"Neuron communities of the local world {self.local['name']}{model}, compiled from a pipeline run "
                f"(read-only). Labels only where its operator added them; {LOCAL_CAVEAT}.",
                600,
            )
        if self.origin is None:
            return "Neuron communities from the neuron-communities interface (read-only)."
        return "Goodfire's published neuron communities of Llama-3.1-8B (read-only). Labels are Goodfire's."

    def start_label(self):
        if self.local:
            return f"Search the neuron communities of the local world {self.local['name']}"
        if self.origin is None:
            return "Search neuron communities"
        return "Search Goodfire's neuron communities of Llama-3.1-8B"


def _community_item(hit, release):
    url = release.file_url(f"communities/{hit['id']}.json") or hit.get("url")
    source = {
        "id": f"src-{hit['id']}",
        "label": (
            f"local world {release.local['name']}: community {hit['id']}"
            if release.local
            else f"communities/{hit['id']}.json"
        ),
        "kind": "dataset",
        **({"url": url} if url else {}),
        "status": "retrieved",
        "origin": release.origin or GOODFIRE,
    }
    # The main span's layers and neurons, each followed by the whole community's where it differs:
    # "L17-L26 (whole L11-L29) | 34 neurons (whole 49)".
    span = hit.get("span")
    if span and hit.get("span_whole"):
        span = f"{span} (whole {hit['span_whole']})"
    neurons = f"{hit.get('neurons')} neurons"
    if hit.get("neurons_whole") is not None:
        neurons += f" (whole {hit['neurons_whole']})"
    text = " | ".join(
        str(x)
        for x in (
            hit.get("class"),
            span,
            neurons,
            f"{hit.get('prompts')} prompts",
            f"nec {hit.get('nec')} suff {hit.get('suff')}",
            hit.get("snippet"),
        )
        if x
    )
    return {
        "id": f"c-{hit['id']}",
        "kind": "community",
        "label": hit.get("name") or hit["id"],
        "text": text,
        "sources": [source],
        "meta": {"community_id": hit["id"], "url": hit.get("url")},
    }


def _graph(release, items, links, title, focus="s0", note=None):
    shape = [i["id"] for i in items] + [f"{link['from']}|{link['rel']}|{link['to']}" for link in links]
    digest = hashlib.sha256(json.dumps(shape).encode()).hexdigest()[:12]
    return {
        "revision": f"{release.id}:{digest}",
        "focus": focus,
        "title": title,
        "suggested_stage": "unfold",
        "items": items,
        "links": links,
        "notes": [release.note()] + ([note] if note else []),
    }


def _start_item(label):
    return {"id": "s0", "kind": "search", "label": label}


def _hits_graph(release, hits, title, rel, anchor=None, note=None):
    """A star graph: the anchor (a search, a community or a neuron) linked to every hit."""
    anchor = anchor or _start_item(title)
    nodes = [_community_item(h, release) for h in hits if f"c-{h['id']}" != anchor["id"]]
    links = [{"from": n["id"], "to": anchor["id"], "rel": rel} for n in nodes]
    return _graph(release, [anchor] + nodes, links, title, focus=anchor["id"], note=note)


# --------------------------------------------------------------------------- the contract


async def view(ctx, focus, stage):
    try:
        release = Release(await _info())
        note = None
    except (Unavailable, Refused) as exc:
        release, note = Release.unknown(), str(exc)
    return _graph(release, [_start_item(release.start_label())], [], "Neuron communities", note=note)


def _needs_id(ref):
    said = f"not a community id: {_short(ref, 60)!r}; " if ref else ""
    return {
        "status": "needs_input",
        "message": said + "give a community id, e.g. 228121",
        "needs": {"id": "a community id"},
    }


def _community_id(params, items):
    """The bare id of the community a request names (None if what it gives is no id), and what it gives."""
    given = params.get("id")
    if given is None:  # a person acting on a community of the work graph
        given = next((str(i)[2:] for i in items or [] if str(i).startswith("c-")), "")
    given = str(given or "").strip()
    match = CID.fullmatch(given)
    return (match.group(1) if match else None), given


async def act(ctx, action, items, params):
    params = dict(params or {})
    params.pop("base_revision", None)  # the host always adds it; a read has no revision to be stale against
    mind = (getattr(ctx, "actor", None) or {}).get("kind") == "mind"
    handlers = {
        "search": _search,
        "community": _community,
        "neuron": _neuron,
        "similar": _similar,
        "overlap": _overlap,
        "stats": _stats,
    }
    handler = handlers.get(action)
    if handler is None:
        return {
            "status": "refused",
            "message": f"unknown action {action!r}; use one of {', '.join(handlers)}",
        }
    try:
        return await asyncio.wait_for(_answer(handler, params, items or [], mind), DEADLINE)
    except asyncio.TimeoutError:  # the worker thread finishes on its own; its answer is dropped
        return {
            "status": "error",
            "message": f"neuron communities unavailable: the interface did not answer within {DEADLINE:g} s "
            "(it may be fetching data); try again in a minute",
        }


async def _answer(handler, params, items, mind):
    try:
        info = await _info()
        release = Release(info)
        if handler is _stats:
            return _stats(info, release, mind)
        return await handler(release, params, items, mind)
    except Refused as exc:
        return {"status": "refused", "message": str(exc)}
    except Unavailable as exc:
        return {"status": "error", "message": f"neuron communities unavailable: {exc}"}


def _done(release, detail, message, graph=None, mind=True):
    """A finished read; its detail names where it comes from (``origin``: goodfire or local:<name>)."""
    out = {
        "status": "done",
        "detail": dict(detail, schema=SCHEMA, origin=release.origin),
        "message": message,
    }
    if graph is not None and not mind:  # people get a work graph too; minds only need the compact detail
        out["graph"] = graph
    return out


async def _search(release, params, items, mind):
    q = _short(params.get("q"), 500)
    limit = _int(params.get("limit"), LIMIT_DEFAULT, 1, LIMIT_MAX)
    offset = _int(params.get("offset"), 0, 0, 100000)
    if not q:
        return {
            "status": "needs_input",
            "message": "say what to search for",
            "needs": {"q": "words or filters"},
        }
    query = {"q": q, "limit": limit, "offset": offset, "facets": "false"}
    sort = str(params.get("sort") or "").strip().lower()
    if sort:
        query["sort"] = sort[:20]
    raw = await _fetch(SEARCH, query) or {}
    hits = [_summary(h.get("community") or {}, release, h.get("snippet")) for h in raw.get("hits") or []]
    hits = hits[:limit]
    # sort random draws a seed when the query names none; a mind keeps seed:N in q while paging, or every
    # page is shuffled anew (the interface's note says so too)
    echo = raw.get("query") if isinstance(raw.get("query"), dict) else {}
    seed = echo.get("seed") if echo.get("sort") == "random" and isinstance(echo.get("seed"), int) else None
    detail = {
        "kind": "search",
        "release": release.id,
        "source": release.where("index.json"),
        "q": q,
        "total": raw.get("total"),
        "offset": offset,
        "limit": limit,
        "next_offset": raw.get("next_offset"),
        **({"seed": seed} if seed is not None else {}),
        "hits": hits,
        "notes": [_short(n, 300) for n in raw.get("notes") or []],
    }
    message = f"{raw.get('total', len(hits))} communities match; showing {len(hits)}"
    graph = None if mind else _hits_graph(release, hits, f"Search: {q}", "matches")
    return _done(release, detail, message, graph, mind)


def _prediction(label, entries):
    """``full model ' are' 0.90``: the model's top prediction, or None where the release has none (a local
    world has no model distributions)."""
    top = entries[0] if isinstance(entries, list) and entries and isinstance(entries[0], dict) else {}
    p = top.get("p")
    if top.get("token") is None or isinstance(p, bool) or not isinstance(p, (int, float)):
        return None
    return f"{label} {str(top['token'])!r} {p:.2f}"


def _prompt(p):
    """One prompt as one line: the end of its context, the next token and, where the release has them, the
    full model's and the ablated model's top predictions."""
    target = p.get("target") or "(end of document)"
    line = f"...{str(p.get('text') or '')[-160:]} => {target!r}"
    predictions = [
        x for x in (_prediction("full model", p.get("base")), _prediction("ablated", p.get("ablated"))) if x
    ]
    return _short(line + ("; " + ", ".join(predictions) if predictions else ""), 320)


async def _community(release, params, items, mind):
    cid, given = _community_id(params, items)
    if cid is None:
        return _needs_id(given)
    raw = await _fetch(COMMUNITY.format(cid=urllib.parse.quote(cid, safe="")), {"max_prompts": PROMPTS_SHOWN})
    if raw is None:
        return {"status": "refused", "message": f"no community {cid} in release {release.id}"}
    neurons = [_neuron_id(n) for n in raw.get("neurons") or []]
    layers = sorted({n.get("layer") for n in raw.get("neurons") or [] if n.get("layer") is not None})
    hubs = [_neuron_id(h) for h in raw.get("always_on") or [] if h.get("layer") in layers]
    prompts = [_prompt(p) for p in (raw.get("prompts") or [])[:PROMPTS_SHOWN] if isinstance(p, dict)]
    summary = _summary(raw, release)
    total = raw.get("total") or {}
    tax = raw.get("taxonomy") or {}
    detail = {
        "kind": "community",
        "release": release.id,
        "source": release.where(f"communities/{summary['id']}.json"),
        **summary,
        "description": _short(raw.get("description"), 600) or None,
        "taxonomy": " / ".join(
            _short(x, 80) for x in (tax.get("level1"), tax.get("primary"), tax.get("function")) if x
        )
        or None,
        "whole": {
            "neurons": total.get("n_neurons"),
            "layers": total.get("n_layers"),
            "span": _span({"layer_min": total.get("layer_min"), "layer_max": total.get("layer_max")}),
            "prompts": total.get("n_prompts"),
        },
        "neurons_total": len(neurons),
        "neurons_shown": neurons[:NEURONS_SHOWN],
        "hubs": hubs[:20],
        "prompts_shown": prompts,
    }
    graph = None
    if not mind:
        item = _community_item(summary, release)
        item["text"] = detail["description"] or item["text"]
        graph = _graph(release, [item], [], summary["name"], focus=item["id"])
    return _done(release, detail, f"community {summary['id']}: {summary['name']}", graph, mind)


async def _neuron(release, params, items, mind):
    ref = str(params.get("neuron") or params.get("id") or "").strip()
    if not NEURON_REF.fullmatch(ref):
        said = f"not a neuron: {_short(ref, 60)!r}; " if ref else ""
        return {
            "status": "needs_input",
            "message": said + "give a neuron such as L2:1857",
            "needs": {"neuron": "L<layer>:<index>"},
        }
    raw = await _fetch(NEURON.format(ref=urllib.parse.quote(ref, safe="")))
    if raw is None:
        return {"status": "refused", "message": f"no such neuron {ref}"}
    nid = _short((raw.get("neuron") or {}).get("id") or ref, 40)
    hits = [_summary(c, release) for c in raw.get("communities") or []]
    detail = {
        "kind": "neuron",
        "release": release.id,
        "source": release.where("communities/"),
        "neuron": nid,
        "always_on_hub": bool(raw.get("always_on")),
        "communities": hits[:LIMIT_MAX],
        "communities_total": len(hits),
        "searched": f"{raw.get('indexed')} of {raw.get('total')} communities",
        "note": _short(raw.get("note"), 300) or None,
    }
    graph = None
    if not mind:
        anchor = {"id": "n0", "kind": "neuron", "label": nid}
        graph = _hits_graph(release, hits[:LIMIT_MAX], f"Neuron {nid}", "contains", anchor, detail["note"])
    return _done(release, detail, f"neuron {nid}: {len(hits)} communities", graph, mind)


async def _similar(release, params, items, mind):
    limit = _int(params.get("limit"), LIMIT_DEFAULT, 1, LIMIT_MAX)
    text = _short(params.get("text"), 300)
    ref, given = _community_id(params, items)
    if given and text:
        return {
            "status": "needs_input",
            "message": "give either a community id or a text, not both",
            "needs": {"id": "or text"},
        }
    if given:
        if ref is None:
            return _needs_id(given)
        query = {"community": ref, "top": limit}
    elif text:
        query = {"text": text, "top": limit}
    else:
        return {
            "status": "needs_input",
            "message": "give a community id or a text",
            "needs": {"id": "or text"},
        }
    raw, note = await _fetch(SIMILAR, query, note=True)
    if raw is None:
        return {"status": "refused", "message": f"no community {ref} in release {release.id}"}
    hits = [dict(_summary(h.get("community") or {}, release), score=h.get("score")) for h in raw or []][
        :limit
    ]
    detail = {
        "kind": "similar",
        "release": release.id,
        "source": release.where("index.json"),  # similarity reads the labels of the index
        "anchor": ref or text,
        "items": hits,
        # Why an empty answer is empty (no label to compare, or no shared word), as the interface says it.
        "note": note or None,
    }
    graph = None
    if not mind:
        anchor = (
            {"id": f"c-{ref}", "kind": "community", "label": ref} if ref else _start_item(f"Like: {text}")
        )
        graph = _hits_graph(release, hits, f"Similar to {ref or text}", "resembles", anchor)
    return _done(release, detail, f"{len(hits)} similar communities", graph, mind)


async def _overlap(release, params, items, mind):
    limit = _int(params.get("limit"), LIMIT_DEFAULT, 1, LIMIT_MAX)
    ref, given = _community_id(params, items)
    if ref is None:
        return _needs_id(given)
    raw = await _fetch(OVERLAP.format(cid=urllib.parse.quote(ref, safe="")), {"top": limit})
    if raw is None:
        return {"status": "refused", "message": f"no community {ref} in release {release.id}"}
    me = _summary(raw.get("community") or {}, release)
    hits = [
        dict(
            _summary(n.get("community") or {}, release),
            shared=n.get("shared"),
            jaccard=n.get("jaccard"),
            containment=n.get("containment"),
            shared_neurons=[_short(s, 24) for s in (n.get("shared_neurons") or [])[:12]],
        )
        for n in raw.get("neighbours") or []
    ][:limit]
    detail = {
        "kind": "overlap",
        "release": release.id,
        "source": release.where("communities/"),
        "community": me,
        "n_neurons": raw.get("n_neurons"),
        "neighbours": hits,
        "searched": f"{raw.get('indexed')} of {raw.get('total')} communities",
        "note": _short(raw.get("note"), 300) or None,
    }
    graph = None
    if not mind:
        anchor = _community_item(me, release)
        graph = _hits_graph(
            release, hits, f"Sharing neurons with {me['id']}", "shares", anchor, detail["note"]
        )
    return _done(release, detail, f"{len(hits)} communities share neurons with {me['id']}", graph, mind)


def _stats(info, release, mind):
    mirror = info.get("mirror") if isinstance(info.get("mirror"), dict) else {}
    classes = {
        _short(c.get("id"), 40): c.get("count")
        for c in info.get("classes") or []
        if isinstance(c, dict) and c.get("id")
    }
    gammas = info.get("gammas") if isinstance(info.get("gammas"), list) else []
    model = release.model
    detail = {
        "kind": "stats",
        "release": release.id,
        "source": release.where("index.json"),
        "model": model,
        "communities": info.get("communities"),
        "classes": classes,
        "gammas": [g for g in map(_gamma, gammas[:64]) if g is not None],
        "layers": info.get("layers"),
        "curated": info.get("curated"),
        "neurons_median": info.get("neurons_median"),
        "neurons_max": info.get("neurons_max"),
        "mirrored": mirror.get("mirrored"),
        "explorer": _field(info.get("explorer_url"), 500),
    }
    message = f"{model}: {info.get('communities')} communities in release {release.id}"
    if release.local:
        # Which local world is served, and why its counts do not compare with Goodfire's release.
        detail.update(local=dict(release.local), caveat=LOCAL_CAVEAT, explorer=None)
        message = (
            f"{model}: {info.get('communities')} communities in the local world {release.local['name']} "
            f"(release {release.id})"
        )
    graph = (
        None
        if mind
        else _graph(release, [_start_item(release.start_label())], [], "Neuron communities", note=message)
    )
    return _done(release, detail, message, graph, mind)
