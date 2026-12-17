"""neuron-communities: read-only access to Goodfire's neuron communities of Llama-3.1-8B for an OmegaHive.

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

  NEURON_COMMUNITIES_API      base URL of the interface's REST API (default http://127.0.0.1:8000)
  NEURON_COMMUNITIES_API_KEY  optional key for that API (when the interface runs with NC_API_KEYS)
  NEURON_COMMUNITIES_SWARMS   optional comma-separated home swarms (advertised homes, not authority: the
                              hive's policy decides who may act)

Blocking HTTP runs in a worker thread (``asyncio.to_thread``) with a short timeout, because the host puts no
time limit on ``act`` and must not block its event loop.  All requests of one action together get ``DEADLINE``
seconds, less than the mind's membrane waits for the whole round trip through the hive.

Every text from the release (names, classes, ids, taxonomy, prompts) reaches a mind as one line: line
breaks in the data cannot add lines of their own to what the mind reads.
"""

import asyncio
import hashlib
import http.client
import json
import os
import re
import urllib.error
import urllib.parse
import urllib.request

CONTRACT = "0.2"
SCHEMA = "nc-hive/1"
API = os.environ.get("NEURON_COMMUNITIES_API", "http://127.0.0.1:8000").rstrip("/")
TIMEOUT = 8.0  # one request: given up after this long without data (urllib times each socket operation)
DEADLINE = 12.0  # all requests of one action (a mind's membrane waits 15 s for the round trip)
MAX_WIRE = 4 * 1024 * 1024  # never read more than this from the interface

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
                    "q": "words, ids, neurons and filters, e.g. plural class:grammar layer:0..6 neurons:<=16",
                    "limit": f"hits to return, 1-{LIMIT_MAX} (default {LIMIT_DEFAULT})",
                    "offset": "hits to skip",
                    "sort": "relevance | prompts | neurons | layers | layer | nec | suff | name | id",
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


def _error_text(exc):
    try:
        body = json.loads(exc.read(65536).decode("utf-8", "replace"))
        detail = body.get("detail") if isinstance(body, dict) else None
    except (ValueError, OSError):
        detail = None
    return " ".join(str(detail or "").split())[:300]


def _get(path, query=None):
    """GET one JSON document from the interface.  Returns None for 404 (unknown id)."""
    url = API + path + ("?" + urllib.parse.urlencode(query) if query else "")
    headers = {"Accept": "application/json", "User-Agent": "omegahive-neuron-communities/0.1"}
    key = os.environ.get("NEURON_COMMUNITIES_API_KEY")
    if key:
        headers["Authorization"] = "Bearer " + key
    try:
        with _OPENER.open(urllib.request.Request(url, headers=headers), timeout=TIMEOUT) as response:
            wire = response.read(MAX_WIRE + 1)
    except urllib.error.HTTPError as exc:
        detail = _error_text(exc)
        if exc.code == 404:
            return None
        if exc.code in (400, 409):
            raise Refused(detail or f"the interface refused the request (HTTP {exc.code})") from None
        if exc.code == 401:
            raise Unavailable(
                "the interface needs an API key (set NEURON_COMMUNITIES_API_KEY for the hive)"
            ) from None
        if exc.code == 421:
            raise Unavailable(
                "the interface does not answer to this host name (set NC_ALLOWED_HOSTS there)"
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
    except (OSError, ValueError, http.client.HTTPException) as exc:
        raise Unavailable(f"the interface at {API} is unreachable ({type(exc).__name__})") from None
    if len(wire) > MAX_WIRE:
        raise Unavailable("the interface's answer is too large")
    try:
        return json.loads(wire)
    except ValueError:
        raise Unavailable("the interface did not answer JSON") from None


async def _fetch(path, query=None):
    return await asyncio.to_thread(_get, path, query)  # never block the hive's event loop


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


def _neuron_id(n):
    return _short(n.get("id") or f"L{n.get('layer')}:{n.get('index')}", 24)


def _span(c):
    if c.get("span_label"):
        return _short(c["span_label"], 40)
    lo, hi = c.get("layer_min"), c.get("layer_max")
    return "?" if lo is None else _short(f"L{lo}" if lo == hi else f"L{lo}-L{hi}", 40)


def _summary(c, snippet=None):
    """The fields of a community summary a mind needs to decide what to open."""
    out = {
        "id": _short(c.get("id"), 80),
        "name": _short(c.get("name"), 120),
        "class": _field(c.get("class_id"), 40),
        "gamma": c.get("gamma"),
        "span": _span(c),
        "neurons": c.get("n_neurons"),
        "layers": c.get("n_layers"),
        "prompts": c.get("n_prompts"),
        "nec": c.get("nec_med"),
        "suff": c.get("suff_med"),
        "url": _field(c.get("url"), 500),
    }
    total = c.get("total") if isinstance(c.get("total"), dict) else {}
    if isinstance(total.get("n_neurons"), int) and total["n_neurons"] != c.get("n_neurons"):
        out["neurons_whole"] = total["n_neurons"]  # the figures above are the main span's
    if c.get("curated"):
        out["curated"] = True
    # The snippet marks the matched words with «»; it adds nothing when it is just the name again.
    if snippet and str(snippet).replace("\u00ab", "").replace("\u00bb", "") != c.get("name"):
        out["snippet"] = _short(snippet)
    return out


def _release(info):
    info = info if isinstance(info, dict) else {}
    url = _short(info.get("release_url"), 500)
    if url and not url.endswith("/"):
        url += "/"
    return _short(info.get("release_id"), 80) or url.rstrip("/").rsplit("/", 1)[-1] or "unknown", url


def _source(release_url, cid):
    return f"{release_url}communities/{cid}.json" if release_url else None


def _community_item(hit, release_url):
    source = {
        "id": f"src-{hit['id']}",
        "label": f"communities/{hit['id']}.json",
        "kind": "dataset",
        "url": _source(release_url, hit["id"]) or hit.get("url"),
        "status": "retrieved",
        "origin": "goodfire",
    }
    text = " | ".join(
        str(x)
        for x in (
            hit.get("class"),
            hit.get("span"),
            f"{hit.get('neurons')} neurons",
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
    notes = ["Goodfire's published neuron communities of Llama-3.1-8B (read-only). Labels are Goodfire's."]
    return {
        "revision": f"{release}:{digest}",
        "focus": focus,
        "title": title,
        "suggested_stage": "unfold",
        "items": items,
        "links": links,
        "notes": notes + ([note] if note else []),
    }


def _start_item(label="Search Goodfire's neuron communities of Llama-3.1-8B"):
    return {"id": "s0", "kind": "search", "label": label}


def _hits_graph(release, release_url, hits, title, rel, anchor=None, note=None):
    """A star graph: the anchor (a search, a community or a neuron) linked to every hit."""
    anchor = anchor or _start_item(title)
    nodes = [_community_item(h, release_url) for h in hits if f"c-{h['id']}" != anchor["id"]]
    links = [{"from": n["id"], "to": anchor["id"], "rel": rel} for n in nodes]
    return _graph(release, [anchor] + nodes, links, title, focus=anchor["id"], note=note)


# --------------------------------------------------------------------------- the contract


async def view(ctx, focus, stage):
    try:
        release, _url = _release(await _fetch(INFO))
        note = None
    except (Unavailable, Refused) as exc:
        release, note = "offline", str(exc)
    return _graph(release, [_start_item()], [], "Neuron communities", note=note)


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
        info = await _fetch(INFO)
        release, release_url = _release(info)
        if handler is _stats:
            return _stats(info if isinstance(info, dict) else {}, release, release_url, mind)
        return await handler(release, release_url, params, items, mind)
    except Refused as exc:
        return {"status": "refused", "message": str(exc)}
    except Unavailable as exc:
        return {"status": "error", "message": f"neuron communities unavailable: {exc}"}


def _done(detail, message, graph=None, mind=True):
    out = {"status": "done", "detail": dict(detail, schema=SCHEMA), "message": message}
    if graph is not None and not mind:  # people get a work graph too; minds only need the compact detail
        out["graph"] = graph
    return out


async def _search(release, release_url, params, items, mind):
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
    hits = [_summary(h.get("community") or {}, h.get("snippet")) for h in raw.get("hits") or []][:limit]
    detail = {
        "kind": "search",
        "release": release,
        "source": f"{release_url}index.json" if release_url else None,
        "q": q,
        "total": raw.get("total"),
        "offset": offset,
        "limit": limit,
        "next_offset": raw.get("next_offset"),
        "hits": hits,
        "notes": [_short(n, 300) for n in raw.get("notes") or []],
    }
    message = f"{raw.get('total', len(hits))} communities match; showing {len(hits)}"
    graph = None if mind else _hits_graph(release, release_url, hits, f"Search: {q}", "matches")
    return _done(detail, message, graph, mind)


async def _community(release, release_url, params, items, mind):
    cid, given = _community_id(params, items)
    if cid is None:
        return _needs_id(given)
    raw = await _fetch(COMMUNITY.format(cid=urllib.parse.quote(cid, safe="")), {"max_prompts": PROMPTS_SHOWN})
    if raw is None:
        return {"status": "refused", "message": f"no community {cid} in release {release}"}
    neurons = [_neuron_id(n) for n in raw.get("neurons") or []]
    layers = sorted({n.get("layer") for n in raw.get("neurons") or [] if n.get("layer") is not None})
    hubs = [_neuron_id(h) for h in raw.get("always_on") or [] if h.get("layer") in layers]
    prompts = []
    for p in (raw.get("prompts") or [])[:PROMPTS_SHOWN]:
        base = (p.get("base") or [{}])[0]
        ablated = (p.get("ablated") or [{}])[0]
        target = p.get("target") or "(end of document)"
        prompts.append(
            _short(
                f"...{str(p.get('text', ''))[-160:]} => {target!r}; full model {base.get('token')!r} "
                f"{base.get('p', 0):.2f}, ablated {ablated.get('token')!r} {ablated.get('p', 0):.2f}",
                320,
            )
        )
    summary = _summary(raw)
    total = raw.get("total") or {}
    tax = raw.get("taxonomy") or {}
    detail = {
        "kind": "community",
        "release": release,
        "source": _source(release_url, summary["id"]),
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
        item = _community_item(summary, release_url)
        item["text"] = detail["description"] or item["text"]
        graph = _graph(release, [item], [], summary["name"], focus=item["id"])
    return _done(detail, f"community {summary['id']}: {summary['name']}", graph, mind)


async def _neuron(release, release_url, params, items, mind):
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
    hits = [_summary(c) for c in raw.get("communities") or []]
    detail = {
        "kind": "neuron",
        "release": release,
        "source": f"{release_url}communities/" if release_url else None,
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
        graph = _hits_graph(
            release, release_url, hits[:LIMIT_MAX], f"Neuron {nid}", "contains", anchor, detail["note"]
        )
    return _done(detail, f"neuron {nid}: {len(hits)} communities", graph, mind)


async def _similar(release, release_url, params, items, mind):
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
    raw = await _fetch(SIMILAR, query)
    if raw is None:
        return {"status": "refused", "message": f"no community {ref} in release {release}"}
    hits = [dict(_summary(h.get("community") or {}), score=h.get("score")) for h in raw or []][:limit]
    detail = {"kind": "similar", "release": release, "anchor": ref or text, "items": hits}
    graph = None
    if not mind:
        anchor = (
            {"id": f"c-{ref}", "kind": "community", "label": ref} if ref else _start_item(f"Like: {text}")
        )
        graph = _hits_graph(release, release_url, hits, f"Similar to {ref or text}", "resembles", anchor)
    return _done(detail, f"{len(hits)} similar communities", graph, mind)


async def _overlap(release, release_url, params, items, mind):
    limit = _int(params.get("limit"), LIMIT_DEFAULT, 1, LIMIT_MAX)
    ref, given = _community_id(params, items)
    if ref is None:
        return _needs_id(given)
    raw = await _fetch(OVERLAP.format(cid=urllib.parse.quote(ref, safe="")), {"top": limit})
    if raw is None:
        return {"status": "refused", "message": f"no community {ref} in release {release}"}
    me = _summary(raw.get("community") or {})
    hits = [
        dict(
            _summary(n.get("community") or {}),
            shared=n.get("shared"),
            jaccard=n.get("jaccard"),
            containment=n.get("containment"),
            shared_neurons=[_short(s, 24) for s in (n.get("shared_neurons") or [])[:12]],
        )
        for n in raw.get("neighbours") or []
    ][:limit]
    detail = {
        "kind": "overlap",
        "release": release,
        "community": me,
        "n_neurons": raw.get("n_neurons"),
        "neighbours": hits,
        "searched": f"{raw.get('indexed')} of {raw.get('total')} communities",
        "note": _short(raw.get("note"), 300) or None,
    }
    graph = None
    if not mind:
        anchor = _community_item(me, release_url)
        graph = _hits_graph(
            release, release_url, hits, f"Sharing neurons with {me['id']}", "shares", anchor, detail["note"]
        )
    return _done(detail, f"{len(hits)} communities share neurons with {me['id']}", graph, mind)


def _stats(info, release, release_url, mind):
    mirror = info.get("mirror") if isinstance(info.get("mirror"), dict) else {}
    classes = {
        _short(c.get("id"), 40): c.get("count")
        for c in info.get("classes") or []
        if isinstance(c, dict) and c.get("id")
    }
    model = _field(info.get("model"), 80)
    detail = {
        "kind": "stats",
        "release": release,
        "source": f"{release_url}index.json" if release_url else None,
        "model": model,
        "communities": info.get("communities"),
        "classes": classes,
        "gammas": info.get("gammas"),
        "layers": info.get("layers"),
        "curated": info.get("curated"),
        "neurons_median": info.get("neurons_median"),
        "neurons_max": info.get("neurons_max"),
        "mirrored": mirror.get("mirrored"),
        "explorer": _field(info.get("explorer_url"), 500),
    }
    message = f"{model}: {info.get('communities')} communities in release {release}"
    graph = None if mind else _graph(release, [_start_item()], [], "Neuron communities", note=message)
    return _done(detail, message, graph, mind)
