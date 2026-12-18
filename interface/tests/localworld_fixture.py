"""A tiny, internally consistent world of the ``neuron_communities`` pipeline, written with numpy only.

Everything is synthetic: random token ids, random kernel outputs.  The derived files are computed from
the random raw outputs with the formulas of the pipeline's aggregation stages (whole-community necessity,
sub-span table, span-local necessity, coverage), so the builder reads the same layout a real run leaves.

Geometry 4 layers x 32 neurons (``--geometry 4x32``), two always-on hubs, a toy vocabulary of 200 tokens
(id 1 = begin of text), seven communities, one of them also found at the fractional gamma 0.5::

    root/tokens/            tokens dataset: index.sqlite, layers/tokens/chunk_000000.safetensors, metadata.json
    root/tokenizer.json     the toy vocabulary ({"toy_vocab": {id: piece}}, read by the tests' stand-in tokenizer)
    root/world/             evaluation world (meta.json records the dataset as "tokens", relative to root)
    root/world_spanlocal/   span-local statistics
"""

from __future__ import annotations

import gzip
import json
import os
import sqlite3
from collections import defaultdict
from pathlib import Path

import numpy as np

N_LAYERS, D_MLP, VOCAB, BOS = 4, 32, 200, 1
GEOMETRY = f"{N_LAYERS}x{D_MLP}"
HUBS = {1: 5, 3: 17}
TAU_N, TAU_S, TAU_L = 0.7, 0.2, 0.7
KEY = 10_000_000
INDEX_SCHEMA = """
    DROP TABLE IF EXISTS sequence_locations;
    DROP TABLE IF EXISTS sequence_metadata;
    DROP TABLE IF EXISTS token_positions;
    CREATE TABLE sequence_locations (sequence_id TEXT NOT NULL, chunk_id INTEGER NOT NULL,
                                     offset INTEGER NOT NULL, count INTEGER NOT NULL);
    CREATE TABLE sequence_metadata (sequence_id TEXT PRIMARY KEY, label INTEGER, source TEXT, metadata TEXT);
    CREATE TABLE token_positions (sequence_id TEXT NOT NULL, position INTEGER NOT NULL, chunk_id INTEGER NOT NULL,
                                  chunk_offset INTEGER NOT NULL, PRIMARY KEY (sequence_id, position));
    CREATE INDEX idx_sequence_id ON sequence_locations(sequence_id);
    CREATE INDEX idx_chunk_id ON sequence_locations(chunk_id);
"""
#: Member sets as (layer, index) and the gammas each was found at; ids follow from sorting by (size, members).
COMMUNITIES = [
    ([(0, 3), (1, 9)], [64]),
    ([(0, 4), (2, 11), (3, 2)], [64, 256]),
    ([(1, 1), (1, 2), (2, 30)], [256]),
    ([(0, 7), (1, 20), (2, 21), (3, 9)], [0.5, 64]),
    ([(2, 3), (2, 4), (2, 5), (3, 6), (3, 7)], [1024]),
    ([(0, 0), (0, 1), (1, 3), (1, 4), (2, 8), (3, 30)], [256, 1024]),
    ([(0, 12), (3, 12)], [64]),
]


def piece(token: int) -> str:
    """The text of a token of the toy vocabulary (the begin-of-text token has none)."""
    return "" if token == BOS else f" w{token}"


def write_safetensors(path: Path, name: str, arr: np.ndarray) -> None:
    """A minimal safetensors file (header padded to 8 bytes, as the reference writer does)."""
    dtype = {np.dtype("<i4"): "I32", np.dtype("<i8"): "I64"}[arr.dtype]
    header = json.dumps(
        {name: {"dtype": dtype, "shape": list(arr.shape), "data_offsets": [0, arr.nbytes]}},
        separators=(",", ":"),
    ).encode()
    header += b" " * (-len(header) % 8)
    with open(path, "wb") as fh:
        fh.write(len(header).to_bytes(8, "little"))
        fh.write(header)
        fh.write(np.ascontiguousarray(arr).tobytes())


def gz_json(path: Path, obj: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt") as fh:
        json.dump(obj, fh)


def raw(root: Path, seed: int = 0) -> None:
    """Tokens, manifest, dictionary, assignments and the random outputs of the GPU stages."""
    rng = np.random.default_rng(seed)
    tok, world = root / "tokens", root / "world"
    (tok / "layers" / "tokens").mkdir(parents=True)
    world.mkdir(parents=True)
    # tokens dataset: 40 documents in one chunk
    docs = [
        np.concatenate([[BOS], rng.integers(2, VOCAB, size=int(rng.integers(6, 40)))]).astype(np.int32)
        for _ in range(40)
    ]
    flat = np.concatenate(docs)
    write_safetensors(tok / "layers" / "tokens" / "chunk_000000.safetensors", "token_ids", flat)
    conn = sqlite3.connect(str(tok / "index.sqlite"))
    conn.executescript(INDEX_SCHEMA)
    offsets = np.r_[0, np.cumsum([len(d) for d in docs])[:-1]]
    conn.executemany(
        "INSERT INTO sequence_locations VALUES (?,?,?,?)",
        [(f"seq_{i}", 0, int(o), len(d)) for i, (o, d) in enumerate(zip(offsets, docs, strict=True))],
    )
    conn.commit()
    conn.close()
    (tok / "metadata.json").write_text(
        json.dumps(
            {
                "mode": "token",
                "tokens_only": True,
                "num_chunks": 1,
                "total_items": int(len(flat)),
                "chunks": [{"chunk_id": 0, "num_items": int(len(flat))}],
                "has_token_ids": True,
            }
        )
    )
    (root / "tokenizer.json").write_text(json.dumps({"toy_vocab": {str(i): piece(i) for i in range(VOCAB)}}))
    # manifest (row_index, position >= 1) and dedup
    n = 80
    row = rng.integers(0, len(docs), size=n).astype(np.int64)
    pos = np.array([int(rng.integers(1, len(docs[r]))) for r in row], np.int64)
    np.savez_compressed(world / "manifest.npz", row_index=row, position=pos)
    kept = np.sort(rng.choice(n, size=70, replace=False)).astype(np.int64)
    np.savez_compressed(world / "dedup_kept.npz", kept=kept)
    short = np.flatnonzero(pos[kept] < 8)[:2]
    np.savez_compressed(world / "dedup_drop.npz", drop=short.astype(np.int64), min_context=np.array([8]))
    # recorded relative to the directory the pipeline ran in (here: root)
    (world / "meta.json").write_text(
        json.dumps({"dataset": "tokens", "n": n, "seed": seed, "attr_source": {"variant": "act_ga", "k": 5}})
    )
    # the dictionary (format of the hubs stage), sorted by (size, members)
    recs = []
    for members, gammas in COMMUNITIES:
        g = sorted(layer * D_MLP + i for layer, i in members)
        recs.append(
            {
                "members": g,
                "span": [g[0] // D_MLP, g[-1] // D_MLP],
                "n_found": len(gammas),
                "stops": [min(gammas), max(gammas)],
                "widths": [g[-1] // D_MLP - g[0] // D_MLP + 1] * 2,
                "found": sorted(f"0-{N_LAYERS - 1}@cpm{x:g}" for x in gammas),
                "src": "cpm",
                "hubs_removed": 0,
            }
        )
    recs.sort(key=lambda c: (len(c["members"]), c["members"]))
    gz_json(world / "candidates" / "candidates.json.gz", recs)
    (world / "candidates" / "candidates_stats.json").write_text(
        json.dumps(
            {
                "hubs": sorted(layer * D_MLP + i for layer, i in HUBS.items()),
                "size_cap": 128,
                "min_size": 2,
                "unique_candidates": len(recs),
            }
        )
    )
    # assignments: 1-3 communities per live kept row, sorted by (prompt, cand)
    live = np.ones(len(kept), bool)
    live[short] = False
    prompts, cands = [], []
    for p in np.flatnonzero(live):
        for c in sorted(rng.choice(len(recs), size=int(rng.integers(1, 4)), replace=False).tolist()):
            prompts.append(p)
            cands.append(c)
    P, C = np.array(prompts, np.int32), np.array(cands, np.int32)
    (world / "assignments").mkdir()
    np.savez_compressed(
        world / "assignments" / "pairs.npz", prompt=P, cand=C, weight=np.ones(len(P), np.float32)
    )
    np.savez_compressed(
        world / "assignments" / "match_counts.npz",
        counts=np.bincount(C, minlength=len(recs)).astype(np.int64),
    )
    (world / "assignments" / "meta.json").write_text(
        json.dumps(
            {
                "pairs": int(len(P)),
                "candidates": len(recs),
                "min_present": 2,
                "capped_candidates": 1,
                "cap": 30,
            }
        )
    )
    # necessity shard: whole-community KL, about 60 % >= TAU_N
    kd = (np.exp(rng.normal(0.2, 1.0, len(P))) * 0.8).astype(np.float32)
    (world / "necessity").mkdir()
    np.savez_compressed(world / "necessity" / "nec_shard000.npz", prompt=P, cand=C, kl_drop=kd)
    # sub-span shard: every contiguous sub-span of the member layers of every necessary pair
    layers = [sorted({g // D_MLP for g in c["members"]}) for c in recs]
    nec = kd >= TAU_N
    sp, sc, sa, sb, ko, kf, sl = [], [], [], [], [], [], []
    for p, c, k in zip(P[nec].tolist(), C[nec].tolist(), kd[nec].tolist(), strict=True):
        L = layers[c]
        for x in range(len(L)):
            for y in range(x, len(L)):
                sp.append(p)
                sc.append(c)
                sa.append(x)
                sb.append(y)
                ko.append(np.exp(rng.normal(-1.8, 1.3)))
                kf.append(np.exp(rng.normal(0.4, 0.9)))
                sl.append(k * rng.uniform(0.3, 1.1))
    (world / "subspan").mkdir()
    np.savez_compressed(
        world / "subspan" / "subspan_shard000.npz",
        prompt=np.array(sp, np.int32),
        cand=np.array(sc, np.int32),
        a=np.array(sa, np.int8),
        b=np.array(sb, np.int8),
        kl_only=np.array(ko, np.float16),
        kl_off=np.array(kf, np.float16),
    )
    (world / "span_necessity" / "out").mkdir(parents=True)
    np.savez(
        world / "span_necessity" / "out" / "kl_000.npz",
        prompt=np.array(sp, np.int32),
        cand=np.array(sc, np.int32),
        a=np.array(sa, np.int8),
        b=np.array(sb, np.int8),
        kl=np.array(sl, np.float32),
    )


def derived(root: Path) -> None:
    """screen/, subspan/rows_sorted.npz and the span-local world, with the pipeline's formulas."""
    world, spanlocal = root / "world", root / "world_spanlocal"
    with gzip.open(world / "candidates" / "candidates.json.gz", "rt") as fh:
        cands = json.load(fh)
    layers = [sorted({g // D_MLP for g in c["members"]}) for c in cands]
    with np.load(world / "assignments" / "pairs.npz") as z:
        P, C = z["prompt"].astype(np.int64), z["cand"].astype(np.int64)
    # whole-community necessity of every assigned pair
    with np.load(world / "necessity" / "nec_shard000.npz") as z:
        sp, sc, sk = z["prompt"].astype(np.int64), z["cand"].astype(np.int64), z["kl_drop"].astype(np.float32)
    k_all, k_got = P * KEY + C, sp * KEY + sc
    order = np.argsort(k_got)
    k_got, sk = k_got[order], sk[order]
    pos = np.minimum(np.searchsorted(k_got, k_all), len(k_got) - 1)
    hit = k_got[pos] == k_all
    kd = np.full(len(P), np.nan, np.float32)
    kd[hit] = sk[pos[hit]]
    (world / "screen").mkdir(exist_ok=True)
    np.save(world / "screen" / "kl_drop.npy", kd)
    necessary_pair = hit & (kd >= TAU_N)
    np.savez(
        world / "subspan" / "pairs.npz",
        prompt=P[necessary_pair].astype(np.int32),
        cand=C[necessary_pair].astype(np.int32),
    )
    # the sub-span table (whole-community necessity) and the sorted rows
    with np.load(world / "subspan" / "subspan_shard000.npz") as z:
        sp, sc = z["prompt"].astype(np.int64), z["cand"].astype(np.int64)
        a_, b_ = z["a"].astype(np.int8), z["b"].astype(np.int8)
        ko, kf = z["kl_only"].astype(np.float16), z["kl_off"].astype(np.float16)
    kp = P * KEY + C
    order = np.argsort(kp)
    kps, kds = kp[order], kd[order]
    key = sp * KEY + sc
    pos = np.minimum(np.searchsorted(kps, key), len(kps) - 1)
    row_kd = np.where(kps[pos] == key, kds[pos], np.nan).astype(np.float32)
    nec = row_kd >= TAU_N
    ln = kf.astype(np.float32) >= TAU_L
    ns = nec & ln & (ko.astype(np.float32) <= TAU_S)
    order = np.argsort(key, kind="stable")
    key_s = key[order]
    bnd = np.flatnonzero(np.diff(key_s)) + 1
    np.savez(
        world / "subspan" / "rows_sorted.npz",
        key_u=key_s[np.r_[0, bnd]],
        starts=np.r_[0, bnd, len(key_s)].astype(np.int64),
        a=a_[order],
        b=b_[order],
        only=ko[order],
        off=kf[order],
        ns=ns[order],
        prompt=sp[order].astype(np.int32),
        cand=sc[order].astype(np.int32),
    )
    g = sc * 1024 + a_.astype(np.int64) * 32 + b_.astype(np.int64)
    gu, inv = np.unique(g, return_inverse=True)
    n_ns = np.bincount(inv, weights=ns, minlength=len(gu)).astype(int)
    n_ln = np.bincount(inv, weights=nec & ln, minlength=len(gu)).astype(int)
    n_nec = np.bincount(inv, weights=nec, minlength=len(gu)).astype(int)
    med = np.full(len(gu), np.nan, np.float32)
    sel = np.flatnonzero(nec)
    og = np.lexsort((ko[sel].astype(np.float32), inv[sel]))
    gs, vs = inv[sel][og], ko[sel][og].astype(np.float32)
    gb = np.flatnonzero(np.diff(gs)) + 1
    st, en = np.r_[0, gb], np.r_[gb, len(gs)]
    med[gs[st]] = vs[(st + en - 1) // 2]
    table: dict[int, list] = {}
    for i in range(len(gu)):
        c = int(gu[i] // 1024)
        L = layers[c]
        lo, hi = L[int((gu[i] % 1024) // 32)], L[int(gu[i] % 32)]
        n_in = sum(1 for x in cands[c]["members"] if lo <= x // D_MLP <= hi)
        table.setdefault(c, []).append(
            [
                int(lo),
                int(hi),
                int(n_in),
                int(n_ns[i]),
                int(n_ln[i]),
                int(n_nec[i]),
                None if np.isnan(med[i]) else round(float(med[i]), 3),
            ]
        )
    for c in table:
        table[c].sort(key=lambda r: (r[0], r[1]))
    gz_json(world / "screen" / "subspan_table.json.gz", {str(c): rows for c, rows in table.items()})
    # the span-local aggregate
    for sub in ("subspan", "screen", "coverage"):
        (spanlocal / sub).mkdir(parents=True, exist_ok=True)
    for name in ("candidates", "manifest.npz", "dedup_kept.npz", "dedup_drop.npz"):
        if not (spanlocal / name).exists():
            os.symlink(os.path.relpath(os.path.realpath(world / name), spanlocal), spanlocal / name)
    meta = json.loads((world / "meta.json").read_text())
    meta["span_local_necessity"] = {
        "source_world": str(world),
        "scan": str(world / "span_necessity"),
        "tau_n": TAU_N,
        "tau_s": TAU_S,
    }
    (spanlocal / "meta.json").write_text(json.dumps(meta, indent=1))
    with np.load(world / "span_necessity" / "out" / "kl_000.npz") as z:
        k2 = (
            (z["prompt"].astype(np.int64) * KEY + z["cand"].astype(np.int64)) * 100 + z["a"].astype(np.int64)
        ) * 100 + z["b"].astype(np.int64)
        kl = z["kl"].astype(np.float32)
    order = np.argsort(k2, kind="stable")
    k2, kl = k2[order], kl[order]
    with np.load(world / "subspan" / "rows_sorted.npz") as r:
        P2, C2, A2, B2 = (r[k].astype(np.int64) for k in ("prompt", "cand", "a", "b"))
        only, off = r["only"].astype(np.float32), r["off"].astype(np.float32)
    q = ((P2 * KEY + C2) * 100 + A2) * 100 + B2
    pos = np.minimum(np.searchsorted(k2, q), len(k2) - 1)
    hit = k2[pos] == q
    necs = np.full(len(q), np.nan, np.float32)
    necs[hit] = kl[pos[hit]]
    np.savez(spanlocal / "subspan" / "nec_span.npz", kl=necs)
    necessary = necs >= TAU_N
    nss = necessary & (only <= TAU_S) & (off >= TAU_L)
    lnec = off >= TAU_L
    idx = np.flatnonzero(nss)
    np.savez(
        spanlocal / "subspan" / "rows_sorted.npz",
        a=A2[idx].astype(np.int8),
        b=B2[idx].astype(np.int8),
        only=only[idx].astype(np.float16),
        off=off[idx].astype(np.float16),
        nec=necs[idx].astype(np.float16),
        ns=np.ones(len(idx), bool),
        prompt=P2[idx].astype(np.int32),
        cand=C2[idx].astype(np.int32),
    )
    gkey = (C2 * 100 + A2) * 100 + B2
    ug, inv = np.unique(gkey, return_inverse=True)
    n_in = np.bincount(inv)
    n_ns = np.bincount(inv, weights=nss).astype(int)
    n_ln = np.bincount(inv, weights=lnec).astype(int)
    n_nec = np.bincount(inv, weights=necessary).astype(int)
    order = np.argsort(inv, kind="stable")
    bounds = np.flatnonzero(np.diff(np.concatenate([[-1], inv[order], [-1]])))
    table2: dict[int, list] = defaultdict(list)
    for gi, gk in enumerate(ug.tolist()):
        ci, sa, sb = gk // 10_000, (gk // 100) % 100, gk % 100
        rows_g = order[bounds[gi] : bounds[gi + 1]]
        on = only[rows_g][necessary[rows_g]]
        table2[ci].append(
            [
                layers[ci][sa],
                layers[ci][sb],
                int(n_in[gi]),
                int(n_ns[gi]),
                int(n_ln[gi]),
                int(n_nec[gi]),
                round(float(np.median(on)), 4) if len(on) else None,
            ]
        )
    gz_json(spanlocal / "screen" / "subspan_table.json.gz", {str(k): v for k, v in table2.items()})
    # certified pairs -> coverage
    pkey = np.unique(P2[idx] * KEY + C2[idx])
    cp, cc = pkey // KEY, pkey % KEY
    kept = np.load(world / "dedup_kept.npz")["kept"]
    drop = np.load(world / "dedup_drop.npz")["drop"]
    live = np.ones(len(kept), bool)
    live[drop] = False
    n_kept = int(live.sum())
    up = np.unique(cp)
    o2 = np.argsort(cc, kind="stable")
    cc_s = cc[o2]
    cb = np.flatnonzero(np.diff(np.concatenate([[-1], cc_s, [-1]])))
    cis = cc_s[cb[:-1]]
    n_obs = np.diff(cb)
    stats = {
        "n_kept": n_kept,
        "certified_pairs": int(len(pkey)),
        "certified_rows": int(len(idx)),
        "union_prompts_observed": int(len(up)),
        "union_frac_observed": len(up) / n_kept,
        "certified_communities": int(len(cis)),
    }
    (spanlocal / "coverage" / "tail_stats.json").write_text(json.dumps(stats, indent=1))
    np.savez_compressed(
        spanlocal / "coverage" / "certified_communities.npz",
        cand=cis.astype(np.int32),
        certified_observed=n_obs.astype(np.int32),
    )


def make_world(root: Path, seed: int = 0) -> Path:
    """Write the fixture under ``root`` (which must not exist or be empty); returns ``root / "world"``."""
    root.mkdir(parents=True, exist_ok=True)
    raw(root, seed)
    derived(root)
    return root / "world"


def toy_decode(ids: list[int]) -> str:
    """What the toy tokenizer makes of token ids (the begin-of-text token is left out)."""
    return "".join(piece(int(i)) for i in ids)
