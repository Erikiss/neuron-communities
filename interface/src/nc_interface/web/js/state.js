// Routes and the search state.
//
//   #q=plural&class=grammar&gamma=64     the list (same parameter names as GET api/v1/search;
//                                        a local release can have fractional gammas: gamma=0.5)
//   #c/228121                            one community
//   #n/L2:1857                           one neuron
//
// Links copied from Goodfire's own explorer open the same thing here: #c/<id> is the same route,
// and its list hashes (#class=grammar&layers=4&size=32&sort=neurons&gamma=64) are translated
// with the explorer's meaning (see fromExplorer).  To tell the two apart, the list hashes of this
// page always carry `q` (empty when only filters are set); the explorer never writes it.

// `gamma` (resolution, smallest first) is offered for a local release, whose gammas can be fractional,
// and read from any address that names it.
export const SORTS = ['relevance', 'prompts', 'neurons', 'layers', 'nec', 'suff', 'gamma', 'name'];
export const MAX_NEURONS = [16, 32, 64, 128];
export const MIN_LAYERS = [0, 4, 8, 12];

export function defaultState() {
  return {
    q: '',
    classes: [],
    gammas: [],
    max_neurons: null,
    min_layers: 0,
    sort: 'relevance',
    desc: null,
    curated: false,
    mirrored: false,
  };
}

function csv(value) {
  return String(value || '')
    .split(',')
    .map((s) => s.trim())
    .filter(Boolean);
}

const yes = (v) => /^(1|true|yes|on|ja)$/i.test(String(v || ''));

// The explorer's list hash (its parseHash and filterHash): class (id or name), layers (minimum,
// 0/4/8/12, default 0), size (maximum neurons, 16/32/64/128, default 64), gamma (exactly one
// resolution is shown: the one named, else 256) and sort: prompts (most first, the default),
// neurons (FEWEST first), layers (most first), suff (lowest sufficiency KL first).
const EXPLORER_KEYS = new Set(['class', 'layers', 'size', 'sort', 'gamma']);
const EXPLORER_SORTS = { prompts: null, neurons: false, layers: null, suff: null }; // sort -> desc
const EXPLORER_DEFAULTS = { size: 64, gamma: 256 };

/** True for a list hash of Goodfire's explorer: only its keys and sort values, and no `q`. */
export function isExplorerHash(sp) {
  if (!sp || sp.has('q')) return false;
  const keys = [...sp.keys()];
  if (!keys.length || !keys.every((k) => EXPLORER_KEYS.has(k))) return false;
  return !sp.has('sort') || Object.prototype.hasOwnProperty.call(EXPLORER_SORTS, sp.get('sort'));
}

/**
 * An explorer list hash -> state, as the explorer reads it.  `classes` and `gammas` (from GET
 * api/v1/info) settle unknown values the way the explorer does: an unknown class means all
 * classes, an unknown gamma the default one.
 */
function fromExplorer(sp, { classes, gammas } = {}) {
  const s = defaultState();
  const pick = (key, allowed, fallback) => {
    const v = Number(sp.get(key));
    return sp.has(key) && allowed.includes(v) ? v : fallback;
  };
  const want = String(sp.get('class') || '').trim().toLowerCase();
  if (want) {
    const known = Array.isArray(classes) && classes.length ? classes : null;
    const hit = known ? known.find((c) => String(c.id).toLowerCase() === want || String(c.name || '').toLowerCase() === want) : null;
    if (hit) s.classes = [String(hit.id).toLowerCase()];
    else if (!known && /^[\w .-]{1,40}$/.test(want)) s.classes = [want];
  }
  const all = Array.isArray(gammas) && gammas.length ? gammas.map(Number) : null;
  if (!all || all.length > 1) {
    const g = Number(sp.get('gamma'));
    // a gamma of the release (a local release can have fractional ones, 0.5); unknown release: whole ones
    const ok = sp.has('gamma') && g > 0 && (all ? all.includes(g) : Number.isInteger(g));
    s.gammas = [ok ? g : !all || all.includes(EXPLORER_DEFAULTS.gamma) ? EXPLORER_DEFAULTS.gamma : Math.min(...all)];
  }
  s.min_layers = pick('layers', MIN_LAYERS, 0);
  s.max_neurons = pick('size', MAX_NEURONS, EXPLORER_DEFAULTS.size);
  const sort = sp.get('sort');
  if (sp.has('sort') && Object.prototype.hasOwnProperty.call(EXPLORER_SORTS, sort)) {
    s.sort = sort;
    s.desc = EXPLORER_SORTS[sort];
  }
  return s;
}

/**
 * URLSearchParams of the hash -> state (unknown or malformed values fall back to the defaults).
 * `info` (GET api/v1/info) helps to read links of the explorer faithfully.
 */
export function stateFromParams(sp, info) {
  if (isExplorerHash(sp)) return fromExplorer(sp, info || {});
  const s = defaultState();
  if (!sp) return s;
  if (sp.has('q')) s.q = sp.get('q') || '';
  // class ids are plain words; names (as the explorer accepts them) are kept and resolved by the server
  s.classes = csv(sp.get('class')).filter((c) => /^[\w .-]{1,40}$/.test(c)).map((c) => c.toLowerCase());
  // positive gammas; a local release can have fractional ones (0.5)
  s.gammas = csv(sp.get('gamma')).map(Number).filter((g) => Number.isFinite(g) && g > 0);
  const maxN = Number(sp.get('max_neurons') ?? sp.get('size'));
  if (MAX_NEURONS.includes(maxN)) s.max_neurons = maxN;
  const minL = Number(sp.get('min_layers') ?? sp.get('layers'));
  if (MIN_LAYERS.includes(minL)) s.min_layers = minL;
  const sort = sp.get('sort');
  if (SORTS.includes(sort)) s.sort = sort;
  if (sp.has('desc')) s.desc = yes(sp.get('desc'));
  s.curated = yes(sp.get('curated'));
  s.mirrored = yes(sp.get('mirrored'));
  return s;
}

/** State -> hash parameters (defaults left out). */
export function stateToParams(s) {
  const p = {};
  if (s.q && s.q.trim()) p.q = s.q.trim();
  if (s.classes.length) p.class = s.classes.join(',');
  if (s.gammas.length) p.gamma = s.gammas.join(',');
  if (s.max_neurons != null) p.max_neurons = s.max_neurons;
  if (s.min_layers) p.min_layers = s.min_layers;
  if (s.sort !== 'relevance') p.sort = s.sort;
  if (s.desc != null) p.desc = s.desc ? 1 : 0;
  if (s.curated) p.curated = 1;
  if (s.mirrored) p.mirrored = 1;
  return p;
}

/**
 * State -> GET api/v1/search parameters (without paging).  The query is the reader's text as it is, and every
 * gamma goes in the `gamma` parameter, fractional ones (a local release: 0.5) too, which every server that can
 * serve such a release reads.  Nothing is added to the reader's text: the list searches while the reader types,
 * and an operator at the end of the text ("plural OR", "plural NOT") would take a filter added after it for its
 * own: the search refuses OR next to a filter (a 400 about a filter the reader never typed) and NOT before one
 * other than class:.
 */
export function apiParams(s) {
  const p = {};
  const q = s.q ? s.q.trim() : '';
  if (q) p.q = q;
  if (s.classes.length) p.class = s.classes;
  if (s.gammas.length) p.gamma = s.gammas;
  if (s.max_neurons != null) p.max_neurons = s.max_neurons;
  if (s.min_layers) p.min_layers = s.min_layers;
  if (s.sort !== 'relevance') p.sort = s.sort;
  if (s.desc != null) p.desc = s.desc ? 'true' : 'false';
  if (s.curated) p.curated = true;
  if (s.mirrored) p.mirrored = true;
  return p;
}

/** True when anything but the text narrows the list (for "reset filters"). */
export function hasFilters(s) {
  return !!(s.classes.length || s.gammas.length || s.max_neurons != null || s.min_layers || s.curated || s.mirrored);
}

export function stateKey(s) {
  return JSON.stringify(stateToParams(s));
}

export function searchHash(s) {
  const p = stateToParams(s);
  if (!Object.keys(p).length) return '';
  // `q` first and always (empty when only filters are set): a hash without it is an explorer link
  const sp = new URLSearchParams({ q: p.q || '' });
  for (const [k, v] of Object.entries(p)) if (k !== 'q') sp.set(k, String(v));
  return `#${sp.toString()}`;
}

export function communityHash(id) {
  return `#c/${encodeURIComponent(String(id))}`;
}

export function neuronHash(ref) {
  // neuron ids are "L<layer>:<index>": digits, a letter and a colon - readable as they are
  return `#n/${String(ref).replace(/[^\w:./-]/g, (ch) => encodeURIComponent(ch))}`;
}

// --------------------------------------------------------------------------- the page's own navigations
//
// A page that shows this one in a frame (or opened its window) may change the hash as often as it
// likes.  To tell those changes from the page's own, the page notes where it is about to go (a click
// on one of its links, its own code) and the router asks whether the hash it got is that one (see
// app.js).

let intended = null;

/** The fragment of `hash` ('#c/1', 'c/1', '#' or '') as location.hash will show it after going there. */
function fragmentOf(hash) {
  const s = String(hash ?? '');
  try {
    return new URL(s.startsWith('#') ? s : `#${s}`, location.href).hash;
  } catch {
    return null;
  }
}

/** Note that the page itself goes to `hash` now. */
export function intend(hash) {
  intended = fragmentOf(hash);
}

/** A click on the link to `href` (resolved): note it when it stays in this page and only changes the hash. */
export function intendLink(href) {
  let url;
  try {
    url = new URL(href, location.href);
  } catch {
    return;
  }
  const here = new URL(location.href);
  if (url.origin === here.origin && url.pathname === here.pathname && url.search === here.search && href.includes('#')) {
    intended = url.hash;
  }
}

/** Go to `hash` as the page's own navigation. */
export function navigate(hash) {
  intend(hash);
  location.hash = hash;
}

/** Whether the current hash is where the page itself went (asks once: the note is used up). */
export function takeIntent() {
  const want = intended;
  intended = null;
  return want != null && want === location.hash;
}

function decode(s) {
  try {
    return decodeURIComponent(s);
  } catch {
    return s;
  }
}

/** location.hash -> { name: 'search' | 'community' | 'neuron', id, ref, params } */
export function parseRoute(hash) {
  let raw = String(hash ?? location.hash).replace(/^#/, '');
  if (raw.startsWith('!')) raw = raw.slice(1);
  raw = raw.replace(/^\/+/, '');
  const m = /^(c|n)\/([^?#]+)/.exec(raw);
  if (m) {
    const arg = decode(m[2]).replace(/\/+$/, '').trim();
    if (m[1] === 'c') return { name: 'community', id: arg };
    return { name: 'neuron', ref: arg };
  }
  if (raw === 'browse' || raw === 'search') raw = '';
  return { name: 'search', params: new URLSearchParams(raw) };
}
