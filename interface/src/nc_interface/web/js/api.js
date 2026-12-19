// Client of this server's JSON API: relative URLs (the page also works behind a path prefix or
// a notebook's port proxy), the API key (asked for on a 401, kept in localStorage, sent as
// X-API-Key and never put into a URL: see ui.js keyedLink for links), the server's error
// messages and aborts.

const KEY_STORAGE = 'nc.apiKey';

export class ApiError extends Error {
  constructor(status, detail, { code = 'error', retryAfter = null } = {}) {
    super(detail || `HTTP ${status}`);
    this.name = 'ApiError';
    this.status = status;
    this.detail = detail || '';
    this.code = code;
    this.retryAfter = retryAfter;
  }
}

let apiKey = '';
try {
  apiKey = localStorage.getItem(KEY_STORAGE) || '';
} catch {
  apiKey = '';
}

const hooks = {
  /** async () => string | null : ask the user for a key (set by the UI). */
  askKey: null,
  /** (seconds) => void : called on a 429. */
  onRateLimit: null,
  /** (key) => void : called when the key was entered, changed or removed. */
  onKey: null,
};

export function configure(next) {
  Object.assign(hooks, next);
}

export function getApiKey() {
  return apiKey;
}

export function setApiKey(key) {
  apiKey = (key || '').trim();
  try {
    if (apiKey) localStorage.setItem(KEY_STORAGE, apiKey);
    else localStorage.removeItem(KEY_STORAGE);
  } catch {
    /* storage unavailable (private mode): keep the key for this page only */
  }
  hooks.onKey?.(apiKey);
}

/** Plain object -> query string.  Arrays become comma lists; null, '' and false are left out. */
export function toQuery(params) {
  const sp = new URLSearchParams();
  for (const [k, v] of Object.entries(params || {})) {
    if (v == null || v === '' || v === false) continue;
    if (Array.isArray(v)) {
      if (v.length) sp.set(k, v.join(','));
    } else sp.set(k, v === true ? 'true' : String(v));
  }
  return sp.toString();
}

let keyPrompt = null; // one prompt shared by all requests that hit a 401 at the same time

async function promptForKey() {
  if (!hooks.askKey) return null;
  if (!keyPrompt) {
    keyPrompt = Promise.resolve(hooks.askKey()).finally(() => {
      keyPrompt = null;
    });
  }
  return keyPrompt;
}

function detailText(data) {
  const d = data && data.detail;
  if (typeof d === 'string') return d;
  if (Array.isArray(d)) {
    // FastAPI validation errors: [{loc: [...], msg}]
    return d.map((e) => {
      const where = Array.isArray(e.loc) ? e.loc.filter((x) => x !== 'query' && x !== 'body' && x !== 'path').join('.') : '';
      return where ? `${where}: ${e.msg}` : String(e.msg ?? JSON.stringify(e));
    }).join('; ');
  }
  return d == null ? '' : JSON.stringify(d);
}

/**
 * Call the API.  `path` is relative ("api/v1/search").  `as`: json (default) | text | blob.
 * `onHeaders(headers)`: called with the headers of the answer, when it succeeds (X-NC-Note).
 * Throws ApiError with the server's `detail`; an AbortError passes through untouched.
 */
export async function api(path, { params, method = 'GET', body, signal, as = 'json', onHeaders, retried = false } = {}) {
  const qs = toQuery(params);
  const url = qs ? `${path}?${qs}` : path;
  const headers = { Accept: as === 'json' ? 'application/json' : '*/*' };
  if (apiKey) headers['X-API-Key'] = apiKey;
  const init = { method, headers, signal, credentials: 'same-origin' };
  if (body !== undefined) {
    headers['Content-Type'] = 'application/json';
    init.body = JSON.stringify(body);
  }
  let res;
  try {
    res = await fetch(url, init);
  } catch (err) {
    if (err && err.name === 'AbortError') throw err;
    throw new ApiError(0, String((err && err.message) || err), { code: 'network' });
  }
  if (res.status === 401 && !retried) {
    const key = await promptForKey();
    if (key) {
      setApiKey(key);
      return api(path, { params, method, body, signal, as, onHeaders, retried: true });
    }
  }
  if (!res.ok) {
    let detail = '';
    let code = 'error';
    try {
      const data = await res.json();
      code = data.error || code;
      detail = detailText(data);
    } catch {
      detail = res.statusText || `HTTP ${res.status}`;
    }
    const retryAfter = Number(res.headers.get('Retry-After')) || null;
    if (res.status === 429) hooks.onRateLimit?.(retryAfter);
    throw new ApiError(res.status, detail, { code, retryAfter });
  }
  onHeaders?.(res.headers);
  if (as === 'json') return res.json();
  if (as === 'blob') return res.blob();
  return res.text();
}

export function isAbort(err) {
  return !!err && err.name === 'AbortError';
}
