// Small DOM helpers.  Everything that reaches the page goes through createElement and text
// nodes, never through innerHTML: community labels, descriptions and prompts are untrusted
// web text.  Text nodes also show control and bidi characters as visible escapes (⟨U+202E⟩),
// so release text can neither reorder nor hide what is around it.

import { getLang } from './i18n.js';

const SVG_NS = 'http://www.w3.org/2000/svg';

/** Create an element.  `attrs` keys: class, dataset, style (see setStyle), on<event>, any attribute. */
export function h(tag, attrs, ...children) {
  const el = document.createElement(tag);
  setAttrs(el, attrs);
  append(el, children);
  return el;
}

/** Create an SVG element (same conventions as h()). */
export function svg(tag, attrs, ...children) {
  const el = document.createElementNS(SVG_NS, tag);
  if (attrs) {
    for (const [k, v] of Object.entries(attrs)) {
      if (v == null || v === false) continue;
      if (k.startsWith('on') && typeof v === 'function') el.addEventListener(k.slice(2).toLowerCase(), v);
      else if (k === 'dataset') Object.assign(el.dataset, v);
      else if (k === 'style') setStyle(el, v);
      else el.setAttribute(k, v === true ? '' : String(v));
    }
  }
  append(el, children);
  return el;
}

/**
 * Inline style, always through the CSSOM (el.style), never as a style attribute: the page's
 * Content-Security-Policy (style-src 'self') refuses style attributes, whether in markup or set
 * with setAttribute, but not the CSSOM.  `v`: { property: value } (camelCase, hyphenated or a
 * custom property --x) or a string of declarations.
 */
function setStyle(el, v) {
  if (typeof v !== 'object') {
    el.style.cssText = String(v);
    return;
  }
  for (const [sk, sv] of Object.entries(v)) {
    if (sv == null) continue;
    if (sk.includes('-')) el.style.setProperty(sk, String(sv));
    else el.style[sk] = sv;
  }
}

function setAttrs(el, attrs) {
  if (!attrs) return;
  for (const [k, v] of Object.entries(attrs)) {
    if (v == null || v === false) continue;
    if (k === 'class') el.className = Array.isArray(v) ? v.filter(Boolean).join(' ') : v;
    else if (k === 'dataset') {
      for (const [dk, dv] of Object.entries(v)) if (dv != null) el.dataset[dk] = dv;
    } else if (k === 'style') setStyle(el, v);
    else if (k.startsWith('on') && typeof v === 'function') el.addEventListener(k.slice(2).toLowerCase(), v);
    else if (k === 'value' || k === 'checked' || k === 'disabled' || k === 'selected') el[k] = v;
    else if (k === 'htmlFor') el.htmlFor = v;
    else el.setAttribute(k, v === true ? '' : String(v));
  }
}

export function append(el, children) {
  for (const c of children) {
    if (c == null || c === false || c === '') continue;
    if (Array.isArray(c)) append(el, c);
    else if (c instanceof Node) el.appendChild(c);
    else el.appendChild(document.createTextNode(showControls(c)));
  }
  return el;
}

export function clear(el) {
  while (el.firstChild) el.removeChild(el.firstChild);
  return el;
}

export function replace(el, ...children) {
  clear(el);
  append(el, children);
  return el;
}

// --------------------------------------------------------------------------- icons

const ICONS = {
  search: 'M11 4.5a6.5 6.5 0 1 0 0 13a6.5 6.5 0 1 0 0-13M16 16l5 5',
  help: 'M12 3a9 9 0 1 0 0 18a9 9 0 1 0 0-18M9.5 9.5a2.5 2.5 0 1 1 3.5 2.3c-.7.4-1 .9-1 1.7M12 16.6v.1',
  copy: 'M9 9h10a1 1 0 0 1 1 1v10a1 1 0 0 1-1 1H9a1 1 0 0 1-1-1V10a1 1 0 0 1 1-1M5 15H4a1 1 0 0 1-1-1V4a1 1 0 0 1 1-1h10a1 1 0 0 1 1 1v1',
  print: 'M7 8V4h10v4M7 17H5a1 1 0 0 1-1-1v-6a1 1 0 0 1 1-1h14a1 1 0 0 1 1 1v6a1 1 0 0 1-1 1h-2M7 14h10v6H7z',
  external: 'M14 4h6v6M20 4l-9 9M18 14v5a1 1 0 0 1-1 1H5a1 1 0 0 1-1-1V7a1 1 0 0 1 1-1h5',
  close: 'M6 6l12 12M18 6L6 18',
  sun: 'M12 8a4 4 0 1 0 0 8a4 4 0 1 0 0-8M12 2v2M12 20v2M2 12h2M20 12h2M4.9 4.9l1.4 1.4M17.7 17.7l1.4 1.4M4.9 19.1l1.4-1.4M17.7 6.3l1.4-1.4',
  moon: 'M20 14.5A8 8 0 1 1 9.5 4a6.5 6.5 0 0 0 10.5 10.5z',
  filter: 'M4 5h16l-6 7.5V19l-4-2v-4.5z',
  back: 'M11 5l-7 7 7 7M4 12h16',
  down: 'M12 5v14M6 13l6 6 6-6',
  check: 'M5 12.5l4.5 4.5L19 7.5',
  cross: 'M7 7l10 10M17 7L7 17',
  info: 'M12 3a9 9 0 1 0 0 18a9 9 0 1 0 0-18M12 11v6M12 7.5v.1',
  warn: 'M12 4l9.5 16h-19zM12 10v4.5M12 17.4v.1',
  code: 'M8 7l-5 5 5 5M16 7l5 5-5 5',
  doc: 'M14 3H7a1 1 0 0 0-1 1v16a1 1 0 0 0 1 1h10a1 1 0 0 0 1-1V7zM14 3v4h4M9 12h6M9 16h6',
  similar: 'M8 5a4 4 0 1 0 0 8a4 4 0 1 0 0-8M16 11a4 4 0 1 0 0 8a4 4 0 1 0 0-8',
  overlap: 'M9 6a6 6 0 1 0 0 12a6 6 0 1 0 0-12M15 6a6 6 0 1 0 0 12a6 6 0 1 0 0-12',
  key: 'M15.5 4a4.5 4.5 0 1 0 0 9a4.5 4.5 0 1 0 0-9M12.3 11.7 4 20M4 20h3M8 16l2 2',
  download: 'M12 4v11M7.5 10.5 12 15l4.5-4.5M5 19h14',
  reset: 'M4 4v5h5M4.5 9a8 8 0 1 1-.5 3',
  star: 'M12 3.5l2.6 5.4 5.9.8-4.3 4.1 1 5.8-5.2-2.8-5.2 2.8 1-5.8-4.3-4.1 5.9-.8z',
  disk: 'M5 4h11l3 3v12a1 1 0 0 1-1 1H6a1 1 0 0 1-1-1zM8 4v5h7V4M8 20v-6h8v6',
  sortDown: 'M7 4v16M3.5 16.5 7 20l3.5-3.5M13 6h8M13 11h6M13 16h4',
  sortUp: 'M7 20V4M3.5 7.5 7 4l3.5 3.5M13 6h4M13 11h6M13 16h8',
  neuron: 'M12 9a3 3 0 1 0 0 6a3 3 0 1 0 0-6M12 3v6M12 15v6M3 12h6M15 12h6',
  stop: 'M7 7h10v10H7z',
  contrast: 'M12 3a9 9 0 1 0 0 18a9 9 0 1 0 0-18M12 3v18M12 7.5h4.5M12 12h6M12 16.5h4.5',
};

/** Inline SVG icon (stroke style); decorative unless a label is given. */
export function icon(name, size = 16, label) {
  const el = svg(
    'svg',
    {
      class: 'icon', viewBox: '0 0 24 24', width: size, height: size, fill: 'none', stroke: 'currentColor',
      'stroke-width': '1.8', 'stroke-linecap': 'round', 'stroke-linejoin': 'round',
      'aria-hidden': label ? null : 'true', role: label ? 'img' : null, focusable: 'false',
    },
    svg('path', { d: ICONS[name] || ICONS.info }),
  );
  if (label) el.setAttribute('aria-label', label);
  return el;
}

// --------------------------------------------------------------------------- numbers

export function locale() {
  return getLang() === 'de' ? 'de-DE' : 'en-US';
}

const nfCache = new Map();
function nf(opts) {
  const key = locale() + JSON.stringify(opts);
  let f = nfCache.get(key);
  if (!f) nfCache.set(key, (f = new Intl.NumberFormat(locale(), opts)));
  return f;
}

const ok = (n) => n != null && Number.isFinite(Number(n));

export function fmtInt(n) {
  return ok(n) ? nf({ maximumFractionDigits: 0 }).format(Number(n)) : '–';
}

export function fmtNum(n, digits = 2) {
  return ok(n) ? nf({ maximumFractionDigits: digits, minimumFractionDigits: 0 }).format(Number(n)) : '–';
}

/** A fixed number of decimals (probabilities: 0.95). */
export function fmtFixed(n, digits = 2) {
  return ok(n) ? nf({ maximumFractionDigits: digits, minimumFractionDigits: digits }).format(Number(n)) : '–';
}

/** KL values the way Goodfire's explorer prints them: 3 significant figures, at most 3 decimals. */
export function fmtKL(v) {
  if (!ok(v)) return '–';
  const x = Number(v);
  const digits = Math.abs(x) >= 10 ? 1 : Math.abs(x) >= 1 ? 2 : 3;
  return fmtFixed(x, digits);
}

/** 19755 -> "19.8k" (compact counts for chart labels; full numbers live in tooltips and tables). */
export function fmtCompact(n) {
  if (!ok(n)) return '–';
  const x = Number(n);
  if (Math.abs(x) >= 1e6) return fmtNum(x / 1e6, 1) + 'M';
  if (Math.abs(x) >= 1e4) return fmtNum(x / 1e3, 0) + 'k';
  if (Math.abs(x) >= 1e3) return fmtNum(x / 1e3, 1) + 'k';
  return fmtInt(x);
}

/** 0..1 -> "44 %" / "44%". */
export function fmtPct(x, digits = 0) {
  if (!ok(x)) return '–';
  const v = Number(x) * 100;
  const d = v > 0 && v < 1 && digits < 1 ? 1 : digits;
  return nf({ maximumFractionDigits: d, minimumFractionDigits: 0 }).format(v) + (getLang() === 'de' ? ' %' : '%');
}

export function fmtBytes(n) {
  // decimal units, as the command line prints them (1 MB = 1,000,000 bytes)
  if (!ok(n)) return '–';
  const x = Number(n);
  if (x < 1e3) return fmtInt(x) + ' B';
  if (x < 1e6) return fmtNum(x / 1e3, 0) + ' kB';
  if (x < 1e9) return fmtNum(x / 1e6, 1) + ' MB';
  return fmtNum(x / 1e9, 2) + ' GB';
}

/**
 * A gamma (the resolution a community was found at) as Python's format(x, 'g') writes it, as every
 * other surface of this interface prints it: 64 -> "64", 0.5 -> "0.5", 1e-05 -> "1e-05"; '' for none.
 * Not localised (no "0,5"): it is also how a search filter names it (gamma:0.5).
 */
export function fmtGamma(g) {
  if (g == null || g === '' || typeof g === 'boolean') return '';
  const x = Number(g);
  if (!Number.isFinite(x)) return '';
  if (x === 0) return '0';
  // six significant digits; exponent notation below 1e-4 and from 1e6 on, trailing zeros dropped
  const [mantissa, expText] = x.toExponential(5).split('e');
  const exp = Number(expText);
  const trim = (s) => (s.includes('.') ? s.replace(/0+$/, '').replace(/\.$/, '') : s);
  if (exp < -4 || exp >= 6) return `${trim(mantissa)}e${exp < 0 ? '-' : '+'}${String(Math.abs(exp)).padStart(2, '0')}`;
  return trim(x.toFixed(5 - exp));
}

/** "L0–L3" (a single layer: "L5"). */
export function spanText(lo, hi) {
  if (lo == null) return '?';
  return lo === hi || hi == null ? `L${lo}` : `L${lo}–L${hi}`;
}

// --------------------------------------------------------------------------- text

/**
 * C0 and C1 control characters (tab, newline and carriage return are left to the callers) and the
 * bidi controls that reorder or isolate text: U+061C, U+200E/F, U+202A-U+202E, U+2066-U+2069.
 */
const CONTROLS = /[\u0000-\u0008\u000b\u000c\u000e-\u001f\u007f-\u009f\u061c\u200e\u200f\u202a-\u202e\u2066-\u2069]/g;

const escapeOf = (ch) => `⟨U+${ch.codePointAt(0).toString(16).toUpperCase().padStart(4, '0')}⟩`;

/** Control and bidi characters as visible escapes: "a\u202Eb" -> "a⟨U+202E⟩b". */
export function showControls(text) {
  return String(text ?? '').replace(CONTROLS, escapeOf);
}

/**
 * Whitespace inside a token made visible, as in Goodfire's explorer (␣ space, ↵ newline, ⇥ tab),
 * and every other control character as an escape (a lone carriage return: ⟨U+000D⟩).
 */
export function visible(token) {
  return showControls(String(token ?? '')
    .replace(/ /g, '␣')
    .replace(/\r?\n/g, '↵')
    .replace(/\t/g, '⇥'))
    .replace(/\r/g, escapeOf);
}

/** True when an element is a text field the "/" shortcut must not steal keys from. */
export function isTyping(el) {
  if (!el || !(el instanceof Element)) return false;
  return el.isContentEditable || /^(INPUT|TEXTAREA|SELECT)$/.test(el.tagName);
}

/**
 * Split a prompt context into [head, last word, trailing whitespace]: the page highlights the
 * last word; the prompt's target is the token that follows it in the document.  With `ids` (a
 * local release built without a tokenizer, whose texts are token ids "⟨1⟩⟨25⟩⟨173⟩") the last
 * token id is the last word.
 */
export function splitContext(text, { ids = false } = {}) {
  const s = String(text ?? '');
  if (ids) {
    const id = /^([\s\S]*?)(⟨\d{1,12}⟩)(\s*)$/.exec(s);
    if (id) return [id[1], id[2], id[3]];
  }
  const m = /^([\s\S]*?)(\S+)(\s*)$/.exec(s);
  return m ? [m[1], m[2], m[3]] : [s, '', ''];
}

/**
 * The server marks search matches «like this».  Returns a fragment with the marked parts in
 * <mark> and everything else as plain text (guillemets that do not pair up stay text).
 */
export function markedText(s) {
  const frag = document.createDocumentFragment();
  const str = String(s ?? '');
  let i = 0;
  while (i < str.length) {
    const a = str.indexOf('«', i);
    const b = a < 0 ? -1 : str.indexOf('»', a + 1);
    if (a < 0 || b < 0) {
      frag.appendChild(document.createTextNode(showControls(str.slice(i))));
      break;
    }
    if (a > i) frag.appendChild(document.createTextNode(showControls(str.slice(i, a))));
    frag.appendChild(h('mark', null, str.slice(a + 1, b)));
    i = b + 1;
  }
  return frag;
}

const SPECIAL = /(\r?\n|\t|\r|[\u0000-\u0008\u000b\u000c\u000e-\u001f\u007f-\u009f\u061c\u200e\u200f\u202a-\u202e\u2066-\u2069])/;

/**
 * Prompt text on one line, newlines and tabs shown as ↵ and ⇥ (as in Goodfire's explorer), other
 * control and bidi characters as ⟨U+…⟩.  Put it in an element with dir="ltr" (see promptText).
 */
export function contextFrag(text) {
  const frag = document.createDocumentFragment();
  for (const part of String(text ?? '').split(SPECIAL)) {
    if (!part) continue;
    if (part === '\t') frag.appendChild(h('span', { class: 'ws' }, '⇥'));
    else if (part === '\n' || part === '\r\n') frag.appendChild(h('span', { class: 'ws' }, '↵'));
    else if (part.length === 1 && SPECIAL.test(part)) frag.appendChild(h('span', { class: 'ws ctl' }, escapeOf(part)));
    else frag.appendChild(document.createTextNode(part));
  }
  return frag;
}

/** An element for prompt text: left to right and isolated, whatever the text holds. */
export function promptText(tag, attrs, ...children) {
  return h(tag, { ...(attrs || {}), dir: 'ltr', class: ['bidi-iso', attrs && attrs.class].filter(Boolean).join(' ') }, ...children);
}

/** A token in a box with visible whitespace; an empty token is the end of the document. */
export function tokenEl(token, { cls = '', eod = 'end of document' } = {}) {
  const s = String(token ?? '');
  if (!s) return h('span', { class: `tok tok-eod ${cls}`.trim() }, eod);
  return h('code', { class: `tok ${cls}`.trim(), dir: 'ltr' }, visible(s));
}

/** The text of a marked snippet without its «» marks. */
export function unmarked(s) {
  return String(s ?? '').replace(/[«»]/g, '');
}

export function debounce(fn, ms) {
  let timer = 0;
  const wrapped = (...args) => {
    clearTimeout(timer);
    timer = setTimeout(() => fn(...args), ms);
  };
  wrapped.cancel = () => clearTimeout(timer);
  wrapped.flush = (...args) => {
    clearTimeout(timer);
    fn(...args);
  };
  return wrapped;
}

// --------------------------------------------------------------------------- classes

/**
 * Classes with a colour in Goodfire's explorer, and "unlabelled" (a community of a local release
 * without a label: drawn as a hollow dot); anything else is drawn as "other".
 */
const KNOWN_CLASSES = new Set(['lexical', 'calibration', 'formatting', 'grammar', 'subword', 'topic', 'retrieval', 'other', 'unlabelled']);

/** CSS value of a class colour (custom properties in styles.css, with dark-mode steps). */
export function classColor(classId) {
  const id = KNOWN_CLASSES.has(classId) ? classId : 'other';
  return `var(--c-${id})`;
}

/** A small badge: colour dot + class name (colour never carries the class alone). */
export function classBadge(classId, name, { tag = 'span', extra } = {}) {
  return h(tag, { class: ['cls', classId === 'unlabelled' ? 'cls-unlabelled' : null, extra].filter(Boolean).join(' '), style: { '--cls': classColor(classId) } },
    h('span', { class: 'cls-dot', 'aria-hidden': 'true' }),
    h('span', { class: 'cls-name' }, name || classId || '?'));
}

export function skeleton(lines = 3, cls = '') {
  const el = h('div', { class: `skeleton ${cls}`.trim(), 'aria-hidden': 'true' });
  for (let i = 0; i < lines; i++) el.appendChild(h('div', { class: 'sk-line', style: { width: `${[92, 78, 85, 60, 88, 70][i % 6]}%` } }));
  return el;
}
