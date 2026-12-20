// A small DOM for Node: enough of a browser for the page's own modules (js/ui.js, js/community.js, js/mirror.js,
// js/search.js and what they import) to run their code as they do in a frame of a notebook, with everything the
// browser would say set by the checks instead: where each box is (getBoundingClientRect), which part of the frame
// the window shows (IntersectionObserver), whether the page has the focus or is hidden, what window.open and
// window.print do, what the server answers (fetch) and what time it is (setTimeout, requestAnimationFrame and
// performance.now run on a clock the checks move).
// It is not a browser: no CSS, no layout.  A box the checks did not place has no size, except the messages of
// ui.js, whose size the checks set (sizeOf) and whose place follows from the left and top that ui.js gives them.
// Used by tests/web_ui_dom.mjs; not a check of its own.

const HTML_NS = 'http://www.w3.org/1999/xhtml';
const VOID = () => {};

/** What the page's code threw in a listener, a timer or an observer (a browser reports it and goes on). */
const errors = [];
function report(err) {
  errors.push(String((err && err.stack) || err).split('\n').slice(0, 2).join(' '));
}

/** A rectangle as getBoundingClientRect gives it. */
export function rect(left, top, width, height) {
  return { left, top, width, height, right: left + width, bottom: top + height, x: left, y: top };
}

const px = (v) => {
  const n = Number.parseFloat(String(v ?? ''));
  return Number.isFinite(n) ? n : 0;
};

// ------------------------------------------------------------------------------------------------ selectors
// Selector lists of compound selectors (tag, *, #id, .class, [attr], [attr="v"], :not(...), :popover-open,
// :scope) joined by descendant (space) or child (>) combinators: what the page's modules ask.

function parseSelectorList(text) {
  const list = [];
  let depth = 0;
  let quote = '';
  let start = 0;
  for (let i = 0; i < text.length; i += 1) {
    const c = text[i];
    if (quote) {
      if (c === quote) quote = '';
    } else if (c === '"' || c === "'") quote = c;
    else if (c === '(' || c === '[') depth += 1;
    else if (c === ')' || c === ']') depth -= 1;
    else if (c === ',' && depth === 0) {
      list.push(text.slice(start, i));
      start = i + 1;
    }
  }
  list.push(text.slice(start));
  return list.map((s) => parseComplex(s.trim()));
}

function parseComplex(text) {
  // -> [{ compound, combinator }] from left to right; combinator joins it to the one before
  const parts = [];
  let i = 0;
  let combinator = null;
  while (i < text.length) {
    if (text[i] === ' ' || text[i] === '>') {
      let sawChild = false;
      while (i < text.length && (text[i] === ' ' || text[i] === '>')) {
        if (text[i] === '>') sawChild = true;
        i += 1;
      }
      combinator = sawChild ? '>' : ' ';
      continue;
    }
    const [compound, next] = parseCompound(text, i);
    parts.push({ compound, combinator: parts.length ? combinator || ' ' : null });
    combinator = null;
    i = next;
  }
  return parts;
}

function parseCompound(text, i) {
  const tests = [];
  while (i < text.length && text[i] !== ' ' && text[i] !== '>') {
    const c = text[i];
    if (c === '#' || c === '.') {
      const m = /^[\w-]+/.exec(text.slice(i + 1));
      if (!m) throw new Error(`selector: ${text}`);
      tests.push(c === '#' ? { id: m[0] } : { cls: m[0] });
      i += 1 + m[0].length;
    } else if (c === '[') {
      const end = text.indexOf(']', i);
      const m = /^\s*([\w-]+)\s*(?:([~|^$*]?=)\s*(?:"([^"]*)"|'([^']*)'|([^\]\s]*)))?\s*$/.exec(text.slice(i + 1, end));
      if (!m) throw new Error(`selector: ${text}`);
      tests.push({ attr: m[1].toLowerCase(), op: m[2] || null, value: m[3] ?? m[4] ?? m[5] ?? null });
      i = end + 1;
    } else if (c === ':') {
      const m = /^:([\w-]+)/.exec(text.slice(i));
      const name = m[1];
      i += m[0].length;
      if (text[i] === '(') {
        let depth = 1;
        let j = i + 1;
        while (j < text.length && depth) {
          if (text[j] === '(') depth += 1;
          if (text[j] === ')') depth -= 1;
          j += 1;
        }
        const inner = text.slice(i + 1, j - 1);
        if (name !== 'not') throw new Error(`selector: :${name}() is not known here`);
        tests.push({ not: parseSelectorList(inner) });
        i = j;
      } else if (name === 'popover-open' || name === 'scope') tests.push({ pseudo: name });
      else throw new Error(`selector: :${name} is not known here`);
    } else if (c === '*') i += 1;
    else {
      const m = /^[\w-]+/.exec(text.slice(i));
      if (!m) throw new Error(`selector: ${text}`);
      tests.push({ tag: m[0].toLowerCase() });
      i += m[0].length;
    }
  }
  return [tests, i];
}

function matchesCompound(el, tests, scope) {
  for (const t of tests) {
    if (t.tag && el.localName !== t.tag) return false;
    if (t.id && el.getAttribute('id') !== t.id) return false;
    if (t.cls && !el.classList.contains(t.cls)) return false;
    if (t.attr) {
      const v = el.getAttribute(t.attr);
      if (v == null) return false;
      if (t.op === '=' && v !== t.value) return false;
      if (t.op === '~=' && !v.split(/\s+/).includes(t.value)) return false;
      if (t.op && t.op !== '=' && t.op !== '~=') throw new Error(`selector: [${t.attr}${t.op}] is not known here`);
    }
    if (t.not && t.not.some((complex) => matchesComplex(el, complex, scope))) return false;
    if (t.pseudo === 'popover-open' && !el.__popoverOpen) return false;
    if (t.pseudo === 'scope' && el !== scope) return false;
  }
  return true;
}

function matchesComplex(el, parts, scope, k = parts.length - 1) {
  if (!matchesCompound(el, parts[k].compound, scope)) return false;
  if (k === 0) return true;
  const comb = parts[k].combinator;
  if (comb === '>') return !!el.parentElement && matchesComplex(el.parentElement, parts, scope, k - 1);
  for (let p = el.parentElement; p; p = p.parentElement) if (matchesComplex(p, parts, scope, k - 1)) return true;
  return false;
}

const selectorCache = new Map();
function compiled(selector) {
  let list = selectorCache.get(selector);
  if (!list) selectorCache.set(selector, (list = parseSelectorList(selector)));
  return list;
}

// ------------------------------------------------------------------------------------------------ events

export class DomEvent {
  constructor(type, init = {}) {
    Object.assign(this, { bubbles: false, cancelable: true, button: 0, key: '', shiftKey: false, ctrlKey: false, metaKey: false, altKey: false }, init);
    this.type = type;
    this.defaultPrevented = false;
    this.target = null;
    this.currentTarget = null;
    this.__stop = false;
    this.__stopNow = false;
  }

  preventDefault() {
    if (this.cancelable) this.defaultPrevented = true;
  }

  stopPropagation() {
    this.__stop = true;
  }

  stopImmediatePropagation() {
    this.__stop = true;
    this.__stopNow = true;
  }
}

class Listeners {
  constructor() {
    this.__listeners = [];
  }

  addEventListener(type, fn, options) {
    if (typeof fn !== 'function') return;
    const capture = typeof options === 'boolean' ? options : !!(options && options.capture);
    if (this.__listeners.some((l) => l.type === type && l.fn === fn && l.capture === capture)) return;
    this.__listeners.push({ type, fn, capture, once: !!(options && options.once) });
  }

  removeEventListener(type, fn, options) {
    const capture = typeof options === 'boolean' ? options : !!(options && options.capture);
    this.__listeners = this.__listeners.filter((l) => !(l.type === type && l.fn === fn && l.capture === capture));
  }

  __fire(ev, phase) {
    for (const l of [...this.__listeners]) {
      if (l.type !== ev.type) continue;
      if (phase === 'capture' && !l.capture) continue;
      if (phase === 'bubble' && l.capture) continue;
      if (l.once) this.removeEventListener(l.type, l.fn, l.capture);
      ev.currentTarget = this;
      try {
        l.fn.call(this, ev);
      } catch (err) {
        report(err);
      }
      if (ev.__stopNow) return;
    }
  }

  dispatchEvent(ev) {
    ev.target = this;
    const path = [];
    for (let n = this.parentNode; n; n = n.parentNode) path.push(n);
    if (this.ownerDocument && path.includes(this.ownerDocument) && this.ownerDocument.defaultView) path.push(this.ownerDocument.defaultView);
    for (const n of [...path].reverse()) {
      n.__fire(ev, 'capture');
      if (ev.__stop) return !ev.defaultPrevented;
    }
    this.__fire(ev, 'target');
    if (ev.bubbles) {
      for (const n of path) {
        if (ev.__stop) break;
        n.__fire(ev, 'bubble');
      }
    }
    return !ev.defaultPrevented;
  }
}

// ------------------------------------------------------------------------------------------------ nodes

export class Node extends Listeners {
  constructor(doc) {
    super();
    this.ownerDocument = doc;
    this.parentNode = null;
    this.childNodes = [];
  }

  get parentElement() {
    return this.parentNode instanceof Element ? this.parentNode : null;
  }

  get firstChild() {
    return this.childNodes[0] || null;
  }

  get lastChild() {
    return this.childNodes[this.childNodes.length - 1] || null;
  }

  get nextSibling() {
    const p = this.parentNode;
    return p ? p.childNodes[p.childNodes.indexOf(this) + 1] || null : null;
  }

  get previousSibling() {
    const p = this.parentNode;
    return p ? p.childNodes[p.childNodes.indexOf(this) - 1] || null : null;
  }

  get isConnected() {
    let n = this;
    while (n.parentNode) n = n.parentNode;
    return n === this.ownerDocument;
  }

  get textContent() {
    return this.childNodes.map((c) => c.textContent).join('');
  }

  set textContent(value) {
    for (const c of [...this.childNodes]) this.removeChild(c);
    const text = String(value ?? '');
    if (text) this.appendChild(this.ownerDocument.createTextNode(text));
  }

  get children() {
    return this.childNodes.filter((c) => c instanceof Element);
  }

  get firstElementChild() {
    return this.children[0] || null;
  }

  contains(other) {
    for (let n = other; n; n = n.parentNode) if (n === this) return true;
    return false;
  }

  appendChild(child) {
    return this.insertBefore(child, null);
  }

  insertBefore(child, ref) {
    if (child instanceof DocumentFragment) {
      for (const c of [...child.childNodes]) this.insertBefore(c, ref);
      return child;
    }
    if (child.contains(this)) throw new Error('HierarchyRequestError: a node cannot go into itself');
    if (ref && ref.parentNode !== this) throw new Error('NotFoundError: the node to insert before is not a child');
    if (child.parentNode) child.parentNode.removeChild(child);
    const at = ref ? this.childNodes.indexOf(ref) : this.childNodes.length;
    this.childNodes.splice(at, 0, child);
    child.parentNode = this;
    this.ownerDocument?.__mutated(this);
    return child;
  }

  removeChild(child) {
    const i = this.childNodes.indexOf(child);
    if (i < 0) throw new Error('NotFoundError: not a child');
    this.childNodes.splice(i, 1);
    child.parentNode = null;
    const doc = this.ownerDocument;
    if (doc) {
      // what a browser does with a removed subtree: an open popover in it closes, the focus in it goes to the page
      for (const el of [child, ...descendants(child)]) if (el instanceof Element) el.__popoverOpen = false;
      if (doc.__active && child.contains(doc.__active)) doc.__active = null;
      doc.__mutated(this);
    }
    return child;
  }

  remove() {
    this.parentNode?.removeChild(this);
  }

  append(...nodes) {
    for (const n of nodes) this.appendChild(typeof n === 'string' ? this.ownerDocument.createTextNode(n) : n);
  }

  prepend(...nodes) {
    const first = this.firstChild;
    for (const n of nodes) this.insertBefore(typeof n === 'string' ? this.ownerDocument.createTextNode(n) : n, first);
  }

  after(...nodes) {
    const parent = this.parentNode;
    if (!parent) return;
    const next = this.nextSibling;
    for (const n of nodes) parent.insertBefore(typeof n === 'string' ? this.ownerDocument.createTextNode(n) : n, next);
  }

  before(...nodes) {
    const parent = this.parentNode;
    if (!parent) return;
    for (const n of nodes) parent.insertBefore(typeof n === 'string' ? this.ownerDocument.createTextNode(n) : n, this);
  }
}

function* descendants(node) {
  for (const c of node.childNodes) {
    yield c;
    yield* descendants(c);
  }
}

export class Text extends Node {
  constructor(doc, data) {
    super(doc);
    this.data = String(data);
  }

  get textContent() {
    return this.data;
  }

  set textContent(v) {
    this.data = String(v ?? '');
  }
}

export class DocumentFragment extends Node {}

class ClassList {
  constructor(el) {
    this.el = el;
  }

  get list() {
    return (this.el.getAttribute('class') || '').split(/\s+/).filter(Boolean);
  }

  contains(c) {
    return this.list.includes(c);
  }

  add(...cs) {
    const l = this.list;
    for (const c of cs) if (!l.includes(c)) l.push(c);
    this.el.setAttribute('class', l.join(' '));
  }

  remove(...cs) {
    this.el.setAttribute('class', this.list.filter((c) => !cs.includes(c)).join(' '));
  }

  toggle(c, force) {
    const on = force === undefined ? !this.contains(c) : !!force;
    if (on) this.add(c);
    else this.remove(c);
    return on;
  }
}

function styleOf() {
  const props = {};
  return new Proxy(props, {
    get(target, key) {
      if (key === 'setProperty') return (k, v) => { target[k] = String(v); };
      if (key === 'getPropertyValue') return (k) => target[k] ?? '';
      if (key === 'removeProperty') return (k) => { delete target[k]; };
      if (key === 'cssText') return Object.entries(target).map(([k, v]) => `${k}: ${v}`).join('; ');
      return target[key] ?? '';
    },
    set(target, key, value) {
      if (key === 'cssText') {
        for (const k of Object.keys(target)) delete target[k];
        for (const part of String(value).split(';')) {
          const [k, ...v] = part.split(':');
          if (k && k.trim()) target[k.trim()] = v.join(':').trim();
        }
      } else target[key] = String(value);
      return true;
    },
  });
}

const DEFAULT_FOCUSABLE = new Set(['button', 'input', 'select', 'textarea', 'summary', 'iframe']);

export class Element extends Node {
  constructor(doc, localName, namespaceURI) {
    super(doc);
    this.localName = localName;
    this.namespaceURI = namespaceURI;
    this.__attrs = new Map();
    this.__popoverOpen = false;
    this.style = styleOf();
    this.classList = new ClassList(this);
    const el = this;
    this.dataset = new Proxy({}, {
      get: (_, key) => (typeof key === 'string' ? el.getAttribute(`data-${key.replace(/[A-Z]/g, (c) => `-${c.toLowerCase()}`)}`) ?? undefined : undefined),
      set: (_, key, value) => {
        el.setAttribute(`data-${String(key).replace(/[A-Z]/g, (c) => `-${c.toLowerCase()}`)}`, value);
        return true;
      },
    });
    this.value = '';
    this.checked = false;
  }

  get tagName() {
    return this.namespaceURI === HTML_NS ? this.localName.toUpperCase() : this.localName;
  }

  getAttribute(name) {
    const v = this.__attrs.get(String(name).toLowerCase());
    return v === undefined ? null : v;
  }

  setAttribute(name, value) {
    const key = String(name).toLowerCase();
    this.__attrs.set(key, String(value));
    if (key === 'value' && 'value' in this) this.value = String(value);
  }

  removeAttribute(name) {
    this.__attrs.delete(String(name).toLowerCase());
  }

  hasAttribute(name) {
    return this.__attrs.has(String(name).toLowerCase());
  }

  get id() {
    return this.getAttribute('id') || '';
  }

  set id(v) {
    this.setAttribute('id', v);
  }

  get className() {
    return this.getAttribute('class') || '';
  }

  set className(v) {
    this.setAttribute('class', v);
  }

  get hidden() {
    return this.hasAttribute('hidden');
  }

  set hidden(v) {
    if (v) this.setAttribute('hidden', '');
    else this.removeAttribute('hidden');
  }

  get disabled() {
    return this.hasAttribute('disabled');
  }

  set disabled(v) {
    if (v) this.setAttribute('disabled', '');
    else this.removeAttribute('disabled');
  }

  get open() {
    return this.hasAttribute('open');
  }

  get title() {
    return this.getAttribute('title') || '';
  }

  set title(v) {
    this.setAttribute('title', v);
  }

  /** The options of a <select>. */
  get options() {
    return this.querySelectorAll('option');
  }

  get href() {
    const v = this.getAttribute('href');
    return v == null ? '' : new URL(v, this.ownerDocument.defaultView.location.href).href;
  }

  get tabIndex() {
    const v = this.getAttribute('tabindex');
    if (v != null && /^-?\d+$/.test(v.trim())) return Number(v);
    if (DEFAULT_FOCUSABLE.has(this.localName) || (this.localName === 'a' && this.hasAttribute('href'))) return 0;
    return -1;
  }

  set tabIndex(v) {
    this.setAttribute('tabindex', String(v));
  }

  get isContentEditable() {
    return false;
  }

  /** Whether the element can take the focus at all (a click or focus() does it; Tab only where tabIndex >= 0). */
  get __focusable() {
    if (this.hasAttribute('tabindex')) return true;
    return DEFAULT_FOCUSABLE.has(this.localName) || (this.localName === 'a' && this.hasAttribute('href'));
  }

  matches(selector) {
    return compiled(selector).some((complex) => matchesComplex(this, complex, this));
  }

  closest(selector) {
    for (let el = this; el; el = el.parentElement) if (el.matches(selector)) return el;
    return null;
  }

  querySelectorAll(selector) {
    const list = compiled(selector);
    return [...descendants(this)].filter((n) => n instanceof Element && list.some((complex) => matchesComplex(n, complex, this)));
  }

  querySelector(selector) {
    return this.querySelectorAll(selector)[0] || null;
  }

  getBoundingClientRect() {
    return this.ownerDocument.__env.rectOf(this);
  }

  get offsetWidth() {
    return this.getBoundingClientRect().width;
  }

  get offsetHeight() {
    return this.getBoundingClientRect().height;
  }

  scrollIntoView(options) {
    this.ownerDocument.__env.scrolls.push({ el: this, options });
  }

  focus(options) {
    const doc = this.ownerDocument;
    if (!this.isConnected || !this.__focusable || this.disabled || !doc.__env.rendered(this) || doc.__env.inert(this)) return;
    const before = doc.__active;
    if (before === this) return;
    doc.__env.focusLog.push({ el: this, options: options ?? null });
    doc.__active = this;
    if (before) {
      before.dispatchEvent(new DomEvent('blur', { relatedTarget: this }));
      before.dispatchEvent(new DomEvent('focusout', { bubbles: true, relatedTarget: this }));
    }
    this.dispatchEvent(new DomEvent('focus', { relatedTarget: before }));
    this.dispatchEvent(new DomEvent('focusin', { bubbles: true, relatedTarget: before }));
  }

  blur() {
    if (this.ownerDocument.__active === this) this.ownerDocument.__active = null;
  }

  select() {
    this.__selected = true;
  }

  click() {
    if (this.disabled) return;
    this.dispatchEvent(new DomEvent('click', { bubbles: true, button: 0 }));
  }

  // <dialog>
  showModal() {
    this.setAttribute('open', '');
    this.ownerDocument.__env.modals.push(this);
  }

  close() {
    if (!this.hasAttribute('open')) return;
    this.removeAttribute('open');
    const modals = this.ownerDocument.__env.modals;
    if (modals.includes(this)) modals.splice(modals.indexOf(this), 1);
    this.dispatchEvent(new DomEvent('close'));
  }

  // popovers
  get popover() {
    return this.getAttribute('popover');
  }

  set popover(v) {
    if (v == null) this.removeAttribute('popover');
    else this.setAttribute('popover', v);
  }
}

export class HTMLElement extends Element {
  showPopover() {
    if (!this.hasAttribute('popover')) throw new Error('NotSupportedError: not a popover');
    if (!this.isConnected) throw new Error('InvalidStateError: a popover must be in the document');
    this.__popoverOpen = true;
    this.ownerDocument.__env.topLayer.push(this);
  }

  hidePopover() {
    this.__popoverOpen = false;
  }
}

export class HTMLAnchorElement extends HTMLElement {}
export class SVGElement extends Element {}

export class Document extends Node {
  constructor(env) {
    super(null);
    this.ownerDocument = this;
    this.__env = env;
    this.__active = null;
    this.documentElement = this.createElement('html');
    this.appendChild(this.documentElement);
    this.head = this.createElement('head');
    this.body = this.createElement('body');
    this.documentElement.append(this.head, this.body);
    this.title = '';
  }

  get isConnected() {
    return true;
  }

  createElement(tag) {
    const name = String(tag).toLowerCase();
    const El = name === 'a' ? HTMLAnchorElement : HTMLElement;
    return new El(this, name, HTML_NS);
  }

  createElementNS(ns, tag) {
    return ns === HTML_NS ? this.createElement(tag) : new SVGElement(this, String(tag), ns);
  }

  createTextNode(text) {
    return new Text(this, text);
  }

  createDocumentFragment() {
    return new DocumentFragment(this);
  }

  getElementById(id) {
    for (const n of descendants(this)) if (n instanceof Element && n.getAttribute('id') === id) return n;
    return null;
  }

  querySelectorAll(selector) {
    return this.documentElement.matches(selector)
      ? [this.documentElement, ...this.documentElement.querySelectorAll(selector)]
      : this.documentElement.querySelectorAll(selector);
  }

  querySelector(selector) {
    return this.querySelectorAll(selector)[0] || null;
  }

  get activeElement() {
    const a = this.__active;
    return a && a.isConnected ? a : this.body;
  }

  hasFocus() {
    return this.__env.hasFocus;
  }

  get hidden() {
    return this.__env.hidden;
  }

  get visibilityState() {
    return this.__env.hidden ? 'hidden' : 'visible';
  }

  execCommand() {
    return false;
  }

  __mutated(target) {
    this.__env.mutated(target);
  }
}

class StubResponse {
  constructor(status, body, headers = {}) {
    this.status = status;
    this.ok = status >= 200 && status < 300;
    this.statusText = String(status);
    this.__body = typeof body === 'string' ? body : JSON.stringify(body ?? null);
    const hd = new Map(Object.entries(headers).map(([k, v]) => [k.toLowerCase(), String(v)]));
    this.headers = { get: (k) => hd.get(String(k).toLowerCase()) ?? null };
  }

  async json() {
    return JSON.parse(this.__body);
  }

  async text() {
    return this.__body;
  }

  async blob() {
    return new Blob([this.__body], { type: 'text/plain' });
  }
}

/** An answer of the server for `env.answer` (a JSON body by default). */
export function answer(status, body, headers) {
  return new StubResponse(status, body, headers);
}

// ------------------------------------------------------------------------------------------------ the browser

/**
 * Put a browser into this process's globals (window, document, timers, fetch...) and return what the checks steer
 * it with.  `view`: { width, height } of the page's view (the frame's, in a frame); `framed`: whether the page is
 * shown in a frame.
 */
export function installDom({ view = { width: 1240, height: 900 }, framed = true, href = 'http://127.0.0.1:8000/' } = {}) {
  // env.framed: whether the page is shown in a frame (switchable)
  const realSetImmediate = globalThis.setImmediate;
  process.on('unhandledRejection', report);
  const timers = new Map();
  let clock = 1000;
  let seq = 0;
  const env = {
    view: { ...view },
    framed,
    errors,
    hasFocus: true,
    hidden: false,
    /** What the window shows of the page's view: { top, bottom }, null (none), or 'silent' (no answer at all). */
    seen: { top: 0, bottom: view.height },
    ioDelay: 16,
    popovers: true,
    scrolls: [],
    focusLog: [],
    opened: [],
    printed: 0,
    modals: [],
    topLayer: [],
    requests: [],
    /** (url, init) -> answer(...) or a promise of one; throws for a network error. */
    answer: () => answer(404, { detail: 'nothing here' }),
    /** What window.open does: (url, target) -> a window or null. */
    open: () => null,
    /** What window.print does (called with nothing). */
    print: VOID,
    activation: true,
    sizes: new Map(),
    placed: new Map(),
    /** The size of an element nobody placed: the messages of ui.js (by class), nothing else. */
    sizeOf(el) {
      if (env.sizes.has(el)) return env.sizes.get(el);
      if (el.classList.contains('toast-sticky')) return { width: 320, height: 96 };
      if (el.classList.contains('toast')) return { width: 260, height: 40 };
      return null;
    },
    /** Give `el` a box (view coordinates). */
    place(el, r) {
      env.placed.set(el, rect(r.left ?? 0, r.top ?? 0, r.width ?? 100, r.height ?? 30));
      return el;
    },
    rendered(el) {
      for (let n = el; n instanceof Element; n = n.parentElement) {
        if (n.hidden) return false;
        if (n.hasAttribute('popover') && !n.__popoverOpen) return false;
        if (n.localName === 'dialog' && !n.open) return false;
      }
      return el.isConnected;
    },
    /** Whether a modal dialog makes `el` inert (it is outside the topmost one). */
    inert(el) {
      const top = env.modals[env.modals.length - 1];
      return !!top && !top.contains(el);
    },
    rectOf(el) {
      if (!el.isConnected || !env.rendered(el)) return rect(0, 0, 0, 0);
      if (env.placed.has(el)) return env.placed.get(el);
      if (el.localName === 'dialog') return rect((env.view.width - 640) / 2, 120, 640, 480);
      const size = env.sizeOf(el);
      if (!size) return rect(0, 0, 0, 0);
      const host = el.parentElement;
      // in the corner of the window: a message in the host of the toasts that ui.js did not place
      if (host && host.id === 'toasts' && !el.classList.contains('toast-near') && !el.style.top) {
        return rect(env.view.width - 16 - size.width, env.view.height - 16 - size.height, size.width, size.height);
      }
      // left and top count from the box that holds it: the page (or the window) for a popover, a message of the
      // host of the toasts (position: fixed) and one at the end of the page; an open dialog for one in a dialog
      let origin = { left: 0, top: 0 };
      if (!el.__popoverOpen && !(host && host.id === 'toasts')) {
        const dialog = el.parentElement && el.parentElement.closest('dialog');
        if (dialog) origin = env.rectOf(dialog);
      }
      return rect(origin.left + px(el.style.left), origin.top + px(el.style.top), size.width, size.height);
    },
    // ---- time
    now: () => clock,
    async settle() {
      for (let i = 0; i < 6; i += 1) await new Promise((resolve) => realSetImmediate(resolve));
    },
    /** Move the clock on by `ms`, running every timer that is due, in order, and what they set going. */
    async advance(ms = 0) {
      const end = clock + ms;
      await env.settle();
      for (;;) {
        let next = null;
        for (const t of timers.values()) if (t.at <= end && (!next || t.at < next.at || (t.at === next.at && t.seq < next.seq))) next = t;
        if (!next) break;
        clock = next.at;
        timers.delete(next.id);
        if (next.every) timers.set(next.id, { ...next, at: clock + next.every, seq: ++seq });
        try {
          next.fn(...next.args);
        } catch (err) {
          report(err);
        }
        await env.settle();
      }
      clock = end;
      await env.settle();
    },
    // ---- the window around the page
    setHidden(hidden) {
      env.hidden = hidden;
      doc.dispatchEvent(new DomEvent('visibilitychange'));
      if (!hidden) for (const io of [...observers]) io.__schedule();
    },
    /** The focus leaves the page (a tab in front, the notebook around the frame). */
    blur() {
      env.hasFocus = false;
      win.__fire(new DomEvent('blur'), 'target');
    },
    mutated(target) {
      for (const mo of mutationObservers) mo.__notice(target);
    },
    /** Elements in the order Tab goes through them: shown, not inert, not disabled, tabIndex 0 or more. */
    tabOrder() {
      return [...descendants(doc)].filter((n) => n instanceof Element && n.tabIndex >= 0 && n.__focusable && !n.disabled
        && env.rendered(n) && !env.inert(n));
    },
    /** Where `presses` presses of Tab from `from` go. */
    tabFrom(from, presses = 1) {
      const all = [...descendants(doc)];
      const order = env.tabOrder();
      let i = all.indexOf(from);
      let k = 0;
      let at = null;
      for (const el of order) {
        if (all.indexOf(el) <= i) continue;
        at = el;
        k += 1;
        if (k === presses) return at;
      }
      return null;
    },
    /** How many presses of Tab from `from` reach an element in `box` (Infinity: none). */
    tabsTo(from, box) {
      const all = [...descendants(doc)];
      const i = all.indexOf(from);
      let k = 0;
      for (const el of env.tabOrder()) {
        if (all.indexOf(el) <= i) continue;
        k += 1;
        if (box.contains(el)) return k;
      }
      return Infinity;
    },
    key(target, key, init = {}) {
      const ev = new DomEvent('keydown', { bubbles: true, key, ...init });
      target.dispatchEvent(ev);
      return ev;
    },
  };

  // ---- timers on the clock of the checks
  const setTimeoutStub = (fn, ms = 0, ...args) => {
    const id = ++seq;
    timers.set(id, { id, at: clock + Math.max(0, Number(ms) || 0), fn: typeof fn === 'function' ? fn : VOID, args, seq: id });
    return id;
  };
  const setIntervalStub = (fn, ms = 0, ...args) => {
    const id = setTimeoutStub(fn, ms, ...args);
    timers.get(id).every = Math.max(1, Number(ms) || 0);
    return id;
  };
  const clear = (id) => {
    timers.delete(id);
  };

  // ---- IntersectionObserver: the part of the probe in sight, as env.seen says, when the page is next drawn
  const observers = new Set();
  class IntersectionObserverStub {
    constructor(callback) {
      this.callback = callback;
      this.targets = [];
      this.pending = false;
      observers.add(this);
    }

    observe(target) {
      this.targets.push(target);
      this.__schedule();
    }

    unobserve(target) {
      this.targets = this.targets.filter((t) => t !== target);
    }

    disconnect() {
      this.targets = [];
      observers.delete(this);
    }

    takeRecords() {
      return [];
    }

    __schedule() {
      if (this.pending || env.hidden || env.seen === 'silent' || !this.targets.length) return;
      this.pending = true;
      setTimeoutStub(() => {
        this.pending = false;
        if (!observers.has(this) || env.hidden || env.seen === 'silent' || !this.targets.length) return;
        const s = env.seen;
        const entries = this.targets.map((target) => ({
          target,
          isIntersecting: !!s,
          intersectionRect: s ? rect(0, s.top, env.view.width, s.bottom - s.top) : rect(0, 0, 0, 0),
        }));
        this.callback(entries, this);
      }, env.ioDelay);
    }
  }

  // ---- MutationObserver: once for every batch of changes in the children of `target` or below it
  const mutationObservers = new Set();
  class MutationObserverStub {
    constructor(callback) {
      this.callback = callback;
      this.records = [];
    }

    observe(target, options = {}) {
      this.target = target;
      this.subtree = !!options.subtree;
      mutationObservers.add(this);
    }

    disconnect() {
      mutationObservers.delete(this);
      this.records = [];
    }

    takeRecords() {
      const r = this.records;
      this.records = [];
      return r;
    }

    __notice(target) {
      if (target !== this.target && !(this.subtree && this.target.contains(target))) return;
      this.records.push({ type: 'childList', target });
      if (this.records.length > 1) return;
      queueMicrotask(() => {
        if (!mutationObservers.has(this) || !this.records.length) return;
        try {
          this.callback(this.takeRecords(), this);
        } catch (err) {
          report(err);
        }
      });
    }
  }

  // ---- window, document, location, navigator
  const doc = new Document(env);
  const location = new URL(href);
  const win = new Listeners();
  Object.assign(win, {
    document: doc,
    location,
    get innerHeight() {
      return env.view.height;
    },
    get innerWidth() {
      return env.view.width;
    },
    scrollX: 0,
    scrollY: 0,
    open: (url, target) => {
      env.opened.push({ url: String(url), target });
      return env.open(String(url), target);
    },
    print: () => {
      env.printed += 1;
      env.print();
    },
    matchMedia: () => ({ matches: false, addEventListener: VOID, removeEventListener: VOID }),
  });
  const parent = { location: {} }; // the page around the frame (another site's: nothing of it is readable)
  Object.defineProperty(win, 'top', { get: () => (env.framed ? parent : win) });
  win.self = win;
  doc.defaultView = win;
  Object.defineProperty(doc.documentElement, 'clientWidth', { get: () => env.view.width });
  Object.defineProperty(doc.documentElement, 'clientHeight', { get: () => env.view.height });

  const stored = new Map();
  const storage = {
    getItem: (key) => stored.get(key) ?? null,
    setItem: (key, value) => stored.set(key, String(value)),
    removeItem: (key) => stored.delete(key),
  };
  const navigatorStub = {
    language: 'en-US',
    get userActivation() {
      return { isActive: env.activation, hasBeenActive: true };
    },
    clipboard: {
      writeText: async (text) => {
        if (env.clipboardFails) throw new Error(env.clipboardFails);
        env.clipboard = text;
      },
    },
  };
  let objectUrls = 0;
  URL.createObjectURL = () => `blob:${location.origin}/doc-${++objectUrls}`;
  URL.revokeObjectURL = VOID;

  const globals = {
    window: win,
    document: doc,
    location,
    navigator: navigatorStub,
    localStorage: storage,
    sessionStorage: storage,
    performance: { now: () => clock },
    setTimeout: setTimeoutStub,
    clearTimeout: clear,
    setInterval: setIntervalStub,
    clearInterval: clear,
    // the next frame the browser draws: 16 ms on the clock of the checks
    requestAnimationFrame: (fn) => setTimeoutStub(() => fn(clock), 16),
    cancelAnimationFrame: clear,
    IntersectionObserver: IntersectionObserverStub,
    MutationObserver: MutationObserverStub,
    Node,
    Element,
    HTMLElement,
    HTMLAnchorElement,
    SVGElement,
    Text,
    DocumentFragment,
    Event: DomEvent,
    fetch: async (url, init = {}) => {
      env.requests.push({ url: String(url), method: init.method || 'GET', body: init.body ?? null, at: clock });
      return env.answer(String(url), init);
    },
  };
  for (const [name, value] of Object.entries(globals)) {
    Object.defineProperty(globalThis, name, { value, configurable: true, writable: true });
  }
  env.document = doc;
  env.window = win;
  return env;
}
