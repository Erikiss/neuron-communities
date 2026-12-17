// API reference page (/docs): lists every operation of this server's OpenAPI description
// (openapi.json) by topic, and lets the reader try the GET operations.
//
// Every address is relative to the page (openapi.json, api/v1/...), so the page also works
// behind a path prefix, and every request stays on this server.  Texts from the description
// and from answers are set with textContent on elements made with createElement (never as
// HTML): descriptions are shown as plain text, and answers - which carry community labels
// and prompt texts, untrusted material - stay text.

const KEY_STORAGE = 'nc.apiKey'; // the key the search page keeps as well (js/api.js)
const READ_AT_MOST = 512 * 1024; // an answer is read up to this many bytes ...
const SHOW_AT_MOST = 20000; // ... and shown up to this many characters
const METHODS = ['get', 'post', 'put', 'patch', 'delete'];

let spec = null;
let memoryKey = ''; // when the browser keeps no storage (private mode), the key lives as long as the page

// ------------------------------------------------------------------ small helpers

/** An element with attributes and children; strings become text nodes, never HTML. */
function el(tag, attrs, ...children) {
  const node = document.createElement(tag);
  for (const [name, value] of Object.entries(attrs || {})) {
    if (value == null || value === false) continue;
    if (name === 'class') node.className = value;
    else if (name.startsWith('on') && typeof value === 'function') node.addEventListener(name.slice(2), value);
    else node.setAttribute(name, value === true ? '' : String(value));
  }
  for (const child of children.flat(Infinity)) {
    if (child == null || child === false || child === '') continue;
    node.append(child instanceof Node ? child : document.createTextNode(String(child)));
  }
  return node;
}

const unique = (items) => [...new Set(items)];

/** A text written in Markdown, readable as plain text: [label](address) -> label (address), `x` -> x. */
function plain(text) {
  return String(text || '')
    .replace(/\[([^\]]+)\]\(([^)\s]+)\)/g, '$1 ($2)')
    .replace(/`([^`]+)`/g, '$1');
}

/** A safe fragment id for an operation. */
function anchorOf(method, path, operationId) {
  const raw = operationId || `${method}-${path}`;
  return `op-${raw.replace(/[^A-Za-z0-9_-]+/g, '-')}`;
}

function readKey() {
  try {
    return localStorage.getItem(KEY_STORAGE) || '';
  } catch {
    return memoryKey;
  }
}

function writeKey(key) {
  memoryKey = key;
  try {
    if (key) localStorage.setItem(KEY_STORAGE, key);
    else localStorage.removeItem(KEY_STORAGE);
  } catch {
    /* no storage: the key is kept for this page only */
  }
}

// ------------------------------------------------------------------ schemas

function refName(ref) {
  const match = /([^/]+)$/.exec(String(ref || ''));
  return match ? decodeURIComponent(match[1]) : 'object';
}

/** The schema a $ref points to (local component references only). */
function deref(schema) {
  let current = schema;
  for (let i = 0; i < 20 && current && typeof current === 'object' && typeof current.$ref === 'string'; i += 1) {
    const match = /^#\/components\/schemas\/(.+)$/.exec(current.$ref);
    const target = match && spec && spec.components && spec.components.schemas
      ? spec.components.schemas[decodeURIComponent(match[1])]
      : null;
    if (!target) break;
    current = target;
  }
  return current && typeof current === 'object' ? current : {};
}

/** A short type name: string, integer | null, array of SearchQuery | string, ... */
function typeText(schema, depth = 0) {
  if (!schema || typeof schema !== 'object' || depth > 6) return 'any';
  if (typeof schema.$ref === 'string') return refName(schema.$ref);
  const alternatives = schema.anyOf || schema.oneOf;
  if (Array.isArray(alternatives)) return unique(alternatives.map((s) => typeText(s, depth + 1))).join(' | ');
  if (Array.isArray(schema.allOf)) return unique(schema.allOf.map((s) => typeText(s, depth + 1))).join(' & ');
  if (Array.isArray(schema.enum)) return schema.enum.map((v) => JSON.stringify(v)).join(' | ');
  if (Object.prototype.hasOwnProperty.call(schema, 'const')) return JSON.stringify(schema.const);
  if (schema.type === 'array') return `array of ${typeText(schema.items, depth + 1)}`;
  if (schema.type === 'object' && schema.additionalProperties && typeof schema.additionalProperties === 'object') {
    return `object of ${typeText(schema.additionalProperties, depth + 1)}`;
  }
  if (Array.isArray(schema.type)) return schema.type.join(' | ');
  return schema.type || (schema.properties ? 'object' : 'any');
}

/** Bounds and lengths a value must keep (from the schema and its alternatives). */
function limitsText(schema) {
  const out = [];
  const visit = (s, depth) => {
    if (!s || typeof s !== 'object' || depth > 4) return;
    for (const alternative of s.anyOf || s.oneOf || []) visit(alternative, depth + 1);
    if (s.minimum !== undefined) out.push(`≥ ${s.minimum}`);
    if (s.exclusiveMinimum !== undefined) out.push(`> ${s.exclusiveMinimum}`);
    if (s.maximum !== undefined) out.push(`≤ ${s.maximum}`);
    if (s.exclusiveMaximum !== undefined) out.push(`< ${s.exclusiveMaximum}`);
    if (s.minLength !== undefined) out.push(`at least ${s.minLength} characters`);
    if (s.maxLength !== undefined) out.push(`at most ${s.maxLength} characters`);
    if (s.minItems !== undefined) out.push(`at least ${s.minItems} items`);
    if (s.maxItems !== undefined) out.push(`at most ${s.maxItems} items`);
    if (s.pattern) out.push(`pattern ${s.pattern}`);
  };
  visit(schema, 0);
  return unique(out).join(', ');
}

function defaultText(schema) {
  if (!schema || typeof schema !== 'object' || !Object.prototype.hasOwnProperty.call(schema, 'default')) return '';
  return JSON.stringify(schema.default);
}

/** Names of the component schemas a schema refers to (directly, as alternatives, as list items). */
function referencedModels(schema, found = new Set(), depth = 0) {
  if (!schema || typeof schema !== 'object' || depth > 4) return found;
  if (typeof schema.$ref === 'string') {
    found.add(refName(schema.$ref));
    return found;
  }
  for (const part of [...(schema.anyOf || []), ...(schema.oneOf || []), ...(schema.allOf || [])]) {
    referencedModels(part, found, depth + 1);
  }
  if (schema.items) referencedModels(schema.items, found, depth + 1);
  if (schema.additionalProperties && typeof schema.additionalProperties === 'object') {
    referencedModels(schema.additionalProperties, found, depth + 1);
  }
  return found;
}

// ------------------------------------------------------------------ tables

/** A table of fields (a list in a narrow window, see docs.css); one wider than the page scrolls on its own. */
function fieldsTable(rows) {
  return el('div', { class: 'fields-scroll' }, el('table', { class: 'fields' },
    el('thead', null, el('tr', null,
      el('th', { scope: 'col' }, 'Name'),
      el('th', { scope: 'col' }, 'Type'),
      el('th', { scope: 'col' }, 'Default'),
      el('th', { scope: 'col' }, 'Limits'),
      el('th', { scope: 'col' }, 'Description'))),
    el('tbody', null, rows.map((row) => el('tr', null,
      el('td', null,
        el('span', { class: 'name' }, row.name),
        row.required ? el('span', { class: 'required' }, 'required') : null,
        row.where ? el('span', { class: 'where' }, row.where) : null),
      el('td', { class: 'type' }, row.type),
      el('td', { class: 'mono default' }, row.default),
      el('td', { class: 'limits' }, row.limits),
      el('td', { class: 'text' }, plain(row.description)))))));
}

function parameterRows(parameters) {
  return parameters.map((p) => {
    const schema = p.schema || {};
    return {
      name: p.name,
      required: Boolean(p.required),
      where: p.in === 'query' ? '' : `in ${p.in}`,
      type: typeText(schema),
      default: defaultText(schema),
      limits: limitsText(schema),
      description: p.description || schema.description || '',
    };
  });
}

/** The fields of an object schema as table rows. */
function propertyRows(schema) {
  const required = new Set(Array.isArray(schema.required) ? schema.required : []);
  return Object.entries(schema.properties || {}).map(([name, prop]) => ({
    name,
    required: required.has(name),
    where: '',
    type: typeText(prop),
    default: defaultText(prop),
    limits: limitsText(prop),
    description: (prop && prop.description) || '',
  }));
}

function modelDetails(name) {
  const schema = deref({ $ref: `#/components/schemas/${name}` });
  if (!schema.properties) return null;
  return el('details', { class: 'model' },
    el('summary', null, `Fields of ${name}`),
    schema.description ? el('p', { class: 'muted small' }, plain(schema.description)) : null,
    fieldsTable(propertyRows(schema)));
}

function bodySection(requestBody) {
  const content = (requestBody && requestBody.content) || {};
  const json = content['application/json'];
  if (!json || !json.schema) return null;
  const named = typeof json.schema.$ref === 'string' ? refName(json.schema.$ref) : '';
  const schema = deref(json.schema);
  const parts = [el('h4', null, `Request body (JSON${named ? `: ${named}` : ''})`)];
  if (schema.description) parts.push(el('p', { class: 'muted small' }, plain(schema.description)));
  if (schema.properties) {
    parts.push(fieldsTable(propertyRows(schema)));
    const nested = new Set();
    for (const prop of Object.values(schema.properties)) referencedModels(prop, nested);
    nested.delete(named);
    for (const name of nested) parts.push(modelDetails(name));
  } else {
    parts.push(el('p', null, typeText(json.schema)));
  }
  return parts;
}

function responsesSection(responses) {
  const items = Object.entries(responses || {}).map(([code, response]) => {
    const kinds = Object.entries((response && response.content) || {}).map(([type, media]) => (
      media && media.schema && Object.keys(media.schema).length ? `${type}: ${typeText(media.schema)}` : type
    ));
    return el('li', null,
      el('span', { class: `code ${String(code).startsWith('2') ? 'ok' : 'bad'}` }, code),
      plain((response && response.description) || ''),
      kinds.length ? el('span', { class: 'muted small' }, ` (${kinds.join('; ')})`) : null);
  });
  return [el('h4', null, 'Answers'), el('ul', { class: 'responses' }, items)];
}

// ------------------------------------------------------------------ trying a GET operation

/** The address of a request: relative to this page, so a path prefix in front of the server is kept. */
function requestUrl(path, pathValues, queryValues) {
  const missing = [];
  const filled = path.replace(/\{([^}]+)\}/g, (_, raw) => {
    const name = raw.split(':')[0];
    const value = pathValues.get(name) || '';
    if (!value) missing.push(name);
    return encodeURIComponent(value);
  });
  if (missing.length) throw new Error(`fill in ${missing.join(', ')}`);
  const url = new URL(filled.replace(/^\/+/, ''), document.baseURI);
  for (const [name, value] of queryValues) {
    if (value !== '') url.searchParams.append(name, value);
  }
  return url;
}

/** Read at most ``limit`` bytes of an answer; a longer answer is cut there (the rest is not read). */
async function readSome(response, limit) {
  if (!response.body || typeof response.body.getReader !== 'function') {
    return { text: await response.text(), cut: false };
  }
  const reader = response.body.getReader();
  const parts = [];
  let size = 0;
  let cut = false;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    parts.push(value);
    size += value.byteLength;
    if (size > limit) {
      cut = true;
      reader.cancel().catch(() => {});
      break;
    }
  }
  const all = new Uint8Array(Math.min(size, limit));
  let at = 0;
  for (const part of parts) {
    const take = Math.min(part.byteLength, all.length - at);
    all.set(part.subarray(0, take), at);
    at += take;
    if (at >= all.length) break;
  }
  return { text: new TextDecoder('utf-8').decode(all), cut };
}

function controlFor(param, id) {
  const schema = param.schema || {};
  const kinds = [schema, ...(schema.anyOf || []), ...(schema.oneOf || [])];
  const options = kinds.find((s) => Array.isArray(s.enum));
  const isBool = kinds.some((s) => s.type === 'boolean');
  if (isBool || options) {
    const values = isBool ? ['true', 'false'] : options.enum.map(String);
    const shownDefault = defaultText(schema);
    return el('select', { id, name: param.name },
      el('option', { value: '' }, shownDefault ? `(default: ${shownDefault})` : '(not set)'),
      values.map((v) => el('option', { value: v }, v)));
  }
  const shownDefault = defaultText(schema);
  return el('input', {
    id,
    name: param.name,
    type: 'text',
    spellcheck: 'false',
    autocomplete: 'off',
    required: param.in === 'path',
    placeholder: shownDefault ? `default: ${shownDefault}` : (param.in === 'path' ? 'required' : ''),
  });
}

function tryForm(anchor, path, parameters) {
  const usable = parameters.filter((p) => p.in === 'path' || p.in === 'query');
  const out = el('div', { class: 'try-answer', 'aria-live': 'polite' });
  const button = el('button', { type: 'submit' }, 'Send');
  const grid = el('div', { class: 'try-grid' }, usable.map((p, i) => {
    const id = `${anchor}-p${i}`;
    return [el('label', { for: id }, p.required ? `${p.name} *` : p.name), controlFor(p, id)];
  }));
  const form = el('form', { class: 'try', novalidate: true },
    el('h4', null, 'Try it'),
    usable.length ? grid : el('p', { class: 'muted small' }, 'No parameters.'),
    el('div', { class: 'try-actions' }, button,
      el('span', { class: 'muted small' }, 'Empty fields are left out (the server uses its default).')),
    out);
  form.addEventListener('submit', (event) => {
    event.preventDefault();
    const pathValues = new Map();
    const queryValues = [];
    for (const p of usable) {
      const control = form.elements.namedItem(p.name);
      const value = control && 'value' in control ? control.value.trim() : '';
      if (p.in === 'path') pathValues.set(p.name, value);
      else queryValues.push([p.name, value]);
    }
    send(path, pathValues, queryValues, out, button);
  });
  return form;
}

async function send(path, pathValues, queryValues, out, button) {
  let url;
  try {
    url = requestUrl(path, pathValues, queryValues);
  } catch (err) {
    out.replaceChildren(el('p', { class: 'error-text' }, err.message));
    return;
  }
  if (url.origin !== window.location.origin) {
    out.replaceChildren(el('p', { class: 'error-text' }, 'Not sent: the address does not lead to this server.'));
    return;
  }
  const headers = { Accept: 'application/json, text/markdown;q=0.9, text/plain;q=0.8, */*;q=0.5' };
  const key = readKey();
  if (key) headers['X-API-Key'] = key;
  button.disabled = true;
  out.replaceChildren(el('p', { class: 'muted small' }, 'Sending …'));
  const started = performance.now();
  try {
    const response = await fetch(url, { headers, cache: 'no-store', credentials: 'same-origin' });
    const { text, cut } = await readSome(response, READ_AT_MOST);
    const ms = Math.round(performance.now() - started);
    const type = response.headers.get('content-type') || '';
    let shown = text;
    if (!cut && /json/i.test(type)) {
      try {
        shown = JSON.stringify(JSON.parse(text), null, 2);
      } catch {
        /* shown as it came */
      }
    }
    const notes = [];
    if (cut) notes.push(`Only the first ${Math.round(READ_AT_MOST / 1024)} KB of the answer were read.`);
    if (shown.length > SHOW_AT_MOST) {
      notes.push(`Shortened: the first ${SHOW_AT_MOST.toLocaleString('en')} of ${shown.length.toLocaleString('en')} characters are shown.`);
      shown = `${shown.slice(0, SHOW_AT_MOST)}\n…`;
    }
    if (response.status === 401) notes.push('This server wants an API key: enter it above, then send again.');
    out.replaceChildren(
      el('p', { class: 'request-line' }, `GET ${url.pathname}${url.search}`),
      el('p', { class: 'answer-head' },
        el('span', { class: `code ${response.ok ? 'ok' : 'bad'}` }, String(response.status)),
        `${response.statusText ? `${response.statusText} · ` : ''}${type || 'no content type'} · ${ms} ms`),
      el('pre', { class: 'answer', tabindex: '0' }, shown),
      ...notes.map((note) => el('p', { class: 'muted small' }, note)));
  } catch (err) {
    out.replaceChildren(el('p', { class: 'error-text' }, `The request failed: ${(err && err.message) || err}`));
  } finally {
    button.disabled = false;
  }
}

// ------------------------------------------------------------------ the page

function operationsByTag() {
  const groups = new Map();
  for (const tag of spec.tags || []) groups.set(tag.name, { tag, ops: [] });
  for (const [path, item] of Object.entries(spec.paths || {})) {
    for (const method of METHODS) {
      const op = item && item[method];
      if (!op) continue;
      const name = (op.tags && op.tags[0]) || 'other';
      if (!groups.has(name)) groups.set(name, { tag: { name }, ops: [] });
      const parameters = [...(item.parameters || []), ...(op.parameters || [])];
      groups.get(name).ops.push({ path, method, op, parameters });
    }
  }
  return [...groups.values()].filter((g) => g.ops.length);
}

function operationSection({ path, method, op, parameters }) {
  const anchor = anchorOf(method, path, op.operationId);
  const title = `${anchor}-title`;
  const parts = [
    el('h3', { id: title },
      el('span', { class: 'method' }, method.toUpperCase()),
      el('span', { class: 'path' }, path),
      op.summary ? el('span', { class: 'summary' }, op.summary) : null),
  ];
  if (op.description) parts.push(el('p', { class: 'description' }, plain(op.description)));
  if (parameters.length) parts.push(el('h4', null, 'Parameters'), fieldsTable(parameterRows(parameters)));
  const body = bodySection(op.requestBody);
  if (body) parts.push(...body);
  parts.push(...responsesSection(op.responses));
  if (method === 'get') {
    parts.push(tryForm(anchor, path, parameters));
  } else {
    parts.push(el('p', { class: 'post-note muted small' },
      'This page tries GET requests only; send this one with a program (curl, Python, …).'));
  }
  return el('section', { class: `op ${method}`, id: anchor, 'aria-labelledby': title }, parts);
}

function renderIntro() {
  const info = spec.info || {};
  const intro = document.getElementById('intro');
  intro.append(...[
    el('h2', null, `${info.title || 'API'}${info.version ? ` · version ${info.version}` : ''}`),
    info.summary ? el('p', null, plain(info.summary)) : null,
    info.description ? el('p', { class: 'description' }, plain(info.description)) : null,
  ].filter(Boolean));
}

function renderToc(groups) {
  const toc = document.getElementById('toc');
  toc.replaceChildren(
    el('h2', null, 'Operations'),
    ...groups.flatMap(({ tag, ops }) => [
      el('span', { class: 'tag-name' }, tag.name),
      el('ul', null, ops.map(({ path, method, op }) => el('li', null,
        el('a', { href: `#${anchorOf(method, path, op.operationId)}` },
          el('span', { class: 'mono' }, `${method.toUpperCase()} ${path}`),
          op.summary ? ` · ${op.summary}` : '')))),
    ]));
  toc.hidden = false;
}

function renderOperations(groups) {
  const host = document.getElementById('operations');
  host.replaceChildren(...groups.map(({ tag, ops }) => el('section', { class: 'tag-section' },
    el('h2', null, tag.name),
    tag.description ? el('p', { class: 'tag-description' }, plain(tag.description)) : null,
    ops.map(operationSection))));
}

function setUpKey() {
  const section = document.getElementById('key');
  const form = document.getElementById('key-form');
  const input = document.getElementById('key-input');
  const state = document.getElementById('key-state');
  const show = () => {
    state.textContent = readKey() ? 'A key is kept in this browser.' : 'No key is kept.';
  };
  form.addEventListener('submit', (event) => {
    event.preventDefault();
    writeKey(input.value.trim());
    input.value = '';
    show();
  });
  document.getElementById('key-forget').addEventListener('click', () => {
    writeKey('');
    input.value = '';
    show();
  });
  show();
  section.hidden = false;
}

async function load() {
  const status = document.getElementById('loading');
  try {
    const response = await fetch(new URL('openapi.json', document.baseURI), {
      headers: { Accept: 'application/json' },
      cache: 'no-cache',
      credentials: 'same-origin',
    });
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    spec = await response.json();
  } catch (err) {
    status.textContent = `The description of the API (openapi.json) could not be loaded: ${(err && err.message) || err}`;
    status.className = 'error-text';
    status.append(' ', el('button', { type: 'button', onclick: () => window.location.reload() }, 'Try again'));
    return;
  }
  renderIntro();
  setUpKey();
  const groups = operationsByTag();
  renderToc(groups);
  renderOperations(groups);
  // A link to one operation (#op-...) finds it now that it exists.
  if (window.location.hash.length > 1) {
    const target = document.getElementById(decodeURIComponent(window.location.hash.slice(1)));
    if (target) target.scrollIntoView();
  }
}

load();
