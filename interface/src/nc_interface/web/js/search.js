// The list view: search box with the server's query language, filters, result cards, paging.
//
// The search state lives in the URL hash (#q=plural&class=grammar), so every list is a link.
// Typing and filter changes replace the hash (they do not pile up history entries); opening a
// community pushes one, so the browser's back button returns to the list.

import { api, isAbort } from './api.js';
import {
  h, icon, clear, replace, fmtInt, fmtKL, fmtFixed, fmtGamma, spanText, markedText, unmarked, debounce, classBadge,
  classColor, contextFrag, tokenEl, splitContext, promptText,
} from './dom.js';
import { t, className, serverNote } from './i18n.js';
import { popover, notice, errorBox, segmented } from './ui.js';
import { layerStrip } from './charts.js';
import { isLocal, displayName, modelText, tokenIds, UNLABELLED } from './release.js';
import {
  SORTS, MAX_NEURONS, MIN_LAYERS, defaultState, stateFromParams, isExplorerHash, apiParams, hasFilters, stateKey,
  searchHash, communityHash, neuronHash, navigate,
} from './state.js';

const PAGE = 24;
const DESC_DEFAULT = { relevance: true, prompts: true, neurons: true, layers: true, nec: true, suff: false, gamma: false, name: false };
const NEURON_RE = /^L(\d{1,2})\s*[:/]\s*N?(\d{1,6})$/i;
const ID_RE = /^(?:#?c\/|#)?(\d{1,9})$/;

/** Example queries of the syntax help (query, explanation key). */
export const EXAMPLES = [
  ['plural', 'ex.words'],
  ['"for the first time"', 'ex.phrase'],
  ['class:grammar', 'ex.class'],
  ['gamma:64', 'ex.gamma'],
  ['neurons:<=16', 'ex.neurons'],
  ['layer:10..14', 'ex.layer'],
  ['L2:1857', 'ex.neuron'],
  ['228121', 'ex.id'],
  ['nec:>=1.5', 'ex.nec'],
  ['curated:yes', 'ex.curated'],
  ['has:detail', 'ex.hasDetail'],
  ['in:prompts water', 'ex.inPrompts'],
];

const OPERATORS = [
  ['plural -verb', 'ex.not'],
  ['-class:calibration', 'ex.notClass'],
  ['suffix* OR ending', 'ex.or'],
  ['prompts:>=1000 sort:nec', 'ex.sort'],
];

// --------------------------------------------------------------------------- examples of a local release

/** The first gamma of the release (as a filter writes it), or ''. */
function firstGamma(info) {
  const gammas = (info && Array.isArray(info.gammas) ? info.gammas : []).map(fmtGamma).filter(Boolean);
  return gammas[0] || '';
}

/** A class filter that finds something in the release: unlabelled communities first, else the first class. */
function classExample(info) {
  const classes = info && Array.isArray(info.classes) ? info.classes : [];
  if (classes.some((c) => c && c.id === UNLABELLED)) return [`class:${UNLABELLED}`, 'ex.unlabelled'];
  const first = classes.find((c) => c && /^[\w-]{1,40}$/.test(String(c.id)));
  return first ? [`class:${first.id}`, 'ex.class'] : null;
}

/**
 * The syntax help's examples for the release served.  Goodfire's release: EXAMPLES and OPERATORS as
 * they are.  A local release has its own gammas and geometry, unlabelled communities and no curated
 * ones, so the examples that would find nothing there are replaced or left out; `someId` is the id of
 * a community on screen (for the "open by id" example).
 */
function examplesFor(info, someId) {
  if (!isLocal(info)) return { examples: EXAMPLES, operators: OPERATORS };
  const gamma = firstGamma(info);
  const cls = classExample(info);
  const layer = Array.isArray(info.layers) && Number.isInteger(info.layers[0]) ? info.layers[0] : 0;
  const examples = [];
  for (const [q, key] of EXAMPLES) {
    if (q === 'class:grammar') {
      if (cls) examples.push(cls);
    } else if (q === 'gamma:64') {
      if (gamma) examples.push([`gamma:${gamma}`, 'ex.gammaLocal']);
    } else if (q === 'layer:10..14') {
      // a span inside the release's layers (Goodfire's 10..14 would find nothing in a small world)
      const last = Array.isArray(info.layers) && Number.isInteger(info.layers[1]) ? info.layers[1] : layer;
      const to = Math.min(last, layer + Math.max(1, Math.floor((last - layer) / 2)));
      examples.push([`layer:${layer}..${to}`, ['ex.layerLocal', { from: String(layer), to: String(to) }]]);
    } else if (q === 'L2:1857') {
      examples.push([`L${layer}:0`, 'ex.neuronLocal']);
    } else if (q === '228121') {
      if (someId != null && /^\d{1,12}$/.test(String(someId))) examples.push([String(someId), key]);
    } else if (q === 'in:prompts water') {
      examples.push([q, 'ex.inPromptsLocal']);
    } else if (q !== 'curated:yes' && q !== 'has:detail') {
      examples.push([q, key]);
    }
  }
  if ((info.gammas || []).length > 1) examples.push(['sort:gamma', 'ex.sortGamma']);
  const operators = OPERATORS.map(([q, key]) => (q === '-class:calibration' && cls ? [`-${cls[0]}`, key] : [q, key]));
  return { examples, operators };
}

/** The clickable examples under the search box (and in the placeholder) of a local release. */
function localHints(info) {
  const cls = classExample(info);
  const gamma = firstGamma(info);
  return [cls ? cls[0] : null, gamma ? `gamma:${gamma}` : null, 'neurons:<=16', (info.gammas || []).length > 1 ? 'sort:gamma' : null]
    .filter(Boolean);
}

/** The syntax help: examples that run when clicked (`info`: GET api/v1/info, for a local release's own examples). */
export function syntaxHelp(panel, close, run, { info = null, someId = null } = {}) {
  // key: an i18n key, or [key, vars] for an explanation with numbers (a local release's layers)
  const row = ([q, key]) =>
    h('tr', null,
      h('td', null, h('button', { type: 'button', class: 'code-btn', onclick: () => { close(); run(q); } }, q)),
      h('td', null, Array.isArray(key) ? t(key[0], key[1]) : t(key)));
  const { examples, operators } = examplesFor(info, someId);
  panel.append(
    h('h2', { class: 'pop-title' }, t('help.title')),
    h('p', { class: 'pop-text' }, t('help.intro')),
    h('table', { class: 'syntax' }, h('tbody', null, examples.map(row))),
    h('p', { class: 'pop-sub' }, t('help.operators')),
    h('table', { class: 'syntax' }, h('tbody', null, operators.map(row))),
    h('p', { class: 'pop-text muted' }, t('help.more'), ' ',
      h('a', { href: 'llms.txt', target: '_blank', rel: 'noopener' }, 'llms.txt'), ' · ',
      h('a', { href: 'docs', target: '_blank', rel: 'noopener' }, t('nav.api')), ' · ',
      h('a', { href: 'openapi.json', target: '_blank', rel: 'noopener', title: t('nav.openapiTip') }, 'openapi.json')),
  );
}

export function createSearchView({ getInfo }) {
  let state = defaultState();
  let loadedKey = null;
  let hasResults = false;
  let nextOffset = null;
  let total = 0;
  let shown = 0;
  let controller = null;
  let token = 0;
  let lastOpened = null;
  let facets = { classes: {}, gammas: {} };
  let hitsShown = [];
  let notes = [];
  // sort:random without a seed: the server draws one for the first page and names it in res.query.seed;
  // later pages of the list on screen send it back, or each page would be another shuffle
  let seed = null;
  // the query names neurons: a community is listed for a neuron it holds, anywhere in it (the cards
  // name the main span's figures as such and add the whole community's)
  let byNeuron = false;

  const el = h('section', { class: 'view view-search', 'aria-labelledby': 'search-title' });

  // ------------------------------------------------------------------ head: intro + search box
  const title = h('h1', { id: 'search-title', class: 'view-title' });
  const kpis = h('p', { class: 'kpis' });
  const input = h('input', {
    id: 'q', type: 'search', class: 'search-input', autocomplete: 'off', spellcheck: 'false', enterkeyhint: 'search',
    'aria-describedby': 'q-hint',
  });
  const qLabel = h('label', { for: 'q', class: 'sr-only' });
  const helpBtn = h('button', { type: 'button', class: 'iconbtn search-help' }, icon('help', 18));
  const submitBtn = h('button', { type: 'submit', class: 'btn btn-primary search-submit' });
  const form = h('form', { class: 'searchbar', role: 'search' },
    qLabel,
    h('span', { class: 'searchbar-ico', 'aria-hidden': 'true' }, icon('search', 18)),
    input,
    h('kbd', { class: 'kbd-hint', 'aria-hidden': 'true' }, '/'),
    helpBtn,
    submitBtn);
  const hint = h('p', { id: 'q-hint', class: 'search-hint' });
  popover(helpBtn, (panel, close) => syntaxHelp(panel, close, (q) => runQuery(q), {
    info: getInfo(), someId: hitsShown.length ? hitsShown[0].community.id : null,
  }), { cls: 'pop-help', align: 'end' });

  // ------------------------------------------------------------------ filters
  const filterPanel = h('aside', { class: 'filters', id: 'filter-panel' });
  const filterToggle = h('button', { type: 'button', class: 'btn btn-small filter-toggle', 'aria-controls': 'filter-panel', 'aria-expanded': 'false' });
  let filterRefs = null;

  // ------------------------------------------------------------------ results
  const countLine = h('p', { class: 'result-count', role: 'status', 'aria-live': 'polite' });
  const sortSel = h('select', { class: 'select', id: 'sort' });
  const sortLabel = h('label', { for: 'sort', class: 'sort-label' });
  const dirBtn = h('button', { type: 'button', class: 'iconbtn dir-btn' });
  const notesBox = h('div', { class: 'result-notes' });
  const list = h('ol', { class: 'cards', 'aria-labelledby': 'search-title' });
  const status = h('div', { class: 'result-status' });
  const moreBox = h('div', { class: 'more' });
  const resultsBox = h('div', { class: 'results', 'aria-busy': 'false' },
    h('div', { class: 'results-head' }, countLine,
      h('div', { class: 'results-tools' }, filterToggle, h('div', { class: 'sortbox' }, sortLabel, sortSel, dirBtn))),
    notesBox, status, list, moreBox);
  const layout = h('div', { class: 'search-layout' }, filterPanel, resultsBox);

  el.append(h('div', { class: 'search-head' }, title, kpis, form, hint), layout);

  // ------------------------------------------------------------------ events
  const live = debounce(() => commit(), 260);
  input.addEventListener('input', () => {
    state.q = input.value;
    live();
  });
  form.addEventListener('submit', (ev) => {
    ev.preventDefault();
    live.cancel();
    state.q = input.value;
    commit({ enter: true });
  });
  input.addEventListener('keydown', (ev) => {
    if (ev.key === 'Escape' && input.value) {
      ev.preventDefault();
      input.value = '';
      state.q = '';
      live.cancel();
      commit();
    }
  });
  sortSel.addEventListener('change', () => {
    state.sort = sortSel.value;
    state.desc = null;
    commit();
  });
  dirBtn.addEventListener('click', () => {
    const now = effectiveDesc();
    const next = !now;
    state.desc = next === DESC_DEFAULT[state.sort] ? null : next;
    commit();
  });
  filterToggle.addEventListener('click', () => {
    const open = !layout.classList.contains('filters-open');
    layout.classList.toggle('filters-open', open);
    filterToggle.setAttribute('aria-expanded', String(open));
    if (open) filterPanel.querySelector('button, input')?.focus();
  });
  list.addEventListener('click', (ev) => {
    const a = ev.target instanceof Element ? ev.target.closest('a.card-link') : null;
    if (a) lastOpened = a.dataset.id;
  });

  function effectiveDesc() {
    return state.desc != null ? state.desc : DESC_DEFAULT[state.sort] ?? true;
  }

  function runQuery(q) {
    input.value = q;
    state.q = q;
    live.cancel();
    commit({ enter: true });
    input.focus();
  }

  /** The state changed: put it in the hash (without a history entry) and search. */
  function commit({ enter = false } = {}) {
    const hash = searchHash(state);
    if (location.hash !== hash && !(hash === '' && (location.hash === '' || location.hash === '#'))) {
      history.replaceState(history.state, '', hash || location.pathname + location.search);
    }
    syncControls();
    run({ enter });
  }

  // ------------------------------------------------------------------ requests

  async function run({ enter = false, more = false, sameOrder = false } = {}) {
    // "load more" belongs to the list on screen; if the state changed meanwhile, search afresh
    if (more && loadedKey !== stateKey(state)) more = false;
    controller?.abort();
    controller = new AbortController();
    const { signal } = controller;
    const my = ++token;
    const key = stateKey(state);
    // later pages (and a refresh) of the list on screen keep its order
    const keep = (more || sameOrder) && key === loadedKey && seed != null;
    const withSeed = (p) => (keep ? { ...p, seed } : p);
    const params = withSeed(apiParams(state));
    setBusy(true, more);
    try {
      if (more) {
        const res = await api('api/v1/search', { params: { ...params, limit: PAGE, offset: nextOffset, facets: 'false' }, signal });
        if (my !== token) return;
        hitsShown.push(...res.hits);
        appendHits(res.hits, true);
        nextOffset = res.next_offset;
        renderMore();
        return;
      }
      const [res, resC, resG] = await Promise.all([
        api('api/v1/search', { params: { ...params, limit: PAGE, offset: 0 }, signal }),
        state.classes.length ? api('api/v1/search', { params: { ...params, class: null, limit: 0 }, signal }) : null,
        state.gammas.length ? api('api/v1/search', { params: { ...withSeed(apiParams({ ...state, gammas: [] })), limit: 0 }, signal }) : null,
      ]);
      if (my !== token) return;
      loadedKey = key;
      hasResults = true;
      const drawn = res.query ? res.query.seed : null;
      seed = Number.isSafeInteger(drawn) ? drawn : null;
      byNeuron = !!(res.query && Array.isArray(res.query.neurons) && res.query.neurons.length);
      total = res.total;
      nextOffset = res.next_offset;
      facets = {
        classes: (resC || res).facets?.classes || {},
        gammas: (resG || res).facets?.gammas || {},
      };
      hitsShown = [...res.hits];
      notes = res.notes || [];
      renderList();
      syncFilters();
      if (enter && res.hits.length === 1 && total === 1) {
        const q = (state.q || '').trim();
        const m = ID_RE.exec(q);
        if (m && m[1] === String(res.hits[0].community.id)) navigate(communityHash(res.hits[0].community.id));
      }
    } catch (err) {
      if (isAbort(err) || my !== token) return;
      if (more) {
        replace(moreBox, errorBox(err, () => run({ more: true })));
        return;
      }
      loadedKey = null;
      hasResults = false;
      seed = null;
      byNeuron = false;
      hitsShown = [];
      notes = [];
      facets = { classes: {}, gammas: {} }; // the counts of an earlier search would mislead
      clear(list);
      clear(notesBox);
      clear(moreBox);
      countLine.textContent = '';
      syncFilters();
      replace(status, errorBox(err, () => run()));
    } finally {
      if (my === token) setBusy(false, more);
    }
  }

  function setBusy(busy, more) {
    resultsBox.setAttribute('aria-busy', String(busy));
    // a new search keeps the old list visible, dimmed: no blank flash while typing
    resultsBox.classList.toggle('is-loading', busy && !more);
    const btn = moreBox.querySelector('button');
    if (btn && more) {
      btn.disabled = busy;
      if (busy) btn.lastChild.textContent = t('search.loading');
    }
    if (busy && !more && !hasResults) {
      countLine.textContent = t('search.loading');
    }
  }

  // ------------------------------------------------------------------ rendering

  /**
   * The cards, count, notes and paging of the results on screen (again after a language switch).  The focus on a
   * card (back from a community while the list searched anew, a refresh after a mirror job) stays in the list: on
   * that community's card where the list has it again, else on the first card, not on the page itself.
   */
  function renderList() {
    const on = list.contains(document.activeElement) ? document.activeElement.closest('li.card') : null;
    const id = on?.querySelector('a.card-link')?.dataset.id;
    clear(list);
    shown = 0;
    clear(status);
    appendHits(hitsShown, false);
    renderCount();
    renderNotes(notes);
    renderMore();
    if (!hitsShown.length) renderEmpty();
    if (on) {
      const links = [...list.querySelectorAll('a.card-link')];
      (links.find((a) => a.dataset.id === id) || links[0])?.focus({ preventScroll: true });
    }
  }

  function renderCount() {
    const q = (state.q || '').trim();
    const parts = [h('strong', null, fmtInt(total)), ' ', t('unit.communities', { n: total })];
    if (q) parts.push(' ', t('search.forQuery'), ' ', h('q', { class: 'q-echo' }, q));
    if (hasFilters(state)) parts.push(' ', h('span', { class: 'muted' }, t('search.withFilters')));
    replace(countLine, parts);
  }

  function renderNotes(notes) {
    clear(notesBox);
    const q = (state.q || '').trim();
    const m = NEURON_RE.exec(q);
    if (m) {
      const ref = `L${Number(m[1])}:${Number(m[2])}`;
      notesBox.appendChild(h('p', { class: 'note-line' }, icon('neuron', 15), ' ',
        h('a', { href: neuronHash(ref) }, t('search.openNeuron', { ref }))));
    }
    for (const note of notes) {
      notesBox.appendChild(notice('info', null, h('p', null, serverNote(note))));
    }
  }

  function renderEmpty() {
    const tips = h('ul', { class: 'empty-tips' });
    if (hasFilters(state)) {
      tips.appendChild(h('li', null, h('button', { type: 'button', class: 'linkbtn', onclick: resetFilters }, t('filters.reset')),
        ' ', t('search.emptyFilters')));
    }
    if ((state.q || '').trim()) {
      tips.appendChild(h('li', null, t('search.emptyWords')));
    }
    const info = getInfo();
    tips.appendChild(h('li', null, t('search.emptyTry'), ' ',
      ...(isLocal(info) ? localHints(info).slice(0, 3) : ['plural', 'class:topic', 'neurons:<=16']).flatMap((q, i) => [i ? ', ' : '',
        h('button', { type: 'button', class: 'code-btn', onclick: () => runQuery(q) }, q)])));
    replace(status, notice('empty', t('search.emptyTitle'), tips));
  }

  function renderMore() {
    clear(moreBox);
    if (nextOffset == null || shown >= total) {
      if (shown && total > PAGE) moreBox.appendChild(h('p', { class: 'muted small' }, t('search.allShown', { n: fmtInt(total) })));
      return;
    }
    const left = Math.min(PAGE, total - shown);
    moreBox.appendChild(h('button', { type: 'button', class: 'btn more-btn', onclick: () => run({ more: true }) },
      icon('down', 16),
      h('span', null, t('search.more', { n: fmtInt(left), shown: fmtInt(shown), total: fmtInt(total) }))));
  }

  function appendHits(hits, focusFirst) {
    const info = getInfo();
    const nLayers = info && Array.isArray(info.layers) ? info.layers[1] - info.layers[0] + 1 : 30;
    let first = null;
    for (const hit of hits) {
      const li = card(hit, nLayers, { whole: byNeuron });
      list.appendChild(li);
      first = first || li;
      shown += 1;
    }
    if (focusFirst && first) first.querySelector('a.card-link')?.focus();
  }

  // ------------------------------------------------------------------ filter panel

  function buildFilters() {
    const info = getInfo() || {};
    clear(filterPanel);
    filterPanel.setAttribute('aria-label', t('filters.title'));
    const classes = Array.isArray(info.classes) ? info.classes : [];
    const gammas = Array.isArray(info.gammas) ? info.gammas : [];

    const classBtns = new Map();
    const allBtn = h('button', { type: 'button', class: 'chip chip-all', onclick: () => setClasses([]) }, t('filters.allClasses'));
    const classList = h('div', { class: 'chip-list', role: 'group', 'aria-label': t('filters.class') }, allBtn);
    for (const c of classes) {
      const count = h('span', { class: 'chip-count' });
      const b = h('button', { type: 'button', class: c.id === UNLABELLED ? 'chip chip-class cls-unlabelled' : 'chip chip-class', style: { '--cls': classColor(c.id) }, 'aria-pressed': 'false' },
        h('span', { class: 'cls-dot', 'aria-hidden': 'true' }),
        h('span', { class: 'chip-label' }, className(c.id, c.name)),
        count);
      b.addEventListener('click', () => toggleIn('classes', c.id));
      classBtns.set(c.id, { b, count });
      classList.appendChild(b);
    }

    const gammaBtns = new Map();
    const gammaList = h('div', { class: 'chip-list chip-row', role: 'group', 'aria-label': t('filters.gamma') });
    for (const raw of gammas) {
      const g = Number(raw); // a local release can have fractional gammas (0.5)
      if (!Number.isFinite(g) || gammaBtns.has(g)) continue;
      const count = h('span', { class: 'chip-count' });
      const b = h('button', { type: 'button', class: 'chip chip-gamma', 'aria-pressed': 'false' }, h('span', { class: 'chip-label' }, `γ ${fmtGamma(g)}`), count);
      b.addEventListener('click', () => toggleIn('gammas', g));
      gammaBtns.set(g, { b, count });
      gammaList.appendChild(b);
    }

    const sizeSeg = segmented({
      label: t('filters.size'),
      options: [...MAX_NEURONS.map((n) => ({ value: n, label: `≤${n}` })), { value: 'any', label: t('filters.any') }],
      value: state.max_neurons ?? 'any',
      onChange: (v) => {
        state.max_neurons = v === 'any' ? null : Number(v);
        commit();
      },
    });
    const layerSeg = segmented({
      label: t('filters.layers'),
      options: MIN_LAYERS.map((n) => ({ value: n, label: n ? `≥${n}` : t('filters.any') })),
      value: state.min_layers || 0,
      onChange: (v) => {
        state.min_layers = Number(v) || 0;
        commit();
      },
    });
    const curated = h('input', { type: 'checkbox', id: 'f-curated' });
    const mirrored = h('input', { type: 'checkbox', id: 'f-mirrored' });
    curated.addEventListener('change', () => {
      state.curated = curated.checked;
      commit();
    });
    mirrored.addEventListener('change', () => {
      state.mirrored = mirrored.checked;
      commit();
    });
    const reset = h('button', { type: 'button', class: 'btn btn-small btn-quiet', onclick: resetFilters }, icon('reset', 15), h('span', null, t('filters.reset')));

    const group = (labelText, help, ...body) =>
      h('div', { class: 'fgroup' }, h('h2', { class: 'fgroup-title' }, labelText), help ? h('p', { class: 'fgroup-help' }, help) : null, ...body);

    const curatedLabel = h('label', { class: 'check', for: 'f-curated' }, curated, h('span', null, t('filters.curated')));
    const mirroredLabel = h('label', { class: 'check', for: 'f-mirrored' }, mirrored, h('span', null, t('filters.mirrored')));
    const moreGroup = group(t('filters.more'), null, curatedLabel, mirroredLabel);
    filterPanel.append(
      h('div', { class: 'filters-head' }, h('h2', { class: 'filters-title' }, icon('filter', 16), h('span', null, t('filters.title'))), reset),
      group(t('filters.class'), null, classList),
      group(t('filters.gamma'), t('filters.gammaHelp'), gammaList),
      group(t('filters.size'), t('filters.sizeHelp'), sizeSeg),
      group(t('filters.layers'), t('filters.layersHelp'), layerSeg),
      moreGroup,
    );
    filterRefs = { classBtns, allBtn, gammaBtns, sizeSeg, layerSeg, curated, mirrored, reset, curatedLabel, mirroredLabel, moreGroup };
    syncFilters();
  }

  function syncFilters() {
    if (!filterRefs) return;
    const r = filterRefs;
    for (const [id, { b, count }] of r.classBtns) {
      const on = state.classes.includes(id);
      b.setAttribute('aria-pressed', String(on));
      const n = facets.classes?.[id] ?? (hasResults ? 0 : null);
      count.textContent = n == null ? '' : fmtInt(n);
      b.classList.toggle('is-empty', n === 0 && !on);
    }
    r.allBtn.setAttribute('aria-pressed', String(!state.classes.length));
    for (const [g, { b, count }] of r.gammaBtns) {
      const on = state.gammas.includes(g);
      b.setAttribute('aria-pressed', String(on));
      const n = facets.gammas?.[fmtGamma(g)] ?? (hasResults ? 0 : null);
      count.textContent = n == null ? '' : fmtInt(n);
      b.classList.toggle('is-empty', n === 0 && !on);
    }
    r.sizeSeg._set(state.max_neurons ?? 'any');
    r.layerSeg._set(state.min_layers || 0);
    r.curated.checked = !!state.curated;
    r.mirrored.checked = !!state.mirrored;
    // A local release has every detail file in its directory and (as built) no curated communities:
    // those filters are left out there, unless an address has set them (they can be unset again).
    const info = getInfo() || {};
    const local = isLocal(info);
    r.curatedLabel.hidden = local && !state.curated && !(Number(info.curated) > 0);
    r.mirroredLabel.hidden = local && !state.mirrored;
    r.moreGroup.hidden = r.curatedLabel.hidden && r.mirroredLabel.hidden;
    r.reset.disabled = !hasFilters(state);
    const n = activeFilterCount();
    replace(filterToggle, icon('filter', 15), h('span', null, n ? t('filters.toggleN', { n }) : t('filters.toggle')));
  }

  function activeFilterCount() {
    return (state.classes.length ? 1 : 0) + (state.gammas.length ? 1 : 0) + (state.max_neurons != null ? 1 : 0) +
      (state.min_layers ? 1 : 0) + (state.curated ? 1 : 0) + (state.mirrored ? 1 : 0);
  }

  function toggleIn(field, value) {
    const set = new Set(state[field]);
    if (set.has(value)) set.delete(value);
    else set.add(value);
    state[field] = [...set];
    commit();
  }

  function setClasses(list) {
    state.classes = list;
    commit();
  }

  function resetFilters() {
    const q = state.q;
    const sort = state.sort;
    const desc = state.desc;
    state = { ...defaultState(), q, sort, desc };
    commit();
  }

  /** The sort orders offered: Goodfire's as before; "gamma" too for a local release or when the address names it. */
  function fillSorts(force = false) {
    const local = isLocal(getInfo());
    const want = SORTS.filter((s) => s !== 'gamma' || local || state.sort === 'gamma');
    const have = [...sortSel.options].map((o) => o.value);
    if (!force && want.length === have.length && want.every((s, i) => s === have[i])) return;
    replace(sortSel, want.map((s) => h('option', { value: s }, t(`sort.${s}`))));
  }

  function syncControls() {
    if (document.activeElement !== input && input.value !== state.q) input.value = state.q;
    fillSorts();
    sortSel.value = state.sort;
    const desc = effectiveDesc();
    const dirText = state.sort === 'name' ? (desc ? t('sort.za') : t('sort.az')) : desc ? t('sort.desc') : t('sort.asc');
    replace(dirBtn, icon(desc ? 'sortDown' : 'sortUp', 18));
    dirBtn.setAttribute('aria-label', `${t('sort.direction')}: ${dirText}`);
    dirBtn.title = `${t('sort.direction')}: ${dirText}`;
    syncFilters();
  }

  // ------------------------------------------------------------------ texts (built again on a language switch)

  function texts() {
    const info = getInfo() || {};
    const local = isLocal(info);
    title.textContent = t('search.title');
    const st = info.stats || {};
    clear(kpis);
    if (info.communities) {
      const gammas = (info.gammas || []).map(fmtGamma).filter(Boolean);
      const model = modelText(info);
      kpis.append(
        h('span', { class: 'kpi' }, h('strong', null, fmtInt(info.communities)), ' ', t('unit.communities', { n: info.communities })),
        st.prompts_explained != null
          ? h('span', { class: 'kpi' }, h('strong', null, fmtInt(st.prompts_explained)), ' ', t(local ? 'search.kpiPromptsLocal' : 'search.kpiPrompts'))
          : null,
        gammas.length ? h('span', { class: 'kpi' }, t('search.kpiGammas'), ' ', h('strong', null, gammas.map((g) => `γ ${g}`).join(' · '))) : null,
        model ? h('span', { class: 'kpi kpi-model' }, t('search.kpiModel'), ' ', h('strong', null, model)) : null,
      );
    }
    const hints = local ? localHints(info) : ['plural', 'class:grammar', 'neurons:<=16', 'L2:1857', '228121'];
    qLabel.textContent = t('search.label');
    input.placeholder = local ? t('search.placeholderEx', { ex: hints.slice(0, 3).join(', ') }) : t('search.placeholder');
    helpBtn.setAttribute('aria-label', t('help.button'));
    helpBtn.title = t('help.button');
    replace(submitBtn, h('span', null, t('search.submit')));
    replace(hint, t('search.hint'), ' ', ...hints
      .flatMap((q, i) => [i ? ' ' : '', h('button', { type: 'button', class: 'code-btn', onclick: () => runQuery(q) }, q)]));
    sortLabel.textContent = t('sort.label');
    fillSorts(true);
    buildFilters();
    syncControls();
  }

  texts();

  return {
    el,
    /** Show the list for the hash parameters; keeps the results on screen when nothing changed. */
    show(params) {
      el.hidden = false;
      const next = stateFromParams(params, getInfo());
      if (isExplorerHash(params)) {
        // a link of Goodfire's explorer: the address now says what the list shows, in this page's terms
        history.replaceState(history.state, '', searchHash(next) || location.pathname + location.search);
      }
      const key = stateKey(next);
      if (key !== loadedKey || !hasResults) {
        state = next;
        syncControls();
        run();
      } else {
        state = next;
        syncControls();
      }
    },
    hide() {
      el.hidden = true;
      controller?.abort();
      live.cancel();
    },
    focusInput() {
      input.focus();
      input.select();
    },
    /** The hash of the list as it is now (for "back to the list" links). */
    hash() {
      return searchHash(state);
    },
    /** The card link of the community opened last (to return the focus to it). */
    lastCardLink() {
      if (!lastOpened) return null;
      return list.querySelector(`a.card-link[data-id="${CSS.escape(lastOpened)}"]`);
    },
    /** Search again, keeping the order of the list on screen; `retry`: also after a failed search (a new API key). */
    refresh({ retry = false } = {}) {
      if (hasResults || retry) run({ sameOrder: true });
    },
    onLang() {
      texts();
      if (hasResults) renderList();
    },
  };
}

// --------------------------------------------------------------------------- one result card

const FIELD_KEYS = { name: 'field.name', description: 'field.description', taxonomy: 'field.taxonomy', class: 'field.class', example: 'field.example', prompts: 'field.prompts', id: 'field.id', neurons: 'field.neurons' };

/**
 * A result card.  `whole`: the community is listed for a neuron it holds, which counts over all its
 * neurons (a neuron look-up, a neuron filter): the main span's figures are named as such, and the
 * whole community's follow (as the CLI and the API's total do).
 */
export function card(hit, nLayers = 30, { whole = false } = {}) {
  const c = hit.community;
  // a community without a label (a local release) is named after its id: "unlabelled community 7"
  const name = displayName(c);
  const unlabelled = !String(c.name ?? '').trim();
  const gamma = fmtGamma(c.gamma);
  const snippet = hit.snippet || '';
  const nameIsSnippet = !unlabelled && snippet && unmarked(snippet).trim() === name.trim();
  const li = h('li', { class: 'card', style: { '--cls': classColor(c.class_id) } });

  const marks = h('div', { class: 'card-marks' });
  if (c.curated) marks.appendChild(h('span', { class: 'mark-tag', 'data-tip': `${t('card.curatedTip')}: ${c.curated}` }, icon('star', 13), t('card.curated')));
  // every detail file of a local release is in its directory: "mirrored" would say nothing there
  if (c.mirrored && !isLocal()) marks.appendChild(h('span', { class: 'mark-tag', 'data-tip': t('card.mirroredTip') }, icon('disk', 13), t('card.mirrored')));

  li.append(
    h('div', { class: 'card-top' },
      classBadge(c.class_id, className(c.class_id, c.class_name)),
      gamma ? h('span', { class: 'card-gamma', title: t('card.gammaTip') }, `γ ${gamma}`) : null,
      h('span', { class: 'card-id mono' }, `#${c.id}`),
      marks),
    h('h3', { class: unlabelled ? 'card-title is-unlabelled' : 'card-title' },
      h('a', { class: 'card-link', href: communityHash(c.id), dataset: { id: String(c.id) } }, nameIsSnippet ? markedText(snippet) : name)),
  );

  if (snippet && !nameIsSnippet) {
    li.appendChild(h('p', { class: 'card-snippet' }, markedText(snippet)));
  }
  const prompts = (hit.prompts || []).slice(0, 2);
  if (prompts.length) {
    li.appendChild(h('ul', { class: 'card-prompts' }, prompts.map((p) =>
      h('li', null, h('span', { class: 'mono muted' }, p.prompt_id), ' ', promptText('span', null, markedText(p.snippet))))));
  }
  const matched = (hit.matched || []).filter((f) => f !== 'name' || !nameIsSnippet);
  if (matched.length && (snippet || prompts.length)) {
    li.appendChild(h('p', { class: 'card-found' }, t('card.foundIn'), ' ', matched.map((f) => t(FIELD_KEYS[f] || f, null, f)).join(', ')));
  }

  const all = whole && c.total && c.total.n_neurons != null ? c.total : null;
  const figures = (n, layers, lo, hi) => [
    h('span', null, h('strong', null, fmtInt(n)), ' ', t('unit.neurons', { n })),
    h('span', null, h('strong', null, fmtInt(layers)), ' ', t('unit.layers', { n: layers }), ' ', h('span', { class: 'mono' }, spanText(lo, hi)))];
  li.appendChild(h('p', { class: 'card-stats' },
    all ? h('span', { class: 'card-stats-label' }, `${t('stats.main')}:`) : null,
    ...figures(c.n_neurons, c.n_layers, c.layer_min, c.layer_max),
    h('span', null, h('strong', null, fmtInt(c.n_prompts)), ' ', t('unit.prompts', { n: c.n_prompts }))));
  if (all) {
    li.appendChild(h('p', { class: 'card-stats card-whole' },
      h('span', { class: 'card-stats-label' }, `${t('stats.whole')}:`),
      ...figures(all.n_neurons, all.n_layers, all.layer_min, all.layer_max)));
  }

  li.appendChild(h('div', { class: 'card-strip' }, layerStrip(c, nLayers, { main: !!all }),
    h('span', { class: 'card-kl', 'data-tip': t('card.klTip') },
      `${t('card.nec')} ${fmtKL(c.nec_med)} · ${t('card.suff')} ${fmtKL(c.suff_med)}`)));

  const ex = c.example;
  if (ex && ex.prompt) {
    const ids = tokenIds();
    const [head, last] = splitContext(ex.prompt, { ids });
    // the last 80 characters, from the first whole word (token id) on
    const tail = head.length > 80 ? head.slice(-80).replace(ids ? /^[^⟨]*/ : /^\S*\s/, '') : head;
    const cut = ex.cut || head.length > 80;
    li.appendChild(h('div', { class: 'card-example' },
      promptText('p', { class: 'ex-context' },
        cut ? h('span', { class: 'muted' }, '…') : null,
        contextFrag(tail), h('mark', { class: 'ctx-last' }, contextFrag(last)), ' ',
        h('span', { class: 'ex-arrow', 'aria-hidden': 'true' }, '→'), ' ',
        tokenEl(ex.next, { eod: t('prompt.eod') })),
      ex.ablated && ex.base
        ? h('p', { class: 'ex-flip' },
            h('span', { class: 'muted' }, t('card.ablated')), ' ', tokenEl(ex.ablated.token, { cls: 'tok-ablated', eod: t('prompt.eod') }), ' ',
            h('span', { class: 'mono small' }, fmtFixed(ex.ablated.p, 2)),
            h('span', { class: 'muted' }, ` · ${t('card.clean')} `), tokenEl(ex.base.token, { eod: t('prompt.eod') }), ' ',
            h('span', { class: 'mono small' }, fmtFixed(ex.base.p, 2)))
        : null));
  }
  return li;
}
