// One community (#c/<id>): header and actions, key figures, the three causal tests, neurons by
// layer, always-on hubs, family, sub-span coverage, prompts, similar and overlapping communities.
//
// When the detail file cannot be read (none in the release, not mirrored while the server does
// not download, upstream down) the page shows the index entry with a notice that says why, and
// offers to mirror the community where that can help.
//
// A local release (communities local build) has no explorer page, unlabelled communities (named
// "unlabelled community <id>"), fractional gammas (0.5) and prompts without the model's top tokens;
// the page leaves out what is not there and says so where the reader would look for it.

import { api, isAbort } from './api.js';
import {
  h, icon, clear, replace, fmtInt, fmtKL, fmtFixed, fmtGamma, fmtNum, fmtPct, spanText, classBadge, classColor, contextFrag, tokenEl,
  splitContext, skeleton, promptText, showControls,
} from './dom.js';
import { t, className, serverNote, serverReason } from './i18n.js';
import { notice, errorBox, errorTitle, copyButton, keyedLink, segmented, toast, printPage } from './ui.js';
import { testHistogram, histDomain, coverageMap, probMeter, meter } from './charts.js';
import { communityHash, neuronHash } from './state.js';
import { mirrorIds, mirrorError, isOffline, mirrorRefusal, refreshStatus } from './mirror.js';
import { isLocal, displayName, hasName, tokenIds, UNLABELLED } from './release.js';

const PROMPTS_FIRST = 10;
const PROMPTS_STEP = 20;

const enc = (s) => encodeURIComponent(String(s));
/** Community ids of the release are digits; anything else in a file is shown, not linked. */
const plainId = (v) => /^\d{1,12}$/.test(String(v));

function safeUrl(u) {
  // no address (a local release has no explorer page): no link, not this page's own address
  if (u == null || !String(u).trim()) return null;
  try {
    const url = new URL(String(u), location.href);
    return url.protocol === 'https:' || url.protocol === 'http:' ? url.href : null;
  } catch {
    return null;
  }
}

function thresholds(info, tests) {
  const th = (info && info.thresholds) || {};
  return {
    nec: tests?.necessity?.tau ?? th.tau_nec ?? 0.7,
    suff: tests?.sufficiency?.tau ?? th.tau_suff ?? 0.2,
    layer: tests?.layer_necessity?.tau ?? th.tau_layer ?? 0.7,
  };
}

function verdict(value, tau, passIsLow) {
  if (value == null || tau == null) return null;
  return passIsLow ? value <= tau : value >= tau;
}

/**
 * Why a detail file that is not mirrored is not downloaded: the server's not_mirrored error ends with the reason
 * (offline, NC_ALLOW_REMOTE_FETCH=0, a read-only data directory), said in the page's words where it knows it and
 * in the server's own otherwise: never a setting the server did not name.
 */
function notMirroredWhy(err, offline) {
  const known = serverReason(err.detail);
  if (known) return h('p', null, known);
  if (err.detail) return h('p', { class: 'notice-detail' }, err.detail);
  return h('p', null, t(offline ? 'c.notMirroredOffline' : 'c.notMirrored'));
}

function section(key, title, ...body) {
  return h('section', { class: 'c-sec', id: `sec-${key}`, 'aria-labelledby': `sec-${key}-h` },
    h('h2', { class: 'sec-title', id: `sec-${key}-h`, tabindex: '-1' }, title), ...body);
}

function neuronChip(n, cls = '') {
  const ref = n.id || `L${n.layer}:${n.index}`;
  return h('a', { class: `nchip ${cls}`.trim(), href: neuronHash(ref) }, ref);
}

/** "γ 0.5 · " for a gamma, '' without one. */
function gammaPart(g) {
  const text = fmtGamma(g);
  return text ? `γ ${text} · ` : '';
}

/**
 * A compact row for similar and overlapping communities.  `whole`: the row is there for neurons it
 * shares, which count over all its neurons: the main span's figures are named as such, and the
 * whole community's follow (as the CLI and the API's total do).
 */
function miniRow(c, { whole = false } = {}, ...extra) {
  const all = whole && c.total && c.total.n_neurons != null ? c.total : null;
  const neurons = (n) => `${fmtInt(n)} ${t('unit.neurons', { n })}`;
  const span = (lo, hi) => h('span', { class: 'mono' }, spanText(lo, hi));
  const prompts = ` · ${fmtInt(c.n_prompts)} ${t('unit.prompts', { n: c.n_prompts })}`;
  const where = `${className(c.class_id, c.class_name)} · ${gammaPart(c.gamma)}#${c.id}`;
  const meta = all
    ? [h('div', { class: 'mini-meta' }, where),
        h('div', { class: 'mini-meta' }, `${t('stats.main')}: ${neurons(c.n_neurons)} · `, span(c.layer_min, c.layer_max), prompts),
        h('div', { class: 'mini-meta' }, `${t('stats.whole')}: ${neurons(all.n_neurons)} · `, span(all.layer_min, all.layer_max))]
    : [h('div', { class: 'mini-meta' }, `${where} · ${neurons(c.n_neurons)} · `, span(c.layer_min, c.layer_max), prompts)];
  return h('li', { class: c.class_id === UNLABELLED ? 'mini cls-unlabelled' : 'mini', style: { '--cls': classColor(c.class_id) } },
    h('span', { class: 'cls-dot', 'aria-hidden': 'true' }),
    h('div', { class: 'mini-main' },
      h('a', { href: communityHash(c.id), class: hasName(c) ? 'mini-link' : 'mini-link is-unlabelled' }, displayName(c)),
      ...meta),
    ...extra);
}

/** True when a prompt carries the model's top tokens (base, ablated or only); a local release may have none. */
function hasDistributions(p) {
  return [p.base, p.ablated, p.only].some((x) => Array.isArray(x) && x.length);
}

/**
 * The server's note on how much of the release an answer covers (null when it covers all: the
 * communities whose detail file the release does not publish are complete as they are).
 */
function coverageNote(res) {
  if (!res || !res.note) return null;
  return notice('info', null, h('p', null, serverNote(res.note)));
}

export function communityPage(id, ctx) {
  const el = h('article', { class: 'view view-community', 'aria-busy': 'true' });
  const controller = new AbortController();
  const { signal } = controller;
  const data = { detail: null, summary: null, error: null };
  const extra = { similar: undefined, similarNote: null, similarErr: null, overlap: undefined, overlapErr: null };
  const prompts = { sort: 'nec', limit: PROMPTS_FIRST };
  let covIndex = null;
  let printing = false;

  async function load() {
    renderLoading();
    data.detail = null;
    data.summary = null;
    data.error = null;
    extra.overlap = undefined;
    extra.overlapErr = null;
    // The index entry first: it never downloads anything, says whether the detail file is
    // mirrored, and answers unknown ids with the server's 404.
    let summary = null;
    try {
      summary = await api(`api/v1/communities/${enc(id)}/summary`, { signal });
    } catch (err) {
      if (isAbort(err)) return;
      data.error = err;
      render();
      ctx.onTitle?.(title());
      return;
    }
    try {
      data.detail = await api(`api/v1/communities/${enc(id)}`, { params: { max_prompts: 100 }, signal });
    } catch (err) {
      if (isAbort(err)) return;
      // Whatever went wrong, the index entry is known and worth showing; the notice on it says
      // why the rest is missing (404: the release has no detail file; 409: not mirrored...).
      data.error = err;
      data.summary = summary;
      // ... and offers to mirror the community: as the server allows it now, for a file it did not download
      // (not mirrored) or could not store (its data directory may have turned read-only since the page loaded)
      if (!isLocal() && (err.code === 'not_mirrored' || err.code === 'storage')) {
        await refreshStatus();
        if (signal.aborted) return;
      }
    }
    render();
    ctx.onTitle?.(title());
    if (data.detail || data.summary) {
      loadSimilar();
      if (data.detail) loadOverlap();
      else {
        extra.overlapErr = { status: 409, detail: t('c.overlapNoDetail') };
        renderOverlap();
      }
    }
  }

  async function loadSimilar() {
    try {
      let note = null; // why an empty list is empty (X-NC-Note)
      extra.similar = await api('api/v1/similar', { params: { community: id, top: 8 }, signal, onHeaders: (hd) => { note = hd.get('X-NC-Note'); } });
      extra.similarNote = note;
      extra.similarErr = null;
    } catch (err) {
      if (isAbort(err)) return;
      extra.similarErr = err;
    }
    renderSimilar();
  }

  async function loadOverlap() {
    try {
      extra.overlap = await api(`api/v1/communities/${enc(id)}/overlap`, { params: { top: 10 }, signal });
      extra.overlapErr = null;
    } catch (err) {
      if (isAbort(err)) return;
      extra.overlapErr = err;
    }
    renderOverlap();
  }

  function title() {
    const c = data.detail || data.summary;
    // "unlabelled community 7" names its id already
    return showControls(c ? (hasName(c) ? `${c.name} · #${c.id}` : displayName(c)) : `#${id}`);
  }

  // ------------------------------------------------------------------ rendering

  function renderLoading() {
    el.setAttribute('aria-busy', 'true');
    replace(el, backNav(), h('div', { class: 'c-loading' }, h('p', { class: 'muted', role: 'status' }, t('c.loading')), skeleton(4, 'sk-head'), skeleton(6)));
  }

  function backNav() {
    const a = h('a', { class: 'back', href: ctx.backHref() }, icon('back', 16), h('span', null, t('c.back')));
    a.addEventListener('click', (ev) => {
      if (ev.button !== 0 || ev.metaKey || ev.ctrlKey || ev.shiftKey || ev.altKey) return;
      if (ctx.goBack()) ev.preventDefault();
    });
    return h('nav', { class: 'crumbs', 'aria-label': t('c.breadcrumb') }, a);
  }

  function render() {
    el.setAttribute('aria-busy', 'false');
    const c = data.detail || data.summary;
    if (!c) {
      // the index has no such community (404) or the id is malformed (400): trying again cannot help
      const status = data.error && data.error.status;
      const final = status === 404 || status === 400;
      replace(el, backNav(), errorBox(data.error, final ? null : () => load(), { title: status === 404 ? t('c.unknown') : null }));
      return;
    }
    const info = ctx.getInfo() || {};
    const th = thresholds(info, data.detail && data.detail.tests);
    const parts = [backNav(), header(c), tiles(c, th)];
    if (data.detail) {
      const d = data.detail;
      parts.push(
        jumpNav(),
        statsSection(d, th),
        testsSection(d, th),
        neuronsSection(d),
        familySection(d),
        coverageSection(d),
        promptsSection(d, th),
      );
    } else {
      parts.push(fallbackSection(c), statsSection(c, th), exampleSection(c));
    }
    parts.push(
      section('similar', t('c.similar'), h('p', { class: 'sec-intro' }, t('c.similarIntro')), h('div', { id: 'similar-box' })),
      section('overlap', t('c.overlap'), h('p', { class: 'sec-intro' }, t('c.overlapIntro')), h('div', { id: 'overlap-box' })),
    );
    replace(el, ...parts.filter(Boolean));
    renderSimilar();
    renderOverlap();
  }

  function header(c) {
    const marks = [];
    if (c.curated) marks.push(h('span', { class: 'mark-tag', 'data-tip': `${t('card.curatedTip')}: ${c.curated}`, tabindex: '0' }, icon('star', 13), t('card.curated')));
    // every detail file of a local release is in its directory: "mirrored" would say nothing there
    if (c.mirrored && !isLocal()) marks.push(h('span', { class: 'mark-tag', 'data-tip': t('card.mirroredTip'), tabindex: '0' }, icon('disk', 13), t('card.mirrored')));
    const d = data.detail;
    const tax = d && d.taxonomy ? taxonomy(d.taxonomy) : null;
    const gamma = fmtGamma(c.gamma);
    return h('header', { class: 'c-head', style: { '--cls': classColor(c.class_id) } },
      h('div', { class: 'c-kicker' },
        classBadge(c.class_id, className(c.class_id, c.class_name)),
        gamma ? h('span', { class: 'card-gamma', 'data-tip': t('card.gammaTip'), tabindex: '0' }, `γ ${gamma}`) : null,
        h('span', { class: 'mono muted' }, `#${c.id}`),
        ...marks),
      h('h1', { class: hasName(c) ? 'c-title' : 'c-title is-unlabelled', tabindex: '-1' }, displayName(c)),
      d && d.description ? h('p', { class: 'c-desc' }, d.description) : null,
      tax,
      actions(c));
  }

  function taxonomy(tx) {
    const items = [
      ['level1', t('tax.level1')],
      ['primary', t('tax.primary')],
      ['secondary', t('tax.secondary')],
      ['function', t('tax.function')],
    ].filter(([k]) => tx[k]);
    if (!items.length) return null;
    return h('div', { class: 'c-tax' },
      h('span', { class: 'c-tax-title' }, t('tax.title')),
      h('dl', null, items.map(([k, label]) => h('div', { class: 'tax-item' },
        h('dt', null, label), h('dd', { class: k === 'function' ? 'mono' : null }, String(tx[k]))))));
  }

  function actions(c) {
    const explorer = safeUrl(c.url);
    const hasDetail = !!data.detail;
    const json = keyedLink(h('a', { class: 'btn btn-small', href: hasDetail ? `api/v1/communities/${enc(c.id)}` : `api/v1/communities/${enc(c.id)}/summary`, target: '_blank', rel: 'noopener' },
      icon('code', 15), h('span', null, 'JSON')));
    return h('div', { class: 'c-actions' },
      copyButton(t('act.copyId'), () => String(c.id)),
      copyButton(t('act.copyLink'), () => location.href.split('#')[0] + communityHash(c.id)),
      hasDetail ? copyButton(t('act.copyMd'), () => api(`api/v1/communities/${enc(c.id)}`, { params: { format: 'md', gfm: 'true' }, as: 'text' })) : null,
      explorer ? h('a', { class: 'btn btn-small', href: explorer, target: '_blank', rel: 'noopener noreferrer' }, icon('external', 15), h('span', null, t('act.explorer'))) : null,
      json,
      hasDetail ? keyedLink(h('a', { class: 'btn btn-small', href: `api/v1/communities/${enc(c.id)}?format=md&gfm=true`, target: '_blank', rel: 'noopener' }, icon('doc', 15), h('span', null, 'Markdown'))) : null,
      // This page itself, printed (styles.css @media print; every prompt is shown while printing):
      // no second page that would need the API key in its address.
      hasDetail ? h('button', { type: 'button', class: 'btn btn-small', title: t('act.printTip'), onclick: (ev) => printPage(ev.currentTarget) }, icon('print', 15), h('span', null, t('act.print'))) : null,
      h('button', { type: 'button', class: 'btn btn-small', onclick: () => jump('similar') }, icon('similar', 15), h('span', null, t('act.similar'))),
      h('button', { type: 'button', class: 'btn btn-small', onclick: () => jump('overlap') }, icon('overlap', 15), h('span', null, t('act.overlap'))));
  }

  function jump(key) {
    const sec = document.getElementById(`sec-${key}`);
    if (!sec) return;
    const reduce = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    sec.scrollIntoView({ behavior: reduce ? 'auto' : 'smooth', block: 'start' });
    sec.querySelector('.sec-title')?.focus({ preventScroll: true });
  }

  function jumpNav() {
    const items = [['tests', t('c.tests')], ['neurons', t('c.neurons')], ['coverage', t('c.coverage')], ['prompts', t('c.prompts')], ['similar', t('c.similar')], ['overlap', t('c.overlap')]];
    return h('nav', { class: 'jumpnav', 'aria-label': t('c.onThisPage') },
      h('span', { class: 'jumpnav-label' }, t('c.onThisPage')),
      ...items.map(([k, label]) => h('button', { type: 'button', class: 'linkbtn', onclick: () => jump(k) }, label)));
  }

  function tiles(c, th) {
    const ms = c.main_span || {};
    const tot = c.total || {};
    const tile = (label, value, sub, tip) =>
      h('div', { class: 'tile' },
        h('div', { class: 'tile-label' }, label, tip ? h('span', { class: 'tip-dot', 'data-tip': tip, tabindex: '0', 'aria-label': tip }, icon('info', 13)) : null),
        h('div', { class: 'tile-value' }, value),
        sub ? h('div', { class: 'tile-sub' }, sub) : null);
    return h('div', { class: 'tiles' },
      tile(t('tile.neurons'), fmtInt(c.n_neurons), tot.n_neurons != null && tot.n_neurons !== c.n_neurons ? t('tile.ofTotal', { n: fmtInt(tot.n_neurons) }) : t('tile.mainSpan'), t('tile.neuronsTip')),
      tile(t('tile.layers'), fmtInt(c.n_layers), h('span', { class: 'mono' }, spanText(c.layer_min, c.layer_max))),
      tile(t('tile.prompts'), fmtInt(c.n_prompts), ms.n_tested ? t('tile.ofTested', { n: fmtInt(ms.n_tested), pct: fmtPct(c.n_prompts / ms.n_tested, 1) }) : null, t(isLocal() ? 'tile.promptsTipLocal' : 'tile.promptsTip')),
      tile(t('tile.nec'), fmtKL(c.nec_med), t('tile.necSub', { tau: fmtNum(th.nec, 3) }), t('tile.necTip')),
      tile(t('tile.suff'), fmtKL(c.suff_med), t('tile.suffSub', { tau: fmtNum(th.suff, 3) }), t('tile.suffTip')));
  }

  // ------------------------------------------------------------------ key figures

  function statsSection(c, th) {
    const tot = c.total || {};
    const tests = (data.detail && data.detail.tests) || null;
    const row = (label, a, b) => h('tr', null, h('th', { scope: 'row' }, label), h('td', { class: 'num' }, a), h('td', { class: 'num' }, b));
    const nec = (n) => (tests && n != null ? t('stats.ofTested', { n: fmtInt(n), total: fmtInt(tests.n_tested) }) : '–');
    const table = h('table', { class: 'table stats-table' },
      h('thead', null, h('tr', null,
        h('th', { scope: 'col' }, h('span', { class: 'sr-only' }, t('stats.measure'))),
        h('th', { scope: 'col', class: 'num' }, t('stats.main'), h('br'), h('span', { class: 'mono muted' }, spanText(c.layer_min, c.layer_max))),
        h('th', { scope: 'col', class: 'num' }, t('stats.whole'), h('br'), h('span', { class: 'mono muted' }, spanText(tot.layer_min, tot.layer_max))))),
      h('tbody', null,
        row(t('stats.neurons'), fmtInt(c.n_neurons), fmtInt(tot.n_neurons)),
        row(t('stats.layers'), fmtInt(c.n_layers), fmtInt(tot.n_layers)),
        row(t('stats.prompts'), fmtInt(c.n_prompts), fmtInt(tot.n_prompts)),
        tests ? row(t('stats.necessary'), nec(tests.n_necessary_span), nec(tests.n_necessary_whole)) : null,
        row(t('stats.medNec'), fmtKL(c.nec_med), '–'),
        row(t('stats.medSuff'), fmtKL(c.suff_med), '–')));
    const d = data.detail;
    return section('stats', t('c.stats'),
      h('div', { class: 'table-scroll' }, table),
      h('p', { class: 'sec-foot muted small' }, t('stats.foot', { tauN: fmtNum(th.nec, 3), tauS: fmtNum(th.suff, 3) }),
        d && d.n_spans_evaluated ? ` ${t('stats.spans', { n: Number(d.n_spans_evaluated) })}` : ''));
  }

  // ------------------------------------------------------------------ causal tests

  function testsSection(d, th) {
    const tests = d.tests || {};
    const specs = [
      { key: 'necessity', title: t('test.nec'), tau: th.nec, name: 'τₙ', low: false, caption: t('test.necCaption') },
      { key: 'sufficiency', title: t('test.suff'), tau: th.suff, name: 'τₛ', low: true, caption: t('test.suffCaption') },
      { key: 'layer_necessity', title: t('test.layer'), tau: th.layer, name: 'τₗ', low: false, caption: t('test.layerCaption') },
    ].filter((s) => tests[s.key] && Array.isArray(tests[s.key].counts) && tests[s.key].counts.length);
    if (!specs.length) return section('tests', t('c.tests'), h('p', { class: 'muted' }, t('test.none')));
    const domain = histDomain(specs.map((s) => tests[s.key]), tests.bins);
    const n = tests.necessity ? tests.necessity.n : tests.n_necessary_span;
    return section('tests', t('c.tests'),
      h('p', { class: 'sec-intro' }, t('test.intro', { n: fmtInt(n), tested: fmtInt(tests.n_tested), tau: fmtNum(th.nec, 3) })),
      h('div', { class: 'hist-grid' }, specs.map((s) => testHistogram(tests[s.key], {
        title: s.title, tau: s.tau, tauName: s.name, passIsLow: s.low, domain, caption: s.caption, bins: tests.bins,
      }))),
      h('p', { class: 'chart-legend-line small' },
        h('span', { class: 'lg-item' }, h('span', { class: 'lg-swatch lg-pass', 'aria-hidden': 'true' }), t('hist.passBins')),
        h('span', { class: 'lg-item' }, h('span', { class: 'lg-swatch lg-fail', 'aria-hidden': 'true' }), t('hist.failBins')),
        h('span', { class: 'lg-item' }, h('span', { class: 'lg-swatch lg-ref', 'aria-hidden': 'true' }), t('hist.refLine'))));
  }

  // ------------------------------------------------------------------ neurons

  function neuronsSection(d) {
    const main = new Set((d.main_span && d.main_span.layers) || []);
    const byLayer = new Map();
    for (const n of d.neurons || []) {
      if (!byLayer.has(n.layer)) byLayer.set(n.layer, []);
      byLayer.get(n.layer).push(n);
    }
    const layers = [...byLayer.keys()].sort((a, b) => a - b);
    const layerSet = new Set(layers);
    const hubs = (d.always_on || []).filter((n) => layerSet.has(n.layer)).sort((a, b) => a.layer - b.layer || a.index - b.index);
    const rows = layers.map((l) => {
      const list = byLayer.get(l).sort((a, b) => a.index - b.index);
      const isMain = main.has(l);
      return h('li', { class: `nrow ${isMain ? 'is-main' : ''}`.trim() },
        h('span', { class: 'nrow-layer' }, `L${l}`, isMain ? h('span', { class: 'sr-only' }, ` (${t('c.mainSpanLayer')})`) : null),
        h('span', { class: 'nrow-count', 'aria-hidden': 'true' }, fmtInt(list.length)),
        h('div', { class: 'nrow-chips' }, list.map((n) => neuronChip(n))));
    });
    return section('neurons', t('c.neurons'),
      h('p', { class: 'sec-intro' }, t('c.neuronsIntro', {
        n: fmtInt((d.neurons || []).length), layers: fmtInt(layers.length), span: spanText(d.total?.layer_min ?? d.layer_min, d.total?.layer_max ?? d.layer_max),
      })),
      h('p', { class: 'chart-legend-line small' },
        h('span', { class: 'lg-item' }, h('span', { class: 'lg-swatch lg-main-layer', 'aria-hidden': 'true' }), t('c.mainSpanLayer')),
        h('span', { class: 'lg-item' }, h('span', { class: 'lg-swatch lg-other-layer', 'aria-hidden': 'true' }), t('c.otherLayer'))),
      h('ol', { class: 'nlayers' }, rows),
      h('h3', { class: 'sub-title' }, t('c.hubs')),
      hubs.length
        ? [h('p', { class: 'sec-intro' }, t('c.hubsIntro', { n: hubs.length })),
           h('div', { class: 'nrow-chips' }, hubs.map((n) => neuronChip(n, 'nchip-hub')))]
        : h('p', { class: 'muted' }, t('c.noHubs')));
  }

  // ------------------------------------------------------------------ family

  function familySection(d) {
    const fam = d.family || [];
    if (!fam.length) return null;
    const rows = fam.map((f) => {
      const self = String(f.id) === String(d.id);
      return h('tr', { class: self ? 'row-main' : null },
        h('th', { scope: 'row', class: 'nowrap' }, fmtGamma(f.gamma) ? `γ ${fmtGamma(f.gamma)}` : '–'),
        h('td', null, self
          ? h('span', null, `#${f.id} `, h('span', { class: 'muted' }, `(${t('fam.self')})`))
          : plainId(f.id) ? h('a', { href: communityHash(f.id) }, `#${f.id}`) : h('span', null, `#${f.id}`)),
        h('td', { class: 'num' }, fmtInt(f.n_neurons)),
        h('td', { class: 'num' }, fmtInt(f.n_prompts)),
        h('td', null, f.canonical ? h('span', { class: 'canon' }, icon('star', 13), ' ', t('fam.canonical')) : ''));
    });
    return section('family', t('c.family'),
      h('p', { class: 'sec-intro' }, fam.length === 1 ? t('fam.single') : t('fam.intro')),
      h('div', { class: 'table-scroll' }, h('table', { class: 'table table-compact' },
        h('thead', null, h('tr', null, h('th', { scope: 'col' }, 'γ'), h('th', { scope: 'col' }, t('fam.community')), h('th', { scope: 'col', class: 'num' }, t('fam.neurons')), h('th', { scope: 'col', class: 'num' }, t('fam.prompts')), h('th', { scope: 'col' }, h('span', { class: 'sr-only' }, t('fam.canonical'))))),
        h('tbody', null, rows))));
  }

  // ------------------------------------------------------------------ coverage

  function coverageSection(d) {
    const covs = (d.coverage || []).filter((cv) => cv && Array.isArray(cv.cells) && cv.cells.length);
    if (!covs.length) return section('coverage', t('c.coverage'), h('p', { class: 'muted' }, t('cov.none')));
    if (covIndex == null || covIndex >= covs.length) {
      const own = covs.findIndex((cv) => String(cv.id) === String(d.id));
      covIndex = own >= 0 ? own : 0;
    }
    const host = h('div', { class: 'cov-host' });
    const draw = () => {
      const cv = covs[covIndex];
      const own = String(cv.id) === String(d.id);
      const ms = own && d.main_span && d.main_span.layers && d.main_span.layers.length ? d.main_span.layers : null;
      replace(host, coverageMap(cv, { mainFirst: ms ? ms[0] : null, mainLast: ms ? ms[ms.length - 1] : null }));
    };
    draw();
    const picker = covs.length > 1
      ? segmented({
          label: t('cov.pick'),
          options: covs.map((cv, i) => ({ value: i, label: fmtGamma(cv.gamma) ? `γ ${fmtGamma(cv.gamma)}` : `#${cv.id}` })),
          value: covIndex,
          onChange: (v) => {
            covIndex = Number(v);
            draw();
          },
        })
      : null;
    return section('coverage', t('c.coverage'), h('p', { class: 'sec-intro' }, t('cov.intro')), picker, host);
  }

  // ------------------------------------------------------------------ prompts

  function promptsSection(d, th) {
    const all = d.prompts || [];
    if (!all.length) return section('prompts', t('c.prompts'), h('p', { class: 'muted' }, t('pr.none')));
    const list = h('ol', { class: 'pcards' });
    const status = h('p', { class: 'muted small', 'aria-live': 'polite' });
    const moreBox = h('div', { class: 'pmore' });
    const sortSel = h('select', { class: 'select', id: 'prompt-sort' },
      [['nec', t('pr.sortNec')], ['suff', t('pr.sortSuff')], ['layer', t('pr.sortLayer')], ['file', t('pr.sortFile')]]
        .map(([v, label]) => h('option', { value: v }, label)));
    sortSel.value = prompts.sort;
    sortSel.addEventListener('change', () => {
      prompts.sort = sortSel.value;
      draw(false);
    });
    const sorted = () => {
      const arr = all.map((p, i) => ({ p, i }));
      const key = prompts.sort;
      const val = (x) => (key === 'nec' ? x.p.nec : key === 'suff' ? x.p.suff : key === 'layer' ? x.p.layer_nec : null);
      if (key !== 'file') {
        const dir = key === 'suff' ? 1 : -1;
        arr.sort((a, b) => {
          const va = val(a);
          const vb = val(b);
          if (va == null && vb == null) return a.i - b.i;
          if (va == null) return 1;
          if (vb == null) return -1;
          return (va - vb) * dir || a.i - b.i;
        });
      }
      return arr.map((x) => x.p);
    };
    const draw = (keepFocus) => {
      const arr = sorted();
      const limit = printing ? arr.length : Math.min(prompts.limit, arr.length);
      const before = list.children.length;
      clear(list);
      arr.slice(0, limit).forEach((p) => list.appendChild(promptCard(p, th)));
      status.textContent = t('pr.showing', { n: fmtInt(limit), total: fmtInt(arr.length) });
      clear(moreBox);
      if (limit < arr.length) {
        moreBox.append(
          h('button', { type: 'button', class: 'btn', onclick: () => { prompts.limit += PROMPTS_STEP; draw(true); } }, icon('down', 15), h('span', null, t('pr.more', { n: fmtInt(Math.min(PROMPTS_STEP, arr.length - limit)) }))),
          h('button', { type: 'button', class: 'btn btn-quiet', onclick: () => { prompts.limit = arr.length; draw(true); } }, h('span', null, t('pr.all', { n: fmtInt(arr.length) }))));
      }
      if (limit > PROMPTS_FIRST) {
        moreBox.appendChild(h('button', { type: 'button', class: 'btn btn-quiet', onclick: () => {
          prompts.limit = PROMPTS_FIRST;
          draw(false);
          document.getElementById('sec-prompts')?.scrollIntoView({ block: 'start' });
          document.getElementById('sec-prompts-h')?.focus({ preventScroll: true });
        } }, h('span', null, t('pr.fewer'))));
      }
      if (keepFocus && before < list.children.length) list.children[before]?.querySelector('.pcard-id')?.focus();
    };
    draw(false);
    const sec = section('prompts', t('c.prompts'),
      h('p', { class: 'sec-intro' }, t(isLocal() ? 'pr.introLocal' : 'pr.intro', { n: fmtInt(d.n_prompts), file: fmtInt(d.n_prompts_in_file ?? all.length) })),
      h('div', { class: 'ptools' }, h('label', { for: 'prompt-sort', class: 'sort-label' }, t('pr.sort')), sortSel, status),
      h('p', { class: 'pr-legend small muted' }, promptLegend(all)),
      list, moreBox);
    sec._redraw = () => draw(false);
    return sec;
  }

  /** The legend of the prompt cards: how the context is shown, and whether the model's top tokens are there. */
  function promptLegend(all) {
    const dist = all.some(hasDistributions);
    if (tokenIds()) return `${t('pr.legendIds')} ${t(dist ? 'pr.legendTop3' : 'pr.legendNoTop3')}`;
    return t(dist ? 'pr.legend' : 'pr.legendNoDist');
  }

  function topList(items, target, label) {
    const list = (items || []).slice(0, 3);
    if (!list.length) return h('p', { class: 'muted small' }, '–');
    return h('ol', { class: 'top3', 'aria-label': label }, list.map((it) => {
      const hit = target != null && it.token === target;
      return h('li', { class: hit ? 'is-target' : null },
        tokenEl(it.token, { eod: t('prompt.eod') }),
        probMeter(it.p),
        h('span', { class: 'p' }, fmtFixed(it.p, 2)),
        hit ? h('span', { class: 'sr-only' }, ` (${t('pr.isTarget')})`) : null);
    }));
  }

  function klValue(label, value, tau, low, tip) {
    const pass = verdict(value, tau, low);
    return h('span', { class: `kl ${pass == null ? '' : pass ? 'is-pass' : 'is-fail'}`.trim(), 'data-tip': tip, tabindex: '0' },
      h('span', { class: 'kl-label' }, label),
      h('span', { class: 'kl-val' }, fmtKL(value)),
      pass == null ? null : h('span', { class: 'kl-mark' }, icon(pass ? 'check' : 'cross', 13), h('span', { class: 'sr-only' }, pass ? t('kl.pass') : t('kl.fail'))));
  }

  function promptCard(p, th) {
    const ids = tokenIds();
    const [head, last, trail] = splitContext(p.text || '', { ids });
    const target = p.target ?? '';
    const after = String(p.after || '');
    let rest = target && after.startsWith(target) ? after.slice(target.length) : after;
    if (rest.length > 40) {
      // token ids are cut after a whole id (⟨…⟩), never inside one
      const cut = ids ? rest.lastIndexOf('⟩', 40) + 1 : 40;
      rest = `${rest.slice(0, cut > 0 ? cut : 40)}…`;
    }
    return h('li', { class: 'pcard' },
      h('div', { class: 'pcard-head' },
        h('span', { class: 'pcard-id mono', tabindex: '-1' }, p.id),
        h('span', { class: 'pcard-kls' },
          klValue(t('kl.nec'), p.nec, th.nec, false, t('kl.necTip', { tau: fmtNum(th.nec, 3) })),
          klValue(t('kl.suff'), p.suff, th.suff, true, t('kl.suffTip', { tau: fmtNum(th.suff, 3) })),
          klValue(t('kl.layer'), p.layer_nec, th.layer, false, t('kl.layerTip', { tau: fmtNum(th.layer, 3) })))),
      promptText('p', { class: 'pcard-context' },
        p.cut ? h('span', { class: 'muted' }, '…') : null,
        contextFrag(head), h('mark', { class: 'ctx-last' }, contextFrag(last)), contextFrag(trail)),
      h('p', { class: 'pcard-next' },
        h('span', { class: 'muted' }, t('pr.next')), ' ', tokenEl(target, { cls: 'tok-target', eod: t('prompt.eod') }),
        rest ? promptText('span', { class: 'pcard-after' }, ' ', contextFrag(rest)) : null),
      // the model's top 3 with and without the community; a local release built without them has none
      hasDistributions(p)
        ? h('div', { class: 'pcard-cols' },
            h('div', { class: 'tcol' }, h('h4', { class: 'tcol-title' }, t('pr.base')), topList(p.base, target, t('pr.base'))),
            h('div', { class: 'tcol' }, h('h4', { class: 'tcol-title' }, t('pr.ablated'), ' ', h('span', { class: 'muted' }, t('pr.ablatedSub'))), topList(p.ablated, target, t('pr.ablated'))),
            h('div', { class: 'tcol' }, h('h4', { class: 'tcol-title' }, t('pr.only'), ' ', h('span', { class: 'muted' }, t('pr.onlySub'))), topList(p.only, target, t('pr.only'))))
        : null);
  }

  // ------------------------------------------------------------------ fallback without the detail file

  function fallbackSection(c) {
    const err = data.error || {};
    if (isLocal()) {
      // A local release reads its own directory: nothing to mirror or download.  A detail file
      // missing (404) or damaged there needs the release built again, and the server restarted;
      // anything else (a key, too many requests) is said as it is, with "try again" where it helps.
      const broken = err.status === 404 || err.code === 'damaged';
      const again = !broken && [0, 429, 502, 503, 504].includes(err.status)
        ? h('p', { class: 'notice-actions' }, h('button', { type: 'button', class: 'btn btn-small', onclick: () => load() }, t('retry')))
        : null;
      const why = err.detail || err.message;
      // the server says which file is missing or damaged; the title above says what that means here
      return notice('warn', t(broken ? 'c.noDetailLocal' : 'c.noDetail'), h('p', null, t(broken ? 'c.noDetailLocalText' : 'c.noDetailText')),
        why ? h('p', { class: 'notice-detail' }, broken ? why : `${errorTitle(err)}: ${why}`) : null,
        again);
    }
    if (err.status === 404) {
      // The index lists the community, but Goodfire publishes no detail file for it: mirroring
      // cannot help (an unknown id never gets here: its index entry would be missing too).
      return notice('info', t('c.noDetailRelease'), h('p', null, t('c.noDetailReleaseText')),
        err.detail ? h('p', { class: 'notice-detail' }, err.detail) : null);
    }
    const info = ctx.getInfo() || {};
    const offline = isOffline() || !!info.offline;
    const why = err.code === 'not_mirrored'
      ? notMirroredWhy(err, offline)
      : h('p', { class: 'notice-detail' }, `${errorTitle(err)}: ${err.detail || err.message || ''}`);
    const msg = h('p', { class: 'notice-detail', 'aria-live': 'polite' });
    const btn = h('button', { type: 'button', class: 'btn btn-small btn-primary' }, icon('download', 15), h('span', null, t('c.mirrorThis')));
    const note = h('span', { class: 'muted small' }); // why the button is disabled, as the server says
    /**
     * The button as the server allows mirror jobs now: disabled where it runs none, with the reason beside it,
     * unless the message below says that already (`said`: after a job it refused).
     */
    const allow = (said = '') => {
      const refused = offline ? t('mirror.offline') : mirrorRefusal();
      btn.disabled = !!refused;
      note.textContent = refused && refused !== said ? refused : '';
      note.hidden = !note.textContent;
    };
    allow();
    const again = [0, 429, 502, 503, 504].includes(err.status)
      ? h('button', { type: 'button', class: 'btn btn-small', onclick: () => load() }, t('retry'))
      : null;
    btn.addEventListener('click', async () => {
      btn.disabled = true;
      btn.lastChild.textContent = t('c.mirroring');
      replace(msg);
      let job;
      try {
        job = await mirrorIds([String(c.id)]);
      } catch (e) {
        const said = mirrorError(e);
        replace(msg, said);
        btn.lastChild.textContent = t('c.mirrorThis');
        // refused for good: the server may have stopped taking jobs since the page asked (its data directory
        // turned read-only); then the button is disabled, and the message says why
        if (e && e.status === 403) await refreshStatus();
        allow(said);
        return;
      }
      // A job ends as "done" also when the file is missing from the release or could not be
      // fetched: success is the file in the mirror (the index entry says so), or, when that
      // cannot be asked, a file that the job actually fetched.
      const rep = job.report || {};
      let mirrored = null;
      try {
        mirrored = !!(await api(`api/v1/communities/${enc(c.id)}/summary`, { signal })).mirrored;
      } catch (e) {
        if (isAbort(e)) return;
      }
      if (mirrored ?? (job.state === 'done' && Number(rep.fetched) > 0)) {
        toast(t('c.mirrored'), { kind: 'ok' });
        load();
        return;
      }
      if (job.state === 'done' && Number(rep.absent) > 0 && !Number(rep.failed)) {
        replace(msg, t('c.mirrorAbsent'));
        btn.remove(); // nothing to mirror
        return;
      }
      const reason = job.error || (Array.isArray(rep.errors) && rep.errors[0]) || '';
      replace(msg, job.state === 'cancelled' ? t('mirror.cancelled') : `${t('mirror.failed')}${reason ? `: ${reason}` : ''}`);
      btn.lastChild.textContent = t('c.mirrorThis');
      allow();
    });
    return notice('warn', t('c.noDetail'),
      h('p', null, t('c.noDetailText')),
      why,
      h('p', { class: 'notice-actions' }, btn, again, note),
      msg);
  }

  function exampleSection(c) {
    const ex = c.example;
    if (!ex || !ex.prompt) return null;
    const [head, last, trail] = splitContext(ex.prompt, { ids: tokenIds() });
    return section('example', t('c.example'),
      h('div', { class: 'pcard pcard-solo' },
        promptText('p', { class: 'pcard-context' }, ex.cut ? h('span', { class: 'muted' }, '…') : null, contextFrag(head), h('mark', { class: 'ctx-last' }, contextFrag(last)), contextFrag(trail)),
        h('p', { class: 'pcard-next' }, h('span', { class: 'muted' }, t('pr.next')), ' ', tokenEl(ex.next, { cls: 'tok-target', eod: t('prompt.eod') })),
        ex.base && ex.ablated
          ? h('p', { class: 'ex-flip' },
              h('span', { class: 'muted' }, t('card.ablated')), ' ', tokenEl(ex.ablated.token, { cls: 'tok-ablated', eod: t('prompt.eod') }), ' ', h('span', { class: 'mono small' }, fmtFixed(ex.ablated.p, 2)),
              h('span', { class: 'muted' }, ` · ${t('card.clean')} `), tokenEl(ex.base.token, { eod: t('prompt.eod') }), ' ', h('span', { class: 'mono small' }, fmtFixed(ex.base.p, 2)))
          : null));
  }

  // ------------------------------------------------------------------ similar / overlapping

  function renderSimilar() {
    const box = el.querySelector('#similar-box');
    if (!box) return;
    if (extra.similarErr) return replace(box, errorBox(extra.similarErr, () => loadSimilar()));
    if (extra.similar === undefined) return replace(box, skeleton(3));
    const list = extra.similar || [];
    const c = data.detail || data.summary;
    // similarity compares labels and descriptions: the server says why nothing is alike (X-NC-Note),
    // e.g. a community without a label or description has nothing to compare
    if (!list.length) {
      const why = extra.similarNote ? serverNote(extra.similarNote) : t(c && !hasName(c) ? 'c.similarNoLabel' : 'c.similarNone');
      return replace(box, h('p', { class: 'muted' }, why));
    }
    replace(box, h('ol', { class: 'minis' }, list.map((s) => miniRow(s.community, {},
      h('span', { class: 'mini-score', 'data-tip': t('c.similarTip'), tabindex: '0' },
        h('span', { class: 'mini-score-val' }, fmtFixed(s.score, 2)), meter(s.score, { label: t('c.similarity') }))))));
  }

  function renderOverlap() {
    const box = el.querySelector('#overlap-box');
    if (!box) return;
    if (extra.overlapErr) {
      const err = extra.overlapErr;
      return replace(box, err.status === 409 ? notice('info', t('c.overlapNeedsDetail'), h('p', { class: 'notice-detail' }, err.detail)) : errorBox(err, () => loadOverlap()));
    }
    if (extra.overlap === undefined) return replace(box, skeleton(3));
    const res = extra.overlap || {};
    const list = res.neighbours || [];
    const note = coverageNote(res);
    // a local release whose detail files cannot all be read: only the readable ones were compared (the note)
    const none = !isLocal() ? 'c.overlapNone' : res.note ? 'c.overlapNonePartialLocal' : 'c.overlapNoneLocal';
    if (!list.length) return replace(box, note, h('p', { class: 'muted' }, t(none)));
    replace(box, note, h('ol', { class: 'minis' }, list.map((nb) => miniRow(nb.community, { whole: true },
      h('div', { class: 'mini-overlap' },
        h('span', { class: 'mini-score-val' }, t('c.shared', { n: Number(nb.shared) })),
        h('span', { class: 'muted small' }, `Jaccard ${fmtFixed(nb.jaccard, 2)} · ${t('c.containment')} ${fmtFixed(nb.containment, 2)}`),
        sharedChips(nb))))));
  }

  /** The first shared neurons as links; "+N" counts the rest of all shared ones (the answer lists at most 12). */
  function sharedChips(nb) {
    const refs = Array.isArray(nb.shared_neurons) ? nb.shared_neurons.slice(0, 8) : [];
    if (!refs.length) return null;
    const total = Number.isFinite(Number(nb.shared)) ? Number(nb.shared) : nb.shared_neurons.length;
    const more = total - refs.length;
    return h('div', { class: 'nrow-chips' }, refs.map((ref) => h('a', { class: 'nchip', href: neuronHash(ref) }, ref)),
      more > 0 ? h('span', { class: 'muted small' }, `+${fmtInt(more)}`) : null);
  }

  // ------------------------------------------------------------------ printing

  function beforePrint() {
    printing = true;
    el.querySelector('#sec-prompts')?._redraw?.();
  }
  function afterPrint() {
    printing = false;
    el.querySelector('#sec-prompts')?._redraw?.();
  }
  window.addEventListener('beforeprint', beforePrint);
  window.addEventListener('afterprint', afterPrint);

  load();

  return {
    el,
    title,
    focus() {
      el.querySelector('h1')?.focus({ preventScroll: true });
    },
    rerender() {
      if (data.detail || data.summary || data.error) render();
    },
    reload: () => load(),
    destroy() {
      controller.abort();
      window.removeEventListener('beforeprint', beforePrint);
      window.removeEventListener('afterprint', afterPrint);
    },
  };
}

