// Charts drawn as inline SVG: the three test histograms, the sub-span coverage heat map, the
// layer strip of a card and the small probability meters of a prompt.
//
// Conventions (one system for every chart on the page):
//   - one hue per chart; marks that matter in the accent, context in a recessive gray;
//   - hairline, solid gridlines; a threshold is a dashed reference line that carries its name and number;
//   - every mark answers to hover, the whole chart to the keyboard (one tab stop, arrow keys);
//   - every chart has a table view, so no value is reachable through the tooltip only;
//   - colours come from CSS custom properties (styles.css), so light and dark themes are both selected
//     steps, and a theme switch repaints without redrawing.

import { h, svg, append, clear, fmtInt, fmtKL, fmtPct, fmtCompact, fmtNum, spanText } from './dom.js';
import { t } from './i18n.js';
import { showTipFor, hideTip } from './ui.js';

const r2 = (x) => Math.round(x * 100) / 100;

// --------------------------------------------------------------------------- shared pieces

/** Clean tick step for a 0..max axis with about `n` intervals. */
function niceStep(max, n = 2) {
  if (!(max > 0)) return 1;
  const raw = max / n;
  const mag = 10 ** Math.floor(Math.log10(raw));
  const norm = raw / mag;
  const step = norm <= 1 ? 1 : norm <= 2 ? 2 : norm <= 2.5 ? 2.5 : norm <= 5 ? 5 : 10;
  return Math.max(1, step * mag);
}

/** The y scale with the least headroom above `max`, using 2 to 4 clean intervals. */
function niceScale(max) {
  let best = null;
  for (const n of [2, 3, 4]) {
    const step = niceStep(max, n);
    const top = Math.max(step, Math.ceil(max / step) * step);
    if (top / step > 4) continue;
    if (!best || top < best.top) best = { step, top };
  }
  return best || { step: niceStep(max, 2), top: Math.max(1, max) };
}

/** Keyboard exploration of a chart: one tab stop, arrow keys move between marks. */
function explorable(plot, live, { count, start, move, describe, anchor, onEnter }) {
  let active = -1;
  const show = (i) => {
    active = i;
    plot.querySelectorAll('.is-active').forEach((el) => el.classList.remove('is-active'));
    const target = anchor(i);
    if (!target) return;
    target.closest('.mark')?.classList.add('is-active');
    const text = describe(i);
    showTipFor(target, text);
    live.textContent = text;
  };
  plot.addEventListener('focus', () => {
    if (count() > 0) show(active >= 0 ? active : start());
  });
  plot.addEventListener('blur', () => {
    plot.querySelectorAll('.is-active').forEach((el) => el.classList.remove('is-active'));
    hideTip();
  });
  plot.addEventListener('keydown', (ev) => {
    if (!count()) return;
    if (ev.key === 'Escape') {
      hideTip();
      return;
    }
    if ((ev.key === 'Enter' || ev.key === ' ') && onEnter) {
      ev.preventDefault();
      onEnter(active);
      show(active);
      return;
    }
    const next = move(active, ev.key);
    if (next == null) return;
    ev.preventDefault();
    show(next);
  });
  return { show };
}

function tableView(summaryText, head, rows, { rowClass } = {}) {
  const details = h('details', { class: 'table-view no-print-toggle' });
  const summary = h('summary', null, summaryText);
  details.appendChild(summary);
  let built = false;
  const build = () => {
    if (built) return;
    built = true;
    const table = h('table', { class: 'table table-compact' },
      h('thead', null, h('tr', null, head.map((c, i) => h('th', { scope: 'col', class: i ? 'num' : null }, c)))),
      h('tbody', null, rows().map((r, ri) => h('tr', { class: rowClass ? rowClass(ri) : null },
        r.map((c, i) => (i ? h('td', { class: 'num' }, c) : h('th', { scope: 'row' }, c)))))));
    details.appendChild(h('div', { class: 'table-scroll' }, table));
  };
  details.addEventListener('toggle', () => details.open && build());
  details._build = build; // printing opens every table view
  return details;
}

// --------------------------------------------------------------------------- test histograms

/** The x range (log10 KL) of a histogram, with the release-wide default bins as fallback. */
function histRange(hist, bins) {
  const lo = hist.log_min ?? bins?.log_min ?? -3;
  const hi = hist.log_max ?? bins?.log_max ?? 1.5;
  return [Number(lo), Number(hi)];
}

/** One shared x domain for the small multiples, so their thresholds and shapes line up. */
export function histDomain(hists, bins) {
  let lo = Infinity;
  let hi = -Infinity;
  for (const hist of hists) {
    if (!hist || !hist.counts || !hist.counts.length) continue;
    const [a, b] = histRange(hist, bins);
    lo = Math.min(lo, a);
    hi = Math.max(hi, b);
  }
  if (!Number.isFinite(lo) || !(hi > lo)) return [Number(bins?.log_min ?? -3), Number(bins?.log_max ?? 1.5)];
  return [lo, hi];
}

const HW = 320;
const HH = 158;
const HM = { l: 40, r: 12, t: 26, b: 30 };

/**
 * A histogram of one test's KL values over log10-spaced bins.
 * opts: title, tau, tauName ("τₙ"), passIsLow (sufficiency passes below τ), domain, caption, testName.
 */
export function testHistogram(hist, opts) {
  const { title, tau, tauName, passIsLow = false, domain, caption } = opts;
  const counts = (hist.counts || []).map((c) => Math.max(0, Number(c) || 0));
  const k = counts.length;
  const [lo, hi] = histRange(hist, opts.bins);
  const w = k ? (hi - lo) / k : 1;
  const [dlo, dhi] = domain || [lo, hi];
  const PW = HW - HM.l - HM.r;
  const PH = HH - HM.t - HM.b;
  const x = (lg) => HM.l + ((lg - dlo) / (dhi - dlo)) * PW;
  const yBase = HM.t + PH;
  const total = counts.reduce((a, b) => a + b, 0);
  const n = hist.n ?? total;
  const maxCount = Math.max(0, ...counts);
  const { step, top: yMax } = niceScale(maxCount);
  const y = (c) => yBase - (c / yMax) * PH;
  const tauX = tau > 0 ? x(Math.log10(tau)) : null;

  const bins = counts.map((c, i) => {
    const a = 10 ** (lo + i * w);
    const b = 10 ** (lo + (i + 1) * w);
    const mid = Math.sqrt(a * b);
    const pass = tau == null ? true : passIsLow ? mid <= tau : mid >= tau;
    return { i, c, a, b, pass };
  });

  const tipOf = (bin) => {
    const share = n ? ` (${fmtPct(bin.c / n, 1)})` : '';
    const verdict = tau == null ? '' : ` · ${bin.pass ? t('hist.passes') : t('hist.fails')}`;
    return `KL ${fmtKL(bin.a)} – ${fmtKL(bin.b)}: ${fmtInt(bin.c)} ${t('unit.prompts', { n: bin.c })}${share}${verdict}`;
  };

  const plotSvg = svg('svg', {
    viewBox: `0 0 ${HW} ${HH}`, class: 'hist-svg', role: 'img',
    'aria-label': t('hist.aria', { title, median: fmtKL(hist.median), n: fmtInt(n), share: fmtPct(hist.pass_rate), op: passIsLow ? '≤' : '≥', tau: fmtNum(tau, 3) }),
  });

  // gridlines and y ticks (hairline, solid, recessive)
  for (let v = 0; v <= yMax + 1e-9; v += step) {
    const yy = r2(y(v));
    plotSvg.appendChild(svg('line', { x1: HM.l, x2: HW - HM.r, y1: yy, y2: yy, class: v === 0 ? 'ax-base' : 'ax-grid' }));
    plotSvg.appendChild(svg('text', { x: HM.l - 5, y: yy, class: 'ax-label', 'text-anchor': 'end', 'dominant-baseline': 'middle' }, fmtCompact(v)));
  }
  // x ticks at the decades inside the domain
  for (let e = Math.ceil(dlo - 1e-9); e <= Math.floor(dhi + 1e-9); e++) {
    const xx = r2(x(e));
    plotSvg.appendChild(svg('line', { x1: xx, x2: xx, y1: yBase, y2: yBase + 4, class: 'ax-base' }));
    plotSvg.appendChild(svg('text', { x: xx, y: yBase + 14, class: 'ax-label', 'text-anchor': 'middle' }, fmtNum(10 ** e, 3)));
  }
  plotSvg.appendChild(svg('text', { x: HW - HM.r, y: HH - 3, class: 'ax-title', 'text-anchor': 'end' }, t('hist.axis')));

  // bars: 2-unit surface gap between neighbours, rounded data end, square at the baseline
  const marks = svg('g', { class: 'marks' });
  const anchors = [];
  for (const bin of bins) {
    const x0 = x(lo + bin.i * w);
    const x1 = x(lo + (bin.i + 1) * w);
    const gap = x1 - x0 > 5 ? 2 : 1;
    const bw = Math.max(0.6, x1 - x0 - gap);
    const g = svg('g', { class: `mark bin ${bin.pass ? 'is-pass' : 'is-fail'}` });
    if (bin.c > 0) {
      const top = y(bin.c);
      const hgt = Math.max(0.8, yBase - top);
      const rr = Math.min(3, bw / 2, hgt);
      const xl = r2(x0 + gap / 2);
      const xr = r2(x0 + gap / 2 + bw);
      const yt = r2(yBase - hgt);
      g.appendChild(svg('path', {
        class: 'bar',
        d: `M${xl},${r2(yBase)}V${r2(yt + rr)}Q${xl},${yt} ${r2(xl + rr)},${yt}H${r2(xr - rr)}Q${xr},${yt} ${xr},${r2(yt + rr)}V${r2(yBase)}Z`,
      }));
    }
    // the hit target is the whole column, not only the painted bar
    const hit = svg('rect', { class: 'hit', x: r2(x0), y: HM.t, width: r2(Math.max(1, x1 - x0)), height: PH, 'data-tip': tipOf(bin) });
    g.appendChild(hit);
    anchors[bin.i] = hit;
    marks.appendChild(g);
  }
  plotSvg.appendChild(marks);

  // threshold: dashed reference line in the secondary ink, with its name and number, plus the pass share
  if (tauX != null && tauX >= HM.l - 1 && tauX <= HW - HM.r + 1) {
    const tx = r2(tauX);
    plotSvg.appendChild(svg('line', { x1: tx, x2: tx, y1: HM.t - 6, y2: yBase, class: 'ref-line' }));
    // the pass share sits on the passing side of the line, the threshold's name on the other
    const passSideRight = !passIsLow;
    const shareText = `${fmtPct(hist.pass_rate)} ${passIsLow ? '≤' : '≥'} ${tauName}`;
    const nameText = `${tauName} = ${fmtNum(tau, 3)}`;
    const place = (text, right, cls) =>
      plotSvg.appendChild(svg('text', { x: r2(tauX + (right ? 4 : -4)), y: HM.t - 10, class: cls, 'text-anchor': right ? 'start' : 'end' }, text));
    if (hist.pass_rate != null) {
      place(shareText, passSideRight, 'ref-share');
      place(nameText, !passSideRight, 'ref-label');
    } else {
      place(nameText, HW - HM.r - tauX > 70, 'ref-label');
    }
  }

  const live = h('div', { class: 'sr-only', 'aria-live': 'polite' });
  const plot = h('div', { class: 'chart-plot', tabindex: '0', role: 'group', 'aria-label': t('chart.explore', { title }) }, plotSvg);
  const filled = bins.filter((b) => b.c > 0).map((b) => b.i);
  explorable(plot, live, {
    count: () => filled.length,
    start: () => {
      let best = filled[0];
      for (const i of filled) if (counts[i] > counts[best]) best = i;
      return best;
    },
    move: (cur, key) => {
      const pos = filled.indexOf(cur);
      if (key === 'ArrowRight' || key === 'ArrowUp') return filled[Math.min(filled.length - 1, pos + 1)];
      if (key === 'ArrowLeft' || key === 'ArrowDown') return filled[Math.max(0, pos - 1)];
      if (key === 'Home') return filled[0];
      if (key === 'End') return filled[filled.length - 1];
      return null;
    },
    describe: (i) => tipOf(bins[i]),
    anchor: (i) => anchors[i],
  });

  const meta = [
    `${t('hist.median')} ${fmtKL(hist.median)}`,
    `n = ${fmtInt(n)}`,
  ];
  const table = tableView(t('chart.table'), [t('hist.colRange'), t('unit.prompts', { n: 2 }), t('hist.colShare'), t('hist.colVerdict')],
    () => bins.filter((b) => b.c > 0).map((b) => [`${fmtKL(b.a)} – ${fmtKL(b.b)}`, fmtInt(b.c), n ? fmtPct(b.c / n, 1) : '–', b.pass ? t('hist.passes') : t('hist.fails')]));

  return h('figure', { class: 'chart hist' },
    h('figcaption', { class: 'chart-head' },
      h('span', { class: 'chart-title' }, title),
      h('span', { class: 'chart-meta' }, meta.join(' · '))),
    plot,
    live,
    caption ? h('p', { class: 'chart-caption' }, caption) : null,
    table);
}

// --------------------------------------------------------------------------- coverage heat map

const CELL = 24;
const PITCH = 26; // CELL + the 2-unit surface gap
const CML = 54;
const CMT = 42;
const STEPS = 12; // sequential ramp steps q0..q12 (styles.css)

/**
 * Prompts explained on every contiguous sub-span first..last of the community's layers.
 * Rows: first layer of the span, columns: last layer; the main span is outlined.
 * opts: mainFirst, mainLast (layer numbers or null).
 */
export function coverageMap(cov, opts = {}) {
  const layers = cov.layers || [];
  const n = layers.length;
  const index = new Map(layers.map((l, i) => [l, i]));
  const cells = (cov.cells || []).filter((c) => index.has(c.first) && index.has(c.last) && index.get(c.first) <= index.get(c.last));
  const byKey = new Map(cells.map((c) => [`${index.get(c.first)}-${index.get(c.last)}`, c]));
  const max = Math.max(0, ...cells.map((c) => c.n_prompts || 0));
  const mainI = opts.mainFirst != null && index.has(opts.mainFirst) ? index.get(opts.mainFirst) : null;
  const mainJ = opts.mainLast != null && index.has(opts.mainLast) ? index.get(opts.mainLast) : null;
  const hasMain = mainI != null && mainJ != null && mainI <= mainJ;
  let maxCell = null;
  for (const c of cells) if (!maxCell || (c.n_prompts || 0) > (maxCell.n_prompts || 0)) maxCell = c;

  const W = CML + n * PITCH + 6;
  const H = CMT + n * PITCH + 6;
  const step = (v) => (v > 0 && max > 0 ? Math.min(STEPS, Math.round((v / max) * STEPS)) : -1);
  const spanLabel = (i, j) => spanText(layers[i], layers[j]);
  const nLayers = (i, j) => j - i + 1;
  const tipOf = (i, j) => {
    const c = byKey.get(`${i}-${j}`);
    if (!c) return `${spanLabel(i, j)}: ${t('cov.notEvaluated')}`;
    const tested = c.n_tested ? ` ${t('cov.ofTested', { n: fmtInt(c.n_tested) })}` : '';
    const main = hasMain && i === mainI && j === mainJ ? ` · ${t('cov.main')}` : '';
    return `${spanLabel(i, j)} (${nLayers(i, j)} ${t('unit.layers', { n: nLayers(i, j) })}): ${fmtInt(c.n_prompts)} ${t('unit.prompts', { n: c.n_prompts })}${tested}${main}`;
  };

  // drawn at 1.15x its units on wide screens; on narrow ones it shrinks to 0.75x, then scrolls
  // (the minimum width goes through the CSSOM: the page's CSP refuses style attributes)
  const plotSvg = svg('svg', {
    viewBox: `0 0 ${W} ${H}`, class: 'cov-svg', role: 'img',
    width: Math.round(W * 1.15), height: Math.round(H * 1.15),
    style: { minWidth: `${Math.round(W * 0.75)}px` },
    'aria-label': t('cov.aria', { n, max: fmtInt(max), main: hasMain ? spanLabel(mainI, mainJ) : '–' }),
  });
  // axis titles and labels (text inks, never the data colour)
  plotSvg.appendChild(svg('text', { x: CML + (n * PITCH) / 2, y: 12, class: 'ax-title', 'text-anchor': 'middle' }, t('cov.axisLast')));
  const midY = CMT + (n * PITCH) / 2;
  plotSvg.appendChild(svg('text', { x: 10, y: midY, class: 'ax-title', 'text-anchor': 'middle', transform: `rotate(-90 10 ${midY})` }, t('cov.axisFirst')));
  layers.forEach((l, i) => {
    plotSvg.appendChild(svg('text', { x: CML + i * PITCH + CELL / 2, y: CMT - 8, class: 'ax-label', 'text-anchor': 'middle' }, `L${l}`));
    plotSvg.appendChild(svg('text', { x: CML - 6, y: CMT + i * PITCH + CELL / 2, class: 'ax-label', 'text-anchor': 'end', 'dominant-baseline': 'middle' }, `L${l}`));
  });

  const marks = svg('g', { class: 'marks' });
  const anchors = new Map();
  for (let i = 0; i < n; i++) {
    for (let j = i; j < n; j++) {
      const c = byKey.get(`${i}-${j}`);
      const v = c ? c.n_prompts || 0 : null;
      const q = v == null ? null : step(v);
      const g = svg('g', { class: 'mark cell', dataset: { i: String(i), j: String(j) } });
      const rect = svg('rect', {
        x: CML + j * PITCH, y: CMT + i * PITCH, width: CELL, height: CELL, rx: 3,
        class: v == null ? 'cov-none' : q < 0 ? 'cov-zero' : `cov-q${q}`,
        'data-tip': tipOf(i, j),
      });
      g.appendChild(rect);
      anchors.set(`${i}-${j}`, rect);
      // selective labels: the main span and the largest cell only
      const labelled = c && v > 0 && ((hasMain && i === mainI && j === mainJ) || c === maxCell);
      if (labelled) {
        g.appendChild(svg('text', {
          x: CML + j * PITCH + CELL / 2, y: CMT + i * PITCH + CELL / 2 + 0.5,
          class: `cov-text cov-t${q}`, 'text-anchor': 'middle', 'dominant-baseline': 'middle',
        }, fmtCompact(v)));
      }
      marks.appendChild(g);
    }
  }
  plotSvg.appendChild(marks);

  // outlines: a surface ring under an ink stroke, so they read on any cell colour
  const outline = (i, j, cls) => {
    const x0 = CML + j * PITCH - 1.5;
    const y0 = CMT + i * PITCH - 1.5;
    const gg = svg('g', { class: cls, 'pointer-events': 'none' });
    gg.appendChild(svg('rect', { x: x0, y: y0, width: CELL + 3, height: CELL + 3, rx: 4, class: 'outline-ring' }));
    gg.appendChild(svg('rect', { x: x0, y: y0, width: CELL + 3, height: CELL + 3, rx: 4, class: 'outline-ink' }));
    return gg;
  };
  if (hasMain) plotSvg.appendChild(outline(mainI, mainJ, 'cov-main'));
  let selOutline = null;

  // read-out of the selected span
  const readout = h('div', { class: 'cov-readout', 'aria-live': 'polite' });
  let sel = hasMain ? [mainI, mainJ] : maxCell ? [index.get(maxCell.first), index.get(maxCell.last)] : [0, 0];

  const renderReadout = () => {
    const [i, j] = sel;
    const c = byKey.get(`${i}-${j}`);
    const isMain = hasMain && i === mainI && j === mainJ;
    clear(readout);
    append(readout, [
      h('div', { class: 'cov-r-label' }, t('cov.selected')),
      h('div', { class: 'cov-r-span' }, spanLabel(i, j), ' ', h('span', { class: 'muted' }, `(${nLayers(i, j)} ${t('unit.layers', { n: nLayers(i, j) })})`)),
      h('div', { class: 'cov-r-layers mono' }, layers.slice(i, j + 1).map((l) => `L${l}`).join(' ')),
      c
        ? [
            h('div', { class: 'cov-r-value' }, fmtInt(c.n_prompts)),
            h('div', { class: 'cov-r-sub' }, t('cov.passAll'), c.n_tested ? [' ', t('cov.ofTested', { n: fmtInt(c.n_tested) }), c.n_tested ? ` (${fmtPct(c.n_prompts / c.n_tested, 1)})` : ''] : null),
          ]
        : h('div', { class: 'cov-r-sub' }, t('cov.notEvaluated')),
      isMain ? h('div', { class: 'cov-r-main' }, t('cov.mainLong')) : null,
      hasMain && !isMain
        ? h('button', { type: 'button', class: 'btn btn-small', onclick: () => select(mainI, mainJ) }, t('cov.backToMain'))
        : null,
    ]);
  };
  const select = (i, j) => {
    sel = [i, j];
    selOutline?.remove();
    selOutline = outline(i, j, 'cov-sel');
    plotSvg.appendChild(selOutline);
    renderReadout();
  };

  marks.addEventListener('click', (ev) => {
    const g = ev.target instanceof Element ? ev.target.closest('.cell') : null;
    if (g) select(Number(g.dataset.i), Number(g.dataset.j));
  });

  const live = h('div', { class: 'sr-only', 'aria-live': 'polite' });
  const plot = h('div', { class: 'chart-plot cov-plot', tabindex: '0', role: 'group', 'aria-label': t('cov.explore') }, plotSvg);
  // keyboard: the active cell moves inside the triangle; Enter selects it
  const key = (i, j) => i * 1000 + j;
  explorable(plot, live, {
    count: () => (n ? 1 : 0),
    start: () => key(sel[0], sel[1]),
    move: (cur, k) => {
      const i = Math.floor(cur / 1000);
      const j = cur % 1000;
      if (k === 'ArrowLeft') return key(i, Math.max(i, j - 1));
      if (k === 'ArrowRight') return key(i, Math.min(n - 1, j + 1));
      if (k === 'ArrowUp') return key(Math.max(0, i - 1), j);
      if (k === 'ArrowDown') return key(Math.min(j, i + 1), j);
      if (k === 'Home') return key(i, i);
      if (k === 'End') return key(i, n - 1);
      return null;
    },
    describe: (cur) => tipOf(Math.floor(cur / 1000), cur % 1000),
    anchor: (cur) => anchors.get(`${Math.floor(cur / 1000)}-${cur % 1000}`),
    onEnter: (cur) => select(Math.floor(cur / 1000), cur % 1000),
  });

  const legend = h('div', { class: 'chart-legend' },
    hasMain ? h('span', { class: 'lg-item' }, h('span', { class: 'lg-swatch lg-main', 'aria-hidden': 'true' }), t('cov.mainLegend')) : null,
    h('span', { class: 'lg-item' }, h('span', { class: 'lg-swatch lg-sel', 'aria-hidden': 'true' }), t('cov.selected')),
    h('span', { class: 'lg-item' },
      h('span', { class: 'lg-swatch cov-zero-sw', 'aria-hidden': 'true' }), '0'),
    h('span', { class: 'lg-item lg-scale' },
      h('span', { class: 'mono small' }, '1'),
      h('span', { class: 'lg-ramp', 'aria-hidden': 'true' }),
      h('span', { class: 'mono small' }, fmtInt(max)),
      h('span', null, t('cov.scale'))));

  const table = tableView(t('chart.table'), [t('cov.colSpan'), t('cov.colLayers'), t('cov.colPrompts'), t('cov.colTested')],
    () => cells.map((c) => [spanText(c.first, c.last), fmtInt(index.get(c.last) - index.get(c.first) + 1), fmtInt(c.n_prompts), c.n_tested != null ? fmtInt(c.n_tested) : '–']),
    { rowClass: (ri) => (hasMain && cells[ri].first === layers[mainI] && cells[ri].last === layers[mainJ] ? 'row-main' : null) });

  select(sel[0], sel[1]);
  return h('figure', { class: 'chart cov' },
    h('div', { class: 'cov-layout' },
      h('div', { class: 'cov-scroll' }, plot),
      readout),
    live,
    legend,
    table);
}

// --------------------------------------------------------------------------- small figures

/**
 * The card's layer strip: one segment per layer of the model; the layers that hold the main
 * span's neurons are filled, the rest of the span tinted.  The span is also printed as text.
 * `main`: the label names the main span (a card that also shows the whole community).
 */
export function layerStrip(c, nLayers = 30, { main = false } = {}) {
  const own = new Set(c.main_span && c.main_span.layers ? c.main_span.layers : []);
  const lo = c.layer_min;
  const hi = c.layer_max;
  if (!own.size && lo != null) for (let l = lo; l <= hi; l++) own.add(l);
  const count = Math.max(nLayers, hi != null ? hi + 1 : 0);
  const strip = h('span', {
    class: 'strip', role: 'img',
    'aria-label': t(main ? 'strip.ariaMain' : 'strip.aria', { layers: [...own].sort((a, b) => a - b).map((l) => `L${l}`).join(', ') || '–', span: spanText(lo, hi) }),
  });
  for (let l = 0; l < count; l++) {
    const state = own.has(l) ? 'on' : lo != null && l >= lo && l <= hi ? 'in' : 'off';
    strip.appendChild(h('span', { class: `strip-cell strip-${state}` }));
  }
  return strip;
}

/** A probability as a small meter (the number is always printed beside it). */
export function probMeter(p) {
  const v = Math.max(0, Math.min(1, Number(p) || 0));
  return h('span', { class: 'pbar', 'aria-hidden': 'true' }, h('span', { class: 'pbar-fill', style: { width: `${(v * 100).toFixed(1)}%` } }));
}

/** A share against a whole (mirror progress, explained prompts). */
export function meter(value, { label } = {}) {
  const v = Math.max(0, Math.min(1, Number(value) || 0));
  return h('span', { class: 'meter', role: 'meter', 'aria-valuemin': '0', 'aria-valuemax': '100', 'aria-valuenow': String(Math.round(v * 100)), 'aria-label': label || null },
    h('span', { class: 'meter-fill', style: { width: `${(v * 100).toFixed(2)}%` } }));
}
