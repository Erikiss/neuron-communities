// What js/ui.js hands its decisions (tests/web_ui.mjs) and does with their answers, run on a small DOM
// (tests/web_dom.mjs) as in a notebook's frame: the page's own code, with everything a browser would say set
// here (where each box is, which part of the frame the window shows, whether the page has the focus or is
// hidden, what window.open and window.print do, what the server answers, the time).  Checked: where a message
// that stays shows (at the control while that is in the part of the frame in sight, else at the top of that part,
// wholly in the frame), whether it takes the focus (from the reader still at that control or on none, and only
// while the page has the focus and the message is wholly in sight) and without scrolling, where it goes in the
// page (right after the reader's control, so the next Tab reaches it, and out of every container around it that
// it must not go into: a heading, a label, a form, a group, a popover, a <details>, a live region, a drawing, the
// search field's description; at the start of the shown view in <main> where that has the focus), that a message
// that takes no focus is said by a live region that was on the page before it (#announce, which index.html has, or
// the one of the open dialog), that the page shows it anew where the reader is when it draws its place anew (a new
// search, back to the list, another community, and back to the list from there: a frame later, once the page has
// given the focus back), taking the focus only where it had it then, unless a later message was asked for
// meanwhile, that it waits for an open modal dialog and gives the focus back to a popover's button, how long the
// page waits for the part of the frame in sight (SEEN_WAIT, counted only while the page is shown), when a tab counts
// as opened (openTab), how long a click lets a document that needs the key open a tab (keyedLink), printing in a
// frame, and where a short message about a control shows (at it while it is in sight, below or above it within the
// part in sight).  And js/community.js: a page that offers to mirror a community reads the server's policy anew
// before it does (after a detail file that is not mirrored or could not be stored) and after the server refused a
// job (403), so that its button is disabled where the server runs no job.  And js/search.js: a list drawn anew
// under the reader's card keeps the focus on that community's card (else on the first card), so a message there
// shows anew right after that card's heading.
// tests/test_web_ui.py runs this on the page and on copies with a wrong edit each, which it must refuse.
//
//   node tests/web_ui_dom.mjs [WEB_DIR]    (default: src/nc_interface/web)

import { readFileSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';

import { DomEvent, answer, installDom } from './web_dom.mjs';

const web = resolve(process.argv[2] || join(dirname(fileURLToPath(import.meta.url)), '..', 'src', 'nc_interface', 'web'));
const VIEW = { width: 1240, height: 900 }; // the frame's view
const env = installDom({ view: VIEW, framed: true });
const load = (name) => import(pathToFileURL(join(web, 'js', name)).href);
const ui = await load('ui.js');
const { setApiKey } = await load('api.js');
const { t, setLang } = await load('i18n.js');
const mirror = await load('mirror.js');
const { communityPage } = await load('community.js');
const { createSearchView } = await load('search.js');
setLang('en');

const problems = [];
let checks = 0;
// an element in what a check got is shown as its tag, id and classes
const named = (key, v) => (v instanceof Node ? `<${v.localName || 'text'}${v.id ? `#${v.id}` : ''}${v.className ? `.${String(v.className).trim().split(/\s+/).join('.')}` : ''}>` : v);
const json = (v) => JSON.stringify(v, named);
function check(what, got, want) {
  checks += 1;
  if (json(got) !== json(want)) problems.push(`${what}: got ${json(got)}, expected ${json(want)}`);
}

// ------------------------------------------------------------------ the page (index.html's skeleton)
const doc = document;
function el(tag, attrs = {}, ...children) {
  const x = doc.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) x.setAttribute(k, v);
  x.append(...children);
  return x;
}
const at = (x, left, top, width, height) => env.place(x, { left, top, width, height });

const glossary = at(el('button', { type: 'button', class: 'btn btn-small' }, 'Glossary'), 700, 20, 90, 32);
const langDe = at(el('button', { type: 'button', class: 'lang-btn' }, 'DE'), 800, 20, 40, 32);
const langEn = at(el('button', { type: 'button', class: 'lang-btn' }, 'EN'), 840, 20, 40, 32);
const langGroup = el('div', { class: 'lang-toggle', role: 'group', 'aria-label': 'Language' }, langDe, langEn);
const helpToggle = at(el('button', { type: 'button', class: 'iconbtn', 'aria-label': 'Help' }, '?'), 880, 20, 36, 36);
const nav = el('nav', { class: 'topnav', id: 'topnav' }, glossary, langGroup, helpToggle);
const viewSearch = el('div', { id: 'view-search' });
const viewPage = el('div', { id: 'view-page', hidden: '' });
const main = el('main', { id: 'main', tabindex: '-1' }, viewSearch, viewPage);
// the footer's mirror panel (js/mirror.js): a live region, drawn anew as a job goes on, with a button in it
const mirrorAll = at(el('button', { type: 'button', class: 'btn btn-small' }, 'Mirror all'), 40, 850, 120, 30);
const mirrorPanel = el('div', { class: 'mirror', 'aria-live': 'polite' }, el('p', { class: 'mirror-note' }, mirrorAll));
const toasts = el('div', { id: 'toasts', class: 'toasts', 'aria-live': 'polite' });
doc.body.append(
  el('a', { class: 'skip', href: '#main' }, 'Skip to content'),
  el('header', { class: 'topbar' }, el('div', { class: 'topbar-inner' }, el('a', { class: 'brand', href: '#' }, 'Neuron Communities'), nav)),
  main,
  el('footer', { class: 'footer' }, el('div', { id: 'mirror-host' }, mirrorPanel)),
  toasts,
  el('div', { id: 'tooltip', class: 'tooltip', role: 'tooltip', hidden: '' }),
);
// The live region of a message that takes no focus must be on the page from the start, as index.html has it: a
// screen reader announces changes of a region it knows, not a region that comes with its text.
const html = readFileSync(join(web, 'index.html'), 'utf8');
const announceTag = /<div\b[^>]*\bid="announce"[^>]*>\s*<\/div>/.exec(html);
check('index.html has an empty live region #announce from the start', !!announceTag && /\baria-live="polite"/.test(announceTag[0]), true);
const announcer = el('div', { id: 'announce', class: 'sr-only', 'aria-live': 'polite', 'aria-atomic': 'true' });
doc.body.append(announcer);

// the search view (js/search.js): the search form (role=search), the examples under it (the search field's
// description), two filters (each box in its label), a list of 40 communities (each card's link in the card's
// heading)
const q = at(el('input', { type: 'search', id: 'q', class: 'input', 'aria-describedby': 'q-hint' }), 300, 120, 500, 36);
const searchHelp = at(el('button', { type: 'button', class: 'iconbtn' }, '?'), 810, 120, 36, 36);
const searchGo = at(el('button', { type: 'submit', class: 'btn' }, 'Search'), 850, 120, 80, 36);
const searchForm = el('form', { class: 'searchbar', role: 'search' }, el('label', { class: 'sr-only', for: 'q' }, 'Search'), q, el('kbd', {}, '/'), searchHelp, searchGo);
const example = at(el('button', { type: 'button', class: 'code-btn' }, 'plural'), 380, 160, 60, 20);
const hint = el('p', { id: 'q-hint', class: 'search-hint' }, 'Examples: ', example, ' ',
  at(el('button', { type: 'button', class: 'code-btn' }, 'class:grammar'), 450, 160, 110, 20));
const curated = at(el('input', { type: 'checkbox', id: 'f-curated' }), 300, 190, 16, 16);
const curatedLabel = el('label', { class: 'check', for: 'f-curated' }, curated, el('span', {}, 'curated only'));
const filters = el('div', { class: 'filters' },
  curatedLabel,
  el('label', { class: 'check', for: 'f-mirrored' }, at(el('input', { type: 'checkbox', id: 'f-mirrored' }), 400, 190, 16, 16), el('span', {}, 'mirrored only')));
const cards = el('ol', { class: 'cards' });
/** The list's cards, drawn anew (as js/search.js does when a search answers). */
function drawCards() {
  while (cards.firstChild) cards.removeChild(cards.firstChild);
  for (let i = 0; i < 40; i += 1) {
    const link = at(el('a', { href: `#c/${i}`, class: 'card-link' }, `community ${i}`), 300, 220 + 60 * i, 400, 24);
    cards.append(el('li', { class: 'card' }, el('h3', { class: 'card-title' }, link)));
  }
}
drawCards();
viewSearch.append(searchForm, hint, filters, cards);

/** A community page's actions (copy, Markdown that needs the key, Print), drawn anew. */
function communityView() {
  const cp = at(el('button', { type: 'button', class: 'btn btn-small' }, 'Copy ID'), 100, 200, 90, 30);
  const md = at(ui.keyedLink(el('a', { class: 'btn btn-small', href: 'api/v1/communities/7?format=md&gfm=true', target: '_blank' }, 'Markdown')), 200, 200, 90, 30);
  const pr = at(el('button', { type: 'button', class: 'btn btn-small' }, 'Print'), 300, 200, 90, 30);
  while (viewPage.firstChild) viewPage.removeChild(viewPage.firstChild);
  viewPage.append(el('article', { class: 'view view-community' }, el('h1', { tabindex: '-1' }, 'Commas'), el('div', { class: 'c-actions' }, cp, md, pr)));
  return { cp, md, pr };
}
function show(which) {
  viewSearch.hidden = which !== 'search';
  viewPage.hidden = which !== 'page';
}

// ------------------------------------------------------------------ helpers
const note = () => doc.querySelector('.toast-sticky');
const toastNear = () => doc.querySelector('#toasts .toast');
const spot = (x) => {
  const r = x.getBoundingClientRect();
  return { left: r.left, top: r.top };
};
const lastFocus = () => env.focusLog[env.focusLog.length - 1] || null;
const scrolled = (x) => env.scrolls.filter((s) => s.el === x).map((s) => s.options);
const NO_HOME = 'a, button, label, h1, h2, h3, h4, h5, h6, summary, details, form, select, svg, [role], [aria-live], .search-hint';
const said = (title, text) => `${title}. ${text}`;
const TAB_TEXT = `${t('frame.noTab')} ${t('frame.openOwn')}`;
const PRINT_TEXT = `${t('frame.noPrint')} ${t('frame.openOwn')}`;
const click = (x) => x.dispatchEvent(new DomEvent('click', { bubbles: true, cancelable: true, button: 0 }));

/** Close what a check left open and start from a page with the focus, wholly in sight, at rest. */
async function fresh() {
  for (let round = 0; round < 2; round += 1) {
    for (const dialog of doc.querySelectorAll('dialog')) dialog.querySelector('.dialog-head .iconbtn')?.click();
    note()?.querySelector('.toast-close')?.click();
    await env.advance(70000); // every timer of the last check (messages, the live region, blob addresses)
  }
  while (toasts.firstChild) toasts.removeChild(toasts.firstChild);
  Object.assign(env, { hasFocus: true, hidden: false, seen: { top: 0, bottom: VIEW.height }, activation: true, framed: true });
  env.open = () => null;
  env.print = () => {};
  env.answer = () => answer(404, { detail: 'nothing here' });
  for (const list of [env.opened, env.focusLog, env.scrolls, env.requests]) list.length = 0;
  doc.activeElement?.blur();
}

// ------------------------------------------------------------------ a document that comes after the reader moved on
// The reader clicked "Markdown" (it needs the key), went back to the list after 2 s and types a new search; the
// document comes 9 s after the click, when the click no longer lets the page open a tab: a message offers it.
await fresh();
setApiKey('k-test');
{
  show('page');
  const { md } = communityView();
  env.answer = () => new Promise((done) => setTimeout(() => done(answer(200, '# Commas')), 9000));
  md.focus();
  click(md);
  await env.advance(2000);
  show('search');
  q.focus();
  await env.advance(7100);
  const n = note();
  check('late document: a message offers it', !!n && n.textContent.includes(t('frame.openDoc')), true);
  check('late document: no tab opens 9 s after the click (keyedOpen, clickStillCounts)', env.opened.length, 0);
  if (n) {
    check('late document: a status where the reader types a new search (isControl, onAnchor)', n.getAttribute('role'), 'status');
    check('late document: the focus stays in the search field', doc.activeElement === q, true);
    check('late document: at the control with the focus (the search field), below it', spot(n), { left: 300, top: 162 });
    check('late document: shown in the top layer (a popover)', n.matches(':popover-open'), true);
    check('late document: in the page after the search form, in no form, label or group', [n.previousSibling === searchForm, n.parentElement.closest(NO_HOME)], [true, null]);
    check('late document: the third Tab from the search field reaches it (the form\'s two buttons first)', env.tabsTo(q, n), 3);
    check('late document: said by the live region that was on the page before it (#announce)', announcer.textContent, said(t('frame.titleReady'), t('frame.ready')));
    check('late document: the message itself is no second live region', n.getAttribute('aria-live'), 'off');
    // the reader tabs to it and closes it with Escape: the focus goes back to the search field
    env.tabFrom(q, 3)?.focus();
    check('late document: Tab reaches its button', n.contains(doc.activeElement), true);
    env.key(doc.activeElement, 'Escape');
    check('late document: Escape in it closes it', n.isConnected, false);
    check('late document: the focus goes back to the search field', doc.activeElement === q, true);
    await env.advance(10000);
    check('late document: the live region is empty again after a while (it says the same anew)', announcer.textContent, '');
  }
}

// a document within a second of the click: a new tab (window.open gives a handle on it), no message
await fresh();
{
  show('page');
  const { md } = communityView();
  env.answer = () => new Promise((done) => setTimeout(() => done(answer(200, '# Commas')), 300));
  env.open = () => ({});
  md.focus();
  click(md);
  await env.advance(1000);
  check('document within a second: a new tab opens with it (keyedOpen: tab)', env.opened.map((o) => [o.url.startsWith('blob:'), o.target]), [[true, '_blank']]);
  check('document within a second: no message', note(), null);
}

// the browser says the click counts no more (a second after it): a message, no tab
await fresh();
{
  show('page');
  const { md } = communityView();
  env.answer = () => new Promise((done) => setTimeout(() => done(answer(200, '# Commas')), 900));
  env.activation = false;
  md.focus();
  click(md);
  await env.advance(1000);
  check("browser's answer no: no tab (clickStillCounts gets the browser's answer)", env.opened.length, 0);
  check("browser's answer no: a message offers the document", !!note(), true);
}

// the browser says yes (the reader typed meanwhile), but the click was 5 s ago: a message, no tab; its button opens
await fresh();
{
  show('page');
  const { md } = communityView();
  env.answer = () => new Promise((done) => setTimeout(() => done(answer(200, '# Commas')), 5000));
  md.focus();
  click(md);
  await env.advance(5100);
  check('a click 5 s ago: no tab, whatever the browser says (ACTIVATION_MS)', env.opened.length, 0);
  const n = note();
  check('a click 5 s ago: a message offers the document', !!n, true);
  if (n) {
    check('a click 5 s ago: the reader is still at the link, the message takes the focus', n.getAttribute('role'), 'alertdialog');
    env.open = () => ({});
    click(doc.activeElement);
    check("a click 5 s ago: the message's button opens the document in a tab", env.opened.map((o) => o.url.startsWith('blob:')), [true]);
  }
}

// ------------------------------------------------------------------ no tab opened: where the message shows
// The reader is still at the link; window.open gave no handle (a frame of a page with COOP), the page kept the
// focus and was not hidden: no tab opened.
await fresh();
{
  show('page');
  const { md } = communityView();
  md.focus();
  ui.openTab('blob:http://127.0.0.1:8000/doc', { address: location.href, anchor: md });
  await env.advance(299);
  check('no tab: no message before TAB_WAIT', note(), null);
  await env.advance(100);
  const n = note();
  check('no tab: a message says so', !!n && n.textContent.includes(TAB_TEXT), true);
  if (n) {
    check('no tab: in the page at the link, below it (not in the corner)', [n.classList.contains('toast-at'), n.parentElement === toasts, spot(n)], [true, false, { left: 200, top: 236 }]);
    check('no tab: takes the focus from the reader still at the link', n.getAttribute('role'), 'alertdialog');
    check('no tab: the focus on the address to copy', doc.activeElement.classList.contains('toast-address') && n.contains(doc.activeElement), true);
    check('no tab: the focus moves without scrolling (preventScroll)', lastFocus() && lastFocus().options, { preventScroll: true });
    check('no tab: the message at the link scrolls into view by the least it takes', scrolled(n), [{ block: 'nearest', inline: 'nearest' }]);
    check('no tab: a message with the focus is not said again by #announce', announcer.textContent, '');
    check('no tab: in the page right after the link (the next Tab)', [n.previousSibling === md, env.tabsTo(md, n)], [true, 1]);
    env.key(doc.activeElement, 'Escape');
    check('no tab: Escape closes it, the focus goes back to the link', [n.isConnected, doc.activeElement === md], [false, true]);
  }
}

// a blur within TAB_WAIT, or the page hidden: a tab opened in front
for (const [what, sign] of [['a blur', () => env.blur()], ['the page hidden', () => env.setHidden(true)]]) {
  await fresh();
  show('page');
  const { md } = communityView();
  md.focus();
  ui.openTab('blob:http://127.0.0.1:8000/doc', { address: location.href, anchor: md });
  await env.advance(20);
  sign();
  await env.advance(1000);
  check(`a tab opened (${what}): no message (tabOpened)`, note(), null);
  env.setHidden(false);
}

// the page was hidden before the call (the reader is on another tab): no sign either way, the message comes,
// once the page is shown again (the part of the frame in sight is known only then)
await fresh();
{
  show('page');
  const { md } = communityView();
  md.focus();
  env.hasFocus = false;
  env.setHidden(true);
  ui.openTab('blob:http://127.0.0.1:8000/doc', { address: location.href, anchor: md });
  await env.advance(5000);
  check('hidden before the call: no message while the page is hidden (withSeenPart waits)', note(), null);
  env.hasFocus = true;
  env.seen = { top: 300, bottom: 900 };
  env.setHidden(false);
  await env.advance(100);
  const n = note();
  check('hidden before the call: the message comes when the page is shown again (wasHidden)', !!n, true);
  if (n) check('hidden before the call: at the top of the part of the frame in sight then', spot(n), { left: 904, top: 308 });
}

// ------------------------------------------------------------------ the part of the frame in sight
// The notebook around the frame was scrolled with the wheel: the focus is still on the link, but the frame is
// out of sight.  The message waits at the top of the frame's view, out of sight, and takes no key: Space, the key
// that scrolls, must not open a document from it.
await fresh();
{
  show('page');
  const { md } = communityView();
  md.focus();
  env.seen = null;
  ui.openTab('blob:http://127.0.0.1:8000/doc', { address: location.href, anchor: md });
  await env.advance(400);
  const n = note();
  check('frame out of sight: a message', !!n, true);
  if (n) {
    check('frame out of sight: at the top of the frame\'s view', spot(n), { left: 904, top: 8 });
    check('frame out of sight: a status, the focus stays on the link (the message is not in sight)', [n.getAttribute('role'), doc.activeElement === md], ['status', true]);
    check('frame out of sight: said by #announce', announcer.textContent, said(t('frame.titleTab'), TAB_TEXT));
    check('frame out of sight: nothing scrolls for it', scrolled(n), []);
    check('frame out of sight: the next Tab from the link reaches it', env.tabsTo(md, n), 1);
  }
}

// the window shows only the frame's last 40 px: the message ends 8 px above the frame's lower edge, not cut off
await fresh();
{
  show('page');
  const { md } = communityView();
  md.focus();
  env.seen = { top: 860, bottom: 900 };
  ui.openTab('blob:http://127.0.0.1:8000/doc', { address: location.href, anchor: md });
  await env.advance(400);
  const n = note();
  if (n) {
    check('the end of the frame in sight: the message ends 8 px above its lower edge', spot(n), { left: 904, top: 796 });
    check('the end of the frame in sight: not wholly in sight, a status, the focus stays', [n.getAttribute('role'), doc.activeElement === md], ['status', true]);
  } else check('the end of the frame in sight: a message', false, true);
}

// the window shows the frame from 300 px on, the link is above that: the message shows at the top of the part in
// sight, wholly in sight, and takes the focus from the reader still at the link, without any scrolling
await fresh();
{
  show('page');
  const { md } = communityView();
  md.focus();
  env.seen = { top: 300, bottom: 900 };
  ui.openTab('blob:http://127.0.0.1:8000/doc', { address: location.href, anchor: md });
  await env.advance(400);
  const n = note();
  if (n) {
    check('link above the part in sight: at the top of the part in sight (inView, view, placeTop)', spot(n), { left: 904, top: 308 });
    check('link above the part in sight: wholly in sight, it takes the focus', n.getAttribute('role'), 'alertdialog');
    check('link above the part in sight: the focus moves without scrolling', lastFocus() && lastFocus().options, { preventScroll: true });
    check('link above the part in sight: neither the frame nor the window scrolls for it', scrolled(n), []);
  } else check('link above the part in sight: a message', false, true);
}

// the frame does not say which part of it is in sight (a browser need not draw a frame out of sight): after
// SEEN_WAIT the frame counts as out of sight
await fresh();
{
  show('page');
  const { md } = communityView();
  md.focus();
  env.seen = 'silent';
  ui.openTab('blob:http://127.0.0.1:8000/doc', { address: location.href, anchor: md });
  await env.advance(300 + 499);
  check('no answer from the frame: no message before SEEN_WAIT', note(), null);
  await env.advance(1);
  const n = note();
  check('no answer from the frame: after SEEN_WAIT, at the top of the frame\'s view, a status', n && [spot(n), n.getAttribute('role')], [{ left: 904, top: 8 }, 'status']);
}

// the page has no focus (the reader is in the notebook): a status, the focus of the page stays where it was
await fresh();
{
  show('page');
  const { md } = communityView();
  md.focus();
  env.hasFocus = false;
  ui.openTab('blob:http://127.0.0.1:8000/doc', { address: location.href, anchor: md });
  await env.advance(400);
  const n = note();
  check('page without the focus: a status at the link, the page\'s focus stays on it', n && [n.getAttribute('role'), spot(n), doc.activeElement === md], ['status', { left: 200, top: 236 }, true]);
}

// ------------------------------------------------------------------ printing in a frame
await fresh();
{
  show('page');
  const { pr } = communityView();
  pr.focus();
  ui.printPage(pr);
  await env.advance(999);
  check('print refused: no message before a second', note(), null);
  await env.advance(100);
  const n = note();
  check('print refused: a message at the Print button that takes the focus', n && [n.textContent.includes(PRINT_TEXT), spot(n), n.getAttribute('role')], [true, { left: 300, top: 236 }, 'alertdialog']);
}
await fresh();
{
  show('page');
  const { pr } = communityView();
  pr.focus();
  env.print = () => env.window.dispatchEvent(new DomEvent('beforeprint'));
  ui.printPage(pr);
  await env.advance(1500);
  check('print started (beforeprint): no message', note(), null);
}

// ------------------------------------------------------------------ where a message goes in the page
// After the Glossary (a modal dialog): a message about something outside the dialog waits until it closed, then
// shows; the focus is back on the Glossary button, another control: a status right after that button.
await fresh();
{
  show('page');
  const { md } = communityView();
  glossary.focus();
  const dlg = ui.openDialog({ title: 'Glossary' });
  const inside = el('button', { type: 'button', class: 'btn' }, 'OK');
  dlg.body.append(inside);
  inside.focus();
  ui.openTab('blob:http://127.0.0.1:8000/doc', { address: location.href, anchor: md });
  await env.advance(400);
  check('modal dialog open: a message about something outside it waits', note(), null);
  dlg.close();
  await env.advance(100);
  const n = note();
  check('modal dialog closed: the message shows', !!n, true);
  if (n) {
    check('after the Glossary: a status, the focus stays on the Glossary button', [n.getAttribute('role'), doc.activeElement === glossary], ['status', true]);
    check('after the Glossary: the next Tab from its button reaches the message', env.tabsTo(glossary, n), 1);
  }
}

// a message about a control in an open dialog shows in the dialog; outside it everything is inert and unheard, so
// the dialog's own live region says it
await fresh();
{
  const dlg = ui.openDialog({ title: 'Copy' });
  const anchor = at(el('button', { type: 'button', class: 'btn' }, 'Open'), 500, 300, 100, 30);
  const field = at(el('input', { type: 'text', class: 'input' }), 500, 400, 200, 30);
  dlg.body.append(anchor, field);
  field.focus();
  ui.frameRefused('tab', location.href, anchor);
  await env.advance(100);
  const n = note();
  check('in a dialog: the message shows in the dialog, after the reader\'s field', n && [dlg.el.contains(n), n.previousSibling === field], [true, true]);
  check('in a dialog: said by the dialog\'s live region, not by #announce behind it', [dlg.el.querySelector('.dialog-live')?.textContent ?? null, announcer.textContent], [said(t('frame.titleTab'), TAB_TEXT), '']);
  dlg.close();
}

// a popover's link: the message takes the focus, the popover closes as the focus leaves it, and Escape gives the
// focus to the popover's button
await fresh();
{
  const docs = at(el('a', { href: 'docs' }, 'API docs'), 900, 70, 120, 24);
  const pop = ui.popover(helpToggle, (panel) => panel.append(docs), { label: 'Help' });
  click(helpToggle);
  check('popover: its link has the focus', doc.activeElement === docs, true);
  ui.openTab('blob:http://127.0.0.1:8000/doc', { address: location.href, anchor: docs });
  await env.advance(400);
  const n = note();
  check('popover: the message takes the focus from its link, the popover closes', n && [n.getAttribute('role'), pop.isOpen(), docs.isConnected], ['alertdialog', false, false]);
  if (n) {
    check('popover: the message is in the page after where the popover was', [n.isConnected, n.parentElement === nav], [true, true]);
    env.key(doc.activeElement, 'Escape');
    check("popover: Escape gives the focus to the popover's button (focusBack)", doc.activeElement === helpToggle, true);
    check("popover: without scrolling", lastFocus() && lastFocus().el === helpToggle && lastFocus().options, { preventScroll: true });
  }
}

// the page draws the box the message is in anew (the language changed): the message shows anew where the reader
// is, a frame later
await fresh();
{
  show('page');
  const { cp, pr } = communityView();
  pr.focus();
  ui.printPage(pr);
  await env.advance(500);
  cp.focus(); // the reader went on to "Copy ID"
  await env.advance(600);
  const n = note();
  check('the reader on another control: a status right after it', n && [n.getAttribute('role'), n.previousSibling === cp, env.tabsTo(cp, n)], ['status', true, 1]);
  if (n) {
    langDe.focus();
    communityView(); // what the language button does: the page is drawn anew
    await env.advance(100);
    const m = note();
    check('drawn anew: the message is in the page again, after the language buttons, shown at them, a status',
      m && [m.isConnected, m.matches(':popover-open'), m.previousSibling === langGroup, spot(m), m.getAttribute('role'), doc.activeElement === langDe],
      [true, true, true, { left: 800, top: 58 }, 'status', true]);
  }
}

// a mark of a drawing has the focus (an SVG element with tabindex): the message goes after the drawing, where it is
// drawn, not into it
await fresh();
{
  show('page');
  const { md } = communityView();
  const NS = 'http://www.w3.org/2000/svg';
  const mark = doc.createElementNS(NS, 'rect');
  mark.setAttribute('tabindex', '0');
  const drawing = doc.createElementNS(NS, 'svg');
  drawing.append(mark);
  const chart = el('div', { class: 'chart' }, drawing);
  viewPage.append(chart);
  mark.focus();
  ui.frameRefused('tab', location.href, md);
  await env.advance(100);
  const n = note();
  check('the reader on a mark of a drawing: the message right after the drawing', n && [n.getAttribute('role'), n.parentElement === chart, n.previousSibling === drawing], ['status', true, true]);
}

// the reader on the summary of a chart's table (a <details>, closed until it is opened): the message goes after the
// <details>, not into it after its summary, where a closed one hides it
await fresh();
{
  show('page');
  const { md } = communityView();
  const toggle = at(el('summary', {}, 'Table'), 100, 600, 80, 24);
  const table = el('details', { class: 'table-view' }, toggle);
  const figure = el('figure', { class: 'chart' }, table);
  viewPage.append(figure);
  toggle.focus();
  ui.frameRefused('tab', location.href, md);
  await env.advance(100);
  const n = note();
  check('the reader on the summary of a <details>: the message right after the <details>', n && [n.getAttribute('role'), n.parentElement === figure, n.previousSibling === table], ['status', true, true]);
}

/**
 * The reader clicked "Markdown" (it needs the key) on a community page and is on `on`, in the view `view`, when the
 * document comes 9 s after the click: the message that offers it.  `pageFocus`: whether the page has the focus then
 * (it has none while the reader is in the notebook around the frame).
 */
async function lateDocument(view, on, { pageFocus = true } = {}) {
  await fresh();
  show('page');
  const { md } = communityView();
  env.answer = () => new Promise((done) => setTimeout(() => done(answer(200, '# Commas')), 9000));
  md.focus();
  click(md);
  await env.advance(2000);
  show(view);
  on.focus();
  env.hasFocus = pageFocus;
  await env.advance(7100);
  return note();
}

// Back on the list, the page gives the focus to the card of the community the reader came from (app.js): the
// message goes after the card's heading, not into it, where it would be part of the heading's name (by which a
// screen reader lists the headings of the page)
{
  const card = cards.children[3];
  const [title] = card.children;
  const link = title.firstChild;
  const n = await lateDocument('search', link);
  check("the reader on a card link: a status right after the card's heading, the next Tab", n && [n.getAttribute('role'), n.parentElement === card, n.previousSibling === title, env.tabsTo(link, n)], ['status', true, true, 1]);
  check("the reader on a card link: the heading's text is the community's name alone", title.textContent, 'community 3');
}

// the reader on a filter's box: the message goes after the box's label, not into it, where it would be the box's
// name and a click on its text would toggle the box (the list would search anew)
{
  const n = await lateDocument('search', curated);
  check('the reader on a checkbox: a status right after its label, the next Tab', n && [n.getAttribute('role'), n.previousSibling === curatedLabel, n.parentElement.closest(NO_HOME), env.tabsTo(curated, n)], ['status', true, null, 1]);
  check("the reader on a checkbox: its label's text is the box's name alone", curatedLabel.textContent, 'curated only');
}

// the reader on the button of the footer's mirror panel, a live region: the message goes after the panel, not into
// it, where the panel would read it out again and take it away when it is drawn anew
{
  const n = await lateDocument('search', mirrorAll);
  check('the reader on a button of a live region: a status right after the region, the next Tab', n && [n.getAttribute('role'), n.previousSibling === mirrorPanel, n.parentElement.closest(NO_HOME), env.tabsTo(mirrorAll, n)], ['status', true, null, 1]);
}

// the page changed and gave the focus to <main> (no control: a box that holds the page's controls), and the reader
// is in the notebook around the frame: a status at the start of the view that <main> shows (the list's, which the
// page draws anew as the reader goes on), not after <main>, behind all of the page
{
  const n = await lateDocument('search', main, { pageFocus: false });
  check('<main> with the focus, the page without it: a status first in the shown view in <main>, the next Tab',
    n && [n.getAttribute('role'), viewSearch.firstChild === n, env.tabsTo(main, n)], ['status', true, 1]);
}

// a link of the search's help, a popover right after its button in the search form: the message goes after every
// container around the link, after the form too, not only after the popover (in the form, Enter in its address
// field would search)
await fresh();
{
  show('search');
  const llms = at(el('a', { href: 'llms.txt', target: '_blank' }, 'llms.txt'), 600, 170, 80, 24);
  const pop = ui.popover(searchHelp, (panel) => panel.append(llms), { label: 'Search help' });
  click(searchHelp);
  check('a link of the search help: in a popover in the search form, with the focus', [searchForm.contains(llms), doc.activeElement === llms], [true, true]);
  ui.openTab('http://127.0.0.1:8000/llms.txt', { address: location.href, anchor: llms });
  await env.advance(400);
  const n = note();
  check('a link of the search help: the message takes the focus and stays after the search form as the popover closes', n && [n.getAttribute('role'), pop.isOpen(), n.isConnected, n.previousSibling === searchForm, n.parentElement.closest(NO_HOME)], ['alertdialog', false, true, true, null]);
}

// the reader on an example under the search box (js/search.js: p#q-hint, the search field's description, its
// aria-describedby): the message goes after the examples, not among them, where the search field's description
// would take the message's title
{
  const n = await lateDocument('search', example);
  check("the reader on an example of the search field's description: a status right after the examples, Tab reaches it after the other example",
    n && [n.getAttribute('role'), n.previousSibling === hint, n.parentElement.closest(NO_HOME), env.tabsTo(example, n)], ['status', true, null, 2]);
  check("the reader on an example: the search field's description is the examples alone", hint.textContent, 'Examples: plural class:grammar');
}

// ------------------------------------------------------------------ the page draws the place of a message anew
// A message at a card link; the reader goes to the search field and the list searches anew (its cards drawn anew):
// a frame later the message shows anew at the search field, right after the search form.
{
  const card = cards.children[5];
  const n = await lateDocument('search', card.querySelector('a'));
  check("a message at a card link: right after the card's heading", n && n.previousSibling === card.firstChild, true);
  q.focus();
  drawCards();
  await env.advance(100);
  const m = note();
  check('a list that searched anew: the message shows anew at the search field, right after the search form, a status',
    m && [m.isConnected, m.previousSibling === searchForm, spot(m), m.getAttribute('role'), doc.activeElement === q],
    [true, true, { left: 300, top: 162 }, 'status', true]);
}

// A message that took the focus on a community page; back to the list (app.js): the page goes, the list shows, and
// a frame later the link of the community's card has the focus.  The message shows anew right after the card's
// heading, at it, as a status: once the page has given the focus back, in a frame and in a tab of its own (where
// the part in sight is known at once).
for (const framed of [true, false]) {
  await fresh();
  env.framed = framed;
  const where = framed ? 'in a frame' : 'in a tab of its own';
  show('page');
  const { md } = communityView();
  md.focus();
  ui.openTab('blob:http://127.0.0.1:8000/doc', { address: location.href, anchor: md });
  await env.advance(400);
  const n = note();
  check(`back to the list (${where}): first the message at the link, with the focus`, n && [n.getAttribute('role'), n.contains(doc.activeElement)], ['alertdialog', true]);
  const link = cards.children[2].querySelector('a');
  while (viewPage.firstChild) viewPage.removeChild(viewPage.firstChild);
  show('search');
  requestAnimationFrame(() => link.focus({ preventScroll: true })); // app.js (onRoute)
  await env.advance(100);
  const m = note();
  check(`back to the list (${where}): the message shows anew right after the heading of the card with the focus, at it, a status, the next Tab`,
    m && [m.getAttribute('role'), m.previousSibling === cards.children[2].firstChild, spot(m), doc.activeElement === link, env.tabsTo(link, m)],
    ['status', true, { left: 300, top: 370 }, true, 1]);
}

// A message that took the focus on a community page; the reader follows a link to another community (the focus goes
// to the link), and the page is drawn anew with <main> focused (app.js), the new community still loading a frame
// later.  The message shows anew first in the page's view in <main> (which the page draws anew as the reader goes
// on), at the top of the part in sight, as a status: the reader had left it, and <main> keeps the focus, which the
// page gives to the new page's title once that is there.  Back to the list from there, the page's view is emptied,
// and the message shows anew right after the heading of the card whose link has the focus.
await fresh();
{
  show('page');
  const { md } = communityView();
  md.focus();
  ui.openTab('blob:http://127.0.0.1:8000/doc', { address: location.href, anchor: md });
  await env.advance(400);
  const n = note();
  check('another community: first the message at the link, with the focus', n && [n.getAttribute('role'), n.contains(doc.activeElement)], ['alertdialog', true]);
  const other = at(el('a', { href: '#c/8', class: 'mini-link' }, 'Plurals'), 100, 600, 200, 24);
  viewPage.append(other);
  other.focus(); // the reader's click on it
  communityView(); // app.js (onRoute): the other community's page, still loading ...
  main.focus({ preventScroll: true }); // ... and <main> with the focus
  await env.advance(100);
  const m = note();
  check("another community: the message shows anew first in the page's view in <main>, at the top of the part in sight, a status; <main> keeps the focus",
    m && [viewPage.firstChild === m, spot(m), m.getAttribute('role'), doc.activeElement === main], [true, { left: 904, top: 8 }, 'status', true]);
  check('another community: said by #announce', announcer.textContent, said(t('frame.titleTab'), TAB_TEXT));
  // app.js (onTitle), once the page has its title: the focus goes to it from the page itself or <main>
  const title = viewPage.querySelector('h1');
  if (doc.activeElement === doc.body || doc.activeElement === main) title.focus({ preventScroll: true });
  await env.advance(100);
  check("another community: the new page's title takes the focus and keeps it, the message stays a status", m && [doc.activeElement === title, note() === m, m.getAttribute('role')], [true, true, 'status']);
  const link = cards.children[6].querySelector('a');
  while (viewPage.firstChild) viewPage.removeChild(viewPage.firstChild);
  show('search');
  requestAnimationFrame(() => link.focus({ preventScroll: true })); // app.js (onRoute)
  await env.advance(100);
  const k = note();
  check('back to the list from another community: the message shows anew right after the heading of the card with the focus, a status, the next Tab',
    k && [k.getAttribute('role'), k.previousSibling === cards.children[6].firstChild, doc.activeElement === link, env.tabsTo(link, k)], ['status', true, true, 1]);
}

// A status on a community page (the reader went on to "Copy ID" before it came); the reader opens another
// community, which comes within a frame: its title has the focus (app.js onTitle) before the message shows anew.  The
// message shows anew right after the title, still a status, and the title keeps the focus.
await fresh();
{
  show('page');
  const { cp, pr } = communityView();
  pr.focus();
  ui.printPage(pr);
  await env.advance(500);
  cp.focus();
  await env.advance(600);
  const n = note();
  check('a status, then another community: first a status right after "Copy ID"', n && [n.getAttribute('role'), n.previousSibling === cp], ['status', true]);
  communityView(); // app.js (onRoute): the other community's page ...
  main.focus({ preventScroll: true });
  const title = viewPage.querySelector('h1');
  title.focus({ preventScroll: true }); // ... and its title with the focus (onTitle), before the next frame
  await env.advance(100);
  const m = note();
  check("a status, then another community: the message shows anew right after the new page's title, a status, the title keeps the focus",
    m && [m.getAttribute('role'), m.previousSibling === title, doc.activeElement === title], ['status', true, true]);
}

// The page draws the box of a message anew while the focus is in it (a page that loads anew under it): the focus
// falls to the page itself, and the message shows anew and takes it back.
await fresh();
{
  show('page');
  const { md } = communityView();
  md.focus();
  ui.openTab('blob:http://127.0.0.1:8000/doc', { address: location.href, anchor: md });
  await env.advance(400);
  const n = note();
  check('drawn anew under the focus: first the message at the link, with the focus', n && [n.getAttribute('role'), n.contains(doc.activeElement)], ['alertdialog', true]);
  communityView(); // drawn anew, and the focus goes nowhere else
  await env.advance(100);
  const m = note();
  check('drawn anew under the focus: the message shows anew and takes the focus back', m && [m !== n, m.getAttribute('role'), m.contains(doc.activeElement)], [true, 'alertdialog', true]);
}

// A later message, asked for while one waits to show anew: the later one shows, the old one not again.
{
  const n = await lateDocument('search', cards.children[4].querySelector('a'));
  check('a later message: first the late document at a card link', !!n && n.textContent.includes(t('frame.openDoc')), true);
  q.focus();
  drawCards(); // the list searched anew: the message waits for the next frame
  await env.advance(0);
  ui.frameRefused('print', location.href, null);
  await env.advance(100);
  check('a later message asked for while one waits to show anew: the later one shows, the old one not again',
    [...doc.querySelectorAll('.toast-sticky')].map((x) => x.textContent.includes(PRINT_TEXT)), [true]);
}

// ------------------------------------------------------------------ short messages at a control
// a copy that failed: right at its button, above it where the part of the frame in sight has no room below
await fresh();
{
  show('page');
  const btn = at(ui.copyButton('Copy', () => Promise.reject(new Error('gone'))), 300, 470, 100, 30);
  viewPage.append(btn);
  env.seen = { top: 0, bottom: 500 };
  click(btn);
  await env.advance(100);
  const x = toastNear();
  check('copy failed: an error at its button, above it within the part in sight (toast, placeAt)', x && [x.classList.contains('toast-near'), spot(x)], [true, { left: 300, top: 424 }]);
}

// a document that needs the key could not be fetched: the error at its link while that is in sight
await fresh();
{
  show('page');
  const { md } = communityView();
  env.answer = () => answer(500, { detail: 'broken' });
  md.focus();
  click(md);
  await env.advance(100);
  const x = toastNear();
  check('fetch failed: an error at the link in sight, below it', x && [x.classList.contains('toast-near'), spot(x)], [true, { left: 200, top: 236 }]);
}
await fresh();
{
  show('page');
  const { md } = communityView();
  env.answer = () => answer(500, { detail: 'broken' });
  env.seen = { top: 600, bottom: 900 };
  md.focus();
  click(md);
  await env.advance(100);
  const x = toastNear();
  check('fetch failed, the link out of sight: the error in the corner (inView)', x && x.classList.contains('toast-near'), false);
}

// a tab of its own: the window opens at the click and shows the document when it is there
await fresh();
{
  show('page');
  const { md } = communityView();
  env.framed = false;
  const win = { location: { href: '' }, close() {} };
  env.open = () => win;
  env.answer = () => new Promise((done) => setTimeout(() => done(answer(200, '# Commas')), 3000));
  md.focus();
  click(md);
  check('a tab of its own: the window opens at the click', env.opened.map((o) => [o.url, o.target]), [['', '_blank']]);
  await env.advance(3100);
  check('a tab of its own: it shows the document (keyedOpen: window)', win.location.href.startsWith('blob:'), true);
}

// ------------------------------------------------------------------ js/community.js: mirroring as the server allows it now
const summary = {
  id: 7, name: 'Commas', class_id: 'formatting', class_name: 'Formatting', gamma: 64, n_neurons: 12, n_layers: 3, layer_min: 1, layer_max: 3,
  n_prompts: 40, mirrored: false, url: null, main_span: {}, total: {},
};
const policyOn = { communities: 10, mirrored: 0, complete: false, max_per_job: 200, allowed: true };
const policyOff = { ...policyOn, allowed: false, refusal: 'the data directory is read-only' };
const ctx = { backHref: () => '#', goBack: () => false, getInfo: () => ({}), onTitle: () => {} };
/** The server: the detail file answers `detail`, GET api/v1/mirror `policy()`, a job `job()`. */
function server({ detail, policy, job = () => answer(202, { id: 'j1', state: 'queued' }) }) {
  return (url, init) => {
    const path = url.split('?')[0];
    const method = init.method || 'GET';
    if (path === 'api/v1/mirror' && method === 'GET') return answer(200, policy());
    if (path === 'api/v1/mirror' && method === 'POST') return job();
    if (path === 'api/v1/communities/7/summary') return answer(200, summary);
    if (path === 'api/v1/communities/7') return detail;
    if (path === 'api/v1/similar') return answer(200, []);
    if (path === 'api/v1/mirror/jobs') return answer(200, { jobs: [] });
    return answer(404, { detail: 'nothing here' });
  };
}
const asked = (method, path) => env.requests.findIndex((r) => r.method === method && r.url.split('?')[0] === path);
const askedLast = (method, path) => env.requests.map((r) => r.method === method && r.url.split('?')[0] === path).lastIndexOf(true);
const mirrorButton = (page) => page.el.querySelector('.notice-actions .btn-primary');
const buttonNote = (page) => page.el.querySelector('.notice-actions .muted');

// The server stopped running jobs since the page last asked (its data directory turned read-only): a page that
// could not read a detail file asks before it offers to mirror it, and shows the button disabled with the reason.
for (const [what, detail] of [
  ['not mirrored', answer(409, { error: 'not_mirrored', detail: 'communities/7.json is not in the local mirror and this server does not download.' })],
  ['not stored', answer(503, { error: 'storage', detail: 'communities/7.json could not be stored.' })],
]) {
  await fresh();
  let policy = policyOn;
  env.answer = server({ detail, policy: () => policy });
  await mirror.refreshStatus();
  policy = policyOff;
  env.requests.length = 0;
  show('page');
  const page = communityPage('7', ctx);
  while (viewPage.firstChild) viewPage.removeChild(viewPage.firstChild);
  viewPage.append(page.el);
  await env.advance(100);
  const btn = mirrorButton(page);
  const shown = btn && [btn.disabled, buttonNote(page)?.textContent];
  check(`${what}: the page asks the server's mirror policy after the detail file (refreshStatus)`, asked('GET', 'api/v1/mirror') > asked('GET', 'api/v1/communities/7'), true);
  await mirror.refreshStatus(); // what the page says once it knows the server's policy
  check(`${what}: the mirror button is disabled, the server's reason beside it`, shown, [true, mirror.mirrorRefusal()]);
  page.destroy();
}

// the server refuses a job (403) it took when the page loaded: the page asks its policy again
await fresh();
{
  let policy = policyOn;
  env.answer = server({
    detail: answer(409, { error: 'not_mirrored', detail: 'communities/7.json is not in the local mirror and this server does not download.' }),
    policy: () => policy,
    job: () => answer(403, { error: 'forbidden', detail: 'mirroring is not allowed: the data directory is read-only' }),
  });
  show('page');
  const page = communityPage('7', ctx);
  while (viewPage.firstChild) viewPage.removeChild(viewPage.firstChild);
  viewPage.append(page.el);
  await env.advance(100);
  const btn = mirrorButton(page);
  check('job refused: the mirror button is offered while the server runs jobs', btn && btn.disabled, false);
  if (btn) {
    policy = policyOff;
    env.requests.length = 0;
    click(btn);
    await env.advance(100);
    check('job refused (403): the page asks the server\'s mirror policy again', askedLast('GET', 'api/v1/mirror') > asked('POST', 'api/v1/mirror'), true);
    check('job refused (403): the mirror button is disabled', btn.disabled, true);
  }
  page.destroy();
}

// ------------------------------------------------------------------ js/search.js: a list drawn anew keeps the focus
// The list (the page's own, in place of the stand-in above) searches anew while the focus is on a card: back from a
// community with the list's search or filters changed (the brand link, a neuron page's search link), a refresh after
// a mirror job.  The focus stays on that community's card where the new list has it, else it goes to the first card,
// not to the page itself; a message at the card shows anew right after the heading of the card with the focus.
await fresh();
{
  const listed = { plural: [228121, 152262, 3], '': [3, 228121, 999], verb: [5, 6] };
  const community = (id) => ({
    id, name: `community ${id}`, class_id: 'grammar', class_name: 'Grammar', gamma: 64, n_neurons: 12, n_layers: 3,
    layer_min: 1, layer_max: 3, n_prompts: 40, nec_med: 1, suff_med: 0.5,
  });
  env.answer = (url) => {
    const u = new URL(url, location.href);
    if (u.pathname !== '/api/v1/search') return answer(404, { detail: 'nothing here' });
    const ids = listed[u.searchParams.get('q') || ''] || [];
    return answer(200, { hits: ids.map((id) => ({ community: community(id) })), total: ids.length, next_offset: null, query: {}, facets: {}, notes: [] });
  };
  const info = { communities: 3, stats: { prompts_explained: 100 }, gammas: [64], layers: [0, 29], model: 'Llama-3.1-8B' };
  const list = createSearchView({ getInfo: () => info });
  while (viewSearch.firstChild) viewSearch.removeChild(viewSearch.firstChild);
  viewSearch.append(list.el);
  show('search');
  const cardLink = (id) => [...list.el.querySelectorAll('a.card-link')].find((a) => a.dataset.id === String(id)) || null;
  const search = async (q) => {
    list.show(new URLSearchParams(q ? { q } : {}));
    await env.advance(100);
  };
  await search('plural');
  check('the list: its cards', [...list.el.querySelectorAll('a.card-link')].map((a) => a.dataset.id), ['228121', '152262', '3']);
  cardLink(228121)?.focus();
  ui.frameRefused('tab', location.href, null);
  await env.advance(100);
  const n = note();
  check("the list: a message at the reader's card, right after its heading, a status", n && [n.getAttribute('role'), n.previousSibling === cardLink(228121)?.parentElement], ['status', true]);
  await search(''); // the brand link: the list of every community, 228121 second in it
  const link = cardLink(228121);
  check("a list that searched anew under the focused card: the focus stays on that community's card", !!link && doc.activeElement === link, true);
  const m = note();
  check("a list that searched anew under the focused card: the message shows anew right after that card's heading, a status, the next Tab",
    m && link && [m.getAttribute('role'), m.previousSibling === link.parentElement, env.tabsTo(link, m)], ['status', true, 1]);
  await search('verb'); // a list without 228121
  const first = list.el.querySelector('a.card-link');
  check('a list that searched anew without the focused card: the focus goes to the first card, the message right after its heading',
    [doc.activeElement === first, note()?.previousSibling === first?.parentElement], [true, true]);
  note()?.querySelector('.toast-close')?.click();
  const input = list.el.querySelector('input[type="search"]');
  input.focus();
  await search('plural');
  check('a list that searched anew while the reader types: the focus stays in the search field', doc.activeElement === input, true);
}

await fresh();
check("the page's code throws no error (in a listener, a timer or an observer)", env.errors, []);
if (problems.length) {
  console.log(`${problems.length} of ${checks} checks failed:`);
  for (const p of problems) console.log(`  - ${p}`);
  process.exit(1);
}
console.log(`frame message calls ok: ${checks} checks`);
