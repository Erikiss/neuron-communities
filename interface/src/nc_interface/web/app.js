// The page shell: header, language and colour scheme, the hash router (#q=…, #c/<id>, #n/L2:1857),
// the API key, the glossary and the footer.  Plain ES modules, no build step; every URL is
// relative, so the page also works behind a path prefix or a notebook's port proxy.

import { api, configure, getApiKey, setApiKey } from './js/api.js';
import { h, icon, replace, clear, isTyping, skeleton, showControls } from './js/dom.js';
import { t, getLang, setLang } from './js/i18n.js';
import { toast, initTooltips, promptDialog, openDialog, errorBox, closePopovers, hideTip, notice, inFrame, openTab } from './js/ui.js';
import { parseRoute, intendLink, navigate, takeIntent } from './js/state.js';
import { createSearchView } from './js/search.js';
import { communityPage } from './js/community.js';
import { neuronPage } from './js/neuron.js';
import { createMirrorStatus, rerenderMirror, onMirrorChange } from './js/mirror.js';
import { setRelease, isLocal, localName, modelText, geometry, builtText, capsText, tokenIds } from './js/release.js';

// index.html's note for a page whose scripts did not run: they do.
document.getElementById('boot-fallback')?.remove();

const THEME_KEY = 'nc.theme';

const $ = (id) => document.getElementById(id);
const main = $('main');
const searchHost = $('view-search');
const pageHost = $('view-page');

let info = null;
let infoFailed = false; // GET api/v1/info failed: the page names no source until it is known
let searchView = null;
let page = null;
let route = null;
let searchScroll = 0;
let backSteps = 0; // history entries between this page and the list (0: opened directly)
let booted = false;
let booting = false; // GET api/v1/info of the start is on its way
let toInput = false; // "/" on a page: the list that comes next gets the focus in its search box

if ('scrollRestoration' in history) history.scrollRestoration = 'manual';

// Notebooks show this page in a frame, and so can any web page.  The page around the frame can set the
// address (#c/<id>) as often as it likes, and every community opened makes this server load its detail
// file, from Goodfire when it is not mirrored.  There, a community or a neuron therefore opens by itself
// only where the page went itself: a click on one of its links, its own code, or back and forward to an
// entry it opened.  Any other address shows a button that opens it.  A window that a page of another
// site opened (window.open) is cut off from that page by Cross-Origin-Opener-Policy (on 127.0.0.1,
// localhost and HTTPS): window.opener is null there, and the address opens like a followed link.  The
// opener check below is the fallback where browsers ignore that header (plain HTTP on a LAN address).
// The list (#q=...) reads only the index and opens as always; a page in a tab of its own works as always.
const STEERABLE = (() => {
  try {
    if (window.top !== window) return true; // in a frame
  } catch {
    return true; // a browser that does not say counts as a frame
  }
  try {
    // opened by a page of another site: reading where that page is fails
    return !!window.opener && window.opener.location.origin !== location.origin;
  } catch {
    return true;
  }
})();

if (STEERABLE) {
  // Runs after the handlers of the links themselves: a link whose default they prevented goes nowhere.
  document.addEventListener('click', (ev) => {
    if (ev.defaultPrevented || ev.button !== 0 || ev.metaKey || ev.ctrlKey || ev.shiftKey || ev.altKey) return;
    const a = ev.target instanceof Element ? ev.target.closest('a[href]') : null;
    if (a instanceof HTMLAnchorElement && (!a.target || a.target === '_self') && !a.hasAttribute('download')) intendLink(a.href);
  });
}

// A frame may not let the page open tabs (sandboxed without allow-popups): a link to a new tab would
// do nothing at all there.  In a frame such links open through openTab, which says so right at the
// link when no tab opens and offers the address to copy.  (Links that need the API key prevent the
// default themselves.)
if (inFrame()) {
  document.addEventListener('click', (ev) => {
    if (ev.defaultPrevented || ev.button !== 0 || ev.metaKey || ev.ctrlKey || ev.shiftKey || ev.altKey) return;
    const a = ev.target instanceof Element ? ev.target.closest('a[href]') : null;
    if (!(a instanceof HTMLAnchorElement) || a.target !== '_blank' || a.hasAttribute('download')) return;
    ev.preventDefault();
    openTab(a.href, { anchor: a });
  });
}

// --------------------------------------------------------------------------- theme

function storedTheme() {
  try {
    return localStorage.getItem(THEME_KEY) || 'auto';
  } catch {
    return 'auto';
  }
}

function applyTheme(mode) {
  const root = document.documentElement;
  if (mode === 'light' || mode === 'dark') root.dataset.theme = mode;
  else delete root.dataset.theme;
  try {
    if (mode === 'auto') localStorage.removeItem(THEME_KEY);
    else localStorage.setItem(THEME_KEY, mode);
  } catch {
    /* not stored: this page only */
  }
}

function cycleTheme() {
  const order = ['auto', 'light', 'dark'];
  const next = order[(order.indexOf(storedTheme()) + 1) % order.length];
  applyTheme(next);
  renderChrome();
  toast(t('theme.now', { mode: t(`theme.${next}`) }));
}

// --------------------------------------------------------------------------- header and footer

function safeUrl(u) {
  try {
    const url = new URL(String(u || ''));
    return url.protocol === 'https:' || url.protocol === 'http:' ? url.href : null;
  } catch {
    return null;
  }
}

/** The title of the list: names the local world when this server serves one. */
function listTitle() {
  return isLocal(info) ? t('doc.titleLocal', { name: localName(info) }) : t('doc.title');
}

/**
 * The model next to the brand.  Goodfire's release: Llama-3.1-8B, as always.  A local world: its
 * model or its geometry.  While GET api/v1/info is on its way the place stays empty (no layout
 * shift), and after it failed it is left out: the page does not name a model it does not know.
 */
function renderBrandModel() {
  const el = $('brand-model');
  if (!el) return;
  const text = !info ? '' : isLocal(info) ? modelText(info) : 'Llama-3.1-8B';
  el.classList.toggle('is-pending', !info && !infoFailed);
  el.hidden = !text && (!!info || infoFailed);
  if (text) el.textContent = text;
}

/** The links and buttons of `box` that can take the keyboard focus. */
function controlsIn(box) {
  return [...box.querySelectorAll('a[href], button')].filter((el) => !el.disabled && el.getClientRects().length > 0);
}

/**
 * Change the controls of `box` (the top bar, the key line of the footer) in `change` without losing
 * the keyboard focus: when the control the reader is on goes away (the key button once the key is
 * removed, "change" once no key is stored), the control now at its place takes the focus, so the
 * reader stays where they were instead of starting over at the top of the page.
 */
function keepFocus(box, change) {
  const active = document.activeElement;
  const at = active && box.contains(active) ? controlsIn(box).indexOf(active) : -1;
  change();
  if (at < 0 || box.contains(active)) return;
  const now = controlsIn(box);
  now[Math.min(at, now.length - 1)]?.focus({ preventScroll: true });
}

let bar = null; // the controls of the top bar: made once, then updated in place (renderChrome)

function makeBar() {
  const b = {
    api: h('a', { class: 'navlink', href: 'docs', target: '_blank', rel: 'noopener' }, icon('code', 16), h('span')),
    llms: h('a', { class: 'navlink', href: 'llms.txt', target: '_blank', rel: 'noopener' }, icon('doc', 16), h('span', null, 'llms.txt')),
    glossary: h('button', { type: 'button', class: 'navlink', onclick: showGlossary }, icon('help', 16), h('span')),
    key: h('button', { type: 'button', class: 'iconbtn', onclick: manageKey }, icon('key', 17)),
    langs: ['de', 'en'].map((l) => h('button', {
      type: 'button', class: 'lang-btn', lang: l, title: l === 'de' ? 'Deutsch' : 'English', onclick: () => switchLang(l),
    }, l.toUpperCase())),
    theme: h('button', { type: 'button', class: 'iconbtn', onclick: cycleTheme }),
  };
  b.langGroup = h('div', { class: 'lang-toggle', role: 'group' }, b.langs);
  replace($('topnav'), b.api, b.llms, b.glossary, b.langGroup, b.theme);
  return b;
}

/** The subtitle of a local world: what it is, when it was built, its caps and how prompts are shown. */
function localSubtitle(n, research) {
  const model = modelText(info);
  const geo = geometry(info);
  const built = builtText(info);
  return [
    geo ? t('sub.textGeometry', { n, ...geo }) : model ? t('sub.text', { n, model }) : t('sub.textNoModel', { n }), ' ',
    h('span', { class: 'sub-data' }, t('sub.data'), ' ', h('strong', null, t('sub.local', { name: localName(info) }))),
    built ? [' · ', h('span', { class: 'sub-built' }, t('sub.built', { date: built }))] : null,
    ' · ', h('span', { class: 'sub-note', tabindex: '0', 'data-tip': capsText(info), 'aria-describedby': 'local-note' }, t('sub.caps')),
    tokenIds(info) ? [' · ', h('span', { class: 'sub-note', tabindex: '0', 'data-tip': t('local.tokenIds'), 'aria-describedby': 'local-note' }, t('sub.tokenIds'))] : null,
    research ? [' · ', h('a', { href: research, target: '_blank', rel: 'noopener noreferrer' }, t('sub.research'), icon('external', 13))] : null,
  ];
}

function renderChrome() {
  const lang = getLang();
  document.documentElement.lang = lang;
  const skip = $('skip');
  skip.textContent = t('skip');

  $('brand-tag').textContent = t('brand.tag');
  $('brand').setAttribute('aria-label', `${t('brand.name')} – ${t('brand.home')}`);
  renderBrandModel();

  // links and toggles of the top bar: updated in place, so a toggle just pressed (language, colour
  // scheme) keeps the keyboard focus
  if (!bar) bar = makeBar();
  const nav = $('topnav');
  nav.setAttribute('aria-label', t('nav.label'));
  bar.api.title = t('nav.apiTip');
  replace(bar.api.lastChild, t('nav.api'));
  bar.llms.title = t('nav.llmsTip');
  bar.glossary.title = t('nav.glossaryTip');
  replace(bar.glossary.lastChild, t('nav.glossary'));
  bar.key.title = t('key.manage');
  bar.key.setAttribute('aria-label', t('key.manage'));
  bar.langGroup.setAttribute('aria-label', t('lang.label'));
  for (const b of bar.langs) b.setAttribute('aria-pressed', String(b.lang === lang));
  const theme = storedTheme();
  const themeText = `${t('theme.label')}: ${t(`theme.${theme}`)}`;
  bar.theme.title = themeText;
  bar.theme.setAttribute('aria-label', themeText);
  replace(bar.theme, icon(theme === 'dark' ? 'moon' : theme === 'light' ? 'sun' : 'contrast', 17));
  keepFocus(nav, () => {
    // the key button while a key is stored
    if (!getApiKey()) bar.key.remove();
    else if (!bar.key.isConnected) bar.langGroup.before(bar.key);
  });

  // subtitle with the links from GET api/v1/info.  Goodfire's release as always; a local world by its
  // name, without an explorer (it has none); a release not known yet (or not at all) names no source.
  const local = isLocal(info);
  const explorer = local || !info ? safeUrl(info && info.explorer_url) : safeUrl(info.explorer_url) || 'https://www.goodfire.com/demos/neuron-communities';
  const research = safeUrl(info && info.research_url);
  const n = info && Number.isFinite(info.communities) ? new Intl.NumberFormat(lang === 'de' ? 'de-DE' : 'en-US').format(info.communities) : '1,941';
  if (!info) replace($('subtitle'), t('sub.neutral'));
  else if (local) replace($('subtitle'), localSubtitle(n, research));
  else {
    replace($('subtitle'),
      t('sub.text', { n, model: info.model || 'Llama-3.1-8B' }), ' ',
      h('span', { class: 'sub-data' }, t('sub.data'), ' ', h('strong', null, 'Goodfire AI')), ' · ',
      h('a', { href: explorer, target: '_blank', rel: 'noopener noreferrer' }, t('sub.explorer'), icon('external', 13)),
      research ? [' · ', h('a', { href: research, target: '_blank', rel: 'noopener noreferrer' }, t('sub.research'), icon('external', 13))] : null);
  }

  // footer
  replace($('attribution'), !info ? t('foot.attributionNeutral') : local ? t('foot.attributionLocal', { name: localName(info) }) : t('foot.attribution'));
  const localNote = $('local-note');
  if (localNote) {
    localNote.hidden = !local;
    replace(localNote, local ? [capsText(info), tokenIds(info) ? ` ${t('local.tokenIds')}` : ''].join('') : null);
  }
  const release = info && info.release_id ? info.release_id : null;
  const links = [
    release ? h('span', null, t('foot.release'), ' ', h('span', { class: 'mono' }, release)) : null,
    explorer ? h('a', { href: explorer, target: '_blank', rel: 'noopener noreferrer' }, t('sub.explorer'), icon('external', 12)) : null,
    research ? h('a', { href: research, target: '_blank', rel: 'noopener noreferrer' }, t('sub.research'), icon('external', 12)) : null,
    // relative links (they work behind a path prefix); openapi.json is the API's description on its own
    h('a', { href: 'docs', target: '_blank', rel: 'noopener', title: t('nav.apiTip') }, t('nav.api')),
    h('a', { href: 'openapi.json', target: '_blank', rel: 'noopener', title: t('nav.openapiTip') }, 'openapi.json'),
    h('a', { href: 'llms.txt', target: '_blank', rel: 'noopener' }, 'llms.txt'),
    info && info.mcp ? h('span', { title: t('foot.mcpTip') }, 'MCP: ', h('code', null, 'mcp')) : null,
    info && info.version ? h('span', null, `v${info.version}`) : null,
  ].filter(Boolean);
  replace($('footer-links'), links.flatMap((link, i) => (i ? [' · ', link] : [link])));
  const keyBox = $('key-box');
  keepFocus(keyBox, () => replace(keyBox,
    icon('key', 14), ' ',
    getApiKey()
      ? [h('span', null, t('key.stored')), ' ',
         h('button', { type: 'button', class: 'linkbtn', onclick: () => askAndStoreKey() }, t('key.change')), ' · ',
         h('button', { type: 'button', class: 'linkbtn', onclick: clearKey }, t('key.clear'))]
      : h('button', { type: 'button', class: 'linkbtn', onclick: () => askAndStoreKey() }, t('key.enter'))));
}

function switchLang(lang) {
  if (lang === getLang()) return;
  const y = window.scrollY;
  setLang(lang);
  renderChrome();
  searchView?.onLang();
  page?.rerender();
  rerenderMirror();
  if (page) document.title = `${page.title()} – ${t('brand.name')}`;
  else document.title = listTitle();
  window.scrollTo(0, y);
}

// --------------------------------------------------------------------------- API key

function askKey() {
  return promptDialog({
    title: t('key.title'), text: t('key.text'), label: t('key.label'), type: 'password', okLabel: t('key.save'),
  });
}

async function askAndStoreKey() {
  const key = await askKey();
  if (key) {
    setApiKey(key);
    toast(t('key.saved'), { kind: 'ok' });
  }
}

function clearKey() {
  setApiKey('');
  toast(t('key.cleared'));
}

function manageKey() {
  const dlg = openDialog({ title: t('key.manage'), cls: 'dialog-small' });
  dlg.body.append(
    h('p', { class: 'muted' }, t('key.storedLong')),
    h('div', { class: 'dialog-actions' },
      h('button', { type: 'button', class: 'btn', onclick: () => { dlg.close(); clearKey(); } }, t('key.clear')),
      h('button', { type: 'button', class: 'btn btn-primary', onclick: () => { dlg.close(); askAndStoreKey(); } }, t('key.change'))));
}

configure({
  askKey,
  // the key was entered, changed or removed: what the page shows is loaded again with it
  onKey: () => {
    renderChrome();
    if (!booted) {
      if (infoFailed && !booting) boot(); // the start failed (no key, a wrong one): try it again
    } else if (route && route.name === 'search') searchView.refresh({ retry: true });
    else page?.reload();
  },
  onRateLimit: (s) => toast(s ? `${t('error.rateLimited')} – ${t('error.retryAfter', { s })}` : t('error.rateLimited'), { kind: 'warn', timeout: 6000 }),
});

// --------------------------------------------------------------------------- glossary

async function showGlossary() {
  const dlg = openDialog({ title: t('glossary.title'), cls: 'dialog-wide' });
  dlg.body.appendChild(skeleton(6));
  try {
    const g = await api('api/v1/glossary', { params: { lang: getLang() } });
    replace(dlg.body,
      h('p', { class: 'muted small' }, t('glossary.intro')),
      h('dl', { class: 'glossary' }, (g.terms || []).flatMap((x) => [h('dt', null, x.term), h('dd', null, x.text)])));
  } catch (err) {
    replace(dlg.body, errorBox(err));
  }
}

// --------------------------------------------------------------------------- router

const pageCtx = {
  getInfo: () => info,
  backHref: () => (searchView && searchView.hash ? searchView.hash() : '') || '#',
  goBack: () => {
    if (backSteps > 0) {
      history.go(-backSteps);
      return true;
    }
    return false;
  },
  onTitle: (title) => {
    document.title = `${title} – ${t('brand.name')}`;
    const active = document.activeElement;
    if (!active || active === document.body || active === main) page?.focus();
  },
};

function backNav() {
  const a = h('a', { class: 'back', href: pageCtx.backHref() }, icon('back', 16), h('span', null, t('c.back')));
  a.addEventListener('click', (ev) => {
    if (ev.button !== 0 || ev.metaKey || ev.ctrlKey || ev.shiftKey || ev.altKey) return;
    if (pageCtx.goBack()) ev.preventDefault();
  });
  return h('nav', { class: 'crumbs', 'aria-label': t('c.breadcrumb') }, a);
}

/** A community or neuron page; where others can steer, its history entry is noted as one the page opened. */
function openPage(next) {
  if (STEERABLE) {
    try {
      history.replaceState({ ...(history.state || {}), ncOwn: true }, '');
    } catch {
      /* not noted: back and forward to it ask again */
    }
  }
  return next.name === 'community' ? communityPage(next.id, pageCtx) : neuronPage(next.ref, pageCtx);
}

/**
 * In a frame (or a window another site opened), for an address the page did not go to itself: the
 * community or neuron it names, as a button that opens it.  Nothing is requested before the click.
 */
function gatePage(next) {
  const el = h('article', { class: 'view view-gate' });
  const community = next.name === 'community';
  const raw = String((community ? next.id : next.ref) || ''); // from the address: shown, never trusted
  const name = showControls(raw.length > 40 ? `${raw.slice(0, 40)}…` : raw);
  const title = () => (community ? `${t('gate.community')} #${name}` : `${t('n.kicker')} ${name}`);
  const open = () => {
    if (page !== gate) return;
    gate.destroy();
    page = openPage(next);
    replace(pageHost, page.el);
    main.focus({ preventScroll: true });
    document.title = `${page.title()} – ${t('brand.name')}`;
  };
  const render = () => {
    replace(el,
      backNav(),
      h('h1', { class: 'c-title', tabindex: '-1' }, title()),
      notice('info', t('gate.title'),
        h('p', null, t('gate.text')),
        h('p', { class: 'notice-actions' },
          h('button', { type: 'button', class: 'btn btn-primary', onclick: open },
            community ? t('gate.openCommunity', { id: name }) : t('gate.openNeuron', { ref: name })))));
  };
  const gate = {
    el,
    title,
    focus() {
      el.querySelector('h1')?.focus({ preventScroll: true });
    },
    rerender: render,
    reload() {
      /* nothing was loaded: opening needs the click */
    },
    destroy() {},
  };
  render();
  return gate;
}

function onRoute() {
  const next = parseRoute(location.hash);
  // where the page went itself (a click on its links, its own code), or an entry it opened before
  const own = takeIntent() || !!(history.state && history.state.ncOwn);
  closePopovers();
  hideTip();
  const from = route;
  route = next;
  const wantInput = toInput;
  toInput = false;
  if (next.name === 'search') {
    backSteps = 0;
    if (page) {
      page.destroy();
      page = null;
    }
    clear(pageHost);
    pageHost.hidden = true;
    searchHost.hidden = false;
    searchView.show(next.params);
    document.title = listTitle();
    if (from && from.name !== 'search') {
      // back from a community: the list is still there; restore where the reader was
      requestAnimationFrame(() => {
        window.scrollTo(0, searchScroll);
        const link = wantInput ? null : searchView.lastCardLink();
        if (wantInput) searchView.focusInput();
        else if (link) link.focus({ preventScroll: true });
        else main.focus({ preventScroll: true });
      });
    }
    return;
  }

  // a community or a neuron
  const known = history.state && typeof history.state.ncBack === 'number' ? history.state.ncBack : null;
  if (known != null) backSteps = known;
  else {
    backSteps = !from ? 0 : from.name === 'search' ? 1 : backSteps > 0 ? backSteps + 1 : 0;
    try {
      history.replaceState({ ...(history.state || {}), ncBack: backSteps }, '');
    } catch {
      /* state not stored: "back" uses the link */
    }
  }
  if (from && from.name === 'search') searchScroll = window.scrollY;
  searchView.hide();
  searchHost.hidden = true;
  page?.destroy();
  page = STEERABLE && !own ? gatePage(next) : openPage(next);
  replace(pageHost, page.el);
  pageHost.hidden = false;
  window.scrollTo(0, 0);
  main.focus({ preventScroll: true });
  document.title = `${page.title()} – ${t('brand.name')}`;
}

// --------------------------------------------------------------------------- keyboard

document.addEventListener('keydown', (ev) => {
  if (ev.key !== '/' || ev.ctrlKey || ev.metaKey || ev.altKey || isTyping(ev.target)) return;
  if (document.querySelector('dialog[open]')) return;
  ev.preventDefault();
  if (route && route.name !== 'search') {
    toInput = true; // the list takes the focus to its search box when it is back (onRoute)
    navigate((searchView && searchView.hash && searchView.hash()) || '#');
  } else searchView?.focusInput();
});

$('skip').addEventListener('click', (ev) => {
  ev.preventDefault(); // a hash link would be taken for a route
  main.focus();
  main.scrollIntoView();
});

$('brand').addEventListener('click', (ev) => {
  if (ev.button !== 0 || ev.metaKey || ev.ctrlKey || ev.shiftKey || ev.altKey) return;
  if (route && route.name === 'search' && !location.hash) {
    ev.preventDefault();
    window.scrollTo(0, 0);
  }
});

// --------------------------------------------------------------------------- start

async function boot() {
  if (booting) return;
  booting = true;
  applyTheme(storedTheme());
  renderChrome();
  replace(searchHost, h('div', { class: 'boot' }, h('p', { class: 'muted', role: 'status' }, t('boot.loading')), skeleton(5)));
  try {
    info = await api('api/v1/info');
    infoFailed = false;
  } catch (err) {
    infoFailed = true;
    renderChrome();
    replace(searchHost, errorBox(err, () => boot()));
    return;
  } finally {
    booting = false;
  }
  setRelease(info);
  renderChrome();
  clear(searchHost);
  searchView = createSearchView({ getInfo: () => info });
  searchHost.appendChild(searchView.el);
  replace($('mirror-host'), createMirrorStatus(info));
  if (!booted) {
    booted = true;
    window.addEventListener('hashchange', onRoute);
    onMirrorChange((status) => {
      // merged: GET api/v1/mirror may lack what GET api/v1/info says about mirror jobs (max_per_job, allowed)
      if (status && info) info.mirror = { ...(info.mirror || {}), ...status };
      if (route && route.name === 'search') searchView.refresh();
    });
  }
  onRoute();
}

initTooltips();
boot();
