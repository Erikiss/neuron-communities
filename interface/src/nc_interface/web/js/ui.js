// Shared widgets: toasts, dialogs, the help popover, the one tooltip, clipboard, links that
// need the API key, new tabs and printing in a frame, notices and segmented controls.

import { api, getApiKey } from './api.js';
import { h, icon, replace, showControls } from './dom.js';
import { t } from './i18n.js';

// --------------------------------------------------------------------------- toasts

/** Show a message in the host of the toasts (in the top layer: above an open modal dialog too). */
function showToast(el) {
  const host = document.getElementById('toasts');
  if (!host) return false;
  host.appendChild(el);
  if (typeof host.showPopover === 'function') {
    try {
      host.setAttribute('popover', 'manual');
      if (host.matches(':popover-open')) host.hidePopover();
      host.showPopover();
    } catch {
      /* fixed positioning still works */
    }
  }
  return true;
}

function removeToast(el) {
  const host = el.parentElement;
  el.remove();
  if (host && !host.firstChild && typeof host.hidePopover === 'function') {
    try {
      if (host.matches(':popover-open')) host.hidePopover();
    } catch {
      /* ignore */
    }
  }
}

/** How long a live region keeps what it said (announce), in ms: empty again, it says the same text anew. */
const SAID_MS = 10000;

/**
 * Say `text` to a screen reader, politely, through a live region that was on the page before it: index.html's
 * #announce, or the one of `dialog`, the open modal dialog a message shows in (everything outside a modal dialog is
 * inert, and unheard).  A region put into the page together with its text is not reliably announced.
 */
function announce(text, dialog = null) {
  const region = (dialog && dialog.querySelector('.dialog-live')) || document.getElementById('announce');
  if (!region) return;
  region.textContent = text;
  setTimeout(() => {
    if (region.textContent === text) region.textContent = '';
  }, SAID_MS);
}

/**
 * A message that closes by itself after `timeout` ms (or on a click), in the corner of the window.  `anchor`: the
 * control it is about (a button whose action failed): in a frame it shows right at that control while the control
 * is in sight (in the part of the frame that the window shows: withSeenPart), since the corner of a frame taller
 * than the window around it (a notebook's) is out of sight; elsewhere, and when the control is out of sight, in
 * the corner.
 */
export function toast(message, { kind = 'info', timeout = 3500, anchor = null } = {}) {
  const show = (at, part) => {
    const el = h('div', { class: `toast toast-${kind}${at ? ' toast-near' : ''}`, role: kind === 'error' ? 'alert' : 'status' },
      icon(kind === 'ok' ? 'check' : kind === 'error' || kind === 'warn' ? 'warn' : 'info', 16),
      h('span', null, message));
    if (!showToast(el)) return;
    if (at) placeAt(el, at, part);
    const remove = () => removeToast(el);
    if (timeout) setTimeout(remove, timeout);
    el.addEventListener('click', remove);
  };
  if (anchor && inFrame()) withSeenPart((part) => show(inView(anchor, part) ? anchor : null, part));
  else show(null, null);
}

// --------------------------------------------------------------------------- the part of a frame in sight

/**
 * How long the page waits for the browser to say which part of a frame is in sight (withSeenPart), in ms: a frame
 * in sight answers when it is next drawn, a moment later (later where a long task holds the page up).
 */
const SEEN_WAIT = 500;

/**
 * Calls `use` with the part of this page's view that the window shows: { top, bottom } in view coordinates (0 to
 * innerHeight), or null where none of it is in sight.  A frame may be taller than the window around it (a
 * notebook's output), or scrolled partly or wholly out of it: a message about something "in view" of the frame
 * may be out of the reader's sight.  IntersectionObserver with the implicit root (the window's viewport) on a box
 * fixed over the whole view says which part is in sight, also in a frame of another site.  Its first answer
 * comes when the browser next draws the page, so `use` runs a moment later; a page that is not drawn (hidden: the
 * reader is on another tab) answers when it is shown again, and a frame that gives no answer within SEEN_WAIT is
 * taken for out of sight (a browser need not draw a frame of another site that is out of sight).  Not in a frame,
 * and where the browser has no IntersectionObserver, the whole view counts, at once.
 */
function withSeenPart(use) {
  if (!inFrame() || typeof IntersectionObserver !== 'function' || !document.body) {
    use({ top: 0, bottom: window.innerHeight });
    return;
  }
  const probe = h('div', { class: 'view-probe', 'aria-hidden': 'true' });
  let done = false;
  let timer = 0;
  let observer = null;
  const finish = (part) => {
    if (done) return;
    done = true;
    clearTimeout(timer);
    document.removeEventListener('visibilitychange', wait);
    observer?.disconnect();
    probe.remove();
    use(part);
  };
  // counted only while the page is shown: a hidden page is not drawn, and gets its answer when it is shown again
  function wait() {
    if (document.hidden || timer) return;
    timer = setTimeout(() => finish(null), SEEN_WAIT);
  }
  observer = new IntersectionObserver((entries) => {
    const seen = entries[entries.length - 1];
    const r = seen && seen.intersectionRect;
    finish(seen && seen.isIntersecting && r.height > 0 ? { top: r.top, bottom: r.bottom } : null);
  });
  document.body.appendChild(probe);
  observer.observe(probe);
  document.addEventListener('visibilitychange', wait);
  wait();
}

// --------------------------------------------------------------------------- dialogs

let modals = 0; // modal dialogs open (all of them come from openDialog)
let afterModals = null; // a message that waits until they are closed (stickyNote)

/** A modal <dialog>: Esc and the backdrop close it, focus returns to the opener.  -> { el, body, close } */
export function openDialog({ title, cls = '', onClose } = {}) {
  const opener = document.activeElement;
  const body = h('div', { class: 'dialog-body' });
  const titleId = `dlg-${Math.random().toString(36).slice(2, 8)}`;
  const closeBtn = h('button', { type: 'button', class: 'iconbtn', 'aria-label': t('close'), title: t('close') }, icon('close', 18));
  const el = h('dialog', { class: `dialog ${cls}`.trim(), 'aria-labelledby': titleId },
    h('header', { class: 'dialog-head' }, h('h2', { id: titleId }, title || ''), closeBtn),
    body,
    // what a message in the dialog says to a screen reader (announce): outside it, everything is inert
    h('div', { class: 'sr-only dialog-live', 'aria-live': 'polite' }));
  document.body.appendChild(el);
  let closed = false;
  let counted = false; // in `modals`
  const close = () => {
    if (closed) return;
    closed = true;
    if (counted) modals -= 1;
    try {
      el.close();
    } catch {
      /* already closed */
    }
    el.remove();
    onClose?.();
    if (opener && document.contains(opener)) opener.focus?.({ preventScroll: true });
    if (!modals && afterModals) {
      const show = afterModals;
      afterModals = null;
      show();
    }
  };
  closeBtn.addEventListener('click', close);
  el.addEventListener('cancel', (ev) => {
    ev.preventDefault();
    close();
  });
  el.addEventListener('mousedown', (ev) => {
    if (ev.target === el) close(); // a click on the backdrop
  });
  el.showModal();
  modals += 1;
  counted = true;
  return { el, body, close };
}

/** Ask for a line of text (the API key).  Resolves to the text or null. */
export function promptDialog({ title, text, label, type = 'text', okLabel, extra }) {
  return new Promise((resolve) => {
    let result = null;
    const dlg = openDialog({ title, cls: 'dialog-small', onClose: () => resolve(result) });
    const input = h('input', { type, class: 'input', autocomplete: 'off', spellcheck: 'false' });
    const form = h('form', { class: 'stack' },
      text ? h('p', { class: 'muted' }, text) : null,
      h('label', { class: 'field' }, h('span', { class: 'field-label' }, label), input),
      extra || null,
      h('div', { class: 'dialog-actions' },
        h('button', { type: 'button', class: 'btn', onclick: () => dlg.close() }, t('cancel')),
        h('button', { type: 'submit', class: 'btn btn-primary' }, okLabel || t('ok'))));
    form.addEventListener('submit', (ev) => {
      ev.preventDefault();
      result = input.value.trim() || null;
      dlg.close();
    });
    dlg.body.appendChild(form);
    input.focus();
  });
}

/**
 * Ask yes or no in a dialog of the page (window.confirm does nothing in a sandboxed frame, as a
 * notebook may show this page in).  Resolves to true for `okLabel`, false otherwise.
 */
export function confirmDialog({ title, text, note, okLabel }) {
  return new Promise((resolve) => {
    let result = false;
    const dlg = openDialog({ title, cls: 'dialog-small', onClose: () => resolve(result) });
    const cancel = h('button', { type: 'button', class: 'btn', onclick: () => dlg.close() }, t('cancel'));
    dlg.body.appendChild(h('div', { class: 'stack' },
      text ? h('p', null, text) : null,
      note ? h('p', { class: 'muted small' }, note) : null,
      h('div', { class: 'dialog-actions' },
        cancel,
        h('button', { type: 'button', class: 'btn btn-primary', onclick: () => { result = true; dlg.close(); } }, okLabel || t('ok')))));
    cancel.focus();
  });
}

// --------------------------------------------------------------------------- popover

let openPopover = null;

/** Attach a popover panel to a button; `build(panel, close)` fills it each time it opens. */
export function popover(button, build, { cls = '', align = 'start', label } = {}) {
  const id = `pop-${Math.random().toString(36).slice(2, 8)}`;
  button.setAttribute('aria-haspopup', 'dialog');
  button.setAttribute('aria-expanded', 'false');
  button.setAttribute('aria-controls', id);
  let panel = null;

  const close = (refocus = false) => {
    if (!panel) return;
    panel.remove();
    panel = null;
    button.setAttribute('aria-expanded', 'false');
    document.removeEventListener('mousedown', onDocDown, true);
    document.removeEventListener('keydown', onKey, true);
    document.removeEventListener('focusin', onFocusIn, true);
    window.removeEventListener('resize', place);
    if (openPopover === close) openPopover = null;
    if (refocus) button.focus();
  };
  const onDocDown = (ev) => {
    if (panel && !panel.contains(ev.target) && !button.contains(ev.target)) close();
  };
  const onKey = (ev) => {
    if (ev.key === 'Escape') {
      ev.stopPropagation();
      close(true);
    }
  };
  // The focus went to something outside the panel and its button (Tab past the panel's last item,
  // Shift+Tab before the button): the panel closes, as it would cover what has the focus now.  A click
  // into the panel's text focuses the panel itself (tabindex -1), or else a box around it (main): not out.
  const onFocusIn = (ev) => {
    const to = ev.target;
    if (panel && to instanceof Node && !panel.contains(to) && !button.contains(to) && !to.contains(panel)) close();
  };
  const place = () => {
    if (!panel) return;
    const r = button.getBoundingClientRect();
    const pw = panel.offsetWidth;
    const vw = document.documentElement.clientWidth;
    let left = align === 'end' ? r.right - pw : r.left;
    left = Math.max(8, Math.min(left, vw - pw - 8));
    // left and top count from the box that holds the panel (the page, or a positioned box around the button)
    panel.style.left = '0px';
    panel.style.top = '0px';
    const origin = panel.getBoundingClientRect();
    panel.style.left = `${left - origin.left}px`;
    panel.style.top = `${r.bottom + 6 - origin.top}px`;
    // use the room below the button (the panel scrolls only when the window is short)
    panel.style.maxHeight = `${Math.max(240, window.innerHeight - r.bottom - 6 - 12)}px`;
  };
  const open = () => {
    openPopover?.();
    panel = h('div', { class: `popover ${cls}`.trim(), id, role: 'dialog', tabindex: '-1', 'aria-label': label || button.getAttribute('aria-label') || '' });
    build(panel, close);
    // right after its button, so the focus order is the order on screen: Tab goes from the button into
    // the panel, Shift+Tab from its first item back to the button
    button.after(panel);
    button.setAttribute('aria-expanded', 'true');
    place();
    document.addEventListener('mousedown', onDocDown, true);
    document.addEventListener('keydown', onKey, true);
    document.addEventListener('focusin', onFocusIn, true);
    window.addEventListener('resize', place);
    openPopover = close;
    panel.querySelector('button, a[href], input, select, textarea')?.focus({ preventScroll: true });
  };
  button.addEventListener('click', (ev) => {
    ev.preventDefault();
    if (panel) close();
    else open();
  });
  return { open, close, isOpen: () => !!panel };
}

export function closePopovers() {
  openPopover?.();
}

// --------------------------------------------------------------------------- tooltip

let tipEl = null;
let tipOwner = null;

/** One shared tooltip for dense marks (chart bars, heat-map cells, tokens): `data-tip` on the element. */
export function initTooltips() {
  tipEl = document.getElementById('tooltip');
  if (!tipEl) return;
  document.addEventListener('pointerover', (ev) => {
    const target = ev.target instanceof Element ? ev.target.closest('[data-tip]') : null;
    if (target === tipOwner) return;
    if (target) showTipFor(target);
    else hideTip();
  });
  document.addEventListener('focusin', (ev) => {
    const target = ev.target instanceof Element ? ev.target.closest('[data-tip]') : null;
    if (target) showTipFor(target);
  });
  document.addEventListener('focusout', () => hideTip());
  document.addEventListener('scroll', () => hideTip(), true);
  document.addEventListener('pointerdown', (ev) => {
    if (ev.pointerType !== 'mouse' && !(ev.target instanceof Element && ev.target.closest('[data-tip]'))) hideTip();
  });
}

/** Show the tooltip above (or below) an element; `text` defaults to its data-tip. */
export function showTipFor(target, text) {
  if (!tipEl || !target) return;
  tipOwner = target;
  tipEl.textContent = showControls(text ?? target.getAttribute('data-tip') ?? '');
  tipEl.hidden = false;
  const r = target.getBoundingClientRect();
  const tw = tipEl.offsetWidth;
  const th = tipEl.offsetHeight;
  const vw = document.documentElement.clientWidth;
  const left = Math.max(6, Math.min(r.left + r.width / 2 - tw / 2, vw - tw - 6));
  let top = r.top - th - 8;
  if (top < 4) top = r.bottom + 8;
  tipEl.style.left = `${left}px`;
  tipEl.style.top = `${top}px`;
}

export function hideTip() {
  tipOwner = null;
  if (tipEl) tipEl.hidden = true;
}

// --------------------------------------------------------------------------- clipboard

function legacyCopy(text) {
  const active = document.activeElement; // select() takes the focus to the text area: it comes back
  const ta = h('textarea', { class: 'offscreen', readonly: true, 'aria-hidden': 'true' });
  ta.value = text;
  document.body.appendChild(ta);
  ta.select();
  let done = false;
  try {
    done = document.execCommand('copy');
  } catch {
    done = false;
  }
  ta.remove();
  if (active instanceof HTMLElement && active !== document.body && active.isConnected) active.focus({ preventScroll: true });
  return done;
}

/**
 * Copy text that may still be loading (`source`: a string or a promise of one).  Falls back to
 * writeText, execCommand and finally a dialog with the text selected for copying by hand.
 */
export async function copyText(source) {
  const promise = Promise.resolve(source);
  if (navigator.clipboard && window.ClipboardItem && typeof source !== 'string') {
    try {
      const item = new ClipboardItem({ 'text/plain': promise.then((s) => new Blob([s], { type: 'text/plain' })) });
      await navigator.clipboard.write([item]);
      return true;
    } catch {
      /* fall through */
    }
  }
  const text = await promise;
  if (navigator.clipboard?.writeText) {
    try {
      await navigator.clipboard.writeText(text);
      return true;
    } catch {
      /* fall through */
    }
  }
  if (legacyCopy(text)) return true;
  const dlg = openDialog({ title: t('copy.manualTitle'), cls: 'dialog-wide' });
  const ta = h('textarea', { class: 'input copy-area', readonly: true, rows: 14, 'aria-label': t('copy.manualTitle') });
  ta.value = text;
  dlg.body.append(h('p', { class: 'muted' }, t('copy.manualHint')), ta);
  ta.focus();
  ta.select();
  return false;
}

/** A button that copies and confirms visibly ("Copied"). */
export function copyButton(label, getText, { cls = 'btn btn-small', iconName = 'copy', title } = {}) {
  const span = h('span', null, label);
  const ico = h('span', { class: 'btn-ico' }, icon(iconName, 15));
  const btn = h('button', { type: 'button', class: cls, title: title || null }, ico, span);
  let timer = 0;
  let busy = false;
  btn.addEventListener('click', async () => {
    // busy while it copies, not disabled: a disabled button loses the keyboard focus (to the page itself)
    if (busy) return;
    busy = true;
    btn.setAttribute('aria-disabled', 'true');
    try {
      const done = await copyText(getText());
      if (done) {
        span.textContent = t('copied');
        replace(ico, icon('check', 15));
        btn.classList.add('is-done');
      }
    } catch (err) {
      toast(`${t('copy.failed')}: ${(err && (err.detail || err.message)) || err}`, { kind: 'error', timeout: 6000, anchor: btn });
    } finally {
      busy = false;
      btn.removeAttribute('aria-disabled');
      clearTimeout(timer);
      timer = setTimeout(() => {
        span.textContent = label;
        replace(ico, icon(iconName, 15));
        btn.classList.remove('is-done');
      }, 2000);
    }
  });
  return btn;
}

/**
 * A link to an API document (JSON, Markdown) that also works when the server wants a key:
 * without a stored key it is an ordinary link; with one, a click fetches the document with the
 * key as a header and opens it from memory, so the key never appears in a URL.
 */
export function keyedLink(a, { as = 'blob' } = {}) {
  a.addEventListener('click', async (ev) => {
    if (!getApiKey() || ev.button !== 0 || ev.ctrlKey || ev.metaKey || ev.shiftKey || ev.altKey) return;
    ev.preventDefault();
    // In a tab of its own, the window opens at once, while the click still counts (no popup blocker
    // stops it), and shows the document when it is there.  In a frame, the document opens once it is
    // there: a page that frames this one with Cross-Origin-Opener-Policy: same-origin does not hand
    // the window to it (window.open returns null), which would leave an empty tab behind.  A document
    // that comes after the click stopped counting (5 s in Chromium) would meet the popup blocker: a
    // message then offers it with a button, whose click counts anew.
    const framed = inFrame();
    const since = performance.now();
    const win = framed ? null : window.open('', '_blank');
    try {
      const blob = await api(a.getAttribute('href'), { as });
      const how = keyedOpen({ framed, counts: clickCounts(since) });
      if (how === 'window') {
        const url = blobUrl(blob);
        if (win) win.location.href = url;
        else window.location.href = url;
      } else if (how === 'tab') openTab(blobUrl(blob), { address: location.href, anchor: a }); // the page itself: the document needs the key
      else documentReady(blob, a);
    } catch (err) {
      win?.close();
      toast(`${t('error.generic')}: ${err.detail || err.message || err}`, { kind: 'error', timeout: 6000, anchor: a });
    }
  });
  return a;
}

/** An address for `blob`, for a minute (time enough for a new tab to read it). */
function blobUrl(blob) {
  const url = URL.createObjectURL(blob);
  setTimeout(() => URL.revokeObjectURL(url), 60000);
  return url;
}

/** Whether the click at `since` (performance.now()) still lets the page open a window (clickStillCounts). */
function clickCounts(since) {
  const ua = navigator.userActivation;
  return clickStillCounts({ active: ua ? ua.isActive : undefined, elapsed: performance.now() - since });
}

// --------------------------------------------------------------------------- frames: new tabs, printing

/** Whether the page is shown in a frame (a notebook's output, another web page). */
export function inFrame() {
  try {
    return window.top !== window;
  } catch {
    return true; // a browser that does not say counts as a frame
  }
}

/**
 * How long a null from window.open waits for a sign that a tab opened all the same (openTab), in ms:
 * the focus leaves this page some 20 ms after a tab opened in front (Chromium).
 */
const TAB_WAIT = 300;

let closeNote = null; // closes the message on screen (stickyNote)

/** An element with a box on the page (not removed, not hidden), other than the page itself. */
function isShown(x) {
  if (!(x instanceof Element) || !x.isConnected || x === document.body || x === document.documentElement) return false;
  const r = x.getBoundingClientRect();
  return r.width > 0 || r.height > 0;
}

/**
 * Whether `x` is a control in sight: shown, the size of a control (not a box such as <main>, whose end may be far
 * from where the reader is) and reaching into `part`, the part of this page's view that the window shows
 * (withSeenPart; null: none).  A message about a control shows right at it only then: one used a while ago may
 * have been scrolled away (in the frame, or with the window around it), or gone with the page it was on.
 */
function inView(x, part) {
  return !!part && isShown(x) && inViewRect(x.getBoundingClientRect(), view(part));
}

/** This page's view (of the frame it is shown in), and the part of it in sight (`part`: withSeenPart). */
function view(part) {
  const innerHeight = window.innerHeight;
  return {
    innerHeight, clientWidth: document.documentElement.clientWidth,
    seenTop: part ? part.top : 0, seenBottom: part ? part.bottom : innerHeight,
  };
}

/**
 * Put `el` (position: absolute or fixed) right below `anchor`, or above it where the part of the frame in sight
 * (`part`) has no room below.
 */
function placeAt(el, anchor, part) {
  // left and top count from the box that holds the message (the page, a dialog, or the window)
  el.style.left = '0px';
  el.style.top = '0px';
  const origin = el.getBoundingClientRect();
  const { left, top } = placeNear(anchor.getBoundingClientRect(), origin, view(part));
  el.style.left = `${left - origin.left}px`;
  el.style.top = `${top - origin.top}px`;
}

/**
 * Put `el` (position: absolute) at the top right of the part of the view in sight (`part`; null: none, then of the
 * view), or of `box`, a dialog, where it shows in one; wholly in the view where the part in sight is its end.
 */
function placeTop(el, box, part) {
  const b = box ? box.getBoundingClientRect() : { left: 0, top: 0, right: document.documentElement.clientWidth };
  el.style.left = '0px';
  el.style.top = '0px';
  const origin = el.getBoundingClientRect();
  const left = Math.max(b.left + 8, b.right - origin.width - 16);
  el.style.left = `${left - origin.left}px`;
  el.style.top = `${topSpot(b.top, part ? part.top : 0, { height: origin.height, innerHeight: window.innerHeight }) - origin.top}px`;
}

/** Whether `x` is wholly in the part of this page's view that the window shows (`part`: withSeenPart; null: none). */
function inSight(x, part) {
  return !!part && isShown(x) && inSightRect(x.getBoundingClientRect(), view(part));
}

/**
 * Containers that a message must not be put in (homeOf): a link, a button, a label (a click on the message's text
 * would toggle the box it labels), a heading (its name, by which a screen reader lists the page's headings, would
 * take the message's text: a card's title in the list), a form (Enter in the message's address field would send
 * it), a <details> (closed, it hides what follows its summary), a select, a drawing (SVG: a box of HTML in it is
 * not drawn), anything with a role of its own (a group of radio buttons, the search form, a popover, which goes
 * when the focus leaves it), a live region (drawn anew as it changes, and read out with the message in it) and the
 * search field's description (the examples under it, its aria-describedby: the description would take the
 * message's title).
 */
const NO_HOME = 'a, button, label, h1, h2, h3, h4, h5, h6, summary, details, form, select, svg, [role], [aria-live], .search-hint';

/**
 * Where a message that stays goes in the page (stickyNote): right after where the reader is (`opener`, the element
 * with the focus), so that Tab and a screen reader's reading reach it next, not after the whole page; outside the
 * containers of NO_HOME around that control.  In a box with the focus that holds controls (<main>, which the page
 * focuses after it changed), at the start of the part of it that is shown and holds controls (the view of the list
 * or of a page, which the page draws anew as the reader goes on: the message then shows anew where the reader is);
 * after one that holds none (a title).  At the start of the page where nothing has the focus; in `dialog`, the
 * dialog it belongs to, at its end where the focus is not in it.
 * -> [parent, the node it goes before (null: at the end)]
 */
function homeOf(opener, dialog) {
  const root = dialog || document.body;
  if (!(opener instanceof Element) || opener === root || !root.contains(opener)) return [root, dialog ? null : root.firstChild];
  let at = opener;
  for (let p = opener.parentElement; p && p !== root; p = p.parentElement) {
    if (p.matches(NO_HOME)) at = p;
  }
  if (at === opener && !isControl(opener) && opener.querySelector(CONTROLS)) {
    const box = [...opener.children].find((c) => !c.hidden && c.querySelector(CONTROLS)) || opener;
    return [box, box.firstChild];
  }
  return [at.parentNode, at.nextSibling];
}

/**
 * Put a message that stays into the page at the reader's place (homeOf) and show it in the top layer (a popover):
 * above everything, and laid out as a box of its own wherever its place is (no box around it cuts it off or
 * moves it).  A browser without popovers gets it at the end of the page, or of the dialog it belongs to.
 */
function showInPage(el, opener, dialog) {
  if (typeof el.showPopover === 'function') {
    const [parent, next] = homeOf(opener, dialog);
    parent.insertBefore(el, next);
    el.setAttribute('popover', 'manual');
    try {
      el.showPopover();
      return;
    } catch {
      el.removeAttribute('popover');
    }
  }
  (dialog || document.body).appendChild(el);
}

let notesAsked = 0; // messages asked for (stickyNote): one still waiting for withSeenPart gives way to a later one

/**
 * A message that stays until it is closed (its button, Escape), named `title`, with `text` and the controls `row`.
 * It shows right at `anchor`, the link or button it is about, while that is in sight (inView), else at the control
 * that has the focus; a corner of the frame need not be in sight (a notebook's frame may be taller than the window
 * around it).  A message that comes after the reader moved on (a document that took long) shows at the control the
 * reader is on now while that is in sight (typing a new search: under the search box; back in the list: under the
 * title of the community's card, whose link then has the focus); where neither is in sight (the reader scrolled
 * the frame or the notebook around it), it shows in a frame at the top of the part the window shows
 * (withSeenPart): neither the frame nor the window scrolls for it, and where none of the frame is in sight, it
 * waits at the top of the frame's view; where the window shows only the frame's end, it ends 8 px above the
 * frame's lower edge.  A message at a control scrolls into view by the least it takes.  In the page it comes right
 * after where the reader is (homeOf: next for Tab and for a screen reader), shown in the top layer; where the page
 * draws that place anew (a new search, back to the list, another community), it shows anew, where the reader is
 * then.  `focus`, one of `row`, takes the focus where the reader's keys go nowhere else and the message is wholly in
 * sight (takesFocus): it is then an alert dialog, not modal, and when it closes the focus goes back to where it was
 * (to a popover's button when the popover closed meanwhile, as a popover does when the focus leaves it).  Where the
 * reader is on another control meanwhile (typing a new search), or outside the page, or the message is not wholly
 * in sight, it is a status that takes no key of the reader's: the next Tab or the next few reach it, and a live
 * region that was on the page before says it.  A message shown anew takes the focus only where it had it when the
 * page drew its place anew (`noFocus` otherwise: a status).  While a modal dialog is open everything else is inert:
 * the message shows in the dialog when `anchor` is in it, otherwise once the dialog has closed.
 */
function stickyNote(note) {
  const asked = ++notesAsked;
  withSeenPart((part) => {
    if (asked === notesAsked) showNote(note, part);
  });
}

/** stickyNote, once the part of the frame in sight is known (`part`: withSeenPart). */
function showNote(note, part) {
  const { title, text, row, focus, anchor, noFocus = false } = note;
  const dialog = anchor instanceof Element ? anchor.closest('dialog[open]') : null;
  if (waitsForModals({ modals, inDialog: !!dialog })) {
    afterModals = () => stickyNote(note);
    return;
  }
  closeNote?.();
  const opener = document.activeElement;
  const panel = opener instanceof Element ? opener.closest('.popover[id]') : null;
  const toggle = panel ? document.querySelector(`[aria-controls="${panel.id}"]`) : null;
  const { at, place: spot } = noteSpot([anchor, opener], { inView: (x) => inView(x, part), dialog: !!dialog, framed: inFrame() });
  const inPage = spot !== 'corner'; // in the page (scrolls with it), else in the corner of the window
  const textId = `note-${Math.random().toString(36).slice(2, 8)}`;
  const closeBtn = h('button', { type: 'button', class: 'iconbtn toast-close', 'aria-label': t('close'), title: t('close') }, icon('close', 16));
  const el = h('div', { class: inPage ? 'toast toast-warn toast-sticky toast-at' : 'toast toast-warn toast-sticky', 'aria-label': title, 'aria-describedby': textId },
    icon('warn', 16),
    h('div', { class: 'toast-body' }, h('p', { id: textId }, text), h('div', { class: 'toast-row' }, row)),
    closeBtn);
  const place = () => {
    if (!at) placeTop(el, dialog, part);
    else if (at.isConnected) placeAt(el, at, part);
  };
  // The page may draw the box the message is in anew (a list that searched anew, the list again after a
  // community, another community): the message shows anew where the reader is then, a frame later, once the page
  // has given the focus back (app.js: to the card of the community, to <main> or the title of a new page), unless a
  // later message was asked for meanwhile (stickyNote).  It takes the focus again only where it had it then
  // (`holds`: the focus went into it and nowhere else since, as where the page drew its box anew under it); one the
  // reader left (for a link to another community) or never entered shows as a status, and the focus stays where
  // the page put it (a new page's title).  (In a dialog it goes with the dialog.)
  const asked = notesAsked;
  let holds = false;
  const trackFocus = (ev) => {
    holds = el.contains(ev.target);
  };
  const keep = inPage && !dialog && typeof MutationObserver === 'function'
    ? new MutationObserver(() => {
      if (el.isConnected || closeNote !== close) return;
      close();
      requestAnimationFrame(() => {
        if (asked === notesAsked) stickyNote({ ...note, noFocus: !holds });
      });
    })
    : null;
  const close = () => {
    if (closeNote !== close) return;
    closeNote = null;
    keep?.disconnect();
    document.removeEventListener('focusin', trackFocus, true);
    if (inPage) window.removeEventListener('resize', place);
    const hadFocus = el.contains(document.activeElement);
    if (inPage) el.remove();
    else removeToast(el);
    if (hadFocus) focusBack([opener, toggle, at], (x) => x instanceof HTMLElement && x !== document.body && x.isConnected)?.focus({ preventScroll: true });
  };
  el.addEventListener('keydown', (ev) => {
    if (ev.key !== 'Escape') return;
    ev.stopPropagation();
    close();
  });
  closeBtn.addEventListener('click', close);
  if (inPage) {
    showInPage(el, opener, dialog);
    place();
    window.addEventListener('resize', place);
    keep?.observe(document.body, { childList: true, subtree: true });
  } else if (!showToast(el)) return;
  closeNote = close;
  document.addEventListener('focusin', trackFocus, true); // before it takes the focus: `holds` follows that too
  const take = !noFocus && takesFocus({
    hasFocus: document.hasFocus(),
    onAnchor: anchor instanceof Element && opener instanceof Element && anchor.contains(opener),
    onControl: isControl(opener),
    inSight: inSight(el, part),
  });
  el.setAttribute('role', take ? 'alertdialog' : 'status');
  if (take) focus.focus({ preventScroll: true });
  else {
    // said once, by a live region that was on the page before it (one that comes with its text is not reliably
    // announced)
    el.setAttribute('aria-live', 'off');
    announce(`${title}. ${text}`, dialog);
  }
  // at a control the message is in sight once it is wholly in view; at the top of the part in sight it is in
  // sight as it is (the window shows that part), and in the corner of a window of its own too
  if (spot === 'at') el.scrollIntoView({ block: 'nearest', inline: 'nearest' });
}

/** Elements that take the reader's keys or clicks as a control does (isControl). */
const CONTROLS = 'a[href], button, input, select, textarea, summary, [contenteditable]:not([contenteditable="false"])';

/**
 * Whether `x` (the element with the focus) is a control the reader uses: anything but the page itself and a box
 * the page focused to show where the reader is (tabindex -1: <main> after the page changed, a title, a section).
 */
function isControl(x) {
  if (!(x instanceof Element) || x === document.body || x === document.documentElement) return false;
  return x.matches(CONTROLS) || !(x.tabIndex < 0);
}

/**
 * Say that no tab opened or that the frame does not let the page print (`what`: 'tab' | 'print'),
 * and offer `address` to copy and open in a tab of its own: a message right at `anchor`, the link
 * or button that was used (stickyNote), with the focus on the address where it takes the focus.
 */
export function frameRefused(what, address = location.href, anchor = null) {
  const field = h('input', { type: 'text', class: 'input toast-address', readonly: true, value: address, spellcheck: 'false', 'aria-label': t('frame.address') });
  field.addEventListener('focus', () => field.select());
  return stickyNote({
    title: t(what === 'print' ? 'frame.titlePrint' : 'frame.titleTab'),
    text: `${t(what === 'print' ? 'frame.noPrint' : 'frame.noTab')} ${t('frame.openOwn')}`,
    row: [field, copyButton(t('frame.copy'), () => address)],
    focus: field,
    anchor,
  });
}

/** A document that came after the click stopped counting: a button opens it, with a click of its own. */
function documentReady(blob, anchor) {
  const open = h('button', { type: 'button', class: 'btn btn-small btn-primary' }, icon('external', 15), h('span', null, t('frame.openDoc')));
  open.addEventListener('click', () => {
    closeNote?.(); // this message
    openTab(blobUrl(blob), { address: location.href, anchor });
  });
  return stickyNote({ title: t('frame.titleReady'), text: t('frame.ready'), row: [open], focus: open, anchor });
}

/**
 * Open `url` in a new tab.  window.open returns null when no tab opened (a frame sandboxed without
 * allow-popups, the popup blocker), but also when a page of another site frames this one with
 * Cross-Origin-Opener-Policy: same-origin: the tab opens, and this page gets no handle on it.  A
 * tab that opens in front takes the focus from this page at once (within a few dozen ms) and hides
 * it; where neither happened, frameRefused says so and offers `address`, right at `anchor`.  Only a
 * change counts: a page that was hidden or had lost the focus before the call (the reader went to
 * another tab while a document loaded) gives no sign either way, and gets the message, whose words
 * ("if no new tab opened") also fit a tab that opened.  -> the window or null
 */
export function openTab(url, { address = url, anchor = null } = {}) {
  const hadFocus = document.hasFocus();
  const wasHidden = document.hidden;
  let win = null;
  try {
    win = window.open(url, '_blank');
  } catch {
    win = null;
  }
  if (win) {
    try {
      win.opener = null; // the page in the new tab cannot reach back to this one
    } catch {
      /* already elsewhere */
    }
    return win;
  }
  let left = false;
  const onBlur = () => {
    left = true;
  };
  window.addEventListener('blur', onBlur);
  setTimeout(() => {
    window.removeEventListener('blur', onBlur);
    if (!tabOpened({ left, hidden: document.hidden, wasHidden, hadFocus, hasFocus: document.hasFocus() })) frameRefused('tab', address, anchor);
  }, TAB_WAIT);
  return null;
}

/**
 * Print the page.  A frame sandboxed without allow-modals ignores window.print() without a word,
 * and no beforeprint follows: the page then says so, right at `anchor` (the Print button), and
 * offers its address for a tab of its own.
 */
export function printPage(anchor = null) {
  let started = false;
  const mark = () => {
    started = true;
  };
  window.addEventListener('beforeprint', mark);
  try {
    window.print();
  } catch {
    /* refused */
  }
  // print() returns once the dialog is closed, or at once with beforeprint already fired; a
  // browser that prepares the page a moment later has a second for it
  setTimeout(() => {
    window.removeEventListener('beforeprint', mark);
    if (!started && inFrame()) frameRefused('print', location.href, anchor);
  }, 1000);
}

// --------------------------------------------------------------------------- decisions
// What the messages about frames decide, as functions of what the browser says (tests/web_ui.mjs checks them
// without a browser; the code above calls each of them).

/**
 * Whether a box `r` (getBoundingClientRect) is a control in sight, in a view of `innerHeight` x `clientWidth` of
 * which the window shows `seenTop` to `seenBottom` (the whole view by default; a frame taller than the window,
 * or scrolled partly out of it, shows a part): the size of a control, under a third of the view's height (not a
 * box such as <main>, whose end may be far from where the reader is), and reaching into the part in sight.
 */
export function inViewRect(r, { innerHeight, clientWidth, seenTop = 0, seenBottom = innerHeight }) {
  return r.height < innerHeight / 3 && r.bottom > seenTop && r.top < seenBottom && r.right > 0 && r.left < clientWidth;
}

/**
 * Where a message of `size` ({ width, height }) goes at a control whose box is `r`, in a view of `innerHeight`
 * x `clientWidth` of which the window shows `seenTop` to `seenBottom` (view coordinates; the whole view by
 * default): 6 px below the control, or 6 px above it where the part in sight has no room below and has room
 * above; its left edge at the control's, but at least 8 px from either side.  -> { left, top }
 */
export function placeNear(r, size, { innerHeight, clientWidth, seenTop = 0, seenBottom = innerHeight }) {
  const left = Math.max(8, Math.min(r.left, clientWidth - size.width - 8));
  const above = r.top - 6 - size.height;
  const top = r.bottom + 6 + size.height > seenBottom - 8 && above >= seenTop + 8 ? above : r.bottom + 6;
  return { left, top };
}

/**
 * Where (view coordinates) the top of a message goes that shows at the top of the part in sight (stickyNote): 8 px
 * below the top of that part (`seenTop`), or of the box it shows in (`boxTop`: a dialog's; 0 for the page) where
 * that is lower; but a message `height` tall ends at least 8 px above the bottom of the view (`innerHeight`): where
 * the window shows only the end of a frame (its last 40 px), the message is wholly in the frame, not cut off by
 * its lower edge, and comes wholly into sight as the reader scrolls back a little.  Never above the box's top.
 */
export function topSpot(boxTop, seenTop = 0, { height = 0, innerHeight = Infinity } = {}) {
  return Math.max(boxTop + 8, Math.min(Math.max(boxTop, seenTop) + 8, innerHeight - height - 8));
}

/**
 * Whether a box `r` (getBoundingClientRect) is wholly in sight: in the part of the view that the window shows
 * (`seenTop` to `seenBottom`, view coordinates) and within the view's width (`clientWidth`), a pixel either way for
 * rounding.  A message that takes the focus must be (takesFocus): the reader sees what has their keys.
 */
export function inSightRect(r, { clientWidth, seenTop, seenBottom }) {
  return r.top >= seenTop - 1 && r.bottom <= seenBottom + 1 && r.left >= -1 && r.right <= clientWidth + 1;
}

/**
 * Where a message that stays shows (stickyNote): at the first of `candidates` (the control it is about, then
 * the one that has the focus) that is in view (`inView`); with none in view, at the top of the view of the
 * dialog it belongs to (`dialog`) or of the frame (`framed`), where the reader is: 'top'; else in the corner of
 * the window, which is in view as it is: 'corner'.  -> { at, place: 'at' | 'top' | 'corner' }
 */
export function noteSpot(candidates, { inView, dialog = false, framed = false }) {
  const at = candidates.find(inView) || null;
  return { at, place: at ? 'at' : dialog || framed ? 'top' : 'corner' };
}

/**
 * Whether a message waits until the modal dialogs have closed (stickyNote): while one is open (`modals`)
 * everything else is inert, so a message about something outside it (`inDialog` false) would be out of reach.
 */
export function waitsForModals({ modals, inDialog }) {
  return modals > 0 && !inDialog;
}

/**
 * Whether a message that stays takes the focus (stickyNote): only where no key of the reader's would go anywhere
 * else, and the reader sees the message.  The page must have the focus (`hasFocus`; not where the reader is in the
 * notebook around the frame, or in another window), and it must be on the control the message is about
 * (`onAnchor`: the reader is still where the click was) or on no control (`onControl` false: the page itself, or a
 * box the page focused, such as <main> after the page changed).  Where the reader is on another control meanwhile
 * (typing a new search, a link of the list), the message takes nothing from them: their keys stay where they are,
 * and Enter does not open a document.  And the message must be wholly in sight (`inSight`: in the part of the
 * frame that the window shows): scrolling the notebook around the frame leaves the focus where it was, and Space,
 * the key that scrolls, would open a document from a message out of the reader's sight.
 */
export function takesFocus({ hasFocus, onAnchor, onControl, inSight }) {
  return !!hasFocus && !!inSight && (!!onAnchor || !onControl);
}

/**
 * Where the focus goes back when a message that had it closes: the first of `candidates` (the control that had
 * the focus before, the button of the popover it was in, the control the message is about) that `usable` takes
 * (still on the page): a popover closes when the focus leaves it, and its button is then the way back.
 */
export function focusBack(candidates, usable) {
  return candidates.find(usable) || null;
}

/** How long a click lets a page open a window at the most, in ms (the transient activation of a click in Chromium). */
const ACTIVATION_MS = 5000;

/**
 * Whether a click `elapsed` ms ago still lets the page open a window: the browser's own answer where it gives
 * one (navigator.userActivation.isActive: `active`; 5 s after the click in Chromium), else under a second; never
 * after ACTIVATION_MS.  The browser's answer is about the reader's last gesture, not this click: typing a new
 * search makes it yes again, but a document that comes 9 s after its click would open a tab in front of the
 * reader's typing.
 */
export function clickStillCounts({ active, elapsed }) {
  if (!(elapsed < ACTIVATION_MS)) return false;
  return typeof active === 'boolean' ? active : elapsed < 1000;
}

/**
 * How a document that needs the API key opens (keyedLink): in a tab of its own, the window that opened at the
 * click shows it ('window'); in a frame, a new tab while the click still counts (`counts`: 'tab'), after that a
 * message with a button, whose click counts anew ('ready': documentReady), since the popup blocker would stop
 * the tab.
 */
export function keyedOpen({ framed, counts }) {
  if (!framed) return 'window';
  return counts ? 'tab' : 'ready';
}

/**
 * Whether a tab opened in front, where window.open gave no handle on it (openTab): within TAB_WAIT this page
 * lost the focus (`left`: a blur came, or it `hadFocus` and has none now) or was hidden (`hidden`, where it was
 * not before: `wasHidden`).  Only a change counts: a page that was hidden or without the focus before the call
 * gives no sign either way, and gets the message.
 */
export function tabOpened({ left, hidden, wasHidden, hadFocus, hasFocus }) {
  return !!(left || (hidden && !wasHidden) || (hadFocus && !hasFocus));
}

// --------------------------------------------------------------------------- notices

/** Inline message box.  kind: info | warn | error | empty */
export function notice(kind, title, ...children) {
  return h('div', { class: `notice notice-${kind}`, role: kind === 'error' ? 'alert' : 'note' },
    h('span', { class: 'notice-ico' }, icon(kind === 'info' || kind === 'empty' ? 'info' : 'warn', 18)),
    h('div', { class: 'notice-body' }, title ? h('strong', { class: 'notice-title' }, title) : null, ...children));
}

/** Title of an error, by HTTP status. */
export function errorTitle(err) {
  const status = err && err.status;
  if (status === 400) return t('error.badRequest');
  if (status === 401) return t('error.unauthorized');
  if (status === 403) return t('error.forbidden');
  if (status === 404) return t('error.notFound');
  if (status === 409) return t('error.conflict');
  if (status === 429) return t('error.rateLimited');
  if (status === 502 || status === 503) return t('error.upstream');
  if (status === 0) return t('error.network');
  return t('error.generic');
}

/** Error box for a failed request: the server's own message (its JSON "detail") and a retry button. */
export function errorBox(err, retry, { title } = {}) {
  const detail = (err && (err.detail || err.message)) || String(err);
  return notice('error', title || errorTitle(err),
    h('p', { class: 'notice-detail' }, detail),
    err && err.status === 429 && err.retryAfter ? h('p', null, t('error.retryAfter', { s: err.retryAfter })) : null,
    retry ? h('p', null, h('button', { type: 'button', class: 'btn btn-small', onclick: retry }, t('retry'))) : null);
}

/** Segmented control (a radio group).  options: [{ value, label, title }] */
export function segmented({ label, options, value, onChange, cls = '' }) {
  const group = h('div', { class: `segmented ${cls}`.trim(), role: 'radiogroup', 'aria-label': label });
  const buttons = [];
  const set = (v, fire) => {
    for (const b of buttons) {
      const on = b.dataset.value === String(v);
      b.setAttribute('aria-checked', String(on));
      b.tabIndex = on ? 0 : -1;
    }
    if (!buttons.some((b) => b.tabIndex === 0) && buttons[0]) buttons[0].tabIndex = 0;
    if (fire) onChange?.(v);
  };
  options.forEach((opt, i) => {
    const b = h('button', { type: 'button', role: 'radio', class: 'seg', dataset: { value: String(opt.value) }, title: opt.title || null },
      opt.label, opt.count != null ? h('span', { class: 'seg-count' }, opt.count) : null);
    b.addEventListener('click', () => set(opt.value, true));
    b.addEventListener('keydown', (ev) => {
      const dir = ev.key === 'ArrowRight' || ev.key === 'ArrowDown' ? 1 : ev.key === 'ArrowLeft' || ev.key === 'ArrowUp' ? -1 : 0;
      if (!dir) return;
      ev.preventDefault();
      const next = (i + dir + options.length) % options.length;
      buttons[next].focus();
      set(options[next].value, true);
    });
    buttons.push(b);
    group.appendChild(b);
  });
  set(value, false);
  group._set = (v) => set(v, false);
  group._buttons = buttons;
  return group;
}
