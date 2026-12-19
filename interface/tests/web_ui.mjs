// The decisions of the page's messages about frames (js/ui.js), checked without a browser: where a message
// shows (at the control it is about while that is in sight, else at the top of the part of the frame that the
// window shows, or in the corner of the window), where it goes when that part has no room below the control,
// whether it is wholly in sight, whether it waits for a modal dialog, whether it takes the focus, where the focus
// goes back when it closes,
// whether a click still lets the page open a window, how a document that needs the API key opens, and whether a
// tab opened in front where window.open gave no handle on it.
// Each is a pure function of what the browser says, and the code of ui.js calls each of them (checked below),
// so that a wrong edit to one of these decisions fails here, not only in a browser.  What the code hands them and
// does with their answers, tests/web_ui_dom.mjs checks on a small DOM.  tests/test_web_ui.py runs both on the page
// and on copies with such an edit, which it must refuse.
//
//   node tests/web_ui.mjs [WEB_DIR]    (default: src/nc_interface/web)

import { readFileSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';

const web = resolve(process.argv[2] || join(dirname(fileURLToPath(import.meta.url)), '..', 'src', 'nc_interface', 'web'));
const file = join(web, 'js', 'ui.js');

// What the modules use of a browser when they load: the stored language and key, and the page's lang attribute.
const stored = new Map();
const storage = {
  getItem: (key) => stored.get(key) ?? null,
  setItem: (key, value) => stored.set(key, String(value)),
  removeItem: (key) => stored.delete(key),
};
const browser = { localStorage: storage, sessionStorage: storage, document: { documentElement: {} } };
for (const [name, value] of Object.entries(browser)) {
  Object.defineProperty(globalThis, name, { value, configurable: true, writable: true });
}
const ui = await import(pathToFileURL(file).href);

const problems = [];
let checks = 0;
function check(what, got, want) {
  checks += 1;
  if (JSON.stringify(got) !== JSON.stringify(want)) {
    problems.push(`${what}: got ${JSON.stringify(got)}, expected ${JSON.stringify(want)}`);
  }
}

const DECISIONS = ['inViewRect', 'placeNear', 'topSpot', 'inSightRect', 'noteSpot', 'waitsForModals', 'takesFocus', 'focusBack', 'clickStillCounts', 'keyedOpen', 'tabOpened'];
const missing = DECISIONS.filter((name) => typeof ui[name] !== 'function');
if (missing.length) {
  console.log(`ui.js exports no ${missing.join(', ')}`);
  process.exit(1);
}

// ------------------------------------------------------------------ the code uses every decision
// A decision that the code no longer calls would pass every check below while the page decides otherwise.
const source = readFileSync(file, 'utf8');
for (const name of DECISIONS) {
  const calls = (source.match(new RegExp(`(?<![\\w.])${name}\\(`, 'g')) || []).length - 1; // less its definition
  check(`ui.js calls ${name} (besides defining it)`, calls >= 1, true);
}

// ------------------------------------------------------------------ inViewRect: a control in view
const view = { innerHeight: 800, clientWidth: 1000 };
const box = (top, height, left = 100, width = 120) => ({ top, bottom: top + height, left, right: left + width, height, width });
check('inViewRect: a button in view', ui.inViewRect(box(100, 30), view), true);
check('inViewRect: a button partly above the view', ui.inViewRect(box(-20, 30), view), true);
check('inViewRect: a button scrolled away above', ui.inViewRect(box(-40, 30), view), false);
check('inViewRect: a button below the view', ui.inViewRect(box(800, 30), view), false);
check('inViewRect: a button right of the view', ui.inViewRect(box(100, 30, 1000), view), false);
check('inViewRect: a button left of the view', ui.inViewRect(box(100, 30, -120), view), false);
// a box such as <main> or a list reaches into the view, but its end may be far from where the reader is
check('inViewRect: a box taller than a third of the view', ui.inViewRect(box(0, 400), view), false);
check('inViewRect: a box of a third of the view', ui.inViewRect(box(0, 800 / 3), view), false);
check('inViewRect: a box just under a third of the view', ui.inViewRect(box(0, 266), view), true);
// a frame taller than the window around it (900 px in a 650 px window), or scrolled partly out of it: the window
// shows a part of the frame's view, and only a control in that part is in sight
const topPart = { innerHeight: 900, clientWidth: 1240, seenTop: 0, seenBottom: 359 }; // the frame's top 359 px
const endPart = { innerHeight: 900, clientWidth: 1240, seenTop: 860, seenBottom: 900 }; // its last 40 px
check('inViewRect: a button in the part of the frame in sight', ui.inViewRect(box(319, 28), topPart), true);
check('inViewRect: a button partly in the part in sight', ui.inViewRect(box(350, 28), topPart), true);
check('inViewRect: a button in the frame\'s view below the part in sight', ui.inViewRect(box(400, 28), topPart), false);
check('inViewRect: a button in the frame\'s view above the part in sight', ui.inViewRect(box(319, 28), endPart), false);
check('inViewRect: a button in the last part of the frame in sight', ui.inViewRect(box(866, 28), endPart), true);
// the size of a control counts against the frame's view, not the part in sight: a button in a sliver of it is one
check('inViewRect: a button in a sliver of the frame in sight', ui.inViewRect(box(870, 28), endPart), true);

// ------------------------------------------------------------------ placeNear: below the control, else above
const note = { width: 300, height: 100 };
check('placeNear: below a control with room below', ui.placeNear(box(100, 30, 50), note, view), { left: 50, top: 136 });
check('placeNear: above a control near the bottom', ui.placeNear(box(700, 30, 50), note, view), { left: 50, top: 594 });
check('placeNear: below a control without room above either', ui.placeNear(box(40, 30, 50), note, { innerHeight: 150, clientWidth: 1000 }), { left: 50, top: 76 });
check('placeNear: below where it just fits', ui.placeNear(box(100, 30, 50), note, { innerHeight: 244, clientWidth: 1000 }), { left: 50, top: 136 });
check('placeNear: above where it does not fit below by a pixel', ui.placeNear(box(120, 30, 50), note, { innerHeight: 263, clientWidth: 1000 }), { left: 50, top: 14 });
check('placeNear: kept 8 px from the right side', ui.placeNear(box(100, 30, 900), note, view), { left: 692, top: 136 });
check('placeNear: kept 8 px from the left side', ui.placeNear(box(100, 30, -20), note, view), { left: 8, top: 136 });
check('placeNear: a message wider than the view starts at 8 px', ui.placeNear(box(100, 30, 400), { width: 1200, height: 100 }, view), { left: 8, top: 136 });
// in the part of a frame in sight: the room below and above is that part's, not the frame's view
const toastSize = { width: 300, height: 60 };
check('placeNear: above a control at the bottom of the part of the frame in sight', ui.placeNear(box(319, 28, 50), toastSize, topPart), { left: 50, top: 253 });
check('placeNear: below a control with room below in the part in sight', ui.placeNear(box(100, 28, 50), toastSize, topPart), { left: 50, top: 134 });
check('placeNear: below a control at the top of a part in sight that starts lower', ui.placeNear(box(310, 28, 50), toastSize, { ...topPart, seenTop: 300, seenBottom: 900 }), { left: 50, top: 344 });
check('placeNear: below where the part in sight has room on neither side', ui.placeNear(box(319, 28, 50), toastSize, { ...topPart, seenTop: 260 }), { left: 50, top: 353 });

// ------------------------------------------------------------------ topSpot: the top of the part in sight
check('topSpot: 8 px below the top of the view', ui.topSpot(0), 8);
check('topSpot: 8 px below the top of the part of the frame in sight', ui.topSpot(0, 860), 868);
check('topSpot: 8 px below the top of a dialog', ui.topSpot(120, 0), 128);
check('topSpot: in a dialog whose top is out of sight, 8 px below the top of the part in sight', ui.topSpot(120, 300), 308);
// a message 96 px tall in a frame's view of 900 px: where the window shows only the frame's end, the message ends
// 8 px above the frame's lower edge (wholly in the frame, not cut off by it), never above the box it shows in
const tall = { height: 96, innerHeight: 900 };
check('topSpot: where the window shows only the end of the frame, wholly in the frame', ui.topSpot(0, 860, tall), 796);
check('topSpot: just where it fits, 8 px below the top of the part in sight', ui.topSpot(0, 796 - 8, tall), 796);
check('topSpot: the top of the part in sight with room below it', ui.topSpot(0, 300, tall), 308);
check('topSpot: the top of the view where the whole view is in sight', ui.topSpot(0, 0, tall), 8);
check('topSpot: in a dialog whose top is out of sight, with room below', ui.topSpot(120, 300, tall), 308);
check('topSpot: never above the box it shows in, even in a short view', ui.topSpot(120, 300, { height: 96, innerHeight: 150 }), 128);

// ------------------------------------------------------------------ inSightRect: wholly in the part in sight
const seen = { clientWidth: 1240, seenTop: 300, seenBottom: 900 };
check('inSightRect: a message in the part in sight', ui.inSightRect(box(308, 96, 904, 320), seen), true);
check('inSightRect: a message in the part in sight but for a rounding pixel', ui.inSightRect(box(299.5, 96, 904, 320.5), seen), true);
check('inSightRect: a message above the part in sight (the notebook was scrolled on)', ui.inSightRect(box(8, 96, 904, 320), seen), false);
check('inSightRect: a message reaching above the part in sight', ui.inSightRect(box(250, 96, 904, 320), seen), false);
check('inSightRect: a message reaching below the part in sight', ui.inSightRect(box(850, 96, 904, 320), seen), false);
check('inSightRect: a message cut off by the right side of the view', ui.inSightRect(box(308, 96, 1000, 320), seen), false);
check('inSightRect: a message cut off by the left side of the view', ui.inSightRect(box(308, 96, -20, 320), seen), false);
check('inSightRect: a message at the end of a frame of which the window shows the last 40 px', ui.inSightRect(box(796, 96, 904, 320), { ...seen, seenTop: 860 }), false);

// ------------------------------------------------------------------ noteSpot: where a message that stays shows
const anchor = { name: 'anchor' };
const opener = { name: 'opener' };
const shown = (...visible) => (x) => visible.includes(x);
const spot = (candidates, opts) => {
  const { at, place } = ui.noteSpot(candidates, opts);
  return { at: at ? at.name : null, place };
};
check('noteSpot: at the control it is about, in view', spot([anchor, opener], { inView: shown(anchor, opener), framed: true }), { at: 'anchor', place: 'at' });
check('noteSpot: at the control with the focus when the other left the view', spot([anchor, opener], { inView: shown(opener), framed: true }), { at: 'opener', place: 'at' });
check('noteSpot: at the top of the frame when neither is in view', spot([anchor, opener], { inView: shown(), framed: true }), { at: null, place: 'top' });
check('noteSpot: at the top of a dialog when neither is in view', spot([anchor, opener], { inView: shown(), dialog: true }), { at: null, place: 'top' });
check('noteSpot: in the corner of a window of its own', spot([anchor, opener], { inView: shown() }), { at: null, place: 'corner' });
check('noteSpot: no control at all, in a frame', spot([null, null], { inView: (x) => !!x, framed: true }), { at: null, place: 'top' });

// ------------------------------------------------------------------ waitsForModals
check('waitsForModals: a message about something outside an open modal dialog waits', ui.waitsForModals({ modals: 1, inDialog: false }), true);
check('waitsForModals: a message in the open dialog shows', ui.waitsForModals({ modals: 1, inDialog: true }), false);
check('waitsForModals: no dialog open', ui.waitsForModals({ modals: 0, inDialog: false }), false);

// ------------------------------------------------------------------ takesFocus: no key of the reader's is taken
const takes = (o) => ui.takesFocus({ hasFocus: true, onAnchor: false, onControl: false, inSight: true, ...o });
check('takesFocus: the reader is still at the link the message is about', takes({ onAnchor: true, onControl: true }), true);
check('takesFocus: the focus is on no control (the page, <main>)', takes({}), true);
check('takesFocus: the reader is on another control (typing a new search)', takes({ onControl: true }), false);
check('takesFocus: the reader is outside the page (the notebook around the frame)', takes({ hasFocus: false, onAnchor: true, onControl: true }), false);
check('takesFocus: outside the page, the focus of the page on nothing', takes({ hasFocus: false }), false);
// the notebook around the frame was scrolled on: the focus is still on the link, but the message is out of sight,
// and Space (the key that scrolls) would open a document from it
check('takesFocus: the message is not wholly in sight, the reader still at the link', takes({ onAnchor: true, onControl: true, inSight: false }), false);
check('takesFocus: the message is not wholly in sight, the focus on no control', takes({ inSight: false }), false);

// ------------------------------------------------------------------ focusBack: through a closed popover
const onPage = (...here) => (x) => here.includes(x);
const toggle = { name: 'toggle' };
check('focusBack: to the control that had the focus', ui.focusBack([opener, toggle, anchor], onPage(opener, toggle, anchor)), opener);
check("focusBack: to the popover's button when the popover closed meanwhile", ui.focusBack([opener, toggle, anchor], onPage(toggle, anchor)), toggle);
check('focusBack: to the control the message is about', ui.focusBack([opener, null, anchor], onPage(anchor)), anchor);
check('focusBack: nowhere when none is left', ui.focusBack([opener, toggle, anchor], onPage()), null);

// ------------------------------------------------------------------ clickStillCounts and keyedOpen
check("clickStillCounts: the browser's answer, yes", ui.clickStillCounts({ active: true, elapsed: 4900 }), true);
check("clickStillCounts: the browser's answer, no (5 s after the click in Chromium)", ui.clickStillCounts({ active: false, elapsed: 10 }), false);
check('clickStillCounts: without an answer, a click under a second ago', ui.clickStillCounts({ active: undefined, elapsed: 999 }), true);
check('clickStillCounts: without an answer, a click a second ago', ui.clickStillCounts({ active: undefined, elapsed: 1000 }), false);
// the browser's answer is about the reader's last gesture: typing after the click makes it yes again
check("clickStillCounts: a later gesture of the reader's does not make a click 9 s ago count", ui.clickStillCounts({ active: true, elapsed: 9000 }), false);
check('clickStillCounts: nor one 5 s ago', ui.clickStillCounts({ active: true, elapsed: 5000 }), false);
check('clickStillCounts: the browser says yes just under 5 s after the click', ui.clickStillCounts({ active: true, elapsed: 4999 }), true);
check('keyedOpen: a tab of its own shows it in the window opened at the click', ui.keyedOpen({ framed: false, counts: false }), 'window');
check('keyedOpen: in a frame, a new tab while the click counts', ui.keyedOpen({ framed: true, counts: true }), 'tab');
check('keyedOpen: in a frame, a message with a button after that', ui.keyedOpen({ framed: true, counts: false }), 'ready');

// ------------------------------------------------------------------ tabOpened: did a tab open in front?
const tab = (o) => ui.tabOpened({ left: false, hidden: false, wasHidden: false, hadFocus: true, hasFocus: true, ...o });
check('tabOpened: the focus left (a blur came)', tab({ left: true }), true);
check('tabOpened: the page was hidden', tab({ hidden: true }), true);
check('tabOpened: the page lost the focus it had', tab({ hasFocus: false }), true);
check('tabOpened: no sign at all (no tab: the message)', tab({}), false);
// only a change counts: a page that was hidden or without the focus before the call gives no sign either way
check('tabOpened: a page hidden before the call', tab({ hidden: true, wasHidden: true, hadFocus: false, hasFocus: false }), false);
check('tabOpened: a page without the focus before the call', tab({ hadFocus: false, hasFocus: false }), false);
check('tabOpened: a page hidden before the call that then lost a blur', tab({ hidden: true, wasHidden: true, left: true }), true);

if (problems.length) {
  console.log(`${problems.length} of ${checks} checks failed:`);
  for (const p of problems) console.log(`  - ${p}`);
  process.exit(1);
}
console.log(`frame message decisions ok: ${checks} checks`);
