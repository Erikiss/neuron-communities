// The note of a page whose scripts did not run (index.html #boot-fallback), as js/boot.js decides it: run in
// a document of its own here, with the page's load played step by step.  The note must show at once when the
// scripts failed (DOMContentLoaded came, and the note app.js removes first thing is still there), show as
// "takes long" when a module never arrives (no DOMContentLoaded after the wait), and never when the scripts
// ran.  Checked as well: the parts of the other files that the decision relies on (index.html loads boot.js as
// a classic script and holds the note with both texts, app.js removes it, styles.css shows it for each state),
// and the colour scheme and language boot.js sets before the first paint.  tests/test_web_boot.py runs this.
//
//   node tests/web_boot.mjs [WEB_DIR]    (default: src/nc_interface/web)

import { readFileSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import vm from 'node:vm';

const web = resolve(process.argv[2] || join(dirname(fileURLToPath(import.meta.url)), '..', 'src', 'nc_interface', 'web'));
const read = (path) => readFileSync(join(web, path), 'utf8');
const problems = [];
const check = (ok, problem) => {
  if (!ok) problems.push(problem);
};

/**
 * js/boot.js run in a document of its own.  `stored`: what localStorage holds (null: storage that throws, as
 * in a sandboxed frame); `language`: the browser's.  -> the steps of a page load and what boot.js made of them.
 */
function boot({ stored = {}, language = 'en-US' } = {}) {
  const listeners = [];
  const timers = [];
  const attributes = new Map();
  let note = { id: 'boot-fallback' };
  const root = { className: '', lang: 'en', setAttribute: (name, value) => attributes.set(name, String(value)) };
  const document = {
    documentElement: root,
    addEventListener: (type, listener) => listeners.push({ type, listener }),
    getElementById: (id) => (id === 'boot-fallback' ? note : null),
  };
  const localStorage = {
    getItem(key) {
      if (stored === null) throw new Error('SecurityError: storage is not available');
      return Object.hasOwn(stored, key) ? stored[key] : null;
    },
  };
  const setTimeout = (fn, ms) => timers.push({ fn, ms: Number(ms) || 0, done: false });
  vm.runInContext(read('js/boot.js'), vm.createContext({ document, localStorage, navigator: { language }, setTimeout }), {
    filename: 'js/boot.js',
  });
  return {
    root,
    attributes,
    timers,
    /** app.js ran: it removes the note first thing. */
    scriptsRan: () => {
      note = null;
    },
    /** The document is parsed and every module script has run (or failed). */
    domContentLoaded: () => listeners.filter((l) => l.type === 'DOMContentLoaded').forEach((l) => l.listener({})),
    /** `ms` pass: every timer due by then fires. */
    wait: (ms) => timers.filter((t) => !t.done && t.ms <= ms).forEach((t) => {
      t.done = true;
      t.fn();
    }),
    classes: () => root.className.split(/\s+/).filter(Boolean),
  };
}

const FAILED = 'boot-failed';
const SLOW = 'boot-slow';

// The scripts ran: no note, neither at DOMContentLoaded nor after any wait.
{
  const page = boot();
  check(page.classes().includes('js'), `boot.js does not mark the page as scripted (.js): ${page.root.className}`);
  page.scriptsRan();
  page.domContentLoaded();
  page.wait(60_000);
  check(!page.classes().includes(FAILED) && !page.classes().includes(SLOW),
    `a page whose scripts ran shows the note: ${page.root.className}`);
}

// The scripts failed: DOMContentLoaded comes and the note is still there, so it shows at once (no wait).
{
  const page = boot();
  page.domContentLoaded();
  check(page.classes().includes(FAILED), `a page whose scripts failed does not show the note at DOMContentLoaded: ${page.root.className}`);
  page.wait(60_000);
  check(!page.classes().includes(SLOW), `a page whose scripts failed also says that they take long: ${page.root.className}`);
}

// A module that never arrives holds DOMContentLoaded back: the note says "takes long", after a wait that a
// slow but working connection does not reach and a reader does not give up before.
{
  const page = boot();
  const waits = page.timers.map((t) => t.ms);
  check(waits.length === 1, `boot.js should set one timer for the slow note, it sets ${waits.length}`);
  const wait = Math.max(0, ...waits);
  check(wait >= 5000 && wait <= 15000, `the slow note should wait 5 to 15 s, it waits ${wait} ms`);
  page.wait(wait - 1);
  check(!page.classes().includes(SLOW), `the slow note shows before its wait: ${page.root.className}`);
  page.wait(wait);
  check(page.classes().includes(SLOW), `a page whose modules never arrive does not show the note after ${wait} ms: ${page.root.className}`);
  check(!page.classes().includes(FAILED), `a page that is still loading says that its scripts failed: ${page.root.className}`);
}

// A slow module that arrives before the wait: DOMContentLoaded after the scripts ran, no note.
{
  const page = boot();
  page.wait(1000);
  page.scriptsRan();
  page.domContentLoaded();
  page.wait(60_000);
  check(!page.classes().includes(SLOW) && !page.classes().includes(FAILED), `a page that loaded slowly but fully shows the note: ${page.root.className}`);
}

// Colour scheme and language before the first paint: the stored choice, else the browser's language.
{
  const page = boot({ stored: { 'nc.theme': 'dark', 'nc.lang': 'de' }, language: 'en-US' });
  check(page.attributes.get('data-theme') === 'dark', `stored theme dark gives data-theme=${page.attributes.get('data-theme')}`);
  check(page.root.lang === 'de', `stored language de gives lang=${page.root.lang}`);
}
{
  const page = boot({ stored: { 'nc.theme': 'neon', 'nc.lang': 'fr' }, language: 'de-AT' });
  check(!page.attributes.has('data-theme'), `an unknown stored theme sets data-theme=${page.attributes.get('data-theme')}`);
  check(page.root.lang === 'de', `an unknown stored language with a German browser gives lang=${page.root.lang}`);
}
{
  const page = boot({ stored: null, language: 'en-GB' });
  check(page.root.lang === 'en' && page.classes().includes('js'), `storage that throws stops boot.js: lang=${page.root.lang} class=${page.root.className}`);
  page.domContentLoaded();
  check(page.classes().includes(FAILED), 'storage that throws keeps the note of failed scripts from showing');
}

// What the decision relies on in the other files.
const html = read('index.html');
const head = html.slice(0, html.indexOf('</head>'));
const bootTag = /<script\b[^>]*\bsrc="static\/js\/boot\.js"[^>]*>/.exec(head);
check(bootTag && !/\btype=|\bdefer\b|\basync\b/.test(bootTag[0]),
  `index.html must load js/boot.js in <head> as a classic, blocking script: ${bootTag ? bootTag[0] : 'not there'}`);
const noteStart = html.indexOf('id="boot-fallback"');
const noteHtml = noteStart < 0 ? '' : html.slice(noteStart, html.indexOf('</div>', noteStart));
check(noteStart >= 0, 'index.html has no note #boot-fallback');
for (const text of ['boot-failed-text', 'boot-slow-text']) {
  const n = (noteHtml.match(new RegExp(`class="${text}"`, 'g')) || []).length;
  check(n === 2, `the note in index.html should have a .${text} in German and in English, it has ${n}`);
}
check(/^[^\n/]*document\.getElementById\('boot-fallback'\)\?*\.remove\(\)/m.test(read('app.js')),
  'app.js does not remove the note #boot-fallback (every page would then say that its scripts failed)');

const css = read('styles.css').replace(/\/\*[\s\S]*?\*\//g, '');
/** The declarations of every rule whose selector list names `selector` (spaces as written). */
const rules = (selector) => [...css.matchAll(/([^{}]+)\{([^}]*)\}/g)]
  .filter(([, selectors]) => selectors.split(',').map((s) => s.trim().replace(/\s+/g, ' ')).includes(selector))
  .map(([, , body]) => body);
const shows = (selector) => rules(selector).some((body) => /visibility:\s*visible/.test(body));
check(rules('.js .boot-fallback').some((body) => /visibility:\s*hidden/.test(body)),
  'styles.css does not keep the note out of sight while the scripts load (.js .boot-fallback)');
check(shows(`.js.${FAILED} .boot-fallback`), `styles.css does not show the note of failed scripts (.js.${FAILED} .boot-fallback)`);
check(shows(`.js.${SLOW} .boot-fallback`), `styles.css does not show the note of slow scripts (.js.${SLOW} .boot-fallback)`);
check(rules(`.${SLOW}:not(.${FAILED}) .boot-slow-text`).some((body) => /display:\s*inline/.test(body)),
  'styles.css does not show the "takes long" text of the note while the scripts are slow');
check(rules(`.${SLOW}:not(.${FAILED}) .boot-failed-text`).some((body) => /display:\s*none/.test(body)),
  'styles.css does not hide the "could not load" text of the note while the scripts are slow');

if (problems.length) {
  for (const problem of problems) console.log(`::error::${problem}`);
  console.log(`boot note check FAILED (${problems.length} problems)`);
  process.exit(1);
}
console.log('boot note check ok: no note when the scripts ran, at once when they failed, after the wait when they hang');
