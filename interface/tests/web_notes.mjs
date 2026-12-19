// The page's own words for the server's notes (js/i18n.js serverNote), checked on the wordings the service
// sends: tests/test_web_notes.py writes them from the service's own code (a JSON list of notes) and runs this
// script on them.  serverNote translates a note only when its whole wording matches and shows any other in
// the server's English words, so a wording changed on one side only would put English sentences on German
// pages while the tests of each side still pass.  In German every note here must therefore come out as
// another text, without three English words of the note in a row (a note translated in part would read half
// German, half English), and with each of its numbers (nothing of it left out).  Backticked commands and
// query filters (seed:N) are the same in both languages.  The file may instead hold {"notes": [...],
// "reasons": [...]}: the reasons why the server downloads nothing (a mirror job's refusal, the detail of a
// not_mirrored error), which the page shows through serverReason, are checked alike (the file a not_mirrored
// detail names is left out on purpose: the page shows its community anyway).
//
//   node tests/web_notes.mjs NOTES.json [WEB_DIR]    (default: src/nc_interface/web)

import { readFileSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';

const [notesFile, webDir] = process.argv.slice(2);
if (!notesFile) {
  console.log('usage: node tests/web_notes.mjs NOTES.json [WEB_DIR]');
  process.exit(2);
}
const web = resolve(webDir || join(dirname(fileURLToPath(import.meta.url)), '..', 'src', 'nc_interface', 'web'));
const given = JSON.parse(readFileSync(notesFile, 'utf8'));
const notes = Array.isArray(given) ? given : given.notes || [];
const reasons = Array.isArray(given) ? [] : given.reasons || [];

// What the module uses of a browser: the stored language and the page's lang attribute.
const stored = new Map();
const browser = {
  localStorage: { getItem: (key) => stored.get(key) ?? null, setItem: (key, value) => stored.set(key, String(value)) },
  document: { documentElement: {} },
};
for (const [name, value] of Object.entries(browser)) {
  Object.defineProperty(globalThis, name, { value, configurable: true, writable: true });
}
const i18n = await import(pathToFileURL(join(web, 'js', 'i18n.js')).href);
const { serverNote, setLang } = i18n;
const NOT_MIRRORED = /^\S+ is not in the local mirror and /;

/** What the page shows for each text: a note through serverNote, a reason through serverReason (null: the
 * page does not know it and shows the server's words).  `counted`: the part whose numbers must stay. */
const shownTexts = () => [
  ...notes.map((text) => ({ text, shown: serverNote(text), counted: text })),
  ...reasons.map((text) => ({
    text,
    shown: typeof i18n.serverReason === 'function' ? i18n.serverReason(text) ?? text : text,
    counted: text.replace(NOT_MIRRORED, ''),
  })),
];

const NUMBER = /\d{1,3}(?:,\d{3})+|\d+/g;
const german = new Intl.NumberFormat('de');

/** Runs of three words of the note in English: its prose without commands, filters and numbers. */
function englishRuns(note) {
  const prose = note.replace(/`[^`]*`/g, ' | ').replace(/\b\w+:\S+/g, ' | ');
  const runs = [];
  for (const part of prose.toLowerCase().split(/[^a-z' -]+|\s-\s/)) {
    const words = part.split(/[\s]+/).map((w) => w.replace(/^['-]+|['-]+$/g, '')).filter(Boolean);
    for (let i = 0; i + 3 <= words.length; i++) runs.push(words.slice(i, i + 3).join(' '));
  }
  return runs;
}

const problems = [];
setLang('de');
for (const { text: note, shown, counted } of shownTexts()) {
  const flat = String(shown).toLowerCase().replace(/[^a-zäöüß' -]+/g, ' ').replace(/\s+/g, ' ');
  const english = englishRuns(note).filter((run) => flat.includes(run));
  const lost = (counted.match(NUMBER) || [])
    .map((n) => Number(n.replace(/,/g, '')))
    .filter((n) => n !== 0 && !shown.includes(String(n)) && !shown.includes(german.format(n)));
  if (shown === note) problems.push(`not translated: ${JSON.stringify(note)}`);
  else if (english.length) problems.push(`in part English (${JSON.stringify(english[0])}): ${JSON.stringify(shown)}`);
  else if (lost.length) problems.push(`leaves out ${lost.join(', ')}: ${JSON.stringify(note)} -> ${JSON.stringify(shown)}`);
}
setLang('en');
for (const { text: note, shown } of shownTexts()) {
  if (!String(shown).trim()) problems.push(`empty in English: ${JSON.stringify(note)}`);
}
if (!notes.length && !reasons.length) problems.push('no notes given');
if (problems.length) {
  for (const problem of problems) console.log(`::error::${problem}`);
  console.log(`server note check FAILED (${problems.length} of ${notes.length + reasons.length} notes)`);
  process.exit(1);
}
console.log(`server note check ok: ${notes.length + reasons.length} notes, each in German`);
