// The search request the list page sends for its state (js/state.js apiParams, js/api.js toQuery), checked
// without a browser.  The list searches while the reader types, so the query text goes out at every stage of
// typing: "plural OR" on the way to "plural OR verb", "plural NOT" on the way to "plural NOT verb".  The search
// reads an operator at the end of the text as joining nothing, but it refuses OR next to a filter, and NOT before
// a filter other than class:.  So the page must send the reader's text as it is and every filter of its state
// beside it, in the request's own parameters: a gamma of a local release (0.5) added to the text as gamma:0.5
// would turn "plural OR" into "plural OR gamma:0.5", a 400 about a filter the reader never typed.
//
//   node tests/web_state.mjs [WEB_DIR]    (default: src/nc_interface/web)

import { dirname, join, resolve } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';

const web = resolve(process.argv[2] || join(dirname(fileURLToPath(import.meta.url)), '..', 'src', 'nc_interface', 'web'));

// What the modules use of a browser when they load: the stored key.
const stored = new Map();
const storage = {
  getItem: (key) => stored.get(key) ?? null,
  setItem: (key, value) => stored.set(key, String(value)),
  removeItem: (key) => stored.delete(key),
};
for (const [name, value] of Object.entries({ localStorage: storage, sessionStorage: storage, document: { documentElement: {} } })) {
  Object.defineProperty(globalThis, name, { value, configurable: true, writable: true });
}
const state = await import(pathToFileURL(join(web, 'js', 'state.js')).href);
const { toQuery } = await import(pathToFileURL(join(web, 'js', 'api.js')).href);

const problems = [];
let checks = 0;
function check(what, got, want) {
  checks += 1;
  if (JSON.stringify(got) !== JSON.stringify(want)) {
    problems.push(`${what}: got ${JSON.stringify(got)}, expected ${JSON.stringify(want)}`);
  }
}

const ask = (q, gammas, more = {}) => state.apiParams({ ...state.defaultState(), q, gammas, ...more });

// ------------------------------------------------------------------ the reader's text goes out as it is typed
const texts = ['plural', 'plural OR', 'OR plural', 'plural OR ', 'plural NOT', 'NOT', 'OR', '"plural', 'plural -', '  plural  verb  ', ''];
const gammaSets = [[], [0.5], [0.1, 0.5], [64], [0.5, 64], [1e-7]];
for (const text of texts) {
  for (const gammas of gammaSets) {
    const p = ask(text, gammas);
    const what = `apiParams q=${JSON.stringify(text)} gammas=${JSON.stringify(gammas)}`;
    check(`${what}: the text`, p.q ?? '', text.trim());
    check(`${what}: every gamma in the gamma parameter`, p.gamma ?? [], gammas);
  }
}

// ------------------------------------------------------------------ as the request writes it
check('the request of "plural OR" with gamma 0.5 selected', toQuery(ask('plural OR', [0.5])), 'q=plural+OR&gamma=0.5');
check('the request of "plural NOT" with gammas 0.1 and 64 selected', toQuery(ask('plural NOT', [0.1, 64])), 'q=plural+NOT&gamma=0.1%2C64');
check('the request of a gamma alone', toQuery(ask('', [0.5])), 'gamma=0.5');
check('the request with a class, a sort and a direction', toQuery(ask('plural OR', [0.5], { classes: ['grammar'], sort: 'gamma', desc: false })),
  'q=plural+OR&class=grammar&gamma=0.5&sort=gamma&desc=false');
check('the request of the default state', toQuery(ask('', [])), '');

if (problems.length) {
  console.log(`${problems.length} of ${checks} checks failed:`);
  for (const p of problems.slice(0, 40)) console.log(`  - ${p}`);
  process.exit(1);
}
console.log(`search request check ok: ${checks} checks`);
