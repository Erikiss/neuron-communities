// Checks the web page's scripts as a browser loads them, without running anything.  The pages (every *.html
// of the web directory) name them: each file a page names must be there; a classic script (<script src>
// without type="module", as js/boot.js) must parse as a classic script; and every ES module (the pages'
// <script type="module"> and every other .js file of the page) must parse, every relative import must name a
// file that is there, and every named import an export of that module.  Any of these failures leaves the
// page without its scripts, and `node --check` parses a file in one grammar only, whatever the page makes of
// it.  The CI runs it (.github/workflows/interface.yml), and so does tests/test_web_modules.py.
//
//   node --experimental-vm-modules tests/web_modules.mjs [WEB_DIR]    (default: src/nc_interface/web)

import { existsSync, readFileSync, readdirSync, statSync } from 'node:fs';
import { dirname, join, relative, resolve, sep } from 'node:path';
import { fileURLToPath } from 'node:url';
import vm from 'node:vm';

const web = resolve(process.argv[2] || join(dirname(fileURLToPath(import.meta.url)), '..', 'src', 'nc_interface', 'web'));
const name = (file) => relative(web, file).split(sep).join('/');
const problems = [];

// ------------------------------------------------------------------ what the pages load

/** The attributes of a start tag (the text after its name), names in lower case. */
function attributes(text) {
  const found = {};
  for (const m of text.matchAll(/([^\s"'<>/=]+)(?:\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s"'<>`=]+)))?/g)) {
    found[m[1].toLowerCase()] = m[2] ?? m[3] ?? m[4] ?? '';
  }
  return found;
}

// The server serves the pages at / and /docs and this directory under /static/: a page's "static/js/x.js"
// is the file js/x.js here.  Anything else is no file of the page.
function fileOf(url) {
  const path = url.trim().split(/[?#]/, 1)[0].replace(/^\.?\//, '');
  if (!path.startsWith('static/')) return null;
  let file;
  try {
    file = resolve(web, decodeURIComponent(path.slice('static/'.length)));
  } catch {
    return null;
  }
  return file.startsWith(web + sep) && existsSync(file) && statSync(file).isFile() ? file : null;
}

// A script element with another type is a data block, which the browser does not run.
const CLASSIC_TYPES = new Set(['', 'text/javascript', 'application/javascript', 'text/ecmascript', 'application/ecmascript']);
const pages = readdirSync(web).filter((file) => file.endsWith('.html')).sort();
const named = new Set(); // modules the pages name
const classic = new Set(); // classic scripts the pages name
if (!pages.length) problems.push(`no page (*.html) in ${web}`);
for (const page of pages) {
  const html = readFileSync(join(web, page), 'utf8').replace(/<!--[\s\S]*?-->/g, '');
  for (const [, text] of html.matchAll(/<script\b([^>]*)>/gi)) {
    const attrs = attributes(text);
    const type = (attrs.type ?? '').trim().toLowerCase();
    if (!('src' in attrs) || (type !== 'module' && !CLASSIC_TYPES.has(type))) continue; // inline, or data
    const file = fileOf(attrs.src);
    if (!file) problems.push(`${page}: <script src="${attrs.src}">, which is no file of the page`);
    else (type === 'module' ? named : classic).add(file);
  }
  for (const [, text] of html.matchAll(/<link\b([^>]*)>/gi)) {
    const attrs = attributes(text);
    const stylesheet = (attrs.rel ?? '').toLowerCase().split(/\s+/).includes('stylesheet');
    if (stylesheet && !fileOf(attrs.href ?? '')) {
      problems.push(`${page}: <link rel="stylesheet" href="${attrs.href ?? ''}">, which is no file of the page`);
    }
  }
}

// ------------------------------------------------------------------ classic scripts

for (const file of [...classic].sort()) {
  try {
    new vm.Script(readFileSync(file, 'utf8'), { filename: name(file) });
  } catch (err) {
    problems.push(`${name(file)} (a classic script of the page): ${err.name}: ${err.message}`);
  }
}

// ------------------------------------------------------------------ modules

function scripts(dir) {
  return readdirSync(dir, { withFileTypes: true }).flatMap((entry) => {
    const path = join(dir, entry.name);
    if (entry.isDirectory()) return scripts(path);
    return entry.name.endsWith('.js') ? [path] : [];
  });
}
// The modules the pages name, and every other .js file but the classic scripts, so that each module is the
// start of a graph (a problem is then reported for its own file too).
const entries = [...new Set([...named, ...scripts(web).filter((file) => !classic.has(file))])].sort();

// Each module is linked as the start of its own graph (a module links only once), so that a problem is
// reported for every module whose graph holds it.
async function link(entry) {
  const context = vm.createContext({});
  const modules = new Map();
  const load = (file) => {
    if (!modules.has(file)) {
      modules.set(file, new vm.SourceTextModule(readFileSync(file, 'utf8'), { identifier: name(file), context }));
    }
    return modules.get(file);
  };
  const linker = async (specifier, referrer) => {
    if (!specifier.startsWith('./') && !specifier.startsWith('../')) {
      throw new Error(`${referrer.identifier} imports ${specifier}, which is no module of the page`);
    }
    const file = resolve(dirname(join(web, referrer.identifier)), specifier);
    if (!file.startsWith(web + sep) || !existsSync(file)) {
      throw new Error(`${referrer.identifier} imports ${specifier}, which is no file of the page`);
    }
    return load(file);
  };
  await load(entry).link(linker);
  return modules.size;
}

let linked = 0;
for (const entry of entries) {
  try {
    linked = Math.max(linked, await link(entry));
  } catch (err) {
    problems.push(`${name(entry)}: ${err.name}: ${err.message}`);
  }
}
const scope = `${entries.length} modules (${named.size} named by the pages) and ${classic.size} classic script${classic.size === 1 ? '' : 's'}`;
if (problems.length) {
  for (const problem of problems) console.log(`::error::${problem}`);
  console.log(`module link check FAILED (${problems.length} problems; ${scope})`);
  process.exit(1);
}
console.log(`module link check ok: ${scope} of ${pages.length} pages, the largest graph ${linked}`);
