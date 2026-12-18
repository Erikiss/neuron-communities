// Links the web page's ES modules as a browser does before it runs them, without running anything: every
// module must parse, every relative import must name a file that is there, and every named import an export
// of that module.  Any of these failures leaves the page without its scripts; `node --check` sees only the
// first.  The CI runs it (.github/workflows/interface.yml), and so does tests/test_web_modules.py.
//
//   node --experimental-vm-modules tests/web_modules.mjs [WEB_DIR]    (default: src/nc_interface/web)

import { existsSync, readFileSync, readdirSync } from 'node:fs';
import { dirname, join, relative, resolve, sep } from 'node:path';
import { fileURLToPath } from 'node:url';
import vm from 'node:vm';

const web = resolve(process.argv[2] || join(dirname(fileURLToPath(import.meta.url)), '..', 'src', 'nc_interface', 'web'));
const entries = [
  join(web, 'app.js'),
  ...readdirSync(join(web, 'js'))
    .filter((name) => name.endsWith('.js'))
    .sort()
    .map((name) => join(web, 'js', name)),
];
const name = (file) => relative(web, file).split(sep).join('/');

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

const problems = [];
let linked = 0;
for (const entry of entries) {
  try {
    linked = Math.max(linked, await link(entry));
  } catch (err) {
    problems.push(`${name(entry)}: ${err.name}: ${err.message}`);
  }
}
if (problems.length) {
  for (const problem of problems) console.log(`::error::${problem}`);
  console.log(`module link check FAILED (${problems.length} of ${entries.length} modules)`);
  process.exit(1);
}
console.log(`module link check ok: ${entries.length} modules, the largest graph ${linked}`);
