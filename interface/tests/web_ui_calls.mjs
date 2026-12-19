// The code of js/ui.js calls every decision that tests/web_ui.mjs checks (the list there, DECISIONS), counted in
// the code alone: a decision that the page no longer calls passes every check of its own while the page decides
// otherwise, and a comment or a text that names it ("keyedOpen(" in a note of why it is bypassed) is no call.
// Comments go, and so does the text of string, template and regular-expression literals (the code inside ${...}
// of a template stays: a call there is a call).  tests/test_web_ui_calls.py runs this on the page and on copies
// whose only call of a decision is in a comment or a string, which it must refuse.
//
//   node tests/web_ui_calls.mjs [WEB_DIR]    (default: src/nc_interface/web)

import { readFileSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const here = dirname(fileURLToPath(import.meta.url));
const web = resolve(process.argv[2] || join(here, '..', 'src', 'nc_interface', 'web'));
const file = join(web, 'js', 'ui.js');

// Words after which "/" starts a regular expression rather than a division.
const BEFORE_REGEX = new Set(['return', 'typeof', 'instanceof', 'in', 'of', 'new', 'delete', 'void', 'throw', 'case', 'do', 'else', 'yield', 'await']);

/** `src` from `i` on, without comments and literal text, up to the "}" that closes a template's ${ (inTemplate). */
function scan(src, i, inTemplate) {
  let out = '';
  let last = ''; // the last character of code that is not white space
  let word = ''; // the last word of code (a keyword decides about "/")
  let depth = 0; // braces opened since the ${ of a template
  const n = src.length;
  while (i < n) {
    const c = src[i];
    const d = src[i + 1];
    if (c === '/' && d === '/') {
      while (i < n && src[i] !== '\n') i += 1;
      continue;
    }
    if (c === '/' && d === '*') {
      const end = src.indexOf('*/', i + 2);
      i = end < 0 ? n : end + 2;
      out += ' ';
      continue;
    }
    if (c === '"' || c === "'") {
      i += 1;
      while (i < n && src[i] !== c && src[i] !== '\n') i += src[i] === '\\' ? 2 : 1;
      i += 1;
      out += c + c;
      last = c;
      word = '';
      continue;
    }
    if (c === '`') {
      out += '`';
      i += 1;
      while (i < n && src[i] !== '`') {
        if (src[i] === '\\') {
          i += 2;
        } else if (src[i] === '$' && src[i + 1] === '{') {
          const [code, next] = scan(src, i + 2, true);
          out += '${' + code + '}';
          i = next;
        } else {
          i += 1;
        }
      }
      i += 1;
      out += '`';
      last = '`';
      word = '';
      continue;
    }
    if (c === '/' && (last === '' || /[(,=:[!&|?{};+\-*%<>~^]/.test(last) || BEFORE_REGEX.has(word))) {
      i += 1;
      let inClass = false;
      while (i < n && src[i] !== '\n' && (inClass || src[i] !== '/')) {
        if (src[i] === '\\') i += 1;
        else if (src[i] === '[') inClass = true;
        else if (src[i] === ']') inClass = false;
        i += 1;
      }
      i += 1;
      while (i < n && /[a-z]/i.test(src[i])) i += 1; // its flags
      out += '/(?:)/';
      last = '/';
      word = '';
      continue;
    }
    if (inTemplate && c === '{') depth += 1;
    if (inTemplate && c === '}') {
      if (depth === 0) return [out, i + 1];
      depth -= 1;
    }
    out += c;
    if (/[\w$]/.test(c)) {
      word = /[\w$]/.test(last) ? word + c : c;
      last = c;
    } else if (!/\s/.test(c)) {
      word = '';
      last = c;
    }
    i += 1;
  }
  return [out, i];
}

/** The code of a script: its comments gone, and the text of its literals. */
export function codeOnly(src) {
  return scan(src, 0, false)[0];
}

const decisions = /const DECISIONS = \[([^\]]*)\]/.exec(readFileSync(join(here, 'web_ui.mjs'), 'utf8'));
if (!decisions) {
  console.log('tests/web_ui.mjs names no DECISIONS');
  process.exit(1);
}
const names = [...decisions[1].matchAll(/'([A-Za-z_$][\w$]*)'/g)].map((m) => m[1]);
const code = codeOnly(readFileSync(file, 'utf8'));

// The scanner itself, on what the page's scripts hold: a call in a comment, a string or a template's text is
// none, one in a template's ${...} is one, and a regular expression or a division leaves the rest as it is.
const selfChecks = [
  ["a(); // b()\n/* c() */ d('e()', \"f()\", `g() ${h(1)} i()`)", "a(); \n  d('', \"\", `${h(1)}`)"],
  ['x = a / b; y = /c(/g.test(z); return /d(/.exec(w)', 'x = a / b; y = /(?:)/.test(z); return /(?:)/.exec(w)'],
  ["t(`${o ? `${p('q(')}` : ''}`)", "t(`${o ? `${p('')}` : ''}`)"],
];
const wrong = selfChecks.filter(([src, want]) => codeOnly(src) !== want);
if (wrong.length) {
  for (const [src, want] of wrong) console.log(`codeOnly(${JSON.stringify(src)}) = ${JSON.stringify(codeOnly(src))}, expected ${JSON.stringify(want)}`);
  process.exit(1);
}

const problems = [];
for (const name of names) {
  const named = (code.match(new RegExp(`(?<![\\w.$])${name}\\s*\\(`, 'g')) || []).length;
  const defined = (code.match(new RegExp(`\\bfunction\\s+${name}\\s*\\(`, 'g')) || []).length;
  if (!defined) problems.push(`ui.js defines no function ${name}`);
  else if (named - defined < 1) problems.push(`ui.js calls ${name} in its code nowhere (only in a comment or a text, if at all)`);
}
if (problems.length) {
  console.log(`${problems.length} of ${names.length} decisions:`);
  for (const p of problems) console.log(`  - ${p}`);
  process.exit(1);
}
console.log(`ui.js calls every decision in its code: ${names.length} decisions`);
