// Which release this server serves (GET api/v1/info): Goodfire's published release, or a local
// release that `communities local build` compiled from a pipeline world (info.source "local:<name>",
// info.local { name, built_at, decoded, caps }).
//
// A local release has no explorer page, labels only where its operator added them (the others are
// "unlabelled community <id>", as every other surface of this interface names them), prompts without
// the model's top-k distributions, and counts capped by the run (ASSIGN_CAP).  The page names the
// local world, says what differs, and leaves out what is not there instead of showing a placeholder.
// While the release is not known (the first request is still on its way, or it failed), the page
// names no source at all.

import { t, getLang } from './i18n.js';
import { showControls } from './dom.js';

/** The class of a community without a label (a local release), as the server names it. */
export const UNLABELLED = 'unlabelled';

let current = null;

/** Keep GET api/v1/info (null: not known, because it is still loading or the request failed). */
export function setRelease(info) {
  current = info && typeof info === 'object' ? info : null;
}

const isObject = (v) => !!v && typeof v === 'object' && !Array.isArray(v);

/** True for a local release: info.local is an object, or info.source starts with "local:". */
export function isLocal(info = current) {
  if (!isObject(info)) return false;
  return isObject(info.local) || String(info.source ?? '').startsWith('local:');
}

/** The local world's name (info.local.name, else what follows "local:", else the release id), one short line. */
export function localName(info = current) {
  if (!isLocal(info)) return '';
  const local = isObject(info.local) ? info.local : {};
  const source = String(info.source ?? '');
  const raw = local.name ?? (source.startsWith('local:') ? source.slice(6) : '') ?? '';
  // the server allows letters, digits, '_' and '-'; anything else is shown, never obeyed
  const name = showControls(String(raw || info.release_id || '').replace(/\s+/g, ' ').trim());
  return name.length > 64 ? `${name.slice(0, 64)}…` : name;
}

/** False when the local release was built without a tokenizer: its prompt texts are token ids (⟨1⟩⟨25⟩…). */
function decoded(info = current) {
  return !(isLocal(info) && isObject(info.local) && info.local.decoded === false);
}

/** True when prompt texts of the release are token ids (a local release built without a tokenizer). */
export function tokenIds(info = current) {
  return !decoded(info);
}

/**
 * The geometry of a local world whose meta.json names no model: the server describes it as
 * "<n> layers x <d> MLP neurons".  { layers, d } as strings, or null.
 */
export function geometry(info = current) {
  if (!isLocal(info) || !info || info.model == null) return null;
  const m = /^(\d{1,6}) layers x (\d{1,9}) MLP neurons$/.exec(String(info.model).trim());
  return m ? { layers: m[1], d: m[2] } : null;
}

/**
 * The model as the page names it.  A local world without a model name is described by its geometry
 * ("4 layers x 32 MLP neurons" from the server), written in the page's language.
 */
export function modelText(info = current, fallback = 'Llama-3.1-8B') {
  const model = info && info.model != null ? String(info.model).trim() : '';
  if (!model) return isLocal(info) ? '' : fallback;
  const geo = geometry(info);
  return geo ? t('model.geometry', geo) : model;
}

/** When the local release was built (info.local.built_at, UTC), as a date and time of the page's language. */
export function builtText(info = current) {
  const raw = isLocal(info) && isObject(info.local) ? info.local.built_at : null;
  if (typeof raw !== 'string' || !raw) return '';
  const date = new Date(raw);
  if (Number.isNaN(date.getTime())) return '';
  try {
    const text = new Intl.DateTimeFormat(getLang() === 'de' ? 'de-DE' : 'en-US', {
      dateStyle: 'medium', timeStyle: 'short', timeZone: 'UTC',
    }).format(date);
    return `${text} UTC`;
  } catch {
    return `${raw.slice(0, 10)} ${raw.slice(11, 16)} UTC`;
  }
}

// The caps note a local release carries (localworld.CAPS_NOTE, plus a sentence about the run when the
// run recorded its caps).  In German the known forms are translated; any other text is shown as the
// server wrote it - never a text half in German, half in English.
const CAPS_EN = "Counts of a local release (n_tested, n_prompts) are capped: the pipeline tests at most 20,000 prompts per community of up to 64 neurons, 2,000 up to 256 neurons and 500 above (ASSIGN_CAP), unless the run used larger caps. Goodfire's release is not capped (n_tested up to 163,190), so counts are not comparable across sources.";
const CAPS_DE = 'Zahlen einer lokalen Welt (n_tested, n_prompts) sind gedeckelt: Die Pipeline testet höchstens 20.000 Prompts je Community mit bis zu 64 Neuronen, 2.000 bei bis zu 256 Neuronen und 500 darüber (ASSIGN_CAP), sofern der Lauf keine höheren Grenzen nutzte. Goodfires Release ist nicht gedeckelt (n_tested bis 163.190); die Zahlen sind daher über Quellen hinweg nicht vergleichbar.';
const RUN_RE = /^This run tested at most ([\d,]{1,15}) prompts per community of up to 64 neurons; ([\d,]{1,15}) of the ([\d,]{1,15}) communities of the dictionary reached their cap\.$/;

/** The caps caveat of a local release (info.local.caps) in the page's language; '' for Goodfire's release. */
export function capsText(info = current) {
  if (!isLocal(info)) return '';
  const raw = isObject(info.local) && typeof info.local.caps === 'string' ? info.local.caps.trim() : '';
  const text = raw || CAPS_EN; // a local release is capped whether or not its manifest says so
  if (getLang() !== 'de') return text;
  if (text === CAPS_EN) return CAPS_DE;
  if (text.startsWith(`${CAPS_EN} `)) {
    const m = RUN_RE.exec(text.slice(CAPS_EN.length + 1));
    if (m) {
      const num = (s) => Number(s.replace(/,/g, ''));
      return `${CAPS_DE} ${t('caps.run', { cap: num(m[1]), k: num(m[2]), n: num(m[3]) })}`;
    }
  }
  return text;
}

/**
 * The name to show for a community: its label, or "unlabelled community <id>" / "Community <id> ohne
 * Label" for one without a label (as nc_interface.models.display_name names it).
 */
export function displayName(c) {
  const name = String((c && c.name) ?? '');
  if (name.trim()) return name;
  return t('c.unlabelledName', { id: String(c && c.id != null ? c.id : '?') });
}

/** True when the community has a name of its own (not the "unlabelled community <id>" stand-in). */
export function hasName(c) {
  return !!c && !!String(c.name ?? '').trim();
}
