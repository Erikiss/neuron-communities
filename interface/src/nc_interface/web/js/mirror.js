// The local mirror of the detail files: status line in the footer, "mirror all" (offered only
// where one job may cover every community, with Goodfire's terms beside it) with the progress
// of the background job (polled every 2 s), cancelling, and the "mirror this community" action of
// a detail page.
//
// A local release (communities local build) is served from its own directory: nothing is
// downloaded, so the footer only says whether every detail file is there.

import { api, isAbort } from './api.js';
import { h, icon, clear, fmtInt, fmtBytes } from './dom.js';
import { t, serverReason } from './i18n.js';
import { toast, errorTitle, confirmDialog } from './ui.js';
import { meter } from './charts.js';
import { isLocal } from './release.js';

const POLL_MS = 2000;
const ACTIVE = new Set(['queued', 'running']);

const listeners = new Set();
/** Called with the new status whenever files were added to the mirror. */
export function onMirrorChange(fn) {
  listeners.add(fn);
  return () => listeners.delete(fn);
}

let status = null;
/**
 * What this server allows API mirror jobs: { max_per_job, allowed, refusal } (older servers say nothing; a
 * server that runs none says why in `refusal`: switched off, offline, a read-only data directory).  Read when the
 * page loads, after a job, and whenever the page offers to mirror a community (a server's data directory can turn
 * read-only while the page is open: a write there failed).
 */
const policy = { max_per_job: null, allowed: null, refusal: null };
let offline = false;
let local = false; // a local release: no mirror, its detail files are in its directory
let job = null; // the job the footer shows and polls
let pollTimer = 0;
let lastError = null;
let refusal = null; // the server's explanation after it refused "mirror all"
let host = null;
const waiters = new Map(); // job id -> { since, list: [resolve] }
const ended = new Set(); // ids of jobs whose end has been handled
let epoch = 0; // counts the job-list requests (see resumeJob)

function takePolicy(mirror) {
  if (!mirror) return;
  if (Number.isInteger(mirror.max_per_job)) policy.max_per_job = mirror.max_per_job;
  if (typeof mirror.allowed === 'boolean') {
    policy.allowed = mirror.allowed;
    policy.refusal = !mirror.allowed && typeof mirror.refusal === 'string' && mirror.refusal.trim() ? mirror.refusal.trim() : null;
  }
}

/**
 * Why this server runs no mirror job, in the interface language where the page knows the server's reason, in
 * the server's own words otherwise (never a setting the server did not name); null where it runs them.  A
 * server that gives no reason (older ones) refused jobs only when switched off (NC_ALLOW_MIRROR=0) or offline.
 * A job may cover at most `max_per_job` communities: below 1, every job is refused, also where a server does
 * not say so (allowed: true).
 */
export function mirrorRefusal() {
  if (offline) return t('mirror.offline');
  if (policy.allowed === false) {
    if (!policy.refusal) return t('mirror.notAllowed');
    return serverReason(policy.refusal) ?? `${t('mirror.forbidden')}: ${policy.refusal}`;
  }
  if (policy.max_per_job != null && policy.max_per_job < 1) return t('mirror.noJobs');
  return null;
}

/** The footer block.  `info` is GET api/v1/info (its `offline` flag and the mirror numbers). */
export function createMirrorStatus(info) {
  host = h('div', { class: 'mirror', 'aria-live': 'polite' });
  offline = !!(info && info.offline);
  local = isLocal(info);
  status = info && info.mirror ? info.mirror : null;
  takePolicy(status);
  render();
  refreshStatus();
  if (!local) resumeJob(); // a local release has no mirror jobs
  return host;
}

export function rerenderMirror() {
  render();
}

export async function refreshStatus() {
  try {
    status = await api('api/v1/mirror');
    takePolicy(status);
    lastError = null;
  } catch (err) {
    if (isAbort(err)) return status;
    lastError = err;
  }
  render();
  return status;
}

/**
 * Look at the server's jobs: wake whoever waits for a job that ended while the footer showed
 * another one (or that the server no longer knows), then show the job that is still running.
 */
async function resumeJob() {
  const asked = ++epoch;
  let list;
  try {
    list = (await api('api/v1/mirror/jobs')).jobs || [];
  } catch {
    return; // the status line is enough
  }
  const known = new Map(list.map((j) => [j.id, j]));
  for (const [id, entry] of [...waiters]) {
    const j = known.get(id);
    if (j && !ACTIVE.has(j.state)) finish(j);
    // unknown to the server, and not just started after this list was asked for
    else if (!j && entry.since < asked) finish({ id, state: 'failed', error: t('mirror.lost') });
  }
  // the list is newest first: the running job, else the one queued longest
  const next = list.find((j) => j.state === 'running') || [...list].reverse().find((j) => j.state === 'queued');
  if (next) track(next);
}

function render() {
  if (!host) return;
  clear(host);
  if (!status) {
    host.appendChild(h('p', { class: 'mirror-line muted' }, lastError ? `${t('mirror.unknown')}: ${lastError.detail || lastError.message}` : t('mirror.loading')));
    return;
  }
  if (local) {
    renderLocal();
    return;
  }
  const share = status.communities ? status.mirrored / status.communities : 0;
  host.appendChild(h('div', { class: 'mirror-line' },
    icon('disk', 15),
    h('span', null, t('mirror.status', { n: fmtInt(status.mirrored), total: fmtInt(status.communities) })),
    meter(share, { label: t('mirror.meter') }),
    status.stored_bytes ? h('span', { class: 'muted small' }, t('mirror.stored', { size: fmtBytes(status.stored_bytes) })) : null,
    status.damaged_files ? h('span', { class: 'warn-text small' }, icon('warn', 13), t('mirror.damaged', { n: Number(status.damaged_files) })) : null));

  if (job && ACTIVE.has(job.state)) {
    const total = job.files_to_fetch || 0;
    host.appendChild(h('div', { class: 'mirror-job' },
      h('span', { class: 'spinner', 'aria-hidden': 'true' }),
      h('span', null, job.state === 'queued' ? t('mirror.queued') : t('mirror.running', { done: fmtInt(job.files_done), total: fmtInt(total) })),
      meter(job.progress || 0, { label: t('mirror.progress') }),
      h('button', { type: 'button', class: 'btn btn-small btn-quiet', onclick: cancel }, icon('stop', 14), h('span', null, t('mirror.cancel')))));
    return;
  }
  if (status.complete) {
    host.appendChild(h('p', { class: 'mirror-note ok-text small' }, icon('check', 14), t('mirror.complete')));
    return;
  }
  const refused = mirrorRefusal(); // offline, switched off, a read-only data directory...
  if (refused) {
    host.appendChild(h('p', { class: 'mirror-note muted small' }, refused));
    return;
  }
  if (refusal) {
    host.appendChild(h('p', { class: 'mirror-note warn-text small' }, icon('warn', 13), refusal));
    return;
  }
  // A full mirror is offered only where one job may cover it: the server's limit counts every
  // community of the job, mirrored ones too.  Elsewhere it is the operator's decision (command
  // line, or a higher NC_MAX_MIRROR_COMMUNITIES).
  if (policy.max_per_job != null && policy.max_per_job < (Number(status.communities) || 0)) return;
  host.appendChild(h('p', { class: 'mirror-note' },
    h('button', { type: 'button', class: 'btn btn-small', onclick: startAll }, icon('download', 14), h('span', null, t('mirror.all'))),
    ' ', h('span', { class: 'muted small' }, t('mirror.allHint'), ' ', t('mirror.consent'))));
}

/** A local release: how many of its detail files are in its directory; no meter, no buttons, no fault. */
function renderLocal() {
  const total = Number(status.communities) || 0;
  const have = Number(status.mirrored) || 0;
  const complete = status.complete === true || (total > 0 && have >= total);
  host.appendChild(h('p', { class: 'mirror-line mirror-local' },
    icon('disk', 15),
    h('span', null, complete ? t('mirror.localComplete', { n: total }) : t('mirror.localPartial', { n: have, total })),
    status.damaged_files ? h('span', { class: 'warn-text small' }, icon('warn', 13), t('mirror.damaged', { n: Number(status.damaged_files) })) : null));
}

/**
 * What the page says when the server did not take a mirror job: a refusal (403) whose reason the page knows in
 * its own words (serverReason: switched off, offline, a read-only data directory...), any other answer as the
 * server gives it after what it means ("Mirroring not allowed: …").
 */
function explain(err) {
  const known = err.status === 403 ? serverReason(err.detail) : null;
  if (known) return known;
  const lead = err.status === 403 ? t('mirror.forbidden') : err.status === 409 ? t('mirror.conflict') : err.status === 429 ? t('mirror.busy') : errorTitle(err);
  return err.detail ? `${lead}: ${err.detail}` : lead;
}

/**
 * Refused for good (403: over the per-job limit, switched off, offline, a read-only data directory; 400: a
 * request it does not take).
 */
const refused = (err) => err && (err.status === 403 || err.status === 400);

async function startAll(ev) {
  const btn = ev && ev.currentTarget;
  if (btn) btn.disabled = true;
  try {
    // The plan answers as the job would: a request the server refuses is refused here, before
    // anyone is asked to agree to a download that cannot start.
    let question = t('mirror.confirm');
    try {
      const plan = await api('api/v1/mirror/plan', { method: 'POST', body: { all: true } });
      const est = (plan && plan.estimate) || {};
      if (Number.isFinite(est.files_to_fetch)) question = t('mirror.confirmPlan', { n: est.files_to_fetch, size: fmtBytes(est.estimated_download_bytes) });
    } catch (err) {
      // a refusal, a missing key or too many requests end it here; without an estimate otherwise
      // (a server without the plan, or one that failed), the question comes without numbers
      if (isAbort(err) || refused(err) || [401, 429].includes(err && err.status)) throw err;
    }
    const ok = await confirmDialog({ title: t('mirror.all'), text: question, note: t('mirror.consent'), okLabel: t('mirror.download') });
    if (!ok) return;
    const started = await api('api/v1/mirror', { method: 'POST', body: { all: true }, params: { label: 'web: mirror all' } });
    toast(t('mirror.started'), { kind: 'info' });
    track(started);
  } catch (err) {
    if (isAbort(err)) return;
    if (refused(err)) {
      // the server's explanation stays in the footer instead of the button; a server that stopped taking jobs
      // since the page asked (its data directory turned read-only) says so in GET api/v1/mirror too
      refusal = explain(err);
      render();
      if (err.status === 403) refreshStatus();
      return;
    }
    toast(explain(err), { kind: 'error', timeout: 9000 });
  } finally {
    if (btn && btn.isConnected) btn.disabled = false;
  }
}

async function cancel() {
  const current = job;
  if (!current) return;
  try {
    await api(`api/v1/mirror/jobs/${encodeURIComponent(current.id)}`, { method: 'DELETE' });
    toast(t('mirror.cancelled'));
  } catch (err) {
    toast(explain(err), { kind: 'error', timeout: 7000 });
  }
  if (job && job.id === current.id) {
    clearTimeout(pollTimer);
    poll();
  }
}

/**
 * Show a job in the footer and poll it until it ends.  While another job is on screen and still
 * running, a new one waits its turn: resumeJob() shows it when the one on screen has ended.
 */
function track(next) {
  if (!next || !next.id) return;
  if (!ACTIVE.has(next.state)) {
    finish(next);
    return;
  }
  if (job && job.id !== next.id && ACTIVE.has(job.state)) return;
  job = next;
  render();
  clearTimeout(pollTimer);
  pollTimer = setTimeout(poll, POLL_MS);
}

async function poll() {
  const id = job && job.id;
  if (!id) return;
  let next;
  try {
    next = await api(`api/v1/mirror/jobs/${encodeURIComponent(id)}`);
  } catch (err) {
    if (err && err.status === 404) {
      // the server no longer knows the job (it restarted, or dropped the job)
      finish({ ...(job && job.id === id ? job : { id }), state: 'failed', error: err.detail });
      return;
    }
    if (job && job.id === id) {
      clearTimeout(pollTimer);
      pollTimer = setTimeout(poll, POLL_MS * 2); // a hiccup: try again a little later
    }
    return;
  }
  if (!job || job.id !== id) {
    // An answer about a job the footer no longer shows must not touch the timer of the job on
    // screen; if the job has ended, whoever waits for it still has to hear so.
    if (!ACTIVE.has(next.state)) finish(next);
    return;
  }
  track(next);
}

/** A toast that says how a job went; a cancelled job was announced by the cancel button. */
function announce(done) {
  const rep = done.report || {};
  if (done.state === 'done') {
    const parts = [t('mirror.done', { n: Number(rep.fetched ?? done.files_done) || 0 })];
    if (rep.absent) parts.push(t('mirror.absentPart', { n: Number(rep.absent) }));
    if (rep.failed) parts.push(t('mirror.failedPart', { n: Number(rep.failed) }));
    const text = `${parts.join('; ')}.${done.error ? ` ${done.error}` : ''}`;
    toast(text, { kind: rep.failed || !rep.fetched ? 'warn' : 'ok', timeout: 7000 });
  } else if (done.state === 'failed') {
    toast(`${t('mirror.failed')}${done.error ? `: ${done.error}` : ''}`, { kind: 'error', timeout: 9000 });
  }
}

function settle(done) {
  const entry = waiters.get(done.id);
  if (!entry) return;
  waiters.delete(done.id);
  for (const resolve of entry.list) resolve(done);
}

/** A job ended: say how it went (once), refresh the numbers, wake its waiters, show the next job. */
async function finish(done) {
  if (job && job.id === done.id) {
    job = null;
    clearTimeout(pollTimer);
  }
  if (ended.has(done.id)) {
    settle(done);
    return;
  }
  ended.add(done.id);
  announce(done);
  const st = await refreshStatus();
  for (const fn of listeners) fn(st);
  settle(done);
  if (!job) resumeJob(); // another job (queued behind this one) may still be running
}

/**
 * Mirror some communities now (the detail page's button).  Resolves to the finished job (its
 * state and report say what came of it); rejects with the ApiError of the start request (403
 * offline, switched off or a read-only data directory, 429 queue full...).
 */
export async function mirrorIds(ids) {
  const started = await api('api/v1/mirror', { method: 'POST', body: { ids }, params: { label: `web: ${ids.join(',')}`.slice(0, 200) } });
  return new Promise((resolve) => {
    const entry = waiters.get(started.id) || { since: epoch, list: [] };
    entry.list.push(resolve);
    waiters.set(started.id, entry);
    track(started);
  });
}

export function mirrorError(err) {
  return explain(err);
}

export function isOffline() {
  return offline;
}

/** False when the server said that it runs no API mirror jobs (mirrorRefusal says why; older servers: unknown, true). */
export function mirrorAllowed() {
  return mirrorRefusal() === null;
}
