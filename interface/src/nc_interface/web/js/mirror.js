// The local mirror of the detail files: status line in the footer, "mirror all" (offered only
// where one job may cover every missing file, with Goodfire's terms beside it) with the progress
// of the background job (polled every 2 s), cancelling, and the "mirror this community" action of
// a detail page.

import { api, isAbort } from './api.js';
import { h, icon, clear, fmtInt, fmtBytes } from './dom.js';
import { t } from './i18n.js';
import { toast, errorTitle } from './ui.js';
import { meter } from './charts.js';

const POLL_MS = 2000;
const ACTIVE = new Set(['queued', 'running']);

const listeners = new Set();
/** Called with the new status whenever files were added to the mirror. */
export function onMirrorChange(fn) {
  listeners.add(fn);
  return () => listeners.delete(fn);
}

let status = null;
/** What this server allows API mirror jobs: { max_per_job, allowed } (older servers say nothing). */
const policy = { max_per_job: null, allowed: null };
let offline = false;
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
  if (typeof mirror.allowed === 'boolean') policy.allowed = mirror.allowed;
}

/** The footer block.  `info` is GET api/v1/info (its `offline` flag and the mirror numbers). */
export function createMirrorStatus(info) {
  host = h('div', { class: 'mirror', 'aria-live': 'polite' });
  offline = !!(info && info.offline);
  status = info && info.mirror ? info.mirror : null;
  takePolicy(status);
  render();
  refreshStatus();
  resumeJob();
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
  if (offline) {
    host.appendChild(h('p', { class: 'mirror-note muted small' }, t('mirror.offline')));
    return;
  }
  if (policy.allowed === false) {
    host.appendChild(h('p', { class: 'mirror-note muted small' }, t('mirror.notAllowed')));
    return;
  }
  if (refusal) {
    host.appendChild(h('p', { class: 'mirror-note warn-text small' }, icon('warn', 13), refusal));
    return;
  }
  // A full mirror is offered only where one job may cover every missing file; elsewhere it is the
  // operator's decision (command line, or a higher NC_MAX_MIRROR_COMMUNITIES).
  const missing = Math.max(0, (Number(status.communities) || 0) - (Number(status.mirrored) || 0));
  if (policy.max_per_job != null && policy.max_per_job < missing) return;
  host.appendChild(h('p', { class: 'mirror-note' },
    h('button', { type: 'button', class: 'btn btn-small', onclick: startAll }, icon('download', 14), h('span', null, t('mirror.all'))),
    ' ', h('span', { class: 'muted small' }, t('mirror.allHint'), ' ', t('mirror.consent'))));
}

function explain(err) {
  const lead = err.status === 403 ? t('mirror.forbidden') : err.status === 409 ? t('mirror.conflict') : err.status === 429 ? t('mirror.busy') : errorTitle(err);
  return err.detail ? `${lead}: ${err.detail}` : lead;
}

async function startAll(ev) {
  const btn = ev && ev.currentTarget;
  if (btn) btn.disabled = true;
  try {
    let question = t('mirror.confirm');
    try {
      const plan = await api('api/v1/mirror/plan', { method: 'POST', body: { all: true } });
      const est = plan.estimate || {};
      if (Number.isFinite(est.files_to_fetch)) question = t('mirror.confirmPlan', { n: est.files_to_fetch, size: fmtBytes(est.estimated_download_bytes) });
    } catch {
      /* no estimate: ask without numbers */
    }
    if (!window.confirm(`${question}\n\n${t('mirror.consent')}`)) return;
    const started = await api('api/v1/mirror', { method: 'POST', body: { all: true }, params: { label: 'web: mirror all' } });
    toast(t('mirror.started'), { kind: 'info' });
    track(started);
  } catch (err) {
    if (isAbort(err)) return;
    if (err.status === 403) {
      // refused (a full mirror needs more than one job may cover, mirroring is off...): the
      // server's explanation stays in the footer instead of the button
      refusal = explain(err);
      render();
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
 * offline or switched off, 429 queue full...).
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

/** False when the server said that API mirror jobs are switched off (older servers: unknown, true). */
export function mirrorAllowed() {
  return !offline && policy.allowed !== false;
}
