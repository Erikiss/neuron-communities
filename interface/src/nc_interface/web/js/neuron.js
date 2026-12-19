// One neuron (#n/L2:1857): the communities that contain it, whether it is one of the always-on
// hubs (L2:4786 is one: it belongs to no community), and how much of the release the answer
// covers (only mirrored detail files list neurons; a local release has all of them in its directory).

import { api, isAbort } from './api.js';
import { h, icon, replace, skeleton, showControls } from './dom.js';
import { t, serverNote } from './i18n.js';
import { notice, errorBox, copyButton } from './ui.js';
import { card } from './search.js';
import { defaultState, searchHash } from './state.js';
import { isLocal, localName } from './release.js';

export function neuronPage(ref, ctx) {
  const el = h('article', { class: 'view view-neuron', 'aria-busy': 'true' });
  const controller = new AbortController();
  let res = null;
  let error = null;

  async function load() {
    renderLoading();
    res = null;
    error = null;
    try {
      res = await api(`api/v1/neurons/${encodeURIComponent(ref)}`, { signal: controller.signal });
    } catch (err) {
      if (isAbort(err)) return;
      error = err;
    }
    render();
    ctx.onTitle?.(title());
  }

  function title() {
    return showControls(`${t('n.kicker')} ${res && res.neuron ? res.neuron.id : ref}`);
  }

  function backNav() {
    const a = h('a', { class: 'back', href: ctx.backHref() }, icon('back', 16), h('span', null, t('c.back')));
    a.addEventListener('click', (ev) => {
      if (ev.button !== 0 || ev.metaKey || ev.ctrlKey || ev.shiftKey || ev.altKey) return;
      if (ctx.goBack()) ev.preventDefault();
    });
    return h('nav', { class: 'crumbs', 'aria-label': t('c.breadcrumb') }, a);
  }

  function renderLoading() {
    el.setAttribute('aria-busy', 'true');
    replace(el, backNav(), h('p', { class: 'muted', role: 'status' }, t('c.loading')), skeleton(4));
  }

  function render() {
    el.setAttribute('aria-busy', 'false');
    if (!res) {
      replace(el, backNav(), h('h1', { class: 'c-title', tabindex: '-1' }, `${t('n.kicker')} ${ref}`), errorBox(error, () => load()));
      return;
    }
    const n = res.neuron || {};
    const info = ctx.getInfo() || {};
    const nLayers = Array.isArray(info.layers) ? info.layers[1] - info.layers[0] + 1 : 30;
    const list = res.communities || [];
    // the server's note on how much of the release the answer covers (none when it covers all; for
    // a hub that no community holds, its note says so, as the hub notice below does already)
    const cover = res.note && !(res.always_on && !list.length) ? String(res.note) : null;
    const partial = !!cover;
    const search = searchHash({ ...defaultState(), q: n.id || ref }) || '#';
    const local = isLocal();
    const where = { layer: String(n.layer ?? '?'), index: String(n.index ?? '?') };

    replace(el,
      backNav(),
      h('header', { class: 'c-head n-head' },
        h('div', { class: 'c-kicker' }, h('span', { class: 'n-kicker' }, icon('neuron', 15), t('n.kicker')),
          res.always_on ? h('span', { class: 'mark-tag mark-hub' }, t('n.hub')) : null),
        h('h1', { class: 'c-title mono', tabindex: '-1' }, n.id || ref),
        h('p', { class: 'c-desc' }, local ? t('n.whereLocal', { ...where, name: localName() }) : t('n.where', where)),
        h('div', { class: 'c-actions' },
          copyButton(t('act.copyRef'), () => String(n.id || ref)),
          h('a', { class: 'btn btn-small', href: search }, icon('search', 15), h('span', null, t('n.search'))))),
      res.always_on ? notice('info', t('n.hubTitle'), h('p', null, t('n.hubText'))) : null,
      cover ? notice('info', null, h('p', null, serverNote(cover))) : null,
      h('section', { class: 'c-sec', 'aria-labelledby': 'n-list-h' },
        h('h2', { class: 'sec-title', id: 'n-list-h' }, t('n.communities', { n: list.length })),
        // membership counts over all neurons of a community: each card names its main span's
        // figures as such and adds the whole community's
        list.length ? h('p', { class: 'sec-intro' }, t('n.wholeNote')) : null,
        list.length
          ? h('ol', { class: 'cards cards-compact' }, list.map((c) => card({ community: c, matched: [], snippet: null, prompts: [] }, nLayers, { whole: true })))
          : h('p', { class: 'muted' }, res.always_on ? t('n.noneHub') : partial ? t(local ? 'n.nonePartialLocal' : 'n.nonePartial') : t('n.none'))));
  }

  load();

  return {
    el,
    title,
    focus() {
      el.querySelector('h1')?.focus({ preventScroll: true });
    },
    rerender() {
      if (res || error) render();
    },
    reload: () => load(),
    destroy() {
      controller.abort();
    },
  };
}
