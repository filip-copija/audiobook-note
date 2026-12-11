/*
 * Notecast UI logic (vanilla JS, no build step).
 * Every call to Python goes through window.pywebview.api (the js_api facade); Python pushes
 * results it produces on its own (a dropped file) through window.NotecastUI.
 */
(() => {
  'use strict';

  const STR = window.NOTECAST_I18N.pl;
  const SPEEDS = [1, 1.25, 1.5, 2, 0.75];
  const ZOOMS = [0.85, 1, 1.15, 1.3, 1.5, 1.75];
  const WAVE_BARS = 150;
  const WAVE_FPS = 15;           // each canvas frame costs CPU in WebKitGTK; 15 still looks alive
  const POLL_MS = 400;           // job progress, at most 0.5 s apart
  const SAVE_POS_MS = 10000;
  const LAMP_MS = 60000;
  const WINDOW_W = 780;
  const WINDOW_H = 560;
  const reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;

  /* ------------------------------------------------------------------ i18n and formatting */

  function t(key, params) {
    let s = STR[key];
    if (s === undefined) {
      console.warn('i18n: missing key', key);
      return key;
    }
    if (params) s = s.replace(/\{(\w+)\}/g, (m, k) => (k in params ? params[k] : m));
    return s;
  }

  /** Polish plural: 1 → one, 2–4 (not 12–14) → few, otherwise many. */
  function plural(base, n, params) {
    const m10 = n % 10, m100 = n % 100;
    const form = n === 1 ? 'one' : (m10 >= 2 && m10 <= 4 && (m100 < 12 || m100 > 14)) ? 'few' : 'many';
    return t(`${base}.${form}`, { n: fmt.int(n), ...params });
  }

  function applyI18n(root) {
    root.querySelectorAll('[data-i18n]').forEach(el => { el.textContent = t(el.dataset.i18n); });
    root.querySelectorAll('[data-i18n-aria]').forEach(el => el.setAttribute('aria-label', t(el.dataset.i18nAria)));
    root.querySelectorAll('[data-i18n-ph]').forEach(el => el.setAttribute('placeholder', t(el.dataset.i18nPh)));
    root.querySelectorAll('[data-i18n-title]').forEach(el => el.setAttribute('title', t(el.dataset.i18nTitle)));
  }

  const nfInt = new Intl.NumberFormat('pl-PL');
  const nf1 = new Intl.NumberFormat('pl-PL', { minimumFractionDigits: 1, maximumFractionDigits: 1 });
  const nf2 = new Intl.NumberFormat('pl-PL', { maximumFractionDigits: 2 });

  const fmt = {
    int: n => nfInt.format(n),
    pct: n => `${nf1.format(n)} %`,
    time(s) {
      s = Math.max(0, Math.floor(s || 0));
      const h = Math.floor(s / 3600), m = Math.floor((s % 3600) / 60), sec = String(s % 60).padStart(2, '0');
      return h ? `${h}:${String(m).padStart(2, '0')}:${sec}` : `${m}:${sec}`;
    },
    eta: s => (s < 60 ? `${Math.max(5, Math.round(s / 5) * 5)} s` : `${Math.round(s / 60)} ${t('common.min')}`),
    speed: v => `${nf2.format(v)}×`,
    sec: v => `${nf1.format(v)} s`,
    rate: v => (v > 0 ? `+${v} %` : v < 0 ? `−${Math.abs(v)} %` : '0 %'),
    size(bytes) {
      if (bytes < 1e6) return `${nfInt.format(Math.round(bytes / 1e3))} kB`;
      if (bytes < 1e9) return `${nf1.format(bytes / 1e6)} MB`;
      return `${nf1.format(bytes / 1e9)} GB`;
    },
  };

  /* ------------------------------------------------------------------ DOM helpers */

  const $ = id => document.getElementById(id);
  const SVGNS = 'http://www.w3.org/2000/svg';

  /** Element builder; strings become text nodes, so nothing is parsed as HTML. */
  function h(tag, attrs, ...kids) {
    const el = document.createElement(tag);
    for (const [k, v] of Object.entries(attrs || {})) {
      if (v === null || v === undefined || v === false) continue;
      if (k === 'class') el.className = v;
      else if (k === 'text') el.textContent = v;
      else if (k.startsWith('on')) el.addEventListener(k.slice(2), v);
      else el.setAttribute(k, v === true ? '' : v);
    }
    for (const kid of kids.flat()) if (kid !== null && kid !== undefined && kid !== false) el.append(kid);
    return el;
  }

  function icon(id, cls) {
    const el = document.createElementNS(SVGNS, 'svg');
    el.setAttribute('class', `ic${cls ? ' ' + cls : ''}`);
    el.setAttribute('aria-hidden', 'true');
    const use = document.createElementNS(SVGNS, 'use');
    use.setAttribute('href', `#${id}`);
    el.append(use);
    return el;
  }

  function setIcon(el, id) { el.querySelector('use').setAttribute('href', `#${id}`); }

  function setText(el, text) { if (el.textContent !== text) el.textContent = text; }

  let toastTimer = null;
  function toast(msg) {
    const el = $('toast');
    el.textContent = msg;
    el.hidden = false;
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => { el.hidden = true; }, 3200);
  }

  /** Shows elements whose data-when-<key> lists the value; hides the rest. */
  function applyWhen(root, key, value) {
    root.querySelectorAll(`[data-when-${key}]`).forEach(el => {
      el.hidden = !el.getAttribute(`data-when-${key}`).split(' ').includes(value);
    });
  }

  /* ------------------------------------------------------------------ Python bridge */

  /** Calls the js_api facade; an unexpected error becomes a toast and is returned as it is. */
  async function call(name, ...args) {
    let result;
    try {
      result = await window.pywebview.api[name](...args);
    } catch (err) {
      console.error('js_api', name, err);
      toast(t('list.unexpected', { log: '' }).trim());
      return { error: { kind: 'unexpected' } };
    }
    if (result && result.error && result.error.kind === 'unexpected') {
      toast(t('list.unexpected', { log: result.error.log || '' }));
    }
    return result;
  }

  /* ------------------------------------------------------------------ state */

  const state = {
    view: 'list',          // which piano key is down
    screen: 'list',        // list | player | problems | transcribe | settings
    listMode: 'items',     // items | empty | dragover | paste | noresults
    query: '',
    lamp: { online: true, engine: 'edge' },
    items: [],
    currentId: null,       // entry in the player
    entry: null,           // get_entry() of the current entry
    playing: false,
    speedIdx: 0,
    showText: false,
    zoom: {},
    problemId: null,
    sourceFull: false,
    tab: 'general',
    knownJobs: new Map(),  // job id → name, to announce a finished recording
    menuOpen: false,
  };

  const byId = id => state.items.find(it => it.id === id);
  const isAudio = it => Boolean(it) && (it.kind === 'tts' || it.kind === 'stt');
  const isActiveJob = it => it.kind === 'job' && (it.status === 'running' || it.status === 'queued');
  const audio = $('audio');

  /* ------------------------------------------------------------------ navigation */

  const SCREEN_VIEW = { list: 'list', player: 'list', problems: 'list', verify: 'list', transcribe: 'transcribe', settings: 'settings' };

  function showScreen(name) {
    state.screen = name;
    state.view = SCREEN_VIEW[name];
    document.querySelectorAll('.screen').forEach(el => { el.hidden = el.dataset.screen !== name; });
    document.querySelectorAll('.key').forEach(k => {
      if (k.dataset.nav === state.view) k.setAttribute('aria-current', 'page');
      else k.removeAttribute('aria-current');
    });
    syncAnimation();
  }

  function go(view) {
    closeMenu();
    if (view === 'list') { showScreen('list'); renderList(); }
    if (view === 'transcribe') openTranscribe();
    if (view === 'settings') openSettings();
  }

  /* ------------------------------------------------------------------ recordings list */

  function syncIcon(it) {
    const map = { ok: ['i-cloud-check', 'sync-ok'], pending: ['i-cloud-up', ''], error: ['i-cloud-alert', 'sync-err'], off: ['i-cloud-off', ''] };
    const [id, cls] = map[it.sync] || map.off;
    const label = it.sync === 'error' && it.sync_error ? `${t('sync.error')}: ${it.sync_error}` : t(`sync.${it.sync}`);
    return h('span', { class: cls, title: label }, icon(id), h('span', { class: 'sr-only', text: label }));
  }

  function nameNode(it, onClick) {
    const kids = [it.name, h('span', { class: 'rec__ext', text: `.${it.ext}` })];
    return onClick ? h('button', { type: 'button', class: 'rec__name', onclick: onClick }, kids) : h('span', { class: 'rec__name' }, kids);
  }

  function jobText(it) {
    if (it.status === 'queued') return t('list.jobQueued');
    if (it.phase) return t('list.jobFinishing');
    const params = { done: Math.max(it.line, 1), total: it.lines_total, cached: it.cached };
    return it.eta_s === null || it.eta_s === undefined ? t('list.jobStart', params) : t('list.job', { ...params, eta: fmt.eta(it.eta_s) });
  }

  function jobRow(it) {
    if (it.status === 'failed') {
      return h('li', { class: 'rec' },
        h('span', { class: 'rec__btn rec__btn--err', 'aria-hidden': 'true' }, icon('i-error')),
        h('div', { class: 'rec__main' }, nameNode(it), h('div', { class: 'rec__meta rec__meta--err', text: t('list.jobFailed') })),
        h('div', { class: 'rec__side' },
          h('button', { type: 'button', class: 'btn btn--ghost btn--small btn--icon', 'aria-label': t('list.jobRetry', { name: it.name }), title: t('list.jobRetry', { name: it.name }), onclick: () => retryJob(it) }, icon('i-refresh')),
          h('button', { type: 'button', class: 'btn btn--ghost btn--small btn--icon', 'aria-label': t('list.dismiss', { name: it.name }), title: t('list.dismiss', { name: it.name }), onclick: () => dismiss(it.id) }, icon('i-close'))));
    }
    const pct = Math.round(it.progress);
    return h('li', { class: 'rec rec--job' },
      h('span', { class: 'rec__btn rec__btn--quiet', 'aria-hidden': 'true' }, icon('i-wave')),
      h('div', { class: 'rec__main' },
        nameNode(it),
        h('div', { class: 'rec__meta' },
          h('div', { class: 'bar', role: 'progressbar', 'aria-valuemin': 0, 'aria-valuemax': 100, 'aria-valuenow': pct, 'aria-label': it.name },
            h('i', { style: `width:${pct}%` })),
          h('span', { text: `${pct} % · ${jobText(it)}` }))),
      h('div', { class: 'rec__side' },
        h('button', { type: 'button', class: 'btn btn--ghost btn--small btn--icon', 'aria-label': t('list.jobCancel', { name: it.name }), title: t('common.cancel'), onclick: () => cancelJob(it.id) }, icon('i-close'))));
  }

  function recRow(it) {
    if (it.kind === 'job') return jobRow(it);
    if (it.kind === 'problem') {
      const open = () => openProblems(it.id);
      return h('li', { class: 'rec' },
        h('button', { type: 'button', class: 'rec__btn rec__btn--err', 'aria-label': t('list.showProblems'), onclick: open }, icon('i-warning')),
        h('div', { class: 'rec__main' },
          nameNode(it, open),
          h('div', { class: 'rec__meta rec__meta--err', text: plural('list.problems', it.problems.length) })),
        h('div', { class: 'rec__side' }, h('button', { type: 'button', class: 'btn btn--small', onclick: open, text: t('list.showProblems') })));
    }
    const playing = state.playing && it.id === state.currentId;
    const meta = [];
    if (it.fresh) meta.push(h('span', { class: 'chip chip--ok' }, icon('i-check'), t('list.done')));
    meta.push(h('span', { text: it.kind === 'stt' ? `${t('list.transcript')} · ${it.engine}` : plural('list.chapters', it.chapter_count) }));
    if (it.position_s > 0 && !playing) meta.push(h('span', { text: t('list.resume', { t: fmt.time(it.position_s) }) }));
    return h('li', { class: 'rec', 'aria-current': playing ? 'true' : null },
      h('button', { type: 'button', class: 'rec__btn', 'aria-label': t('list.play', { name: it.name }), onclick: () => (playing ? setPlaying(false) : openPlayer(it.id, { play: true })) }, icon(playing ? 'i-pause' : 'i-play')),
      h('div', { class: 'rec__main' }, nameNode(it, () => openPlayer(it.id)), h('div', { class: 'rec__meta' }, meta)),
      h('div', { class: 'rec__side' }, h('span', { text: fmt.time(it.duration_s) }), syncIcon(it)));
  }

  function renderList() {
    const q = state.query.trim().toLowerCase();
    const shown = state.items.filter(it => !q || it.name.toLowerCase().includes(q) || (it.title || '').toLowerCase().includes(q));
    const audioCount = state.items.filter(isAudio).length;
    if (state.items.length === 0 && state.listMode !== 'paste' && state.listMode !== 'dragover') state.listMode = 'empty';
    else if (state.listMode === 'empty' && state.items.length) state.listMode = 'items';
    if (state.listMode === 'items' && q && !shown.length) state.listMode = 'noresults';
    if (state.listMode === 'noresults' && (!q || shown.length)) state.listMode = 'items';
    $('list-sub').textContent = audioCount ? plural('list.count', audioCount) : '';
    $('list-noresults').textContent = t('list.noResults', { q: state.query });
    // Keep keyboard focus on the same row across a progress re-render.
    const focused = document.activeElement && document.activeElement.closest('#recs li');
    const index = focused ? [...$('recs').children].indexOf(focused) : -1;
    $('recs').replaceChildren(...shown.map(recRow));
    if (index >= 0 && $('recs').children[index]) $('recs').children[index].querySelector('button')?.focus();
    applyWhen($('scr-list'), 'list', state.listMode);
    renderBadge();
  }

  function renderBadge() {
    const jobs = state.items.filter(isActiveJob).length;
    $('key-badge').hidden = !jobs;
    $('key-badge').textContent = jobs;
    $('key-badge').setAttribute('aria-label', t('nav.jobBadge', { n: jobs }));
  }

  /** Reloads the list from Python; announces jobs that finished since the last look. */
  async function refreshList() {
    const items = await call('list_items');
    if (!Array.isArray(items)) return;
    const active = new Set(items.filter(isActiveJob).map(it => it.id));
    for (const [id, name] of state.knownJobs) {
      if (active.has(id)) continue;
      state.knownJobs.delete(id);
      const job = await call('get_job', id);
      if (job && job.status === 'done') toast(`${t('notify.doneTitle')}: ${name}`);
    }
    items.filter(isActiveJob).forEach(it => state.knownJobs.set(it.id, it.name));
    state.items = items;
    if (state.screen === 'list') renderList();
    else renderBadge();
    schedulePoll();
  }

  let pollTimer = null;
  function schedulePoll() {
    clearTimeout(pollTimer);
    pollTimer = state.items.some(isActiveJob) ? setTimeout(refreshList, POLL_MS) : null;
  }

  async function cancelJob(id) {
    await call('cancel_job', id);
    refreshList();
  }

  async function dismiss(id) {
    await call('dismiss_item', id);
    refreshList();
  }

  function retryJob(it) {
    call('dismiss_item', it.id).then(() => generate(it.path));
  }

  /* ------------------------------------------------------------------ loading scripts */

  /** Takes what load_script, load_text, the dialog or a drop returned and acts on it. */
  async function loaded(result) {
    if (!result || result.cancelled) return;
    if (result.error) {
      if (result.error.kind === 'unreadable') toast(t('list.unreadable', { name: result.error.name || '' }));
      return;
    }
    if (state.screen !== 'list') go('list');
    state.listMode = 'items';
    if (result.kind === 'preview') return generate(result.path);
    if (result.kind === 'problem') {
      state.items = [result, ...state.items.filter(it => it.id !== result.id)];
      renderList();
    }
  }

  async function generate(path) {
    const result = await call('generate', path);
    if (!result || result.error) return;
    if (result.kind === 'problem') return loaded(result);
    state.knownJobs.set(result.job_id, result.item.name);
    state.items = [result.item, ...state.items.filter(it => it.id !== result.job_id)];
    renderList();
    schedulePoll();
  }

  async function chooseFile() { loaded(await call('open_script_dialog')); }

  async function pasteText(text) {
    if (!text.trim()) return toast(t('list.pasteEmpty'));
    loaded(await call('load_text', text));
  }

  /* ------------------------------------------------------------------ player: playback */

  async function openPlayer(id, opts = {}) {
    if (state.currentId !== id || !state.entry) {
      if (state.currentId && state.entry) savePosition();
      setPlaying(false);
      const entry = await call('get_entry', id);
      if (!entry || entry.error) return;
      state.currentId = id;
      state.entry = entry;
      wave.peaks = null;
      audio.src = entry.audio_url || '';
      audio.playbackRate = SPEEDS[state.speedIdx];
      const resume = entry.position_s && entry.position_s < entry.duration_s - 1 ? entry.position_s : 0;
      audio.addEventListener('loadedmetadata', () => { audio.currentTime = resume; updateTime(); }, { once: true });
      loadPeaks(entry);
      pushPlayer();
      if (entry.fresh) {
        call('mark_opened', id);
        const it = byId(id);
        if (it) it.fresh = false;
      }
    }
    if (!state.entry.text) state.showText = false;
    showScreen('player');
    renderPlayer();
    if (opts.play) setPlaying(true);
  }

  function renderPlayer() {
    const it = state.entry;
    $('pl-title').replaceChildren(it.name, h('span', { class: 'rec__ext', text: `.${it.ext}` }));
    const meta = [h('span', { text: fmt.time(it.duration_s) })];
    if (it.kind === 'tts') meta.push(h('span', { text: t('pl.voice', { v: it.voice }) }));
    else meta.push(h('span', { text: `${t('list.transcript')} · ${it.engine}` }));
    if (it.chapters.length) meta.push(h('span', { text: plural('list.chapters', it.chapters.length) }));
    if (it.match_pct) meta.push(h('span', { class: `chip ${it.match_pct >= 98 ? 'chip--ok' : 'chip--amber'}`, text: t('pl.match', { p: fmt.pct(it.match_pct) }) }));
    meta.push(h('span', { class: 'sync' }, syncIcon(it)));
    $('pl-meta').replaceChildren(...meta);
    $('pl-text-btn').hidden = !it.text;
    $('pl-verify-btn').hidden = !(it.kind === 'tts' && it.has_script);
    $('pl-text-btn').setAttribute('aria-pressed', String(state.showText));
    $('seek').max = it.duration_s;
    $('pl-dur').textContent = fmt.time(it.duration_s);
    $('player').classList.toggle('has-text', state.showText);
    $('reader').hidden = !state.showText;
    if (state.showText) renderReader(it);
    updateTime();
    renderPlayState();
    requestAnimationFrame(drawWave);
  }

  function renderReader(it) {
    $('reader-body').replaceChildren(...it.text.filter(x => x.type !== 'title').map(x => {
      if (x.type === 'chapter') return h('h3', { text: x.title });
      if (x.type === 'pause') return h('p', { class: 'pause-mark', text: t('pl.pauseMark', { s: fmt.int(x.seconds) }) });
      return h('p', { 'data-start': x.start_s }, x.text);
    }));
    lastNow = null;
  }

  let lastNow = null;
  function followText() {
    if (!state.showText) return;
    const ps = [...$('reader-body').querySelectorAll('p[data-start]')];
    let now = null;
    for (const p of ps) if (+p.dataset.start <= (audio.currentTime || 0) + 0.05) now = p;
    if (now === lastNow) return;
    ps.forEach(p => p.classList.toggle('is-now', p === now));
    lastNow = now;
    if (now) {
      const body = $('reader-body');
      body.scrollTo({ top: now.offsetTop - body.offsetTop - body.clientHeight / 3, behavior: 'instant' });
    }
  }

  function chapterAt(it, pos) {
    let c = null;
    for (const ch of it.chapters) if (ch.start_s <= pos + 0.05) c = ch;
    return c;
  }

  function updateTime() {
    const it = state.entry;
    if (!it || state.screen !== 'player') return;
    const pos = audio.currentTime || 0;
    const ch = chapterAt(it, pos);
    // Every repaint inside the glass costs CPU in WebKitGTK, so the DOM changes only
    // when a shown value does (about once a second), not on every timeupdate.
    setText($('pl-pos'), fmt.time(pos));
    setText($('pl-chapter'), ch && it.chapters.length > 1 ? ch.title : '');
    const seek = $('seek');
    if (+seek.value !== Math.floor(pos)) {
      seek.value = Math.floor(pos);
      seek.setAttribute('aria-valuetext', `${fmt.time(pos)} / ${fmt.time(it.duration_s)}`);
    }
    if (!frameId) drawWave();
    followText();
  }

  function renderPlayState() {
    const label = t(state.playing ? 'pl.pause' : 'pl.play');
    [$('pl-play'), $('knob-play')].forEach(b => {
      setIcon(b, state.playing ? 'i-pause' : 'i-play');
      b.setAttribute('aria-label', label);
    });
    $('knob-play-label').textContent = t(state.playing ? 'knob.pause' : 'knob.play');
  }

  function setPlaying(on) {
    if (on && !state.entry) return;
    if (on) {
      connectAnalyser();
      audio.play().catch(err => { console.warn('play', err); setPlaying(false); });
    } else if (!audio.paused) {
      audio.pause();
    }
    state.playing = on;
    renderPlayState();
    syncAnimation();
    pushPlayer();
    if (state.screen === 'list') renderList();
  }

  /** Tells Python what plays, for the mini radio; it moves the position on by itself. */
  function pushPlayer() {
    const it = state.entry;
    call('player_state', it ? {
      entry_id: it.id, name: `${it.name}.${it.ext}`, playing: state.playing, position_s: audio.currentTime || 0,
      duration_s: it.duration_s, peaks_url: it.peaks_url, rate: audio.playbackRate,
    } : null);
  }

  function savePosition() {
    if (!state.currentId || !state.entry) return;
    const pos = audio.currentTime || 0;
    const it = byId(state.currentId);
    if (it) it.position_s = pos;
    call('set_position', state.currentId, pos);
  }

  let saveTimer = null;
  audio.addEventListener('play', () => {
    clearInterval(saveTimer);
    saveTimer = setInterval(savePosition, SAVE_POS_MS);
  });
  audio.addEventListener('pause', () => {
    clearInterval(saveTimer);
    savePosition();
    if (state.playing) { state.playing = false; renderPlayState(); syncAnimation(); }
  });
  audio.addEventListener('ended', () => setPlaying(false));
  audio.addEventListener('timeupdate', updateTime);
  audio.addEventListener('seeked', () => { updateTime(); pushPlayer(); });
  audio.addEventListener('ratechange', pushPlayer);

  function seekBy(ds) {
    if (!state.entry) return;
    const dur = Number.isFinite(audio.duration) ? audio.duration : state.entry.duration_s;
    audio.currentTime = Math.max(0, Math.min(dur, (audio.currentTime || 0) + ds));
    updateTime();
  }

  function cycleSpeed() {
    state.speedIdx = (state.speedIdx + 1) % SPEEDS.length;
    audio.playbackRate = SPEEDS[state.speedIdx];
    $('knob-speed').dataset.turn = state.speedIdx;
    $('knob-speed-out').textContent = fmt.speed(SPEEDS[state.speedIdx]);
    toast(`${t('knob.speed')}: ${fmt.speed(SPEEDS[state.speedIdx])}`);
  }

  /* ------------------------------------------------------------------ player: waveform */

  const wave = { peaks: null, ctx: null, analyser: null, freq: null };

  async function loadPeaks(entry) {
    if (!entry.peaks_url) return;
    try {
      const data = await (await fetch(entry.peaks_url)).json();
      if (state.entry !== entry) return;
      wave.peaks = bucket(data.peaks || [], WAVE_BARS);
      drawWave();
    } catch (err) {
      console.warn('peaks', err);
    }
  }

  /** Reduces the stored peaks to one bar per group (the loudest), so speech stays visible. */
  function bucket(peaks, n) {
    if (!peaks.length) return new Array(n).fill(0.05);
    const out = [];
    for (let i = 0; i < n; i++) {
      const a = Math.floor((i * peaks.length) / n), b = Math.max(a + 1, Math.floor(((i + 1) * peaks.length) / n));
      out.push(Math.max(0.04, ...peaks.slice(a, b)));
    }
    return out;
  }

  /** Web Audio needs a user gesture, so the analyser is wired on the first play. */
  function connectAnalyser() {
    if (!wave.analyser && !reducedMotion) {
      try {
        const Ctx = window.AudioContext || window.webkitAudioContext;
        const ctx = new Ctx();
        const source = ctx.createMediaElementSource(audio);
        const analyser = ctx.createAnalyser();
        analyser.fftSize = 256;
        analyser.smoothingTimeConstant = 0.6;
        source.connect(analyser);
        analyser.connect(ctx.destination);
        wave.ctx = ctx;
        wave.analyser = analyser;
        wave.freq = new Uint8Array(analyser.frequencyBinCount);
      } catch (err) {
        console.warn('analyser', err);
      }
    }
    if (wave.ctx && wave.ctx.state === 'suspended') wave.ctx.resume();
  }

  // Read once: getComputedStyle on every frame forces a style pass.
  const colors = {};
  function cssVar(name) {
    if (!(name in colors)) colors[name] = getComputedStyle(document.documentElement).getPropertyValue(name).trim();
    return colors[name];
  }

  /** Draws the waveform; bars near the playhead move with the analyser while playing. */
  function drawWave() {
    const it = state.entry;
    const c = $('wave-canvas');
    if (!it || state.screen !== 'player' || !c.clientWidth) return;
    const dpr = window.devicePixelRatio || 1;
    const W = Math.round(c.clientWidth * dpr), H = Math.round(c.clientHeight * dpr);
    if (c.width !== W || c.height !== H) { c.width = W; c.height = H; }
    const g = c.getContext('2d');
    g.clearRect(0, 0, W, H);
    const x = v => ((3 + v * 594) / 600) * W;
    const dur = it.duration_s || 1;
    const frac = Math.min(1, (audio.currentTime || 0) / dur);
    const head = Math.floor(frac * WAVE_BARS);

    g.globalAlpha = 0.6;
    g.strokeStyle = cssVar('--gold-line');
    g.lineWidth = dpr;
    g.beginPath(); g.moveTo(0, H / 2); g.lineTo(W, H / 2); g.stroke();

    const live = state.playing && wave.analyser;
    if (live) wave.analyser.getByteFrequencyData(wave.freq);
    const grad = g.createLinearGradient(0, 0, W, 0);
    grad.addColorStop(0, cssVar('--needle'));
    grad.addColorStop(0.5, cssVar('--amber'));
    grad.addColorStop(1, '#f6e3b4');
    g.strokeStyle = grad;
    g.lineWidth = 1.6 * dpr;
    g.lineCap = 'round';
    const peaks = wave.peaks || new Array(WAVE_BARS).fill(0.05);
    for (const played of [false, true]) {
      g.globalAlpha = played ? 1 : 0.3;
      g.beginPath();
      for (let i = 0; i < WAVE_BARS; i++) {
        if ((i < head) !== played) continue;
        let v = peaks[i];
        const d = Math.abs(i - head);
        if (live && d < 10) {
          const level = wave.freq[(i * 7) % wave.freq.length] / 255;
          v = Math.min(1, v * (1 + (1 - d / 10) * level));
        }
        const half = ((3 + v * 54) / 120) * H;
        const xi = x(i / (WAVE_BARS - 1));
        g.moveTo(xi, H / 2 - half);
        g.lineTo(xi, H / 2 + half);
      }
      g.stroke();
    }

    g.globalAlpha = 0.85;
    g.strokeStyle = cssVar('--amber');
    g.lineWidth = dpr;
    g.setLineDash([2 * dpr, 4 * dpr]);
    g.beginPath();
    it.chapters.slice(1).forEach(ch => { const xc = x(ch.start_s / dur); g.moveTo(xc, 0); g.lineTo(xc, H); });
    g.stroke();
    g.setLineDash([]);

    g.globalAlpha = 1;
    g.strokeStyle = cssVar('--needle');
    g.lineWidth = 2 * dpr;
    g.beginPath(); g.moveTo(x(frac), 2 * dpr); g.lineTo(x(frac), H - 2 * dpr); g.stroke();
  }

  let frameId = null, lastFrame = 0;
  function frame(now) {
    frameId = requestAnimationFrame(frame);
    if (now - lastFrame < 1000 / WAVE_FPS - 2) return;
    lastFrame = now;
    drawWave();
  }

  /** Animates only while playing on the player screen; reduced motion keeps it still. */
  function syncAnimation() {
    const run = state.playing && state.screen === 'player' && !reducedMotion && !document.hidden;
    if (run && !frameId) frameId = requestAnimationFrame(frame);
    if (!run && frameId) { cancelAnimationFrame(frameId); frameId = null; drawWave(); }
  }

  /* ------------------------------------------------------------------ script problems */

  /** Puts [TAGS] and # header snippets of a fix hint in <code>. */
  function codeSpans(text) {
    return text.split(/(\[[^\]]*\]|# [A-Z]+:.*$)/).filter(Boolean).map(part => (/^(\[|# )/.test(part) ? h('code', { text: part }) : part));
  }

  function openProblems(id) {
    state.problemId = id;
    state.sourceFull = false;
    showScreen('problems');
    renderProblems();
  }

  function renderProblems() {
    const it = byId(state.problemId);
    if (!it) return go('list');
    $('pb-title').replaceChildren(it.name, h('span', { class: 'rec__ext', text: `.${it.ext}` }));
    $('pb-sub').textContent = plural('pb.problems', it.problems.length);
    renderSource();
  }

  /** Whole file, or only the problem lines; the rest folds into gap rows. */
  function renderSource() {
    const it = byId(state.problemId);
    const bad = new Set(it.problems.map(p => p.line));
    const msgs = new Map();
    it.problems.forEach(p => { if (!msgs.has(p.line)) msgs.set(p.line, []); msgs.get(p.line).push(p); });
    const rows = [];
    let skipped = 0;
    const flush = () => { if (skipped) rows.push(h('li', { class: 'gap', text: plural('pb.gap', skipped) })); skipped = 0; };
    const count = Math.max(it.source.length, ...it.problems.map(p => p.line));
    for (let n = 1; n <= count; n++) {
      const line = it.source[n - 1] ?? '';
      if (!state.sourceFull && !bad.has(n)) { skipped++; continue; }
      flush();
      rows.push(h('li', { id: `src-${n}`, 'data-n': n, class: bad.has(n) ? 'is-bad' : null, text: line || ' ' }));
      for (const p of msgs.get(n) || []) {
        rows.push(h('li', { class: 'msg' }, h('span', {},
          h('strong', { text: t(`err.${p.code}`, p.params) }),
          ' ',
          h('span', { class: 'problem__fix' }, codeSpans(t(`err.${p.code}.fix`, p.params))))));
      }
    }
    flush();
    $('source-lines').replaceChildren(...rows);
    $('pb-full').setAttribute('aria-pressed', String(state.sourceFull));
  }

  async function reloadProblem() {
    const it = byId(state.problemId);
    if (!it) return;
    const result = await call('reload_script', it.id);
    if (!result || result.error) return;
    if (result.kind === 'problem') {
      state.items = state.items.map(x => (x.id === result.id ? result : x));
      renderProblems();
      toast(plural('list.problems', result.problems.length));
      return;
    }
    state.items = state.items.filter(x => x.id !== it.id);
    loaded(result);
  }

  /* ------------------------------------------------------------------ jobs other than renders */

  /** Polls a job until it ends; onTick sees every running state. */
  function watchJob(jobId, onDone, onTick, since) {
    const tick = async () => {
      const job = await call('get_job', jobId, since ? since() : 0);
      if (!job || job.error) return onDone({ status: 'failed', error: '' });
      if (job.status === 'queued' || job.status === 'running') {
        if (onTick) onTick(job);
        setTimeout(tick, POLL_MS);
        return;
      }
      if (onTick) onTick(job);
      onDone(job);
    };
    tick();
  }

  /** A short reason for a failed job: the exception text without its class name. */
  const why = job => String((job && job.error) || '').replace(/^\w+: /, '');

  /* ------------------------------------------------------------------ more menu, rename, delete */

  function menuItems() { return [...$('pl-menu').querySelectorAll('[role="menuitem"]')]; }

  function openMenu() {
    state.menuOpen = true;
    $('pl-menu').hidden = false;
    $('pl-more').setAttribute('aria-expanded', 'true');
    menuItems()[0].focus();
  }

  function closeMenu(refocus) {
    if (!state.menuOpen) return;
    state.menuOpen = false;
    $('pl-menu').hidden = true;
    $('pl-more').setAttribute('aria-expanded', 'false');
    if (refocus) $('pl-more').focus();
  }

  function startRename() {
    closeMenu();
    $('pl-title').hidden = true;
    $('pl-rename').hidden = false;
    $('pl-rename-input').value = state.entry.name;
    $('pl-rename-input').focus();
    $('pl-rename-input').select();
  }

  async function endRename(save) {
    if (save) {
      const name = $('pl-rename-input').value.trim();
      if (name && name !== state.entry.name) {
        const res = await call('rename_entry', state.entry.id, name);
        if (res && res.ok) {
          state.entry.name = res.item.name;
          state.entry.title = res.item.title;
          toast(t('pl.renamed'));
          pushPlayer();
          refreshList();
        }
      }
    }
    $('pl-title').hidden = false;
    $('pl-rename').hidden = true;
    renderPlayer();
    $('pl-more').focus();
  }

  let confirmAction = null;
  function askConfirm(title, text, yes, action, danger = true) {
    $('confirm-title').textContent = title;
    $('confirm-text').textContent = text;
    $('confirm-yes').textContent = yes;
    $('confirm-yes').classList.toggle('btn--danger', danger);
    $('confirm-yes').classList.toggle('btn--primary', !danger);
    confirmAction = action;
    $('confirm').hidden = false;
    $('confirm-yes').focus();
  }

  function closeConfirm() { $('confirm').hidden = true; confirmAction = null; }

  function askDelete() {
    closeMenu();
    const it = state.entry;
    askConfirm(t('pl.deleteTitle', { name: `${it.name}.${it.ext}` }), t('pl.deleteText'), t('pl.delete'), async () => {
      setPlaying(false);
      audio.removeAttribute('src');
      audio.load();
      const res = await call('delete_entry', it.id);
      if (!res || !res.ok) return;
      state.entry = null;
      state.currentId = null;
      pushPlayer();
      toast(t('pl.deleted'));
      await refreshList();
      go('list');
    });
  }

  async function exportEntry() {
    closeMenu();
    const res = await call('export_entry', state.entry.id);
    if (res && res.ok) toast(t('pl.exported', { dir: res.dir }));
  }

  async function showFolder() {
    closeMenu();
    await call('show_in_folder', state.entry.id);
  }

  async function uploadEntries(ids) {
    const started = [];
    for (const id of ids) {
      const res = await call('upload_entry', id);
      if (res && res.error && res.error.kind === 'no_remote') return toast(t('set.cloud.noRemote'));
      if (res && res.job_id) started.push(res.job_id);
    }
    if (!started.length) return;
    toast(ids.length === 1 ? t('pl.uploading') : plural('set.cloud.sending', ids.length));
    let left = started.length;
    started.forEach(jobId => watchJob(jobId, async job => {
      if (job.status === 'done' && job.ok === false) toast(t('pl.uploadFailed', { why: job.sync_error || '' }));
      if (--left === 0) {
        await refreshList();
        if (state.entry) {
          const it = byId(state.entry.id);
          if (it) Object.assign(state.entry, { sync: it.sync, sync_error: it.sync_error });
          if (state.screen === 'player') renderPlayer();
        }
        if (state.screen === 'settings') renderCloudStatus();
        if (ids.length === 1 && job.ok) toast(t('pl.uploaded'));
      }
    }));
  }

  /* ------------------------------------------------------------------ verify recording */

  const vf = { phase: 'result', jobId: null, report: null, picked: new Set(), showNotation: false, progress: 0, lines: [], candidate: null, entryId: null };

  async function openVerify() {
    const it = state.entry;
    if (!it) return;
    closeMenu();
    setPlaying(false);
    if (vf.entryId !== it.id) Object.assign(vf, { report: null, candidate: null, jobId: null, entryId: it.id });
    $('vf-sub').textContent = `${it.name}.${it.ext}`;
    showScreen('verify');
    if (vf.jobId || vf.candidate) return renderVerify();
    const stored = await call('get_verify', it.id);
    if (stored && stored.report) return showReport(stored.report);
    startVerify();
  }

  async function startVerify() {
    const res = await call('verify_entry', vf.entryId);
    if (!res || res.error) return toast(t('vf.failed', { why: res && res.error ? res.error.kind : '' }));
    Object.assign(vf, { jobId: res.job_id, phase: 'running', progress: 0 });
    renderVerify();
    watchJob(res.job_id, verifyDone, job => { vf.progress = job.progress; renderVerify(); });
  }

  async function verifyDone(job) {
    vf.jobId = null;
    if (job.status === 'done' && job.report) {
      refreshEntry(vf.entryId);
      return showReport(job.report);
    }
    if (job.status === 'done' && job.candidate) {
      vf.candidate = job.candidate;
      vf.phase = 'fixed';
      return renderVerify();
    }
    if (job.status === 'failed') toast(t('vf.failed', { why: why(job) }));
    if (vf.report) { vf.phase = 'result'; renderVerify(); }
    else if (state.screen === 'verify') openPlayer(vf.entryId);
  }

  function showReport(report) {
    vf.report = report;
    vf.picked = new Set(report.diffs.filter(d => d.line).map(d => d.line));
    vf.phase = 'result';
    renderVerify();
  }

  function diffText(d) {
    if (d.kind === 'missing') return [d.before ? `${d.before} ` : '', h('del', { text: d.expected }), d.after ? ` ${d.after}` : ''];
    if (d.kind === 'extra') return [h('ins', { text: d.heard })];
    return [d.before ? `${d.before} ` : '', h('del', { text: d.expected }), ' ', h('ins', { text: d.heard }), d.after ? ` ${d.after}` : ''];
  }

  function diffRow(d, notation) {
    const at = d.time_s ?? 0;
    const listen = d.time_s === null || d.time_s === undefined ? h('span') : h('button', {
      type: 'button', class: 'btn btn--ghost btn--small', 'aria-label': t('vf.listen', { t: fmt.time(at) }), title: t('vf.listen', { t: fmt.time(at) }),
      onclick: () => listenAt(at),
    }, icon('i-play'), fmt.time(at));
    const box = notation || !d.line ? h('span') : h('input', {
      type: 'checkbox', 'aria-label': t('vf.pick', { n: d.line }), checked: vf.picked.has(d.line),
      onchange: e => { if (e.target.checked) vf.picked.add(d.line); else vf.picked.delete(d.line); renderFixButton(); },
    });
    return h('li', { class: `diff${notation ? ' is-notation' : ''}` },
      box,
      h('span', { class: 'diff__line', text: d.line ? t('pb.line', { n: d.line }) : t('vf.noLine') }),
      h('div', {},
        h('span', { class: 'diff__kind', text: t(notation ? 'vf.kind.notation' : `vf.kind.${d.kind}`) }),
        h('p', { class: 'diff__text' }, notation ? [h('del', { text: d.expected }), ' ', h('ins', { text: d.heard })] : diffText(d))),
      listen);
  }

  function renderFixButton() {
    const n = vf.picked.size;
    $('vf-fix').textContent = plural('vf.fix', n);
    $('vf-fix').disabled = !n;
  }

  function renderVerify() {
    const it = state.entry;
    if (!it || it.id !== vf.entryId) return;
    applyWhen($('scr-verify'), 'vf', vf.phase);
    $('vf-bar').style.width = `${Math.min(100, vf.progress)}%`;
    if (vf.phase === 'running') {
      setText($('vf-working'), t('vf.running'));
      setText($('vf-working-sub'), t('vf.runningSub', { pos: fmt.time((it.duration_s * vf.progress) / 100), dur: fmt.time(it.duration_s) }));
    } else if (vf.phase === 'fixing') {
      setText($('vf-working'), plural('vf.fixing', vf.lines.length));
      setText($('vf-working-sub'), t('vf.fixingSub'));
    } else if (vf.phase === 'result') {
      const v = vf.report;
      $('vf-score').textContent = fmt.pct(v.match_pct);
      $('vf-summary').textContent = v.diffs.length ? plural('vf.summary', v.diffs.length) : t('vf.summary.zero');
      $('vf-diffs').replaceChildren(...v.diffs.map(d => diffRow(d, false)));
      $('vf-notation').replaceChildren(...v.notation.map(d => diffRow(d, true)));
      $('vf-notation').hidden = !vf.showNotation;
      $('vf-notation-toggle').hidden = !v.notation.length;
      $('vf-notation-toggle').textContent = vf.showNotation ? t('vf.notationHide') : plural('vf.notationShow', v.notation.length);
      $('vf-notation-toggle').setAttribute('aria-expanded', String(vf.showNotation));
      renderFixButton();
    } else if (vf.phase === 'fixed') {
      const lines = vf.candidate.lines;
      const joined = lines.length > 1 ? `${lines.slice(0, -1).join(', ')} i ${lines.at(-1)}` : String(lines[0]);
      const key = lines.length === 1 ? 'vf.fixedTextOne' : 'vf.fixedText';
      $('vf-fixed-text').textContent = t(key, { lines: joined, p: fmt.pct(vf.candidate.report.match_pct) });
    }
  }

  async function regenerate() {
    const lines = [...vf.picked].sort((a, b) => a - b);
    if (!lines.length) return;
    const res = await call('regenerate_lines', vf.entryId, lines);
    if (!res || res.error) return toast(t('vf.failed', { why: res && res.error ? res.error.detail || res.error.kind : '' }));
    Object.assign(vf, { jobId: res.job_id, phase: 'fixing', progress: 0, lines });
    renderVerify();
    watchJob(res.job_id, verifyDone, job => { vf.progress = job.progress; renderVerify(); });
  }

  async function acceptCandidate() {
    const res = await call('accept_candidate', vf.entryId);
    vf.candidate = null;
    if (!res || !res.ok) return toast(t('vf.failed', { why: res && res.error ? res.error.kind : '' }));
    toast(t('vf.replaced'));
    vf.report = null;
    const id = vf.entryId;
    state.entry = null;  // reload: new audio, peaks and line times
    await refreshList();
    openPlayer(id);
  }

  async function keepCurrent() {
    await call('discard_candidate', vf.entryId);
    vf.candidate = null;
    toast(t('vf.kept'));
    if (vf.report) { vf.phase = 'result'; renderVerify(); } else openPlayer(vf.entryId);
  }

  async function listenAt(seconds) {
    await openPlayer(vf.entryId);
    audio.currentTime = Math.max(0, seconds - 1);
    setPlaying(true);
  }

  async function refreshEntry(id) {
    const entry = await call('get_entry', id);
    if (entry && !entry.error && state.entry && state.entry.id === id) Object.assign(state.entry, { match_pct: entry.match_pct, sync: entry.sync });
    refreshList();
  }

  /* ------------------------------------------------------------------ transcribe */

  const tr = { phase: 'empty', media: null, jobId: null, segments: [], models: null, entryId: null, device: 'cpu', progress: 0, model: '' };

  async function openTranscribe() {
    showScreen('transcribe');
    renderTranscribe();
    await ensureModels();
  }

  /** "small, pobrany" in the narrow transcribe field; with the download size in Settings. */
  function modelLabel(m, withSize) {
    const notes = [];
    if (withSize && m.size_mb) notes.push(m.size_mb >= 1000 ? `${nf1.format(m.size_mb / 1000)} GB` : `${m.size_mb} MB`);
    if (m.cached) notes.push(t('model.downloaded'));
    if (!notes.length) return m.id;
    return withSize ? `${m.id} (${notes.join(', ')})` : `${m.id}, ${notes.join(', ')}`;
  }

  function fillModels(sel, models, selected) {
    const withSize = sel.id !== 'tr-model';
    sel.replaceChildren(...models.models.map(m => h('option', { value: m.id, selected: m.id === selected, text: modelLabel(m, withSize) })));
  }

  function setSeg(seg, value, disabled) {
    seg.querySelectorAll('button').forEach(b => {
      b.setAttribute('aria-pressed', String(b.dataset.val === value));
      b.disabled = Boolean(disabled && disabled.includes(b.dataset.val));
    });
  }

  async function ensureModels(quiet) {
    if (tr.models) {
      if (!quiet && !tr.models.installed) toast(t('tr.noWhisper'));
      return;
    }
    const m = await call('whisper_models');
    if (!m || m.error) return;
    tr.models = m;
    tr.device = m.cuda && m.device !== 'cpu' ? 'cuda' : 'cpu';
    fillModels($('tr-model'), m, m.model);
    $('tr-lang').value = m.language;
    setSeg($('tr-device'), tr.device === 'cuda' ? 'gpu' : 'cpu', m.cuda ? null : ['gpu']);
    if (!quiet && !m.installed) toast(t('tr.noWhisper'));
  }

  async function chooseMedia() { mediaLoaded(await call('transcribe_dialog')); }

  function mediaLoaded(info) {
    if (!info || info.cancelled) return;
    if (info.error) {
      const name = info.error.name || '';
      return toast(info.error.kind === 'not_media' ? t('tr.notMedia', { name }) : t('list.unreadable', { name }));
    }
    if (tr.phase === 'running') return toast(t('tr.busy'));
    Object.assign(tr, { media: info, phase: 'ready', segments: [], entryId: null, progress: 0 });
    $('tr-segments').replaceChildren();
    openTranscribe();
  }

  async function startTranscribe() {
    const model = $('tr-model').value;
    const res = await call('transcribe', tr.media.path, model, tr.device, $('tr-lang').value);
    if (!res || res.error) return toast(t('tr.failed', { why: res && res.error ? res.error.kind : '' }));
    Object.assign(tr, { jobId: res.job_id, phase: 'running', segments: [], progress: 0, model });
    $('tr-segments').replaceChildren();
    renderTranscribe();
    watchJob(res.job_id, transcribeDone, job => {
      tr.progress = job.progress;
      appendSegments(job.segments || []);
      renderTranscribe();
    }, () => tr.segments.length);
  }

  function transcribeDone(job) {
    tr.jobId = null;
    if (job.status === 'done') {
      tr.phase = 'result';
      tr.entryId = job.entry_id;
      tr.progress = 100;
      refreshList();
    } else {
      if (job.status === 'failed') toast(t('tr.failed', { why: why(job) }));
      tr.phase = 'ready';
    }
    renderTranscribe();
  }

  function appendSegments(segs) {
    if (!segs.length) return;
    const list = $('tr-segments');
    for (const seg of segs) {
      tr.segments.push(seg);
      list.append(h('li', {}, h('time', { text: fmt.time(seg.start_s) }), h('span', { text: seg.text })));
    }
    list.scrollTop = list.scrollHeight;
  }

  function renderTranscribe() {
    applyWhen($('scr-transcribe'), 'tr', tr.phase);
    const f = tr.media;
    setText($('tr-sub'), tr.phase === 'empty' ? t('tr.subEmpty') : f && tr.phase === 'result' ? `${f.name}.${f.ext} · ${fmt.time(f.duration_s)}` : '');
    if (f) {
      setText($('tr-name'), `${f.name}.${f.ext}`);
      setText($('tr-meta'), `${fmt.time(f.duration_s)} · ${fmt.size(f.size_bytes)}`);
      $('tr-bar').style.width = `${tr.progress}%`;
      const pos = (f.duration_s * tr.progress) / 100;
      setText($('tr-status'), t('tr.status', { pos: fmt.time(pos), dur: fmt.time(f.duration_s), model: tr.model, device: tr.device === 'cuda' ? 'GPU' : 'CPU' }));
    }
    const items = [...$('tr-segments').children];
    items.forEach((li, i) => li.classList.toggle('is-live', tr.phase === 'running' && i === items.length - 1));
  }

  async function exportTranscript(fmtName) {
    const res = await call('export_transcript', tr.entryId, fmtName);
    if (res && res.ok) toast(t('tr.exported', { fmt: fmtName.toUpperCase() }));
  }

  async function copyText(text) {
    try {
      await navigator.clipboard.writeText(text);
    } catch (err) {
      // WebKitGTK may refuse the async clipboard; a selected textarea still copies.
      const area = h('textarea', { class: 'sr-only' });
      area.value = text;
      document.body.append(area);
      area.select();
      document.execCommand('copy');
      area.remove();
    }
  }

  /* ------------------------------------------------------------------ settings */

  const st = { data: null, voices: null, models: null, remotes: null, doctor: null, sampleJob: null };

  function setTab(tab) {
    state.tab = tab;
    document.querySelectorAll('.tab').forEach(b => {
      const on = b.dataset.tab === tab;
      b.setAttribute('aria-selected', String(on));
      b.tabIndex = on ? 0 : -1;
    });
    document.querySelectorAll('#scr-settings [role="tabpanel"]').forEach(p => { p.hidden = p.id !== `panel-${tab}`; });
    applyWhen($('scr-settings'), 'tab', tab);
    if (tab === 'doctor' && !st.doctor && state.screen === 'settings') runDoctor();
    if (tab === 'doctor') loadCache();
    if (tab === 'cloud' && st.data) loadRemotes();
  }

  async function openSettings() {
    showScreen('settings');
    setTab(state.tab);
    const [data, voices, models] = await Promise.all([call('get_settings'), call('voices'), call('whisper_models')]);
    if (!data || data.error) return;
    Object.assign(st, { data, voices, models });
    renderSettings();
    if (state.tab === 'cloud') loadRemotes();
  }

  function voiceOptions(role, withRole) {
    const groups = ['edge', 'piper'].map(engine => h('optgroup', { label: engine === 'edge' ? 'Edge (online)' : 'Piper (offline)' },
      (st.voices[engine] || []).filter(v => !role || v.role === role).map(v => h('option', { value: `${engine}:${v.id}`, text: v.name }))));
    return withRole ? [h('option', { value: '', text: t('set.tts.lectorRole') }), ...groups] : groups;
  }

  function enginePart() { return st.data.tts.engine === 'piper' ? 'piper' : 'edge'; }

  function renderSettings() {
    const d = st.data;
    if (!d) return;
    $('set-folder').textContent = d.library.dir_in_use;
    $('set-folder').title = d.library.dir_in_use;
    $(d.ui.close_to_tray ? 'set-close-tray' : 'set-close-quit').checked = true;
    $('set-mini-top').checked = d.ui.mini_on_top;
    $('set-autostart').checked = d.ui.autostart;
    $('set-autostart').disabled = !d.autostart_supported;
    setSeg($('set-engine'), d.tts.engine);
    if (st.voices && !st.voices.error) {
      const engine = enginePart();
      $('set-voice-l').replaceChildren(...voiceOptions(null, true));
      $('set-voice-f').replaceChildren(...voiceOptions('zenski'));
      $('set-voice-m').replaceChildren(...voiceOptions('meski'));
      const lector = d.tts[`lector_voice_${engine}`];
      $('set-voice-l').value = lector ? `${engine}:${lector}` : '';
      $('set-voice-f').value = `${engine}:${d.tts[`voice_female_${engine}`]}`;
      $('set-voice-m').value = `${engine}:${d.tts[`voice_male_${engine}`]}`;
    }
    $('set-rate').value = d.tts.rate_pct;
    $('set-pause-p').value = d.tts.paragraph_pause_s;
    $('set-pause-c').value = d.tts.chapter_pause_s;
    document.querySelectorAll('#scr-settings input[type="range"]').forEach(showRange);
    $('set-m4b').checked = d.tts.m4b;
    if (st.models && !st.models.error) {
      const gpu = st.models.cuda && d.stt.device !== 'cpu';
      fillModels($('set-model'), st.models, gpu ? d.stt.model_gpu : d.stt.model_cpu);
      setSeg($('set-device'), gpu ? 'gpu' : 'cpu', st.models.cuda ? null : ['gpu']);
      $('set-cuda').textContent = t(st.models.cuda ? 'set.stt.cuda' : 'set.stt.noCuda');
    }
    $('set-lang').value = d.stt.language;
    $('set-remote-path').value = d.sync.path;
    $('set-cloud-auto').checked = d.sync.auto;
    renderRemotes();
    renderCloudStatus();
  }

  function showRange(r) {
    r.nextElementSibling.textContent = r.dataset.out === 'rate' ? fmt.rate(+r.value) : fmt.sec(+r.value);
  }

  async function saveSetting(section, values) {
    const res = await call('save_settings', { [section]: values });
    if (!res || res.error) {
      toast(t('set.invalid'));
      renderSettings();
      return false;
    }
    st.data = res.settings;
    if (section === 'tts' && 'engine' in values) refreshLamp();
    renderSettings();
    return true;
  }

  async function saveVoice(sel, field) {
    if (!sel.value) return saveSetting('tts', { lector_voice_edge: '', lector_voice_piper: '' });
    const [engine, id] = sel.value.split(':');
    return saveSetting('tts', { [`${field}_${engine}`]: id });
  }

  async function playSample(which) {
    const value = $(`set-voice-${which}`).value;
    if (!value) return;
    const [engine, id] = value.split(':');
    const res = await call('voice_sample', engine, id, +$('set-rate').value);
    if (!res || res.error) return toast(t('set.invalid'));
    st.sampleJob = res.job_id;
    watchJob(res.job_id, job => {
      if (job.status !== 'done' || !job.url) return toast(t('job.failed', { why: why(job) }));
      if (st.sampleJob !== res.job_id) return;
      const player = $('sample-audio');
      setPlaying(false);
      player.src = job.url;
      player.play().catch(err => console.warn('sample', err));
    });
  }

  async function loadRemotes() {
    st.remotes = await call('remotes');
    renderRemotes();
  }

  function renderRemotes() {
    const sel = $('set-remote');
    const current = st.data ? st.data.sync.remote : '';
    const options = [h('option', { value: '', text: t('set.cloud.none') })];
    if (st.remotes && st.remotes.error) {
      options.push(h('option', { value: current, disabled: true, text: t('set.cloud.noRclone') }));
    } else if (st.remotes) {
      st.remotes.remotes.forEach(name => options.push(h('option', { value: name, text: name })));
    }
    if (current && !options.some(o => o.value === current)) options.push(h('option', { value: current, text: current }));
    sel.replaceChildren(...options);
    sel.value = current;
  }

  function renderCloudStatus() {
    const audioItems = state.items.filter(isAudio);
    const count = s => audioItems.filter(it => it.sync === s).length;
    $('set-cloud-status').textContent = t('set.cloud.statusText', { ok: count('ok'), pending: count('pending') + count('off'), failed: count('error') });
  }

  function syncNow() {
    if (!st.data || !st.data.sync.remote) return toast(t('set.cloud.noRemote'));
    const ids = state.items.filter(it => isAudio(it) && it.sync !== 'ok').map(it => it.id);
    if (!ids.length) return toast(t('set.cloud.nothing'));
    uploadEntries(ids);
  }

  async function pickFolder() {
    const res = await call('choose_library_dir');
    if (!res || res.cancelled) return;
    if (res.error) return toast(t('set.gen.folderBad'));
    askConfirm(plural('set.gen.moveTitle', res.entries), t('set.gen.moveText', { path: res.path }), t('set.gen.move'), async () => {
      const started = await call('move_library', res.path);
      if (!started || started.error) return toast(started && started.error.kind === 'busy' ? t('common.busy') : t('set.gen.folderBad'));
      toast(t('set.gen.moving'));
      watchJob(started.job_id, async job => {
        if (job.status !== 'done') return toast(t('job.failed', { why: why(job) }));
        toast(t('set.gen.moved', { path: job.library_dir }));
        state.entry = null;
        await refreshList();
        openSettings();
      });
    }, false);
  }

  async function setAutostart(on) {
    const res = await call('set_autostart', on);
    if (!res || res.error) {
      toast(res && res.error.kind === 'unsupported' ? t('set.gen.autostartNo') : t('set.invalid'));
      $('set-autostart').checked = !on;
      return;
    }
    st.data.ui.autostart = res.enabled;
  }

  async function runDoctor() {
    $('doctor').setAttribute('aria-busy', 'true');
    $('doctor').replaceChildren(h('li', {}, h('span'), h('span', { text: t('set.doc.running') })));
    const d = await call('doctor');
    $('doctor').setAttribute('aria-busy', 'false');
    if (!d || d.error) return;
    st.doctor = d;
    renderDoctor();
  }

  function renderDoctor() {
    const d = st.doctor;
    $('doctor').replaceChildren(...d.checks.map(c => {
      const key = `doc.${c.name.replace(/ /g, '_')}`;
      const note = STR[`${key}.${c.ok ? 'ok' : 'bad'}`];
      return h('li', {},
        h('span', { class: c.ok ? 'is-ok' : 'is-warn' }, icon(c.ok ? 'i-check-circle' : c.required ? 'i-error' : 'i-warning')),
        h('span', { text: STR[key] || c.name }),
        h('small', { text: note || c.detail, title: c.detail }),
        c.action ? h('button', { type: 'button', class: 'btn btn--small', text: t('set.doc.download'), onclick: () => doctorAction(c.action) }) : h('span'));
    }));
    $('doctor-raw').textContent = `$ notecast doctor\n${d.raw}`;
  }

  async function doctorAction(name) {
    const res = await call('doctor_action', name);
    if (!res || res.error) return;
    toast(t('set.doc.downloading'));
    watchJob(res.job_id, job => {
      toast(job.status === 'done' ? t('set.doc.downloaded') : t('job.failed', { why: why(job) }));
      runDoctor();
    });
  }

  async function loadCache() {
    const res = await call('cache_info');
    if (res && !res.error) $('set-cache-size').textContent = fmt.size(res.bytes);
  }

  async function clearCache() {
    const res = await call('clear_cache');
    if (res && res.error && res.error.kind === 'busy') return toast(t('common.busy'));
    if (res && res.ok) toast(t('set.doc.cleared', { size: fmt.size(res.freed) }));
    loadCache();
  }

  async function openLog() {
    const res = await call('open_log');
    if (res && res.error) toast(t('set.doc.noLog'));
  }

  /** One handler per segmented control (buttons with data-val and aria-pressed). */
  const SEGMENTS = {
    'tr-device': v => { tr.device = v === 'gpu' ? 'cuda' : 'cpu'; setSeg($('tr-device'), v, tr.models && !tr.models.cuda ? ['gpu'] : null); },
    'set-engine': v => saveSetting('tts', { engine: v }),
    'set-device': v => saveSetting('stt', { device: v === 'gpu' ? 'cuda' : 'cpu' }),
  };

  /** Settings fields: element id → what a change saves. */
  const FIELDS = {
    'set-close-tray': el => el.checked && saveSetting('ui', { close_to_tray: true }),
    'set-close-quit': el => el.checked && saveSetting('ui', { close_to_tray: false }),
    'set-mini-top': el => saveSetting('ui', { mini_on_top: el.checked }),
    'set-autostart': el => setAutostart(el.checked),
    'set-voice-l': el => saveVoice(el, 'lector_voice'),
    'set-voice-f': el => saveVoice(el, 'voice_female'),
    'set-voice-m': el => saveVoice(el, 'voice_male'),
    'set-rate': el => saveSetting('tts', { rate_pct: +el.value }),
    'set-pause-p': el => saveSetting('tts', { paragraph_pause_s: +el.value }),
    'set-pause-c': el => saveSetting('tts', { chapter_pause_s: +el.value }),
    'set-m4b': el => saveSetting('tts', { m4b: el.checked }),
    'set-model': el => {
      const gpu = st.models && st.models.cuda && st.data.stt.device !== 'cpu';
      return saveSetting('stt', { [gpu ? 'model_gpu' : 'model_cpu']: el.value });
    },
    'set-lang': el => saveSetting('stt', { language: el.value }),
    'set-remote': el => saveSetting('sync', { remote: el.value }),
    'set-remote-path': el => saveSetting('sync', { path: el.value.trim() }),
    'set-cloud-auto': el => saveSetting('sync', { auto: el.checked }),
  };

  /* ------------------------------------------------------------------ lamp, zoom, window */

  function setLamp(lamp) {
    state.lamp = lamp;
    const key = lamp.online ? (lamp.engine === 'piper' ? 'lamp.onlinePiper' : 'lamp.online')
      : (lamp.engine === 'edge' ? 'lamp.offlineEdge' : 'lamp.offline');
    $('lamp').classList.toggle('is-offline', !lamp.online);
    $('lamp').textContent = t(key);
    $('lamp').title = lamp.online ? '' : t('list.offlineNote');
  }

  async function refreshLamp() {
    const lamp = await call('lamp', true);
    if (lamp && !lamp.error) setLamp(lamp);
  }

  function zoom(btn, dir) {
    const wrap = btn.closest('.zoom');
    const target = $(wrap.dataset.zoom);
    const cur = state.zoom[target.id] ?? 1;
    const i = Math.max(0, Math.min(ZOOMS.length - 1, ZOOMS.indexOf(cur) + dir));
    state.zoom[target.id] = ZOOMS[i];
    target.style.setProperty('--zoom', ZOOMS[i]);
    wrap.querySelector('output').textContent = `${Math.round(ZOOMS[i] * 100)} %`;
  }

  function zoomVisible(dir) {
    const wrap = [...document.querySelectorAll('.zoom')].find(z => z.offsetParent !== null);
    if (wrap) zoom(wrap.querySelector('button'), dir);
  }

  /** A larger system text scale shrinks the fixed window's viewport; zoom the radio to fit it. */
  function fitWindow() {
    const s = Math.min(window.innerWidth / WINDOW_W, window.innerHeight / WINDOW_H);
    document.documentElement.style.zoom = s < 0.995 ? String(s) : '';
  }

  /* ------------------------------------------------------------------ actions */

  const ACTIONS = {
    add: chooseFile,
    paste: () => { state.listMode = 'paste'; renderList(); $('paste-text').focus(); },
    'paste-cancel': () => { state.listMode = 'items'; renderList(); },
    back: () => go('list'),
    play: () => {
      if (!state.entry) {
        const first = state.items.find(isAudio);
        if (first) openPlayer(first.id, { play: true });
        return;
      }
      setPlaying(!state.playing);
    },
    back10: () => seekBy(-10),
    fwd10: () => seekBy(10),
    speed: cycleSpeed,
    'toggle-text': () => { state.showText = !state.showText; renderPlayer(); },
    'open-editor': () => { const it = byId(state.problemId); if (it) call('open_in_editor', it.path); },
    reload: reloadProblem,
    'source-full': () => { state.sourceFull = !state.sourceFull; renderSource(); },
    'zoom-in': btn => zoom(btn, 1),
    'zoom-out': btn => zoom(btn, -1),
    more: () => (state.menuOpen ? closeMenu(true) : openMenu()),
    rename: startRename,
    'rename-cancel': () => endRename(false),
    'show-folder': showFolder,
    export: exportEntry,
    upload: () => { closeMenu(); uploadEntries([state.entry.id]); },
    delete: askDelete,
    'confirm-yes': () => { const action = confirmAction; closeConfirm(); if (action) action(); },
    'confirm-no': closeConfirm,
    verify: openVerify,
    'back-player': () => openPlayer(vf.entryId || state.currentId),
    'vf-cancel': () => { if (vf.jobId) call('cancel_job', vf.jobId); },
    'vf-again': startVerify,
    'toggle-notation': () => { vf.showNotation = !vf.showNotation; renderVerify(); },
    fix: regenerate,
    replace: acceptCandidate,
    'keep-old': keepCurrent,
    'tr-choose': chooseMedia,
    'tr-start': startTranscribe,
    'tr-cancel': () => { if (tr.jobId) call('cancel_job', tr.jobId); },
    'tr-new': () => { Object.assign(tr, { phase: 'empty', media: null, entryId: null, segments: [] }); $('tr-segments').replaceChildren(); renderTranscribe(); },
    'tr-export': btn => exportTranscript(btn.dataset.fmt),
    'tr-copy': async () => { await copyText(tr.segments.map(seg => seg.text).join('\n')); toast(t('tr.copied')); },
    'pick-folder': pickFolder,
    sample: btn => playSample(btn.dataset.voice),
    'sync-now': syncNow,
    'doctor-run': runDoctor,
    'doctor-raw': btn => {
      const raw = $('doctor-raw');
      raw.hidden = !raw.hidden;
      btn.setAttribute('aria-expanded', String(!raw.hidden));
      btn.textContent = t(raw.hidden ? 'set.doc.raw' : 'set.doc.rawHide');
    },
    'doctor-copy': async () => { if (st.doctor) { await copyText(`$ notecast doctor\n${st.doctor.raw}`); toast(t('set.doc.copied')); } },
    'cache-clear': clearCache,
    'open-log': openLog,
    mini: () => { savePosition(); call('show_mini'); },
    close: () => {
      savePosition();
      if (window.pywebview.api.close_app) window.pywebview.api.close_app();
      else window.close();
    },
  };

  document.addEventListener('click', e => {
    if (state.menuOpen && !e.target.closest('.menu-wrap')) closeMenu();
    const nav = e.target.closest('[data-nav]');
    if (nav) return go(nav.dataset.nav);
    const btn = e.target.closest('[data-action]');
    if (btn && !btn.disabled && ACTIONS[btn.dataset.action]) return ACTIONS[btn.dataset.action](btn);
    const tab = e.target.closest('[data-tab]');
    if (tab) return setTab(tab.dataset.tab);
    const seg = e.target.closest('.seg button[data-val]');
    if (seg && !seg.disabled && SEGMENTS[seg.parentElement.id]) return SEGMENTS[seg.parentElement.id](seg.dataset.val);
  });

  document.addEventListener('change', e => {
    const handler = FIELDS[e.target.id];
    if (handler) handler(e.target);
  });
  document.querySelectorAll('#scr-settings input[type="range"]').forEach(r => r.addEventListener('input', () => showRange(r)));
  $('pl-rename').addEventListener('submit', e => { e.preventDefault(); endRename(true); });

  // Menu: arrow keys move between items, Tab leaves it.
  $('pl-menu').addEventListener('keydown', e => {
    const items = menuItems();
    const i = items.indexOf(document.activeElement);
    if (e.key === 'ArrowDown' || e.key === 'ArrowUp') {
      e.preventDefault();
      items[(i + (e.key === 'ArrowDown' ? 1 : items.length - 1)) % items.length].focus();
    } else if (e.key === 'Home' || e.key === 'End') {
      e.preventDefault();
      items[e.key === 'Home' ? 0 : items.length - 1].focus();
    } else if (e.key === 'Tab') {
      closeMenu();
    }
  });

  $('seek').addEventListener('input', e => { if (state.entry) { audio.currentTime = +e.target.value; updateTime(); } });
  $('list-search').addEventListener('input', e => { state.query = e.target.value; renderList(); });
  $('paste-form').addEventListener('submit', e => { e.preventDefault(); pasteText($('paste-text').value); $('paste-text').value = ''; });

  // Tabs: arrow keys move between tabs (roving tabindex).
  document.querySelector('.tabs').addEventListener('keydown', e => {
    if (!['ArrowLeft', 'ArrowRight'].includes(e.key)) return;
    const tabs = [...document.querySelectorAll('.tab')];
    const i = tabs.findIndex(b => b.dataset.tab === state.tab);
    const next = tabs[(i + (e.key === 'ArrowRight' ? 1 : tabs.length - 1)) % tabs.length];
    setTab(next.dataset.tab);
    next.focus();
  });

  // Drag and drop: the file itself reaches Python (full path); the page only shows the drop hint.
  // Without preventDefault the web view would navigate to the dropped file.
  document.addEventListener('dragover', e => e.preventDefault());
  const glass = $('glass');
  let dragDepth = 0;
  glass.addEventListener('dragenter', e => {
    e.preventDefault();
    if (dragDepth++ === 0) { if (state.screen !== 'list') go('list'); state.listMode = 'dragover'; renderList(); }
  });
  glass.addEventListener('dragleave', () => { if (--dragDepth <= 0) { dragDepth = 0; state.listMode = 'items'; renderList(); } });
  document.addEventListener('drop', e => {
    e.preventDefault();
    dragDepth = 0;
    if (state.listMode === 'dragover') { state.listMode = 'items'; renderList(); }
  });

  // Ctrl+V anywhere outside a text field pastes a script.
  document.addEventListener('paste', e => {
    const el = e.target instanceof Element ? e.target : document.body;
    if (/^(INPUT|TEXTAREA)$/.test(el.tagName)) return;
    const text = e.clipboardData && e.clipboardData.getData('text/plain');
    if (text) { e.preventDefault(); pasteText(text); }
  });

  // Keyboard: Space play/pause, arrows ±10 s in the player, Ctrl+1–3 keys, Ctrl+plus/minus zoom.
  document.addEventListener('keydown', e => {
    const el = e.target instanceof Element ? e.target : document.body;
    const typing = /^(INPUT|TEXTAREA|SELECT)$/.test(el.tagName) && el.type !== 'range' && el.type !== 'checkbox';
    if (e.key === 'Escape') {
      if (!$('confirm').hidden) return closeConfirm();
      if (state.menuOpen) return closeMenu(true);
      if (!$('pl-rename').hidden) return endRename(false);
      if (state.listMode === 'paste') return ACTIONS['paste-cancel']();
      if (state.screen === 'verify') return ACTIONS['back-player']();
      if (['player', 'problems'].includes(state.screen)) return go('list');
      return;
    }
    if (!$('confirm').hidden) return;
    if (e.ctrlKey && ['1', '2', '3'].includes(e.key)) { e.preventDefault(); return go(['list', 'transcribe', 'settings'][+e.key - 1]); }
    if (e.ctrlKey && (e.key === '=' || e.key === '+')) { e.preventDefault(); return zoomVisible(1); }
    if (e.ctrlKey && e.key === '-') { e.preventDefault(); return zoomVisible(-1); }
    if (e.ctrlKey && e.key.toLowerCase() === 'f') { e.preventDefault(); go('list'); return $('list-search').focus(); }
    if (e.ctrlKey && e.key.toLowerCase() === 'o') { e.preventDefault(); return state.screen === 'transcribe' ? chooseMedia() : chooseFile(); }
    if (e.ctrlKey && e.key.toLowerCase() === 'm') { e.preventDefault(); return ACTIONS.mini(); }
    if (typing || el.closest('button, a')) return;
    if (e.key === ' ') { e.preventDefault(); return ACTIONS.play(); }
    if (state.screen === 'player' && el.id !== 'seek') {
      if (e.key === 'ArrowLeft') return seekBy(-10);
      if (e.key === 'ArrowRight') return seekBy(10);
    }
  });

  document.addEventListener('visibilitychange', syncAnimation);
  window.addEventListener('resize', () => { fitWindow(); drawWave(); });
  window.addEventListener('beforeunload', savePosition);

  /* ------------------------------------------------------------------ start */

  applyI18n(document);
  fitWindow();
  setTab(state.tab);
  showScreen('list');
  applyWhen($('scr-list'), 'list', 'items');

  let started = false;
  async function start() {
    if (started) return;
    started = true;
    const app = await call('app_state');
    if (app && !app.error) {
      document.body.classList.toggle('is-framed', app.window_mode === 'framed');
      setLamp(app.lamp);
    }
    await refreshList();
    setInterval(refreshLamp, LAMP_MS);
    ensureModels(true);  // the model list takes a moment (CUDA probe, cache lookups); fetch it early
    if (app && app.start_file) loaded(await call('load_script', app.start_file));
  }

  if (window.pywebview && window.pywebview.api && window.pywebview.api.app_state) start();
  else window.addEventListener('pywebviewready', start);

  /** Hooks for Python (a dropped file's result) and for checks that drive the page. */
  /** Takes a command relayed from the mini radio or the tray (Python calls it). */
  function command(msg) {
    if (!msg) return;
    if (msg.cmd === 'toggle') ACTIONS.play();
    if (msg.cmd === 'seek') seekBy(+msg.value || 0);
  }

  window.NotecastUI = {
    t, plural, fmt, state, go, refreshList, loaded, openPlayer, openProblems, setPlaying, setLamp, seekBy,
    audio, wave, media: mediaLoaded, command, vf, tr, st, openVerify, savePosition,
  };
})();
