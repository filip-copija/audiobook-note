/*
 * Notecast mini radio: a separate small window that follows the main window's player.
 * The main page owns the only <audio>; this page polls window.pywebview.api.now_playing()
 * and sends its buttons as player_command(...) for Python to relay (ui/app.py is the Mediator).
 */
(() => {
  'use strict';

  const STR = window.NOTECAST_I18N.pl;
  const POLL_MS = 250;           // the plan's limit for following the player
  const WAVE_BARS = 96;
  const TICK_MS = 1000;          // the mini radio is always on screen: one redraw a second
  const reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;

  const t = (key, params) => (STR[key] ?? key).replace(/\{(\w+)\}/g, (m, k) => (params && k in params ? params[k] : m));
  const $ = id => document.getElementById(id);
  const clock = s => {
    s = Math.max(0, Math.floor(s || 0));
    const h = Math.floor(s / 3600), m = Math.floor((s % 3600) / 60), sec = String(s % 60).padStart(2, '0');
    return h ? `${h}:${String(m).padStart(2, '0')}:${sec}` : `${m}:${sec}`;
  };
  const setText = (el, text) => { if (el.textContent !== text) el.textContent = text; };

  document.querySelectorAll('[data-i18n-aria]').forEach(el => el.setAttribute('aria-label', t(el.dataset.i18nAria)));
  document.querySelectorAll('[data-i18n-title]').forEach(el => el.setAttribute('title', t(el.dataset.i18nTitle)));

  const state = { now: null, peaksUrl: null, peaks: null, at: 0 };
  const api = () => window.pywebview.api;

  async function call(name, ...args) {
    try {
      return await api()[name](...args);
    } catch (err) {
      console.error('js_api', name, err);
      return null;
    }
  }

  /** Reduces the stored peaks to one bar per group (the loudest). */
  function bucket(peaks, n) {
    if (!peaks.length) return new Array(n).fill(0.05);
    const out = [];
    for (let i = 0; i < n; i++) {
      const a = Math.floor((i * peaks.length) / n), b = Math.max(a + 1, Math.floor(((i + 1) * peaks.length) / n));
      out.push(Math.max(0.06, ...peaks.slice(a, b)));
    }
    return out;
  }

  async function loadPeaks(url) {
    state.peaksUrl = url;
    state.peaks = null;
    if (!url) return;
    try {
      const data = await (await fetch(url)).json();
      if (state.peaksUrl === url) state.peaks = bucket(data.peaks || [], WAVE_BARS);
      draw();
    } catch (err) {
      console.warn('peaks', err);
    }
  }

  const colors = {};
  const cssVar = name => (colors[name] ??= getComputedStyle(document.documentElement).getPropertyValue(name).trim());

  /** Current position: the last report moved on by the time since it, while playing. */
  function position() {
    const p = state.now && state.now.player;
    if (!p) return 0;
    if (!p.playing) return p.position_s;
    return Math.min(p.duration_s, p.position_s + ((performance.now() - state.at) / 1000) * (p.rate || 1));
  }

  let drawn = '';
  /** Draws the wave; skipped when neither the played part, the peaks nor the size changed. */
  function draw() {
    const c = $('mini-wave-canvas');
    if (!c.clientWidth) return;
    const p0 = state.now && state.now.player;
    const head0 = p0 && p0.duration_s ? Math.floor((position() / p0.duration_s) * WAVE_BARS) : 0;
    const key = `${c.clientWidth}:${state.peaksUrl}:${Boolean(state.peaks)}:${head0}`;
    if (key === drawn) return;
    drawn = key;
    const dpr = window.devicePixelRatio || 1;
    const W = Math.round(c.clientWidth * dpr), H = Math.round(c.clientHeight * dpr);
    if (c.width !== W || c.height !== H) { c.width = W; c.height = H; }
    const g = c.getContext('2d');
    g.clearRect(0, 0, W, H);
    const p = state.now && state.now.player;
    const peaks = state.peaks || new Array(WAVE_BARS).fill(0.05);
    const frac = p && p.duration_s ? Math.min(1, position() / p.duration_s) : 0;
    const head = Math.floor(frac * WAVE_BARS);
    const grad = g.createLinearGradient(0, 0, W, 0);
    grad.addColorStop(0, cssVar('--needle'));
    grad.addColorStop(0.5, cssVar('--amber'));
    grad.addColorStop(1, '#f6e3b4');
    g.strokeStyle = grad;
    g.lineWidth = 1.4 * dpr;
    g.lineCap = 'round';
    for (const played of [false, true]) {
      g.globalAlpha = played ? 1 : 0.3;
      g.beginPath();
      for (let i = 0; i < WAVE_BARS; i++) {
        if ((i < head) !== played) continue;
        const v = peaks[i];
        const half = ((1 + v * 8) / 20) * H;
        const x = ((1 + (i * 198) / (WAVE_BARS - 1)) / 200) * W;
        g.moveTo(x, H / 2 - half);
        g.lineTo(x, H / 2 + half);
      }
      g.stroke();
    }
  }

  let timer = null;
  /**
   * Moves the needle and the time once a second while something plays and the window is
   * visible. The wave itself stays still: the mini radio is on screen all the time, and an
   * animated wave there cost about a tenth of a core.
   */
  function syncAnimation() {
    const p = state.now && state.now.player;
    const run = p && p.playing && !document.hidden && !state.now.job && !reducedMotion;
    if (run && !timer) timer = setInterval(() => { draw(); setText($('mini-time'), clock(position())); }, TICK_MS);
    if (!run && timer) { clearInterval(timer); timer = null; }
  }

  function render() {
    const now = state.now || {};
    const job = now.job, p = now.player;
    document.body.classList.toggle('is-framed', now.window_mode === 'framed');
    const knob = $('mini-play');
    $('mini-wave').hidden = Boolean(job);
    $('mini-bar').hidden = !job;
    if (job) {
      const pct = Math.round(job.progress);
      setText($('mini-title'), `${job.name}.${job.ext}`);
      $('mini-bar-fill').style.width = `${pct}%`;
      setText($('mini-time'), t('mini.generating', { pct: `${pct} %` }));
      setText($('mini-caption'), `${job.lines_done}/${job.lines_total}`);
    } else if (p) {
      setText($('mini-title'), p.name);
      setText($('mini-time'), clock(position()));
      setText($('mini-caption'), clock(p.duration_s));
    } else {
      setText($('mini-title'), t('mini.idle'));
      setText($('mini-time'), '0:00');
      setText($('mini-caption'), '');
    }
    knob.disabled = !p;
    const playing = Boolean(p && p.playing);
    knob.querySelector('use').setAttribute('href', playing ? '#i-pause' : '#i-play');
    knob.setAttribute('aria-label', t(playing ? 'pl.pause' : 'pl.play'));
    if (p && p.peaks_url !== state.peaksUrl) loadPeaks(p.peaks_url);
    if (!job) draw();
    syncAnimation();
  }

  let polling = false;
  /** Follows the player while the window is on screen; a hidden mini radio costs nothing. */
  async function poll() {
    if (document.hidden) {
      polling = false;
      return;
    }
    polling = true;
    const now = await call('now_playing');
    if (now && !now.error) {
      state.now = now;
      state.at = performance.now();
      render();
    }
    setTimeout(poll, POLL_MS);
  }

  const command = (cmd, value) => call('player_command', cmd, value);

  $('mini-play').addEventListener('click', () => command('toggle'));
  $('mini-expand').addEventListener('click', () => command('expand'));
  $('mini-quit').addEventListener('click', () => {
    if (state.now && state.now.job && !window.confirm(t('mini.quitConfirm'))) return;
    command('quit');
  });
  $('mini').addEventListener('dblclick', ev => { if (!ev.target.closest('button')) command('expand'); });
  document.addEventListener('keydown', ev => {
    if (ev.target.closest && ev.target.closest('button') && ev.key === ' ') return;
    if (ev.key === ' ') { ev.preventDefault(); command('toggle'); }
    if (ev.key === 'ArrowLeft') command('seek', -10);
    if (ev.key === 'ArrowRight') command('seek', 10);
    if (ev.key === 'Escape' || (ev.ctrlKey && ev.key.toLowerCase() === 'm')) { ev.preventDefault(); command('expand'); }
  });
  document.addEventListener('visibilitychange', () => {
    syncAnimation();
    if (!document.hidden && !polling) poll();
  });

  let started = false;
  function start() {
    if (started) return;
    started = true;
    render();
    poll();
  }
  if (window.pywebview && window.pywebview.api && window.pywebview.api.now_playing) start();
  else window.addEventListener('pywebviewready', start);

  window.NotecastMini = { state, render, draw };
})();
