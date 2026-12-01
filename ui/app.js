/* Page interactions: nav, video pickers + drag and drop, sample analysis
   chart/timeline/summary, multi-target primary selection, copy button. */
(() => {
  'use strict';

  const $ = (s, el = document) => el.querySelector(s);
  const $$ = (s, el = document) => Array.from(el.querySelectorAll(s));

  // ---------- nav ----------
  const nav = $('#nav');
  const onScroll = () => nav.classList.toggle('scrolled',
    window.scrollY > 24 || !document.body.classList.contains('locked'));
  window.addEventListener('scroll', onScroll, { passive: true });
  onScroll();

  const menuBtn = $('[data-menu]');
  menuBtn.addEventListener('click', () => {
    const open = nav.classList.toggle('open');
    menuBtn.setAttribute('aria-expanded', String(open));
  });
  $$('.mobile-menu a').forEach(a => a.addEventListener('click', () => {
    nav.classList.remove('open');
    menuBtn.setAttribute('aria-expanded', 'false');
  }));

  // ---------- video selection ----------
  // workspace.js runs the real tracker on a chosen video (needs `python serve.py`)
  const session = window.trackerSession || null;
  const sessionOn = () => !!(session && session.active);
  const forms = $$('[data-capture]');
  let chosen = null;

  const fmtSize = (b) => b > 1e9 ? (b / 1e9).toFixed(1) + ' GB'
    : b > 1e6 ? (b / 1e6).toFixed(1) + ' MB' : Math.max(1, Math.round(b / 1e3)) + ' KB';

  function setNote(form, html) {
    const note = form.nextElementSibling;
    if (note && note.classList.contains('capture-note')) note.innerHTML = html;
  }

  function setFile(file) {
    if (!file) return;
    const isVideo = /^video\//.test(file.type) || /\.(mov|mp4|m4v|avi|mkv)$/i.test(file.name);
    if (!isVideo) {
      forms.forEach(f => setNote(f, `Couldn’t open <strong>${escapeHtml(file.name)}</strong>. Choose an MP4, MOV, AVI or MKV file.`));
      return;
    }
    chosen = file;
    forms.forEach(f => {
      f.classList.add('ready');
      $('.capture-btn', f).hidden = false;
      const box = $('.capture-input', f);
      box.classList.add('has-file');
      $('.capture-text', box).textContent = file.name;
      setNote(f, fmtSize(file.size));
    });
    $$('[data-file-name]').forEach(el => (el.textContent = file.name));
    if (session && !document.body.classList.contains('locked')) {
      startTracking();
      loadedFile = file;
      session.load(file);
    }
  }

  function escapeHtml(s) {
    return s.replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
  }

  // ---------- Start tracking: unlock the page and zoom into the laptop ----------
  const reduceMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  let flight = null;

  if ('scrollRestoration' in history) history.scrollRestoration = 'manual';
  if (location.hash) history.replaceState(null, '', location.pathname + location.search);
  window.scrollTo(0, 0);

  function animateScrollTo(y, ms) {
    const root = document.documentElement;
    const y0 = window.scrollY, d = y - y0, t0 = performance.now();
    root.style.scrollBehavior = 'auto';
    const cancel = () => { flight = null; };
    window.addEventListener('wheel', cancel, { once: true, passive: true });
    window.addEventListener('touchstart', cancel, { once: true, passive: true });
    const id = {};
    flight = id;
    function tick(now) {
      if (flight !== id) { root.style.scrollBehavior = ''; return; }
      const t = Math.min(1, (now - t0) / ms);
      const e = 0.5 - Math.cos(Math.PI * t) / 2;
      window.scrollTo(0, y0 + d * e);
      if (t < 1) requestAnimationFrame(tick);
      else { flight = null; root.style.scrollBehavior = ''; }
    }
    requestAnimationFrame(tick);
  }

  const zoomStage = window.trackerStage;
  let loadedFile = null;   // the file the workspace session already has

  // Zoom into the laptop. Only Start tracking (or opening a file from the
  // workspace) does this; scrolling never zooms.
  function startTracking() {
    const wasLocked = document.body.classList.contains('locked');
    if (window.scrollY > 0) animateScrollTo(0, 500);
    document.body.classList.remove('locked');
    onScroll();
    if (wasLocked && zoomStage) zoomStage.zoomTo(1, reduceMotion ? 0 : 2400);
  }

  // Zoom back out to the home page (brand link, footer brand, Q key).
  async function goHome() {
    if (document.body.classList.contains('locked') || !zoomStage || zoomStage.isAnimating()) return;
    if (session && session.active) session.pause();
    if (window.scrollY > 0) {
      animateScrollTo(0, 500);
      await new Promise(r => setTimeout(r, 520));
    }
    await zoomStage.zoomTo(0, reduceMotion ? 0 : 1800);
    document.body.classList.add('locked');
    window.scrollTo(0, 0);
    onScroll();
  }

  $$('[data-home]').forEach(a => a.addEventListener('click', (e) => {
    e.preventDefault();
    goHome();
  }));
  // "Workspace" links: the workspace is the top of the page now
  $$('a[href="#workspace"]').forEach(a => a.addEventListener('click', (e) => {
    e.preventDefault();
    animateScrollTo(0, 600);
  }));

  forms.forEach(form => {
    const input = $('input[type=file]', form);
    input.addEventListener('change', () => setFile(input.files[0]));
    form.addEventListener('submit', (e) => {
      e.preventDefault();
      if (!chosen) return;   // the button only shows once a video is chosen
      startTracking();
      if (session && chosen !== loadedFile) {
        loadedFile = chosen;
        session.load(chosen);
      }
    });
  });

  const globalFile = $('#global-file');
  globalFile.addEventListener('change', () => setFile(globalFile.files[0]));
  $$('[data-open-video]').forEach(b => b.addEventListener('click', () => globalFile.click()));

  // drag and drop over the hero (and anywhere on the page)
  const hero = $('[data-drop]');
  let dragDepth = 0;
  window.addEventListener('dragenter', (e) => {
    if (!e.dataTransfer || !Array.from(e.dataTransfer.types).includes('Files')) return;
    dragDepth++; hero.classList.add('dragging');
  });
  window.addEventListener('dragleave', () => {
    dragDepth = Math.max(0, dragDepth - 1);
    if (!dragDepth) hero.classList.remove('dragging');
  });
  window.addEventListener('dragover', (e) => e.preventDefault());
  window.addEventListener('drop', (e) => {
    e.preventDefault();
    dragDepth = 0; hero.classList.remove('dragging');
    const f = e.dataTransfer && e.dataTransfer.files[0];
    if (f) setFile(f);
  });

  // ---------- sample run (deterministic) ----------
  function mulberry32(a) {
    return function () {
      a |= 0; a = (a + 0x6D2B79F5) | 0;
      let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }
  const N = 320;
  const conf = [], states = [];
  (function sample() {
    const r = mulberry32(7);
    let c = 0.86, searching = false, lastLost = false;
    for (let i = 0; i < N; i++) {
      let target = 0.86 + (r() - 0.5) * 0.1;
      if (i >= 92 && i < 110) target = 0.6;
      if (i >= 148 && i < 176) target = 0.2;
      if (i >= 176 && i < 184) target = 0.6;
      if (i >= 246 && i < 258) target = 0.55;
      c += (target - c) * 0.32;
      const v = Math.max(0.02, Math.min(0.99, c + (r() - 0.5) * 0.035));
      conf.push(v);
      // mirror TrackerEngine's accept/reject rules
      const accept = searching ? v >= 0.70 : v >= 0.45;
      let s;
      if (accept) { s = v >= 0.70 ? 'T' : 'U'; searching = false; lastLost = false; }
      else { s = lastLost ? 'R' : 'L'; lastLost = true; searching = true; }
      states.push(s);
    }
  })();
  const NAMES = { T: 'TRACKING', U: 'UNCERTAIN', L: 'LOST', R: 'REACQUIRING' };

  function runs() {
    const out = [];
    let start = 0;
    for (let i = 1; i <= N; i++) {
      if (i === N || states[i] !== states[start]) { out.push([states[start], start, i]); start = i; }
    }
    return out;
  }

  function fillTimeline(el) {
    if (!el) return;
    el.innerHTML = runs().map(([s, a, b]) =>
      `<span class="st-${s}" style="flex:${b - a} 0 0" title="Frames ${a + 1}–${b} · ${NAMES[s]}"></span>`).join('');
  }
  fillTimeline($('[data-timeline]'));

  // full chart in the analysis section
  const chart = $('[data-chart]');
  if (chart) {
    const svg = $('svg', chart);
    const X0 = 34, X1 = 600, Y0 = 8, Y1 = 186;
    const x = i => X0 + (i / (N - 1)) * (X1 - X0);
    const y = v => Y0 + (1 - v) * (Y1 - Y0);
    const line = conf.map((v, i) => `${i ? 'L' : 'M'}${x(i).toFixed(1)} ${y(v).toFixed(1)}`).join('');
    const bands = runs().filter(([s]) => s === 'L' || s === 'R')
      .map(([, a, b]) => `<rect x="${x(a)}" y="${Y0}" width="${Math.max(1, x(b - 1) - x(a))}" height="${Y1 - Y0}" fill="#ededf3" fill-opacity=".045"/>`).join('');
    const tick = (v, lbl) => `<text x="0" y="${y(v) + 4}" fill="#c3c3cc" font-size="11" font-family="SF Pro Text, -apple-system, BlinkMacSystemFont, Inter, system-ui, sans-serif">${lbl}</text>`;
    svg.innerHTML = `
      <defs><linearGradient id="aFill" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#ededf3" stop-opacity=".14"/><stop offset="1" stop-color="#ededf3" stop-opacity="0"/></linearGradient></defs>
      ${bands}
      <line x1="${X0}" x2="${X1}" y1="${Y1}" y2="${Y1}" stroke="#ededf3" stroke-opacity=".1"/>
      <line x1="${X0}" x2="${X1}" y1="${y(0.7)}" y2="${y(0.7)}" stroke="#ededf3" stroke-opacity=".45" stroke-dasharray="4 4"/>
      <line x1="${X0}" x2="${X1}" y1="${y(0.45)}" y2="${y(0.45)}" stroke="#ededf3" stroke-opacity=".25" stroke-dasharray="4 4"/>
      ${tick(1, '1.0')}${tick(0.7, '0.70')}${tick(0.45, '0.45')}${tick(0, '0')}
      <path d="${line}L${X1} ${Y1}L${X0} ${Y1}Z" fill="url(#aFill)"/>
      <path d="${line}" fill="none" stroke="#ededf3" stroke-width="1.6" stroke-linejoin="round"/>
      <circle r="4" fill="#171721" stroke="#ededf3" stroke-width="1.6" data-dot style="opacity:0"/>`;

    const cursor = $('.chart-cursor', chart);
    const dot = $('[data-dot]', svg);
    const readout = $('[data-readout]');
    const timeline = $('[data-timeline]');
    let pinned = null;

    function show(i) {
      i = Math.max(0, Math.min(N - 1, i));
      const rect = svg.getBoundingClientRect();
      const px = x(i) / 600 * rect.width;
      cursor.style.left = px + 'px';
      dot.setAttribute('cx', x(i));
      dot.setAttribute('cy', y(conf[i]));
      dot.style.opacity = 1;
      readout.textContent = `Frame ${i + 1} · ${NAMES[states[i]]} · ${conf[i].toFixed(2)}`;
      timeline.setAttribute('aria-valuenow', String(i + 1));
    }
    function idxFrom(clientX, el, x0frac) {
      const r = el.getBoundingClientRect();
      const f = (clientX - r.left) / r.width;
      return Math.round(((f - x0frac) / (1 - x0frac)) * (N - 1));
    }
    const chartX0 = X0 / 600;
    chart.addEventListener('pointermove', e => show(idxFrom(e.clientX, svg, chartX0)));
    chart.addEventListener('pointerleave', () => {
      if (pinned !== null) show(pinned);
      else { dot.style.opacity = 0; readout.textContent = 'Hover the chart or click the timeline'; }
    });
    chart.addEventListener('click', e => { pinned = idxFrom(e.clientX, svg, chartX0); chart.classList.add('pinned'); show(pinned); });

    // timeline spans the plot area only visually under the chart; map its full width to frames
    timeline.addEventListener('click', e => {
      const r = timeline.getBoundingClientRect();
      pinned = Math.round(((e.clientX - r.left) / r.width) * (N - 1));
      chart.classList.add('pinned');
      show(pinned);
    });
    timeline.addEventListener('keydown', e => {
      if (e.key !== 'ArrowLeft' && e.key !== 'ArrowRight') return;
      e.preventDefault();
      pinned = Math.max(0, Math.min(N - 1, (pinned ?? 0) + (e.key === 'ArrowRight' ? 1 : -1) * (e.shiftKey ? 10 : 1)));
      chart.classList.add('pinned');
      show(pinned);
    });
    window.addEventListener('resize', () => { if (pinned !== null) show(pinned); });
    // align the timeline under the plot area
    timeline.style.marginLeft = (X0 / 600 * 100) + '%';
    timeline.style.marginRight = '0';
  }

  // summary from the sample run
  const summary = $('[data-summary]');
  if (summary) {
    const pct = s => Math.round(states.filter(v => v === s).length / N * 100);
    let best = 0, cur = 0, reacq = 0;
    for (let i = 0; i < N; i++) {
      cur = states[i] === 'T' ? cur + 1 : 0;
      best = Math.max(best, cur);
      if (i && states[i] === 'T' && (states[i - 1] === 'R' || states[i - 1] === 'L')) reacq++;
    }
    summary.innerHTML = [
      ['Frames', N],
      ['Tracking', pct('T') + '%'],
      ['Longest lock', best + ' fr'],
      ['Reacquisitions', reacq],
    ].map(([k, v]) => `<div><dt>${k}</dt><dd>${v}</dd></div>`).join('');
  }

  // ---------- multi-target: click to choose the primary ----------
  const scene = $('[data-scene]');
  if (scene) {
    const rows = $$('[data-row]');
    const groups = $$('[data-trk]', scene);
    const setPrimary = (id) => {
      rows.forEach(r => {
        const on = r.dataset.row === id;
        r.classList.toggle('primary', on);
        $('[data-id]', r).textContent = (on ? 'P' : 'D') + r.dataset.row;
      });
      groups.forEach(g => {
        const on = g.dataset.trk === id;
        g.classList.toggle('primary', on);
        const t = $('.lbl', g);
        t.textContent = t.textContent.replace(/^[PD]/, on ? 'P' : 'D');
      });
    };
    rows.forEach(r => r.addEventListener('click', () => setPrimary(r.dataset.row)));
    groups.forEach(g => g.addEventListener('click', () => setPrimary(g.dataset.trk)));

    const heat = $('[data-heat]');
    heat.addEventListener('click', () => {
      const on = !heat.classList.contains('on');
      heat.classList.toggle('on', on);
      heat.setAttribute('aria-checked', String(on));
      scene.classList.toggle('no-heat', !on);
    });
  }

  // ---------- workspace display controls (drive hero.js via window.trackerStage) ----------
  const stage = window.trackerStage;
  if (stage) {
    const S = stage.state;
    const playBtn = $('[data-play]');
    const setPaused = (p) => {
      S.paused = p;
      playBtn.classList.toggle('paused', p);
      playBtn.setAttribute('aria-label', p ? 'Play' : 'Pause');
    };
    playBtn.addEventListener('click', () => (sessionOn() ? session.togglePlay() : setPaused(!S.paused)));
    $('[data-step]').addEventListener('click', () => {
      if (sessionOn()) session.step(1);
      else { setPaused(true); stage.step(); }
    });
    $('[data-restart]').addEventListener('click', () => (sessionOn() ? session.restart() : stage.restart()));

    $$('[data-speed]').forEach(b => b.addEventListener('click', () => {
      S.speed = parseFloat(b.dataset.speed);
      $$('[data-speed]').forEach(x => x.classList.toggle('on', x === b));
    }));
    $$('[data-matcher]').forEach(b => b.addEventListener('click', () => {
      if (sessionOn()) { session.setMatcher(b.dataset.matcher); return; }  // session owns the buttons
      S.matcher = b.dataset.matcher;
      $$('[data-matcher]').forEach(x => {
        x.classList.toggle('on', x === b);
        x.setAttribute('aria-checked', String(x === b));
      });
      stage.redraw();
    }));
    // Overlays dropdown (top bar)
    const ovTrigger = $('[data-ov-trigger]'), ovPop = $('[data-ov-pop]'), ovCount = $('[data-ov-count]');
    const updateOvCount = () => {
      const all = $$('[data-ov]');
      if (ovCount) ovCount.textContent = `${all.filter(b => b.classList.contains('on')).length}/${all.length}`;
    };
    const setOvOpen = open => {
      if (!ovPop) return;
      ovPop.hidden = !open;
      ovTrigger.setAttribute('aria-expanded', String(open));
    };
    if (ovTrigger) {
      ovTrigger.addEventListener('click', e => { e.stopPropagation(); setOvOpen(ovPop.hidden); });
      document.addEventListener('pointerdown', e => {
        if (!ovPop.hidden && !e.target.closest('[data-ov-menu]')) setOvOpen(false);
      });
      document.addEventListener('keydown', e => {
        if (e.key === 'Escape' && !ovPop.hidden) { setOvOpen(false); ovTrigger.focus({ preventScroll: true }); }
      }, true);
    }
    $$('[data-ov]').forEach(b => b.addEventListener('click', () => {
      const on = !b.classList.contains('on');
      b.classList.toggle('on', on);
      b.setAttribute('aria-checked', String(on));
      S.overlays[b.dataset.ov] = on;
      updateOvCount();
      stage.redraw();
      if (sessionOn()) session.redraw();
    }));
    updateOvCount();
    $('[data-tracks]').addEventListener('click', (e) => {
      const row = e.target.closest('[data-pick]');
      if (!row) return;
      if (sessionOn()) session.focus(Number(row.dataset.pick));
      else stage.setPrimary(Number(row.dataset.pick));
    });
    const exportBtn = $('[data-export]');
    exportBtn.addEventListener('click', () => {
      if (sessionOn()) { session.exportVideo(); return; }
      exportBtn.textContent = 'Open a video first';
      setTimeout(() => (exportBtn.textContent = 'Export'), 1800);
    });

    document.addEventListener('keydown', (e) => {
      if (!stage.isLive() || e.metaKey || e.ctrlKey || e.altKey) return;
      if (/^(INPUT|TEXTAREA|SELECT)$/.test(document.activeElement.tagName)) return;
      if (sessionOn() && session.handleKey(e)) { e.preventDefault(); return; }
      if (sessionOn() && (e.key === ' ' || e.key === 'ArrowRight')) return;
      if (e.key === ' ') { e.preventDefault(); setPaused(!S.paused); }
      else if (e.key === 'ArrowRight') { e.preventDefault(); setPaused(true); stage.step(); }
      else if (e.key === 'q' || e.key === 'Q') { goHome(); }
    });
  }

  // ---------- copy ----------
  const copyBtn = $('[data-copy]');
  if (copyBtn) copyBtn.addEventListener('click', async () => {
    const text = $('[data-code]').innerText;
    try { await navigator.clipboard.writeText(text); copyBtn.textContent = 'Copied'; }
    catch { copyBtn.textContent = 'Select to copy'; }
    setTimeout(() => (copyBtn.textContent = 'Copy'), 1600);
  });

  // ---------- reveal on scroll ----------
  const reveals = $$('.reveal');
  if ('IntersectionObserver' in window) {
    const io = new IntersectionObserver(entries => entries.forEach(e => {
      if (e.isIntersecting) { e.target.classList.add('in'); io.unobserve(e.target); }
    }), { rootMargin: '0px 0px -8% 0px' });
    reveals.forEach(el => io.observe(el));
  } else {
    reveals.forEach(el => el.classList.add('in'));
  }
})();
