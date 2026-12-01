/* Real-video workspace session.

   Open a video -> it uploads to the local server (python serve.py) -> choose
   Single target or Multi target -> drag one box (single) or several (multi) on the
   first frame -> Run tracking. The server runs the real engine and streams one
   event per frame; this file plays them back on the workspace display with the
   overlays, side panel, confidence chart, status timeline and MP4 export.

   While no video is loaded, hero.js keeps drawing its simulated feed. Once a
   session starts it sets trackerStage.state.external so the simulation stops
   drawing the workspace. app.js routes the shared controls here while
   trackerSession.active is true. */
(() => {
  'use strict';

  const $ = (s, el = document) => el.querySelector(s);
  const $$ = (s, el = document) => Array.from(el.querySelectorAll(s));
  const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
  const FONT = '"SF Pro Text", -apple-system, BlinkMacSystemFont, "Inter", system-ui, sans-serif';
  const SHADE = { TRACKING: '#ededf3', UNCERTAIN: '#8b8b99', LOST: '#3b3b4d', REACQUIRING: '#70707d' };
  const MAX_BOXES = 12;  // matches the multi-target tracker's track limit
  const DENSE_ROWS = 7;  // more rows than this -> tighter list rows so every track fits

  const stage = window.trackerStage || null;
  const app = $('#app');
  const videoBox = $('.app-video');
  const feed = $('#feed');
  const chartC = $('#conf-chart');
  const stripC = $('#state-strip');
  if (!app || !feed) return;

  const el = {
    choice: $('[data-choice]'), meta: $('[data-video-meta]'),
    setupBar: $('[data-setupbar]'), setupMode: $('[data-setup-mode]'), hint: $('[data-setup-hint]'),
    clear: $('[data-clear]'), run: $('[data-run]'), changeMode: $('[data-change-mode]'),
    progress: $('[data-progress]'), progressText: $('[data-progress-text]'), progressBar: $('[data-progress-bar]'),
    msg: $('[data-feed-msg]'),
    live: $('[data-live]'), liveText: $('[data-live-text]'), feedTarget: $('[data-feed-target]'),
    frame: $('[data-frame]'), modes: $('[data-modes]'),
    badge: $('[data-badge]'), focusLabel: $('[data-focus-label]'), conf: $('[data-conf]'),
    lost: $('[data-lost]'), ntracks: $('[data-ntracks]'), reacq: $('[data-reacq]'), box: $('[data-box]'),
    list: $('[data-tracks]'), listTitle: $('[data-list-title]'), listHint: $('[data-list-hint]'),
    chartTitle: $('[data-chart-title]'), exportBtn: $('[data-export]'), play: $('[data-play]'),
  };

  // ---------- session state ----------
  const S = {
    active: false,
    phase: 'idle',          // idle | uploading | choose | draw | running | done
    video: null,            // {id, name, width, height, fps, frames}
    firstImg: null,
    mode: 'single',
    matcher: 'mosse',
    boxes: [],              // [{x, y, w, h}] in video pixels; first is the primary
    drag: null,
    run: null,              // {id, mode, matcher}
    es: null,
    frames: [],             // [{ev, img, ready}]
    readyUpTo: 0,           // frames[0 .. readyUpTo-1] are decoded
    clock: 0,               // playback position in seconds of video time
    buffering: false,       // waiting for tracking to get far enough ahead
    procStart: 0,           // wall time (ms) the first tracked frame arrived
    shown: -1, paused: false,
    done: false, summary: null, error: null,
    focus: 0,               // track id shown in the side panel
    dirty: true, xhr: null, last: 0,
  };
  const overlays = () => (stage ? stage.state.overlays : { box: true, center: true, labels: true, pred: true, search: true });
  const speed = () => (stage ? stage.state.speed : 1);

  // ---------- small helpers ----------
  function escapeHtml(s) {
    return String(s).replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
  }
  function prep(c) {
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    const W = Math.max(1, c.offsetWidth), H = Math.max(1, c.offsetHeight);
    if (c.width !== Math.round(W * dpr) || c.height !== Math.round(H * dpr)) {
      c.width = Math.round(W * dpr); c.height = Math.round(H * dpr);
    }
    const g = c.getContext('2d');
    g.setTransform(dpr, 0, 0, dpr, 0, 0);
    return { g, W, H };
  }
  function fit(W, H) {
    const v = S.video;
    const s = Math.min(W / v.width, H / v.height);
    return { s, ox: (W - v.width * s) / 2, oy: (H - v.height * s) / 2 };
  }
  function toVideo(e) {
    const r = feed.getBoundingClientRect();
    const W = feed.offsetWidth, H = feed.offsetHeight;
    const f = fit(W, H);
    const px = (e.clientX - r.left) / r.width * W, py = (e.clientY - r.top) / r.height * H;
    return { x: clamp((px - f.ox) / f.s, 0, S.video.width), y: clamp((py - f.oy) / f.s, 0, S.video.height) };
  }
  function loadImage(src) {
    return new Promise((res, rej) => {
      const im = new Image();
      im.onload = () => res(im);
      im.onerror = () => rej(new Error('could not load ' + src));
      im.src = src;
    });
  }
  const pad = n => String(Math.max(0, n)).padStart(6, '0');
  const fmtBox = b => [b.x, b.y, b.w, b.h].map(v => Math.round(v)).join(',');

  // ---------- canvas drawing (matches hero.js) ----------
  function strokeTwice(g, lw, color, path) {
    g.lineWidth = lw + 2; g.strokeStyle = 'rgba(12,12,20,0.45)'; path(); g.stroke();
    g.lineWidth = lw; g.strokeStyle = color; path(); g.stroke();
  }
  function dashedRect(g, x, y, w, h, dash, color) {
    g.setLineDash(dash);
    strokeTwice(g, 1, color, () => { g.beginPath(); g.rect(Math.round(x) + 0.5, Math.round(y) + 0.5, Math.round(w), Math.round(h)); });
    g.setLineDash([]);
  }
  function brackets(g, x, y, w, h, alpha, lw) {
    const len = Math.max(5, Math.min(w, h) * 0.3);
    x = Math.round(x) + 0.5; y = Math.round(y) + 0.5; w = Math.round(w); h = Math.round(h);
    strokeTwice(g, lw, `rgba(237,237,243,${alpha})`, () => {
      g.beginPath();
      g.moveTo(x, y + len); g.lineTo(x, y); g.lineTo(x + len, y);
      g.moveTo(x + w - len, y); g.lineTo(x + w, y); g.lineTo(x + w, y + len);
      g.moveTo(x + w, y + h - len); g.lineTo(x + w, y + h); g.lineTo(x + w - len, y + h);
      g.moveTo(x + len, y + h); g.lineTo(x, y + h); g.lineTo(x, y + h - len);
    });
    g.lineWidth = 1; g.strokeStyle = `rgba(237,237,243,${alpha * 0.35})`; g.strokeRect(x, y, w, h);
  }
  const LABEL_H = 19, LABEL_TOP = 44;  // labels stay below the feed tags
  function labelSize(g, text) {
    g.font = `480 10.5px ${FONT}`;
    return { w: g.measureText(text).width + 16, h: LABEL_H };
  }
  function drawLabel(g, r, text, strong) {
    g.font = `480 10.5px ${FONT}`;
    g.beginPath();
    g.roundRect ? g.roundRect(r.x, r.y, r.w, r.h, r.h / 2) : g.rect(r.x, r.y, r.w, r.h);
    g.fillStyle = 'rgba(14,14,22,0.78)'; g.fill();
    g.lineWidth = 1; g.strokeStyle = `rgba(237,237,243,${strong ? 0.6 : 0.24})`; g.stroke();
    g.fillStyle = strong ? '#ededf3' : 'rgba(237,237,243,0.85)';
    g.textBaseline = 'middle';
    g.fillText(text, r.x + 8, r.y + r.h / 2 + 0.5);
  }
  function label(g, x, y, text, strong, W, H) {  // single label, bottom edge at y
    const { w, h } = labelSize(g, text);
    drawLabel(g, { x: clamp(x, 8, W - w - 8), y: clamp(y, LABEL_TOP + h, H - 12) - h, w, h }, text, strong);
  }
  const overlap = (a, b) => a.x < b.x + b.w && b.x < a.x + a.w && a.y < b.y + b.h && b.y < a.y + a.h;
  // Place every label where it covers no other box and no other label: above the
  // box, below it, or beside it; when crowded, fall back to the short id. Items are
  // in priority order (the focused track first gets the best spot).
  function placeLabels(g, items, W, H) {
    const placed = [];
    const fits = r => !placed.some(p => overlap(p, r));
    for (const it of items) {
      let chosen = null;
      for (const text of it.short && it.short !== it.text ? [it.text, it.short] : [it.text]) {
        const { w, h } = labelSize(g, text);
        const b = it.box;
        const spots = [
          [b.x, b.y - 6 - h], [b.x, b.y + b.h + 6], [b.x + b.w - w, b.y - 6 - h],
          [b.x + b.w + 6, b.y], [b.x - w - 6, b.y],
        ];
        for (const [sx, sy] of spots) {
          const r = { x: clamp(sx, 8, W - w - 8), y: clamp(sy, LABEL_TOP, H - 12 - h), w, h };
          if (fits(r) && !items.some(o => o !== it && overlap(o.box, r))) { chosen = { r, text }; break; }
        }
        if (chosen) break;
      }
      if (!chosen) {
        const text = it.short || it.text, { w, h } = labelSize(g, text);
        chosen = { r: { x: clamp(it.box.x, 8, W - w - 8), y: clamp(it.box.y - 6 - h, LABEL_TOP, H - 12 - h), w, h }, text };
      }
      placed.push(chosen.r);
      drawLabel(g, chosen.r, chosen.text, it.strong);
    }
  }
  function dot(g, cx, cy, strong, dim) {
    g.fillStyle = 'rgba(12,12,20,0.45)';
    g.beginPath(); g.arc(cx, cy, strong ? 4 : 3.2, 0, Math.PI * 2); g.fill();
    g.fillStyle = dim ? 'rgba(237,237,243,0.55)' : '#ededf3';
    g.beginPath(); g.arc(cx, cy, strong ? 2.6 : 2, 0, Math.PI * 2); g.fill();
  }

  function currentImage() {
    if (S.phase === 'running' || S.phase === 'done') {
      for (let i = Math.min(S.shown, S.frames.length - 1); i >= 0; i--) {
        if (S.frames[i].ready && S.frames[i].img) return S.frames[i].img;
      }
    }
    return S.firstImg;
  }

  function render() {
    if (!S.active) return;
    const { g, W, H } = prep(feed);
    g.fillStyle = '#0e0f17';
    g.fillRect(0, 0, W, H);
    if (!S.video) return;
    const f = fit(W, H);
    const img = currentImage();
    if (img) g.drawImage(img, f.ox, f.oy, S.video.width * f.s, S.video.height * f.s);
    const R = b => ({ x: f.ox + b[0] * f.s, y: f.oy + b[1] * f.s, w: b[2] * f.s, h: b[3] * f.s });
    const compact = W < 560;

    if (S.phase === 'choose' || S.phase === 'draw' || S.phase === 'uploading') {
      const items = S.boxes.map((b, i) => {
        const r = R([b.x, b.y, b.w, b.h]);
        brackets(g, r.x, r.y, r.w, r.h, i === 0 ? 1 : 0.8, i === 0 ? 1.7 : 1.3);
        dot(g, r.x + r.w / 2, r.y + r.h / 2, i === 0, false);
        const id = S.mode === 'single' ? 'TARGET' : (i === 0 ? 'P0' : 'T' + i);
        return { box: r, text: S.mode === 'single' ? id : (i === 0 ? 'P0 · PRIMARY' : id), short: id, strong: i === 0 };
      });
      placeLabels(g, items, W, H);
      if (S.drag) {
        const d = S.drag;
        const x = Math.min(d.x0, d.x1), y = Math.min(d.y0, d.y1);
        const r = R([x, y, Math.abs(d.x1 - d.x0), Math.abs(d.y1 - d.y0)]);
        dashedRect(g, r.x, r.y, r.w, r.h, [4, 3], 'rgba(237,237,243,0.95)');
        label(g, r.x, r.y - 6, `${Math.round(Math.abs(d.x1 - d.x0))} × ${Math.round(Math.abs(d.y1 - d.y0))}`, true, W, H);
      }
    } else if (S.shown >= 0 && S.frames[S.shown]) {
      const ev = S.frames[S.shown].ev, ov = overlays();
      const searching = ev.status === 'LOST' || ev.status === 'REACQUIRING';
      if (ov.search && ev.search) { const r = R(ev.search); dashedRect(g, r.x, r.y, r.w, r.h, [3, 5], searching ? 'rgba(237,237,243,0.6)' : 'rgba(237,237,243,0.3)'); }
      if (ov.pred && ev.pred) { const r = R(ev.pred); dashedRect(g, r.x, r.y, r.w, r.h, [4, 3], 'rgba(237,237,243,0.45)'); }
      const focusId = focusedTrack(ev)?.id;
      // draw the focused track last (on top); label it first (best spot)
      const order = ev.tracks.slice().sort((a, b) => (a.id === focusId) - (b.id === focusId));
      const brief = compact || ev.tracks.length > 3;   // many tracks: id + confidence only
      const items = [];
      for (const t of order) {
        const r = R(t.box), strong = t.id === focusId;
        const lost = t.status === 'LOST' || t.status === 'REACQUIRING';
        if (ov.box) {
          if (t.status === 'TRACKING') brackets(g, r.x, r.y, r.w, r.h, strong ? 1 : 0.85, strong ? 1.7 : 1.3);
          else if (t.status === 'UNCERTAIN') brackets(g, r.x, r.y, r.w, r.h, 0.65, 1.2);
          else brackets(g, r.x, r.y, r.w, r.h, 0.5, 1);
        }
        if (ov.center) dot(g, r.x + r.w / 2, r.y + r.h / 2, strong, lost);
        const text = brief ? `${t.label} ${lost ? t.status : t.conf.toFixed(2)}` : `${t.label} · ${t.status} · ${t.conf.toFixed(2)}`;
        items.unshift({ box: r, text, short: t.label, strong });
      }
      if (ov.labels !== false) placeLabels(g, items, W, H);
    }

    // frame counter, bottom right (as in the simulated feed)
    g.font = `480 11px ${FONT}`;
    g.fillStyle = 'rgba(237,237,243,0.8)';
    g.textBaseline = 'alphabetic';
    const fr = 'FRAME ' + pad(S.phase === 'running' || S.phase === 'done' ? S.shown : 0);
    g.fillText(fr, W - g.measureText(fr).width - 14, H - 14);
  }

  // ---------- chart + status timeline (whole clip, with a playhead) ----------
  function chartTotal() {
    return Math.max(S.frames.length, (S.video && S.video.frames) || 0, 2);
  }
  function drawChart() {
    if (!S.active || !chartC || !stripC) return;
    const { g, W: w, H: h } = prep(chartC);
    g.clearRect(0, 0, w, h);
    const y = v => 4 + (1 - v) * (h - 8);
    g.setLineDash([4, 4]); g.lineWidth = 1;
    g.strokeStyle = 'rgba(237,237,243,0.4)';
    g.beginPath(); g.moveTo(0, Math.round(y(0.7)) + 0.5); g.lineTo(w, Math.round(y(0.7)) + 0.5); g.stroke();
    g.strokeStyle = 'rgba(237,237,243,0.22)';
    g.beginPath(); g.moveTo(0, Math.round(y(0.45)) + 0.5); g.lineTo(w, Math.round(y(0.45)) + 0.5); g.stroke();
    g.setLineDash([]);

    const { g: s, W: sw, H: sh } = prep(stripC);
    s.clearRect(0, 0, sw, sh);
    const n = S.frames.length;
    if (n < 2) return;
    const total = chartTotal();
    const x = i => i / (total - 1) * w;
    const conf = i => S.frames[i].ev.conf;
    const shown = clamp(S.shown, 0, n - 1);

    const path = (a, b) => { g.beginPath(); for (let i = a; i <= b; i++) (i === a ? g.moveTo(x(i), y(conf(i))) : g.lineTo(x(i), y(conf(i)))); };
    const grad = g.createLinearGradient(0, 0, 0, h);
    grad.addColorStop(0, 'rgba(237,237,243,0.16)'); grad.addColorStop(1, 'rgba(237,237,243,0)');
    path(0, shown); g.lineTo(x(shown), h); g.lineTo(0, h); g.closePath(); g.fillStyle = grad; g.fill();
    path(0, n - 1); g.strokeStyle = 'rgba(237,237,243,0.3)'; g.lineWidth = 1.2; g.lineJoin = 'round'; g.stroke();
    path(0, shown); g.strokeStyle = '#ededf3'; g.lineWidth = 1.6; g.stroke();
    g.strokeStyle = 'rgba(237,237,243,0.5)'; g.lineWidth = 1;
    g.beginPath(); g.moveTo(Math.round(x(shown)) + 0.5, 0); g.lineTo(Math.round(x(shown)) + 0.5, h); g.stroke();
    g.fillStyle = '#171721'; g.strokeStyle = '#ededf3'; g.lineWidth = 1.6;
    g.beginPath(); g.arc(x(shown), y(conf(shown)), 3.5, 0, Math.PI * 2); g.fill(); g.stroke();

    const bw = sw / total;
    for (let i = 0; i < n; i++) {
      const st = S.frames[i].ev.status;
      s.fillStyle = SHADE[st] || '#3b3b4d';
      s.fillRect(i * bw, 0, bw + 0.6, sh);
      if (st === 'REACQUIRING' && i % 2) { s.fillStyle = '#2c2c3a'; s.fillRect(i * bw, 0, bw * 0.5, sh); }
    }
    s.fillStyle = '#5266eb';
    s.fillRect(Math.round(shown * bw) - 1, 0, 2, sh);
  }

  // ---------- side panel ----------
  const rows = new Map();  // track id -> row element
  let listMode = '';

  function focusedTrack(ev) {
    return ev.tracks.find(t => t.id === S.focus) || ev.tracks.find(t => t.primary) || ev.tracks[0] || null;
  }

  function setBadge(text, state) { el.badge.textContent = text; el.badge.dataset.state = state; }
  function setListHint(html) {  // only touch the DOM when it changes, so clicks aren't lost
    if (el.listHint.dataset.v === html) return;
    el.listHint.dataset.v = html;
    el.listHint.innerHTML = html;
  }

  function updatePanel() {
    if (!S.active) return;
    const setup = S.phase === 'uploading' || S.phase === 'choose' || S.phase === 'draw';
    el.frame.textContent = 'Frame ' + pad(setup ? 0 : S.shown);
    if (setup) {
      setBadge(S.phase === 'uploading' ? 'LOADING' : 'SETUP', 'UNCERTAIN');
      el.focusLabel.textContent = S.mode === 'multi' ? 'Multi target' : 'Single target';
      el.conf.textContent = '—';
      el.lost.textContent = '—';
      el.ntracks.textContent = String(S.boxes.length);
      el.reacq.textContent = '—';
      el.box.textContent = S.boxes.length ? fmtBox(S.boxes[S.boxes.length - 1]) : '—';
      el.feedTarget.textContent = S.mode === 'multi' ? 'Multi target' : 'Single target';
      renderTargets();
      return;
    }
    const fr = S.frames[S.shown];
    if (!fr) return;
    const ev = fr.ev, t = focusedTrack(ev);
    if (t) {
      setBadge(t.status, t.status);
      el.focusLabel.textContent = t.primary ? t.label + ' · primary' : t.label;
      el.conf.textContent = t.conf.toFixed(2);
      el.lost.textContent = t.primary ? String(ev.lost) : '—';
      el.box.textContent = fmtBox({ x: t.box[0], y: t.box[1], w: t.box[2], h: t.box[3] });
      el.feedTarget.textContent = `${t.label} · ${t.status}`;
    }
    el.ntracks.textContent = String(ev.tracks.length);
    el.reacq.textContent = String(ev.reacq);
    renderTracks(ev);
  }

  function renderTargets() {
    if (listMode !== 'targets') {
      listMode = 'targets'; rows.clear();
      el.listTitle.textContent = 'Targets';
    }
    setListHint(S.mode === 'multi' ? `First box is the primary · up to ${MAX_BOXES}` : 'One box');
    el.list.classList.toggle('dense', S.boxes.length > DENSE_ROWS);
    if (!S.boxes.length) {
      el.list.innerHTML = `<p class="tracks-empty">${S.phase === 'draw'
        ? (S.mode === 'multi' ? 'Drag a box around each object on the video.' : 'Drag a box around the target on the video.')
        : 'Choose single or multi target to start.'}</p>`;
      return;
    }
    el.list.innerHTML = S.boxes.map((b, i) => {
      const id = S.mode === 'single' ? 'P0' : (i === 0 ? 'P0' : 'T' + i);
      return `<div class="target-row${i === 0 ? ' primary' : ''}">
        <span class="track-id">${id}</span>
        <span class="track-meta"><small>${i === 0 ? 'PRIMARY · ' : ''}${fmtBox(b)}</small></span>
        <button class="target-remove" type="button" data-remove="${i}" aria-label="Remove box ${id}">
          <svg viewBox="0 0 10 10"><path d="M2 2l6 6M8 2l-6 6" stroke="currentColor" stroke-width="1.4"/></svg>
        </button></div>`;
    }).join('');
  }

  function renderTracks(ev) {
    if (listMode !== 'tracks') {
      listMode = 'tracks'; rows.clear(); el.list.innerHTML = '';
      el.listTitle.textContent = 'Tracks';
    }
    setListHint(`<button type="button" class="text-link" data-edit>${S.done ? 'New run' : 'Edit boxes'}</button>`);
    el.list.classList.toggle('dense', ev.tracks.length > DENSE_ROWS);
    const focusId = focusedTrack(ev)?.id;
    const seen = new Set();
    for (const t of ev.tracks) {
      seen.add(t.id);
      let row = rows.get(t.id);
      if (!row) {
        row = document.createElement('button');
        row.type = 'button';
        row.className = 'track-row';
        row.dataset.pick = String(t.id);
        row.innerHTML = '<span class="track-id"></span><span class="track-meta"><small></small><span class="bar"><i></i></span></span><span class="track-conf"></span>';
        el.list.appendChild(row);
        rows.set(t.id, row);
      }
      row.classList.toggle('primary', t.id === focusId);
      row.children[0].textContent = t.label;
      row.querySelector('small').textContent = t.status;
      row.querySelector('.bar i').style.width = Math.round(t.conf * 100) + '%';
      row.children[2].textContent = t.conf.toFixed(2);
    }
    for (const [id, row] of rows) if (!seen.has(id)) { row.remove(); rows.delete(id); }

    let sum = $('.run-summary', el.list);
    if (S.done && S.summary && S.summary.frames) {
      if (!sum) { sum = document.createElement('dl'); sum.className = 'run-summary'; el.list.appendChild(sum); }
      const m = S.summary, st = m.states || {};
      const pct = k => Math.round(100 * (st[k] || 0) / m.frames) + '%';
      sum.innerHTML = [
        ['Frames', m.frames], ['Tracking', pct('TRACKING')],
        ['Mean FPS', Math.round(m.fps_mean)], ['Reacquired', m.reacquisitions],
        ['Longest lock', m.longest_streak + ' fr'], ['Mean conf', m.conf_mean.toFixed(2)],
      ].map(([k, v]) => `<div><dt>${k}</dt><dd>${v}</dd></div>`).join('');
      el.list.appendChild(sum);  // keep it below the rows
    } else if (sum) sum.remove();
  }

  // ---------- UI state ----------
  function setLive(text, blinking) {
    el.liveText.textContent = text;
    el.live.classList.toggle('idle', !blinking);
  }
  function setProgress(text, frac) {
    el.progress.hidden = false;
    el.progressText.textContent = text;
    el.progressBar.style.width = Math.round(clamp(frac, 0, 1) * 100) + '%';
  }
  function hideProgress() { el.progress.hidden = true; }
  function setExport(text, enabled) {
    el.exportBtn.textContent = text;
    el.exportBtn.disabled = !enabled;
  }
  function showMsg(html) {
    el.msg.innerHTML = html || '';
    el.msg.hidden = !html;
  }
  function setPaused(p) {
    S.paused = p;
    el.play.classList.toggle('paused', p);
    el.play.setAttribute('aria-label', p ? 'Play' : 'Pause');
  }

  function syncModeUI() {
    $$('[data-mode]').forEach(b => {
      const on = b.dataset.mode === S.mode;
      b.classList.toggle('on', on);
      b.setAttribute('aria-checked', String(on));
    });
    if (S.mode === 'multi') S.matcher = 'mosse';
    $$('[data-matcher]').forEach(b => {
      const name = b.dataset.matcher.toLowerCase();
      const on = name === S.matcher;
      b.classList.toggle('on', on);
      b.setAttribute('aria-checked', String(on));
      b.disabled = S.mode === 'multi' && name !== 'mosse';
      b.title = b.disabled ? 'Multi-target mode uses MOSSE' : '';
    });
    // prediction and search region are single-target overlays
    $$('[data-ov]').forEach(b => {
      if (b.dataset.ov === 'pred' || b.dataset.ov === 'search') {
        b.closest('.toggle').classList.toggle('is-off', S.mode === 'multi');
      }
    });
    const note = $('[data-ov-note]');
    if (note) note.hidden = S.mode !== 'multi';
    el.setupMode.textContent = S.mode === 'multi' ? 'Multi target' : 'Single target';
    el.chartTitle.textContent = S.mode === 'multi' ? 'Confidence · primary target (P0)' : 'Confidence · target';
  }

  function updateHint() {
    const n = S.boxes.length;
    if (S.mode === 'single') {
      el.hint.textContent = n ? 'Drag again to replace the box · Enter to run' : 'Drag a box around the target';
    } else {
      el.hint.textContent = n === 0 ? 'Drag a box around each object · the first is the primary'
        : n >= MAX_BOXES ? `${n} boxes · that's the maximum` : `${n} box${n > 1 ? 'es' : ''} · drag to add another`;
    }
    el.run.disabled = n === 0;
    el.clear.disabled = n === 0;
  }

  function enterPhase(phase) {
    S.phase = phase;
    const setup = phase === 'choose' || phase === 'draw';
    el.choice.hidden = phase !== 'choose';
    el.setupBar.hidden = phase !== 'draw';
    videoBox.classList.toggle('drawing', phase === 'draw');
    if (phase === 'uploading') setLive('LOADING', true);
    else if (setup) setLive('SETUP', false);
    else if (phase === 'running' || phase === 'done') setBuffering(S.buffering);
    else S.buffering = false;
    if (setup) { setExport('Export', false); updateHint(); }
    if (phase === 'choose') {
      const v = S.video;
      el.meta.textContent = `${v.name} · ${v.width}×${v.height} · ${Math.round(v.fps)} fps${v.frames ? ' · ' + v.frames + ' frames' : ''}`;
      requestAnimationFrame(() => $('[data-choose="' + S.mode + '"]')?.focus({ preventScroll: true }));
    }
    syncModeUI();
    S.dirty = true;
    updatePanel();
  }

  function activate() {
    if (S.active) return;
    S.active = true;
    if (stage) stage.state.external = true;
    app.classList.add('session');
    el.modes.hidden = false;
    setPaused(false);
    requestAnimationFrame(tick);
  }

  // ---------- backend ----------
  async function backendOk() {
    try {
      const ctl = new AbortController();
      const t = setTimeout(() => ctl.abort(), 2500);
      const r = await fetch('/api/health', { cache: 'no-store', signal: ctl.signal });
      clearTimeout(t);
      return r.ok && (await r.json()).ok === true;
    } catch { return false; }
  }

  function offlineHelp(file) {
    const html = `<strong>${escapeHtml(file.name)}</strong> is ready, but the tracker server isn't running. In a terminal, from the project folder, run <code>python serve.py</code> and open <code>http://127.0.0.1:8765</code>.`;
    $$('.capture-note').forEach(n => (n.innerHTML = html));
    showMsg(`<div><p><b>The tracker server isn't running.</b></p>
      <p>To track your own video, start it from the project folder and reload this page:</p>
      <p><code>python serve.py</code></p>
      <button type="button" class="btn btn-quiet btn-sm" data-msg-close>Keep watching the demo</button></div>`);
  }

  function upload(file, onProgress) {
    return new Promise((resolve, reject) => {
      const xhr = new XMLHttpRequest();
      S.xhr = xhr;
      xhr.open('POST', '/api/upload');
      xhr.setRequestHeader('X-Filename', encodeURIComponent(file.name));
      xhr.upload.onprogress = e => e.lengthComputable && onProgress(e.loaded / e.total);
      xhr.onload = () => {
        S.xhr = null;
        let j = {};
        try { j = JSON.parse(xhr.responseText); } catch { /* keep {} */ }
        if (xhr.status === 200) resolve(j);
        else reject(new Error(j.error || `upload failed (${xhr.status})`));
      };
      xhr.onerror = () => { S.xhr = null; reject(new Error('the upload failed. Is the server still running?')); };
      xhr.onabort = () => { S.xhr = null; reject(new Error('aborted')); };
      xhr.send(file);
    });
  }

  function closeRun(stop) {
    if (S.es) { S.es.close(); S.es = null; }
    if (stop && S.run && !S.done) fetch(`/api/runs/${S.run.id}/stop`, { method: 'POST' }).catch(() => {});
    hideProgress();
  }

  function fail(message) {
    hideProgress();
    showMsg(`<div><p><b>Something went wrong.</b></p><p>${escapeHtml(message)}</p>
      <button type="button" class="btn btn-quiet btn-sm" data-msg-open>Choose another video</button></div>`);
  }

  async function load(file) {
    if (!file) return;
    if (S.xhr) S.xhr.abort();
    if (!(await backendOk())) { offlineHelp(file); return; }
    closeRun(true);
    activate();
    showMsg(null);
    S.video = null; S.firstImg = null; S.boxes = []; S.frames = []; S.run = null;
    S.shown = -1; S.done = false; S.summary = null;
    $$('[data-file-name]').forEach(n => (n.textContent = file.name));
    enterPhase('uploading');
    setProgress('Uploading 0%', 0);
    try {
      S.video = await upload(file, p => setProgress(`Uploading ${Math.round(p * 100)}%`, p));
      setProgress('Reading first frame', 1);
      S.firstImg = await loadImage(`/api/videos/${S.video.id}/first.jpg`);
    } catch (err) {
      if (err.message !== 'aborted') fail(err.message);
      return;
    }
    hideProgress();
    enterPhase('choose');
  }

  function choose(mode) {
    S.mode = mode;
    if (mode === 'single' && S.boxes.length > 1) S.boxes = S.boxes.slice(0, 1);
    enterPhase('draw');
  }

  function editBoxes() {
    closeRun(true);
    S.frames = []; S.shown = -1; S.run = null; S.done = false;
    listMode = '';
    enterPhase('draw');
    drawChart();
  }

  async function startRun() {
    if (!S.boxes.length || !S.video) return;
    closeRun(true);
    el.run.disabled = true;
    let j;
    try {
      const res = await fetch('/api/runs', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ video: S.video.id, mode: S.mode, matcher: S.matcher, rois: S.boxes.map(b => [b.x, b.y, b.w, b.h]) }),
      });
      j = await res.json();
      if (!res.ok) throw new Error(j.error || 'could not start the run');
    } catch (err) {
      el.run.disabled = false;
      fail(err.message);
      return;
    }
    S.run = j; S.frames = []; S.readyUpTo = 0; S.clock = 0; S.shown = 0; S.procStart = 0;
    S.done = false; S.summary = null; S.error = null; S.focus = 0;
    listMode = '';
    setPaused(false);
    enterPhase('running');
    setBuffering(true);   // until tracking is far enough ahead to play in real time
    setExport('Export', false);
    setProgress('Tracking', 0);

    const es = new EventSource(`/api/runs/${j.id}/events`);
    S.es = es;
    es.onmessage = e => onFrame(JSON.parse(e.data));
    es.addEventListener('done', e => onDone(JSON.parse(e.data)));
    es.onerror = () => { /* EventSource reconnects by itself; duplicate frames are skipped */ };
  }

  function onFrame(ev) {
    if (ev.i !== S.frames.length) return;  // replay after a reconnect
    if (!S.procStart) S.procStart = performance.now();
    // the frame's own timestamp (variable-frame-rate clips such as screen
    // recordings don't have evenly spaced frames); older servers don't send one
    if (typeof ev.t !== 'number') ev.t = ev.i / S.video.fps;
    const fr = { ev, img: null, ready: false, at: performance.now() };
    S.frames.push(fr);
    const im = new Image();
    im.decoding = 'async';
    im.onload = () => { fr.img = im; fr.ready = true; advanceReady(); };
    im.onerror = () => { fr.ready = true; advanceReady(); };
    im.src = `/api/runs/${S.run.id}/frames/${ev.i}.jpg`;
    const total = S.video.frames || 0;
    const n = S.frames.length;
    setProgress((S.buffering ? 'Buffering · ' : '') + (total ? `tracking ${Math.min(n, total)} / ${total}` : `tracking ${n}`)
      .replace(/^t/, 'T'), total ? n / total : 0.5);
    if (total) setExport(`Export · ${Math.min(99, Math.round(100 * n / total))}%`, false);
  }

  function advanceReady() {
    while (S.readyUpTo < S.frames.length && S.frames[S.readyUpTo].ready) S.readyUpTo++;
  }

  function onDone(d) {
    if (S.es) { S.es.close(); S.es = null; }
    S.done = true;
    S.summary = d.summary;
    // container frame counts are estimates (phone MOVs often overstate them);
    // rescale the chart and timeline to the frames that actually exist
    if (S.video) S.video.frames = S.frames.length;
    S.error = d.error;
    hideProgress();
    enterPhase('done');
    setExport(d.export ? 'Download MP4' : 'Export', !!d.export);
    if (d.error) fail(`Tracking stopped early: ${d.error}`);
    S.dirty = true;
  }

  // ---------- playback ----------
  // Playback runs on the video's own clock: each frame is shown at its timestamp,
  // so the clip plays at its real speed whatever its frame rate (and however
  // uneven). If tracking is slower than real time, playback waits ("Buffering")
  // until it can play through to the end without stalling, instead of crawling
  // along at the tracker's speed.
  const tOf = i => S.frames[i].ev.t;
  function indexAt(t, avail) {  // last ready frame whose timestamp is <= t
    let lo = 0, hi = avail - 1;
    while (lo < hi) {
      const mid = (lo + hi + 1) >> 1;
      if (tOf(mid) <= t + 1e-6) lo = mid; else hi = mid - 1;
    }
    return lo;
  }
  function duration() {  // estimated until the run finishes
    const n = S.frames.length, last = n ? tOf(n - 1) : 0;
    return S.done ? last : Math.max(last, (S.video.frames || 0) / S.video.fps);
  }
  function canPlayThrough(tReady) {
    const n = S.frames.length;
    if (n < 2 || !S.procStart) return false;
    const D = duration(), processed = tOf(n - 1);
    if (tReady - S.clock < Math.min(0.5, Math.max(0, D - S.clock - 0.05))) return false;  // small cushion
    const now = performance.now();
    const wall = (now - S.procStart) / 1000;
    if (wall < 1) return false;                         // too early to know the tracking speed
    // video seconds tracked per second: the slower of the whole-run and the last
    // few seconds' speed (tracking often slows down as more objects appear)
    let k = n - 1;
    while (k > 0 && now - S.frames[k].at < 3000) k--;
    const recentWall = (now - S.frames[k].at) / 1000;
    const recent = recentWall > 0.5 ? (processed - tOf(k)) / recentWall : Infinity;
    const rate = Math.min(processed / wall, recent);
    if (!(rate > 0)) return false;
    return (D - S.clock) / speed() >= 1.25 * Math.max(0, D - processed) / rate;
  }
  function setBuffering(b) {
    S.buffering = b;
    if (!el.progress.hidden) {
      const txt = el.progressText.textContent.replace(/^Buffering · t/, 'T');
      el.progressText.textContent = b && /^Tracking/.test(txt) ? 'Buffering · t' + txt.slice(1) : txt;
    }
    if (S.phase === 'running' || S.phase === 'done') {
      if (b) setLive('BUFFERING', true);
      else setLive(S.phase === 'done' ? 'REPLAY' : 'TRACKING', S.phase !== 'done');
    }
  }

  function seek(i) {
    if (!S.frames.length || !S.readyUpTo) return;
    S.clock = tOf(clamp(i, 0, S.readyUpTo - 1));
    S.dirty = true;
  }

  function tick(ts) {
    if (!S.active) return;
    requestAnimationFrame(tick);
    const dt = S.last ? Math.min(0.1, (ts - S.last) / 1000) : 0;
    S.last = ts;
    if (S.phase === 'running' || S.phase === 'done') {
      const avail = S.readyUpTo;
      if (avail > 0) {
        const tReady = tOf(avail - 1);
        const complete = S.done && avail >= S.frames.length;
        if (S.buffering && (complete || canPlayThrough(tReady))) setBuffering(false);
        if (!S.paused && !S.buffering) {
          S.clock += dt * speed();
          if (S.clock >= tReady) {
            S.clock = tReady;
            if (complete) setPaused(true);
            else setBuffering(true);
          }
        }
      }
      const idx = avail ? indexAt(S.clock, avail) : 0;
      if (idx !== S.shown || S.dirty) {
        S.shown = idx; S.dirty = false;
        render(); updatePanel(); drawChart();
      } else if (S.phase === 'running' && S.frames.length % 5 === 0) {
        drawChart();  // keep the processed (unplayed) part of the chart growing
      }
    } else if (S.dirty) {
      S.dirty = false;
      render(); drawChart();
    }
  }

  // ---------- events ----------
  $$('[data-choose]').forEach(b => b.addEventListener('click', () => choose(b.dataset.choose)));
  el.changeMode.addEventListener('click', () => enterPhase('choose'));
  $$('[data-mode]').forEach(b => b.addEventListener('click', () => {
    if (!S.active || !S.video) return;
    const mode = b.dataset.mode;
    if (S.phase === 'running' || S.phase === 'done') { S.mode = mode; if (mode === 'single') S.boxes = S.boxes.slice(0, 1); editBoxes(); }
    else choose(mode);
  }));
  el.clear.addEventListener('click', () => { S.boxes = []; updateHint(); updatePanel(); S.dirty = true; });
  el.run.addEventListener('click', startRun);

  el.list.addEventListener('click', e => {
    const rm = e.target.closest('[data-remove]');
    if (rm) { S.boxes.splice(Number(rm.dataset.remove), 1); updateHint(); updatePanel(); S.dirty = true; }
  });
  el.listHint.addEventListener('click', e => { if (e.target.closest('[data-edit]')) editBoxes(); });

  el.msg.addEventListener('click', e => {
    if (e.target.closest('[data-msg-close]')) showMsg(null);
    if (e.target.closest('[data-msg-open]')) { showMsg(null); $('#global-file')?.click(); }
  });

  // drawing boxes on the first frame
  feed.addEventListener('pointerdown', e => {
    if (S.phase !== 'draw' || e.button !== 0) return;
    const p = toVideo(e);
    S.drag = { x0: p.x, y0: p.y, x1: p.x, y1: p.y };
    feed.setPointerCapture(e.pointerId);
    e.preventDefault();
  });
  feed.addEventListener('pointermove', e => {
    if (!S.drag) return;
    const p = toVideo(e);
    S.drag.x1 = p.x; S.drag.y1 = p.y;
    S.dirty = true;
  });
  const endDrag = () => {
    const d = S.drag;
    if (!d) return;
    S.drag = null;
    const b = { x: Math.round(Math.min(d.x0, d.x1)), y: Math.round(Math.min(d.y0, d.y1)),
                w: Math.round(Math.abs(d.x1 - d.x0)), h: Math.round(Math.abs(d.y1 - d.y0)) };
    if (b.w >= 4 && b.h >= 4) {
      if (S.mode === 'single') S.boxes = [b];
      else if (S.boxes.length < MAX_BOXES) S.boxes.push(b);
    }
    updateHint(); updatePanel(); S.dirty = true;
  };
  feed.addEventListener('pointerup', endDrag);
  feed.addEventListener('pointercancel', () => { S.drag = null; S.dirty = true; });

  // seek by clicking or dragging on the chart or the status strip
  [chartC, stripC].forEach(c => {
    if (!c) return;
    let scrubbing = false;
    const at = e => {
      const r = c.getBoundingClientRect();
      seek(Math.round((e.clientX - r.left) / r.width * (chartTotal() - 1)));
    };
    c.addEventListener('pointerdown', e => {
      if (!S.active || !S.frames.length) return;
      scrubbing = true; c.setPointerCapture(e.pointerId); at(e);
    });
    c.addEventListener('pointermove', e => scrubbing && at(e));
    c.addEventListener('pointerup', () => (scrubbing = false));
  });

  [feed, chartC, stripC].forEach(c => c && c.addEventListener('resized', () => (S.dirty = true)));
  window.addEventListener('resize', () => (S.dirty = true));

  // ---------- API used by app.js ----------
  window.trackerSession = {
    get active() { return S.active; },
    load,
    togglePlay() {
      if (!(S.phase === 'running' || S.phase === 'done')) return;
      if (S.paused && S.done && S.shown >= S.frames.length - 1) seek(0);
      setPaused(!S.paused);
    },
    step(d) {
      if (!(S.phase === 'running' || S.phase === 'done')) return;
      setPaused(true);
      if (S.readyUpTo) seek(indexAt(S.clock, S.readyUpTo) + d);  // from the clock, not the last drawn frame
    },
    restart() {
      if (!(S.phase === 'running' || S.phase === 'done')) return;
      seek(0); setPaused(false);
    },
    redraw() { S.dirty = true; },
    pause() { if (S.phase === 'running' || S.phase === 'done') setPaused(true); },
    setMatcher(name) {
      name = name.toLowerCase();
      if (S.mode === 'multi' && name !== 'mosse') return;
      if (name === S.matcher) return;
      S.matcher = name;
      // after a run, switching matcher re-runs straight away on the same boxes
      if (S.phase === 'running' || S.phase === 'done') { editBoxes(); startRun(); }
      else syncModeUI();
    },
    focus(id) { S.focus = id; S.dirty = true; },
    exportVideo() {
      if (!S.done || !S.run) return;
      const a = document.createElement('a');
      a.href = `/api/runs/${S.run.id}/video`;
      a.download = '';
      document.body.appendChild(a); a.click(); a.remove();
    },
    handleKey(e) {
      // a focused button already handles Enter/Space itself
      if ((e.key === 'Enter' || e.key === ' ') && document.activeElement?.tagName === 'BUTTON') return false;
      if (S.phase === 'draw') {
        if (e.key === 'Enter' && S.boxes.length) { startRun(); return true; }
        if ((e.key === 'Backspace' || e.key === 'Delete') && S.boxes.length) { S.boxes.pop(); updateHint(); updatePanel(); S.dirty = true; return true; }
        if (e.key === 'Escape' && S.drag) { S.drag = null; S.dirty = true; return true; }
        return false;
      }
      if (S.phase === 'choose') {
        if (e.key === '1') { choose('single'); return true; }
        if (e.key === '2') { choose('multi'); return true; }
        return false;
      }
      if (S.phase === 'running' || S.phase === 'done') {
        if (e.key === ' ') { this.togglePlay(); return true; }
        if (e.key === 'ArrowRight') { this.step(e.shiftKey ? 10 : 1); return true; }
        if (e.key === 'ArrowLeft') { this.step(e.shiftKey ? -10 : -1); return true; }
      }
      return false;
    },
  };
})();
