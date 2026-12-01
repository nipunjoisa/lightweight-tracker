/* Home stage: the desk-on-the-ridge photo, rockets and missiles rising from
   behind the mountains, and tracker boxes that latch on once a target clears
   the skyline. Scrolling zooms into the laptop, whose screen becomes the live
   workspace display.

   Tracking rules mirror TrackerEngine:
     confidence >= 0.70 -> TRACKING (model updates)
     0.45 .. 0.70       -> UNCERTAIN (model frozen)
     rejected           -> LOST, then REACQUIRING; the box coasts on the
                           prediction and the search region grows around the
                           last confident box; re-lock needs >= 0.70.
   Targets lose contrast in the sun glare and in the fog on the right ridge.

   All world coordinates are in photo pixels (IW x IH). */
(() => {
  'use strict';

  // ---------- DOM ----------
  const scrolly = document.querySelector('.scrolly');
  const canvas = document.getElementById('hero-canvas');
  if (!scrolly || !canvas) return;
  const ctx = canvas.getContext('2d');
  const screenEl = document.getElementById('screen');
  const appEl = document.getElementById('app');
  const content = document.getElementById('hero-content');
  const shade = document.querySelector('.hero-shade');
  const feed = document.getElementById('feed');
  const fctx = feed.getContext('2d');
  const chartC = document.getElementById('conf-chart');
  const stripC = document.getElementById('state-strip');
  const reduceMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;

  // ---------- photo geometry (assets/tent.jpg, 1000 x 545) ----------
  // tent-fg.png is the same photo with the sky cut out (alpha 0 = sky). Targets are
  // drawn between the two, so they show only through the tent opening and pass
  // behind the canvas, poles and guy ropes.
  const IW = 1000, IH = 545;
  const SCREEN = { x: 381.5, y: 323, w: 94, h: 56.5 };       // laptop display
  const LAP = { x: SCREEN.x + SCREEN.w / 2, y: SCREEN.y + SCREEN.h / 2 };
  const GLARE = { x: 480, y: 228, r: 60, k: 0.5 };            // sun glow on the horizon

  let skyMask = null;                 // Uint8Array IW*IH, 1 = open sky
  let skyBottom = new Int16Array(IW).fill(-1);   // lowest sky pixel per column
  function isSky(x, y) {
    x = Math.round(x); y = Math.round(y);
    if (!skyMask || x < 0 || y < 0 || x >= IW || y >= IH) return false;
    return skyMask[y * IW + x] === 1;
  }
  function skyAt(x) {
    const v = skyBottom[clamp(Math.round(x), 0, IW - 1)];
    return v < 0 ? IH * 0.45 : v;
  }

  // ---------- tracker constants + shared UI state ----------
  const STRONG = 0.70, WEAK = 0.45, REACQ = 0.70;
  const SEARCH_EXP = 2.0, REACQ_STEP = 0.6, REACQ_MAX = 6.0;
  const FONT = '"SF Pro Text", -apple-system, BlinkMacSystemFont, "Inter", system-ui, sans-serif';
  const MATCHERS = {
    MOSSE: { base: 0.9, hit: 1.0, gain: 14 },
    CSRT: { base: 0.87, hit: 1.1, gain: 10 },
    KCF: { base: 0.85, hit: 1.15, gain: 11 },
    NCC: { base: 0.8, hit: 1.35, gain: 9 },
  };
  const state = {
    overlays: { box: true, center: true, labels: true, pred: true, search: true },
    matcher: 'MOSSE', speed: 1, paused: false,
    // true while workspace.js shows a real video: the simulation keeps running in
    // the hero background but stops drawing the workspace display and side panel.
    external: false,
  };

  // ---------- small helpers ----------
  const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
  const lerp = (a, b, t) => a + (b - a) * t;
  const rnd = Math.random;
  const rand = (a, b) => a + (b - a) * rnd();
  const smooth = (a, b, x) => { const t = clamp((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t); };
  const easeInOut = t => t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2;
  const easeOut = t => 1 - Math.pow(1 - t, 3);

  function sprite(rgb, size = 64, mid = 0.35) {
    const c = document.createElement('canvas');
    c.width = c.height = size;
    const g = c.getContext('2d');
    const grad = g.createRadialGradient(size / 2, size / 2, 0, size / 2, size / 2, size / 2);
    grad.addColorStop(0, `rgba(${rgb},1)`);
    grad.addColorStop(mid, `rgba(${rgb},0.5)`);
    grad.addColorStop(1, `rgba(${rgb},0)`);
    g.fillStyle = grad;
    g.fillRect(0, 0, size, size);
    return c;
  }
  const SPR = {
    smoke: sprite('160,154,170', 96, 0.4),
    trail: sprite('246,242,244', 64, 0.35),
    faint: sprite('226,222,230', 64, 0.3),
    warm: sprite('255,176,110', 64, 0.3),
    core: sprite('255,246,226', 32, 0.45),
  };

  // ---------- target photos (assets/targets/*.png) ----------
  // Rockets and missiles cut out of real launch photos, turned nose-up with the sky
  // made transparent. ax = x of the body's axis, nose/nozzle = y of each end, in
  // sprite pixels; everything below the nozzle is the photo's own exhaust flame.
  // `p` weights the pick (sharper photos come up more often).
  const LOOKS = {
    rocket: [
      { name: 'falcon', w: 30, h: 205, ax: 15, nose: 4, nozzle: 154, p: 3 },
      { name: 'trident', w: 80, h: 311, ax: 40, nose: 1, nozzle: 151, p: 2 },
      { name: 'boost', w: 96, h: 311, ax: 48, nose: 1, nozzle: 151, p: 3 },
      { name: 'pitch', w: 88, h: 387, ax: 44, nose: 6, nozzle: 156, p: 0.5 },
      { name: 'salvo-a', w: 78, h: 293, ax: 39, nose: 5, nozzle: 155, p: 1 },
      { name: 'salvo-b', w: 76, h: 291, ax: 38, nose: 3, nozzle: 153, p: 1 },
      { name: 'salvo-c', w: 76, h: 282, ax: 38, nose: 2, nozzle: 152, p: 1 },
      { name: 'flare-a', w: 104, h: 323, ax: 52, nose: -1, nozzle: 149, p: 0.5 },
      { name: 'flare-b', w: 102, h: 310, ax: 51, nose: 0, nozzle: 150, p: 0.5 },
    ],
    missile: [
      { name: 'sam', w: 59, h: 250, ax: 29.5, nose: 4, nozzle: 154, p: 3 },
      { name: 'dart', w: 41, h: 185, ax: 20.5, nose: 6, nozzle: 156, p: 2 },
    ],
    cruise: [
      { name: 'cruise', w: 47, h: 269, ax: 23.5, nose: 2, nozzle: 152, p: 1 },
    ],
  };
  for (const list of Object.values(LOOKS)) {
    for (const l of list) {
      l.img = new Image();
      l.img.decoding = 'async';
      l.img.src = `assets/targets/${l.name}.png`;
    }
  }
  function pickLook(type) {
    const list = LOOKS[type];
    let r = rnd() * list.reduce((s, l) => s + l.p, 0);
    for (const l of list) { if ((r -= l.p) <= 0) return l; }
    return list[0];
  }

  // ---------- photo + foreground mask ----------
  const photo = new Image();
  const fg = new Image();
  let photoReady = false, fgReady = false;
  photo.onload = () => { photoReady = true; drawAll(); };
  fg.onload = () => {
    fgReady = true; readSkyMask(); computeLanes();
    for (let i = 0; i < 150; i++) step(1 / 30);   // open with targets already in the air
    updatePanel(); drawAll();
  };
  photo.src = 'assets/tent.jpg';
  fg.src = 'assets/tent-fg.png';

  function readSkyMask() {
    const c = document.createElement('canvas');
    c.width = IW; c.height = IH;
    const g = c.getContext('2d', { willReadFrequently: true });
    g.drawImage(fg, 0, 0, IW, IH);
    const data = g.getImageData(0, 0, IW, IH).data;
    skyMask = new Uint8Array(IW * IH);
    for (let i = 0; i < IW * IH; i++) skyMask[i] = data[i * 4 + 3] < 128 ? 1 : 0;
    for (let x = 0; x < IW; x++) {
      let bottom = -1, run = 0;
      for (let y = IH - 1; y >= 0; y--) {
        if (skyMask[y * IW + x]) { if (bottom < 0) bottom = y; run++; }
        else if (bottom >= 0) break;
      }
      skyBottom[x] = run >= 50 ? bottom : -1;   // only columns with a real patch of open sky
    }
  }

  // ---------- viewport + scroll ----------
  let vw = 1, vh = 1, DPR = 1, zoom = 0, scrollT = 0, appScale = 0;
  let lanes = [];

  function baseCover() {
    const s0 = Math.max(vw / IW, vh / IH);
    return { s0, ox: (vw - IW * s0) / 2, oy: (vh - IH * s0) / 2 };
  }

  function mainView() {
    const { s0, ox, oy } = baseCover();
    const e = easeInOut(zoom);
    const Lp = { x: ox + LAP.x * s0, y: oy + LAP.y * s0 };
    const zEnd = Math.max(vw / SCREEN.w, vh / SCREEN.h) / s0;
    const Z = Math.pow(zEnd, e);
    const A = { x: lerp(Lp.x, vw / 2, e), y: lerp(Lp.y, vh / 2, e) };
    return { A, L: LAP, S: s0 * Z, e };
  }

  function computeLanes() {
    // launch lanes: visible columns where open sky sits right on top of the mountains
    const { s0, ox } = baseCover();
    const x0 = Math.max(6, -ox / s0 + 12), x1 = Math.min(IW - 6, (vw - ox) / s0 - 12);
    lanes = [];
    let lastX = -1e9;
    for (let x = Math.ceil(x0); x <= x1; x += 4) {
      const b = skyBottom[x];
      if (b < 0 || x - lastX < 34) continue;
      // keep clear of the tent edges: open sky must also extend a little to each side
      if (skyBottom[Math.max(0, x - 10)] < 0 || skyBottom[Math.min(IW - 1, x + 10)] < 0) continue;
      lanes.push(x);
      lastX = x;
    }
  }

  // progress 0 = home (whole photo), 1 = inside the laptop (workspace).
  // It is animated by zoomTo() when you press Start tracking or go home;
  // scrolling the page no longer zooms.
  let progress = 0, zoomAnim = null;
  function applyProgress() {
    scrollT = progress;
    zoom = clamp((progress - 0.06) / 0.94, 0, 1);
    applyDom();
    if (!running) drawAll();
  }
  function zoomTo(target, ms) {
    return new Promise(resolve => {
      const from = progress, t0 = performance.now(), id = {};
      zoomAnim = id;
      if (ms <= 0 || from === target) { progress = target; applyProgress(); zoomAnim = null; resolve(); return; }
      function frameZoom(now) {
        if (zoomAnim !== id) { resolve(); return; }
        const t = Math.min(1, (now - t0) / ms);
        progress = from + (target - from) * t;   // mainView() eases the zoom itself
        applyProgress();
        if (t < 1) requestAnimationFrame(frameZoom);
        else { zoomAnim = null; resolve(); }
      }
      requestAnimationFrame(frameZoom);
    });
  }

  function applyDom() {
    const fade = smooth(0.0, 0.13, scrollT);
    content.style.opacity = String(1 - fade);
    content.style.transform = `translateY(${-50 * fade}px)`;
    content.style.visibility = fade >= 1 ? 'hidden' : 'visible';
    const v = mainView();
    shade.style.opacity = String(1 - v.e);

    // laptop display rect, blended into the exact viewport at the very end
    let sx = v.A.x + (SCREEN.x - LAP.x) * v.S, sy = v.A.y + (SCREEN.y - LAP.y) * v.S;
    let sw = SCREEN.w * v.S, sh = SCREEN.h * v.S;
    const b = smooth(0.82, 1, zoom);
    sx = lerp(sx, 0, b); sy = lerp(sy, 0, b); sw = lerp(sw, vw, b); sh = lerp(sh, vh, b);
    screenEl.style.transform = `translate(${sx}px, ${sy}px)`;
    screenEl.style.width = sw + 'px';
    screenEl.style.height = sh + 'px';
    const k = Math.max(sw / vw, sh / vh);
    appEl.style.transform = `translate(${(sw - vw * k) / 2}px, ${(sh - vh * k) / 2}px) scale(${k})`;
    screenEl.style.setProperty('--glare', String(1 - v.e));
    const live = zoom >= 0.999;
    if (live !== screenEl.classList.contains('live')) {
      screenEl.classList.toggle('live', live);
      screenEl.setAttribute('aria-hidden', String(!live));
      document.body.classList.toggle('display-live', live);
    }
    appScale = k;
  }

  function resize() {
    vw = window.innerWidth;
    vh = window.innerHeight;
    DPR = Math.min(2, window.devicePixelRatio || 1);
    canvas.width = Math.round(vw * DPR);
    canvas.height = Math.round(vh * DPR);
    appEl.style.width = vw + 'px';
    appEl.style.height = vh + 'px';
    sizeCanvas(feed); sizeCanvas(chartC); sizeCanvas(stripC);
    computeLanes();
    applyProgress();
  }
  function sizeCanvas(c) {
    // layout size ignores the CSS transform, so this is the full-size resolution
    const w = Math.max(1, c.offsetWidth), h = Math.max(1, c.offsetHeight);
    c.width = Math.round(w * DPR); c.height = Math.round(h * DPR);
    c._w = w; c._h = h;
    c.dispatchEvent(new Event('resized'));
  }

  // ---------- simulation ----------
  let objs = [], particles = [];
  let trackCounter = -1, primaryId = null, reacquisitions = 0;
  let spawnTimer = 0, simTime = 0, frameNo = 0;
  let history = [], histFor = null;

  const TYPES = { rocket: 0.45, missile: 0.35, cruise: 0.2 };
  function pickType() {
    let r = rnd();
    for (const [k, w] of Object.entries(TYPES)) { if ((r -= w) <= 0) return k; }
    return 'rocket';
  }

  function spawn() {
    if (!lanes.length) return;
    const free = lanes.filter(l => !objs.some(o => o.lane === l && o.y > skyAt(o.x) - 120));
    if (!free.length) return;
    const lane = free[Math.floor(rnd() * free.length)];
    const type = pickType();
    const side = lane < LAP.x ? -1 : 1;
    const x = lane + rand(-8, 8);
    const o = { type, lane, x, y: skyAt(x) + 34, ang: 0, age: 0, emit: 0, trk: null, side, vx: 0, vy: 0, look: pickLook(type) };
    if (type === 'rocket') {
      Object.assign(o, { len: rand(15, 22), s0: 7, acc: rand(13, 19), lean: side * rand(0.04, 0.22), leanT: rand(5, 8) });
    } else if (type === 'missile') {
      Object.assign(o, { len: rand(11, 14), s0: 26, acc: rand(30, 48), ang0: -side * rand(0.1, 0.34), turn: side * rand(0.03, 0.1) });
      o.ang = o.ang0;
    } else {
      Object.assign(o, { len: rand(10, 12), s0: rand(46, 60), dir: rnd() < 0.75 ? -side : side, cruiseY: rand(45, 95) });
    }
    objs.push(o);
  }

  function updateObj(o, dt) {
    o.age += dt;
    let s;
    if (o.type === 'rocket') {
      s = o.s0 + o.acc * o.age;
      o.ang = o.lean * Math.pow(Math.min(1, o.age / o.leanT), 1.6);
    } else if (o.type === 'missile') {
      s = o.s0 + o.acc * o.age;
      o.ang = o.ang0 + o.turn * o.age;
    } else {
      // climb out from behind the ridge, then pitch over into level flight
      s = o.s0;
      const level = smooth(0, 1, (skyAt(o.x) - o.y) / o.cruiseY);
      o.ang = o.dir * 1.5 * level;
    }
    o.vx = Math.sin(o.ang) * s;
    o.vy = -Math.cos(o.ang) * s;
    o.x += o.vx * dt;
    o.y += o.vy * dt;

    // exhaust
    const rate = o.type === 'rocket' ? 42 : o.type === 'missile' ? 70 : 34;
    o.emit += dt * rate;
    const nx = o.x - Math.sin(o.ang) * o.len * 0.55, ny = o.y + Math.cos(o.ang) * o.len * 0.55;
    while (o.emit >= 1) {
      o.emit -= 1;
      const j = rnd();
      const p = { x: nx - o.vx * dt * j, y: ny - o.vy * dt * j, life: 0 };
      if (o.type === 'rocket') {
        Object.assign(p, { vx: -o.vx * 0.05 + rand(-2, 2), vy: -o.vy * 0.05 + rand(-1, 1), r: o.len * 0.24, gr: rand(3, 5.2), a: rand(0.28, 0.4), max: rand(3.6, 5.6), spr: 'smoke', warm: true });
      } else if (o.type === 'missile') {
        Object.assign(p, { vx: rand(-0.6, 0.6), vy: rand(-0.6, 0.6), r: o.len * 0.13, gr: rand(1, 1.8), a: rand(0.5, 0.65), max: rand(1.8, 2.6), spr: 'trail' });
      } else {
        Object.assign(p, { vx: 0, vy: 0, r: o.len * 0.12, gr: rand(0.6, 1.1), a: rand(0.22, 0.32), max: rand(1.2, 1.8), spr: 'faint' });
      }
      particles.push(p);
    }

    const tb = truthBox(o);
    if (!o.trk && !o.dropped && boxInSky(tb)) startTrack(o, tb);
    if (o.dropped && (o.dropped -= dt) <= 0) o.dropped = 0;
    if (o.trk) updateTrack(o, tb, dt);
  }

  function truthBox(o) {
    const hl = o.len * (o.type === 'rocket' ? 0.82 : 0.74), hw = o.len * (o.type === 'cruise' ? 0.42 : 0.24) + 1.5;
    const sa = Math.abs(Math.sin(o.ang)), ca = Math.abs(Math.cos(o.ang));
    const off = o.len * 0.14;
    return {
      cx: o.x - Math.sin(o.ang) * off, cy: o.y + Math.cos(o.ang) * off,
      w: Math.max(9, 2 * (sa * hl + ca * hw) + 3), h: Math.max(9, 2 * (ca * hl + sa * hw) + 3),
    };
  }

  function startTrack(o, tb) {
    trackCounter += 1;
    o.trk = {
      n: trackCounter, cx: tb.cx, cy: tb.cy, w: tb.w, h: tb.h, vx: o.vx, vy: o.vy,
      conf: 0.82, status: 'TRACKING', lostT: 0, exp: SEARCH_EXP, latch: 0,
      last: { cx: tb.cx, cy: tb.cy, w: tb.w, h: tb.h }, trail: [], seed: rnd() * 100,
      kind: o.type === 'rocket' ? 'RKT' : o.type === 'missile' ? 'MSL' : 'CRS',
    };
    if (primaryId === null) primaryId = o.trk.n;
  }

  function boxInSky(b) {
    return isSky(b.cx, b.cy) && isSky(b.cx - b.w / 2, b.cy - b.h / 2) && isSky(b.cx + b.w / 2, b.cy - b.h / 2) &&
      isSky(b.cx - b.w / 2, b.cy + b.h / 2) && isSky(b.cx + b.w / 2, b.cy + b.h / 2);
  }

  // how hard the target is to see: sun glare plus the share of it hidden by the tent
  function occlusion(b) {
    const gx = (b.cx - GLARE.x) / GLARE.r, gy = (b.cy - GLARE.y) / GLARE.r;
    let o = GLARE.k * Math.exp(-(gx * gx + gy * gy) * 1.4);
    let hidden = 0;
    for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) {
      if (!isSky(b.cx + (i - 1) * b.w * 0.4, b.cy + (j - 1) * b.h * 0.4)) hidden++;
    }
    o += (hidden / 9) * 1.2;
    return clamp(o, 0, 1);
  }

  function updateTrack(o, tb, dt) {
    const t = o.trk;
    const M = MATCHERS[state.matcher];
    t.latch = Math.min(1, t.latch + dt / 0.55);
    const searching = t.lostT > 0;
    const ref = searching ? t.last : t;
    const sw = ref.w * t.exp, sh = ref.h * t.exp;
    const inside = Math.abs(tb.cx - ref.cx) < sw / 2 && Math.abs(tb.cy - ref.cy) < sh / 2;

    const occ = occlusion(tb);
    const wobble = 0.035 * Math.sin(simTime * 3.1 + t.seed) + 0.02 * Math.sin(simTime * 7.7 + t.seed * 2);
    let raw = M.base + wobble - occ * M.hit;
    if (!inside) raw = Math.min(raw, 0.12);
    raw = clamp(raw, 0.02, 0.98);
    t.conf += (raw - t.conf) * Math.min(1, dt * 6);

    const accept = searching ? t.conf >= REACQ : t.conf >= WEAK;
    if (accept) {
      if (searching) reacquisitions++;
      const gain = Math.min(1, dt * (t.conf >= STRONG ? M.gain : M.gain * 0.45));
      const pcx = t.cx, pcy = t.cy;
      t.cx += (tb.cx - t.cx) * gain;
      t.cy += (tb.cy - t.cy) * gain;
      t.w += (tb.w - t.w) * gain;
      t.h += (tb.h - t.h) * gain;
      if (dt > 0) {
        const a = Math.min(1, dt * 5);
        t.vx += ((t.cx - pcx) / dt - t.vx) * a;
        t.vy += ((t.cy - pcy) / dt - t.vy) * a;
      }
      t.last = { cx: t.cx, cy: t.cy, w: t.w, h: t.h };
      t.status = t.conf >= STRONG ? 'TRACKING' : 'UNCERTAIN';
      t.lostT = 0; t.exp = SEARCH_EXP;
    } else {
      t.cx += t.vx * dt;
      t.cy += t.vy * dt;
      t.lostT += dt;
      t.status = t.lostT > 0.35 ? 'REACQUIRING' : 'LOST';
      t.exp = Math.min(REACQ_MAX, SEARCH_EXP + REACQ_STEP * t.lostT * 12);
    }
    t.trail.push([t.cx, t.cy]);
    if (t.trail.length > 80) t.trail.shift();
    if (t.lostT > 2.6) {               // dropped; the detector re-finds it later as a new track
      if (primaryId === t.n) primaryId = null;
      o.trk = null;
      o.dropped = 0.8;
    }
  }

  function step(dt) {
    simTime += dt;
    const prevFrame = Math.floor(frameNo);
    frameNo += dt * 30;
    spawnTimer -= dt;
    const maxObjs = vw < 760 ? 4 : 7;
    if (spawnTimer <= 0 && objs.length < maxObjs) { spawn(); spawnTimer = rand(0.7, 1.8); }
    for (const o of objs) updateObj(o, dt);
    objs = objs.filter(o => {
      const gone = o.y < -60 || o.x < -60 || o.x > IW + 60;
      if (gone && o.trk && primaryId === o.trk.n) primaryId = null;
      return !gone;
    });
    if (primaryId === null) {
      const tracked = objs.filter(o => o.trk && o.trk.latch >= 1).sort((a, b) => a.trk.n - b.trk.n);
      if (tracked.length) primaryId = tracked[0].trk.n;
    }
    for (const p of particles) {
      p.life += dt;
      p.x += (p.vx + 3.5) * dt;
      p.y += p.vy * dt;
      p.vx *= 1 - Math.min(1, dt * 1.2);
      p.vy *= 1 - Math.min(1, dt * 1.2);
      p.r += p.gr * dt / (1 + p.life * 0.5);
    }
    particles = particles.filter(p => p.life < p.max);
    if (particles.length > 2600) particles.splice(0, particles.length - 2600);

    // one history sample per video frame, for the primary target
    const p = primary();
    if (p && histFor !== p.trk.n) { history = []; histFor = p.trk.n; }
    for (let f = prevFrame + 1; f <= Math.floor(frameNo); f++) {
      if (p) history.push([p.trk.conf, p.trk.status[0]]);
    }
    if (history.length > 360) history.splice(0, history.length - 360);
  }

  function primary() { return objs.find(o => o.trk && o.trk.n === primaryId) || null; }

  function reset() {
    objs = []; particles = []; trackCounter = -1; primaryId = null; reacquisitions = 0;
    spawnTimer = 0; history = []; histFor = null; frameNo = 0;
  }

  // ---------- drawing: world ----------
  function setWorld(g, A, L, S, dpr) {
    g.setTransform(dpr * S, 0, 0, dpr * S, dpr * (A.x - L.x * S), dpr * (A.y - L.y * S));
  }

  function drawParticles(g) {
    for (const p of particles) {
      const f = p.life / p.max;
      const a = p.a * Math.pow(1 - f, 1.4) * Math.min(1, p.life * 5 + 0.25);
      if (a < 0.004) continue;
      g.globalAlpha = a;
      g.drawImage(SPR[p.spr], p.x - p.r, p.y - p.r, p.r * 2, p.r * 2);
      if (p.warm && p.life < 0.3) {
        g.globalAlpha = (0.3 - p.life) * 1.6;
        g.drawImage(SPR.warm, p.x - p.r, p.y - p.r, p.r * 2, p.r * 2);
      }
    }
    g.globalAlpha = 1;
  }

  function drawObj(g, o) {
    const L = o.len;
    g.save();
    g.translate(o.x, o.y);
    g.rotate(o.ang);
    const flick = 0.85 + 0.3 * Math.random();

    const look = o.look;
    if (look && look.img.complete && look.img.naturalWidth) {
      // The photo: nose at -0.62 L and nozzle at +0.48 L, the same body the
      // tracker's ground-truth box is built around. Its own flame trails below.
      const k = (L * 1.1) / (look.nozzle - look.nose);
      // level-flight cruise missiles keep their wing on top whichever way they fly
      if (o.type === 'cruise' && o.ang > 0) g.scale(-1, 1);
      g.drawImage(look.img, -look.ax * k, -L * 0.62 - look.nose * k, look.w * k, look.h * k);
      // a soft flicker of heat at the nozzle so the photo flame feels alive
      g.globalCompositeOperation = 'lighter';
      g.globalAlpha = 0.22 * flick;
      g.drawImage(SPR.core, -L * 0.45, L * 0.3, L * 0.9, L * 0.9);
      g.globalCompositeOperation = 'source-over';
      g.globalAlpha = 1;
      g.restore();
      return;
    }
    // exhaust plume
    g.globalAlpha = 0.9;
    g.drawImage(SPR.warm, -L * 0.7, L * 0.25, L * 1.4, L * 1.4 * flick);
    g.drawImage(SPR.core, -L * 0.2, L * 0.4, L * 0.4, L * (o.type === 'rocket' ? 0.9 : 0.6) * flick);
    g.globalCompositeOperation = 'lighter';
    g.globalAlpha = 0.5;
    g.drawImage(SPR.core, -L * 0.9, -L * 0.1, L * 1.8, L * 1.8);
    g.globalCompositeOperation = 'source-over';
    g.globalAlpha = 1;

    if (o.type === 'rocket') {
      const bw = L * 0.26;
      const body = g.createLinearGradient(-bw / 2, 0, bw / 2, 0);
      body.addColorStop(0, '#8d8fa3'); body.addColorStop(0.45, '#f4f4f8'); body.addColorStop(1, '#5f6176');
      g.fillStyle = body;
      g.beginPath();
      g.moveTo(0, -L * 0.62);
      g.quadraticCurveTo(bw * 0.62, -L * 0.42, bw / 2, -L * 0.25);
      g.lineTo(bw / 2, L * 0.48); g.lineTo(-bw / 2, L * 0.48); g.lineTo(-bw / 2, -L * 0.25);
      g.quadraticCurveTo(-bw * 0.62, -L * 0.42, 0, -L * 0.62);
      g.fill();
      g.fillStyle = '#3e4052';
      g.beginPath();
      g.moveTo(bw / 2, L * 0.2); g.lineTo(bw * 1.3, L * 0.52); g.lineTo(bw / 2, L * 0.46); g.closePath();
      g.moveTo(-bw / 2, L * 0.2); g.lineTo(-bw * 1.3, L * 0.52); g.lineTo(-bw / 2, L * 0.46); g.closePath();
      g.fill();
    } else if (o.type === 'missile') {
      const bw = L * 0.16;
      g.fillStyle = '#e9e9ef';
      g.beginPath();
      g.moveTo(0, -L * 0.6); g.lineTo(bw / 2, -L * 0.36); g.lineTo(bw / 2, L * 0.48);
      g.lineTo(-bw / 2, L * 0.48); g.lineTo(-bw / 2, -L * 0.36); g.closePath();
      g.fill();
      g.fillStyle = '#2e3040';
      g.beginPath(); g.moveTo(0, -L * 0.6); g.lineTo(bw / 2, -L * 0.4); g.lineTo(-bw / 2, -L * 0.4); g.closePath(); g.fill();
      g.beginPath();
      g.moveTo(bw / 2, L * 0.3); g.lineTo(bw * 1.6, L * 0.5); g.lineTo(bw / 2, L * 0.48); g.closePath();
      g.moveTo(-bw / 2, L * 0.3); g.lineTo(-bw * 1.6, L * 0.5); g.lineTo(-bw / 2, L * 0.48); g.closePath();
      g.fill();
    } else {
      const bw = L * 0.18;
      g.fillStyle = '#4a4c5e';
      g.beginPath();
      g.moveTo(0, -L * 0.55); g.quadraticCurveTo(bw * 0.7, -L * 0.4, bw / 2, -L * 0.25);
      g.lineTo(bw / 2, L * 0.48); g.lineTo(-bw / 2, L * 0.48); g.lineTo(-bw / 2, -L * 0.25);
      g.quadraticCurveTo(-bw * 0.7, -L * 0.4, 0, -L * 0.55);
      g.fill();
      g.fillStyle = '#34364a';
      g.fillRect(-L * 0.42, -L * 0.02, L * 0.84, L * 0.09);   // wings
      g.fillRect(-L * 0.18, L * 0.4, L * 0.36, L * 0.06);     // tail
    }
    g.restore();
  }

  // ---------- drawing: tracker overlays (screen space) ----------
  function strokeTwice(g, lw, color, path) {
    g.lineWidth = lw + 2;
    g.strokeStyle = 'rgba(12,12,20,0.32)';
    path(); g.stroke();
    g.lineWidth = lw;
    g.strokeStyle = color;
    path(); g.stroke();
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
    g.lineWidth = 1;
    g.strokeStyle = `rgba(237,237,243,${alpha * 0.3})`;
    g.strokeRect(x, y, w, h);
  }

  function roundRect(g, x, y, w, h, r) {
    g.beginPath();
    g.moveTo(x + r, y);
    g.arcTo(x + w, y, x + w, y + h, r); g.arcTo(x + w, y + h, x, y + h, r);
    g.arcTo(x, y + h, x, y, r); g.arcTo(x, y, x + w, y, r);
    g.closePath();
  }

  function label(g, x, y, text, strong, W, H, minY) {
    g.font = `480 10.5px ${FONT}`;
    const pw = g.measureText(text).width + 16, ph = 19;
    x = clamp(x, 8, W - pw - 8);
    y = clamp(y, minY + ph, H - 12);
    roundRect(g, x, y - ph, pw, ph, ph / 2);
    g.fillStyle = 'rgba(14,14,22,0.7)';
    g.fill();
    g.lineWidth = 1;
    g.strokeStyle = `rgba(237,237,243,${strong ? 0.55 : 0.22})`;
    g.stroke();
    g.fillStyle = strong ? '#ededf3' : 'rgba(237,237,243,0.85)';
    g.textBaseline = 'middle';
    g.fillText(text, x + 8, y - ph / 2 + 0.5);
  }

  function drawTrack(g, o, A, L, S, W, H, opt) {
    const t = o.trk;
    const toX = x => A.x + (x - L.x) * S, toY = y => A.y + (y - L.y) * S;
    const isP = t.n === primaryId;
    const id = (isP ? 'P' : 'D') + t.n;
    const st = t.status;
    const searching = st === 'LOST' || st === 'REACQUIRING';
    const ov = state.overlays;
    const bw = t.w * S, bh = t.h * S, bx = toX(t.cx) - bw / 2, by = toY(t.cy) - bh / 2;
    if (bx + bw < 0 || bx > W || by + bh < opt.minY - 10 || by > H) return;   // off screen
    g.globalAlpha = opt.alpha;

    if (isP && t.trail.length > 2) {
      g.setLineDash([2, 4]);
      strokeTwice(g, 1, 'rgba(237,237,243,0.4)', () => {
        g.beginPath();
        t.trail.forEach(([x, y], i) => (i ? g.lineTo(toX(x), toY(y)) : g.moveTo(toX(x), toY(y))));
      });
      g.setLineDash([]);
    }

    const ref = searching ? t.last : t;
    const sw = ref.w * t.exp * S, sh = ref.h * t.exp * S;
    const sx = toX(ref.cx) - sw / 2, sy = toY(ref.cy) - sh / 2;
    if (t.latch >= 1) {
      if (ov.search) dashedRect(g, sx, sy, sw, sh, [3, 5], searching ? 'rgba(237,237,243,0.6)' : 'rgba(237,237,243,0.3)');
      if (ov.pred) {
        const lead = 0.16;
        dashedRect(g, toX(t.cx + t.vx * lead) - bw / 2, toY(t.cy + t.vy * lead) - bh / 2, bw, bh, [4, 3], 'rgba(237,237,243,0.45)');
      }
    }

    if (ov.box) {
      if (t.latch < 1) {
        // acquisition: brackets sweep in from wide and snap onto the target
        const e = easeOut(t.latch);
        const f = lerp(3.4, 1, e);
        const cx = toX(t.cx), cy = toY(t.cy);
        brackets(g, cx - bw * f / 2, cy - bh * f / 2, bw * f, bh * f, 0.35 + 0.65 * e, 1.4);
        const tick = 10 * (1 - e) + 4;
        strokeTwice(g, 1, `rgba(237,237,243,${0.7 * (1 - e)})`, () => {
          g.beginPath();
          g.moveTo(cx - bw * f / 2 - tick, cy); g.lineTo(cx - bw * f / 2, cy);
          g.moveTo(cx + bw * f / 2, cy); g.lineTo(cx + bw * f / 2 + tick, cy);
          g.moveTo(cx, cy - bh * f / 2 - tick); g.lineTo(cx, cy - bh * f / 2);
          g.moveTo(cx, cy + bh * f / 2); g.lineTo(cx, cy + bh * f / 2 + tick);
        });
      } else if (st === 'TRACKING') brackets(g, bx, by, bw, bh, 1, isP ? 1.7 : 1.3);
      else if (st === 'UNCERTAIN') brackets(g, bx, by, bw, bh, 0.6, 1.2);
      else brackets(g, bx, by, bw, bh, 0.25 + 0.35 * (0.5 + 0.5 * Math.sin(simTime * 10)), 1);
    }
    if (ov.center && t.latch >= 0.6) {
      g.fillStyle = 'rgba(12,12,20,0.35)';
      g.beginPath(); g.arc(toX(t.cx), toY(t.cy), isP ? 3.6 : 3, 0, Math.PI * 2); g.fill();
      g.fillStyle = searching ? 'rgba(237,237,243,0.55)' : '#ededf3';
      g.beginPath(); g.arc(toX(t.cx), toY(t.cy), isP ? 2.4 : 1.9, 0, Math.PI * 2); g.fill();
    }

    if (t.latch > 0.5 && ov.labels !== false) {
      const compact = opt.compact || W < 560;
      const status = t.latch < 1 ? 'ACQUIRING' : st;
      const text = compact ? `${id}  ${t.conf.toFixed(2)}` : `${id} · ${t.kind} · ${status} · ${t.conf.toFixed(2)}`;
      const top = searching && ov.search ? sy : by;
      const left = searching && ov.search ? sx : bx;
      label(g, left, top - 6, text, isP, W, H, opt.minY);
    }
    g.globalAlpha = 1;
  }

  function drawScene(g, w, h, dpr, A, L, S, opt) {
    g.setTransform(dpr, 0, 0, dpr, 0, 0);
    g.fillStyle = '#171721';
    g.fillRect(0, 0, w, h);
    if (!photoReady) return;
    setWorld(g, A, L, S, dpr);
    g.imageSmoothingEnabled = true;
    g.imageSmoothingQuality = 'high';
    g.drawImage(photo, 0, 0, IW, IH);
    drawParticles(g);
    for (const o of objs) drawObj(g, o);
    if (fgReady) g.drawImage(fg, 0, 0, IW, IH);
    g.setTransform(dpr, 0, 0, dpr, 0, 0);
    if (opt.alpha > 0.01) for (const o of objs) if (o.trk) drawTrack(g, o, A, L, S, w, h, opt);
  }

  // ---------- drawing: workspace display ----------
  const cam = { x: 470, y: 150 };

  function drawFeed() {
    const w = feed._w, h = feed._h;
    if (!w || !h) return;
    const p = primary();
    if (p) { cam.x = lerp(cam.x, p.trk.cx, 0.12); cam.y = lerp(cam.y, p.trk.cy, 0.12); }
    const S = Math.max(w / 190, h / 130);
    const hw = w / (2 * S), hh = h / (2 * S);
    const L = { x: clamp(cam.x, hw, IW - hw), y: clamp(cam.y, hh, IH - hh) };
    drawScene(fctx, w, h, DPR, { x: w / 2, y: h / 2 }, L, S, { alpha: 1, minY: 44 });
    fctx.setTransform(DPR, 0, 0, DPR, 0, 0);
    fctx.font = `480 11px ${FONT}`;
    fctx.fillStyle = 'rgba(237,237,243,0.8)';
    fctx.textBaseline = 'alphabetic';
    const fr = 'FRAME ' + String(Math.floor(frameNo)).padStart(6, '0');
    fctx.fillText(fr, w - fctx.measureText(fr).width - 14, h - 14);
  }

  const SHADE = { T: '#ededf3', U: '#8b8b99', L: '#3b3b4d', R: '#70707d' };

  function drawChart() {
    const g = chartC.getContext('2d'), w = chartC._w, h = chartC._h;
    if (!w) return;
    g.setTransform(DPR, 0, 0, DPR, 0, 0);
    g.clearRect(0, 0, w, h);
    const N = 360, y = v => 4 + (1 - v) * (h - 8);
    g.setLineDash([4, 4]);
    g.strokeStyle = 'rgba(237,237,243,0.4)'; g.lineWidth = 1;
    g.beginPath(); g.moveTo(0, Math.round(y(0.7)) + 0.5); g.lineTo(w, Math.round(y(0.7)) + 0.5); g.stroke();
    g.strokeStyle = 'rgba(237,237,243,0.22)';
    g.beginPath(); g.moveTo(0, Math.round(y(0.45)) + 0.5); g.lineTo(w, Math.round(y(0.45)) + 0.5); g.stroke();
    g.setLineDash([]);

    const s = stripC.getContext('2d'), sw = stripC._w, sh = stripC._h;
    s.setTransform(DPR, 0, 0, DPR, 0, 0);
    s.clearRect(0, 0, sw, sh);
    if (history.length < 2) return;

    const x0 = w - (history.length - 1) / (N - 1) * w;
    const xi = i => x0 + i / (N - 1) * w;
    const grad = g.createLinearGradient(0, 0, 0, h);
    grad.addColorStop(0, 'rgba(237,237,243,0.16)'); grad.addColorStop(1, 'rgba(237,237,243,0)');
    g.beginPath();
    history.forEach(([c], i) => (i ? g.lineTo(xi(i), y(c)) : g.moveTo(xi(i), y(c))));
    g.lineTo(xi(history.length - 1), h); g.lineTo(x0, h); g.closePath();
    g.fillStyle = grad; g.fill();
    g.beginPath();
    history.forEach(([c], i) => (i ? g.lineTo(xi(i), y(c)) : g.moveTo(xi(i), y(c))));
    g.strokeStyle = '#ededf3'; g.lineWidth = 1.6; g.lineJoin = 'round'; g.stroke();
    const [lc] = history[history.length - 1];
    g.fillStyle = '#171721'; g.strokeStyle = '#ededf3';
    g.beginPath(); g.arc(xi(history.length - 1) - 3, y(lc), 3.5, 0, Math.PI * 2); g.fill(); g.stroke();

    const bw = sw / N;
    history.forEach(([, st], i) => {
      const x = sw - (history.length - i) * bw;
      s.fillStyle = SHADE[st];
      s.fillRect(x, 0, bw + 0.6, sh);
      if (st === 'R' && i % 2) { s.fillStyle = '#2c2c3a'; s.fillRect(x, 0, bw * 0.5, sh); }
    });
  }

  // side panel (DOM), refreshed a few times a second
  const els = {
    badge: document.querySelector('[data-badge]'),
    conf: document.querySelector('[data-conf]'),
    lost: document.querySelector('[data-lost]'),
    ntracks: document.querySelector('[data-ntracks]'),
    reacq: document.querySelector('[data-reacq]'),
    list: document.querySelector('[data-tracks]'),
    frame: document.querySelector('[data-frame]'),
    target: document.querySelector('[data-feed-target]'),
    box: document.querySelector('[data-box]'),
  };
  function updatePanel() {
    const p = primary();
    const tracked = objs.filter(o => o.trk).sort((a, b) => a.trk.n - b.trk.n);
    if (els.frame) els.frame.textContent = 'Frame ' + String(Math.floor(frameNo)).padStart(6, '0');
    if (p) {
      const t = p.trk;
      els.badge.textContent = t.status;
      els.badge.dataset.state = t.status;
      els.conf.textContent = t.conf.toFixed(2);
      els.lost.textContent = String(Math.round(t.lostT * 30));
      els.target.textContent = `P${t.n} · ${t.kind}`;
      // box in source-video pixels (the photo stands in for a 1920-wide frame)
      els.box.textContent = [Math.max(0, t.cx - t.w / 2), Math.max(0, t.cy - t.h / 2), t.w, t.h].map(v => Math.round(v * 1.92)).join(',');
    } else {
      els.badge.textContent = 'SEARCHING';
      els.badge.dataset.state = 'LOST';
      els.conf.textContent = '—';
      els.lost.textContent = '0';
      els.target.textContent = 'No target';
      els.box.textContent = '—';
    }
    els.ntracks.textContent = String(tracked.length);
    els.reacq.textContent = String(reacquisitions);
    els.list.innerHTML = tracked.slice(0, 6).map(o => {
      const t = o.trk, isP = t.n === primaryId;
      return `<button class="track-row${isP ? ' primary' : ''}" type="button" data-pick="${t.n}">
        <span class="track-id">${isP ? 'P' : 'D'}${t.n}</span>
        <span class="track-meta"><small>${t.kind} · ${t.latch < 1 ? 'ACQUIRING' : t.status}</small><span class="bar"><i style="width:${Math.round(t.conf * 100)}%"></i></span></span>
        <span class="track-conf">${t.conf.toFixed(2)}</span></button>`;
    }).join('') || '<p class="tracks-empty">Waiting for a target to clear the ridge…</p>';
  }

  // ---------- main loop ----------
  let running = false, last = 0, panelAcc = 0, inView = true;

  function drawAll() {
    const v = mainView();
    const hudAlpha = 1 - smooth(0.25, 0.6, zoom);
    if (zoom < 0.999) drawScene(ctx, vw, vh, DPR, v.A, v.L, v.S, { alpha: hudAlpha, minY: 84, compact: true });
    if (appScale > 0.12 && !state.external) { drawFeed(); drawChart(); }
  }

  function frame(ts) {
    if (!running) return;
    const raw = last ? Math.min(0.05, (ts - last) / 1000) : 1 / 60;
    last = ts;
    if (!state.paused) step(raw * state.speed);
    drawAll();
    panelAcc += raw;
    if (panelAcc > 0.15) { panelAcc = 0; if (!state.external) updatePanel(); }
    requestAnimationFrame(frame);
  }
  function start() { if (running || reduceMotion) return; running = true; last = 0; requestAnimationFrame(frame); }
  function stop() { running = false; }

  // ---------- hooks for the display controls (app.js) ----------
  window.trackerStage = {
    state,
    setPrimary(n) { if (objs.some(o => o.trk && o.trk.n === n)) { primaryId = n; updatePanel(); drawAll(); } },
    step() { step(1 / 30); drawAll(); updatePanel(); },
    restart() { reset(); for (let i = 0; i < 60; i++) step(1 / 30); drawAll(); updatePanel(); },
    redraw() { drawAll(); if (!state.external) updatePanel(); },
    // let workspace.js size its drawing to the same device-pixel ratio
    dpr: () => DPR,
    isLive: () => zoom >= 0.999 && inView,
    zoomTo,
    isAnimating: () => zoomAnim !== null,
  };

  // ---------- boot ----------
  let rt = null;
  window.addEventListener('resize', () => { clearTimeout(rt); rt = setTimeout(resize, 120); });
  resize();
  updatePanel();
  drawAll();
  if (document.fonts && document.fonts.ready) document.fonts.ready.then(() => { resize(); drawAll(); });

  new IntersectionObserver(([e]) => {
    inView = e.isIntersecting;
    if (inView) start(); else stop();
  }).observe(scrolly);
  start();
})();
