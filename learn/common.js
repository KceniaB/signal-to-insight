// Shared helpers for the Learn pages (no external libraries).

// ── theme ──
(function () {
  if (localStorage.getItem('theme') === 'light') document.documentElement.setAttribute('data-theme', 'light');
  document.addEventListener('DOMContentLoaded', () => {
    const b = document.getElementById('theme-btn');
    if (b) b.textContent = document.documentElement.getAttribute('data-theme') === 'light' ? '☀️' : '🌙';
  });
})();
function toggleTheme(btn) {
  const r = document.documentElement, light = r.getAttribute('data-theme') === 'light';
  r.setAttribute('data-theme', light ? 'dark' : 'light');
  localStorage.setItem('theme', light ? 'dark' : 'light');
  btn.textContent = light ? '🌙' : '☀️';
  redrawAll();
}

// ── colours (read live so they follow the theme) ──
const C = name => getComputedStyle(document.documentElement).getPropertyValue('--' + name).trim();
const PALETTE = () => ['blue', 'orange', 'green', 'purple', 'red', 'yellow', 'pink'].map(C);
function alpha(hex, a) {
  const h = hex.replace('#', '');
  const n = parseInt(h.length === 3 ? h.split('').map(c => c + c).join('') : h, 16);
  return `rgba(${(n >> 16) & 255},${(n >> 8) & 255},${n & 255},${a})`;
}

// ── random numbers (seeded so pages look the same on each visit) ──
function rng(seed) {
  let s = seed >>> 0;
  return () => { s = (s + 0x6D2B79F5) >>> 0; let t = s; t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
}
let R = rng(42);
function randn(r = R) { let u = 0, v = 0; while (u === 0) u = r(); v = r();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v); }
function shuffle(a, r = R) { for (let i = a.length - 1; i > 0; i--) { const j = Math.floor(r() * (i + 1)); [a[i], a[j]] = [a[j], a[i]]; } return a; }

// ── small maths ──
const mean = a => a.reduce((s, x) => s + x, 0) / a.length;
const variance = a => { const m = mean(a); return a.reduce((s, x) => s + (x - m) ** 2, 0) / (a.length - 1); };
const sd = a => Math.sqrt(variance(a));
const median = a => { const s = [...a].sort((x, y) => x - y), n = s.length; return n % 2 ? s[(n - 1) / 2] : (s[n / 2 - 1] + s[n / 2]) / 2; };
function erf(x) { // Abramowitz–Stegun 7.1.26
  const t = 1 / (1 + 0.3275911 * Math.abs(x));
  const y = 1 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-x * x);
  return x >= 0 ? y : -y;
}
const normCdf = z => 0.5 * (1 + erf(z / Math.SQRT2));
const normPdf = (x, m = 0, s = 1) => Math.exp(-0.5 * ((x - m) / s) ** 2) / (s * Math.sqrt(2 * Math.PI));
function normInv(p) { let lo = -10, hi = 10; for (let i = 0; i < 80; i++) { const mid = (lo + hi) / 2; normCdf(mid) < p ? lo = mid : hi = mid; } return (lo + hi) / 2; }
function solve(A, b) { // Gaussian elimination with partial pivoting
  const n = b.length, M = A.map((row, i) => [...row, b[i]]);
  for (let c = 0; c < n; c++) {
    let p = c; for (let r = c + 1; r < n; r++) if (Math.abs(M[r][c]) > Math.abs(M[p][c])) p = r;
    [M[c], M[p]] = [M[p], M[c]];
    for (let r = c + 1; r < n; r++) { const f = M[r][c] / M[c][c]; for (let k = c; k <= n; k++) M[r][k] -= f * M[c][k]; }
  }
  const x = new Array(n).fill(0);
  for (let r = n - 1; r >= 0; r--) { let s = M[r][n]; for (let k = r + 1; k < n; k++) s -= M[r][k] * x[k]; x[r] = s / M[r][r]; }
  return x;
}

// ── canvas helpers ──
function fit(canvas, height) {
  const dpr = window.devicePixelRatio || 1, w = canvas.clientWidth || 600;
  if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(height * dpr)) {
    canvas.width = Math.round(w * dpr); canvas.height = Math.round(height * dpr); canvas.style.height = height + 'px';
  }
  const ctx = canvas.getContext('2d'); ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, height);
  return { ctx, w, h: height };
}
// a plot area with data → pixel mapping
function plotArea(w, h, xr, yr, pad = { l: 44, r: 14, t: 14, b: 34 }) {
  const X = x => pad.l + (x - xr[0]) / (xr[1] - xr[0]) * (w - pad.l - pad.r);
  const Y = y => h - pad.b - (y - yr[0]) / (yr[1] - yr[0]) * (h - pad.t - pad.b);
  const invX = px => xr[0] + (px - pad.l) / (w - pad.l - pad.r) * (xr[1] - xr[0]);
  const invY = py => yr[0] + (h - pad.b - py) / (h - pad.t - pad.b) * (yr[1] - yr[0]);
  return { X, Y, invX, invY, pad, w, h, xr, yr };
}
// ── keep canvas text inside the canvas (narrow phone screens) ──
// Sets ctx.font for `s` and returns the x to draw it at. Nothing changes when the text already fits,
// so wide screens look exactly as before. Otherwise the font shrinks (down to FIT_MIN px) and, if
// still needed, the text slides back inside the edge. shrink = false only slides (used for tick labels).
const FIT_MIN = 9;
function fitText(ctx, s, x, size, fontOf, shrink = true) {
  ctx.font = fontOf(size);
  const t = ctx.getTransform();
  if (!t.a || Math.abs(t.b) > 1e-6 || Math.abs(t.c) > 1e-6) return x;   // rotated text: leave as is
  const lo = -t.e / t.a + 3, hi = (ctx.canvas.width - t.e) / t.a - 3;   // visible x-range in drawing units
  const a = ctx.textAlign, right = a === 'right' || a === 'end', centre = a === 'center';
  const left0 = m => centre ? x - m / 2 : right ? x - m : x;
  const room = centre ? hi - lo : right ? x - lo : hi - x;
  let sz = size;
  while (shrink && ctx.measureText(s).width > room && sz > FIT_MIN) { sz = Math.max(FIT_MIN, sz - 0.5); ctx.font = fontOf(sz); }
  const m = ctx.measureText(s).width, x0 = left0(m);
  if (x0 + m > hi) x -= Math.min(x0 + m - hi, x0 - lo);   // slide left, but never past the left edge
  else if (x0 < lo) x += lo - x0;
  return x;
}
const MONO = (size, bold = false) => `${bold ? '600 ' : ''}${size}px JetBrains Mono, monospace`;

// xlabel can be one string, or a list from longest to shortest: the first one that fits at full size is
// used (else the shortest one, shrunk to fit).
function pickLabel(ctx, labels, room, size) {
  const list = Array.isArray(labels) ? labels : [labels];
  ctx.font = MONO(size);
  return list.find(s => ctx.measureText(s).width <= room) || list[list.length - 1];
}
function axes(ctx, P, { xlabel = '', ylabel = '', xticks = null, yticks = null, grid = true } = {}) {
  const { X, Y, pad, w, h, xr, yr } = P;
  ctx.save();
  ctx.strokeStyle = C('border2'); ctx.lineWidth = 1;
  ctx.beginPath(); ctx.moveTo(pad.l, pad.t); ctx.lineTo(pad.l, h - pad.b); ctx.lineTo(w - pad.r, h - pad.b); ctx.stroke();
  ctx.fillStyle = C('muted'); ctx.font = '11px JetBrains Mono, monospace';
  if (xticks) { ctx.textAlign = 'center'; for (const [v, t] of xticks) { ctx.fillText(t, fitText(ctx, t, X(v), 11, MONO, false), h - pad.b + 15);
    if (grid) { ctx.strokeStyle = alpha(C('border2'), 0.4); ctx.beginPath(); ctx.moveTo(X(v), pad.t); ctx.lineTo(X(v), h - pad.b); ctx.stroke(); } } }
  if (yticks) { ctx.textAlign = 'right'; for (const [v, t] of yticks) { ctx.fillText(t, pad.l - 6, Y(v) + 4);
    if (grid) { ctx.strokeStyle = alpha(C('border2'), 0.4); ctx.beginPath(); ctx.moveTo(pad.l, Y(v)); ctx.lineTo(w - pad.r, Y(v)); ctx.stroke(); } } }
  ctx.textAlign = 'center';
  if (xlabel) { const s = pickLabel(ctx, xlabel, w - 6, 11); ctx.fillText(s, fitText(ctx, s, (pad.l + w - pad.r) / 2, 11, MONO), h - 4); }
  ctx.font = '11px JetBrains Mono, monospace';
  if (ylabel) { ctx.translate(12, (pad.t + h - pad.b) / 2); ctx.rotate(-Math.PI / 2); ctx.fillText(ylabel, 0, 0); }
  ctx.restore();
}
function dot(ctx, x, y, r, fill, stroke) {
  ctx.beginPath(); ctx.arc(x, y, r, 0, 2 * Math.PI);
  if (fill) { ctx.fillStyle = fill; ctx.fill(); }
  if (stroke) { ctx.strokeStyle = stroke; ctx.lineWidth = 1.5; ctx.stroke(); }
}
function text(ctx, s, x, y, color, align = 'left', size = 12, bold = false) {
  ctx.fillStyle = color; ctx.textAlign = align;
  ctx.fillText(s, fitText(ctx, s, x, size, sz => MONO(sz, bold)), y);
}
function vline(ctx, P, x, color, label, dash = []) {
  ctx.save(); ctx.strokeStyle = color; ctx.lineWidth = 2; ctx.setLineDash(dash);
  ctx.beginPath(); ctx.moveTo(P.X(x), P.pad.t); ctx.lineTo(P.X(x), P.h - P.pad.b); ctx.stroke(); ctx.restore();
  if (!label) return;
  ctx.font = MONO(12);   // label goes right of the line, or left of it if there is no room on the right
  const onLeft = P.X(x) + 5 + ctx.measureText(label).width > P.w - 3;
  text(ctx, label, onLeft ? P.X(x) - 5 : P.X(x) + 5, P.pad.t + 12, color, onLeft ? 'right' : 'left');
}
function histogram(values, lo, hi, bins) {
  const counts = new Array(bins).fill(0), bw = (hi - lo) / bins;
  for (const v of values) { const i = Math.floor((v - lo) / bw); if (i >= 0 && i < bins) counts[i]++; }
  return { counts, bw, lo, hi, bins };
}
function drawHist(ctx, P, H, color, density = false, n = 1) {
  ctx.fillStyle = alpha(color, 0.55); ctx.strokeStyle = color; ctx.lineWidth = 1;
  H.counts.forEach((c, i) => {
    const v = density ? c / (n * H.bw) : c; if (!v) return;
    const x0 = P.X(H.lo + i * H.bw), x1 = P.X(H.lo + (i + 1) * H.bw), y = P.Y(v), y0 = P.Y(0);
    ctx.fillRect(x0 + 0.5, y, x1 - x0 - 1, y0 - y); ctx.strokeRect(x0 + 0.5, y, x1 - x0 - 1, y0 - y);
  });
}

// ── redraw registry: every widget registers a draw function ──
const DRAWERS = [];
function register(fn) { DRAWERS.push(fn); fn(); }
function redrawAll() { DRAWERS.forEach(f => f()); }
let _rt; window.addEventListener('resize', () => { clearTimeout(_rt); _rt = setTimeout(redrawAll, 120); });

// ── animation loop helper: start/stop by id ──
const LOOPS = {};
function loop(id, stepFn, everyMs = 0) {
  stop(id); let last = 0;
  const tick = t => { if (!LOOPS[id]) return; if (t - last >= everyMs) { last = t; if (stepFn() === false) { stop(id); return; } } LOOPS[id] = requestAnimationFrame(tick); };
  LOOPS[id] = requestAnimationFrame(tick);
}
function stop(id) { if (LOOPS[id]) cancelAnimationFrame(LOOPS[id]); delete LOOPS[id]; }
const running = id => !!LOOPS[id];

// ── quiz ──
function buildQuiz(rootId, questions) {
  const root = document.getElementById(rootId); let score = 0, answered = 0;
  const scoreEl = document.createElement('p'); scoreEl.className = 'score';
  questions.forEach((q, qi) => {
    const card = document.createElement('div'); card.className = 'qcard';
    card.innerHTML = `<div class="qtext"><b>${qi + 1}.</b> ${q.q}</div><div class="opts"></div><div class="fb"></div>`;
    const opts = card.querySelector('.opts'), fb = card.querySelector('.fb');
    q.options.forEach(o => {
      const b = document.createElement('button'); b.className = 'btn'; b.textContent = o;
      b.onclick = () => {
        if (card.dataset.done) return; card.dataset.done = 1; answered++;
        const ok = o === q.answer; if (ok) score++;
        b.classList.add('on'); fb.className = 'fb ' + (ok ? 'ok' : 'no');
        fb.innerHTML = `<b>${ok ? '✓ Correct.' : '✗ Not quite — it\'s ' + q.answer + '.'}</b> ${q.why}`;
        scoreEl.textContent = `Score: ${score} / ${answered}` + (answered === questions.length ? (score === questions.length ? ' — perfect!' : '') : '');
      };
      opts.appendChild(b);
    });
    root.appendChild(card);
  });
  root.appendChild(scoreEl);
}
