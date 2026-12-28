(() => {
'use strict';
const TARGET_SRC  = window.TELE_TARGET;
const WEIGHTS_SRC = window.TELE_WEIGHTS;
const N            = 120;
const LEVELS       = [15, 30, 60, 120];
const DISPLAY      = 480;
const GIF_SIZE     = 240;
const GIF_FPS      = 10;
const GIF_COLORS   = 64;
const MAX_PIXELS   = 1600000;
const PROX_WEIGHT  = 0.42;
const MIN_WEIGHT   = 0.32;
const GEN_QUOTA    = [1, 3, 4, 8];
const SWAP_ATTEMPTS = 34;
const RAD_START    = 6;
const RAD_DECAY    = 0.90;
const CFG_SCREEN = { hold0: 650, fwd: 7600, holdResult: 1100, back: 4200, stride: 2, finale: 900, lerp: 0.12 };
const CFG_GIF    = { hold0: 300, fwd: 2700, holdResult: 480,  back: 1300, stride: 2, finale: 380, lerp: 0.5  };
const $ = s => document.querySelector(s);
const clamp = (v, a, b) => v < a ? a : (v > b ? b : v);
const raf = () => new Promise(r => requestAnimationFrame(() => r()));
const view = $('#view');
const viewCtx = view.getContext('2d');
const dropEl = $('#drop');
const workingEl = $('#working');
const workingText = $('#workingText');
const barEl = $('#bar');
const hintEl = $('#hint');
const toastEl = $('#toast');
const fileInput = $('#file');
const btnPick = $('#pick'), btnReplay = $('#replay'), btnPng = $('#savePng'), btnGif = $('#saveGif');
let toastTimer = 0;
function toast(msg, ms = 2200) {
toastEl.textContent = msg;
toastEl.classList.add('show');
clearTimeout(toastTimer);
toastTimer = setTimeout(() => toastEl.classList.remove('show'), ms);
}
function makeCanvas(w, h) {
const c = document.createElement('canvas');
c.width = w; c.height = h;
return c;
}
function ctx2d(c) {
return c.getContext('2d', { willReadFrequently: true });
}
function loadImage(src) {
return new Promise((resolve, reject) => {
const im = new Image();
im.onload = () => resolve(im);
im.onerror = reject;
im.src = src;
});
}
function downloadBlob(blob, name) {
const a = document.createElement('a');
a.href = URL.createObjectURL(blob);
a.download = name;
document.body.appendChild(a);
a.click();
a.remove();
setTimeout(() => URL.revokeObjectURL(a.href), 15000);
}
function cropSquare(img, size) {
const w = img.naturalWidth || img.width;
const h = img.naturalHeight || img.height;
const side = Math.min(w, h);
const sx = (w - side) / 2, sy = (h - side) / 2;
let cur = Math.max(size, Math.min(side, 320));
let c = makeCanvas(cur, cur);
let g = ctx2d(c);
g.imageSmoothingEnabled = true;
g.imageSmoothingQuality = 'high';
g.drawImage(img, sx, sy, side, side, 0, 0, cur, cur);
while (cur > size) {
const next = Math.max(size, cur >> 1);
const c2 = makeCanvas(next, next);
const g2 = ctx2d(c2);
g2.imageSmoothingEnabled = true;
g2.imageSmoothingQuality = 'high';
g2.drawImage(c, 0, 0, cur, cur, 0, 0, next, next);
c = c2; cur = next;
}
return ctx2d(c).getImageData(0, 0, size, size).data;
}
let targetImg = null, weightsImg = null;
const C = {
srcImg: null, srcId: 0,
cache: new Map(),
levels: LEVELS, li: 0,
level: 0, ld: null, perm: null, cur: null, pos: null,
radius: RAD_START, gen: 0,
frames: [], finished: false, computing: false,
token: 0,
};
let ready = false;
let exporting = false;
const play = {
st: null, tl: null, running: false, rafId: 0, t0: 0, lastNow: 0,
};
function levelData(s) {
const key = s + '|' + C.srcId;
const hit = C.cache.get(key);
if (hit) return hit;
const sPix = cropSquare(C.srcImg, s);
const tPix = cropSquare(targetImg, s);
const wPix = cropSquare(weightsImg, s);
const n = s * s;
const wts = new Float32Array(n);
for (let i = 0; i < n; i++) {
const lum = (wPix[i * 4] + wPix[i * 4 + 1] + wPix[i * 4 + 2]) / 765;
wts[i] = 0.12 + 0.88 * lum;
}
const ld = { sPix, tPix, wts, prox: PROX_WEIGHT * 65025 / (s * s) };
C.cache.set(key, ld);
return ld;
}
function costAt(ld, s, ti, si) {
const t = ti * 4, p = si * 4;
const dr = ld.tPix[t]     - ld.sPix[p];
const dg = ld.tPix[t + 1] - ld.sPix[p + 1];
const db = ld.tPix[t + 2] - ld.sPix[p + 2];
const dc = dr * dr + dg * dg + db * db;
const dx = (ti % s) - (si % s);
const dy = ((ti / s) | 0) - ((si / s) | 0);
return dc * ld.wts[ti] + (dx * dx + dy * dy) * ld.prox;
}
function hungarian(ld, s) {
const n = s * s;
const cost = new Float64Array(n * n);
for (let i = 0; i < n; i++) {
const row = i * n;
for (let j = 0; j < n; j++) cost[row + j] = costAt(ld, s, i, j);
}
const u = new Float64Array(n + 1), v = new Float64Array(n + 1);
const p = new Int32Array(n + 1), way = new Int32Array(n + 1);
const minv = new Float64Array(n + 1), used = new Uint8Array(n + 1);
for (let i = 1; i <= n; i++) {
p[0] = i;
let j0 = 0;
minv.fill(Infinity);
used.fill(0);
do {
used[j0] = 1;
const i0 = p[j0];
let delta = Infinity, j1 = 0;
for (let j = 1; j <= n; j++) {
if (used[j]) continue;
const cur = cost[(i0 - 1) * n + (j - 1)] - u[i0] - v[j];
if (cur < minv[j]) { minv[j] = cur; way[j] = j0; }
if (minv[j] < delta) { delta = minv[j]; j1 = j; }
}
for (let j = 0; j <= n; j++) {
if (used[j]) { u[p[j]] += delta; v[j] -= delta; }
else minv[j] -= delta;
}
j0 = j1;
} while (p[j0] !== 0);
do {
const j1 = way[j0];
p[j0] = p[j1];
j0 = j1;
} while (j0 !== 0);
}
const perm = new Int32Array(n);
for (let j = 1; j <= n; j++) perm[p[j] - 1] = j - 1;
return perm;
}
function upscalePerm(prevPerm, prevS, s) {
const f = s / prevS;
const perm = new Int32Array(s * s);
for (let ty = 0; ty < s; ty++) {
const py = (ty / f) | 0, oy = ty - py * f;
for (let tx = 0; tx < s; tx++) {
const px = (tx / f) | 0, ox = tx - px * f;
const ps = prevPerm[py * prevS + px];
const sx = (ps % prevS) * f + ox;
const sy = (((ps / prevS) | 0) * f) + oy;
perm[ty * s + tx] = sy * s + sx;
}
}
return perm;
}
function refineGeneration() {
const s = C.level, n = s * s, ld = C.ld;
const perm = C.perm, cur = C.cur, pos = C.pos;
const rad = Math.max(1, Math.round(C.radius));
const span = rad * 2 + 1;
const attempts = SWAP_ATTEMPTS * n;
for (let it = 0; it < attempts; it++) {
const a = (Math.random() * n) | 0;
const ax = a % s, ay = (a / s) | 0;
let bx = ax + ((Math.random() * span) | 0) - rad;
let by = ay + ((Math.random() * span) | 0) - rad;
bx = bx < 0 ? 0 : (bx >= s ? s - 1 : bx);
by = by < 0 ? 0 : (by >= s ? s - 1 : by);
const b = by * s + bx;
if (a === b) continue;
const sa = perm[a], sb = perm[b];
const c1 = costAt(ld, s, b, sa);
const c2 = costAt(ld, s, a, sb);
const nw = c1 + c2;
const old = cur[a] + cur[b];
if (nw < old) {
perm[a] = sb; perm[b] = sa;
pos[sa] = b; pos[sb] = a;
cur[a] = c2; cur[b] = c1;
}
}
C.radius = Math.max(1.15, C.radius * RAD_DECAY);
}
function initLevel(s, first) {
const ld = levelData(s);
const n = s * s;
if (first) {
C.perm = hungarian(ld, s);
C.radius = RAD_START;
} else {
C.perm = upscalePerm(C.perm, C.level, s);
C.radius = RAD_START;
}
C.ld = ld;
C.level = s;
C.cur = new Float32Array(n);
C.pos = new Int32Array(n);
for (let ti = 0; ti < n; ti++) {
const si = C.perm[ti];
C.pos[si] = ti;
C.cur[ti] = costAt(ld, s, ti, si);
}
}
function pushFrame() {
C.frames.push({ level: C.level, perm: new Uint16Array(C.perm) });
}
const TOTAL_GENS = GEN_QUOTA.reduce((a, b) => a + b, 0);
function startCompute(img) {
if (!targetImg || !weightsImg) return;
C.token++;
stopPlayback();
ready = false;
C.computing = true;
C.finished = false;
C.frames = [];
C.cache.clear();
C.srcImg = img;
C.srcId++;
C.li = 0; C.level = 0; C.ld = null; C.perm = null; C.gen = 0;
workingEl.classList.remove('hide');
dropEl.classList.add('hide');
workingText.textContent = '正在寻找特乐…';
barEl.style.width = '0%';
hintEl.textContent = '正在把照片的像素重新排列…';
btnReplay.disabled = true;
btnPng.disabled = true;
btnGif.disabled = true;
computeSlice(C.token);
}
function computeSlice(token) {
if (token !== C.token) return;
const t0 = performance.now();
while (performance.now() - t0 < 12) {
if (!stepCompute()) break;
}
if (C.finished) {
finishCompute();
return;
}
requestAnimationFrame(() => computeSlice(token));
}
function stepCompute() {
if (C.finished) return false;
if (C.ld === null || C.level !== LEVELS[C.li]) {
initLevel(LEVELS[C.li], C.li === 0);
C.gen = 0;
}
const quota = GEN_QUOTA[C.li];
if (C.gen < quota) {
refineGeneration();
C.gen++;
pushFrame();
updateProgress();
return true;
}
if (C.li < LEVELS.length - 1) {
C.li++;
C.ld = null;
return true;
}
C.finished = true;
return false;
}
function updateProgress() {
let done = 0;
for (let i = 0; i < C.li; i++) done += GEN_QUOTA[i];
done += C.gen;
const pct = Math.min(100, Math.round(done / TOTAL_GENS * 100));
barEl.style.width = pct + '%';
}
function finishCompute() {
C.computing = false;
ready = true;
barEl.style.width = '100%';
workingEl.classList.add('hide');
btnReplay.disabled = false;
btnPng.disabled = false;
btnGif.disabled = false;
hintEl.textContent = '点画面可以重播 · 循环播放「显影 → 还原」';
startPlayback();
}
function makeState() {
return {
level: 0, ld: null, perm: null, pos: null,
x: null, y: null, buf: null, imgData: null, lerp: CFG_SCREEN.lerp,
};
}
function snapIdentity(st) {
st.level = N;
st.ld = levelData(N);
const n = N * N;
const ident = new Int32Array(n);
for (let i = 0; i < n; i++) ident[i] = i;
st.perm = ident;
st.pos = ident;
st.x = new Float32Array(n);
st.y = new Float32Array(n);
for (let si = 0; si < n; si++) {
st.x[si] = si % N;
st.y[si] = (si / N) | 0;
}
}
function switchLevel(st, to) {
const from = st.level;
if (!from || from === to) {
if (!st.level) { st.level = to; st.ld = levelData(to); }
return;
}
const nx = new Float32Array(to * to);
const ny = new Float32Array(to * to);
if (to > from) {
for (let si = 0; si < to * to; si++) {
const cx = si % to, cy = (si / to) | 0;
const csi = ((cy >> 1) * from) + (cx >> 1);
nx[si] = st.x[csi] * 2 + (cx & 1);
ny[si] = st.y[csi] * 2 + (cy & 1);
}
} else {
for (let ci = 0; ci < to * to; ci++) {
const cx = ci % to, cy = (ci / to) | 0;
const fi = (cy * 2) * from + (cx * 2);
nx[ci] = st.x[fi] / 2;
ny[ci] = st.y[fi] / 2;
}
}
st.x = nx; st.y = ny;
st.level = to;
st.ld = levelData(to);
}
function applyPerm(st, level, perm, snap) {
if (level !== st.level) switchLevel(st, level);
const n = level * level;
st.perm = perm;
const pos = new Int32Array(n);
for (let ti = 0; ti < n; ti++) pos[perm[ti]] = ti;
st.pos = pos;
if (snap) {
st.x = new Float32Array(n);
st.y = new Float32Array(n);
for (let si = 0; si < n; si++) {
const t = pos[si];
st.x[si] = t % level;
st.y[si] = (t / level) | 0;
}
}
}
function fillBlock(buf, D, px, py, cell, sPix, si) {
px = clamp(px, 0, D - cell);
py = clamp(py, 0, D - cell);
const r = sPix[si * 4], g = sPix[si * 4 + 1], b = sPix[si * 4 + 2];
for (let y = py; y < py + cell; y++) {
let o = (y * D + px) * 4;
for (let x = 0; x < cell; x++) {
buf[o] = r; buf[o + 1] = g; buf[o + 2] = b; buf[o + 3] = 255;
o += 4;
}
}
}
function renderState(st, D, buf, animate) {
const s = st.level, n = s * s, cell = D / s;
const sPix = st.ld.sPix;
buf.fill(0);
if (!animate) {
for (let ti = 0; ti < n; ti++) {
fillBlock(buf, D, (ti % s) * cell, ((ti / s) | 0) * cell, cell, sPix, st.perm[ti]);
}
return;
}
const k = st.lerp;
for (let si = 0; si < n; si++) {
const t = st.pos[si];
const tx = t % s, ty = (t / s) | 0;
let ax = st.x[si], ay = st.y[si];
ax += (tx - ax) * k;
ay += (ty - ay) * k;
if (Math.abs(tx - ax) < 0.01) ax = tx;
if (Math.abs(ty - ay) < 0.01) ay = ty;
st.x[si] = ax; st.y[si] = ay;
fillBlock(buf, D, Math.floor(ax * cell), Math.floor(ay * cell), cell, sPix, si);
}
}
function buildTimeline(cfg) {
const frames = C.frames;
const n = N * N;
const ident = new Int32Array(n);
for (let i = 0; i < n; i++) ident[i] = i;
const segs = [];
segs.push({ level: N, perm: ident, dur: cfg.hold0, snap: true });
const wOf = f => Math.max(MIN_WEIGHT, Math.pow(f.level / N, 1.6));
let fw = frames.map(wOf);
let fwSum = fw.reduce((a, b) => a + b, 0);
for (let i = 0; i < frames.length; i++) {
segs.push({ level: frames[i].level, perm: frames[i].perm, dur: fw[i] / fwSum * cfg.fwd });
}
const last = frames[frames.length - 1];
segs.push({ level: last.level, perm: last.perm, dur: cfg.holdResult });
const revIdx = [];
for (let i = frames.length - 1; i >= 0; i -= cfg.stride) revIdx.push(i);
if (revIdx[revIdx.length - 1] !== 0) revIdx.push(0);
const rw = revIdx.map(i => wOf(frames[i]));
const rwSum = rw.reduce((a, b) => a + b, 0);
for (let k = 0; k < revIdx.length; k++) {
const f = frames[revIdx[k]];
segs.push({ level: f.level, perm: f.perm, dur: rw[k] / rwSum * cfg.back });
}
segs.push({ level: N, perm: ident, dur: cfg.finale });
let acc = 0;
for (const s of segs) { s.start = acc; acc += s.dur; }
return { segs, total: acc };
}
function segmentAt(tl, t) {
const segs = tl.segs;
let lo = 0, hi = segs.length - 1;
while (lo < hi) {
const mid = (lo + hi + 1) >> 1;
if (segs[mid].start <= t) lo = mid; else hi = mid - 1;
}
return segs[lo];
}
function advanceState(st, tl, t, first) {
const seg = segmentAt(tl, t);
applyPerm(st, seg.level, seg.perm, first || !!seg.snap);
return seg;
}
function startPlayback() {
if (!C.frames.length || C.computing) return;
stopPlayback();
const st = makeState();
st.lerp = CFG_SCREEN.lerp;
snapIdentity(st);
st.imgData = new ImageData(DISPLAY, DISPLAY);
st.buf = st.imgData.data;
const tl = buildTimeline(CFG_SCREEN);
play.st = st;
play.tl = tl;
play.running = true;
play.t0 = performance.now();
const tick = now => {
if (!play.running) return;
let t = (now - play.t0) % tl.total;
const seg = segmentAt(tl, t);
applyPerm(st, seg.level, seg.perm, t < 5 || !!seg.snap);
renderState(st, DISPLAY, st.buf, true);
viewCtx.putImageData(st.imgData, 0, 0);
play.rafId = requestAnimationFrame(tick);
};
play.rafId = requestAnimationFrame(tick);
}
function stopPlayback() {
play.running = false;
if (play.rafId) cancelAnimationFrame(play.rafId);
play.rafId = 0;
}
function savePNG() {
if (!ready) return;
const last = C.frames[C.frames.length - 1];
const st = makeState();
st.level = last.level;
st.ld = levelData(last.level);
st.perm = last.perm;
const buf = new Uint8ClampedArray(DISPLAY * DISPLAY * 4);
renderState(st, DISPLAY, buf, false);
const c = makeCanvas(DISPLAY, DISPLAY);
ctx2d(c).putImageData(new ImageData(buf, DISPLAY, DISPLAY), 0, 0);
c.toBlob(b => {
if (b) downloadBlob(b, '特乐显示器.png');
else toast('保存失败，请再试一次');
}, 'image/png');
toast('图片已保存');
}
function quantize(rgba, maxColors) {
const colors = [];
for (let i = 0; i < rgba.length; i += 4) colors.push([rgba[i], rgba[i + 1], rgba[i + 2]]);
let boxes = [{ colors }];
const info = box => {
let rmin = 255, rmax = 0, gmin = 255, gmax = 0, bmin = 255, bmax = 0;
for (const c of box.colors) {
if (c[0] < rmin) rmin = c[0]; if (c[0] > rmax) rmax = c[0];
if (c[1] < gmin) gmin = c[1]; if (c[1] > gmax) gmax = c[1];
if (c[2] < bmin) bmin = c[2]; if (c[2] > bmax) bmax = c[2];
}
const ranges = [rmax - rmin, gmax - gmin, bmax - bmin];
let ch = 0;
if (ranges[1] > ranges[ch]) ch = 1;
if (ranges[2] > ranges[ch]) ch = 2;
return { ch, range: ranges[ch] };
};
while (boxes.length < maxColors) {
let bi = -1, best = 0, bestCh = 0;
for (let i = 0; i < boxes.length; i++) {
if (boxes[i].colors.length < 2) continue;
const inf = info(boxes[i]);
const score = inf.range * Math.pow(boxes[i].colors.length, 0.25);
if (score > best) { best = score; bi = i; bestCh = inf.ch; }
}
if (bi < 0 || best <= 0) break;
const box = boxes[bi];
box.colors.sort((a, b) => a[bestCh] - b[bestCh]);
const mid = box.colors.length >> 1;
boxes.splice(bi, 1,
{ colors: box.colors.slice(0, mid) },
{ colors: box.colors.slice(mid) }
);
}
return boxes.map(b => {
let r = 0, g = 0, bl = 0;
for (const c of b.colors) { r += c[0]; g += c[1]; bl += c[2]; }
const n = b.colors.length || 1;
return [Math.round(r / n), Math.round(g / n), Math.round(bl / n)];
});
}
function buildLut(palette) {
const lut = new Uint8Array(32768);
const pal = palette.map(c => [(c[0] & 248) + 4, (c[1] & 248) + 4, (c[2] & 248) + 4]);
for (let i = 0; i < 32768; i++) {
const r = (i >> 10) & 31, g = (i >> 5) & 31, b = i & 31;
let best = 0, bd = Infinity;
for (let j = 0; j < pal.length; j++) {
const dr = r - (pal[j][0] >> 3), dg = g - (pal[j][1] >> 3), db = b - (pal[j][2] >> 3);
const d = dr * dr * 3 + dg * dg * 4 + db * db * 2;
if (d < bd) { bd = d; best = j; }
}
lut[i] = best;
}
return lut;
}
function lzwEncode(indices, minCode) {
const clear = 1 << minCode;
const eoi = clear + 1;
let codeSize = minCode + 1;
let next = eoi + 1;
const dict = new Map();
const out = [];
let acc = 0, accBits = 0;
const emit = (code, size) => {
acc |= code << accBits;
accBits += size;
while (accBits >= 8) {
out.push(acc & 255);
acc >>= 8;
accBits -= 8;
}
};
emit(clear, codeSize);
let prefix = indices[0];
for (let i = 1; i < indices.length; i++) {
const c = indices[i];
const key = (prefix << 8) | c;
const hit = dict.get(key);
if (hit !== undefined) { prefix = hit; continue; }
emit(prefix, codeSize);
if (next < 4096) {
dict.set(key, next);
next++;
if (next > (1 << codeSize) && codeSize < 12) codeSize++;
} else {
emit(clear, codeSize);
dict.clear();
next = eoi + 1;
codeSize = minCode + 1;
}
prefix = c;
}
emit(prefix, codeSize);
emit(eoi, codeSize);
if (accBits > 0) out.push(acc & 255);
return new Uint8Array(out);
}
function encodeGIF(frames, w, h, palette, delayCs) {
let exp = 1;
while ((1 << exp) < palette.length) exp++;
const tableSize = 1 << exp;
const bytes = [];
const push = (...a) => { for (const v of a) bytes.push(v); };
const ascii = str => { for (let i = 0; i < str.length; i++) bytes.push(str.charCodeAt(i)); };
ascii('GIF89a');
push(w & 255, (w >> 8) & 255, h & 255, (h >> 8) & 255);
push(0x80 | 0x70 | (exp - 1), 0, 0);
for (let i = 0; i < tableSize; i++) {
const c = palette[i] || [0, 0, 0];
push(c[0] & 255, c[1] & 255, c[2] & 255);
}
push(0x21, 0xFF, 0x0B); ascii('NETSCAPE2.0'); push(0x03, 0x01, 0x00, 0x00, 0x00);
const minCode = Math.max(2, exp);
for (const idx of frames) {
push(0x21, 0xF9, 0x04, 0x04, delayCs & 255, (delayCs >> 8) & 255, 0, 0);
push(0x2C, 0, 0, 0, 0, w & 255, (w >> 8) & 255, h & 255, (h >> 8) & 255, 0);
push(minCode);
const data = lzwEncode(idx, minCode);
for (let i = 0; i < data.length; i += 255) {
const len = Math.min(255, data.length - i);
push(len);
for (let j = 0; j < len; j++) push(data[i + j]);
}
push(0);
}
push(0x3B);
return new Blob([new Uint8Array(bytes)], { type: 'image/gif' });
}
async function exportGif() {
if (!ready || C.computing || exporting) return;
exporting = true;
btnGif.disabled = true;
btnGif.textContent = '生成中…';
const oldHint = hintEl.textContent;
hintEl.textContent = '正在生成 GIF，请稍等几秒…';
await raf();
try {
const srcRGBA = cropSquare(C.srcImg, 96);
const palette = quantize(srcRGBA, GIF_COLORS);
const lut = buildLut(palette);
const cfg = CFG_GIF;
const tl = buildTimeline(cfg);
const st = makeState();
st.lerp = cfg.lerp;
snapIdentity(st);
st.imgData = new ImageData(GIF_SIZE, GIF_SIZE);
st.buf = st.imgData.data;
const dt = 1000 / GIF_FPS;
const totalFrames = Math.max(2, Math.round(tl.total / dt));
const gifFrames = [];
let prev = null, lastIdx = 0;
for (let f = 0; f < totalFrames; f++) {
const t = Math.min(tl.total - 0.001, f * dt);
const seg = segmentAt(tl, t);
applyPerm(st, seg.level, seg.perm, f === 0 || !!seg.snap);
renderState(st, GIF_SIZE, st.buf, true);
const idx = new Uint8Array(GIF_SIZE * GIF_SIZE);
const buf = st.buf;
for (let p = 0, q = 0; p < idx.length; p++, q += 4) {
idx[p] = lut[((buf[q] >> 3) << 10) | ((buf[q + 1] >> 3) << 5) | (buf[q + 2] >> 3)];
}
if (prev && idx.length === prev.length) {
let same = true;
for (let p = 0; p < idx.length; p++) if (idx[p] !== prev[p]) { same = false; break; }
if (same) continue;
}
gifFrames.push(idx);
prev = idx;
lastIdx = f;
if ((f & 3) === 0) await raf();
}
const blob = encodeGIF(gifFrames, GIF_SIZE, GIF_SIZE, palette, Math.round(100 / GIF_FPS));
downloadBlob(blob, '特乐显示器.gif');
toast('GIF 已生成（' + gifFrames.length + ' 帧）');
} catch (err) {
console.error(err);
toast('生成 GIF 失败，请再试一次');
} finally {
exporting = false;
btnGif.disabled = false;
btnGif.textContent = '导出 GIF';
hintEl.textContent = oldHint;
}
}
function readImageFile(file) {
if (!file || !/^image\//.test(file.type || '')) {
toast('请选择一张图片');
return;
}
const url = URL.createObjectURL(file);
const im = new Image();
im.onload = () => {
URL.revokeObjectURL(url);
startCompute(im);
};
im.onerror = () => {
URL.revokeObjectURL(url);
toast('这张图片读不出来，换一张试试');
};
im.src = url;
}
function pickFile() {
fileInput.value = '';
fileInput.click();
}
btnPick.addEventListener('click', pickFile);
btnReplay.addEventListener('click', () => {
if (ready && !C.computing && !exporting) startPlayback();
});
btnPng.addEventListener('click', savePNG);
btnGif.addEventListener('click', exportGif);
fileInput.addEventListener('change', e => {
const f = e.target.files && e.target.files[0];
if (f) readImageFile(f);
});
dropEl.addEventListener('click', pickFile);
['dragenter', 'dragover'].forEach(ev => {
window.addEventListener(ev, e => {
e.preventDefault();
if (!C.computing) dropEl.style.transform = 'scale(1.01)';
});
});
['dragleave', 'drop'].forEach(ev => {
window.addEventListener(ev, e => {
e.preventDefault();
dropEl.style.transform = '';
});
});
window.addEventListener('drop', e => {
const dt = e.dataTransfer;
if (!dt) return;
const f = (dt.files && dt.files[0]) ||
(dt.items && [...dt.items].find(it => it.kind === 'file')?.getAsFile());
if (f) readImageFile(f);
});
window.addEventListener('paste', e => {
const cd = e.clipboardData;
if (!cd) return;
let f = cd.files && cd.files[0];
if (!f && cd.items) {
for (const it of cd.items) {
if (it.kind === 'file' && /^image\//.test(it.type)) { f = it.getAsFile(); break; }
}
}
if (f) { e.preventDefault(); readImageFile(f); }
});
view.addEventListener('click', () => {
if (ready && !C.computing && !exporting) startPlayback();
});
(async function boot() {
try {
[targetImg, weightsImg] = await Promise.all([loadImage(TARGET_SRC), loadImage(WEIGHTS_SRC)]);
viewCtx.fillStyle = '#ece5d8';
viewCtx.fillRect(0, 0, DISPLAY, DISPLAY);
} catch (err) {
console.error(err);
toast('素材加载失败，请刷新页面');
}
})();
})();
