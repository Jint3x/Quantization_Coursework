"""Looping 'alive' slides (previews + web/src/loops.gen.ts): python3 demos/make_loops.py
The full diagram is always visible; only soft highlights move on top of it, forever.
  slide03_loop.html  Как протича изводът: weights stream from VRAM for every token, token by token
  slide16_loop.html  Хардуерна и софтуерна квантизация: software lane stalls to unpack, hardware flows straight
"""
import base64, json, os

H = os.path.dirname(os.path.abspath(__file__))
W = os.path.join(H, "..", "web")
deck = os.path.join(W, "public", "deck")
dist = os.path.join(W, "node_modules", "gsap", "dist")
LIBS = open(os.path.join(dist, "gsap.min.js")).read() + "\n" + open(os.path.join(dist, "MotionPathPlugin.min.js")).read()
FONTS = "".join(
    f"@font-face{{font-family:'Sofia Sans';font-weight:{w};src:url(data:font/woff2;base64,"
    f"{base64.b64encode(open(os.path.join(deck, 'fonts', f'SofiaSans-{n}.woff2'), 'rb').read()).decode()}) format('woff2')}}"
    for n, w in (("Regular", 400), ("SemiBold", 600), ("Bold", 700), ("ExtraBold", 800)))

HELPERS = r"""
const D = svg.querySelector('#diagram');
const NS = 'http://www.w3.org/2000/svg';
function el(tag, attrs, parent = D, before = null) {
  const e = document.createElementNS(NS, tag);
  for (const k in attrs) e.setAttribute(k, attrs[k]);
  parent.insertBefore(e, before); return e;
}
function glowOver(target, color, pad = 6, rx = 14) {   // soft overlay on top of an element's box
  const b = target.getBBox();
  return el('rect', { x: b.x - pad, y: b.y - pad, width: b.width + 2 * pad, height: b.height + 2 * pad, rx, fill: color, opacity: 0 });
}

function dotEl(r, fill, stroke) { return el('circle', { r, cx: 0, cy: 0, fill, stroke: stroke || 'none', 'stroke-width': stroke ? 4 : 0, opacity: 0 }); }
function along(tl, dot, pts, dur, at) {        // move a dot along straight segments
  tl.set(dot, { x: pts[0][0], y: pts[0][1], opacity: 0.95 }, at)
    .to(dot, { motionPath: { path: pts.map(([x, y]) => ({ x, y })), curviness: 0 }, duration: dur, ease: 'none' }, at)
    .to(dot, { opacity: 0, duration: 0.15 }, '>');
}
function alongPath(tl, dot, path, dur, at) {   // move a dot along an existing SVG path
  tl.set(dot, { opacity: 0.95 }, at)
    .to(dot, { motionPath: { path, align: path, alignOrigin: [0.5, 0.5] }, duration: dur, ease: 'sine.inOut' }, at)
    .to(dot, { opacity: 0, duration: 0.15 }, '>');
}
function box(x, y, w, h, color, rx = 10) { return el('rect', { x, y, width: w, height: h, rx, fill: color, opacity: 0 }); }
const pulse = (tl, t, at, op = 0.35, d = 0.25) => tl.to(t, { opacity: op, duration: d, yoyo: true, repeat: 1, ease: 'sine.inOut' }, at);
"""
PAGE = r"""
gsap.registerPlugin(MotionPathPlugin);
const svg = document.querySelector('#slide svg');
function fit() { const k = Math.min(innerWidth / 1920, (innerHeight - 40) / 1080); document.getElementById('stage').style.transform = `scale(${k})`; }
addEventListener('resize', fit); fit();
"""

SLIDE03 = r"""
const CY = '#9AF2FF', WH = '#FFFFFF';
// 1) weights stream from VRAM to the layers, continuously (the cost of every token)
const rp = svg.querySelector('#read-path');
const flow = el('path', { d: rp.getAttribute('d'), fill: 'none', stroke: WH, 'stroke-width': 8, 'stroke-linecap': 'round',
                          'stroke-dasharray': '10 50', opacity: 0.6 }, D, svg.querySelector('#read-head'));
gsap.to(flow, { strokeDashoffset: -60, duration: 0.5, ease: 'none', repeat: -1 });
const vram = glowOver(svg.querySelector('#vram-weights'), WH, 0, 8);
gsap.to(vram, { opacity: 0.12, duration: 0.9, yoyo: true, repeat: -1, ease: 'sine.inOut' });

// 2) one token per cycle: through the layers -> logits -> t4 -> back along the loop; next decode step lights up
const slabs = [...svg.querySelectorAll('#layers rect')].map((r) => glowOver(r, WH, 0, 8));
const top = [...svg.querySelectorAll('#logits rect')].reduce((a, b) => (+b.getAttribute('height') > +a.getAttribute('height') ? b : a));
const topGlow = glowOver(top, WH, 3, 4);
const t4 = glowOver(svg.querySelector('#tok-next'), WH, 0, 12);
const loopPath = svg.querySelector('#loop path');
const dot = el('circle', { r: 11, cx: 0, cy: 0, fill: WH, opacity: 0 });
const steps = [1, 2, 3, 4].map((i) => glowOver(svg.querySelector(`#decode-${i} rect`), CY, 2, 16));
const CYCLE = 3.2;
let step = 0;
const tl = gsap.timeline({ repeat: -1, onRepeat: () => { step = (step + 1) % 4; } });
tl.to(slabs, { opacity: 0.35, duration: 0.25, stagger: 0.12, yoyo: true, repeat: 1, ease: 'sine.inOut' }, 0)
  .to(topGlow, { opacity: 0.45, duration: 0.25, yoyo: true, repeat: 1 }, 1.0)
  .to(t4, { opacity: 0.35, duration: 0.3, yoyo: true, repeat: 1 }, 1.3)
  .set(dot, { opacity: 0.9 }, 1.6)
  .to(dot, { motionPath: { path: loopPath, align: loopPath, alignOrigin: [0.5, 0.5] }, duration: 1.2, ease: 'sine.inOut' }, 1.6)
  .to(dot, { opacity: 0, duration: 0.2 }, 2.6)
  .add(() => { gsap.fromTo(steps[step], { opacity: 0.3 }, { opacity: 0, duration: CYCLE - 0.2, ease: 'sine.in' }); }, 1.4)
  .set({}, {}, CYCLE);
"""

SLIDE16 = r"""
const OR = '#FFB020', CY = '#9AF2FF';
function packet(n, w, color, cy, gap) {        // a row of small cells = one chunk of weights
  const g = el('g', {});
  const total = n * w + (n - 1) * gap;
  for (let i = 0; i < n; i++) el('rect', { x: i * (w + gap), y: cy - 13, width: w, height: 26, rx: 4, fill: color }, g);
  g.dataset.w = total; return g;
}
const SW = 460, HW = 850;                      // lane centre lines (diagram coordinates)
const gpuGlow = (cy, color) => el('rect', { x: 1000, y: cy - 70, width: 140, height: 140, rx: 22, fill: color, opacity: 0 });
const swGpu = gpuGlow(SW, CY), hwGpu = gpuGlow(HW, OR);
const unpackBox = el('rect', { x: 540, y: SW - 95, width: 330, height: 190, rx: 14, fill: '#FFFFFF', opacity: 0 });

// software lane: 4-bit chunk -> waits in "unpack" -> 16-bit chunk -> GPU (BF16). One chunk per 2.4 s.
const swIn = packet(4, 16, OR, SW, 4), swOut = packet(8, 8, CY, SW, 3);
gsap.set([swIn, swOut], { opacity: 0 });
gsap.timeline({ repeat: -1 })
  .fromTo(swIn, { x: 410, opacity: 0 }, { x: 455, opacity: 1, duration: 0.25 })
  .to(swIn, { x: 520, duration: 0.35, ease: 'none' })
  .to(swIn, { opacity: 0, duration: 0.15 })
  .to(unpackBox, { opacity: 0.12, duration: 0.3, yoyo: true, repeat: 3, ease: 'sine.inOut' }, '<')
  .fromTo(swOut, { x: 880, opacity: 0 }, { x: 890, opacity: 1, duration: 0.2 }, '+=0.05')
  .to(swOut, { x: 975, duration: 0.45, ease: 'none' })
  .to(swOut, { opacity: 0, duration: 0.15 })
  .to(swGpu, { opacity: 0.3, duration: 0.2, yoyo: true, repeat: 1 }, '<')
  .set({}, {}, 2.4);

// hardware lane: the 4-bit chunk goes straight into the FP4 core. One chunk per 0.8 s (three in flight).
for (let k = 0; k < 3; k++) {
  const p = packet(4, 16, OR, HW, 4);
  gsap.set(p, { opacity: 0 });
  gsap.timeline({ repeat: -1, delay: k * 0.8 })
    .fromTo(p, { x: 410, opacity: 0 }, { x: 455, opacity: 1, duration: 0.2 })
    .to(p, { x: 905, duration: 1.75, ease: 'none' })
    .to(p, { opacity: 0, duration: 0.15 })
    .to(hwGpu, { opacity: 0.3, duration: 0.18, yoyo: true, repeat: 1 }, '<')
    .set({}, {}, 2.4);
}
"""

SLIDE02 = r"""
const WH = '#FFFFFF', MINT = '#7CFFB2', CORAL = '#FF6B6B';
// training: data -> W -> loss, gradient flows back, W changes (mint cells flash). One step per 3.2 s.
const tW = [...svg.querySelectorAll('#train-W rect')].map((r) => glowOver(r, WH, 0, 4));
const upd = [1, 7, 8, 10, 13].map((i) => glowOver(svg.querySelectorAll('#train-W rect')[i], MINT, 3, 6));
const loss = glowOver(svg.querySelector('#train-loss'), CORAL, 0, 72);
const tDot = dotEl(11, WH), gDot = dotEl(12, CORAL);
const tt = gsap.timeline({ repeat: -1 });
along(tt, tDot, [[300, 520], [385, 520]], 0.45, 0);
pulse(tt, tW, 0.45, 0.25);
along(tt, tDot, [[605, 520], [690, 520]], 0.45, 0.9);
pulse(tt, loss, 1.3, 0.3);
alongPath(tt, gDot, svg.querySelector('#train-back path'), 1.0, 1.55);
tt.to(upd, { opacity: 0.85, duration: 0.25, stagger: 0.05, yoyo: true, repeat: 1 }, 2.55)
  .set({}, {}, 3.4);
// inference: prompt -> locked W -> token -> back into the input; W never changes. One token per 1.7 s.
const iW = glowOver(svg.querySelector('#infer-W'), WH, 0, 6);
const lock = glowOver(svg.querySelector('#infer-lock'), WH, 4, 14);
const tok = glowOver(svg.querySelector('#infer-token rect'), WH, 0, 14);
const iDot = dotEl(11, WH), lDot = dotEl(10, '#C3D6F7');
const it = gsap.timeline({ repeat: -1 });
along(it, iDot, [[1180, 520], [1265, 520]], 0.3, 0);
pulse(it, iW, 0.3, 0.15, 0.2);
pulse(it, lock, 0.3, 0.2, 0.2);
along(it, iDot, [[1485, 520], [1570, 520]], 0.3, 0.6);
pulse(it, tok, 0.9, 0.3, 0.2);
alongPath(it, lDot, svg.querySelector('#infer-loop path'), 0.65, 1.0);
it.set({}, {}, 1.7);
"""

SLIDE21 = r"""
const OR = '#FFB020', CY = '#9AF2FF', DARK = '#0B2A63';
// direct line: the original is evaluated as it is (cyan dashes flow continuously)
const d = svg.querySelector('#direct line') || svg.querySelector('#direct');
const flow = el('line', { x1: d.getAttribute('x1'), y1: d.getAttribute('y1'), x2: d.getAttribute('x2'), y2: d.getAttribute('y2'),
  stroke: '#FFFFFF', 'stroke-width': 6, 'stroke-linecap': 'round', 'stroke-dasharray': '8 52', opacity: 0.5 });
gsap.to(flow, { strokeDashoffset: -60, duration: 0.7, ease: 'none', repeat: -1 });
const rows = ['PPL', 'KLD', 'тестове'].map((t, i) => box(1555, 535 + i * 100, 240, 64, '#FFFFFF', 14));
function branch(kind, forkId, cy, joinFrom, joinTo, dwell, delay) {
  const dot = kind === 'awq' ? dotEl(13, OR) : dotEl(11, DARK, OR);
  const gpu = box(512, cy - 40, 88, 88, '#FFFFFF', 14);
  const stack = box(895, cy - 80, 190, 160, OR, 12);
  const tl = gsap.timeline({ repeat: -1, delay });
  alongPath(tl, dot, svg.querySelector(`#${forkId} path`), 0.6, 0);
  pulse(tl, gpu, 0.6, 0.2, dwell / 2);
  along(tl, dot, [[800, cy], [880, cy]], 0.35, 0.6 + dwell);
  pulse(tl, stack, 0.95 + dwell, 0.15, 0.3);
  along(tl, dot, [joinFrom, joinTo], 0.45, 1.3 + dwell);
  tl.to(rows, { opacity: 0.14, duration: 0.2, stagger: 0.15, yoyo: true, repeat: 1 }, 1.75 + dwell)
    .set({}, {}, 4.0);
}
branch('awq', 'fork-awq', 455, [1405, 455], [1520, 510], 1.2, 0);   // GPU + calibration: slower
branch('q4', 'fork-q4', 845, [1405, 845], [1520, 720], 0.3, 2.0);   // CPU, no data: faster
"""

SLIDE23 = r"""
const WH = '#FFFFFF', MINT = '#7CFFB2';
// one layer per cycle: data -> current layer -> search over 20 scales -> minimum kept -> 4-bit result -> next layer
const slabs = [3, 4, 5, 6, 7].map((i) => box(400, 300 + i * 58, 220, 46, WH, 8));
const bars = [...Array(20).keys()].map((i) => { const h = 50 + 200 * ((i - 12) / 12) ** 2; return box(766 + i * 24, 650 - h - 4, 24, h + 8, WH, 5); });
const best = box(770 + 12 * 24 - 8, 650 - 50 - 8, 32, 66, MINT, 6);
const check = glowOver(svg.querySelector('#search').lastElementChild, MINT, 8, 30);
const result = box(1390, 464, 240, 66, '#FFB020', 12);
const dot = dotEl(11, WH), back = dotEl(10, '#C3D6F7');
let layer = 0;
const tl = gsap.timeline({ repeat: -1, onRepeat: () => { layer = (layer + 1) % slabs.length; } });
along(tl, dot, [[290, 497], [385, 497]], 0.35, 0);
tl.add(() => { gsap.fromTo(slabs[layer], { opacity: 0.4 }, { opacity: 0, duration: 3.3, ease: 'sine.in' }); }, 0.35);
along(tl, dot, [[640, 497], [720, 497]], 0.35, 0.5);
tl.to(bars, { opacity: 0.25, duration: 0.12, stagger: 0.06, yoyo: true, repeat: 1 }, 0.85)
  .to(best, { opacity: 0.55, duration: 0.3, yoyo: true, repeat: 1 }, 2.15)
  .to(check, { opacity: 0.3, duration: 0.3, yoyo: true, repeat: 1 }, 2.15);
along(tl, dot, [[1305, 497], [1385, 497]], 0.35, 2.6);
pulse(tl, result, 2.95, 0.3);
alongPath(tl, back, svg.querySelector('#loop path'), 1.0, 3.2);
tl.set({}, {}, 4.4);
"""


SLIDE11 = r"""
const OR = '#FFB020', WH = '#FFFFFF';
const lineBox = (l) => { const x1 = +l.getAttribute('x1'), x2 = +l.getAttribute('x2'), y = +l.getAttribute('y1');
                         return box(x1 - 6, y - 9, x2 - x1 + 12, 18, OR, 9); };
const attrBox = (s, c, pad = 8) => box(+s.getAttribute('x') - pad, +s.getAttribute('y') - pad,
                                     +s.getAttribute('width') + 2 * pad, +s.getAttribute('height') + 2 * pad, c, 12);
// static: one scale, fixed in advance (calibration) - the ceiling stays lit while every token passes under it
const sG = [...svg.querySelectorAll('#st-bars rect')].map((r) => glowOver(r, WH, 0, 8));
const ceil = lineBox(svg.querySelector('#st-ceiling'));
const lock = glowOver(svg.querySelector('#st-scale'), WH, 8, 14);
// dynamic: each token gets its own scale the moment it arrives
const dk = [...svg.querySelector('#dy-bars').children];
const dG = [], dL = [], dS = [];
for (let i = 0; i + 2 < dk.length; i += 3) { dG.push(glowOver(dk[i], WH, 0, 8)); dL.push(lineBox(dk[i + 1])); dS.push(attrBox(dk[i + 2], WH, 6)); }
const formula = attrBox(svg.querySelector('#dy-formula'), WH, 10);
const STEP = 0.6, N = dG.length, END = 0.4 + N * STEP;
const tl = gsap.timeline({ repeat: -1 });
pulse(tl, lock, 0, 0.2, 0.3);
tl.to(ceil, { opacity: 0.35, duration: 0.3 }, 0.1).to(ceil, { opacity: 0, duration: 0.4 }, END);
for (let i = 0; i < N; i++) {
  const at = 0.4 + i * STEP;
  pulse(tl, sG[i], at, 0.3, 0.25);
  pulse(tl, dG[i], at, 0.3, 0.25);
  pulse(tl, dL[i], at + 0.1, 0.6, 0.25);
  pulse(tl, dS[i], at + 0.1, 0.18, 0.25);
  pulse(tl, formula, at, 0.07, 0.25);
}
tl.set({}, {}, END + 0.8);
"""

SLIDE13 = r"""
const WH = '#FFFFFF', MI = '#7CFFB2';
const attrBox = (s, c, pad = 8) => box(+s.getAttribute('x') - pad, +s.getAttribute('y') - pad,
                                     +s.getAttribute('width') + 2 * pad, +s.getAttribute('height') + 2 * pad, c, 14);
const docs = glowOver(svg.querySelector('#calib-data'), WH, 6, 12);
const d1 = dotEl(10, WH), d2 = dotEl(10, WH);
const layers = [...svg.querySelectorAll('#model rect')].map((r) => glowOver(r, WH, 0, 8));
const acts = [...svg.querySelectorAll('#act-bars rect')];
const aG = acts.map((r) => glowOver(r, WH, 0, 6));
const big = acts.map((r) => +r.getAttribute('width') > 300);
const rows = [...svg.querySelectorAll('#important rect')].map((r) => glowOver(r, MI, -2, 10));
const formula = attrBox(svg.querySelector('#f-objective'), WH, 12);
const tl = gsap.timeline({ repeat: -1 });
pulse(tl, docs, 0, 0.2, 0.3);
along(tl, d1, [[300, 510], [380, 510]], 0.4, 0.3);
tl.to(layers, { opacity: 0.35, duration: 0.2, stagger: 0.1, yoyo: true, repeat: 1, ease: 'sine.inOut' }, 0.7);
along(tl, d2, [[620, 510], [700, 510]], 0.4, 1.4);
acts.forEach((_, i) => pulse(tl, aG[i], 1.8 + i * 0.08, big[i] ? 0.5 : 0.15, big[i] ? 0.45 : 0.25));
tl.to(rows, { opacity: 0.3, duration: 0.35, yoyo: true, repeat: 1, ease: 'sine.inOut' }, 2.5);
pulse(tl, formula, 3.2, 0.1, 0.45);
tl.set({}, {}, 4.6);
"""

SLIDE15 = r"""
const WH = '#FFFFFF', MI = '#7CFFB2';
// one user: the KV cache is already as big as the weights
const w = glowOver(svg.querySelector('#bar-W rect'), WH, 4, 10);
const u1 = glowOver(svg.querySelector('#bar-kv1 rect'), WH, 4, 10);
// 32 users join one by one: every bar fills at its own bytes-per-user rate (BF16 > FP8 > NVFP4)
function fill(id) {
  const g = svg.querySelector('#' + id), r = g.querySelector('rect');
  const o = el('rect', { x: r.getAttribute('x'), y: r.getAttribute('y'), width: 0, height: r.getAttribute('height'),
                         rx: 8, fill: WH, opacity: 0 }, g, g.querySelector('text'));
  return [o, +r.getAttribute('width')];
}
const fills = ['bar-kv32', 'bar-kv32-fp8', 'bar-kv32-fp4'].map(fill);
const gains = ['#gain-fp8', '#gain-fp4'].map((s) => glowOver(svg.querySelector(s), MI, 2, 32));
const tl = gsap.timeline({ repeat: -1 });
pulse(tl, w, 0, 0.3, 0.3);
pulse(tl, u1, 0, 0.3, 0.3);
for (const [o, full] of fills) {
  tl.set(o, { attr: { width: 0 }, opacity: 0.3 }, 0.6)
    .to(o, { attr: { width: full }, duration: 2.8, ease: 'steps(32)' }, 0.6)
    .to(o, { opacity: 0, duration: 0.5 }, 4.6);
}
tl.to(gains, { opacity: 0.35, duration: 0.3, stagger: 0.2, yoyo: true, repeat: 1, ease: 'sine.inOut' }, 3.5);
tl.set({}, {}, 5.4);
"""


def page(n, title, js):
    svg = open(os.path.join(deck, f"{n:02d}.svg")).read()
    bg = open(os.path.join(deck, "background.svg")).read()
    return f"""<!DOCTYPE html><html lang="bg"><head><meta charset="utf-8"><title>Loop: {title}</title>
<style>{FONTS}
html,body{{margin:0;height:100%;background:#000;overflow:hidden;font-family:'Sofia Sans',sans-serif}}
#wrap{{position:fixed;inset:0 0 40px 0;display:flex;align-items:center;justify-content:center}}
#stage{{position:relative;width:1920px;height:1080px;flex:none;overflow:hidden}}
#stage>div,#stage>div>svg{{position:absolute;inset:0;width:1920px;height:1080px}}
#bar{{position:fixed;left:0;right:0;bottom:0;height:40px;color:#C3D6F7;font-size:18px;display:flex;align-items:center;justify-content:center}}
</style></head><body>
<div id="wrap"><div id="stage"><div>{bg}</div><div id="slide">{svg}</div></div></div>
<div id="bar">Slide {n} · {title} · looping preview (the full diagram stays visible)</div>
<script>{LIBS}</script><script>document.fonts.ready.then(() => {{ {PAGE}{HELPERS}
{js} }});</script></body></html>"""


LOOPS = ((2, "Обучение и извод", SLIDE02, "slide02_loop.html"),
                           (3, "Как протича изводът", SLIDE03, "slide03_loop.html"),
                           (16, "Хардуерна и софтуерна квантизация", SLIDE16, "slide16_loop.html"),
                           (21, "Последователност на работа", SLIDE21, "slide21_loop.html"),
                           (23, "Квантизиране с AWQ", SLIDE23, "slide23_loop.html"),
                           (11, "Статична и динамична квантизация", SLIDE11, "slide11_loop.html"),
                           (13, "Калибриране", SLIDE13, "slide13_loop.html"),
                           (15, "Квантизиране на KV кеша", SLIDE15, "slide15_loop.html"))
# Loops follow their slide by TITLE (slide numbers change when the deck is reordered).
_NUM = {s["title"]: s["n"] for s in json.load(open(os.path.join(deck, "manifest.json")))}
LOOPS = tuple((_NUM[title], title, js, f"slide{_NUM[title]:02d}_loop.html") for _, title, js, _ in LOOPS)
for n, title, js, name in LOOPS:
    out = os.path.join(H, name)
    open(out, "w").write(page(n, title, js))
    print(out)


# the website's loop module (same code): one function per slide, started when the slide is shown
ts = ["// generated by presentation/demos/make_loops.py - edit there, then run it again",
      "// @ts-nocheck", 'import { gsap } from "gsap";', 'import { MotionPathPlugin } from "gsap/MotionPathPlugin";',
      "gsap.registerPlugin(MotionPathPlugin);", "", "const LOOPS = {"]
for n, title, js, name in LOOPS:
    ts.append(f"  {n}: (svg) => {{ // {title}\n{HELPERS}\n{js}\n  }},")
ts += ["};", "",
       "/** Slides that loop continuously while they are on screen. */",
       "export const LOOPING = Object.keys(LOOPS).map(Number);", "",
       "/** Start the loop of slide n on its SVG; returns a function that stops it. */",
       "export function startLoop(n, svg) {",
       "  const f = LOOPS[n];",
       "  if (!f) return () => {};",
       "  const ctx = gsap.context(() => f(svg));",
       "  return () => ctx.kill();",
       "}", ""]
out = os.path.join(W, "src", "loops.gen.ts")
open(out, "w").write("\n".join(ts))
print(out)
