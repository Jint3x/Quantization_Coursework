"""Looping 'alive' previews (not on the website yet): python3 demos/make_loops.py
The full diagram is always visible; only soft highlights move on top of it, forever.
  slide03_loop.html  Как протича изводът: weights stream from VRAM for every token, token by token
  slide16_loop.html  Хардуерна и софтуерна квантизация: software lane stalls to unpack, hardware flows straight
"""
import base64, os

H = os.path.dirname(os.path.abspath(__file__))
W = os.path.join(H, "..", "web")
deck = os.path.join(W, "public", "deck")
dist = os.path.join(W, "node_modules", "gsap", "dist")
LIBS = open(os.path.join(dist, "gsap.min.js")).read() + "\n" + open(os.path.join(dist, "MotionPathPlugin.min.js")).read()
FONTS = "".join(
    f"@font-face{{font-family:'Sofia Sans';font-weight:{w};src:url(data:font/woff2;base64,"
    f"{base64.b64encode(open(os.path.join(deck, 'fonts', f'SofiaSans-{n}.woff2'), 'rb').read()).decode()}) format('woff2')}}"
    for n, w in (("Regular", 400), ("SemiBold", 600), ("Bold", 700), ("ExtraBold", 800)))

COMMON = r"""
gsap.registerPlugin(MotionPathPlugin);
const svg = document.querySelector('#slide svg');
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
<script>{LIBS}</script><script>document.fonts.ready.then(() => {{ {COMMON}
{js} }});</script></body></html>"""


for n, title, js, name in ((3, "Как протича изводът", SLIDE03, "slide03_loop.html"),
                           (16, "Хардуерна и софтуерна квантизация", SLIDE16, "slide16_loop.html")):
    out = os.path.join(H, name)
    open(out, "w").write(page(n, title, js))
    print(out)
