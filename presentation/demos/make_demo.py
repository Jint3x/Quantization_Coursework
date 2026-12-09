"""Builds a standalone animation preview (one HTML file, everything inline): python3 demos/make_demo.py
Not part of the website. Slide 6 = Основна стъпка на квантизацията."""
import base64, os
H = os.path.dirname(os.path.abspath(__file__))
W = os.path.join(H, "..", "web")
deck = os.path.join(W, "public", "deck")
svg = open(os.path.join(deck, "06.svg")).read()
bg = open(os.path.join(deck, "background.svg")).read()
gsap = open(os.path.join(W, "node_modules", "gsap", "dist", "gsap.min.js")).read()
fonts = "".join(
    f"@font-face{{font-family:'Sofia Sans';font-weight:{w};src:url(data:font/woff2;base64,"
    f"{base64.b64encode(open(os.path.join(deck, 'fonts', f'SofiaSans-{n}.woff2'), 'rb').read()).decode()}) format('woff2')}}"
    for n, w in (("Regular", 400), ("SemiBold", 600), ("Bold", 700), ("ExtraBold", 800)))

JS = r"""
const svg = document.querySelector('#slide svg');
const $ = (id) => svg.querySelector('#' + id);

// wrap each row's cells (box + value) into one <g> per column, so a column moves as one piece
function columns(row) {
  const groups = new Map();
  [...row.children].forEach((el) => {
    if (el.tagName === 'svg' && el.getAttribute('x') < 330) return;          // row label (TeX)
    const b = el.getBBox(); const key = Math.round((b.x + b.width / 2) / 60);
    if (!groups.has(key)) groups.set(key, []);
    groups.get(key).push(el);
  });
  return [...groups.keys()].sort((a, b) => a - b).map((k) => {
    const g = document.createElementNS('http://www.w3.org/2000/svg', 'g');
    row.insertBefore(g, groups.get(k)[0]); groups.get(k).forEach((el) => g.appendChild(el)); return g;
  });
}
const qCols = columns($('row-q')), whCols = columns($('row-wh'));
const errBars = [...$('row-err').querySelectorAll(':scope > rect')];
const errLabel = $('row-err').querySelector(':scope > svg');
const later = ['f-scale', 'f-quant', 'lbl-q', 'f-dequant', 'lbl-wh'].map($);

const tl = gsap.timeline({ paused: true })
  // first frame = full diagram; dip everything below the weights
  .to([...later, ...qCols, ...whCols, ...errBars, errLabel], { opacity: 0, duration: 0.35, ease: 'sine.in' })
  // 1) scale, then the quantize formula
  .to($('f-scale'), { opacity: 1, duration: 0.6, ease: 'sine.out' }, '+=0.2')
  .to($('f-quant'), { opacity: 1, duration: 0.6, ease: 'sine.out' }, '-=0.2')
  // 2) each weight drops down and becomes its 4-bit integer
  .to($('lbl-q'), { opacity: 1, duration: 0.4 })
  .fromTo(qCols, { opacity: 0, y: -50 }, { opacity: 1, y: 0, duration: 0.7, ease: 'power2.out', stagger: 0.12 }, '<')
  // 3) dequantize formula, then ŵ drops down from q
  .to([$('f-dequant'), $('lbl-wh')], { opacity: 1, duration: 0.5, ease: 'sine.out' }, '+=0.2')
  .fromTo(whCols, { opacity: 0, y: -50 }, { opacity: 1, y: 0, duration: 0.7, ease: 'power2.out', stagger: 0.12 }, '<0.2')
  // 4) the error |w − ŵ| grows per column
  .to(errLabel, { opacity: 1, duration: 0.4 }, '+=0.15')
  .fromTo(errBars, { scaleX: 0, transformOrigin: '0% 50%' }, { scaleX: 1, duration: 0.6, ease: 'power2.out', stagger: 0.08 }, '<')
  // last frame = full diagram again
  .set([...later, ...qCols, ...whCols, ...errBars, errLabel], { clearProps: 'opacity,transform' });
tl.progress(1);  // built paused, shown at its end = the full diagram

const status = document.getElementById('status');
async function loop() {
  for (;;) {
    status.textContent = 'full diagram'; await new Promise((r) => setTimeout(r, 2000));
    status.textContent = 'animation'; tl.restart(); await new Promise((r) => tl.eventCallback('onComplete', r));
    status.textContent = 'full diagram (end)'; await new Promise((r) => setTimeout(r, 2500));
  }
}
function fit() { const k = Math.min(innerWidth / 1920, (innerHeight - 40) / 1080); document.getElementById('stage').style.transform = `scale(${k})`; }
addEventListener('resize', fit); fit();
document.fonts.ready.then(loop);
"""

html = f"""<!DOCTYPE html><html lang="bg"><head><meta charset="utf-8"><title>Анимация: Основна стъпка на квантизацията</title>
<style>{fonts}
html,body{{margin:0;height:100%;background:#000;overflow:hidden;font-family:'Sofia Sans',sans-serif}}
#wrap{{position:fixed;inset:0 0 40px 0;display:flex;align-items:center;justify-content:center}}
#stage{{position:relative;width:1920px;height:1080px;flex:none;overflow:hidden}}
#stage>div,#stage svg{{position:absolute;inset:0;width:1920px;height:1080px}}
#bar{{position:fixed;left:0;right:0;bottom:0;height:40px;color:#C3D6F7;font-size:18px;display:flex;align-items:center;justify-content:center;gap:16px}}
</style></head><body>
<div id="wrap"><div id="stage"><div>{bg}</div><div id="slide">{svg}</div></div></div>
<div id="bar">Slide 6 · Основна стъпка на квантизацията · loops: full → animation → full · <b id="status"></b></div>
<script>{gsap}</script><script>{JS}</script></body></html>"""
out = os.path.join(H, "slide06_animation.html")
open(out, "w").write(html)
print(out, len(html) // 1024, "KB")
