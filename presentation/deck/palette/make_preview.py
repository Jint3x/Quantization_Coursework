# Generates palette preview HTML: 3 candidate palettes, each as sample slide (normal + projector sim).
import json, math, random

PALETTES = {
  "A": dict(name="A · Дълбок океан", bg0="#0C2152", bg1="#050E26", line="#2F6BFF", text="#F4F7FF", sub="#9DB2DC",
            orig="#5CC8FF", quant="#FFC857", err="#FF5D73", good="#4BE3A3", grid="#6F86B8"),
  "B": dict(name="B · Електрик", bg0="#16206A", bg1="#080B30", line="#6C7CFF", text="#FFFFFF", sub="#A9B0E8",
            orig="#4DE1FF", quant="#FFE45C", err="#FF4FA3", good="#9BF26B", grid="#7B83C9"),
  "C": dict(name="C · Чертеж (blueprint)", bg0="#164A9C", bg1="#0B2A63", line="#8CB8FF", text="#FFFFFF", sub="#C3D6F7",
            orig="#9AF2FF", quant="#FFB020", err="#FF6B6B", good="#7CFFB2", grid="#B5CCF2"),
}
ROLES = [("orig","Оригинал (BF16)"),("quant","Квантизирано"),("err","Грешка / outlier"),("good","Печалба"),("grid","Решетка / оси"),("sub","Вторичен текст")]

def lines_svg(p, seed):
    rnd = random.Random(seed); out=[]
    # stray lines concentrated near corners/edges, center kept clean
    for i in range(18):
        corner = rnd.choice([(0,0),(1920,0),(0,1080),(1920,1080)])
        x0 = corner[0] + rnd.uniform(-200,200); y0 = corner[1] + rnd.uniform(-150,150)
        ang = rnd.uniform(0, 2*math.pi); L = rnd.uniform(500,1100)
        x1 = x0 + L*math.cos(ang); y1 = y0 + L*math.sin(ang)
        cx = (x0+x1)/2 + rnd.uniform(-250,250); cy = (y0+y1)/2 + rnd.uniform(-250,250)
        op = rnd.uniform(0.35,0.7); w = rnd.choice([2,3,4])
        d=f'M{x0:.0f},{y0:.0f} Q{cx:.0f},{cy:.0f} {x1:.0f},{y1:.0f}'
        out.append(f'<path d="{d}" stroke="{p["line"]}" stroke-width="{w*5}" fill="none" opacity="{op*0.18:.2f}"/>')
        out.append(f'<path d="{d}" stroke="{p["line"]}" stroke-width="{w}" fill="none" opacity="{op:.2f}"/>')
    for i in range(10):  # small nodes on lines
        x = rnd.choice([rnd.uniform(0,420), rnd.uniform(1500,1920)]); y = rnd.uniform(0,1080)
        out.append(f'<circle cx="{x:.0f}" cy="{y:.0f}" r="7" fill="{p["line"]}" opacity="0.8"/>')
    return "\n".join(out)

def slide_svg(key):
    p = PALETTES[key]
    W = [0.42,-0.17,0.08,1.95,-0.66,0.31,-0.05]   # sample row (fig 5)
    x0, x1, y = 260, 1660, 640
    def X(v, vmax): return x0 + (v+vmax)/(2*vmax)*(x1-x0)
    parts = []
    # top number line: true weights (cyan) above, ticks of INT4 grid with outlier-stretched scale
    smax = 8.0; s = smax/7
    for k in range(-7,8):
        xx = X(k*s, smax)
        parts.append(f'<line x1="{xx:.0f}" y1="{y-26}" x2="{xx:.0f}" y2="{y+26}" stroke="{p["grid"]}" stroke-width="4"/>')
    for k in (-7,0,7):
        parts.append(f'<text x="{X(k*s,smax):.0f}" y="{y+100}" fill="{p["sub"]}" font-size="48" text-anchor="middle">{k:+d}'.replace("+0","0")+'</text>')
    parts.append(f'<line x1="{x0-40}" y1="{y}" x2="{x1+40}" y2="{y}" stroke="{p["grid"]}" stroke-width="4"/>')
    for w in W:
        q = round(w/s)*s
        xa, xb = X(w,smax), X(q,smax)
        col = p["err"] if round(w/s)==0 else p["quant"]
        parts.append(f'<circle cx="{xa:.0f}" cy="{y-170}" r="20" fill="{p["orig"]}"/>')
        parts.append(f'<path d="M{xa:.0f},{y-145} L{xb:.0f},{y-40}" stroke="{p["sub"]}" stroke-width="3" stroke-dasharray="8 8" opacity="0.8"/>')
        parts.append(f'<circle cx="{xb:.0f}" cy="{y}" r="22" fill="{col}" stroke="{p["bg1"]}" stroke-width="4"/>')
    # outlier
    xo = X(8.0,smax)
    parts.append(f'<circle cx="{xo:.0f}" cy="{y-170}" r="30" fill="{p["err"]}"/>')
    parts.append(f'<text x="{xo:.0f}" y="{y-225}" fill="{p["err"]}" font-size="48" font-weight="700" text-anchor="middle">8,0</text>')
    # zero bucket highlight
    parts.append(f'<rect x="{X(-0.6,smax):.0f}" y="{y-60}" width="{X(0.6,smax)-X(-0.6,smax):.0f}" height="120" rx="24" fill="none" stroke="{p["err"]}" stroke-width="4" stroke-dasharray="12 10"/>')
    # stat chip
    parts.append(f'<g transform="translate(260,860)"><rect width="520" height="110" rx="55" fill="{p["good"]}" opacity="0.14"/><rect width="520" height="110" rx="55" fill="none" stroke="{p["good"]}" stroke-width="3"/>'
                 f'<text x="260" y="72" fill="{p["good"]}" font-size="52" font-weight="700" text-anchor="middle">INT4 · s = 1,14</text></g>')
    parts.append(f'<g transform="translate(860,860)"><rect width="300" height="110" rx="55" fill="{p["orig"]}" opacity="0.14"/><rect width="300" height="110" rx="55" fill="none" stroke="{p["orig"]}" stroke-width="3"/>'
                 f'<text x="150" y="72" fill="{p["orig"]}" font-size="52" font-weight="700" text-anchor="middle">BF16</text></g>')
    body = "\n".join(parts)
    return f'''<svg viewBox="0 0 1920 1080" xmlns="http://www.w3.org/2000/svg" font-family="Sofia Sans, sans-serif">
<defs><radialGradient id="g{key}" cx="0.5" cy="0.42" r="0.8"><stop offset="0" stop-color="{p["bg0"]}"/><stop offset="1" stop-color="{p["bg1"]}"/></radialGradient></defs>
<rect width="1920" height="1080" fill="url(#g{key})"/>
{lines_svg(p, 7)}
<text x="140" y="190" fill="{p["text"]}" font-size="84" font-weight="800">Едно голямо тегло изтрива малките</text>
<rect x="140" y="225" width="120" height="8" rx="4" fill="{p["quant"]}"/>
<text x="1780" y="1020" fill="{p["sub"]}" font-size="48" text-anchor="end">2.2.2</text>
{body}
</svg>'''

def swatches(key):
    p = PALETTES[key]
    items = [("bg", "Фон", f"linear-gradient(135deg,{p['bg0']},{p['bg1']})", p["bg0"]), ("line","Линии фон", p["line"], p["line"]), ("text","Текст", p["text"], p["text"])]
    items += [(r, lbl, p[r], p[r]) for r,lbl in ROLES]
    return "".join(f'<div class="sw"><div class="chip" style="background:{bg}"></div><div><b>{lbl}</b><br><code>{hexv}</code></div></div>' for _,lbl,bg,hexv in items)

rows = "".join(f'''<section><h2>{PALETTES[k]["name"]}</h2>
<div class="pair"><figure>{slide_svg(k)}<figcaption>На екран</figcaption></figure>
<figure class="proj">{slide_svg(k)}<figcaption>Симулация: избелял проектор</figcaption></figure></div>
<div class="sws">{swatches(k)}</div></section>''' for k in PALETTES)

html = f'''<!DOCTYPE html><html lang="bg"><head><meta charset="utf-8">
<link href="https://fonts.googleapis.com/css2?family=Sofia+Sans:wght@400;700;800&display=swap" rel="stylesheet">
<style>body{{margin:0;padding:32px;background:#1b1d22;color:#eee;font-family:'Sofia Sans',sans-serif;width:1900px}}
h2{{font-size:34px;margin:28px 0 12px}} .pair{{display:flex;gap:24px}} figure{{margin:0;width:930px}} svg{{width:930px;display:block;border-radius:10px}}
figcaption{{font-size:20px;color:#aaa;margin-top:6px}} .proj svg{{filter:contrast(0.72) brightness(1.18) saturate(0.8)}}
.sws{{display:flex;gap:18px;flex-wrap:wrap;margin-top:14px}} .sw{{display:flex;gap:10px;align-items:center;font-size:18px}} .chip{{width:44px;height:44px;border-radius:8px;border:1px solid #555}}
code{{color:#bbb}}</style></head><body>{rows}</body></html>'''
open("/home/user/quant-deck/palette/palette_preview.html","w").write(html)
