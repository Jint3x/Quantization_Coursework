"""Drawing library for the quantization deck.

Every diagram is an SVG on a 1920x1080 canvas (transparent background).
Element groups carry ids so the future website can animate them.
"""
import json, os, re, subprocess, math, html

ROOT = os.path.dirname(os.path.abspath(__file__))

# Palette C "Чертеж" -- see DECISIONS.md for roles
P = dict(
    bg0="#164A9C", bg1="#0B2A63", line="#8CB8FF",
    text="#FFFFFF", sub="#C3D6F7",
    orig="#9AF2FF",   # original / full precision
    quant="#FFB020",  # quantized
    err="#FF6B6B",    # error / outlier / loss
    good="#7CFFB2",   # gain
    grid="#B5CCF2",   # grid / axes
    panel="#0D3577",  # card fill
    dark="#0B2A63",
)
FONT = "Sofia Sans"
MONO = "JetBrains Mono"
MIN = 48  # 24 pt at 1920 px width

# ---------------------------------------------------------------- TeX
_cache_file = os.path.join(ROOT, "build", "tex_cache.json")
_cache = json.load(open(_cache_file)) if os.path.exists(_cache_file) else {}


def _tex_raw(t):
    if t not in _cache:
        out = subprocess.run(["node", os.path.join(ROOT, "tools", "tex2svg.js")],
                             input=json.dumps([{"id": "x", "tex": t}]),
                             capture_output=True, text=True, check=True).stdout
        _cache[t] = json.loads(out)["x"]
        os.makedirs(os.path.dirname(_cache_file), exist_ok=True)
        json.dump(_cache, open(_cache_file, "w"))
    return _cache[t]


def _vb(t):
    m = re.search(r'viewBox="([-\d. ]+)"', _tex_raw(t))
    return list(map(float, m.group(1).split()))


def texw(t, size=64):
    return _vb(t)[2] * size / 1000


def tex(t, x, y, size=64, color=None, anchor="start", id=None):
    """TeX formula with its baseline at (x, y)."""
    color = color or P["text"]
    raw = _tex_raw(t)
    vx, vy, vw, vh = _vb(t)
    k = size / 1000
    w, h = vw * k, vh * k
    if anchor == "middle":
        x -= w / 2
    elif anchor == "end":
        x -= w
    inner = re.sub(r'^<svg[^>]*>', '', raw)
    inner = re.sub(r'</svg>\s*$', '', inner)
    ida = f' id="{id}"' if id else ''
    return (f'<svg{ida} x="{x:.1f}" y="{y + vy * k:.1f}" width="{w:.1f}" height="{h:.1f}" '
            f'viewBox="{vx} {vy} {vw} {vh}" style="color:{color}" overflow="visible">{inner}</svg>')


# ---------------------------------------------------------------- primitives
def esc(s):
    return html.escape(str(s), quote=True)


def T(x, y, s, size=MIN, weight=700, fill=None, anchor="start", family=FONT, id=None, extra=""):
    assert size >= MIN, f"text below 24pt: {s!r} {size}"
    ida = f' id="{id}"' if id else ''
    return (f'<text{ida} x="{x:.1f}" y="{y:.1f}" font-family="{family}" font-size="{size}" '
            f'font-weight="{weight}" fill="{fill or P["text"]}" text-anchor="{anchor}" {extra}>{esc(s)}</text>')


def R(x, y, w, h, fill="none", stroke=None, sw=4, rx=0, op=1, dash=None, id=None, extra=""):
    ida = f' id="{id}"' if id else ''
    st = f' stroke="{stroke}" stroke-width="{sw}"' if stroke else ''
    da = f' stroke-dasharray="{dash}"' if dash else ''
    o = f' opacity="{op}"' if op != 1 else ''
    return f'<rect{ida} x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{rx}" fill="{fill}"{st}{da}{o} {extra}/>'


def C(x, y, r, fill="none", stroke=None, sw=4, op=1, id=None):
    ida = f' id="{id}"' if id else ''
    st = f' stroke="{stroke}" stroke-width="{sw}"' if stroke else ''
    o = f' opacity="{op}"' if op != 1 else ''
    return f'<circle{ida} cx="{x:.1f}" cy="{y:.1f}" r="{r}" fill="{fill}"{st}{o}/>'


def L(x1, y1, x2, y2, stroke=None, sw=4, dash=None, op=1, cap="round", id=None):
    ida = f' id="{id}"' if id else ''
    da = f' stroke-dasharray="{dash}"' if dash else ''
    o = f' opacity="{op}"' if op != 1 else ''
    return (f'<line{ida} x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{stroke or P["grid"]}" '
            f'stroke-width="{sw}" stroke-linecap="{cap}"{da}{o}/>')


def PATH(d, stroke=None, sw=4, fill="none", dash=None, op=1, id=None):
    ida = f' id="{id}"' if id else ''
    da = f' stroke-dasharray="{dash}"' if dash else ''
    o = f' opacity="{op}"' if op != 1 else ''
    st = f' stroke="{stroke}" stroke-width="{sw}" stroke-linecap="round" stroke-linejoin="round"' if stroke else ''
    return f'<path{ida} d="{d}" fill="{fill}"{st}{da}{o}/>'


def G(id, *parts, extra=""):
    ida = f' id="{id}"' if id else ''
    return f'<g{ida} {extra}>' + "".join(parts) + '</g>'


def _head(x, y, ang, color, size):
    a1, a2 = ang + math.radians(150), ang - math.radians(150)
    pts = [(x, y), (x + size * math.cos(a1), y + size * math.sin(a1)),
           (x + size * math.cos(a2), y + size * math.sin(a2))]
    return f'<polygon points="{" ".join(f"{px:.1f},{py:.1f}" for px, py in pts)}" fill="{color}"/>'


def arrow(x1, y1, x2, y2, color=None, sw=6, head=26, dash=None, id=None):
    color = color or P["grid"]
    ang = math.atan2(y2 - y1, x2 - x1)
    xe, ye = x2 - head * 0.6 * math.cos(ang), y2 - head * 0.6 * math.sin(ang)
    return G(id, L(x1, y1, xe, ye, color, sw, dash), _head(x2, y2, ang, color, head))


def carrow(d_pts, color=None, sw=6, head=26, dash=None, id=None):
    """Quadratic/cubic path arrow. d_pts: list of points [p0, c1, (c2,) p_end]."""
    color = color or P["grid"]
    p = d_pts
    if len(p) == 3:
        d = f"M{p[0][0]},{p[0][1]} Q{p[1][0]},{p[1][1]} {p[2][0]},{p[2][1]}"
    else:
        d = f"M{p[0][0]},{p[0][1]} C{p[1][0]},{p[1][1]} {p[2][0]},{p[2][1]} {p[3][0]},{p[3][1]}"
    ang = math.atan2(p[-1][1] - p[-2][1], p[-1][0] - p[-2][0])
    return G(id, PATH(d, color, sw, dash=dash), _head(p[-1][0], p[-1][1], ang, color, head))


def pill(x, y, w, h, label, color, size=MIN, fillop=0.16, weight=800, anchor="start", tex_label=False, id=None):
    if anchor == "middle":
        x -= w / 2
    body = (tex(label, x + w / 2, y + h / 2 + size * 0.33, size, color, "middle") if tex_label
            else T(x + w / 2, y + h / 2 + size * 0.34, label, size, weight, color, "middle"))
    return G(id, R(x, y, w, h, color, rx=h / 2, op=fillop), R(x, y, w, h, "none", color, 3, rx=h / 2), body)


def card(x, y, w, h, id=None, stroke=None):
    return R(x, y, w, h, P["panel"], stroke or P["line"], 3, rx=28, op=1, id=id, extra='fill-opacity="0.55"')


# ---------------------------------------------------------------- icons
def ico_docs(x, y, s=120, c=None):
    c = c or P["sub"]
    out = []
    for i in (2, 1, 0):
        ox, oy = x + i * s * 0.12, y + i * s * 0.1
        out.append(R(ox, oy, s * 0.62, s * 0.78, P["dark"], c, 4, rx=8))
        if i == 0:
            for j in range(4):
                out.append(L(ox + s * 0.1, oy + s * (0.18 + j * 0.14), ox + s * (0.5 if j < 3 else 0.34),
                             oy + s * (0.18 + j * 0.14), c, 4))
    return "".join(out)


def ico_gpu(x, y, s=100, c=None, fill=None, op=0.25):
    c = c or P["sub"]
    out = [R(x, y, s, s, fill or P["dark"], rx=s * 0.12, op=0.9), R(x, y, s, s, "none", c, 4, rx=s * 0.12),
           R(x + s * 0.28, y + s * 0.28, s * 0.44, s * 0.44, "none", c, 4, rx=4)]
    for i in range(3):
        p = s * (0.25 + i * 0.25)
        out += [L(x + p, y - s * 0.12, x + p, y, c, 4), L(x + p, y + s, x + p, y + s * 1.12, c, 4),
                L(x - s * 0.12, y + p, x, y + p, c, 4), L(x + s, y + p, x + s * 1.12, y + p, c, 4)]
    return "".join(out)


def ico_lock(x, y, s=80, c=None):
    c = c or P["text"]
    return (R(x, y + s * 0.42, s, s * 0.62, P["dark"], c, 5, rx=10) +
            PATH(f"M{x + s * 0.22},{y + s * 0.42} V{y + s * 0.25} A{s * 0.28},{s * 0.28} 0 0 1 {x + s * 0.78},{y + s * 0.25} V{y + s * 0.42}", c, 6) +
            C(x + s / 2, y + s * 0.72, s * 0.08, c))


def ico_ssd(x, y, w=150, h=96, c=None):
    c = c or P["sub"]
    return (R(x, y, w, h, P["dark"], c, 5, rx=14) + R(x + w * 0.12, y + h * 0.25, w * 0.45, h * 0.5, "none", c, 4, rx=6) +
            C(x + w * 0.8, y + h * 0.5, h * 0.09, c) + "".join(L(x + w * (0.18 + i * 0.1), y + h, x + w * (0.18 + i * 0.1), y + h + 14, c, 4) for i in range(4)))


def ico_laptop(x, y, s=140, c=None):
    c = c or P["sub"]
    return (R(x + s * 0.1, y, s * 0.8, s * 0.55, P["dark"], c, 5, rx=8) +
            PATH(f"M{x},{y + s * 0.7} L{x + s * 0.1},{y + s * 0.58} H{x + s * 0.9} L{x + s},{y + s * 0.7} Z", c, 5, fill=P["dark"]))


def ico_gauge(x, y, s=140, c=None, needle=0.85):
    c = c or P["sub"]
    cx, cy, r = x + s / 2, y + s * 0.62, s * 0.48
    a = math.pi * (1 - needle)
    out = [PATH(f"M{cx - r},{cy} A{r},{r} 0 0 1 {cx + r},{cy}", c, 7),
           L(cx, cy, cx + r * 0.8 * math.cos(a), cy - r * 0.8 * math.sin(a), P["good"], 7), C(cx, cy, 9, c)]
    for i in range(5):
        t = math.pi * i / 4
        out.append(L(cx - r * math.cos(t), cy - r * math.sin(t), cx - r * 0.82 * math.cos(t), cy - r * 0.82 * math.sin(t), c, 4))
    return "".join(out)


def ico_ram(x, y, w=150, h=70, c=None):
    c = c or P["sub"]
    out = [R(x, y, w, h, P["dark"], c, 5, rx=6)]
    for i in range(4):
        out.append(R(x + 12 + i * (w - 24) / 4, y + 12, (w - 24) / 4 - 10, h - 30, c, op=0.6, rx=3))
    for i in range(8):
        out.append(L(x + 10 + i * (w - 20) / 7, y + h, x + 10 + i * (w - 20) / 7, y + h + 12, c, 4))
    return "".join(out)


def ico_bubble(x, y, s=120, c=None):
    c = c or P["sub"]
    return (PATH(f"M{x + 12},{y} H{x + s - 12} Q{x + s},{y} {x + s},{y + 12} V{y + s * 0.6} Q{x + s},{y + s * 0.6 + 12} {x + s - 12},{y + s * 0.6 + 12} "
                 f"H{x + s * 0.4} L{x + s * 0.2},{y + s * 0.85} V{y + s * 0.6 + 12} H{x + 12} Q{x},{y + s * 0.6 + 12} {x},{y + s * 0.6} V{y + 12} Q{x},{y} {x + 12},{y} Z",
                 c, 5, fill=P["dark"]) +
            "".join(C(x + s * (0.3 + 0.2 * i), y + s * 0.33, s * 0.055, c) for i in range(3)))


def ico_box(x, y, s=110, c=None):
    c = c or P["orig"]
    return (PATH(f"M{x},{y + s * 0.25} L{x + s / 2},{y} L{x + s},{y + s * 0.25} L{x + s},{y + s * 0.8} L{x + s / 2},{y + s * 1.05} L{x},{y + s * 0.8} Z", c, 5, fill=P["dark"]) +
            PATH(f"M{x},{y + s * 0.25} L{x + s / 2},{y + s * 0.5} L{x + s},{y + s * 0.25} M{x + s / 2},{y + s * 0.5} V{y + s * 1.05}", c, 5))


def ico_person(x, y, s=60, c=None):
    c = c or P["sub"]
    return C(x + s / 2, y + s * 0.28, s * 0.22, c) + PATH(f"M{x + s * 0.08},{y + s} Q{x + s / 2},{y + s * 0.35} {x + s * 0.92},{y + s} Z", fill=c)


def ico_check(x, y, s=56, c=None):
    c = c or P["good"]
    return PATH(f"M{x},{y + s * 0.55} L{x + s * 0.38},{y + s * 0.9} L{x + s},{y + s * 0.1}", c, 9)


def ico_cross(x, y, s=50, c=None):
    c = c or P["err"]
    return PATH(f"M{x},{y} L{x + s},{y + s} M{x + s},{y} L{x},{y + s}", c, 9)


def ico_bolt(x, y, s=70, c=None):
    c = c or P["good"]
    return PATH(f"M{x + s * 0.6},{y} L{x + s * 0.1},{y + s * 0.58} H{x + s * 0.48} L{x + s * 0.35},{y + s} L{x + s * 0.9},{y + s * 0.4} H{x + s * 0.52} Z", c, 3, fill=c)


def ico_loop(x, y, s=110, c=None):
    c = c or P["sub"]
    r = s * 0.4
    cx, cy = x + s / 2, y + s / 2
    return (carrow([(cx - r, cy), (cx - r, cy - r * 1.3), (cx + r, cy - r * 1.3), (cx + r, cy - 4)], c, 6, 22) +
            carrow([(cx + r, cy), (cx + r, cy + r * 1.3), (cx - r, cy + r * 1.3), (cx - r, cy + 4)], c, 6, 22))


def grid_cells(x, y, rows, cols, cell, gap, color_fn, id=None, stroke=None, rx=6):
    out = []
    for r in range(rows):
        for c in range(cols):
            col, op = color_fn(r, c)
            out.append(R(x + c * (cell + gap), y + r * (cell + gap), cell, cell, col, rx=rx, op=op))
            if stroke:
                out.append(R(x + c * (cell + gap), y + r * (cell + gap), cell, cell, "none", stroke, 2, rx=rx))
    return G(id, *out)


def bitbar(x, y, n, cell, h, color_fn, gap=4, id=None):
    return G(id, *[R(x + i * (cell + gap), y, cell, h, color_fn(i), rx=6) for i in range(n)])


def fmt(v, d=2):
    s = f"{v:.{d}f}".replace(".", ",").replace("-", "−")
    return s


def svg_doc(body, w=1920, h=1080):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" xml:lang="bg" lang="bg" viewBox="0 0 {w} {h}" width="{w}" height="{h}">'
            f'{body}</svg>')


# ---------------------------------------------------------------- sections 3-5 additions
def ico_phone(x, y, s=90, c=None):
    c = c or P["sub"]
    return (R(x, y, s * 0.56, s, P["dark"], c, 5, rx=10) + L(x + s * 0.2, y + s * 0.1, x + s * 0.36, y + s * 0.1, c, 4) +
            C(x + s * 0.28, y + s * 0.86, s * 0.05, c))


def ico_key(x, y, s=90, c=None):
    c = c or P["sub"]
    r = s * 0.22
    return (C(x + r + 3, y + s / 2, r, P["dark"], c, 6) +
            PATH(f"M{x + 2 * r + 3},{y + s / 2} H{x + s} M{x + s * 0.78},{y + s / 2} v{s * 0.2} M{x + s * 0.92},{y + s / 2} v{s * 0.14}", c, 6))


def ico_card(x, y, w=130, h=86, c=None):
    c = c or P["sub"]
    return (R(x, y, w, h, P["dark"], c, 5, rx=12) + R(x + 2, y + h * 0.22, w - 4, h * 0.16, c, op=0.8) +
            L(x + w * 0.12, y + h * 0.72, x + w * 0.45, y + h * 0.72, c, 5))


def ico_unlock(x, y, s=80, c=None):
    c = c or P["text"]
    return (R(x, y + s * 0.42, s, s * 0.62, P["dark"], c, 5, rx=10) +
            PATH(f"M{x + s * 0.22},{y + s * 0.42} V{y + s * 0.2} A{s * 0.28},{s * 0.28} 0 0 1 {x + s * 0.78},{y + s * 0.2} V{y + s * 0.28}", c, 6) +
            C(x + s / 2, y + s * 0.72, s * 0.08, c))


def ico_clock(x, y, s=70, c=None):
    c = c or P["sub"]
    cx, cy, r = x + s / 2, y + s / 2, s / 2
    return C(cx, cy, r, P["dark"], c, 5) + PATH(f"M{cx},{cy - r * 0.6} V{cy} L{cx + r * 0.45},{cy + r * 0.3}", c, 5)


def ico_db(x, y, s=90, c=None):
    """Dataset: a stack of discs."""
    c = c or P["sub"]
    rx, ry = s / 2, s * 0.15
    cx = x + s / 2
    out = [PATH(f"M{x},{y + ry} V{y + s - ry} A{rx},{ry} 0 0 0 {x + s},{y + s - ry} V{y + ry}", c, 5, fill=P["dark"])]
    for k in (0.38, 0.62):
        out.append(PATH(f"M{x},{y + s * k} A{rx},{ry} 0 0 0 {x + s},{y + s * k}", c, 4))
    out.append(f'<ellipse cx="{cx}" cy="{y + ry}" rx="{rx}" ry="{ry}" fill="{P["dark"]}" stroke="{c}" stroke-width="5"/>')
    return "".join(out)


# model styles: original = cyan, AWQ = solid orange, Q4_K_M = outlined orange
MODEL = {"bf16": ("BF16", "orig"), "awq": ("AWQ", "solid"), "q4": ("Q4_K_M", "outline")}


def mbox(x, y, w, h, kind, rx=10, sw=4, op=1):
    """A rectangle in the style of the model kind."""
    style = MODEL[kind][1]
    if style == "orig":
        return R(x, y, w, h, P["orig"], rx=rx, op=0.9 * op)
    if style == "solid":
        return R(x, y, w, h, P["quant"], rx=rx, op=op)
    return R(x + sw / 2, y + sw / 2, w - sw, h - sw, P["dark"], P["quant"], sw, rx=rx, op=op)


def mtext_color(kind):
    return {"orig": P["dark"], "solid": P["dark"], "outline": P["quant"]}[MODEL[kind][1]]


def mpill(cx, y, w, h, kind, label=None, size=52, id=None):
    """Model name pill centred at cx: BF16 cyan, AWQ solid orange, Q4_K_M outlined orange."""
    label = label or MODEL[kind][0]
    return G(id, mbox(cx - w / 2, y, w, h, kind, rx=h / 2),
             T(cx, y + h / 2 + size * 0.34, label, size, 800, mtext_color(kind), "middle"))


def mstack(x, y, w, kind, n=5, h=38, gap=8, id=None):
    """A model as a stack of layer slabs."""
    out = []
    for i in range(n):
        op = 1 if (MODEL[kind][1] != "orig" or i % 2 == 0) else 0.6
        out.append(mbox(x, y + i * (h + gap), w, h, kind, rx=8, op=op))
    return G(id, *out)


def qr_code(x, y, size, data, id=None, pad=26):
    """A scannable QR code on a white tile (dark modules = slide navy)."""
    import segno
    m = segno.make(data, error="m").matrix
    n = len(m)
    k = (size - 2 * pad) / n
    d = []
    for r, row in enumerate(m):
        for c_, v in enumerate(row):
            if v:
                d.append(f"M{x + pad + c_ * k:.2f},{y + pad + r * k:.2f}h{k + 0.3:.2f}v{k + 0.3:.2f}h{-k - 0.3:.2f}z")
    return G(id, R(x, y, size, size, "#FFFFFF", rx=24), f'<path d="{"".join(d)}" fill="{P["bg1"]}"/>')


def ico_download(x, y, s=120, c=None):
    """Download: arrow into a tray."""
    c = c or P["sub"]
    cx = x + s / 2
    return (PATH(f"M{x},{y + s * 0.62} V{y + s * 0.9} H{x + s} V{y + s * 0.62}", c, 7) +
            arrow(cx, y, cx, y + s * 0.72, c, 7, 30))
