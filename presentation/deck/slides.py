"""One function per slide. Each returns dict(num, title, body) -- body is the diagram SVG content.

Rules (see DECISIONS.md): title = subsection name; <= 6 words per slide (formulas, numbers,
units and format names excluded); one main concept per slide; text >= 48 px (24 pt).
"""
import math, random
from lib import *

DEFS = (f'<defs><pattern id="hatch" width="14" height="14" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">'
        f'<rect width="14" height="14" fill="{P["orig"]}" opacity="0.35"/><line x1="0" y1="0" x2="0" y2="14" stroke="{P["orig"]}" stroke-width="6"/></pattern>'
        f'<pattern id="hatchq" width="14" height="14" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">'
        f'<rect width="14" height="14" fill="{P["quant"]}" opacity="0.35"/><line x1="0" y1="0" x2="0" y2="14" stroke="{P["quant"]}" stroke-width="6"/></pattern></defs>')


def c(hexv, s):
    return r"\color{" + hexv + "}{" + s + "}"


# ------------------------------------------------------------------ 1
def s_train_infer():
    b = [card(100, 270, 840, 750, "card-train"), card(980, 270, 840, 750, "card-infer"),
         T(150, 355, "Обучение", 64, 800, id="lbl-train"), T(1030, 355, "Извод", 64, 800, id="lbl-infer")]
    rnd = random.Random(3)
    upd = {(0, 1), (1, 3), (2, 0), (2, 2), (3, 1)}
    # training: data -> W -> loss, gradient back
    b.append(G("train-data", ico_docs(150, 445, 140)))
    b.append(arrow(300, 520, 385, 520, P["text"], id="train-fwd1"))
    b.append(grid_cells(405, 428, 4, 4, 40, 8, lambda r, k: (P["good"], 1) if (r, k) in upd else (P["orig"], 0.55 + 0.4 * rnd.random()), id="train-W"))
    b.append(arrow(605, 520, 690, 520, P["text"], id="train-fwd2"))
    b.append(G("train-loss", C(775, 520, 72, P["err"], op=0.18), C(775, 520, 72, "none", P["err"], 5),
               tex(r"\mathcal{L}", 775, 548, 96, P["err"], "middle")))
    b.append(carrow([(775, 600), (775, 740), (497, 740), (497, 630)], P["err"], 7, 28, id="train-back"))
    b.append(tex(r"\nabla\mathcal{L}", 636, 800, 60, P["err"], "middle", id="train-grad"))
    b.append(tex(r"W \leftarrow W - \eta\,\nabla\mathcal{L}", 520, 915, 64, P["text"], "middle", id="train-update"))
    b.append(G("train-gpus", *[ico_gpu(150 + i * 78, 955, 50, P["sub"]) for i in range(4)]))
    b.append(tex(r"\times 1", 890, 1000, 80, P["sub"], "end", id="train-once"))
    # inference: prompt -> frozen W -> token, repeated
    b.append(G("infer-prompt", ico_bubble(1030, 455, 140)))
    b.append(arrow(1180, 520, 1265, 520, P["text"], id="infer-fwd1"))
    b.append(grid_cells(1285, 428, 4, 4, 40, 8, lambda r, k: (P["orig"], 0.55 + 0.4 * rnd.random()), id="infer-W"))
    b.append(G("infer-lock", ico_lock(1440, 380, 74)))
    b.append(arrow(1485, 520, 1570, 520, P["text"], id="infer-fwd2"))
    b.append(G("infer-token", R(1590, 482, 180, 76, P["text"], rx=14, op=0.12), R(1590, 482, 180, 76, "none", P["text"], 4, rx=14),
               tex(r"t_{n+1}", 1680, 535, 60, P["text"], "middle")))
    b.append(carrow([(1680, 565), (1680, 740), (1100, 740), (1100, 615)], P["sub"], 6, 26, dash="14 12", id="infer-loop"))
    b.append(tex(r"t_{n+1} = f(t_{1..n};\,W)", 1400, 915, 64, P["text"], "middle", id="infer-fn"))
    b.append(G("infer-gpu", ico_gpu(1030, 955, 50, P["sub"])))
    b.append(tex(r"\times \infty", 1770, 1000, 80, P["sub"], "end", id="infer-many"))
    return dict(num="1", title="Обучение и извод", body="".join(b))


# ------------------------------------------------------------------ 1.1
def s_inference():
    b = [DEFS]
    # storage / VRAM column
    b.append(G("disk", ico_ssd(150, 285, 180, 100), T(240, 455, "14 GB", 52, 800, P["orig"], "middle")))
    b.append(arrow(240, 475, 240, 548, P["sub"], id="disk-to-vram"))
    x, y0, y1, w = 150, 560, 960, 180
    pg = (y1 - y0) / 24
    b.append(G("vram",
               R(x, y0, w, y1 - y0, P["dark"], P["grid"], 5, rx=12),
               R(x + 6, y1 - 14 * pg, w - 12, 14 * pg - 6, P["orig"], rx=8, op=0.9, id="vram-weights"),
               T(x + w / 2, y1 - 7 * pg + 18, "14 GB", 52, 800, P["dark"], "middle"),
               R(x + 6, y1 - 17 * pg, w - 12, 3 * pg - 4, "url(#hatch)", rx=6, id="vram-kv"),
               T(x + w + 18, y1 - 15.5 * pg + 18, "KV", 48, 800, P["orig"]),
               T(x + w / 2, 1022, "VRAM · 24 GB", 48, 700, P["sub"], "middle")))
    # pipeline
    for i, yy in enumerate((318, 390, 462)):
        b.append(G(f"tok-{i + 1}", R(520, yy, 120, 60, P["text"], rx=12, op=0.1), R(520, yy, 120, 60, "none", P["text"], 3, rx=12),
                   tex(f"t_{i + 1}", 580, yy + 44, 52, P["text"], "middle")))
    b.append(arrow(655, 420, 715, 420, P["text"], id="a-tok"))
    for i, (yy, v) in enumerate(((365, "1523"), (437, "887"), (509, "402"))):
        b.append(T(790, yy, v, 48, 700, P["sub"], "middle", MONO, id=f"id-{i + 1}"))
    b.append(arrow(868, 420, 928, 420, P["text"], id="a-id"))
    rnd = random.Random(5)
    for i, yy in enumerate((323, 395, 467)):
        b.append(bitbar(945, yy, 5, 26, 50, lambda k: P["orig"] if rnd.random() > 0.3 else P["sub"], 4, id=f"emb-{i + 1}"))
    b.append(arrow(1100, 420, 1172, 420, P["text"], id="a-emb"))
    b.append(G("layers", *[R(1190, 290 + i * 42, 210, 34, P["orig"], rx=8, op=0.85 if i % 2 == 0 else 0.5) for i in range(6)]))
    b.append(tex(r"\times N", 1360, 600, 56, P["sub"], "middle", id="layers-n"))
    b.append(arrow(1415, 420, 1470, 420, P["text"], id="a-layers"))
    hs = [0.35, 0.6, 0.25, 1.0, 0.45, 0.3]
    b.append(G("logits", *[R(1485 + i * 26, 520 - h * 180, 20, h * 180, P["text"] if h == 1.0 else P["sub"], rx=4, op=1 if h == 1.0 else 0.55) for i, h in enumerate(hs)]))
    b.append(tex(r"\mathrm{softmax}", 1560, 590, 50, P["sub"], "middle", id="softmax"))
    b.append(arrow(1650, 420, 1700, 420, P["text"], id="a-logits"))
    b.append(G("tok-next", R(1712, 390, 108, 60, P["text"], rx=12, op=0.25), R(1712, 390, 108, 60, "none", P["text"], 4, rx=12),
               tex("t_4", 1766, 434, 52, P["text"], "middle")))
    b.append(G("loop", PATH("M1766,384 V262 H580 V296", P["sub"], 5, dash="12 10"), '<polygon points="580,314 566,290 594,290" fill="' + P["sub"] + '"/>'))
    # weights read every forward pass
    b.append(PATH("M335,770 H470 V640 H1240 V560", P["orig"], 8, id="read-path"))
    b.append(G("read-head", '<polygon points="1240,545 1225,575 1255,575" fill="' + P["orig"] + '"/>'))
    b.append(G("read-label", R(640, 606, 440, 70, P["bg1"], rx=35), R(640, 606, 440, 70, "none", P["orig"], 3, rx=35),
               T(860, 657, "14 GB / токен", 52, 800, P["orig"], "middle")))
    # prefill vs decode
    b.append(T(520, 785, "prefill", 52, 800, P["sub"], id="lbl-prefill"))
    b.append(G("prefill", R(760, 730, 590, 90, "none", P["grid"], 4, rx=16),
               arrow(1055, 690, 1055, 726, P["orig"], 7, 22),
               *[G(None, R(775 + i * 114, 745, 100, 60, P["text"], rx=10, op=0.12), R(775 + i * 114, 745, 100, 60, "none", P["text"], 3, rx=10),
                   tex(f"t_{i + 1}", 825 + i * 114, 789, 48, P["text"], "middle")) for i in range(5)]))
    b.append(G("prefill-bound", ico_gpu(1520, 735, 70, P["sub"]), ico_bolt(1620, 735, 72, P["sub"])))
    b.append(T(520, 945, "decode", 52, 800, P["sub"], id="lbl-decode"))
    steps = []
    for i in range(4):
        xx = 760 + i * 152
        steps.append(G(f"decode-{i + 1}", R(xx, 890, 120, 90, "none", P["grid"], 4, rx=16),
                       arrow(xx + 60, 850, xx + 60, 886, P["orig"], 7, 22),
                       R(xx + 12, 905, 96, 60, P["text"], rx=10, op=0.12), R(xx + 12, 905, 96, 60, "none", P["text"], 3, rx=10),
                       tex(f"t_{i + 6}", xx + 60, 949, 48, P["text"], "middle")))
        if i < 3:
            steps.append(L(xx + 124, 935, xx + 148, 935, P["sub"], 4))
    b.append("".join(steps))
    b.append(T(1385, 955, "…", 60, 800, P["sub"], id="decode-more"))
    b.append(G("decode-bound", ico_ram(1500, 905, 150, 66, P["err"])))
    return dict(num="1.1", title="Как протича изводът", body="".join(b), lift=50)


# ------------------------------------------------------------------ 2.1
def s_why():
    b = []
    b.append(T(100, 360, "BF16", 60, 800, P["orig"], id="lbl-bf16"))
    b.append(bitbar(270, 305, 16, 34, 74, lambda i: P["orig"], 6, id="bits-16"))
    b.append(T(935, 362, "2 B", 60, 800, P["text"], id="bytes-16"))
    b.append(arrow(1055, 342, 1155, 342, P["text"], 8, 30, id="lever"))
    b.append(bitbar(1180, 305, 4, 34, 74, lambda i: P["quant"], 6, id="bits-4"))
    b.append(T(1355, 362, "0,5 B", 60, 800, P["quant"], id="bytes-4"))
    b.append(T(1530, 362, "4 bit", 60, 800, P["quant"], id="lbl-4bit"))
    tiles = [
        ("disk", lambda cx: ico_ssd(cx - 80, 500, 160, 96), "Ergo · 1,1T", "2220 GB", "626", "GB", r"\div 3{,}5"),
        ("gpus", lambda cx: "".join(ico_gpu(cx - 120 + i * 92, 505, 64, P["sub"]) for i in range(3)), "Ergo · 288 GB", "8 GPU", "3", "GPU", r"-5"),
        ("download", lambda cx: ico_download(cx - 60, 485, 120), "Ergo · 1 Gbit/s", "4,9 ч", "1,4", "ч", r"\div 3{,}5"),
        ("load", lambda cx: ico_ssd(cx - 140, 515, 110, 66) + arrow(cx - 18, 548, cx + 42, 548, P["sub"], 6, 24) +
         ico_gpu(cx + 66, 518, 60, P["sub"]), "Ergo · 3,5 GB/s", "10,5 мин", "3", "мин", r"\div 3{,}5"),
    ]
    for i, (tid, icon, sub, before, after, unit, gain) in enumerate(tiles):
        x = 100 + i * 440
        cx = x + 200
        parts = [card(x, 460, 400, 560), icon(cx), T(cx, 690, sub, 48, 600, P["sub"], "middle"),
                 T(cx, 772, before, 56, 700, P["orig"], "middle"),
                 arrow(cx, 792, cx, 836, P["sub"], 5, 20),
                 T(cx - 8, 912, after, 84, 800, P["quant"], "end"), T(cx + 6, 912, unit, 52, 700, P["quant"], "start")]
        if gain:
            parts.append(pill(cx - 90, 940, 180, 64, gain, P["good"], 52, tex_label=True))
        else:
            parts.append(G(None, R(cx - 90, 940, 180, 64, P["good"], rx=32, op=0.16), R(cx - 90, 940, 180, 64, "none", P["good"], 3, rx=32), ico_check(cx - 24, 950, 48)))
        b.append(G(f"tile-{tid}", *parts))
    return dict(num="2.1", title="Защо квантизация?", body="".join(b))


# ------------------------------------------------------------------ 2.2.1
def s_formats():
    b = []
    SIGN, EXP, MAN, INT = P["text"], P["orig"], P["good"], P["quant"]
    rows = [("FP32", P["orig"], [SIGN] + [EXP] * 8 + [MAN] * 23, r"2^{32}", "4 B", 410),
            ("BF16", P["orig"], [SIGN] + [EXP] * 8 + [MAN] * 7, r"2^{16}", "2 B", 570),
            ("INT8", P["quant"], [INT] * 8, r"2^{8} = 256", "1 B", 770),
            ("NVFP4", P["quant"], [SIGN] + [EXP] * 2 + [MAN] * 1, r"2^{4} = 16", "0,5 B", 920)]
    for name, col, cells, nvals, byt, yc in rows:
        parts = [T(100, yc + 22, name, 64, 800, col),
                 bitbar(330, yc - 40, len(cells), 22, 80, lambda i, cells=cells: cells[i], 4),
                 tex(nvals, 1290, yc + 24, 76, P["sub"]),
                 T(1820, yc + 26, byt, 80, 800, P["text"], "end")]
        if name == "NVFP4":
            parts.append(tex(r"+\ s_{\mathrm{FP8}}\ /\ 16", 460, yc + 20, 56, P["quant"]))
        b.append(G(f"row-{name.lower()}", *parts))
    b.append(L(100, 670, 1820, 670, P["sub"], 3, "14 12", 0.6))
    return dict(num="2.2.1", title="Числови формати", body="".join(b))


# ------------------------------------------------------------------ 2.2.2
W = [0.42, -0.17, 0.08, 1.95, -0.66, 0.31, -0.05, -1.23]


def s_basic_step():
    qmax = 7
    s = max(abs(w) for w in W) / qmax
    Q = [max(-qmax, min(qmax, round(w / s))) for w in W]
    WH = [q * s for q in Q]
    x0, bw, gap = 360, 162, 20
    b = []

    def row(id_, y, vals, stroke, fill_op, txt, size=52, weight=800, dash=None):
        parts = []
        for i, v in enumerate(vals):
            x = x0 + i * (bw + gap)
            parts += [R(x, y, bw, 110, P["dark"], rx=16, op=0.85), R(x, y, bw, 110, stroke, rx=16, op=fill_op),
                      R(x, y, bw, 110, "none", stroke, 5, rx=16, dash=dash),
                      T(x + bw / 2, y + 74, v, size, weight, txt, "middle")]
        return G(id_, *parts)

    b.append(G("lbl-w", tex("w", 200, 330, 110, P["orig"], "middle"), T(200, 395, "BF16", 48, 700, P["sub"], "middle")))
    b.append(row("row-w", 265, [fmt(w) for w in W], P["orig"], 0.12, P["orig"]))
    b.append(tex(r"q = \mathrm{clip}\!\left(\mathrm{round}\!\left(\frac{w}{s}\right),\,-q_{\max},\,q_{\max}\right)", x0, 488, 58, P["text"], id="f-quant"))
    b.append(tex(r"s = \frac{\max|w|}{q_{\max}} = 0{,}279", 1796, 488, 54, P["quant"], "end", id="f-scale"))
    b.append(G("lbl-q", tex("q", 200, 615, 110, P["quant"], "middle"), T(200, 680, "INT4", 48, 700, P["sub"], "middle")))
    b.append(row("row-q", 555, [str(q).replace("-", "−") for q in Q], P["quant"], 0.0, P["quant"], 64))
    b.append(tex(r"\hat{w} = q \cdot s", x0, 755, 64, P["text"], id="f-dequant"))
    b.append(G("lbl-wh", tex(r"\hat{w}", 200, 860, 110, P["text"], "middle")))
    b.append(row("row-wh", 790, [fmt(v) for v in WH], P["text"], 0.08, P["text"]))
    errs = [abs(w - v) for w, v in zip(W, WH)]
    m = max(errs)
    b.append(G("row-err", tex(r"|w-\hat{w}|", 200, 975, 52, P["err"], "middle"),
               *[R(x0 + i * (bw + gap) + bw / 2 - (e / m) * bw / 2, 940, max((e / m) * bw, 6), 26, P["err"], rx=8) for i, e in enumerate(errs)]))
    return dict(num="2.2.2", title="Основна стъпка на квантизацията", body="".join(b))


# ------------------------------------------------------------------ 2.2.3
X = [0.12, 2.31, -0.21, 0.85, 3.40, -0.05, 0.47, 1.76]


def s_sym_asym():
    cx, k = 960, 215
    px = lambda v: cx + v * k
    b = []
    lo, hi = min(X), max(X)

    def line(id_, y, ticks, labels, formula, qrange):
        parts = [R(px(lo), y - 30, px(hi) - px(lo), 60, P["orig"], rx=12, op=0.13),
                 L(px(-3.7), y, px(3.7), y, P["grid"], 4)]
        for v, used in ticks:
            parts.append(L(px(v), y - 30, px(v), y + 30, P["quant"], 6, op=1 if used else 0.3))
        for v, lab in labels:
            parts.append(tex(lab, px(v), y + 92, 52, P["quant"], "middle"))
        for v in X:
            parts.append(C(px(v), y - 78, 14, P["orig"]))
        parts += [tex(formula, 100, y - 160, 64, P["text"]), tex(qrange, 1820, y - 160, 56, P["quant"], "end")]
        return G(id_, *parts)

    s1 = hi / 7
    t1 = [(q * s1, q * s1 >= lo - s1 / 2) for q in range(-7, 8)]
    b.append(line("sym", 560, t1, [(-7 * s1, "-7"), (0, "0"), (7 * s1, "7")], r"\hat{x} = q \cdot s", r"q \in [-7,\ 7]"))
    s2 = (hi - lo) / 15
    z = round(-lo / s2)
    t2 = [((q - z) * s2, True) for q in range(16)]
    b.append(line("asym", 900, t2, [(-z * s2, "0"), (0, "z"), ((15 - z) * s2, "15")],
                  r"\hat{x} = (q - z) \cdot s", r"q \in [0,\ 15]"))
    return dict(num="2.2.3", title="Симетрична и асиметрична квантизация", body="".join(b))


# ------------------------------------------------------------------ 2.2.4
def s_granularity():
    # Same layout as the doc's Figure 7: a 6 x 16 matrix; group = half a row (8), block = 4 cells.
    # Same shade = shares one scale; one orange dot in the middle of each region = that region's scale.
    # The bit values below use the real g (doc: 512 x 4096 layer), the drawing only shows the pattern.
    b = []
    rows, cols, cw, ch, gap = 6, 16, 19, 30, 3
    W_, H_ = cols * (cw + gap) - gap, rows * (ch + gap) - gap
    # (name, drawn span, g label, number of scales M*N/g for 512 x 4096, bits 4 + 16/g)
    specs = [("tensor", cols * rows, r"g = M \cdot N", "1", "4,000"),
             ("row", cols, r"g = N", "512", "4,004"),
             ("group", 8, r"g = 128", "16 384", "4,125"),
             ("block", 4, r"g = 16", "131 072", "5,000")]
    for i, (name, span, glab, nsc, bits) in enumerate(specs):
        x0, y0 = 390 + i * 375, 300
        per_row = max(1, cols // span) if span <= cols else 0

        def region(r, k):
            return 0 if span > cols else r * per_row + k // span

        parts = []
        for r in range(rows):
            for k in range(cols):
                rid = region(r, k)
                par = (k // span + r) % 2 if span <= cols else 0
                parts.append(R(x0 + k * (cw + gap), y0 + r * (ch + gap), cw, ch, P["orig"], rx=3, op=0.9 if par == 0 else 0.4))
        # one scale per region, drawn in the region's centre
        if span > cols:
            centres = [(x0 + W_ / 2, y0 + H_ / 2)]
        else:
            centres = [(x0 + (j * span + span / 2) * (cw + gap) - gap / 2, y0 + r * (ch + gap) + ch / 2)
                       for r in range(rows) for j in range(per_row)]
        rad = 9 if span >= 8 else 7
        for cx, cy in centres:
            parts.append(C(cx, cy, rad, P["quant"], P["dark"], 2.5))
        parts += [tex(glab, x0 + W_ / 2, 610, 56, P["text"], "middle"),
                  T(x0 + W_ / 2, 725, nsc, 56, 700, P["sub"], "middle"),
                  T(x0 + W_ / 2, 840, bits, 72, 800, P["quant"], "middle")]
        b.append(G(f"gran-{name}", *parts))
    b.append(G("layer-size", tex(r"M \times N", 100, 345, 56, P["orig"]),
               T(100, 415, "512 × 4096", 48, 800, P["text"])))
    b.append(G("legend-s", C(122, 478, 12, P["quant"], P["dark"], 2), tex("s", 148, 496, 60, P["quant"]),
               T(100, 560, "16 бита", 48, 700, P["sub"])))
    b.append(tex(r"M \cdot N / g", 100, 725, 56, P["sub"], id="f-count"))
    b.append(tex(r"4 + 16 / g", 100, 840, 60, P["quant"], id="f-bits"))
    b.append(tex(r"\varepsilon", 140, 960, 80, P["err"], "middle", id="lbl-eps"))
    xa, xb = 390, 390 + 3 * 375 + W_
    b.append(PATH(f"M{xa},{915} L{xb},{938} L{xb},{944} L{xa},{967} Z", fill=P["err"], op=0.9, id="eps-wedge"))
    return dict(num="2.2.4", title="Гранулярност и споделяне на мащаба", body="".join(b))


# ------------------------------------------------------------------ 2.2.5
NF4 = [-1, -0.6962, -0.5251, -0.3949, -0.2844, -0.1848, -0.0911, 0, 0.0796, 0.1609, 0.2461, 0.3379, 0.4407, 0.5626, 0.7230, 1]


def s_uniform():
    x0, k = 1060, 680
    px = lambda v: x0 + v * k
    sig = 0.36
    pts = [(px(v / 100), 590 - 300 * math.exp(-(v / 100) ** 2 / (2 * sig ** 2))) for v in range(-100, 101, 2)]
    d = "M" + " L".join(f"{x:.1f},{y:.1f}" for x, y in pts)
    b = [PATH(d + f" L{px(1)},590 L{px(-1)},590 Z", fill=P["orig"], op=0.22, id="bell-fill"),
         PATH(d, P["orig"], 6, id="bell"), L(px(-1.05), 590, px(1.05), 590, P["grid"], 4)]
    for v, lab in ((-1, "−1"), (0, "0"), (1, "1")):
        b.append(T(px(v), 650, lab, 48, 700, P["sub"], "middle"))

    def levels(id_, name, y, vals):
        parts = [T(100, y + 20, name, 64, 800, P["quant"]), L(px(-1.05), y, px(1.05), y, P["grid"], 4)]
        for v in vals:
            parts += [L(px(v), y - 40, px(v), y + 40, P["quant"], 7), C(px(v), y, 10, P["quant"])]
        return G(id_, *parts)
    b.append(levels("lv-int4", "INT4", 760, [q / 7 for q in range(-7, 8)]))
    b.append(levels("lv-nf4", "NF4", 920, NF4))
    return dict(num="2.2.5", title="Равномерна и неравномерна квантизация", body="".join(b))


# ------------------------------------------------------------------ 2.2.6
def s_wa():
    rnd = random.Random(11)
    b = [tex(r"Y = X \cdot W", 100, 470, 96, P["text"], id="f-matmul")]
    for g in (2, 1):
        b.append(R(640 + g * 18, 380 - g * 18, 234, 154, "none", P["sub"], 3, rx=6, op=0.5))
    b.append(grid_cells(640, 380, 4, 6, 34, 6, lambda r, k: (P["orig"], 0.3 + 0.7 * rnd.random()), id="mat-X"))
    b.append(tex("X_t", 757, 650, 64, P["orig"], "middle", id="lbl-X"))
    b.append(C(925, 457, 9, P["text"]))
    b.append(grid_cells(965, 340, 6, 5, 34, 6, lambda r, k: (P["orig"], 0.6 + 0.3 * ((r * 5 + k) % 3) / 2), id="mat-W"))
    b.append(G("lock-W", ico_lock(1172, 330, 60)))
    b.append(tex("W", 1062, 640, 64, P["orig"], "middle", id="lbl-W"))
    b.append(tex("=", 1290, 478, 96, P["text"], "middle"))
    b.append(grid_cells(1350, 380, 4, 5, 34, 6, lambda r, k: (P["text"], 0.35 + 0.5 * rnd.random()), id="mat-Y"))
    b.append(tex("Y", 1447, 650, 64, P["text"], "middle", id="lbl-Y"))

    def variant(id_, x, name, wbits, abits, wcol, acol, icons):
        parts = [card(x, 680, 840, 340), T(x + 40, 765, name, 72, 800, P["text"])]
        parts += [tex("W", x + 60, 870, 60, P["text"], "middle"), bitbar(x + 110, 830, wbits, 22, 54, lambda i: wcol, 4),
                  tex("A", x + 60, 960, 60, P["text"], "middle"), bitbar(x + 110, 920, abits, 22, 54, lambda i: acol, 4)]
        parts += icons
        return G(id_, *parts)
    b.append(variant("var-w4a16", 100, "W4A16", 4, 16, P["quant"], P["orig"],
                     [ico_ram(720, 830, 150, 70, P["good"]), ico_check(770, 925, 52)]))
    b.append(variant("var-w8a8", 980, "W8A8", 8, 8, P["quant"], P["quant"],
                     [ico_ram(1440, 830, 150, 70, P["good"]), ico_check(1490, 925, 52),
                      ico_gpu(1640, 820, 80, P["good"]), ico_bolt(1652, 833, 56, P["good"]), ico_check(1652, 925, 52)]))
    return dict(num="2.2.6", title="Тегла и активации; означение W×A×", body="".join(b))


# ------------------------------------------------------------------ 2.2.7
def s_static_dynamic():
    hs = [0.55, 0.8, 0.45, 0.9, 0.65, 0.5]
    bx, bw, bg, H = 700, 110, 70, 230
    b = [card(100, 270, 1720, 360, "card-static"), card(100, 660, 1720, 360, "card-dynamic")]
    # static
    b.append(G("st-calib", ico_docs(150, 340, 150)))
    b.append(arrow(320, 445, 400, 445, P["text"], id="st-arrow"))
    b.append(G("st-scale", tex("s", 455, 478, 110, P["quant"], "middle"), ico_lock(500, 360, 60)))
    base1 = 590
    b.append(G("st-bars", *[R(bx + i * (bw + bg), base1 - h * H, bw, h * H, P["orig"], rx=8, op=0.8) for i, h in enumerate(hs)]))
    b.append(L(bx - 30, base1 - H * 1.0, bx + 6 * (bw + bg) - bg + 30, base1 - H * 1.0, P["quant"], 6, "18 12", id="st-ceiling"))
    b.append(tex(r"s \cdot q_{\max}", 1770, base1 - H - 22, 52, P["quant"], "end", id="st-lbl"))
    # dynamic
    b.append(tex(r"s_t = \frac{\max |x_t|}{q_{\max}}", 140, 860, 64, P["quant"], id="dy-formula"))
    base2 = 980
    parts = []
    for i, h in enumerate(hs):
        x = bx + i * (bw + bg)
        top = base2 - h * H
        parts += [R(x, top, bw, h * H, P["orig"], rx=8, op=0.8),
                  L(x - 14, top - 8, x + bw + 14, top - 8, P["quant"], 7),
                  tex(f"s_{i + 1}", x + bw / 2, top - 28, 52, P["quant"], "middle")]
    b.append(G("dy-bars", *parts))
    return dict(num="2.2.7", title="Статична и динамична квантизация", body="".join(b))


# ------------------------------------------------------------------ 2.2.8
def s_when():
    xs = [330, 760, 1190, 1620]
    b = [arrow(150, 520, 1800, 520, P["text"], 8, 34, id="timeline")]
    icons = [
        "".join(ico_gpu(xs[0] - 115 + (i % 3) * 82, 300 + (i // 3) * 82, 56, P["quant"], op=0.3) for i in range(6)),
        ico_loop(xs[1] - 75, 320, 150, P["sub"]) + grid_cells(xs[1] - 30, 362, 3, 3, 16, 6, lambda r, k: (P["quant"], 0.9), rx=3),
        grid_cells(xs[2] - 165, 330, 3, 3, 34, 6, lambda r, k: (P["orig"], 0.85), rx=4) + arrow(xs[2] - 40, 385, xs[2] + 40, 385, P["text"], 6, 22) +
        grid_cells(xs[2] + 60, 352, 3, 3, 20, 4, lambda r, k: (P["quant"], 0.95), rx=3),
        R(xs[3] - 160, 320, 100, 130, P["orig"], rx=10, op=0.25) + R(xs[3] - 160, 320, 100, 130, "none", P["orig"], 5, rx=10) +
        arrow(xs[3] - 45, 385, xs[3] + 35, 385, P["text"], 6, 22) +
        R(xs[3] + 55, 355, 60, 78, P["dark"], rx=8) + R(xs[3] + 55, 355, 60, 78, "none", P["quant"], 5, rx=8),
    ]
    labels = ["Предобучение", "QAT", "QAD", "PTQ"]
    for i, x in enumerate(xs):
        b.append(G(f"st-{labels[i].lower() if i else 'pretrain'}", icons[i], C(x, 520, 22, P["quant"], P["dark"], 5),
                   T(x, 625, labels[i], 60, 800, P["text"], "middle")))
    # without the cost bars the timeline is centred vertically in the free space
    return dict(num="2.2.8", title="Кога се прилага квантизацията", body='<g transform="translate(0,150)">' + "".join(b) + '</g>')


# ------------------------------------------------------------------ 2.2.9
def s_calib():
    b = [G("calib-data", ico_docs(110, 400, 160))]
    b.append(arrow(300, 510, 380, 510, P["text"], id="a1"))
    b.append(G("model", *[R(400, 350 + i * 58, 200, 46, P["orig"], rx=8, op=0.85 if i % 2 == 0 else 0.5) for i in range(5)],
               T(500, 700, "BF16", 48, 800, P["orig"], "middle")))
    b.append(arrow(620, 510, 700, 510, P["text"], id="a2"))
    mags = [0.25, 0.3, 1.0, 0.2, 0.35, 0.9, 0.28, 0.22]
    hot = {2, 5}
    cell, gap = 44, 8
    y0, xw = 310, 1190
    b.append(tex(r"|X_j|", 960, 285, 56, P["orig"], "middle", id="lbl-X"))
    b.append(G("act-bars", *[R(1160 - m * 420, y0 + j * (cell + gap) + 4, m * 420, cell - 8, P["orig"], rx=6, op=0.9 if j in hot else 0.5) for j, m in enumerate(mags)]))
    b.append(grid_cells(xw, y0, 8, 6, cell, gap, lambda r, k: (P["orig"], 0.55), id="mat-W", rx=5))
    b.append(G("important", *[R(xw - 10, y0 + j * (cell + gap) - 8, 6 * (cell + gap) - gap + 20, cell + 16, "none", P["good"], 6, rx=10) for j in hot]))
    b.append(tex("W", xw + 150, 285, 64, P["orig"], "middle", id="lbl-W"))
    b.append(tex(r"\min_{\hat{W}}\ \left\| XW - X\hat{W} \right\|^2", 960, 920, 80, P["text"], "middle", id="f-objective"))
    return dict(num="2.2.9", title="Калибриране", body="".join(b))


# ------------------------------------------------------------------ 2.2.10
def s_mixed():
    sens = [1.0, 0.12, 0.1, 0.15, 0.08, 0.85, 0.1, 0.12, 0.09, 0.14, 0.11, 0.95]
    bits = [8 if s > 0.5 else 4 for s in sens]
    b = [T(250, 292, "чувствителност", 52, 700, P["err"], id="lbl-sens")]
    for i, (s, bt) in enumerate(zip(sens, bits)):
        y = 318 + i * 58
        hi = bt == 8
        b.append(G(f"layer-{i + 1}",
                   R(730 - s * 480, y + 8, s * 480, 34, P["err"], rx=6, op=0.9),
                   R(760, y, 500, 50, P["quant"] if hi else P["dark"], P["quant"], 4, rx=10),
                   T(1010, y + 42, str(bt), 48, 800, P["dark"] if hi else P["quant"], "middle")))
    b.append(tex(r"\bar{b} = \frac{3 \cdot 8 + 9 \cdot 4}{12} = 5", 1320, 690, 64, P["text"], id="f-avg"))
    return dict(num="2.2.10", title="Смесена точност", body="".join(b), lift=50)


# ------------------------------------------------------------------ 2.2.11
def s_kv():
    b = [tex(r"\mathrm{KV} = 2 \times L \times H_{kv} \times d \times b \times T \times U", 100, 330, 64, P["text"], id="f-kv"),
         tex(r"L{=}32,\ H_{kv}{=}8,\ d{=}128,\ b{=}2\,\mathrm{B},\ T{=}128\,000", 100, 420, 52, P["sub"], id="f-kv-vals")]
    x0, k = 430, 1300 / 512
    rows = [("W", r"W", 16, P["orig"], None, "16 GB", "BF16"),
            ("kv1", r"U = 1", 16, "url(#hatch)", P["orig"], "16 GiB", "BF16"),
            ("kv32", r"U = 32", 512, "url(#hatch)", P["orig"], "512 GiB", "BF16"),
            ("kv32-fp8", r"U = 32", 256, "url(#hatchq)", P["quant"], "256 GiB", "FP8"),
            ("kv32-fp4", r"U = 32", 144, "url(#hatchq)", P["quant"], "144 GiB", "NVFP4")]
    ys = [490, 590, 690, 820, 920]
    for (rid, lab, gb, fill, stroke, val, fmt_), y in zip(rows, ys):
        w = gb * k
        col = stroke or P["orig"]
        parts = [tex(lab, 100, y + 52, 56, P["text"]), R(x0, y, w, 72, col, rx=8, op=0.95 if rid == "W" else 0.85)]
        if w > 500:
            parts += [T(x0 + 24, y + 54, fmt_, 48, 800, P["dark"]), T(x0 + w - 24, y + 54, val, 52, 800, P["dark"], "end")]
            tx_end = x0 + w
        else:
            label = f"{val} · {fmt_}"
            parts += [T(x0 + w + 24, y + 54, label, 52, 800, col)]
            tx_end = x0 + w + 24 + len(label) * 27
        b.append(G(f"bar-{rid}", *parts))
        if rid == "kv32-fp8":
            b.append(pill(tx_end + 40, y + 4, 140, 64, r"\div 2", P["good"], 52, tex_label=True, id="gain-fp8"))
        if rid == "kv32-fp4":
            b.append(pill(tx_end + 40, y + 4, 170, 64, r"\div 3{,}6", P["good"], 52, tex_label=True, id="gain-fp4"))
    b.append(L(100, 790, 1820, 790, P["sub"], 3, "14 12", 0.6))
    return dict(num="2.2.11", title="Квантизиране на KV кеша", body="".join(b))


# ------------------------------------------------------------------ 2.2.12
def s_hw_sw():
    b = []

    def lane(id_, y, name, sw):
        cy = y + 190
        parts = [card(100, y, 1720, 345), T(140, y + 70, name, 56, 800, P["text"])]
        parts += [R(140, cy - 70, 260, 150, P["dark"], P["grid"], 4, rx=14), T(270, cy - 15, "VRAM", 48, 800, P["sub"], "middle"),
                  bitbar(190, cy + 20, 4, 34, 40, lambda i: P["quant"], 6)]
        if sw:
            parts += [arrow(420, cy, 520, cy, P["text"]),
                      R(540, cy - 95, 330, 190, "none", P["sub"], 4, rx=14, dash="12 10"),
                      bitbar(645, cy - 75, 4, 26, 34, lambda i: P["quant"], 6),
                      arrow(705, cy - 30, 705, cy + 6, P["sub"], 5, 18),
                      bitbar(562, cy + 18, 16, 14, 40, lambda i: P["orig"], 4),
                      arrow(890, cy, 980, cy, P["text"]),
                      ico_gpu(1010, cy - 60, 120, P["orig"]), T(1070, cy + 115, "BF16", 48, 800, P["orig"], "middle")]
        else:
            parts += [arrow(420, cy, 980, cy, P["text"]),
                      ico_gpu(1010, cy - 60, 120, P["quant"]), T(1070, cy + 115, "FP4", 48, 800, P["quant"], "middle")]
        parts += [ico_ram(1360, cy - 45, 150, 70, P["sub"]), ico_check(1545, cy - 35, 56),
                  ico_gpu(1645, cy - 50, 80, P["sub"]), ico_bolt(1657, cy - 37, 56, P["sub"])]
        parts.append(ico_cross(1755, cy - 30, 48) if sw else ico_check(1745, cy - 35, 56))
        return G(id_, *parts)
    b.append(lane("lane-sw", 270, "Софтуерна", True))
    b.append(lane("lane-hw", 660, "Хардуерна", False))
    return dict(num="2.2.12", title="Хардуерна и софтуерна квантизация", body="".join(b))


# ------------------------------------------------------------------ 2.2.13
def s_names():
    b = [card(100, 270, 1720, 380, "card-gguf"), card(100, 680, 1720, 340, "card-st")]
    size, cw = 68, 68 * 0.6
    pieces = [("Qwen3-8B-", P["text"], None), ("UD-", P["sub"], "author"), ("Q4", P["quant"], "bits"),
              ("_K", P["quant"], "kblock"), ("_XL", P["quant"], "mix"), (".gguf", P["orig"], "container")]
    total = sum(len(p) for p, _, _ in pieces) * cw
    x = 960 - total / 2
    y = 370
    slots = {"author": 620, "bits": 870, "kblock": 1120, "mix": 1370, "container": 1620}
    for text_, col, kind in pieces:
        w = len(text_) * cw
        parts = [T(x, y, text_, size, 800, col, family=MONO)]
        cx = x + w / 2
        if kind:
            sx, iy = slots[kind], 500
            parts.append(PATH(f"M{x + 6},{y + 20} v14 H{x + w - 6} v-14", col, 4))
            parts.append(PATH(f"M{cx},{y + 34} L{sx},{iy - 20}", col, 3, op=0.8))
            if kind == "author":
                parts.append(ico_person(sx - 34, iy, 68, col))
            elif kind == "bits":
                parts.append(bitbar(sx - 60, iy + 10, 4, 24, 50, lambda i: P["quant"], 4))
            elif kind == "kblock":
                parts += [R(sx - 72, iy, 144, 72, "none", col, 5, rx=8)] + [R(sx - 60 + i * 31, iy + 12, 26, 48, col, rx=4, op=0.85) for i in range(4)]
            elif kind == "mix":
                parts += [R(sx - 72, iy + i * 26, 144, 20, col if op == 1 else P["dark"], col, 3, rx=4) for i, op in enumerate((1, 0, 1))]
            elif kind == "container":
                parts += [ico_box(sx - 40, iy - 8, 80, col), T(sx, iy + 130, "llama.cpp", 48, 800, col, "middle", MONO)]
        b.append(G(f"piece-{kind or 'model'}", *parts))
        x += w
    # safetensors
    b.append(G("st-name", T(150, 770, "Llama-3.1-8B-", 52, 800, P["text"], family=MONO),
               T(150 + 13 * 52 * 0.6, 770, "NVFP4", 52, 800, P["quant"], family=MONO)))
    b.append(G("st-files", R(150, 820, 560, 70, P["dark"], P["orig"], 3, rx=12),
               T(175, 870, "model.safetensors", 48, 700, P["orig"], family=MONO),
               R(150, 910, 560, 70, P["dark"], P["quant"], 3, rx=12),
               T(175, 960, "config.json", 48, 700, P["quant"], family=MONO)))
    b.append(arrow(722, 945, 790, 945, P["quant"], 6, 24, id="st-arrow"))
    code = ['"format": "nvfp4-pack-quantized"', '"group_size": 16', '"ignore": ["lm_head"]']
    b.append(G("st-config", R(805, 715, 990, 270, P["dark"], P["quant"], 3, rx=16),
               *[T(830, 780 + i * 80, line, 48, 600, P["text"] if i else P["quant"], family=MONO) for i, line in enumerate(code)]))
    return dict(num="2.2.13", title="Формати и имена в практиката", body="".join(b))


# Order changed on 2026-12-10 (owner): hardware/software right after the basic step, then W×A, granularity before
# symmetric/asymmetric, calibration before static/dynamic; s_uniform removed from the talk (function kept).
# The previous order is in Kvantizatsiya_LLM_old_order.pptx.
SLIDES = [s_train_infer, s_inference, s_why, s_formats, s_basic_step, s_hw_sw, s_wa, s_granularity, s_sym_asym,
          s_calib, s_static_dynamic, s_when, s_mixed, s_kv, s_names]

# Sections 3-5 (merged practical part) live in slides345.py
from slides345 import SLIDES345
SLIDES += SLIDES345
