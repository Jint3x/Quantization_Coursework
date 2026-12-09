"""Sections 3-5 (merged practical part): one function per slide, same conventions as slides.py.

Colour roles: BF16 original = cyan, AWQ = solid orange, Q4_K_M = outlined orange,
coral = error / cost, mint = gain. Measured data comes from data/experiment.json
(extracted from the project repo by tools/extract_data.py).
"""
import json, math, os, random
from lib import *

DATA = json.load(open(os.path.join(ROOT, "data", "experiment.json")))
URL_GH = "https://github.com/Jint3x/Quantization_Coursework"
URL_AWQ = "https://huggingface.co/Jint3x/granite-4.2-8b-AWQ-W4A16"
URL_Q4 = "https://huggingface.co/Jint3x/granite-4.2-8b-Q4_K_M-GGUF"

HATCH = (f'<defs><pattern id="hatch" width="14" height="14" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">'
         f'<rect width="14" height="14" fill="{P["orig"]}" opacity="0.35"/><line x1="0" y1="0" x2="0" y2="14" stroke="{P["orig"]}" stroke-width="6"/></pattern>'
         f'<pattern id="hatchq" width="14" height="14" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">'
         f'<rect width="14" height="14" fill="{P["quant"]}" opacity="0.35"/><line x1="0" y1="0" x2="0" y2="14" stroke="{P["quant"]}" stroke-width="6"/></pattern></defs>')


def chip_label(x, y, s, text, c):
    """Chip icon with a short hardware name (GPU / CPU) to its right."""
    return ico_gpu(x, y, s, c) + T(x + s + 26, y + s / 2 + 17, text, 48, 800, c)


# ------------------------------------------------------------------ links (QR)
def s_links():
    b = []
    items = [("code", "Код", "GitHub", URL_GH, None), ("awq", "AWQ", "Hugging Face", URL_AWQ, "awq"),
             ("q4", "Q4_K_M", "Hugging Face", URL_Q4, "q4")]
    size = 440
    for i, (key, name, where, url, kind) in enumerate(items):
        cx = 380 + i * 580
        parts = [qr_code(cx - size / 2, 300, size, url)]
        if kind:
            parts.append(mpill(cx, 785, 330, 90, kind, name, 60))
        else:
            parts += [R(cx - 165, 785, 330, 90, P["text"], rx=45, op=0.12), R(cx - 165, 785, 330, 90, "none", P["text"], 4, rx=45),
                      T(cx, 850, name, 60, 800, P["text"], "middle")]
        parts.append(T(cx, 950, where, 48, 600, P["sub"], "middle"))
        b.append(G(f"qr-{key}", *parts))
    return dict(num="4.0", title="Практическа част", body="".join(b))


# ------------------------------------------------------------------ 4.1 tools
def s_conditions():
    cols = {"bf16": 660, "awq": 1120, "q4": 1580}
    cw = 440
    b = []
    for k, cx in cols.items():
        b.append(mpill(cx, 280, 300, 80, k, id=f"head-{k}"))
    # row labels
    b.append(G("row-labels", T(100, 455, "Квантизиране", 52, 800, P["sub"]), T(100, 775, "Извод", 52, 800, P["sub"]),
               T(100, 887, "Оценяване", 52, 800, P["sub"])))

    def chip(cx, y, kind, text, extra=()):
        x = cx - cw / 2
        return G(None, mbox(x, y, cw, 90, kind, rx=16), T(x + 30 if extra else cx, y + 62, text, 52, 800, mtext_color(kind),
                                                         "start" if extra else "middle"), *extra)
    # quantization tools + hardware
    b.append(G("q-bf16", T(cols["bf16"], 462, "—", 60, 800, P["sub"], "middle")))
    b.append(G("q-awq", chip(cols["awq"], 400, "awq", "llm-compressor"), chip_label(cols["awq"] - 75, 512, 44, "GPU", P["sub"])))
    b.append(G("q-q4", chip(cols["q4"], 400, "q4", "llama.cpp"), chip_label(cols["q4"] - 75, 512, 44, "CPU", P["sub"])))
    # formats
    fmts = {"bf16": "safetensors", "awq": "compressed-tensors", "q4": "GGUF"}
    for k, cx in cols.items():
        col = P["orig"] if k == "bf16" else P["quant"]
        parts = [] if k == "bf16" else [arrow(cx, 585, cx, 618, col, 5, 20)]
        parts.append(T(cx, 668, fmts[k], 48, 700, col, "middle"))
        parts.append(arrow(cx, 688, cx, 722, col, 5, 20))
        b.append(G(f"fmt-{k}", *parts))
    # engines (+ GPU count)
    eng = {"bf16": ("vLLM", 2), "awq": ("vLLM", 1), "q4": ("llama.cpp", 1)}
    for k, cx in cols.items():
        name, n = eng[k]
        c = mtext_color(k)
        icons = [ico_gpu(cx + cw / 2 - 74 - j * 76, 745, 46, c) for j in range(n)]
        b.append(G(f"eng-{k}", chip(cx, 723, k, name, icons)))
    # shared evaluation
    b.append(G("eval", R(cols["bf16"] - cw / 2, 835, cols["q4"] - cols["bf16"] + cw, 80, P["text"], rx=18, op=0.1),
               R(cols["bf16"] - cw / 2, 835, cols["q4"] - cols["bf16"] + cw, 80, "none", P["text"], 4, rx=18),
               T(cols["awq"], 892, "lm-evaluation-harness", 52, 800, P["text"], "middle")))
    # platform strip
    b.append(G("platform", R(100, 950, 1700, 76, P["dark"], P["line"], 3, rx=38),
               T(160, 1004, "Kaggle", 52, 800, P["text"]), L(400, 968, 400, 1008, P["line"], 3),
               ico_gpu(450, 966, 42, P["sub"]), ico_gpu(512, 966, 42, P["sub"]),
               T(590, 1004, "2×T4 · 15 GiB", 52, 800, P["text"]),
               L(1000, 968, 1000, 1008, P["line"], 3), T(1060, 1004, "FP16", 52, 800, P["orig"]),
               L(1250, 968, 1250, 1008, P["line"], 3), T(1310, 1004, "Python · CUDA", 52, 700, P["sub"])))
    return dict(num="4.1a", title="Условия на експеримента", body="".join(b))


# ------------------------------------------------------------------ 4.1 reproducibility
def ring(cx, cy, r, frac, c, sw=26):
    a = -math.pi / 2 + 2 * math.pi * frac
    x1, y1 = cx + r * math.cos(a), cy + r * math.sin(a)
    large = 1 if frac > 0.5 else 0
    return (C(cx, cy, r, "none", P["grid"], sw, op=0.25) +
            PATH(f"M{cx},{cy - r} A{r},{r} 0 {large} 1 {x1:.1f},{y1:.1f}", c, sw))


def s_repro():
    b = []
    for i in range(4):
        x = 100 + i * 440
        cx = x + 200
        parts = [card(x, 290, 400, 700)]
        if i == 0:
            parts += [ico_person(cx - 120, 400, 110, P["text"]), ico_phone(cx + 10, 400, 110, P["sub"]),
                      ico_key(cx - 75, 560, 150, P["sub"]),
                      T(cx, 800, "Kaggle", 72, 800, P["text"], "middle"), T(cx, 870, "API", 48, 700, P["sub"], "middle")]
        elif i == 1:
            parts += [ring(cx, 530, 125, 12 / 30, P["quant"]),
                      T(cx, 548, "12 / 30 ч", 52, 800, P["text"], "middle"),
                      T(cx, 800, "квота", 72, 800, P["text"], "middle"), T(cx, 870, "T4×2", 48, 700, P["sub"], "middle")]
        elif i == 2:
            parts += [ico_card(cx - 95, 450, 190, 126, P["sub"]), ico_cross(cx - 70, 438, 150, P["err"]),
                      T(cx, 800, "0 €", 96, 800, P["text"], "middle")]
        else:
            parts += [ico_box(cx - 150, 440, 120, P["orig"]), ico_db(cx + 30, 445, 120, P["orig"]),
                      ico_unlock(cx - 40, 600, 80, P["text"]),
                      T(cx, 800, "публични", 72, 800, P["text"], "middle")]
        parts.append(ico_check(cx - 30, 900, 60))
        b.append(G(f"tile-{i + 1}", *parts))
    return dict(num="4.1b", title="Възпроизводимост", body="".join(b))


# ------------------------------------------------------------------ 4.1 pipeline
def s_pipeline():
    b = [mstack(110, 490, 200, "bf16", id="model"), T(210, 790, "BF16", 52, 800, P["orig"], "middle", id="lbl-model")]
    b.append(carrow([(320, 560), (400, 560), (380, 455), (455, 455)], P["text"], 6, 24, id="fork-awq"))
    b.append(carrow([(320, 670), (400, 670), (380, 845), (455, 845)], P["text"], 6, 24, id="fork-q4"))
    b.append(L(320, 612, 1515, 612, P["orig"], 5, "16 12", id="direct"))
    b.append(PATH("M1500,598 L1525,612 L1500,626 Z", fill=P["orig"]))

    def branch(id_, y, kind, hw, data_ok, timer):
        cy = y + 165
        parts = [card(470, y, 930, 260), mpill(640, y + 20, 280, 66, kind, size=48)]
        parts += [ico_gpu(520, cy - 30, 70, P["sub"]), T(555, cy + 90, hw, 48, 800, P["sub"], "middle")]
        parts += [ico_docs(660, cy - 50, 110, P["sub"])]
        if not data_ok:
            parts.append(ico_cross(660, cy - 45, 90, P["err"]))
        parts += [arrow(800, cy, 880, cy, P["text"], 6, 24), mstack(900, cy - 75, 180, kind, n=4, h=30, gap=10)]
        parts += [ico_clock(1130, cy - 38, 76, P["sub"]), T(1225, cy + 18, timer, 56, 800, P["text"])]
        return G(id_, *parts)
    b.append(branch("branch-awq", 290, "awq", "GPU", True, "1,9 ч"))
    b.append(branch("branch-q4", 680, "q4", "CPU", False, "8 мин"))
    b.append(arrow(1405, 455, 1520, 510, P["quant"], 6, 24, id="join-awq"))
    b.append(arrow(1405, 845, 1520, 720, P["quant"], 6, 24, id="join-q4"))
    b.append(G("eval", R(1530, 380, 290, 470, P["panel"], P["text"], 4, rx=24, extra='fill-opacity="0.7"'),
               T(1675, 455, "оценяване", 52, 800, P["text"], "middle"),
               L(1560, 485, 1790, 485, P["sub"], 3),
               T(1675, 580, "PPL", 56, 800, P["sub"], "middle"), T(1675, 680, "KLD", 56, 800, P["sub"], "middle"),
               T(1675, 780, "тестове", 56, 800, P["sub"], "middle")))
    return dict(num="4.1c", title="Последователност на работа", body="".join(b))


# ------------------------------------------------------------------ 3.1 AWQ
def s_awq():
    b = []
    hs = [0.3, 0.42, 1.0, 0.35, 0.22, 0.48]
    base = 700
    for i, h in enumerate(hs):
        x = 130 + i * 72
        b.append(R(x, base - h * 360, 50, h * 360, P["orig"], rx=6, op=0.95 if i == 2 else 0.5))
    b.append(R(130 + 2 * 72 - 12, base - 360 - 12, 74, 384, "none", P["good"], 6, rx=10, id="important"))
    b.append(L(110, base + 4, 560, base + 4, P["grid"], 4))
    b.append(G("lbl-important", T(345, 790, "важен канал", 52, 800, P["good"], "middle")))
    b = [G("channels", *b[:-2]), *b[-2:]]

    def row(id_, y, name, ncol, lx, lw, lerr, xlab, wlab, gain):
        cy = y + 140
        parts = [card(640, y, 1180, 320), T(690, cy + 18, name, 60, 800, ncol)]
        parts += [R(850, cy - 30, lx, 60, P["orig"], rx=8), tex(xlab, 850 + lx / 2, cy + 110, 60, P["orig"], "middle")]
        parts += [C(1180, cy, 9, P["text"])]
        parts += [R(1220, cy - 30, lw, 60, P["quant"], rx=8), R(1220 + lw - 4, cy - 30, 26, 60, P["err"], rx=4),
                  tex(wlab, 1220 + lw / 2, cy + 110, 60, P["quant"], "middle")]
        parts += [arrow(1485, cy, 1532, cy, P["text"], 6, 24), R(1545, cy - 30, lerr, 60, P["err"], rx=8)]
        if gain:
            parts.append(pill(1545 + lerr + 24, cy - 34, 120, 68, r"\div s", P["good"], 52, tex_label=True))
        return G(id_, *parts)
    b.append(row("row-rtn", 280, "RTN", P["sub"], 290, 110, 220, "x", "w", False))
    b.append(row("row-awq", 640, "AWQ", P["quant"], 145, 220, 110, r"x \div s", r"w \times s", True))
    b.append(T(1650, 375, "грешка", 48, 800, P["err"], "middle", id="lbl-err"))
    return dict(num="3.1", title="AWQ", body="".join(b))


# ------------------------------------------------------------------ 4.3 AWQ loop
def s_awq_run():
    b = [G("data", ico_docs(120, 390, 150, P["sub"]), T(200, 640, "данни", 52, 800, P["sub"], "middle"))]
    b.append(arrow(290, 497, 385, 497, P["text"], id="a-data"))
    slabs = []
    for i in range(8):
        y = 300 + i * 58
        if i < 3:
            slabs.append(mbox(400, y, 220, 46, "awq", rx=8))
        elif i == 3:
            slabs += [R(400, y, 220, 46, P["orig"], rx=8), R(392, y - 8, 236, 62, "none", P["text"], 5, rx=12)]
        else:
            slabs.append(R(400, y, 220, 46, P["orig"], rx=8, op=0.5))
    b.append(G("layers", *slabs, T(510, 830, "слой", 52, 800, P["text"], "middle")))
    b.append(arrow(640, 497, 720, 497, P["text"], id="a-layer"))
    # search: error of 20 candidate scales, the minimum is kept
    bars = []
    for i in range(20):
        h = 50 + 200 * ((i - 12) / 12) ** 2
        best = i == 12
        bars.append(R(770 + i * 24, 650 - h, 16, h, P["good"] if best else P["sub"], rx=4, op=1 if best else 0.55))
    b.append(G("search", card(735, 300, 550, 400), T(1010, 375, "търсене", 52, 800, P["text"], "middle"),
               *bars, L(760, 654, 1262, 654, P["grid"], 3), ico_check(1048, 500, 46)))
    b.append(arrow(1305, 497, 1385, 497, P["text"], id="a-search"))
    b.append(G("result", mbox(1400, 474, 220, 46, "awq", rx=8), bitbar(1440, 560, 4, 30, 50, lambda i: P["quant"], 8),
               T(1510, 690, "4 бита", 60, 800, P["quant"], "middle"),
               mpill(1510, 730, 240, 70, "awq", "W4A16", 48)))
    b.append(G("loop", PATH("M1510,815 V900 H510 V868", P["sub"], 5, dash="14 12"),
               f'<polygon points="510,850 496,876 524,876" fill="{P["sub"]}"/>',
               R(900, 870, 180, 60, P["bg1"], rx=30), T(990, 918, "×40", 52, 800, P["sub"], "middle")))
    return dict(num="4.3", title="Квантизиране с AWQ", body="".join(b))


# ------------------------------------------------------------------ 3.2 K-types
def s_ktypes():
    x0, bw, gap = 400, 160, 15
    centers = [x0 + i * (bw + gap) + bw / 2 for i in range(8)]
    hc = (centers[0] + centers[-1]) / 2
    b = [G("lbl-rows", T(100, 352, "FP16", 52, 800, P["orig"]), T(100, 527, "6 бита", 52, 800, P["quant"]),
           T(100, 657, "4 бита", 52, 800, P["quant"]))]
    b.append(G("super-scale", R(hc - 220, 290, 440, 90, P["orig"], rx=45, op=0.18), R(hc - 220, 290, 440, 90, "none", P["orig"], 4, rx=45),
               tex(r"d,\; d_{\min}", hc, 350, 60, P["orig"], "middle")))
    b.append(G("fan", *[L(hc, 382, cx, 466, P["orig"], 3, op=0.7) for cx in centers]))
    b.append(G("sub-scales", *[R(cx - 70, 470, 140, 76, P["dark"], P["quant"], 4, rx=14) for cx in centers],
               *[tex(r"s,\, m", cx, 522, 48, P["quant"], "middle") for cx in centers]))
    b.append(G("links", *[L(cx, 548, cx, 590, P["quant"], 3, op=0.7) for cx in centers]))
    blocks = []
    for i, cx in enumerate(centers):
        x = cx - bw / 2
        blocks.append(R(x, 594, bw, 100, "none", P["grid"], 3, rx=10))
        for r in range(4):
            for c in range(8):
                blocks.append(R(x + 10 + c * 18, 604 + r * 21, 14, 17, P["quant"], rx=3, op=0.95))
    b.append(G("blocks", *blocks))
    b.append(G("brace-32", PATH(f"M{x0},{712} v14 H{x0 + bw} v-14", P["sub"], 4), T(x0 + bw / 2, 772, "32", 48, 800, P["sub"], "middle")))
    xe = x0 + 8 * (bw + gap) - gap
    b.append(G("brace-256", PATH(f"M{x0},{790} v14 H{xe} v-14", P["sub"], 4),
               T((x0 + xe) / 2, 852, "256", 48, 800, P["sub"], "middle")))
    tot = xe - x0
    w4, w6 = tot * 4 / 4.5, tot * 0.375 / 4.5
    b.append(G("budget", T(100, 965, "4,5 бита", 64, 800, P["text"]),
               R(x0, 910, w4, 80, P["quant"], rx=10),
               R(x0 + w4 + 4, 910, w6 - 4, 80, "url(#hatchq)", rx=6), R(x0 + w4 + 4, 910, w6 - 4, 80, "none", P["quant"], 3, rx=6),
               R(x0 + w4 + w6 + 4, 910, tot - w4 - w6 - 4, 80, P["orig"], rx=6)))
    return dict(num="3.2", title="K-типове", body=HATCH + "".join(b))


# ------------------------------------------------------------------ 4.2 Q4_K_M recipe
def s_q4km():
    n = 40
    x0, step, w = 330, 32, 26
    six = DATA["q4km_layer_q6k"]  # from q4km_gguf_info.json; same as the rule in section 4.2
    b = [G("legend", mpill(200, 340, 200, 70, "awq", "Q6_K", 48), mpill(200, 440, 200, 70, "q4", "Q4_K", 48))]
    # aligned bands for the first and last eighth
    b.append(G("bands", R(x0 - 10, 318, 5 * step + 14, 700, "none", P["quant"], 3, rx=12, dash="12 10", op=0.8),
               R(x0 + 35 * step - 10, 318, 5 * step + 14, 700, "none", P["quant"], 3, rx=12, dash="12 10", op=0.8)))
    cols = []
    for i in range(n):
        x = x0 + i * step
        cols.append(R(x, 330, w, 200, P["quant"], rx=5) if six[i] else R(x + 2, 332, w - 4, 196, P["dark"], P["quant"], 4, rx=5))
    b.append(G("strip", *cols))
    b.append(G("lm-head", R(1650, 330, 60, 200, P["quant"], rx=6), T(1680, 300, "lm_head", 48, 700, P["quant"], "middle", MONO)))
    b.append(G("idx", *[T(x0 + i * step + w / 2, 595, str(i), 48, 700, P["sub"], "middle") for i in (0, 20, 39)]))
    # AWQ output error per layer (measured; log scale)
    errs = DATA["awq_layer_mse_max"]
    lo, hi = -4.6, -0.2
    ys = [990 - (math.log10(e) - lo) / (hi - lo) * 330 for e in errs]
    pts = " ".join(f"{x0 + i * step + w / 2:.1f},{y:.1f}" for i, y in enumerate(ys))
    b.append(G("awq-err", L(x0 - 10, 1000, x0 + 39 * step + w + 10, 1000, P["grid"], 3),
               f'<polyline points="{pts}" fill="none" stroke="{P["err"]}" stroke-width="6" stroke-linejoin="round"/>',
               *[C(x0 + i * step + w / 2, y, 8, P["err"]) for i, y in enumerate(ys)]))
    b.append(G("lbl-err", T(100, 830, "грешка", 52, 800, P["err"]), mpill(200, 860, 200, 66, "awq", "AWQ", 48)))
    return dict(num="4.2", title="Квантизиране с K-типове: Q4_K_M", body="".join(b))


# ------------------------------------------------------------------ 4.4 resulting models
def s_models():
    x0, k = 400, 65
    t4 = x0 + 15 * 1.073741824 * k  # 15 GiB in GB
    rows = [("bf16", 340, 15.94, 1.64, "17,58 GB", None, 2),
            ("awq", 540, 4.14, 1.64, "5,79 GB", r"\div 3{,}0", 1),
            ("q4", 740, 4.77, 0.57, "5,35 GB", r"\div 3{,}3", 1)]
    b = [HATCH + f'<defs><pattern id="hatchs" width="14" height="14" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">'
         f'<rect width="14" height="14" fill="{P["sub"]}" opacity="0.3"/><line x1="0" y1="0" x2="0" y2="14" stroke="{P["sub"]}" stroke-width="6"/></pattern></defs>',
         G("legend", R(x0, 892, 70, 50, P["sub"], rx=8), T(x0 + 90, 935, "линейни", 48, 700, P["sub"]),
           R(x0 + 360, 892, 70, 50, "url(#hatchs)", rx=8), R(x0 + 360, 892, 70, 50, "none", P["sub"], 3, rx=8),
           T(x0 + 450, 935, "вграждане · lm_head", 48, 700, P["sub"]))]
    for kind, y, lin, emb, val, gain, ngpu in rows:
        parts = [mpill(215, y + 5, 230, 80, kind, size=52)]
        lw, ew = lin * k, emb * k
        parts.append(mbox(x0, y, lw, 90, kind, rx=10))
        emb_fill = "url(#hatchq)" if kind == "q4" else "url(#hatch)"
        emb_col = P["quant"] if kind == "q4" else P["orig"]
        parts += [R(x0 + lw + 4, y, ew - 4, 90, emb_fill, rx=6), R(x0 + lw + 4, y, ew - 4, 90, "none", emb_col, 3, rx=6)]
        if kind == "bf16":
            parts.append(T(x0 + lw - 24, y + 64, val, 56, 800, P["dark"], "end"))
        else:
            xe = x0 + lw + ew
            parts += [T(xe + 30, y + 64, val, 56, 800, P["quant"]),
                      pill(xe + 300, y + 11, 150, 68, gain, P["good"], 52, tex_label=True)]
        gx = 1600
        if ngpu == 2:
            parts += [ico_gpu(gx, y + 15, 60, P["sub"]), ico_gpu(gx + 95, y + 15, 60, P["sub"])]
        else:
            parts += [ico_gpu(gx, y + 15, 60, P["good"]), ico_check(gx + 100, y + 18, 54)]
        b.append(G(f"bar-{kind}", *parts))
    b.append(G("t4-line", L(t4, 300, t4, 860, P["text"], 4, "14 10"), T(t4, 282, "T4 · 15 GiB", 48, 800, P["text"], "middle")))
    b.append(pill(1530, 880, 285, 76, r"\mathrm{KV}\ \times 1{,}8", P["good"], 52, tex_label=True, id="kv-gain"))
    return dict(num="4.4", title="Получените модели", body="".join(b))


# ------------------------------------------------------------------ 5.2 perplexity
def s_ppl():
    b = []
    st = DATA["ppl_strip_awq"]  # 14 consecutive real tokens, positions >= 1025 (see tools/extract_data.py)
    x0, pw, base, H = 520, 64, 600, 260
    bars = []
    for i, (a, c_) in enumerate(zip(st["p_ref"], st["p_q"])):
        x = x0 + i * pw
        bars += [R(x, base - max(a * H, 4), 24, max(a * H, 4), P["orig"], rx=4, op=0.95),
                 R(x + 28, base - max(c_ * H, 4), 24, max(c_ * H, 4), P["quant"], rx=4)]
    b.append(G("dist", *bars, L(x0 - 20, base + 4, x0 + len(st["p_ref"]) * pw, base + 4, P["grid"], 4)))
    b.append(G("legend", mpill(215, 380, 230, 70, "bf16", size=48), mpill(215, 480, 230, 70, "awq", size=48)))
    b.append(T(x0 - 20, 300, "верен токен", 48, 800, P["text"], id="lbl-true"))
    # per-window perplexity ratio (measured), positions 1025-2047
    ax0, ax1, lo, hi = 420, 1780, 0.72, 1.28

    def X(v):
        return ax0 + (v - lo) / (hi - lo) * (ax1 - ax0)
    rnd = random.Random(4)
    b.append(L(X(1), 650, X(1), 960, P["orig"], 4, "12 10", id="ref"))
    for kind, y, vals, mean, lab in (("awq", 735, DATA["ppl_ratio_awq"], 22.40 / 22.21, "+0,9 %"),
                                     ("q4", 885, DATA["ppl_ratio_q4km"], 21.28 / 22.15, "−3,9 %")):
        parts = [mpill(215, y - 38, 230, 76, kind, size=48)]
        for v in vals:
            yy = y + rnd.uniform(-34, 34)
            parts.append(C(X(v), yy, 9, P["quant"], op=0.7) if kind == "awq" else C(X(v), yy, 8, "none", P["quant"], 3, op=0.85))
        parts += [R(X(mean) - 5, y - 52, 10, 104, P["text"], rx=4),
                  T(X(mean) + (24 if kind == "awq" else -24), y - 58, lab, 52, 800, P["text"], "start" if kind == "awq" else "end")]
        b.append(G(f"dots-{kind}", *parts))
    b.append(G("axis", L(ax0, 965, ax1, 965, P["grid"], 3),
               *[T(X(v), 1025, fmt(v, 1), 48, 700, P["sub"], "middle") for v in (0.8, 0.9, 1.0, 1.1, 1.2)]))
    return dict(num="5.2", title="Перплексия", body="".join(b))


# ------------------------------------------------------------------ 5.3 KL divergence
def s_kld():
    b = []
    st = DATA["kld_strip_awq"]  # 26 consecutive real tokens, positions >= 1025 (see tools/extract_data.py)
    vals, n = st["kld"], len(st["kld"])
    x0, step, w, base = 260, 60, 46, 600
    vmax = max(vals)
    flips = {i for i, f in enumerate(st["flip"]) if f}
    bars, toks = [], []
    for i, v in enumerate(vals):
        x = x0 + i * step
        h = 8 + v / vmax * 290
        bars.append(R(x, base - h, w, h, P["err"], rx=5))
        if i in flips:
            toks += [R(x + 2.5, 627.5, w - 5, w - 5, P["dark"], P["err"], 5, rx=8), ico_cross(x + 13, 640, 20, P["err"])]
        else:
            toks += [R(x, 625, w, w, P["text"], rx=8, op=0.1), R(x, 625, w, w, "none", P["text"], 3, rx=8)]
    b.append(G("kld-bars", *bars, L(x0 - 10, base + 4, x0 + n * step, base + 4, P["grid"], 3)))
    b.append(G("tokens", *toks))
    b.append(G("labels", mpill(160, 300, 140, 60, "awq", size=48), T(100, 520, "KLD", 52, 800, P["err"]),
               T(100, 665, "top-1", 48, 800, P["text"])))

    def kcard(id_, x, kind, kld, top1):
        return G(id_, card(x, 750, 730, 250), mpill(x + 140, 838, 220, 76, kind, size=48),
                 T(x + 300, 830, "KLD", 48, 700, P["sub"]), T(x + 300, 930, kld, 84, 800, P["err"]),
                 T(x + 500, 830, "top-1", 48, 700, P["sub"]), T(x + 500, 930, top1, 84, 800, P["text"]))
    b.append(kcard("card-awq", 260, "awq", "0,40", "81 %"))
    b.append(kcard("card-q4", 1040, "q4", "0,32", "84 %"))
    return dict(num="5.3", title="KL дивергенция", body="".join(b))


# ------------------------------------------------------------------ 5.4 benchmarks
def s_bench():
    x80, x100 = 500, 1200
    k = (x100 - x80) / 20

    def X(v):
        return x80 + (v - 80) * k
    rows = [("mmlu", "MMLU", 310, 97.1, 2.0, 97.7, 2.0, P["text"]),
            ("hellaswag", "HellaSwag", 490, 99.2, 1.9, 99.1, 1.9, P["text"]),
            ("gsm8k", "GSM8K", 670, 92.0, 3.5, 94.5, 3.4, P["err"])]
    b = [G("ref", L(x100, 300, x100, 850, P["orig"], 4, "12 10"), T(x100, 285, "BF16", 48, 800, P["orig"], "middle"))]
    for rid, name, y, a, ea, q, eq, col in rows:
        parts = [T(100, y + 75, name, 56, 800, col)]
        for kind, v, e, yy in (("awq", a, ea, y), ("q4", q, eq, y + 62)):
            xe = X(v)
            parts.append(mbox(x80, yy, xe - x80, 52, kind, rx=8))
            parts.append(L(X(v - e), yy + 26, X(min(v + e, 100.9)), yy + 26, P["text"], 4, op=0.9))
            parts.append(T(x80 + 22, yy + 42, fmt(v, 1) + " %", 48, 800, mtext_color(kind)))
        if rid == "gsm8k":
            parts.append(R(80, y - 14, x100 - 60, 142, "none", P["err"], 4, rx=16, dash="14 10"))
        b.append(G(f"row-{rid}", *parts))
    b.append(G("axis", L(x80, 860, x100, 860, P["grid"], 3),
               *[T(X(v), 920, f"{v} %", 48, 700, P["sub"], "middle") for v in (80, 90, 100)]))
    # one changed token bends a long answer
    px = [1400 + i * 44 for i in range(5)]
    parts = [card(1320, 290, 500, 590)]
    parts += [C(x, 560, 12, P["text"]) for x in px]
    parts += [L(1400, 560, 1590, 560, P["text"], 4)]
    parts += [C(1622, 560, 15, P["err"])]
    parts += [PATH("M1622,560 C1680,560 1700,430 1770,420", P["orig"], 6),
              PATH("M1622,560 C1680,560 1700,690 1770,700", P["quant"], 6),
              ico_check(1738, 340, 54), ico_cross(1744, 740, 46)]
    parts += [T(1570, 830, "500 токена", 48, 800, P["sub"], "middle")]
    b.append(G("answer", *parts))
    return dict(num="5.4", title="Резултати от тестовете", body="".join(b))


# ------------------------------------------------------------------ 5.5 conclusions
def s_conclusions():
    ca, cq = 1010, 1520
    b = [card(100, 270, 1720, 750), mpill(ca, 300, 280, 80, "awq", id="head-awq"), mpill(cq, 300, 280, 80, "q4", id="head-q4")]
    ys = [460, 580, 700, 820, 940]
    b.append(G("rules", *[L(150, y - 62, 1770, y - 62, P["line"], 2, op=0.35) for y in ys]))

    def mc_icon(x, y):
        return "".join(C(x + 24 + i * 60, y, 20, P["good"] if i == 1 else P["dark"], P["sub"], 4) for i in range(4))
    rows = [
        ("size", ico_ssd(170, ys[0] - 50, 120, 70, P["sub"]),
         [(ca, "5,79 GB", P["text"], r"\div 3{,}0"), (cq, "5,35 GB", P["text"], r"\div 3{,}3")]),
        ("gpu", ico_gpu(185, ys[1] - 55, 70, P["sub"]) + T(300, ys[1] + 2, "T4", 52, 800, P["sub"]),
         [(ca, "2 → 1", P["good"], None), (cq, "2 → 1", P["good"], None)]),
        ("kld", T(170, ys[2] + 2, "KLD · top-1", 52, 800, P["sub"]),
         [(ca, "0,40 · 81 %", P["text"], None), (cq, "0,32 · 84 %", P["text"], None)]),
        ("choice", mc_icon(170, ys[3] - 16) + T(430, ys[3] + 2, "A–D", 52, 800, P["sub"]),
         [(ca, "97–99 %", P["good"], None), (cq, "97–99 %", P["good"], None)]),
        ("gsm8k", T(170, ys[4] + 2, "GSM8K", 52, 800, P["err"]),
         [(ca, "92,0 %", P["err"], None), (cq, "94,5 %", P["err"], None)]),
    ]
    for (rid, icon, cells), y in zip(rows, ys):
        parts = [icon]
        for cx, val, col, gain in cells:
            if gain:
                parts += [T(cx - 30, y + 2, val, 60, 800, col, "end"), pill(cx, y - 44, 150, 64, gain, P["good"], 48, tex_label=True)]
            else:
                parts.append(T(cx, y + 2, val, 60, 800, col, "middle"))
        b.append(G(f"row-{rid}", *parts))
    return dict(num="5.5", title="Изводи", body="".join(b))


SLIDES345 = [s_links, s_conditions, s_repro, s_pipeline, s_awq, s_awq_run, s_ktypes, s_q4km,
             s_models, s_ppl, s_kld, s_bench, s_conclusions]
