"""Build the deck: SVG diagrams -> PNG -> PPTX (+ previews).

python3 build.py            # everything
python3 build.py 2.2.2      # only re-render that slide's images, then rebuild the PPTX
"""
import json, math, os, random, subprocess, sys
from pptx import Presentation
from pptx.util import Emu, Pt
from pptx.dml.color import RGBColor
from pptx.enum.lang import MSO_LANGUAGE_ID
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lib import P, svg_doc, ROOT, FONT
import slides as S

OUT = os.path.join(ROOT, "build")
SVG_DIR = os.path.join(ROOT, "svg")
for d in (OUT, SVG_DIR, f"{OUT}/png", f"{OUT}/preview"):
    os.makedirs(d, exist_ok=True)

FONT_CSS = "".join(
    f"@font-face{{font-family:'Sofia Sans';src:url('file://{ROOT}/fonts/SofiaSans-{n}.ttf');font-weight:{w};}}"
    for n, w in (("Regular", 400), ("SemiBold", 600), ("Bold", 700), ("ExtraBold", 800)))

TITLE = "Квантизация на големи езикови модели"
AUTHOR = "Александър Димитров"
FACNUM = "Фак. № 229knr"

# Vertical placement (px on the 1920x1080 canvas). Everything sits higher than the original layout because
# the bottom of the projected image may be hidden for students at the back (user request).
TITLE_Y = 70          # top of the slide-title text box (was 110)
LIFT = 70             # every diagram is drawn this much higher than its coordinates in slides*.py
                      # (a slide can override it with a "lift" key, used where its top sits close to the title)
TITLE_SLIDE_LIFT = 40  # title slide: title, accent bar and name move up by this much


def background_svg(seed=7):
    rnd = random.Random(seed)
    out = [f'<defs><radialGradient id="bg" cx="0.5" cy="0.42" r="0.8"><stop offset="0" stop-color="{P["bg0"]}"/>'
           f'<stop offset="1" stop-color="{P["bg1"]}"/></radialGradient></defs>',
           '<rect width="1920" height="1080" fill="url(#bg)"/>']
    for x in range(0, 1921, 60):  # faint blueprint grid
        out.append(f'<line x1="{x}" y1="0" x2="{x}" y2="1080" stroke="{P["line"]}" stroke-width="1" opacity="0.06"/>')
    for y in range(0, 1081, 60):
        out.append(f'<line x1="0" y1="{y}" x2="1920" y2="{y}" stroke="{P["line"]}" stroke-width="1" opacity="0.06"/>')
    for _ in range(18):  # stray lines near the corners, centre kept clean
        cx0, cy0 = rnd.choice([(0, 0), (1920, 0), (0, 1080), (1920, 1080)])
        x0, y0 = cx0 + rnd.uniform(-200, 200), cy0 + rnd.uniform(-150, 150)
        a, ln = rnd.uniform(0, 2 * math.pi), rnd.uniform(500, 1100)
        x1, y1 = x0 + ln * math.cos(a), y0 + ln * math.sin(a)
        qx, qy = (x0 + x1) / 2 + rnd.uniform(-250, 250), (y0 + y1) / 2 + rnd.uniform(-250, 250)
        op, w = rnd.uniform(0.35, 0.7), rnd.choice([2, 3, 4])
        d = f"M{x0:.0f},{y0:.0f} Q{qx:.0f},{qy:.0f} {x1:.0f},{y1:.0f}"
        out.append(f'<path d="{d}" stroke="{P["line"]}" stroke-width="{w * 5}" fill="none" opacity="{op * 0.18:.2f}"/>')
        out.append(f'<path d="{d}" stroke="{P["line"]}" stroke-width="{w}" fill="none" opacity="{op:.2f}"/>')
    for _ in range(5):
        x, y = rnd.choice([(rnd.uniform(0, 80), rnd.uniform(0, 1080)), (rnd.uniform(1840, 1920), rnd.uniform(0, 1080)),
                           (rnd.uniform(0, 1920), rnd.uniform(1045, 1080))])
        out.append(f'<circle cx="{x:.0f}" cy="{y:.0f}" r="7" fill="{P["line"]}" opacity="0.8"/>')
    return svg_doc("".join(out))


def page(svg, extra=""):
    return (f'<!DOCTYPE html><html lang="bg"><head><meta charset="utf-8"><style>{FONT_CSS}'
            f'html,body{{margin:0;background:transparent}} svg{{display:block}}</style></head><body>{svg}{extra}</body></html>')


def title_overlay(num, title):
    return svg_doc(
        f'<text x="140" y="{200 - (110 - TITLE_Y)}" font-family="Sofia Sans" font-size="80" font-weight="800" fill="{P["text"]}">{title}</text>')


def render(jobs):
    jf = f"{OUT}/jobs.json"
    json.dump(jobs, open(jf, "w"))
    subprocess.run(["node", f"{ROOT}/tools/render.js", jf], check=True)


def main(only=None):
    specs = [f() for f in S.SLIDES]
    bg = background_svg()
    open(f"{SVG_DIR}/00_background.svg", "w").write(bg)
    jobs = []
    if not only or not os.path.exists(f"{OUT}/png/background.png"):
        jobs.append(dict(html=page(bg), out=f"{OUT}/png/background.png", w=1920, h=1080, scale=2))
    for i, sp in enumerate(specs, 1):
        name = f"{i:02d}_{sp['num'].replace('.', '-')}"
        if only and sp["num"] != only and os.path.exists(f"{OUT}/png/{name}.png"):
            continue  # single-slide mode: still render slides whose PNG is missing (fresh checkout)
        diag = svg_doc(f'<g transform="translate(0,{-sp.get("lift", LIFT)})">{sp["body"]}</g>')
        open(f"{SVG_DIR}/{name}.svg", "w").write(diag)
        jobs.append(dict(html=page(diag), out=f"{OUT}/png/{name}.png", w=1920, h=1080, scale=2, transparent=True))
        prev = ('<div style="position:relative;width:1920px;height:1080px">'
                f'<div style="position:absolute;inset:0">{bg}</div>'
                f'<div style="position:absolute;inset:0">{title_overlay(sp["num"], sp["title"])}</div>'
                f'<div style="position:absolute;inset:0">{diag}</div></div>')
        jobs.append(dict(html=page(prev), out=f"{OUT}/preview/{name}.png", w=1920, h=1080, scale=1))
    render(jobs)
    build_pptx(specs)


EMU = 6350  # per px at 1920 px = 13.333 in


def add_text(slide, x, y, w, h, runs, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP):
    tb = slide.shapes.add_textbox(Emu(x * EMU), Emu(y * EMU), Emu(w * EMU), Emu(h * EMU))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    for i, (text, size, bold, color, space) in enumerate(runs):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        if space:
            p.space_before = Pt(space)
        r = p.add_run()
        r.text = text
        f = r.font
        f.name, f.size, f.bold = FONT, Pt(size), bold
        f.color.rgb = RGBColor.from_string(color.lstrip("#"))
        f.language_id = MSO_LANGUAGE_ID.BULGARIAN
    return tb


def build_pptx(specs):
    prs = Presentation()
    prs.slide_width, prs.slide_height = Emu(1920 * EMU), Emu(1080 * EMU)
    blank = prs.slide_layouts[6]
    bgp = f"{OUT}/png/background.png"

    s = prs.slides.add_slide(blank)
    s.shapes.add_picture(bgp, 0, 0, prs.slide_width, prs.slide_height)
    bar = s.shapes.add_shape(1, Emu(140 * EMU), Emu((478 - TITLE_SLIDE_LIFT) * EMU), Emu(160 * EMU), Emu(12 * EMU))
    bar.fill.solid(); bar.fill.fore_color.rgb = RGBColor.from_string(P["quant"].lstrip("#")); bar.line.fill.background()
    add_text(s, 140, 160 - TITLE_SLIDE_LIFT, 1640, 280, [(TITLE, 60, True, P["text"], 0)], anchor=MSO_ANCHOR.BOTTOM)
    add_text(s, 140, 540 - TITLE_SLIDE_LIFT, 1640, 200, [(AUTHOR, 36, True, P["text"], 0), (FACNUM, 28, False, P["sub"], 10)])

    for i, sp in enumerate(specs, 1):
        name = f"{i:02d}_{sp['num'].replace('.', '-')}"
        s = prs.slides.add_slide(blank)
        s.shapes.add_picture(bgp, 0, 0, prs.slide_width, prs.slide_height)
        s.shapes.add_picture(f"{OUT}/png/{name}.png", 0, 0, prs.slide_width, prs.slide_height)
        add_text(s, 140, TITLE_Y, 1700, 110, [(sp["title"], 40, True, P["text"], 0)])
    out = os.path.join(ROOT, "Kvantizatsiya_LLM.pptx")
    prs.save(out)
    print("saved", out, len(prs.slides), "slides")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
