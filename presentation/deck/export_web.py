"""Export the slides for the website (presentation/web/public/deck/).

python3 export_web.py

Same source as the PPTX (slides.py + slides345.py), so the two never drift apart. Writes:
  background.svg          the shared background
  NN.svg                  one per slide (01 = title slide), title as live text + the diagram (same lift as the PPTX)
  manifest.json           [{n, num, title, file}] in presentation order
  fonts/*.woff2           Sofia Sans, self-hosted
"""
import json, os, sys
from fontTools.ttLib import TTFont

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lib import P, svg_doc, ROOT
import build as B
import slides as S

OUT = os.path.join(ROOT, "..", "web", "public", "deck")


def esc(t):
    return t.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def title_slide():
    y = -B.TITLE_SLIDE_LIFT
    return svg_doc(
        f'<g id="title-slide" transform="translate(0,{y})">'
        f'<text id="t-title" x="140" y="420" font-family="Sofia Sans" font-size="80" font-weight="800" fill="{P["text"]}">{esc(B.TITLE)}</text>'
        f'<rect id="t-bar" x="140" y="478" width="160" height="12" fill="{P["quant"]}"/>'
        f'<text id="t-author" x="140" y="585" font-family="Sofia Sans" font-size="48" font-weight="700" fill="{P["text"]}">{esc(B.AUTHOR)}</text>'
        f'<text id="t-facnum" x="140" y="650" font-family="Sofia Sans" font-size="37" font-weight="400" fill="{P["sub"]}">{esc(B.FACNUM)}</text>'
        '</g>')


def main():
    os.makedirs(f"{OUT}/fonts", exist_ok=True)
    open(f"{OUT}/background.svg", "w").write(B.background_svg())
    man = [dict(n=1, num="title", title=B.TITLE, file="01.svg")]
    open(f"{OUT}/01.svg", "w").write(title_slide())
    for i, f in enumerate(S.SLIDES, 2):
        sp = f()
        title = (f'<text class="slide-title" x="140" y="{200 - (110 - B.TITLE_Y)}" font-family="Sofia Sans" '
                 f'font-size="80" font-weight="800" fill="{P["text"]}">{esc(sp["title"])}</text>')
        body = f'{title}<g id="diagram" transform="translate(0,{-sp.get("lift", B.LIFT)})">{sp["body"]}</g>'
        name = f"{i:02d}.svg"
        open(f"{OUT}/{name}", "w").write(svg_doc(body))
        man.append(dict(n=i, num=sp["num"], title=sp["title"], file=name))
    json.dump(man, open(f"{OUT}/manifest.json", "w"), ensure_ascii=False, indent=1)
    for n in ("Regular", "SemiBold", "Bold", "ExtraBold"):
        ft = TTFont(f"{ROOT}/fonts/SofiaSans-{n}.ttf")
        ft.flavor = "woff2"
        ft.save(f"{OUT}/fonts/SofiaSans-{n}.woff2")
    print(f"{len(man)} slides -> {os.path.normpath(OUT)}")


if __name__ == "__main__":
    main()
