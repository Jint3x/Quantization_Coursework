# Квантизация на LLM — presentation source

Everything needed to regenerate the slides. **New session? Start with `HANDOFF.md`.** See `DECISIONS.md` for the design rules and `ANIMATIONS.md` for the website animation plan.

## Edit a diagram
1. Open `slides.py` (sections 1–2) or `slides345.py` (sections 3–5); each slide is one function (e.g. `s_basic_step` = 2.2.2, `s_awq` = 3.1). Coordinates are on a 1920×1080 canvas. Measured chart data is in `data/experiment.json`.
2. Shared colours, text, shapes, icons and TeX formulas are in `lib.py`.
3. Rebuild: `python3 build.py` (all) or `python3 build.py 2.2.2` (one slide).
   Output: `Kvantizatsiya_LLM.pptx`, `svg/` (editable diagram SVGs with element ids), `build/preview/` (full-slide PNG previews).

## One-time setup
```
pip install python-pptx segno
cd tools && npm install      # MathJax (TeX → SVG); also needs: npm i -g playwright && npx playwright install chromium
```
Install the fonts in `fonts/` (Sofia Sans, also JetBrains Mono for code labels) — needed for rendering and for the PPTX titles.
