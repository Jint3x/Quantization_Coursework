# Презентация „Квантизация на LLM“ — решения

Living record of what was decided and why. Update whenever a decision changes.

## Deliverables
1. **PPTX presentation** (primary — handed to the professor; fallback for the talk).
2. **Live website presentation** (if time allows) — reuses the same diagrams, animated.

## Diagram → animation pipeline
- Every diagram is authored once as a parameterized **SVG** with named element ids (one generator per diagram).
- **The static slide = the final frame of the animation.** PPTX gets that frame as a high-res image (2× of 1920×1080); slide titles stay native, editable PowerPoint text.
- The website animates the same SVG elements from the start state to the end state.
- *Why:* each diagram is designed once; the deck and the website can never drift apart.

## Palette — C · „Чертеж“ (blueprint)  ✅ chosen
| Role | Hex | Use |
|---|---|---|
| Background (centre → edge radial) | `#164A9C` → `#0B2A63` | slide background |
| Background stray lines | `#8CB8FF` (35–70 % opacity, soft glow) | decorative lines/nodes, kept to edges; centre stays clean |
| Text | `#FFFFFF` | titles, main labels |
| Secondary text | `#C3D6F7` | axis labels, small numbers |
| **Original / full precision (BF16)** | `#9AF2FF` (ice cyan) | anything “before quantization” |
| **Quantized value** | `#FFB020` (orange) | anything “after quantization” |
| **Error / outlier** | `#FF6B6B` (coral) | errors, lost values, problems |
| **Gain / benefit** | `#7CFFB2` (mint) | savings, speed-ups, improvements |
| Grid / axes | `#B5CCF2` | number lines, ticks, matrix borders |

- *Why C:* in the washed-out-projector simulation it stays clearly blue and keeps the most contrast; a lighter deep-blue background suffers less from a projector’s grey blacks than a near-black navy.
- *Why fixed colour roles:* the same colour means the same thing on every slide (cyan = original, orange = quantized, coral = error, mint = gain). Viewers learn it once, and the website animations can carry an element across slides without recolouring.
- Lines ≥ 3 px, dots ≥ 20 px radius: thin strokes disappear on projectors.

## Typography
- Font: **Sofia Sans** (Google Fonts) — Bulgarian Cyrillic letterforms (`lang="bg"`). *Why:* designed for Bulgarian, modern, scientific look.
- Minimum size: **24 pt** in PowerPoint (= 48 px on a 1920×1080 render). *Why:* projector legibility. Enforced in code (`lib.T` asserts ≥ 48 px).
- Slide titles are native PowerPoint text in Sofia Sans → **install the TTFs from `fonts/` on the presenting computer** (python-pptx cannot embed fonts). Diagrams are images, so they look right everywhere.
- Bold, high-contrast figures; numbers large.

## Vertical placement (projector)
- **Everything sits higher on the slide** (user request: the bottom of the projected image may be hidden for students at the back).
  - Slide titles: text box top at y = 70 px (was 110).
  - Diagrams: drawn 70 px higher than their coordinates in `slides*.py` (`LIFT` in `build.py`); slides 1.1 and 2.2.10 use 50 px because their top elements sit close to the title (`lift=50` in their return dict).
  - Title slide: title, accent bar and name moved up by 40 px.
  - Result: the lowest diagram element is at about y = 960 of 1080 (was about 1030); nothing is clipped at the top.
- The coordinates inside `slides*.py` are unchanged, so the SVG ids and the animation plan still apply; the SVGs in `svg/` wrap each diagram in one `<g transform="translate(0,-LIFT)">`.

## Content rules
- All slide text in **Bulgarian**.
- **Max 6 words per slide.** Formulas do not count (confirmed). Numbers, units, format names (BF16, INT4, 14 GB) and product names (llama.cpp) are treated the same way.
- **No section numbering on slides** (removed on request) — the title alone identifies the slide.
- **Slide title = the name of the subsection / characteristic** (e.g. „Симетрична и асиметрична квантизация“). No slogans, no “catchy” titles.
- **One slide = one diagram = the MAIN concept of the subsection.** Not edge cases, not side-experiments, not exceptions (e.g. outliers are NOT the main point of 2.2.2).
- Where a subsection is defined by formulas, the core formulas are on the slide (2.2.2: q = clip(round(w/s), −qmax, qmax) and ŵ = q·s).
- When a diagram shows reduction (e.g. formats), the reduced version is generated **below** the full one, never replacing it — the comparison must stay visible.

## Structure
- Slide 0: title slide only — „Квантизация на големи езикови модели“, Александър Димитров, Фак. № 229knr.
- Section 1 „Въведение“ → slide „Обучение и извод“ (training vs inference, as in the document).
- 1.1: inference in detail + storage/VRAM amounts annotated to show the problem.
- Sections 1 and 2: one slide per subsection (16 slides).
- 2.2.1 shows exactly FP32, BF16, INT8, NVFP4.
- 2.2.8 shows pretraining in NVFP4, QAT, QAD, PTQ (the “at load time” station was removed).
- Bit-field colours on 2.2.1 only: sign = white, exponent = cyan, mantissa = mint, integer bits = orange.
- Sections 3, 4, 5: merged into **13 slides** (agreed in 3 rounds), built from `slides345.py`:
  4.0 Практическа част (QR) · 4.1a Условия на експеримента (tools) · 4.1b Възпроизводимост · 4.1c Последователност на работа ·
  3.1 AWQ · 4.3 Квантизиране с AWQ · 3.2 K-типове · 4.2 Квантизиране с K-типове: Q4_K_M · 4.4 Получените модели ·
  5.2 Перплексия · 5.3 KL дивергенция · 5.4 Резултати от тестовете · 5.5 Изводи. (5.1 Методология has no own slide; its parts are spread over 4.1c, 5.2–5.4.)
- QR slide: **only the codes and the name of what they point to** (Код / AWQ / Q4_K_M + platform). No URLs on the slide.
- Experiment-conditions slide = **which tools / engines / formats / hardware were used** (not "the model doesn't fit"). Reproducibility (what a person needs) is its own slide.
- **Minimal math** on the method slides (AWQ, AWQ run, K-types, Q4_K_M): pictures, no formulas beyond labels like x ÷ s.
- **Quantization time (1,9 ч / 8 мин) appears only on one shared slide** (Последователност на работа), nowhere else.
- **Two quantized models, one quantized colour:** AWQ = **solid orange**, Q4_K_M = **outlined orange** (dark fill + orange stroke); BF16 original = cyan. Labels always next to bars. (Chosen over adding a 6th colour.)
- Tests and conclusions are **separate slides**.
- **Data source rule (user): the coursework document is the source of truth.** Every number printed on a slide is the document's value (sizes, times, KLD, top-1, perplexity changes, test scores, quota). The project repo (`github.com/Jint3x/Quantization_Coursework`, `analysis_pack/`) is used only for detailed series the document shows as figures or does not print: per-window perplexity ratios (5.2, = Fig. 24), AWQ per-layer error (4.2, = Fig. 21), real per-token strips (5.2 correct-token probabilities, 5.3 KLD + top-1 changes, AWQ vs BF16, positions ≥ 1025), and the Q4_K_M per-layer tensor types. All of these were checked against the document and agree (e.g. 61/95 windows below 1, 20/40 Q6_K layers, KLD 0,399/0,324, top-1 81,1/84,2 %). If the two ever differ, use the document. Extracted by `tools/extract_data.py` into `data/experiment.json`.
- Still schematic (no per-item data exists or it is a concept picture): the AWQ channel/scaling picture (3.1), the 20 candidate bars of the AWQ search (4.3; the repo stores only the start and best error per group), and the 500-token answer path (5.4).

## Status
- [x] Palette — C
- [x] Sections 1–2 diagrams agreed (round 2) and built as static slides
- [x] Animation plan for sections 1–2 → `ANIMATIONS.md`
- [x] Sections 3–5 merge plan (13 slides)
- [x] PPTX for sections 3–5 + animation plan
- [x] PPTX finished (30 slides, final user edits applied)
- [ ] Website ← next

## Files
- `slides.py` — one function per slide (sections 1–2); `slides345.py` — sections 3–5; `data/experiment.json` — measured data. `lib.py` — palette, text/shape/icon/TeX helpers.
- `build.py` — renders SVG → PNG (2×) and assembles `Kvantizatsiya_LLM.pptx`. Run `python3 build.py` (or `python3 build.py 2.2.2` for one slide).
- `svg/` — the diagram SVGs with element ids (input for the website animations).
- `ANIMATIONS.md` — per-slide animation plan.
- `tools/` — MathJax TeX→SVG and the Playwright renderer.
