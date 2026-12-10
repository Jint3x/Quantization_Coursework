# Presentation: Квантизация на големи езикови модели

Two outputs from **one source** (`deck/slides.py` + `deck/slides345.py`):

| Folder | What | Build |
|---|---|---|
| `deck/` | Diagram generator (Python + SVG) and the **PPTX** (`deck/Kvantizatsiya_LLM.pptx`, static, no animations) | `cd deck && python3 build.py` (needs `pip install python-pptx segno`, Node + `tools/` deps, Playwright Chromium) |
| `web/` | **Live website**: projector page, phone remote, Cloudflare Worker | see below |

Context for the slides: `deck/HANDOFF.md`, `deck/DECISIONS.md`, `deck/ANIMATIONS.md`.

## Website

Live: **https://quantd12.jintexgaming.workers.dev** (projector page + checklist). Cloudflare Workers free plan.

```
phone (earbud taps / buttons) --POST /api/cmd + password--> Worker --> Durable Object {slide}
projector (Chrome, fullscreen)  <--GET /api/state every 500 ms--  Worker
laptop keyboard: Ctrl+Q / Ctrl+E = manual mode (no server)
```

| Route | Purpose |
|---|---|
| `/` | Projector page, opens on the pre-talk checklist |
| `/?skip` | Projector page without the checklist (emergency / testing) |
| `/<CONTROL_PATH>` | Phone dashboard (secret path, password built in at serve time) |
| `GET /api/state` | `{slide, n, cmd}` |
| `POST /api/cmd` | `{"cmd": "next"\|"prev"\|"reset", "password": "…"}` |

Earbuds (Redmi Buds 8 Lite, set in the Xiaomi Earbuds app): **2 taps = next track → next, 3 taps = previous track → prev**. 1 tap (play/pause) sends nothing; it only keeps the inaudible 20 Hz hum loop playing (the hum makes Chrome count the page as playing sound, so it is not frozen ~5 min after the phone locks).

**Checklist:** 6 checks (Screen = fullscreen only), each gesture once: dashboard Next → Prev → Reset; earbuds 2 → 2 → 3 taps;
keys Ctrl+Q → → → ← → Ctrl+E. **Skip all checks** closes it and follows the server (e.g. after a reload mid-talk).

**Loops (no animation commands):** slides 2, 3, 7, 11, 12, 15, 20 and 22 (PPTX numbering) have a soft highlight loop that runs
the whole time the slide is shown; the full diagram is always visible. There is no animate command, button or tap.
Source: `demos/make_loops.py` (writes the `demos/slideNN_loop.html` previews and `web/src/loops.gen.ts`; edit there and
run `python3 demos/make_loops.py`). Slide changes use a gentle 450 ms fade.

**Website-only last slide (30, "Заключение"):** looping meme (Tenor GIF converted to animated WebP, `deck/web_extra/necklace.webp`),
added by `deck/export_web.py`. It is not in the PPTX (29 slides); the server allows slides 1–30 (`SLIDE_COUNT`).

**Slide order changed on 2026-12-10:** hardware/software quantization moved to slide 7, W×A right after it (slide 8), granularity before symmetric/asymmetric,
calibration before static/dynamic, "Равномерна и неравномерна квантизация" removed (order in `deck/slides.py` → `SLIDES`).
The original 30-slide PPTX is kept as `deck/Kvantizatsiya_LLM_old_order.pptx` (website: commit `14604c2`); the first 29-slide order
(W×A at 10) as `deck/Kvantizatsiya_LLM_previous_29.pptx` (website: commit `a5db075`).
Loops follow their slide by title (`demos/make_loops.py` reads the manifest), so reordering never needs loop changes.

Old step-by-step preview (not used): `python3 demos/make_demo.py` → `demos/slide06_animation.html`.

**Deploy note:** after `wrangler deploy`, a Durable Object that is busy (projector polling) keeps running the old
code until it goes idle for about a minute. Don't deploy during the talk.

### Secrets (never in this public repo)
`CMD_PASSWORD` and `CONTROL_PATH` are Cloudflare Worker secrets.
**Before the talk, rotate both and revoke the agent's API token:**
1. dash.cloudflare.com → Workers & Pages → `quantd12` → Settings → Variables and Secrets → edit `CMD_PASSWORD` (new long random string) and `CONTROL_PATH` (e.g. `control-` + 12 random letters) → Deploy.
2. Open the dashboard on the phone at `https://quantd12.jintexgaming.workers.dev/<new CONTROL_PATH>`.
3. My Profile → API Tokens → delete the token you made for the agent.

### Develop / deploy
```bash
cd web && npm install
npm run export          # regenerate public/deck/ from the Python slides
printf 'CMD_PASSWORD=devpass123\nCONTROL_PATH=control-dev\n' > .dev.vars
npm run dev             # http://127.0.0.1:8787
npm test                # end-to-end check (Playwright), needs NODE_PATH=$(npm root -g) if playwright is global
npm run deploy          # needs CLOUDFLARE_API_TOKEN (+ CLOUDFLARE_ACCOUNT_ID)
```
`npm run build` = Vite build (target Chrome 100+) + `scripts/embed.mjs`, which packs all files into the Worker
(`worker/files.gen.ts`), so the Worker serves everything itself.

| File | Role |
|---|---|
| `worker/index.ts` | Worker + Durable Object (state, repeat filter 500 ms, slide range 1–30, password check) |
| `src/projector.ts` | Stage 1920×1080, polling (500 ms; 10 s after 15 min idle; paused when hidden), manual mode |
| `src/checklist.ts` | Pre-talk checklist (8 checks; Start unlocks when all pass and the server is at slide 1) |
| `src/loops.gen.ts` | Slide loops (GSAP), generated by `demos/make_loops.py`; `startLoop(n, svg)` returns a stop function |
| `src/control.ts` | Phone dashboard + earbud remote (Media Session API, inaudible 20 Hz hum loop, feedback tones) |
| `tests/e2e.mjs` | End-to-end test of every control path |

### Changes from the architecture document
- No Reveal.js: a fixed 1920×1080 stage scaled to the screen (its navigation and keys would be off anyway).
- No `@vitejs/plugin-legacy`: build target Chrome 100+ (covers a laptop several years behind).
- Password and dashboard path are Cloudflare **secrets**, not in the code, because this repo is public.
- Static files are embedded in the Worker (Cloudflare's separate asset upload was not usable from the agent's session).
- Reset on the dashboard needs a second tap within 2 s; earbud single taps do nothing.

### Day of the talk
Phone (Galaxy A57): Chrome battery → Unrestricted, and Chrome in *Never sleeping apps*; Do Not Disturb; close music apps; mobile data.
Laptop: Chrome fullscreen, charger, sleep/screen-off/notifications off. Run the full checklist before the audience arrives.
Fallbacks: earbuds → dashboard buttons → laptop keys (Ctrl+Q / Ctrl+E, works without network).
