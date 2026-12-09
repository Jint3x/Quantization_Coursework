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
phone (earbud taps / buttons) --POST /api/cmd + password--> Worker --> Durable Object {slide, animate}
projector (Chrome, fullscreen)  <--GET /api/state every 500 ms--  Worker
laptop keyboard: Ctrl+Q / Ctrl+E = manual mode (no server)
```

| Route | Purpose |
|---|---|
| `/` | Projector page, opens on the pre-talk checklist |
| `/?skip` | Projector page without the checklist (emergency / testing) |
| `/<CONTROL_PATH>` | Phone dashboard (secret path, password built in at serve time) |
| `GET /api/state` | `{slide, animate}` |
| `POST /api/cmd` | `{"cmd": "next"\|"prev"\|"animate"\|"reset", "password": "…"}` or `{"cmd": "display", "display": {contrast?, brightness?, zoom?, bg?}, …}` (`{}` = reset display) |

Earbuds (Redmi Buds 8 Lite, set in the Xiaomi Earbuds app): **1 tap = play/pause → animate, 2 taps = next track → next, 3 taps = previous track → prev**.

**Live display tuning (phone → Display panel):** contrast 0.7–1.8, brightness 0.6–1.5, zoom 1.00–1.25
(enlarges the slide content, anchored high so the bottom is not pushed down), background gradient / dark / black.
Stored on the server, so a reload keeps it; works during the talk.

**Checklist:** 7 checks, each gesture once: dashboard Next → Start animation → Prev → Reset; earbuds 1 → 2 → 1 → 2 → 3 taps;
keys Ctrl+Q → → → ← → Space → Ctrl+E. **Skip all checks** closes it and follows the server (e.g. after a reload mid-talk).

**Animations:** one soft fade of the diagram (no step-by-step builds) on the 10 slides in `src/anims.ts`;
set `ANIMATED = []` to drop them. Slide changes use a gentle 450 ms fade.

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
| `src/anims.ts` | Slide animations (GSAP). First and last frame = full diagram. 10 animated slides |
| `src/control.ts` | Phone dashboard + earbud remote (Media Session API, near-silent loop, feedback tones) |
| `tests/e2e.mjs` | End-to-end test of every control path |

### Changes from the architecture document
- No Reveal.js: a fixed 1920×1080 stage scaled to the screen (its navigation and keys would be off anyway).
- No `@vitejs/plugin-legacy`: build target Chrome 100+ (covers a laptop several years behind).
- Password and dashboard path are Cloudflare **secrets**, not in the code, because this repo is public.
- Static files are embedded in the Worker (Cloudflare's separate asset upload was not usable from the agent's session).
- Reset on the dashboard needs a second tap within 2 s; a single tap that arrives as both play and pause counts once.

### Day of the talk
Phone (Galaxy A57): Chrome battery → Unrestricted, and Chrome in *Never sleeping apps*; Do Not Disturb; close music apps; mobile data.
Laptop: Chrome fullscreen, charger, sleep/screen-off/notifications off. Run the full checklist before the audience arrives.
Fallbacks: earbuds → dashboard buttons → laptop keys (Ctrl+Q / Ctrl+E, works without network).
