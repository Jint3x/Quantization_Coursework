// Projector page: shows the slide the server says, plays its animation, runs the pre-talk checklist.
// Server control (default): polls GET /api/state; keys do nothing. Ctrl+Q / Ctrl+E: manual mode (local keys).

import type { gsap } from "gsap";
import { ANIMS, SAMPLE_SLIDE } from "./anims";
import { runChecklist, ChecklistHooks } from "./checklist";

type Display = { contrast: number; brightness: number; zoom: number; bg: "grad" | "dark" | "black" };
type State = { slide: number; animate: boolean; display?: Display; n?: number; cmd?: string };
type Slide = { n: number; num: string; title: string; file: string };

const POLL_MS = 500;            // open item in the doc: 500 or 250 ms, decided after rehearsal
const CHECK_POLL_MS = 250;      // faster while the checklist is open (gesture detection)
const IDLE_AFTER_MS = 15 * 60_000;
const IDLE_POLL_MS = 10_000;

const params = new URLSearchParams(location.search);
const stage = document.getElementById("stage")!;
const slideEl = document.getElementById("slide")!;
const badge = document.getElementById("manual-badge")!;

let manifest: Slide[] = [];
const svgText = new Map<number, string>();
let shown = 0;                       // slide number on screen
let tl: gsap.core.Timeline | null = null;
let last: State | null = null;       // last server state seen
let lastChange = Date.now();
let manual = false;
let checklistOpen = false;
let pollTimer = 0;
let onState: ((s: State, prev: State | null) => void) | null = null;   // checklist listener
let onKey: ((k: string) => void) | null = null;

// ---------------------------------------------------------------- stage scaling (fixed 1920x1080)
let zoom = 1;
function fit() {
  const k = Math.min(innerWidth / 1920, innerHeight / 1080);
  stage.style.transform = `scale(${k})`;
  // zoom enlarges the slide content (not the checklist); anchored high so the bottom is not pushed down
  slideEl.style.transform = zoom === 1 ? "" : `scale(${zoom})`;
  slideEl.style.transformOrigin = "50% 30%";
}

/** Picture settings from the phone: contrast, brightness, zoom, background. */
let lastDisplay = "";
function applyDisplay(d?: Display) {
  if (!d) return;
  const key = JSON.stringify(d);
  if (key === lastDisplay) return;
  lastDisplay = key;
  stage.style.filter = d.contrast === 1 && d.brightness === 1 ? "" : `contrast(${d.contrast}) brightness(${d.brightness})`;
  const bg = document.getElementById("bg") as HTMLImageElement;
  bg.style.visibility = d.bg === "grad" ? "" : "hidden";
  stage.style.background = d.bg === "black" ? "#000" : "#0B2A63";
  zoom = d.zoom;
  fit();
}
addEventListener("resize", fit);
fit();

// ---------------------------------------------------------------- slides
async function loadDeck() {
  manifest = await (await fetch("/deck/manifest.json")).json();
  await Promise.all(manifest.map(async (s) => svgText.set(s.n, await (await fetch(`/deck/${s.file}`)).text())));
  await document.fonts.load('800 80px "Sofia Sans"');
}

function show(n: number) {
  n = Math.max(1, Math.min(manifest.length, n));
  tl?.kill();
  tl = null;
  slideEl.innerHTML = svgText.get(n) ?? "";
  slideEl.classList.remove("fade");
  void slideEl.offsetWidth;
  slideEl.classList.add("fade");
  shown = n;
  const svg = slideEl.querySelector("svg");
  const make = ANIMS[n];
  if (svg && make) tl = make(svg);      // built paused; the slide stays full until `play`
}

function play() {
  if (!tl) return;
  tl.restart();
}

/** Server state -> screen, following the table in the architecture document. */
function applyState(s: State, firstLoad: boolean) {
  if (s.slide !== shown) {
    show(s.slide);
    if (s.animate && !firstLoad) play();          // new slide with animate true: show, then play
  } else if (s.animate && last && !last.animate) {
    play();                                        // same slide, animate false -> true
  }
  // page just loaded with animate true: slide is already full = the finished animation
}

// ---------------------------------------------------------------- polling
async function poll(): Promise<boolean> {
  try {
    const r = await fetch("/api/state", { cache: "no-store" });
    if (!r.ok) throw new Error(String(r.status));
    const s: State = await r.json();
    applyDisplay(s.display);
    const changed = !last || s.slide !== last.slide || s.animate !== last.animate || s.n !== last.n;
    if (changed) {
      lastChange = Date.now();
      const prev = last;
      if (!manual && !checklistOpen) applyState(s, prev === null);
      if (checklistOpen && prev === null) show(s.slide);
      last = s;
      onState?.(s, prev);
    }
    serverOk = true;
    return true;
  } catch {
    serverOk = false;
    return false;
  }
}
let serverOk = false;

function schedule() {
  clearTimeout(pollTimer);
  if (manual || document.hidden) return;          // manual mode or hidden tab: no requests
  const idle = Date.now() - lastChange > IDLE_AFTER_MS;
  const ms = checklistOpen ? CHECK_POLL_MS : idle ? IDLE_POLL_MS : POLL_MS;
  pollTimer = window.setTimeout(async () => { await poll(); schedule(); }, ms);
}
document.addEventListener("visibilitychange", () => { if (!document.hidden) { lastChange = Date.now(); schedule(); } });

// ---------------------------------------------------------------- manual mode + keys
async function setManual(on: boolean) {
  manual = on;
  badge.hidden = !(on && checklistOpen);           // indicator only during the checklist
  if (!on) {
    last = null;                                   // back to server: jump to the server's slide
    await poll();
    if (last && !checklistOpen) { show((last as State).slide); }
  }
  schedule();
}

addEventListener("keydown", (e) => {
  const k = e.key.toLowerCase();
  if (e.ctrlKey && (k === "q" || k === "e" || e.code === "KeyQ" || e.code === "KeyE")) {
    e.preventDefault();                            // Ctrl+E would focus Chrome's address bar
    if (!e.repeat) {
      setManual(!manual);
      onKey?.(e.code === "KeyE" || k === "e" ? "ctrl+e" : "ctrl+q");
    }
    return;
  }
  if (!["ArrowRight", "ArrowLeft", " ", "PageDown", "PageUp"].includes(e.key)) return;
  e.preventDefault();
  if (!manual || e.repeat) return;                 // server mode: a bumped key changes nothing
  const key = e.key === " " ? "space" : e.key === "ArrowRight" || e.key === "PageDown" ? "right" : "left";
  onKey?.(key);
  if (checklistOpen) return;                       // checklist only records the key
  if (key === "right") show(shown + 1);
  else if (key === "left") show(shown - 1);
  else play();
}, { capture: true });

// ---------------------------------------------------------------- start
const hooks: ChecklistHooks = {
  serverOk: () => serverOk,
  state: () => last,
  onState: (f) => { onState = f; },
  onKey: (f) => { onKey = f; },
  isManual: () => manual,
  setBadge: () => { badge.hidden = !(manual && checklistOpen); },
  playSample: async () => {
    show(SAMPLE_SLIDE);
    await new Promise((r) => setTimeout(r, 400));
    play();
    await new Promise((r) => setTimeout(r, (tl?.duration() ?? 3) * 1000 + 600));
  },
  slideCount: () => manifest.length,
};

async function start() {
  await loadDeck();
  await poll();
  if (params.has("skip")) {                        // emergency / testing: /?skip
    checklistOpen = false;
    if (last) applyState(last, true); else show(1);
    schedule();
    return;
  }
  checklistOpen = true;
  document.body.classList.add("checklist-open");
  show(last?.slide ?? 1);
  schedule();
  await runChecklist(hooks);
  // Start presentation: server is at slide 1 / animate false (checked by the checklist).
  checklistOpen = false;
  document.body.classList.remove("checklist-open");
  badge.hidden = true;
  onState = null;
  onKey = null;
  if (manual) await setManual(false);
  last = null;
  await poll();
  if (!last) show(1);
  schedule();
}

start();
