// Pre-presentation checklist (architecture document, section "Pre-presentation checklist").
// "Start presentation" unlocks only after every check passes. Server commands are recognised from the
// change in {slide, animate} the projector sees while polling.

type State = { slide: number; animate: boolean; n?: number; cmd?: string };
type Cmd = "next" | "prev" | "animate" | "reset";

export interface ChecklistHooks {
  serverOk(): boolean;
  state(): State | null;
  onState(f: (s: State, prev: State | null) => void): void;
  onKey(f: (k: string) => void): void;
  isManual(): boolean;
  setBadge(): void;
  playSample(): Promise<void>;
  slideCount(): number;
}

const $ = (id: string) => document.getElementById(id)!;
const LABEL: Record<string, string> = {
  next: "Next", prev: "Prev", animate: "Start animation", reset: "Reset all",
  "tap1": "1 tap", "tap2": "2 taps", "tap3": "3 taps",
  "ctrl+q": "Ctrl+Q", "ctrl+e": "Ctrl+E", right: "→", left: "←", space: "Space",
};

/** The command behind this state change (server reports it; fallback: infer from the change). */
function cmdsFor(prev: State, s: State): Cmd[] {
  if (s.n !== undefined && s.n !== prev.n) return s.cmd === "display" ? [] : [s.cmd as Cmd];
  const out: Cmd[] = [];
  if (s.slide === prev.slide + 1 && !s.animate) out.push("next");
  if (s.slide === prev.slide - 1 && !s.animate) out.push("prev");
  if (s.slide === prev.slide && s.animate && !prev.animate) out.push("animate");
  if (s.slide === 1 && !s.animate && (prev.slide !== 1 || prev.animate)) out.push("reset");
  return out;
}

interface Check {
  title: string;
  pass: boolean;
  render(): string;
  bind?(): void;
}

export function runChecklist(h: ChecklistHooks): Promise<void> {
  const box = $("checklist");
  box.hidden = false;
  let active = 0;

  // A guided sequence of expected events. A wrong event restarts the sequence.
  function sequence(steps: string[], labels: string[], intro: string, warnIf?: () => string) {
    let i = 0;
    let msg = "";
    const c: Check & { feed(ev: string[]): void } = {
      title: "", pass: false,
      render: () =>
        `<div>${intro}</div><div class="seq">${steps.map((_, k) =>
          `<span class="${k < i ? "done" : k === i && !c.pass ? "next" : ""}">${labels[k]}</span>`).join("")}</div>` +
        `<div class="${c.pass ? "ok" : "warn"}">${c.pass ? "✓ Passed" : msg || (warnIf?.() ?? "")}</div>`,
      feed(ev: string[]) {
        if (c.pass) return;
        if (ev.includes(steps[i])) { i++; msg = ""; if (i === steps.length) c.pass = true; }
        else { msg = `Unexpected (${ev.map((e) => LABEL[e] ?? e).join("/") || "?"}). Start again from the first step.`; i = ev.includes(steps[0]) ? 1 : 0; }
        draw();
      },
    };
    return c;
  }

  // 1 server
  const c1: Check = {
    title: "Server reachable", pass: false,
    render: () => (c1.pass ? `<span class="ok">/api/state answers.</span>` : `<span class="warn">No answer from /api/state yet… check the network.</span>`),
  };

  // 2 screen
  const screenOk = { fullscreen: false, edges: false, text: false, contrast: false };
  const c2: Check = {
    title: "Screen", pass: false,
    render: () => `
      <div class="frame-edge"></div>
      <button data-k="fullscreen" class="${document.fullscreenElement ? "on" : ""}">Fullscreen</button>
      <button data-k="edges" class="${screenOk.edges ? "on" : ""}">All 4 frame edges visible</button>
      <button data-k="text" class="${screenOk.text ? "on" : ""}">Sample text readable</button>
      <button data-k="contrast" class="${screenOk.contrast ? "on" : ""}">Swatches distinct</button>
      <div style="margin-top:14px;font-size:48px">Примерен текст: 24 pt се чете от последния ред.</div>
      <div class="swatches">${["#9AF2FF", "#FFB020", "#FF6B6B", "#7CFFB2", "#C3D6F7", "#B5CCF2", "#0D3577"]
        .map((c) => `<i style="background:${c}"></i>`).join("")}</div>`,
    bind: () => {
      document.querySelectorAll<HTMLButtonElement>("#check-detail button[data-k]").forEach((b) => {
        b.onclick = async () => {
          const k = b.dataset.k as keyof typeof screenOk;
          if (k === "fullscreen") {
            try { await document.documentElement.requestFullscreen(); } catch { /* user can press F11 */ }
          } else screenOk[k] = !screenOk[k];
          draw();
        };
      });
    },
  };
  document.addEventListener("fullscreenchange", () => draw());

  // 3 dashboard buttons
  const c3 = sequence(["next", "animate", "prev", "reset"],
    ["Next", "Start animation", "Prev", "Reset all"],
    "On the phone dashboard press, one at a time and in this order:");
  // 4 earbuds animate + next
  const c4 = sequence(["animate", "next", "animate", "next", "prev"],
    ["1 tap", "2 taps", "1 tap", "2 taps", "3 taps"],
    "Arm remote on the dashboard, lock the phone. Then on the earbuds:");

  // 6 animation playback
  let played = false;
  const c6: Check = {
    title: "Animation playback", pass: false,
    render: () => `
      <div>Plays a sample animation on the projector. Watch from the back of the room.</div>
      <button data-k="play">Play sample</button>
      ${played ? `<button data-k="smooth">It runs smoothly</button>` : ""}`,
    bind: () => {
      document.querySelectorAll<HTMLButtonElement>("#check-detail button[data-k]").forEach((b) => {
        b.onclick = async () => {
          if (b.dataset.k === "play") {
            box.hidden = true;
            await h.playSample();
            box.hidden = false;
            played = true;
          } else c6.pass = true;
          draw();
        };
      });
    },
  };

  // 7 manual mode
  const c7 = sequence(
    ["ctrl+q", "right", "left", "space", "ctrl+e"],
    ["Ctrl+Q", "→", "←", "Space", "Ctrl+E"],
    "On the laptop keyboard (the orange MANUAL badge shows manual mode):");

  // 8 start
  const c8: Check = {
    title: "Start presentation", pass: false,
    render: () => {
      const s = h.state();
      const ready = s?.slide === 1 && !s.animate;
      return `<div>Press <b>Reset all</b> on the dashboard. Start unlocks when every check is ✓ and the server is at slide 1.</div>
        <div class="${ready ? "ok" : "warn"}">Server: slide ${s?.slide ?? "?"}, animate ${s?.animate ?? "?"}</div>`;
    },
  };

  const checks: Check[] = [c1, c2, c3, c4, c6, c7, c8];
  ["Server reachable", "Screen", "Dashboard buttons", "Earbuds", "Animation playback", "Manual mode", "Start presentation"].forEach((t, i) => (checks[i].title = t));

  h.onState((s, prev) => {
    if (!prev) { draw(); return; }
    const ev = cmdsFor(prev, s);
    if (!ev.length) { draw(); return; }            // e.g. a display change: not a navigation command
    if (active === 2) c3.feed(ev);
    else if (active === 3) c4.feed(ev);
    else draw();
  });
  h.onKey((k) => {
    h.setBadge();
    if (active === 5) c7.feed([k]);
    else draw();
  });

  const list = $("checks");
  const detail = $("check-detail");
  const start = $("start") as HTMLButtonElement;
  const ua = navigator.userAgent.match(/Chrome\/(\d+)/);
  const chromeV = ua ? Number(ua[1]) : 0;
  $("meta").innerHTML = `Chrome ${chromeV || "?"}${chromeV && chromeV < 100 ? ' <span style="color:#FF6B6B">— older than 100, update Chrome</span>' : ""}
    · ${screen.width}×${screen.height} · ${h.slideCount()} slides`;

  function draw() {
    c1.pass = h.serverOk();
    screenOk.fullscreen = !!document.fullscreenElement;
    c2.pass = Object.values(screenOk).every(Boolean);
    const s = h.state();
    const before = checks.slice(0, 6).every((c) => c.pass);
    c8.pass = before && s?.slide === 1 && !s.animate;
    list.innerHTML = checks.map((c, i) =>
      `<li data-i="${i}" class="${c.pass ? "pass" : ""} ${i === active ? "active" : ""}">${i + 1}. ${c.title}</li>`).join("");
    list.querySelectorAll("li").forEach((li) => (li.onclick = () => { active = Number(li.dataset.i); draw(); }));
    detail.innerHTML = `<div class="big">${active + 1}. ${checks[active].title}</div>` + checks[active].render();
    checks[active].bind?.();
    start.disabled = !c8.pass;
  }

  // Auto-advance to the first unfinished check after a pass.
  const origDraw = draw;
  let lastPassCount = -1;
  function drawAndAdvance() {
    origDraw();
    const count = checks.filter((c) => c.pass).length;
    if (count !== lastPassCount) {
      lastPassCount = count;
      if (checks[active].pass) {
        const next = checks.findIndex((c, i) => i > active && !c.pass);
        if (next >= 0) { active = next; origDraw(); }
      }
    }
  }
  const timer = setInterval(drawAndAdvance, 1000);   // refresh server status / fullscreen
  drawAndAdvance();

  return new Promise((resolve) => {
    // Skip all checks: e.g. after a page reload mid-talk; the page simply follows the server again.
    ($("skip") as HTMLButtonElement).onclick = () => {
      clearInterval(timer);
      box.hidden = true;
      resolve();
    };
    start.onclick = () => {
      if (start.disabled) return;
      clearInterval(timer);
      box.hidden = true;
      resolve();
    };
  });
}
