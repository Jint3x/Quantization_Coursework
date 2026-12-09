// Phone dashboard. Buttons send commands; "Arm remote" turns the earbuds into a remote:
// a near-silent audio loop keeps the page the active media session, and the Media Session API
// delivers the earbud taps: play/pause -> animate, nexttrack -> next, previoustrack -> prev.

type Cmd = "next" | "prev" | "animate" | "reset" | "display";
type Display = { contrast: number; brightness: number; zoom: number; bg: "grad" | "dark" | "black" };
type State = { slide: number; animate: boolean; ignored?: boolean; display?: Display };
let display: Display = { contrast: 1, brightness: 1, zoom: 1, bg: "grad" };

const PASSWORD = document.querySelector<HTMLMetaElement>('meta[name="cmd-password"]')!.content;
const $ = (id: string) => document.getElementById(id)!;
const slideEl = $("slide");
const statusEl = $("status");
const logEl = $("log");
const audio = $("loop") as HTMLAudioElement;
let total = 30;
let armed = false;
let ctx: AudioContext | null = null;

fetch("/deck/manifest.json").then((r) => r.json() as Promise<unknown[]>).then((m) => (total = m.length)).catch(() => {});

// ---------------------------------------------------------------- feedback sounds (in the earbuds)
function tone(freq: number, start: number, dur: number, vol = 0.25) {
  if (!ctx) return;
  const o = ctx.createOscillator();
  const g = ctx.createGain();
  o.frequency.value = freq;
  o.type = "sine";
  g.gain.setValueAtTime(0, ctx.currentTime + start);
  g.gain.linearRampToValueAtTime(vol, ctx.currentTime + start + 0.005);
  g.gain.exponentialRampToValueAtTime(0.0001, ctx.currentTime + start + dur);
  o.connect(g).connect(ctx.destination);
  o.start(ctx.currentTime + start);
  o.stop(ctx.currentTime + start + dur + 0.02);
}
const okTick = () => tone(1400, 0, 0.07);
const failTone = () => { tone(300, 0, 0.18, 0.35); tone(220, 0.22, 0.25, 0.35); };
const ignoredTick = () => tone(900, 0, 0.05, 0.15);

// ---------------------------------------------------------------- state display
function showState(s: State) {
  if (s.display) {
    display = s.display;
    for (const k of ["contrast", "brightness", "zoom"] as const) $("v-" + k).textContent = display[k].toFixed(2);
    $("v-bg").textContent = display.bg;
  }
  slideEl.textContent = `Slide ${s.slide} / ${total}${s.animate ? " ▶" : ""}`;
  if ("mediaSession" in navigator) {
    navigator.mediaSession.metadata = new MediaMetadata({
      title: `Slide ${s.slide} / ${total}`, artist: s.animate ? "animation started" : "ready", album: "Presentation",
    });
  }
}
function setStatus(text: string, bad = false) {
  statusEl.textContent = text;
  statusEl.classList.toggle("bad", bad);
}

// ---------------------------------------------------------------- commands
async function send(cmd: Cmd, via: string, disp?: Partial<Display>) {
  try {
    const r = await fetch("/api/cmd", {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ cmd, password: PASSWORD, display: disp }),
      cache: "no-store",
    });
    if (!r.ok) throw new Error(r.status === 401 ? "wrong password" : `HTTP ${r.status}`);
    const s: State = await r.json();
    showState(s);
    setStatus("online");
    if (s.ignored) ignoredTick(); else okTick();
    logEl.textContent = `${via}: ${cmd}${s.ignored ? " (ignored: repeat / already started)" : ""}`;
  } catch (e) {
    failTone();
    setStatus(`failed: ${(e as Error).message}`, true);
    logEl.textContent = `${via}: ${cmd} FAILED`;
    if (navigator.vibrate) navigator.vibrate([80, 60, 80]);
  }
}

let resetArmedAt = 0;
document.querySelectorAll<HTMLButtonElement>("button[data-cmd]").forEach((b) => {
  b.onclick = () => {
    ensureAudioCtx();
    const cmd = b.dataset.cmd as Cmd;
    if (cmd === "reset") {                          // reset needs a second tap within 2 s
      if (Date.now() - resetArmedAt > 2000) {
        resetArmedAt = Date.now();
        b.textContent = "Tap again to reset";
        setTimeout(() => (b.textContent = "Reset all"), 2000);
        return;
      }
      b.textContent = "Reset all";
      resetArmedAt = 0;
    }
    send(cmd, "button");
  };
});

// ---------------------------------------------------------------- display settings (live, from the phone)
const BGS: Display["bg"][] = ["grad", "dark", "black"];
document.querySelectorAll<HTMLButtonElement>("button[data-d]").forEach((b) => {
  b.onclick = () => {
    const k = b.dataset.d as keyof Display;
    if (k === "bg") send("display", "display", { bg: BGS[(BGS.indexOf(display.bg) + 1) % BGS.length] });
    else send("display", "display", { [k]: Math.round((display[k] + Number(b.dataset.step)) * 100) / 100 });
  };
});
$("disp-reset").onclick = () => send("display", "display", {});

// ---------------------------------------------------------------- remote mode (earbuds)
function ensureAudioCtx() {
  if (!ctx) ctx = new AudioContext();
  if (ctx.state === "suspended") ctx.resume();
}

/** 10 s mono WAV of very quiet noise (near-silent; Chrome takes full audio focus only for media >= 5 s). */
function quietWav(seconds = 10, rate = 8000): string {
  const n = seconds * rate;
  const buf = new ArrayBuffer(44 + n * 2);
  const v = new DataView(buf);
  const w = (o: number, s: string) => [...s].forEach((c, i) => v.setUint8(o + i, c.charCodeAt(0)));
  w(0, "RIFF"); v.setUint32(4, 36 + n * 2, true); w(8, "WAVE"); w(12, "fmt ");
  v.setUint32(16, 16, true); v.setUint16(20, 1, true); v.setUint16(22, 1, true);
  v.setUint32(24, rate, true); v.setUint32(28, rate * 2, true); v.setUint16(32, 2, true); v.setUint16(34, 16, true);
  w(36, "data"); v.setUint32(40, n * 2, true);
  for (let i = 0; i < n; i++) v.setInt16(44 + i * 2, Math.round((Math.random() - 0.5) * 6), true);
  return URL.createObjectURL(new Blob([buf], { type: "audio/wav" }));
}

const lastTap: Record<string, number> = {};
function fromEarbuds(cmd: Cmd, action: string) {
  // play and pause can both arrive for one single tap; never let two arrive as two commands
  const now = Date.now();
  if (now - (lastTap[cmd] ?? 0) < 400) return;
  lastTap[cmd] = now;
  send(cmd, `earbuds (${action})`);
  keepPlaying();
}
function keepPlaying() {
  if (audio.paused) audio.play().catch(() => {});
  if ("mediaSession" in navigator) navigator.mediaSession.playbackState = "playing";
}

$("arm").onclick = async () => {
  ensureAudioCtx();
  if (!audio.src) audio.src = quietWav();
  audio.volume = 1;
  try {
    await audio.play();
  } catch (e) {
    setStatus(`audio blocked: ${(e as Error).message}`, true);
    return;
  }
  if ("mediaSession" in navigator) {
    const ms = navigator.mediaSession;
    ms.setActionHandler("play", () => fromEarbuds("animate", "play"));
    ms.setActionHandler("pause", () => fromEarbuds("animate", "pause"));
    ms.setActionHandler("nexttrack", () => fromEarbuds("next", "next track"));
    ms.setActionHandler("previoustrack", () => fromEarbuds("prev", "previous track"));
    for (const a of ["stop", "seekbackward", "seekforward", "seekto"] as MediaSessionAction[]) {
      try { ms.setActionHandler(a, null); } catch { /* unsupported action */ }
    }
    ms.playbackState = "playing";
  }
  armed = true;
  $("arm").classList.add("on");
  $("arm").textContent = "Remote armed ✓ (lock the phone)";
  okTick();
};
audio.addEventListener("pause", () => { if (armed) keepPlaying(); });

// ---------------------------------------------------------------- state refresh (while visible)
async function refresh() {
  try {
    const r = await fetch("/api/state", { cache: "no-store" });
    showState(await r.json());
    setStatus("online");
  } catch {
    setStatus("offline", true);
  }
}
refresh();
setInterval(() => { if (!document.hidden) refresh(); }, 3000);
