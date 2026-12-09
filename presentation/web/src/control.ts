// Phone dashboard. Buttons send commands; "Arm remote" turns the earbuds into a remote:
// an inaudible 20 Hz hum loop keeps the page the active media session, and the Media Session API
// delivers the earbud taps: nexttrack -> next, previoustrack -> prev; play/pause only keeps the audio going.

type Cmd = "next" | "prev" | "reset";
type State = { slide: number; ignored?: boolean };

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
  slideEl.textContent = `Slide ${s.slide} / ${total}`;
  if ("mediaSession" in navigator) {
    navigator.mediaSession.metadata = new MediaMetadata({
      title: `Slide ${s.slide} / ${total}`, artist: "ready", album: "Presentation",
    });
  }
}
function setStatus(text: string, bad = false) {
  statusEl.textContent = text;
  statusEl.classList.toggle("bad", bad);
}

// ---------------------------------------------------------------- commands
async function send(cmd: Cmd, via: string) {
  try {
    const r = await fetch("/api/cmd", {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ cmd, password: PASSWORD }),
      cache: "no-store",
    });
    if (!r.ok) throw new Error(r.status === 401 ? "wrong password" : `HTTP ${r.status}`);
    const s: State = await r.json();
    showState(s);
    setStatus("online");
    if (s.ignored) ignoredTick(); else okTick();
    logEl.textContent = `${via}: ${cmd}${s.ignored ? " (ignored: repeat)" : ""}`;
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

// ---------------------------------------------------------------- remote mode (earbuds)
function ensureAudioCtx() {
  if (!ctx) ctx = new AudioContext();
  if (ctx.state === "suspended") ctx.resume();
}

/** 10 s mono WAV: a 20 Hz sine at about -51 dBFS (RMS).
 *  - Below human hearing at this level (hearing threshold at 20 Hz is ~78 dB SPL; this is far under it even at full volume).
 *  - Above Chrome's silence threshold (-72.25 dBFS), so Chrome counts the tab as playing sound and does not freeze it
 *    in the background after ~5 min (the old near-silent noise, ~-86 dBFS, counted as silence).
 *  - 10 s x 20 Hz = 200 whole cycles, so the loop seam is smooth (no click). >= 5 s so Chrome takes audio focus. */
function quietWav(seconds = 10, rate = 8000): string {
  const n = seconds * rate;
  const buf = new ArrayBuffer(44 + n * 2);
  const v = new DataView(buf);
  const w = (o: number, s: string) => [...s].forEach((c, i) => v.setUint8(o + i, c.charCodeAt(0)));
  w(0, "RIFF"); v.setUint32(4, 36 + n * 2, true); w(8, "WAVE"); w(12, "fmt ");
  v.setUint32(16, 16, true); v.setUint16(20, 1, true); v.setUint16(22, 1, true);
  v.setUint32(24, rate, true); v.setUint32(28, rate * 2, true); v.setUint16(32, 2, true); v.setUint16(34, 16, true);
  w(36, "data"); v.setUint32(40, n * 2, true);
  for (let i = 0; i < n; i++) v.setInt16(44 + i * 2, Math.round(128 * Math.sin((2 * Math.PI * 20 * i) / rate)), true);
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
    ms.setActionHandler("play", () => keepPlaying());     // single tap: no command
    ms.setActionHandler("pause", () => keepPlaying());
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
