// Cloudflare Worker: serves the pages and the API. One Durable Object holds the only copy of the state.
//
//   GET  /                   projector page + checklist (public, read-only)
//   GET  /<CONTROL_PATH>     phone dashboard, with the password inserted at serve time
//   GET  /api/state          {slide, animate}
//   POST /api/cmd            {"cmd": "next"|"prev"|"animate"|"reset", "password": "..."}
// State also carries `n` / `cmd` (count and name of the last accepted command; the checklist uses them).
//
// Secrets (Cloudflare dashboard or `wrangler secret put`): CMD_PASSWORD, CONTROL_PATH.
// The repo is public, so neither value is ever written in the code.

import { DurableObject } from "cloudflare:workers";
import { FILES } from "./files.gen";

const SLIDE_COUNT = 30;    // slides in public/deck/manifest.json
const REPEAT_MS = 500;          // identical command within this window is ignored

interface Env {
  STATE: DurableObjectNamespace<DeckState>;
  CMD_PASSWORD: string;
  CONTROL_PATH: string;
}
type Cmd = "next" | "prev" | "animate" | "reset";
type State = { slide: number; animate: boolean; n: number; cmd: string };

export class DeckState extends DurableObject<Env> {
  private state: State = { slide: 1, animate: false, n: 0, cmd: "" };
  private last = { cmd: "", at: 0 };

  constructor(ctx: DurableObjectState, env: Env) {
    super(ctx, env);
    ctx.blockConcurrencyWhile(async () => {
      const { slide, animate, n, cmd } = { ...this.state, ...((await ctx.storage.get<State>("state")) ?? {}) };
      this.state = { slide, animate, n, cmd };
    });
  }

  async get(): Promise<State> {
    return this.state;
  }

  async apply(cmd: Cmd): Promise<State & { ignored: boolean }> {
    const now = Date.now();
    if (cmd === this.last.cmd && now - this.last.at < REPEAT_MS) return { ...this.state, ignored: true };
    this.last = { cmd, at: now };
    const s = { ...this.state };
    if (cmd === "next") { s.slide = Math.min(SLIDE_COUNT, s.slide + 1); s.animate = false; }
    else if (cmd === "prev") { s.slide = Math.max(1, s.slide - 1); s.animate = false; }
    else if (cmd === "reset") { s.slide = 1; s.animate = false; }
    else if (cmd === "animate") {
      if (s.animate) return { ...this.state, ignored: true };
      s.animate = true;
    }
    s.n += 1;
    s.cmd = cmd;
    this.state = s;
    await this.ctx.storage.put("state", s);
    return { ...s, ignored: false };
  }
}

const decoded = new Map<string, Uint8Array<ArrayBuffer>>();
function file(path: string, extra: Record<string, string> = {}): Response {
  const f = FILES[path];
  if (!f) return new Response("Not found", { status: 404 });
  let body = decoded.get(path);
  if (!body) {
    body = Uint8Array.from(atob(f.b64), (c) => c.charCodeAt(0));
    decoded.set(path, body);
  }
  const cache = path.startsWith("/assets/") ? "public, max-age=31536000, immutable" : "no-cache";
  return new Response(body, { headers: { "content-type": f.ct, "cache-control": cache, ...extra } });
}

const json = (body: unknown, status = 200) =>
  new Response(JSON.stringify(body), {
    status,
    headers: { "content-type": "application/json", "cache-control": "no-store" },
  });

function safeEqual(a: string, b: string): boolean {
  if (!a || !b || a.length !== b.length) return false;
  let d = 0;
  for (let i = 0; i < a.length; i++) d |= a.charCodeAt(i) ^ b.charCodeAt(i);
  return d === 0;
}

export default {
  async fetch(req: Request, env: Env): Promise<Response> {
    const url = new URL(req.url);
    const path = url.pathname;
    const stub = env.STATE.get(env.STATE.idFromName("deck"));

    if (path === "/api/state" && req.method === "GET") return json(await stub.get());

    if (path === "/api/cmd") {
      if (req.method !== "POST") return json({ error: "POST only" }, 405);
      let body: { cmd?: string; password?: string };
      try { body = await req.json(); } catch { return json({ error: "bad json" }, 400); }
      if (!safeEqual(body.password ?? "", env.CMD_PASSWORD ?? "")) return json({ error: "unauthorized" }, 401);
      if (!["next", "prev", "animate", "reset"].includes(body.cmd ?? "")) return json({ error: "unknown cmd" }, 400);
      return json(await stub.apply(body.cmd as Cmd));
    }

    // Phone dashboard: only at the secret path; the built page is never served under its own name.
    if (env.CONTROL_PATH && path === "/" + env.CONTROL_PATH.replace(/^\/+/, "")) {
      const page = file("/control.html");
      const esc = (v: string) => v.replace(/[&<>"']/g, (c) => `&#${c.charCodeAt(0)};`);
      const html = (await page.text()).replace("__CMD_PASSWORD__", esc(env.CMD_PASSWORD ?? ""));
      return new Response(html, {
        headers: { "content-type": "text/html; charset=utf-8", "cache-control": "no-store", "x-robots-tag": "noindex" },
      });
    }
    if (path === "/control.html" || path === "/control") return new Response("Not found", { status: 404 });

    if (path === "/") return file("/index.html");
    return file(path);
  },
};
