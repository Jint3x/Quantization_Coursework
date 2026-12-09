// End-to-end check of the control path: node tests/e2e.mjs [baseUrl] [password] [controlPath]
// Defaults match a local `wrangler dev` with .dev.vars. Screenshots go to tests/out/.
import { createRequire } from "module";
const { chromium } = createRequire(import.meta.url)("playwright");
import fs from "fs";
const BASE = process.argv[2] || "http://127.0.0.1:8787";
const PW = process.argv[3] || "devpass123";
const CTRL = process.argv[4] || "control-dev";
fs.mkdirSync("tests/out", { recursive: true });
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
let fails = 0;
const ok = (c, m) => { console.log((c ? "PASS " : "FAIL ") + m); if (!c) fails++; };

const proxy = process.env.E2E_PROXY ? { server: process.env.E2E_PROXY } : undefined;
const browser = await chromium.launch({ proxy });
const proj = await browser.newPage({ viewport: { width: 1920, height: 1080 } });
const phone = await browser.newPage({ viewport: { width: 412, height: 900 } });
const errors = [];
proj.on("pageerror", (e) => errors.push(e.message));
phone.on("pageerror", (e) => errors.push(e.message));

const cmd = async (c, password = PW) => {
  const r = await fetch(BASE + "/api/cmd", { method: "POST", body: JSON.stringify({ cmd: c, password }) });
  return [r.status, await r.json()];
};
const state = async () => (await fetch(BASE + "/api/state")).json();
const shownTitle = () => proj.evaluate(() => document.querySelector("#slide svg text")?.textContent);

ok((await cmd("next", "wrong"))[0] === 401, "wrong password rejected");
await cmd("reset"); await sleep(600);

// ---- presentation mode (/?skip): server drives the screen
await proj.goto(BASE + "/?skip");
await proj.waitForFunction(() => document.querySelector("#slide svg"));
ok((await shownTitle())?.startsWith("Квантизация"), "slide 1 shown");
await cmd("next"); await sleep(900);
ok((await shownTitle()) === "Обучение и извод", "next -> slide 2 on projector");
await cmd("animate");
const playing = await proj.waitForFunction(() => getComputedStyle(document.querySelector("#diagram")).opacity !== "1", null, { timeout: 2000, polling: 20 }).then(() => true, () => false);
ok(playing, "animate -> animation plays on slide 2");
await sleep(2500);
await proj.screenshot({ path: "tests/out/slide2_after_anim.png" });
const full = await proj.evaluate(() => document.querySelector("#diagram").style.opacity === "");
ok(full, "animation ends on the full diagram");
ok((await cmd("animate"))[1].ignored === true, "second animate ignored");
await cmd("next"); await sleep(100); const r2 = await cmd("next");
ok(r2[1].ignored === true, "repeat filter: identical command within 500 ms ignored");
await sleep(900);
ok((await shownTitle()) === "Как протича изводът", "projector on slide 3");

// keys do nothing in server mode
await proj.keyboard.press("ArrowRight"); await sleep(300);
ok((await shownTitle()) === "Как протича изводът", "arrow key ignored in server mode");
// manual mode
await proj.keyboard.press("Control+q"); await proj.keyboard.press("ArrowRight"); await sleep(300);
ok((await shownTitle()) === "Защо квантизация?", "manual mode: arrow -> slide 4 locally");
ok((await state()).slide === 3, "manual mode does not touch the server");
await proj.keyboard.press("Control+e"); await sleep(900);
ok((await shownTitle()) === "Как протича изводът", "Ctrl+E back to server -> jumps to server slide 3");

// ---- dashboard
const d = await phone.goto(BASE + "/" + CTRL);
ok(d.status() === 200, "dashboard served at secret path");
ok((await (await fetch(BASE + "/control.html")).status) === 404, "dashboard not served under its file name");
await phone.click("button[data-cmd=next]"); await sleep(900);
ok((await shownTitle()) === "Защо квантизация?", "dashboard Next -> projector slide 4");
await phone.click("button[data-cmd=reset]"); await phone.click("button[data-cmd=reset]"); await sleep(900);
ok((await state()).slide === 1, "dashboard Reset (double tap) -> slide 1");
await phone.click("#arm"); await sleep(300);
ok(await phone.evaluate(() => !document.getElementById("loop").paused), "remote armed: audio loop playing");
await phone.screenshot({ path: "tests/out/dashboard.png" });

// ---- checklist page
const proj2 = await browser.newPage({ viewport: { width: 1920, height: 1080 } });
proj2.on("pageerror", (e) => errors.push(e.message));
await proj2.goto(BASE + "/");
await proj2.waitForSelector("#checks li"); await sleep(1500);
ok(await proj2.evaluate(() => document.querySelector("#checks li").classList.contains("pass")), "checklist: server reachable");
ok(await proj2.evaluate(() => document.getElementById("start").disabled), "checklist: start locked");
await proj2.click("#checks li[data-i='2']");
await cmd("next"); await sleep(700);  // step 1
await (await fetch(BASE + "/api/cmd", { method: "POST", body: JSON.stringify({ cmd: "display", display: { contrast: 1.2 }, password: PW }) })).json();
await sleep(700);  // a display change in between must not break the sequence
for (const c of ["animate", "prev", "reset"]) { await cmd(c); await sleep(700); }
await sleep(1200);
ok(await proj2.evaluate(() => document.querySelector("#checks li[data-i='2']").classList.contains("pass")), "checklist: dashboard sequence detected");
ok(await proj2.evaluate(() => document.getElementById("stage").style.filter.includes("contrast(1.2)")), "display: contrast applied on projector");
await proj2.click("#checks li[data-i='5']");
for (const k of ["Control+q", "ArrowRight", "ArrowLeft", "Space", "Control+e"]) { await proj2.keyboard.press(k); await sleep(150); }
await sleep(1200);
ok(await proj2.evaluate(() => document.querySelector("#checks li[data-i='5']").classList.contains("pass")), "checklist: manual mode keys detected");
await proj2.click("#checks li[data-i='1']"); await sleep(300);
await proj2.screenshot({ path: "tests/out/checklist.png" });

// skip all checks -> page follows the server
await cmd("next"); await sleep(600); await cmd("next"); await sleep(600);
await proj2.click("#skip"); await sleep(1200);
ok(await proj2.evaluate(() => document.getElementById("checklist").hidden), "skip: checklist closed");
ok((await proj2.evaluate(() => document.querySelector("#slide svg text")?.textContent)) === "Как протича изводът", "skip: synced to server slide 3");
await phone.click("#display summary"); await phone.click("#disp-reset"); await sleep(900);
ok(await proj2.evaluate(() => document.getElementById("stage").style.filter === ""), "display reset from phone");
await phone.screenshot({ path: "tests/out/dashboard.png", fullPage: true });
await cmd("reset");

ok(errors.length === 0, "no page errors " + errors.join(" | "));
await browser.close();
console.log(fails ? `${fails} FAILED` : "ALL PASSED");
process.exit(fails ? 1 : 0);
