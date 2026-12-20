// Headless Chromium pass over every dashboard tab at 390x844.
// Run from a dir with puppeteer-core + @sparticuz/chromium installed (kept
// OUT of the repo), with LD_LIBRARY_PATH pointing at the bundled al2023 libs:
//   node browser_check.mjs http://127.0.0.1:8000/ /tmp/p11_shots
import chromium from "@sparticuz/chromium";
import puppeteer from "puppeteer-core";
import fs from "node:fs";
import crypto from "node:crypto";

const url = process.argv[2] || "http://127.0.0.1:8000/";
const outDir = process.argv[3] || "/tmp/p11_shots";
fs.mkdirSync(outDir, { recursive: true });
const TABS = ["dash", "formulas", "emotion", "physics", "news", "priceaction",
  "brains", "agents", "mind", "history", "settings"];
const exe = await chromium.executablePath();
const browser = await puppeteer.launch({
  executablePath: exe, headless: true,
  args: [...chromium.args, "--no-sandbox"],
  defaultViewport: { width: 390, height: 844, isMobile: true, deviceScaleFactor: 1 },
});
const page = await browser.newPage();
const errors = [];
page.on("pageerror", (e) => errors.push(`pageerror: ${e.message}`));
page.on("console", (m) => { if (m.type() === "error") errors.push(`console: ${m.text().slice(0, 160)}`); });
await page.goto(url, { waitUntil: "domcontentloaded", timeout: 90000 });
await new Promise((r) => setTimeout(r, 6000));

const results = [];
for (const tab of TABS) {
  const clicked = await page.evaluate((t) => {
    const b = document.querySelector(`button[data-view="${t}"]`) || (t === "dash" ? document.querySelector("[data-view='dash'],.tab-btn") : null);
    if (b) { b.click(); return true; }
    return false;
  }, tab);
  // Phase-2: a tab's loaders need ~10–12 s after the click. Wait (max 15 s)
  // until no VISIBLE placeholder reads "loading…", so "stuck" means stuck.
  for (let i = 0; i < 15; i++) {
    await new Promise((r) => setTimeout(r, 1000));
    const pending = await page.evaluate(() => [...document.querySelectorAll("body *")].filter((e) => {
      const r = e.getBoundingClientRect();
      return r.width > 0 && r.height > 0 && e.childElementCount === 0 && /^\s*loading(\.\.\.|…)/i.test(e.textContent || "");
    }).length);
    if (pending === 0) break;
  }
  const rep = await page.evaluate(() => {
    const vw = 390;
    const clipped = [];
    const stuck = [];
    for (const e of document.querySelectorAll("body *")) {
      const cs = getComputedStyle(e);
      if (cs.display === "none" || cs.visibility === "hidden") continue;
      const r = e.getBoundingClientRect();
      if (r.width === 0 || r.height === 0) continue;
      const own = [...e.childNodes].some((n) => n.nodeType === 3 && n.textContent.trim());
      if (own && r.right > vw + 1) {
        // Scroll-contained overflow (own horizontal scroller that fits the
        // viewport) is intentional; only count overflow that escapes it.
        let contained = false;
        for (let a = e.parentElement; a && a !== document.body; a = a.parentElement) {
          const ov = getComputedStyle(a).overflowX;
          if (ov === "auto" || ov === "scroll" || ov === "hidden" || ov === "clip") {
            const ar = a.getBoundingClientRect();
            if (ar.right <= vw + 1) { contained = true; break; }
          }
        }
        if (!contained) clipped.push(((e.id || e.className || e.tagName) + "").slice(0, 40) + ` r=${Math.round(r.right)}`);
      }
      if (own && /^\s*loading(\.\.\.|…)/i.test(e.textContent || "") && e.childElementCount === 0) stuck.push((e.id || e.className || e.tagName) + "");
    }
    return { clipped: clipped.length, clippedSample: clipped.slice(0, 6), stuckLoading: stuck.length, stuckSample: stuck.slice(0, 6) };
  });
  // Phase-2b: capture the tab's OWN view from its top (not whatever scroll
  // position the previous tab left), and record which view is active so a
  // duplicate capture is detectable.
  const activeView = await page.evaluate((t) => {
    window.scrollTo(0, 0);
    document.querySelector("main")?.scrollTo?.(0, 0);
    const v = document.querySelector(".view.active");
    // The view starts below an always-visible ~680 px top block; scroll the
    // view itself to the top of the screen (do NOT reset to 0 afterwards).
    v?.scrollIntoView({ block: "start" });
    return v ? v.id : "";
  }, tab);
  await new Promise((r) => setTimeout(r, 400));
  const file = `${outDir}/${tab}_390x844.png`;
  await page.screenshot({ path: file, fullPage: false });
  const md5 = crypto.createHash("md5").update(fs.readFileSync(file)).digest("hex");
  results.push({ tab, clicked, activeView, md5, ...rep, png: file });
}
console.log(JSON.stringify({ url, viewport: "390x844", tabs: results, errors: errors.slice(0, 20) }, null, 2));
await browser.close();
