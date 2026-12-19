// Headless Chromium check of the live dashboard at a phone viewport.
// Run from a directory that has puppeteer-core + @sparticuz/chromium
// installed (kept OUT of the repo; see API_SETUP.md). Usage:
//   node browser_check.mjs http://127.0.0.1:8000/ out.png
import chromium from "@sparticuz/chromium";
import puppeteer from "puppeteer-core";

const url = process.argv[2] || "http://127.0.0.1:8000/";
const shot = process.argv[3] || "browser_390x844.png";
const exe = await chromium.executablePath();
const browser = await puppeteer.launch({
  executablePath: exe, headless: true,
  args: [...chromium.args, "--no-sandbox"],
  defaultViewport: { width: 390, height: 844, isMobile: true, deviceScaleFactor: 1 },
});
const page = await browser.newPage();
const errors = [];
page.on("pageerror", (e) => errors.push(`pageerror: ${e.message}`));
page.on("console", (m) => { if (m.type() === "error") errors.push(`console: ${m.text()}`); });
await page.goto(url, { waitUntil: "domcontentloaded", timeout: 60000 });
await new Promise((r) => setTimeout(r, 8000));
const report = await page.evaluate(() => {
  const txt = (s) => (document.querySelector(s) || {}).textContent || "";
  const stuck = [...document.querySelectorAll("div,span")]
    .filter((e) => e.childElementCount === 0 && /^\s*loading…\s*$/.test(e.textContent || ""))
    .map((e) => e.id || e.className || e.tagName).slice(0, 20);
  return {
    title: document.title,
    stuckLoading: stuck,
    venueBadge: txt("#feed-badge, #feed-label, .feed-badge").slice(0, 80),
    overflowX: document.documentElement.scrollWidth - window.innerWidth,
  };
});
await page.screenshot({ path: shot, fullPage: false });
console.log(JSON.stringify({ url, viewport: "390x844", report, errors: errors.slice(0, 15) }, null, 2));
await browser.close();
