// The brand images in public/, drawn from src/brand.js (the mark) and src/data/benchmarks.js (the
// figures) with the site's own tokens and fonts, in headless Chrome:
//   public/og.png               1200 × 630 link preview (og:image, twitter:image)
//   public/apple-touch-icon.png 180 × 180
//   public/favicon.svg
//
//   npm run og                      # the shipped mark (MARK in src/brand.js)
//   npm run og -- --mark=b          # a candidate, written to public/
//   npm run og -- --mark=c --out=shots/c
//
// Rerun after changing benchmarks.js or the mark: og.png carries the figures it was drawn from
// (a PNG tEXt chunk) and scripts/check.mjs fails when they no longer match the data.
// Needs Google Chrome installed (or CHROME_PATH); it never downloads a browser.
import { writeFileSync, mkdirSync, mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import { crc32 } from "node:zlib";
import { MARK, MARKS, markPath, faviconSvg } from "../src/brand.js";
import { ogReadouts } from "../src/render.js";

const root = fileURLToPath(new URL("..", import.meta.url));
const url = (p) => pathToFileURL(join(root, p)).href;
export const OG_KEYWORD = "vesperforge:og";

const fonts = `
@font-face { font-family: "Geist Variable"; font-weight: 100 900; src: url(${url("node_modules/@fontsource-variable/geist/files/geist-latin-wght-normal.woff2")}) format("woff2"); }
@font-face { font-family: "Geist Mono Variable"; font-weight: 100 900; src: url(${url("node_modules/@fontsource-variable/geist-mono/files/geist-mono-latin-wght-normal.woff2")}) format("woff2"); }
@font-face { font-family: "Newsreader Variable"; font-weight: 200 800; src: url(${url("node_modules/@fontsource-variable/newsreader/files/newsreader-latin-wght-normal.woff2")}) format("woff2"); }`;

const page = (body, css) => `<!doctype html><html lang="en-US" data-theme="dark"><head><meta charset="utf-8">
<link rel="stylesheet" href="${url("src/tokens.css")}"><style>${fonts}
* { box-sizing: border-box; margin: 0; }
html, body { background: var(--ground-sunk); color: var(--ink); font-family: var(--sans); -webkit-font-smoothing: antialiased; }
${css}</style></head><body>${body}</body></html>`;

const svg = (id, cls) => `<svg class="${cls}" viewBox="0 0 32 32" aria-hidden="true"><path fill="currentColor" d="${markPath(id)}"/></svg>`;

/**
 * The link preview. Everything that must survive a centered square crop (the mark, the name, the
 * line, the address) sits inside the middle 630 × 630; the side readouts sit wholly outside it, so
 * a crop drops them whole and never halves a word.
 */
export function ogHtml(id = MARK) {
  const r = ogReadouts();
  const side = (blocks) =>
    blocks.map((b) => `<div class="ro"><span class="ro-label">${b.label}</span><span class="ro-value${b.accent ? " is-accent" : ""}">${b.value}</span><span class="ro-unit">${b.unit}</span>${b.note ? `<span class="ro-note">${b.note}</span>` : ""}</div>`).join("");
  return page(
    `<div class="og">
  <div class="grid"></div>
  <i class="tick t1"></i><i class="tick t2"></i><i class="tick t3"></i><i class="tick t4"></i>
  <aside class="col left">${side([
    { label: "Generation", value: r.decode, unit: "tok/s, one session", note: r.lead, accent: true },
    { label: "Context", value: r.context, unit: "tokens, on one Mac" },
  ])}</aside>
  <main class="core">
    ${svg(id, "mark")}
    <h1>Vesperforge</h1>
    <p class="line"><span>Frontier models at full speed,</span><span class="soft">on the Mac on your desk.</span></p>
  </main>
  <aside class="col right">${side([
    { label: `Four ${r.context} sessions`, value: r.fourDecode, unit: "tok/s together", note: r.fourNote, accent: true },
    { label: "Measured on", value: "M5&nbsp;Ultra", unit: "Mac Studio, 256 GB", small: true },
  ])}</aside>
</div>`,
    `.og { position: relative; width: 1200px; height: 630px; overflow: hidden;
  background: radial-gradient(560px 420px at 600px 250px, var(--glow), transparent 70%), var(--ground-sunk); }
.grid { position: absolute; inset: 0; opacity: .55;
  background-image: linear-gradient(var(--line-soft) 1px, transparent 1px), linear-gradient(90deg, var(--line-soft) 1px, transparent 1px);
  background-size: 30px 30px; background-position: 15px 0;
  -webkit-mask-image: radial-gradient(620px 360px at 600px 300px, #000 0%, transparent 100%); }
.tick { position: absolute; width: 1px; height: 18px; background: var(--line); }
.t1 { left: 300px; top: 0 } .t2 { left: 900px; top: 0 } .t3 { left: 300px; bottom: 0 } .t4 { left: 900px; bottom: 0 }
.core { position: absolute; left: 300px; width: 600px; top: 0; bottom: 0; display: flex; flex-direction: column; align-items: center; }
.mark { width: 136px; height: 136px; margin-top: 134px; color: var(--ink); }
h1 { margin-top: 30px; font-size: 80px; line-height: 1; font-weight: var(--w-medium); letter-spacing: -0.03em; }
.line { margin-top: 26px; display: flex; flex-direction: column; align-items: center; font-family: var(--serif); font-size: 30px; line-height: 1.22; letter-spacing: -0.01em; color: var(--ink-2); }
.line .soft { color: var(--ink-4); }
.col { position: absolute; top: 0; bottom: 0; width: 224px; display: flex; flex-direction: column; justify-content: flex-start; padding-top: 168px; gap: 34px; }
.left { left: 48px; } .right { left: 928px; }
.ro { display: flex; flex-direction: column; gap: 6px; padding-top: 14px; border-top: 1px solid var(--line); }
.ro-label { font-family: var(--mono); font-size: 14px; letter-spacing: .08em; text-transform: uppercase; color: var(--ink-4); }
.ro-value { font-family: var(--mono); font-size: 54px; line-height: 1.04; letter-spacing: -0.03em; font-weight: var(--w-medium); color: var(--ink); font-variant-numeric: tabular-nums; white-space: nowrap; }
.ro-value.is-accent { color: var(--accent-text); }
.right .ro:last-child .ro-value { font-family: var(--sans); font-size: 34px; letter-spacing: -0.02em; }
.ro-unit { font-family: var(--mono); font-size: 16px; color: var(--ink-3); }
.ro-note { align-self: flex-start; margin-top: 6px; padding: 4px 8px; border: 1px solid var(--accent-line); border-radius: var(--r-chip); background: var(--accent-soft); font-family: var(--mono); font-size: 14px; color: var(--accent-text); white-space: nowrap; }`,
  );
}

/** The touch icon: iOS rounds the corners itself, so the square is full bleed. */
export function touchHtml(id = MARK) {
  return page(`<div class="ti">${svg(id, "mark")}</div>`,
    `.ti { width: 180px; height: 180px; display: grid; place-items: center; background: linear-gradient(180deg, var(--panel), var(--ground-sunk)); }
.mark { width: 112px; height: 112px; color: var(--ink); }`);
}

/** Adds a tEXt chunk (keyword, text) to a PNG, before IEND. */
export function stamp(png, keyword, text) {
  const data = Buffer.from(`${keyword}\0${text}`, "latin1");
  const chunk = Buffer.alloc(12 + data.length);
  chunk.writeUInt32BE(data.length, 0);
  chunk.write("tEXt", 4, "latin1");
  data.copy(chunk, 8);
  chunk.writeUInt32BE(crc32(chunk.subarray(4, 8 + data.length)), 8 + data.length);
  const iend = png.length - 12;
  return Buffer.concat([png.subarray(0, iend), chunk, png.subarray(iend)]);
}

/** Renders HTML pages to PNG buffers: [{ html, width, height }] in, buffers out. */
export async function shoot(pages) {
  const { chromium } = await import("playwright-core");
  // Pages load from a file so their file:// fonts and tokens are allowed to load.
  const dir = mkdtempSync(join(tmpdir(), "vf-og-"));
  const browser = await chromium.launch(process.env.CHROME_PATH ? { executablePath: process.env.CHROME_PATH } : { channel: "chrome" });
  try {
    const out = [];
    for (const [i, p] of pages.entries()) {
      const file = join(dir, `${i}.html`);
      writeFileSync(file, p.html);
      const tab = await browser.newPage({ viewport: { width: p.width, height: p.height }, deviceScaleFactor: 1 });
      await tab.goto(pathToFileURL(file).href, { waitUntil: "load" });
      const missing = await tab.evaluate(async () => {
        const families = ["Geist Variable", "Geist Mono Variable", "Newsreader Variable"];
        const loaded = await Promise.all(families.map((f) => document.fonts.load(`16px "${f}"`)));
        await document.fonts.ready;
        return families.filter((_, i) => !loaded[i].length);
      });
      if (missing.length) throw new Error(`fonts did not load: ${missing.join(", ")} (run npm ci)`);
      out.push(await tab.screenshot({ type: "png" }));
      await tab.close();
    }
    return out;
  } finally {
    await browser.close();
    rmSync(dir, { recursive: true, force: true });
  }
}

if (import.meta.url === pathToFileURL(process.argv[1]).href) {
  const arg = (k) => process.argv.find((a) => a.startsWith(`--${k}=`))?.slice(k.length + 3);
  const id = arg("mark") ?? MARK;
  if (!MARKS[id]) throw new Error(`--mark=${id}: one of ${Object.keys(MARKS).join(", ")}`);
  const outDir = join(root, arg("out") ?? "public");
  mkdirSync(outDir, { recursive: true });
  const [og, touch] = await shoot([
    { html: ogHtml(id), width: 1200, height: 630 },
    { html: touchHtml(id), width: 180, height: 180 },
  ]);
  // The stamp names the mark it was drawn with, so a candidate render never passes for the shipped one.
  const key = ogReadouts().key.replace(/^mark=\w+/, `mark=${id}`);
  writeFileSync(join(outDir, "og.png"), stamp(og, OG_KEYWORD, key));
  writeFileSync(join(outDir, "apple-touch-icon.png"), touch);
  writeFileSync(join(outDir, "favicon.svg"), faviconSvg(id));
  console.log(`mark ${id} (${MARKS[id].name}) -> ${outDir}: og.png, apple-touch-icon.png, favicon.svg\n${key}`);
}
