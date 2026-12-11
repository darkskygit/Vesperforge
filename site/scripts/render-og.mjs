// The brand images in public/, drawn from src/brand.js (the mark) and the canonical benchmark snapshots (the
// figures) with the site's own tokens and fonts, in headless Chrome:
//   public/og.png               1200 × 630 link preview (og:image, twitter:image)
//   public/apple-touch-icon.png 180 × 180
//   public/favicon.svg
//
//   npm run og                      # the shipped mark (MARK in src/brand.js)
//   npm run og -- --mark=b          # a candidate, written to public/
//   npm run og -- --mark=c --out=shots/c
//   npm run og -- --og-theme=z --out=shots/z   # a candidate preview layout (OG_THEME in src/brand.js)
//
// Rerun after changing the benchmark snapshots or the mark. og.png carries the figures it was drawn from
// (a PNG tEXt chunk) and scripts/check.mjs fails when they no longer match the data.
// Needs Google Chrome installed (or CHROME_PATH); it never downloads a browser.
import { writeFileSync, mkdirSync, mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import { crc32 } from "node:zlib";
import { MARK, MARKS, OG_THEME, OG_THEMES, markPath, faviconSvg } from "../src/brand.js";
import { ogReadouts } from "../src/data/preview.js";

const root = fileURLToPath(new URL("..", import.meta.url));
const url = (p) => pathToFileURL(join(root, p)).href;
export const OG_KEYWORD = "vesperforge:og";

const fonts = `
@font-face { font-family: "Geist Variable"; font-weight: 100 900; src: url(${url("node_modules/@fontsource-variable/geist/files/geist-latin-wght-normal.woff2")}) format("woff2"); }
@font-face { font-family: "Geist Mono Variable"; font-weight: 100 900; src: url(${url("node_modules/@fontsource-variable/geist-mono/files/geist-mono-latin-wght-normal.woff2")}) format("woff2"); }
@font-face { font-family: "Newsreader Variable"; font-weight: 200 800; src: url(${url("node_modules/@fontsource-variable/newsreader/files/newsreader-latin-wght-normal.woff2")}) format("woff2"); }`;

const page = (body, css, theme = "dark") => `<!doctype html><html lang="en-US" data-theme="${theme}"><head><meta charset="utf-8">
<link rel="stylesheet" href="${url("src/tokens.css")}"><style>${fonts}
* { box-sizing: border-box; margin: 0; }
html, body { background: var(--ground-sunk); color: var(--ink); font-family: var(--sans); -webkit-font-smoothing: antialiased; }
${css}</style></head><body>${body}</body></html>`;

const svg = (id, cls) => `<svg class="${cls}" viewBox="0 0 32 32" aria-hidden="true"><path fill="currentColor" d="${markPath(id)}"/></svg>`;

/**
 * The link preview. Chat apps show it two ways: whole, as a 1200 × 630 card, and cut to a centered
 * square (630 × 630, often shown at 108 px). So everything sits in one block no wider than 600 px in
 * the middle: the mark, the name, a short line and one plate of three figures. A square crop keeps
 * all of it, and at 108 px the mark and the name still read. The ground is never near-black, so the
 * card keeps its edge on dark chat themes.
 */
export function ogHtml(id = MARK, theme = OG_THEME) {
  const r = ogReadouts({ mark: id, ogTheme: theme });
  const cells = [
    { kicker: `${r.context} prefill`, value: r.prefill, unit: "tok/s, one session" },
    { kicker: `4×${r.context} decode`, value: r.fourDecode, unit: "tok/s, 35B MoE" },
    { kicker: "vs oMLX", prefix: "up to", value: r.maxSpeedup, unit: r.speedupNote, lead: true },
  ];
  const plate = `<div class="plate">${cells.map((c) => `<div class="cell${c.lead ? " is-lead" : ""}"><span class="k">${c.kicker}</span><span class="v">${c.prefix ? `<span class="pre">${c.prefix}</span>` : ""}${c.value}</span><span class="u">${c.unit}</span></div>`).join("")}</div>`;
  const head = `<div class="tile">${svg(id, "mark")}</div><h1>Vesperforge</h1><p class="line">Frontier models at full context on Apple silicon</p>`;
  const body = {
    x: `<div class="og x"><i class="frame"></i>${ticks()}<main class="core">${head}${plate}</main></div>`,
    y: `<div class="og y"><main class="card"><header class="top"><div class="tile">${svg(id, "mark")}</div><div class="names"><h1>Vesperforge</h1><p class="line">Frontier models at full context on Apple silicon</p></div></header>${plate}</main></div>`,
    z: `<div class="og z"><i class="grid"></i><i class="frame"></i>${ticks()}<main class="core">${head}${plate}</main></div>`,
  }[theme];
  if (!body) throw new Error(`no preview theme "${theme}" (one of ${Object.keys(OG_THEMES).join(", ")})`);
  return page(body, OG_CSS, theme === "z" ? "dark" : "light");
}

/** Corner registration ticks on the frame, like the marks on a machined plate. */
const ticks = () => ["tl", "tr", "bl", "br"].map((c) => `<i class="tick ${c}"></i>`).join("");

const OG_CSS = `
.og { position: relative; width: 1200px; height: 630px; overflow: hidden; }
.core { position: absolute; inset: 0; display: flex; flex-direction: column; align-items: center; justify-content: center; }
.tile { display: grid; place-items: center; width: 112px; height: 112px; border-radius: 28px; }
.tile .mark { width: 70px; height: 70px; }
h1 { font-size: 100px; line-height: 1; font-weight: var(--w-medium); letter-spacing: -0.04em; white-space: nowrap; }
.line { font-size: 24px; line-height: 1; letter-spacing: -0.005em; white-space: nowrap; }
.frame { position: absolute; inset: 22px; border-radius: 20px; pointer-events: none; }
.tick { position: absolute; width: 16px; height: 16px; }
.tl { left: 40px; top: 40px; border-left: 2px solid; border-top: 2px solid; }
.tr { right: 40px; top: 40px; border-right: 2px solid; border-top: 2px solid; }
.bl { left: 40px; bottom: 40px; border-left: 2px solid; border-bottom: 2px solid; }
.br { right: 40px; bottom: 40px; border-right: 2px solid; border-bottom: 2px solid; }

/* One plate, three cells: kickers, values and units share baselines across rows. */
.plate { display: inline-grid; grid-template-columns: repeat(3, auto); grid-template-rows: auto auto auto; border-radius: 15px; overflow: hidden; }
.cell { grid-row: span 3; display: grid; grid-template-rows: subgrid; justify-items: center; padding: 15px 24px 15px; }
.cell + .cell { border-left: 1px solid; }
.k { font-family: var(--mono); font-size: 11px; line-height: 1; letter-spacing: 0.08em; text-transform: uppercase; font-weight: var(--w-medium); white-space: nowrap; }
.v { margin-top: 10px; align-self: baseline; font-family: var(--mono); font-size: 38px; line-height: 1; letter-spacing: -0.035em; font-weight: var(--w-medium); font-variant-numeric: tabular-nums; white-space: nowrap; }
.v .pre { font-family: var(--sans); font-size: 20px; font-weight: var(--w-regular); letter-spacing: -0.01em; margin-right: 7px; }
.u { margin-top: 8px; font-family: var(--mono); font-size: 12.5px; line-height: 1.15; letter-spacing: 0.005em; white-space: nowrap; }

/* X: anodized silver, the site's light ground. */
.x { background: radial-gradient(760px 440px at 600px 200px, var(--og-x-sheen), transparent 72%), linear-gradient(180deg, var(--og-x-top), var(--og-x-bottom)); color: var(--ink); }
.x .frame { border: 1px solid var(--og-x-frame); }
.x .tick { border-color: var(--og-x-tick); }
.x .tile { background: var(--ink); color: var(--panel); box-shadow: 0 1px 0 var(--sheen) inset, 0 10px 24px -10px var(--shadow); }
.x h1 { margin-top: 26px; }
.x .line { margin-top: 16px; color: var(--ink-3); }
.x .plate { margin-top: 40px; background: var(--panel); border: 1px solid var(--og-x-frame); box-shadow: 0 10px 26px -14px var(--shadow), 0 1px 0 var(--sheen) inset; }
.x .cell + .cell { border-color: var(--line); }
.x .cell.is-lead { background: var(--og-x-lead); }
.x .k { color: var(--ink-4); }
.x .cell.is-lead .k { color: var(--accent-text); }
.x .v { color: var(--ink); }
.x .cell.is-lead .v, .x .cell.is-lead .v .pre { color: var(--accent-text); }
.x .u { color: var(--ink-3); }

/* Y: a white spec card on silver. */
.y { display: grid; place-items: center; background: linear-gradient(180deg, var(--og-y-ground), var(--og-y-ground-2)); color: var(--ink); }
.y .card { width: 600px; padding: 34px 32px 32px; border-radius: 26px; background: var(--og-y-card); border: 1px solid var(--og-y-line); box-shadow: 0 24px 48px -28px var(--og-y-shadow), 0 2px 6px var(--og-y-shadow); }
.y .top { display: flex; align-items: center; gap: 24px; }
.y .tile { width: 104px; height: 104px; border-radius: 26px; background: var(--ink); color: var(--panel); flex: none; }
.y .tile .mark { width: 66px; height: 66px; }
.y h1 { font-size: 74px; letter-spacing: -0.04em; }
.y .line { margin-top: 12px; font-size: 21px; color: var(--ink-3); }
.y .plate { width: 100%; margin-top: 30px; border-radius: 0; border-top: 1px solid var(--og-y-line); }
.y .cell { justify-items: start; padding: 22px 16px 0 18px; }
.y .cell:first-child { padding-left: 0; }
.y .cell:last-child { padding-right: 0; }
.y .cell + .cell { border-color: var(--og-y-line); }
.y .v { font-size: 40px; color: var(--accent-text); }
.y .v.is-word { color: var(--ink); font-size: 36px; }
.y .u { color: var(--ink-4); }

/* Z: cobalt, white type at 9:1 or better where it sits. */
.z { background: radial-gradient(900px 500px at 600px 315px, var(--og-z-bottom), transparent 80%), linear-gradient(160deg, var(--og-z-top), var(--og-z-bottom)); color: var(--og-z-ink); }
.z .grid { position: absolute; inset: 22px; border-radius: 20px;
  background-image: linear-gradient(var(--og-z-grid) 1px, transparent 1px), linear-gradient(90deg, var(--og-z-grid) 1px, transparent 1px);
  background-size: 30px 30px; background-position: -1px -1px; }
.z .frame { border: 1px solid var(--og-z-line); }
.z .tick { border-color: var(--og-z-ink-3); }
.z .tile { background: var(--og-z-tile); border: 1px solid var(--og-z-line); color: var(--og-z-ink); }
.z h1 { margin-top: 30px; }
.z .line { margin-top: 18px; color: var(--og-z-ink-2); }
.z .plate { margin-top: 44px; background: var(--og-z-glass); border: 1px solid var(--og-z-line); }
.z .cell + .cell { border-color: var(--og-z-line); }
.z .u { color: var(--og-z-ink-2); }`;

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
  const theme = arg("og-theme") ?? OG_THEME;
  if (!OG_THEMES[theme]) throw new Error(`--og-theme=${theme}: one of ${Object.keys(OG_THEMES).join(", ")}`);
  const outDir = join(root, arg("out") ?? "public");
  mkdirSync(outDir, { recursive: true });
  const [og, touch] = await shoot([
    { html: ogHtml(id, theme), width: 1200, height: 630 },
    { html: touchHtml(id), width: 180, height: 180 },
  ]);
  // The stamp names the mark and layout it was drawn with, so a candidate never passes for the shipped one.
  const key = ogReadouts({ mark: id, ogTheme: theme }).key;
  writeFileSync(join(outDir, "og.png"), stamp(og, OG_KEYWORD, key));
  writeFileSync(join(outDir, "apple-touch-icon.png"), touch);
  writeFileSync(join(outDir, "favicon.svg"), faviconSvg(id));
  console.log(`mark ${id} (${MARKS[id].name}), preview ${theme} (${OG_THEMES[theme]}) -> ${outDir}: og.png, apple-touch-icon.png, favicon.svg\n${key}`);
}
