// Static gates for the built site and its sources. Run after `npm run build`:
//   node scripts/check.mjs
// Each failure prints what broke and where; the exit code is the number of failures.
import { readFileSync, readdirSync, existsSync, statSync } from "node:fs";
import { join, relative } from "node:path";
import { fileURLToPath } from "node:url";
import worker, { CSP } from "../worker/index.js";
import { machines } from "../src/data/index.js";
import { ogReadouts } from "../src/data/preview.js";
import { MARK, markPath } from "../src/brand.js";
import { pageJargon } from "./page-jargon.mjs";

const root = fileURLToPath(new URL("..", import.meta.url));
const failures = [];
const fail = (what) => failures.push(what);
const read = (p) => readFileSync(join(root, p), "utf8");

/** Every file under `dir` (relative to the site), skipping dependencies and output. */
function files(dir, skip = ["node_modules", "dist", ".wrangler", "shots"]) {
  const out = [];
  const walk = (d) => {
    for (const name of readdirSync(join(root, d))) {
      if (skip.includes(name)) continue;
      const p = join(d, name);
      if (statSync(join(root, p)).isDirectory()) walk(p);
      else out.push(p);
    }
  };
  walk(dir);
  return out;
}

// ---------------------------------------------------------------- the built pages
const pages = ["dist/index.html", "dist/404.html"];
for (const p of pages) if (!existsSync(join(root, p))) fail(`${p} is missing: run npm run build first`);
if (failures.length) finish();

const html = Object.fromEntries(pages.map((p) => [p, read(p)]));
const css = readdirSync(join(root, "dist/assets")).filter((f) => f.endsWith(".css")).map((f) => read(join("dist/assets", f))).join("\n");

for (const [p, h] of Object.entries(html)) {
  // The CSP allows no inline styles or scripts.
  if (/\sstyle\s*=/i.test(h)) fail(`${p}: a style= attribute (the CSP blocks inline styles)`);
  if (/<style[\s>]/i.test(h)) fail(`${p}: a <style> element (the CSP blocks inline styles)`);
  for (const m of h.matchAll(/<script\b([^>]*)>([\s\S]*?)<\/script>/gi)) {
    if (!/\ssrc=/.test(m[1]) || m[2].trim()) fail(`${p}: an inline <script> (the CSP allows only script files)`);
  }
  // Metadata is laid out, not joined with middle dots.
  if (/[\u00b7\u2022\u22c5]/.test(h)) fail(`${p}: a middle dot or bullet joining text`);
  // Everything loads from the site itself; links leave only for the repository.
  for (const m of h.matchAll(/\s(src|href)="(https?:[^"]*)"/g)) {
    const url = m[2];
    const ok = m[1] === "href" && (url.startsWith("https://github.com/darkskygit/Vesperforge") || url.startsWith("https://vesperforge.dev/"));
    if (!ok) fail(`${p}: ${m[1]}="${url}" (only the repository and vesperforge.dev may be linked; nothing external may load)`);
  }
  if (!/<html lang="en-US"/.test(h)) fail(`${p}: <html> without lang`);
  if (!/<script src="\/theme\.js"><\/script>/.test(h)) fail(`${p}: theme.js must load in <head> before paint`);
}

const index = html["dist/index.html"];

// The commands copy without a prompt: no "$ " inside a copied <code>, and every copy button has its code.
const codes = new Map([...index.matchAll(/<code id="([\w-]+)">([\s\S]*?)<\/code>/g)].map((m) => [m[1], m[2]]));
const copies = [...index.matchAll(/data-copy="([\w-]+)"/g)].map((m) => m[1]);
if (!copies.length) fail("index.html: no copy buttons");
for (const id of copies) {
  const code = codes.get(id);
  if (code === undefined) fail(`index.html: data-copy="${id}" has no <code id="${id}">`);
  else {
    if (/^\s*\$/m.test(code)) fail(`index.html: <code id="${id}"> has a $ prompt inside what gets copied`);
    if (/</.test(code)) fail(`index.html: <code id="${id}"> has markup inside what gets copied`);
  }
}

// Installation is Homebrew only: no build-from-source steps anywhere on the page.
for (const term of ["cargo build", "cargo install", "target/release", "git clone", "MLX_ROOT", "rustup"]) {
  if (index.includes(term)) fail(`index.html: "${term}" (the page installs with Homebrew only)`);
}
const install = codes.get("cmd-install") ?? "";
if (!/^brew tap darkskygit\/vesperforge https:\/\/github\.com\/darkskygit\/Vesperforge\nbrew install vesperforge$/.test(install)) fail("index.html: <code id=\"cmd-install\"> is not the brew tap and install");

// The page speaks to people, not to kernel authors: no internal implementation names in what it says.
for (const term of pageJargon(index, machines)) fail(`index.html: internal term "${term}" in the page copy`);

// Public files keep their fixed names and exact bytes.
for (const source of files("public", [])) {
  const target = join(root, "dist", relative("public", source));
  if (!existsSync(target) || !readFileSync(target).equals(readFileSync(join(root, source)))) {
    fail(`${source}: missing or altered in dist`);
  }
}

// Static benchmark result imports in src/data/index.js must match every JSON file in benchmarks/results/.
const resultsDir = join(root, "../benchmarks/results");
const diskResults = new Set();
const walkResults = (dir) => {
  for (const name of readdirSync(dir)) {
    const full = join(dir, name);
    if (statSync(full).isDirectory()) walkResults(full);
    else if (name.endsWith(".json")) diskResults.add(relative(resultsDir, full).replace(/\\/g, "/"));
  }
};
walkResults(resultsDir);
const indexSource = read("src/data/index.js");
const importedResults = new Set(
  [...indexSource.matchAll(/^\s*import\s+[\w$]+\s+from\s+["']\.\.\/\.\.\/\.\.\/benchmarks\/results\/([^"']+\.json)["']/gm)]
    .map((m) => m[1]),
);
for (const file of [...diskResults].sort()) {
  if (!importedResults.has(file)) fail(`src/data/index.js: missing static import for benchmarks/results/${file}`);
}
for (const file of [...importedResults].sort()) {
  if (!diskResults.has(file)) fail(`src/data/index.js: static import benchmarks/results/${file} does not exist on disk`);
}
const resultsMapBlock = indexSource.match(/const\s+results\s*=\s*new\s+Map\(\[([\s\S]*?)\]\);/);
if (!resultsMapBlock) {
  fail("src/data/index.js: missing results Map");
} else {
  const mappedResults = new Set(
    [...resultsMapBlock[1].matchAll(/\[\s*["']([^"']+)["']\s*,/g)].map((m) => `${m[1]}.json`),
  );
  for (const file of [...diskResults].sort()) {
    if (!mappedResults.has(file)) fail(`src/data/index.js: missing results Map entry for ${file.slice(0, -5)}`);
  }
  for (const file of [...mappedResults].sort()) {
    if (!diskResults.has(file)) fail(`src/data/index.js: results Map entry ${file.slice(0, -5)} has no benchmarks/results/${file}`);
  }
}

// ---------------------------------------------------------------- link preview and icons
// Chat apps and social sites read og:image and the touch icon; a missing one is an empty card.
const meta = (attr, name) => index.match(new RegExp(`<meta ${attr}="${name}" content="([^"]*)"`))?.[1];
const wantMeta = [
  ["property", "og:image", "https://vesperforge.dev/og.png"],
  ["property", "og:image:type", "image/png"],
  ["property", "og:image:width", "1200"],
  ["property", "og:image:height", "630"],
  ["name", "twitter:card", "summary_large_image"],
  ["name", "twitter:image", "https://vesperforge.dev/og.png"],
];
for (const [attr, name, want] of wantMeta) if (meta(attr, name) !== want) fail(`index.html: <meta ${attr}="${name}"> is "${meta(attr, name)}", not "${want}"`);
for (const [attr, name] of [["property", "og:image:alt"], ["name", "twitter:image:alt"], ["property", "og:title"], ["property", "og:description"]]) if (!meta(attr, name)) fail(`index.html: no <meta ${attr}="${name}">`);
const ogData = ogReadouts();
for (const [attr, name] of [["property", "og:image:alt"], ["name", "twitter:image:alt"]]) {
  const alt = meta(attr, name) ?? "";
  for (const val of [ogData.prefill, ogData.fourDecode, ogData.maxSpeedup]) {
    if (!alt.includes(val)) fail(`index.html: <meta ${attr}="${name}"> missing "${val}" from ogReadouts()`);
  }
}
for (const [p, h] of Object.entries(html)) {
  if (!h.includes('<link rel="apple-touch-icon" href="/apple-touch-icon.png"/>')) fail(`${p}: no apple-touch-icon link`);
  if (!h.includes('<link rel="icon" type="image/svg+xml" href="/favicon.svg"/>')) fail(`${p}: no favicon link`);
  if (!h.includes(`<path d="${markPath()}"></path>`)) fail(`${p}: the brand mark is not mark "${MARK}" from src/brand.js`);
}
/** Width, height and tEXt chunks of a PNG. */
function png(p) {
  const b = readFileSync(join(root, p));
  if (b.subarray(1, 4).toString() !== "PNG") return null;
  const text = {};
  for (let o = 8; o < b.length; ) {
    const len = b.readUInt32BE(o);
    if (b.toString("latin1", o + 4, o + 8) === "tEXt") {
      const [k, v] = b.toString("latin1", o + 8, o + 8 + len).split("\0");
      text[k] = v;
    }
    o += 12 + len;
  }
  return { width: b.readUInt32BE(16), height: b.readUInt32BE(20), text, bytes: b.length };
}
for (const [p, w, h] of [["dist/og.png", 1200, 630], ["dist/apple-touch-icon.png", 180, 180]]) {
  if (!existsSync(join(root, p))) { fail(`${p} is missing (npm run og)`); continue; }
  const img = png(p);
  if (!img || img.width !== w || img.height !== h) fail(`${p}: not a ${w} × ${h} PNG`);
  else if (img.bytes > 600 * 1024) fail(`${p}: ${(img.bytes / 1024).toFixed(0)} KB, over the 600 KB some apps fetch`);
}
// og.png prints figures from the benchmark snapshots: it must have been drawn from the data as it is now.
const og = existsSync(join(root, "dist/og.png")) && png("dist/og.png");
if (og && og.text["vesperforge:og"] !== ogReadouts().key) fail(`dist/og.png was drawn from other figures, another mark or another preview layout (run npm run og):\n  png:  ${og.text["vesperforge:og"]}\n  data: ${ogReadouts().key}`);
if (!existsSync(join(root, "dist/favicon.svg"))) fail("dist/favicon.svg is missing");
else if (!read("dist/favicon.svg").includes(`d="${markPath()}"`)) fail(`dist/favicon.svg is not mark "${MARK}" (run npm run og)`);

// ---------------------------------------------------------------- styles
const siteCss = read("src/site.css").replace(/\/\*[\s\S]*?\*\//g, "");
// Colors live only in src/tokens.css.
const COLOR = /#[0-9a-f]{3,8}\b|\b(rgba?|hsla?|oklch|oklab|lab|lch|color)\(|\b(white|black|red|green|blue|gray|grey|orange|yellow|purple)\b(?!-)/gi;
for (const m of siteCss.matchAll(COLOR)) fail(`src/site.css: color literal "${m[0]}" (colors belong in src/tokens.css)`);
// Two weights: 400 and 500.
for (const m of [...siteCss.matchAll(/font-weight:\s*([^;]+);/g)]) {
  if (!/^var\(--w-(regular|medium)\)$/.test(m[1].trim())) fail(`src/site.css: font-weight ${m[1]} (use var(--w-regular) or var(--w-medium))`);
}
for (const m of read("src/tokens.css").matchAll(/--w-\w+:\s*(\d+)/g)) if (!["400", "500"].includes(m[1])) fail(`src/tokens.css: weight ${m[1]}`);
// The first paint never moves: no keyframe animations, and transitions only after data-ready with motion allowed.
if (/@keyframes|animation\s*:/.test(siteCss)) fail("src/site.css: an animation (the page must paint still)");
const gated = siteCss.match(/@media \(prefers-reduced-motion: no-preference\) \{\s*:root\[data-ready\][\s\S]*?\n\}/);
const ungated = gated ? siteCss.replace(gated[0], "") : siteCss;
if (/transition(-property|-duration)?\s*:/.test(ungated)) fail("src/site.css: a transition outside the reduced-motion and data-ready gate");
if (/style-src[^;]*unsafe-inline/.test(CSP)) fail("worker: the CSP allows unsafe-inline styles");
if (/\sstyle\s*=/.test(css)) fail("dist css: unexpected");
if (/data:(?:font\/|application\/(?:font|x-font))/i.test(css)) fail("dist css: embedded font data");

// ---------------------------------------------------------------- open-source hygiene
const browserOnly = /["'`]node:[a-z][\w/.-]*["'`]|readFileSync|\/Users\/|provenance|publicCheckpoints|tarballSha256|binarySha256|cellDigest/i;
for (const file of files("dist/assets")) {
  if (file.endsWith(".js") && browserOnly.test(read(file))) fail(`${file}: includes server-only benchmark data or APIs`);
}

// Nothing local leaks into what ships: no home directories, private addresses or email addresses.
// Maintainers can add their own patterns without committing them: SITE_DENY="one,two" (regexes).
const LEAKS = [/\/(Users|home)\/[\w.-]+/, /\b(10\.\d+|192\.168)\.\d+\.\d+\b/, /[\w.+-]+@[\w-]+\.[a-z]{2,}\b/i];
for (const extra of (process.env.SITE_DENY ?? "").split(",").filter(Boolean)) LEAKS.push(new RegExp(extra, "i"));
for (const p of files(".")) {
  if (/\.(woff2?|png|webp|ico)$/.test(p) || p === "package-lock.json") continue;
  const body = read(p).replace(/127\.0\.0\.1(:\d+)?/g, "loopback");
  for (const re of LEAKS) {
    const m = body.match(re);
    if (m && p !== "scripts/check.mjs") fail(`${p}: "${m[0]}" should not ship`);
  }
  if (/[\u00b7]/.test(body) && !p.endsWith(".md")) fail(`${p}: a middle dot`);
}

// ---------------------------------------------------------------- the Worker
const assets = (status, type, body = "x") => ({ ASSETS: { fetch: async () => new Response(body, { status, headers: { "content-type": type } }) } });
const res = await worker.fetch(new Request("https://vesperforge.dev/"), assets(200, "text/html; charset=utf-8"));
const csp = res.headers.get("content-security-policy") ?? "";
if (!/(^|; )style-src 'self'(;|$)/.test(csp)) fail(`worker: HTML CSP lacks style-src 'self': ${csp}`);
if (!/(^|; )default-src 'self'(;|$)/.test(csp)) fail("worker: HTML CSP lacks default-src 'self'");
if (/unsafe-/.test(csp)) fail("worker: HTML CSP has an unsafe- source");
for (const h of ["x-content-type-options", "x-frame-options", "strict-transport-security", "referrer-policy"]) if (!res.headers.get(h)) fail(`worker: no ${h}`);
const hz = await worker.fetch(new Request("https://vesperforge.dev/healthz"), assets(404, "text/html"));
if (hz.status !== 200 || (await hz.text()) !== "ok" || !hz.headers.get("content-type")?.startsWith("text/plain")) fail("worker: /healthz is not a plain-text ok");
const www = await worker.fetch(new Request("https://www.vesperforge.dev/a?b=1"), assets(200, "text/html"));
if (www.status !== 301 || www.headers.get("location") !== "https://vesperforge.dev/a?b=1") fail("worker: www does not redirect to the apex");
const nf = await worker.fetch(new Request("https://vesperforge.dev/nope"), assets(404, "text/html; charset=utf-8"));
if (nf.status !== 404 || !nf.headers.get("content-security-policy")) fail("worker: a miss is not a 404 with the CSP");

const wrangler = read("wrangler.jsonc");
if (!/"pattern":\s*"vesperforge\.dev",\s*"custom_domain":\s*true/.test(wrangler)) fail("wrangler.jsonc: vesperforge.dev is not a custom domain");
if (!/"not_found_handling":\s*"404-page"/.test(wrangler)) fail("wrangler.jsonc: no 404 page handling");

finish();

function finish() {
  if (failures.length) {
    console.error(failures.map((f) => `FAIL ${f}`).join("\n"));
    console.error(`\n${failures.length} check(s) failed`);
  } else console.log("check.mjs: all static gates pass");
  process.exit(failures.length);
}
