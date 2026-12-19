// The Worker's redirects and headers, the numbers the page derives, and the built pages the strict
// CSP serves (run after `npm run build`).
import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync, existsSync } from "node:fs";
import worker from "./index.js";
import { gain, num } from "../src/format.js";
import { ogReadouts } from "../src/data/preview.js";
import { abortLabel } from "../src/scaling.js";
import { MARK, MARKS, markPath } from "../src/brand.js";
import { models, machines, catalogExtras, hero } from "../src/data/index.js";

/** An ASSETS binding that answers every request with one status and content type. */
function assets(status, type) {
  return { ASSETS: { fetch: async () => new Response(status === 404 ? "not found" : "ok", { status, headers: { "content-type": type } }) } };
}
const get = (url, env, init) => worker.fetch(new Request(url, init), env);

test("www redirects to the apex, keeping the path and query", async () => {
  const res = await get("https://www.vesperforge.dev/path?q=1", assets(200, "text/html"));
  assert.equal(res.status, 301);
  assert.equal(res.headers.get("location"), "https://vesperforge.dev/path?q=1");
});

test("/healthz answers a plain-text ok without touching the assets", async () => {
  const env = { ASSETS: { fetch: async () => assert.fail("assets fetched") } };
  const res = await get("https://vesperforge.dev/healthz", env);
  assert.equal(res.status, 200);
  assert.equal(await res.text(), "ok");
  assert.match(res.headers.get("content-type"), /^text\/plain/);
  assert.equal(res.headers.get("cache-control"), "no-store");
  const head = await get("https://vesperforge.dev/healthz", env, { method: "HEAD" });
  assert.equal(head.status, 200);
  assert.equal(await head.text(), "");
});

test("HTML has the strict CSP and security headers", async () => {
  const res = await get("https://vesperforge.dev/", assets(200, "text/html; charset=utf-8"));
  const csp = res.headers.get("content-security-policy");
  assert.ok(csp);
  assert.match(csp, /(^|; )default-src 'self'(;|$)/);
  assert.match(csp, /(^|; )style-src 'self'(;|$)/);
  assert.match(csp, /(^|; )script-src 'self'(;|$)/);
  assert.match(csp, /frame-ancestors 'none'/);
  assert.doesNotMatch(csp, /unsafe-/);
  assert.equal(res.headers.get("x-content-type-options"), "nosniff");
  assert.equal(res.headers.get("x-frame-options"), "DENY");
  assert.match(res.headers.get("strict-transport-security") ?? "", /max-age=\d+/);
  assert.equal(res.headers.get("cache-control"), "public, max-age=300");
});

test("a miss keeps its 404 status and the CSP", async () => {
  const res = await get("https://vesperforge.dev/nope", assets(404, "text/html; charset=utf-8"));
  assert.equal(res.status, 404);
  assert.ok(res.headers.get("content-security-policy"));
});

test("hashed assets are immutable only when found", async () => {
  const ok = await get("https://vesperforge.dev/assets/site-abc.js", assets(200, "text/javascript"));
  assert.match(ok.headers.get("cache-control") ?? "", /immutable/);
  const missing = await get("https://vesperforge.dev/assets/site-abc.js", assets(404, "text/plain"));
  assert.doesNotMatch(missing.headers.get("cache-control") ?? "", /immutable/);
});

test("public files are cached for an hour", async () => {
  const res = await get("https://vesperforge.dev/favicon.svg", assets(200, "image/svg+xml"));
  assert.equal(res.headers.get("cache-control"), "public, max-age=3600");
});

test("leads are computed, not typed", () => {
  assert.equal(gain(128.8, 90.6), "+42%");
  assert.equal(gain(68.6, 23.7), "2.9×");
  assert.equal(gain(63.9, 96.5, true), "−34%");
  assert.equal(num(5361.4), "5,361.4");
  assert.equal(num(90), "90.0");
});

test("every machine and model has one- and optional four-session runs led by Vesperforge", () => {
  assert.ok(models.find((m) => m.id === hero.model));
  for (const hw of machines) {
    for (const m of hw.models) {
      const streams = Object.keys(m.runs);
      assert.ok(streams.includes("1"), `${hw.chip} ${m.name} missing W=1`);
      for (const w of streams) {
        assert.ok(w === "1" || w === "4", `${hw.chip} ${m.name} unexpected W=${w}`);
        const run = m.runs[w];
        assert.ok(run, `${hw.chip} ${m.name} W=${w}`);
        assert.equal(Object.keys(run)[0], "vf", `${hw.chip} ${m.name} W=${w}: Vesperforge first`);
        assert.ok(!run.vf.aborted);
      }
    }
  }
});

const dist = new URL("../dist/", import.meta.url);
for (const page of ["index.html", "404.html"]) {
  test(`dist/${page} exists, with no style attributes or inline scripts`, () => {
    const file = new URL(page, dist);
    assert.ok(existsSync(file), `missing ${file.pathname}: run npm run build first`);
    const html = readFileSync(file, "utf8");
    assert.match(html, /^<!doctype html>/i);
    assert.doesNotMatch(html, /\sstyle=/);
    assert.doesNotMatch(html, /<style[\s>]/);
    if (page === "404.html") assert.deepEqual(html.match(/<script[^>]*>/g), ['<script src="/theme.js">']);
    for (const m of html.matchAll(/<script\b([^>]*)>([\s\S]*?)<\/script>/g)) assert.ok(/\ssrc=/.test(m[1]) && !m[2].trim(), m[0]);
  });
}

test("the page shows the numbers from every machine in the data file", () => {
  const html = readFileSync(new URL("index.html", dist), "utf8");
  let totalPanels = 0;
  for (const [hi, hw] of machines.entries()) {
    assert.ok(html.includes(`data-hw="${hw.id}"`), hw.id);
    for (const m of hw.models) {
      totalPanels++;
      const pid = hi === 0 ? `panel-${m.id}` : `panel-${hw.id}-${m.id}`;
      assert.ok(html.includes(`id="${pid}"`), pid);
      for (const run of Object.values(m.runs)) for (const r of Object.values(run)) {
        if (r.aborted && typeof r.memory === "number") {
          const label = abortLabel(r) ?? "Stopped";
          assert.ok(html.includes(`>${label} at ${num(r.memory)} GiB<`), `${hw.id}/${m.name}: ${label}`);
        } else {
          for (const v of [r.decode, r.memory, r.seconds, r.prefill]) {
            if (typeof v === "number") assert.ok(html.includes(`>${num(v)}<`), `${hw.id}/${m.name}: ${num(v)}`);
          }
        }
      }
    }
  }
  assert.match(html, /class="na" colSpan="3">Swap guard at 49\.2 GiB</i);
  assert.match(html, /class="na" colSpan="3">Swap guard</i);
  assert.equal((html.match(/role="tabpanel"/g) ?? []).length, totalPanels);
  assert.equal((html.match(/role="tabpanel"[^>]*hidden/g) ?? []).length, totalPanels - machines.length);
});

test("the commands copy without a prompt", () => {
  const html = readFileSync(new URL("index.html", dist), "utf8");
  const ids = [...html.matchAll(/data-copy="([\w-]+)"/g)].map((m) => m[1]);
  assert.equal(ids.length, 4);
  for (const id of ids) {
    const m = html.match(new RegExp(`<code id="${id}">([\\s\\S]*?)</code>`));
    assert.ok(m, id);
    assert.doesNotMatch(m[1], /^\s*\$/m, `${id}: a $ prompt`);
    assert.ok(!m[1].includes("<"), id);
  }
});

test("the page installs with Homebrew only", () => {
  const html = readFileSync(new URL("index.html", dist), "utf8");
  const install = html.match(/<code id="cmd-install">([\s\S]*?)<\/code>/);
  assert.ok(install, "no install command");
  assert.deepEqual(install[1].split("\n"), ["brew tap darkskygit/vesperforge https://github.com/darkskygit/Vesperforge", "brew install vesperforge"]);
  for (const term of ["cargo build", "target/release", "git clone", "MLX_ROOT"]) assert.ok(!html.includes(term), term);
  assert.match(html, /<code id="cmd-run">vesperforge --model/);
  assert.match(html, /<code id="cmd-serve">[\s\S]*vesperforge serve --config serve\.toml<\/code>/);
});

test("the link preview and icons are linked and shipped", () => {
  const html = readFileSync(new URL("index.html", dist), "utf8");
  for (const tag of [
    '<meta property="og:image" content="https://vesperforge.dev/og.png"/>',
    '<meta property="og:image:width" content="1200"/>',
    '<meta property="og:image:height" content="630"/>',
    '<meta property="og:image:type" content="image/png"/>',
    '<meta name="twitter:card" content="summary_large_image"/>',
    '<meta name="twitter:image" content="https://vesperforge.dev/og.png"/>',
    '<link rel="apple-touch-icon" href="/apple-touch-icon.png"/>',
  ]) assert.ok(html.includes(tag), tag);
  assert.match(html, /<meta property="og:image:alt" content="[^"]+"\/>/);
  for (const file of ["og.png", "apple-touch-icon.png", "favicon.svg"]) assert.ok(existsSync(new URL(file, dist)), `dist/${file}`);
  const og = readFileSync(new URL("og.png", dist));
  assert.deepEqual([og.readUInt32BE(16), og.readUInt32BE(20)], [1200, 630]);
  assert.ok(og.includes(Buffer.from(`vesperforge:og\0${ogReadouts().key}`, "latin1")), "og.png is stale: npm run og");
  const r = ogReadouts();
  for (const metaName of ["og:image:alt", "twitter:image:alt"]) {
    const val = html.match(new RegExp(`<meta (?:property|name)="${metaName}" content="([^"]*)"`))?.[1] ?? "";
    assert.ok(val.includes(r.prefill) && val.includes(r.fourDecode) && val.includes(r.maxSpeedup), `${metaName} out of sync`);
  }
  const touch = readFileSync(new URL("apple-touch-icon.png", dist));
  assert.deepEqual([touch.readUInt32BE(16), touch.readUInt32BE(20)], [180, 180]);
});

test("the brand mark is one of the candidates and the same everywhere", () => {
  assert.ok(MARKS[MARK]);
  for (const page of ["index.html", "404.html"]) assert.ok(readFileSync(new URL(page, dist), "utf8").includes(`<path d="${markPath()}"></path>`), page);
  assert.ok(readFileSync(new URL("favicon.svg", dist), "utf8").includes(`d="${markPath()}"`));
});

test("the preview's figures come from the data", () => {
  const m = models.find((x) => x.id === hero.model);
  const r = ogReadouts();
  assert.equal(r.decode, num(m.runs[1].vf.decode));
  assert.equal(r.fourDecode, num(m.runs[4].vf.decode));
  assert.equal(r.context, m.context);
});

test("the model strip and supported models list include catalog extras", () => {
  const html = readFileSync(new URL("index.html", dist), "utf8");
  const strip = html.match(/<ul class="strip-list">[\s\S]*?<\/ul>/)?.[0] ?? "";
  const list = html.match(/<ul class="model-list"[^>]*>[\s\S]*?<\/ul>/)?.[0] ?? "";
  for (const extra of catalogExtras) {
    assert.ok(list.includes(extra.name), `modelList missing ${extra.name}`);
    assert.ok(html.includes(extra.name), `index.html missing ${extra.name}`);
    for (const stripName of extra.stripNames ?? [extra.name]) {
      assert.ok(strip.includes(`<li>${stripName}</li>`), `modelStrip missing ${stripName}`);
      assert.ok(html.includes(`<li>${stripName}</li>`), `index.html strip missing ${stripName}`);
    }
  }
});

test("fullTable groups merged format variants and discloses M5 Max fallback stop", () => {
  const html = readFileSync(new URL("index.html", dist), "utf8");
  const table = html.match(/<table class="full-table">[\s\S]*?<\/table>/)?.[0] ?? "";
  assert.ok(table.includes("Vesperforge (SafeTensors)"));
  assert.ok(table.includes("Vesperforge (GGUF)"));
  assert.ok(table.includes("Vesperforge (GGUF, 128K)"));
  assert.ok(table.includes("llama.cpp (GGUF)"));
});

test("DeepSeek Flash four-session 200K peak agrees with the README", () => {
  const model = models.find((entry) => entry.name === "DeepSeek-V4.1-Flash");
  const snapshot = JSON.parse(readFileSync(new URL(`../../benchmarks/results/m5-ultra/${model.id}.json`, import.meta.url), "utf8"));
  const { memory } = snapshot.series.vf.streams[4]["200K"].metrics;
  assert.equal(model.scaling[4].vf.find((point) => point.ctx === "200K").memory, memory);
  const { summary, details } = model.scaling.note;
  assert.ok([summary, ...details].some((line) => line.includes("200K") && line.includes(num(memory) + " GiB")));
  assert.ok(model.scaling.note.details.some((detail) => detail.includes("native DSpark drafter") && detail.includes("Concurrent runs decode without drafting")));
  const readme = readFileSync(new URL("../../README.md", import.meta.url), "utf8");
  const row = readme.split("\n").find((line) => line.startsWith("| DeepSeek-V4.1-Flash | SafeTensors | 200K | 4 | Vesperforge |"));
  assert.ok(row?.endsWith(`| ${num(memory)} |`));
});
