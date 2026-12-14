#!/usr/bin/env node
// Captures the Web visual fixture scenes as PNG files at each size and theme, and fails when a page
// logs console.error, throws, or asks the static server for a path it does not have.
// The Web package must be built with `--features visual-fixture`.
import assert from "node:assert/strict";
import { once } from "node:events";
import { mkdir, mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import { createServer } from "node:http";
import { tmpdir } from "node:os";
import { dirname, extname, join, normalize, resolve, sep } from "node:path";
import { fileURLToPath } from "node:url";
import { setTimeout as delay } from "node:timers/promises";
import { parseArgs } from "node:util";

import { chromePort, closeChrome, configureReplay, connectCdp, findChrome, launchChrome } from "./harness_web_e2e.mjs";

const repo = resolve(dirname(fileURLToPath(import.meta.url)), "..");
const demoSource = join(repo, "web/crates/vf-web/src/demo.rs");
const types = {
  ".html": "text/html; charset=utf-8", ".js": "text/javascript; charset=utf-8", ".mjs": "text/javascript; charset=utf-8",
  ".wasm": "application/wasm", ".json": "application/json", ".css": "text/css; charset=utf-8",
  ".svg": "image/svg+xml", ".png": "image/png", ".woff2": "font/woff2", ".ttf": "font/ttf",
};

const usage = "Usage: node tools/capture_visual_fixtures.mjs (--scenes a,b | --all) --out DIR\n" +
  "  [--sizes 1440x900,390x844] [--themes light,dark] [--dpr 2] [--web-dir web] [--list]";

// Scene names come from DEMO_SCENES in demo.rs, which a unit test keeps in step with the loaders.
export async function demoScenes() {
  const source = await readFile(demoSource, "utf8");
  const block = /pub const DEMO_SCENES[^=]*=\s*&\[([\s\S]*?)\];/.exec(source);
  assert(block, "DEMO_SCENES not found in demo.rs");
  return [...block[1].matchAll(/"([a-z0-9-]+)"/g)].map(([, name]) => name);
}

async function demoImages() {
  const source = await readFile(demoSource, "utf8");
  const block = /pub const DEMO_IMAGES[^=]*=\s*\[([\s\S]*?)\];/.exec(source);
  assert(block, "DEMO_IMAGES not found in demo.rs");
  return [...block[1].matchAll(/\("([0-9a-f]{64})",\s*\[(\d+),\s*(\d+)\]\)/g)]
    .map(([, hash, w, h]) => ({ hash, width: Number(w), height: Number(h) }));
}

function list(value, pattern, flag) {
  const items = value.split(",").map(item => item.trim()).filter(Boolean);
  assert(items.length > 0, `${flag} is empty`);
  for (const item of items) assert(pattern.test(item), `${flag}: bad value ${item}`);
  return items;
}

function serveStatic(root, missing) {
  return createServer(async (req, res) => {
    let path;
    try {
      path = decodeURIComponent(new URL(req.url, "http://fixture").pathname);
    } catch {
      missing.push(`${req.method} ${req.url}`);
      res.writeHead(400).end();
      return;
    }
    const file = normalize(join(root, path === "/" ? "index.html" : path));
    if (file !== root && !file.startsWith(root + sep)) {
      missing.push(path);
      res.writeHead(403).end();
      return;
    }
    try {
      const body = await readFile(file);
      res.writeHead(200, { "content-type": types[extname(file)] ?? "application/octet-stream", "cache-control": "no-store" });
      res.end(body);
    } catch {
      missing.push(`${req.method} ${path}`);
      res.writeHead(404).end();
    }
  });
}

// Registers a generated picture for each fixed image handle, kept at full size.
function registerImages(images) {
  return Promise.all(images.map(async ({ hash, width, height }, i) => {
    const canvas = new OffscreenCanvas(width, height);
    const g = canvas.getContext("2d");
    const grad = g.createLinearGradient(0, 0, width, height);
    grad.addColorStop(0, ["#2463EB", "#0F766E", "#B45309", "#7C3AED", "#BE123C"][i % 5]);
    grad.addColorStop(1, "#E3B341");
    g.fillStyle = grad;
    g.fillRect(0, 0, width, height);
    g.fillStyle = "rgba(255, 255, 255, 0.85)";
    g.fillRect(width * 0.08, height * 0.1, width * 0.3, height * 0.2);
    await window.__vfDemoImage(hash, await canvas.convertToBlob({ type: "image/png" }));
  }));
}

async function main() {
  const { values } = parseArgs({ options: {
    scenes: { type: "string" }, all: { type: "boolean" }, out: { type: "string" },
    sizes: { type: "string" }, themes: { type: "string" }, dpr: { type: "string" },
    "web-dir": { type: "string" }, list: { type: "boolean" },
  } });
  const known = await demoScenes();
  if (values.list) {
    console.log(known.join("\n"));
    return;
  }
  assert(Boolean(values.scenes) !== Boolean(values.all), usage);
  assert(values.out, usage);
  const scenes = values.all ? known : list(values.scenes, /^[a-z0-9-]+$/, "--scenes");
  for (const scene of scenes) assert(known.includes(scene), `Unknown scene ${scene}. --list prints the scenes`);
  const sizes = list(values.sizes ?? "1440x900,390x844", /^[1-9]\d{0,3}x[1-9]\d{0,3}$/, "--sizes")
    .map(size => size.split("x").map(Number));
  const themes = list(values.themes ?? "light,dark", /^(light|dark)$/, "--themes");
  const dpr = Number(values.dpr ?? 2);
  assert(Number.isFinite(dpr) && dpr > 0 && dpr <= 4, "--dpr must be greater than 0 and at most 4");
  const webDir = resolve(values["web-dir"] ?? join(repo, "web"));
  await Promise.all(["boot.js", "index.html", "pkg/vf_web.js", "pkg/vf_web_bg.wasm"]
    .map(path => readFile(join(webDir, path)).then(() => {}, () => assert.fail(`${webDir} lacks ${path}`))));
  const out = resolve(values.out);
  await mkdir(out, { recursive: true });
  const images = await demoImages();

  const chromeBin = await findChrome();
  const missing = [];
  const server = serveStatic(webDir, missing);
  let profile = null;
  let chrome = null;
  let cdp = null;
  let page = null;
  const rows = [];
  try {
    server.listen(0, "127.0.0.1");
    await once(server, "listening");
    const origin = `http://127.0.0.1:${server.address().port}`;
    profile = await mkdtemp(join(tmpdir(), "vf-fixtures-chrome-"));
    chrome = launchChrome(chromeBin, profile, "1440,900");
    const port = await chromePort(chrome);
    const version = await (await fetch(`http://127.0.0.1:${port}/json/version`)).json();
    cdp = await connectCdp(version.webSocketDebuggerUrl, (method, params, sessionId) => page?.event(method, params, sessionId));
    for (const scene of scenes) {
      for (const theme of themes) {
        for (const [width, height] of sizes) {
          const errors = { console: [], page: [] };
          const { targetId } = await cdp.send("Target.createTarget", { url: "about:blank" });
          const { sessionId } = await cdp.send("Target.attachToTarget", { targetId, flatten: true });
          page = {
            event(method, params, from) {
              if (from !== sessionId) return;
              if (method === "Runtime.consoleAPICalled" && params.type === "error") {
                errors.console.push(params.args.map(a => a.value ?? a.description ?? "").join(" "));
              } else if (method === "Runtime.exceptionThrown") {
                errors.page.push(params.exceptionDetails.exception?.description ?? params.exceptionDetails.text);
              }
            },
          };
          const send = (method, params) => cdp.send(method, params, sessionId);
          const evaluate = async expression => {
            const { result, exceptionDetails } = await send("Runtime.evaluate", { expression, awaitPromise: true, returnByValue: true });
            if (exceptionDetails) throw new Error(exceptionDetails.exception?.description ?? exceptionDetails.text);
            return result.value;
          };
          await send("Runtime.enable");
          await send("Page.enable");
          const session = { send: (method, params) => send(method, params) };
          await configureReplay(session, { width, height, dpr, theme, clockMs: 1000, spinnerPhase: 90 });
          const missedBefore = missing.length;
          await send("Page.navigate", { url: `${origin}/?demo=${encodeURIComponent(scene)}&theme=${theme}` });
          const deadline = performance.now() + 10_000;
          while (!(await evaluate("Boolean(window.__vfLastFrame)").catch(() => false))) {
            assert(performance.now() < deadline,
              `${scene}: no fixture frame. Build the Web package with --features visual-fixture`);
            await delay(40);
          }
          await evaluate(`(${registerImages.toString()})(${JSON.stringify(images)})`);
          // Step the fixture clock past entry motion, then let fonts and the corrective frame paint.
          // One painted frame per step, so the steps never merge into one render.
          for (let i = 0; i < 3; i += 1) {
            await evaluate("advanceFixtureClock(1000); new Promise(r => requestAnimationFrame(() => r(true)))");
          }
          await evaluate(`(async () => {
            await document.fonts.ready;
            await new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)));
          })()`);
          const { data } = await send("Page.captureScreenshot", { format: "png" });
          const png = Buffer.from(data, "base64");
          assert.equal(png.readUInt32BE(16), Math.round(width * dpr), `${scene}: screenshot width`);
          assert.equal(png.readUInt32BE(20), Math.round(height * dpr), `${scene}: screenshot height`);
          const file = `${scene}.${theme}.${width}x${height}.png`;
          await writeFile(join(out, file), png);
          const row = { scene, theme, width, height, file, bytes: png.length,
            consoleErrors: errors.console, pageErrors: errors.page, missing: missing.slice(missedBefore) };
          rows.push(row);
          const ok = !row.consoleErrors.length && !row.pageErrors.length && !row.missing.length;
          console.log(`${ok ? "ok  " : "FAIL"} ${file} ${(png.length / 1024).toFixed(1)} KB` +
            (ok ? "" : ` console.error ${row.consoleErrors.length}, pageerror ${row.pageErrors.length}, missing ${JSON.stringify(row.missing)}`));
          for (const message of [...row.consoleErrors, ...row.pageErrors]) console.log(`     ${message.split("\n")[0]}`);
          page = null;
          await cdp.send("Target.closeTarget", { targetId });
        }
      }
    }
  } finally {
    await closeChrome(chrome, cdp);
    server.close();
    if (profile) await rm(profile, { recursive: true, force: true });
  }
  await writeFile(join(out, "manifest.json"), `${JSON.stringify({ dpr, rows }, null, 2)}\n`);
  const failed = rows.filter(r => r.consoleErrors.length || r.pageErrors.length || r.missing.length);
  console.log(`${rows.length} captures in ${out}, ${failed.length} failed`);
  if (failed.length) process.exitCode = 1;
}

if (import.meta.main) await main();
