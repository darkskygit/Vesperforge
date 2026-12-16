#!/usr/bin/env node
// Captures the Web visual fixture scenes as PNG files at each size and theme, and fails when a page
// logs console.error, throws, or asks the static server for a path it does not have.
// The Web package must be built with `--features visual-fixture`.
import assert from "node:assert/strict";
import { execFile as execFileCb } from "node:child_process";
import { once } from "node:events";
import { mkdir, mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import { createServer } from "node:http";
import { tmpdir } from "node:os";
import { dirname, extname, join, normalize, resolve, sep } from "node:path";
import { fileURLToPath } from "node:url";
import { parseArgs, promisify } from "node:util";

import {
  chromePort, closeChrome, configureReplay, connectCdp, findChrome, launchChrome, until,
} from "./harness_web_e2e.mjs";

const execFile = promisify(execFileCb);
const repo = resolve(dirname(fileURLToPath(import.meta.url)), "..");
const demoSource = join(repo, "web/crates/vf-web/src/demo.rs");
const types = {
  ".html": "text/html; charset=utf-8", ".js": "text/javascript; charset=utf-8", ".mjs": "text/javascript; charset=utf-8",
  ".wasm": "application/wasm", ".json": "application/json", ".css": "text/css; charset=utf-8",
  ".svg": "image/svg+xml", ".png": "image/png", ".woff2": "font/woff2", ".ttf": "font/ttf",
};

const usage = "Usage: node tools/capture_visual_fixtures.mjs (--scenes a,b | --all) --out DIR\n" +
  "  [--sizes 1440x900,390x844] [--themes light,dark] [--dpr 2] [-c, --concurrency 4]\n" +
  "  [--input desktop|touch|auto] [--tar FILE.tar.gz] [--web-dir web] [--elevation] [--list]";

function installCaptureEnvironment() {
  const requestPaintFrame = window.requestAnimationFrame.bind(window);
  window.__vfAfterPaint = () => new Promise(resolve => requestPaintFrame(() => requestPaintFrame(resolve)));
  // Hold app frames during a click so a render between mouse down and mouse up cannot consume
  // the overlay update. The compositor still paints on its own frame clock.
  let holdAppFrames = false;
  let heldFrameId = 2 ** 31;
  window.requestAnimationFrame = callback => holdAppFrames ? ++heldFrameId : requestPaintFrame(callback);
  window.__vfCaptureRender = hold => {
    holdAppFrames = hold;
    return window.__vfRenderNow();
  };

  const inject = () => {
    if (document.getElementById("vf-capture-deterministic")) return;
    const style = document.createElement("style");
    style.id = "vf-capture-deterministic";
    style.textContent = "input, textarea { caret-color: transparent !important; }";
    (document.head || document.documentElement).append(style);
  };
  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", inject, { once: true });
  } else {
    inject();
  }
}

function installInputMode(mode) {
  window.__vfInputMode = mode;
  const matchMedia = window.matchMedia.bind(window);
  window.matchMedia = query => {
    const media = matchMedia(query);
    const mode = { "(hover: hover)": "desktop", "(pointer: coarse)": "touch" }[query];
    if (mode) Object.defineProperty(media, "matches", { get: () => window.__vfInputMode === mode });
    return media;
  };
}

// Scene names come from DEMO_SCENES in demo.rs, which a unit test keeps in step with the loaders.
export async function demoScenes() {
  const source = await readFile(demoSource, "utf8");
  const block = /pub const DEMO_SCENES[^=]*=\s*&\[([\s\S]*?)\];/.exec(source);
  assert(block, "DEMO_SCENES not found in demo.rs");
  return [...block[1].matchAll(/"([a-z0-9-]+)"/g)].map(([, name]) => name);
}

async function demoImages() {
  const source = await readFile(demoSource, "utf8");
  const blocks = [...source.matchAll(/const (?:(?:TOOL|STUDIO)_)?DEMO_IMAGES[^=]*=\s*\[([\s\S]*?)\];/g)];
  assert(blocks.length > 0, "DEMO_IMAGES not found in demo.rs");
  return blocks.flatMap(([, block]) => [...block.matchAll(/\("([0-9a-f]{64})",\s*\[(\d+),\s*(\d+)\]\)/g)])
    .map(([, hash, w, h]) => ({ hash, width: Number(w), height: Number(h) }));
}

function list(value, pattern, flag) {
  const items = value.split(",").map(item => item.trim()).filter(Boolean);
  assert(items.length > 0, `${flag} is empty`);
  for (const item of items) assert(pattern.test(item), `${flag}: bad value ${item}`);
  return items;
}

function serveStatic(root, missing) {
  const cache = new Map();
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
    // The error scene intentionally renders the response to an unavailable search path.
    if (path === "/v1/search") {
      res.writeHead(404).end();
      return;
    }
    const cacheControl = path.startsWith("/pkg/")
      ? "public, max-age=31536000, immutable"
      : "no-store";
    let body = cache.get(file);
    if (!body) {
      try {
        body = await readFile(file);
        cache.set(file, body);
      } catch {
        missing.push(`${req.method} ${path}`);
        res.writeHead(404).end();
        return;
      }
    }
    res.writeHead(200, {
      "content-type": types[extname(file)] ?? "application/octet-stream",
      "cache-control": cacheControl,
    });
    res.end(body);
  });
}

// Renders one scene on an already booted fixture tab, lazily creating each needed demo bitmap
// once per tab and stepping the fixture clock past entry motion.
async function renderSceneInTab(scene, dark, width, height, images, loadImages) {
  window.__vfCaptureRender(false);
  const lang = scene === "cjk-mixed-prose" ? "zh-CN" : "en-US";
  document.documentElement.lang = lang;
  document.getElementById("vf-measure").lang = lang;
  window.__vfMeasureText?.(" ", 1, false, 100);
  const teamScene = scene === "team" || scene.startsWith("team-") ||
    ["at-team-members", "drawer-narrow-team", "drawer-narrow-peek", "peek-running"].includes(scene);
  // The Team snapshots use June 15, 2026. Keep elapsed time based on the fixture, too.
  resetFixtureClock(1000, teamScene ? Date.UTC(2026, 5, 15, 14, 0, 30) : undefined);
  window.__vfRenderFixture(scene, dark, width, height);
  let frame = window.__vfLastFrame;
  for (let i = 0; i < 3; i += 1) {
    advanceFixtureClock(1000);
    frame = window.__vfRenderNow();
  }
  await loadImages(frame, images);
  await document.fonts.ready;
  window.__vfRenderNow();
  // Wait two animation frames so Blink commits the painted canvas and DOM plates before capture.
  await window.__vfAfterPaint();
  return true;
}

async function loadDemoBitmaps(frame, images) {
  const needed = new Set();
  for (const layer of [frame?.scene?.commands ?? [], frame?.scene?.overlay ?? []]) {
    for (const cmd of layer) {
      if (cmd.op === "image" && typeof cmd.hash === "string" && !window.__vfHasDemoImage(cmd.hash)) {
        needed.add(cmd.hash);
      }
    }
  }
  if (needed.size > 0) {
    const missingImages = images
      .map((img, i) => ({ ...img, index: i }))
      .filter(img => needed.has(img.hash));
    await Promise.all(missingImages.map(async ({ hash, width: w, height: h, index }) => {
      const canvas = new OffscreenCanvas(w, h);
      const g = canvas.getContext("2d");
      const grad = g.createLinearGradient(0, 0, w, h);
      grad.addColorStop(0, ["#2463EB", "#0F766E", "#B45309", "#7C3AED", "#BE123C"][index % 5]);
      grad.addColorStop(1, "#E3B341");
      g.fillStyle = grad;
      g.fillRect(0, 0, w, h);
      g.fillStyle = "rgba(255, 255, 255, 0.85)";
      g.fillRect(w * 0.08, h * 0.1, w * 0.3, h * 0.2);
      await window.__vfDemoImage(hash, await canvas.convertToBlob({ type: "image/png" }));
    }));
  }
}

function mixedTextWidths() {
  const sample = "直、骨、置：Qwen3.8。";
  const canvas = document.getElementById("vf-measure");
  const measure = canvas.getContext("2d");
  const main = document.getElementById("vf-layer-content").getContext("2d");
  main.save();
  try {
    return [[15, false, 400], [20, false, 600], [12, true, 400]].map(([size, mono, weight]) => {
      const offscreen = window.__vfMeasureText(sample, size, mono, weight);
      main.font = measure.font;
      if ("letterSpacing" in main) main.letterSpacing = measure.letterSpacing;
      return { size, mono, weight, offscreen, main: main.measureText(sample).width };
    });
  } finally {
    main.restore();
  }
}

async function main() {
  const { values } = parseArgs({ options: {
    scenes: { type: "string" }, all: { type: "boolean" }, out: { type: "string" },
    sizes: { type: "string" }, themes: { type: "string" }, dpr: { type: "string" },
    concurrency: { type: "string", short: "c" }, tar: { type: "string" },
    "web-dir": { type: "string" }, list: { type: "boolean" }, elevation: { type: "boolean" },
    "glass-mode": { type: "string" }, input: { type: "string" },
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
  const input = values.input ?? "desktop";
  assert(["desktop", "touch", "auto"].includes(input), "--input must be desktop, touch or auto");
  const inputMode = width => input === "auto" ? (width < 900 ? "touch" : "desktop") : input;
  const glassMode = values["glass-mode"] ?? "auto";
  assert(["auto", "solid"].includes(glassMode), "--glass-mode must be auto or solid");
  assert(Number.isFinite(dpr) && dpr > 0 && dpr <= 4, "--dpr must be greater than 0 and at most 4");
  const concurrency = Number(values.concurrency ?? 4);
  assert(Number.isInteger(concurrency) && concurrency >= 1 && concurrency <= 16,
    "--concurrency must be an integer between 1 and 16");
  const webDir = resolve(values["web-dir"] ?? join(repo, "web"));
  await Promise.all(["boot.js", "index.html", "pkg/vf_web.js", "pkg/vf_web_bg.wasm"]
    .map(path => readFile(join(webDir, path)).then(() => {}, () => assert.fail(`${webDir} lacks ${path}`))));
  const out = resolve(values.out);
  await mkdir(out, { recursive: true });
  const elevationActions = new Map([
    ["ctx-popover-full", "composer:usage_popover"],
    ["cmdk-messages", "palette:panel"],
    ["host-menu", "health_pop:noop"],
  ]);
  if (values.elevation) await mkdir(join(out, "elevation"), { recursive: true });
  const images = await demoImages();
  const imagesJson = JSON.stringify(images);

  // Partition tasks by (width, height, theme) so a worker context never switches viewport or theme.
  const orderMap = new Map();
  let idx = 0;
  for (const scene of scenes) {
    for (const theme of themes) {
      for (const [width, height] of sizes) {
        orderMap.set(`${scene}|${theme}|${width}x${height}`, idx++);
      }
    }
  }
  const buckets = [];
  for (const [width, height] of sizes) {
    for (const theme of themes) {
      buckets.push(scenes.map(scene => ({
        scene, theme, width, height,
        orderIndex: orderMap.get(`${scene}|${theme}|${width}x${height}`),
      })));
    }
  }
  const totalTasks = buckets.reduce((sum, bucket) => sum + bucket.length, 0);

  const chromeBin = await findChrome();
  const missing = [];
  const server = serveStatic(webDir, missing);
  let profile = null;
  let chrome = null;
  let cdp = null;
  const rows = new Array(totalTasks);
  const sessionHandlers = new Map();
  try {
    server.listen(0, "127.0.0.1");
    await once(server, "listening");
    const origin = `http://127.0.0.1:${server.address().port}`;
    profile = await mkdtemp(join(tmpdir(), "vf-fixtures-chrome-"));
    chrome = launchChrome(chromeBin, profile, "1440,900");
    const port = await chromePort(chrome);
    const version = await (await fetch(`http://127.0.0.1:${port}/json/version`)).json();
    cdp = await connectCdp(version.webSocketDebuggerUrl, (method, params, sessionId) => {
      sessionHandlers.get(sessionId)?.(method, params);
    });

    const slices = [];
    const shardsPerBucket = Math.max(1, Math.ceil(Math.min(concurrency, totalTasks) / buckets.length));
    for (const bucket of buckets) {
      const shardCount = Math.min(shardsPerBucket, bucket.length);
      const baseSize = Math.floor(bucket.length / shardCount);
      const extra = bucket.length % shardCount;
      let cursor = 0;
      for (let s = 0; s < shardCount; s += 1) {
        const count = baseSize + (s < extra ? 1 : 0);
        slices.push(bucket.slice(cursor, cursor + count));
        cursor += count;
      }
    }

    const runWorker = async (workerTasks) => {
      if (workerTasks.length === 0) return;
      let browserContextId = null;
      let targetId = null;
      let sessionId = null;
      let activeErrors = { console: [], page: [] };
      try {
        // Isolate each worker in its own browser context so concurrent tabs keep independent
        // renderer font-metrics state and stay visible for requestAnimationFrame.
        ({ browserContextId } = await cdp.send("Target.createBrowserContext"));
        ({ targetId } = await cdp.send("Target.createTarget", {
          url: "about:blank", browserContextId,
        }));
        ({ sessionId } = await cdp.send("Target.attachToTarget", { targetId, flatten: true }));
        sessionHandlers.set(sessionId, (method, params) => {
          if (method === "Runtime.consoleAPICalled" && params.type === "error") {
            activeErrors.console.push(params.args.map(a => a.value ?? a.description ?? "").join(" "));
          } else if (method === "Runtime.exceptionThrown") {
            activeErrors.page.push(params.exceptionDetails.exception?.description ?? params.exceptionDetails.text);
          }
        });
        const send = (method, params) => cdp.send(method, params, sessionId);
        const evaluate = async expression => {
          const { result, exceptionDetails } = await send("Runtime.evaluate", {
            expression, awaitPromise: true, returnByValue: true,
          });
          if (exceptionDetails) throw new Error(exceptionDetails.exception?.description ?? exceptionDetails.text);
          return result.value;
        };
        await send("Runtime.enable");
        await send("Page.enable");
        await send("Emulation.setLocaleOverride", { locale: "en-US" });
        await send("Emulation.setUserAgentOverride", {
          userAgent: version["User-Agent"], acceptLanguage: "en-US",
        });
        const { width, height, theme } = workerTasks[0];
        const session = { send: (method, params) => send(method, params) };
        await configureReplay(session, {
          width, height, dpr, theme, clockMs: 1000, spinnerPhase: 90,
        });
        await send("Page.addScriptToEvaluateOnNewDocument", {
          source: `(${installInputMode.toString()})(${JSON.stringify(inputMode(width))});` +
            `(${installCaptureEnvironment.toString()})();`,
        });
        const bootMissed = missing.length;
        const bootErrors = activeErrors;
        await send("Page.navigate", { url: `${origin}/?demo=active&theme=${theme}` });
        await until(
          `${workerTasks[0].scene}: fixture did not boot. Build the Web package with --features visual-fixture`,
          () => evaluate("typeof window.__vfRenderFixture === 'function'").catch(() => false),
          15_000,
        );
        assert.equal(
          await evaluate("document.visibilityState"),
          "visible",
          "capture tab must be visible so requestAnimationFrame fires",
        );
        assert.deepEqual(await evaluate(`[document.documentElement.lang,
          document.querySelector("body > canvas#vf-measure").lang,
          getComputedStyle(document.getElementById("vf-measure")).display]`),
        ["en-US", "en-US", "none"], "page and hidden canvas use the browser language at startup");

        for (let taskIdx = 0; taskIdx < workerTasks.length; taskIdx += 1) {
          const { scene, orderIndex } = workerTasks[taskIdx];
          const errors = taskIdx === 0 ? bootErrors : { console: [], page: [] };
          activeErrors = errors;
          const missedBefore = taskIdx === 0 ? bootMissed : missing.length;
          await evaluate(`(${renderSceneInTab.toString()})(${JSON.stringify(scene)}, ${theme === "dark"}, ${width}, ${height}, ${imagesJson}, ${loadDemoBitmaps.toString()})`);
          const textWidths = scene === "cjk-mixed-prose"
            ? await evaluate(`(${mixedTextWidths.toString()})()`) : null;
          for (const { size, mono, weight, offscreen, main } of textWidths ?? []) {
            assert(offscreen > 0, `${scene}: empty mixed-script measurement`);
            assert.equal(offscreen, main, `${scene}: ${size}px ${mono ? "mono" : "sans"} ${weight}`);
          }
          if (glassMode === "solid") await evaluate(`(async () => {
            (await import("/boot.js")).setGlassMode("solid");
            window.__vfRenderNow();
            const plates = [...document.querySelectorAll(".vf-glass-active")];
            if (!plates.length || plates.some(plate => getComputedStyle(plate).backdropFilter !== "none")) {
              throw new Error("The requested Solid fixture has no opaque plates");
            }
          })()`);
          if (scene === "host-menu-rollback") await evaluate(`(() => {
            const { scene } = window.__vfLastFrame;
            const menu = scene.hit_regions.find(hit => hit.id === "host_menu:bg");
            const dialog = scene.hit_regions.findLastIndex(hit => hit.action === "rollback:cancel");
            const menuHit = scene.hit_regions.findIndex(hit => hit.id === "host_menu:bg");
            if (!menu || dialog < 0 || menuHit <= dialog || !scene.overlay.some(cmd =>
              cmd.op === "fill_rect" && cmd.rect.x === menu.rect.x && cmd.rect.y === menu.rect.y
              && cmd.rect.w === menu.rect.w && cmd.rect.h === menu.rect.h)) {
              throw new Error("The Solid Host menu must paint above the rollback dialog");
            }
          })()`);
          const { data } = await send("Page.captureScreenshot", { format: "png" });
          const png = Buffer.from(data, "base64");
          assert.equal(png.readUInt32BE(16), Math.round(width * dpr), `${scene}: screenshot width`);
          assert.equal(png.readUInt32BE(20), Math.round(height * dpr), `${scene}: screenshot height`);
          const materialSuffix = glassMode === "solid" ? "-solid" : "";
          const file = `${scene}${materialSuffix}.${theme}.${width}x${height}.png`;
          await writeFile(join(out, file), png);
          const captureClick = async (action, payload, suffix, verify) => {
            try {
              const rect = await evaluate(`window.__vfCaptureRender(true).scene.hit_regions.find(
                hit => hit.action === ${JSON.stringify(action)} && hit.payload === ${JSON.stringify(payload)})?.rect`);
              assert(rect, `Missing ${action} target ${payload} on the plugin page`);
              const point = { x: rect.x + rect.w / 2, y: rect.y + rect.h / 2, button: "left", clickCount: 1 };
              await send("Input.dispatchMouseEvent", { type: "mousePressed", ...point });
              await send("Input.dispatchMouseEvent", { type: "mouseReleased", ...point });
              await evaluate("Boolean(window.__vfRenderNow())");
              await verify?.();
              await evaluate("window.__vfAfterPaint()");
              const shot = await send("Page.captureScreenshot", { format: "png" });
              const bytes = Buffer.from(shot.data, "base64");
              assert.equal(bytes.readUInt32BE(16), Math.round(width * dpr));
              assert.equal(bytes.readUInt32BE(20), Math.round(height * dpr));
              await writeFile(join(out, file.replace(".png", `.${suffix}.png`)), bytes);
            } finally {
              await evaluate("Boolean(window.__vfCaptureRender(false))");
            }
          };
          if (scene === "plugin-view-split") {
            for (const [field, payload] of [["number", "s0/1"], ["input", "s0/3"]]) {
              await captureClick("view:edit", payload, `${field}-focus`, async () => {
                assert(await evaluate('document.activeElement?.id === "vf-ephemeral-input"'),
                  `The ${field} did not focus the native input`);
                if (field === "number") {
                  assert(await evaluate('getComputedStyle(document.activeElement).fontFamily.includes("monospace")'));
                }
              });
            }
          }
          if (scene === "plugin-view-offline") {
            await captureClick("view:menu", "s0/0", "choice-open", async () => {
              assert(await evaluate('window.__vfLastFrame.scene.hit_regions.some(hit => hit.action === "view:menu_body")'));
            });
          }
          if (scene === "plugin-view-studio-recipes-offline") {
            assert(await evaluate(`!window.__vfLastFrame.scene.hit_regions.some(
              hit => hit.action === "view:edit")`), "An offline Library must disable asset edits");
            await captureClick("global:tab", "image-studio/gallery", "gallery-open", async () => {
              assert(await evaluate(`window.__vfLastFrame.scene.hit_regions.some(
                hit => hit.action === "view:button" && hit.payload.startsWith("s0/0/key:"))`),
                "Gallery must open from the cached reference receipts");
              await evaluate(`(async () => {
                await (${loadDemoBitmaps.toString()})(window.__vfLastFrame, ${imagesJson});
                window.__vfRenderNow();
              })()`);
            });
          }
          const row = {
            ...(textWidths && { textWidths }),
            scene, theme, width, height, file, bytes: png.length,
            consoleErrors: errors.console, pageErrors: errors.page, missing: missing.slice(missedBefore),
          };
          const elevationAction = values.elevation && theme === "dark" && width === 1440
            ? elevationActions.get(scene) : null;
          if (elevationAction) {
            const rect = await evaluate(`window.__vfLastFrame.scene.hit_regions
              .find(hit => hit.action === ${JSON.stringify(elevationAction)})?.rect`);
            assert(rect, `${scene}: elevation panel hit region missing`);
            const composition = await evaluate(`[...document.querySelectorAll(".vf-glass-active")].map(plate => {
              const style = getComputedStyle(plate);
              return { filter: style.backdropFilter, fill: style.backgroundColor, shadow: style.boxShadow };
            })`);
            const original = await evaluate(`[...document.querySelectorAll("#vf-layer-overlay, #vf-scrim-plate, .vf-glass-plate")]
              .map(layer => {
                const display = layer.style.display;
                layer.style.display = "none";
                return display;
              })`);
            try {
              await evaluate("window.__vfAfterPaint()");
              const underlay = await send("Page.captureScreenshot", { format: "png" });
              const target = `elevation/${scene}.underlay.png`;
              await writeFile(join(out, target), Buffer.from(underlay.data, "base64"));
              row.elevation = { rect, composition, underlay: target };
            } finally {
              await evaluate(`[...document.querySelectorAll("#vf-layer-overlay, #vf-scrim-plate, .vf-glass-plate")]
                .forEach((layer, index) => { layer.style.display = ${JSON.stringify(original)}[index]; })`);
            }
          }
          rows[orderIndex] = row;
          const ok = !row.consoleErrors.length && !row.pageErrors.length && !row.missing.length;
          console.log(`${ok ? "ok  " : "FAIL"} ${file} ${(png.length / 1024).toFixed(1)} KB` +
            (ok ? "" : ` console.error ${row.consoleErrors.length}, pageerror ${row.pageErrors.length}, missing ${JSON.stringify(row.missing)}`));
          for (const message of [...row.consoleErrors, ...row.pageErrors]) console.log(`     ${message.split("\n")[0]}`);
        }
      } finally {
        if (sessionId) sessionHandlers.delete(sessionId);
        if (targetId) await cdp.send("Target.closeTarget", { targetId }).catch(() => {});
        if (browserContextId) await cdp.send("Target.disposeBrowserContext", { browserContextId }).catch(() => {});
      }
    };

    let nextSlice = 0;
    const workerCount = Math.min(concurrency, slices.length);
    await Promise.all(Array.from({ length: workerCount }, async () => {
      while (nextSlice < slices.length) await runWorker(slices[nextSlice++]);
    }));
  } finally {
    await closeChrome(chrome, cdp);
    server.close();
    if (profile) await rm(profile, { recursive: true, force: true });
  }
  await writeFile(join(out, "manifest.json"), `${JSON.stringify({ dpr, rows }, null, 2)}\n`);
  if (values.tar) {
    const tarPath = resolve(values.tar);
    await mkdir(dirname(tarPath), { recursive: true });
    await execFile("tar", ["-czf", tarPath, "-C", out, "."]);
  }
  const failed = rows.filter(r => r.consoleErrors.length || r.pageErrors.length || r.missing.length);
  console.log(`${rows.length} captures in ${out}, ${failed.length} failed`);
  if (failed.length || missing.length) process.exitCode = 1;
}

if (import.meta.main) await main();
