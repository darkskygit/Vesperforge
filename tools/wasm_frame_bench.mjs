#!/usr/bin/env node
// Measures WebAssembly frame render time (render_frame_json and full JS+Canvas frame) across
// one or more built Web packages using headless Chromium. Read-only measurement tool with no
// hardcoded millisecond assertions.
import assert from "node:assert/strict";
import { once } from "node:events";
import { mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import { createServer } from "node:http";
import { tmpdir } from "node:os";
import { dirname, extname, join, normalize, resolve, sep } from "node:path";
import { fileURLToPath } from "node:url";
import { parseArgs } from "node:util";

import {
  chromePort, closeChrome, connectCdp, findChrome, launchChrome, until,
} from "./harness_web_e2e.mjs";

const repo = resolve(dirname(fileURLToPath(import.meta.url)), "..");
const demoSource = join(repo, "web/crates/vf-web/src/demo.rs");
const types = {
  ".html": "text/html; charset=utf-8", ".js": "text/javascript; charset=utf-8", ".mjs": "text/javascript; charset=utf-8",
  ".wasm": "application/wasm", ".json": "application/json", ".css": "text/css; charset=utf-8",
  ".svg": "image/svg+xml", ".png": "image/png", ".woff2": "font/woff2", ".ttf": "font/ttf",
};

const usage = "Usage: node tools/wasm_frame_bench.mjs\n" +
  "  [--web-dir web] [--profiles A=/path/pkg-a,B=/path/pkg-b,C=/path/pkg-c]\n" +
  "  [--scenes active,plugin-view-split] [--size 1440x900] [--dpr 2] [--theme light]\n" +
  "  [--warmup 30] [--frames 200] [--probe-scenes a,b,c] [--out report.json]";

async function demoImages() {
  const source = await readFile(demoSource, "utf8");
  const blocks = [...source.matchAll(/const (?:(?:TOOL|STUDIO)_)?DEMO_IMAGES[^=]*=\s*\[([\s\S]*?)\];/g)];
  assert(blocks.length > 0, "DEMO_IMAGES not found in demo.rs");
  return blocks.flatMap(([, block]) => [...block.matchAll(/\("([0-9a-f]{64})",\s*\[(\d+),\s*(\d+)\]\)/g)])
    .map(([, hash, w, h]) => ({ hash, width: Number(w), height: Number(h) }));
}

function serveStatic(webRoot, pkgOverrides, missing) {
  const cache = new Map();
  return createServer(async (req, res) => {
    let path;
    try {
      path = decodeURIComponent(new URL(req.url, "http://bench").pathname);
    } catch {
      missing.push(`${req.method} ${req.url}`);
      res.writeHead(400).end();
      return;
    }
    if (path === "/v1/search") {
      res.writeHead(404).end();
      return;
    }
    let root = webRoot;
    let rel = path === "/" ? "index.html" : path.replace(/^\/+/, "");
    const activePkg = pkgOverrides.current;
    if (activePkg && (rel === "pkg" || rel.startsWith("pkg/"))) {
      root = activePkg;
      rel = rel.slice("pkg/".length);
    }
    const file = normalize(join(root, rel));
    if (file !== root && !file.startsWith(root + sep)) {
      missing.push(path);
      res.writeHead(403).end();
      return;
    }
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
      "cache-control": "no-store",
    });
    res.end(body);
  });
}

function installBenchEnvironment() {
  window.__vfInputMode = "desktop";
  const matchMedia = window.matchMedia.bind(window);
  window.matchMedia = query => {
    const media = matchMedia(query);
    const mode = { "(hover: hover)": "desktop", "(pointer: coarse)": "touch" }[query];
    if (mode) Object.defineProperty(media, "matches", { get: () => window.__vfInputMode === mode });
    return media;
  };
  const requestPaintFrame = window.requestAnimationFrame.bind(window);
  window.__vfAfterPaint = () => new Promise(resolve => requestPaintFrame(() => requestPaintFrame(resolve)));
  let holdAppFrames = false;
  let heldFrameId = 2 ** 31;
  window.requestAnimationFrame = callback => holdAppFrames ? ++heldFrameId : requestPaintFrame(callback);
  window.__vfHoldAppFrames = hold => { holdAppFrames = hold; };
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
      await window.__vfDemoImage(hash, await canvas.convertToBlob({ type: "image/png" }));
    }));
  }
}

async function setupSceneBenchInTab(scene, dark, width, height, warmup, images, loadImages) {
  const { WasmClient } = await import("/pkg/vf_web.js");
  const proto = WasmClient.prototype;
  if (!proto.__vfBenchWrapped) {
    const origRender = proto.render_frame_json;
    const origSetNow = proto.set_now_ms;
    window.__vfBenchClock = null;
    window.__vfBenchSample = null;
    proto.set_now_ms = function (nowMs) {
      const overridden = window.__vfBenchClock !== null ? window.__vfBenchClock : nowMs;
      return origSetNow.call(this, overridden);
    };
    proto.render_frame_json = function (...args) {
      const t0 = performance.now();
      const raw = origRender.apply(this, args);
      const t1 = performance.now();
      if (window.__vfBenchSample) {
        window.__vfBenchSample.renderJsonMs = t1 - t0;
        window.__vfBenchSample.jsonBytes = raw.length;
      }
      return raw;
    };
    proto.__vfBenchWrapped = true;
  }

  window.__vfHoldAppFrames(true);
  window.__vfBenchClock = 1000;
  const lang = scene === "cjk-mixed-prose" ? "zh-CN" : "en-US";
  document.documentElement.lang = lang;
  document.getElementById("vf-measure").lang = lang;
  window.__vfMeasureText?.(" ", 1, false, 100);
  window.__vfRenderFixture(scene, dark, width, height);
  await loadImages(window.__vfLastFrame, images);
  await document.fonts.ready;
  window.__vfBenchClock = 2000;
  window.__vfRenderNow();

  const initialFrame = window.__vfLastFrame;
  const commandCount = (initialFrame?.scene?.commands?.length ?? 0);
  const overlayCount = (initialFrame?.scene?.overlay?.length ?? 0);

  // Detect whether advancing the clock by 16 ms produces a content diff. If a scene is static,
  // alternate a 1 px scroll wheel event on the content canvas so each frame exercises full
  // layout, JSON serialization, and Canvas 2D repaint rather than hitting content_unchanged.
  window.__vfBenchClock = 2016;
  const probeFrame = window.__vfRenderNow();
  const clockInvalidates = !probeFrame?.content_unchanged;
  const canvas = document.getElementById("vf-layer-content");

  window.__vfBenchStep = (stepIndex) => {
    window.__vfBenchClock = 3000 + stepIndex * 16;
    if (!clockInvalidates && canvas) {
      const dy = (stepIndex % 2 === 0) ? 1 : -1;
      canvas.dispatchEvent(new WheelEvent("wheel", {
        clientX: Math.floor(width / 2),
        clientY: Math.floor(height / 2),
        deltaY: dy,
        deltaMode: 0,
        bubbles: true,
        cancelable: true,
      }));
    }
    const sample = { renderJsonMs: 0, jsonBytes: 0 };
    window.__vfBenchSample = sample;
    const t0 = performance.now();
    const frame = window.__vfRenderNow();
    const t1 = performance.now();
    window.__vfBenchSample = null;
    return {
      renderJsonMs: sample.renderJsonMs,
      totalFrameMs: t1 - t0,
      jsonBytes: sample.jsonBytes,
      contentUnchanged: Boolean(frame?.content_unchanged),
      hasDamageRect: Boolean(frame?.content_damage),
    };
  };

  for (let i = 0; i < warmup; i += 1) {
    window.__vfBenchStep(i);
  }

  return { scene, commandCount, overlayCount, clockInvalidates };
}

function runBenchBatchInTab(startStep, count) {
  const renderJsonSamples = new Array(count);
  const totalFrameSamples = new Array(count);
  let totalJsonBytes = 0;
  let unchangedCount = 0;
  let damageRectCount = 0;
  for (let i = 0; i < count; i += 1) {
    const s = window.__vfBenchStep(startStep + i);
    renderJsonSamples[i] = s.renderJsonMs;
    totalFrameSamples[i] = s.totalFrameMs;
    totalJsonBytes += s.jsonBytes;
    if (s.contentUnchanged) unchangedCount += 1;
    if (s.hasDamageRect) damageRectCount += 1;
  }
  return { renderJsonSamples, totalFrameSamples, totalJsonBytes, unchangedCount, damageRectCount };
}

function summarize(samples) {
  const sorted = [...samples].sort((a, b) => a - b);
  const n = sorted.length;
  const pct = p => {
    const idx = Math.min(n - 1, Math.max(0, Math.ceil((p / 100) * n) - 1));
    return sorted[idx];
  };
  const mean = sorted.reduce((acc, v) => acc + v, 0) / n;
  return {
    n,
    min: Number(sorted[0].toFixed(4)),
    p50: Number(pct(50).toFixed(4)),
    p95: Number(pct(95).toFixed(4)),
    p99: Number(pct(99).toFixed(4)),
    max: Number(sorted[n - 1].toFixed(4)),
    mean: Number(mean.toFixed(4)),
  };
}

function parseProfiles(value, webDir) {
  if (!value) {
    return [{ name: "default", pkgDir: join(webDir, "pkg") }];
  }
  return value.split(",").map(entry => {
    const eq = entry.indexOf("=");
    assert(eq > 0, `Invalid --profiles entry ${entry}, expected NAME=DIR`);
    return { name: entry.slice(0, eq).trim(), pkgDir: resolve(entry.slice(eq + 1).trim()) };
  });
}

async function main() {
  const { values } = parseArgs({ options: {
    "web-dir": { type: "string" },
    profiles: { type: "string" },
    scenes: { type: "string" },
    "probe-scenes": { type: "string" },
    size: { type: "string" },
    dpr: { type: "string" },
    theme: { type: "string" },
    warmup: { type: "string" },
    frames: { type: "string" },
    out: { type: "string" },
  } });

  const webDir = resolve(values["web-dir"] ?? join(repo, "web"));
  const profiles = parseProfiles(values.profiles, webDir);
  const [width, height] = (values.size ?? "1440x900").split("x").map(Number);
  assert(Number.isInteger(width) && Number.isInteger(height) && width > 0 && height > 0, usage);
  const dpr = Number(values.dpr ?? 2);
  const theme = values.theme ?? "light";
  assert(theme === "light" || theme === "dark", "--theme must be light or dark");
  const warmup = Number(values.warmup ?? 30);
  const frames = Number(values.frames ?? 200);
  const scenes = (values["probe-scenes"] ?? values.scenes ?? "active,plugin-view-split")
    .split(",").map(s => s.trim()).filter(Boolean);
  assert(scenes.length > 0, "At least one scene is required");

  await Promise.all(["boot.js", "index.html"].map(p => readFile(join(webDir, p))));
  for (const profile of profiles) {
    await Promise.all(["vf_web.js", "vf_web_bg.wasm"].map(p => readFile(join(profile.pkgDir, p))));
  }

  const images = await demoImages();
  const imagesJson = JSON.stringify(images);
  const chromeBin = await findChrome();
  const missing = [];
  const pkgOverrides = { current: profiles[0].pkgDir };
  const server = serveStatic(webDir, pkgOverrides, missing);

  let profileDir = null;
  let chrome = null;
  let cdp = null;
  const results = {};

  try {
    server.listen(0, "127.0.0.1");
    await once(server, "listening");
    const origin = `http://127.0.0.1:${server.address().port}`;
    profileDir = await mkdtemp(join(tmpdir(), "vf-frame-bench-chrome-"));
    chrome = launchChrome(chromeBin, profileDir, `${width},${height}`);
    const port = await chromePort(chrome);
    const version = await (await fetch(`http://127.0.0.1:${port}/json/version`)).json();
    cdp = await connectCdp(version.webSocketDebuggerUrl, () => {});

    for (const profile of profiles) {
      pkgOverrides.current = profile.pkgDir;
      let browserContextId = null;
      let targetId = null;
      try {
        ({ browserContextId } = await cdp.send("Target.createBrowserContext"));
        ({ targetId } = await cdp.send("Target.createTarget", { url: "about:blank", browserContextId }));
        const { sessionId } = await cdp.send("Target.attachToTarget", { targetId, flatten: true });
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
        await send("Emulation.setDeviceMetricsOverride", {
          width, height, deviceScaleFactor: dpr, mobile: false,
        });
        await send("Emulation.setEmulatedMedia", {
          features: [{ name: "prefers-color-scheme", value: theme }],
        });
        await send("Page.addScriptToEvaluateOnNewDocument", {
          source: `(${installBenchEnvironment.toString()})();`,
        });
        await send("Page.navigate", { url: `${origin}/?demo=active&theme=${theme}` });
        await until(
          `${profile.name}: fixture did not boot. Build the Web package with --features visual-fixture`,
          () => evaluate("typeof window.__vfRenderFixture === 'function'").catch(() => false),
          15_000,
        );

        const profileResult = {};
        const batchSize = 20;
        for (const scene of scenes) {
          const meta = await evaluate(
            `(${setupSceneBenchInTab.toString()})(${JSON.stringify(scene)}, ${theme === "dark"}, ${width}, ${height}, ${warmup}, ${imagesJson}, ${loadDemoBitmaps.toString()})`,
          );
          const renderJsonSamples = [];
          const totalFrameSamples = [];
          let totalJsonBytes = 0;
          let unchangedCount = 0;
          let damageRectCount = 0;
          for (let offset = 0; offset < frames; offset += batchSize) {
            const count = Math.min(batchSize, frames - offset);
            const batch = await evaluate(
              `(${runBenchBatchInTab.toString()})(${warmup + offset}, ${count})`,
            );
            renderJsonSamples.push(...batch.renderJsonSamples);
            totalFrameSamples.push(...batch.totalFrameSamples);
            totalJsonBytes += batch.totalJsonBytes;
            unchangedCount += batch.unchangedCount;
            damageRectCount += batch.damageRectCount;
          }
          await evaluate("window.__vfBenchClock = null;");
          profileResult[scene] = {
            commandCount: meta.commandCount,
            overlayCount: meta.overlayCount,
            clockInvalidates: meta.clockInvalidates,
            avgJsonBytes: Math.round(totalJsonBytes / frames),
            unchangedCount,
            damageRectCount,
            render_frame_json: summarize(renderJsonSamples),
            full_frame: summarize(totalFrameSamples),
          };
        }
        results[profile.name] = profileResult;
      } finally {
        if (targetId) await cdp.send("Target.closeTarget", { targetId }).catch(() => {});
        if (browserContextId) await cdp.send("Target.disposeBrowserContext", { browserContextId }).catch(() => {});
      }
    }
  } finally {
    await closeChrome(chrome, cdp);
    server.close();
    if (profileDir) await rm(profileDir, { recursive: true, force: true }).catch(() => {});
  }

  // Compute relative deltas against the first profile (baseline).
  const baseName = profiles[0].name;
  const comparisons = {};
  for (const profile of profiles.slice(1)) {
    comparisons[profile.name] = {};
    for (const scene of scenes) {
      const baseScene = results[baseName][scene];
      const curScene = results[profile.name][scene];
      const diffMetric = (a, b) => {
        const deltaMs = Number((b - a).toFixed(4));
        const pct = a > 0 ? Number((((b - a) / a) * 100).toFixed(2)) : 0;
        return { delta_ms: deltaMs, delta_pct: pct };
      };
      comparisons[profile.name][scene] = {
        render_frame_json: {
          p50: diffMetric(baseScene.render_frame_json.p50, curScene.render_frame_json.p50),
          p95: diffMetric(baseScene.render_frame_json.p95, curScene.render_frame_json.p95),
          p99: diffMetric(baseScene.render_frame_json.p99, curScene.render_frame_json.p99),
          mean: diffMetric(baseScene.render_frame_json.mean, curScene.render_frame_json.mean),
        },
        full_frame: {
          p50: diffMetric(baseScene.full_frame.p50, curScene.full_frame.p50),
          p95: diffMetric(baseScene.full_frame.p95, curScene.full_frame.p95),
          p99: diffMetric(baseScene.full_frame.p99, curScene.full_frame.p99),
          mean: diffMetric(baseScene.full_frame.mean, curScene.full_frame.mean),
        },
      };
    }
  }

  const output = {
    config: { width, height, dpr, theme, warmup, frames, scenes, baseline: baseName },
    missingAssets: missing,
    profiles: results,
    vsBaseline: comparisons,
  };

  if (values.out) {
    await writeFile(resolve(values.out), JSON.stringify(output, null, 2) + "\n");
  }
  console.log(JSON.stringify(output, null, 2));
}

main().catch(err => {
  console.error(err);
  process.exitCode = 1;
});
