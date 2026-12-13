#!/usr/bin/env node
import assert from "node:assert/strict";
import { execFile, spawn } from "node:child_process";
import { once } from "node:events";
import { access, mkdtemp, mkdir, readFile, rm, writeFile } from "node:fs/promises";
import { createServer } from "node:http";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { setTimeout as delay } from "node:timers/promises";
import { parseArgs, promisify } from "node:util";

const replayDeltas = ["Review", " is ready", " today."];
const streamGlassDeltas = 240;

export async function fixtureOptions(script, sceneViewports, webFixtures = false) {
  const fixtureFlags = ["viewport", "dpr", "theme", "clock-ms", "spinner-phase", "stream-frame"];
  if (webFixtures) fixtureFlags.push("font-scale", "text-run-sample");
  const { values } = parseArgs({ options: Object.fromEntries(
    ["harness-bin", "web-dir", "screenshots-dir", "scene", ...fixtureFlags]
      .map(flag => [flag, { type: "string" }]),
  ) });
  assert(values["harness-bin"],
    `Usage: node ${script} --harness-bin PATH [--web-dir PATH] [--screenshots-dir DIR]\n` +
    `  [--scene ${Object.keys(sceneViewports).join("|")} --viewport WIDTHxHEIGHT --dpr NUMBER --theme light|dark\n` +
    "   --clock-ms MS --spinner-phase DEGREES --stream-frame 1|2|3]" +
    (webFixtures ? "\n  [--font-scale 1.0..1.5] [--text-run-sample PATH]" : ""));
  const options = {
    harnessBin: resolve(values["harness-bin"]),
    webDir: values["web-dir"] === undefined ? null : resolve(values["web-dir"]),
    screenshotsDir: values["screenshots-dir"],
    replay: null,
  };
  const scene = values.scene;
  if (scene === undefined) {
    assert(!fixtureFlags.some(flag => values[flag] !== undefined),
      "Replay options require --scene");
  } else {
    assert(Object.hasOwn(sceneViewports, scene), `Unknown scene ${scene}`);
    assert(options.screenshotsDir, "--scene requires --screenshots-dir");
    const viewport = values.viewport ?? sceneViewports[scene];
    const size = /^([1-9]\d{0,3})x([1-9]\d{0,3})$/.exec(viewport);
    assert(size, "--viewport must be WIDTHxHEIGHT in CSS pixels (1 to 9999)");
    const [width, height] = size.slice(1).map(Number);
    const dpr = Number(values.dpr ?? 2);
    assert(Number.isFinite(dpr) && dpr > 0 && dpr <= 4, "--dpr must be greater than 0 and at most 4");
    const theme = values.theme ?? "light";
    assert(["light", "dark"].includes(theme), "--theme must be light or dark");
    const clockMs = Number(values["clock-ms"] ?? 1000);
    assert(Number.isSafeInteger(clockMs) && clockMs >= 0, "--clock-ms must be a nonnegative integer");
    const spinnerPhase = Number(values["spinner-phase"] ?? 90);
    assert(Number.isFinite(spinnerPhase) && spinnerPhase >= 0 && spinnerPhase < 360,
      "--spinner-phase must be in [0, 360)");
    assert(scene === "stream" || values["stream-frame"] === undefined, "--stream-frame requires --scene stream");
    const streamFrame = Number(values["stream-frame"] ?? 2);
    assert(Number.isInteger(streamFrame) && streamFrame >= 1 && streamFrame <= replayDeltas.length,
      "--stream-frame must be 1, 2, or 3");
    options.replay = { scene, width, height, dpr, theme, clockMs, spinnerPhase, streamFrame };
    if (webFixtures) {
      const fontScale = Number(values["font-scale"] ?? 1);
      assert(fontScale >= 1 && fontScale <= 1.5, "--font-scale must be between 1 and 1.5");
      const sample = values["text-run-sample"];
      assert((scene === "rich-text") === Boolean(sample), "Use --text-run-sample with --scene rich-text");
      Object.assign(options.replay, {
        fontScale, verifyDefaultScale: values["font-scale"] !== undefined && fontScale === 1,
        textRunSample: sample,
      });
    }
  }
  if (options.webDir !== null) {
    await Promise.all(["boot.js", "pkg/vf_web.js", "pkg/vf_web_bg.wasm"]
      .map(path => access(join(options.webDir, path))));
  }
  return options;
}

function installFixtureClock(clockMs, spinnerPhase) {
  if (window !== window.top) return;
  let now = clockMs;
  performance.now = () => now;
  const animationFrame = window.requestAnimationFrame.bind(window);
  window.requestAnimationFrame = callback => animationFrame(() => callback(now));
  const wallTimeOrigin = Date.UTC(2025, 0, 1);
  const wallNow = () => wallTimeOrigin + now;
  globalThis.Date = new Proxy(Date, {
    apply: target => new target(wallNow()).toString(),
    construct: (target, args, newTarget) => Reflect.construct(target, args.length ? args : [wallNow()], newTarget),
    get: (target, key, receiver) => key === "now" ? wallNow : Reflect.get(target, key, receiver),
  });
  globalThis.advanceFixtureClock = (ms) => {
    now += ms;
    window.dispatchEvent(new Event("resize"));
  };
  const parse = JSON.parse;
  JSON.parse = function (...args) {
    const value = parse.apply(this, args);
    for (const command of value?.scene?.commands ?? []) {
      if (command.op === "spinner") command.phase_deg = spinnerPhase;
    }
    return value;
  };
}

export async function pressKey(cdp, key, windowsVirtualKeyCode) {
  const event = { key, code: key, windowsVirtualKeyCode };
  await cdp.send("Input.dispatchKeyEvent", { type: "rawKeyDown", ...event });
  await cdp.send("Input.dispatchKeyEvent", { type: "keyUp", ...event });
}

// Presses Mod+Alt+key. Mod is Meta on macOS and Control elsewhere.
async function pressChord(cdp, key, windowsVirtualKeyCode) {
  const mac = (await cdp.send("Runtime.evaluate", {
    expression: 'navigator.platform.includes("Mac")', returnByValue: true,
  })).result.value;
  const event = { key, code: `Key${key.toUpperCase()}`, modifiers: mac ? 5 : 3, windowsVirtualKeyCode };
  await cdp.send("Input.dispatchKeyEvent", { type: "rawKeyDown", ...event });
  await cdp.send("Input.dispatchKeyEvent", { type: "keyUp", ...event });
}

export async function configureReplay(cdp, { width, height, dpr, theme, clockMs, spinnerPhase }) {
  await cdp.send("Emulation.setDeviceMetricsOverride", { width, height, deviceScaleFactor: dpr, mobile: false });
  await cdp.send("Emulation.setEmulatedMedia", {
    features: [{ name: "prefers-color-scheme", value: theme }],
  });
  await cdp.send("Page.addScriptToEvaluateOnNewDocument", {
    source: `(${installFixtureClock.toString()})(${clockMs}, ${spinnerPhase});`,
  });
}

export function writeReplayFrame(writeDelta, frame) {
  for (const [index, content] of replayDeltas.slice(0, frame).entries()) {
    writeDelta(index === 0 ? { role: "assistant", content } : { content });
  }
  // Keep the response open through capture so the UI stays in the selected streaming state.
}

export function replayFrameText(frame) {
  return replayDeltas.slice(0, frame).join("");
}

export async function capture(cdp, directory, scene, replay) {
  if (!directory) return;
  await mkdir(directory, { recursive: true });
  if (replay) {
    // Let font measurement and its corrective frame paint before sampling the canvas.
    const painted = await cdp.send("Runtime.evaluate", {
      expression: `(async () => {
        await document.fonts.ready;
        await new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve)));
        return {
          width: innerWidth, height: innerHeight, dpr: devicePixelRatio,
          theme: matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light",
        };
      })()`,
      awaitPromise: true,
      returnByValue: true,
    });
    assert(painted.result.value, "The scene did not paint");
    const { dpr, ...viewport } = painted.result.value;
    assert(Math.abs(dpr - replay.dpr) < 0.00001, "Browser device pixel ratio");
    const { width, height, theme } = replay;
    assert.deepEqual(viewport, { width, height, theme }, "Browser replay settings");
  }
  const { data } = await cdp.send("Page.captureScreenshot", { format: "png" });
  const png = Buffer.from(data, "base64");
  if (replay) {
    assert.equal(png.readUInt32BE(16), Math.round(replay.width * replay.dpr), "Screenshot width");
    assert.equal(png.readUInt32BE(20), Math.round(replay.height * replay.dpr), "Screenshot height");
  }
  await writeFile(join(directory, `${scene}.png`), png);
  return png;
}

const sampleIcons = [
  "sidebar", "inspector", "plus", "compose", "chev_down", "chev_right", "chev_left",
  "branch", "fork", "check", "check_circle", "x", "shield", "shield_check", "lifebuoy", "plugins",
  "arrow_down", "stop", "terminal", "file", "file_plus", "pencil", "eye", "undo", "copy", "more",
  "spark", "chip", "logout", "warning", "clock", "sliders", "image", "user", "globe", "box", "pause",
];

// Edge, hairline and shadow values of the glass tiers. The tints come from the theme tokens.
const sampleGlass = {
  light: {
    edge: ["rgba(255, 255, 255, 0.95)", "rgba(255, 255, 255, 0.30)"], hair: "rgba(21, 26, 31, 0.10)",
    regular: [[0.5, 1, "rgba(13, 23, 32, 0.10)"], [4, 14, "rgba(13, 23, 32, 0.09)"]],
    thick: [[1, 2, "rgba(13, 23, 32, 0.10)"], [14, 40, "rgba(13, 23, 32, 0.17)"]],
  },
  dark: {
    edge: ["rgba(255, 255, 255, 0.22)", "rgba(255, 255, 255, 0.05)"], hair: "rgba(0, 0, 0, 0.40)",
    regular: [[0.5, 1, "rgba(0, 0, 0, 0.40)"], [6, 18, "rgba(0, 0, 0, 0.34)"]],
    thick: [[1, 2, "rgba(0, 0, 0, 0.40)"], [16, 44, "rgba(0, 0, 0, 0.50)"]],
  },
};

const pathNumber = value => `${Math.round(value * 100) / 100}`;

function arcPath(cx, cy, r, startDeg, sweepDeg) {
  const point = deg => [cx + r * Math.cos(deg * Math.PI / 180), cy + r * Math.sin(deg * Math.PI / 180)]
    .map(pathNumber).join(" ");
  const halves = Math.abs(sweepDeg) >= 360 ? 2 : 1;
  const step = sweepDeg / halves;
  let d = `M${point(startDeg)}`;
  for (let half = 1; half <= halves; half += 1) {
    d += `A${r} ${r} 0 ${Math.abs(step) > 180 ? 1 : 0} ${step >= 0 ? 1 : 0} ${point(startDeg + step * half)}`;
  }
  return d;
}

// Draw commands for the primitives scene and the points the browser probes in it, in CSS pixels.
function primitiveSample(tokens, theme) {
  const color = name => tokens[name].hex;
  const glass = sampleGlass[theme];
  const commands = [];
  const rect = (x, y, w, h) => ({ x, y, w, h });
  const text = (x, y, value, tone, size = 12, weight = 500) => commands.push({
    op: "text", x, y, text: value, color: color(tone), size, line_height: size + 6, mono: false, weight,
    italic: false, max_width: null,
  });
  commands.push({ op: "fill_rect", rect: rect(0, 0, 1200, 757), color: color("canvas"), radius: 0 });
  text(32, 24, "Drawing primitives", "ink", 15, 600);

  // Stripes vary only along x, so a pixel keeps its backdrop at every height.
  const band = rect(32, 72, 728, 284);
  text(32, 50, "Glass edge and outer shadow over a striped backdrop", "ink-3");
  commands.push({ op: "fill_rect", rect: band, color: color("paper"), radius: 16 });
  commands.push({ op: "push_clip", rect: band });
  const stripes = ["accent", "ok", "warn", "err", "deny"];
  for (let x = band.x, i = 0; x < band.x + band.w; x += 32, i += 1) {
    commands.push({ op: "fill_rect", rect: rect(x, band.y, 16, band.h), color: color(stripes[i % 5]), radius: 0 });
  }
  const panels = [["Thin", "glass-thin", []], ["Regular", "glass-regular", glass.regular],
    ["Thick", "glass-thick", glass.thick]].map(([name, tint, shadows], i) => {
    const shape = rect(64 + i * 224, 112, 192, 128);
    for (const [offsetY, blur, shade] of shadows) {
      commands.push({ op: "shadow", rect: shape, radius: 16, offset_y: offsetY, blur, color: shade });
    }
    commands.push({ op: "fill_rect", rect: shape, color: color(tint), radius: 16 });
    commands.push({ op: "stroke_rect", rect: rect(shape.x - 0.25, shape.y - 0.25, shape.w + 0.5, shape.h + 0.5),
      color: glass.hair, width: 0.5, radius: 16.25, dashed: false });
    commands.push({ op: "gradient_stroke", rect: shape, radius: 16, top: glass.edge[0], bottom: glass.edge[1] });
    text(shape.x + 16, shape.y + 14, name, "ink", 13);
    text(shape.x + 16, shape.y + 34, shadows.length ? "two shadow layers" : "no shadow", "ink-2", 12, 400);
    return { name, shape, shadowed: shadows.length > 0 };
  });
  commands.push({ op: "pop_clip" });

  const paths = rect(800, 72, 368, 284);
  text(paths.x, 50, "Paths", "ink-3");
  commands.push({ op: "fill_rect", rect: paths, color: color("paper"), radius: 16 });
  const rings = [[0.72, "accent"], [0.93, "err"]].map(([share, tone], i) => {
    const [cx, cy, r] = [paths.x + 64 + i * 96, paths.y + 72, 24];
    commands.push({ op: "path", d: arcPath(cx, cy, r, 0, 360), color: color("sep-strong"), stroke: 4 });
    commands.push({ op: "path", d: arcPath(cx, cy, r, -90, share * 360), color: color(tone), stroke: 4 });
    text(cx - 14, cy + 36, `${Math.round(share * 100)}%`, "ink-2", 12, 400);
    return { cx, cy, r, tone };
  });
  // A tree rail: one lane down, a fork curving into a second lane.
  const [lane, fork, top] = [paths.x + 48, paths.x + 112, paths.y + 160];
  commands.push({ op: "path", d: `M${lane} ${top}L${lane} ${top + 96}`, color: color("sep-strong"), stroke: 1.5 });
  commands.push({ op: "path", d: `M${lane} ${top + 24}C${lane} ${top + 48} ${fork} ${top + 32} ${fork} ${top + 60}L${fork} ${top + 96}`,
    color: color("accent"), stroke: 1.5 });
  for (const [x, y, tone] of [[lane, top, "ink-3"], [lane, top + 24, "ink-3"], [lane, top + 96, "ink-3"],
    [fork, top + 60, "accent"], [fork, top + 96, "accent"]]) {
    commands.push({ op: "path", d: arcPath(x, y, 4, 0, 360) + "Z", color: color(tone), stroke: null });
  }
  text(fork + 24, top + 52, "fork", "ink-2", 12, 400);
  text(lane + 24, top + 88, "main", "ink-2", 12, 400);

  const grid = rect(32, 400, 1136, 248);
  text(32, 378, "Icons, 16 px grid, 1.5 px stroke", "ink-3");
  commands.push({ op: "fill_rect", rect: grid, color: color("paper"), radius: 16 });
  const cells = sampleIcons.map((id, i) => {
    const cell = rect(grid.x + 36 + (i % 19) * 56, grid.y + 28 + Math.floor(i / 19) * 48, 18, 18);
    commands.push({ op: "icon", id, rect: cell, color: color("ink-2"), stroke: 1.5 });
    return { id, cell };
  });
  const toneRow = grid.y + 196;
  [["check_circle", "ok"], ["warning", "warn"], ["x", "err"], ["shield_check", "deny"], ["spark", "accent-ink"]]
    .forEach(([id, tone], i) => {
      commands.push({ op: "icon", id, rect: rect(grid.x + 36 + i * 56, toneRow, 16, 16), color: color(tone), stroke: 1.5 });
    });
  [13, 14, 16, 20, 24].forEach((size, i) => {
    commands.push({ op: "icon", id: "branch", rect: rect(grid.x + 372 + i * 56, toneRow + 8 - size / 2, size, size),
      color: color("ink"), stroke: 1.5 });
  });
  return { commands, probes: { panels, rings, cells, paper: color("paper"), colors: { accent: color("accent"), err: color("err") } } };
}

function showPrimitiveSample(commands) {
  if (window !== window.top) return;
  const parse = JSON.parse;
  JSON.parse = function (...args) {
    const value = parse.apply(this, args);
    if (value?.scene?.commands) {
      Object.assign(value.scene, { commands, hit_regions: [], dom_anchors: [] });
      Object.assign(value, { intents: [], next_timer_ms: null });
    }
    return value;
  };
}

function glassSample(tokens, width, height) {
  const rect = (x, y, w, h) => ({ x, y, w, h });
  const color = name => tokens[name].hex;
  const commands = [];
  const fill = (rect, tone, radius = 0) => commands.push({
    op: "fill_rect", rect, color: color(tone), radius,
  });
  const label = (text, x, y, size = 13, weight = 500, tone = "ink") => commands.push({
    op: "text", text, x, y, size, weight, color: color(tone),
    line_height: size + 6, mono: false, italic: false, max_width: null,
  });
  const glass = (rect, radius, tier = "regular") => commands.push({ op: "glass", rect, radius, tier, backdrop: "" });
  const icon = (id, x, y) => commands.push({
    op: "icon", id, rect: rect(x, y, 16, 16), color: color("ink"), stroke: 1.5,
  });
  const dock = rect((width - 752) / 2, height - 122, 752, 98);
  fill(rect(0, 0, width, height), "canvas");
  fill(rect(0, 0, 206, height), "well");
  fill(rect(18, 21, 174, 43), "bubble", 12);
  fill(rect(width - 260, 24, 210, 32), "bubble", 10);
  fill(rect(width - 196, 22, 38, 36), "diff-add", 8);
  label("Sessions", 24, 92, 13, 600);
  label("Release review", 24, 124, 13);
  fill(rect(240, 90, 700, 124), "paper", 16);
  label("Release review", 264, 113, 19, 600);
  label("Run the final checks and share the results.", 264, 150, 14, 400);
  fill(rect(240, 244, 700, 165), "card", 16);
  label("Verification", 264, 265, 14, 600);
  fill(rect(264, 307, 652, 32), "diff-add", 8);
  label("Browser checks passed", 280, 314, 13, 500, "diff-add-ink");
  fill(rect(264, 345, 652, 32), "diff-del", 8);
  label("Remove the temporary cache after the run", 280, 352, 13, 500, "diff-del-ink");
  fill(rect(dock.x - 6, dock.y + 40, dock.w + 12, 80), "well", 16);
  for (let i = 0; i < 8; i += 1) {
    fill(rect(dock.x + 16 + i * 92, dock.y + 42, 46, 36), i % 2 ? "diff-add" : "diff-del", 4);
  }
  glass(rect(20, 20, 305, 36), 18);
  icon("sidebar", 34, 30);
  label("Release review", 62, 28, 13, 600);
  icon("chev_down", 292, 30);
  glass(rect(width - 226, 20, 206, 36), 18);
  icon("shield", width - 212, 30);
  label("Ask", width - 185, 28, 13, 600);
  icon("inspector", width - 83, 30);
  icon("more", width - 50, 30);
  glass(dock, 24);
  label("Ask, or type / for commands", dock.x + 20, dock.y + 15, 14, 400);
  icon("plus", dock.x + 20, dock.y + 64);
  label("Default model", dock.x + 52, dock.y + 61, 13, 500);
  fill(rect(dock.x + dock.w - 84, dock.y + 54, 64, 32), "accent", 16);
  label("Send", dock.x + dock.w - 69, dock.y + 61, 13, 600, "on-accent");
  return { commands, alternate: color("paper") };
}

function installGlassSample({ commands, alternate }) {
  if (window !== window.top) return;
  const sample = globalThis.glassSample = { changeBackdrop: false };
  let painted = 0;
  let flip = false;
  let finish;
  let passes = [];
  const parse = JSON.parse;
  JSON.parse = function (...args) {
    const frame = parse.apply(this, args);
    if (frame?.scene?.commands) {
      let view = [...commands];
      if (sample.changeBackdrop && (flip = !flip)) view[0] = { ...view[0], color: alternate };
      // The scene keys each surface by its backdrop. Every surface here sees the first fill.
      view = view.map(cmd => cmd.op === "glass" ? { ...cmd, backdrop: view[0].color } : cmd);
      Object.assign(frame.scene, { commands: view, hit_regions: [], dom_anchors: [] });
      Object.assign(frame, { intents: [], next_timer_ms: null });
      painted += 1;
      passes = [];
    }
    return frame;
  };
  const drawImage = CanvasRenderingContext2D.prototype.drawImage;
  CanvasRenderingContext2D.prototype.drawImage = function (source, ...args) {
    if (source.id === "vf-stage") passes.push("sample");
    else if (this.canvas.id === "vf-stage") passes.push("overlay");
    return drawImage.call(this, source, ...args);
  };
  const realNow = Performance.prototype.now.bind(performance);
  const animationFrame = window.requestAnimationFrame.bind(window);
  window.requestAnimationFrame = callback => animationFrame(time => {
    const initialFrame = painted;
    const start = realNow();
    callback(time);
    if (painted !== initialFrame && finish) {
      const resolve = finish;
      finish = null;
      resolve({ ms: realNow() - start, time: document.timeline.currentTime, passes });
    }
  });
  sample.paint = () => new Promise(resolve => {
    finish = resolve;
    window.dispatchEvent(new Event("resize"));
  });
}

function installImageSample() {
  if (window !== window.top) return;
  const sample = globalThis.imageSample = {
    commands: null, switchTo: null, created: [], closed: [], failed: 0, holdNext: false, resume: null,
  };
  const parse = JSON.parse;
  JSON.parse = function (...args) {
    const frame = parse.apply(this, args);
    if (!frame?.scene?.commands || !sample.commands) return frame;
    Object.assign(frame.scene, { commands: sample.commands, hit_regions: [], dom_anchors: [] });
    frame.next_timer_ms = null;
    if (sample.switchTo) {
      const { session, branch } = sample.switchTo;
      frame.intents = [{ kind: "checkout_branch", session_uid: session, branch_id: branch }];
      sample.commands = sample.switchTo = null;
    }
    return frame;
  };
  const ids = new WeakMap();
  const create = globalThis.createImageBitmap.bind(globalThis);
  globalThis.createImageBitmap = async (...args) => {
    try {
      const bitmap = await create(...args);
      ids.set(bitmap, sample.created.length);
      sample.created.push({ width: bitmap.width, height: bitmap.height });
      if (sample.holdNext) {
        sample.holdNext = false;
        await new Promise(resolve => { sample.resume = resolve; });
      }
      return bitmap;
    } catch (error) {
      sample.failed += 1;
      throw error;
    }
  };
  const close = ImageBitmap.prototype.close;
  ImageBitmap.prototype.close = function () {
    if (ids.has(this)) sample.closed.push(ids.get(this));
    close.call(this);
  };
}

async function uploadImageFixtures() {
  async function upload(blob) {
    const res = await fetch("/blob", { method: "POST", body: blob });
    if (!res.ok) throw new Error(`Fixture upload: HTTP ${res.status}`);
    return (await res.json()).hash;
  }
  function png(width, height, paint) {
    const image = document.createElement("canvas");
    image.width = width;
    image.height = height;
    paint(image.getContext("2d"));
    return new Promise(resolve => image.toBlob(resolve, "image/png"));
  }
  const landscape = await png(900, 450, ctx => {
    ctx.fillStyle = "#AECEDB";
    ctx.fillRect(0, 0, 900, 450);
    ctx.fillStyle = "#F5DB99";
    ctx.beginPath();
    ctx.arc(695, 124, 55, 0, Math.PI * 2);
    ctx.fill();
    ctx.fillStyle = "#536E8B";
    ctx.beginPath();
    ctx.moveTo(0, 320);
    ctx.lineTo(283, 105);
    ctx.lineTo(620, 330);
    ctx.lineTo(900, 224);
    ctx.lineTo(900, 450);
    ctx.lineTo(0, 450);
    ctx.fill();
    ctx.fillStyle = "#376E77";
    ctx.fillRect(0, 330, 900, 120);
  });
  const good = await upload(landscape);
  const broken = await upload(new Blob(["Broken PNG"], { type: "image/png" }));
  const unsafe = await upload(new Blob(["<svg/>"], { type: "image/svg+xml" }));
  const fixtures = [];
  for (let i = 0; i < 18; i += 1) {
    const blob = await png(24, 16, ctx => {
      ctx.fillStyle = `rgb(${i * 12} 130 160)`;
      ctx.fillRect(0, 0, 24, 16);
    });
    fixtures.push(await upload(blob));
  }
  return { good, broken, unsafe, fixtures };
}

function imageSampleCommands(theme, width, height, { good, broken }) {
  const rect = (x, y, w, h) => ({ x, y, w, h });
  const fill = (rect, token, radius) => ({ op: "fill_rect", rect, color: theme[token].hex, radius });
  const text = (x, y, text, size, weight, token) => ({
    op: "text", x, y, text, size, weight, line_height: size + 6, color: theme[token].hex,
    mono: false, italic: false, max_width: null,
  });
  return [
    fill(rect(0, 0, width, height), "canvas", 0),
    text(32, 25, "Attachments", 19, 600, "ink"),
    fill(rect(32, 68, 576, 196), "paper", 16),
    { op: "image", hash: good, rect: rect(52, 88, 256, 128) },
    { op: "image", hash: broken, rect: rect(332, 88, 256, 128) },
    text(52, 228, "landscape.png", 13, 600, "ink"),
    text(332, 228, "damaged.png", 13, 600, "ink"),
  ];
}

function readCanvasPixels(points) {
  const canvas = document.getElementById("vf-stage");
  const ctx = canvas.getContext("2d");
  const { width, height, data } = ctx.getImageData(0, 0, canvas.width, canvas.height);
  return points.map(({ x, y, w = 1, h = 1 }) => {
    const pixels = [];
    for (let py = Math.round(y * devicePixelRatio); py < Math.round((y + h) * devicePixelRatio); py += 1) {
      for (let px = Math.round(x * devicePixelRatio); px < Math.round((x + w) * devicePixelRatio); px += 1) {
        if (px < 0 || py < 0 || px >= width || py >= height) continue;
        const at = (py * width + px) * 4;
        pixels.push([data[at], data[at + 1], data[at + 2]]);
      }
    }
    return pixels;
  });
}

const hexRgb = hex => [1, 3, 5].map(at => parseInt(hex.slice(at, at + 2), 16));
const channelGap = (a, b) => Math.max(...a.map((value, i) => Math.abs(value - b[i])));
const luma = ([r, g, b]) => 0.2126 * r + 0.7152 * g + 0.0722 * b;

async function checkTextRunSample(readPixels, commands) {
  const runs = commands.filter(command => command.op === "text_run");
  assert(runs.some(run => run.text === "storage index" && run.weight === 600), "Missing bold run");
  const code = runs.find(run => run.text === "verify --all" && run.mono && run.background);
  const keyword = runs.find(run => run.text === "let " && run.mono);
  assert(code && keyword, "Missing inline code or syntax run");
  const { rect, color } = code.background;
  const [backdrop, ink] = await readPixels([
    { x: rect.x + 1, y: rect.y + rect.h / 2 },
    { x: keyword.x, y: keyword.baseline - keyword.size, w: 2 * keyword.size, h: keyword.size + 2 },
  ]);
  assert(backdrop.some(pixel => channelGap(pixel, hexRgb(color)) <= 2), "Inline code did not paint its backdrop");
  assert(ink.some(pixel => channelGap(pixel, hexRgb(keyword.color)) < 40), "Syntax keyword did not paint in its color");
}

// Checks the painted canvas: no shadow inside a translucent shape, a shadow below it, a lighter
// top edge, rings in their tone, and every icon inside its own 16 px cell.
async function checkPrimitiveSample(read, { panels, rings, cells, paper, colors }) {
  const at = (x, y) => ({ x, y });
  const points = [];
  for (const { shape } of panels) {
    const x = shape.x + 24;
    points.push(at(x, shape.y + shape.h * 0.75), at(x, shape.y + shape.h - 3), at(x, shape.y + shape.h + 6),
      at(x, shape.y + shape.h + 100), at(shape.x + shape.w / 2, shape.y), at(shape.x + shape.w / 2, shape.y + shape.h - 0.5));
  }
  for (const { cx, cy, r } of rings) points.push(at(cx, cy - r));
  for (const { cell } of cells) {
    points.push({ x: cell.x - 1, y: cell.y - 1, w: cell.w + 2, h: cell.h + 2 });
    points.push({ x: cell.x - 6, y: cell.y - 6, w: cell.w + 12, h: 4 }, { x: cell.x - 6, y: cell.y + cell.h + 2, w: cell.w + 12, h: 4 },
      { x: cell.x - 6, y: cell.y - 2, w: 4, h: cell.h + 4 }, { x: cell.x + cell.w + 2, y: cell.y - 2, w: 4, h: cell.h + 4 });
  }
  const pixels = await read(points);
  const single = () => pixels.shift()[0];
  for (const { name, shadowed } of panels) {
    const [inside, insideEdge, near, far, topEdge, bottomEdge] = [single(), single(), single(), single(), single(), single()];
    assert(channelGap(inside, insideEdge) <= 1, `${name} shadow leaks into the shape: ${inside} ${insideEdge}`);
    if (shadowed) assert(luma(near) < luma(far) - 1, `${name} must cast a shadow below it: ${near} ${far}`);
    else assert(channelGap(near, far) <= 1, `${name} must not cast a shadow: ${near} ${far}`);
    assert(luma(topEdge) > luma(bottomEdge) + 4, `${name} edge must fade from top to bottom: ${topEdge} ${bottomEdge}`);
  }
  for (const { tone } of rings) {
    const ring = single();
    assert(channelGap(ring, hexRgb(colors[tone])) <= 48, `The ${tone} ring starts at the top: ${ring}`);
  }
  const ground = hexRgb(paper);
  for (const { id } of cells) {
    const inked = pixels.shift().filter(pixel => channelGap(pixel, ground) > 24).length;
    assert(inked > 8, `Icon ${id} draws nothing`);
    const stray = pixels.splice(0, 4).flat().filter(pixel => channelGap(pixel, ground) > 0).length;
    assert.equal(stray, 0, `Icon ${id} leaves its cell`);
  }
}

export async function findChrome() {
  const candidates = process.env.CHROME_BIN ? [process.env.CHROME_BIN] : [
    "/usr/bin/chromium",
    "/usr/bin/chromium-browser",
    "/usr/bin/google-chrome",
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    "/Applications/Chromium.app/Contents/MacOS/Chromium",
  ];
  for (const path of candidates) {
    try {
      await access(path);
      return path;
    } catch (error) {
      if (error.code !== "ENOENT") throw error;
    }
  }
  throw new Error("Chromium was not found. Set CHROME_BIN to its executable.");
}

async function until(description, probe, ms = 15_000) {
  const deadline = performance.now() + ms;
  while (performance.now() < deadline) {
    const result = await probe();
    if (result) return result;
    await delay(40);
  }
  throw new Error(`Timed out waiting for ${description}`);
}

function launch(bin, args, options = {}) {
  const child = spawn(bin, args, { ...options, stdio: ["ignore", "ignore", "pipe"] });
  const processInfo = { child, output: "", exit: null };
  child.stderr.setEncoding("utf8").on("data", chunk => {
    processInfo.output = (processInfo.output + chunk).slice(-16_384);
  });
  processInfo.finished = new Promise(resolveFinished => {
    child.once("exit", (code, signal) => {
      processInfo.exit = `${code ?? signal}`;
      resolveFinished(true);
    });
    child.once("error", error => {
      processInfo.exit = error.message;
      resolveFinished(true);
    });
  });
  return processInfo;
}

async function stop(processInfo) {
  if (!processInfo || processInfo.exit !== null) return;
  if (!Number.isSafeInteger(processInfo.child.pid) || processInfo.child.pid <= 0) return;
  processInfo.child.kill("SIGTERM");
  if (!await Promise.race([processInfo.finished, delay(2000, false, { ref: false })])) {
    processInfo.child.kill("SIGKILL");
    await processInfo.finished;
  }
}

function alive(processInfo, name) {
  assert.equal(processInfo.exit, null, `${name} exited: ${processInfo.output}`);
}

export function launchChrome(chromeBin, profile, windowSize) {
  const chrome = launch(chromeBin, [
    "--headless=new", "--no-sandbox", "--disable-gpu", "--remote-debugging-port=0",
    "--no-first-run", "--no-default-browser-check", "--disable-background-networking",
    `--window-size=${windowSize}`, `--user-data-dir=${profile}`, "about:blank",
  ], { detached: true });
  chrome.profile = profile;
  return chrome;
}

export async function chromePort(chrome) {
  return until("Chromium debugging port", async () => {
    alive(chrome, "Chromium");
    try {
      return (await readFile(join(chrome.profile, "DevToolsActivePort"), "utf8")).split("\n")[0];
    } catch (error) {
      if (error.code !== "ENOENT") throw error;
      return null;
    }
  });
}

const listProcesses = promisify(execFile);

export async function closeChrome(chrome, cdp) {
  if (!chrome) return;
  try {
    if (cdp && chrome.exit === null) {
      // Chromium may close the socket before sending the command reply.
      await cdp.send("Browser.close").catch(() => {});
      if (!await Promise.race([chrome.finished, delay(2000, false, { ref: false })])) await stop(chrome);
    } else {
      await stop(chrome);
    }
    await chrome.finished;
    if (chrome.child.pid === undefined) return;
    // A helper can keep using the profile after the browser exits.
    await until("Chromium processes using the profile to exit", async () => {
      // A busy host lists more than the default 1 MiB of command lines.
      const { stdout } = await listProcesses("ps", ["-ax", "-o", "pgid=", "-o", "stat=", "-o", "args="],
        { maxBuffer: 64 << 20 });
      return !stdout.split("\n").some(line => {
        const [group, status] = line.trim().split(/\s+/, 2);
        return status && !status.startsWith("Z") &&
          (Number(group) === chrome.child.pid || line.includes(chrome.profile));
      });
    }, 2000);
    chrome.child.stderr.destroy();
  } finally {
    cdp?.close();
  }
}

async function connectCdp(url, onEvent) {
  const ws = new WebSocket(url);
  const pending = new Map();
  let next = 0;
  ws.addEventListener("message", ({ data }) => {
    const message = JSON.parse(data);
    if (message.id) {
      const callback = pending.get(message.id);
      if (!callback) return;
      pending.delete(message.id);
      clearTimeout(callback.timer);
      if (message.error) callback.reject(new Error(JSON.stringify(message.error)));
      else callback.resolve(message.result);
    } else {
      onEvent(message.method, message.params, message.sessionId);
    }
  });
  ws.addEventListener("close", () => {
    for (const callback of pending.values()) {
      clearTimeout(callback.timer);
      callback.reject(new Error("Chromium closed the debugging connection"));
    }
    pending.clear();
  });
  await new Promise((opened, reject) => {
    const timer = setTimeout(() => reject(new Error("Chromium did not open its debugging socket")), 5000);
    ws.addEventListener("open", () => { clearTimeout(timer); opened(); }, { once: true });
    ws.addEventListener("error", () => {
      clearTimeout(timer);
      reject(new Error("Chromium debugging socket failed"));
    }, { once: true });
  });
  return {
    close: () => ws.close(),
    send(method, params = {}, sessionId = undefined) {
      return new Promise((resolveCall, reject) => {
        const id = ++next;
        const timer = setTimeout(() => {
          pending.delete(id);
          reject(new Error(`Chromium command timed out: ${method}`));
        }, 10_000);
        pending.set(id, { resolve: resolveCall, reject, timer });
        const payload = sessionId ? { id, method, params, sessionId } : { id, method, params };
        ws.send(JSON.stringify(payload));
      });
    },
  };
}

// Observe the render frame and the iframe's port without replacing any application or network code.
function observePage() {
  const observed = {
    frame: null, ready: [], events: [], lastSeq: 0, streams: [], leaving: false, restored: false,
    squeezed: [], drawn: new Map(),
  };
  globalThis.harnessObservations = observed;
  // DevTools reports nothing for a page in the back-forward cache, so each document records its
  // own event streams and whether it closed them while it was being hidden. These listeners run
  // before the application's.
  addEventListener("pagehide", () => { observed.leaving = true; });
  addEventListener("pageshow", event => {
    observed.leaving = false;
    if (event.persisted) observed.restored = true;
  });
  const Source = globalThis.EventSource;
  globalThis.EventSource = class extends Source {
    constructor(...args) {
      super(...args);
      this.closedOnLeave = false;
      observed.streams.push(this);
    }
    close() {
      if (observed.leaving) this.closedOnLeave = true;
      super.close();
    }
  };
  // A maxWidth argument narrower than the text squeezes its glyphs. Record each such call, and
  // the font of each drawn string so a check can measure what the canvas shows.
  const fillText = CanvasRenderingContext2D.prototype.fillText;
  CanvasRenderingContext2D.prototype.fillText = function (text, x, y, maxWidth) {
    if (maxWidth !== undefined && observed.squeezed.length < 64 &&
        this.measureText(text).width > maxWidth) {
      observed.squeezed.push({ text: String(text), maxWidth });
    }
    if (observed.drawn.size >= 4096) observed.drawn.clear();
    observed.drawn.set(String(text), this.font);
    return fillText.apply(this, arguments);
  };
  const parse = JSON.parse;
  JSON.parse = function (...args) {
    const value = parse.apply(this, args);
    if (value?.scene?.hit_regions) observed.frame = value;
    if (value?.ev?.type) {
      observed.events.push(value.ev);
      if (Number.isInteger(value.seq)) observed.lastSeq = Math.max(observed.lastSeq, value.seq);
    }
    return value;
  };
  const Channel = globalThis.MessageChannel;
  globalThis.MessageChannel = class extends Channel {
    constructor() {
      super();
      this.port1.addEventListener("message", event => {
        if (event.data?.kind === "ready") observed.ready.push(event.data);
      });
    }
  };
}

// The harness names a session after its third turn with a plain request led by this instruction
// (`TITLE_INSTRUCTION` in the harness model contract).
const titleInstruction = "Write a short title for the conversation the user shows you";

async function receiveModelRequest(req, res, { requests, titles, mockErrors }, replay) {
  try {
    // The harness reads context windows from the model list. This fixture publishes none.
    if (req.method === "GET" && req.url === "/v1/models") {
      res.writeHead(404).end();
      return;
    }
    if (req.method === "POST" && req.url === "/vf/v1/cache/probe") {
      for await (const _ of req) {}
      res.writeHead(200, { "content-type": "application/json" });
      res.end(JSON.stringify({ status: "estimated", input_tokens: 1200, reusable_tokens: 900 }));
      return;
    }
    assert.equal(req.method, "POST");
    assert.equal(req.url, "/v1/chat/completions");
    let body = "";
    for await (const part of req) body += part;
    const input = JSON.parse(body);
    assert.equal(input.model, "mock-1");
    assert.equal(input.stream, true);
    assert(Array.isArray(input.messages));
    if (input.messages.some(message => message.role === "system" && String(message.content).startsWith(titleInstruction))) {
      // A title request never counts as a step of the conversation.
      assert.equal(input.tools?.length ?? 0, 0);
      titles.push(input.messages);
      res.writeHead(200, { "content-type": "text/event-stream" });
      res.write(`data: ${JSON.stringify({
        id: "fixture-title", object: "chat.completion.chunk",
        choices: [{ index: 0, delta: { role: "assistant", content: "Fixture title" }, finish_reason: "stop" }],
      })}\n\n`);
      res.end("data: [DONE]\n\n");
      return;
    }
    requests.push(input.messages);
    const last = input.messages.at(-1);
    const write = last.role === "user" && JSON.stringify(last.content).includes("Write the rollback fixture");
    const chunk = (delta, finish_reason, usage) => {
      res.write(`data: ${JSON.stringify({
        id: `fixture-${requests.length}`, object: "chat.completion.chunk",
        choices: [{ index: 0, delta, finish_reason }], usage,
      })}\n\n`);
    };
    res.writeHead(200, { "content-type": "text/event-stream" });
    if (replay?.scene === "stream") {
      writeReplayFrame(delta => chunk(delta, null), replay.streamFrame);
      return;
    }
    if (replay?.scene === "stream-glass") {
      // A long reply in small deltas, so rows grow at the tail and the list scrolls.
      for (let i = 0; i < streamGlassDeltas; i += 1) {
        const paragraphEnd = i % 24 === 23 ? "\n\n" : " ";
        chunk(i === 0 ? { role: "assistant", content: "Streaming" } : { content: `word${i}${paragraphEnd}` }, null);
        await delay(25);
      }
      chunk({}, "stop", { prompt_tokens: 33, completion_tokens: streamGlassDeltas, total_tokens: 33 + streamGlassDeltas });
      res.end("data: [DONE]\n\n");
      return;
    }
    if (write) {
      chunk({ role: "assistant", tool_calls: [{
        index: 0, id: "fixture-write", type: "function",
        function: { name: "write", arguments: JSON.stringify({ path: "fixture.txt", content: "after\n" }) },
      }] }, null);
    } else {
      chunk({ role: "assistant", content: `Fixture reply ${requests.length}` }, null);
    }
    chunk({}, write ? "tool_calls" : "stop", { prompt_tokens: 33, completion_tokens: 7, total_tokens: 40 });
    res.end("data: [DONE]\n\n");
  } catch (error) {
    mockErrors.push(error);
    if (!res.headersSent) res.writeHead(500);
    res.end("Invalid fixture request");
  }
}

async function main() {
  const options = await fixtureOptions("tools/harness_web_e2e.mjs", {
    session: "1440x857", drawer: "1024x768", stream: "1440x857", primitives: "1200x757", dock: "1440x857",
    "rich-text": "640x240",
    images: "640x300",
    glass: "1200x757",
    "stream-glass": "1440x857",
    "sessions-scroll": "1440x857",
    "sessions-rename": "1440x857",
    "long-title": "390x844",
  }, true);
  const chromeBin = await findChrome();
  const tmp = await mkdtemp(join(tmpdir(), "vf-harness-e2e-"));
  const state = { consoleErrors: [], pageErrors: [], requests: [], titles: [], mockErrors: [] };
  const mock = createServer((req, res) => receiveModelRequest(req, res, state, options.replay));
  try {
    await runWeb(options, chromeBin, tmp, state, mock);
  } catch (error) {
    if (state.server?.output) process.stderr.write(state.server.output);
    const { consoleErrors, pageErrors } = state;
    if (consoleErrors.length || pageErrors.length) {
      process.stderr.write(JSON.stringify({ consoleErrors, pageErrors }) + "\n");
    }
    throw error;
  } finally {
    const { cdp, chrome, server } = state;
    const stopped = await Promise.allSettled([closeChrome(chrome, cdp), stop(server)]);
    if (mock.listening) {
      mock.closeAllConnections();
      await new Promise((done, reject) => mock.close(error => error ? reject(error) : done()));
    }
    for (const result of stopped) {
      if (result.status === "rejected") throw result.reason;
    }
    await rm(tmp, { recursive: true, force: true });
  }
}

async function runWeb({ harnessBin, webDir, screenshotsDir, replay }, chromeBin, tmp, state, mock) {
  const workspace = join(tmp, "workspace");
  const profile = join(tmp, "chromium");
  const token = "fictional-browser-fixture";
  const system = "Follow this fictional browser fixture.";
  const { consoleErrors, pageErrors, requests, titles, mockErrors } = state;
  const network = new Map();
  await mkdir(workspace);
  await writeFile(join(workspace, "fixture.txt"), "before\n");
  mock.listen(0, "127.0.0.1");
  await once(mock, "listening");
  const model = `http://127.0.0.1:${mock.address().port}/v1`;

  async function startHarness(listen) {
    const server = launch(harnessBin, [
      "serve", "--listen", listen, "--base-url", model, "--model", "mock-1", "--protocol", "chat",
      "--data-dir", join(tmp, "data"), ...(webDir === null ? [] : ["--web-dir", webDir]), "--permission-mode", "full-access",
    ], { env: { ...process.env, VF_HARNESS_TOKEN: token, VF_HARNESS_API_KEY: "" } });
    state.server = server;
    return until("harness listening address", () => {
      alive(server, "Harness");
      return server.output.match(/listening on (http:\/\/127\.0\.0\.1:\d+)/)?.[1];
    });
  }

  const base = await startHarness("127.0.0.1:0");
  const chrome = launchChrome(chromeBin, profile, "1440,1000");
  state.chrome = chrome;
  const port = await chromePort(chrome);
  const tabs = await (await fetch(`http://127.0.0.1:${port}/json/list`, { signal: AbortSignal.timeout(5000) })).json();
  const tab = tabs.find(target => target.type === "page");
  assert(tab, "Chromium started without a page");
  const cdp = await connectCdp(tab.webSocketDebuggerUrl, (method, params, sessionId) => {
    if (method === "Target.attachedToTarget") {
      const child = params.sessionId;
      Promise.allSettled([
        cdp.send("Runtime.enable", {}, child),
        cdp.send("Network.enable", {}, child),
      ]).finally(() => cdp.send("Runtime.runIfWaitingForDebugger", {}, child).catch(() => {}));
    } else if (method === "Runtime.consoleAPICalled" && params.type === "error") {
      consoleErrors.push(params.args.map(arg => arg.value ?? arg.description).join(" "));
    } else if (method === "Runtime.exceptionThrown") {
      pageErrors.push(params.exceptionDetails.exception?.description ?? params.exceptionDetails.text);
    } else if (method === "Network.requestWillBeSent") {
      const key = `${sessionId ?? ""}:${params.requestId}`;
      if (params.redirectResponse) {
        const { url, status } = params.redirectResponse;
        network.set(Symbol("redirect"), { url, status });
      }
      network.set(key, { url: params.request.url, body: params.request.postData });
    } else if (method === "Network.responseReceived") {
      const record = network.get(`${sessionId ?? ""}:${params.requestId}`);
      if (record) record.status = params.response.status;
    }
  });
  state.cdp = cdp;
  await Promise.all(["Page", "Runtime", "Network"].map(domain => cdp.send(`${domain}.enable`)));
  await cdp.send("Target.setAutoAttach", {
    autoAttach: true,
    waitForDebuggerOnStart: true,
    flatten: true,
  });
  if (replay) await configureReplay(cdp, replay);
  await cdp.send("Page.addScriptToEvaluateOnNewDocument", { source: `(${observePage.toString()})();` });

  async function evaluate(expression) {
    const reply = await cdp.send("Runtime.evaluate", {
      expression, awaitPromise: true, returnByValue: true,
    });
    assert(!reply.exceptionDetails, reply.exceptionDetails?.exception?.description ?? "Browser evaluation failed");
    return reply.result.value;
  }

  async function applyFontScale(scale) {
    const applied = await evaluate(`(async () => {
      const { WasmClient } = await import("/pkg/vf_web.js");
      const prototype = WasmClient.prototype;
      const render = prototype.render_frame_json;
      return new Promise((resolve, reject) => {
        prototype.render_frame_json = function (...args) {
          prototype.render_frame_json = render;
          try {
            const applied = this.set_font_scale(${scale});
            const frame = render.apply(this, args);
            resolve(applied);
            return frame;
          } catch (err) {
            reject(err);
            throw err;
          }
        };
        window.dispatchEvent(new Event("resize"));
      });
    })()`);
    assert(Math.abs(applied - scale) < 1e-6, "Wasm did not apply the replay font scale");
  }

  const fontLayout = () => evaluate(`(() => {
    const scene = harnessObservations.frame.scene;
    return {
      lines: scene.commands.filter(item => item.op === "text" && item.text.includes("verification"))
        .map(({ text, size }) => ({ text, size })),
      hits: Object.fromEntries(scene.hit_regions.map(hit => [hit.id, hit.rect])),
    };
  })()`);

  async function navigate(path) {
    // Wait for the new document. A previous frame may share the same URL on reload. The page
    // left behind keeps its mark, which shows when the back-forward cache brings it back.
    await evaluate("if (globalThis.harnessObservations) globalThis.harnessObservations.left = true");
    const result = await cdp.send("Page.navigate", { url: base + path });
    assert(!result.errorText, result.errorText);
    await until(`document at ${path}`, () => evaluate(
      "Boolean(globalThis.harnessObservations && !globalThis.harnessObservations.left && document.readyState === 'complete')"));
  }

  const pageApi = (path, options = {}) => evaluate(`(async () => {
    const response = await fetch(${JSON.stringify(path)}, ${JSON.stringify(options)});
    return { status: response.status, body: await response.text() };
  })()`);

  async function api(path, body) {
    const result = await pageApi(path, body === undefined ? {} : {
      method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify(body),
    });
    assert.equal(result.status, 200, `${path}: ${result.body}`);
    return JSON.parse(result.body);
  }

  // The event streams this document opened, and whether each is still open.
  const pageStreams = () => evaluate(`harnessObservations.streams.map(source =>
    ({ url: source.url, open: source.readyState !== EventSource.CLOSED, closedOnLeave: source.closedOnLeave }))`);

  // Goes back to the main session page. It comes from the back-forward cache and opens one stream
  // after the last event it saw before it left.
  async function returnFromCache(leftSeq) {
    const before = network.size;
    const { currentIndex, entries } = await cdp.send("Page.getNavigationHistory");
    await cdp.send("Page.navigateToHistoryEntry", { entryId: entries[currentIndex - 1].id });
    await until("main session page", () => evaluate(
      `new URLSearchParams(location.search).get("session") === ${JSON.stringify(addr.session)}`));
    assert.deepEqual(await evaluate("({ left: harnessObservations.left, restored: harnessObservations.restored })"),
      { left: true, restored: true }, "The main session page must come back from the cache");
    await evaluate("harnessObservations.left = false");
    const resumed = await until("resumed event stream", () => [...network.values()].slice(before)
      .find(record => record.status === 200 && new URL(record.url).pathname === `${branchPath()}/events`));
    assert.equal(new URL(resumed.url).searchParams.get("after"), String(leftSeq));
    // The stream that was open when the page left closed then, and only the resumed one is open.
    const streams = await pageStreams();
    assert.deepEqual(streams.filter(stream => stream.open).map(stream => stream.url), [resumed.url]);
    assert.equal(streams.filter(stream => stream.closedOnLeave).length, 1,
      `One stream must close as the page leaves: ${JSON.stringify(streams)}`);
    console.log(`PASS back-forward cache closes the event stream and resumes one after ${leftSeq}`);
  }

  function responses(path) {
    return [...network.values()].filter(record => new URL(record.url).pathname === path && record.status);
  }

  async function checkGlassSample() {
    await evaluate(`(async () => {
      glassSample.setMode = (await import("/boot.js")).setGlassMode;
    })()`);
    const paint = () => evaluate("glassSample.paint()");
    const setMode = mode => evaluate(`glassSample.setMode(${JSON.stringify(mode)})`);
    const changeBackdrop = enabled => evaluate(`glassSample.changeBackdrop = ${enabled}`);
    const sampled = [...Array(3).fill("sample"), ...Array(3).fill("overlay")];
    const reused = Array(3).fill("overlay");
    await setMode("solid");
    assert.deepEqual((await paint()).passes, [], "Solid must never sample or replay a backdrop");
    const solid = await capture(cdp, screenshotsDir, "glass-solid", replay);

    await setMode("translucent");
    await changeBackdrop(true);
    assert.deepEqual((await paint()).passes, sampled, "All samples must come from the content pass");
    assert.deepEqual((await paint()).passes, sampled, "A changed backdrop must invalidate the samples");
    await changeBackdrop(false);
    await paint();
    assert.deepEqual((await paint()).passes, reused, "An unchanged backdrop must reuse all three samples");
    const glass = await capture(cdp, screenshotsDir, "glass", replay);
    assert(!glass.equals(solid), "The translucent material must show the underlying colors");
    const tokens = (await api("/assets/theme-tokens.json")).themes[replay.theme];
    const dockLeft = (replay.width - 752) / 2;
    const contrastPoints = [
      { x: 168, y: 37 }, { x: 277, y: 37 }, { x: replay.width - 138, y: 42 },
      { x: dockLeft + 132, y: replay.height - 74 }, { x: dockLeft + 218, y: replay.height - 74 },
    ];
    const pixels = await evaluate(`(${readCanvasPixels.toString()})(
      ${JSON.stringify(contrastPoints)})`);
    assert(pixels.every(point => point.length > 0), "Every contrast point must be visible");
    const relativeLuma = rgb => luma(rgb.map(value => {
      const srgb = value / 255;
      return srgb <= 0.04045 ? srgb / 12.92 : ((srgb + 0.055) / 1.055) ** 2.4;
    }));
    const ink = relativeLuma(hexRgb(tokens.ink.hex));
    const contrast = Math.min(...pixels.flat().map(pixel => {
      const background = relativeLuma(pixel);
      return (Math.max(background, ink) + 0.05) / (Math.min(background, ink) + 0.05);
    }));
    assert(contrast >= 4.5, `Glass label contrast was only ${contrast.toFixed(2)}:1`);
    console.log(`Glass label contrast at five backdrop points ${contrast.toFixed(2)}:1`);

    // Record callback wall time and frame intervals with the real browser clock.
    const costs = {};
    for (const [path, mode, changes, passes] of [
      ["direct", "solid", false, []],
      ["sampled", "translucent", true, sampled],
      ["reused", "translucent", false, reused],
    ]) {
      const frames = await evaluate(`(async () => {
        glassSample.setMode(${JSON.stringify(mode)});
        glassSample.changeBackdrop = ${changes};
        for (let i = 0; i < 12; i += 1) await glassSample.paint();
        const frames = [];
        for (let i = 0; i < 60; i += 1) frames.push(await glassSample.paint());
        return frames;
      })()`);
      for (const frame of frames) assert.deepEqual(frame.passes, passes, path);
      const quantiles = values => {
        const sorted = values.toSorted((a, b) => a - b);
        return Object.fromEntries([50, 95, 99].map(p => [`p${p}`, sorted[Math.ceil(p * sorted.length / 100) - 1]]));
      };
      costs[path] = {
        frames: frames.length,
        callback_ms: quantiles(frames.map(frame => frame.ms)),
        interval_ms: quantiles(frames.slice(1).map((frame, i) => frame.time - frames[i].time)),
      };
    }
    console.log(`Glass frame costs ${JSON.stringify(costs)}`);
    await writeFile(join(screenshotsDir, "glass-cost.json"), JSON.stringify(costs, null, 2) + "\n");
    await cdp.send("Emulation.setEmulatedMedia", {
      features: [
        { name: "prefers-color-scheme", value: replay.theme },
        { name: "prefers-reduced-transparency", value: "reduce" },
      ],
    });
    await setMode("auto");
    assert.equal(await evaluate('matchMedia("(prefers-reduced-transparency: reduce)").matches'), true);
    assert.deepEqual((await paint()).passes, [], "Auto obeys reduced transparency");
    const reduced = await capture(cdp, screenshotsDir, "glass-reduced", replay);
    assert(reduced.equals(solid), "Auto with reduced transparency must paint the same solid surface");
    console.log("PASS glass sampling order, backdrop reuse, solid mode, and Auto reduced transparency");
  }

  // Frame cost while a reply streams under translucent islands and composer. Each rendered frame
  // records the callback time, how many backdrops it sampled, and whether the content before the
  // first glass command changed, which is when a key over all of that content would resample.
  async function checkStreamGlass(enter) {
    await evaluate(`(async () => {
      (await import("/boot.js")).setGlassMode("translucent");
      const realNow = Performance.prototype.now.bind(performance);
      const record = globalThis.streamGlass = { frames: [], samples: 0 };
      const drawImage = CanvasRenderingContext2D.prototype.drawImage;
      CanvasRenderingContext2D.prototype.drawImage = function (source, ...args) {
        if (source.id === "vf-stage") record.samples += 1;
        return drawImage.call(this, source, ...args);
      };
      const animationFrame = window.requestAnimationFrame.bind(window);
      let previous = null;
      let previousContent = null;
      window.requestAnimationFrame = callback => animationFrame(time => {
        const samples = record.samples;
        const start = realNow();
        callback(time);
        const ms = realNow() - start;
        const frame = harnessObservations.frame;
        if (!record.on || frame === previous) return;
        previous = frame;
        const commands = frame.scene.commands;
        const first = commands.findIndex(item => item.op === "glass");
        const content = JSON.stringify(first < 0 ? commands : commands.slice(0, first));
        record.frames.push({ ms, samples: record.samples - samples, contentChanged: content !== previousContent });
        previousContent = content;
      });
    })()`);
    await evaluate("streamGlass.on = true");
    await submitPrompt("Stream a long reply", enter);
    await until("streamed reply", async () =>
      !(await readBranch()).run && await canvasText(`word${streamGlassDeltas - 1}`), 60_000);
    const frames = await evaluate("streamGlass.on = false, streamGlass.frames");
    assert(frames.length >= 30, `Only ${frames.length} streamed frames`);
    const quantiles = values => {
      const sorted = values.toSorted((a, b) => a - b);
      return Object.fromEntries([50, 95, 99].map(p => [`p${p}`, sorted[Math.ceil(p * sorted.length / 100) - 1]]));
    };
    const sampled = frames.filter(frame => frame.samples > 0);
    const reused = frames.filter(frame => frame.samples === 0);
    const cost = {
      frames: frames.length,
      frames_sampling: sampled.length,
      backdrop_samples: frames.reduce((sum, frame) => sum + frame.samples, 0),
      frames_with_changed_content: frames.filter(frame => frame.contentChanged).length,
      callback_ms: quantiles(frames.map(frame => frame.ms)),
      callback_ms_sampling: sampled.length ? quantiles(sampled.map(frame => frame.ms)) : null,
      callback_ms_reusing: reused.length ? quantiles(reused.map(frame => frame.ms)) : null,
    };
    console.log(`Streaming glass frame costs ${JSON.stringify(cost)}`);
    await mkdir(screenshotsDir, { recursive: true });
    await writeFile(join(screenshotsDir, "stream-glass-cost.json"), JSON.stringify(cost, null, 2) + "\n");
    assert(cost.frames_sampling < cost.frames_with_changed_content,
      "Keys from the scene must skip samples when only content outside the surfaces changes");
    await capture(cdp, screenshotsDir, "stream-glass", replay, addr.session);
  }

  async function checkImageSample(otherSession) {
    const tokens = (await api("/assets/theme-tokens.json")).themes[replay.theme];
    const images = await evaluate(`(${uploadImageFixtures.toString()})()`);
    const { good, broken, unsafe, fixtures } = images;
    const show = commands => evaluate(`imageSample.commands = ${JSON.stringify(commands)};
      window.dispatchEvent(new Event("resize"))`);
    const readPixels = points => evaluate(`(${readCanvasPixels.toString()})(
      ${JSON.stringify(points)})`);
    const iconBounds = { x: 450, y: 142, w: 20, h: 20 };
    await show(imageSampleCommands(tokens, replay.width, replay.height, images));
    await until("resized image and corrupt PNG", () =>
      evaluate("imageSample.created.length === 2 && imageSample.failed === 1"));
    assert.deepEqual(await evaluate("imageSample.created"), [
      { width: 900, height: 450 }, { width: 512, height: 256 },
    ]);
    assert.deepEqual(await evaluate("imageSample.closed"), [0]);
    await capture(cdp, screenshotsDir, replay.scene, replay);
    const [sky, lake, brokenIcon] = await readPixels([{ x: 75, y: 100 }, { x: 75, y: 203 }, iconBounds]);
    assert(sky.some(pixel => channelGap(pixel, hexRgb("#AECEDB")) <= 2), "Attachment sky was not drawn");
    assert(lake.some(pixel => channelGap(pixel, hexRgb("#376E77")) <= 2), "Attachment lake was not drawn");
    assert(brokenIcon.filter(pixel => channelGap(pixel, hexRgb(tokens.paper.hex)) > 25).length >= 20,
      "Corrupt PNG did not paint an image placeholder");
    console.log("PASS image resize, source release, and broken-image pixels");

    const imageCommands = hashes => hashes.map((hash, i) => ({
      op: "image", hash, rect: { x: 16 + i * 28, y: 16, w: 24, h: 16 },
    }));
    const attempts = () => [...network.values()].map(record => record.url).filter(url => {
      const { pathname, hostname } = new URL(url);
      return pathname.startsWith("/blob/") || hostname === "outside.invalid";
    });
    const wanted = hashes => hashes.map(hash => `${base}/blob/${hash}`);
    await show(imageCommands(["https://outside.invalid/attachment.png", `/blob/${good}`, unsafe,
      fixtures[0], ...fixtures]));
    // The rejected SVG takes one slot but never reaches the bitmap decoder.
    await until("first 16 distinct image requests", () => evaluate("imageSample.created.length === 17"));
    assert.deepEqual(await evaluate("imageSample.closed"), [0, 1]);
    assert.equal(await evaluate("imageSample.failed"), 1, "SVG must never reach the decoder");
    assert.deepEqual(attempts(), wanted([good, broken, unsafe, ...fixtures.slice(0, 15)]));
    console.log("PASS image cache limit, hash deduplication, and same-origin raster requests");

    const late = fixtures.at(-1);
    await evaluate("imageSample.holdNext = true");
    await show(imageCommands([fixtures[0], late]));
    await until("last bitmap decoded but held", () => evaluate("Boolean(imageSample.resume)"));
    assert.equal((await evaluate("imageSample.closed")).length, 16);
    await evaluate(`imageSample.switchTo = ${JSON.stringify(otherSession)};
      window.dispatchEvent(new Event("resize"))`);
    const switchedPath = `/v1/sessions/${otherSession.session}/branches/${otherSession.branch}`;
    await until("new session event stream", () => responses(`${switchedPath}/events`).some(res => res.status === 200));
    assert.equal(await evaluate("new URLSearchParams(location.search).get('session')"), otherSession.session);
    assert.equal((await evaluate("imageSample.closed")).length, 17, "Switch must release the retained bitmap");
    await evaluate("imageSample.resume()");
    await until("last bitmap released after the switch", () => evaluate("imageSample.closed.includes(17)"));
    assert.deepEqual((await evaluate("imageSample.closed")).sort((a, b) => a - b),
      Array.from({ length: 18 }, (_, index) => index));
    assert.deepEqual(attempts(), wanted([good, broken, unsafe, ...fixtures.slice(0, 15), late]));
    console.log("PASS same-document session switch releases ready and pending bitmaps");
  }

  function hit(action, payload) {
    return evaluate(`globalThis.harnessObservations?.frame?.scene.hit_regions.find(
      item => item.action === ${JSON.stringify(action)} &&
      (${JSON.stringify(payload ?? null)} === null || item.payload === ${JSON.stringify(payload ?? null)})
    ) ?? null`);
  }

  async function click(action, payload) {
    const region = await until(`visible ${action}${payload ? ` (${payload})` : ""}`, () => hit(action, payload));
    const x = region.rect.x + region.rect.w / 2;
    const y = region.rect.y + region.rect.h / 2;
    await cdp.send("Input.dispatchMouseEvent", { type: "mouseMoved", x, y });
    await cdp.send("Input.dispatchMouseEvent", { type: "mousePressed", button: "left", clickCount: 1, x, y });
    await cdp.send("Input.dispatchMouseEvent", { type: "mouseReleased", button: "left", clickCount: 1, x, y });
  }

  async function canvasText(text) {
    return evaluate(`globalThis.harnessObservations?.frame?.scene.commands.some(
      item => item.op === "text" && item.text.includes(${JSON.stringify(text)})
    ) ?? false`);
  }

  // The session sidebar lists sessions from the server and renames them through a field over the
  // row. Enter and leaving the field keep the text, Escape drops it. Archiving removes the row.
  async function checkSessionList() {
    const listed = async uid => (await api("/v1/sessions")).sessions.find(row => row.uid === uid);
    const patches = uid => responses(`/v1/sessions/${uid}`).length;
    async function rename(uid, text, close) {
      const row = await until(`row ${uid}`, () => hit("sessions:open", uid));
      await cdp.send("Input.dispatchMouseEvent", {
        type: "mouseMoved", x: row.rect.x + 40, y: row.rect.y + row.rect.h / 2,
      });
      await click("sessions:menu", uid);
      await click("sessions:rename", uid);
      await until("title field", () => evaluate(
        "document.activeElement?.classList.contains('vf-title-field') ?? false"));
      await cdp.send("Input.insertText", { text });
      await close();
      await until("title field closed", () => evaluate("!document.querySelector('.vf-title-field')"));
    }
    // Rename a session of its own on its own page: a title set by hand stops the main session
    // from earning its generated title later.
    // The page's cursor is the newer of where its stream started and the last event it received.
    const opened = [...network.values()].filter(record =>
      record.status === 200 && new URL(record.url).pathname === `${branchPath()}/events`).at(-1);
    const leftSeq = Math.max(Number(new URL(opened.url).searchParams.get("after")),
      await evaluate("harnessObservations.lastSeq"));
    assert(leftSeq > 0, "The main session page has no event cursor");
    const named = await api("/v1/sessions", { cwd: workspace });
    await navigate(`/?${new URLSearchParams({ session: named.session, branch: named.branch })}`);
    await until("one open event stream on the second session", async () =>
      (await pageStreams()).filter(stream => stream.open).length === 1);
    await until("listed session", () => hit("sessions:open", named.session));
    await rename(named.session, "Named title", () => pressKey(cdp, "Enter", 13));
    await until("title saved with Enter", async () => (await listed(named.session))?.title === "Named title");
    await until("island shows the title", () => evaluate("harnessObservations.frame.title === 'Named title'"));
    await returnFromCache(leftSeq);
    const before = patches(named.session);
    await rename(named.session, "Dropped title", () => pressKey(cdp, "Escape", 27));
    assert.equal(patches(named.session), before, "Escape must not send a change");
    assert.equal((await listed(named.session)).title, "Named title");
    await rename(named.session, "Blurred title", async () => {
      const point = { x: 900, y: 420, button: "left", clickCount: 1 };
      await cdp.send("Input.dispatchMouseEvent", { type: "mousePressed", ...point });
      await cdp.send("Input.dispatchMouseEvent", { type: "mouseReleased", ...point });
    });
    await until("title saved on blur", async () => (await listed(named.session))?.title === "Blurred title");
    const row = await until("named row", () => hit("sessions:open", named.session));
    await cdp.send("Input.dispatchMouseEvent", { type: "mouseMoved", x: row.rect.x + 40, y: row.rect.y + 10 });
    await click("sessions:menu", named.session);
    await click("sessions:archive", named.session);
    await until("archived row gone", async () => !(await listed(named.session)) && !(await hit("sessions:open", named.session)));
    console.log("PASS session list rename with Enter, Escape and blur, and archive");
  }

  async function setGlassMode(mode) {
    await evaluate(`(async () => {
      (await import("/boot.js")).setGlassMode(${JSON.stringify(mode)});
      for (let i = 0; i < 3; i += 1) await new Promise(resolve => requestAnimationFrame(resolve));
    })()`);
  }

  // The left island casts a shadow below its middle in both materials: the pixel there is darker
  // than the opaque fill the scene paints at that point.
  async function assertIslandShadow() {
    const probe = await evaluate(`(() => {
      const commands = harnessObservations.frame.scene.commands;
      const first = commands.findIndex(item => item.op === "glass");
      const island = commands.filter(item => item.op === "glass" && item.rect.y === 12 && item.rect.h === 36)
        .sort((a, b) => a.rect.x - b.rect.x)[0]?.rect;
      if (!island) return null;
      const point = { x: Math.round(island.x + island.w / 2), y: island.y + island.h + 6 };
      const ctx = document.createElement("canvas").getContext("2d", { willReadFrequently: true });
      let background = null;
      for (const item of commands.slice(0, first)) {
        const { rect } = item;
        if (item.op !== "fill_rect" || point.x < rect.x || point.x >= rect.x + rect.w ||
            point.y < rect.y || point.y >= rect.y + rect.h) continue;
        ctx.clearRect(0, 0, 1, 1);
        ctx.fillStyle = item.color;
        ctx.fillRect(0, 0, 1, 1);
        const [r, g, b, a] = ctx.getImageData(0, 0, 1, 1).data;
        if (a === 255) background = [r, g, b];
      }
      return { point, background };
    })()`);
    assert(probe?.background, "Missing the left host island or the fill below it");
    const read = async () => luma((await evaluate(`(${readCanvasPixels.toString()})(${JSON.stringify([probe.point])})`))[0][0]);
    const background = luma(probe.background);
    const glass = await read();
    await setGlassMode("solid");
    const solid = await read();
    await setGlassMode("translucent");
    for (const [material, value] of [["glass", glass], ["solid", solid]]) {
      assert(value < background - 2,
        `The left island casts no ${material} shadow: luma ${value.toFixed(1)} on a ${background.toFixed(1)} fill`);
    }
    console.log(`PASS island shadow: luma ${glass.toFixed(1)} glass, ${solid.toFixed(1)} solid, fill ${background.toFixed(1)}`);
  }

  async function assertNoSqueezedText() {
    const squeezed = await evaluate("harnessObservations.squeezed");
    assert.deepEqual(squeezed, [], "canvas text drawn narrower than its glyphs");
  }

  // At 390 px the left island has no room for this title. It ends in an ellipsis at full glyph
  // width and stays inside the width the scene gives it.
  const longTitle = "Summarize the release checks before the next build";
  async function checkLongTitleEllipsis() {
    const fit = await until("ellipsized island title", () => evaluate(`(() => {
      // The island title is the text command with this title inside the island band, y 12 to 48.
      const command = harnessObservations.frame?.scene.commands.find(item =>
        item.op === "text" && item.text === ${JSON.stringify(longTitle)} && item.max_width != null &&
        item.y >= 12 && item.y < 48);
      if (!command) return null;
      const drawn = [...harnessObservations.drawn].find(([text]) =>
        text.endsWith("…") && ${JSON.stringify(longTitle)}.startsWith(text.slice(0, -1)));
      if (!drawn) return null;
      const ctx = document.createElement("canvas").getContext("2d");
      ctx.font = drawn[1];
      return { text: drawn[0], width: ctx.measureText(drawn[0]).width, maxWidth: command.max_width };
    })()`));
    assert(fit.text.length > 1, `The title kept no text: ${fit.text}`);
    assert(fit.width <= fit.maxWidth, `The ellipsized title is ${fit.width} px in ${fit.maxWidth} px`);
    console.log(`PASS long title ends in an ellipsis: "${fit.text}" ${fit.width.toFixed(1)} of ${fit.maxWidth.toFixed(1)} px`);
  }

  const sessionRows = () => evaluate(`(globalThis.harnessObservations?.frame?.scene.hit_regions ?? [])
    .filter(item => item.action === "sessions:open").map(item => item.rect)`);

  // With more sessions than fit, the list scrolls until its last row clears the bottom of the
  // sidebar.
  async function checkSessionListScroll() {
    const { innerHeight } = await evaluate("({ innerHeight })");
    for (let i = 1; i <= 24; i += 1) {
      const { session } = await api("/v1/sessions", { cwd: workspace });
      const row = (await api("/v1/sessions")).sessions.find(item => item.uid === session);
      const result = await pageApi(`/v1/sessions/${session}`, {
        method: "PATCH", headers: { "content-type": "application/json" },
        body: JSON.stringify({ expected_meta_rev: row.meta_rev, title: `Fixture session ${i}` }),
      });
      assert.equal(result.status, 200, result.body);
    }
    await navigate(appQuery());
    const first = (await until("long session list", async () => {
      const rows = await sessionRows();
      return rows.length > 8 && rows;
    }))[0];
    const point = { x: first.x + 40, y: first.y + 20 };
    await cdp.send("Input.dispatchMouseEvent", { type: "mouseMoved", ...point });
    await cdp.send("Input.dispatchMouseEvent", { type: "mouseWheel", ...point, deltaX: 0, deltaY: 20000 });
    const last = await until("list scrolled to its end", async () => {
      const rows = await sessionRows();
      const end = rows.reduce((a, b) => (b.y > a.y ? b : a), rows[0]);
      return end && end.y + end.h > innerHeight - 120 && end;
    });
    assert.equal(last.h, 50, "The last row is cut by the list edge");
    assert(last.y + last.h <= innerHeight - 12, "The last row sits under the bottom edge");
    console.log("PASS session list scrolls to a whole last row");
  }

  // Opening the rename field leaves every row where it was.
  async function checkRenameKeepsRows() {
    const row = await until("session row", () => hit("sessions:open", addr.session));
    await cdp.send("Input.dispatchMouseEvent", {
      type: "mouseMoved", x: row.rect.x + 40, y: row.rect.y + row.rect.h / 2,
    });
    await click("sessions:menu", addr.session);
    const before = await sessionRows();
    await click("sessions:rename", addr.session);
    await until("title field", () => evaluate(
      "document.activeElement?.classList.contains('vf-title-field') ?? false"));
    await cdp.send("Input.insertText", { text: "Renamed in place" });
    await until("typed title", () => evaluate(
      "document.querySelector('.vf-title-field')?.value === 'Renamed in place'"));
    assert.deepEqual(await sessionRows(), before, "Rows moved while the title field is open");
    const field = await evaluate(`(() => {
      const r = document.querySelector('.vf-title-field').getBoundingClientRect();
      return { x: r.x, y: r.y, w: r.width, h: r.height };
    })()`);
    const own = before.find(rect => rect.y <= field.y && field.y + field.h <= rect.y + rect.h);
    assert(own, "The title field is not inside its row");
    console.log("PASS rename field opens inside its row without moving rows");
  }

  // The host islands come from render_frame_json as glass surfaces with icons painted on them.
  async function assertHostIslands() {
    const { glass, icon, safeBottom } = await until("host islands", () => evaluate(`(() => {
      const { commands, hit_regions, host } = globalThis.harnessObservations?.frame?.scene ?? {};
      const toggle = hit_regions?.find(item => item.id === "ring0:sidebar");
      if (!toggle) return null;
      const inside = rect => rect.x >= toggle.rect.x && rect.x + rect.w <= toggle.rect.x + toggle.rect.w;
      return {
        glass: commands.filter(item => item.op === "glass" && item.rect.y === 12 && item.rect.h === 36),
        icon: commands.find(item => item.op === "icon" && item.id === "sidebar" && inside(item.rect)),
        safeBottom: host.safe_bottom,
      };
    })()`));
    assert.equal(glass.length, 2, "two host islands");
    assert(glass.every(item => /^[0-9a-f]{16}$/.test(item.backdrop)), "islands carry backdrop keys");
    assert.equal(safeBottom, 56);
    const [pixels] = await evaluate(`(${readCanvasPixels.toString()})(${JSON.stringify([icon.rect])})`);
    const ink = hexRgb(icon.color);
    const painted = pixels.filter(pixel => channelGap(pixel, ink) <= 24).length;
    assert(painted >= 8, `The sidebar icon painted only ${painted} ink pixels`);
    console.log(`PASS host islands: 2 glass surfaces, sidebar icon ${painted} ink pixels`);
  }

  async function assertBuiltinCardIcon() {
    const icon = await until("FilePlus command from the built-in write card", () =>
      evaluate(`globalThis.harnessObservations?.frame?.scene.commands.find(
        item => item.op === "icon" && item.id === "file_plus"
      ) ?? null`));
    assert.equal(icon.rect.w, 16);
    assert.equal(icon.rect.h, 16);
    assert.equal(icon.stroke, 1.5);
    const [pixels] = await evaluate(
      `(${readCanvasPixels.toString()})(${JSON.stringify([icon.rect])})`);
    const ink = hexRgb(icon.color);
    const painted = pixels.filter(pixel => channelGap(pixel, ink) <= 3).length;
    assert(painted >= 8, `FilePlus painted only ${painted} ink pixels`);
    console.log(`PASS built-in write icon: ${painted} ink pixels`);
  }

  async function commandTriggered(action, trigger) {
    const count = responses("/v1/commands").length;
    await trigger();
    const request = await until(`browser command ${action}`, () =>
      responses("/v1/commands").slice(count).find(entry => {
        if (!entry.body) return false;
        const body = JSON.parse(entry.body);
        return (body.action_id ?? body.type) === action;
      }));
    assert.equal(request.status, 200, request.body);
    return JSON.parse(request.body);
  }

  async function focusComposer() {
    await until("interactive composer", () => evaluate(`(() => {
      const frame = globalThis.harnessObservations?.frame;
      const composer = document.getElementById("vf-composer");
      return Boolean(frame && !frame.composer_disabled && !frame.security_dialog_open &&
        composer && !composer.disabled && composer.getClientRects().length);
    })()`));
    assert(await evaluate(`(() => {
      const composer = document.getElementById("vf-composer");
      composer.focus();
      return document.activeElement === composer;
    })()`), "composer did not receive focus");
  }

  async function submitPrompt(text, submit) {
    await commandTriggered("prompt", async () => {
      await focusComposer();
      await cdp.send("Input.insertText", { text });
      await submit();
    });
  }

  async function prompt(text, answer, submit = () => click("composer:send")) {
    await submitPrompt(text, submit);
    await until(answer, () => canvasText(answer));
    await until("committed model turn", async () => {
      const snap = await readBranch();
      return !snap.run && snap.nodes.some(node => node.kind === "assistant" && node.body.includes(answer));
    });
  }

  async function browserLogin(path = "/recovery") {
    await navigate(path);
    assert.equal(await evaluate("document.querySelector('form').getAttribute('action')"), "/auth/token");
    await evaluate(`document.querySelector('input[name=token]').value = ${JSON.stringify(token)}; document.querySelector('form').requestSubmit(); true`);
    await until("authenticated recovery", () => evaluate("document.querySelector('h1')?.textContent === 'Recovery'"));
  }

  await browserLogin();
  const addr = await api("/v1/sessions", { cwd: workspace, system_prompt: system });
  const otherWorkspace = join(tmp, "other-workspace");
  await mkdir(otherWorkspace);
  const otherSession = await api("/v1/sessions", { cwd: otherWorkspace });
  assert.notEqual(otherSession.session, addr.session);
  const appQuery = () => `/?${new URLSearchParams({ session: addr.session, branch: addr.branch })}`;
  const branchPath = () => `/v1/sessions/${addr.session}/branches/${addr.branch}`;
  const readBranch = () => api(branchPath());
  let sample = null;
  if (replay?.scene === "primitives") {
    sample = primitiveSample((await api("/assets/theme-tokens.json")).themes[replay.theme], replay.theme);
  } else if (replay?.scene === "rich-text") {
    sample = JSON.parse(await readFile(replay.textRunSample, "utf8"));
    assert.equal(sample.width, replay.width, "Text run sample width");
    assert.equal(sample.height, replay.height, "Text run sample height");
  }
  if (sample) {
    // Only screenshot fixtures replace frame commands. The server has no sample route.
    await cdp.send("Page.addScriptToEvaluateOnNewDocument", {
      source: `(${showPrimitiveSample.toString()})(${JSON.stringify(sample.commands)});`,
    });
  } else if (replay?.scene === "glass") {
    const tokens = (await api("/assets/theme-tokens.json")).themes[replay.theme];
    const fixture = glassSample(tokens, replay.width, replay.height);
    await cdp.send("Page.addScriptToEvaluateOnNewDocument", {
      source: `(${installGlassSample.toString()})(${JSON.stringify(fixture)});`,
    });
  } else if (replay?.scene === "images") {
    await cdp.send("Page.addScriptToEvaluateOnNewDocument", { source: `(${installImageSample.toString()})();` });
  }
  await navigate(appQuery());
  await until("real Wasm and boot module", () =>
    responses("/pkg/vf_web_bg.wasm").some(entry => entry.status === 200) &&
    responses("/boot.js").some(entry => entry.status === 200));
  await until("browser event stream", () => responses(`${branchPath()}/events`).some(entry => entry.status === 200));
  if (replay) {
    const enter = () => pressKey(cdp, "Enter", 13);
    const verifyLayout = replay.scene === "session" && replay.fontScale === 1.3 && [320, 390].includes(replay.width);
    // Auto glass turns solid when a frame takes longer than the display interval, which depends
    // on host load. Scenes pin the material so their pixels do not.
    if (replay.scene !== "glass") await setGlassMode("translucent");
    if (replay.fontScale > 1 && !verifyLayout) await applyFontScale(replay.fontScale);
    if (replay.scene === "glass") {
      await checkGlassSample();
    } else if (replay.scene === "images") {
      await checkImageSample(otherSession);
    } else if (sample) {
      const op = replay.scene === "primitives" ? "icon" : "text_run";
      await until("sample frame", () => evaluate(`globalThis.harnessObservations?.frame?.scene.commands
        .some(item => item.op === ${JSON.stringify(op)}) ?? false`));
    } else if (replay.scene === "dock") {
      // A trusted workspace plugin adds one `composer.dock` row.
      const plugin = join(workspace, ".vf", "plugins", "demo-dock");
      await mkdir(plugin, { recursive: true });
      await writeFile(join(plugin, "plugin.toml"), `id = "demo-dock"
version = "1.0"
capabilities = ["L0"]
[[view]]
id = "hint"
title = "Hint"
spec = { slot = { slot = "composer_dock" }, root = { kind = "text", value = "Lint is clean on this branch" } }
`);
      await navigate(appQuery());
      const dockText = "Lint is clean on this branch";
      await until("dock row or trust dialog", async () => await canvasText(dockText) || await hit("dialog:approve"));
      if (await hit("dialog:approve")) await commandTriggered("trust_plugin", () => click("dialog:approve"));
      await until("dock row", () => canvasText(dockText));
      await prompt("What changed?", "Fixture reply 1", enter);
    } else if (replay.scene === "sessions-scroll") {
      await prompt("What changed?", "Fixture reply 1", enter);
      await checkSessionListScroll();
    } else if (replay.scene === "long-title") {
      await prompt(longTitle, "Fixture reply 1", enter);
      await checkLongTitleEllipsis();
    } else if (replay.scene === "sessions-rename") {
      await prompt("What changed?", "Fixture reply 1", enter);
      await checkRenameKeepsRows();
    } else if (replay.scene === "stream-glass") {
      await checkStreamGlass(enter);
    } else if (replay.scene === "stream") {
      await submitPrompt("What changed?", enter);
      const answer = replayFrameText(replay.streamFrame);
      await until(answer, () => canvasText(answer));
      assert((await readBranch()).run, "The captured stream must still be running");
    } else {
      const input = verifyLayout ? "snapshot verification ".repeat(12).trimEnd() : "What changed?";
      await prompt(input, "Fixture reply 1", enter);
      if (verifyLayout) {
        await capture(cdp, screenshotsDir, "session-unscaled", replay, addr.session);
        const before = await fontLayout();
        await applyFontScale(replay.fontScale);
        const after = await fontLayout();
        assert(before.lines.length && after.lines.length, "Missing the layout proof text");
        assert(after.lines.every(line => line.size > before.lines[0].size), "Wasm did not enlarge the transcript");
        assert.notDeepEqual(after.lines.map(line => line.text), before.lines.map(line => line.text), "Transcript did not reflow");
        assert(Object.entries(after.hits).some(([id, rect]) => {
          const previous = before.hits[id];
          return previous && JSON.stringify(rect) !== JSON.stringify(previous);
        }), "Wasm hit regions did not move");
        console.log("PASS Wasm font scale changes line breaks and hit regions");
      }
      if (replay.scene === "drawer") {
        await focusComposer();
        await cdp.send("Input.insertText", { text: "/tree" });
        await enter();
        await until("visible Tree panel", () => hit("panel:toggle", "sidebar.right"));
      }
    }
    if (!["images", "glass", "stream-glass"].includes(replay.scene)) {
      const png = await capture(cdp, screenshotsDir, replay.scene, replay, addr.session);
      if (replay.verifyDefaultScale) {
        await applyFontScale(1);
        const scaled = await capture(cdp, screenshotsDir, replay.scene, replay, addr.session);
        assert(png.equals(scaled), "Explicit font scale 1 changed the screenshot bytes");
        console.log("PASS font scale 1 preserves the screenshot bytes");
      }
    }
    if (replay.scene === "session") await assertIslandShadow();
    if (sample) {
      const readPixels = points => evaluate(`(${readCanvasPixels.toString()})(${JSON.stringify(points)})`);
      if (replay.scene === "rich-text") await checkTextRunSample(readPixels, sample.commands);
      else await checkPrimitiveSample(readPixels, sample.probes);
    }
    await assertNoSqueezedText();
    assert.deepEqual(mockErrors, []);
    assert.deepEqual(consoleErrors, [], "browser console.error calls");
    assert.deepEqual(pageErrors, [], "unhandled page errors");
    console.log(`PASS scene ${replay.scene}`);
    return;
  }
  await prompt("First browser prompt", "Fixture reply 1");
  await until("streaming token", () => evaluate("harnessObservations.events.some(event => event.type === 'token_delta' && event.delta.includes('Fixture reply 1'))"));
  await until("context usage", async () => (await readBranch()).usage?.used === 40);
  await assertHostIslands();
  await checkSessionList();
  assert(requests[0].some(message => message.role === "system" && message.content === system));

  const surfacePath = "/plugins/demo-surface/surfaces/panel.html";
  const primarySurface = { version: "1.0", text: "First workspace surface", color: "rgb(17, 23, 31)" };
  const otherSurface = { version: "2.0", text: "Second workspace surface", color: "rgb(72, 86, 104)" };
  const reloadedSurface = { version: "1.1", text: "Reloaded workspace surface", color: "rgb(33, 61, 94)" };
  async function installSurface(root, { version, text, color }) {
    const plugin = join(root, ".vf", "plugins", "demo-surface");
    const surfaces = join(plugin, "surfaces");
    await mkdir(surfaces, { recursive: true });
    await writeFile(join(plugin, "plugin.toml"), `id = "demo-surface"
version = "${version}"
capabilities = ["L0", "L4"]
[[view]]
id = "panel"
title = "Demo Surface"
spec = { slot = { slot = "sidebar_right" }, root = { kind = "surface", surface_id = "panel", entrypoint = "${surfacePath}" } }
`);
    await writeFile(join(surfaces, "panel.html"), `<!doctype html><title>Demo Surface</title>
<link rel="stylesheet" href="./panel.css">
<script type="module" src="./panel.mjs"></script>
<p>${text}</p>`);
    await writeFile(join(surfaces, "panel.css"), `body { color: ${color}; }`);
    await writeFile(join(surfaces, "panel.mjs"), `addEventListener("message", event => {
  if (event.source === parent && event.data?.kind === "vf:init_port") {
    event.ports[0].postMessage({
      kind: "ready", surface: "demo-surface",
      text: document.querySelector("p").textContent, color: getComputedStyle(document.body).color,
    });
  }
});`);
  }
  function surfaceRegistration(branch) {
    return branch.plugins.find(entry => entry.plugin_id === "demo-surface");
  }
  async function openSurface({ text, color }) {
    if (!await evaluate("Boolean(document.querySelector('.vf-surface-frame'))")) {
      await click("panel:select_tab", "sidebar.right|demo-surface/panel");
    }
    await until(text, () => evaluate(`harnessObservations.ready.some(message =>
      message.surface === "demo-surface" && message.text === ${JSON.stringify(text)} &&
      message.color === ${JSON.stringify(color)})`));
  }
  const findAsset = (session, name) => [...network.values()].find(record => record.status === 200 &&
    new URL(record.url).pathname.startsWith(`/surfaces/${session}/`) &&
    new URL(record.url).pathname.endsWith(`/demo-surface/${name}`));

  await Promise.all([installSurface(workspace, primarySurface), installSurface(otherWorkspace, otherSurface)]);
  await navigate(appQuery());
  const discovered = surfaceRegistration(await readBranch());
  assert.equal(discovered?.needs_trust, true, JSON.stringify(discovered));
  await commandTriggered("trust_plugin", () => click("dialog:approve"));
  await openSurface(primarySurface);
  const assets = await Promise.all(["panel.html", "panel.css", "panel.mjs"].map(async name =>
    (await until(`HTTP 200 for ${name}`, () => findAsset(addr.session, name))).url));
  const scope = new URL(assets[0]).pathname.split("/")[3];
  assert.notEqual(scope, "local");
  const unauthenticated = await fetch(base + branchPath(), {
    headers: { authorization: `Bearer ${scope}` }, signal: AbortSignal.timeout(5000),
  });
  assert.equal(unauthenticated.status, 401, "surface ticket must not authenticate branch API requests");

  const otherQuery = `/?${new URLSearchParams(otherSession)}`;
  const otherBranch = `/v1/sessions/${otherSession.session}/branches/${otherSession.branch}`;
  await navigate(otherQuery);
  const otherRegistration = surfaceRegistration(await api(otherBranch));
  assert.equal(otherRegistration?.needs_trust, true, "trust must stay in the first workspace");
  assert.notEqual(otherRegistration.content_hash, discovered.content_hash);
  assert.equal((await pageApi(`${surfacePath}?session=${otherSession.session}`)).status, 403);
  await commandTriggered("trust_plugin", () => click("dialog:approve"));
  await openSurface(otherSurface);
  const otherAsset = await until("second workspace surface asset", () => findAsset(otherSession.session, "panel.html"));
  for (const [asset, from, to] of [
    [otherAsset.url, otherSession.session, addr.session],
    [assets[0], addr.session, otherSession.session],
  ]) {
    const crossed = new URL(asset).pathname.replace(`/surfaces/${from}/`, `/surfaces/${to}/`);
    assert.equal((await pageApi(crossed)).status, 403, "a surface ticket must stay in its workspace");
  }
  await navigate(appQuery());
  await openSurface(primarySurface);
  await click("ring0:toggle_host_menu");
  await click("health_pop:toggle_healthy");
  await click("health_pop:toggle_overflow", "demo-surface");
  await commandTriggered("toggle_plugin_disabled", () => click("ring0:disable_plugin", "demo-surface"));
  await until("disabled iframe removed", () => evaluate("!document.querySelector('.vf-surface-frame')"));
  for (const asset of assets) {
    assert.equal((await pageApi(asset)).status, 403);
  }
  assert.equal((await readBranch()).plugins.find(entry => entry.plugin_id === "demo-surface").disabled, true);

  await click("ring0:toggle_host_menu");
  await focusComposer();
  await cdp.send("Input.insertText", { text: "Draft kept through sign-in" });
  await until("unsent draft", () =>
    evaluate("document.getElementById('vf-composer').value === 'Draft kept through sign-in'"));
  const listen = new URL(base).host;
  await stop(state.server);
  assert.equal(await startHarness(listen), base);
  assert.equal((await pageApi(branchPath())).status, 401, "restart must invalidate the browser ticket");
  await until("session probe rejected after restart", () =>
    responses("/recovery/theme.css").some(record => record.status === 401));
  await until("sign-in guidance", () => canvasText("Sign in through Recovery"));
  assert.equal(await evaluate("document.getElementById('vf-composer').value"), "Draft kept through sign-in");
  await browserLogin("/recovery?" + new URLSearchParams(addr));
  await navigate(appQuery());
  const afterRestart = await readBranch();
  assert.equal(afterRestart.usage.used, 40);
  assert.equal(afterRestart.plugins.find(entry => entry.plugin_id === "demo-surface").disabled, true);
  assert.equal((await pageApi(`${surfacePath}?session=${addr.session}`)).status, 403);
  await prompt("Second browser prompt", "Fixture reply 2");
  assert(requests[1].some(message => message.role === "system" && message.content === system));
  assert.equal((await readBranch()).nodes.filter(node => node.kind === "config").length, 1);

  await click("ring0:toggle_host_menu");
  await click("health_pop:toggle_overflow", "demo-surface");
  await commandTriggered("toggle_plugin_disabled", () => click("ring0:enable_plugin", "demo-surface"));
  await click("ring0:toggle_host_menu");
  await openSurface(primarySurface);

  const previousHash = surfaceRegistration(await readBranch()).content_hash;
  await installSurface(workspace, reloadedSurface);
  await click("ring0:toggle_host_menu");
  await click("health_pop:toggle_healthy");
  await commandTriggered("reload_plugin", () => click("ring0:reload_plugin"));
  const pending = await until("reload awaiting trust for the changed plugin", async () => {
    const plugin = surfaceRegistration(await readBranch());
    return plugin?.needs_trust && plugin.content_hash !== previousHash && plugin;
  });
  await commandTriggered("trust_plugin", () => click("dialog:approve"));
  await until("plugin reload settled in the browser", () => evaluate(`harnessObservations.events.some(event =>
    event.type === "doc_patch" && event.scope === "plugin_reload" && event.plugin_id === "demo-surface" &&
    event.value.status === "succeeded" && event.value.content_hash === ${JSON.stringify(pending.content_hash)})`));
  await until("new plugin active in the branch", async () => {
    const plugin = surfaceRegistration(await readBranch());
    return plugin?.needs_trust === false && plugin.content_hash === pending.content_hash;
  });
  await navigate(appQuery());
  await openSurface(reloadedSurface);
  assert.equal(surfaceRegistration(await api(otherBranch)).content_hash, otherRegistration.content_hash);

  await commandTriggered("set_stage_layout", async () => {
    await pressChord(cdp, "g", 71);
    await click("gallery:select", "2");
    await click("gallery:apply");
  });
  assert.deepEqual((await readBranch()).stage_layout, { source: "builtin", template_id: "workbench" });

  await commandTriggered("fork", () => click("tree:fork"));
  addr.branch = await until("fork selected in browser", async () => {
    const branch = await evaluate("new URL(location.href).searchParams.get('branch')");
    return branch && branch !== "main" && branch;
  });
  const branches = (await readBranch()).branches.map(branch => branch.id);
  assert(branches.includes("main") && branches.includes(addr.branch));

  const recoveryPath = `/recovery?${new URLSearchParams(addr)}`;
  await navigate(recoveryPath);
  assert(await evaluate("document.body.textContent.includes('demo-surface')"));
  for (const label of ["Open app", "Safe app"]) {
    const preserved = await evaluate(`[...document.links].find(link => link.textContent === ${JSON.stringify(label)}).href`);
    assert.equal(new URL(preserved).searchParams.get("session"), addr.session);
    assert.equal(new URL(preserved).searchParams.get("branch"), addr.branch);
  }
  const reset = await evaluate(`(() => {
    const form = document.querySelector('form[action^="/recovery/stage-layout/reset"]');
    return { action: form.action, fields: [...new FormData(form)] };
  })()`);
  const postReset = (fields) => pageApi(reset.action, {
    method: "POST", redirect: "manual", headers: { "content-type": "application/x-www-form-urlencoded" },
    body: new URLSearchParams(fields).toString(),
  });
  assert.equal((await postReset(reset.fields.map(([key, value]) => [key, key === "nonce" ? "wrong" : value]))).status, 403);
  const resetResponse = await evaluate(`(async () => {
    const response = await fetch(${JSON.stringify(reset.action)}, {
      method: 'POST', body: new URLSearchParams(${JSON.stringify(reset.fields)})
    });
    return { url: response.url, redirected: response.redirected, status: response.status };
  })()`);
  assert.equal(resetResponse.status, 200);
  assert(resetResponse.redirected);
  assert(responses("/recovery/stage-layout/reset").some(record => record.status === 303),
    "valid layout reset should return 303");

  await navigate(appQuery());
  assert.equal((await readBranch()).stage_layout.template_id, "default");
  await prompt("Write the rollback fixture", "Fixture reply 4");
  // The third turn earns the session one generated title. Wait for it, so later captures show it.
  await until("generated session title", async () => {
    const listed = await pageApi("/v1/sessions");
    return listed.status === 200 &&
      JSON.parse(listed.body).sessions.some(session => session.title === "Fixture title");
  });
  await until("island shows the generated title", () => evaluate("harnessObservations.frame.title === 'Fixture title'"));
  assert.equal(titles.length, 1, "one title request");
  await assertBuiltinCardIcon();
  await assertNoSqueezedText();
  assert.equal(await readFile(join(workspace, "fixture.txt"), "utf8"), "after\n");
  const writeNode = (await readBranch()).nodes.find(node => node.kind === "tool_call" && node.meta?.tool === "write");
  assert(writeNode, "model did not commit the tool call");
  await click("rollback:open", String(writeNode.id));
  await until("rollback preflight", () => responses(`${branchPath()}/rollback/preflight`).some(entry => entry.status === 200));
  // The scene exposes the apply hit region only after the review is armed.
  await commandTriggered("file_rollback", () => click("rollback:apply"));
  await until("restored file contents", async () => await readFile(join(workspace, "fixture.txt"), "utf8") === "before\n");

  async function typeModalText(text) {
    for (const ch of text) {
      await cdp.send("Input.dispatchKeyEvent", { type: "keyDown", key: ch, text: ch });
      await cdp.send("Input.dispatchKeyEvent", { type: "keyUp", key: ch });
    }
  }

  async function checkTeamMemberCopyAndProbe() {
    // 1. Trigger on-demand context cache probe from the usage pill on the active regular session.
    const probePath = `${branchPath()}/context/probe`;
    const probeBefore = responses(probePath).length;
    await click("composer:toggle_usage_popover");
    await until("context/probe 200 response", () =>
      responses(probePath).slice(probeBefore).some(entry => entry.status === 200));
    await click("composer:toggle_usage_popover");

    // 2. Create a team from the left sidebar '+' menu with a real brief.
    await click("sessions:new_menu");
    await click("ring0:open_create_team");
    await until("create team brief field", () => hit("team:create_brief_focus"));
    await typeModalText("Team browser e2e");
    await commandTriggered("create_team", () => click("team:create_submit"));
    await until("team view opened", () => hit("team:tab", "members"));
    const teamTitle = await evaluate("harnessObservations.frame?.title ?? ''");
    assert(teamTitle && teamTitle !== "New session", `unexpected team title: ${teamTitle}`);

    // 3. Switch back to regular session via sidebar, then switch back into team via sidebar.
    await click("sessions:open", addr.session);
    await until("regular session restored (team view closed)", async () => !(await hit("team:tab", "members")));
    const teamRow = await until("team row in /v1/sessions", async () => {
      const listed = await pageApi("/v1/sessions");
      if (listed.status !== 200) return null;
      return JSON.parse(listed.body).sessions.find(row => row.team && typeof row.team.id === "number") ?? null;
    });
    await click("sessions:open", teamRow.uid);
    await until("team view reopened from sidebar", () => hit("team:tab", "members"));

    // 4. Post to the team and verify the published post appears.
    await commandTriggered("post", async () => {
      await focusComposer();
      await cdp.send("Input.insertText", { text: "Check team delivery" });
      await click("composer:send");
    });
    await until("team post rendered", () => canvasText("Check team delivery"));

    // 5. Open read-only MemberView for the lead, then CopyPath into a new fine-grained session.
    await click("team:open_member", teamRow.uid);
    await until("read-only member view preserved after snapshot load", async () =>
      Boolean(await hit("member:back_to_team")) && Boolean(await canvasText("Read-only")));
    await until("copy-path button visible", () => hit("member:open_copy_dialog"));
    await click("member:open_copy_dialog");
    await until("copy-path confirm button", () => hit("member:copy_confirm"));
    await commandTriggered("copy_path", () => click("member:copy_confirm"));
    await until("navigated to new fine-grained session after copy_path", async () => {
      const cur = await evaluate("new URL(location.href).searchParams.get('session')");
      return Boolean(cur) && cur !== teamRow.uid && !(await hit("member:back_to_team"));
    });
    console.log("PASS team creation, sidebar navigation, member copy-path and context probe");
  }

  await capture(cdp, screenshotsDir, "harness-session");
  await checkTeamMemberCopyAndProbe();
  await navigate(recoveryPath);
  const revokeForm = 'form[action="/recovery/sessions/revoke-all"]';
  assert.equal(await evaluate("Boolean(document.querySelector('script'))"), false);
  assert(
    await evaluate(`Boolean(document.querySelector(${JSON.stringify(revokeForm)}))`),
    "revoke-all form must appear on Recovery",
  );
  await evaluate(`document.querySelector(${JSON.stringify(revokeForm)}).requestSubmit(); true`);
  await until("sign-in after session revocation", () =>
    evaluate("document.querySelector('h1')?.textContent === 'Sign in'"));
  assert(responses("/recovery/sessions/revoke-all").some(record => record.status === 303));
  assert.equal((await pageApi(branchPath())).status, 401);
  await browserLogin(recoveryPath);
  assert.equal((await pageApi(branchPath())).status, 200);

  assert.equal(titles.length, 1, "one title request");
  assert.deepEqual(mockErrors, []);
  assert.deepEqual(consoleErrors, [], "browser console.error calls");
  assert.deepEqual(pageErrors, [], "unhandled page errors");
  process.stdout.write("Harness browser checks passed\n");
}

if (import.meta.main) await main();
