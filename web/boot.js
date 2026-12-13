import init, { WasmClient } from "./pkg/vf_web.js";

const canvas = document.getElementById("vf-stage");
const ctx = canvas.getContext("2d");
const textarea = document.getElementById("vf-composer");
const surfacesRoot = document.getElementById("vf-surfaces");
const liveRegion = document.getElementById("vf-live-region");
const bootRing0 = document.getElementById("vf-boot-ring0");
const bootStatus = document.getElementById("vf-boot-status");

const params = new URLSearchParams(window.location.search);
const safeMode = params.get("safe") === "1";
const darkQuery = window.matchMedia("(prefers-color-scheme: dark)");
const reducedMotionQuery = window.matchMedia("(prefers-reduced-motion: reduce)");
const reducedTransparencyQuery = window.matchMedia("(prefers-reduced-transparency: reduce)");
const realNow = Performance.prototype.now.bind(performance);
const macKeyboard = navigator.platform.includes("Mac");

let client = null;
let eventSource = null;
let addressLoad = null;
let addressGeneration = 0;
let reconnectTimer = null;
let frameTimer = null;
let frameRaf = null;
let reconnectSeconds = 1;
let scheduledWidthCorrection = null;
let imeComposing = false;
let securityDialogOpen = false;
const MAX_IFRAME_QUEUE = 64;
const surfaceFrames = new Map();
const measuredKeys = new Set();
const MAX_SCENE_IMAGES = 16;
const MAX_BITMAP_EDGE = 512;
const INLINE_IMAGE_TYPES = new Set(["image/png", "image/jpeg", "image/webp", "image/gif"]);
const sceneImages = new Map();
let loadingSceneImages = false;
let canLoadImages = false;
let sceneImageRevision = 0;
let glassMode = "auto";
let themePreference = "system";
let glassCache = null;

function effectiveDark() {
  if (themePreference === "dark") return true;
  if (themePreference === "light") return false;
  return darkQuery.matches;
}
let glassFrameBudget = null;
let glassLastCost = 0;
let glassWarmupFrames = 0;
let glassSlowStreak = 0;
let autoGlassTooSlow = false;
const SANS_FONT = 'system-ui, -apple-system, "Segoe UI", sans-serif';
const MONO_FONT = 'ui-monospace, "SF Mono", Menlo, Consolas, monospace';
const fontMetricsCache = new Map();

function fontCapHeight(c, size) {
  const key = c.font;
  let cap = fontMetricsCache.get(key);
  if (cap === undefined) {
    const m = c.measureText("H");
    cap = (typeof m.actualBoundingBoxAscent === "number" && m.actualBoundingBoxAscent > 0)
      ? m.actualBoundingBoxAscent
      : size * 0.72;
    if (fontMetricsCache.size >= 256) fontMetricsCache.clear();
    fontMetricsCache.set(key, cap);
  }
  return cap;
}

function canvasFont(size, mono, weight, italic) {
  return `${italic ? "italic " : ""}${weight} ${size}px ${mono ? MONO_FONT : SANS_FONT}`;
}

function seedTextWidths() {
  const ascii = Array.from({ length: 95 }, (_, index) => String.fromCodePoint(0x20 + index)).join("");
  const chars = ascii + "…·—–→←↑↓⌘⇧⌥⏎✓×−中😀";
  const glyphs = [...chars];
  const size = 100;
  const faces = [];
  ctx.save();
  try {
    for (const mono of [false, true]) {
      for (const weight of [400, 500, 600]) {
        ctx.font = canvasFont(size, mono, weight, false);
        const advances = glyphs.map(glyph => ctx.measureText(glyph).width);
        faces.push({ mono, weight, size_px: size, chars, advances });
      }
    }
  } finally {
    ctx.restore();
  }
  client.set_measured_widths_json(jsonBody({ faces }));
}

// Icon outlines on a 16 px grid as [stroke, fill] SVG path data. The ids match `IconId` in vf-gpui.
const ICON_PATHS = {
  sidebar: ["M5 3h6a2.75 2.75 0 0 1 2.75 2.75v4.5a2.75 2.75 0 0 1-2.75 2.75h-6a2.75 2.75 0 0 1-2.75-2.75v-4.5a2.75 2.75 0 0 1 2.75-2.75zM6.25 3v10", ""],
  inspector: ["M5 3h6a2.75 2.75 0 0 1 2.75 2.75v4.5a2.75 2.75 0 0 1-2.75 2.75h-6a2.75 2.75 0 0 1-2.75-2.75v-4.5a2.75 2.75 0 0 1 2.75-2.75zM9.75 3v10", ""],
  plus: ["M8 3.5v9M3.5 8h9", ""],
  compose: ["M13 8.75v2.5A1.75 1.75 0 0 1 11.25 13h-6.5A1.75 1.75 0 0 1 3 11.25v-6.5A1.75 1.75 0 0 1 4.75 3h2.5M10.9 2.6l2.5 2.5-4.9 4.9-2.8.3.3-2.8z", ""],
  chev_down: ["M4.5 6.25 8 9.75l3.5-3.5", ""],
  chev_right: ["M6.25 4.5 9.75 8l-3.5 3.5", ""],
  chev_left: ["M9.75 4.5 6.25 8l3.5 3.5", ""],
  branch: ["M3.25 3.75a1.5 1.5 0 1 0 3 0a1.5 1.5 0 1 0-3 0zM3.25 12.25a1.5 1.5 0 1 0 3 0a1.5 1.5 0 1 0-3 0zM9.75 5.25a1.5 1.5 0 1 0 3 0a1.5 1.5 0 1 0-3 0zM4.75 5.25v5.5M11.25 6.75c0 2.75-6.5 1.25-6.5 4", ""],
  fork: ["M3 3.5a1.5 1.5 0 1 0 3 0a1.5 1.5 0 1 0-3 0zM10 3.5a1.5 1.5 0 1 0 3 0a1.5 1.5 0 1 0-3 0zM6.5 12.5a1.5 1.5 0 1 0 3 0a1.5 1.5 0 1 0-3 0zM4.5 5v1c0 2 3.5 1.75 3.5 3.75V11M11.5 5v1c0 2-3.5 1.75-3.5 3.75", ""],
  check: ["M3.5 8.5l3 3 6-7", ""],
  check_circle: ["M2.25 8a5.75 5.75 0 1 0 11.5 0a5.75 5.75 0 1 0-11.5 0zM5.5 8.25l1.75 1.75L10.6 6.2", ""],
  x: ["M4.25 4.25l7.5 7.5M11.75 4.25l-7.5 7.5", ""],
  shield: ["M8 2.25l4.75 1.75v3.75c0 2.9-2 4.9-4.75 6-2.75-1.1-4.75-3.1-4.75-6V4z", ""],
  shield_check: ["M8 2.25l4.75 1.75v3.75c0 2.9-2 4.9-4.75 6-2.75-1.1-4.75-3.1-4.75-6V4zM5.9 8l1.5 1.5 2.8-3", ""],
  lifebuoy: ["M2.25 8a5.75 5.75 0 1 0 11.5 0a5.75 5.75 0 1 0-11.5 0zM5.75 8a2.25 2.25 0 1 0 4.5 0a2.25 2.25 0 1 0-4.5 0zM4 4l2.4 2.4M12 4 9.6 6.4M4 12l2.4-2.4M12 12 9.6 9.6", ""],
  plugins: ["M3.75 2.5h2a1.25 1.25 0 0 1 1.25 1.25v2a1.25 1.25 0 0 1-1.25 1.25h-2a1.25 1.25 0 0 1-1.25-1.25v-2a1.25 1.25 0 0 1 1.25-1.25zM3.75 9h2a1.25 1.25 0 0 1 1.25 1.25v2a1.25 1.25 0 0 1-1.25 1.25h-2a1.25 1.25 0 0 1-1.25-1.25v-2a1.25 1.25 0 0 1 1.25-1.25zM10.25 9h2a1.25 1.25 0 0 1 1.25 1.25v2a1.25 1.25 0 0 1-1.25 1.25h-2a1.25 1.25 0 0 1-1.25-1.25v-2a1.25 1.25 0 0 1 1.25-1.25zM11.25 2.1l2.65 2.65-2.65 2.65L8.6 4.75z", ""],
  arrow_down: ["M8 3.25v9.5M4 8.75l4 4 4-4", ""],
  stop: ["", "M6.25 4.5h3.5a1.75 1.75 0 0 1 1.75 1.75v3.5a1.75 1.75 0 0 1-1.75 1.75h-3.5a1.75 1.75 0 0 1-1.75-1.75v-3.5a1.75 1.75 0 0 1 1.75-1.75z"],
  terminal: ["M4.5 3h7a2.5 2.5 0 0 1 2.5 2.5v5a2.5 2.5 0 0 1-2.5 2.5h-7a2.5 2.5 0 0 1-2.5-2.5v-5a2.5 2.5 0 0 1 2.5-2.5zM5 6.5 7 8l-2 1.5M8.75 10h2.25", ""],
  file: ["M4 3.75A1.25 1.25 0 0 1 5.25 2.5H9l3 3v6.75a1.25 1.25 0 0 1-1.25 1.25h-5.5A1.25 1.25 0 0 1 4 12.25zM9 2.5v3h3", ""],
  file_plus: ["M4 3.75A1.25 1.25 0 0 1 5.25 2.5H9l3 3v6.75a1.25 1.25 0 0 1-1.25 1.25h-5.5A1.25 1.25 0 0 1 4 12.25zM9 2.5v3h3M8 7.75v3.5M6.25 9.5h3.5", ""],
  pencil: ["M10.6 2.9l2.5 2.5-7.1 7.1-3 .5.5-3zM9.2 4.3l2.5 2.5", ""],
  eye: ["M1.75 8S4.1 3.75 8 3.75 14.25 8 14.25 8 11.9 12.25 8 12.25 1.75 8 1.75 8zM6.1 8a1.9 1.9 0 1 0 3.8 0a1.9 1.9 0 1 0-3.8 0z", ""],
  undo: ["M5.5 3.25 2.75 6l2.75 2.75M2.75 6h6.5a3.5 3.5 0 0 1 0 7h-3", ""],
  copy: ["M7.5 5.5h4a2 2 0 0 1 2 2v4a2 2 0 0 1-2 2h-4a2 2 0 0 1-2-2v-4a2 2 0 0 1 2-2zM3 10.25v-6A1.25 1.25 0 0 1 4.25 3h6", ""],
  more: ["", "M2.4 8a1.1 1.1 0 1 0 2.2 0a1.1 1.1 0 1 0-2.2 0zM6.9 8a1.1 1.1 0 1 0 2.2 0a1.1 1.1 0 1 0-2.2 0zM11.4 8a1.1 1.1 0 1 0 2.2 0a1.1 1.1 0 1 0-2.2 0z"],
  spark: ["M7.25 2.5l1.3 3.45L12 7.25 8.55 8.55 7.25 12 5.95 8.55 2.5 7.25l3.45-1.3zM12.25 10.5v3M10.75 12h3", ""],
  chip: ["M6 4h4a2 2 0 0 1 2 2v4a2 2 0 0 1-2 2h-4a2 2 0 0 1-2-2v-4a2 2 0 0 1 2-2zM6.25 1.75V4M9.75 1.75V4M6.25 12v2.25M9.75 12v2.25M1.75 6.25H4M1.75 9.75H4M12 6.25h2.25M12 9.75h2.25", ""],
  logout: ["M6.5 13H4.25A1.25 1.25 0 0 1 3 11.75v-7.5A1.25 1.25 0 0 1 4.25 3H6.5M10 5l3 3-3 3M13 8H6.5", ""],
  warning: ["M8 2.6 14 13H2zM8 6.5v3.25", "M7.4 11.25a.6 .6 0 1 0 1.2 0a.6 .6 0 1 0-1.2 0z"],
  clock: ["M2.25 8a5.75 5.75 0 1 0 11.5 0a5.75 5.75 0 1 0-11.5 0zM8 4.75V8l2.1 1.5", ""],
  sliders: ["M2.5 5h4M9.5 5h4M2.5 11h2M7.5 11h6M6.5 5a1.5 1.5 0 1 0 3 0a1.5 1.5 0 1 0-3 0zM4.5 11a1.5 1.5 0 1 0 3 0a1.5 1.5 0 1 0-3 0z", ""],
  image: ["M4.75 3h6.5a2.25 2.25 0 0 1 2.25 2.25v5.5a2.25 2.25 0 0 1-2.25 2.25h-6.5a2.25 2.25 0 0 1-2.25-2.25v-5.5a2.25 2.25 0 0 1 2.25-2.25zM5 6.5a1 1 0 1 0 2 0a1 1 0 1 0-2 0zM3 11.5l3.25-3 2.5 2 2-1.5 2.5 2.25", ""],
  user: ["M5.5 5.5a2.5 2.5 0 1 0 5 0a2.5 2.5 0 1 0-5 0zM3 13.25c.6-2.4 2.6-3.6 5-3.6s4.4 1.2 5 3.6", ""],
  globe: ["M2.25 8a5.75 5.75 0 1 0 11.5 0a5.75 5.75 0 1 0-11.5 0zM2.25 8h11.5M8 2.25c2 2 2 9.5 0 11.5M8 2.25c-2 2-2 9.5 0 11.5", ""],
  box: ["M8 2.25l5.25 2.9v5.7L8 13.75l-5.25-2.9v-5.7zM2.75 5.15 8 8l5.25-2.85M8 8v5.75", ""],
  pause: ["M5.75 4v8M10.25 4v8", ""],
};
const icons = new Map(Object.entries(ICON_PATHS).map(([id, [stroke, fill]]) =>
  [id, { stroke: stroke && new Path2D(stroke), fill: fill && new Path2D(fill) }]));

function createInstanceOpPrefix() {
  if (globalThis.crypto && typeof globalThis.crypto.randomUUID === "function") {
    return globalThis.crypto.randomUUID();
  }
  if (globalThis.crypto && typeof globalThis.crypto.getRandomValues === "function") {
    const bytes = new Uint8Array(16);
    globalThis.crypto.getRandomValues(bytes);
    return Array.from(bytes, (b) => b.toString(16).padStart(2, "0")).join("");
  }
  return `${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 12)}`;
}

const instanceOpPrefix = createInstanceOpPrefix();

// Wasm exports a `u64` as a `BigInt`, which `JSON.stringify` refuses. Every request body goes
// through this so a revision or a cursor is always written as a JSON integer.
function jsonBody(value) {
  return JSON.stringify(value, (_key, v) => (typeof v === "bigint" ? Number(v) : v));
}

console.assert(jsonBody({ rev: 7n, nested: [1n] }) === '{"rev":7,"nested":[1]}', "jsonBody must write BigInt as a number");

function localClock() {
  const offsetMs = -new Date().getTimezoneOffset() * 60000;
  return { localMs: Date.now() + offsetMs, offsetMs };
}

function recoveryUrl(session, branch) {
  const url = new URL("/recovery", window.location.origin);
  if (session) url.searchParams.set("session", session);
  if (session && branch) url.searchParams.set("branch", branch);
  return url.pathname + url.search;
}

const bootRecovery = bootRing0?.querySelector('a[href="/recovery"]');
if (bootRecovery) bootRecovery.href = recoveryUrl(params.get("session"), params.get("branch") || "main");

function syncUrlLocation(sessionUid, branchId) {
  if (bootRecovery) bootRecovery.href = recoveryUrl(sessionUid, branchId);
  if (!window.history || typeof window.history.replaceState !== "function") return;
  const url = new URL(window.location.href);
  if (sessionUid) {
    url.searchParams.set("session", sessionUid);
  }
  if (branchId && branchId !== "main") {
    url.searchParams.set("branch", branchId);
  } else {
    url.searchParams.delete("branch");
  }
  window.history.replaceState(null, "", `${url.pathname}${url.search}${url.hash}`);
}

function isSafeSurfaceEntrypoint(ep) {
  if (typeof ep !== "string" || ep.length === 0 || ep.length > 512) return false;
  if (/[\x00-\x1f\x7f]/.test(ep)) return false;
  if (
    ep.startsWith("/v1/") ||
    ep.startsWith("/blob") ||
    ep.startsWith("/recovery") ||
    ep.includes(":") ||
    ep.includes("//") ||
    ep.includes("..") ||
    ep.includes("?") ||
    ep.includes("#") ||
    ep.includes("\\")
  ) {
    return false;
  }
  if (!ep.startsWith("/plugins/")) return false;
  const rest = ep.slice("/plugins/".length);
  const idx = rest.indexOf("/surfaces/");
  return idx > 0 && !rest.slice(0, idx).includes("/") && rest.slice(idx + "/surfaces/".length).length > 0;
}

function scheduleRender(widthCorrection = false) {
  if (!client) return;
  if (scheduledWidthCorrection !== null) {
    scheduledWidthCorrection &&= widthCorrection;
    return;
  }
  scheduledWidthCorrection = widthCorrection;
  window.requestAnimationFrame(() => {
    const widthCorrection = scheduledWidthCorrection;
    scheduledWidthCorrection = null;
    renderFrame(widthCorrection);
  });
}

function renderFrame(widthCorrection) {
  if (!client || !ctx) return;
  const started = realNow();
  const w = window.innerWidth;
  const h = window.innerHeight;
  const dpr = window.devicePixelRatio || 1;
  if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
    canvas.width = Math.round(w * dpr);
    canvas.height = Math.round(h * dpr);
  }

  let frame;
  try {
    client.set_now_ms(Math.floor(performance.now()));
    const clock = localClock();
    client.set_local_clock_ms(clock.localMs, clock.offsetMs);
    const rawFrame = client.render_frame_json(w, h, dpr);
    frame = JSON.parse(rawFrame);
  } catch (err) {
    console.error("render_frame failed", err);
    return;
  }
  document.title = frame.title || "VF Harness";
  securityDialogOpen = Boolean(frame.security_dialog_open);
  if (liveRegion && typeof frame.live_announcement === "string" && frame.live_announcement.length > 0) {
    liveRegion.textContent = "";
    liveRegion.textContent = frame.live_announcement;
  }
  window.clearTimeout(frameTimer);
  frameTimer = null;
  if (frameRaf !== null) {
    window.cancelAnimationFrame(frameRaf);
    frameRaf = null;
  }
  if (typeof frame.next_timer_ms === "number" && frame.next_timer_ms > 0) {
    if (frame.next_timer_ms <= 20) {
      frameRaf = window.requestAnimationFrame(() => {
        frameRaf = null;
        dispatchAndExecute({ type: "tick", now_ms: Math.floor(performance.now()) });
      });
    } else {
      frameTimer = window.setTimeout(() => {
        frameTimer = null;
        dispatchAndExecute({ type: "tick", now_ms: Math.floor(performance.now()) });
      }, frame.next_timer_ms);
    }
  }

  ctx.save();
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);

  syncSceneImages(frame.scene.commands);
  const missingWidths = [];
  const glassCost = drawScene(frame.scene.commands, dpr, missingWidths);
  ctx.restore();
  if (glassMode === "auto" && glassCache && glassCost != null) {
    glassLastCost = glassCost;
    checkGlassBudget();
  }

  if (missingWidths.length > 0) {
    try {
      client.set_measured_widths_json(jsonBody({ strings: missingWidths }));
      if (!widthCorrection) scheduleRender(true);
    } catch (err) {
      console.error("set_measured_widths failed", err);
    }
  }

  canvas.style.cursor = frame.scene.cursor || "default";
  syncDomAnchors(frame);
  for (const intent of frame.intents || []) {
    executeIntent(intent).catch((err) => console.error("frame intent failed", err));
  }
}

function dropSceneImage(hash, entry) {
  sceneImages.delete(hash);
  entry.controller?.abort();
  entry.bitmap?.close();
  sceneImageRevision += 1;
}

function clearSceneImages() {
  for (const [hash, entry] of sceneImages) dropSceneImage(hash, entry);
}

function syncSceneImages(commands) {
  if (!canLoadImages || addressLoad) return;
  let visible;
  for (const cmd of commands) {
    if (cmd.op === "image" && typeof cmd.hash === "string" &&
        cmd.hash.length === 64 && !/[^0-9a-f]/.test(cmd.hash)) {
      visible ??= new Set();
      visible.add(cmd.hash);
      if (visible.size === MAX_SCENE_IMAGES) break;
    }
  }
  for (const [hash, entry] of sceneImages) {
    if (!visible?.has(hash)) dropSceneImage(hash, entry);
  }
  if (!visible) return;
  for (const hash of visible) {
    if (!sceneImages.has(hash)) sceneImages.set(hash, { state: "queued" });
  }
  if (sceneImages.size > 0) void loadSceneImages();
}

async function decodeSceneImage(blob) {
  const source = await createImageBitmap(blob);
  const edge = Math.max(source.width, source.height);
  if (edge <= MAX_BITMAP_EDGE) return source;
  try {
    return await createImageBitmap(source, {
      resizeWidth: Math.max(1, Math.round(source.width * MAX_BITMAP_EDGE / edge)),
      resizeHeight: Math.max(1, Math.round(source.height * MAX_BITMAP_EDGE / edge)),
      resizeQuality: "high",
    });
  } finally {
    source.close();
  }
}

// Read one blob at a time so only one original is being decoded or resized.
async function loadSceneImages() {
  if (loadingSceneImages) return;
  loadingSceneImages = true;
  try {
    for (const [hash, entry] of sceneImages) {
      if (entry.state !== "queued") continue;
      entry.state = "loading";
      const controller = new AbortController();
      entry.controller = controller;
      try {
        const res = await fetch(`/blob/${hash}`, {
          mode: "same-origin", credentials: "same-origin", redirect: "error", signal: controller.signal,
        });
        if (!res.ok || !INLINE_IMAGE_TYPES.has(res.headers.get("content-type"))) {
          entry.state = "failed";
          continue;
        }
        const blob = await res.blob();
        if (sceneImages.get(hash) !== entry) continue;
        const bitmap = await decodeSceneImage(blob);
        if (sceneImages.get(hash) === entry) {
          entry.bitmap = bitmap;
          entry.state = "ready";
        } else {
          bitmap.close();
        }
      } catch (_) {
        entry.state = "failed";
      } finally {
        entry.controller = null;
        if (sceneImages.get(hash) === entry) {
          sceneImageRevision += 1;
          scheduleRender();
        }
      }
    }
  } finally {
    loadingSceneImages = false;
  }
}

function drawSceneImage(c, { hash, rect }) {
  const entry = sceneImages.get(hash);
  if (entry?.bitmap) {
    const { bitmap } = entry;
    const scale = Math.min(rect.w / bitmap.width, rect.h / bitmap.height);
    const w = bitmap.width * scale;
    const h = bitmap.height * scale;
    c.drawImage(bitmap, rect.x + (rect.w - w) / 2, rect.y + (rect.h - h) / 2, w, h);
    return;
  }
  const style = getComputedStyle(canvas);
  c.save();
  c.strokeStyle = style.getPropertyValue("--sep").trim();
  c.lineWidth = 1;
  drawRoundedRect(c, rect, 8);
  c.stroke();
  if (!entry || entry.state === "failed") {
    const size = Math.min(20, rect.w, rect.h);
    drawIcon(c, {
      id: "image", color: style.getPropertyValue("--ink-3").trim(), stroke: 1.5,
      rect: { x: rect.x + (rect.w - size) / 2, y: rect.y + (rect.h - size) / 2, w: size, h: size },
    });
  }
  c.restore();
}

function traceRoundedRect(c, rect, radius) {
  const r = Math.min(radius, rect.w * 0.5, rect.h * 0.5);
  if (r <= 0) {
    c.rect(rect.x, rect.y, rect.w, rect.h);
  } else {
    c.roundRect(rect.x, rect.y, rect.w, rect.h, r);
  }
}

function drawRoundedRect(c, rect, radius) {
  c.beginPath();
  traceRoundedRect(c, rect, radius);
}

const GLASS_PAD = 22;
const GLASS_DOWNSAMPLE = 10;
const GLASS_FILTER_SUPPORTED = (() => {
  try {
    const probe = document.createElement("canvas").getContext("2d");
    if (!probe || !("filter" in probe)) return false;
    probe.filter = "blur(2px)";
    return probe.filter === "blur(2px)";
  } catch (_) {
    return false;
  }
})();
const GLASS_STYLE = {
  light: {
    tint: {
      thin: "rgba(250, 252, 254, 0.42)",
      regular: "rgba(250, 252, 254, 0.58)",
      thick: "rgba(249, 250, 252, 0.84)",
    },
    edge: ["rgba(255, 255, 255, 0.95)", "rgba(255, 255, 255, 0.30)"],
    hair: "rgba(21, 26, 31, 0.10)",
    solidBg: "#FFFFFF",
    solidSep: "rgba(21, 26, 31, 0.14)",
    saturation: 1.6,
    regular: [[0.5, 1, 0.10], [4, 14, 0.09]],
    thick: [[1, 2, 0.10], [14, 40, 0.17]],
    shadow: "13, 23, 32",
  },
  dark: {
    tint: {
      thin: "rgba(41, 46, 52, 0.40)",
      regular: "rgba(39, 44, 49, 0.56)",
      thick: "rgba(34, 39, 44, 0.84)",
    },
    edge: ["rgba(255, 255, 255, 0.22)", "rgba(255, 255, 255, 0.05)"],
    hair: "rgba(0, 0, 0, 0.42)",
    solidBg: "#21252A",
    solidSep: "rgba(255, 255, 255, 0.14)",
    saturation: 1.5,
    regular: [[0.5, 1, 0.40], [6, 18, 0.34]],
    thick: [[1, 2, 0.40], [16, 44, 0.50]],
    shadow: "0, 0, 0",
  },
};

export function setGlassMode(mode) {
  if (!["auto", "translucent", "solid"].includes(mode) || mode === glassMode) return;
  glassMode = mode;
  autoGlassTooSlow = false;
  glassWarmupFrames = 0;
  glassSlowStreak = 0;
  scheduleRender();
}

function checkGlassBudget() {
  if (glassFrameBudget === null) {
    glassFrameBudget = 0;
    requestAnimationFrame(() => {
      const first = document.timeline.currentTime;
      requestAnimationFrame(() => {
        glassFrameBudget = document.timeline.currentTime - first;
        checkGlassBudget();
      });
    });
    return;
  }
  if (glassMode !== "auto" || !glassCache || reducedTransparencyQuery.matches || glassFrameBudget <= 0) {
    return;
  }
  if (glassWarmupFrames < 3) {
    glassWarmupFrames += 1;
    return;
  }
  const threshold = Math.max(glassFrameBudget, 16.0) * 1.5;
  if (glassLastCost > threshold) {
    glassSlowStreak += 1;
    if (glassSlowStreak >= 5 && !autoGlassTooSlow) {
      autoGlassTooSlow = true;
      scheduleRender();
    }
  } else {
    glassSlowStreak = 0;
  }
}

function sampleGlass(rect, dpr, saturation) {
  const x = Math.max(0, Math.floor((rect.x - GLASS_PAD) * dpr));
  const y = Math.max(0, Math.floor((rect.y - GLASS_PAD) * dpr));
  const right = Math.min(canvas.width, Math.ceil((rect.x + rect.w + GLASS_PAD) * dpr));
  const bottom = Math.min(canvas.height, Math.ceil((rect.y + rect.h + GLASS_PAD) * dpr));
  const w = right - x;
  const h = bottom - y;
  if (w <= 0 || h <= 0) return null;
  const buffer = document.createElement("canvas");
  if (GLASS_FILTER_SUPPORTED) {
    const scale = 0.5;
    buffer.width = Math.max(1, Math.ceil((w / dpr) * scale));
    buffer.height = Math.max(1, Math.ceil((h / dpr) * scale));
    const sample = buffer.getContext("2d");
    sample.imageSmoothingQuality = "high";
    sample.filter = `blur(${Math.round(GLASS_PAD * scale)}px) saturate(${saturation})`;
    sample.drawImage(canvas, x, y, w, h, 0, 0, buffer.width, buffer.height);
    sample.filter = "none";
    return { buffer, x: x / dpr, y: y / dpr, w: w / dpr, h: h / dpr };
  }
  buffer.width = Math.max(1, Math.ceil(w / dpr / GLASS_DOWNSAMPLE));
  buffer.height = Math.max(1, Math.ceil(h / dpr / GLASS_DOWNSAMPLE));
  const sample = buffer.getContext("2d", { willReadFrequently: true });
  sample.imageSmoothingQuality = "high";
  sample.drawImage(canvas, x, y, w, h, 0, 0, buffer.width, buffer.height);
  // Adjust saturation on the small sample so the same material works without Canvas filters.
  const pixels = sample.getImageData(0, 0, buffer.width, buffer.height);
  const { data } = pixels;
  for (let i = 0; i < data.length; i += 4) {
    const gray = data[i] * 0.213 + data[i + 1] * 0.715 + data[i + 2] * 0.072;
    data[i] = gray + saturation * (data[i] - gray);
    data[i + 1] = gray + saturation * (data[i + 1] - gray);
    data[i + 2] = gray + saturation * (data[i + 2] - gray);
  }
  sample.putImageData(pixels, 0, 0);
  return { buffer, x: x / dpr, y: y / dpr, w: w / dpr, h: h / dpr };
}

// Each glass surface samples the same content before any overlay is painted.
function drawScene(commands, dpr, missingWidths) {
  let firstGlass = commands.findIndex((cmd) => cmd.op === "glass");
  if (firstGlass === -1) {
    for (let i = 0; i < commands.length; i += 1) {
      drawCommand(ctx, commands[i], missingWidths);
    }
    glassCache = null;
    return null;
  }
  // Keep any contiguous push_layer / push_clip right before the first glass on the overlay side
  // so backdrop sampling always reads untransformed content.
  let firstOverlay = firstGlass;
  while (
    firstOverlay > 0 &&
    (commands[firstOverlay - 1].op === "push_layer" || commands[firstOverlay - 1].op === "push_clip")
  ) {
    firstOverlay -= 1;
  }
  for (let i = 0; i < firstOverlay; i += 1) {
    drawCommand(ctx, commands[i], missingWidths);
  }

  const glassStart = realNow();
  const properties = getComputedStyle(canvas);
  const darkNow = effectiveDark();
  const style = GLASS_STYLE[darkNow ? "dark" : "light"];
  const translucent = glassMode === "translucent" ||
    (glassMode === "auto" && !reducedTransparencyQuery.matches && !autoGlassTooSlow);
  const backdrops = new Map();
  if (translucent) {
    // The scene keys each surface by the content its sample can see, so content that changes
    // elsewhere, such as a streamed reply below the islands, keeps the samples.
    const key = `${canvas.width}x${canvas.height}@${dpr}:${darkNow}:${sceneImageRevision}`;
    const previous = glassCache?.key === key ? glassCache.backdrops : null;
    for (let i = firstOverlay; i < commands.length; i += 1) {
      const cmd = commands[i];
      if (cmd.op !== "glass") continue;
      const area = glassArea(cmd);
      if (!backdrops.has(area)) {
        backdrops.set(area, previous?.get(area) ?? sampleGlass(cmd.rect, dpr, style.saturation));
      }
    }
    glassCache = { key, backdrops };
  } else {
    glassCache = null;
  }
  const glass = { properties, style, backdrops, dpr };
  for (let i = firstOverlay; i < commands.length; i += 1) {
    drawCommand(ctx, commands[i], missingWidths, glass);
  }
  return realNow() - glassStart;
}

function glassArea({ rect, backdrop }) {
  return `${backdrop}:${rect.x},${rect.y},${rect.w},${rect.h}`;
}

function drawGlass(c, cmd, { style, backdrops }) {
  const { rect, radius, tier } = cmd;
  const backdrop = backdrops.get(glassArea(cmd));
  // Both materials keep the outside shadow, so a surface keeps its elevation when Auto turns solid.
  for (const [offset_y, blur, opacity] of style[tier] ?? []) {
    drawShadow(c, { rect, radius, offset_y, blur, color: `rgba(${style.shadow}, ${opacity})` });
  }
  if (!backdrop) {
    c.save();
    drawRoundedRect(c, rect, radius);
    c.fillStyle = style.solidBg;
    c.fill();
    c.strokeStyle = style.solidSep;
    c.lineWidth = 0.75;
    drawRoundedRect(c, { x: rect.x - 0.25, y: rect.y - 0.25, w: rect.w + 0.5, h: rect.h + 0.5 }, radius + 0.25);
    c.stroke();
    c.restore();
    return;
  }
  c.save();
  drawRoundedRect(c, rect, radius);
  c.clip();
  c.imageSmoothingQuality = "high";
  c.drawImage(backdrop.buffer, backdrop.x, backdrop.y, backdrop.w, backdrop.h);
  c.fillStyle = style.tint[tier] ?? style.tint.regular;
  c.fillRect(rect.x, rect.y, rect.w, rect.h);
  c.restore();
  const [top, bottom] = style.edge;
  drawGradientStroke(c, { rect, radius, top, bottom });
  // Crisp 0.5 px outer hairline matching --glass-hair in tokens.css.
  c.save();
  c.strokeStyle = style.hair;
  c.lineWidth = 0.5;
  drawRoundedRect(c, { x: rect.x - 0.25, y: rect.y - 0.25, w: rect.w + 0.5, h: rect.h + 0.5 }, radius + 0.25);
  c.stroke();
  c.restore();
}

// Canvas shadows ignore the transform, so blur and offsets are scaled to device pixels here.
function drawShadow(c, { rect, radius, offset_y: offsetY, blur, color }) {
  const scale = c.getTransform().a;
  // A Gaussian with sigma = blur / 2 has no visible tail past three sigma.
  const reach = blur * 1.5 + Math.abs(offsetY) + 1;
  // Paint the shape outside the clip and move only its shadow back.
  const shift = rect.w + 2 * reach;
  c.save();
  c.beginPath();
  c.rect(rect.x - reach, rect.y - reach, rect.w + 2 * reach, rect.h + 2 * reach);
  traceRoundedRect(c, rect, radius);
  c.clip("evenodd");
  c.shadowColor = color;
  c.shadowBlur = blur * scale;
  c.shadowOffsetX = shift * scale;
  c.shadowOffsetY = offsetY * scale;
  c.fillStyle = "#000";
  drawRoundedRect(c, { ...rect, x: rect.x - shift }, radius);
  c.fill();
  c.restore();
}

function drawGradientFill(c, { rect, top, bottom }) {
  const gradient = c.createLinearGradient(0, rect.y, 0, rect.y + rect.h);
  gradient.addColorStop(0, top);
  gradient.addColorStop(1, bottom);
  c.fillStyle = gradient;
  c.fillRect(rect.x, rect.y, rect.w, rect.h);
}

function drawGradientStroke(c, { rect, radius, top, bottom }) {
  const gradient = c.createLinearGradient(0, rect.y, 0, rect.y + rect.h);
  gradient.addColorStop(0, top);
  gradient.addColorStop(1, bottom);
  c.fillStyle = gradient;
  drawRoundedRect(c, rect, radius);
  if (rect.w > 2 && rect.h > 2) {
    const inner = { x: rect.x + 1, y: rect.y + 1, w: rect.w - 2, h: rect.h - 2 };
    traceRoundedRect(c, inner, Math.max(0, radius - 1));
  }
  c.fill("evenodd");
}

function drawIcon(c, { id, rect, color, stroke }) {
  const paths = icons.get(id);
  if (!paths) throw new Error(`Unknown icon ${id}`);
  const scale = Math.min(rect.w, rect.h) / 16;
  c.save();
  c.translate(rect.x + (rect.w - 16 * scale) / 2, rect.y + (rect.h - 16 * scale) / 2);
  c.scale(scale, scale);
  c.strokeStyle = color;
  c.fillStyle = color;
  c.lineWidth = stroke;
  c.lineCap = "round";
  c.lineJoin = "round";
  if (paths.stroke) c.stroke(paths.stroke);
  if (paths.fill) c.fill(paths.fill);
  c.restore();
}

function drawText(c, cmd, missingWidths) {
  c.font = canvasFont(cmd.size, cmd.mono, cmd.weight, cmd.italic);
  c.fillStyle = cmd.color;
  let y;
  if (cmd.baseline != null) {
    y = cmd.baseline;
  } else {
    const lh = cmd.line_height > 0 ? cmd.line_height : cmd.size;
    const cap = fontCapHeight(c, cmd.size);
    y = cmd.y + (lh + cap) * 0.5;
  }
  c.textBaseline = "alphabetic";
  // Canvas squeezes glyphs to meet a maxWidth argument, so text that does not fit ends in an
  // ellipsis instead.
  c.fillText(cmd.max_width == null ? cmd.text : fitText(c, cmd.text, cmd.max_width), cmd.x, y);
  if (missingWidths.length < 64 && cmd.text.length > 0 && cmd.text.length < 120) {
    const key = `${cmd.size}|${cmd.mono ? 1 : 0}|${cmd.weight}|${cmd.text}`;
    if (!measuredKeys.has(key)) {
      if (measuredKeys.size >= 2048) {
        measuredKeys.clear();
      }
      measuredKeys.add(key);
      missingWidths.push({
        text: cmd.text,
        size_px: cmd.size,
        mono: cmd.mono,
        weight: cmd.weight,
        width: c.measureText(cmd.text).width,
      });
    }
  }
}

const fittedText = new Map();

// Half a pixel of overflow stays invisible, so such text keeps every character.
function fitText(c, text, maxWidth) {
  const key = `${c.font}|${maxWidth}|${text}`;
  let fitted = fittedText.get(key);
  if (fitted !== undefined) return fitted;
  fitted = text;
  if (c.measureText(text).width > maxWidth + 0.5) {
    const chars = Array.from(text);
    const width = count => c.measureText(`${chars.slice(0, count).join("").trimEnd()}…`).width;
    let low = 0;
    let high = chars.length - 1;
    while (low < high) {
      const mid = Math.ceil((low + high) / 2);
      if (width(mid) <= maxWidth) low = mid;
      else high = mid - 1;
    }
    fitted = width(low) <= maxWidth ? `${chars.slice(0, low).join("").trimEnd()}…` : "";
  }
  if (fittedText.size >= 2048) fittedText.clear();
  fittedText.set(key, fitted);
  return fitted;
}

function drawCommand(c, cmd, missingWidths, glass) {
  switch (cmd.op) {
    case "push_clip":
      c.save();
      c.beginPath();
      c.rect(cmd.rect.x, cmd.rect.y, cmd.rect.w, cmd.rect.h);
      c.clip();
      break;
    case "pop_clip":
      c.restore();
      break;
    case "push_layer":
      c.save();
      if (cmd.alpha < 1) c.globalAlpha *= Math.max(0, cmd.alpha);
      if (cmd.offset_x || cmd.offset_y) c.translate(cmd.offset_x, cmd.offset_y);
      if (cmd.scale !== 1) {
        c.translate(cmd.origin_x, cmd.origin_y);
        c.scale(cmd.scale, cmd.scale);
        c.translate(-cmd.origin_x, -cmd.origin_y);
      }
      break;
    case "pop_layer":
      c.restore();
      break;
    case "fill_rect":
      c.fillStyle = cmd.color;
      drawRoundedRect(c, cmd.rect, cmd.radius);
      c.fill();
      break;
    case "stroke_rect":
      c.save();
      c.strokeStyle = cmd.color;
      c.lineWidth = cmd.width;
      if (cmd.dashed) c.setLineDash([4, 3]);
      drawRoundedRect(c, cmd.rect, cmd.radius);
      c.stroke();
      c.restore();
      break;
    case "line":
      c.strokeStyle = cmd.color;
      c.lineWidth = cmd.width;
      c.beginPath();
      c.moveTo(cmd.x1, cmd.y1);
      c.lineTo(cmd.x2, cmd.y2);
      c.stroke();
      break;
    case "text":
      drawText(c, cmd, missingWidths);
      break;
    case "text_run":
      if (cmd.background) {
        c.fillStyle = cmd.background.color;
        drawRoundedRect(c, cmd.background.rect, 4.0);
        c.fill();
      }
      drawText(c, cmd, missingWidths);
      break;
    case "image":
      drawSceneImage(c, cmd);
      break;
    case "glass":
      drawGlass(c, cmd, glass);
      break;
    case "shadow":
      drawShadow(c, cmd);
      break;
    case "gradient_fill":
      drawGradientFill(c, cmd);
      break;
    case "gradient_stroke":
      drawGradientStroke(c, cmd);
      break;
    case "path": {
      const path = new Path2D(cmd.d);
      if (cmd.stroke == null) {
        c.fillStyle = cmd.color;
        c.fill(path);
      } else {
        c.save();
        c.strokeStyle = cmd.color;
        c.lineWidth = cmd.stroke;
        c.lineCap = "round";
        c.lineJoin = "round";
        c.stroke(path);
        c.restore();
      }
      break;
    }
    case "icon":
      drawIcon(c, cmd);
      break;
    case "spinner": {
      c.save();
      c.strokeStyle = cmd.color;
      c.lineWidth = 1.5;
      const start = (cmd.phase_deg * Math.PI) / 180;
      c.beginPath();
      c.arc(cmd.cx, cmd.cy, cmd.radius, start, start + Math.PI * 1.4);
      c.stroke();
      c.restore();
      break;
    }
  }
}

function deliverToSurfaceEntry(entry, msg) {
  if (!entry) return;
  if (securityDialogOpen || !entry.port) {
    if (entry.queue.length >= MAX_IFRAME_QUEUE) {
      entry.queue.shift();
      entry.overflowed = true;
    }
    entry.queue.push(msg);
    return;
  }
  entry.port.postMessage(msg);
}

function flushSurfaceQueue(entry) {
  if (!entry || !entry.port || securityDialogOpen) return;
  if (entry.overflowed) {
    entry.port.postMessage({ kind: "resync" });
  }
  while (entry.queue.length > 0) {
    entry.port.postMessage(entry.queue.shift());
  }
  entry.overflowed = false;
}

function extractPluginIdFromEntrypoint(ep) {
  const prefix = "/plugins/";
  if (!ep.startsWith(prefix)) return "";
  const rest = ep.slice(prefix.length);
  const idx = rest.indexOf("/surfaces/");
  return idx > 0 ? rest.slice(0, idx) : "";
}

function syncDomAnchors(frame) {
  let composerAnchor = null;
  const activeSurfaceIds = new Set();

  for (const anchor of frame.scene.dom_anchors) {
    if (anchor.kind.kind === "composer_textarea") {
      composerAnchor = anchor;
    } else if (anchor.kind.kind === "surface_iframe") {
      const ep = anchor.kind.entrypoint;
      if (!isSafeSurfaceEntrypoint(ep)) continue;
      const top = Math.max(frame.scene.host.safe_bottom, anchor.rect.y);
      const bottom = anchor.rect.y + anchor.rect.h;
      const height = Math.max(0, bottom - top);
      const visible = anchor.visible && !securityDialogOpen && anchor.rect.w > 0 && height >= 16;

      activeSurfaceIds.add(anchor.id);
      const url = new URL(ep, window.location.origin);
      const session = client.active_session_uid();
      if (session) url.searchParams.set("session", session);
      let entry = surfaceFrames.get(anchor.id);
      if (entry && entry.iframe.src !== url.href) {
        entry.port?.close();
        entry.iframe.remove();
        surfaceFrames.delete(anchor.id);
        entry = null;
      }
      if (!entry && visible) {
        const iframe = document.createElement("iframe");
        iframe.className = "vf-surface-frame";
        iframe.setAttribute("sandbox", "allow-scripts");
        iframe.referrerPolicy = "no-referrer";
        iframe.src = url.href;
        entry = {
          iframe,
          surfaceId: anchor.kind.surface_id || "",
          pluginId: extractPluginIdFromEntrypoint(ep),
          port: null,
          queue: [],
          overflowed: false,
        };
        iframe.addEventListener("load", () => {
          if (!iframe.contentWindow) return;
          entry.port?.close();
          const channel = new MessageChannel();
          entry.port = channel.port1;
          channel.port1.start();
          iframe.contentWindow.postMessage({ kind: "vf:init_port" }, "*", [channel.port2]);
          flushSurfaceQueue(entry);
        });
        surfacesRoot.appendChild(iframe);
        surfaceFrames.set(anchor.id, entry);
      }
      if (entry) {
        const iframe = entry.iframe;
        iframe.style.display = visible ? "block" : "none";
        iframe.style.left = `${anchor.rect.x}px`;
        iframe.style.top = `${top}px`;
        iframe.style.width = `${anchor.rect.w}px`;
        iframe.style.height = `${height}px`;
        const isInert = Boolean(anchor.inert) || securityDialogOpen;
        iframe.style.pointerEvents = isInert ? "none" : "auto";
        iframe.inert = isInert;
        if (isInert) {
          iframe.setAttribute("inert", "");
        } else {
          iframe.removeAttribute("inert");
        }
        if (!securityDialogOpen) {
          flushSurfaceQueue(entry);
        }
      }
    }
  }

  for (const [id, entry] of surfaceFrames.entries()) {
    if (!activeSurfaceIds.has(id)) {
      if (entry.port && entry.port.close) {
        entry.port.close();
      }
      entry.iframe.remove();
      surfaceFrames.delete(id);
    }
  }

  if (composerAnchor && composerAnchor.visible && !frame.composer_disabled) {
    const top = composerAnchor.rect.y;
    const height = Math.max(0, composerAnchor.rect.h);
    if (height >= 16) {
      textarea.style.display = "block";
      textarea.style.left = `${composerAnchor.rect.x}px`;
      textarea.style.top = `${top}px`;
      textarea.style.width = `${composerAnchor.rect.w}px`;
      textarea.style.height = `${height}px`;
      textarea.style.color = frame.composer_theme.foreground;
      textarea.style.fontFamily = frame.composer_theme.font_sans;
      textarea.style.fontSize = `${frame.composer_theme.font_size_px}px`;
      textarea.style.lineHeight = `${frame.composer_theme.line_height_px}px`;
      textarea.placeholder = frame.composer_placeholder;
      textarea.disabled = false;
      // During a layout move the textarea keeps its final rect and only its clip animates, so
      // the draft, caret, selection, undo stack and focus stay in place (section 14.5).
      const clip = frame.composer_clip;
      if (clip) {
        const t = Math.max(0, clip.y - top);
        const l = Math.max(0, clip.x - composerAnchor.rect.x);
        const b = Math.max(0, top + height - (clip.y + clip.h));
        const r = Math.max(0, composerAnchor.rect.x + composerAnchor.rect.w - (clip.x + clip.w));
        textarea.style.clipPath = `inset(${t}px ${r}px ${b}px ${l}px)`;
      } else {
        textarea.style.clipPath = "none";
      }
      if (!imeComposing && textarea.value !== frame.composer_text) {
        textarea.value = frame.composer_text;
      }
      return;
    }
  }
  textarea.disabled = true;
  textarea.style.display = "none";
}

async function dispatchAndExecute(uiEvent) {
  if (!client) return;
  let intents = [];
  try {
    client.set_now_ms(Math.floor(performance.now()));
    const rawIntents = client.dispatch_ui_event_json(jsonBody(uiEvent));
    intents = JSON.parse(rawIntents);
  } catch (err) {
    console.error("dispatch_ui_event failed", err);
    return;
  }
  scheduleRender();
  const generation = addressGeneration;
  for (const intent of intents) {
    await executeIntent(intent, generation);
  }
}

function branchPath(sessionUid, branchId) {
  return `/v1/sessions/${encodeURIComponent(sessionUid)}/branches/${encodeURIComponent(branchId || "main")}`;
}

function requireSignIn(generation) {
  if (!client || generation !== addressGeneration) return;
  addressGeneration += 1;
  canLoadImages = false;
  clearSceneImages();
  closeEventStream();
  client.set_connection_error("Sign in through Recovery. Your draft is preserved.");
  scheduleRender();
}

async function getText(url) {
  try {
    const res = await fetch(url);
    return { ok: res.ok, status: res.status, text: await res.text() };
  } catch (err) {
    return { ok: false, status: 0, text: jsonBody({ code: "transport", message: String(err) }) };
  }
}

function errorMessage(text, status) {
  try {
    const parsed = JSON.parse(text);
    if (parsed && parsed.message) return parsed.message;
  } catch (_) {}
  return status ? `HTTP ${status}` : "request failed";
}

// Sends a command whose answer a dedicated handler settles instead of the action response path.
async function sendSettledCommand(command, settle) {
  const generation = addressGeneration;
  const { status, data } = await postJsonWithStatus("/v1/commands", command);
  const ok = Boolean(data) && status >= 200 && status < 300 && !data.code && data.status !== "rejected";
  const body = data ? jsonBody(data) : jsonBody({ code: "transport", message: "Request failed" });
  try {
    settle(ok, body);
  } catch (err) {
    console.error("settle command failed", err);
  }
  if (status === 401) requireSignIn(generation);
  scheduleRender();
}

async function sendCommand(command) {
  const sentFrom = addressGeneration;
  const { status, data: resp } = await postJsonWithStatus("/v1/commands", command);
  if (client) {
    if (command && (command.type === "prompt" || command.type === "steer")) {
      const ok = Boolean(
        resp &&
          (status === 0 || (status >= 200 && status < 300)) &&
          !resp.code &&
          resp.status !== "rejected",
      );
      const retrySameOp =
        !ok &&
        (!resp ||
          status === 0 ||
          status >= 500 ||
          resp.code === "internal" ||
          /^http_5\d\d$/.test(resp.code || ""));
      const message = !resp
        ? "Request failed"
        : resp.message || (resp.code ? `Request failed (${resp.code})` : "");
      try {
        client.handle_prompt_response_json(
          jsonBody({
            op_id: command.op || "",
            ok,
            retry_same_op: retrySameOp,
            message,
            run_id: typeof resp?.run === "number" ? resp.run : null,
          }),
        );
        scheduleRender();
      } catch (err) {
        console.error("handle_prompt_response failed", err);
      }
      if (status === 401) requireSignIn(sentFrom);
      return resp;
    }
    const effective = resp || {
      status: "rejected",
      code: "transport",
      message: "Request failed",
    };
    try {
      client.handle_action_response_json(jsonBody(effective));
      if (sentFrom === addressGeneration && !addressLoad && effective.status === "stale_view" && command.addr &&
          command.addr.session === client.active_session_uid() &&
          command.addr.branch === client.active_branch_id()) {
        await loadBranchSnapshot(command.addr.session, command.addr.branch);
      }
      scheduleRender();
    } catch (err) {
      console.error("handle_action_response failed", err);
    }
  }
  if (status === 401) requireSignIn(sentFrom);
  return resp;
}

async function loadBranchSnapshot(sessionUid, branchId) {
  if (!client || !sessionUid) return false;
  const branch = branchId || "main";
  if (sessionUid !== client.active_session_uid()) {
    canLoadImages = false;
    clearSceneImages();
  }
  addressLoad?.abort();
  const load = new AbortController();
  load.target = { session: sessionUid, branch };
  addressLoad = load;
  addressGeneration += 1;
  closeEventStream();
  client.begin_address_load();
  client.set_connection_reconnecting(1);
  scheduleRender();
  try {
    const resp = await fetch(
      `/v1/sessions/${encodeURIComponent(sessionUid)}/branches/${encodeURIComponent(branch)}`,
      { signal: load.signal },
    );
    if (addressLoad !== load) return false;
    if (resp.ok) {
      const snapText = await resp.text();
      if (addressLoad !== load) return false;
      const snap = JSON.parse(snapText);
      if (snap.addr?.session !== sessionUid || snap.addr?.branch !== branch) {
        throw new Error("Snapshot address did not match the selected branch");
      }
      const snapshotLastSeq = Math.max(0, Math.floor(Number(snap.last_seq) || 0));
      client.load_snapshot_json(snapText);
      canLoadImages = true;
      const uid = client.active_session_uid() || sessionUid;
      const bid = client.active_branch_id() || branch;
      syncUrlLocation(uid, bid);
      connectEventStream(uid, bid, snapshotLastSeq);
      // The next frame reads the session list. Rust keeps one read in flight at a time.
      dispatchAndExecute({ type: "sessions_stale" });
      scheduleRender();
      return true;
    }
    if (resp.status === 401) {
      requireSignIn(addressGeneration);
    } else {
      client.set_connection_error(`HTTP ${resp.status}`);
    }
  } catch (err) {
    if (addressLoad !== load) return false;
    console.error("loadBranchSnapshot failed", err);
    client.set_connection_error(String(err));
  } finally {
    if (addressLoad === load) addressLoad = null;
  }
  scheduleRender();
  return false;
}

async function executeIntent(intent, intentGeneration = addressGeneration) {
  const activeSid = client ? client.active_session_uid() : "";
  const activeBid = client ? client.active_branch_id() : "main";

  switch (intent.kind) {
    case "focus_composer":
      requestAnimationFrame(() => {
        if (!textarea.disabled && !securityDialogOpen) textarea.focus({ preventScroll: true });
      });
      break;
    case "navigate_url":
      if (typeof intent.url === "string" && /^\/(?![\/\\])/.test(intent.url)) {
        const target = new URL(intent.url, window.location.origin);
        if (target.pathname === "/recovery") {
          window.location.assign(recoveryUrl(activeSid, activeBid));
        } else if (target.pathname === "/") {
          const current = new URL(window.location.href);
          for (const [k, v] of current.searchParams.entries()) {
            if (k !== "safe" && !target.searchParams.has(k)) {
              target.searchParams.set(k, v);
            }
          }
          window.location.assign(`${target.pathname}${target.search}${target.hash}`);
        } else {
          window.location.assign(intent.url);
        }
      }
      break;
    case "open_target":
      if (intent.target_kind === "url" && typeof intent.target === "string") {
        try {
          const u = new URL(intent.target);
          if (u.protocol === "https:" || u.protocol === "http:") {
            window.open(u.href, "_blank", "noopener,noreferrer");
          }
        } catch (_) {}
      }
      break;
    case "copy_text":
      if (navigator.clipboard && navigator.clipboard.writeText) {
        await navigator.clipboard.writeText(intent.text).catch(() => {});
      }
      break;
    case "submit":
      await sendCommand(intent.command);
      break;
    case "select_model": {
      const resp = await sendCommand(intent.command);
      if (resp && !resp.code && resp.status !== "rejected" && intent.session_uid && intent.branch_id) {
        await loadBranchSnapshot(intent.session_uid, intent.branch_id);
      }
      break;
    }
    case "set_context_config": {
      const resp = await sendCommand(intent.command);
      if (resp && !resp.code && resp.status !== "rejected" && intent.session_uid && intent.branch_id) {
        await loadBranchSnapshot(intent.session_uid, intent.branch_id);
      }
      break;
    }
    case "compact": {
      const resp = await sendCommand(intent.command);
      if (resp && !resp.code && resp.status !== "rejected" && intent.session_uid && intent.branch_id) {
        await loadBranchSnapshot(intent.session_uid, intent.branch_id);
      }
      break;
    }
    case "set_theme": {
      if (["system", "light", "dark"].includes(intent.preference)) {
        themePreference = intent.preference;
        document.documentElement.style.colorScheme =
          themePreference === "system" ? "" : themePreference;
        if (client) {
          client.set_dark_mode(effectiveDark());
          scheduleRender();
        }
      }
      break;
    }
    case "set_glass": {
      if (intent.mode === "auto" || intent.mode === "translucent" || intent.mode === "solid") {
        setGlassMode(intent.mode);
      }
      break;
    }
    case "sign_out": {
      addressGeneration += 1;
      canLoadImages = false;
      clearSceneImages();
      closeEventStream();
      try {
        await fetch("/auth/logout?app=true", {
          method: "POST",
          credentials: "same-origin",
        });
      } catch (_) {}
      if (client) {
        client.set_connection_error("Signed out. Sign in through Recovery; your draft is preserved.");
        scheduleRender();
      }
      break;
    }
    case "reconnect_stream": {
      const tid = client && client.active_team_id();
      if (tid != null) {
        await loadTeamSnapshot(Math.trunc(tid));
      } else if (activeSid) {
        await loadBranchSnapshot(activeSid, activeBid);
      }
      break;
    }
    case "open_team": {
      if (typeof intent.team_id === "number") {
        await loadTeamSnapshot(intent.team_id);
      }
      break;
    }
    case "open_member": {
      if (intent.session_uid) {
        await loadBranchSnapshot(intent.session_uid, "main");
      }
      break;
    }
    case "create_team": {
      const resp = await sendCommand(intent.command);
      if (resp && !resp.code && resp.status !== "rejected" && typeof resp.team === "number") {
        await loadTeamSnapshot(resp.team);
      }
      break;
    }
    case "team_post":
    case "team_command": {
      const resp = await sendCommand(intent.command);
      if (resp && !resp.code && resp.status !== "rejected" && typeof intent.team_id === "number") {
        await loadTeamSnapshot(intent.team_id, true);
      }
      break;
    }
    case "load_member_patch": {
      if (typeof intent.team_id !== "number" || !intent.session_uid) break;
      const url = `/v1/teams/${encodeURIComponent(String(intent.team_id))}/members/${encodeURIComponent(intent.session_uid)}/patch`;
      try {
        const resp = await fetch(url);
        const text = await resp.text();
        if (client) {
          client.set_team_member_patch(intent.team_id, intent.session_uid, resp.ok, text);
          scheduleRender();
        }
      } catch (err) {
        if (client) {
          client.set_team_member_patch(intent.team_id, intent.session_uid, false, String(err));
          scheduleRender();
        }
      }
      break;
    }
    case "copy_path": {
      const resp = await sendCommand(intent.command);
      if (resp && !resp.code && resp.status !== "rejected" && typeof resp.session === "string") {
        const nextBranch = typeof resp.branch === "string" && resp.branch ? resp.branch : "main";
        await loadBranchSnapshot(resp.session, nextBranch);
      } else if (client) {
        const msg = (resp && typeof resp.message === "string" && resp.message)
          ? resp.message
          : "Copy path failed.";
        client.report_copy_path_error(msg);
        scheduleRender();
      }
      break;
    }
    case "probe_context_cache": {
      if (!intent.session_uid || !intent.branch_id) break;
      const url = `/v1/sessions/${encodeURIComponent(intent.session_uid)}/branches/${encodeURIComponent(intent.branch_id)}/context/probe`;
      try {
        const resp = await fetch(url, {
          method: "POST",
          headers: { "content-type": "application/json" },
          body: JSON.stringify(intent.query || { head: null, handoff: false }),
        });
        if (resp.ok && client) {
          const raw = await resp.text();
          client.handle_context_probe_json(intent.session_uid, intent.branch_id, raw);
          scheduleRender();
        }
      } catch {
        // Non-fatal on-demand probe failure: omit cache reuse row.
      }
      break;
    }
    case "pick_attachments":
      openAttachmentPicker();
      break;
    case "stop_run":
      await sendCommand({
        type: "cancel",
        addr: { session: intent.session_uid, branch: intent.branch_id },
      });
      break;
    case "resolve_approval": {
      const resp = await sendCommand({
        type: "resolve",
        approval: intent.approval,
        decision: intent.decision,
      });
      const ok = Boolean(resp && !resp.code && resp.status !== "rejected");
      const message = !resp
        ? "Request failed"
        : resp.message || (resp.code ? `Request failed (${resp.code})` : "");
      await dispatchAndExecute({
        type: "approval_resolved",
        approval: intent.approval,
        decision: intent.decision,
        ok,
        message: message || null,
      });
      break;
    }
    case "checkout_branch":
      await loadBranchSnapshot(intent.session_uid, intent.branch_id);
      break;
    case "load_sessions":
      await loadSessionList();
      break;
    case "new_session": {
      const generation = addressGeneration;
      const { status, data: opened } = await postJsonWithStatus("/v1/sessions", { cwd: intent.cwd });
      if (generation !== addressGeneration) break;
      if (status === 401) {
        requireSignIn(generation);
      } else if (opened?.session) {
        await loadBranchSnapshot(opened.session, opened.branch || "main");
      } else {
        await dispatchAndExecute({
          type: "session_create_failed",
          message: opened?.message || (status ? `HTTP ${status}` : "The session could not be created."),
        });
      }
      break;
    }
    case "edit_session_title":
      editSessionTitle(intent);
      break;
    case "update_session":
      await updateSession(intent);
      break;
    case "fork_branch": {
      if (addressLoad || !client ||
          client.active_session_uid() !== intent.session_uid ||
          client.active_branch_id() !== intent.branch_id) break;
      const request = ++addressGeneration;
      const forkResp = await sendCommand({
        type: "fork",
        addr: { session: intent.session_uid, branch: intent.branch_id },
        op: intent.op_id,
        at: intent.node_id,
        name: intent.new_branch_name,
      });
      if (request === addressGeneration && forkResp?.branch && !forkResp.code) {
        await loadBranchSnapshot(intent.session_uid, forkResp.branch);
      }
      break;
    }
    case "move_head":
      await sendCommand({
        type: "move_head",
        addr: { session: intent.session_uid, branch: intent.branch_id },
        op: intent.op_id,
        to: intent.target_node_id,
        expected_rev: intent.expected_rev || 0,
      });
      break;
    case "host_command": {
      const command = intent.command;
      if (command?.type !== "action" || command.instance !== "host"
          || typeof command.action_id !== "string" || typeof command.op !== "string"
          || !Number.isSafeInteger(command.view_revision) || command.view_revision < 1) {
        break;
      }
      if (intentGeneration !== addressGeneration || addressLoad || !activeSid
          || command.addr?.session !== activeSid || command.addr?.branch !== activeBid) {
        client.set_connection_error("This action belongs to an earlier view. Refresh and try again.");
        scheduleRender();
        break;
      }
      await sendCommand(command);
      break;
    }
    case "stale_host_view":
      client.set_connection_error("This action needs a current view. Refresh and try again.");
      scheduleRender();
      break;
    case "set_stage_layout":
      await sendSettledCommand(
        {
          type: "set_stage_layout",
          addr: { session: intent.session_uid, branch: intent.branch_id },
          op: intent.op_id,
          layout: intent.layout,
        },
        (ok, body) => client.handle_stage_layout_response_json(intent.op_id, ok, body),
      );
      break;
    case "file_rollback":
      await sendSettledCommand(
        {
          type: "file_rollback",
          addr: { session: intent.session_uid, branch: intent.branch_id },
          op: intent.op_id,
          plan_id: intent.plan_id,
          plan_fp: intent.plan_fp,
          choices: intent.choices,
        },
        (ok, body) => client.handle_rollback_apply_response_json(intent.op_id, ok, body),
      );
      break;
    case "rollback_preflight":
    case "rollback_undo_preflight": {
      const query = new URLSearchParams();
      let route = "preflight";
      if (intent.kind === "rollback_preflight") {
        if (intent.anchor !== null && intent.anchor !== undefined) query.set("anchor", String(intent.anchor));
        query.set("tip", String(intent.tip));
      } else {
        route = "undo-preflight";
        query.set("record", String(intent.record));
      }
      const res = await getText(`${branchPath(intent.session_uid, intent.branch_id)}/rollback/${route}?${query}`);
      try {
        if (res.ok) {
          client.handle_rollback_plan_json(res.text);
        } else {
          client.handle_rollback_preflight_error(errorMessage(res.text, res.status));
        }
      } catch (err) {
        client.handle_rollback_preflight_error(String(err));
      }
      if (res.status === 401) requireSignIn(intentGeneration);
      scheduleRender();
      break;
    }
    case "rollback_diff": {
      const query = new URLSearchParams({
        plan: intent.plan_id,
        path: intent.path,
        from: intent.from,
        to: intent.to,
      });
      const res = await getText(`${branchPath(intent.session_uid, intent.branch_id)}/rollback/diff?${query}`);
      try {
        client.handle_rollback_diff_json(intent.path, intent.from, intent.to, res.ok, res.text);
      } catch (err) {
        console.error("rollback diff failed", err);
      }
      if (res.status === 401) requireSignIn(intentGeneration);
      scheduleRender();
      break;
    }
    case "fetch_compare_snapshot": {
      const res = await getText(branchPath(intent.session_uid, intent.branch_id));
      try {
        if (res.ok) {
          client.load_compare_snapshot_json(res.text);
        } else {
          client.handle_compare_snapshot_error(intent.branch_id, errorMessage(res.text, res.status));
        }
      } catch (err) {
        client.handle_compare_snapshot_error(intent.branch_id, String(err));
      }
      if (res.status === 401) requireSignIn(intentGeneration);
      scheduleRender();
      break;
    }
    case "download_blob":
      if (typeof intent.hash === "string" && /^[0-9a-zA-Z_-]+$/.test(intent.hash)) {
        const link = document.createElement("a");
        link.href = `/blob/${encodeURIComponent(intent.hash)}`;
        link.download = intent.file_name || intent.hash;
        link.rel = "noopener";
        document.body.appendChild(link);
        link.click();
        link.remove();
      }
      break;
    case "dispatch_action":
      if (intent.instance === "host") break;
      await sendCommand({
        type: "action",
        addr: { session: activeSid, branch: activeBid },
        op: intent.op_id,
        instance: intent.instance,
        view_revision: intent.view_revision,
        action_id: intent.action_id,
        input: intent.input,
      });
      break;
  }
}

async function loadSessionList() {
  const generation = addressGeneration;
  let page = null;
  try {
    const res = await fetch("/v1/sessions?limit=100");
    if (res.ok) page = await res.json();
    else if (res.status === 401) requireSignIn(generation);
  } catch (_) {}
  await dispatchAndExecute(page
    ? { type: "sessions_loaded", page, now_ms: Date.now() }
    : { type: "sessions_failed" });
}

async function updateSession({ session_uid: sessionUid, expected_meta_rev: expectedMetaRev, title, archived }) {
  const body = { expected_meta_rev: expectedMetaRev };
  if (title != null) body.title = title;
  if (archived != null) body.archived = archived;
  let res = null;
  let data = null;
  try {
    res = await fetch(`/v1/sessions/${encodeURIComponent(sessionUid)}`, {
      method: "PATCH",
      headers: { "content-type": "application/json" },
      body: jsonBody(body),
    });
    const text = await res.text();
    data = text ? JSON.parse(text) : null;
  } catch (_) {}
  if (res?.ok && data?.uid === sessionUid) {
    await dispatchAndExecute({ type: "session_updated", summary: data });
  } else {
    await dispatchAndExecute({
      type: "session_update_failed",
      session_uid: sessionUid,
      code: data?.code ?? null,
      message: data?.message || (res ? `HTTP ${res.status}` : "The session could not be changed."),
    });
  }
}

// The rename field sits over the row's title. Enter and leaving the field keep the text, Escape
// drops it.
let titleField = null;

function editSessionTitle({ session_uid: sessionUid, rect, title }) {
  titleField?.finish(false);
  const input = document.createElement("input");
  input.type = "text";
  input.className = "vf-title-field";
  input.value = title;
  input.maxLength = 200;
  input.setAttribute("aria-label", "Session title");
  Object.assign(input.style, {
    position: "fixed", zIndex: "20", boxSizing: "border-box", margin: "0", padding: "0 8px",
    left: `${rect.x}px`, top: `${rect.y}px`, width: `${rect.w}px`, height: `${rect.h}px`,
    border: "1px solid var(--accent)", borderRadius: "8px", outline: "none",
    background: "var(--card-raised)", color: "var(--ink)", font: "500 13px/18px var(--font-sans)",
  });
  let done = false;
  const finish = (keep) => {
    if (done) return;
    done = true;
    const value = keep ? input.value : null;
    titleField = null;
    input.remove();
    dispatchAndExecute({ type: "session_title_edited", session_uid: sessionUid, title: value });
  };
  input.addEventListener("keydown", (ev) => {
    ev.stopPropagation();
    if (ev.isComposing || ev.keyCode === 229) return;
    if (ev.key === "Enter") {
      ev.preventDefault();
      finish(true);
    } else if (ev.key === "Escape") {
      ev.preventDefault();
      finish(false);
    }
  });
  input.addEventListener("blur", () => finish(true));
  titleField = { input, finish };
  // The click that asked for the field still moves focus when its pointerdown ends, so the field
  // appears once that has happened.
  setTimeout(() => {
    if (done) return;
    document.body.appendChild(input);
    input.focus();
    input.select();
  }, 0);
}

async function postJsonWithStatus(url, body) {
  try {
    const res = await fetch(url, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: jsonBody(body),
    });
    const text = await res.text();
    if (!res.ok) {
      if (text) {
        try {
          const parsed = JSON.parse(text);
          if (parsed && typeof parsed === "object" && (parsed.code || parsed.message || parsed.status)) {
            return { status: res.status, data: parsed };
          }
        } catch (_) {}
      }
      return {
        status: res.status,
        data: {
          status: "rejected",
          code: `http_${res.status}`,
          message: `HTTP ${res.status}`,
        },
      };
    }
    return { status: res.status, data: text ? JSON.parse(text) : null };
  } catch (err) {
    console.error("postJson failed", url, err);
    return { status: 0, data: null };
  }
}

// The address whose stream closed when the page went into the back-forward cache, and whether
// its snapshot was still loading.
let cachedAddress = null;

// A cached page keeps its streams open, and each one holds one of the few connections the browser
// allows per host. Leaving closes the stream and drops a pending address load, so nothing reopens
// a stream while the page is away.
function leavePage() {
  clearSceneImages();
  if (!client) return;
  const activeTeam = client.active_team_id();
  if (addressLoad) {
    cachedAddress = activeTeam != null
      ? { team: Math.trunc(activeTeam), load: true }
      : { ...addressLoad.target, load: true };
    const load = addressLoad;
    addressLoad = null;
    load.abort();
  } else if (eventSource || reconnectTimer !== null) {
    cachedAddress = activeTeam != null
      ? { team: Math.trunc(activeTeam), load: false }
      : { session: client.active_session_uid(), branch: client.active_branch_id(), load: false };
  }
  closeEventStream();
}

// Back from the cache, the page opens one stream again after the last event it holds.
function returnToPage() {
  const address = cachedAddress;
  cachedAddress = null;
  if (!client || !address) return;
  if (typeof address.team === "number") {
    if (address.load) {
      loadTeamSnapshot(address.team);
    } else {
      connectTeamEventStream(address.team);
      dispatchAndExecute({ type: "sessions_stale" });
    }
    return;
  }
  if (!address.session) return;
  if (address.load) {
    loadBranchSnapshot(address.session, address.branch);
  } else {
    connectEventStream(address.session, address.branch);
    // Sessions may have changed while the page was away.
    dispatchAndExecute({ type: "sessions_stale" });
  }
}

function closeEventStream() {
  window.clearTimeout(reconnectTimer);
  reconnectTimer = null;
  eventSource?.close();
  eventSource = null;
}

function connectTeamEventStream(teamId, minAfter = 0) {
  closeEventStream();
  const clientSeq = client ? Number(client.team_last_seq()) : 0;
  const after = clientSeq > 0 ? clientSeq : minAfter;
  const url = `/v1/teams/${encodeURIComponent(String(teamId))}/events?after=${after}`;
  const generation = addressGeneration;
  const source = new EventSource(url);
  eventSource = source;
  source.onopen = () => {
    if (eventSource !== source || generation !== addressGeneration) return;
    reconnectSeconds = 1;
    if (client) {
      client.set_connection_connected();
      scheduleRender();
    }
  };
  source.onmessage = (ev) => {
    if (!client || eventSource !== source || generation !== addressGeneration) return;
    try {
      const needsRefresh = client.ingest_team_event_json(ev.data);
      scheduleRender();
      if (needsRefresh) {
        loadTeamSnapshot(teamId, true);
      }
    } catch (err) {
      console.error("ingest_team_event failed", err);
    }
  };
  source.onerror = () => {
    if (eventSource !== source || generation !== addressGeneration) return;
    source.close();
    if (!client) return;
    client.set_connection_reconnecting(reconnectSeconds);
    scheduleRender();
    const waitMs = reconnectSeconds * 1000;
    reconnectSeconds = Math.min(reconnectSeconds * 2, 16);
    window.clearTimeout(reconnectTimer);
    reconnectTimer = window.setTimeout(async () => {
      if (eventSource !== source || generation !== addressGeneration) return;
      let status = 0;
      try {
        const response = await fetch("/recovery/theme.css", {
          cache: "no-store",
          credentials: "same-origin",
          signal: AbortSignal.timeout(5000),
        });
        status = response.status;
      } catch (_) {}
      if (eventSource !== source || generation !== addressGeneration) return;
      if (status === 401) {
        requireSignIn(generation);
        return;
      }
      connectTeamEventStream(teamId, after);
    }, waitMs);
  };
}

async function loadTeamSnapshot(teamId, keepStream = false) {
  if (!client || teamId == null) return false;
  if (!keepStream) {
    addressGeneration += 1;
    closeEventStream();
  }
  const generation = addressGeneration;
  const { ok, status, text } = await getText(`/v1/teams/${encodeURIComponent(String(teamId))}`);
  if (generation !== addressGeneration) return false;
  if (status === 401) {
    requireSignIn(generation);
    return false;
  }
  if (!ok) {
    client.set_connection_error(`Team ${teamId}: ${errorMessage(text, status)}`);
    scheduleRender();
    return false;
  }
  try {
    client.load_team_snapshot_json(text);
    const seq = Number(client.team_last_seq()) || 0;
    if (!keepStream) {
      connectTeamEventStream(teamId, seq);
    }
    scheduleRender();
    return true;
  } catch (err) {
    client.set_connection_error(String(err));
    scheduleRender();
    return false;
  }
}

function connectEventStream(sessionUid, branchId, minAfter = 0) {
  closeEventStream();
  const branch = branchId || "main";
  const clientSeq = client ? Number(client.last_seq()) : 0;
  const after = clientSeq > 0 ? clientSeq : minAfter;
  const url = `/v1/sessions/${encodeURIComponent(sessionUid)}/branches/${encodeURIComponent(branch)}/events?after=${after}`;
  const generation = addressGeneration;
  const source = new EventSource(url);
  eventSource = source;
  source.onopen = () => {
    if (eventSource !== source) return;
    reconnectSeconds = 1;
    if (client) {
      client.set_connection_connected();
      scheduleRender();
    }
  };
  source.onmessage = (ev) => {
    if (!client || eventSource !== source) return;
    try {
      client.ingest_event_json(ev.data);
      const env = JSON.parse(ev.data);
      const inner = env && env.ev;
      if (inner && inner.type === "doc_patch") {
        const msg = {
          kind: "doc_patch",
          scope: inner.scope,
          plugin_id: inner.plugin_id,
          branch_id: inner.branch_id || null,
          key: inner.key || null,
          value: inner.value,
        };
        for (const entry of surfaceFrames.values()) {
          if (entry.pluginId === inner.plugin_id && (inner.scope !== "surface" || !inner.key || inner.key === entry.surfaceId)) {
            deliverToSurfaceEntry(entry, msg);
          }
        }
      }
      scheduleRender();
    } catch (err) {
      console.error("ingest_event failed", err);
    }
  };
  source.onerror = () => {
    if (eventSource !== source) return;
    source.close();
    if (!client) return;
    client.set_connection_reconnecting(reconnectSeconds);
    scheduleRender();
    const waitMs = reconnectSeconds * 1000;
    reconnectSeconds = Math.min(reconnectSeconds * 2, 16);
    window.clearTimeout(reconnectTimer);
    reconnectTimer = window.setTimeout(async () => {
      if (eventSource !== source || generation !== addressGeneration) return;
      let status = 0;
      try {
        const response = await fetch("/recovery/theme.css", {
          cache: "no-store",
          credentials: "same-origin",
          signal: AbortSignal.timeout(5000),
        });
        status = response.status;
      } catch (_) {}
      if (eventSource !== source || generation !== addressGeneration) return;
      if (status === 401) {
        requireSignIn(generation);
        return;
      }
      connectEventStream(sessionUid, branch);
    }, waitMs);
  };
}

function normalizeShortcutKey(ev) {
  if (ev.altKey && /^Key[A-Z]$/.test(ev.code)) {
    return ev.code.slice(3).toLowerCase();
  }
  if (ev.altKey && /^Digit[0-9]$/.test(ev.code)) {
    return ev.code.slice(5);
  }
  return ev.key;
}

async function dispatchShortcutEvent(ev, modPrimary) {
  if (!client) return false;
  try {
    const altGraph = ev.getModifierState("AltGraph");
    const optionText = macKeyboard && ev.altKey && !ev.metaKey && !ev.ctrlKey && ev.target === textarea;
    client.set_now_ms(Math.floor(performance.now()));
    const res = JSON.parse(
      client.try_key_shortcut_json(
        jsonBody({
          mod_primary: modPrimary && !altGraph,
          ctrl: ev.ctrlKey && !altGraph,
          alt: ev.altKey && !altGraph,
          shift: ev.shiftKey,
          key: normalizeShortcutKey(ev),
          repeat: Boolean(ev.repeat),
          prefer_text: altGraph || optionText || ev.key === "Dead" || ev.key === "Process",
        }),
      ),
    );
    if (res.handled) {
      ev.preventDefault();
      scheduleRender();
      const generation = addressGeneration;
      for (const intent of res.intents || []) {
        await executeIntent(intent, generation);
      }
      return true;
    }
  } catch (err) {
    console.error("shortcut routing failed", err);
  }
  return false;
}

function wireDomListeners() {
  window.addEventListener("resize", () => scheduleRender());
  reducedTransparencyQuery.addEventListener("change", () => scheduleRender());
  window.addEventListener("pagehide", leavePage);
  window.addEventListener("pageshow", (event) => {
    if (!event.persisted) return;
    returnToPage();
    scheduleRender();
  });
  darkQuery.addEventListener("change", () => {
    if (!client) return;
    if (themePreference === "system") {
      client.set_dark_mode(effectiveDark());
      scheduleRender();
    }
  });
  reducedMotionQuery.addEventListener("change", (ev) => {
    if (!client) return;
    client.set_reduced_motion(ev.matches);
    scheduleRender();
  });

  canvas.addEventListener("pointermove", (ev) => {
    dispatchAndExecute({ type: "pointer_move", x: ev.clientX, y: ev.clientY });
  });
  canvas.addEventListener("pointerdown", (ev) => {
    dispatchAndExecute({ type: "pointer_down", x: ev.clientX, y: ev.clientY });
  });
  window.addEventListener("pointerup", (ev) => {
    dispatchAndExecute({ type: "pointer_up", x: ev.clientX, y: ev.clientY });
  });
  canvas.addEventListener("pointerleave", () => {
    dispatchAndExecute({ type: "pointer_leave" });
  });
  document.documentElement.addEventListener("pointerleave", () => {
    dispatchAndExecute({ type: "pointer_leave" });
  });
  canvas.addEventListener("wheel", (ev) => {
    ev.preventDefault();
    dispatchAndExecute({ type: "wheel", x: ev.clientX, y: ev.clientY, delta_y: ev.deltaY });
  }, { passive: false });

  window.addEventListener("keydown", async (ev) => {
    if (document.activeElement === textarea || ev.isComposing || ev.keyCode === 229 || imeComposing) return;
    const modPrimary = macKeyboard ? ev.metaKey : ev.ctrlKey;
    await dispatchShortcutEvent(ev, modPrimary);
  });

  textarea.addEventListener("focus", () => {
    dispatchAndExecute({ type: "composer_focus", focused: true });
  });
  textarea.addEventListener("blur", () => {
    dispatchAndExecute({ type: "composer_focus", focused: false });
  });
  textarea.addEventListener("compositionstart", () => {
    imeComposing = true;
    dispatchAndExecute({ type: "composer_composition", active: true });
  });
  textarea.addEventListener("compositionend", () => {
    imeComposing = false;
    dispatchAndExecute({ type: "composer_composition", active: false });
    dispatchAndExecute({ type: "composer_input", text: textarea.value });
  });
  textarea.addEventListener("input", () => {
    dispatchAndExecute({ type: "composer_input", text: textarea.value });
  });
  textarea.addEventListener("keydown", async (ev) => {
    const modPrimary = macKeyboard ? ev.metaKey : ev.ctrlKey;
    if (ev.isComposing || ev.keyCode === 229 || imeComposing) {
      // Mod+Alt+0 is a Ring 0 key: it must reach the host during a composition, which defers
      // the reset to compositionend instead of dropping it.
      if (modPrimary && ev.altKey && ev.code === "Digit0") {
        await dispatchShortcutEvent(ev, modPrimary);
      }
      return;
    }
    const lowerKey = ev.key.toLowerCase();
    const isNativeEdit =
      modPrimary && !ev.altKey && !ev.shiftKey && ["a", "c", "v", "x", "z", "y"].includes(lowerKey);
    if ((modPrimary || ev.ctrlKey || ev.altKey) && !isNativeEdit) {
      if (await dispatchShortcutEvent(ev, modPrimary)) {
        return;
      }
    }

    if ((ev.key === "Enter" && !ev.shiftKey) ||
        ((ev.key === "Tab" || ev.key === "ArrowUp" || ev.key === "ArrowDown") &&
         client?.composer_has_slash_matches())) {
      ev.preventDefault();
    }
    if (ev.key === "Enter" && ev.repeat) return;
    dispatchAndExecute({
      type: "composer_key_down",
      key: ev.key,
      shift: ev.shiftKey,
      key_code: ev.keyCode || 0,
      is_composing: Boolean(ev.isComposing),
    });
  });

  textarea.addEventListener("paste", (ev) => {
    const files = Array.from(ev.clipboardData?.files || []);
    if (files.length === 0) return;
    ev.preventDefault();
    uploadAndAttachFiles(files, "composer_paste_files");
  });

  window.addEventListener("dragover", (ev) => {
    ev.preventDefault();
    dispatchAndExecute({ type: "stage_drag_over", active: true });
  });
  window.addEventListener("dragleave", (ev) => {
    if (
      !ev.relatedTarget ||
      ev.clientX <= 0 ||
      ev.clientY <= 0 ||
      ev.clientX >= window.innerWidth ||
      ev.clientY >= window.innerHeight
    ) {
      dispatchAndExecute({ type: "stage_drag_over", active: false });
    }
  });
  window.addEventListener("drop", (ev) => {
    ev.preventDefault();
    const files = Array.from(ev.dataTransfer?.files || []);
    uploadAndAttachFiles(files, "stage_drop_files");
  });
}

let attachmentInput = null;

function openAttachmentPicker() {
  if (!attachmentInput) {
    attachmentInput = document.createElement("input");
    attachmentInput.type = "file";
    attachmentInput.multiple = true;
    attachmentInput.style.display = "none";
    attachmentInput.addEventListener("change", () => {
      const files = Array.from(attachmentInput.files || []);
      attachmentInput.value = "";
      if (files.length > 0) {
        uploadAndAttachFiles(files, "composer_paste_files");
      }
    });
    document.body.appendChild(attachmentInput);
  }
  attachmentInput.click();
}

async function uploadAndAttachFiles(files, eventType) {
  const metas = files.map((file, idx) => ({
    id: `att-${Date.now()}-${idx}`,
    name: file.name || "attachment",
    mime: file.type || "application/octet-stream",
    byte_len: file.size || 0,
  }));
  await dispatchAndExecute({ type: eventType, files: metas });

  for (let i = 0; i < files.length; i++) {
    const file = files[i];
    const meta = metas[i];
    const generation = addressGeneration;
    try {
      const res = await fetch("/blob", {
        method: "POST",
        headers: {
          "content-type": meta.mime,
          "x-file-name": encodeURIComponent(meta.name),
        },
        body: file,
      });
      if (!res.ok) {
        await dispatchAndExecute({
          type: "composer_attachment_updated",
          id: meta.id,
          state: { status: "failed", message: `HTTP ${res.status}` },
        });
        if (res.status === 401) requireSignIn(generation);
        continue;
      }
      const data = await res.json();
      await dispatchAndExecute({
        type: "composer_attachment_updated",
        id: meta.id,
        state: { status: "ready", recipe_hash: data.hash || "" },
      });
    } catch (err) {
      await dispatchAndExecute({
        type: "composer_attachment_updated",
        id: meta.id,
        state: { status: "failed", message: String(err) },
      });
    }
  }
}

async function boot() {
  try {
    await Promise.all([init(), document.fonts.ready]);
    if (!ctx) throw new Error("Canvas 2D is unavailable");
    client = new WasmClient(darkQuery.matches, safeMode);
    seedTextWidths();
    client.set_control_is_mod(!macKeyboard);
    client.set_op_prefix(instanceOpPrefix);
    client.set_reduced_motion(reducedMotionQuery.matches);
    client.set_now_ms(Math.floor(performance.now()));
    if (bootRing0) {
      bootRing0.style.display = "none";
    }
    wireDomListeners();

    let teamParam = params.get("team");
    if (teamParam && /^\d+$/.test(teamParam)) {
      await loadTeamSnapshot(Number(teamParam));
      return;
    }
    let sessionParam = params.get("session");
    let branchParam = params.get("branch") || "main";
    if (!sessionParam) {
      const generation = addressGeneration;
      const { status, data: opened } = await postJsonWithStatus("/v1/sessions", {
        cwd: params.get("cwd") || ".",
      });
      if (status === 401 && generation === addressGeneration) {
        requireSignIn(generation);
        return;
      }
      if (opened && opened.session) {
        sessionParam = opened.session;
        branchParam = opened.branch || branchParam;
      }
    }
    if (sessionParam) {
      await loadBranchSnapshot(sessionParam, branchParam);
    } else {
      client.set_connection_error("Unable to open session");
      scheduleRender();
    }
  } catch (err) {
    if (bootStatus) {
      bootStatus.textContent = `Client failed to boot (${err}). Open Recovery.`;
    }
  }
}

boot();
