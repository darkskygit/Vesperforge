import init, { WasmClient } from "./pkg/vf_web.js";

// Two stacked canvases: content below, overlay above. Glass on the overlay blurs the finished
// content canvas, and overlay only changes never repaint the content.
const canvas = document.getElementById("vf-layer-content");
const ctx = canvas.getContext("2d");
const overlayCanvas = document.getElementById("vf-layer-overlay");
const octx = overlayCanvas.getContext("2d");
const textarea = document.getElementById("vf-composer");
const ephemeralInput = document.getElementById("vf-ephemeral-input");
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
// Local previews of pasted or dropped images, keyed by a random 64 hex handle, drawn until the
// upload returns the content hash. Files stay until their upload succeeds so a failed one can
// be sent again.
const MAX_LOCAL_PREVIEWS = 32;
const localPreviews = new Map();
const pendingUploads = new Map();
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
const SANS_FONT = 'system-ui, -apple-system, "SF Pro Text", "Segoe UI", Roboto, sans-serif';
const MONO_FONT = 'ui-monospace, "SF Mono", SFMono-Regular, Menlo, Consolas, monospace';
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

const measureCtx = document.createElement("canvas").getContext("2d");
const liveMeasureCache = new Map();
const MAX_LIVE_MEASURE_CACHE = 8192;
let lastMeasureFont = "";
let lastMeasureSpacing = "0px";

// Direct synchronous JS<->Wasm text width hook backed by Canvas2D ctx.measureText + Map cache.
globalThis.__vfMeasureText = function vfMeasureText(text, sizePx, mono, weight) {
  if (!measureCtx || !text) return 0;
  const key = `${sizePx}|${mono ? 1 : 0}|${weight}|${text}`;
  const cached = liveMeasureCache.get(key);
  if (cached !== undefined) return cached;
  const font = canvasFont(sizePx, mono, weight, false);
  const spacing = (!mono && sizePx >= 19.5 && weight >= 600) ? "-0.01em" : "0px";
  if (font !== lastMeasureFont) {
    measureCtx.font = font;
    lastMeasureFont = font;
  }
  if ("letterSpacing" in measureCtx && spacing !== lastMeasureSpacing) {
    measureCtx.letterSpacing = spacing;
    lastMeasureSpacing = spacing;
  }
  const w = measureCtx.measureText(text).width;
  if (liveMeasureCache.size >= MAX_LIVE_MEASURE_CACHE) {
    liveMeasureCache.clear();
  }
  liveMeasureCache.set(key, w);
  return w;
};

let cachedTextWidthsJson = null;

function buildTextWidthsJson() {
  if (cachedTextWidthsJson !== null) return cachedTextWidthsJson;
  const ascii = Array.from({ length: 95 }, (_, index) => String.fromCodePoint(0x20 + index)).join("");
  const chars = ascii + "…·—–→←↑↓⌘⇧⌥⏎↵✓×−中😀";
  const glyphs = [...chars];
  const sizes = [11, 11.5, 12, 13, 14.5, 15, 20];
  const faces = [];
  ctx.save();
  try {
    for (const size of sizes) {
      for (const mono of [false, true]) {
        for (const weight of [400, 500, 600]) {
          ctx.font = canvasFont(size, mono, weight, false);
          const advances = glyphs.map(glyph => ctx.measureText(glyph).width);
          faces.push({ mono, weight, size_px: size, chars, advances });
        }
      }
    }
  } finally {
    ctx.restore();
  }
  cachedTextWidthsJson = jsonBody({ faces });
  return cachedTextWidthsJson;
}

function seedTextWidths() {
  client.set_measured_widths_json(buildTextWidthsJson());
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
  diff: ["M8 2.5v5M5.5 5h5M5.5 12h5", ""],
  retry: ["M13 8a5 5 0 1 1-1.5-3.5M13 3v2.5h-2.5", ""],
  team: ["M3.75 5.25a2.25 2.25 0 1 0 4.5 0a2.25 2.25 0 1 0-4.5 0zM1.75 12.75c.5-2.15 2-3.5 4.25-3.5s3.75 1.35 4.25 3.5M10.5 3.25a2 2 0 0 1 0 4M11.25 9.5c1.55.35 2.6 1.5 3 3.25", ""],
  chat: ["M3 4.5A1.5 1.5 0 0 1 4.5 3h7A1.5 1.5 0 0 1 13 4.5v5a1.5 1.5 0 0 1-1.5 1.5H7l-3 2.5V11h-.5A1.5 1.5 0 0 1 3 9.5z", ""],
  star: ["M8 2.5l1.7 3.4 3.8.6-2.7 2.7.6 3.8L8 11.2 4.6 13l.6-3.8L2.5 6.5l3.8-.6z", ""],
  agent: ["M3.5 6A1.5 1.5 0 0 1 5 4.5h6A1.5 1.5 0 0 1 12.5 6v5.5A1.5 1.5 0 0 1 11 13H5a1.5 1.5 0 0 1-1.5-1.5zM8 4.5V2.5M6.25 8.5v1M9.75 8.5v1", ""],
  external: ["M5.5 10.5l5-5M6.5 5.5h4v4", ""],
  reply: ["M7 4.5L3.5 8 7 11.5M4 8h5a3.5 3.5 0 0 1 3.5 3.5v1", ""],
  maximize: ["M9.5 2.5h4v4M6.5 13.5h-4v-4M13.5 2.5L9 7M2.5 13.5L7 9", ""],
  steps: ["M4 3.2V12.8M8 3.6h5.5M8 8h5.5M8 12.4h5.5", "M2.7 3.6a1.3 1.3 0 1 0 2.6 0a1.3 1.3 0 1 0-2.6 0zM2.7 8a1.3 1.3 0 1 0 2.6 0a1.3 1.3 0 1 0-2.6 0zM2.7 12.4a1.3 1.3 0 1 0 2.6 0a1.3 1.3 0 1 0-2.6 0z"],
  unload: ["M8 3.5l4.25 5H3.75zM3.5 11.75h9", ""],
  handoff: ["M3 8h7.5M7.5 4.75L10.75 8 7.5 11.25M13 3.5v9", ""],
  arrow_up: ["M8 12.75v-9.5M4 7.25l4-4 4 4", ""],
  at: ["M10.25 8a2.25 2.25 0 1 1-4.5 0a2.25 2.25 0 1 1 4.5 0zM10.25 8v1.25a1.5 1.5 0 0 0 3 0V8a5.25 5.25 0 1 0-2.1 4.2", ""],
  folder: ["M2.5 4.5A1.25 1.25 0 0 1 3.75 3.25h2.6l1.4 1.5h4.5A1.25 1.25 0 0 1 13.5 6v5.75A1.25 1.25 0 0 1 12.25 13h-8.5A1.25 1.25 0 0 1 2.5 11.75z", ""],
  checklist: ["M2.75 4.75l1.25 1.25 2.25-2.25M8.5 5h4.75M2.75 10.75l1.25 1.25 2.25-2.25M8.5 11h4.75", ""],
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

function syncUrlLocation(sessionUid, branchId, teamId = null) {
  if (bootRecovery) bootRecovery.href = recoveryUrl(sessionUid, branchId);
  if (!window.history || typeof window.history.replaceState !== "function") return;
  const url = new URL(window.location.href);
  if (teamId != null) url.searchParams.set("team", String(teamId));
  else url.searchParams.delete("team");
  if (sessionUid && teamId == null) url.searchParams.set("session", sessionUid);
  else url.searchParams.delete("session");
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
  const run = () => {
    const widthCorrection = scheduledWidthCorrection;
    scheduledWidthCorrection = null;
    renderFrame(widthCorrection);
  };
  // A hidden tab gets no animation frames, but its title and icon still follow the run.
  if (document.hidden) {
    window.setTimeout(run, 0);
  } else {
    window.requestAnimationFrame(run);
  }
}

// The tab icon of a hidden page: the default icon with a 6 px dot in the lower right, amber while
// the run waits for the reader and green once it ended. Without a mark the default icon returns.
const awayIconLink = document.getElementById("vf-icon");
const defaultIconHref = awayIconLink?.getAttribute("href") ?? "";
let awayIconMark = null;
let awayIconBase = null;
function syncAwayIcon(mark) {
  const next = mark === "waiting" || mark === "done" ? mark : null;
  if (next === awayIconMark || !awayIconLink) return;
  awayIconMark = next;
  if (!next) {
    awayIconLink.setAttribute("href", defaultIconHref);
    return;
  }
  const draw = () => {
    if (awayIconMark !== next) return;
    const icon = document.createElement("canvas");
    icon.width = 32;
    icon.height = 32;
    const g = icon.getContext("2d");
    if (!g) return;
    g.drawImage(awayIconBase, 0, 0, 32, 32);
    g.fillStyle = next === "waiting" ? "#d99a1e" : "#2f9e5b";
    g.beginPath();
    g.arc(26, 26, 6, 0, Math.PI * 2);
    g.fill();
    awayIconLink.setAttribute("href", icon.toDataURL("image/png"));
  };
  if (awayIconBase?.complete) {
    draw();
  } else {
    awayIconBase = new Image();
    awayIconBase.addEventListener("load", draw, { once: true });
    awayIconBase.src = defaultIconHref;
  }
}

const NOTIFY_AWAY_KEY = "vf.notifyWhenAway";
function readNotifyAway() {
  try {
    return window.localStorage.getItem(NOTIFY_AWAY_KEY) === "1";
  } catch {
    return false;
  }
}
function writeNotifyAway(enabled) {
  try {
    window.localStorage.setItem(NOTIFY_AWAY_KEY, enabled ? "1" : "0");
  } catch {
    // A page without storage keeps the choice until it reloads.
  }
}

const COLLAPSED_GROUPS_KEY = "vf.collapsedSessionGroups";

function readCollapsedGroups() {
  try {
    const groups = JSON.parse(window.localStorage.getItem(COLLAPSED_GROUPS_KEY));
    return Array.isArray(groups) ? groups.filter((key) => typeof key === "string") : [];
  } catch {
    return [];
  }
}

function renderFrame(widthCorrection) {
  if (!client || !ctx) return;
  const started = realNow();
  const w = window.innerWidth;
  const h = window.innerHeight;
  const dpr = window.devicePixelRatio || 1;
  for (const layer of [canvas, overlayCanvas]) {
    if (layer.width !== Math.round(w * dpr) || layer.height !== Math.round(h * dpr)) {
      layer.width = Math.round(w * dpr);
      layer.height = Math.round(h * dpr);
    }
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
  flushDrafts(false);
  const detail = addressLoad ? null : client.take_turn_detail_request();
  if (detail) void fetchTurnDetail(JSON.parse(detail), addressGeneration);
  document.title = frame.title || "VF Harness";
  syncAwayIcon(frame.away);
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
        dispatchAndExecute({ type: "tick", now_ms: Math.floor(performance.now()) }, true);
      });
    } else {
      frameTimer = window.setTimeout(() => {
        frameTimer = null;
        dispatchAndExecute({ type: "tick", now_ms: Math.floor(performance.now()) });
      }, frame.next_timer_ms);
    }
  }

  const { commands, overlay } = frame.scene;
  syncSceneImages(commands, overlay);
  const missingWidths = [];
  ctx.save();
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);
  for (const cmd of commands) drawCommand(ctx, cmd, missingWidths);
  ctx.restore();
  const glassCost = drawOverlay(overlay, dpr, w, h, missingWidths);
  if (glassMode === "auto" && glassCache && glassCost != null) {
    glassLastCost = glassCost;
    checkGlassBudget();
  }

  for (const intent of frame.intents || []) {
    executeIntent(intent).catch((err) => console.error("frame intent failed", err));
  }

  if (typeof client.load_demo_state === "function") {
    window.__vfLastFrame = frame;
    window.__vfLastNowMs = Math.floor(performance.now());
    if (typeof window.__vfOnFrameRendered === "function") {
      window.__vfOnFrameRendered(window.__vfLastNowMs);
    }
  }
  if (missingWidths.length > 0) {
    try {
      client.set_measured_widths_json(jsonBody({ strings: missingWidths }));
      const pass = typeof widthCorrection === "number" ? widthCorrection : (widthCorrection ? 1 : 0);
      if (pass < 2) {
        renderFrame(pass + 1);
        return;
      }
    } catch (err) {
      console.error("set_measured_widths failed", err);
    }
  }

  canvas.style.cursor = frame.scene.cursor || "default";
  syncDomAnchors(frame);
}

function dropSceneImage(hash, entry) {
  sceneImages.delete(hash);
  entry.controller?.abort();
  entry.bitmap?.close();
  entry.full?.close();
  sceneImageRevision += 1;
}

function clearSceneImages() {
  for (const [hash, entry] of sceneImages) dropSceneImage(hash, entry);
}

function syncSceneImages(...layers) {
  if (!canLoadImages || addressLoad) return;
  let visible;
  let full;
  const dpr = devicePixelRatio || 1;
  scan: for (const commands of layers) {
    for (const cmd of commands) {
      if (cmd.op === "image" && typeof cmd.hash === "string" &&
          cmd.hash.length === 64 && !/[^0-9a-f]/.test(cmd.hash) && !localPreviews.has(cmd.hash)) {
        visible ??= new Set();
        visible.add(cmd.hash);
        if (Math.max(cmd.rect.w, cmd.rect.h) * dpr > MAX_BITMAP_EDGE) {
          full ??= new Set();
          full.add(cmd.hash);
        }
        if (visible.size === MAX_SCENE_IMAGES) break scan;
      }
    }
  }
  for (const [hash, entry] of sceneImages) {
    if (!visible?.has(hash)) dropSceneImage(hash, entry);
    else if (!full?.has(hash)) dropFullImage(entry);
  }
  if (!visible) return;
  for (const hash of visible) {
    if (!sceneImages.has(hash)) sceneImages.set(hash, { state: "queued" });
    const entry = sceneImages.get(hash);
    if (full?.has(hash) && entry.downscaled && !entry.full && !entry.fullLoading) {
      entry.fullWanted = true;
    }
  }
  if (sceneImages.size > 0) void loadSceneImages();
}

function dropFullImage(entry) {
  entry.fullWanted = false;
  if (entry.full) {
    entry.full.close();
    entry.full = null;
    sceneImageRevision += 1;
  }
}

// Decodes an image and keeps its longest edge within `MAX_BITMAP_EDGE`. Also returns the size of
// the original.
async function decodeBounded(blob) {
  const source = await createImageBitmap(blob);
  const width = source.width;
  const height = source.height;
  const edge = Math.max(width, height);
  if (edge <= MAX_BITMAP_EDGE) return { bitmap: source, width, height, downscaled: false };
  try {
    const bitmap = await createImageBitmap(source, {
      resizeWidth: Math.max(1, Math.round(width * MAX_BITMAP_EDGE / edge)),
      resizeHeight: Math.max(1, Math.round(height * MAX_BITMAP_EDGE / edge)),
      resizeQuality: "high",
    });
    return { bitmap, width, height, downscaled: true };
  } finally {
    source.close();
  }
}

async function fetchSceneBlob(hash, signal) {
  const res = await fetch(`/blob/${hash}`, {
    mode: "same-origin", credentials: "same-origin", redirect: "error", signal,
  });
  if (!res.ok || !INLINE_IMAGE_TYPES.has(res.headers.get("content-type"))) return null;
  return res.blob();
}

// Read one blob at a time so only one original is being decoded or resized.
async function loadSceneImages() {
  if (loadingSceneImages) return;
  loadingSceneImages = true;
  try {
    for (const [hash, entry] of sceneImages) {
      if (entry.state === "ready" && entry.fullWanted && !entry.full) {
        await loadFullImage(hash, entry);
        continue;
      }
      if (entry.state !== "queued") continue;
      entry.state = "loading";
      const controller = new AbortController();
      entry.controller = controller;
      try {
        const blob = await fetchSceneBlob(hash, controller.signal);
        if (!blob) {
          entry.state = "failed";
          continue;
        }
        if (sceneImages.get(hash) !== entry) continue;
        const decoded = await decodeBounded(blob);
        if (sceneImages.get(hash) === entry) {
          entry.bitmap = decoded.bitmap;
          entry.downscaled = decoded.downscaled;
          entry.state = "ready";
        } else {
          decoded.bitmap.close();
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
  if ([...sceneImages.values()].some((e) => e.state === "ready" && e.fullWanted && !e.full)) {
    void loadSceneImages();
  }
}

// The viewer draws an image larger than the bounded bitmap, so it gets the original pixels.
async function loadFullImage(hash, entry) {
  entry.fullLoading = true;
  const controller = new AbortController();
  entry.controller = controller;
  try {
    const blob = await fetchSceneBlob(hash, controller.signal);
    if (!blob || sceneImages.get(hash) !== entry) return;
    const bitmap = await createImageBitmap(blob);
    if (sceneImages.get(hash) === entry && entry.fullWanted) {
      entry.full = bitmap;
      sceneImageRevision += 1;
      scheduleRender();
    } else {
      bitmap.close();
    }
  } catch (_) {
    entry.fullWanted = false;
  } finally {
    entry.fullLoading = false;
    entry.controller = null;
  }
}

function drawSceneImage(c, { hash, rect, cover, radius }) {
  const entry = sceneImages.get(hash);
  const bitmap = localPreviews.get(hash)?.bitmap ?? entry?.full ?? entry?.bitmap;
  if (bitmap) {
    const fit = cover ? Math.max : Math.min;
    const scale = fit(rect.w / bitmap.width, rect.h / bitmap.height);
    const w = bitmap.width * scale;
    const h = bitmap.height * scale;
    c.save();
    if (cover || radius > 0) {
      drawRoundedRect(c, rect, radius || 0);
      c.clip();
    }
    // At two or more device pixels per original pixel the viewer shows the pixels as they are.
    // A bounded stand-in, drawn while the original decodes, stays smooth.
    const original = bitmap === entry?.full || localPreviews.has(hash) || entry?.downscaled === false;
    c.imageSmoothingEnabled = !(original && scale * (devicePixelRatio || 1) >= 2);
    c.imageSmoothingQuality = "high";
    c.drawImage(bitmap, rect.x + (rect.w - w) / 2, rect.y + (rect.h - h) / 2, w, h);
    c.restore();
    return;
  }
  const style = getComputedStyle(canvas);
  c.save();
  c.strokeStyle = style.getPropertyValue("--sep").trim();
  c.lineWidth = 1;
  drawRoundedRect(c, rect, radius || 8);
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
    thick: [],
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

// The overlay canvas. Every glass surface samples the finished content canvas.
let overlayPainted = false;

function drawOverlay(commands, dpr, w, h, missingWidths) {
  if (commands.length === 0) {
    if (overlayPainted) {
      octx.save();
      octx.setTransform(dpr, 0, 0, dpr, 0, 0);
      octx.clearRect(0, 0, w, h);
      octx.restore();
      overlayPainted = false;
    }
    glassCache = null;
    return null;
  }
  overlayPainted = true;
  octx.save();
  octx.setTransform(dpr, 0, 0, dpr, 0, 0);
  octx.clearRect(0, 0, w, h);
  if (!commands.some((cmd) => cmd.op === "glass")) {
    for (const cmd of commands) drawCommand(octx, cmd, missingWidths);
    octx.restore();
    glassCache = null;
    return null;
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
    for (const cmd of commands) {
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
  for (const cmd of commands) drawCommand(octx, cmd, missingWidths, glass);
  octx.restore();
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
  // Crisp 0.5 px outer hairline for thin/regular glass; thick overlays draw their own 1px line2 border.
  if (tier !== "thick") {
    c.save();
    c.strokeStyle = style.hair;
    c.lineWidth = 0.5;
    drawRoundedRect(c, { x: rect.x - 0.25, y: rect.y - 0.25, w: rect.w + 0.5, h: rect.h + 0.5 }, radius + 0.25);
    c.stroke();
    c.restore();
  }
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
  const horizontal = rect.w <= 48 && rect.h > rect.w;
  const gradient = horizontal
    ? c.createLinearGradient(rect.x, 0, rect.x + rect.w, 0)
    : c.createLinearGradient(0, rect.y, 0, rect.y + rect.h);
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
  if ("letterSpacing" in c) {
    c.letterSpacing = (!cmd.mono && cmd.size >= 19.5 && cmd.weight >= 600) ? "-0.01em" : "0px";
  }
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
  c.textAlign = cmd.align || "left";
  // Canvas squeezes glyphs to meet a maxWidth argument, so text that does not fit ends in an
  // ellipsis instead.
  c.fillText(cmd.max_width == null ? cmd.text : fitText(c, cmd.text, cmd.max_width), cmd.x, y);
  if (missingWidths.length < 512 && cmd.text.length > 0 && cmd.text.length < 160) {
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
    case "linear_gradient": {
      const gradient = c.createLinearGradient(cmd.x0, cmd.y0, cmd.x1, cmd.y1);
      for (const stop of cmd.stops) gradient.addColorStop(stop.offset, stop.color);
      c.fillStyle = gradient;
      drawRoundedRect(c, cmd.rect, cmd.radius);
      c.fill();
      break;
    }
    case "arc": {
      const start = (cmd.start_deg * Math.PI) / 180;
      const end = start + (cmd.sweep_deg * Math.PI) / 180;
      c.save();
      c.strokeStyle = cmd.color;
      c.lineWidth = cmd.width;
      c.lineCap = "round";
      c.beginPath();
      c.arc(cmd.cx, cmd.cy, cmd.radius, start, end, cmd.sweep_deg < 0);
      c.stroke();
      c.restore();
      break;
    }
    case "polyline": {
      const [first, ...rest] = cmd.points;
      c.save();
      c.strokeStyle = cmd.color;
      c.lineWidth = cmd.width;
      c.lineCap = "round";
      c.lineJoin = "round";
      c.beginPath();
      c.moveTo(first[0], first[1]);
      for (const [x, y] of rest) c.lineTo(x, y);
      c.stroke();
      c.restore();
      break;
    }
    case "dot":
      drawDot(c, cmd);
      break;
    case "spinner": {
      c.save();
      c.lineWidth = 1.5;
      c.lineCap = "round";
      c.strokeStyle = effectiveDark() ? "rgba(255,255,255,0.14)" : "rgba(0,0,0,0.14)";
      c.beginPath();
      c.arc(cmd.cx, cmd.cy, cmd.radius, 0, Math.PI * 2);
      c.stroke();
      c.strokeStyle = cmd.color;
      const start = ((cmd.phase_deg - 90) * Math.PI) / 180;
      c.beginPath();
      c.arc(cmd.cx, cmd.cy, cmd.radius, start, start + Math.PI * 0.5);
      c.stroke();
      c.restore();
      break;
    }
  }
}

// A ring with its left `fill` share filled: 0 hollow, 0.5 half, 1 solid.
function drawDot(c, { cx, cy, radius, color, fill, width }) {
  c.save();
  c.fillStyle = color;
  c.strokeStyle = color;
  if (fill >= 1) {
    c.beginPath();
    c.arc(cx, cy, radius, 0, Math.PI * 2);
    c.fill();
  } else {
    if (fill > 0) {
      c.save();
      c.beginPath();
      c.rect(cx - radius, cy - radius, radius * 2 * fill, radius * 2);
      c.clip();
      c.beginPath();
      c.arc(cx, cy, radius, 0, Math.PI * 2);
      c.fill();
      c.restore();
    }
    if (width > 0) {
      c.lineWidth = width;
      c.beginPath();
      c.arc(cx, cy, Math.max(0, radius - width / 2), 0, Math.PI * 2);
      c.stroke();
    }
  }
  c.restore();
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
  let ephemeralAnchor = null;
  const activeSurfaceIds = new Set();

  for (const anchor of frame.scene.dom_anchors) {
    if (anchor.kind.kind === "composer_textarea") {
      composerAnchor = anchor;
    } else if (anchor.kind.kind === "ephemeral_input") {
      ephemeralAnchor = anchor;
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

  InputAnchorPool.syncComposer(composerAnchor, frame);
  InputAnchorPool.syncEphemeral(ephemeralAnchor, frame);
}

// The two DOM text inputs the canvas anchors: the resident composer and the ephemeral input of
// the command palette and inline filters. Neither is ever disabled or removed, which would end
// an input method composition and drop its undo stack. A hidden input is parked off screen on
// the compositor, and a moving one only changes its transform.
const InputAnchorPool = {
  composerParked: true,
  // The composer was hidden during a composition. It gives up focus at compositionend.
  composerBlurPending: false,
  ephemeralId: null,
  ephemeralPurpose: "",
  ephemeralComposing: false,

  park(el) {
    el.classList.add("vf-anchor-parked");
    el.setAttribute("aria-hidden", "true");
    el.tabIndex = -1;
    el.style.transform = "";
  },

  place(el, anchor) {
    el.classList.remove("vf-anchor-parked");
    el.removeAttribute("aria-hidden");
    el.tabIndex = 0;
    el.style.left = `${anchor.rect.x}px`;
    el.style.top = `${anchor.rect.y}px`;
    el.style.width = `${anchor.rect.w}px`;
    el.style.height = `${anchor.rect.h}px`;
    const dy = anchor.offset_y || 0;
    el.style.transform = dy ? `translate3d(0, ${dy}px, 0)` : "";
  },

  syncComposer(anchor, frame) {
    if (anchor && anchor.visible && !frame.composer_disabled && anchor.rect.h >= 16) {
      this.place(textarea, anchor);
      this.composerParked = false;
      this.composerBlurPending = false;
      textarea.style.pointerEvents = anchor.inert ? "none" : "auto";
      textarea.style.color = frame.composer_theme.foreground;
      textarea.style.fontFamily = frame.composer_theme.font_sans;
      textarea.style.fontSize = `${frame.composer_theme.font_size_px}px`;
      textarea.style.lineHeight = `${frame.composer_theme.line_height_px}px`;
      textarea.placeholder = "";
      textarea.setAttribute("aria-label", frame.composer_placeholder);
      // During a layout move the textarea keeps its final rect and only its clip animates, so
      // the draft, caret, selection, undo stack and focus stay in place.
      const clip = frame.composer_clip;
      if (clip) {
        const { x, y, w, h } = anchor.rect;
        const t = Math.max(0, clip.y - y);
        const l = Math.max(0, clip.x - x);
        const b = Math.max(0, y + h - (clip.y + clip.h));
        const r = Math.max(0, x + w - (clip.x + clip.w));
        textarea.style.clipPath = `inset(${t}px ${r}px ${b}px ${l}px)`;
      } else {
        textarea.style.clipPath = "none";
      }
      if (!imeComposing && textarea.value !== frame.composer_text) {
        textarea.value = frame.composer_text;
      }
      return;
    }
    textarea.style.pointerEvents = "";
    this.park(textarea);
    this.composerParked = true;
    if (document.activeElement === textarea) {
      if (imeComposing) {
        this.composerBlurPending = true;
      } else {
        textarea.blur();
      }
    }
  },

  syncEphemeral(anchor, frame) {
    if (anchor && anchor.visible && anchor.rect.h > 0) {
      const { purpose, placeholder, text } = anchor.kind;
      const opening = this.ephemeralId !== anchor.id;
      const isWorkspace = purpose === "workspace";
      this.place(ephemeralInput, anchor);
      ephemeralInput.style.color = frame.composer_theme.foreground;
      ephemeralInput.style.fontFamily = isWorkspace
        ? (frame.composer_theme.font_mono || MONO_FONT)
        : frame.composer_theme.font_sans;
      ephemeralInput.style.fontSize = isWorkspace
        ? "13px"
        : `${frame.composer_theme.font_size_px}px`;
      ephemeralInput.style.lineHeight = `${anchor.rect.h}px`;
      ephemeralInput.placeholder = placeholder;
      ephemeralInput.setAttribute("aria-label", purpose === "tree-label"
        ? "Bookmark label" : purpose === "tree-search" ? "Search session tree" : placeholder);
      if (opening) {
        this.ephemeralId = anchor.id;
        this.ephemeralPurpose = purpose;
        this.ephemeralComposing = false;
        ephemeralInput.value = text;
        if (!securityDialogOpen) {
          ephemeralInput.focus({ preventScroll: true });
          if (isWorkspace) ephemeralInput.select();
        }
      } else if (!this.ephemeralComposing && ephemeralInput.value !== text) {
        ephemeralInput.value = text;
        if (isWorkspace && !securityDialogOpen) {
          ephemeralInput.focus({ preventScroll: true });
          ephemeralInput.setSelectionRange(text.length, text.length);
        }
      }
      return;
    }
    if (this.ephemeralId === null) return;
    const hadFocus = document.activeElement === ephemeralInput;
    this.ephemeralId = null;
    this.ephemeralPurpose = "";
    this.ephemeralComposing = false;
    ephemeralInput.value = "";
    this.park(ephemeralInput);
    if (hadFocus) {
      if (!this.composerParked && !securityDialogOpen) {
        textarea.focus({ preventScroll: true });
      } else {
        ephemeralInput.blur();
      }
    }
  },

  ephemeralEvent(type, fields = {}) {
    if (this.ephemeralId === null) return;
    dispatchAndExecute({ type, id: this.ephemeralId, purpose: this.ephemeralPurpose, ...fields });
  },
};

async function dispatchAndExecute(uiEvent, immediate = false) {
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
  if (immediate) {
    renderFrame(false);
  } else {
    scheduleRender();
  }
  const generation = addressGeneration;
  for (const intent of intents) {
    await executeIntent(intent, generation);
  }
}

// Sends one review request and hands its answer to the client, which drops an answer for a
// branch no longer on screen. A network failure answers with status 0.
async function executeReviewIntent(intent, intentGeneration) {
  if (!intent.session_uid) return;
  const base = `${branchPath(intent.session_uid, intent.branch_id)}/review`;
  let kind = "fetch";
  let method = "GET";
  let url = base;
  let body;
  if (intent.kind === "start_review") {
    kind = "start";
    method = "POST";
    body = intent.focus ? { focus: intent.focus } : {};
  } else if (intent.kind === "cancel_review") {
    kind = "cancel";
    method = "POST";
    url = `${base}/${encodeURIComponent(intent.review_id)}/cancel`;
  } else if (intent.kind === "set_review_finding") {
    kind = "finding";
    method = "PATCH";
    url = `${base}/findings/${encodeURIComponent(intent.finding_id)}`;
    body = { status: intent.status };
  }
  let status = 0;
  let text = "";
  try {
    const res = await fetch(url, {
      method,
      credentials: "same-origin",
      cache: "no-store",
      headers: body ? { "content-type": "application/json" } : undefined,
      body: body ? JSON.stringify(body) : undefined,
    });
    status = res.status;
    text = await res.text();
  } catch {
    text = JSON.stringify({ message: "Could not reach the server." });
  }
  if (intentGeneration !== addressGeneration || !client) return;
  const ok = status >= 200 && status < 300;
  const nextIntents = JSON.parse(client.handle_review_reply_json(
    kind,
    intent.session_uid,
    intent.branch_id,
    ok,
    status,
    text || JSON.stringify({ message: `HTTP ${status}` }),
    Number(intent.seq) || 0,
  ));
  scheduleRender();
  if (status === 401) {
    requireSignIn(intentGeneration);
    return;
  }
  for (const next of nextIntents) await executeIntent(next, intentGeneration);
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

async function fetchTurnDetail(req, intentGeneration) {
  const current = () => client && !addressLoad && intentGeneration === addressGeneration &&
    req.session_uid === client.active_session_uid() && req.branch_id === client.active_branch_id();
  const base = `/v1/sessions/${encodeURIComponent(req.session_uid)}`;
  const url = req.node == null
    ? `${base}/turns/${req.turn}?tip=${req.tip}`
    : `${base}/nodes/${req.node}/raw`;
  const result = await getText(url, req.node != null ? 4 * 1024 * 1024 : null);
  if (!current()) {
    if (client?.discard_turn_detail_request(req.generation)) scheduleRender();
    return;
  }
  const active = client.turn_detail_is_current(req.generation);
  client.finish_turn_detail_request(req.generation, result.ok, result.text);
  if (active && result.status === 401) requireSignIn(intentGeneration);
  scheduleRender();
}

async function sessionTree(req, generation) {
  const current = () => client && !addressLoad && generation === addressGeneration &&
    req.session === client.active_session_uid() && req.branch === client.active_branch_id();
  const discard = () => {
    if (client?.discard_tree_request(req.generation)) scheduleRender();
  };
  if (!current()) { discard(); return; }
  const base = `/v1/sessions/${encodeURIComponent(req.session)}`;
  const query = new URLSearchParams({ branch: req.branch });
  let url = `${base}/tree?${query}`;
  let options;
  if (req.operation === "preview") {
    query.set("target", req.target);
    query.set("placement", req.placement);
    url = `${base}/tree/preview?${query}`;
  } else if (req.operation === "navigate") {
    url = `${base}/tree/navigate?${query}`;
    options = { method: "POST", headers: { "content-type": "application/json" }, body: jsonBody(req.navigation) };
  } else if (req.operation === "label") {
    url = `${base}/nodes/${req.target}/label`;
    options = { method: "PUT", headers: { "content-type": "application/json" }, body: jsonBody({ label: req.label }) };
  }
  let status = 0, ok = false, body = "";
  try {
    const response = await fetch(url, options);
    status = response.status;
    ok = response.ok;
    body = await response.text();
  } catch (error) {
    body = jsonBody({ message: String(error) });
  }
  if (!current()) { discard(); return; }
  if (status === 401) {
    client.discard_tree_request(req.generation);
    requireSignIn(generation);
    return;
  }
  if (client.finish_tree_request(req.generation, ok, body)) {
    const snapshot = JSON.parse(body).snapshot;
    addressGeneration += 1;
    syncUrlLocation(snapshot.addr.session, snapshot.addr.branch);
    connectEventStream(snapshot.addr.session, snapshot.addr.branch, snapshot.last_seq);
    fetchSessionDiffAndWorktree(snapshot.addr.session);
    dispatchAndExecute({ type: "sessions_stale" });
  }
  scheduleRender();
}

async function getText(url, maxBytes = null) {
  try {
    const res = await fetch(url);
    if (res.ok && maxBytes !== null && res.body) {
      const reader = res.body.getReader();
      const decoder = new TextDecoder();
      let text = "";
      while (maxBytes > 0) {
        const { value, done } = await reader.read();
        if (done) return { ok: true, status: res.status, text: text + decoder.decode() };
        text += decoder.decode(value.subarray(0, maxBytes), { stream: true });
        maxBytes -= value.length;
      }
      await reader.cancel();
      return { ok: true, status: res.status, text };
    }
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
      fetchSessionDiffAndWorktree(uid);
      // The next frame reads the session list. Rust keeps one read in flight at a time.
      dispatchAndExecute({ type: "sessions_stale" });
      if (!Array.isArray(snap.models) || snap.models.length === 0 || !lastModelsReachable) {
        readModelCatalog(() => fetch("/v1/models"), addressGeneration);
      }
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

// Open `/btw` streams by request number. Closing one ends the model call on the server.
const btwStreams = new Map();

// Reads the event stream of one side question and hands each frame to the client. A stream that
// ends without its last frame, and one the server refused, report why.
async function streamBtw(intent, generation) {
  const controller = new AbortController();
  btwStreams.set(intent.req, controller);
  let failure = null;
  let finished = false;
  try {
    const res = await fetch(`${branchPath(intent.session_uid, intent.branch_id)}/btw`, {
      method: "POST",
      headers: { "content-type": "application/json", accept: "text/event-stream" },
      body: jsonBody({ question: intent.question, head: intent.head ?? null }),
      credentials: "same-origin",
      signal: controller.signal,
    });
    if (res.status === 401) {
      requireSignIn(generation);
      failure = "Sign in to ask.";
    } else if (!res.ok || !res.body) {
      failure = errorMessage(await res.text().catch(() => ""), res.status);
    } else {
      const reader = res.body.pipeThrough(new TextDecoderStream()).getReader();
      let buffer = "";
      for (;;) {
        const { value, done } = await reader.read();
        if (done) break;
        buffer = (buffer + value).replace(/\r\n/g, "\n");
        let cut;
        while ((cut = buffer.indexOf("\n\n")) >= 0) {
          const block = buffer.slice(0, cut);
          buffer = buffer.slice(cut + 2);
          const data = block.split("\n")
            .filter((line) => line.startsWith("data:"))
            .map((line) => line.slice(5).replace(/^ /, ""))
            .join("\n");
          if (!data) continue;
          let frame;
          try {
            frame = JSON.parse(data);
          } catch (_) {
            continue;
          }
          if (frame.type === "done" || frame.type === "error") finished = true;
          await dispatchAndExecute({ type: "btw_frame", req: intent.req, frame });
        }
      }
    }
  } catch (err) {
    if (!controller.signal.aborted) failure = String(err?.message || err);
  } finally {
    btwStreams.delete(intent.req);
  }
  if (!controller.signal.aborted && !finished) {
    await dispatchAndExecute({ type: "btw_failed", req: intent.req, message: failure || "" });
  }
}

async function executeIntent(intent, intentGeneration = addressGeneration) {
  const activeSid = client ? client.active_session_uid() : "";
  const activeBid = client ? client.active_branch_id() : "main";

  switch (intent.kind) {
    case "focus_composer":
    case "focus_composer_at_end":
      requestAnimationFrame(() => {
        if (InputAnchorPool.composerParked || securityDialogOpen) return;
        textarea.focus({ preventScroll: true });
        if (intent.kind === "focus_composer_at_end") {
          const end = textarea.value.length;
          textarea.setSelectionRange(end, end);
        }
      });
      break;
    case "blur_composer":
      textarea.blur();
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
    case "set_permission_mode": {
      let res = null;
      let data = null;
      try {
        res = await fetch(`/v1/sessions/${encodeURIComponent(intent.session_uid)}/permissions`, {
          method: "POST",
          headers: { "content-type": "application/json" },
          body: jsonBody({ mode: intent.mode }),
        });
        const text = await res.text();
        data = text ? JSON.parse(text) : null;
      } catch (_) {}
      if (res?.status === 401) {
        requireSignIn(intentGeneration);
      } else if (!res?.ok) {
        await dispatchAndExecute({
          type: "session_update_failed",
          session_uid: intent.session_uid,
          code: data?.code ?? null,
          message: data?.message || (res ? `HTTP ${res.status}` : "The approval mode could not be changed."),
        });
        // The menu showed the new mode at once. Read the mode the host kept.
        if (!addressLoad && client.active_session_uid() === intent.session_uid) {
          await loadBranchSnapshot(intent.session_uid, client.active_branch_id());
        }
      }
      break;
    }
    case "revoke_session_rule": {
      let res = null;
      let data = null;
      try {
        res = await fetch(
          `/v1/sessions/${encodeURIComponent(intent.session_uid)}/approvals/${encodeURIComponent(intent.rule_id)}`,
          { method: "DELETE", credentials: "same-origin" },
        );
        const text = await res.text();
        data = text ? JSON.parse(text) : null;
      } catch (_) {}
      if (res?.status === 401) {
        requireSignIn(intentGeneration);
      } else if (res?.ok && data?.session_rules) {
        await dispatchAndExecute({
          type: "session_rules_updated",
          session_uid: intent.session_uid,
          session_rules: data.session_rules,
          revoked_id: intent.rule_id,
          revoked_label: intent.label,
          restored: false,
        });
      } else {
        await dispatchAndExecute({
          type: "session_rule_op_failed",
          message: data?.message || (res ? `HTTP ${res.status}` : "Could not revoke session rule."),
        });
      }
      break;
    }
    case "restore_session_rule": {
      let res = null;
      let data = null;
      try {
        res = await fetch(
          `/v1/sessions/${encodeURIComponent(intent.session_uid)}/approvals/${encodeURIComponent(intent.rule_id)}/restore`,
          { method: "POST", credentials: "same-origin" },
        );
        const text = await res.text();
        data = text ? JSON.parse(text) : null;
      } catch (_) {}
      if (res?.status === 401) {
        requireSignIn(intentGeneration);
      } else if (res?.ok && data?.session_rules) {
        await dispatchAndExecute({
          type: "session_rules_updated",
          session_uid: intent.session_uid,
          session_rules: data.session_rules,
          restored: true,
        });
      } else {
        await dispatchAndExecute({
          type: "session_rule_op_failed",
          message: data?.message || (res ? `HTTP ${res.status}` : "Could not restore session rule."),
        });
      }
      break;
    }
    case "fetch_fs_dirs": {
      let res = null;
      let data = null;
      try {
        res = await fetch(
          `/v1/fs/dirs?prefix=${encodeURIComponent(intent.prefix || "")}&limit=20`,
          { credentials: "same-origin" },
        );
        const text = await res.text();
        data = text ? JSON.parse(text) : null;
      } catch (_) {}
      if (res?.status === 401) {
        requireSignIn(intentGeneration);
      } else if (intentGeneration === addressGeneration) {
        const dirs = res?.ok && Array.isArray(data?.dirs) ? data.dirs : [];
        await dispatchAndExecute({
          type: "fs_dirs_loaded",
          seq: Number(intent.seq || 0),
          response: { dirs },
        });
      }
      break;
    }
    case "fetch_workspace_files": {
      let res = null;
      let data = null;
      try {
        res = await fetch(
          `/v1/sessions/${encodeURIComponent(intent.session_uid)}/files?q=${encodeURIComponent(intent.query || "")}&limit=32`,
          { credentials: "same-origin" },
        );
        const text = await res.text();
        data = text ? JSON.parse(text) : null;
      } catch (_) {}
      if (res?.status === 401) {
        requireSignIn(intentGeneration);
      } else if (res?.ok && Array.isArray(data?.files)) {
        await dispatchAndExecute({
          type: "workspace_files_loaded",
          session_uid: intent.session_uid,
          query: intent.query || "",
          files: data.files,
        });
      }
      break;
    }
    case "fetch_workspace_skills": {
      let res = null;
      let data = null;
      try {
        res = await fetch(`/v1/sessions/${encodeURIComponent(intent.session_uid)}/skills`, {
          credentials: "same-origin",
        });
        const text = await res.text();
        data = text ? JSON.parse(text) : null;
      } catch (_) {}
      if (res?.status === 401) {
        requireSignIn(intentGeneration);
      } else if (res?.ok && Array.isArray(data?.skills)) {
        await dispatchAndExecute({
          type: "workspace_skills_loaded",
          session_uid: intent.session_uid,
          skills: data.skills,
        });
      }
      break;
    }
    case "warm_model": {
      const warm = await fetch(`/v1/models/${encodeURIComponent(intent.model)}/warm`, { method: "POST" })
        .catch((err) => { console.warn("warm model failed", err); return null; });
      if (warm?.status === 401) {
        requireSignIn(intentGeneration);
        break;
      }
      await readModelCatalog(() => fetch("/v1/models"), intentGeneration);
      break;
    }
    case "evict_model":
      await readModelCatalog(
        () => fetch(`/v1/models/${encodeURIComponent(intent.model)}/evict`, { method: "POST" }),
        intentGeneration,
        `Could not unload ${intent.model}`,
      );
      break;
    case "refresh_models":
      await readModelCatalog(() => fetch("/v1/models"), intentGeneration);
      break;
    case "retry_attachment":
      await uploadAttachment(intent.id);
      break;
    case "copy_text":
      if (navigator.clipboard && navigator.clipboard.writeText) {
        await navigator.clipboard.writeText(intent.text).catch(() => {});
      }
      break;
    case "download_text": {
      const url = URL.createObjectURL(new Blob([intent.text], { type: "text/markdown;charset=utf-8" }));
      const link = document.createElement("a");
      link.href = url;
      link.download = intent.file_name || "conversation.md";
      link.rel = "noopener";
      document.body.appendChild(link);
      link.click();
      link.remove();
      window.setTimeout(() => URL.revokeObjectURL(url), 0);
      break;
    }
    case "fetch_export_snapshot": {
      const res = await getText(branchPath(intent.session_uid, intent.branch_id));
      if (res.ok) {
        await dispatchAndExecute({
          type: "export_snapshot_loaded",
          snapshot: res.text,
          title: intent.title,
          copy: intent.copy,
          file_name: intent.file_name,
        });
      } else if (res.status === 401) {
        requireSignIn(intentGeneration);
      }
      break;
    }
    case "set_notify_away": {
      let enabled = Boolean(intent.enabled);
      if (enabled && typeof Notification !== "undefined" && Notification.permission !== "granted") {
        const answer = await Notification.requestPermission().catch(() => "denied");
        enabled = answer === "granted";
      }
      if (enabled && typeof Notification === "undefined") enabled = false;
      writeNotifyAway(enabled);
      if (enabled !== Boolean(intent.enabled)) {
        await dispatchAndExecute({ type: "notify_away", enabled });
      }
      break;
    }
    case "notify_away":
      if (document.hidden && typeof Notification !== "undefined" && Notification.permission === "granted") {
        try {
          new Notification(intent.title);
        } catch (err) {
          console.warn("notification failed", err);
        }
      }
      break;
    case "submit":
      await sendCommand(intent.command);
      break;
    case "select_model": {
      const resp = await sendCommand(intent.command);
      if (intentGeneration === addressGeneration && client?.active_team_id() == null &&
          intent.session_uid === client?.active_session_uid() && intent.branch_id === client?.active_branch_id() &&
          resp && !resp.code && resp.status !== "rejected") {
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
      flushDrafts(true);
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
    case "create_team": {
      const command = intent.command;
      if (intentGeneration !== addressGeneration || command?.session_uid !== activeSid ||
          Number(client?.active_team_id()) !== 0) break;
      const { status, data } = await postJsonWithStatus("/v1/commands", command);
      if (intentGeneration !== addressGeneration || client?.active_session_uid() !== command.session_uid) break;
      if (status >= 200 && status < 300 && typeof data?.team === "number") {
        syncUrlLocation(command.session_uid, "main", data.team);
        await loadTeamSnapshot(data.team);
      } else {
        client?.fail_team_create(command.op, data?.message || "Unable to create the team");
        if (status === 401) requireSignIn(intentGeneration);
        scheduleRender();
      }
      break;
    }
    case "team_post":
    case "team_command": {
      const team = intent.team_id;
      if (!isCurrentTeam(team, intentGeneration, activeSid)) break;
      const { status, data } = await postJsonWithStatus("/v1/commands", intent.command);
      if (!isCurrentTeam(team, intentGeneration, activeSid)) break;
      const ok = status >= 200 && status < 300 && !data?.code && data?.status !== "rejected";
      if (intent.kind === "team_post") {
        if (ok) await loadTeamSnapshot(team, true);
        if (!isCurrentTeam(team, intentGeneration, activeSid)) break;
        client.settle_team_post(team, intent.command.op, ok ? data?.message : undefined,
          ok ? undefined : data?.message || "Unable to send the post");
      } else if (ok) {
        await loadTeamSnapshot(team, true);
      } else {
        client.report_team_error(data?.message || "Unable to change the team");
      }
      if (status === 401) requireSignIn(intentGeneration);
      scheduleRender();
      break;
    }
    case "save_team_activity":
      try { window.localStorage.setItem(`vf-team-activity:${intent.team_id}`, String(intent.open)); } catch (_) {}
      break;
    case "check_archive_team": {
      if (intentGeneration !== addressGeneration || !client) break;
      const res = await getText(teamPath(intent.team_id));
      if (intentGeneration !== addressGeneration || !client) break;
      if (res.status === 401) requireSignIn(intentGeneration);
      else if (!res.ok) client.report_team_error(errorMessage(res.text, res.status));
      else {
        const snap = JSON.parse(res.text);
        if (snap.team === intent.team_id && snap.lead === intent.lead) {
          const next = JSON.parse(client.check_archive_team_json(res.text, intent.meta_rev));
          for (const action of next) await executeIntent(action, intentGeneration);
        }
      }
      scheduleRender();
      break;
    }
    case "archive_team": {
      if (intentGeneration !== addressGeneration) break;
      try {
        await archiveTeam(intent, intentGeneration);
      } catch (err) {
        if (intentGeneration === addressGeneration && client) client.report_team_error(String(err.message || err));
      }
      scheduleRender();
      break;
    }
    case "retire_team_member": {
      if (!isCurrentTeam(intent.team_id, intentGeneration, activeSid)) break;
      const res = await postTextJson(
        `${teamPath(intent.team_id)}/members/${encodeURIComponent(intent.session_uid)}/retire`,
        { apply_first: intent.apply_first },
      );
      if (!isCurrentTeam(intent.team_id, intentGeneration, activeSid)) break;
      client.settle_team_retire(intent.team_id, intent.session_uid, res.ok ? undefined : errorMessage(res.text, res.status));
      if (res.status === 401) requireSignIn(intentGeneration);
      else if (res.ok) await loadTeamSnapshot(intent.team_id, true);
      scheduleRender();
      break;
    }
    case "load_member_patch": {
      if (!intent.session_uid || !isCurrentTeam(intent.team_id, intentGeneration, activeSid)) break;
      const url = `/v1/teams/${encodeURIComponent(String(intent.team_id))}/members/${encodeURIComponent(intent.session_uid)}/patch`;
      try {
        const resp = await fetch(url);
        const text = await resp.text();
        if (isCurrentTeam(intent.team_id, intentGeneration, activeSid)) {
          if (resp.status === 401) requireSignIn(intentGeneration);
          client.set_team_member_patch(intent.team_id, intent.session_uid, resp.ok, text);
          scheduleRender();
        }
      } catch (err) {
        if (isCurrentTeam(intent.team_id, intentGeneration, activeSid)) {
          client.set_team_member_patch(intent.team_id, intent.session_uid, false, String(err));
          scheduleRender();
        }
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
    case "ask_btw":
      // The stream outlives this intent: later intents must not wait for the answer.
      streamBtw(intent, intentGeneration);
      break;
    case "cancel_btw":
      btwStreams.get(intent.req)?.abort();
      btwStreams.delete(intent.req);
      break;
    case "keep_btw": {
      const resp = await sendCommand({
        type: "keep_btw",
        addr: { session: intent.session_uid, branch: intent.branch_id },
        op: intent.op_id,
        anchor_head: intent.anchor_head ?? null,
        name: intent.name || null,
        question: intent.question,
        answer: intent.answer,
      });
      const ok = Boolean(resp && !resp.code && resp.status !== "rejected" && typeof resp.branch === "string");
      await dispatchAndExecute({
        type: "btw_kept",
        req: intent.req,
        session_uid: intent.session_uid,
        ok,
        branch: ok ? resp.branch : null,
        node: ok && typeof resp.node === "number" ? resp.node : null,
        name: intent.name || "",
        anchor_head: intent.anchor_head ?? null,
        question: intent.question,
        message: ok ? null : (resp?.message || null),
      });
      break;
    }
    case "search_messages": {
      const query = new URLSearchParams({ q: intent.query, limit: "20" });
      let res = null;
      let data = null;
      try {
        res = await fetch(`/v1/search?${query}`, { credentials: "same-origin" });
        const text = await res.text();
        data = text ? JSON.parse(text) : null;
      } catch (_) {}
      // A refused search still ends, so the palette never waits on it.
      if (res?.status === 401) requireSignIn(intentGeneration);
      await dispatchAndExecute({
        type: "message_search_loaded",
        seq: intent.seq,
        query: intent.query,
        response: res?.ok && Array.isArray(data?.hits) ? data : null,
        now_ms: Date.now(),
      });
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
    case "answer_user": {
      await sendCommand(intent.command);
      break;
    }
    case "checkout_branch":
      await loadBranchSnapshot(intent.session_uid, intent.branch_id);
      break;
    case "load_sessions":
      await loadSessionList(intentGeneration);
      break;
    case "load_archived_sessions":
      await loadSessionList(intentGeneration, true);
      break;
    case "save_collapsed_groups":
      try {
        window.localStorage.setItem(COLLAPSED_GROUPS_KEY, JSON.stringify(intent.groups));
      } catch {
        // The rail preserves the current choice while the page is open.
      }
      break;
    case "new_team_launchpad":
    case "new_session": {
      const generation = addressGeneration;
      const { status, data: opened } = await postJsonWithStatus("/v1/sessions", { cwd: intent.cwd });
      if (generation !== addressGeneration) break;
      if (status === 401) {
        requireSignIn(generation);
      } else if (opened?.session) {
        const loaded = await loadBranchSnapshot(opened.session, opened.branch || "main");
        if (loaded && intent.kind === "new_team_launchpad" && client?.activate_team_launchpad(opened.session)) {
          scheduleRender();
          await executeIntent({ kind: "focus_composer" }, addressGeneration);
        }
      } else {
        await dispatchAndExecute({
          type: "session_create_failed",
          message: opened?.message || (status ? `HTTP ${status}` : "The session could not be created."),
        });
      }
      break;
    }
    case "new_worktree_session": {
      const generation = addressGeneration;
      const { status, data: opened } = await postJsonWithStatus("/v1/sessions", {
        cwd: intent.cwd,
        worktree: true,
      });
      if (generation !== addressGeneration) break;
      if (status === 401) {
        requireSignIn(generation);
      } else if (opened?.session) {
        await loadBranchSnapshot(opened.session, opened.branch || "main");
      } else {
        await dispatchAndExecute({
          type: "session_create_failed",
          message: opened?.message || (status ? `HTTP ${status}` : "The worktree session could not be created."),
        });
      }
      break;
    }
    case "fetch_session_diff":
      await fetchSessionDiffAndWorktree(intent.session_uid);
      break;
    case "start_review":
    case "cancel_review":
    case "set_review_finding":
    case "fetch_review":
      await executeReviewIntent(intent, intentGeneration);
      break;
    case "revert_session_diff": {
      if (!intent.session_uid || !intent.request) break;
      let res;
      try {
        res = await postTextJson(
          `/v1/sessions/${encodeURIComponent(intent.session_uid)}/diff/revert-hunk`,
          intent.request,
        );
      } catch {
        if (intentGeneration !== addressGeneration) break;
        if (client) {
          client.handle_revert_diff_result_json(
            intent.session_uid,
            false,
            0,
            JSON.stringify({ message: "Could not reach the server." }),
          );
          scheduleRender();
        }
        break;
      }
      if (intentGeneration !== addressGeneration) break;
      if (res.status === 401) {
        if (client) {
          client.handle_revert_diff_result_json(
            intent.session_uid,
            false,
            401,
            JSON.stringify({ message: "Sign in required." }),
          );
          scheduleRender();
        }
        requireSignIn(intentGeneration);
        break;
      }
      if (client) {
        const nextIntents = JSON.parse(
          client.handle_revert_diff_result_json(
            intent.session_uid,
            res.ok,
            res.status,
            res.text || JSON.stringify({ message: `HTTP ${res.status}` }),
          ),
        );
        scheduleRender();
        for (const next of nextIntents) await executeIntent(next, intentGeneration);
      }
      break;
    }
    case "undo_session_diff_revert": {
      if (!intent.session_uid || !intent.undo_id) break;
      let res;
      try {
        res = await postTextJson(
          `/v1/sessions/${encodeURIComponent(intent.session_uid)}/diff/undo-revert`,
          { undo_id: intent.undo_id },
        );
      } catch {
        if (intentGeneration !== addressGeneration) break;
        if (client) {
          client.handle_undo_diff_revert_result_json(
            intent.session_uid,
            false,
            0,
            JSON.stringify({ message: "Could not reach the server." }),
          );
          scheduleRender();
        }
        break;
      }
      if (intentGeneration !== addressGeneration) break;
      if (res.status === 401) {
        if (client) {
          client.handle_undo_diff_revert_result_json(
            intent.session_uid,
            false,
            401,
            JSON.stringify({ message: "Sign in required." }),
          );
          scheduleRender();
        }
        requireSignIn(intentGeneration);
        break;
      }
      if (client) {
        const nextIntents = JSON.parse(
          client.handle_undo_diff_revert_result_json(
            intent.session_uid,
            res.ok,
            res.status,
            res.text || JSON.stringify({ message: `HTTP ${res.status}` }),
          ),
        );
        scheduleRender();
        for (const next of nextIntents) await executeIntent(next, intentGeneration);
      }
      break;
    }
    case "fetch_worktree_info":
      await fetchWorktreeInfo(intent.session_uid, intentGeneration);
      break;
    case "load_member_peek": {
      if (!intent.session_uid || !client) break;
      const team = Number(client.active_team_id());
      const sid = encodeURIComponent(intent.session_uid);
      if (!isCurrentTeam(team, intentGeneration, activeSid)) break;
      const diffRes = await getText(`/v1/sessions/${sid}/diff`);
      if (!isCurrentTeam(team, intentGeneration, activeSid) || client.active_peek_session_uid() !== intent.session_uid) break;
      if (diffRes.status === 401) requireSignIn(intentGeneration);
      else if (diffRes.ok) {
        client.set_member_peek_json(intent.session_uid, diffRes.text);
        scheduleRender();
      }
      break;
    }
    case "apply_worktree": {
      if (!intent.session_uid) break;
      const res = await postTextJson(
        `/v1/sessions/${encodeURIComponent(intent.session_uid)}/worktree/apply`,
        { dry_run: Boolean(intent.dry_run) },
      );
      if (res.status === 401) {
        requireSignIn(intentGeneration);
        break;
      }
      if (client) {
        const nextIntents = JSON.parse(
          client.handle_apply_patch_result_json(
            "worktree",
            intent.session_uid,
            res.ok,
            Boolean(intent.dry_run),
            res.text || JSON.stringify({ message: `HTTP ${res.status}` }),
          ),
        );
        scheduleRender();
        for (const next of nextIntents) await executeIntent(next, intentGeneration);
      }
      break;
    }
    case "apply_team_member_patch": {
      if (!intent.session_uid || !isCurrentTeam(intent.team_id, intentGeneration, activeSid)) break;
      const res = await postTextJson(
        `/v1/teams/${encodeURIComponent(String(intent.team_id))}/members/${encodeURIComponent(intent.session_uid)}/apply-patch`,
        { dry_run: Boolean(intent.dry_run) },
      );
      if (!isCurrentTeam(intent.team_id, intentGeneration, activeSid)) break;
      if (res.status === 401) {
        requireSignIn(intentGeneration);
        break;
      }
      if (client) {
        const nextIntents = JSON.parse(
          client.handle_apply_patch_result_json(
            "team",
            intent.session_uid,
            res.ok,
            Boolean(intent.dry_run),
            res.text || JSON.stringify({ message: `HTTP ${res.status}` }),
          ),
        );
        scheduleRender();
        for (const next of nextIntents) await executeIntent(next, intentGeneration);
      }
      break;
    }
    case "check_archive_worktree": {
      if (!intent.session_uid) break;
      const res = await getText(`/v1/sessions/${encodeURIComponent(intent.session_uid)}/diff`);
      if (intentGeneration !== addressGeneration) break;
      if (res.status === 401) {
        requireSignIn(intentGeneration);
        break;
      }
      if (res.ok && client) {
        const nextIntents = JSON.parse(
          client.handle_archive_diff_check_json(intent.session_uid, res.text),
        );
        scheduleRender();
        for (const next of nextIntents) await executeIntent(next, intentGeneration);
      } else if (client) {
        client.handle_archive_check_error(intent.session_uid, errorMessage(res.text, res.status));
        scheduleRender();
      }
      break;
    }
    case "remove_worktree_and_archive": {
      if (!intent.session_uid || intentGeneration !== addressGeneration) break;
      try {
        const delRes = await fetch(`/v1/sessions/${encodeURIComponent(intent.session_uid)}/worktree`, {
          method: "DELETE",
          credentials: "same-origin",
        });
        if (delRes.status === 401) {
          requireSignIn(intentGeneration);
          break;
        }
        if (!delRes.ok && delRes.status !== 404) {
          const msg = errorMessage(await delRes.text(), delRes.status);
          if (client) {
            client.handle_archive_check_error(intent.session_uid, msg);
            scheduleRender();
          }
          break;
        }
      } catch (err) {
        if (client) {
          client.handle_archive_check_error(intent.session_uid, String(err));
          scheduleRender();
        }
        break;
      }
      await updateSession({
        session_uid: intent.session_uid,
        expected_meta_rev: intent.expected_meta_rev,
        archived: true,
      }, intentGeneration);
      break;
    }
    case "edit_session_title":
      editSessionTitle(intent);
      break;
    case "update_session":
      if (intentGeneration === addressGeneration) await updateSession(intent, intentGeneration);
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
    case "session_tree":
      void sessionTree(intent.request, intentGeneration);
      break;
    case "save_tree_summary":
      try { localStorage.setItem("vf.treeSummary", JSON.stringify(intent.enabled)); } catch {}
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
    case "stop_jobs": {
      const session = encodeURIComponent(intent.session_uid);
      const jobPath = intent.job_id ? `/${encodeURIComponent(intent.job_id)}` : "";
      const { status, data } = await postJsonWithStatus(`/v1/sessions/${session}/jobs${jobPath}/stop`, {});
      if (status === 401) requireSignIn(intentGeneration);
      const ok = status >= 200 && status < 300;
      if (client?.active_session_uid() !== intent.session_uid) {
        if (ok) await dispatchAndExecute({ type: "sessions_stale" });
        break;
      }
      const payload = ok
        ? jsonBody(intent.job_id ? [data] : data?.jobs)
        : data?.message || "Could not stop the processes.";
      client.settle_jobs_json(intent.job_id ?? undefined, ok, payload || "");
      scheduleRender();
      break;
    }
    case "refresh_jobs": {
      const res = await getText(branchPath(intent.session_uid, intent.branch_id));
      if (res.status === 401) requireSignIn(intentGeneration);
      if (intentGeneration !== addressGeneration || client?.active_session_uid() !== intent.session_uid) break;
      let jobs;
      if (res.ok) {
        try { jobs = jsonBody(JSON.parse(res.text).jobs ?? []); } catch (_) {}
      }
      client.refresh_jobs_json(intent.revision, jobs);
      scheduleRender();
      break;
    }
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

let sessionListRequest = 0;
let archivedListRequest = 0;

async function loadSessionList(generation, archived = false) {
  const request = archived ? ++archivedListRequest : ++sessionListRequest;
  const failed = { type: archived ? "archived_sessions_failed" : "sessions_failed" };
  const query = archived ? "archived=true&limit=50" : "limit=100";
  const res = await getText(`/v1/sessions?${query}`);
  if (request !== (archived ? archivedListRequest : sessionListRequest)) return;
  if (generation !== addressGeneration) {
    await dispatchAndExecute({ type: "session_list_aborted", archived });
    return;
  }
  let page;
  if (res.ok) {
    try {
      page = JSON.parse(res.text);
    } catch (_) {}
  }
  await dispatchAndExecute(page ? {
    type: archived ? "archived_sessions_loaded" : "sessions_loaded",
    page,
    now_ms: Date.now(),
  } : failed);
  if (res.status === 401) requireSignIn(generation);
}

async function updateSession(
  { session_uid: sessionUid, expected_meta_rev: expectedMetaRev, title, archived, cwd, force },
  generation,
) {
  const body = { expected_meta_rev: expectedMetaRev };
  if (title != null) body.title = title;
  if (archived != null) body.archived = archived;
  if (cwd != null) body.cwd = cwd;
  if (force === true) body.force = true;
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
  if (generation !== addressGeneration) {
    if (res?.ok) await dispatchAndExecute({
      type: archived == null ? "sessions_stale" : "session_archive_stale",
    });
    return;
  }
  if (res?.ok && data?.uid === sessionUid) {
    await dispatchAndExecute({
      type: "session_updated",
      summary: data,
      archive_requested: archived === true,
    });
  } else {
    await dispatchAndExecute({
      type: "session_update_failed",
      session_uid: sessionUid,
      code: data?.code ?? null,
      message: data?.message || (res ? `HTTP ${res.status}` : "The session could not be changed."),
    });
    if (res?.status === 401) requireSignIn(generation);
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
    // The canvas draws the field's frame under it, so the input only draws text.
    border: "0", borderRadius: "6px", outline: "none",
    background: "transparent", color: "var(--ink)", font: "400 13px/18px var(--font-sans)",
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

async function postTextJson(url, body) {
  try {
    const res = await fetch(url, {
      method: "POST",
      headers: { "content-type": "application/json" },
      credentials: "same-origin",
      body: jsonBody(body),
    });
    return { ok: res.ok, status: res.status, text: await res.text() };
  } catch (err) {
    return { ok: false, status: 0, text: JSON.stringify({ message: String(err) }) };
  }
}

const diffRefreshState = { inFlight: false, dirty: false, seq: 0, sessionUid: "" };
let lastPeekRefreshMs = 0;

async function refreshSessionDiff(sessionUid) {
  if (!client || !sessionUid) return;
  if (diffRefreshState.sessionUid !== sessionUid) {
    diffRefreshState.inFlight = false;
    diffRefreshState.dirty = false;
    diffRefreshState.sessionUid = sessionUid;
  }
  if (diffRefreshState.inFlight) {
    diffRefreshState.dirty = true;
    return;
  }
  diffRefreshState.inFlight = true;
  diffRefreshState.dirty = false;
  const seq = ++diffRefreshState.seq;
  try {
    const diffRes = await getText(`/v1/sessions/${encodeURIComponent(sessionUid)}/diff`);
    if (seq !== diffRefreshState.seq || !client || client.active_session_uid() !== sessionUid) return;
    if (diffRes.ok) {
      client.set_session_diff_json(sessionUid, diffRes.text);
      scheduleRender();
    }
  } finally {
    diffRefreshState.inFlight = false;
    if (diffRefreshState.dirty && client && client.active_session_uid() === sessionUid) {
      diffRefreshState.dirty = false;
      refreshSessionDiff(sessionUid);
    }
  }
}

let worktreeInfoRequest = 0;

async function fetchWorktreeInfo(sessionUid, generation = addressGeneration) {
  if (!client || !sessionUid || generation !== addressGeneration ||
      client.active_session_uid() !== sessionUid) return;
  const request = ++worktreeInfoRequest;
  const res = await getText(`/v1/sessions/${encodeURIComponent(sessionUid)}/worktree`);
  if (!client || request !== worktreeInfoRequest || generation !== addressGeneration ||
      client.active_session_uid() !== sessionUid) return;
  if (res.status === 401) requireSignIn(generation);
  try {
    client.set_worktree_info_json(sessionUid, res.ok ? res.text : null);
    scheduleRender();
  } catch (_) {}
}

async function fetchSessionDiffAndWorktree(sessionUid) {
  if (!client || !sessionUid) return;
  await Promise.all([refreshSessionDiff(sessionUid), fetchWorktreeInfo(sessionUid)]);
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

const DRAFT_PREFIX = "vf.draft:";
const draftKeys = () => Object.keys(localStorage).filter(key => key.startsWith(DRAFT_PREFIX));

// Puts the drafts kept in this browser into the client before the first frame.
function loadDrafts() {
  const clock = localClock();
  client.set_local_clock_ms(clock.localMs, clock.offsetMs);
  let entries;
  try { entries = draftKeys().map(key => [key, localStorage.getItem(key)]); } catch (_) { return; }
  applyDraftWrites(client.load_drafts(JSON.stringify(entries)));
}

function flushDrafts(force) {
  if (client) applyDraftWrites(client.take_draft_writes(force));
}

// A full storage drops the oldest half of the drafts once, then gives up quietly.
function applyDraftWrites(raw) {
  if (!raw) return;
  const { clear, remove, set } = JSON.parse(raw);
  try {
    for (const key of [...(clear ? draftKeys() : []), ...remove]) localStorage.removeItem(key);
    for (const [key, value] of set) {
      try { localStorage.setItem(key, JSON.stringify(value)); } catch (_) {
        for (const old of JSON.parse(client.draft_storage_full(key))) localStorage.removeItem(old);
        try { localStorage.setItem(key, JSON.stringify(value)); } catch (_) {}
      }
    }
  } catch (_) {}
}

// A cached page keeps its streams open, and each one holds one of the few connections the browser
// allows per host. Leaving closes the stream and drops a pending address load, so nothing reopens
// a stream while the page is away.
function leavePage() {
  clearSceneImages();
  if (!client) return;
  flushDrafts(true);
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
      const peekUid = typeof client.active_peek_session_uid === "function" ? client.active_peek_session_uid() : null;
      if (peekUid && Date.now() - lastPeekRefreshMs >= 1000) {
        lastPeekRefreshMs = Date.now();
        executeIntent({ kind: "load_member_peek", session_uid: peekUid }, generation);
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

function teamPath(teamId) {
  return `/v1/teams/${encodeURIComponent(String(teamId))}`;
}

function isCurrentTeam(teamId, generation, lead) {
  return Boolean(client && generation === addressGeneration && !addressLoad &&
    Number(client.active_team_id()) === teamId && client.active_session_uid() === lead);
}

async function archiveTeam(intent, generation) {
  const { team_id: team, lead, meta_rev: revision, archived, force, stop = [] } = intent;
  if (stop.length) {
    const path = teamPath(team);
    const before = await getText(path);
    if (generation !== addressGeneration) return;
    if (before.status === 401) { requireSignIn(generation); return; }
    if (!before.ok) throw new Error(errorMessage(before.text, before.status));
    const snap = JSON.parse(before.text);
    if (snap.lead !== lead) return;
    const source = new EventSource(`${path}/events?after=${snap.last_seq || 0}`);
    const running = new Set(stop.map((target) => target.run));
    try {
      await new Promise((resolve, reject) => {
        const deadline = window.setTimeout(() => reject(new Error("The members are still stopping")), 15000);
        const settle = (error) => {
          window.clearTimeout(deadline);
          if (error) reject(error);
          else resolve();
        };
        source.onerror = () => settle(new Error("Unable to follow the stopping members"));
        let acknowledged = false;
        source.onmessage = ({ data }) => {
          const event = JSON.parse(data);
          if (event.kind === "run_closed") {
            running.delete(event.subject?.run);
            if (acknowledged && running.size === 0) settle();
          }
        };
        for (const run of running) {
          if (!snap.members.some((member) => member.run?.id === run)) running.delete(run);
        }
        postJsonWithStatus("/v1/commands", { type: "stop_members", team, targets: stop }).then(({ status, data }) => {
          if (generation !== addressGeneration) { settle(); return; }
          if (status === 401) { requireSignIn(generation); settle(); return; }
          if (!(status >= 200 && status < 300) || data?.code || data?.status === "rejected") {
            settle(new Error(data?.message || "Unable to stop the team"));
            return;
          }
          for (const target of data?.targets || []) {
            if (target.status === "skipped") running.delete(target.run);
          }
          acknowledged = true;
          if (running.size === 0) settle();
        }, settle);
      });
    } finally {
      source.close();
    }
  }
  if (generation !== addressGeneration) return;
  await updateSession({ session_uid: lead, expected_meta_rev: revision, archived, force }, generation);
  if (isCurrentTeam(team, generation, lead)) await loadTeamSnapshot(team, true);
}

async function loadTeamSnapshot(teamId, keepStream = false) {
  if (!client || teamId == null || teamId <= 0) return false;
  if (!keepStream) {
    addressLoad?.abort();
    addressLoad = null;
    client.begin_address_load();
    scheduleRender();
    addressGeneration += 1;
    closeEventStream();
  }
  const generation = addressGeneration;
  const lead = keepStream ? client.active_session_uid() : null;
  const { ok, status, text } = await getText(teamPath(teamId));
  if (generation !== addressGeneration || (keepStream && !isCurrentTeam(teamId, generation, lead))) return false;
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
    const snapshot = JSON.parse(text);
    if (snapshot.team !== teamId || typeof snapshot.lead !== "string" || (lead && snapshot.lead !== lead)) {
      throw new Error("Snapshot address did not match the selected team");
    }
    client.load_team_snapshot_json(text);
    const seq = Number(client.team_last_seq()) || 0;
    if (!keepStream) {
      syncUrlLocation(snapshot.lead, "main", teamId);
      try {
        client.set_team_activity_open(teamId, window.localStorage.getItem(`vf-team-activity:${teamId}`) === "true");
      } catch (_) {}
      connectTeamEventStream(teamId, seq);
      dispatchAndExecute({ type: "sessions_stale" });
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
      dispatchAndExecute({ type: "event_stream_opened" });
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
      if (inner && (
        (inner.type === "tool_call_updated" && (inner.status === "done" || inner.status === "failed" || inner.status === "denied")) ||
        (inner.type === "run_state" && inner.phase !== "running") ||
        inner.type === "file_rollback_settled"
      )) {
        refreshSessionDiff(sessionUid);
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

// Keys the ephemeral input hands to the app instead of editing its text.
const EPHEMERAL_KEYS = new Set(["Enter", "Tab", "ArrowUp", "ArrowDown", "PageUp", "PageDown"]);
const CLICK_SLOP_PX = 4;
const CLICK_INTERVAL_MS = 500;
let lastPress = { t: -Infinity, x: 0, y: 0, count: 0 };
let treeTouch = null;

function endTreeTouch() {
  if (treeTouch) window.clearTimeout(treeTouch.timer);
  treeTouch = null;
}

// Click count of a press: 2 selects a word, 3 a line. Counted here because pointer events do
// not carry it in every engine.
function clickCount(ev) {
  const near = Math.abs(ev.clientX - lastPress.x) <= CLICK_SLOP_PX &&
    Math.abs(ev.clientY - lastPress.y) <= CLICK_SLOP_PX;
  const count = near && ev.timeStamp - lastPress.t <= CLICK_INTERVAL_MS ? Math.min(lastPress.count + 1, 3) : 1;
  lastPress = { t: ev.timeStamp, x: ev.clientX, y: ev.clientY, count };
  return count;
}

function pointerFields(ev) {
  return {
    x: ev.clientX,
    y: ev.clientY,
    shift: ev.shiftKey,
    alt: ev.altKey,
    mod_primary: macKeyboard ? ev.metaKey : ev.ctrlKey,
    buttons: ev.buttons,
  };
}

function isCopyChord(ev, modPrimary) {
  return modPrimary && !ev.altKey && !ev.shiftKey && ev.key.toLowerCase() === "c";
}

// Writes the canvas text selection to the system clipboard. Returns whether there was one.
function copyCanvasSelection() {
  if (!client || !navigator.clipboard) return false;
  const text = client.selection_text();
  if (!text) return false;
  navigator.clipboard.writeText(text).catch((err) => console.error("copy failed", err));
  return true;
}

function wireDomListeners() {
  window.addEventListener("resize", () => scheduleRender());
  document.addEventListener("visibilitychange", () => {
    if (document.hidden) flushDrafts(true);
    dispatchAndExecute({ type: "visibility", hidden: document.hidden });
  });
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
    if (treeTouch?.id === ev.pointerId && Math.abs(ev.clientY - treeTouch.y) > CLICK_SLOP_PX) {
      window.clearTimeout(treeTouch.timer);
      const deltaY = treeTouch.y - ev.clientY;
      treeTouch.y = ev.clientY;
      dispatchAndExecute({ type: "wheel", x: ev.clientX, y: ev.clientY, delta_y: deltaY });
    }
    dispatchAndExecute({ type: "pointer_move", ...pointerFields(ev) });
  });
  canvas.addEventListener("pointerdown", (ev) => {
    // Capture keeps a text selection drag on the canvas when the pointer crosses an input,
    // a plugin frame or the window edge.
    if (ev.button === 0) {
      canvas.setPointerCapture(ev.pointerId);
      // A press on a canvas popover keeps the resident composer focused.
      if (InputAnchorPool.ephemeralPurpose.startsWith("tree-") ||
          (document.activeElement === textarea && textarea.style.pointerEvents === "none")) {
        ev.preventDefault();
      }
    }
    if (ev.button === 0 && ev.pointerType === "touch" && InputAnchorPool.ephemeralPurpose === "tree-search") {
      endTreeTouch();
      const fields = pointerFields(ev);
      treeTouch = { id: ev.pointerId, y: ev.clientY, timer: window.setTimeout(() => {
        if (InputAnchorPool.ephemeralPurpose === "tree-search") {
          dispatchAndExecute({ type: "pointer_down", ...fields, button: 2, touch: true });
        }
      }, 500) };
    }
    dispatchAndExecute({
      type: "pointer_down", ...pointerFields(ev), button: ev.button, clicks: clickCount(ev),
      touch: ev.pointerType === "touch",
    });
  });
  window.addEventListener("pointerup", (ev) => {
    endTreeTouch();
    dispatchAndExecute({ type: "pointer_up", ...pointerFields(ev) });
  });
  canvas.addEventListener("pointercancel", (ev) => {
    endTreeTouch();
    dispatchAndExecute({ type: "pointer_up", ...pointerFields(ev) });
  });
  canvas.addEventListener("pointerleave", () => {
    endTreeTouch();
    dispatchAndExecute({ type: "pointer_leave" });
  });
  document.documentElement.addEventListener("pointerleave", () => {
    dispatchAndExecute({ type: "pointer_leave" });
  });
  canvas.addEventListener("wheel", (ev) => {
    ev.preventDefault();
    dispatchAndExecute({
      type: "wheel", x: ev.clientX, y: ev.clientY,
      delta_x: ev.deltaX, delta_y: ev.deltaY, delta_mode: ev.deltaMode,
    });
  }, { passive: false });
  canvas.addEventListener("contextmenu", (ev) => {
    if (InputAnchorPool.ephemeralPurpose.startsWith("tree-")) ev.preventDefault();
  });

  document.addEventListener("copy", (ev) => {
    if (document.activeElement !== canvas || !ev.clipboardData) return;
    const text = client?.selection_text();
    if (!text) return;
    ev.clipboardData.setData("text/plain", text);
    ev.preventDefault();
  });

  window.addEventListener("keydown", async (ev) => {
    // The composer may blur while this event is still bubbling.
    if (ev.target === textarea || ev.target === ephemeralInput ||
        document.activeElement === textarea || document.activeElement === ephemeralInput ||
        ev.isComposing || ev.keyCode === 229 || imeComposing) return;
    const modPrimary = macKeyboard ? ev.metaKey : ev.ctrlKey;
    if (document.activeElement === canvas && isCopyChord(ev, modPrimary) && copyCanvasSelection()) {
      ev.preventDefault();
      return;
    }
    await dispatchShortcutEvent(ev, modPrimary);
  });

  ephemeralInput.addEventListener("focus", () => {
    dispatchAndExecute({ type: "clear_text_selection" });
  });
  ephemeralInput.addEventListener("input", () => {
    InputAnchorPool.ephemeralEvent("ephemeral_input", { text: ephemeralInput.value });
  });
  ephemeralInput.addEventListener("compositionstart", () => {
    InputAnchorPool.ephemeralComposing = true;
  });
  ephemeralInput.addEventListener("compositionend", () => {
    InputAnchorPool.ephemeralComposing = false;
    InputAnchorPool.ephemeralEvent("ephemeral_input", { text: ephemeralInput.value });
  });
  ephemeralInput.addEventListener("blur", () => {
    InputAnchorPool.ephemeralEvent("ephemeral_blur");
  });
  ephemeralInput.addEventListener("keydown", async (ev) => {
    ev.stopPropagation();
    if (ev.isComposing || ev.keyCode === 229 || InputAnchorPool.ephemeralComposing) return;
    const modPrimary = macKeyboard ? ev.metaKey : ev.ctrlKey;
    const treeKey = InputAnchorPool.ephemeralPurpose === "tree-search" && (
      ["ArrowLeft", "ArrowRight", "Home", "End"].includes(ev.key) ||
      (ev.key === " " && ephemeralInput.value === "") ||
      (modPrimary && ev.key.toLowerCase() === "l"));
    if (treeKey) {
      ev.preventDefault();
      InputAnchorPool.ephemeralEvent("ephemeral_key_down", { key: ev.key, shift: ev.shiftKey, mod_primary: modPrimary });
      return;
    }
    // Escape is a Ring 0 key, so it keeps its host route here.
    if (ev.key === "Escape") {
      await dispatchShortcutEvent(ev, modPrimary);
      return;
    }
    if (EPHEMERAL_KEYS.has(ev.key)) {
      ev.preventDefault();
      InputAnchorPool.ephemeralEvent("ephemeral_key_down", {
        key: ev.key, shift: ev.shiftKey, mod_primary: modPrimary,
      });
      return;
    }
    const nativeEdit = modPrimary && !ev.altKey && !ev.shiftKey &&
      ["a", "c", "v", "x", "z", "y"].includes(ev.key.toLowerCase());
    if ((modPrimary || ev.ctrlKey || ev.altKey) && !nativeEdit) {
      await dispatchShortcutEvent(ev, modPrimary);
    }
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
    if (InputAnchorPool.composerBlurPending) {
      InputAnchorPool.composerBlurPending = false;
      if (InputAnchorPool.composerParked) textarea.blur();
    }
    dispatchAndExecute({ type: "composer_composition", active: false });
    dispatchAndExecute({ type: "composer_input", text: textarea.value });
  });
  textarea.addEventListener("input", () => {
    dispatchAndExecute({ type: "composer_input", text: textarea.value });
  });
  textarea.addEventListener("keydown", async (ev) => {
    const modPrimary = macKeyboard ? ev.metaKey : ev.ctrlKey;
    if (ev.isComposing || ev.keyCode === 229 || imeComposing) {
      return;
    }
    const lowerKey = ev.key.toLowerCase();
    const isNativeEdit =
      modPrimary && !ev.altKey && !ev.shiftKey && ["a", "c", "v", "x", "z", "y"].includes(lowerKey) &&
      !(lowerKey === "z" && client?.tree_undo_available());
    if ((modPrimary || ev.ctrlKey || ev.altKey) && !isNativeEdit) {
      if (await dispatchShortcutEvent(ev, modPrimary)) {
        return;
      }
    }
    if (
      ev.key === "Tab" &&
      !modPrimary &&
      !ev.ctrlKey &&
      !ev.altKey &&
      !ev.shiftKey &&
      !client?.composer_has_slash_matches() &&
      client?.has_pending_pause_card?.()
    ) {
      ev.preventDefault();
      await dispatchShortcutEvent(ev, modPrimary);
      return;
    }

    const modified = ev.metaKey || ev.ctrlKey || ev.altKey;
    const { selectionStart: start, selectionEnd: end, value } = textarea;
    const inner = start !== end || (ev.key === "ArrowUp" && value.slice(0, start).includes("\n")) ||
      (ev.key === "ArrowDown" && value.slice(end).includes("\n"));
    if ((ev.key === "Enter" && !ev.shiftKey) ||
        ((ev.key === "Tab" || ev.key === "ArrowUp" || ev.key === "ArrowDown") &&
         client?.composer_has_slash_matches()) ||
        client?.composer_takes_arrow(ev.key, modified || ev.shiftKey, inner)) {
      ev.preventDefault();
    }
    if (ev.key === "Enter" && ev.repeat) return;
    if (ev.key === "Escape" && (ev.repeat || ev.metaKey || ev.ctrlKey || ev.altKey || ev.shiftKey)) return;
    dispatchAndExecute({
      type: "composer_key_down",
      key: ev.key,
      shift: ev.shiftKey,
      key_code: ev.keyCode || 0,
      is_composing: Boolean(ev.isComposing),
      modified,
      inner,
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

function randomHandle() {
  const bytes = new Uint8Array(32);
  crypto.getRandomValues(bytes);
  return Array.from(bytes, (b) => b.toString(16).padStart(2, "0")).join("");
}

function keepLocalPreview(handle, bitmap) {
  localPreviews.set(handle, { bitmap });
  while (localPreviews.size > MAX_LOCAL_PREVIEWS) {
    const [oldest, entry] = localPreviews.entries().next().value;
    entry.bitmap.close();
    localPreviews.delete(oldest);
  }
}

async function uploadAndAttachFiles(files, eventType) {
  if (files.length === 0) return;
  if (client?.team_text_only()) {
    await dispatchAndExecute({ type: eventType, files: [] });
    return;
  }
  const metas = await Promise.all(files.map(async (file, idx) => {
    const meta = {
      id: `att-${Date.now()}-${idx}`,
      name: file.name || "attachment",
      mime: file.type || "application/octet-stream",
      byte_len: file.size || 0,
    };
    if (INLINE_IMAGE_TYPES.has(meta.mime)) {
      try {
        const decoded = await decodeBounded(file);
        const handle = randomHandle();
        keepLocalPreview(handle, decoded.bitmap);
        Object.assign(meta, { width: decoded.width, height: decoded.height, preview: handle });
      } catch (_) {}
    }
    return meta;
  }));
  await dispatchAndExecute({ type: eventType, files: metas });
  for (let i = 0; i < files.length; i++) {
    pendingUploads.set(metas[i].id, { file: files[i], meta: metas[i] });
  }
  for (const meta of metas) await uploadAttachment(meta.id);
}

// Posts one file with XMLHttpRequest, so the tray sees upload progress. Progress reaches the
// view in steps of at least 2 percent.
function postBlob(file, meta, onProgress) {
  return new Promise((resolveUpload) => {
    const xhr = new XMLHttpRequest();
    xhr.open("POST", "/blob");
    xhr.setRequestHeader("content-type", meta.mime);
    xhr.setRequestHeader("x-file-name", encodeURIComponent(meta.name));
    xhr.upload.onprogress = (ev) => {
      if (ev.lengthComputable && ev.total > 0) onProgress(Math.floor((ev.loaded / ev.total) * 100));
    };
    xhr.onload = () => {
      let data = null;
      try { data = JSON.parse(xhr.responseText); } catch (_) {}
      resolveUpload({ status: xhr.status, data });
    };
    xhr.onerror = () => resolveUpload({ status: 0, data: null, error: "network error" });
    xhr.onabort = () => resolveUpload({ status: 0, data: null, error: "aborted" });
    xhr.send(file);
  });
}

async function uploadAttachment(id) {
  const pending = pendingUploads.get(id);
  if (!pending) return;
  const { file, meta } = pending;
  const generation = addressGeneration;
  let shown = 0;
  const res = await postBlob(file, meta, (pct) => {
    if (pct < 100 && pct - shown >= 2) {
      shown = pct;
      void dispatchAndExecute({
        type: "composer_attachment_updated",
        id,
        state: { status: "uploading", progress_pct: pct },
      });
    }
  });
  if (res.status >= 200 && res.status < 300) {
    pendingUploads.delete(id);
    await dispatchAndExecute({
      type: "composer_attachment_updated",
      id,
      state: { status: "ready", recipe_hash: res.data?.hash || "" },
    });
    return;
  }
  await dispatchAndExecute({
    type: "composer_attachment_updated",
    id,
    state: { status: "failed", message: res.error || `HTTP ${res.status}` },
  });
  if (res.status === 401) requireSignIn(generation);
}

// Each model list read takes a number when it starts. An answer older than the last one
// applied is dropped, so a slow read never puts back a state the person already moved past.
let modelCatalogSeq = 0;
let modelCatalogApplied = 0;
let lastModelsReachable = true;

async function readModelCatalog(request, generation, failure = null) {
  const seq = ++modelCatalogSeq;
  const res = await request().catch(() => null);
  if (res?.status === 401) {
    requireSignIn(generation);
    return;
  }
  let page = null;
  try {
    page = res ? await res.json() : null;
  } catch (_) {}
  if (seq < modelCatalogApplied) return;
  // A failed unload still answers with the list the server holds now.
  if (Array.isArray(page?.models)) {
    modelCatalogApplied = seq;
    const reachable = page.reachable ?? true;
    lastModelsReachable = reachable;
    await dispatchAndExecute({
      type: "models_loaded",
      page: {
        models: page.models,
        wired_limit_bytes: page.wired_limit_bytes ?? null,
        reachable,
        error: page.error ?? null,
        models_dir: page.models_dir ?? null,
        endpoint: page.endpoint ?? null,
        config_path: page.config_path ?? null,
      },
      error: res?.ok ? null : failure,
    });
  } else if (!res?.ok) {
    modelCatalogApplied = seq;
    const reason = failure || (res ? `HTTP ${res.status}` : "Network error");
    await dispatchAndExecute({
      type: "models_loaded",
      page: { models: [], wired_limit_bytes: null },
      error: reason,
    });
  }
}

async function boot() {
  try {
    await Promise.all([init(), document.fonts.ready]);
    if (!ctx) throw new Error("Canvas 2D is unavailable");
    client = new WasmClient(darkQuery.matches, safeMode);
    try { client.set_tree_summary(localStorage.getItem("vf.treeSummary") === "true"); } catch {}
    seedTextWidths();
    client.set_control_is_mod(!macKeyboard);
    client.set_op_prefix(instanceOpPrefix);
    client.set_reduced_motion(reducedMotionQuery.matches);
    client.set_now_ms(Math.floor(performance.now()));
    if (!(params.get("demo") && typeof client.load_demo_state === "function")) loadDrafts();
    if (bootRing0) {
      bootRing0.style.display = "none";
    }
    wireDomListeners();
    if (document.hidden) dispatchAndExecute({ type: "visibility", hidden: true });
    if (readNotifyAway()) dispatchAndExecute({ type: "notify_away", enabled: true });
    dispatchAndExecute({ type: "restore_collapsed_groups", groups: readCollapsedGroups() });

    const demoParam = params.get("demo");
    const themeParam = params.get("theme");
    if (themeParam === "light" || themeParam === "dark") {
      themePreference = themeParam;
      client.set_dark_mode(themeParam === "dark");
    }
    if (demoParam && typeof client.load_demo_state === "function") {
      // Fixture scenes name images by fixed handles. The screenshot host registers a picture for
      // each, kept at full size so the viewer's 100% frame shows real pixels.
      window.__vfDemoImage = async (hash, blob) => {
        const prev = localPreviews.get(hash);
        if (prev?.bitmap) prev.bitmap.close();
        localPreviews.set(hash, { bitmap: await createImageBitmap(blob) });
        sceneImageRevision += 1;
        scheduleRender();
      };
      window.__vfHasDemoImage = (hash) => localPreviews.has(hash);
      window.__vfDemoTrigger = (action) => {
        client.set_now_ms(Math.floor(performance.now()));
        client.trigger_demo_action(action);
        renderFrame(false);
      };
      window.__vfRenderNow = () => {
        renderFrame(false);
        return window.__vfLastFrame;
      };
      // Rebuilds a clean WasmClient in place on the loaded Wasm module so sequential fixture
      // captures never inherit state from an earlier scene.
      window.__vfRenderFixture = (scene, dark, _width, _height) => {
        window.clearTimeout(frameTimer);
        frameTimer = null;
        if (frameRaf !== null) {
          window.cancelAnimationFrame(frameRaf);
          frameRaf = null;
        }
        scheduledWidthCorrection = null;
        if (client) {
          client.free();
          client = null;
        }
        measuredKeys.clear();
        glassCache = null;
        glassWarmupFrames = 0;
        glassSlowStreak = 0;
        autoGlassTooSlow = false;
        securityDialogOpen = false;
        clearSceneImages();
        for (const [id, entry] of surfaceFrames.entries()) {
          entry.port?.close?.();
          entry.iframe.remove();
          surfaceFrames.delete(id);
        }
        if (textarea) {
          textarea.value = "";
          if (document.activeElement === textarea) textarea.blur();
          InputAnchorPool.park(textarea);
        }
        if (ephemeralInput) {
          ephemeralInput.value = "";
          if (document.activeElement === ephemeralInput) ephemeralInput.blur();
          InputAnchorPool.park(ephemeralInput);
        }
        InputAnchorPool.composerParked = true;
        InputAnchorPool.composerBlurPending = false;
        InputAnchorPool.ephemeralId = null;
        InputAnchorPool.ephemeralPurpose = "";
        InputAnchorPool.ephemeralComposing = false;
        window.__vfLastFrame = null;

        const isDark = Boolean(dark);
        themePreference = isDark ? "dark" : "light";
        client = new WasmClient(isDark, false);
        seedTextWidths();
        client.set_control_is_mod(!macKeyboard);
        client.set_op_prefix(instanceOpPrefix);
        client.set_reduced_motion(reducedMotionQuery.matches);
        client.set_now_ms(Math.floor(performance.now()));
        client.set_dark_mode(isDark);
        client.set_connection_connected();
        client.load_demo_state(scene);
        renderFrame(false);
        return window.__vfLastFrame;
      };
      client.set_connection_connected();
      client.load_demo_state(demoParam);
      scheduleRender();
      return;
    }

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
