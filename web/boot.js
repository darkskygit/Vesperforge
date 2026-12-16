import init, { WasmClient } from "./pkg/vf_web.js";

// Two stacked canvases: content below, overlay above. Glass on the overlay blurs the finished
// content canvas, and overlay only changes never repaint the content.
const canvas = document.getElementById("vf-layer-content");
const ctx = canvas.getContext("2d");
const overlayCanvas = document.getElementById("vf-layer-overlay");
const octx = overlayCanvas.getContext("2d");
const textarea = document.getElementById("vf-composer");
const ephemeralInput = document.getElementById("vf-ephemeral-input");
const ephemeralTextarea = document.getElementById("vf-ephemeral-textarea");
const surfacesRoot = document.getElementById("vf-surfaces");
const scrimPlate = document.getElementById("vf-scrim-plate");
const glassPlates = [...document.querySelectorAll(".vf-glass-plate")];
const stage = document.getElementById("vf-stage");
const liveRegion = document.getElementById("vf-live-region");
const bootRing0 = document.getElementById("vf-boot-ring0");
const bootStatus = document.getElementById("vf-boot-status");

const params = new URLSearchParams(window.location.search);
const safeMode = params.get("safe") === "1";
const darkQuery = window.matchMedia("(prefers-color-scheme: dark)");
const reducedMotionQuery = window.matchMedia("(prefers-reduced-motion: reduce)");
const reducedTransparencyQuery = window.matchMedia("(prefers-reduced-transparency: reduce)");
let reduceTransparency = reducedTransparencyQuery.matches;
const coarseQuery = window.matchMedia("(pointer: coarse)");
const hoverQuery = window.matchMedia("(hover: hover)");
const supportsBackdrop = CSS.supports("backdrop-filter", "blur(1px)") ||
  CSS.supports("-webkit-backdrop-filter", "blur(1px)");
const macKeyboard = navigator.userAgentData?.platform === "macOS" ||
  /Macintosh|iPad|iPhone/.test(navigator.userAgent);

let client = null;
let eventStream = null;
let connectionTarget = null;
let reconnecting = false;
let addressLoad = null;
let addressGeneration = 0;
let reconnectTimer = null;
let frameTimer = null;
let rafId = null;
let tickOnFrame = false;
let focusComposer = null;
let draftTimer = null;
let inputModality = "";
let stageViewport = { width: 0, height: 0, left: 0, top: 0 };
let keyboardClosing = false;
let lastDpr = window.devicePixelRatio || 1;
let reconnectSeconds = 1;
let imeComposing = false;
let securityDialogOpen = false;
const MAX_IFRAME_QUEUE = 64;
const surfaceFrames = new Map();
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
let imagesDirty = false;
let imagePlaceholder = null;
let contentCommands = [];
let overlayCommands = [];
let contentHasImages = false;
let overlayHasImages = false;
let glassMode = "auto";
let themePreference = "system";

function effectiveDark() {
  if (themePreference === "dark") return true;
  if (themePreference === "light") return false;
  return darkQuery.matches;
}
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

document.documentElement.lang = navigator.language || "en";
const measureCanvas = document.createElement("canvas");
measureCanvas.id = "vf-measure";
measureCanvas.style.display = "none";
measureCanvas.lang = document.documentElement.lang;
document.body.append(measureCanvas);
const measureCtx = measureCanvas.getContext("2d");
let lastMeasureFont = "";
let lastMeasureSpacing = "0px";

// The Wasm measurer calls Canvas2D only on a width-cache miss.
globalThis.__vfMeasureText = function vfMeasureText(text, sizePx, mono, weight) {
  if (!measureCtx || !text) return 0;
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
  return measureCtx.measureText(text).width;
};

function invalidateMeasurements() {
  fontMetricsCache.clear();
  fittedText.clear();
  client?.invalidate_text_measurements();
}

function refreshImageColors() {
  const style = getComputedStyle(document.documentElement);
  imagePlaceholder = { border: style.getPropertyValue("--sep").trim(), ink: style.getPropertyValue("--ink-3").trim() };
  imagesDirty = true;
}

function updateInputModality() {
  if (!client) return;
  const values = [coarseQuery.matches, hoverQuery.matches];
  const key = values.join("|");
  if (key === inputModality) return;
  inputModality = key;
  if (client.set_input_modality(...values)) scheduleRender();
}

function syncViewport() {
  // Holds the stage size steady during a press so a focus change cannot shift a hit target.
  if ((touchPointer !== null || mousePointer !== null) &&
      stageViewport.width > 0 && stageViewport.height > 0) {
    return stageViewport;
  }
  const viewport = window.visualViewport;
  const unzoomed = isUnzoomed(viewport);
  const closing = unzoomed && keyboardClosing && !isKeyboardTargetFocused();
  const width = unzoomed ? viewport.width : window.innerWidth;
  const height = !unzoomed
    ? window.innerHeight
    : closing
      ? Math.max(viewport.height, window.innerHeight)
      : viewport.height;
  const left = unzoomed ? viewport.offsetLeft : 0;
  const top = unzoomed && !closing ? viewport.offsetTop : 0;
  if (width !== stageViewport.width || height !== stageViewport.height ||
      left !== stageViewport.left || top !== stageViewport.top) {
    stageViewport = { width, height, left, top };
    stage.style.width = `${width}px`;
    stage.style.height = `${height}px`;
    stage.style.transform = left || top ? `translate3d(${left}px, ${top}px, 0)` : "";
  }
  return stageViewport;
}

function isKeyboardTargetFocused() {
  const active = document.activeElement;
  return Boolean(active) && (
    active === textarea ||
    active === ephemeralInput ||
    active === ephemeralTextarea ||
    active.tagName === "IFRAME"
  );
}

function isUnzoomed(viewport) {
  return Boolean(viewport) && Math.abs(viewport.scale - 1) < 0.01;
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
  warning: ["M8 2.6 14 13H2zM8 6.5v3.25", [8, 11.25, 0.6]],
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
  lock: ["M4.5 6.75h7A1.5 1.5 0 0 1 13 8.25v4A1.5 1.5 0 0 1 11.5 13.75h-7A1.5 1.5 0 0 1 3 12.25v-4A1.5 1.5 0 0 1 4.5 6.75zM5.5 6.75V4.5a2.5 2.5 0 0 1 5 0v2.25M8 9.75v1", ""],
  sun: ["M5.25 8a2.75 2.75 0 1 0 5.5 0a2.75 2.75 0 1 0-5.5 0zM8 1.75V3M8 13v1.25M1.75 8H3M13 8h1.25M3.6 3.6l.9.9m7 7 .9.9m0-8.8-.9.9m-7 7-.9.9", ""],
  power: ["M8 2v5.5M4.25 4.5a5.25 5.25 0 1 0 7.5 0", ""],
};
const icons = new Map();
function iconPaths(id, scale) {
  const key = `${id}:${scale}`;
  let paths = icons.get(key);
  if (!paths) {
    const source = ICON_PATHS[id];
    if (!source) throw new Error(`Unknown icon ${id}`);
    const [stroke, fill] = source;
    const fillPath = fill && new Path2D(typeof fill === "string" ? fill : undefined);
    // Represent a circle as an oval so its rasterization stays consistent across draws.
    if (Array.isArray(fill)) fillPath.arc(...fill, 0, 2 * Math.PI);
    paths = { stroke: stroke && new Path2D(stroke), fill: fillPath };
    icons.set(key, paths);
  }
  return paths;
}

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
  window.history.replaceState(window.history.state, "", `${url.pathname}${url.search}${url.hash}`);
}

function globalRoute(url) {
  const settings = url.searchParams.get("settings");
  if (settings !== null) {
    return { kind: "settings", tab: settings === "plugins" ? "plugins" : "general" };
  }
  const target = url.searchParams.get("page");
  if (!target) return null;
  const [plugin, view, extra] = target.split("/");
  if (!plugin || !view || extra !== undefined) return null;
  return { kind: "page", plugin, view, param: url.searchParams.get("param") };
}

function writeGlobalRoute(route) {
  const url = new URL(window.location.href);
  const wasGlobal = globalRoute(url) !== null;
  for (const key of ["settings", "page", "param"]) url.searchParams.delete(key);
  if (route?.kind === "settings") url.searchParams.set("settings", route.tab);
  if (route?.kind === "page") {
    url.searchParams.set("page", route.plugin + "/" + route.view);
    if (route.param != null) url.searchParams.set("param", route.param);
  }
  const address = url.pathname + url.search + url.hash;
  // All global tabs share one history entry so Back returns to the session.
  if (route && !wasGlobal) window.history.pushState({ vfGlobal: true }, "", address);
  else window.history.replaceState(route ? window.history.state : null, "", address);
}

async function restoreHistoryRoute() {
  if (!client) return;
  const url = new URL(window.location.href);
  const session = url.searchParams.get("session");
  const branch = url.searchParams.get("branch") || "main";
  const team = url.searchParams.get("team");
  if (team && /^\d+$/.test(team) && Number(team) !== client.active_team_id()) {
    await loadTeamSnapshot(Number(team));
  } else if (session && (session !== client.active_session_uid() || branch !== client.active_branch_id())) {
    await loadBranchSnapshot(session, branch);
  }
  await dispatchAndExecute({ type: "global_route", route: globalRoute(url) });
}

let globalSettingsRequest = 0;
const globalPluginWrites = new Set();

async function readGlobalSettings(generation = addressGeneration) {
  const request = ++globalSettingsRequest;
  const response = await fetch("/v1/settings", { cache: "no-store", credentials: "same-origin" }).catch(() => null);
  if (!response || !client || generation !== addressGeneration || request !== globalSettingsRequest) return;
  if (response.status === 401) {
    requireSignIn(generation);
  } else if (response.ok) {
    const payload = await response.text().catch(() => "");
    if (generation === addressGeneration && request === globalSettingsRequest && payload) {
      canLoadImages = true;
      await dispatchAndExecute({ type: "global_settings", payload });
    }
  }
}

async function writeGlobalPlugin(intent, generation) {
  const plugin = intent.plugin_id;
  if (globalPluginWrites.has(plugin) || generation !== addressGeneration) return;
  globalPluginWrites.add(plugin);
  try {
    const reload = intent.kind === "reload_global_plugin";
    const url = reload ? `/v1/plugins/${encodeURIComponent(plugin)}/reload` : "/v1/settings";
    const response = await fetch(url, {
      method: "POST", credentials: "same-origin",
      ...(reload ? {} : { headers: { "content-type": "application/json" },
        body: jsonBody({ plugin_id: plugin, enabled: intent.enabled }) }),
    }).catch(() => null);
    if (generation !== addressGeneration || !client) return;
    if (response?.status === 401) requireSignIn(generation);
    else if (response?.ok) await readGlobalSettings(generation);
    else {
      client.push_toast(response ? errorMessage(await response.text().catch(() => ""), response.status) : "Could not update plugin");
      scheduleRender();
    }
  } finally {
    globalPluginWrites.delete(plugin);
  }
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

function scheduleRender() {
  if (!client) return;
  if (document.hidden) {
    const { title, away, intents } = JSON.parse(client.service_hidden_page_json());
    document.title = title;
    syncAwayIcon(away);
    for (const intent of intents) {
      executeIntent(intent).catch((err) => console.error("background intent failed", err));
    }
    return;
  }
  if (rafId !== null) return;
  rafId = window.requestAnimationFrame(() => {
    rafId = null;
    if (document.hidden) return;
    if (tickOnFrame) {
      tickOnFrame = false;
      dispatchAndExecute({ type: "tick", now_ms: Math.floor(performance.now()) }, false);
    }
    renderFrame();
  });
}

function cancelFrame() {
  if (rafId !== null) window.cancelAnimationFrame(rafId);
  window.clearTimeout(frameTimer);
  rafId = frameTimer = null;
  tickOnFrame = false;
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

function renderFrame() {
  if (!client || !ctx) return;
  const { width: w, height: h } = syncViewport();
  const dpr = window.devicePixelRatio || 1;
  if (dpr !== lastDpr) {
    lastDpr = dpr;
    invalidateMeasurements();
  }
  let resized = false;
  for (const layer of [canvas, overlayCanvas]) {
    if (layer.width !== Math.round(w * dpr) || layer.height !== Math.round(h * dpr)) {
      layer.width = Math.round(w * dpr);
      layer.height = Math.round(h * dpr);
      resized = true;
    }
  }
  if (resized && !overlayWarmed) {
    octx.clearRect(0, 0, 1, 1);
    overlayWarmed = true;
  }

  let frame;
  try {
    client.set_now_ms(Math.floor(performance.now()));
    const clock = localClock();
    client.set_local_clock_ms(clock.localMs, clock.offsetMs);
    frame = JSON.parse(client.render_frame_json(w, h, dpr));
  } catch (err) {
    console.error("render_frame failed", err);
    return;
  }
  const detail = addressLoad ? null : client.take_turn_detail_request();
  if (detail) void fetchTurnDetail(JSON.parse(detail), addressGeneration);
  document.title = frame.title || "VF Harness";
  syncAwayIcon(frame.away);
  securityDialogOpen = Boolean(frame.security_dialog_open);
  if (liveRegion && frame.live_announcement) {
    liveRegion.textContent = frame.live_announcement;
  }
  window.clearTimeout(frameTimer);
  frameTimer = null;
  tickOnFrame = frame.next_timer_ms > 0 && frame.next_timer_ms <= 20;
  if (tickOnFrame) {
    scheduleRender();
  } else if (frame.next_timer_ms > 0) {
    frameTimer = window.setTimeout(() => {
      frameTimer = null;
      tickOnFrame = true;
      scheduleRender();
    }, frame.next_timer_ms);
  }

  if (!frame.content_unchanged) {
    contentCommands = frame.scene.commands;
    contentHasImages = contentCommands.some(({ op }) => op === "image");
  }
  if (!frame.overlay_unchanged) {
    overlayCommands = frame.scene.overlay;
    overlayHasImages = overlayCommands.some(({ op }) => op === "image");
  }
  if (!frame.content_unchanged || !frame.overlay_unchanged || imagesDirty) {
    syncSceneImages(contentCommands, overlayCommands);
  }
  const repaintImages = imagesDirty;
  imagesDirty = false;
  if (resized || !frame.content_unchanged || (repaintImages && contentHasImages)) {
    paintLayer(ctx, contentCommands, dpr, w, h, resized || repaintImages ? null : frame.content_damage);
  }
  if (resized || !frame.overlay_unchanged || (repaintImages && overlayHasImages)) {
    if (overlayPainted || overlayCommands.length) {
      paintLayer(octx, overlayCommands, dpr, w, h, null, overlayPainted && !resized);
    }
    overlayPainted = overlayCommands.length > 0;
  }
  canvas.style.cursor = frame.scene.cursor || "default";
  syncDomAnchors(frame);

  for (const intent of frame.intents || []) {
    executeIntent(intent).catch((err) => console.error("frame intent failed", err));
  }
  if (focusComposer) {
    const atEnd = focusComposer === "focus_composer_at_end";
    focusComposer = null;
    if (!InputAnchorPool.composerParked && !securityDialogOpen) {
      textarea.focus({ preventScroll: true });
      if (atEnd) textarea.setSelectionRange(textarea.value.length, textarea.value.length);
    }
  }

  // Apply backdrop styles after the input pool has focused and laid out its anchor.
  syncPlates(frame);
  if (typeof client.load_demo_state === "function") {
    frame.scene.commands = contentCommands;
    frame.scene.overlay = overlayCommands;
    window.__vfLastFrame = frame;
    window.__vfLastNowMs = Math.floor(performance.now());
    window.__vfOnFrameRendered?.(window.__vfLastNowMs);
  }
}

function paintLayer(context, commands, dpr, w, h, damage, clear = true) {
  context.save();
  context.setTransform(dpr, 0, 0, dpr, 0, 0);
  if (damage) {
    const y = Math.floor(damage.y * dpr) / dpr;
    const bottom = Math.ceil((damage.y + damage.h) * dpr) / dpr;
    context.clearRect(0, y, w, bottom - y);
    context.beginPath();
    context.rect(0, y, w, bottom - y);
    context.clip();
    let layerDepth = 0;
    for (const cmd of commands) {
      if (cmd.op === "push_layer") layerDepth++;
      if (layerDepth !== 0 || !outsideDamageY(cmd, y, bottom)) drawCommand(context, cmd);
      if (cmd.op === "pop_layer") layerDepth--;
    }
  } else {
    if (clear) context.clearRect(0, 0, w, h);
    for (const cmd of commands) drawCommand(context, cmd);
  }
  context.restore();
}

function outsideDamageY(cmd, top, bottom) {
  const outside = (y1, y2, margin) => y2 + margin < top || y1 - margin > bottom;
  switch (cmd.op) {
    case "text":
    case "text_run": {
      const y = cmd.baseline ?? cmd.y;
      const textOutside = outside(y, y + (cmd.line_height ?? 0), 2 * cmd.size);
      const bg = cmd.background?.rect;
      return textOutside && (!bg || outside(bg.y, bg.y + bg.h, 2));
    }
    case "fill_rect": case "stroke_rect": case "image": case "icon":
    case "gradient_fill": case "gradient_stroke": case "linear_gradient":
      return outside(cmd.rect.y, cmd.rect.y + cmd.rect.h, (cmd.width ?? 0) + 2);
    case "line":
      return outside(Math.min(cmd.y1, cmd.y2), Math.max(cmd.y1, cmd.y2), cmd.width + 2);
    default:
      return false;
  }
}

function dropSceneImage(hash, entry) {
  sceneImages.delete(hash);
  entry.controller?.abort();
  entry.bitmap?.close();
  entry.full?.close();
  imagesDirty = true;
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
    imagesDirty = true;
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
  const generation = addressGeneration;
  const res = await fetch(`/blob/${hash}`, {
    mode: "same-origin", credentials: "same-origin", redirect: "error", signal,
  });
  if (res.status === 401 && !signal.aborted) requireSignIn(generation);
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
          entry.loadedAt = performance.now();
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
          imagesDirty = true;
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
      imagesDirty = true;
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
    if (entry?.loadedAt !== undefined && !reducedMotionQuery.matches && typeof client?.load_demo_state !== "function") {
      const alpha = Math.min(1, (performance.now() - entry.loadedAt) / 120);
      c.globalAlpha *= alpha;
      imagesDirty ||= alpha < 1;
      if (imagesDirty) scheduleRender();
    }
    c.drawImage(bitmap, rect.x + (rect.w - w) / 2, rect.y + (rect.h - h) / 2, w, h);
    c.restore();
    return;
  }
  c.save();
  c.strokeStyle = imagePlaceholder.border;
  c.lineWidth = 1;
  drawRoundedRect(c, rect, radius || 8);
  c.stroke();
  if (!entry || entry.state === "failed") {
    const size = Math.min(20, rect.w, rect.h);
    drawIcon(c, {
      id: "image", color: imagePlaceholder.ink, stroke: 1.5,
      rect: { x: rect.x + (rect.w - size) / 2, y: rect.y + (rect.h - size) / 2, w: size, h: size },
    });
  }
  c.restore();
}

function drawRoundedRect(c, rect, radius) {
  c.beginPath();
  c.roundRect(rect.x, rect.y, rect.w, rect.h, Math.max(0, radius));
}

let overlayPainted = false;
let overlayWarmed = false;
let activePlates = null;
let appliedSolid = null;
export function setGlassMode(mode) {
  if (!["auto", "translucent", "solid"].includes(mode) || mode === glassMode) return;
  glassMode = mode;
  scheduleRender();
}

function syncPlates(frame) {
  const forceSolid = glassMode === "solid" || reduceTransparency || !supportsBackdrop;
  if (!frame.overlay_unchanged) activePlates = frame;
  else if (forceSolid === appliedSolid) return;
  appliedSolid = forceSolid;
  const scrim = activePlates?.scrim;
  scrimPlate.style.backgroundColor = scrim?.color ?? "";
  scrimPlate.style.opacity = scrim?.opacity ?? 0;
  const specs = activePlates?.glass_plates ?? [];
  while (glassPlates.length < specs.length) {
    const plate = document.createElement("div");
    plate.className = "vf-glass-plate";
    plate.setAttribute("aria-hidden", "true");
    glassPlates.at(-1).after(plate);
    glassPlates.push(plate);
  }
  for (const [index, plate] of glassPlates.entries()) {
    const spec = specs[index];
    if (!spec) {
      plate.classList.remove("vf-glass-active");
      continue;
    }
    const { x, y, w, h } = spec.rect;
    const solid = forceSolid || spec.solid;
    const filter = solid ? "none" : `blur(${spec.blur_px}px) saturate(${spec.saturate})`;
    Object.assign(plate.style, {
      width: `${w}px`,
      height: `${h}px`,
      borderRadius: `${spec.radius}px`,
      backgroundColor: solid ? spec.solid_fill : spec.fill,
      backdropFilter: filter,
      webkitBackdropFilter: filter,
      boxShadow: `var(--vf-shadow-${spec.shadow_tier}) ${spec.shadow_color}`,
    });
    plate.style.setProperty("--vf-border-top", spec.border_top);
    plate.style.setProperty("--vf-border-bottom", spec.border_bottom);
    plate.style.setProperty("--vf-plate-opacity", spec.opacity);
    plate.style.setProperty("--vf-plate-translation", `translate3d(${x}px, ${y}px, 0)`);
    plate.classList.add("vf-glass-active");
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
  c.roundRect(rect.x + rect.w, rect.y, -rect.w, rect.h, radius);
  c.clip();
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
  const scale = Math.min(rect.w, rect.h) / 16;
  const paths = iconPaths(id, scale);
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

function drawText(c, cmd) {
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

function drawCommand(c, cmd) {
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
      drawText(c, cmd);
      break;
    case "text_run":
      if (cmd.background) {
        c.fillStyle = cmd.background.color;
        drawRoundedRect(c, cmd.background.rect, 4.0);
        c.fill();
      }
      drawText(c, cmd);
      break;
    case "image":
      drawSceneImage(c, cmd);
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
    default:
      throw new Error(`Unknown draw command ${cmd.op}`);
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
  rename: null,
  renameSession(intent) {
    this.finishRename(false);
    this.rename = intent;
  },

  finishRename(keep) {
    const rename = this.rename;
    if (!rename) return;
    this.rename = null;
    const title = keep ? ephemeralInput.value : null;
    dispatchAndExecute({ type: "session_title_edited", session_uid: rename.session_uid, title });
  },

  ephemeralNode: ephemeralInput,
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
      const multiline = purpose.startsWith("plugin-field-multiline");
      const el = multiline ? ephemeralTextarea : ephemeralInput;
      if (el !== this.ephemeralNode) {
        const previous = this.ephemeralNode;
        if (this.rename) this.finishRename(true);
        this.ephemeralPurpose = "";
        this.ephemeralNode = el;
        this.park(previous);
        if (document.activeElement === previous) previous.blur();
      }
      const opening = this.ephemeralId !== anchor.id || !this.ephemeralPurpose;
      const isWorkspace = purpose === "workspace";
      const isRename = purpose === "session-title";
      el.classList.toggle("vf-title-field", isRename);
      if (isRename) el.maxLength = 200;
      else el.removeAttribute("maxlength");
      this.place(el, anchor);
      const animated = isRename || purpose === "palette" || purpose.startsWith("tree-");
      el.style.opacity = animated ? frame.ephemeral_opacity ?? 1 : 1;
      el.style.pointerEvents = anchor.inert ? "none" : "auto";
      el.style.color = frame.composer_theme.foreground;
      const mono = isWorkspace || purpose.startsWith("plugin-field") && purpose.endsWith("-mono");
      el.style.fontFamily = mono
        ? (frame.composer_theme.font_mono || MONO_FONT)
        : frame.composer_theme.font_sans;
      const fontSize = mono ? frame.composer_theme.mono_font_size_px
        : isRename || purpose === "tree-label" ? frame.composer_theme.ui_font_size_px : frame.composer_theme.font_size_px;
      el.style.fontSize = `${fontSize}px`;
      el.style.lineHeight = `${multiline ? frame.composer_theme.line_height_px : anchor.rect.h}px`;
      el.placeholder = placeholder;
      el.setAttribute("aria-label", purpose === "tree-label"
        ? "Bookmark label" : purpose === "tree-search" ? "Search session tree" : placeholder);
      if (anchor.inert) {
        if (this.rename) this.finishRename(true);
        this.ephemeralPurpose = "";
        this.ephemeralComposing = false;
        el.tabIndex = -1;
        el.setAttribute("aria-hidden", "true");
        this.releaseEphemeralFocus();
        return;
      }
      if (opening) {
        if (!isRename && this.rename) this.finishRename(true);
        this.ephemeralId = anchor.id;
        this.ephemeralPurpose = purpose;
        this.ephemeralComposing = false;
        el.value = text;
        if (!securityDialogOpen) {
          el.focus({ preventScroll: true });
          if (isWorkspace || isRename) el.select();
        }
      } else if (!isRename && !this.ephemeralComposing && el.value !== text) {
        el.value = text;
        if (isWorkspace && !securityDialogOpen) {
          el.focus({ preventScroll: true });
          el.setSelectionRange(text.length, text.length);
        }
      }
      return;
    }
    if (this.rename) this.finishRename(true);
    if (this.ephemeralId === null) return;
    this.ephemeralId = null;
    this.ephemeralPurpose = "";
    this.ephemeralNode.classList.remove("vf-title-field");
    this.ephemeralComposing = false;
    this.ephemeralNode.value = "";
    this.park(this.ephemeralNode);
    this.releaseEphemeralFocus();
  },

  releaseEphemeralFocus() {
    if (document.activeElement === this.ephemeralNode) {
      if (!this.composerParked && !securityDialogOpen) {
        textarea.focus({ preventScroll: true });
      } else {
        this.ephemeralNode.blur();
      }
    }
  },

  ephemeralEvent(type, fields = {}) {
    if (!this.ephemeralPurpose || this.ephemeralPurpose === "session-title") return;
    dispatchAndExecute({ type, id: this.ephemeralId, purpose: this.ephemeralPurpose, ...fields });
  },
};

async function dispatchAndExecute(uiEvent, requestFrame = true, runIntents = true) {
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
  if (requestFrame && (uiEvent.type !== "pointer_move" || client.pointer_changed())) scheduleRender();
  if (["composer_input", "composer_key_down", "composer_attachment_removed",
       "composer_attachment_state", "composer_paste_files", "stage_drop_files",
       "pointer_down", "touch_end", "ephemeral_key_down"].includes(uiEvent.type)) scheduleDraftWrites();
  if (!runIntents) return;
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
  abortAddressLoad();
  canLoadImages = false;
  clearSceneImages();
  closeEventStream();
  client.set_connection_auth_required();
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
        scheduleDraftWrites();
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

function abortAddressLoad() {
  addressLoad?.abort();
  addressLoad = null;
}

function beginSnapshotLoad(target) {
  abortAddressLoad();
  closeEventStream();
  addressGeneration += 1;
  connectionTarget = target;
  const load = new AbortController();
  addressLoad = load;
  client.begin_address_load();
  scheduleRender();
  return load;
}

function showConnectionError(target, generation, status, text) {
  if (generation !== addressGeneration || !client) return;
  if (status === 401) {
    requireSignIn(generation);
    return;
  }
  closeEventStream();
  if (target && [403, 404, 410].includes(status)) {
    client.set_connection_unavailable(Boolean(target.team));
    dispatchAndExecute({ type: "sessions_stale" });
  } else {
    client.set_connection_error(status ? errorMessage(text, status) : text);
  }
  scheduleRender();
}

async function readAddressSnapshot(url, target, generation, signal, current, matchesAddress, apply) {
  let response;
  let raw;
  let snapshot;
  try {
    response = await fetch(url, { signal });
    raw = await response.text();
    if (!current()) return null;
    if (!response.ok) {
      showConnectionError(target, generation, response.status, raw);
      return null;
    }
    snapshot = JSON.parse(raw);
  } catch (err) {
    if (current()) showConnectionError(target, generation, 0, String(err));
    return null;
  }
  try {
    if (!matchesAddress(snapshot)) throw new Error("Snapshot address mismatch");
    apply(raw);
  } catch (_) {
    showConnectionError(target, generation, 0, "The app was updated. Reload the page to continue.");
    return null;
  }
  return snapshot;
}

async function loadBranchSnapshot(sessionUid, branchId) {
  if (!client || !sessionUid) return false;
  const branch = branchId || "main";
  if (sessionUid !== client.active_session_uid()) {
    canLoadImages = false;
    clearSceneImages();
  }
  const target = { session: sessionUid, branch };
  const load = beginSnapshotLoad(target);
  const generation = addressGeneration;
  const current = () => addressLoad === load && generation === addressGeneration;
  const snap = await readAddressSnapshot(branchPath(sessionUid, branch), target, generation, load.signal, current,
    (snap) => snap?.addr?.session === sessionUid && snap?.addr?.branch === branch,
    (raw) => client.load_snapshot_json(raw));
  if (addressLoad !== load) return false;
  addressLoad = null;
  if (!snap || generation !== addressGeneration) return false;

  scheduleDraftWrites();
  canLoadImages = true;
  syncUrlLocation(sessionUid, branch);
  connectEventStream(sessionUid, branch, Math.max(0, Math.floor(Number(snap.last_seq) || 0)));
  fetchSessionDiffAndWorktree(sessionUid);
  dispatchAndExecute({ type: "sessions_stale" });
  if (!Array.isArray(snap.models) || snap.models.length === 0 || !lastModelsReachable) {
    readModelCatalog(() => fetch("/v1/models"), generation);
  }
  scheduleRender();
  return true;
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

function checkIntentFence(scope, intent, generation, activeSid, activeTeam) {
  if (!client || generation !== addressGeneration) return false;
  if (scope === "generation") return true;
  if (scope === "team") return isCurrentTeam(intent.team_id ?? activeTeam, generation, activeSid);
  if (addressLoad || !intent.session_uid || client.active_session_uid() !== intent.session_uid) return false;
  return scope === "session" ||
    (scope === "branch" && client.active_branch_id() === (intent.branch_id || "main"));
}

async function requestHttp(spec, intent, generation, activeSid) {
  const activeTeam = spec.scope === "team" ? Number(client?.active_team_id()) : null;
  const current = () => checkIntentFence(spec.scope, intent, generation, activeSid, activeTeam)
    && (spec.current?.(intent) ?? true);
  if (!current() || (spec.valid && !spec.valid(intent))) return;

  let result;
  try {
    const options = { method: spec.method || "GET", credentials: "same-origin", cache: "no-store" };
    if (spec.body) {
      options.headers = { "content-type": "application/json" };
      options.body = jsonBody(spec.body(intent));
    }
    const response = await fetch(spec.url(intent), options);
    const text = await response.text();
    result = { ok: response.ok, status: response.status, text, get data() {
      try { return text ? JSON.parse(text) : null; } catch { return null; }
    } };
  } catch (err) {
    result = { ok: false, status: 0, text: "", data: null, transportError: String(err) };
  }
  if (!current()) return;

  const unauthorized = result.status === 401;
  let settled;
  try {
    if (!unauthorized || spec.settleOnUnauthorized) {
      settled = spec.settle(intent, result, generation);
      if (typeof settled === "string") scheduleRender();
    }
  } finally {
    if (unauthorized) requireSignIn(generation);
  }
  const next = await settled;
  if (!unauthorized && typeof next === "string") {
    for (const followUp of JSON.parse(next)) {
      if (!current()) break;
      await executeIntent(followUp, generation);
    }
  }
}

const sessionPath = (intent) => `/v1/sessions/${encodeURIComponent(intent.session_uid)}`;
const intentBranchPath = (intent) => branchPath(intent.session_uid, intent.branch_id);
const sessionDiffPath = (intent) => `${sessionPath(intent)}/diff`;
const memberPath = (intent) => `${teamPath(intent.team_id)}/members/${encodeURIComponent(intent.session_uid)}`;
const reviewPath = (intent) => `${intentBranchPath(intent)}/review`;
const pluginPath = (intent) => `${intent.session_uid ? sessionPath(intent) : "/v1"}/plugins/${encodeURIComponent(intent.plugin_id)}`;
const responseMessage = ({ data, status }, fallback) => data?.message || (status ? `HTTP ${status}` : fallback);
const responseText = ({ text, status, transportError }) =>
  text || jsonBody({ message: transportError || `HTTP ${status}` });

function sessionRule(restored) {
  return {
    scope: "session",
    method: restored ? "POST" : "DELETE",
    url: (i) => `${sessionPath(i)}/approvals/${encodeURIComponent(i.rule_id)}${restored ? "/restore" : ""}`,
    settle(i, res) {
      const rules = res.data?.session_rules;
      return dispatchAndExecute(res.ok && rules
        ? { type: "session_rules_updated", session_uid: i.session_uid, session_rules: rules, restored,
            ...(restored ? {} : { revoked_id: i.rule_id, revoked_label: i.label }) }
        : { type: "session_rule_op_failed",
            message: responseMessage(res, `Could not ${restored ? "restore" : "revoke"} session rule.`) });
    },
  };
}

let composingNewSession = false;
const newSession = {
  scope: "generation", method: "POST", url: () => "/v1/sessions", settleOnUnauthorized: true,
  body: (i) => i.kind === "new_worktree_session" ? { cwd: i.cwd, worktree: true } : { cwd: i.cwd },
  async settle(i, res) {
    const opened = res.data;
    if (!res.ok || !opened?.session) {
      const label = i.kind === "new_worktree_session" ? "worktree session" : "session";
      await dispatchAndExecute({ type: "session_create_failed",
        message: responseMessage(res, `The ${label} could not be created.`) }, true, res.status !== 401);
      return;
    }
    if (i.kind === "compose_new_session") writeGlobalRoute(null);
    const loaded = await loadBranchSnapshot(opened.session, opened.branch || "main");
    if (loaded && i.kind === "compose_new_session") {
      const generation = addressGeneration;
      const intents = JSON.parse(client.settle_compose_new_session(i.text, i.submit));
      for (const intent of intents) await executeIntent(intent, generation);
      scheduleRender();
    }
    if (loaded && i.kind === "new_team_launchpad" && client?.activate_team_launchpad(opened.session)) {
      scheduleRender();
      await executeIntent({ kind: "focus_composer" });
    }
  },
};

const openPluginRunSession = {
  scope: "generation", method: "POST", url: () => "/v1/sessions", settleOnUnauthorized: true,
  body: (intent) => ({ cwd: intent.cwd }),
  async settle(intent, res, generation) {
    const opened = res.data;
    if (!res.ok || !opened?.session) {
      return dispatchAndExecute({ type: "plugin_run_opened", op: intent.op, session_uid: null,
        message: responseMessage(res, "The session could not be created.") }, true, res.status !== 401);
    }
    const originRoute = globalRoute(new URL(window.location.href));
    if (!originRoute || generation !== addressGeneration) {
      return dispatchAndExecute({ type: "plugin_run_opened", op: intent.op, session_uid: null,
        message: "The plugin page was closed." });
    }
    const loading = loadBranchSnapshot(opened.session, opened.branch || "main");
    const openedGeneration = addressGeneration;
    const loaded = await loading;
    if (openedGeneration !== addressGeneration) return;
    if (loaded && window.history.state?.vfGlobal) {
      // Closing the plugin should keep the new origin from the current URL.
      window.history.replaceState({ ...window.history.state, vfGlobal: false }, "");
    }
    return dispatchAndExecute({ type: "plugin_run_opened", op: intent.op,
      session_uid: loaded ? opened.session : null, message: loaded ? null : "The session could not be loaded." });
  },
};

const runPluginTool = {
  scope: "branch", method: "POST", url: () => "/v1/commands", settleOnUnauthorized: true,
  body: (intent) => intent.command,
  settle(intent, res) {
    const runId = res.ok ? res.data?.run : null;
    return dispatchAndExecute({ type: "plugin_run_reply", session_uid: intent.session_uid, op: intent.command.op,
      run_id: Number.isInteger(runId) ? runId : null,
      new_session_required: res.status === 409 && ["session_archived", "team_session", "plan_mode"].includes(res.data?.code),
      message: Number.isInteger(runId) ? null : responseMessage(res, "Plugin action failed") }, true, res.status !== 401);
  },
};

const branchCommand = {
  scope: "branch", method: "POST", url: () => "/v1/commands",
  body: (i) => i.command, current: () => client.active_team_id() == null, settleOnUnauthorized: true,
  async settle(i, res) {
    const { ok, status, data } = res;
    const reply = data && (ok || data.code || data.message || data.status) ? data : null;
    const effective = reply || {
      status: "rejected", code: status ? `http_${status}` : "transport",
      message: status ? `HTTP ${status}` : "Request failed",
    };
    try {
      client.handle_action_response_json(jsonBody(effective));
      scheduleRender();
    } catch (err) {
      console.error("handle_action_response failed", err);
    }
    if (status === 401 || !reply) return;
    const staleAddress = reply.status === "stale_view" && i.command?.addr?.session === i.session_uid &&
      i.command.addr.branch === (i.branch_id || "main");
    if (staleAddress || (!reply.code && reply.status !== "rejected")) {
      await loadBranchSnapshot(i.session_uid, i.branch_id);
    }
  },
};

function reviewRequest(kind, url, method, body) {
  return { scope: "branch", method, url, body, settleOnUnauthorized: true,
    settle(i, res) {
      return client.handle_review_reply_json(kind, i.session_uid, i.branch_id, res.ok, res.status,
        res.text || jsonBody({ message: res.status ? `HTTP ${res.status}` : "Could not reach the server." }),
        Number(i.seq) || 0);
    },
  };
}

function diffRevert(undo) {
  const route = undo ? "undo-revert" : "revert-hunk";
  return {
    scope: "session", method: "POST", url: (i) => `${sessionDiffPath(i)}/${route}`,
    body: undo ? (i) => ({ undo_id: i.undo_id }) : (i) => i.request,
    valid: (i) => Boolean(undo ? i.undo_id : i.request), settleOnUnauthorized: true,
    settle(i, res) {
      const handler = undo ? "handle_undo_diff_revert_result_json" : "handle_revert_diff_result_json";
      return client[handler](i.session_uid, res.ok, res.status,
        res.status === 401 ? jsonBody({ message: "Sign in required." }) : responseText(res));
    },
  };
}

function applyPatch(scope, target, url) {
  return { scope, url, method: "POST", body: (i) => ({ dry_run: Boolean(i.dry_run) }),
    valid: (i) => Boolean(i.session_uid), settleOnUnauthorized: true,
    settle(i, res) {
      if (res.status === 401 && i.dry_run) return;
      return client.handle_apply_patch_result_json(target, i.session_uid, res.ok,
        Boolean(i.dry_run), responseText(res));
    },
  };
}

function rollbackPreflight(route, query) {
  return { scope: "branch", url: (i) => `${intentBranchPath(i)}/rollback/${route}?${query(i)}`,
    settleOnUnauthorized: true,
    settle(_, res) {
      try {
        if (res.ok) client.handle_rollback_plan_json(res.text);
        else client.handle_rollback_preflight_error(errorMessage(responseText(res), res.status));
      } catch (err) {
        client.handle_rollback_preflight_error(String(err));
      }
      scheduleRender();
    },
  };
}

function pluginRequest(kind, url, method, body) {
  return { scope: "generation", method, url, body, settleOnUnauthorized: true,
    settle(i, { status, text }) {
      return dispatchAndExecute({ type: "plugin_reply", kind, plugin_id: i.plugin_id,
        request: kind === "ui_call" ? i.op_id : i.request, status, payload: text }, true, status !== 401);
    },
  };
}

const HTTP_INTENT_SPECS = {
  set_permission_mode: {
    scope: "session", method: "POST", url: (i) => `${sessionPath(i)}/permissions`,
    body: (i) => ({ mode: i.mode }),
    async settle(i, res, generation) {
      if (res.ok) return;
      await dispatchAndExecute({ type: "session_update_failed", session_uid: i.session_uid,
        code: res.data?.code ?? null, message: responseMessage(res, "The approval mode could not be changed.") });
      // Read the mode the host kept after the menu's optimistic update.
      if (checkIntentFence("session", i, generation)) {
        await loadBranchSnapshot(i.session_uid, client.active_branch_id());
      }
    },
  },
  revoke_session_rule: sessionRule(false),
  restore_session_rule: sessionRule(true),
  fetch_fs_dirs: {
    scope: "generation", url: (i) => `/v1/fs/dirs?prefix=${encodeURIComponent(i.prefix || "")}&limit=20`,
    settle(i, { ok, data }) {
      return dispatchAndExecute({ type: "fs_dirs_loaded", seq: Number(i.seq || 0),
        response: { dirs: ok && Array.isArray(data?.dirs) ? data.dirs : [] } });
    },
  },
  fetch_workspace_files: {
    scope: "session", url: (i) => `${sessionPath(i)}/files?q=${encodeURIComponent(i.query || "")}&limit=32`,
    settle(i, { ok, data }) {
      if (ok && Array.isArray(data?.files)) return dispatchAndExecute({ type: "workspace_files_loaded",
        session_uid: i.session_uid, query: i.query || "", files: data.files });
    },
  },
  fetch_workspace_skills: {
    scope: "session", url: (i) => `${sessionPath(i)}/skills`,
    settle(i, { ok, data }) {
      if (ok && Array.isArray(data?.skills)) return dispatchAndExecute({ type: "workspace_skills_loaded",
        session_uid: i.session_uid, skills: data.skills });
    },
  },
  fetch_export_snapshot: {
    scope: "generation", url: intentBranchPath, valid: (i) => Boolean(i.session_uid),
    settle(i, { ok, text }) {
      if (ok) return dispatchAndExecute({ type: "export_snapshot_loaded", snapshot: text,
        title: i.title, copy: i.copy, file_name: i.file_name });
    },
  },
  probe_context_cache: {
    scope: "branch", method: "POST", url: (i) => `${intentBranchPath(i)}/context/probe`,
    body: (i) => i.query || { head: null, handoff: false },
    settle(i, { ok, text }) {
      if (!ok) return;
      try {
        client.handle_context_probe_json(i.session_uid, i.branch_id || "main", text);
        scheduleRender();
      } catch {
        // Omit the optional cache reuse row when a probe cannot be read.
      }
    },
  },
  search_messages: {
    scope: "generation", url: (i) => `/v1/search?${new URLSearchParams({ q: i.query, limit: "20" })}`,
    settleOnUnauthorized: true,
    settle(i, { ok, status, data }) {
      return dispatchAndExecute({ type: "message_search_loaded", seq: i.seq, query: i.query,
        response: ok && Array.isArray(data?.hits) ? data : null, now_ms: Date.now() }, true, status !== 401);
    },
  },
  new_session: newSession,
  open_plugin_run_session: openPluginRunSession,
  run_plugin_tool: runPluginTool,
  new_team_launchpad: newSession,
  new_worktree_session: newSession,
  select_model: branchCommand,
  set_context_config: branchCommand,
  compact: branchCommand,
  revert_session_diff: diffRevert(false),
  undo_session_diff_revert: diffRevert(true),
  apply_worktree: applyPatch("session", "worktree", (i) => `${sessionPath(i)}/worktree/apply`),
  apply_team_member_patch: applyPatch("team", "team", (i) => `${memberPath(i)}/apply-patch`),
  check_archive_worktree: {
    scope: "generation", url: sessionDiffPath, valid: (i) => Boolean(i.session_uid), settleOnUnauthorized: true,
    settle(i, res) {
      if (res.ok) return client.handle_archive_diff_check_json(i.session_uid, res.text);
      client.handle_archive_check_error(i.session_uid, errorMessage(responseText(res), res.status));
      scheduleRender();
    },
  },
  retire_team_member: {
    scope: "team", method: "POST", url: (i) => `${memberPath(i)}/retire`,
    body: (i) => ({ apply_first: i.apply_first }), settleOnUnauthorized: true,
    async settle(i, res) {
      client.settle_team_retire(i.team_id, i.session_uid,
        res.ok ? undefined : errorMessage(responseText(res), res.status));
      if (res.ok) await loadTeamSnapshot(i.team_id, true);
      scheduleRender();
    },
  },
  load_member_patch: {
    scope: "team", url: (i) => `${memberPath(i)}/patch`,
    valid: (i) => Boolean(i.session_uid), settleOnUnauthorized: true,
    settle(i, { ok, text, transportError }) {
      client.set_team_member_patch(i.team_id, i.session_uid, ok, transportError || text);
      scheduleRender();
    },
  },
  load_member_peek: {
    scope: "team", url: sessionDiffPath, valid: (i) => Boolean(i.session_uid),
    current: (i) => client.active_peek_session_uid() === i.session_uid,
    settle(i, { ok, text }) {
      if (!ok) return;
      client.set_member_peek_json(i.session_uid, text);
      scheduleRender();
    },
  },
  start_review: reviewRequest("start", reviewPath, "POST", (i) => i.focus ? { focus: i.focus } : {}),
  cancel_review: reviewRequest("cancel", (i) => `${reviewPath(i)}/${encodeURIComponent(i.review_id)}/cancel`, "POST"),
  set_review_finding: reviewRequest("finding", (i) => `${reviewPath(i)}/findings/${encodeURIComponent(i.finding_id)}`,
    "PATCH", (i) => ({ status: i.status })),
  fetch_review: reviewRequest("fetch", reviewPath),
  stop_jobs: {
    scope: "generation", method: "POST", body: () => ({}), settleOnUnauthorized: true,
    url: (i) => `${sessionPath(i)}/jobs${i.job_id ? `/${encodeURIComponent(i.job_id)}` : ""}/stop`,
    settle(i, { ok, data }) {
      if (client.active_session_uid() !== i.session_uid) {
        if (ok) return dispatchAndExecute({ type: "sessions_stale" });
        return;
      }
      const payload = ok ? jsonBody(i.job_id ? [data] : data?.jobs) : data?.message || "Could not stop the processes.";
      client.settle_jobs_json(i.job_id ?? undefined, ok, payload || "");
      scheduleRender();
    },
  },
  refresh_jobs: {
    scope: "session", url: intentBranchPath, settleOnUnauthorized: true,
    settle(i, { ok, data }) {
      client.refresh_jobs_json(i.revision, ok && data ? jsonBody(data.jobs ?? []) : undefined);
      scheduleRender();
    },
  },
  rollback_preflight: rollbackPreflight("preflight", (i) => {
    const query = new URLSearchParams();
    if (i.anchor != null) query.set("anchor", String(i.anchor));
    query.set("tip", String(i.tip));
    return query;
  }),
  rollback_undo_preflight: rollbackPreflight("undo-preflight", (i) => new URLSearchParams({ record: i.record })),
  rollback_diff: {
    scope: "branch", settleOnUnauthorized: true,
    url: (i) => `${intentBranchPath(i)}/rollback/diff?${new URLSearchParams({
      plan: i.plan_id, path: i.path, from: i.from, to: i.to })}`,
    settle(i, res) {
      try {
        client.handle_rollback_diff_json(i.path, i.from, i.to, res.ok, responseText(res));
      } catch (err) {
        console.error("rollback diff failed", err);
      }
      scheduleRender();
    },
  },
  plugin_view_state: pluginRequest("view_state", (i) => `${pluginPath(i)}/view-state`),
  plugin_receipts: pluginRequest("receipts", (i) => `${pluginPath(i)}/receipts?${new URLSearchParams({
    before_ms: i.before_ms, before_node_id: i.before_node_id, limit: "64" })}`),
  plugin_ui_call: pluginRequest("ui_call", (i) => `${pluginPath(i)}/ui-call`, "POST",
    (i) => ({ tool: i.tool, args: i.args, op_id: i.op_id, confirmed: i.confirmed })),
};

async function executeIntent(intent, intentGeneration = addressGeneration) {
  const activeSid = client ? client.active_session_uid() : "";
  if (Object.hasOwn(HTTP_INTENT_SPECS, intent.kind)) {
    return requestHttp(HTTP_INTENT_SPECS[intent.kind], intent, intentGeneration, activeSid);
  }
  const activeBid = client ? client.active_branch_id() : "main";

  switch (intent.kind) {
    case "clear_session_address":
      if (intentGeneration !== addressGeneration) break;
      flushDrafts();
      abortAddressLoad();
      closeEventStream();
      addressGeneration += 1;
      connectionTarget = null;
      syncUrlLocation(null, "main");
      break;
    case "set_global_route":
      writeGlobalRoute(intent.route);
      if (intent.route?.tab === "plugins") void readGlobalSettings(intentGeneration);
      break;
    case "return_from_global":
      if (window.history.state?.vfGlobal && globalRoute(new URL(window.location.href))) {
        window.history.back();
      } else {
        writeGlobalRoute(null);
      }
      break;
    case "set_global_plugin_enabled":
    case "reload_global_plugin":
      await writeGlobalPlugin(intent, intentGeneration);
      break;
    case "compose_new_session":
      if (composingNewSession) break;
      composingNewSession = true;
      try { await requestHttp(newSession, intent, intentGeneration, activeSid); }
      finally { composingNewSession = false; }
      break;
    case "focus_composer":
    case "focus_composer_at_end":
      focusComposer = intent.kind;
      scheduleRender();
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
    case "set_theme": {
      if (["system", "light", "dark"].includes(intent.preference)) {
        themePreference = intent.preference;
        document.documentElement.style.colorScheme =
          themePreference === "system" ? "" : themePreference;
        refreshImageColors();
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
    case "sign_out":
      flushDrafts();
      requireSignIn(intentGeneration);
      try {
        await fetch("/auth/logout?app=true", {
          method: "POST",
          credentials: "same-origin",
        });
      } catch (_) {}
      break;
    case "reconnect_stream":
      if (intentGeneration === addressGeneration) await reconnectNow();
      break;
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
    case "fetch_session_diff":
      await fetchSessionDiffAndWorktree(intent.session_uid);
      break;
    case "fetch_worktree_info":
      await fetchWorktreeInfo(intent.session_uid, intentGeneration);
      break;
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
      InputAnchorPool.renameSession(intent);
      scheduleRender();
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
        client.push_toast("This action belongs to an earlier view. Refresh and try again.");
        scheduleRender();
        break;
      }
      await sendCommand(command);
      break;
    }
    case "stale_host_view":
      client.push_toast("This action needs a current view. Refresh and try again.");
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

function scheduleDraftWrites() {
  window.clearTimeout(draftTimer);
  draftTimer = window.setTimeout(flushDrafts, 300);
}

function flushDrafts() {
  window.clearTimeout(draftTimer);
  draftTimer = null;
  if (!client) return;
  const clock = localClock();
  client.set_local_clock_ms(clock.localMs, clock.offsetMs);
  applyDraftWrites(client.take_draft_writes(true));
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
  flushDrafts();
  const activeTeam = client.active_team_id();
  if (addressLoad) {
    cachedAddress = { ...connectionTarget, load: true };
    abortAddressLoad();
  } else if (eventStream || reconnectTimer !== null) {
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

// The cursor is committed at the frame boundary, including an id-only frame.
async function openSseStream(url, { controller, cursor, onOpen, onActivity, onEvent }) {
  const { signal } = controller;
  const headers = { Accept: "text/event-stream" };
  if (/^\d+$/.test(cursor.id) && Number(cursor.id) > 0) headers["Last-Event-ID"] = cursor.id;
  const response = await fetch(url, { headers, cache: "no-store", credentials: "same-origin", signal });
  if (!response.ok) return { status: response.status, text: await response.text() };
  if (!response.body || !/^text\/event-stream(?:\s*;|$)/i.test(response.headers.get("content-type") || "")) {
    throw new Error("Expected an event stream");
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder("utf-8");
  let stallTimer;
  const clearStall = () => window.clearTimeout(stallTimer);
  const resetStall = () => {
    clearStall();
    stallTimer = window.setTimeout(() => controller.abort(new Error("sse_stall")), 45_000);
  };
  const cancel = () => {
    clearStall();
    void reader.cancel().catch(() => {});
  };
  let line = "";
  let pendingCr = false;
  let data = [];
  let type = "";
  let id = cursor.id;
  let received = false;
  const activity = () => {
    if (received) return;
    received = true;
    onActivity?.();
  };
  function readLines(chunk) {
    for (let i = 0, start = 0; i < chunk.length; i += 1) {
      const char = chunk[i];
      if (pendingCr) {
        pendingCr = false;
        if (char === "\n") {
          start = i + 1;
          continue;
        }
      }
      if (char !== "\r" && char !== "\n") {
        if (i === chunk.length - 1) line += chunk.slice(start);
        continue;
      }
      const fieldLine = line + chunk.slice(start, i);
      start = i + 1;
      line = "";
      pendingCr = char === "\r";
      if (!fieldLine) {
        cursor.id = id;
        if (data.length) {
          activity();
          if (!type || type === "message") onEvent(data.join("\n"));
          data = [];
        }
        type = "";
      } else if (fieldLine.startsWith(": ")) {
        activity();
      } else {
        const colon = fieldLine.indexOf(":");
        const field = colon === -1 ? fieldLine : fieldLine.slice(0, colon);
        const value = colon === -1 ? "" : fieldLine.slice(colon + 1).replace(/^ /, "");
        if (field === "data") data.push(value);
        if (field === "event") type = value;
        if (field === "id" && !value.includes("\0")) id = value;
      }
      if (signal.aborted) return;
    }
    if (line.startsWith(": ")) activity();
  }

  signal.addEventListener("abort", cancel, { once: true });
  try {
    signal.throwIfAborted();
    resetStall();
    onOpen?.();
    while (true) {
      const { value, done } = await reader.read();
      signal.throwIfAborted();
      if (done) {
        readLines(decoder.decode());
        return { received };
      }
      if (value.byteLength) {
        resetStall();
        readLines(decoder.decode(value, { stream: true }));
      }
    }
  } finally {
    signal.removeEventListener("abort", cancel);
    cancel();
  }
}

function closeEventStream() {
  eventStream?.abort();
  eventStream = null;
  window.clearTimeout(reconnectTimer);
  reconnectTimer = null;
  reconnecting = false;
}

function reconnectNow() {
  if (!client) return;
  addressLoad?.abort();
  addressLoad = null;
  closeEventStream();
  reconnectSeconds = 1;
  if (connectionTarget?.team) return loadTeamSnapshot(connectionTarget.team);
  if (connectionTarget?.session) return loadBranchSnapshot(connectionTarget.session, connectionTarget.branch);
  return openInitialSession();
}

function connectStream(target, url, after, onEvent, onOpen) {
  closeEventStream();
  connectionTarget = target;
  const generation = addressGeneration;
  const cursor = { id: String(after) };
  const start = async () => {
    reconnectTimer = null;
    const controller = new AbortController();
    eventStream = controller;
    const current = () => client && eventStream === controller && generation === addressGeneration;
    let fastProbe = false;
    try {
      const result = await openSseStream(url, {
        controller, cursor,
        onOpen() {
          if (!current()) return;
          if (!reconnecting && client.set_connection_connected()) scheduleRender();
          onOpen?.();
        },
        onActivity() {
          if (!current()) return;
          reconnecting = false;
          reconnectSeconds = 1;
          if (client.set_connection_connected()) scheduleRender();
        },
        onEvent(data) {
          if (!current()) return;
          try {
            onEvent(data, generation);
          } catch (err) {
            console.error("Could not ingest stream event", err);
          }
        },
      });
      if (!current()) return;
      if (result.status) {
        showConnectionError(target, generation, result.status, result.text);
        return;
      }
      fastProbe = result.received;
    } catch (_) {
      if (!current()) return;
    }
    controller.abort();
    let waitMs = 250;
    if (!fastProbe) {
      reconnecting = true;
      client.set_connection_reconnecting(reconnectSeconds);
      scheduleRender();
      waitMs = reconnectSeconds * 1000;
      reconnectSeconds = Math.min(reconnectSeconds * 2, 16);
    }
    reconnectTimer = window.setTimeout(() => {
      if (current()) void start();
    }, waitMs);
  };
  void start();
}

const EVENT_NEEDS_RENDER = 1;
const EVENT_REFRESH_DIFF = 1 << 1;
const EVENT_SURFACE_DOC_PATCH = 1 << 2;
const TEAM_EVENT_NEEDS_SNAPSHOT = 1 << 1;

function connectTeamEventStream(teamId, minAfter = 0) {
  const after = Number(client.team_last_seq()) || minAfter;
  connectStream({ team: teamId }, `${teamPath(teamId)}/events?after=${after}`, after, (data, generation) => {
    const flags = client.ingest_team_event_json(data);
    if (!(flags & EVENT_NEEDS_RENDER)) return;
    scheduleRender();
    if (flags & TEAM_EVENT_NEEDS_SNAPSHOT) void loadTeamSnapshot(teamId, true);
    const peekUid = client.active_peek_session_uid();
    if (peekUid && Date.now() - lastPeekRefreshMs >= 1000) {
      lastPeekRefreshMs = Date.now();
      void executeIntent({ kind: "load_member_peek", session_uid: peekUid }, generation);
    }
  });
}

function connectEventStream(sessionUid, branchId, minAfter = 0) {
  const after = Number(client.last_seq()) || minAfter;
  const url = `${branchPath(sessionUid, branchId)}/events?after=${after}`;
  connectStream({ session: sessionUid, branch: branchId }, url, after, (data) => {
    const flags = client.ingest_event_json(data);
    if ((flags & EVENT_SURFACE_DOC_PATCH) && surfaceFrames.size > 0) {
      const { ev: patch } = JSON.parse(data);
      if (patch.session_uid === sessionUid) {
        const msg = {
          kind: "doc_patch",
          scope: patch.scope,
          plugin_id: patch.plugin_id,
          branch_id: patch.branch_id || null,
          key: patch.key || null,
          value: patch.value,
        };
        for (const entry of surfaceFrames.values()) {
          if (entry.pluginId === patch.plugin_id && (patch.scope !== "surface" || !patch.key || patch.key === entry.surfaceId)) {
            deliverToSurfaceEntry(entry, msg);
          }
        }
      }
    }
    if (flags & EVENT_REFRESH_DIFF) void refreshSessionDiff(sessionUid);
    if (flags & EVENT_NEEDS_RENDER) scheduleRender();
  }, () => dispatchAndExecute({ type: "event_stream_opened" }));
}

window.addEventListener("online", () => {
  if (reconnecting) void reconnectNow();
});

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
    const controller = new AbortController();
    const cursor = { id: String(snap.last_seq || 0) };
    const running = new Set(stop.map((target) => target.run).filter((run) =>
      snap.members.some((member) => member.run?.id === run)));
    try {
      await new Promise((resolve, reject) => {
        const deadline = window.setTimeout(() => settle(new Error("The members are still stopping")), 15000);
        function settle(error) {
          window.clearTimeout(deadline);
          if (error) reject(error);
          else resolve();
        }
        let acknowledged = false;
        void openSseStream(`${path}/events?after=${cursor.id}`, {
          controller, cursor,
          onEvent(data) {
            if (generation !== addressGeneration) { settle(); return; }
            const event = JSON.parse(data);
            if (event.kind === "run_closed") {
              running.delete(event.subject?.run);
              if (acknowledged && running.size === 0) settle();
            }
          },
        }).then(({ status }) => {
          if (generation !== addressGeneration) { settle(); return; }
          if (status === 401) { requireSignIn(generation); settle(); return; }
          settle(new Error("Unable to follow the stopping members"));
        }, settle);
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
      controller.abort();
    }
  }
  if (generation !== addressGeneration) return;
  await updateSession({ session_uid: lead, expected_meta_rev: revision, archived, force }, generation);
  if (isCurrentTeam(team, generation, lead)) await loadTeamSnapshot(team, true);
}

async function loadTeamSnapshot(teamId, keepStream = false) {
  if (!client || teamId == null || teamId <= 0) return false;
  const target = { team: teamId };
  const load = keepStream ? eventStream : beginSnapshotLoad(target);
  if (!load) return false;
  const generation = addressGeneration;
  const lead = keepStream ? client.active_session_uid() : null;
  const current = () => generation === addressGeneration && (keepStream
    ? eventStream === load && !load.signal.aborted && isCurrentTeam(teamId, generation, lead)
    : addressLoad === load);
  const snap = await readAddressSnapshot(teamPath(teamId), target, generation, load.signal, current,
    (snap) => snap?.team === teamId && typeof snap.lead === "string" && (!lead || snap.lead === lead),
    (raw) => client.load_team_snapshot_json(raw));
  if (!keepStream && addressLoad === load) addressLoad = null;
  if (!snap || generation !== addressGeneration) return false;
  if (!keepStream) {
    syncUrlLocation(snap.lead, "main", teamId);
    try {
      client.set_team_activity_open(teamId, window.localStorage.getItem(`vf-team-activity:${teamId}`) === "true");
    } catch (_) {}
    connectTeamEventStream(teamId);
    dispatchAndExecute({ type: "sessions_stale" });
  }
  scheduleRender();
  return true;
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
let touchPointer = null;
let mousePointer = null;

// Click count of a press: 2 selects a word, 3 a line. Counted here because pointer events do
// not carry it in every engine.
function clickCount(ev, { x, y }) {
  const near = Math.abs(x - lastPress.x) <= CLICK_SLOP_PX &&
    Math.abs(y - lastPress.y) <= CLICK_SLOP_PX;
  const count = near && ev.timeStamp - lastPress.t <= CLICK_INTERVAL_MS ? Math.min(lastPress.count + 1, 3) : 1;
  lastPress = { t: ev.timeStamp, x, y, count };
  return count;
}

function pointerFields(ev) {
  return {
    x: ev.clientX - stageViewport.left,
    y: ev.clientY - stageViewport.top,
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
  function clampWindowScroll() {
    if (!window.visualViewport || isUnzoomed(window.visualViewport)) {
      window.scrollTo(0, 0);
    }
  }
  function viewportChanged() {
    const activeViewport = window.visualViewport;
    if (keyboardClosing && (!activeViewport || !isUnzoomed(activeViewport) ||
        activeViewport.height >= window.innerHeight - 1)) {
      keyboardClosing = false;
    }
    clampWindowScroll();
    scheduleRender();
  }
  function noteInputFocus() {
    if (keyboardClosing) {
      keyboardClosing = false;
      scheduleRender();
    }
  }
  // Restores the full window height as soon as text focus leaves while the visual viewport lags.
  function noteInputBlur() {
    Promise.resolve().then(() => {
      if (isKeyboardTargetFocused()) return;
      const activeViewport = window.visualViewport;
      if (isUnzoomed(activeViewport) && activeViewport.height < window.innerHeight - 1) {
        keyboardClosing = true;
        if (touchPointer === null && mousePointer === null) viewportChanged();
      }
    });
  }
  window.addEventListener("resize", () => {
    if (!window.visualViewport) keyboardClosing = false;
    scheduleRender();
  });
  window.addEventListener("scroll", () => {
    if (window.scrollX || window.scrollY) {
      clampWindowScroll();
      scheduleRender();
    }
  }, { passive: true });
  coarseQuery.addEventListener("change", updateInputModality);
  hoverQuery.addEventListener("change", updateInputModality);
  const viewport = window.visualViewport;
  viewport?.addEventListener("resize", viewportChanged);
  viewport?.addEventListener("scroll", viewportChanged);
  document.fonts.addEventListener("loadingdone", () => {
    invalidateMeasurements();
    scheduleRender();
  });
  document.addEventListener("visibilitychange", () => {
    if (document.hidden) {
      touchPointer = null;
      mousePointer = null;
      cancelFrame();
      flushDrafts();
    }
    dispatchAndExecute({ type: "visibility", hidden: document.hidden });
  });
  reducedTransparencyQuery.addEventListener("change", (event) => {
    reduceTransparency = event.matches;
    scheduleRender();
  });
  window.addEventListener("pagehide", leavePage);
  window.addEventListener("beforeunload", flushDrafts);
  window.addEventListener("pageshow", (event) => {
    if (!event.persisted) return;
    returnToPage();
    scheduleRender();
  });
  darkQuery.addEventListener("change", () => {
    if (!client) return;
    if (themePreference === "system") {
      refreshImageColors();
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
    if (ev.pointerType === "touch") {
      if (touchPointer === ev.pointerId) {
        dispatchAndExecute({ type: "touch_move", ...pointerFields(ev) });
      }
    } else {
      dispatchAndExecute({ type: "pointer_move", ...pointerFields(ev) });
    }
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
    const fields = pointerFields(ev);
    if (ev.pointerType === "touch" && ev.button === 0) {
      if (touchPointer !== null) return;
      touchPointer = ev.pointerId;
      dispatchAndExecute({ type: "touch_start", ...fields, clicks: clickCount(ev, fields) });
      return;
    }
    if (ev.button === 0 && mousePointer === null) mousePointer = ev.pointerId;
    dispatchAndExecute({
      type: "pointer_down", ...fields, button: ev.button, clicks: clickCount(ev, fields),
      touch: ev.pointerType === "touch",
    });
  });
  function finishViewportHold() {
    if (keyboardClosing && touchPointer === null && mousePointer === null && !isKeyboardTargetFocused()) {
      viewportChanged();
    }
  }
  function endPointer(ev, cancelled) {
    if (ev.pointerType === "touch") {
      if (touchPointer !== ev.pointerId) return;
      const fields = pointerFields(ev);
      dispatchAndExecute({ type: "touch_end", ...fields, cancelled });
      touchPointer = null;
      finishViewportHold();
    } else {
      const fields = pointerFields(ev);
      dispatchAndExecute({ type: "pointer_up", ...fields });
      if (mousePointer === ev.pointerId) {
        mousePointer = null;
        finishViewportHold();
      }
    }
  }
  window.addEventListener("pointerup", (ev) => endPointer(ev, false));
  canvas.addEventListener("pointercancel", (ev) => endPointer(ev, true));
  canvas.addEventListener("lostpointercapture", (ev) => {
    if (touchPointer === ev.pointerId || mousePointer === ev.pointerId) endPointer(ev, true);
  });
  canvas.addEventListener("pointerleave", () => {
    dispatchAndExecute({ type: "pointer_leave" });
  });
  document.documentElement.addEventListener("pointerleave", () => {
    dispatchAndExecute({ type: "pointer_leave" });
  });
  canvas.addEventListener("wheel", (ev) => {
    ev.preventDefault();
    const { x, y } = pointerFields(ev);
    dispatchAndExecute({
      type: "wheel", x, y,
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
    if (ev.target === textarea || ev.target === InputAnchorPool.ephemeralNode ||
        document.activeElement === textarea || document.activeElement === InputAnchorPool.ephemeralNode ||
        ev.isComposing || imeComposing) return;
    const modPrimary = macKeyboard ? ev.metaKey : ev.ctrlKey;
    if (document.activeElement === canvas && isCopyChord(ev, modPrimary) && copyCanvasSelection()) {
      ev.preventDefault();
      return;
    }
    await dispatchShortcutEvent(ev, modPrimary);
  });

  for (const field of [ephemeralInput, ephemeralTextarea]) {
    field.addEventListener("focus", () => {
      noteInputFocus();
      dispatchAndExecute({ type: "clear_text_selection" });
    });
    field.addEventListener("input", (ev) => {
      InputAnchorPool.ephemeralEvent("ephemeral_input", {
        text: field.value,
        is_composing: ev.isComposing || InputAnchorPool.ephemeralComposing,
      });
    });
    field.addEventListener("compositionstart", () => {
      InputAnchorPool.ephemeralComposing = true;
      InputAnchorPool.ephemeralEvent("ephemeral_input", { text: field.value, is_composing: true });
    });
    field.addEventListener("compositionend", () => {
      InputAnchorPool.ephemeralComposing = false;
      InputAnchorPool.ephemeralEvent("ephemeral_input", { text: field.value });
    });
    field.addEventListener("blur", () => {
      noteInputBlur();
      if (InputAnchorPool.ephemeralPurpose === "session-title") InputAnchorPool.finishRename(true);
      else if (field === InputAnchorPool.ephemeralNode) InputAnchorPool.ephemeralEvent("ephemeral_blur");
    });
    field.addEventListener("keydown", async (ev) => {
      ev.stopPropagation();
      if (ev.isComposing || InputAnchorPool.ephemeralComposing) return;
      const modPrimary = macKeyboard ? ev.metaKey : ev.ctrlKey;
      if (InputAnchorPool.ephemeralPurpose === "session-title") {
        if (ev.key === "Enter" || ev.key === "Escape") {
          ev.preventDefault();
          InputAnchorPool.finishRename(ev.key === "Enter");
        }
        return;
      }
      const treeKey = InputAnchorPool.ephemeralPurpose === "tree-search" && (
        ["ArrowLeft", "ArrowRight", "Home", "End"].includes(ev.key) ||
        (ev.key === " " && field.value === "") ||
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
      if (field === ephemeralTextarea && ["Enter", "ArrowUp", "ArrowDown", "ArrowLeft", "ArrowRight", "Home", "End"].includes(ev.key)) return;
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
  }

  textarea.addEventListener("focus", () => {
    noteInputFocus();
    dispatchAndExecute({ type: "composer_focus", focused: true });
  });
  textarea.addEventListener("blur", () => {
    noteInputBlur();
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
    if (ev.isComposing || imeComposing) {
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
    // iPad can request a desktop user agent. Desktop Macs have no multi-touch screen.
    if (/iPad|iPhone|iPod/.test(navigator.userAgent) ||
        (navigator.platform === "MacIntel" && navigator.maxTouchPoints > 1)) {
      document.querySelector('meta[name="viewport"]').content += ", maximum-scale=1";
    }
    await Promise.all([init(), document.fonts.ready]);
    if (!ctx) throw new Error("Canvas 2D is unavailable");
    lastDpr = window.devicePixelRatio || 1;
    for (const [size, mono, weight] of [
      [11, false, 600], [12, true, 400], [11.5, true, 400], [13, false, 500],
      [14.5, false, 400], [15, false, 400], [20, false, 600],
    ]) {
      octx.font = canvasFont(size, mono, weight, false);
      fontCapHeight(octx, size);
    }
    refreshImageColors();
    client = new WasmClient(darkQuery.matches, safeMode);
    try { client.set_tree_summary(localStorage.getItem("vf.treeSummary") === "true"); } catch {}
    updateInputModality();
    client.set_control_is_mod(!macKeyboard);
    client.set_op_prefix(instanceOpPrefix);
    client.set_reduced_motion(reducedMotionQuery.matches);
    client.set_now_ms(Math.floor(performance.now()));
    if (!(params.get("demo") && typeof client.load_demo_state === "function")) loadDrafts();
    if (bootRing0) {
      bootRing0.style.display = "none";
    }
    wireDomListeners();
    window.addEventListener("popstate", restoreHistoryRoute);
    if (document.hidden) dispatchAndExecute({ type: "visibility", hidden: true });
    if (readNotifyAway()) dispatchAndExecute({ type: "notify_away", enabled: true });
    dispatchAndExecute({ type: "restore_collapsed_groups", groups: readCollapsedGroups() });

    const demoParam = params.get("demo");
    const themeParam = params.get("theme");
    if (themeParam === "light" || themeParam === "dark") {
      themePreference = themeParam;
      document.documentElement.style.colorScheme = themeParam;
      refreshImageColors();
      client.set_dark_mode(themeParam === "dark");
    }
    if (demoParam && typeof client.load_demo_state === "function") {
      // Fixture scenes name images by fixed handles. The screenshot host registers a picture for
      // each, kept at full size so the viewer's 100% frame shows real pixels.
      window.__vfDemoImage = async (hash, blob) => {
        const prev = localPreviews.get(hash);
        if (prev?.bitmap) prev.bitmap.close();
        localPreviews.set(hash, { bitmap: await createImageBitmap(blob) });
        imagesDirty = true;
        scheduleRender();
      };
      window.__vfHasDemoImage = (hash) => localPreviews.has(hash);
      window.__vfRenderNow = () => {
        cancelFrame();
        renderFrame();
        return window.__vfLastFrame;
      };
      // Rebuilds a clean WasmClient in place on the loaded Wasm module so sequential fixture
      // captures never inherit state from an earlier scene.
      window.__vfRenderFixture = (scene, dark, _width, _height) => {
        cancelFrame();
        if (client) {
          client.free();
          client = null;
        }
        activePlates = null;
        inputModality = "";
        InputAnchorPool.rename = null;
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
        const field = InputAnchorPool.ephemeralNode;
        field.value = "";
        if (document.activeElement === field) field.blur();
        InputAnchorPool.park(field);
        InputAnchorPool.composerParked = true;
        InputAnchorPool.composerBlurPending = false;
        InputAnchorPool.ephemeralId = null;
        InputAnchorPool.ephemeralPurpose = "";
        InputAnchorPool.ephemeralComposing = false;
        window.__vfLastFrame = null;

        const isDark = Boolean(dark);
        themePreference = isDark ? "dark" : "light";
        document.documentElement.style.colorScheme = themePreference;
        refreshImageColors();
        client = new WasmClient(isDark, false);
        updateInputModality();
        client.set_control_is_mod(!macKeyboard);
        client.set_op_prefix(instanceOpPrefix);
        client.set_reduced_motion(reducedMotionQuery.matches);
        client.set_now_ms(Math.floor(performance.now()));
        client.set_dark_mode(isDark);
        if (client.set_connection_connected()) scheduleRender();
        client.load_demo_state(scene);
        cancelFrame();
        renderFrame();
        return window.__vfLastFrame;
      };
      if (client.set_connection_connected()) scheduleRender();
      client.load_demo_state(demoParam);
      scheduleRender();
      return;
    }

    const route = globalRoute(new URL(window.location.href));
    const teamParam = params.get("team");
    const sessionParam = params.get("session");
    if (teamParam && /^\d+$/.test(teamParam)) await loadTeamSnapshot(Number(teamParam));
    else if (sessionParam) await loadBranchSnapshot(sessionParam, params.get("branch") || "main");
    else if (route) {
      client.set_connection_connected();
      dispatchAndExecute({ type: "sessions_stale" });
      readModelCatalog(() => fetch("/v1/models"), addressGeneration);
    } else await openInitialSession();
    if (route) await dispatchAndExecute({ type: "global_route", route });
    void readGlobalSettings();
  } catch (err) {
    if (bootStatus) {
      bootStatus.textContent = `Client failed to boot (${err}). Open Recovery.`;
    }
  }
}

async function openInitialSession() {
  const generation = ++addressGeneration;
  const { status, data } = await postJsonWithStatus("/v1/sessions", { cwd: params.get("cwd") || "." });
  if (generation !== addressGeneration) return;
  if (status === 401) requireSignIn(generation);
  else if (data?.session) await loadBranchSnapshot(data.session, data.branch || "main");
  else showConnectionError(null, generation, 0, "Unable to open session");
}

boot();
