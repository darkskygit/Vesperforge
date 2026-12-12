// Geometry and data helpers for context and resolution charts. Each SVG uses a fixed viewBox.
// The styles keep stroke widths constant across plot sizes, including zero-length dot paths.

import { machine, engines, abortGiB } from "./data/index.js";
import { num } from "./format.js";

/** The metrics a scaling panel switches between; the first is shown on first paint. */
export const METRICS = [
  { key: "decode", label: "Generation speed", short: "Generation", unit: "tok/s" },
  { key: "tg_active", label: "Steady decode", short: "Steady decode", unit: "tok/s" },
  { key: "prefill", label: "Prefill speed", short: "Prefill", unit: "tok/s" },
  { key: "e2e", label: "Batch wall time", short: "Batch E2E", unit: "s", lowerWins: true },
  { key: "ttft_max", label: "TTFT (min / max)", short: "TTFT min/max", unit: "s", lowerWins: true },
  { key: "memory", label: "Peak memory", short: "Peak memory", unit: "GiB", lowerWins: true },
];

export const IMAGE_METRICS = [
  { key: "seconds", label: "Time per image", short: "Time", unit: "s", lowerWins: true },
  { key: "memory", label: "Peak memory", short: "Peak memory", unit: "GiB", lowerWins: true },
];

export const metricsForScaling = (model) => (model?.image ? IMAGE_METRICS : METRICS);
export const metricOf = (model, key) => metricsForScaling(model).find((m) => m.key === key) ?? metricsForScaling(model)[0];

/** The plot's coordinate box. */
export const VB = { w: 600, h: 200 };

/** Horizontal gridlines: 0 and four steps up, for every metric. */
export const TICKS = 4;

/** Default hardware context when callers omit `hw`. */
export const defaultHardware = () => ({ id: machine.id ?? "default", memoryGiB: machine.memoryGiB, abortGiB });

/** True when a runtime id belongs to Vesperforge (including secondary format/precision series). */
export const isSelf = (id) => Boolean(engines[id]?.self || id === "vf");

export const chartStreams = (scaling) => ["1", "4"].filter((width) => scaling?.[width]?.vf);

/** Ordered runtime ids present in a model's scaling data, primary `vf` first, other `self` next, then rivals. */
export function seriesIds(scaling) {
  const seen = new Set();
  for (const w of ["1", "4"]) {
    const bucket = scaling[w];
    if (!bucket) continue;
    for (const id of Object.keys(bucket)) seen.add(id);
  }
  const selfIds = [];
  const rivalIds = [];
  for (const id of seen) {
    if (isSelf(id)) selfIds.push(id);
    else rivalIds.push(id);
  }
  selfIds.sort((a, b) => (a === "vf" ? -1 : b === "vf" ? 1 : 0));
  return [...selfIds, ...rivalIds];
}

/** Display name for a runtime in a model's legend, readout or table, appending format and optional stop when declared. */
export function seriesLabel(model, id, extraStop) {
  const base = engines[id]?.name ?? id;
  const tags = [model?.seriesFormat?.[id], extraStop].filter(Boolean);
  return tags.length ? `${base} (${tags.join(", ")})` : base;
}

/** Measured checkpoint for a series, falling back to the model's main format. */
export function seriesCheckpoint(model, id) {
  const label = model.seriesCheckpoint?.[id];
  if (label != null) return label;
  const { checkpoint } = model;
  if (model.image || isSelf(id) || !checkpoint) return checkpoint;
  const matches = (point) => isFinished(point) && point.checkpoint === checkpoint;
  const recordedElsewhere = ["1", "4"].some((width) =>
    Object.entries(model.runs?.[width] ?? {}).some(([series, point]) => series !== id && matches(point)) ||
    Object.entries(model.scaling?.[width] ?? {}).some(([series, points]) =>
      series !== id && points.some(matches)));
  return recordedElsewhere ? model.seriesFormat?.[id] : checkpoint;
}

/** A cell can name its checkpoint only when it finished. */
export function pointCheckpoint(model, id, point) {
  if (!isFinished(point)) return undefined;
  return point.checkpoint === null ? "Source not recorded" : point.checkpoint ?? seriesCheckpoint(model, id);
}

/** Find stable labels and mixed sources for the panel's own visible series. */
export function checkpointDisplay(model) {
  const streams = chartStreams(model.scaling);
  const readings = streams.length
    ? streams.flatMap((width) => Object.entries(model.scaling[width]))
    : Object.values(model.runs).flatMap((run) => Object.entries(run).map(([id, point]) => [id, [point]]));
  const series = new Map();
  let recorded = false;
  for (const [id, points] of readings) {
    if (!isSelf(id)) continue;
    for (const point of points) {
      if (!isFinished(point)) continue;
      recorded ||= point.checkpoint !== undefined;
      if (!series.has(id)) series.set(id, new Set());
      series.get(id).add(pointCheckpoint(model, id, point));
    }
  }
  const labels = new Map();
  const mixed = new Set();
  for (const [id, checkpoints] of series) {
    if (checkpoints.size > 1) {
      mixed.add(id);
      continue;
    }
    const [checkpoint] = checkpoints;
    if (!checkpoint) continue;
    if (!labels.has(checkpoint)) labels.set(checkpoint, []);
    labels.get(checkpoint).push(id);
  }
  const showSeries = recorded && [...labels.values()].some((ids) => ids.length !== series.size);
  return { labels, mixed, showSeries };
}

/** Group adjacent stops by checkpoint and recorded runtime version. */
export function checkpointRanges(model, series = []) {
  const { scaling } = model;
  const { stops } = scaling;
  const streams = chartStreams(scaling);
  const rivals = seriesIds(scaling).filter((id) => !isSelf(id) && streams.some((width) =>
    scaling[width][id]?.some((point) => isFinished(point) && (point.checkpoint || point.runtimeVersion))));
  const ids = [...series, ...rivals];
  return streams.flatMap((width) => ids.flatMap((id) => {
    const groups = new Map();
    for (const [index, point] of (scaling[width][id] ?? []).entries()) {
      if (!isFinished(point)) continue;
      const checkpoint = pointCheckpoint(model, id, point);
      const runtimeVersion = point.runtimeVersion;
      if (!checkpoint && !runtimeVersion) continue;
      const key = JSON.stringify([checkpoint, runtimeVersion]);
      if (!groups.has(key)) groups.set(key, { checkpoint, runtimeVersion, ranges: [] });
      const { ranges } = groups.get(key);
      const last = ranges.at(-1);
      if (last?.end === index - 1) last.end = index;
      else ranges.push({ start: index, end: index });
    }
    return [...groups.values()].map(({ checkpoint, runtimeVersion, ranges }) => ({
      width, id, checkpoint, runtimeVersion, ranges: ranges.map(({ start, end }) => [stops[start], stops[end]]),
    }));
  }));
}

/** Numeric semver comparison so `0.0.3` sorts before `0.0.14`. */
export function compareSemver(a, b) {
  const pa = String(a).replace(/^v/, "").split(".").map((x) => Number.parseInt(x, 10) || 0);
  const pb = String(b).replace(/^v/, "").split(".").map((x) => Number.parseInt(x, 10) || 0);
  const len = Math.max(pa.length, pb.length);
  for (let i = 0; i < len; i++) {
    const diff = (pa[i] ?? 0) - (pb[i] ?? 0);
    if (diff !== 0) return diff;
  }
  return 0;
}

/** Format one or more Vesperforge versions as `vX.Y.Z` or `vA.B.C to vX.Y.Z`. */
export function formatVersionSpan(versions) {
  const unique = [...new Set(versions.filter(Boolean).map((v) => String(v).replace(/^v/, "")))].sort(compareSemver);
  if (!unique.length) return "";
  if (unique.length === 1) return `v${unique[0]}`;
  return `v${unique[0]} to v${unique[unique.length - 1]}`;
}

/** Exact Vesperforge version for one measured point of a self series, falling back to seriesVersion. */
export function pointVersion(model, id, point) {
  if (!isSelf(id)) return null;
  const raw = point?.vfVersion ?? model?.seriesVersion?.[id] ?? null;
  return raw ? String(raw).replace(/^v/, "") : null;
}

/** Version span across finished points of one Vesperforge series in the displayed charts. */
export function seriesVersionSpan(model, id, streams) {
  if (!isSelf(id)) return "";
  const versions = streams.flatMap((width) =>
    (model.scaling[width]?.[id] ?? []).filter(isFinished).map((point) => pointVersion(model, id, point)));
  return formatVersionSpan(versions);
}

/** Version span across every Vesperforge series and stop in a model. */
export function modelVersionSpan(model) {
  const selfIds = new Set();
  for (const id of Object.keys(model?.seriesVersion ?? {})) {
    if (isSelf(id)) selfIds.add(id);
  }
  if (model?.scaling) {
    for (const id of seriesIds(model.scaling)) {
      if (isSelf(id)) selfIds.add(id);
    }
  }
  for (const w of ["1", "4"]) {
    for (const id of Object.keys(model?.runs?.[w] ?? {})) {
      if (isSelf(id)) selfIds.add(id);
    }
  }
  const seen = [];
  for (const id of selfIds) {
    for (const w of ["1", "4"]) {
      const pts = model?.scaling?.[w]?.[id];
      if (Array.isArray(pts)) {
        for (const p of pts) {
          if (!p || p.aborted || p.stalled || p.timeout) continue;
          const v = pointVersion(model, id, p);
          if (v) seen.push(v);
        }
      }
      const runPt = model?.runs?.[w]?.[id];
      if (runPt && !runPt.aborted && !runPt.stalled && !runPt.timeout) {
        const v = pointVersion(model, id, runPt);
        if (v) seen.push(v);
      }
    }
  }
  return formatVersionSpan(seen);
}

/** Compact square resolution label for narrow X-axis ticks (`1024×1024` -> `1024²`). */
export function shortStop(s) {
  const m = String(s).match(/^(\d+)×(\1)$/);
  return m ? `${m[1]}²` : s;
}

/** Visual tone class for a runtime id. */
export function toneClass(id) {
  if (engines[id]?.tone) return engines[id].tone;
  if (id === "vf") return "is-self";
  if (isSelf(id)) return "is-self-alt";
  return "tone-1";
}

export const timeoutText = (t) =>
  typeof t === "number" && Number.isFinite(t) ? `timeout (${t.toLocaleString("en-US")} s)` : "timeout";

export const abortLabel = (point) => ({
  swap_guard: "Swap guard",
  engine_error: "Engine error",
})[point.abortReason];

export const isFinished = (p) => Boolean(p && !p.aborted && !p.stalled && !p.timeout);

/** The stop a panel opens on: configured `defaultStop` if finished, else last stop where `vf` ran in all available streams. */
export function defaultAt(scaling) {
  const streams = chartStreams(scaling);
  if (scaling.defaultStop) {
    const idx = scaling.stops.indexOf(scaling.defaultStop);
    if (idx >= 0 && streams.every((w) => isFinished(scaling[w].vf[idx]))) return idx;
  }
  for (let i = scaling.stops.length - 1; i >= 0; i--) {
    if (streams.every((w) => isFinished(scaling[w].vf[i]))) return i;
  }
  return scaling.stops.length - 1;
}

const NICE = [1, 1.2, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10];

/**
 * The value axis: from 0, four even steps up to `top`. Memory is drawn against the machine's
 * unified memory, so its scale is the box itself; speeds take the smallest round step that leaves
 * the highest point a little room.
 */
export function axis(values, key, memoryGiB = machine.memoryGiB) {
  if (key === "memory") {
    const top = memoryGiB;
    return { top, ticks: Array.from({ length: TICKS + 1 }, (_, k) => (top / TICKS) * k) };
  }
  const finite = values.filter((v) => typeof v === "number" && Number.isFinite(v) && v > 0);
  const peak = finite.length ? Math.max(...finite) : 1;
  const want = (peak * 1.04) / TICKS;
  const mag = 10 ** Math.floor(Math.log10(want));
  const step = NICE.map((n) => n * mag).find((s) => s >= want);
  return { top: step * TICKS, ticks: Array.from({ length: TICKS + 1 }, (_, k) => step * k) };
}

/** Where stop `i` of `n` sits across the plot, in viewBox units. */
export const xAt = (i, n) => (i * VB.w) / (n - 1);

/** The stop nearest a fraction (0 to 1) of the plot's width: what a pointer over the plot selects. */
export const stopAt = (fraction, n) => Math.max(0, Math.min(n - 1, Math.round(fraction * (n - 1))));

export const r1 = (n) => Math.round(n * 10) / 10;

/** Numeric value for a runtime point under one metric, or null when missing, aborted, stalled or timed out. */
function pointValue(p, key) {
  if (!p || p.aborted) return null;
  if ((p.stalled || p.timeout) && key !== "memory") return null;
  return typeof p[key] === "number" && Number.isFinite(p[key]) ? p[key] : null;
}

/**
 * One runtime's line under one metric: a point per measured stop (null where not run or stopped),
 * contiguous segments (`solid`) between adjacent measured stops, faint bridge segments (`gap`)
 * across unmeasured intermediate stops, `line` (combined polyline), and `area` under it.
 */
export function series(points, key, top) {
  const n = points.length;
  const coords = points.map((p, i) => {
    const v = pointValue(p, key);
    if (v == null) return null;
    return { i, x: r1(xAt(i, n)), y: r1(VB.h - (v / top) * VB.h) };
  });
  const drawn = coords.filter(Boolean);
  const line = drawn.map((c, k) => `${k ? "L" : "M"}${c.x} ${c.y}`).join(" ");
  const solidSegs = [];
  const gapSegs = [];
  for (let k = 1; k < drawn.length; k++) {
    const prev = drawn[k - 1];
    const curr = drawn[k];
    const seg = `M${prev.x} ${prev.y} L${curr.x} ${curr.y}`;
    if (curr.i === prev.i + 1) solidSegs.push(seg);
    else gapSegs.push(seg);
  }
  const solid = solidSegs.join(" ");
  const gap = gapSegs.join(" ");
  const area = drawn.length ? `${line} L${drawn[drawn.length - 1].x} ${VB.h} L${drawn[0].x} ${VB.h} Z` : "";
  return { coords, line, solid, gap, area };
}

const isStopped = (point) => Boolean(point && (point.aborted || point.stalled || point.timeout));
const isMemoryGuard = (point) => point.aborted && (point.abortReason == null || point.abortReason === "memory_guard");

/** The first stop a runtime aborted, stalled or timed out at, or -1. */
export const firstStop = (points) => points.findIndex(isStopped);

/**
 * First trailing stop where every rival present at that stop failed (aborted, stalled or timed out)
 * and no rival finished at or after that stop. Keeps the shaded "Stopped" zone accurate when
 * multiple runtimes share a chart.
 */
export function allRivalsStoppedAt(pts, stopsLen) {
  const rivals = Object.keys(pts).filter((id) => !isSelf(id));
  if (!rivals.length) return -1;
  let zoneStart = -1;
  for (let i = stopsLen - 1; i >= 0; i--) {
    const entries = rivals.map((id) => pts[id]?.[i]).filter(Boolean);
    if (!entries.length) break;
    if (entries.every(isStopped)) zoneStart = i;
    else break;
  }
  return zoneStart;
}

/** Derive the stop marks and the kind of trailing zone from the rival results. */
export function rivalStops(points, stopsLen) {
  const zone = allRivalsStoppedAt(points, stopsLen);
  const stopped = Object.entries(points).filter(([id]) => !isSelf(id)).flatMap(([id, series]) =>
    series.flatMap((point, index) => isStopped(point) ? [{ id, index, point }] : []));
  const inZone = zone < 0 ? [] : stopped.filter(({ index }) => index >= zone);
  const memoryGuard = stopped.some(({ point }) => isMemoryGuard(point));
  const memoryZone = inZone.length > 0 && inZone.every(({ point }) => isMemoryGuard(point));
  const mixedZone = !memoryZone && inZone.some(({ point }) => isMemoryGuard(point));
  const marks = zone < 0 || mixedZone ? stopped : stopped.filter(({ index }) => index < zone);
  return { zone, memoryGuard, memoryZone, marks };
}

/** Find the y coordinate of a stop mark. On the memory axis the mark needs a peak or guard value. */
export function stopMarkerY(point, metric, top, abortGiB) {
  if (metric.key !== "memory") return metric.lowerWins ? 10 : VB.h - 10;
  const memory = point.memory ?? (isMemoryGuard(point) ? abortGiB : null);
  return memory == null ? null : r1(VB.h - (Math.min(memory, top) / top) * VB.h);
}

/** A dot at each point: zero-length subpaths, drawn as round caps. */
export const dots = (coords) => coords.filter(Boolean).map((c) => `M${c.x} ${c.y}h0`).join("");

/** Small diagonal cross marking the exact stop where a runtime aborted or stalled on the plot. */
export function stopMarkerPath(x, y) {
  const dx = 9;
  const dy = 5;
  const x1 = r1(Math.max(0, x - dx));
  const x2 = r1(Math.min(VB.w, x + dx));
  const y1 = r1(Math.max(2, y - dy));
  const y2 = r1(Math.min(VB.h - 2, y + dy));
  return `M${x1} ${y1} L${x2} ${y2} M${x1} ${y2} L${x2} ${y1}`;
}

export function tickText(t, key) {
  const clean = Math.round(t * 100) / 100;
  if (key === "memory") return String(r1(clean));
  if (Number.isInteger(clean)) return clean.toLocaleString("en-US");
  return Math.abs(clean * 10 - Math.round(clean * 10)) < 1e-6
    ? num(clean)
    : clean.toLocaleString("en-US", { maximumFractionDigits: 2 });
}

export const streamTitle = (model, streams) =>
  model?.image
    ? String(streams) === "1"
      ? "Single image"
      : `${streams}-image queue`
    : String(streams) === "1"
      ? "One session"
      : "Four sessions at once";

/** Format one metric reading for a finished point, showing "—" when unmeasured. */
export function formatMetricCell(p, m) {
  if (m.key === "ttft_max") {
    if (p?.ttft_max == null) return { text: "—", unit: "", missing: true };
    const minStr = p.ttft_min != null ? num(p.ttft_min) : "—";
    return { text: `${minStr} / ${num(p.ttft_max)}`, unit: m.unit, missing: false };
  }
  const v = p?.[m.key];
  if (v == null) return { text: "—", unit: "", missing: true };
  return { text: num(v), unit: m.unit, missing: false };
}

/** Compute each metric's axis and paths for one stream count. */
export function chartLayers(model, streams, hw, drawOrder) {
  const points = model.scaling[streams];
  return metricsForScaling(model).map((metric) => {
    const values = drawOrder.flatMap((id) => (points[id] ?? []).map((point) => pointValue(point, metric.key)));
    const { top, ticks } = axis(values, metric.key, hw.memoryGiB);
    const paths = Object.fromEntries(drawOrder.map((id) => [id, series(points[id] ?? [], metric.key, top)]));
    return { metric, ticks, top, paths };
  });
}
