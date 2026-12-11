// Context-scaling charts for any model measured at several context lengths (a model with
// `scaling` in src/data/benchmarks.js). Nothing here names a model or a number of stops: the stops
// come from `model.scaling.stops`, two or more, spaced evenly across the plot, and the series come
// from the runtimes present in `model.scaling`.
//
// The build draws every chart complete (src/render.js puts scalePanel in the page), so with no
// script the panel shows generation speed at `defaultAt(model.scaling)`. src/site.js only flips
// attributes (data-show, aria-checked, the is-at class) and rewrites the readouts with `readout`.
//
// The CSP allows no style attributes, so nothing is positioned with CSS values: the plot is an SVG
// in a fixed viewBox stretched to its box (preserveAspectRatio="none"); lines and dots keep their
// pixel size with vector-effect: non-scaling-stroke, and a dot is a zero-length path with a round
// cap, so it stays round however the plot stretches. Tick labels are zero-size flex items spread
// with space-between, which lands the k-th of n on k / (n - 1) of the axis for any n.

import { machine, engines, abortGiB } from "./data/benchmarks.js";
import { esc, num, leadTag } from "./format.js";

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
const metricOf = (model, key) => metricsForScaling(model).find((m) => m.key === key) ?? metricsForScaling(model)[0];

/** The plot's coordinate box. */
export const VB = { w: 600, h: 200 };

/** Horizontal gridlines: 0 and four steps up, for every metric. */
export const TICKS = 4;

/** Default hardware context when callers omit `hw`. */
const DEFAULT_HW = () => ({ id: machine.id ?? "default", memoryGiB: machine.memoryGiB, abortGiB });

/** True when a runtime id belongs to Vesperforge (including secondary format/precision series). */
export const isSelf = (id) => Boolean(engines[id]?.self || id === "vf");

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

/** Version span across all measured points of one Vesperforge series in a model. */
export function seriesVersionSpan(model, id) {
  if (!isSelf(id)) return "";
  const seen = [];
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
  if (!seen.length && model?.seriesVersion?.[id]) seen.push(model.seriesVersion[id]);
  return formatVersionSpan(seen);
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

const isFinished = (p) => Boolean(p && !p.aborted && !p.stalled && !p.timeout);

/** The stop a panel opens on: configured `defaultStop` if finished, else last stop where `vf` ran in all available streams. */
export function defaultAt(scaling) {
  const streams = ["1", "4"].filter((w) => scaling[w]?.vf);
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

const r1 = (n) => Math.round(n * 10) / 10;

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

/** The first stop a runtime aborted, stalled or timed out at, or -1. */
export const firstStop = (points) => points.findIndex((p) => Boolean(p && (p.aborted || p.stalled || p.timeout)));

/** The first stop where a runtime aborted on the memory guard, or -1. */
const firstAbort = (points) => points.findIndex((p) => Boolean(p?.aborted));

/**
 * First trailing stop where every rival present at that stop failed (aborted, stalled or timed out)
 * and no rival finished at or after that stop. Keeps the shaded "Stopped" zone accurate when
 * multiple runtimes share a chart.
 */
function allRivalsStoppedAt(pts, stopsLen) {
  const rivals = Object.keys(pts).filter((id) => !isSelf(id));
  if (!rivals.length) return -1;
  let zoneStart = -1;
  for (let i = stopsLen - 1; i >= 0; i--) {
    const entries = rivals.map((id) => pts[id]?.[i]).filter(Boolean);
    if (!entries.length) break;
    if (entries.every((p) => p.aborted || p.stalled || p.timeout)) zoneStart = i;
    else break;
  }
  return zoneStart;
}

/** A dot at each point: zero-length subpaths, drawn as round caps. */
const dots = (coords) => coords.filter(Boolean).map((c) => `M${c.x} ${c.y}h0`).join("");

/** Small diagonal cross marking the exact stop where a runtime aborted or stalled on the plot. */
function stopMarker(x, y, cls) {
  const dx = 9;
  const dy = 5;
  const x1 = r1(Math.max(0, x - dx));
  const x2 = r1(Math.min(VB.w, x + dx));
  const y1 = r1(Math.max(2, y - dy));
  const y2 = r1(Math.min(VB.h - 2, y + dy));
  return `<path class="scale-stop-mark ${cls}" d="M${x1} ${y1} L${x2} ${y2} M${x1} ${y2} L${x2} ${y1}" />`;
}

function tickText(t, key) {
  const clean = Math.round(t * 100) / 100;
  if (key === "memory") return String(r1(clean));
  if (Number.isInteger(clean)) return clean.toLocaleString("en-US");
  return Math.abs(clean * 10 - Math.round(clean * 10)) < 1e-6
    ? num(clean)
    : clean.toLocaleString("en-US", { maximumFractionDigits: 2 });
}

const streamTitle = (model, streams) =>
  model?.image
    ? String(streams) === "1"
      ? "Single image"
      : `${streams}-image queue`
    : String(streams) === "1"
      ? "One session"
      : "Four sessions at once";

/** Format one metric reading for a finished point, showing `&mdash;` when unmeasured. */
function formatMetricCell(p, m) {
  if (m.key === "ttft_max") {
    if (p?.ttft_max == null) return { text: "&mdash;", unit: "", missing: true };
    const minStr = p.ttft_min != null ? num(p.ttft_min) : "&mdash;";
    return { text: `${minStr} / ${num(p.ttft_max)}`, unit: esc(m.unit), missing: false };
  }
  const v = p?.[m.key];
  if (v == null) return { text: "&mdash;", unit: "", missing: true };
  return { text: num(v), unit: esc(m.unit), missing: false };
}

/** Format one series cell in the readout, keeping fixed vertical rhythm across all stops. */
function figureRow(id, p, m, hw, model) {
  const tone = toneClass(id);
  const name = esc(seriesLabel(model, id));
  const swatch = `<span class="fig-swatch ${tone}" aria-hidden="true"></span>`;
  const rowCls = isSelf(id) ? " is-self-alt" : "";
  if (!p) {
    return `<span class="scale-fig${rowCls} is-untested"><span class="scale-fig-name">${swatch}${name}</span><span class="scale-fig-num">&mdash;</span><span class="scale-fig-unit"></span></span>`;
  }
  if (p.aborted) {
    if (m.key === "memory") {
      const val = p.memory != null ? `${num(p.memory)} stopped` : `&gt;${hw.abortGiB}`;
      return `<span class="scale-fig${rowCls} is-stopped"><span class="scale-fig-name">${swatch}${name}</span><span class="scale-fig-num">${val}</span><span class="scale-fig-unit">${esc(m.unit)}</span></span>`;
    }
    return `<span class="scale-fig${rowCls} is-stopped"><span class="scale-fig-name">${swatch}${name}</span><span class="scale-fig-num">Stopped</span><span class="scale-fig-unit"></span></span>`;
  }
  if (p.stalled) {
    const val = m.key === "memory" && p.memory != null ? `${num(p.memory)} stalled` : "Stalled";
    const unit = m.key === "memory" && p.memory != null ? esc(m.unit) : "";
    return `<span class="scale-fig${rowCls} is-stopped"><span class="scale-fig-name">${swatch}${name}</span><span class="scale-fig-num">${val}</span><span class="scale-fig-unit">${unit}</span></span>`;
  }
  if (p.timeout) {
    const val = m.key === "memory" && p.memory != null ? `${num(p.memory)} timeout` : timeoutText(p.timeout);
    const unit = m.key === "memory" && p.memory != null ? esc(m.unit) : "";
    return `<span class="scale-fig${rowCls} is-stopped"><span class="scale-fig-name">${swatch}${name}</span><span class="scale-fig-num">${val}</span><span class="scale-fig-unit">${unit}</span></span>`;
  }
  const fmt = formatMetricCell(p, m);
  return `<span class="scale-fig${rowCls}${fmt.missing ? " is-untested" : ""}"><span class="scale-fig-name">${swatch}${name}</span><span class="scale-fig-num">${fmt.text}</span><span class="scale-fig-unit">${fmt.unit}</span></span>`;
}

/** The readout above a chart: the metric at stop `i`, the lead against the best finished rival, and Vesperforge's other figures. */
export function readout(model, streams, key, i, hw = DEFAULT_HW()) {
  const metrics = metricsForScaling(model);
  const m = metricOf(model, key);
  const { stops } = model.scaling;
  const pts = model.scaling[streams];
  const ids = seriesIds(model.scaling);
  const secondarySelf = ids.filter((id) => isSelf(id) && id !== "vf");
  const rivals = ids.filter((id) => !isSelf(id));
  const others = [...secondarySelf, ...rivals];
  const wideFigs = ids.length >= 5 || Boolean(model.seriesFormat);
  const figCls = `scale-figures${wideFigs ? " is-wide" : ""}`;
  const dirHint = m.lowerWins ? `<span class="scale-dir">Lower is better</span>` : "";
  const title = streamTitle(model, streams);
  const self = pts.vf?.[i] ?? null;

  if (!self || self.aborted || self.stalled || self.timeout) {
    const otherMarkup = others.map((id) => figureRow(id, pts[id]?.[i] ?? null, m, hw, model)).join("");
    const singleNote = model?.image ? "Measured on single image only" : "Measured on single session only";
    return `<span class="scale-head"><span class="scale-head-main"><span class="scale-title">${title}</span>${dirHint}</span><span class="lead-tag is-behind">Not run at ${esc(stops[i])}</span></span>
<span class="${figCls}">
  <span class="scale-fig is-self is-untested"><span class="scale-fig-name"><span class="fig-swatch is-self" aria-hidden="true"></span>${esc(seriesLabel(model, "vf"))}</span><span class="scale-fig-num">&mdash;</span><span class="scale-fig-unit"></span></span>
  ${otherMarkup}
</span>
<span class="scale-also"><span class="scale-also-at">At ${esc(stops[i])}</span><span class="scale-also-item">${singleNote}</span></span>`;
  }

  const selfVal = self[m.key];
  const rivalValues = rivals
    .map((id) => pts[id]?.[i])
    .filter((p) => isFinished(p) && typeof p[m.key] === "number")
    .map((p) => p[m.key]);
  const anyStopped = rivals.some((id) => {
    const p = pts[id]?.[i];
    return Boolean(p && (p.aborted || p.stalled || p.timeout));
  });
  const anyRivalFinished = rivals.some((id) => isFinished(pts[id]?.[i]));
  let lead = "";
  if (selfVal != null && rivalValues.length) {
    const best = m.lowerWins ? Math.min(...rivalValues) : Math.max(...rivalValues);
    lead = leadTag(selfVal, best, m.lowerWins);
  } else if (selfVal != null && anyStopped && !anyRivalFinished) {
    const allStalledOnly = rivals.every((id) => !pts[id]?.[i]?.aborted && !pts[id]?.[i]?.timeout);
    const allTimedOutOnly = rivals.every((id) => !pts[id]?.[i]?.aborted && !pts[id]?.[i]?.stalled);
    lead = `<span class="lead-tag">${allStalledOnly ? "Other stalled" : allTimedOutOnly ? "Others timed out" : "Others stopped"}</span>`;
  }

  const selfFmt = formatMetricCell(self, m);
  const otherMarkup = others.map((id) => figureRow(id, pts[id]?.[i] ?? null, m, hw, model)).join("");
  const alsoItems = metrics
    .filter((x) => x.key !== m.key)
    .map((x) => {
      const fmt = formatMetricCell(self, x);
      return `<span class="scale-also-item"><span class="scale-also-label">${esc(x.short)}</span><span class="scale-also-num">${fmt.text}</span><span class="scale-also-unit">${fmt.unit}</span></span>`;
    });
  const vfVer = isFinished(self) ? pointVersion(model, "vf", self) : null;
  const altVers = secondarySelf
    .map((id) => {
      const p = pts[id]?.[i];
      if (!isFinished(p)) return null;
      const v = pointVersion(model, id, p);
      return v ? { id, label: model?.seriesFormat?.[id] ?? engines[id]?.name ?? id, version: v } : null;
    })
    .filter(Boolean);
  if (vfVer) {
    const distinctAlt = altVers.filter((x) => x.version !== vfVer);
    if (distinctAlt.length) {
      const primaryLabel = model?.seriesFormat?.vf ?? "Vesperforge";
      alsoItems.push(`<span class="scale-also-item"><span class="scale-also-label">${esc(primaryLabel)}</span><span class="scale-also-num">v${esc(vfVer)}</span></span>`);
      for (const alt of distinctAlt) {
        alsoItems.push(`<span class="scale-also-item"><span class="scale-also-label">${esc(alt.label)}</span><span class="scale-also-num">v${esc(alt.version)}</span></span>`);
      }
    } else {
      alsoItems.push(`<span class="scale-also-item"><span class="scale-also-label">Version</span><span class="scale-also-num">v${esc(vfVer)}</span></span>`);
    }
  }
  const also = alsoItems.join("");
  return `<span class="scale-head"><span class="scale-head-main"><span class="scale-title">${title}</span>${dirHint}</span>${lead}</span>
<span class="${figCls}">
  <span class="scale-fig is-self${selfFmt.missing ? " is-untested" : ""}"><span class="scale-fig-name"><span class="fig-swatch is-self" aria-hidden="true"></span>${esc(seriesLabel(model, "vf"))}</span><span class="scale-fig-num">${selfFmt.text}</span><span class="scale-fig-unit">${selfFmt.unit}</span></span>
  ${otherMarkup}
</span>
<span class="scale-also"><span class="scale-also-at">At ${esc(stops[i])}</span>${also}</span>`;
}

const at = (i, sel) => (i === sel ? " is-at" : "");

/** One chart: a line per runtime, all model metrics drawn and all but the shown one hidden by CSS. */
export function scaleChart(model, streams, hw = DEFAULT_HW()) {
  const { stops } = model.scaling;
  const n = stops.length;
  const sel = defaultAt(model.scaling);
  const metrics = metricsForScaling(model);
  const pts = model.scaling[streams];
  const ids = seriesIds(model.scaling);
  const selfIds = ids.filter(isSelf);
  const rivals = ids.filter((id) => !isSelf(id));
  const zoneStop = allRivalsStoppedAt(pts, n);
  const anyAbort = rivals.some((id) => pts[id] && firstAbort(pts[id]) >= 0);

  const grid = Array.from({ length: TICKS + 1 }, (_, k) => {
    const y = (VB.h / TICKS) * k;
    return `<line class="scale-gridline${k === TICKS ? " is-base" : ""}" x1="0" x2="${VB.w}" y1="${y}" y2="${y}" />`;
  }).join("");

  // Where every rival stopped: from halfway before its first missing stop to the end.
  const zoneX = zoneStop > 0 ? r1((xAt(zoneStop - 1, n) + xAt(zoneStop, n)) / 2) : 0;
  const zone =
    zoneStop >= 0
      ? `<rect class="scale-zone" x="${zoneX}" y="0" width="${r1(VB.w - zoneX)}" height="${VB.h}" /><line class="scale-zone-edge" x1="${zoneX}" x2="${zoneX}" y1="0" y2="${VB.h}" />`
      : "";

  const layers = [];
  const ticks = [];
  for (const m of metrics) {
    const values = ids.flatMap((id) => (pts[id] ?? []).map((p) => pointValue(p, m.key)).filter((v) => v != null));
    const { top, ticks: tv } = axis(values, m.key, hw.memoryGiB);
    const drawnById = Object.fromEntries(ids.map((id) => [id, series(pts[id] ?? [], m.key, top)]));
    const self = drawnById.vf;
    const limitY = r1(VB.h - (hw.abortGiB / top) * VB.h);
    const limit = m.key === "memory" && anyAbort ? `<line class="scale-limit" x1="0" x2="${VB.w}" y1="${limitY}" y2="${limitY}" />` : "";

    // Draw rivals first, secondary self next, primary Vesperforge last so cobalt sits cleanly on top.
    const drawOrder = [...rivals.slice().reverse(), ...selfIds.slice().reverse()];
    const linesMarkup = drawOrder
      .map((id) => {
        const s = drawnById[id];
        const parts = [];
        if (s?.gap) parts.push(`<path class="scale-line scale-line-gap ${toneClass(id)}" d="${s.gap}" />`);
        if (s?.solid) parts.push(`<path class="scale-line ${toneClass(id)}" d="${s.solid}" />`);
        return parts.join("\n  ");
      })
      .filter(Boolean)
      .join("\n  ");
    const dotsMarkup = drawOrder
      .map((id) => {
        const d = dots(drawnById[id]?.coords ?? []);
        if (!d) return "";
        return `<path class="scale-dots ${toneClass(id)}" d="${d}" />`;
      })
      .filter(Boolean)
      .join("\n  ");
    const stopMarks = rivals
      .flatMap((id) =>
        (pts[id] ?? []).map((p, i) => {
          if (!p || (!p.aborted && !p.stalled && !p.timeout)) return "";
          if (zoneStop >= 0 && i >= zoneStop) return "";
          const x = r1(xAt(i, n));
          const y =
            m.key === "memory"
              ? r1(VB.h - ((p.memory ?? hw.abortGiB) / top) * VB.h)
              : m.lowerWins
                ? 10
                : VB.h - 10;
          return stopMarker(x, y, toneClass(id));
        }),
      )
      .filter(Boolean)
      .join("\n  ");
    const rings = stops
      .map((_, i) => {
        const marks = drawOrder
          .map((id) => drawnById[id]?.coords[i] && [toneClass(id), drawnById[id].coords[i]])
          .filter(Boolean);
        return `<g class="scale-ring${at(i, sel)}" data-i="${i}">${marks
          .map(([cls, c]) => `<path class="ring-halo ${cls}" d="M${c.x} ${c.y}h0" /><path class="ring-dot ${cls}" d="M${c.x} ${c.y}h0" />`)
          .join("")}</g>`;
      })
      .join("");
    layers.push(`<g class="scale-layer" data-metric="${m.key}">
  ${!m.lowerWins && self?.area ? `<path class="scale-area" d="${self.area}" />` : ""}${limit}
  ${linesMarkup}
  ${dotsMarkup}
  ${stopMarks}
  ${rings}
</g>`);
    ticks.push(`<span class="scale-ticks" data-metric="${m.key}">${tv.map((t) => `<span class="tick">${tickText(t, m.key)}</span>`).join("")}</span>`);
  }
  const cursors = stops.map((_, i) => `<line class="scale-cursor${at(i, sel)}" data-i="${i}" x1="${r1(xAt(i, n))}" x2="${r1(xAt(i, n))}" y1="0" y2="${VB.h}" />`).join("");
  const zoneWord =
    zoneStop >= 0
      ? rivals.every((id) => !pts[id]?.[zoneStop]?.aborted && !pts[id]?.[zoneStop]?.timeout)
        ? "Stalled"
        : rivals.every((id) => !pts[id]?.[zoneStop]?.aborted && !pts[id]?.[zoneStop]?.stalled)
          ? "Timed out"
          : "Stopped"
      : "";
  const stoppedLabel = zoneStop >= 0 ? `<span class="scale-zone-label">${zoneWord}</span>` : "";
  const xs = stops.map((s, i) => `<span class="tick${at(i, sel)}" data-i="${i}">${esc(model?.image ? shortStop(s) : s)}</span>`).join("");

  return `<figure class="scale-chart" data-streams="${streams}">
  <figcaption class="scale-readout" data-readout="${streams}">${readout(model, streams, metrics[0].key, sel, hw)}</figcaption>
  <div class="scale-plot">
    <div class="scale-y" aria-hidden="true">${ticks.join("")}</div>
    <div class="scale-canvas" data-scrub>
      <svg class="scale-svg" viewBox="0 0 ${VB.w} ${VB.h}" preserveAspectRatio="none" aria-hidden="true" focusable="false">${zone}${grid}${cursors}${layers.join("")}</svg>${stoppedLabel}
    </div>
    <div class="scale-x" aria-hidden="true">${xs}</div>
  </div>
</figure>`;
}

/** The controls and charts for a model with `scaling`. */
export function scalePanel(model, hw = DEFAULT_HW()) {
  const { stops } = model.scaling;
  const sel = defaultAt(model.scaling);
  const metrics = metricsForScaling(model);
  const streamsList = ["1", "4"].filter((w) => model.scaling[w]?.vf);
  const ids = seriesIds(model.scaling);
  const rivals = ids.filter((id) => !isSelf(id));
  const metric = metrics.map(
    (m, i) =>
      `<button type="button" role="radio" class="seg" data-metric="${m.key}" aria-checked="${i === 0}"${i ? ` tabindex="-1"` : ""}><span class="seg-label">${esc(m.label)}</span><span class="seg-unit">${esc(m.unit)}</span></button>`,
  ).join("");
  const stopButtons = stops
    .map((s, i) => {
      const label = model?.image ? shortStop(s) : s;
      const aria = label !== s ? ` aria-label="${esc(s)}"` : "";
      return `<button type="button" role="radio" class="stop" data-i="${i}" aria-checked="${i === sel}"${i === sel ? "" : ` tabindex="-1"`}${aria}>${esc(label)}</button>`;
    })
    .join("");
  const anyAbort = streamsList.some((w) => rivals.some((id) => model.scaling[w]?.[id] && firstAbort(model.scaling[w][id]) >= 0));
  const anyZone = streamsList.some((w) => model.scaling[w] && allRivalsStoppedAt(model.scaling[w], stops.length) >= 0);
  const anyStopMark = streamsList.some((w) => {
    const pts = model.scaling[w];
    if (!pts) return false;
    const zoneStop = allRivalsStoppedAt(pts, stops.length);
    return rivals.some((id) =>
      (pts[id] ?? []).some((p, i) => Boolean(p && (p.aborted || p.stalled || p.timeout) && (zoneStop < 0 || i < zoneStop))),
    );
  });
  const legendItems = ids.map((id) => {
    const ver = isSelf(id) ? seriesVersionSpan(model, id) : "";
    const verTag = ver ? ` <span class="legend-ver">${esc(ver)}</span>` : "";
    return `<li class="${toneClass(id)}"><span class="legend-line" aria-hidden="true"></span>${esc(seriesLabel(model, id))}${verTag}</li>`;
  });
  if (anyAbort) {
    legendItems.push(`<li><span class="${anyZone ? "legend-zone" : "legend-limit"}" aria-hidden="true"></span>Memory guard (${hw.abortGiB} GiB)</li>`);
  }
  if (anyStopMark) {
    legendItems.push(`<li><span class="legend-stop" aria-hidden="true">×</span>Stopped</li>`);
  }
  const legend = `<ul class="scale-legend" aria-label="Legend">\n  ${legendItems.join("\n  ")}\n</ul>`;
  const { note } = model.scaling;
  const details = note?.details?.length
    ? `<details class="scale-details"><summary>Run notes</summary><ul>${note.details.map((item) => `<li>${esc(item)}</li>`).join("")}</ul></details>`
    : "";
  const caption = note ? `<div class="scale-note"><p>${esc(note.summary)}</p>${details}</div>` : "";
  const stopLabelId = `stops-${esc(hw.id)}-${esc(model.id)}`;
  const stopTitle = model?.image ? "Resolution" : "Context";
  const chartsCls = streamsList.length === 1 ? "scale-charts is-single" : "scale-charts";
  return `<div class="scale" data-hw="${esc(hw.id)}" data-model="${esc(model.id)}" data-show="${metrics[0].key}">
  <div class="scale-controls">
    <div role="radiogroup" aria-label="Metric" class="segs" data-scale-metric>${metric}</div>
    <div class="stops-wrap"><span class="stops-label" id="${stopLabelId}">${stopTitle}</span><div role="radiogroup" aria-labelledby="${stopLabelId}" class="stops" data-scale-stop>${stopButtons}</div></div>
  </div>
  ${legend}
  <div class="${chartsCls}">${streamsList.map((w) => scaleChart(model, w, hw)).join("")}</div>
  ${caption}
</div>`;
}
