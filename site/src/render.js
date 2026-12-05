// Build-time HTML for the parts of the page drawn from data (src/data/benchmarks.js): the hero
// readout, the memory map, the benchmark panels, the full table and the model list. vite.config.js
// puts each where index.html has `<!-- render:name -->`, so the page paints complete with no script
// and no layout shift. Bars are SVG rects sized by attribute: the CSP allows no style attributes.

import { machine, engines, abortGiB, models, upscalers, hero } from "./data/benchmarks.js";
import { brandMark, MARK, OG_THEME } from "./brand.js";

const esc = (s) => String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");

/** 128.8, 5,361.4: one decimal, grouped thousands. */
export const num = (n) => n.toLocaleString("en-US", { minimumFractionDigits: 1, maximumFractionDigits: 1 });

const MINUS = "−";

/** How much better `self` is than `other`: "+42%", "2.9×" past double, "−34%" when lower wins. */
export function gain(self, other, lowerWins) {
  if (lowerWins) return `${MINUS}${Math.round((1 - self / other) * 100)}%`;
  const r = self / other;
  return r >= 2 ? `${num(r)}×` : `+${Math.round((r - 1) * 100)}%`;
}

const pct = (v, max) => `${Math.max(0.6, Math.min(100, (v / max) * 100)).toFixed(2)}%`;

const svgBar = (width, cls) =>
  `<svg class="bar" aria-hidden="true" focusable="false"><rect class="bar-track" width="100%" height="100%" /><rect class="${cls}" width="${width}" height="100%" /></svg>`;

const modelById = (id) => models.find((m) => m.id === id);

/** The metrics a panel draws, in reading order. */
function metricsFor(model) {
  if (model.image) {
    return [
      { key: "seconds", streams: 1, title: "Time per image", sub: "Single image", unit: "s", lowerWins: true },
      { key: "seconds", streams: 4, title: "Time per image", sub: "Four-image queue", unit: "s", lowerWins: true },
      { key: "memory", streams: 1, title: "Peak memory", sub: "Single image", unit: "GiB", lowerWins: true, scale: machine.memoryGiB },
      { key: "memory", streams: 4, title: "Peak memory", sub: "Four-image queue", unit: "GiB", lowerWins: true, scale: machine.memoryGiB },
    ];
  }
  return [
    { key: "decode", streams: 1, title: "Generation speed", sub: "One session", unit: "tok/s" },
    { key: "decode", streams: 4, title: "Generation speed", sub: "Four sessions at once", unit: "tok/s" },
    { key: "memory", streams: 1, title: "Peak memory", sub: "One session", unit: "GiB", lowerWins: true, scale: machine.memoryGiB },
    { key: "memory", streams: 4, title: "Peak memory", sub: "Four sessions at once", unit: "GiB", lowerWins: true, scale: machine.memoryGiB },
  ];
}

/** One metric: a bar per runtime, Vesperforge first, and its lead over the best other runtime. */
function metricBlock(model, m) {
  const run = model.runs[m.streams];
  const ids = Object.keys(run);
  const values = ids.map((id) => (run[id].aborted ? null : run[id][m.key]));
  const max = m.scale ?? Math.max(...values.filter((v) => v != null));
  const self = run.vf[m.key];
  const others = ids.filter((id) => id !== "vf" && !run[id].aborted).map((id) => run[id][m.key]);
  const best = others.length ? (m.lowerWins ? Math.min(...others) : Math.max(...others)) : null;
  const lead = best == null ? `<span class="lead-tag">Others stopped</span>` : `<span class="lead-tag">${gain(self, best, m.lowerWins)}</span>`;

  const rows = ids
    .map((id) => {
      const r = run[id];
      const name = esc(engines[id].name);
      const selfCls = engines[id].self ? " is-self" : "";
      if (r.aborted) {
        const bar = m.key === "memory" ? svgBar(pct(abortGiB, max), "bar-fill bar-stopped") : svgBar("0%", "bar-fill");
        return `<div class="bar-row is-stopped"><span class="bar-name">${name}</span>${bar}<span class="bar-value">${m.key === "memory" ? `&gt;${abortGiB}` : "Stopped"}</span></div>`;
      }
      const v = r[m.key];
      return `<div class="bar-row${selfCls}"><span class="bar-name">${name}</span>${svgBar(pct(v, max), "bar-fill")}<span class="bar-value">${num(v)}</span></div>`;
    })
    .join("");

  const notes = [m.lowerWins && "Lower is better", m.scale && `Bar scale: ${machine.memoryGiB} GB unified memory`].filter(Boolean);
  const scaleNote = notes.length ? `<span class="metric-scale">${notes.join(". ")}</span>` : "";
  return `<figure class="metric">
  <figcaption class="metric-head"><span class="metric-title">${esc(m.title)}<span class="metric-unit">${esc(m.unit)}</span></span><span class="metric-sub">${esc(m.sub)}</span>${lead}</figcaption>
  <div class="bars">${rows}</div>${scaleNote}
</figure>`;
}

const stoppedNote = (model) =>
  Object.values(model.runs).some((run) => Object.values(run).some((r) => r.aborted))
    ? `<p class="panel-note"><span class="note-swatch" aria-hidden="true"></span>Stopped: the runtime passed ${abortGiB} GiB of memory and was halted before it could finish.</p>`
    : "";

/** The model tabs and their panels; the first is open without script. */
export function benchmarks() {
  const tabs = models
    .map(
      (m, i) =>
        `<button type="button" role="tab" class="tab" id="tab-${m.id}" aria-controls="panel-${m.id}" aria-selected="${i === 0}"${i ? ` tabindex="-1"` : ""}><span class="tab-name">${esc(m.name)}</span><span class="tab-ctx">${esc(m.context)}</span></button>`,
    )
    .join("");
  const panels = models
    .map(
      (m, i) => `<div class="bench-panel" role="tabpanel" id="panel-${m.id}" aria-labelledby="tab-${m.id}" tabindex="0"${i ? " hidden" : ""}>
  <div class="panel-head"><h3 class="panel-title">${esc(m.name)}</h3><p class="panel-ctx">${esc(m.contextNote)}</p></div>
  <div class="metrics">${metricsFor(m).map((x) => metricBlock(m, x)).join("")}</div>
  ${stoppedNote(m)}
</div>`,
    )
    .join("");
  return `<div class="tabs" role="tablist" aria-label="Models">${tabs}</div>${panels}`;
}

const cell = (v) => (v == null ? `<td class="na">n/a</td>` : `<td>${num(v)}</td>`);

/** Every measurement in one table, prefill included: one row group per model and session count. */
export function fullTable() {
  const body = models
    .flatMap((m) =>
      Object.entries(m.runs).flatMap(([streams, run]) => {
        const ids = Object.keys(run);
        const unit = m.image ? (streams === "1" ? "1 image" : `${streams}-image queue`) : streams === "1" ? "1 session" : `${streams} sessions`;
        return ids.map((id, i) => {
          const r = run[id];
          const first = i === 0 ? ` class="group-start"` : "";
          const label = i === 0 ? `<th scope="rowgroup" rowspan="${ids.length}">${esc(m.name)}<span class="t-sub">${esc(m.context)}, ${unit}</span></th>` : "";
          const who = `<td class="t-engine${engines[id].self ? " is-self" : ""}">${esc(engines[id].name)}</td>`;
          if (r.aborted) return `<tr${first}>${label}${who}<td class="na" colspan="3">Stopped above ${abortGiB} GiB</td></tr>`;
          const speed = m.image ? `<td class="na">n/a</td>${cell(r.seconds)}` : `${cell(r.prefill)}${cell(r.decode)}`;
          return `<tr${first}>${label}${who}${speed}${cell(r.memory)}</tr>`;
        });
      }),
    )
    .join("");
  return `<table class="full-table">
  <thead><tr><th scope="col">Model</th><th scope="col">Runtime</th><th scope="col">Prefill<span class="t-sub">tok/s</span></th><th scope="col">Generation<span class="t-sub">tok/s, or s per image</span></th><th scope="col">Peak memory<span class="t-sub">GiB</span></th></tr></thead>
  <tbody>${body}</tbody>
</table>`;
}

/** The hero's readout: the lead figure, its comparison, and three supporting numbers. */
export function heroReadout() {
  const m = modelById(hero.model);
  const one = m.runs[1];
  const four = m.runs[4];
  const max = Math.max(one.vf.decode, one.omlx.decode);
  return `<div class="readout-head"><span class="readout-model">${esc(m.name)}</span><span class="chip">${esc(m.context)} context</span></div>
<div class="readout-figure">
  <span class="readout-label">Generation speed, one session</span>
  <span class="readout-big"><span class="readout-num">${num(one.vf.decode)}</span><span class="readout-unit">tok/s</span></span>
</div>
<div class="bars readout-bars">
  <div class="bar-row is-self"><span class="bar-name">Vesperforge</span>${svgBar(pct(one.vf.decode, max), "bar-fill")}<span class="bar-value">${num(one.vf.decode)}</span></div>
  <div class="bar-row"><span class="bar-name">oMLX</span>${svgBar(pct(one.omlx.decode, max), "bar-fill")}<span class="bar-value">${num(one.omlx.decode)}</span></div>
</div>
<dl class="readout-stats">
  <div><dt>Faster</dt><dd>${gain(one.vf.decode, one.omlx.decode)}</dd></div>
  <div><dt>Peak memory</dt><dd>${num(one.vf.memory)}<span class="dd-unit">GiB</span></dd></div>
  <div><dt>Four sessions</dt><dd>${num(four.vf.decode)}<span class="dd-unit">tok/s</span></dd></div>
</dl>
<p class="readout-foot"><span>${esc(machine.name)}, ${esc(machine.chip)}, ${machine.memoryGiB} GB</span><a href="#benchmarks" class="text-link">All results</a></p>`;
}

/** Four sessions at 1M tokens on one Mac: where Vesperforge settles and where the others stopped. */
export function memoryMap() {
  const m = modelById("qwen4");
  const total = machine.memoryGiB;
  const ticks = [0, 64, 128, 192, 256]
    .map((t) => `<span class="map-tick" data-at="${t}">${t}</span>`)
    .join("");
  const vf = m.runs[4].vf.memory;
  return `<div class="map-rows">
  <div class="map-row is-self"><span class="map-name">Vesperforge</span>${svgBar(pct(vf, total), "bar-fill")}<span class="map-value">${num(vf)} GiB</span></div>
  <div class="map-row is-stopped"><span class="map-name">oMLX</span>${svgBar(pct(abortGiB, total), "bar-fill bar-stopped")}<span class="map-value">Stopped above ${abortGiB} GiB</span></div>
</div>
<div class="map-axis" aria-hidden="true"><span class="map-axis-spacer"></span><span class="map-ticks">${ticks}</span><span class="map-axis-spacer map-axis-end"></span></div>
<p class="map-caption">${esc(m.name)}, four sessions of 1M tokens each, on a ${total} GB ${esc(machine.name)}.</p>`;
}

/** The model list: what runs, what it takes, and where it was measured. */
export function modelList() {
  const rows = [...models.map((m) => ({ name: m.name, kind: m.kind, inputs: m.inputs, weights: m.weights, context: m.image ? m.context : `${m.context} tokens` })), upscalers]
    .map(
      (m) =>
        `<li class="model-row"><span class="model-name">${esc(m.name)}</span><span class="model-kind">${esc(m.kind)}</span><span class="model-inputs">${esc(m.inputs)}</span><span class="model-weights">${esc(m.weights)}</span><span class="model-ctx">${esc(m.context)}</span></li>`,
    )
    .join("");
  return `<div class="model-row model-row-head" aria-hidden="true"><span>Model</span><span>Kind</span><span>Inputs</span><span>Weights (SafeTensors)</span><span>Tested at</span></div><ul class="model-list" aria-label="Supported models">${rows}</ul>`;
}

/** The model names, for the strip under the hero. */
export function modelStrip() {
  return [...models.map((m) => m.name), "Real-ESRGAN", "Real-CUGAN"].map((n) => `<li>${esc(n)}</li>`).join("");
}

/** How the numbers were taken, under the panels. */
export function benchNote() {
  const others = Object.values(engines)
    .filter((e) => !e.self)
    .map((e) => (e.version ? `${esc(e.name)} (${esc(e.version)})` : esc(e.name)))
    .join(", ");
  return `${esc(machine.name)}, ${esc(machine.chip)}, ${machine.memoryGiB} GB. Release binaries with default flags against ${others}. Peak memory is the process's physical footprint; four-session speed is total tokens over the time all four were generating.`;
}

/**
 * The figures the link preview (public/og.png, scripts/render-og.mjs) prints, from the same data as
 * the hero. `key` is stamped into the PNG; scripts/check.mjs fails when the data moves past it.
 */
export function ogReadouts() {
  const m = modelById(hero.model);
  const one = m.runs[1];
  const four = m.runs[4];
  const batchRatios = models
    .filter((x) => !x.image && x.runs[4]?.omlx && !x.runs[4].omlx.aborted)
    .map((x) => ({ model: x, ratio: x.runs[4].vf.decode / x.runs[4].omlx.decode }))
    .sort((a, b) => a.ratio - b.ratio);
  const maxBatch = batchRatios[batchRatios.length - 1];
  const minBatch = batchRatios[0];
  const readouts = {
    model: m.name,
    context: m.context,
    prefill: Math.round(one.vf.prefill).toLocaleString("en-US"),
    decode: num(one.vf.decode),
    lead: `${gain(one.vf.decode, one.omlx.decode)} vs ${engines.omlx.name}`,
    fourDecode: num(four.vf.decode),
    maxSpeedup: `${num(maxBatch.ratio)}×`,
    speedupNote: `${num(minBatch.ratio)}× GLM, ${num(maxBatch.ratio)}× Qwen at ${maxBatch.model.context}`,
    fourNote: four.omlx?.aborted ? `${engines.omlx.name} stopped at ${abortGiB} GiB` : `${engines.omlx.name} ${num(four.omlx.decode)}`,
    memory: num(one.vf.memory),
    machine: `${machine.name}, ${machine.chip}, ${machine.memoryGiB} GB`,
    chip: machine.chip.replace(/^Apple /, ""),
    box: `${machine.name}, ${machine.memoryGiB} GB`,
  };
  return { ...readouts, key: `mark=${MARK};og=${OG_THEME};${Object.entries(readouts).map(([k, v]) => `${k}=${v}`).join(";")}` };
}

export const blocks = { "brand-mark": () => brandMark(), "brand-mark-sm": () => brandMark("brand-mark brand-mark-sm"), "bench-note": benchNote, benchmarks, "full-table": fullTable, "hero-readout": heroReadout, "memory-map": memoryMap, models: modelList, "model-strip": modelStrip };
