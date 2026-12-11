// Build-time HTML for the parts of the page drawn from data (src/data/benchmarks.js): the hero
// readout, the memory map, the benchmark panels, the full table and the model list. vite.config.js
// puts each where index.html has `<!-- render:name -->`, so the page paints complete with no script
// and no layout shift. Bars are SVG rects sized by attribute: the CSP allows no style attributes.

import { machine, machines, engines, abortGiB, models, catalogExtras, hero } from "./data/benchmarks.js";
import { brandMark, MARK, OG_THEME } from "./brand.js";

import { esc, num, gain, leadTag } from "./format.js";
import { scalePanel, isSelf, seriesLabel, timeoutText, modelVersionSpan, pointVersion } from "./scaling.js";

export { num, gain };

const pct = (v, max) => `${Math.max(0.6, Math.min(100, (v / max) * 100)).toFixed(2)}%`;

const svgBar = (width, cls) =>
  `<svg class="bar" aria-hidden="true" focusable="false"><rect class="bar-track" width="100%" height="100%" /><rect class="${cls}" width="${width}" height="100%" /></svg>`;

const modelById = (id) => models.find((m) => m.id === id);

const seriesCheckpoint = (model, id) => model.seriesCheckpoint?.[id] ?? model.checkpoint;

const checkpointSpan = (checkpoint, cls = "t-ckpt") =>
  `<span class="${cls}">${esc(checkpoint)}</span>`;

function panelCheckpoints(model) {
  const ids = new Set(Object.values(model.runs).flatMap(Object.keys));
  const checkpoints = new Set([...ids].filter(isSelf).map((id) => seriesCheckpoint(model, id)));
  return [...checkpoints].map((checkpoint) => checkpointSpan(checkpoint, "panel-ckpt")).join("");
}

/** Unique DOM id prefix: primary machine keeps short `#tab-<id>` / `#panel-<id>`. */
const domId = (hw, m, kind, hwIndex) => (hwIndex === 0 ? `${kind}-${m.id}` : `${kind}-${hw.id}-${m.id}`);

/** The metrics a panel draws, in reading order. */
function metricsFor(model, hw) {
  if (model.image) {
    return [
      { key: "seconds", streams: 1, title: "Time per image", sub: "Single image", unit: "s", lowerWins: true },
      { key: "seconds", streams: 4, title: "Time per image", sub: "Four-image queue", unit: "s", lowerWins: true },
      { key: "memory", streams: 1, title: "Peak memory", sub: "Single image", unit: "GiB", lowerWins: true, scale: hw.memoryGiB },
      { key: "memory", streams: 4, title: "Peak memory", sub: "Four-image queue", unit: "GiB", lowerWins: true, scale: hw.memoryGiB },
    ];
  }
  return [
    { key: "decode", streams: 1, title: "Generation speed", sub: "One session", unit: "tok/s" },
    { key: "decode", streams: 4, title: "Generation speed", sub: "Four sessions at once", unit: "tok/s" },
    { key: "prefill", streams: 1, title: "Prefill speed", sub: "One session", unit: "tok/s" },
    { key: "prefill", streams: 4, title: "Prefill speed", sub: "Four sessions at once", unit: "tok/s" },
    { key: "memory", streams: 1, title: "Peak memory", sub: "One session", unit: "GiB", lowerWins: true, scale: hw.memoryGiB },
    { key: "memory", streams: 4, title: "Peak memory", sub: "Four sessions at once", unit: "GiB", lowerWins: true, scale: hw.memoryGiB },
  ];
}

/** One metric: a bar per runtime, Vesperforge first, and its lead over the best other runtime. */
function metricBlock(model, m, hw) {
  const run = model.runs[m.streams];
  const ids = Object.keys(run);
  const values = ids.map((id) => (run[id].aborted || ((run[id].stalled || run[id].timeout) && m.key !== "memory") ? null : run[id][m.key]));
  const max = m.scale ?? Math.max(...values.filter((v) => v != null));
  const self = run.vf[m.key];
  const others = ids.filter((id) => !isSelf(id) && !run[id].aborted && !run[id].stalled && !run[id].timeout && run[id][m.key] != null).map((id) => run[id][m.key]);
  const anyStopped = ids.some((id) => !isSelf(id) && (run[id].aborted || run[id].stalled || run[id].timeout));
  const anyRivalFinished = ids.some((id) => !isSelf(id) && !run[id].aborted && !run[id].stalled && !run[id].timeout);
  const best = others.length ? (m.lowerWins ? Math.min(...others) : Math.max(...others)) : null;
  const lead = self != null && best != null ? leadTag(self, best, m.lowerWins) : self != null && anyStopped && !anyRivalFinished ? `<span class="lead-tag">Others stopped</span>` : "";

  const rows = ids
    .map((id) => {
      const r = run[id];
      const name = esc(seriesLabel(model, id));
      const selfCls = isSelf(id) ? " is-self" : "";
      if (r.aborted) {
        const bar = m.key === "memory" ? svgBar(pct(r.memory ?? hw.abortGiB, max), "bar-fill bar-stopped") : svgBar("0%", "bar-fill");
        const val = m.key === "memory" ? (r.memory != null ? num(r.memory) : `&gt;${hw.abortGiB}`) : "Stopped";
        return `<div class="bar-row is-stopped"><span class="bar-name">${name}</span>${bar}<span class="bar-value">${val}</span></div>`;
      }
      if (r.stalled) {
        const bar = m.key === "memory" && r.memory != null ? svgBar(pct(r.memory, max), "bar-fill bar-stopped") : svgBar("0%", "bar-fill");
        const val = m.key === "memory" && r.memory != null ? num(r.memory) : "Stalled";
        return `<div class="bar-row is-stopped"><span class="bar-name">${name}</span>${bar}<span class="bar-value">${val}</span></div>`;
      }
      if (r.timeout) {
        const bar = m.key === "memory" && r.memory != null ? svgBar(pct(r.memory, max), "bar-fill bar-stopped") : svgBar("0%", "bar-fill");
        const val = m.key === "memory" && r.memory != null ? num(r.memory) : esc(timeoutText(r.timeout));
        return `<div class="bar-row is-stopped"><span class="bar-name">${name}</span>${bar}<span class="bar-value">${val}</span></div>`;
      }
      const v = r[m.key];
      return `<div class="bar-row${selfCls}"><span class="bar-name">${name}</span>${svgBar(pct(v, max), "bar-fill")}<span class="bar-value">${num(v)}</span></div>`;
    })
    .join("");

  const notes = [m.lowerWins && "Lower is better", m.scale && `Bar scale: ${hw.memoryGiB} GB unified memory`].filter(Boolean);
  const scaleNote = notes.length ? `<span class="metric-scale">${notes.join(". ")}</span>` : "";
  return `<figure class="metric">
  <figcaption class="metric-head"><span class="metric-title">${esc(m.title)}<span class="metric-unit">${esc(m.unit)}</span></span><span class="metric-sub">${esc(m.sub)}</span>${lead}</figcaption>
  <div class="bars">${rows}</div>${scaleNote}
</figure>`;
}

const stoppedNote = (model, hw) =>
  Object.values(model.runs).some((run) => Object.values(run).some((r) => r.aborted))
    ? `<p class="panel-note"><span class="note-swatch" aria-hidden="true"></span>Stopped: the runtime passed ${hw.abortGiB} GiB of memory and was halted before it could finish.</p>`
    : "";

/**
 * Hardware switcher plus per-machine model tabs and panels. First machine and its first model are
 * open without script. Any model with `scaling` renders interactive charts; the rest get bars.
 */
export function benchmarks() {
  const hwButtons = machines
    .map(
      (hw, hi) =>
        `<button type="button" role="radio" class="hw-btn" data-hw="${esc(hw.id)}" aria-checked="${hi === 0}"${hi ? ` tabindex="-1"` : ""}><span class="hw-chip">${esc(hw.chip)}</span><span class="hw-spec">${esc(hw.spec)}</span></button>`,
    )
    .join("");

  const hwPanels = machines
    .map((hw, hi) => {
      const tabs = hw.models
        .map(
          (m, i) =>
            `<button type="button" role="tab" class="tab" id="${domId(hw, m, "tab", hi)}" aria-controls="${domId(hw, m, "panel", hi)}" aria-selected="${i === 0}"${i ? ` tabindex="-1"` : ""}><span class="tab-name">${esc(m.name)}</span><span class="tab-ctx">${esc(m.context)}</span></button>`,
        )
        .join("");
      const panels = hw.models
        .map((m, i) => {
          const ver = modelVersionSpan(m);
          const verBadge = ver ? `<span class="panel-ver">Vesperforge ${esc(ver)}</span>` : "";
          return `<div class="bench-panel" role="tabpanel" id="${domId(hw, m, "panel", hi)}" aria-labelledby="${domId(hw, m, "tab", hi)}" tabindex="0"${i ? " hidden" : ""}>
  <div class="panel-head"><div class="panel-head-main"><h3 class="panel-title">${esc(m.name)}</h3>${verBadge}${panelCheckpoints(m)}</div><p class="panel-ctx">${esc(m.contextNote)}</p></div>
  ${m.scaling ? scalePanel(m, hw) : `<div class="metrics">${metricsFor(m, hw).filter((x) => m.runs[x.streams]).map((x) => metricBlock(m, x, hw)).join("")}</div>${m.note ? `<p class="panel-note">${esc(m.note)}</p>` : ""}${stoppedNote(m, hw)}`}
</div>`;
        })
        .join("");
      return `<div class="hw-panel" data-hw-panel="${esc(hw.id)}" data-tabs${hi ? " hidden" : ""}><div class="tabs" role="tablist" aria-label="${esc(hw.chip)} models">${tabs}</div>${panels}</div>`;
    })
    .join("");

  return `<div class="hw-bar"><div role="radiogroup" aria-label="Hardware" class="hw-switch" data-hw-switch>${hwButtons}</div></div>${hwPanels}`;
}

const cell = (v) => (v == null ? `<td class="na">n/a</td>` : `<td>${num(v)}</td>`);

/** Every measurement across all machines in one table, prefill included. */
export function fullTable() {
  const sections = machines
    .map((hw) => {
      const rows = hw.models
        .flatMap((m) =>
          Object.entries(m.runs).flatMap(([streams, run]) => {
            const ids = Object.keys(run);
            const checkpoints = new Set(ids.map((id) => seriesCheckpoint(m, id)));
            const shared = checkpoints.size === 1 ? checkpointSpan(checkpoints.values().next().value) : "";
            const ctxLabel = m.contextByStream?.[streams] ?? m.context;
            const unit = m.image ? (streams === "1" ? "1 image" : `${streams}-image queue`) : streams === "1" ? "1 session" : `${streams} sessions`;
            return ids.map((id, i) => {
              const r = run[id];
              const first = i === 0 ? ` class="group-start"` : "";
              const label = i === 0 ? `<th scope="rowgroup" rowspan="${ids.length}">${esc(m.name)}<span class="t-sub">${esc(ctxLabel)}, ${unit}</span>${shared}</th>` : "";
              const rowStop = r.ctx ?? r.res;
              const whoLabel = seriesLabel(m, id, rowStop && rowStop !== ctxLabel ? rowStop : null);
              const ver = pointVersion(m, id, r);
              const verTag = ver ? ` <span class="t-ver">v${esc(ver)}</span>` : "";
              const checkpoint = shared ? "" : checkpointSpan(seriesCheckpoint(m, id));
              const who = `<td class="t-engine${isSelf(id) ? " is-self" : ""}">${esc(whoLabel)}${verTag}${checkpoint}</td>`;
              if (r.aborted) {
                const msg = r.memory != null ? `Stopped at ${num(r.memory)} GiB` : `Stopped above ${hw.abortGiB} GiB`;
                return `<tr${first}>${label}${who}<td class="na" colspan="3">${msg}</td></tr>`;
              }
              if (r.stalled) return `<tr${first}>${label}${who}<td class="na" colspan="2">Stalled (0% GPU)</td>${cell(r.memory)}</tr>`;
              if (r.timeout) return `<tr${first}>${label}${who}<td class="na" colspan="2">${esc(timeoutText(r.timeout))}</td>${cell(r.memory)}</tr>`;
              const speed = m.image ? `<td class="na">n/a</td>${cell(r.seconds)}` : `${cell(r.prefill)}${cell(r.decode)}`;
              return `<tr${first}>${label}${who}${speed}${cell(r.memory)}</tr>`;
            });
          }),
        )
        .join("");
      return `<tbody>
    <tr class="hw-row"><th scope="colgroup" colspan="5">${esc(hw.name)}, ${esc(hw.chip)}, ${hw.memoryGiB} GB</th></tr>
    ${rows}
  </tbody>`;
    })
    .join("");
  return `<div class="table-scroll">
  <table class="full-table">
    <thead><tr><th scope="col">Model</th><th scope="col">Runtime</th><th scope="col">Prefill<span class="t-sub">tok/s</span></th><th scope="col">Generation<span class="t-sub">tok/s, or s per image</span></th><th scope="col">Peak memory<span class="t-sub">GiB</span></th></tr></thead>
    ${sections}
  </table>
</div>`;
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

/** Four sessions at 1M tokens on one Mac: where Vesperforge settles and where the others settle or stop. */
export function memoryMap() {
  const m = modelById("qwen4");
  const total = machine.memoryGiB;
  const ticks = [0, 64, 128, 192, 256]
    .map((t) => `<span class="map-tick" data-at="${t}">${t}</span>`)
    .join("");
  const four = m.runs[4];
  const rows = [
    `<div class="map-row is-self"><span class="map-name">${esc(engines.vf.name)}</span>${svgBar(pct(four.vf.memory, total), "bar-fill")}<span class="map-value">${num(four.vf.memory)} GiB</span></div>`,
    `<div class="map-row"><span class="map-name">${esc(engines.omlx_spec.name)}</span>${svgBar(pct(four.omlx_spec.memory, total), "bar-fill")}<span class="map-value">${num(four.omlx_spec.memory)} GiB</span></div>`,
    `<div class="map-row is-stopped"><span class="map-name">${esc(engines.omlx.name)}</span>${svgBar(pct(abortGiB, total), "bar-fill bar-stopped")}<span class="map-value">Stopped above ${abortGiB} GiB</span></div>`,
  ].join("\n  ");
  return `<div class="map-rows">
  ${rows}
</div>
<div class="map-axis" aria-hidden="true"><span class="map-axis-spacer"></span><span class="map-ticks">${ticks}</span><span class="map-axis-spacer map-axis-end"></span></div>
<p class="map-caption">${esc(m.name)}, four sessions of 1M tokens each, on a ${total} GB ${esc(machine.name)}.</p>`;
}

/** The model list: what runs, what it takes, and where it was measured. */
export function modelList() {
  const rows = [
    ...models.map((m) => ({
      name: m.name,
      kind: m.kind,
      inputs: m.inputs,
      weights: m.weights,
      context: m.image ? m.context : `${m.context} tokens`,
    })),
    ...catalogExtras,
  ]
    .map(
      (m) =>
        `<li class="model-row"><span class="model-name">${esc(m.name)}</span><span class="model-kind">${esc(m.kind)}</span><span class="model-inputs">${esc(m.inputs)}</span><span class="model-weights">${esc(m.weights)}</span><span class="model-ctx">${esc(m.context)}</span></li>`,
    )
    .join("");
  return `<div class="model-row model-row-head" aria-hidden="true"><span>Model</span><span>Kind</span><span>Inputs</span><span>Weights</span><span>Tested at</span></div><ul class="model-list" aria-label="Supported models">${rows}</ul>`;
}

/** The model names, for the strip under the hero. */
export function modelStrip() {
  return [
    ...models.map((m) => m.name),
    ...catalogExtras.flatMap((m) => m.stripNames ?? [m.name]),
  ]
    .map((n) => `<li>${esc(n)}</li>`)
    .join("");
}

/** How the numbers were taken, under the panels. */
export function benchNote() {
  const hosts = machines.map((hw) => `${hw.name} ${hw.chip.replace("Apple ", "")} (${hw.memoryGiB} GB)`).join(", ");
  const versions = Object.values(engines)
    .filter((engine) => !engine.self && engine.version)
    .map(({ name, family, version }) => `${family ?? name} ${version}`);
  const compared = [...new Set(versions)].join(", ");
  return `<p>${esc(hosts)}.</p>
<p>Vesperforge ran offline with default flags and 0.0 MiB host swap growth. Each result shows its release version.</p>
<p>${esc(compared)}. <a href="https://github.com/darkskygit/Vesperforge/blob/main/docs/benchmarks.md" class="text-link">Methodology</a></p>
<details class="bench-details">
  <summary>Metric definitions</summary>
  <dl>
    <div><dt>Union generation</dt><dd>Generated tokens, excluding each stream's first token, divided by the union of active decode intervals.</dd></div>
    <div><dt>Steady decode</dt><dd>Throughput during active decode steps.</dd></div>
    <div><dt>Batch E2E</dt><dd>Wall time from admission to the last token.</dd></div>
    <div><dt>TTFT</dt><dd>Earliest and latest time to first token. Missing values use a dash in charts and n/a in the table.</dd></div>
    <div><dt>Peak memory</dt><dd>Peak process physical footprint.</dd></div>
    <div><dt>Image generation</dt><dd>Seconds per image.</dd></div>
  </dl>
  <p>Right-aligned offline batches wait within a bounded window to share full-width decode steps, which can increase the first stream's TTFT. Continuous-batch HTTP servers start decoding ready streams while others still prefill. That overlap can lower union generation speed.</p>
  <p>Other baselines include stable-diffusion.cpp (baf0da07+), ComfyUI and an upstream SGLang-MLX build. inferd exact uses a BF16 KV cache and inferd fast uses an 8-bit KV cache. llama.cpp ran on Metal.</p>
  <p>Vesperforge uses Apple MLX and adapts select Metal kernels from oMLX.</p>
</details>`;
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

export function ogAltMeta() {
  const r = ogReadouts();
  const alt = `The Vesperforge mark and name on anodized silver, above measured figures: ${r.prefill} tok/s ${r.context} prefill, ${r.fourDecode} tok/s across four ${r.context} sessions, and up to ${r.maxSpeedup} faster decode than oMLX.`;
  return `<meta property="og:image:alt" content="${esc(alt)}" />\n    <meta name="twitter:image:alt" content="${esc(alt)}" />`;
}

export const blocks = { "brand-mark": () => brandMark(), "brand-mark-sm": () => brandMark("brand-mark brand-mark-sm"), "bench-note": benchNote, benchmarks, "full-table": fullTable, "hero-readout": heroReadout, "memory-map": memoryMap, models: modelList, "model-strip": modelStrip, "og-alt-meta": ogAltMeta };
