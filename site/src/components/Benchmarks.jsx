import { memo, useState } from "react";
import { engines, machines } from "../data/index.js";
import { num } from "../format.js";
import { abortLabel, chartStreams, checkpointDisplay, isSelf, modelVersionSpan, pointCheckpoint, seriesLabel, timeoutText } from "../scaling.js";
import { Bar, LeadTag } from "./Bar.jsx";
import { ChoiceButton } from "./ChoiceButton.jsx";
import { ScalePanel } from "./ScalingChart.jsx";

const domId = (hw, model, kind, primary) => primary ? `${kind}-${model.id}` : `${kind}-${hw.id}-${model.id}`;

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

const stopped = (reading) => reading.aborted || reading.stalled || reading.timeout;

function BarRow({ model, id, metric, hw, max, reading, checkpoint }) {
  const memory = metric.key === "memory";
  const halted = stopped(reading);
  let value = reading[metric.key];
  let label;
  if (halted) {
    value = memory ? reading.memory ?? (reading.aborted && !abortLabel(reading) ? hw.abortGiB : null) : null;
    if (value != null) label = reading.memory == null ? `>${hw.abortGiB}` : num(value);
    else label = reading.aborted ? abortLabel(reading) ?? "Stopped" : (reading.stalled ? "Stalled" : timeoutText(reading.timeout));
  } else {
    label = num(value);
  }
  const rowClass = halted ? "bar-row is-stopped" : (isSelf(id) ? "bar-row is-self" : "bar-row");
  return (
    <div className={rowClass}>
      <span className="bar-name">{seriesLabel(model, id)}{checkpoint && <span className="bar-ckpt">{checkpoint}</span>}</span>
      <Bar value={value} max={max} stopped={Boolean(halted && value != null)} />
      <span className="bar-value">{label}</span>
    </div>
  );
}

function Metric({ model, metric, hw, checkpointSeries }) {
  const run = model.runs[metric.streams];
  const entries = Object.entries(run);
  const values = entries.map(([, p]) => p.aborted || (stopped(p) && metric.key !== "memory") ? null : p[metric.key]);
  const max = metric.scale ?? Math.max(...values.filter((value) => value != null));
  const value = run.vf[metric.key];
  const rivals = entries.filter(([id]) => !isSelf(id)).map(([, p]) => p);
  const finished = rivals.filter((p) => !stopped(p));
  const comparisons = finished.map((p) => p[metric.key]).filter((n) => n != null);
  const best = metric.lowerWins ? Math.min(...comparisons) : Math.max(...comparisons);
  const notes = [metric.lowerWins && "Lower is better", metric.scale && `Bar scale: ${hw.memoryGiB} GB unified memory`].filter(Boolean);
  return (
    <figure className="metric">
      <figcaption className="metric-head">
        <span className="metric-title">{metric.title}<span className="metric-unit">{metric.unit}</span></span>
        <span className="metric-sub">{metric.sub}</span>
        {value != null && comparisons.length > 0 && <LeadTag value={value} rival={best} lowerWins={metric.lowerWins} />}
        {value != null && !finished.length && rivals.length > 0 && <span className="lead-tag">Others stopped</span>}
      </figcaption>
      <div className="bars">{entries.map(([id, reading]) => (
        <BarRow key={id} model={model} id={id} metric={metric} hw={hw} max={max} reading={reading}
          checkpoint={checkpointSeries?.has(id) ? pointCheckpoint(model, id, reading) : undefined} />
      ))}</div>
      {notes.length > 0 && <span className="metric-scale">{notes.join(". ")}</span>}
    </figure>
  );
}

function BarMetrics({ model, hw, checkpointSeries }) {
  const metrics = metricsFor(model, hw).filter(({ streams }) => model.runs[streams]);
  const hitMemoryGuard = Object.values(model.runs).some((run) => Object.values(run).some((result) =>
    result.aborted && !abortLabel(result)));
  return (
    <>
      <div className="metrics">
        {metrics.map((metric) => (
          <Metric key={`${metric.key}-${metric.streams}`} model={model} metric={metric} hw={hw}
            checkpointSeries={metric.key === metrics[0].key ? checkpointSeries : undefined} />
        ))}
      </div>
      {model.note && <p className="panel-note">{model.note}</p>}
      {hitMemoryGuard && <p className="panel-note"><span className="note-swatch" aria-hidden="true"></span>{`Stopped: the runtime passed ${hw.abortGiB} GiB of memory and was halted before it could finish.`}</p>}
    </>
  );
}

export const ModelPanel = memo(function ModelPanel({ model, hw, primary, hidden }) {
  const version = modelVersionSpan(model);
  const { labels, mixed, showSeries } = checkpointDisplay(model);
  return (
    <div className="bench-panel" role="tabpanel" id={domId(hw, model, "panel", primary)}
      aria-labelledby={domId(hw, model, "tab", primary)} tabIndex={0} hidden={hidden}>
      <div className="panel-head">
        <div className="panel-head-main">
          <h3 className="panel-title">{model.name}</h3>
          {version && <span className="panel-ver">{`Vesperforge ${version}`}</span>}
          {[...labels].map(([checkpoint, ids]) => (
            <span key={checkpoint} className="panel-ckpt">
              {showSeries
                ? <><span>{ids.map((id) => seriesLabel(model, id)).join(", ")}</span>{" "}<span>{checkpoint}</span></>
                : checkpoint}
            </span>
          ))}
        </div>
        <p className="panel-ctx">{model.contextNote}</p>
      </div>
      {chartStreams(model.scaling).length > 0
        ? <ScalePanel model={model} hw={hw} checkpointSeries={mixed} />
        : <BarMetrics model={model} hw={hw} checkpointSeries={mixed} />}
    </div>
  );
});

const HardwarePanel = memo(function HardwarePanel({ hw, primary, hidden }) {
  const [modelIndex, setModelIndex] = useState(0);
  return (
    <div className="hw-panel" data-hw-panel={hw.id} data-tabs="" hidden={hidden}>
      <div className="tabs" role="tablist" aria-label={`${hw.chip} models`}>
        {hw.models.map((model, index) => (
          <ChoiceButton key={model.id} role="tab" className="tab" id={domId(hw, model, "tab", primary)}
            aria-controls={domId(hw, model, "panel", primary)} index={index} count={hw.models.length} selected={modelIndex} onSelect={setModelIndex}>
            <span className="tab-name">{model.name}</span><span className="tab-ctx">{model.context}</span>
          </ChoiceButton>
        ))}
      </div>
      {hw.models.map((model, index) => <ModelPanel key={model.id} model={model} hw={hw} primary={primary} hidden={modelIndex !== index} />)}
    </div>
  );
});

export function Benchmarks() {
  const [machineIndex, setMachineIndex] = useState(0);
  return (
    <div className="panel bench">
      <div className="hw-bar">
        <div role="radiogroup" aria-label="Hardware" className="hw-switch" data-hw-switch="">
          {machines.map((hw, index) => (
            <ChoiceButton key={hw.id} className="hw-btn" data-hw={hw.id} index={index} count={machines.length} selected={machineIndex} onSelect={setMachineIndex}>
              <span className="hw-chip">{hw.chip}</span><span className="hw-spec">{hw.spec}</span>
            </ChoiceButton>
          ))}
        </div>
      </div>
      {machines.map((hw, index) => <HardwarePanel key={hw.id} hw={hw} primary={index === 0} hidden={machineIndex !== index} />)}
    </div>
  );
}

export function BenchNote() {
  const hosts = machines.map((hw) => `${hw.name} ${hw.chip.replace("Apple ", "")} (${hw.memoryGiB} GB)`).join(", ");
  const versions = Object.values(engines)
    .filter((engine) => !engine.self && engine.version)
    .map(({ name, family, version }) => `${family ?? name} ${version}`);
  return (
    <>
      <p>{`${hosts}.`}</p>
      <p>Vesperforge ran offline with default flags and 0.0 MiB host swap growth. Each result shows its release version.</p>
      <p>{`${[...new Set(versions)].join(", ")}. `}<a href="https://github.com/darkskygit/Vesperforge/blob/main/docs/benchmarks.md" className="text-link">Methodology</a></p>
      <details className="bench-details">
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
      </details>
    </>
  );
}
