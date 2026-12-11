import { abortGiB, catalogExtras, engines, hero, machine, models } from "../data/index.js";
import { gain, num } from "../format.js";
import { Bar } from "./Bar.jsx";

export function HeroReadout() {
  const model = models.find(({ id }) => id === hero.model);
  const one = model.runs[1];
  const four = model.runs[4];
  const max = Math.max(one.vf.decode, one.omlx.decode);
  return (
    <>
      <div className="readout-head"><span className="readout-model">{model.name}</span><span className="chip">{`${model.context} context`}</span></div>
      <div className="readout-figure">
        <span className="readout-label">Generation speed, one session</span>
        <span className="readout-big"><span className="readout-num">{num(one.vf.decode)}</span><span className="readout-unit">tok/s</span></span>
      </div>
      <div className="bars readout-bars">
        <div className="bar-row is-self"><span className="bar-name">Vesperforge</span><Bar value={one.vf.decode} max={max} /><span className="bar-value">{num(one.vf.decode)}</span></div>
        <div className="bar-row"><span className="bar-name">oMLX</span><Bar value={one.omlx.decode} max={max} /><span className="bar-value">{num(one.omlx.decode)}</span></div>
      </div>
      <dl className="readout-stats">
        <div><dt>Faster</dt><dd>{gain(one.vf.decode, one.omlx.decode)}</dd></div>
        <div><dt>Peak memory</dt><dd>{num(one.vf.memory)}<span className="dd-unit">GiB</span></dd></div>
        <div><dt>Four sessions</dt><dd>{num(four.vf.decode)}<span className="dd-unit">tok/s</span></dd></div>
      </dl>
      <p className="readout-foot"><span>{`${machine.name}, ${machine.chip}, ${machine.memoryGiB} GB`}</span><a href="#benchmarks" className="text-link">All results</a></p>
    </>
  );
}

export function MemoryMap() {
  const model = models.find(({ id }) => id === "qwen4");
  const total = machine.memoryGiB;
  const four = model.runs[4];
  return (
    <>
      <div className="map-rows">
        <div className="map-row is-self"><span className="map-name">{engines.vf.name}</span><Bar value={four.vf.memory} max={total} /><span className="map-value">{`${num(four.vf.memory)} GiB`}</span></div>
        <div className="map-row"><span className="map-name">{engines.omlx_spec.name}</span><Bar value={four.omlx_spec.memory} max={total} /><span className="map-value">{`${num(four.omlx_spec.memory)} GiB`}</span></div>
        <div className="map-row is-stopped"><span className="map-name">{engines.omlx.name}</span><Bar value={abortGiB} max={total} stopped /><span className="map-value">{`Stopped above ${abortGiB} GiB`}</span></div>
      </div>
      <div className="map-axis" aria-hidden="true">
        <span className="map-axis-spacer"></span>
        <span className="map-ticks">{[0, 64, 128, 192, 256].map((tick) => <span key={tick} className="map-tick" data-at={tick}>{tick}</span>)}</span>
        <span className="map-axis-spacer map-axis-end"></span>
      </div>
      <p className="map-caption">{`${model.name}, four sessions of 1M tokens each, on a ${total} GB ${machine.name}.`}</p>
    </>
  );
}

export function ModelList() {
  const rows = [...models.map((model) => ({
    ...model,
    context: model.image ? model.context : `${model.context} tokens`,
  })), ...catalogExtras];
  return (
    <>
      <div className="model-row model-row-head" aria-hidden="true"><span>Model</span><span>Kind</span><span>Inputs</span><span>Weights</span><span>Tested at</span></div>
      <ul className="model-list" aria-label="Supported models">
        {rows.map(({ name, kind, inputs, weights, context }) => (
          <li className="model-row" key={name}>
            <span className="model-name">{name}</span><span className="model-kind">{kind}</span><span className="model-inputs">{inputs}</span><span className="model-weights">{weights}</span><span className="model-ctx">{context}</span>
          </li>
        ))}
      </ul>
    </>
  );
}

export function ModelStrip() {
  const names = [...models.map(({ name }) => name), ...catalogExtras.flatMap(({ name, stripNames }) => stripNames ?? [name])];
  return <ul className="strip-list">{names.map((name) => <li key={name}>{name}</li>)}</ul>;
}
