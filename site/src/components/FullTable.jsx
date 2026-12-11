import { Fragment } from "react";
import { machines } from "../data/index.js";
import { num } from "../format.js";
import { abortLabel, isSelf, pointVersion, seriesCheckpoint, seriesLabel, timeoutText } from "../scaling.js";

function Cell({ value }) {
  return value == null ? <td className="na">n/a</td> : <td>{num(value)}</td>;
}

function ResultCells({ model, result, guard }) {
  if (result.aborted) {
    const label = abortLabel(result);
    const message = result.memory == null ? label ?? `Stopped above ${guard} GiB`
      : `${label ?? "Stopped"} at ${num(result.memory)} GiB`;
    return <td className="na" colSpan="3">{message}</td>;
  }
  if (result.stalled || result.timeout) {
    return <><td className="na" colSpan="2">{result.stalled ? "Stalled (0% GPU)" : timeoutText(result.timeout)}</td><Cell value={result.memory} /></>;
  }
  return (
    <>
      <Cell value={model.image ? null : result.prefill} />
      <Cell value={model.image ? result.seconds : result.decode} />
      <Cell value={result.memory} />
    </>
  );
}

function ResultRows({ model, streams, run, guard }) {
  const ids = Object.keys(run);
  const checkpoints = new Set(ids.map((id) => seriesCheckpoint(model, id)));
  const sharedCheckpoint = checkpoints.size === 1 ? checkpoints.values().next().value : undefined;
  const context = model.contextByStream?.[streams] ?? model.context;
  const unit = model.image
    ? (streams === "1" ? "1 image" : `${streams}-image queue`)
    : (streams === "1" ? "1 session" : `${streams} sessions`);
  return ids.map((id, index) => {
    const result = run[id];
    const stop = result.ctx ?? result.res;
    const label = seriesLabel(model, id, stop && stop !== context ? stop : null);
    const version = pointVersion(model, id, result);
    return (
      <tr key={id} className={index === 0 ? "group-start" : undefined}>
        {index === 0 && (
          <th scope="rowgroup" rowSpan={ids.length}>
            {model.name}<span className="t-sub">{`${context}, ${unit}`}</span>
            {checkpoints.size === 1 && <span className="t-ckpt">{sharedCheckpoint}</span>}
          </th>
        )}
        <td className={isSelf(id) ? "t-engine is-self" : "t-engine"}>
          {version ? `${label} ` : label}{version && <span className="t-ver">{`v${version}`}</span>}
          {checkpoints.size !== 1 && <span className="t-ckpt">{seriesCheckpoint(model, id)}</span>}
        </td>
        <ResultCells model={model} result={result} guard={guard} />
      </tr>
    );
  });
}

export function FullTable() {
  return (
    <div className="table-scroll">
      <table className="full-table">
        <thead><tr><th scope="col">Model</th><th scope="col">Runtime</th><th scope="col">Prefill<span className="t-sub">tok/s</span></th><th scope="col">Generation<span className="t-sub">tok/s, or s per image</span></th><th scope="col">Peak memory<span className="t-sub">GiB</span></th></tr></thead>
        {machines.map((hw) => (
          <tbody key={hw.id}>
            <tr className="hw-row"><th scope="colgroup" colSpan="5">{`${hw.name}, ${hw.chip}, ${hw.memoryGiB} GB`}</th></tr>
            {hw.models.map((model) => (
              <Fragment key={model.id}>
                {Object.entries(model.runs).map(([streams, run]) => <ResultRows key={streams} model={model} streams={streams} run={run} guard={hw.abortGiB} />)}
              </Fragment>
            ))}
          </tbody>
        ))}
      </table>
    </div>
  );
}
