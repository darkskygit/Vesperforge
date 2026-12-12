import { Fragment } from "react";
import { machines } from "../data/index.js";
import { num } from "../format.js";
import { abortLabel, isFinished, isSelf, pointCheckpoint, pointVersion, seriesLabel, timeoutText } from "../scaling.js";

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

export function ResultRows({ model, streams, run, guard }) {
  const rows = Object.entries(run).map(([id, result]) => ({ id, result, checkpoint: pointCheckpoint(model, id, result) }));
  const checkpoints = new Set(rows.filter(({ result }) => isFinished(result)).map(({ checkpoint }) => checkpoint));
  const sharedCheckpoint = checkpoints.size === 1 ? checkpoints.values().next().value : undefined;
  const context = model.contextByStream?.[streams] ?? model.context;
  const unit = model.image
    ? (streams === "1" ? "1 image" : `${streams}-image queue`)
    : (streams === "1" ? "1 session" : `${streams} sessions`);
  return rows.map(({ id, result, checkpoint }, index) => {
    const stop = result.ctx ?? result.res;
    const label = seriesLabel(model, id, stop && stop !== context ? stop : null);
    const vfVersion = pointVersion(model, id, result);
    const version = vfVersion ? `v${vfVersion}` : result.runtimeVersion;
    return (
      <tr key={id} className={index === 0 ? "group-start" : undefined}>
        {index === 0 && (
          <th scope="rowgroup" rowSpan={rows.length}>
            {model.name}<span className="t-sub">{`${context}, ${unit}`}</span>
            {sharedCheckpoint && <span className="t-ckpt">{sharedCheckpoint}</span>}
          </th>
        )}
        <td className={isSelf(id) ? "t-engine is-self" : "t-engine"}>
          {version ? `${label} ` : label}{version && <span className="t-ver">{version}</span>}
          {checkpoints.size !== 1 && checkpoint && <span className="t-ckpt">{checkpoint}</span>}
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
