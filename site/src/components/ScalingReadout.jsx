import { engines } from "../data/index.js";
import { num } from "../format.js";
import { abortLabel, defaultHardware, formatMetricCell, isFinished, isSelf, metricOf, metricsForScaling, pointCheckpoint, pointVersion, seriesIds, seriesLabel, streamTitle, timeoutText, toneClass } from "../scaling.js";
import { LeadTag } from "./Bar.jsx";

function ReadoutFigure({ tone, variant, name, text, unit = "", status }) {
  return (
    <span className={`scale-fig${variant ? ` ${variant}` : ""}${status ? ` ${status}` : ""}`}>
      <span className="scale-fig-name"><span className={`fig-swatch ${tone}`} aria-hidden="true"></span>{name}</span>
      <span className="scale-fig-num">{text}</span><span className="scale-fig-unit">{unit}</span>
    </span>
  );
}

function RivalFigure({ id, point, metric, hw, model }) {
  const kind = { tone: toneClass(id), variant: isSelf(id) ? "is-self-alt" : "", name: seriesLabel(model, id) };
  if (!point) return <ReadoutFigure {...kind} text="—" status="is-untested" />;
  if (point.aborted) {
    const label = abortLabel(point);
    const hasMemory = point.memory != null || !label;
    const memory = point.memory == null ? `>${hw.abortGiB}` : `${num(point.memory)} stopped`;
    const showMemory = metric.key === "memory" && hasMemory;
    return <ReadoutFigure {...kind} text={showMemory ? memory : label ?? "Stopped"} unit={showMemory ? metric.unit : ""} status="is-stopped" />;
  }
  if (point.stalled || point.timeout) {
    const hasMemory = metric.key === "memory" && point.memory != null;
    const status = point.stalled ? "stalled" : "timeout";
    const text = hasMemory ? `${num(point.memory)} ${status}` : (point.stalled ? "Stalled" : timeoutText(point.timeout));
    return <ReadoutFigure {...kind} text={text} unit={hasMemory ? metric.unit : ""} status="is-stopped" />;
  }
  const cell = formatMetricCell(point, metric);
  return <ReadoutFigure {...kind} {...cell} status={cell.missing ? "is-untested" : undefined} />;
}

function ReadoutLead({ metric, primary, rivals }) {
  const value = primary[metric.key];
  if (value == null) return null;
  const finished = rivals.filter(isFinished);
  const values = finished.map((point) => point[metric.key]).filter((value) => typeof value === "number");
  if (values.length) {
    const best = metric.lowerWins ? Math.min(...values) : Math.max(...values);
    return <LeadTag value={value} rival={best} lowerWins={metric.lowerWins} />;
  }
  if (finished.length || !rivals.some(Boolean)) return null;
  const stalled = rivals.every((point) => !point?.aborted && !point?.timeout);
  const timedOut = rivals.every((point) => !point?.aborted && !point?.stalled);
  return <span className="lead-tag">{stalled ? "Other stalled" : timedOut ? "Others timed out" : "Others stopped"}</span>;
}

function OtherReadings({ model, metric, primary, points, secondarySelf, index }) {
  const version = pointVersion(model, "vf", primary);
  const alternatives = secondarySelf.flatMap((id) => {
    const point = points[id]?.[index];
    const other = isFinished(point) && pointVersion(model, id, point);
    return other && other !== version ? [{ id, label: model.seriesFormat?.[id] ?? engines[id]?.name ?? id, version: other }] : [];
  });
  return (
    <>
      {metricsForScaling(model).filter(({ key }) => key !== metric.key).map((other) => {
        const { text, unit } = formatMetricCell(primary, other);
        return <span key={other.key} className="scale-also-item"><span className="scale-also-label">{other.short}</span><span className="scale-also-num">{text}</span><span className="scale-also-unit">{unit}</span></span>;
      })}
      {version && (
        <span className="scale-also-item">
          <span className="scale-also-label">{alternatives.length ? model.seriesFormat?.vf ?? "Vesperforge" : "Version"}</span>
          <span className="scale-also-num">{`v${version}`}</span>
        </span>
      )}
      {version && alternatives.map((alt) => (
        <span key={alt.id} className="scale-also-item"><span className="scale-also-label">{alt.label}</span><span className="scale-also-num">{`v${alt.version}`}</span></span>
      ))}
    </>
  );
}

function SelectedCheckpoints({ model, checkpointSeries, points, index }) {
  const groups = new Map();
  for (const id of checkpointSeries) {
    const checkpoint = pointCheckpoint(model, id, points[id]?.[index]);
    if (!checkpoint) continue;
    if (!groups.has(checkpoint)) groups.set(checkpoint, []);
    groups.get(checkpoint).push(seriesLabel(model, id));
  }
  return [...groups].map(([checkpoint, labels]) => (
    <span key={checkpoint} className="scale-checkpoint">
      <span>{labels.join(", ")}</span>{" "}<span className="scale-also-num">{checkpoint}</span>
    </span>
  ));
}

export function ScalingReadout({ model, streams, metricKey, index, hw = defaultHardware(), checkpointSeries }) {
  const metric = metricOf(model, metricKey);
  const stop = model.scaling.stops[index];
  const points = model.scaling[streams];
  const ids = seriesIds(model.scaling);
  const secondarySelf = ids.filter((id) => id !== "vf" && isSelf(id));
  const rivals = ids.filter((id) => !isSelf(id));
  const primary = points.vf?.[index];
  const finished = isFinished(primary);
  const reading = finished ? formatMetricCell(primary, metric) : { text: "—", missing: true };
  const wide = ids.length >= 5 || Boolean(model.seriesFormat);
  return (
    <>
      <span className="scale-head">
        <span className="scale-head-main"><span className="scale-title">{streamTitle(model, streams)}</span>{metric.lowerWins && <span className="scale-dir">Lower is better</span>}</span>
        {finished
          ? <ReadoutLead metric={metric} primary={primary} rivals={rivals.map((id) => points[id]?.[index])} />
          : <span className="lead-tag is-behind">{`Not run at ${stop}`}</span>}
      </span>
      <span className={wide ? "scale-figures is-wide" : "scale-figures"}>
        <ReadoutFigure variant="is-self" tone="is-self" name={seriesLabel(model, "vf")} {...reading} status={reading.missing ? "is-untested" : undefined} />
        {[...secondarySelf, ...rivals].map((id) => <RivalFigure key={id} id={id} point={points[id]?.[index]} metric={metric} hw={hw} model={model} />)}
      </span>
      <span className="scale-also">
        <span className="scale-also-at">{`At ${stop}`}</span>
        {finished
          ? <OtherReadings model={model} metric={metric} primary={primary} points={points} secondarySelf={secondarySelf} index={index} />
          : <span className="scale-also-item">{model.image ? "Measured on single image only" : "Measured on single session only"}</span>}
        {checkpointSeries?.size > 0 && <SelectedCheckpoints model={model} checkpointSeries={checkpointSeries} points={points} index={index} />}
      </span>
    </>
  );
}
