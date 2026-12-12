import { Fragment, memo, useMemo, useState } from "react";
import {
  TICKS, VB, allRivalsStoppedAt, chartLayers, chartStreams, checkpointRanges, defaultAt, defaultHardware, dots, firstAbort,
  firstStop, isSelf, metricsForScaling, r1, seriesIds, seriesLabel, seriesVersionSpan, shortStop,
  stopAt, stopMarkerPath, streamTitle, tickText, toneClass, xAt,
} from "../scaling.js";
import { ChoiceButton } from "./ChoiceButton.jsx";
import { ScalingReadout } from "./ScalingReadout.jsx";

const at = (i, shown) => i === shown ? " is-at" : "";

function ChartLayer({ layer, drawOrder, rivals, points, stops, zoneStop, anyAbort, hw, shown }) {
  const { metric, top, paths } = layer;
  const limitY = r1(VB.h - (hw.abortGiB / top) * VB.h);
  const n = stops.length;
  return (
    <g className="scale-layer" data-metric={metric.key}>
      {!metric.lowerWins && paths.vf?.area && <path className="scale-area" d={paths.vf.area} />}
      {metric.key === "memory" && anyAbort && <line className="scale-limit" x1="0" x2={VB.w} y1={limitY} y2={limitY} />}
      {drawOrder.map((id) => {
        const { gap, solid } = paths[id];
        const tone = toneClass(id);
        return (
          <Fragment key={id}>
            {gap && <path className={`scale-line scale-line-gap ${tone}`} d={gap} />}
            {solid && <path className={`scale-line ${tone}`} d={solid} />}
          </Fragment>
        );
      })}
      {drawOrder.map((id) => {
        const d = dots(paths[id].coords);
        return d ? <path key={id} className={`scale-dots ${toneClass(id)}`} d={d} /> : null;
      })}
      {rivals.flatMap((id) => (points[id] ?? []).map((point, index) => {
        if ((!point?.aborted && !point?.stalled && !point?.timeout) || (zoneStop >= 0 && index >= zoneStop)) return null;
        const x = r1(xAt(index, n));
        const y = metric.key === "memory" ? r1(VB.h - ((point.memory ?? hw.abortGiB) / top) * VB.h) : (metric.lowerWins ? 10 : VB.h - 10);
        return <path key={`${id}-${index}`} className={`scale-stop-mark ${toneClass(id)}`} d={stopMarkerPath(x, y)} />;
      }))}
      {stops.map((stop, index) => (
        <g key={stop} className={`scale-ring${at(index, shown)}`} data-i={index}>
          {drawOrder.map((id) => {
            const coord = paths[id].coords[index];
            if (!coord) return null;
            const d = `M${coord.x} ${coord.y}h0`;
            const tone = toneClass(id);
            return <Fragment key={id}><path className={`ring-halo ${tone}`} d={d} /><path className={`ring-dot ${tone}`} d={d} /></Fragment>;
          })}
        </g>
      ))}
    </g>
  );
}

export function ScalingChart({
  model, streams, hw = defaultHardware(), metricKey = metricsForScaling(model)[0].key,
  shown = defaultAt(model.scaling), checkpointSeries, onHover, onPick,
}) {
  const { stops } = model.scaling;
  const points = model.scaling[streams];
  const { rivals, drawOrder, layers } = useMemo(() => {
    const ids = seriesIds(model.scaling);
    const rivals = ids.filter((id) => !isSelf(id));
    const order = [...rivals.slice().reverse(), ...ids.filter(isSelf).reverse()];
    return { rivals, drawOrder: order, layers: chartLayers(model, streams, hw, order) };
  }, [model, streams, hw]);
  const n = stops.length;
  const zoneStop = allRivalsStoppedAt(points, n);
  const anyAbort = rivals.some((id) => firstAbort(points[id] ?? []) >= 0);
  const zoneX = zoneStop > 0 ? r1((xAt(zoneStop - 1, n) + xAt(zoneStop, n)) / 2) : 0;
  let zoneWord;
  if (zoneStop >= 0) {
    const stalled = rivals.every((id) => !points[id]?.[zoneStop]?.aborted && !points[id]?.[zoneStop]?.timeout);
    const timedOut = rivals.every((id) => !points[id]?.[zoneStop]?.aborted && !points[id]?.[zoneStop]?.stalled);
    zoneWord = stalled ? "Stalled" : timedOut ? "Timed out" : "Stopped";
  }

  function stopUnder(event) {
    const bounds = event.currentTarget.getBoundingClientRect();
    return stopAt((event.clientX - bounds.left) / bounds.width, n);
  }

  return (
    <figure className="scale-chart" data-streams={streams}>
      <figcaption className="scale-readout" data-readout={streams}>
        <ScalingReadout model={model} streams={streams} metricKey={metricKey} index={shown} hw={hw} checkpointSeries={checkpointSeries} />
      </figcaption>
      <div className="scale-plot">
        <div className="scale-y" aria-hidden="true">
          {layers.map(({ metric, ticks }) => <span key={metric.key} className="scale-ticks" data-metric={metric.key}>{ticks.map((tick) => <span key={tick} className="tick">{tickText(tick, metric.key)}</span>)}</span>)}
        </div>
        <div className="scale-canvas" data-scrub="" onPointerMove={(event) => {
          if (event.pointerType === "mouse") onHover(stopUnder(event));
        }} onPointerLeave={() => onHover(null)} onClick={(event) => onPick(stopUnder(event))}>
          <svg className="scale-svg" viewBox={`0 0 ${VB.w} ${VB.h}`} preserveAspectRatio="none" aria-hidden="true" focusable="false">
            {zoneStop >= 0 && <>
              <rect className="scale-zone" x={zoneX} y="0" width={r1(VB.w - zoneX)} height={VB.h} />
              <line className="scale-zone-edge" x1={zoneX} x2={zoneX} y1="0" y2={VB.h} />
            </>}
            {Array.from({ length: TICKS + 1 }, (_, index) => {
              const y = (VB.h / TICKS) * index;
              return <line key={index} className={index === TICKS ? "scale-gridline is-base" : "scale-gridline"} x1="0" x2={VB.w} y1={y} y2={y} />;
            })}
            {stops.map((stop, index) => {
              const x = r1(xAt(index, n));
              return <line key={stop} className={`scale-cursor${at(index, shown)}`} data-i={index} x1={x} x2={x} y1="0" y2={VB.h} />;
            })}
            {layers.map((layer) => <ChartLayer key={layer.metric.key} layer={layer} drawOrder={drawOrder} rivals={rivals} points={points}
              stops={stops} zoneStop={zoneStop} anyAbort={anyAbort} hw={hw} shown={shown} />)}
          </svg>
          {zoneWord && <span className="scale-zone-label">{zoneWord}</span>}
        </div>
        <div className="scale-x" aria-hidden="true">
          {stops.map((stop, index) => <span key={stop} className={`tick${at(index, shown)}`} data-i={index}>{model.image ? shortStop(stop) : stop}</span>)}
        </div>
      </div>
    </figure>
  );
}

function Legend({ model, streams, hw }) {
  const ids = seriesIds(model.scaling);
  const rivals = ids.filter((id) => !isSelf(id));
  let anyAbort = false;
  let anyZone = false;
  let anyStopMark = false;
  for (const stream of streams) {
    const points = model.scaling[stream];
    const zone = allRivalsStoppedAt(points, model.scaling.stops.length);
    anyZone ||= zone >= 0;
    for (const id of rivals) {
      const runtime = points[id] ?? [];
      const stopped = firstStop(runtime);
      anyAbort ||= firstAbort(runtime) >= 0;
      anyStopMark ||= stopped >= 0 && (zone < 0 || stopped < zone);
    }
  }
  return (
    <ul className="scale-legend" aria-label="Legend">
      {ids.map((id) => {
        const version = seriesVersionSpan(model, id, streams);
        const label = seriesLabel(model, id);
        return <li key={id} className={toneClass(id)}><span className="legend-line" aria-hidden="true"></span>{version ? `${label} ` : label}{version && <span className="legend-ver">{version}</span>}</li>;
      })}
      {anyAbort && <li><span className={anyZone ? "legend-zone" : "legend-limit"} aria-hidden="true"></span>{`Memory guard (${hw.abortGiB} GiB)`}</li>}
      {anyStopMark && <li><span className="legend-stop" aria-hidden="true">×</span>Stopped</li>}
    </ul>
  );
}

function RunNotes({ model, note, checkpoints }) {
  if (!note && !checkpoints.length) return null;
  return (
    <div className="scale-note">
      {note?.summary && <p>{note.summary}</p>}
      {(note?.details?.length > 0 || checkpoints.length > 0) && (
        <details className="scale-details">
          <summary>Run notes</summary>
          <ul>
            {note?.details?.map((item) => <li key={item}>{item}</li>)}
            {checkpoints.map(({ width, id, checkpoint, ranges }) => {
              const scope = ranges.map(([start, end]) => start === end ? start : `${start} to ${end}`).join(", ");
              return (
                <li key={`${width}-${id}-${checkpoint}`} className="scale-checkpoint">
                  {`${seriesLabel(model, id)}, ${streamTitle(model, width)}, ${scope}`} <span className="scale-also-num">{checkpoint}</span>
                </li>
              );
            })}
          </ul>
        </details>
      )}
    </div>
  );
}

export const ScalePanel = memo(function ScalePanel({ model, hw = defaultHardware(), checkpointSeries }) {
  const { stops, note } = model.scaling;
  const metrics = metricsForScaling(model);
  const streams = chartStreams(model.scaling);
  const checkpoints = useMemo(() => checkpointRanges(model, checkpointSeries), [model, checkpointSeries]);
  const [metric, setMetric] = useState(0);
  const [chosen, setChosen] = useState(() => defaultAt(model.scaling));
  const [hovered, setHovered] = useState(null);
  const shown = hovered ?? chosen;
  const labelId = `stops-${hw.id}-${model.id}`;
  function pick(index) {
    setChosen(index);
    setHovered(null);
  }

  return (
    <div className="scale" data-hw={hw.id} data-model={model.id} data-show={metrics[metric].key}>
      <div className="scale-controls">
        <div role="radiogroup" aria-label="Metric" className="segs" data-scale-metric="">
          {metrics.map(({ key, label, unit }, index) => (
            <ChoiceButton key={key} className="seg" data-metric={key} index={index} count={metrics.length} selected={metric} onSelect={setMetric}>
              <span className="seg-label">{label}</span><span className="seg-unit">{unit}</span>
            </ChoiceButton>
          ))}
        </div>
        <div className="stops-wrap">
          <span className="stops-label" id={labelId}>{model.image ? "Resolution" : "Context"}</span>
          <div role="radiogroup" aria-labelledby={labelId} className="stops" data-scale-stop="">
            {stops.map((stop, index) => {
              const label = model.image ? shortStop(stop) : stop;
              return <ChoiceButton key={stop} className="stop" data-i={index} aria-label={label === stop ? undefined : stop}
                index={index} count={stops.length} selected={chosen} onSelect={pick}>{label}</ChoiceButton>;
            })}
          </div>
        </div>
      </div>
      <Legend model={model} streams={streams} hw={hw} />
      <div className={streams.length === 1 ? "scale-charts is-single" : "scale-charts"}>
        {streams.map((id) => <ScalingChart key={id} model={model} streams={id} hw={hw} metricKey={metrics[metric].key}
          shown={shown} checkpointSeries={checkpointSeries} onHover={setHovered} onPick={pick} />)}
      </div>
      <RunNotes model={model} note={note} checkpoints={checkpoints} />
    </div>
  );
});
