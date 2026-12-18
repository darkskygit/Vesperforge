import { preparePublicCell } from "./public-cell.mjs";

export const streamWidths = Object.freeze(["1", "4"]);
export const formatNumber = (value) => value.toLocaleString("en-US", {
  minimumFractionDigits: 1,
  maximumFractionDigits: 1,
});

export const isCurve = (series, width) =>
  series.display === "curve_and_table" && !series.tableOnlyStreams?.includes(width);

export function engineFor(panel, engines, id) {
  const key = Object.hasOwn(panel.seriesEngines ?? {}, id) ? panel.seriesEngines[id] : id;
  return Object.hasOwn(engines, key) ? engines[key] : undefined;
}

export function recordedRuntimeNames(panel, snapshot, engines) {
  const names = new Map();
  if (panel.modality !== "text") return names;
  for (const [id, series] of Object.entries(snapshot.series)) {
    const engine = engineFor(panel, engines, id);
    if (!engine.self && Object.values(series.streams).some((points) =>
      Object.values(points).some((cell) => cell.checkpoint && (cell.status === "ok" || cell.status === "aborted")))) {
      names.set(id, engine.name);
    }
  }
  return names;
}

const seriesFormat = (panel, id) => panel.seriesFormat[id] ?? panel.seriesFormat.vf ?? "";
export function seriesStops(panel, id, width) {
  const selected = panel.seriesStops?.[id]?.[width];
  if (selected) return selected;
  const targets = id === "vf" ? panel.streamTargets : panel.seriesTargets?.[id];
  return panel.stops.slice(0, panel.stops.indexOf(targets?.[width]) + 1);
}

function finishedStop(panel, points, stops) {
  return pickStop(points, stops, panel.defaultStop, (cell) => cell?.status === "ok");
}

function pickStop(points, stops, preferred, finished) {
  if (stops.includes(preferred) && finished(points[preferred])) return preferred;
  return stops.findLast((stop) => finished(points[stop]));
}

function earlierStop(points, stops, headline, accept) {
  const previous = stops.slice(0, stops.indexOf(headline)).findLast((stop) => Object.hasOwn(points, stop));
  return previous && accept(points[previous]) ? previous : undefined;
}

export function headlineRuns(scaling, extraRuns = {}) {
  const runs = {};
  for (const width of streamWidths) {
    const bucket = scaling[width];
    if (!bucket?.vf) continue;
    const stops = scaling.stops;
    const records = (points) => Object.fromEntries(stops.flatMap((stop, index) =>
      points[index] ? [[stop, points[index]]] : []));
    const finished = (point) => point && !point.aborted && !point.stalled && !point.timeout;
    const headline = pickStop(records(bucket.vf), stops, scaling.defaultStop, finished) ?? stops[0];
    const rows = {};
    for (const [id, points] of Object.entries(bucket)) {
      const byStop = records(points);
      const own = id === "vf" || id === "vf_gguf" || id === "vf_bf16";
      const stop = byStop[headline] ? headline : earlierStop(byStop, stops, headline, (point) => own || !finished(point));
      if (!stop) continue;
      const { ctx, res, ...point } = byStop[stop];
      const memory = point.memory == null ? {} : { memory: point.memory };
      const abortReason = point.abortReason ? { abortReason: point.abortReason } : {};
      const row = point.aborted ? { aborted: true, ...abortReason, ...memory }
        : point.timeout ? { timeout: point.timeout, ...memory } : point;
      if (stop !== headline) {
        if (ctx) row.ctx = ctx;
        else if (res) row.res = res;
      }
      rows[id] = row;
    }
    runs[width] = { ...rows, ...extraRuns[width] };
  }
  return runs;
}

export function selectHeadline(panel, snapshot, engines) {
  const runs = {};
  for (const width of streamWidths) {
    const primary = snapshot.series.vf.streams[width];
    if (!primary) continue;
    const primaryStops = isCurve(snapshot.series.vf, width) ? seriesStops(panel, "vf", width) : panel.stops;
    const headline = finishedStop(panel, primary, primaryStops);
    if (!headline) continue;
    const formats = new Map([[seriesFormat(panel, "vf"), headline]]);
    const bucket = {};
    for (const [id, series] of Object.entries(snapshot.series)) {
      const points = series.streams[width];
      if (!points) continue;
      const format = seriesFormat(panel, id);
      const engine = engineFor(panel, engines, id);
      let stop = formats.get(format) ?? headline;
      if (engine?.self && id !== "vf") {
        const eligible = isCurve(series, width) ? seriesStops(panel, id, width) : panel.stops;
        stop = finishedStop(panel, points, eligible);
        if (stop && !formats.has(format)) formats.set(format, stop);
      } else if (!points[stop]) {
        stop = earlierStop(points, panel.stops, stop, (cell) => cell.status !== "ok" || !isCurve(series, width));
      }
      if (stop) bucket[id] = { stop, cell: points[stop], fallback: stop !== headline };
    }
    runs[width] = bucket;
  }
  return runs;
}

function representativeVersion(series) {
  const counts = new Map();
  for (const [width, points] of Object.entries(series.streams)) {
    if (!isCurve(series, width)) continue;
    for (const point of Object.values(points)) {
      if (point.engineVersion) counts.set(point.engineVersion, (counts.get(point.engineVersion) ?? 0) + 1);
    }
  }
  if (!counts.size) {
    return Object.values(series.streams).flatMap(Object.values).find((point) => point.engineVersion)?.engineVersion;
  }
  return [...counts].sort((a, b) => b[1] - a[1])[0][0];
}

function publicCell(cell, version) {
  const memory = cell.memory == null ? {} : { memory: cell.memory };
  switch (cell.status) {
    case "aborted": return {
      aborted: true, ...(cell.abortReason === "memory_guard" ? {} : { abortReason: cell.abortReason }), ...memory,
    };
    case "stalled": return { stalled: true, ...memory };
    case "timeout": return { timeout: cell.timeoutSeconds, ...memory };
    case "ok": return {
      ...cell.metrics,
      ...(cell.checkpoint === undefined ? {} : { checkpoint: cell.checkpoint }),
      ...(version && cell.engineVersion !== version ? { vfVersion: cell.engineVersion } : {}),
    };
  }
}

export const summaryLimit = 100;

function stoppedDescription(cell, machine) {
  switch (cell.status) {
    case "aborted": {
      if (cell.abortReason === "swap_guard") {
        return "hit the swap guard" + (cell.memory == null ? "" : " at " + formatNumber(cell.memory) + " GiB");
      }
      if (cell.abortReason === "memory_guard") {
        return cell.memory == null ? "hit the " + machine.abortGiB + " GiB memory guard"
          : "hit the memory guard at " + formatNumber(cell.memory) + " GiB";
      }
      return "stopped after an engine error";
    }
    case "timeout": return "timed out at " + cell.timeoutSeconds.toLocaleString("en-US") + " s";
    case "stalled": return "stalled at " + cell.stallDetail;
  }
}

function compareSpeed(ratio, rival) {
  if (ratio === 1) return "matches " + rival;
  if (ratio >= 2) return "is " + formatNumber(ratio) + "× as fast as " + rival;
  const delta = Math.abs(ratio - 1) * 100;
  const percent = delta < 0.1 ? "<0.1" : formatNumber(delta);
  return "is " + percent + (ratio > 1 ? "% faster than " : "% slower than ") + rival;
}

export function summarize(panel, machine, runs, engines) {
  const details = [];
  const image = panel.modality === "image";
  const width = image ? (runs[1] ? "1" : "4") : (runs[4] ? "4" : "1");
  const entries = runs[width];
  if (!entries?.vf) return { summary: "", details };
  const { stop, cell: { metrics } } = entries.vf;
  const where = stop + (image && width === "1" ? "" : " W=" + width);
  const subject = "At " + where + ", Vesperforge";
  const metric = image ? "seconds" : "decode";
  const measured = metrics[metric];
  const result = subject + (image ? " takes " : " generates ") + formatNumber(measured)
    + (image ? " s/image" : " tok/s") + " in " + formatNumber(metrics.memory) + " GiB.";
  const rivals = Object.entries(entries).filter(([id]) =>
    !engineFor(panel, engines, id)?.self && seriesFormat(panel, id) === seriesFormat(panel, "vf"));
  const successful = rivals.filter(([, run]) => run.stop === stop && run.cell.status === "ok")
    .sort(([, a], [, b]) => image ? a.cell.metrics.seconds - b.cell.metrics.seconds : b.cell.metrics.decode - a.cell.metrics.decode);
  const stopped = rivals.filter(([, run]) => run.cell.status !== "ok").map(([id, run]) => ({
    name: engineFor(panel, engines, id).name,
    description: stoppedDescription(run.cell, machine),
    stop: run.stop,
  }));

  let summary = result;
  if (successful.length) {
    const [id, rival] = successful[0];
    const other = rival.cell.metrics[metric];
    const ratio = image ? other / measured : measured / other;
    summary = subject + " " + compareSpeed(ratio, engineFor(panel, engines, id).name) + ".";
  } else if (stopped.length > 1) {
    const names = new Intl.ListFormat("en-US").format(stopped.map(({ name }) => name));
    const locations = stopped.every((run) => run.stop === stop) ? " at " + where : " by " + where;
    summary = names + " stopped" + locations + ".";
  } else if (stopped.length === 1) {
    const [rival] = stopped;
    const location = rival.stop + (image && width === "1" ? "" : " W=" + width);
    const description = "At " + location + ", " + rival.name + " " + rival.description + ".";
    const short = rival.name + " stopped at " + location + ".";
    summary = description.length <= summaryLimit ? description : short;
    if (summary === description) stopped.pop();
  }
  if (summary.length > summaryLimit) {
    details.push(summary);
    summary = result.length <= summaryLimit ? result : "Vesperforge finished the benchmark.";
  }
  if (summary !== result) {
    if (summary.length + 1 + result.length <= summaryLimit) summary += " " + result;
    else details.push(result);
  }
  for (const rival of stopped) {
    const location = rival.stop + (image && width === "1" ? "" : " W=" + width);
    const sentence = "At " + location + ", " + rival.name + " " + rival.description + ".";
    if (successful.length && summary.length + 1 + sentence.length <= summaryLimit) summary += " " + sentence;
    else details.push(sentence);
  }
  return { summary, details };
}

function projectPanel(panel, machine, snapshot, engines) {
  const stopKey = panel.modality === "image" ? "res" : "ctx";
  const versions = Object.fromEntries(Object.entries(snapshot.series)
    .filter(([id]) => engineFor(panel, engines, id)?.self)
    .map(([id, series]) => [id, representativeVersion(series)])
    .filter(([, version]) => version !== undefined));
  const recordedNames = recordedRuntimeNames(panel, snapshot, engines);
  const projectCell = (id, cell, table = false) => {
    const point = publicCell(preparePublicCell(cell), versions[id]);
    if (point.checkpoint === null) {
      const fallback = panel.seriesCheckpoint?.[id] ?? panel.checkpoint;
      if (!engineFor(panel, engines, id)?.self || !fallback?.includes("/") ||
          fallback === panel.seriesFormat?.[id] || fallback === panel.weights) delete point.checkpoint;
    }
    if (recordedNames.has(id) && cell.engineVersion != null && (table || cell.status === "ok")) {
      point.runtimeVersion = cell.engineVersion;
    }
    return point;
  };
  const headlines = selectHeadline(panel, snapshot, engines);
  const { summary, details: readouts } = summarize(panel, machine, headlines, engines);
  const details = [...panel.methodologyNotes, ...readouts];
  if (panel.capExcludedStop) {
    details.push("The single-image wall cap at " + panel.capExcludedStop + " was "
      + panel.capExcludedSeconds.toLocaleString("en-US") + " s.");
  }
  const note = { summary, details };
  const scaling = {
    stops: [...panel.stops],
    ...(panel.defaultStop ? { defaultStop: panel.defaultStop } : {}),
    note,
  };
  for (const width of streamWidths) {
    const curves = Object.entries(snapshot.series).filter(([, series]) =>
      series.streams[width] && isCurve(series, width));
    if (!curves.length) continue;
    scaling[width] = Object.fromEntries(curves.map(([id, series]) => [id, panel.stops.map((stop) => {
      const cell = series.streams[width][stop];
      return cell ? { [stopKey]: stop, ...projectCell(id, cell) } : null;
    })]));
  }
  const runs = {};
  for (const [width, bucket] of Object.entries(headlines)) {
    runs[width] = Object.fromEntries(Object.entries(bucket).map(([id, { cell, stop, fallback }]) => [
      id, { ...projectCell(id, cell, true), ...(fallback ? { [stopKey]: stop } : {}) },
    ]));
  }
  return {
    id: panel.id, checkpoint: panel.checkpoint,
    ...(Object.keys(panel.seriesCheckpoint).length ? { seriesCheckpoint: { ...panel.seriesCheckpoint } } : {}),
    name: panel.name, kind: panel.kind, inputs: panel.inputs,
    ...(panel.weights === null ? {} : { weights: panel.weights }),
    context: panel.context, contextNote: panel.contextNote,
    ...(panel.contextByStream ? { contextByStream: { ...panel.contextByStream } } : {}),
    ...(panel.modality === "image" ? { image: true } : {}),
    ...(Object.keys(panel.seriesFormat).length ? { seriesFormat: { ...panel.seriesFormat } } : {}),
    seriesVersion: versions, scaling, runs,
  };
}

function projectOg(models, machine, engines, hero, families, { mark = "a", ogTheme = "x" } = {}) {
  const model = models.find((entry) => entry.id === hero.model);
  const one = model.runs[hero.streams];
  const four = model.runs[4];
  const fourOmlx = four.omlx;
  const batchRatios = models.flatMap((entry) => {
    const runs = entry.runs[4];
    return !entry.image && runs?.omlx?.decode > 0 && runs.vf?.decode > 0
      ? [{ model: entry, ratio: runs.vf.decode / runs.omlx.decode }]
      : [];
  }).sort((a, b) => a.ratio - b.ratio);
  const minBatch = batchRatios[0];
  const maxBatch = batchRatios.at(-1);
  const ratio = one.vf.decode / one.omlx.decode;
  const percent = Math.round(Math.abs(ratio - 1) * 100);
  const lead = ratio >= 2 ? formatNumber(ratio) + "×" : (ratio >= 1 ? "+" : "−") + percent + "%";
  const readouts = {
    model: model.name,
    context: model.context,
    prefill: Math.round(one.vf.prefill).toLocaleString("en-US"),
    decode: formatNumber(one.vf.decode),
    lead: lead + " vs " + engines.omlx.name,
    fourDecode: formatNumber(four.vf.decode),
    maxSpeedup: formatNumber(maxBatch.ratio) + "×",
    speedupNote: formatNumber(minBatch.ratio) + "× " + families.get(minBatch.model.id) + ", " + formatNumber(maxBatch.ratio) + "× " + families.get(maxBatch.model.id) + " at " + maxBatch.model.context,
    fourNote: engines.omlx.name + " " + (fourOmlx?.abortReason
      ? stoppedDescription({ ...fourOmlx, status: "aborted" }, machine)
      : fourOmlx?.aborted ? "stopped at " + machine.abortGiB + " GiB" : formatNumber(fourOmlx.decode)),
    memory: formatNumber(one.vf.memory),
    machine: [machine.name, machine.chip, machine.memoryGiB + " GB"].join(", "),
    chip: machine.chip.replace(/^Apple /, ""),
    box: machine.name + ", " + machine.memoryGiB + " GB",
  };
  return { ...readouts, key: "mark=" + mark + ";og=" + ogTheme + ";" + Object.entries(readouts).map(([key, value]) => key + "=" + value).join(";") };
}

function freeze(value) {
  if (value && typeof value === "object") {
    for (const child of Object.values(value)) freeze(child);
    Object.freeze(value);
  }
  return value;
}

export function compareDottedVersions(one, other) {
  const left = one.split(/\.|rc/).map(BigInt);
  const right = other.split(/\.|rc/).map(BigInt);
  for (const index of [0, 1, 2]) {
    if (left[index] !== right[index]) return left[index] < right[index] ? -1 : 1;
  }
  if (left.length !== right.length) return right.length - left.length;
  return left[3] === right[3] ? 0 : left[3] < right[3] ? -1 : 1;
}

export function compareBuildVersions(one, other) {
  const left = BigInt(one.slice(1));
  const right = BigInt(other.slice(1));
  return left === right ? 0 : left < right ? -1 : 1;
}

function versionRange(versions) {
  if (versions.length < 2) return versions[0];
  const compare = versions.every((version) => /^\d+\.\d+\.\d+(?:rc\d+)?$/.test(version)) ? compareDottedVersions
    : versions.every((version) => /^b\d+$/.test(version)) ? compareBuildVersions : undefined;
  if (!compare) return versions.sort().join(", ");
  versions.sort(compare);
  return versions[0] + " to " + versions.at(-1);
}

function projectTextVersions(machines, results, engines) {
  const groupOf = (engine) => engine.family ?? engine;
  const versionsByGroup = new Map();
  for (const { id: machine, panels } of machines) {
    for (const panel of panels) {
      if (panel.modality !== "text") continue;
      const { series } = results.get(machine + "/" + panel.id);
      for (const [id, { streams }] of Object.entries(series)) {
        const engine = engineFor(panel, engines, id);
        if (!engine || engine.self) continue;
        const group = groupOf(engine);
        if (!versionsByGroup.has(group)) versionsByGroup.set(group, new Set());
        const versions = versionsByGroup.get(group);
        for (const points of Object.values(streams)) {
          for (const { engineVersion } of Object.values(points)) {
            if (typeof engineVersion === "string" && engineVersion.trim()) versions.add(engineVersion);
          }
        }
      }
    }
  }
  const ranges = new Map([...versionsByGroup].map(([group, versions]) => [group, versionRange([...versions])]));
  for (const engine of Object.values(engines)) {
    const group = groupOf(engine);
    if (engine.self || !ranges.has(group)) continue;
    const version = ranges.get(group);
    if (version === undefined) delete engine.version;
    else engine.version = version;
  }
}

export function projectBenchmarkView({ catalog, results }) {
  const { hero, catalogExtras, engines } = structuredClone({
    hero: catalog.hero, catalogExtras: catalog.catalogExtras, engines: catalog.engines,
  });
  projectTextVersions(catalog.machines, results, engines);
  for (const { panels } of catalog.machines) {
    for (const panel of panels) {
      for (const [alias, id] of Object.entries(panel.seriesEngines ?? {})) engines[alias] = engines[id];
    }
  }
  const machines = catalog.machines.map((hardware) => {
    const { id, name, chip, spec, memoryGiB, abortGiB, panels } = hardware;
    return { id, name, chip, spec, memoryGiB, abortGiB,
      models: panels.map((panel) => projectPanel(panel, hardware, results.get(id + "/" + panel.id), engines)) };
  });
  const [machine] = machines;
  const families = new Map(catalog.machines[0].panels.map(({ id, shortFamily }) => [id, shortFamily]));
  return freeze({
    engines, hero, catalogExtras, machines, machine, models: machine.models, abortGiB: machine.abortGiB,
    ogReadouts: (brand) => projectOg(machine.models, machine, engines, hero, families, brand),
  });
}
