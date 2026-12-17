import { readFileSync } from "node:fs";
import { join } from "node:path";
import {
  defaultRepoRoot, engineFor, formatNumber, isMain, loadBenchmarkStore, recordedRuntimeNames, selectHeadline, streamWidths,
} from "./project.mjs";
import { replaceFiles, withRepositoryLock } from "./storage.mjs";

const textHeader = [
  "| Model | Format | Ctx | W | Runtime | Prefill tok/s | TG tok/s | E2E s | TTFT s | Memory GiB |",
  "| --- | --- | --- | --: | --- | --: | --: | --: | --: | --: |",
];
const imageHeader = [
  "| Host | Model | Format | Size | W | Runtime | s/image | Memory GiB |",
  "| --- | --- | --- | --- | --: | --- | --: | --: |",
];
const docsHeader = [
  "| Context | W | Engine | TTFT min (s) | TTFT max (s) | Batch E2E (s) | Steady Decode (TG_active) | TG_union | Peak Memory (GiB) |",
  "| --- | --: | --- | --: | --: | --: | --: | --: | --: |",
];
const row = (fields) => "| " + fields.join(" | ") + " |";
const num = (value) => value == null ? "n/a" : formatNumber(value);

function sortedIds(ids, order = []) {
  const rank = (id) => order.includes(id) ? order.indexOf(id) : order.length;
  return [...ids].sort((a, b) => rank(a) - rank(b));
}

function displayMemory(cell, machine, readme = false) {
  if (cell.status === "ok") return num(cell.metrics.memory);
  if (cell.status === "stalled") return num(cell.memory) + " (" + cell.stallDetail + ")";
  if (cell.status === "timeout") {
    const state = "timeout at " + cell.timeoutSeconds.toLocaleString("en-US") + " s";
    return cell.memory == null ? state : num(cell.memory) + " (" + state + ")";
  }
  if (cell.abortReason !== "memory_guard") {
    const reason = cell.abortReason === "swap_guard" ? "swap guard" : "engine error";
    return cell.memory == null ? reason : num(cell.memory) + " (" + reason + ")";
  }
  if (cell.memory == null) return ">" + machine.abortGiB + " (aborted)";
  return readme ? "stopped at " + num(cell.memory) : num(cell.memory) + " (aborted)";
}

function readmeFormat(panel, id) {
  const format = panel.seriesFormat[id];
  if (panel.readme.readmeFormat?.[id]) return panel.readme.readmeFormat[id];
  if (panel.modality === "image" && format) return "SafeTensors (`" + format + "`)";
  return format ?? "SafeTensors";
}

function readmeRuntime(panel, engines, id, width) {
  return panel.readme.readmeRuntime?.[width + ":" + id] ?? panel.readme.readmeRuntime?.[id] ?? ({
    mflux: "`mflux 0.24.0`",
    sdcpp: "`stable-diffusion.cpp`",
    diffusers: "Diffusers MPS `0.43.0`",
  }[panel.seriesEngines?.[id] ?? id] ?? engineFor(panel, engines, id).name);
}

function recordedRuntime(names, id, cell) {
  const name = names.get(id);
  return name && cell.engineVersion ? name + " `" + cell.engineVersion + "`" : name;
}

function textMetrics(cell, width, activePolicy) {
  const { prefill, decode, tg_active: active, e2e, ttft_min: min, ttft_max: max } = cell.metrics ?? {};
  if (cell.status === "stalled") return ["stalled", "stalled", "n/a", "n/a"];
  const tg = num(decode) + (active != null && (activePolicy === "always" || (activePolicy !== "never" && active !== decode))
    ? " (" + num(active) + ")" : "");
  const ttft = width === "4" && max != null ? num(min) + " / " + num(max) : num(max);
  return [num(prefill), tg, num(e2e), ttft];
}

function readmeRows(machine, panel, snapshot, engines, recordedNames) {
  const image = panel.modality === "image";
  const runs = selectHeadline(panel, snapshot, engines);
  const groups = panel.readme.formatGroups ?? [null];
  const model = panel.readme.readmeModel ?? panel.name;
  const lines = [];
  for (const group of groups) {
    for (const width of streamWidths) {
      const bucket = runs[width] ?? {};
      const order = panel.readme.seriesOrder;
      for (const id of sortedIds(Object.keys(bucket), order)) {
        if (group && !group.includes(id) || panel.readme.omitRows?.[width]?.includes(id)) continue;
        const { stop, cell } = bucket[id];
        const format = readmeFormat(panel, id);
        const runtime = recordedRuntime(recordedNames, id, cell) ?? readmeRuntime(panel, engines, id, width);
        const prefix = [model, format, stop, width, runtime];
        const memory = displayMemory(cell, machine, true);
        const metrics = image ? [num(cell.metrics?.seconds)] : textMetrics(cell, width, panel.readme.active?.[width + ":" + id]);
        lines.push(row([...(image ? [machine.readmeHost] : []), ...prefix, ...metrics, memory]));
      }
    }
  }
  return lines;
}

function docRows(machine, panel, snapshot, engines, recordedNames) {
  const lines = [];
  const ids = sortedIds(Object.keys(snapshot.series), panel.docs?.seriesOrder);
  for (const width of streamWidths) {
    for (const stop of panel.stops) {
      for (const id of ids) {
        const cell = snapshot.series[id].streams[width]?.[stop];
        if (!cell || panel.docs?.omitCells?.includes([width, stop, id].join(":"))) continue;
        const engine = engineFor(panel, engines, id);
        const format = engine.self || id === "llama" ? panel.seriesFormat[id] : null;
        const runtime = recordedRuntime(recordedNames, id, cell) ?? engine.name;
        const name = runtime + (format ? " (" + format + ")" : "");
        const { ttft_min, ttft_max, e2e, tg_active, decode } = cell.metrics ?? {};
        const stalled = cell.status === "stalled";
        lines.push(row([
          stop, width, name, num(ttft_min), num(ttft_max), num(e2e),
          stalled ? "stalled" : num(tg_active), stalled ? "stalled" : num(decode), displayMemory(cell, machine),
        ]));
      }
    }
  }
  return lines;
}

function mossImageTables(store) {
  const { catalog, results } = store;
  const lines = [];
  for (const id of ["m5-ultra", "m5-pro"]) {
    const machine = catalog.machines.find((entry) => entry.id === id);
    const panel = machine.panels.find((entry) => entry.id === "moss");
    const { vf, mflux, comfy } = results.get(id + "/moss").series;
    const rivalName = readmeRuntime(panel, catalog.engines, "mflux", "1");
    const percent = (current, reference) => {
      const delta = Number(((current / reference - 1) * 100).toFixed(1));
      return (delta > 0 ? "+" : "") + formatNumber(delta || 0) + "%";
    };
    lines.push(
      "### " + machine.chip + " (" + machine.memoryGiB + " GB)", "",
      row(["Resolution", "Vesperforge (s/image)", "Vesperforge (GiB)", rivalName + " (s/image)",
        rivalName + " (GiB)", "Time delta", "Memory delta"]),
      "| --- | --: | --: | --: | --: | --: | --: |",
    );
    for (const stop of panel.stops) {
      const own = vf.streams[1]?.[stop];
      const rival = mflux?.streams[1]?.[stop];
      const one = own?.metrics;
      const two = rival?.metrics;
      lines.push(row([
        stop, num(one?.seconds), own ? displayMemory(own, machine) : "n/a",
        num(two?.seconds), rival ? displayMemory(rival, machine) : "n/a",
        one && two ? percent(one.seconds, two.seconds) : "n/a",
        one && two ? percent(one.memory, two.memory) : "n/a",
      ]));
    }
    lines.push("");
    if (vf.tableOnlyStreams?.includes("4")) {
      lines.push("Four-image queue baseline (W=4).", "",
        "| Resolution | Vesperforge (s/image) | Vesperforge (GiB) | ComfyUI (s/image) | ComfyUI (GiB) |",
        "| --- | --: | --: | --: | --: |");
      for (const stop of panel.stops) {
        const own = vf.streams[4][stop];
        if (!own) continue;
        const rival = comfy?.streams[4]?.[stop];
        lines.push(row([stop, num(own.metrics.seconds), displayMemory(own, machine),
          num(rival?.metrics?.seconds), rival ? displayMemory(rival, machine) : "n/a"]));
      }
      lines.push("");
    }
    if (panel.capExcludedStop) {
      lines.push("The single-image wall cap at " + panel.capExcludedStop + " was "
        + panel.capExcludedSeconds.toLocaleString("en-US") + " s.", "");
    }
  }
  lines.pop();
  return lines;
}

function readmeHero({ catalog, results }) {
  const [machine] = catalog.machines;
  const { model, streams } = catalog.hero;
  const panel = machine.panels.find((entry) => entry.id === model);
  const headlines = selectHeadline(panel, results.get(machine.id + "/" + model), catalog.engines);
  const one = headlines[streams].vf;
  const four = headlines["4"].vf;
  // Keep the published introduction until the headline runs have release receipts.
  if ([one, four].some(({ cell }) => cell.provenance.source !== "measured")) return null;
  const rival = ["omlx", "omlx_spec"].map((id) => ({ id, run: headlines["4"][id] }))
    .filter(({ run }) => run?.stop === four.stop && run.cell.status === "ok")
    .sort((a, b) => b.run.cell.metrics.decode - a.run.cell.metrics.decode)[0];
  const comparison = rival ? ", `" + formatNumber(four.cell.metrics.decode / rival.run.cell.metrics.decode)
    + "×` the throughput of [" + catalog.engines[rival.id].name + "](https://github.com/jundot/omlx)" : "";
  return [
    "On a single " + machine.memoryGiB + " GB " + machine.name + ", Vesperforge runs " + panel.name + " at " + one.stop + " context.",
    "It prefills at `" + Math.round(one.cell.metrics.prefill).toLocaleString("en-US") + " tok/s` and decodes at `"
      + formatNumber(one.cell.metrics.decode) + " tok/s` in one session.",
    "Four " + four.stop + "-token sessions reach `" + formatNumber(four.cell.metrics.decode) + " tok/s`" + comparison + ".",
    "Built on [Apple MLX](https://github.com/ml-explore/mlx) with select Metal kernels adapted",
    "from [oMLX](https://github.com/jundot/omlx) (see [THIRD_PARTY.md](THIRD_PARTY.md)),",
    "Vesperforge runs bit-exact fused kernels by default (`--precision auto`), with",
    "a small set of verified fast paths documented under",
    "[Precision and fallback](#precision-and-fallback) and",
    "[`docs/benchmarks.md`](docs/benchmarks.md). Pass `--precision exact` to enforce",
    "canonical reference arithmetic everywhere.",
  ];
}

function generate(store) {
  const { catalog: { engines, machines }, results } = store;
  const readme = {};
  const images = [...imageHeader];
  const docs = [];
  for (const machine of machines) {
    const hasText = machine.panels.some((panel) => panel.modality !== "image");
    const text = [...textHeader];
    if (hasText) docs.push("### " + machine.chip + " (" + machine.memoryGiB + " GB)");
    for (const panel of machine.panels) {
      const result = results.get(machine.id + "/" + panel.id);
      const image = panel.modality === "image";
      const recordedNames = recordedRuntimeNames(panel, result, engines);
      (image ? images : text).push(...readmeRows(machine, panel, result, engines, recordedNames));
      if (!image) docs.push("", "#### " + panel.name, "", ...docsHeader, ...docRows(machine, panel, result, engines, recordedNames));
    }
    if (hasText) {
      docs.push("");
      readme[machine.id + "-text"] = text;
    }
  }
  docs.pop();
  return {
    "README.md": { hero: readmeHero(store), ...readme, images },
    "docs/benchmarks.md": { "per-machine-ttft-e2e": docs, "moss-image-scaling": mossImageTables(store) },
  };
}

function replaceAnchors(content, blocks, name) {
  const lines = content.split("\n");
  let open;
  const spans = [];
  const seen = new Set();
  for (const [index, line] of lines.entries()) {
    const marker = line.match(/^<!-- (\/?)benchmarks:([\w-]+) -->$/);
    if (!marker) {
      if (/<!--\s*\/?benchmarks:/.test(line)) throw new Error(name + " has a malformed benchmark anchor");
      continue;
    }
    const [, closing, key] = marker;
    if (!Object.hasOwn(blocks, key)) throw new Error(name + " has an unknown benchmark anchor " + key);
    if (!closing && !open && !seen.has(key)) {
      open = { index, key };
    } else if (closing && open?.key === key) {
      spans.push([open.index, index, key]);
      seen.add(key);
      open = undefined;
    } else {
      throw new Error(name + " has out-of-order or duplicate benchmark anchor " + key);
    }
  }
  if (open || seen.size !== Object.keys(blocks).length) throw new Error(name + " is missing paired benchmark anchors");
  for (const [start, end, key] of spans.reverse()) {
    const block = blocks[key];
    if (block !== null) lines.splice(start + 1, end - start - 1, ...block);
  }
  return lines.join("\n");
}

export function planDocs(root = defaultRepoRoot, store = loadBenchmarkStore(root)) {
  const changes = [];
  for (const [name, blocks] of Object.entries(generate(store))) {
    const file = join(root, name);
    const content = readFileSync(file, "utf8");
    const generated = replaceAnchors(content, blocks, name);
    if (content !== generated) changes.push([file, generated]);
  }
  return changes;
}

export function checkDocs(root, store) {
  const changes = planDocs(root, store);
  if (changes.length) throw new Error("Generated benchmark tables differ in " + changes.map(([file]) => file).join(", "));
}

if (isMain(import.meta.url)) {
  try {
    const args = process.argv.slice(2);
    if (!args.length) {
      await withRepositoryLock(defaultRepoRoot, () => replaceFiles(planDocs()));
    } else if (args.length === 1 && args[0] === "--check") {
      checkDocs(defaultRepoRoot);
    } else {
      throw new Error("Usage: node benchmarks/sync-docs.mjs [--check]");
    }
  } catch (error) {
    process.exitCode = 1;
    console.error(error.message);
  }
}
