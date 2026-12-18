import { isDeepStrictEqual, parseArgs } from "node:util";
import { join } from "node:path";
import { defaultRepoRoot, engineFor, isMain, loadBenchmarkStore, readJson, resultFile, seriesStops } from "./project.mjs";
import { externalImageCell } from "./external-image.mjs";
import { externalTextCell } from "./external-text.mjs";
import { planDocs } from "./sync-docs.mjs";
import { replaceFiles, withRepositoryLock } from "./storage.mjs";
import {
  checkPublicData, compareExternalVersions, compareVersions, validateCatalog, validateCell,
  validatePublicCheckpoint, validateShape, validateSnapshot,
} from "./verify.mjs";

function receiptCell(receipt, input) {
  const { series, streams, stop, inputTokens, outputTokens, swapDeltaMib, benchGuardOk, wallSeconds, measuredAt, cellDigest, ...result } = input;
  return {
    ...result,
    engineVersion: receipt.releaseTag.slice(1),
    ...(receipt.checkpoint === undefined ? {} : { checkpoint: receipt.checkpoint }),
    provenance: {
      source: "measured",
      releaseTag: receipt.releaseTag,
      tarballSha256: receipt.tarballSha256,
      binarySha256: receipt.binarySha256,
      swapDeltaMib, benchGuardOk, wallSeconds, measuredAt, cellDigest,
      ...(inputTokens === undefined ? {} : { inputTokens, outputTokens }),
    },
  };
}

function checkReplacement(current, next, expectedPrev, force, route) {
  const digest = current?.provenance.cellDigest;
  // A replay of the original receipt preserves a later checkpoint annotation.
  const replay = next.checkpoint === undefined && current?.checkpoint !== undefined
    ? { ...next, checkpoint: current.checkpoint } : next;
  if (isDeepStrictEqual(current, replay)) return false;
  if (digest === next.provenance.cellDigest) throw new Error(route + " reuses a digest for different evidence");
  if (expectedPrev !== undefined && digest !== expectedPrev) throw new Error(route + " changed since the expected digest");
  if (!current || force) return true;
  const external = next.provenance.source === "external";
  const order = external ? compareExternalVersions(next.engineVersion, current.engineVersion, route)
    : compareVersions(next.engineVersion, current.engineVersion);
  const prefix = external ? "" : "v";
  if (order < 0) throw new Error(route + " would downgrade " + prefix + current.engineVersion + " to " + prefix + next.engineVersion);
  if (order === 0 && current.provenance.source === next.provenance.source && expectedPrev === undefined) {
    throw new Error(route + " already has different evidence for this release");
  }
  return true;
}

function orderStops(panel, points) {
  return Object.fromEntries(panel.stops.filter((stop) => Object.hasOwn(points, stop)).map((stop) => [stop, points[stop]]));
}

export async function ingestReceipt(receipt, { root = defaultRepoRoot, expectedPrev, force = false, syncDocs = false } = {}) {
  checkPublicData(receipt, "receipt");
  const externalText = receipt?.kind === "externalText";
  const externalImage = receipt?.kind === "externalImage";
  const external = externalText || externalImage;
  validateShape(receipt, externalText ? "externalReceipt" : externalImage ? "externalImageReceipt" : "receipt", "receipt");
  const inputs = external ? [receipt] : receipt.cells;
  if (expectedPrev !== undefined) {
    validateShape(expectedPrev, "hash", "expected previous digest");
    if (inputs.length !== 1) throw new Error("An expected digest requires a single receipt cell");
  }
  return withRepositoryLock(root, () => {
    const catalog = readJson(join(root, "benchmarks", "catalog.json"));
    validateCatalog(catalog);
    const machine = catalog.machines.find((entry) => entry.id === receipt.machine);
    const panel = machine?.panels.find((entry) => entry.id === receipt.model);
    const engine = panel && engineFor(panel, catalog.engines, receipt.series);
    const targets = receipt.series === "vf" ? panel?.streamTargets : panel?.seriesTargets?.[receipt.series];
    if (externalText) {
      if (!engine || engine.self || panel.modality !== "text") {
        throw new Error("External receipt must name a text rival series supported by the panel");
      }
    } else if (externalImage) {
      if (!engine || engine.self || panel.modality !== "image") {
        throw new Error("External image receipt must name an image rival series supported by the panel");
      }
    } else if (!engine?.self || !targets) {
      throw new Error("Receipt must name a Vesperforge series supported by the panel");
    }
    validatePublicCheckpoint(receipt.checkpoint, panel, receipt.series, "receipt.checkpoint");

    const file = resultFile(root, machine.id, panel.id);
    const snapshot = readJson(file);
    validateSnapshot(snapshot, machine, panel, catalog);
    const series = snapshot.series[receipt.series] ?? { display: "curve_and_table", streams: {} };
    const routes = new Set();
    let updated = 0;
    for (const input of inputs) {
      const width = String(input.streams);
      const route = [receipt.series, width, input.stop].join(":");
      if (input.series !== undefined && input.series !== receipt.series) throw new Error(route + " names another series");
      if (routes.has(route)) throw new Error(route + " occurs more than once in the receipt");
      routes.add(route);
      const current = series.streams[width]?.[input.stop];
      if (externalText ? !current : externalImage ? !panel.stops.includes(input.stop) : !seriesStops(panel, receipt.series, width).includes(input.stop)) {
        throw new Error(route + (externalText ? " must match an existing result cell" : externalImage ? " has an unknown stop" : " falls outside the series targets"));
      }
      const next = externalText ? externalTextCell(receipt, catalog.promptTokenRanges[input.stop], machine.abortGiB, route)
        : externalImage ? externalImageCell(receipt, machine.abortGiB, route)
        : receiptCell(receipt, input);
      validateCell(next, machine, panel, engine, route);
      if (checkReplacement(current, next, expectedPrev, force, route)) {
        const points = series.streams[width] ?? {};
        points[input.stop] = next;
        series.streams[width] = orderStops(panel, points);
        updated++;
      }
    }

    if (updated) {
      if (!Object.hasOwn(snapshot.series, receipt.series)) {
        const own = Object.fromEntries(Object.entries(snapshot.series).filter(([id]) => engineFor(panel, catalog.engines, id).self));
        const rivals = Object.fromEntries(Object.entries(snapshot.series).filter(([id]) => !engineFor(panel, catalog.engines, id).self));
        snapshot.series = engine.self
          ? { ...own, [receipt.series]: series, ...rivals }
          : { ...own, ...rivals, [receipt.series]: series };
      }
      validateSnapshot(snapshot, machine, panel, catalog);
    }
    const files = [];
    if (syncDocs) {
      const store = loadBenchmarkStore(root, catalog);
      store.results.set(machine.id + "/" + panel.id, snapshot);
      files.push(...planDocs(root, store));
    }
    if (updated) files.unshift([file, JSON.stringify(snapshot, null, 2) + "\n"]);
    replaceFiles(files);
    return updated;
  });
}

if (isMain(import.meta.url)) {
  try {
    const { values, positionals } = parseArgs({
      allowPositionals: true,
      options: { "expected-prev": { type: "string" }, force: { type: "boolean" }, "sync-docs": { type: "boolean" } },
    });
    if (positionals.length !== 1) {
      throw new Error("Usage: node benchmarks/ingest.mjs <receipt.json> [--expected-prev <cellDigest>] [--force] [--sync-docs]");
    }
    const receipt = readJson(positionals[0]);
    const updated = await ingestReceipt(receipt, {
      expectedPrev: values["expected-prev"], force: values.force, syncDocs: values["sync-docs"],
    });
    console.log("Updated " + updated + " benchmark cells");
    if (updated && !["externalText", "externalImage"].includes(receipt.kind) && receipt.checkpoint === undefined) {
      const route = [receipt.machine, receipt.model, receipt.series].join("/");
      console.error(`${route} wrote successful points with no recorded public checkpoint repository. Pass --checkpoint to tools/bench run after verifying the source.`);
    }
  } catch (error) {
    process.exitCode = 1;
    console.error(error.message);
  }
}
