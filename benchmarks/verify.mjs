import { readFileSync, readdirSync } from "node:fs";
import { isDeepStrictEqual } from "node:util";
import { isIP } from "node:net";
import { join } from "node:path";
import { parseArgs } from "node:util";
import { crc32 } from "node:zlib";
import {
  defaultRepoRoot, engineFor, isMain, loadBenchmarkStore, projectBenchmarkView, readJson, selectHeadline, seriesStops, summaryLimit,
} from "./project.mjs";
import { externalImageCell } from "./external-image.mjs";
import { externalTextCell } from "./external-text.mjs";
import { checkDocs } from "./sync-docs.mjs";
import { compareBuildVersions, compareDottedVersions } from "./view.mjs";
import { MARK, OG_THEME } from "../site/src/brand.js";

const schema = readJson(join(defaultRepoRoot, "benchmarks", "schema.json"));

function reject(path, message) {
  throw new Error(path + " " + message);
}

function validType(value, type) {
  if (type === "object") return value !== null && typeof value === "object" && !Array.isArray(value);
  if (type === "array") return Array.isArray(value);
  if (type === "null") return value === null;
  if (type === "number") return Number.isFinite(value);
  if (type === "integer") return Number.isSafeInteger(value);
  return typeof value === type;
}

function validUtc(value) {
  const parsed = new Date(value);
  return Number.isFinite(parsed.valueOf()) && parsed.toISOString().slice(0, 19) === value.slice(0, 19);
}

// The schema uses a small, closed set of Draft 2020-12 keywords.
function validate(value, rule, path) {
  if (rule === false) reject(path, "is not allowed");
  if (rule.$ref) return validate(value, schema.$defs[rule.$ref.slice("#/$defs/".length)], path);
  if (rule.type && !validType(value, rule.type)) reject(path, "must have type " + rule.type);
  if (Object.hasOwn(rule, "const") && value !== rule.const) reject(path, "must equal " + JSON.stringify(rule.const));
  if (rule.enum && !rule.enum.includes(value)) reject(path, "is outside the allowed values");
  for (const branch of rule.allOf ?? []) validate(value, branch, path);
  const choices = rule.oneOf ?? rule.anyOf;
  if (choices) {
    const failures = [];
    for (const branch of choices) {
      try {
        validate(value, branch, path);
      } catch (error) {
        failures.push(error.message);
      }
    }
    const matches = choices.length - failures.length;
    if (!matches) reject(path, "matches no alternative (" + failures.join(", ") + ")");
    if (rule.oneOf && matches !== 1) reject(path, "matches more than one alternative");
  }
  if (rule.minLength && value.length < rule.minLength) reject(path, "must have content");
  if (rule.pattern && !new RegExp(rule.pattern).test(value)) reject(path, "has an invalid format");
  if (rule.format === "date-time" && !validUtc(value)) reject(path, "must be a valid UTC date and time");
  if (rule.minimum !== undefined && value < rule.minimum) reject(path, "is below its minimum");
  if (rule.exclusiveMinimum !== undefined && value <= rule.exclusiveMinimum) reject(path, "must exceed its minimum");
  if (rule.minItems && value.length < rule.minItems) reject(path, "must have more items");
  if (rule.maxItems && value.length > rule.maxItems) reject(path, "must have fewer items");
  if (rule.uniqueItems && new Set(value).size !== value.length) reject(path, "must have unique items");
  if (rule.items) {
    for (const [index, item] of value.entries()) validate(item, rule.items, path + "[" + index + "]");
  }
  if (rule.type !== "object") return;
  for (const key of rule.required ?? []) {
    if (!Object.hasOwn(value, key)) reject(path + "." + key, "is required");
  }
  for (const [key, dependency] of Object.entries(rule.dependentSchemas ?? {})) {
    if (Object.hasOwn(value, key)) validate(value, dependency, path);
  }
  const entries = Object.entries(value);
  if (rule.minProperties && entries.length < rule.minProperties) reject(path, "must have more properties");
  for (const [key, entry] of entries) {
    const at = path + "." + key;
    if (rule.propertyNames) validate(key, rule.propertyNames, at);
    if (Object.hasOwn(rule.properties ?? {}, key)) validate(entry, rule.properties[key], at);
    else if (rule.additionalProperties === false) reject(at, "is not allowed");
    else if (rule.additionalProperties) validate(entry, rule.additionalProperties, at);
  }
}

export function validateShape(value, definition, path) {
  validate(value, schema.$defs[definition], path);
}

// Generic leak checks for public benchmark files. Maintainers can add private
// regex patterns without committing them via newline-separated VF_BENCH_DENY.
const privateText = /\/(?:Users|home|Volumes)\/|\/(?:private\/var|var\/folders)\/|uncensored|abliterated/i;
function extraDenyPatterns() {
  return (process.env.VF_BENCH_DENY ?? "")
    .split(/\r?\n/)
    .map((entry) => entry.trim())
    .filter(Boolean)
    .map((pattern) => {
      try {
        return new RegExp(pattern, "i");
      } catch (error) {
        throw new Error(`Invalid VF_BENCH_DENY regex ${JSON.stringify(pattern)}: ${error.message}`);
      }
    });
}
const email = /[\w.!#$%&'*+/=?^`{|}~-]+@[\w-]+(?:\.[\w-]+)+/;
const punctuation = /[;—–·•⋅]/;
const jargon = /(?:^|[^\w-])(?:Sinkhorn|seg_nax|HC_BULK|row_exact_qmv|ULP|KDA|QSA|GDN|MLA|F_NOCACHE|NOCACHE|MTP|NAX|Gumbel|DiT|SessionTransaction|cohort|QMV|PLE|minijinja|oQ4e|oQ4|int8_convrot|u32)(?:[^\w-]|$)/i;
const addresses4 = /(?<![\d.])(?:\d{1,3}\.){3}\d{1,3}(?![\d.])/g;
const addresses6 = /(?<![\w:])[\da-f:.]*:[\da-f:.]*:[\da-f:.]*(?![\w:])/gi;

function privateIPv4(address) {
  if (isIP(address) !== 4) return false;
  const [a, b] = address.split(".").map(Number);
  return a === 0 || a === 10 || a === 127 || a === 100 && b >= 64 && b <= 127
    || a === 169 && b === 254 || a === 172 && b >= 16 && b <= 31 || a === 192 && b === 168;
}

function privateIPv6(address) {
  if (isIP(address) !== 6) return false;
  const host = new URL("http://[" + address + "]").hostname.slice(1, -1);
  if (host === "::" || host === "::1" || /^(?:f[cd]|fe[89ab])/i.test(host)) return true;
  const mapped = host.match(/^::ffff:([\da-f]+):([\da-f]+)$/i);
  if (!mapped) return false;
  const high = Number.parseInt(mapped[1], 16);
  const low = Number.parseInt(mapped[2], 16);
  return privateIPv4([high >> 8, high & 255, low >> 8, low & 255].join("."));
}

export function checkPublicData(value, path, { note = false } = {}) {
  if (typeof value === "string" && (privateText.test(value) || email.test(value)
    || extraDenyPatterns().some((pattern) => pattern.test(value))
    || [...value.matchAll(addresses4)].some(([address]) => privateIPv4(address))
    || [...value.matchAll(addresses6)].some(([address]) => privateIPv6(address)))) {
    reject(path, "contains private or internal text");
  }
  if (typeof value === "string") {
    if (punctuation.test(value) && (note || value !== "—" && value !== "–")) {
      reject(path, "contains disallowed punctuation");
    }
    if (note && jargon.test(value)) reject(path, "contains internal benchmark terminology");
  }
  if (value && typeof value === "object") {
    for (const [key, entry] of Object.entries(value)) {
      checkPublicData(key, path + " key");
      checkPublicData(entry, path + "." + key, { note: note || key === "methodologyNotes" || key === "contextNote" });
    }
  }
}

function uniqueIds(objects, path) {
  if (new Set(objects.map(({ id }) => id)).size !== objects.length) reject(path, "has duplicate IDs");
}

export function compareVersions(one, other) {
  const right = other.replace(/^v/, "").split(".").map(BigInt);
  for (const [index, segment] of one.replace(/^v/, "").split(".").entries()) {
    const left = BigInt(segment);
    if (left !== right[index]) return left < right[index] ? -1 : 1;
  }
  return 0;
}

const externalVersion = new RegExp(schema.$defs.externalVersion.pattern);
const buildVersion = /^b(?:0|[1-9][0-9]*)$/;
const masterBuildVersion = /^master-([1-9][0-9]*)-[0-9a-f]{7,40}$/;

export function compareExternalVersions(one, other, path) {
  if (other === null) return 1;
  if (externalVersion.test(one) && externalVersion.test(other)) return compareDottedVersions(one, other);
  if (buildVersion.test(one) && buildVersion.test(other)) return compareBuildVersions(one, other);
  const leftMaster = one.match(masterBuildVersion);
  const rightMaster = other.match(masterBuildVersion);
  if (leftMaster && rightMaster) {
    const left = BigInt(leftMaster[1]);
    const right = BigInt(rightMaster[1]);
    return left === right ? 0 : left < right ? -1 : 1;
  }
  reject(path, "has an incomparable previous engine version. Use --force to replace it");
}

export function validateCell(cell, machine, panel, engine, path) {
  validateShape(cell, engine.self ? "selfCell" : "cell", path);
  checkPublicData(cell, path);
  const { source, releaseTag } = cell.provenance;
  if (source === "measured") {
    if (!engine.self) reject(path, "measured provenance requires a Vesperforge series");
    if ("v" + cell.engineVersion !== releaseTag) reject(path, "has conflicting engine and release versions");
  }
  if (source === "external") {
    if (panel.modality === "text") validateShape(cell, "externalCell", path);
    else if (panel.modality === "image") validateShape(cell, "externalImageCell", path);
    else reject(path, "external provenance requires a text or image series");
  }
  const metrics = cell.metrics;
  if (source === "external" && cell.status === "aborted") {
    if (cell.memory !== cell.provenance.peakBytes / 2 ** 30) reject(path, "has memory that differs from external evidence");
  } else if ((metrics?.memory ?? cell.memory) > machine.abortGiB) {
    reject(path, "exceeds the host memory guard");
  }
  if (cell.status !== "ok") return;
  validateShape(metrics, panel.modality === "text" ? "textMetrics" : "imageMetrics", path + ".metrics");
  if (panel.modality !== "text") return;
  const { decode, tg_active: active, ttft_min: min, ttft_max: max, e2e } = metrics;
  if (active != null && decode > active) reject(path, "has decode above active decode");
  if (min != null && max != null && min > max
    || max != null && e2e != null && max > e2e
    || min != null && e2e != null && min > e2e) reject(path, "has inconsistent TTFT and E2E");
}

function validateTargets(panel, targets, path) {
  for (const [width, stop] of Object.entries(targets)) {
    if (!panel.stops.includes(stop)) reject(path + "." + width, "must name a declared stop");
  }
}

export function validatePublicCheckpoint(checkpoint, panel, id, path) {
  if (checkpoint === undefined) return;
  const allowed = panel.publicCheckpoints ?? {};
  if (!Object.hasOwn(allowed, id) || !allowed[id].includes(checkpoint)) {
    reject(path, "is not an approved public checkpoint for the series");
  }
}

export function validateCatalog(catalog) {
  checkPublicData(catalog, "catalog.json");
  validateShape(catalog, "catalog", "catalog.json");
  for (const [stop, [min, max]] of Object.entries(catalog.promptTokenRanges)) {
    if (min > max) reject("catalog.json.promptTokenRanges." + stop, "has an inverted token range");
  }
  for (const machine of catalog.machines) {
    for (const panel of machine.panels) {
      for (const [id, checkpoints] of Object.entries(panel.publicCheckpoints ?? {})) {
        const path = machine.id + "/" + panel.id + ".publicCheckpoints." + id;
        const engine = engineFor(panel, catalog.engines, id);
        if (!engine || (engine.self && id !== "vf" && !Object.hasOwn(panel.seriesTargets ?? {}, id))) {
          reject(path, "must name a supported Vesperforge release series or a rival");
        }
        for (const checkpoint of checkpoints) {
          const repositories = checkpoint.split(" + ");
          if (new Set(repositories).size !== repositories.length) reject(path, "repeats a checkpoint repository");
        }
      }
    }
  }
}

function validatePromptStops(panel, ranges, path) {
  const fixed = Object.keys(panel.fixedInputTokens ?? {});
  if (panel.modality !== "text") {
    if (fixed.length) reject(path, "sets fixed token counts on an image panel");
    return;
  }
  for (const stop of panel.stops) {
    if (!Object.hasOwn(ranges, stop)) reject(path, "has no prompt token range for " + stop);
  }
  for (const stop of fixed) {
    if (!panel.stops.includes(stop)) reject(path, "sets a fixed token count for unknown stop " + stop);
  }
}

function validateTokenEvidence({ inputTokens, outputTokens }, width, range, path) {
  const count = Number(width);
  if (inputTokens.length !== count || outputTokens.length !== count) {
    reject(path, "inputTokens and outputTokens must each contain " + count + " entries");
  }
  const [min, max] = range;
  for (const [index, tokens] of inputTokens.entries()) {
    if (tokens < min || tokens > max) {
      const expected = min === max ? String(min) : min + " to " + max;
      reject(path + ".provenance.inputTokens[" + index + "]", "must contain " + expected + " prompt tokens");
    }
  }
}

export function validateSnapshot(snapshot, machine, panel, { engines, promptTokenRanges }) {
  const path = machine.id + "/" + panel.id;
  checkPublicData(snapshot, path);
  validateShape(snapshot, "result", path);
  if (snapshot.machine !== machine.id || snapshot.model !== panel.id) reject(path, "has mismatched snapshot identity");
  validatePromptStops(panel, promptTokenRanges, path);
  const ids = Object.keys(snapshot.series);
  if (ids[0] !== "vf") reject(path, "must list vf first");
  for (const id of Object.keys(panel.publicCheckpoints ?? {})) {
    if (panel.modality === "text" && !engineFor(panel, engines, id)?.self && !Object.hasOwn(snapshot.series, id)) {
      reject(path + "/" + id, "public checkpoints require an existing text rival series");
    }
  }
  let rivalSeen = false;
  for (const [id, series] of Object.entries(snapshot.series)) {
    const at = path + "/" + id;
    const engine = engineFor(panel, engines, id);
    if (!engine) reject(at, "has an unknown engine");
    if (engine.self && rivalSeen) reject(at, "must precede rival series");
    rivalSeen ||= !engine.self;
    const widths = Object.keys(series.streams);
    if (!widths.length) reject(at, "must contain a stream width");
    if (series.tableOnlyStreams?.some((width) => !widths.includes(width) || series.display !== "curve_and_table")) {
      reject(at, "has invalid table-only stream widths");
    }
    for (const [width, points] of Object.entries(series.streams)) {
      if (!snapshot.series.vf.streams[width]) reject(at + "/" + width, "has no primary series at this width");
      for (const [stop, cell] of Object.entries(points)) {
        const cellPath = at + "/" + width + "/" + stop;
        if (!panel.stops.includes(stop)) reject(cellPath, "has an unknown stop");
        if (engine.self && !seriesStops(panel, id, width).includes(stop)) {
          reject(cellPath, "falls outside the series targets");
        }
        validateCell(cell, machine, panel, engine, cellPath);
        validatePublicCheckpoint(cell.checkpoint, panel, id, cellPath + ".checkpoint");
        if (cell.provenance.source === "external") {
          const { cellDigest, source, ...evidence } = cell.provenance;
          const { engineVersion, checkpoint } = cell;
          const expected = panel.modality === "text"
            ? externalTextCell(
                { kind: "externalText", machine: machine.id, model: panel.id, series: id,
                  engineVersion, checkpoint, streams: Number(width), stop, evidence },
                promptTokenRanges[stop], machine.abortGiB, cellPath,
              )
            : externalImageCell(
                { kind: "externalImage", machine: machine.id, model: panel.id, series: id,
                  engineVersion, checkpoint, streams: Number(width), stop, evidence },
                machine.abortGiB, cellPath,
              );
          if (cell.status !== expected.status || cell.abortReason !== expected.abortReason) {
            reject(cellPath, "has a status or abort reason that differs from external evidence");
          }
          if (!isDeepStrictEqual(cell.metrics, expected.metrics)) reject(cellPath, "has metrics that differ from external evidence");
          if (cellDigest !== expected.provenance.cellDigest) reject(cellPath, "has a digest that differs from external evidence");
        }
        if (panel.modality === "text" && cell.status === "ok" && cell.provenance.source === "measured") {
          const fixed = id === "vf" ? panel.fixedInputTokens?.[stop] : undefined;
          const range = fixed === undefined ? promptTokenRanges[stop] : [fixed, fixed];
          validateTokenEvidence(cell.provenance, width, range, cellPath);
        }
      }
    }
  }
  const headlines = selectHeadline(panel, snapshot, engines);
  for (const width of Object.keys(snapshot.series.vf.streams)) {
    const run = headlines[width];
    if (Object.keys(run ?? {})[0] !== "vf") reject(path + "/" + width, "must have a successful primary headline");
  }
}

function resultPaths(directory) {
  return readdirSync(directory, { withFileTypes: true }).flatMap((entry) => {
    const path = join(directory, entry.name);
    if (entry.isDirectory()) return resultPaths(path);
    if (entry.name.endsWith(".json")) {
      if (!entry.isFile()) reject(path, "must be a regular result file");
      return [path];
    }
    return [];
  });
}

function verifyStore(root, store) {
  const { catalog, results } = store;
  uniqueIds(catalog.machines, "catalog machines");
  const expected = new Set();
  for (const machine of catalog.machines) {
    uniqueIds(machine.panels, machine.id + " panels");
    if (machine.abortGiB > machine.memoryGiB || machine.hwMatch.memoryGiB !== machine.memoryGiB
      || machine.hwMatch.chip !== machine.chip) reject(machine.id, "has inconsistent hardware and memory limits");
    for (const panel of machine.panels) {
      const key = machine.id + "/" + panel.id;
      const path = join(root, "benchmarks", "results", key + ".json");
      expected.add(path);
      if (machine.id === "m5-ultra" && panel.weights === null) reject(key, "must declare weights");
      if (panel.defaultStop && !panel.stops.includes(panel.defaultStop)) reject(key, "has an unknown default stop");
      const pattern = panel.modality === "text" ? /^[1-9]\d*[KM]$/ : /^[1-9]\d*×[1-9]\d*$/;
      if (panel.stops.some((stop) => !pattern.test(stop))) reject(key, "has stop labels for the wrong modality");
      if (panel.methodologyNotes.some((note) => /\p{N}/u.test(note.replace(/\b(?:BF16|FP32)\b/g, "")))) {
        reject(key, "methodology notes must describe methods without benchmark numbers");
      }
      if ((panel.capExcludedStop === undefined) !== (panel.capExcludedSeconds === undefined)
        || panel.capExcludedStop && (panel.modality !== "image" || !pattern.test(panel.capExcludedStop)
          || panel.stops.includes(panel.capExcludedStop))) {
        reject(key, "has an invalid resolution excluded by the wall cap");
      }
      for (const [alias, id] of Object.entries(panel.seriesEngines ?? {})) {
        if (Object.hasOwn(catalog.engines, alias) || !Object.hasOwn(catalog.engines, id) || catalog.engines[id].self) {
          reject(key, "has an invalid rival series alias");
        }
      }
      if (!Object.keys(panel.streamTargets).length) reject(key, "must declare at least one primary stream target");
      validateTargets(panel, panel.streamTargets, key + " streamTargets");
      validateTargets(panel, panel.contextByStream ?? {}, key + " contextByStream");
      for (const [id, targets] of Object.entries(panel.seriesTargets ?? {})) {
        if (id === "vf" || !Object.hasOwn(catalog.engines, id) || !catalog.engines[id].self) reject(key, "has an invalid release series");
        if (!Object.keys(targets).length) reject(key, "must declare widths for " + id);
        validateTargets(panel, targets, key + " " + id + " stream targets");
      }
      for (const [id, widths] of Object.entries(panel.seriesStops ?? {})) {
        const targets = id === "vf" ? panel.streamTargets : panel.seriesTargets?.[id];
        for (const [width, stops] of Object.entries(widths)) {
          const last = targets?.[width];
          const positions = stops.map((stop) => panel.stops.indexOf(stop));
          if (!last || stops.at(-1) !== last || positions.some((at, index) => at < 0 || at <= positions[index - 1])) {
            reject(key, "has invalid sparse stops for " + id + " W=" + width);
          }
        }
      }
      validateSnapshot(results.get(key), machine, panel, catalog);
    }
  }
  for (const file of resultPaths(join(root, "benchmarks", "results"))) {
    if (!expected.has(file)) reject(file, "is an orphan result file");
  }
}

export function readOgStamp(png) {
  if (!png.subarray(0, 8).equals(Buffer.from("89504e470d0a1a0a", "hex"))) throw new Error("Invalid OG PNG signature");
  let stamp;
  for (let offset = 8; offset + 12 <= png.length;) {
    const size = png.readUInt32BE(offset);
    const end = offset + size + 12;
    if (end > png.length) throw new Error("Truncated OG PNG chunk");
    const type = png.toString("latin1", offset + 4, offset + 8);
    if (type === "tEXt") {
      if (crc32(png.subarray(offset + 4, end - 4)) !== png.readUInt32BE(end - 4)) {
        throw new Error("Invalid OG PNG tEXt chunk CRC");
      }
      const body = png.toString("latin1", offset + 8, end - 4);
      const separator = body.indexOf("\0");
      if (separator >= 0 && body.slice(0, separator) === "vesperforge:og") {
        if (stamp !== undefined) throw new Error("Duplicate OG PNG benchmark stamp");
        stamp = body.slice(separator + 1);
      }
    }
    if (type === "IEND" && size === 0 && end === png.length) {
      if (!stamp) throw new Error("Missing OG PNG benchmark stamp");
      return stamp;
    }
    offset = end;
  }
  throw new Error("Missing or malformed OG PNG end chunk");
}

export function checkOg(root = defaultRepoRoot, store = loadBenchmarkStore(root)) {
  const png = readFileSync(join(root, "site", "public", "og.png"));
  if (readOgStamp(png) !== projectBenchmarkView(store).ogReadouts({ mark: MARK, ogTheme: OG_THEME }).key) {
    throw new Error("site/public/og.png benchmark stamp differs from projected readouts");
  }
}

export function releaseGaps(store, releaseTag, scope = {}, reportMissingCheckpoints) {
  validateShape(releaseTag, "releaseTag", "release");
  const gaps = [];
  let matched = false;
  for (const machine of store.catalog.machines) {
    if (scope.machine !== undefined && machine.id !== scope.machine) continue;
    for (const panel of machine.panels) {
      if (scope.model !== undefined && panel.id !== scope.model) continue;
      const result = store.results.get(machine.id + "/" + panel.id);
      const targets = { vf: panel.streamTargets, ...panel.seriesTargets };
      for (const [id, widths] of Object.entries(targets)) {
        if (scope.series !== undefined && id !== scope.series) continue;
        matched = true;
        const series = result?.series[id];
        const unlabeledStops = reportMissingCheckpoints && panel.publicCheckpoints?.[id]?.length ? {} : null;
        for (const width of Object.keys(widths)) {
          for (const stop of seriesStops(panel, id, width)) {
            const cell = series?.streams[width]?.[stop];
            if (cell?.status === "ok" && "v" + cell.engineVersion === releaseTag) {
              if (unlabeledStops && cell.checkpoint === undefined) (unlabeledStops[width] ??= []).push(stop);
              continue;
            }
            gaps.push({ machine: machine.id, model: panel.id, series: id, width, stop,
              reason: cell ? "v" + cell.engineVersion + " " + cell.status : "missing" });
          }
        }
        if (unlabeledStops && Object.keys(unlabeledStops).length) {
          reportMissingCheckpoints(machine.id, panel.id, id, unlabeledStops);
        }
      }
    }
  }
  if (!matched) reject("Release scope", "matches no benchmark series");
  return gaps;
}

export async function checkReleaseTags(store, fetchPage = fetch) {
  const releases = new Set();
  for (let page = 1; ; page++) {
    const url = "https://api.github.com/repos/darkskygit/Vesperforge/releases?per_page=100&page=" + page;
    const response = await fetchPage(url, { headers: { Accept: "application/vnd.github+json" }, signal: AbortSignal.timeout(10000) });
    if (!response.ok) throw new Error("GitHub releases request failed with HTTP " + response.status);
    const rows = await response.json();
    if (!Array.isArray(rows) || (page === 1 && rows.length === 0)) throw new Error("GitHub returned no releases");
    for (const row of rows) {
      if (typeof row?.tag_name !== "string") throw new Error("GitHub release has no tag");
      if (!row.draft) releases.add(row.tag_name);
    }
    if (rows.length < 100) break;
  }
  if (!releases.size) throw new Error("GitHub returned no published releases");
  for (const [path, snapshot] of store.results) {
    for (const [id, series] of Object.entries(snapshot.series)) {
      if (!Object.hasOwn(store.catalog.engines, id) || !store.catalog.engines[id].self) continue;
      for (const [width, points] of Object.entries(series.streams)) {
        for (const [stop, cell] of Object.entries(points)) {
          if (!releases.has("v" + cell.engineVersion)) reject([path, id, width, stop].join("/"), "uses an unknown release");
        }
      }
    }
  }
}

export function verifyBenchmarks(root = defaultRepoRoot) {
  const catalogPath = join(root, "benchmarks", "catalog.json");
  // Validate identities before using catalog values to resolve result paths.
  const catalog = readJson(catalogPath);
  validateCatalog(catalog);
  const store = loadBenchmarkStore(root, catalog);
  verifyStore(root, store);
  for (const machine of projectBenchmarkView(store).machines) {
    for (const model of machine.models) {
      const path = machine.id + "/" + model.id + " note";
      const { summary } = model.scaling.note;
      if (summary.length === 0 || summary.length > summaryLimit) reject(path, "has an invalid summary length");
      checkPublicData(model.scaling.note, path, { note: true });
    }
  }
  checkDocs(root, store);
  checkOg(root, store);
  return store;
}

if (isMain(import.meta.url)) {
  try {
    const args = process.argv.slice(2);
    const status = args[0] === "status";
    if (status) args.shift();
    const { values: { release, online, ...scope } } = parseArgs({
      args,
      options: {
        release: { type: "string" },
        online: { type: "boolean" },
        machine: { type: "string" },
        model: { type: "string" },
        series: { type: "string" },
      },
    });
    if (!release && (status || Object.keys(scope).length)) {
      throw new Error("Usage: node benchmarks/verify.mjs [status] [--release vX.Y.Z [--machine <id>] [--model <id>] [--series <id>]] [--online]");
    }
    const store = verifyBenchmarks();
    if (online) await checkReleaseTags(store);
    console.log("Verified " + store.results.size + " benchmark snapshots, the README summary and OG PNG");
    if (release) {
      const checkpointWarnings = [];
      const collectMissingCheckpoints = (machine, model, series, stopsByWidth) => {
        const route = [machine, model, series].join("/");
        const points = Object.entries(stopsByWidth).map(([width, stops]) => `W=${width} [${stops.join(", ")}]`);
        checkpointWarnings.push(`${route} points without a recorded public checkpoint repository (${points.join(", ")})`);
      };
      const gaps = releaseGaps(store, release, scope, status ? collectMissingCheckpoints : undefined);
      for (const { machine, model, series, width, stop, reason } of gaps) {
        console.log([machine, model, series, "W=" + width, stop].join("/") + " " + reason);
      }
      console.log(release + " has " + gaps.length + " benchmark gaps");
      for (const warning of checkpointWarnings) console.error(warning);
      if (status && gaps.length) process.exitCode = 1;
    }
  } catch (error) {
    process.exitCode = 1;
    console.error(error.message);
  }
}
