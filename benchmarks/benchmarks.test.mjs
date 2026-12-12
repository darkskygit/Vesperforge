import assert from "node:assert/strict";
import { execFile, spawn } from "node:child_process";
import { createHash } from "node:crypto";
import { cpSync, mkdirSync, mkdtempSync, readFileSync, readdirSync, rmSync, writeFileSync } from "node:fs";
import { once } from "node:events";
import { tmpdir } from "node:os";
import { join } from "node:path";
import test from "node:test";
import { pathToFileURL } from "node:url";
import { promisify } from "node:util";
import { crc32 } from "node:zlib";
import * as site from "../site/src/data/index.js";
import { ogReadouts } from "../site/src/data/preview.js";
import { ingestReceipt } from "./ingest.mjs";
import { defaultRepoRoot, formatNumber, loadBenchmarkStore, loadBenchmarkView, readJson, resultFile, seriesStops } from "./project.mjs";
import { withRepositoryLock } from "./storage.mjs";
import { headlineRuns, summarize } from "./view.mjs";
import { checkDocs, planDocs } from "./sync-docs.mjs";
import { checkOg, checkPublicData, checkReleaseTags, readOgStamp, releaseGaps, validateCatalog, validateCell, validateShape, validateSnapshot, verifyBenchmarks } from "./verify.mjs";

const exec = promisify(execFile);
const hash = (value) => createHash("sha256").update(value).digest("hex");
const writeJson = (path, data) => writeFileSync(path, JSON.stringify(data, null, 2) + "\n");

function fixture(t) {
  const root = mkdtempSync(join(tmpdir(), "vf-benchmark-test-"));
  t.after(() => rmSync(root, { recursive: true, force: true }));
  for (const directory of ["docs", "site/public", "site/src"]) mkdirSync(join(root, directory), { recursive: true });
  for (const file of ["benchmarks", "README.md", "docs/benchmarks.md", "site/public/og.png", "site/src/brand.js"]) {
    cpSync(join(defaultRepoRoot, file), join(root, file), { recursive: true });
  }
  return root;
}

function receipt(stop = "8K", options = {}) {
  const {
    machine = "m5-pro", model = "q27", series = "vf", streams = 1,
    releaseTag = "v1.2.3", prefill = 545.3, decode = 25.6, checkpoint,
  } = options;
  const image = stop.includes("×");
  const cell = {
    streams, stop, status: "ok",
    metrics: image ? { seconds: 12.3, memory: 31.5 }
      : { prefill, decode, memory: 31.5, tg_active: 26.8, e2e: 12.1, ttft_min: 8.3, ttft_max: 8.3 },
    swapDeltaMib: 0, benchGuardOk: true, wallSeconds: 15.4, measuredAt: "2026-01-02T03:04:05.678Z",
  };
  if (!image) {
    const size = Number.parseInt(stop, 10) * (stop.endsWith("M") ? 1000000 : 1000);
    cell.inputTokens = options.inputTokens ?? Array.from({ length: streams }, () => size);
    cell.outputTokens = options.outputTokens ?? Array.from({ length: streams }, () => 128);
  }
  const identity = { machine, model, series, releaseTag, tarballSha256: hash("archive"), binarySha256: hash("binary"),
    ...(checkpoint === undefined ? {} : { checkpoint }) };
  cell.cellDigest = hash(JSON.stringify([identity, cell]));
  return { ...identity, cells: [cell] };
}

function seedLegacyTextCurve(root) {
  const { catalog } = loadBenchmarkStore(root);
  const panel = catalog.machines.find(({ id }) => id === "m5-pro").panels.find(({ id }) => id === "q27");
  const file = resultFile(root, "m5-pro", "q27");
  const snapshot = readJson(file);
  const streams = Object.fromEntries(Object.keys(panel.streamTargets).map((width) => [
    width, Object.fromEntries(seriesStops(panel, "vf", width).map((stop) => [
      stop, {
        status: "ok", engineVersion: "1.2.2",
        metrics: receipt(stop, { streams: Number(width) }).cells[0].metrics,
        provenance: { source: "legacy_imported_0065b411" },
      },
    ])),
  ]));
  snapshot.series.vf = { display: "curve_and_table", streams };
  delete snapshot.series.vf_gguf;
  writeJson(file, snapshot);
  return file;
}
test("the file loader and site static imports project the same benchmark view", () => {
  const view = loadBenchmarkView();
  for (const key of ["abortGiB", "catalogExtras", "engines", "hero", "machine", "machines", "models"]) {
    assert.deepStrictEqual(view[key], site[key]);
  }
  assert.deepStrictEqual(view.ogReadouts(), ogReadouts());
  for (const machine of view.machines) {
    for (const panel of machine.models) {
      assert.ok(!Object.hasOwn(panel, "note"));
      assert.ok(panel.scaling.note.summary.length > 0 && panel.scaling.note.summary.length <= 100);
      assert.ok(panel.scaling.note.details.length && panel.scaling.note.details.every((item) => item.trim()));
      for (const bucket of Object.values(panel.runs)) assert.equal(Object.keys(bucket)[0], "vf");
    }
  }
  assert.ok(Object.isFrozen(view.machines[0].models[0].runs[1].vf));
  assert.doesNotMatch(JSON.stringify(view), /provenance|cellDigest|binarySha256|inputTokens|outputTokens/);
});

test("benchmark corrections keep measured data and methods in their declared records", () => {
  const { catalog, results } = verifyBenchmarks();
  const view = loadBenchmarkView();
  const panel = (machine, model) => catalog.machines.find((entry) => entry.id === machine).panels.find((entry) => entry.id === model);
  const series = (machine, model, id) => results.get(machine + "/" + model).series[id];
  const projected = (machine, model) => view.machines.find(({ id }) => id === machine).models.find(({ id }) => id === model);
  const point = (machine, model, id, stop) => {
    const { scaling } = projected(machine, model);
    return scaling[1][id][scaling.stops.indexOf(stop)];
  };
  const q27 = series("m5-ultra", "q27", "vf").streams[1]["200K"];
  const { ctx, vfVersion, ...metrics } = point("m5-ultra", "q27", "vf", "200K");
  assert.equal(ctx, "200K");
  assert.equal(vfVersion ?? projected("m5-ultra", "q27").seriesVersion.vf, q27.engineVersion);
  assert.deepStrictEqual(metrics, q27.metrics);
  assert.equal(q27.provenance.source, "measured");
  const q27Four = series("m5-ultra", "q27", "vf").streams[4]["200K"];
  assert.deepStrictEqual(q27Four.provenance.inputTokens, [200391, 202584, 221849, 221073]);
  assert.deepStrictEqual(q27Four.provenance.outputTokens, [128, 128, 128, 128]);
  assert.doesNotMatch(panel("m5-max", "moss").methodologyNotes.join(" "), /prescaled|FP16/);
  const readme = readFileSync(join(defaultRepoRoot, "README.md"), "utf8");
  for (const [model, stop] of [
    ["anima-base", "1024×1024"], ["anima-turbo", "1024×1024"],
    ["krea2", "1024×1024"], ["moss", "2048×2048"],
  ]) {
    const mflux = series("m5-max", model, "mflux").streams[1][stop];
    const row = point("m5-max", model, "mflux", stop);
    assert.equal(row.res, stop);
    assert.equal(row.aborted, true);
    assert.equal(row.abortReason, mflux.abortReason);
    assert.equal(row.memory ?? null, mflux.memory);
  }
  const sdcpp = series("m5-max", "anima-base", "sdcpp").streams[1];
  assert.deepStrictEqual(point("m5-max", "anima-base", "sdcpp", "1024×1024"),
    { res: "1024×1024", ...sdcpp["1024×1024"].metrics });
  assert.equal(point("m5-max", "anima-base", "sdcpp", "2048×2048").timeout,
    sdcpp["2048×2048"].timeoutSeconds);
  const bf16 = series("m5-pro", "krea2", "mflux_bf16");
  assert.equal(bf16.display, "table_only");
  const { res, ...bf16Metrics } = projected("m5-pro", "krea2").runs[1].mflux_bf16;
  assert.deepStrictEqual(bf16Metrics, bf16.streams[1][res ?? "1024×1024"].metrics);
  const moss = panel("m5-pro", "moss");
  assert.equal(moss.capExcludedSeconds, 1200);
  assert.equal(moss.capExcludedStop, "2048×2048");
  assert.ok(!moss.stops.includes(moss.capExcludedStop));
  for (const snapshot of results.values()) {
    assert.ok(!Object.hasOwn(snapshot, "legacyNoteSummary"));
    assert.ok(!Object.hasOwn(snapshot, "methodologyDetails"));
  }
  const { summary, details } = projected("m5-max", "anima-base").scaling.note;
  const swapMemory = series("m5-max", "anima-base", "mflux").streams[1]["1024×1024"].memory;
  assert.ok([summary, ...details].join(" ").includes("swap guard at " + formatNumber(swapMemory) + " GiB"));
  const readmeRow = readme.split("\n").find((line) =>
    line.startsWith("| M5 Max (64 GiB) | Anima Base, 30 steps |") && line.includes("mflux"));
  assert.ok(readmeRow?.endsWith("| n/a | " + formatNumber(swapMemory) + " (swap guard) |"));
  assert.match(readFileSync(join(defaultRepoRoot, "docs", "benchmarks.md"), "utf8"), /\(benchmark-history\.md\)/);
});

test("format headlines use independent stops within each stream width", () => {
  const view = loadBenchmarkView();
  const { results } = loadBenchmarkStore();
  const max = view.machines[1].models.find((m) => m.id === "qwen4");
  const { vf, vf_gguf } = results.get("m5-max/qwen4").series;
  const ggufStop = max.runs[1].vf_gguf.ctx ?? max.scaling.defaultStop ?? max.scaling.stops.at(-1);
  assert.equal(ggufStop, max.scaling.stops.findLast((stop) => vf_gguf.streams[1][stop]?.status === "ok"));
  assert.equal(max.runs[1].vf_gguf.decode, vf_gguf.streams[1][ggufStop].metrics.decode);
  const fourStop = max.scaling.stops.findLast((stop) => vf.streams[4][stop]?.status === "ok");
  assert.equal(max.runs[4].vf.decode, vf.streams[4][fourStop].metrics.decode);
  const moss = view.machines[0].models.find((m) => m.id === "moss");
  const queue = results.get("m5-ultra/moss").series.vf.streams[4];
  const queueCell = queue[moss.scaling.defaultStop] ?? queue[moss.scaling.stops.findLast((stop) => queue[stop])];
  const { vfVersion: queueVersion, checkpoint: queueCheckpoint, ...queueMetrics } = moss.runs[4].vf;
  assert.deepStrictEqual(queueMetrics, queueCell.metrics);
  assert.equal(queueCheckpoint, queueCell.checkpoint);
  assert.equal(queueVersion ?? moss.seriesVersion.vf, queueCell.engineVersion);
  assert.equal(moss.scaling[4], undefined);
});

test("headlineRuns accepts public scaling and table-only overrides without mutating points", () => {
  const aborted = Object.freeze({ res: "512×512", aborted: true, abortReason: "swap_guard" });
  const first = { res: "512×512", seconds: 3, memory: 5 };
  const last = { res: "1024×1024", seconds: 8, memory: 6 };
  const scaling = { stops: ["512×512", "1024×1024"], 1: { vf: [first, last], comfy: [aborted, null] } };
  const extra = { 1: { diffusers: { seconds: 11, memory: 7 } } };
  assert.equal(site.headlineRuns, headlineRuns);
  assert.deepStrictEqual(headlineRuns(scaling, extra), {
    1: { vf: { seconds: 8, memory: 6 }, comfy: { aborted: true, abortReason: "swap_guard", res: "512×512" }, ...extra[1] },
  });
  assert.deepStrictEqual(aborted, { res: "512×512", aborted: true, abortReason: "swap_guard" });
});

test("summaries prefer comparable finishes and preserve the stops of failed rivals", () => {
  const panel = { modality: "text", seriesFormat: { vf: "SafeTensors", other: "GGUF" } };
  const engines = {
    vf: { self: true }, fast: { name: "Fast" }, slow: { name: "Slow" },
    one: { name: "One" }, two: { name: "Two" }, other: { name: "Other" },
  };
  const ok = (decode) => ({ stop: "128K", cell: { status: "ok", metrics: { decode, memory: 22 } } });
  const stopped = (stop) => ({ stop, cell: { status: "timeout", timeoutSeconds: 900 } });
  const machine = { abortGiB: 52 };
  const entries = { vf: ok(100.001), fast: ok(100), slow: ok(60), one: stopped("32K"), other: ok(200) };
  const { summary: sameStop, details } = summarize(panel, machine, { 4: entries }, engines);
  assert.match(sameStop, /<0\.1% faster than Fast/);
  assert.match([sameStop, ...details].join(" "), /At 32K W=4, One timed out at 900 s/);
  entries.vf = ok(99.999);
  assert.match(summarize(panel, machine, { 4: entries }, engines).summary, /<0\.1% slower than Fast/);
  entries.vf = ok(103);
  assert.match(summarize(panel, machine, { 4: entries }, engines).summary, /3\.0% faster than Fast/);
  entries.vf = ok(100);
  assert.match(summarize(panel, machine, { 4: entries }, engines).summary, /matches Fast/);
  const onlyStopped = { vf: entries.vf, one: entries.one, two: stopped("128K") };
  assert.match(summarize(panel, machine, { 4: onlyStopped }, engines).summary, /^One and Two stopped by 128K W=4\./);
  assert.match(summarize(panel, machine, { 4: { vf: entries.vf, one: entries.one } }, engines).summary,
    /^At 32K W=4, One timed out at 900 s\./);
});

test("repository locks exclude worktrees across TMPDIRs and recover a dead owner", async (t) => {
  const root = fixture(t);
  await exec("git", ["init", "-q", root]);
  await exec("git", ["-C", root, "-c", "user.name=Example", "-c", "user.email=lin@example.com",
    "commit", "--quiet", "--allow-empty", "-m", "Initialize fixture"]);
  const linked = join(root, "linked");
  await exec("git", ["-C", root, "worktree", "add", "--quiet", "--detach", linked, "HEAD"]);
  const firstTmp = join(root, "tmp-a");
  const secondTmp = join(root, "tmp-b");
  mkdirSync(firstTmp);
  mkdirSync(secondTmp);
  const storage = pathToFileURL(join(defaultRepoRoot, "benchmarks/storage.mjs")).href;
  const run = (script, repo) => ["--input-type=module", "-e",
    'import { withRepositoryLock } from ' + JSON.stringify(storage) + '; ' + script, repo];

  const lock = join(root, ".git", "vf-bench.lock");
  const { stdout } = await exec(process.execPath, run(
    "await withRepositoryLock(process.argv[1], () => { console.log(process.pid); process.exit(0) });", root),
  { env: { ...process.env, TMPDIR: firstTmp } });
  const [stale] = readdirSync(lock);
  assert.equal(readJson(join(lock, stale)).pid, Number(stdout));
  assert.ok(Number.isFinite(Date.parse(readJson(join(lock, stale)).startedAt)));

  let closed;
  await withRepositoryLock(root, async () => {
    assert.ok(!readdirSync(lock).includes(stale));
    const child = spawn(process.execPath, run(
      'let entered = false; const done = withRepositoryLock(process.argv[1], () => { entered = true });'
      + ' console.log(entered ? "entered" : "blocked"); await done;', linked),
    { env: { ...process.env, TMPDIR: secondTmp } });
    closed = once(child, "close");
    const [line] = await once(child.stdout, "data");
    assert.equal(String(line).trim(), "blocked");
  });
  assert.deepStrictEqual(await closed, [0, null]);
  assert.deepStrictEqual(readdirSync(lock), []);
});

test("concurrent ingest processes merge different cells and series under one repository lock", async (t) => {
  const root = fixture(t);
  const file = seedLegacyTextCurve(root);
  const { vf, ...rivals } = readJson(file).series;
  const receipts = [receipt("8K"), receipt("64K"), receipt("8K", { series: "vf_gguf" })];
  const inputs = receipts.map((item, index) => {
    const input = join(root, "receipt-" + index + ".json");
    writeJson(input, item);
    return input;
  });
  const outputs = await Promise.all(inputs.map((input) =>
    exec(process.execPath, [join(root, "benchmarks", "ingest.mjs"), input], { cwd: tmpdir() })));
  for (const { stdout } of outputs) assert.match(stdout, /Updated 1 benchmark cells/);
  const { vf: primary, vf_gguf: alternate, ...remaining } = readJson(file).series;
  assert.deepStrictEqual(remaining, rivals);
  assert.deepStrictEqual(primary.streams[4], vf.streams[4]);
  for (const item of receipts) {
    const { streams, stop, cellDigest } = item.cells[0];
    const series = item.series === "vf" ? primary : alternate;
    assert.equal(series.streams[streams][stop].provenance.cellDigest, cellDigest);
  }

});

test("ingest prevents downgrades, conflicts, cross-series writes and partial receipts", async (t) => {
  const root = fixture(t);
  const file = seedLegacyTextCurve(root);
  const original = receipt();
  assert.equal(await ingestReceipt(original, { root }), 1);
  const digest = original.cells[0].cellDigest;
  assert.equal(await ingestReceipt(original, { root, expectedPrev: digest }), 0);
  await assert.rejects(ingestReceipt(receipt("8K", { prefill: 572 }), { root }), /different evidence/);
  await assert.rejects(ingestReceipt(receipt("8K", { prefill: 572 }), { root, expectedPrev: hash("other") }), /changed since/);
  assert.equal(await ingestReceipt(receipt("8K", { prefill: 572 }), { root, expectedPrev: digest }), 1);
  const older = receipt("8K", { releaseTag: "v1.2.2" });
  await assert.rejects(ingestReceipt(older, { root }), /downgrade/);
  assert.equal(await ingestReceipt(older, { root, force: true }), 1);
  await assert.rejects(ingestReceipt(receipt("8K", { series: "omlx" }), { root }), /Vesperforge series/);
  const wrongSeries = receipt();
  wrongSeries.cells[0].series = "vf_gguf";
  await assert.rejects(ingestReceipt(wrongSeries, { root }), /another series/);

  const before = readFileSync(file);
  const badBatch = receipt("64K");
  badBatch.cells.push(receipt("200K", { streams: 4 }).cells[0]);
  await assert.rejects(ingestReceipt(badBatch, { root }), /outside the series targets/);
  assert.deepStrictEqual(readFileSync(file), before);
  const sparse = receipt("32K", { machine: "m5-ultra", model: "qwen4", series: "vf_gguf" });
  await assert.rejects(ingestReceipt(sparse, { root }), /outside the series targets/);
});

const mossCheckpoint = "Comfy-Org/MOSS-Image + OpenMOSS-Team/MOSS-Image-SFT";
const q27Checkpoints = ["Jundot/Qwen3.8-27B-oQ4e-mtp", "mlx-community/Qwen3.8-27B-4bit"];

test("the catalog approves public checkpoints for specific release series", () => {
  const catalog = readJson(join(defaultRepoRoot, "benchmarks", "catalog.json"));
  const machine = catalog.machines.find(({ id }) => id === "m5-ultra");
  const moss = machine.panels.find(({ id }) => id === "moss");
  for (const id of ["m5-pro", "m5-max"]) {
    const panel = catalog.machines.find((entry) => entry.id === id).panels.find((entry) => entry.id === "moss");
    assert.deepStrictEqual(panel.publicCheckpoints.vf, moss.publicCheckpoints.vf);
  }
  const panel = { ...moss, publicCheckpoints: { vf: ["_Org.v1/Weights-2_x-oQ4e-MTP + A/_"] } };
  const sample = { ...catalog, machines: [{ ...machine, panels: [panel] }] };
  validateCatalog(sample);

  for (const [allowed, error] of [
    [{}, /must have more properties/],
    [{ vf: [] }, /must have more items/],
    [{ vf: [""] }, /invalid format/],
    [{ vf: ["https://example.com/Owner/Weights"] }, /invalid format/],
    [{ vf: ["Owner/Weights+Owner/Adapter"] }, /invalid format/],
    [{ vf: ["Owner/Weights\n"] }, /invalid format/],
    [{ vf: ["Owner/Weights."] }, /invalid format/],
    [{ vf: ["Owner-/Weights"] }, /invalid format/],
    [{ vf: ["Owner/-Weights"] }, /invalid format/],
    [{ vf: ["Owner/Édition"] }, /invalid format/],
    [{ vf: ["Owner/Weights", "Owner/Weights"] }, /must have unique items/],
    [{ vf: ["Owner/Weights + Owner/Weights"] }, /repeats a checkpoint repository/],
    [{ vf_bf16: ["Owner/Weights"] }, /must name a Vesperforge release series/],
    [{ comfy: ["Owner/Weights"] }, /must name a Vesperforge release series/],
  ]) {
    panel.publicCheckpoints = allowed;
    assert.throws(() => validateCatalog(sample), error);
  }
});

test("a checkpoint receipt labels only its MOSS queue point", async (t) => {
  const root = fixture(t);
  const options = { machine: "m5-ultra", model: "moss", streams: 4 };
  const stop = "1024×1024";
  const file = resultFile(root, options.machine, options.model);
  const before = readJson(file);
  const previous = loadBenchmarkView(root);
  const input = receipt(stop, { ...options, checkpoint: mossCheckpoint });
  const oldFormat = receipt(stop, options);
  assert.notEqual(input.cells[0].cellDigest, oldFormat.cells[0].cellDigest);
  assert.equal(await ingestReceipt(input, { root, syncDocs: true }), 1);
  assert.equal(await ingestReceipt(input, { root }), 0);

  const store = verifyBenchmarks(root);
  const { series } = store.results.get("m5-ultra/moss");
  assert.equal(series.vf.streams[4][stop].checkpoint, mossCheckpoint);
  assert.deepStrictEqual(series.vf.streams[1], before.series.vf.streams[1]);
  assert.deepStrictEqual(series.comfy, before.series.comfy);
  const after = loadBenchmarkView(root);
  const oldPanel = previous.models.find(({ id }) => id === "moss");
  const panel = after.models.find(({ id }) => id === "moss");
  assert.equal(panel.runs[4].vf.checkpoint, mossCheckpoint);
  assert.deepStrictEqual(panel.runs[4].comfy, oldPanel.runs[4].comfy);
  assert.deepStrictEqual(panel.runs[1], oldPanel.runs[1]);
  assert.deepStrictEqual(panel.scaling, oldPanel.scaling);
  assert.equal(panel.checkpoint, oldPanel.checkpoint);
  assert.deepStrictEqual(panel.seriesCheckpoint, oldPanel.seriesCheckpoint);
  assert.deepStrictEqual(after.models.filter(({ id }) => id !== "moss"),
    previous.models.filter(({ id }) => id !== "moss"));
});

test("a MOSS queue checkpoint requires measured evidence and preserves old receipt replay", async (t) => {
  const root = fixture(t);
  const options = { machine: "m5-ultra", model: "moss", streams: 4 };
  const stop = "1024×1024";
  const file = resultFile(root, options.machine, options.model);
  const original = receipt(stop, options);
  assert.equal(await ingestReceipt(original, { root }), 1);

  const { catalog, results } = loadBenchmarkStore(root);
  const machine = catalog.machines.find(({ id }) => id === options.machine);
  const panel = machine.panels.find(({ id }) => id === options.model);
  const snapshot = results.get(options.machine + "/" + options.model);
  const queue = snapshot.series.vf.streams[4];
  const measured = queue[stop];
  queue[stop] = { ...measured, provenance: { source: "legacy_imported_0065b411" } };
  validateSnapshot(snapshot, machine, panel, catalog);
  queue[stop].checkpoint = mossCheckpoint;
  assert.throws(() => validateSnapshot(snapshot, machine, panel, catalog), /provenance\.source must equal "measured"/);

  queue[stop] = { ...measured, checkpoint: mossCheckpoint };
  writeJson(file, snapshot);
  const annotated = readFileSync(file);
  assert.equal(await ingestReceipt(original, { root }), 0);
  assert.deepStrictEqual(readFileSync(file), annotated);
});

test("mixed checkpoint evidence stays with the exact headline and full table points", async (t) => {
  const root = fixture(t);
  const projectQ27 = () => loadBenchmarkView(root).machines.find(({ id }) => id === "m5-pro")
    .models.find(({ id }) => id === "q27");
  const before = projectQ27();
  const [jundot, community] = q27Checkpoints;
  await ingestReceipt(receipt("8K", { checkpoint: jundot }), { root, syncDocs: true });
  await ingestReceipt(receipt("200K", { checkpoint: community }), { root, syncDocs: true });
  verifyBenchmarks(root);

  const panel = projectQ27();
  assert.equal(panel.runs[1].vf.checkpoint, community);
  assert.equal(panel.runs[4].vf.checkpoint, before.runs[4].vf.checkpoint);
  assert.equal(panel.checkpoint, before.checkpoint);
  assert.deepStrictEqual(panel.seriesCheckpoint, before.seriesCheckpoint);
  const checkpointsByStop = ({ scaling }) => Object.fromEntries(scaling[1].vf.filter(Boolean)
    .map(({ ctx, checkpoint }) => [ctx, checkpoint]));
  assert.deepStrictEqual(checkpointsByStop(panel), { ...checkpointsByStop(before), "8K": jundot, "200K": community });
  assert.deepStrictEqual(panel.scaling[1].vf_gguf, before.scaling[1].vf_gguf);
  assert.deepStrictEqual(panel.scaling[4].vf.map((point) => point?.checkpoint),
    before.scaling[4].vf.map((point) => point?.checkpoint));
  assert.doesNotMatch(JSON.stringify(panel), /publicCheckpoints|provenance|cellDigest/);
});

test("checkpoint annotations survive exact old receipt replay and diverging evidence is rejected", async (t) => {
  const root = fixture(t);
  const file = resultFile(root, "m5-pro", "q27");
  const original = receipt();
  const digest = original.cells[0].cellDigest;
  assert.equal(await ingestReceipt(original, { root }), 1);

  const snapshot = readJson(file);
  snapshot.series.vf.streams[1]["8K"].checkpoint = q27Checkpoints[0];
  writeJson(file, snapshot);
  const annotated = readFileSync(file);
  assert.equal(await ingestReceipt(original, { root }), 0);

  const relabeled = { ...original, checkpoint: q27Checkpoints[1] };
  await assert.rejects(ingestReceipt(relabeled, { root, force: true }), /reuses a digest for different evidence/);
  const altered = structuredClone(original);
  altered.cells[0].metrics.prefill++;
  await assert.rejects(ingestReceipt(altered, { root, expectedPrev: digest }), /reuses a digest for different evidence/);
  await assert.rejects(ingestReceipt(receipt("8K", { checkpoint: q27Checkpoints[1] }), { root }), /different evidence/);
  assert.deepStrictEqual(readFileSync(file), annotated);

  assert.equal(await ingestReceipt(receipt("8K", { releaseTag: "v1.2.4" }), { root }), 1);
  assert.equal(Object.hasOwn(readJson(file).series.vf.streams[1]["8K"], "checkpoint"), false);
});

test("receipts and result cells reject checkpoint labels outside the series allowlist", async (t) => {
  const root = fixture(t);
  const file = resultFile(root, "m5-pro", "q27");
  const before = readFileSync(file);
  for (const [input, error] of [
    [receipt("8K", { checkpoint: q27Checkpoints[0].toLowerCase() }), /not an approved public checkpoint/],
    [receipt("8K", { checkpoint: mossCheckpoint }), /not an approved public checkpoint/],
    [receipt("8K", { series: "vf_gguf", checkpoint: q27Checkpoints[0] }), /not an approved public checkpoint/],
    [receipt("8K", { series: "omlx", checkpoint: q27Checkpoints[0] }), /must name a Vesperforge series/],
    [receipt("8K", { checkpoint: "fixtures/weights" }), /not an approved public checkpoint/],
    [receipt("8K", { checkpoint: "/Users/example/weights" }), /contains private or internal text/],
  ]) {
    await assert.rejects(ingestReceipt(input, { root }), error);
  }
  const nested = receipt();
  nested.cells[0].checkpoint = q27Checkpoints[0];
  await assert.rejects(ingestReceipt(nested, { root }), /checkpoint is not allowed/);
  assert.deepStrictEqual(readFileSync(file), before);

  await ingestReceipt(receipt(), { root });
  const { catalog, results } = loadBenchmarkStore(root);
  const machine = catalog.machines.find(({ id }) => id === "m5-pro");
  const panel = machine.panels.find(({ id }) => id === "q27");
  const snapshot = results.get("m5-pro/q27");
  const measured = snapshot.series.vf.streams[1]["8K"];
  measured.checkpoint = mossCheckpoint;
  assert.throws(() => validateSnapshot(snapshot, machine, panel, catalog), /vf\/1\/8K\.checkpoint is not an approved/);
  delete measured.checkpoint;
  snapshot.series.omlx.streams[1]["8K"] = { ...measured, checkpoint: q27Checkpoints[0] };
  assert.throws(() => validateSnapshot(snapshot, machine, panel, catalog), /omlx\/1\/8K\.checkpoint is not an approved/);
  assert.throws(() => validateShape({
    checkpoint: q27Checkpoints[0], status: "timeout", memory: null, timeoutSeconds: 900,
    provenance: { source: "legacy_imported_0065b411" },
  }, "cell", "fixture"), /checkpoint is not allowed/);
});

test("same-release measured evidence upgrades a legacy cell without weakening conflict checks", async (t) => {
  const root = fixture(t);
  const file = seedLegacyTextCurve(root);
  const legacyCell = readJson(file).series.vf.streams[1]["8K"];
  const version = "v" + legacyCell.engineVersion;
  const input = receipt("8K", { releaseTag: version });
  assert.match(legacyCell.provenance.source, /^legacy_imported_/);
  await assert.rejects(ingestReceipt(receipt("8K", { releaseTag: "v0.0.1" }), { root }), /downgrade/);
  await assert.rejects(ingestReceipt(input, { root, expectedPrev: hash("unknown") }), /changed since/);
  assert.equal(await ingestReceipt(input, { root }), 1);
  const current = readJson(file).series.vf.streams[1]["8K"];
  assert.equal(current.provenance.source, "measured");
  assert.equal(current.provenance.cellDigest, input.cells[0].cellDigest);
  assert.equal(await ingestReceipt(input, { root }), 0);
  await assert.rejects(ingestReceipt(receipt("8K", { releaseTag: version, prefill: 562 }), { root }), /different evidence/);
});

test("self-series schemas, ingest and verification reject every stopped state", async (t) => {
  const root = fixture(t);
  const store = loadBenchmarkStore(root);
  const machine = store.catalog.machines[2];
  const panel = machine.panels.find(({ id }) => id === "q27");
  const failures = [
    { status: "aborted", abortReason: "swap_guard", memory: 49.2 },
    { status: "stalled", stallDetail: "0% GPU", memory: 35.2 },
    { status: "timeout", timeoutSeconds: 900, memory: null },
  ];
  for (const series of ["vf", "vf_gguf", "vf_bf16"]) {
    for (const failure of failures) {
      const input = series === "vf_bf16" ? receipt("1024×1024", { model: "krea2", series }) : receipt("8K", { series });
      const failedReceipt = { ...input, cells: [{ ...input.cells[0], ...failure }] };
      assert.throws(() => validateShape(failedReceipt, "receipt", "fixture"), /status must equal "ok"/);
      const cell = { ...failure, engineVersion: "0.0.35", provenance: { source: "legacy_imported_0065b411" } };
      assert.doesNotThrow(() => validateShape(cell, "cell", "rival fixture"));
      assert.throws(() => validateShape(cell, "selfCell", "self fixture"), /status must equal "ok"/);
      assert.throws(() => validateCell(cell, machine, panel, store.catalog.engines[series], "self fixture"), /status must equal "ok"/);
      await assert.rejects(ingestReceipt(failedReceipt, { root, force: true }), /status must equal "ok"/);
    }
  }
});

test("text token evidence validates the requested stop and each submitted stream", async (t) => {
  const root = fixture(t);
  const opts = { machine: "m5-ultra", model: "qwen4" };
  const shortLane = receipt("32K", { ...opts, streams: 4, inputTokens: [32001, 12000, 32003, 32004] });
  const invalid = [
    [receipt("1M", opts), /must contain 1040000 prompt tokens/],
    [shortLane, /inputTokens\[1\] must contain 24000 to 40960 prompt tokens/],
    [receipt("32K", { ...opts, streams: 4, inputTokens: [32001] }), /must each contain 4 entries/],
    [receipt("32K", { ...opts, streams: 4, outputTokens: [128] }), /must each contain 4 entries/],
    [receipt("32K", { ...opts, outputTokens: [127] }), /outputTokens\[0\] must equal 128/],
    [receipt("32K", { ...opts, inputTokens: { 0: 32000, length: 1 } }), /inputTokens must have type array/],
    [receipt("32K", { ...opts, inputTokens: [32000.5] }), /inputTokens\[0\] must have type integer/],
    [receipt("32K", { ...opts, inputTokens: new Array(1) }), /inputTokens\[0\] must have type integer/],
    [receipt("32K", { ...opts, inputTokens: [0] }), /inputTokens\[0\] is below its minimum/],
  ];
  const file = resultFile(root, opts.machine, opts.model);
  const before = readFileSync(file);
  for (const [item, error] of invalid) await assert.rejects(ingestReceipt(item, { root }), error);
  const missing = receipt("32K", opts);
  delete missing.cells[0].outputTokens;
  await assert.rejects(ingestReceipt(missing, { root }), /outputTokens is required/);
  assert.deepStrictEqual(readFileSync(file), before);
  const exact = receipt("1M", { ...opts, inputTokens: [1040000] });
  assert.equal(await ingestReceipt(exact, { root }), 1);
  const gguf = receipt("1M", { ...opts, series: "vf_gguf", inputTokens: [950000] });
  assert.equal(await ingestReceipt(gguf, { root }), 1);
  const upperBound = receipt("1M", { ...opts, series: "vf_gguf", inputTokens: [1048576], releaseTag: "v1.2.4" });
  assert.equal(await ingestReceipt(upperBound, { root }), 1);
  const snapshot = readJson(file);
  assert.deepStrictEqual(snapshot.series.vf.streams[1]["1M"].provenance.inputTokens, [1040000]);
  assert.deepStrictEqual(snapshot.series.vf_gguf.streams[1]["1M"].provenance.inputTokens, [1048576]);
  assert.deepStrictEqual(snapshot.series.vf_gguf.streams[1]["1M"].provenance.outputTokens, [128]);
  snapshot.series.vf.streams[1]["1M"].provenance.inputTokens = [1000000];
  writeJson(file, snapshot);
  assert.throws(() => verifyBenchmarks(root), /must contain 1040000 prompt tokens/);
});

test("images, stopped cells and legacy provenance reject token evidence", async (t) => {
  const root = fixture(t);
  const image = receipt("1024×1024", { machine: "m5-pro", model: "krea2" });
  const withTokens = { ...image, cells: [{ ...image.cells[0], inputTokens: [8000], outputTokens: [128] }] };
  await assert.rejects(ingestReceipt(withTokens, { root }), /inputTokens is not allowed/);
  assert.equal(await ingestReceipt(image, { root }), 1);
  const stored = readJson(resultFile(root, "m5-pro", "krea2")).series.vf.streams[1]["1024×1024"];
  assert.ok(!Object.hasOwn(stored.provenance, "inputTokens"));
  const provenance = { ...stored.provenance, inputTokens: [8000], outputTokens: [128] };
  assert.throws(() => validateShape({ ...stored, provenance }, "cell", "image"), /inputTokens is not allowed/);
  assert.throws(() => validateShape({ status: "timeout", timeoutSeconds: 900, memory: null, provenance }, "cell", "stop"),
    /inputTokens is not allowed/);
  const legacy = readJson(resultFile(root, "m5-pro", "q27")).series.vf.streams[1]["8K"];
  assert.throws(() => validateShape({
    ...legacy, provenance: { ...legacy.provenance, inputTokens: [8000], outputTokens: [128] },
  }, "cell", "legacy"), /inputTokens is not allowed/);
});

test("ingest checks evidence and scans decoded keys and values for private text", async (t) => {
  const root = fixture(t);
  const mutations = [
    [(x) => { x.cells[0].swapDeltaMib = 0.1; }, /swapDeltaMib/],
    [(x) => { x.cells[0].benchGuardOk = false; }, /benchGuardOk/],
    [(x) => { x.cells[0].metrics.memory = 52.1; }, /memory guard/],
    [(x) => { x.cells[0].metrics.memory = true; }, /metrics.memory/],
    [(x) => { x.cells[0].metrics.prefill = Infinity; }, /metrics.prefill/],
    [(x) => { x.cells[0].metrics.tg_active = 1; }, /active decode/],
    [(x) => { x.cells[0].metrics.ttft_max = 13; }, /TTFT and E2E/],
    [(x) => { x.cells[0].measuredAt = "2026-02-30T03:04:05Z"; }, /valid UTC/],
    [(x) => { x.cells[0].timeoutSeconds = 900; }, /timeoutSeconds/],
    [(x) => { x.tarballSha256 = "bad"; }, /tarballSha256/],
  ];
  for (const [mutate, pattern] of mutations) {
    const item = receipt();
    mutate(item);
    await assert.rejects(ingestReceipt(item, { root }), pattern);
  }
  for (const value of ["/\u0055sers/example", "/home/example", "/Volumes/example", "/private/var/run/log", "/var/folders/xy/test", ".stillfail", "lin@example.com", "Resilio Sync", "abliterated", "·", "a;b", "a—b", "a–b", "a•b", "a⋅b", "192.168.0.2", "172.31.0.2", "100.64.0.10", "[fc00::1]", "[::ffff:0a00:0001]"]) {
    assert.throws(() => checkPublicData({ safe: [value] }, "fixture"), /private or internal|disallowed punctuation/);
    assert.throws(() => checkPublicData({ [value]: "safe" }, "fixture"), /private or internal|disallowed punctuation/);
  }
  assert.doesNotThrow(() => checkPublicData({ software: "0.0.35 and 8.8.8.8", missing: "—" }, "fixture"));
  assert.throws(() => checkPublicData({ methodologyNotes: ["Each cohort uses NAX."] }, "fixture"), /internal benchmark terminology/);
  assert.throws(() => checkPublicData({ contextNote: "–" }, "fixture"), /disallowed punctuation/);
});

test("ingest advances a complete release curve, syncs both documents and clears scoped status", async (t) => {
  const root = fixture(t);
  const result = seedLegacyTextCurve(root);
  const cli = (name, ...args) => exec(process.execPath, [join(root, "benchmarks", name + ".mjs"), ...args], { cwd: tmpdir() });
  const scope = ["--machine", "m5-pro", "--model", "q27", "--series", "vf"];
  const oldTag = "v1.2.3";
  const newTag = "v1.2.4";
  const routes = Object.entries(readJson(result).series.vf.streams).flatMap(([width, points]) =>
    Object.keys(points).map((stop) => [Number(width), stop]));
  const input = join(root, "receipt.json");
  const collect = (releaseTag, prefill, decode) => {
    const cells = routes.flatMap(([streams, stop]) => receipt(stop, { streams, releaseTag, prefill, decode }).cells);
    writeJson(input, { ...receipt("8K", { releaseTag }), cells });
  };
  const note = () => loadBenchmarkView(root).machines.find(({ id }) => id === "m5-pro")
    .models.find(({ id }) => id === "q27").scaling.note;

  collect(oldTag, 654.3, 23.4);
  await cli("ingest", input, "--sync-docs");
  const before = note();
  const oldStatus = await cli("verify", "status", "--release", oldTag, ...scope);
  assert.ok(oldStatus.stdout.includes(oldTag + " has 0 benchmark gaps"));
  const report = await cli("verify", "--release", newTag, ...scope);
  const gapLines = report.stdout.split("\n").slice(1, -2);
  assert.deepStrictEqual(gapLines, routes.map(([width, stop]) => `m5-pro/q27/vf/W=${width}/${stop} ${oldTag} ok`));
  await assert.rejects(cli("verify", "status", "--release", newTag, ...scope), (error) => {
    assert.equal(error.code, 1);
    assert.ok(error.stdout.includes(newTag + " has " + routes.length + " benchmark gaps"));
    assert.equal(error.stdout, report.stdout);
    return true;
  });

  collect(newTag, 765.4, 21.7);
  const ingest = await cli("ingest", input, "--sync-docs");
  assert.ok(ingest.stdout.includes("Updated " + routes.length + " benchmark cells"));
  await cli("sync-docs", "--check");
  const current = readJson(result).series.vf.streams;
  for (const { streams, stop, metrics, cellDigest } of readJson(input).cells) {
    assert.equal(current[streams][stop].engineVersion, newTag.slice(1));
    assert.equal(current[streams][stop].provenance.cellDigest, cellDigest);
    assert.deepStrictEqual(current[streams][stop].metrics, metrics);
  }
  const after = note();
  assert.notDeepStrictEqual(after, before);
  assert.ok([after.summary, ...after.details].join(" ").includes("21.7 tok/s"));
  assert.match(readFileSync(join(root, "README.md"), "utf8"),
    /\| Qwen3\.8-27B \| SafeTensors \| 64K \| 4 \| Vesperforge \| 765\.4 \| 21\.7 \(26\.8\) \|/);
  assert.match(readFileSync(join(root, "docs/benchmarks.md"), "utf8"),
    /\| 64K \| 4 \| Vesperforge \(SafeTensors\) \| 8\.3 \| 8\.3 \| 12\.1 \| 26\.8 \| 21\.7 \| 31\.5 \|/);
  const verified = await cli("verify", "status", "--release", newTag, ...scope);
  assert.ok(verified.stdout.includes(newTag + " has 0 benchmark gaps"));
});

test("sync checks both document anchors before writing results", async (t) => {
  const root = fixture(t);
  const result = seedLegacyTextCurve(root);
  await ingestReceipt(receipt("64K", { streams: 4 }), { root, syncDocs: true });
  assert.doesNotThrow(() => checkDocs(root));
  const doc = join(root, "docs/benchmarks.md");
  const content = readFileSync(doc, "utf8");
  const { vf, comfy } = readJson(resultFile(root, "m5-ultra", "moss")).series;
  const moss = vf.streams[4]["1024×1024"].metrics;
  const rival = comfy.streams[4]["1024×1024"].metrics;
  const row = "| 1024×1024 | " + [moss.seconds, moss.memory, rival.seconds, rival.memory].map(formatNumber).join(" | ") + " |";
  assert.ok(content.includes(row));
  writeFileSync(doc, content.replace(row, "| invalid generated row |"));
  assert.throws(() => checkDocs(root), /docs\/benchmarks\.md/);
  writeFileSync(doc, content.replace("<!-- /benchmarks:moss-image-scaling -->", ""));
  const readme = join(root, "README.md");
  const previous = [readFileSync(result), readFileSync(readme)];
  assert.throws(() => planDocs(root), /missing paired/);
  await assert.rejects(ingestReceipt(receipt("64K"), { root, syncDocs: true }), /missing paired/);
  assert.deepStrictEqual([readFileSync(result), readFileSync(readme)], previous);
});

test("the PNG check detects stale figures and malformed chunks", (t) => {
  const root = fixture(t);
  const file = join(root, "site/public/og.png");
  const png = readFileSync(file);
  const stamp = readOgStamp(png);
  assert.equal(stamp, loadBenchmarkView(root).ogReadouts().key);
  assert.throws(() => readOgStamp(png.subarray(0, png.length - 1)), /OG PNG/);
  const changed = Buffer.from(png);
  const content = changed.indexOf(Buffer.from(stamp, "latin1"));
  const type = content - Buffer.byteLength("vesperforge:og\0tEXt");
  const end = content + Buffer.byteLength(stamp, "latin1");
  changed[content] ^= 1;
  assert.throws(() => readOgStamp(changed), /tEXt chunk CRC/);
  changed.writeUInt32BE(crc32(changed.subarray(type, end)), end);
  writeFileSync(file, changed);
  assert.throws(() => checkOg(root), /differs from projected readouts/);
  const { key, ...readouts } = loadBenchmarkView(root).ogReadouts({ mark: "b", ogTheme: "z" });
  assert.equal(key, stamp.replace(/^mark=[^;]+;og=[^;]+;/, "mark=b;og=z;"));
  assert.deepStrictEqual(readouts, Object.fromEntries(Object.entries(ogReadouts()).filter(([key]) => key !== "key")));
});

test("release status catches missing entire curves, reporting each eligible stop", async () => {
  const store = loadBenchmarkStore();
  const snapshot = store.results.get("m5-pro/qwen4");
  delete snapshot.series.vf_gguf;
  const release = "v1.2.3";
  const gaps = releaseGaps(store, release);
  const missing = gaps.filter((g) => g.machine === "m5-pro" && g.model === "qwen4" && g.series === "vf_gguf");
  assert.deepStrictEqual(missing.map((g) => [g.width, g.stop, g.reason]), [
    ["1", "8K", "missing"], ["1", "32K", "missing"], ["1", "128K", "missing"], ["1", "256K", "missing"],
    ["4", "8K", "missing"], ["4", "32K", "missing"], ["4", "128K", "missing"],
  ]);
  const sparse = { machine: "m5-ultra", model: "qwen4", series: "vf_gguf" };
  delete store.results.get("m5-ultra/qwen4").series.vf_gguf;
  const missingSparse = releaseGaps(store, release, sparse);
  assert.deepStrictEqual(missingSparse.map((g) => [g.width, g.stop]), [    ["1", "8K"], ["1", "128K"], ["1", "1M"], ["4", "8K"], ["4", "128K"], ["4", "1M"],
  ]);

  assert.ok(missingSparse.every((gap) => gap.reason === "missing"));
  assert.ok(!gaps.some((g) => g.machine === "m5-ultra" && g.model === "inkling2" && g.width === "4" && g.stop === "1M"));
  assert.ok(!gaps.some((g) => g.machine === "m5-pro" && g.model === "moss" && g.stop === "2048×2048"));
  const tool = join(defaultRepoRoot, "benchmarks", "verify.mjs");
  await assert.rejects(exec(process.execPath, [tool, "status", "--release", release, "--model", "unknown"]),
    /matches no benchmark series/);
});

test("release status reports only the configured table-only queue stop", () => {
  const store = loadBenchmarkStore();
  const scope = { machine: "m5-ultra", model: "moss", series: "vf" };
  const queueGaps = () => releaseGaps(store, "v1.2.3", scope).filter(({ width }) => width === "4");
  const expected = { ...scope, width: "4", stop: "1024×1024" };
  const queue = store.results.get("m5-ultra/moss").series.vf.streams[4];
  const oldVersion = queue["1024×1024"].engineVersion;
  assert.deepStrictEqual(queueGaps(), [{ ...expected, reason: "v" + oldVersion + " ok" }]);
  delete queue["1024×1024"];
  assert.deepStrictEqual(queueGaps(), [{ ...expected, reason: "missing" }]);
});

test("a table-only queue refresh clears its single gap and keeps the row in the tables", async (t) => {
  const root = fixture(t);
  const scope = { machine: "m5-ultra", model: "moss", series: "vf" };
  const options = { ...scope, streams: 4 };
  const file = resultFile(root, scope.machine, scope.model);
  const before = readJson(file);
  const stop = "1024×1024";
  const offScope = "768×768";
  await assert.rejects(ingestReceipt(receipt(offScope, options), { root }), /outside the series targets/);
  await assert.rejects(ingestReceipt(receipt(stop, { ...options, machine: "m5-max" }), { root }),
    /outside the series targets/);
  assert.deepStrictEqual(readJson(file), before);

  const invalid = structuredClone(before);
  invalid.series.vf.streams[4][offScope] = invalid.series.vf.streams[4][stop];
  writeJson(file, invalid);
  assert.throws(() => verifyBenchmarks(root), /moss\/vf\/4\/768×768 falls outside the series targets/);
  writeJson(file, before);

  const input = receipt(stop, options);
  assert.equal(await ingestReceipt(input, { root, syncDocs: true }), 1);
  const store = verifyBenchmarks(root);
  const snapshot = store.results.get("m5-ultra/moss");
  const changed = snapshot.series.vf.streams[4][stop];
  assert.equal(changed.engineVersion, input.releaseTag.slice(1));
  assert.deepStrictEqual(snapshot.series.vf.streams[1], before.series.vf.streams[1]);
  assert.deepStrictEqual(snapshot.series.vf.tableOnlyStreams, ["4"]);
  assert.deepStrictEqual(snapshot.series.comfy, before.series.comfy);
  assert.ok(releaseGaps(store, input.releaseTag, scope).every(({ width }) => width === "1"));

  const model = loadBenchmarkView(root).models.find(({ id }) => id === "moss");
  assert.deepStrictEqual(model.runs[4].vf, { ...changed.metrics, vfVersion: changed.engineVersion });
  assert.deepStrictEqual(model.runs[4].comfy, before.series.comfy.streams[4][stop].metrics);
  assert.equal(model.scaling[4], undefined);
  const guide = readFileSync(join(root, "docs", "benchmarks.md"), "utf8");
  const rival = model.runs[4].comfy;
  const row = "| " + [stop, ...[changed.metrics.seconds, changed.metrics.memory, rival.seconds, rival.memory].map(formatNumber)]
    .join(" | ") + " |";
  assert.ok(guide.includes(row));
});

test("verification refuses numerical methodology notes and orphan snapshots", (t) => {
  const root = fixture(t);
  const catalogFile = join(root, "benchmarks", "catalog.json");
  const catalog = readJson(catalogFile);
  const panel = catalog.machines[0].panels[0];
  panel.methodologyNotes.push("Throughput reached 2,000 tok/s.");
  writeJson(catalogFile, catalog);
  assert.throws(() => verifyBenchmarks(root), /without benchmark numbers/);
  panel.methodologyNotes.pop();
  writeJson(catalogFile, catalog);
  const orphan = join(root, "benchmarks", "results", "orphan.json");
  writeJson(orphan, {});
  assert.throws(() => verifyBenchmarks(root), /orphan result/);
});

test("online release verification checks multiple pages and fails closed on an empty response", async () => {
  const store = loadBenchmarkStore();
  const versions = new Set();
  for (const { series } of store.results.values()) {
    for (const [id, entry] of Object.entries(series)) {
      if (!store.catalog.engines[id]?.self) continue;
      for (const points of Object.values(entry.streams)) {
        for (const { engineVersion } of Object.values(points)) versions.add("v" + engineVersion);
      }
    }
  }
  const first = Array.from({ length: 100 }, (_, index) => ({ tag_name: "v1.0." + index, draft: false }));
  const last = [...versions].map((version) => ({ tag_name: version, draft: false }));
  const pages = [];
  await checkReleaseTags(store, async (url) => {
    const page = new URL(url).searchParams.get("page");
    pages.push(page);
    return Response.json(page === "1" ? first : last);
  });
  assert.deepStrictEqual(pages, ["1", "2"]);
  await assert.rejects(checkReleaseTags(store, async () => Response.json([])), /no releases/);
});
