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
import { headlineRuns, selectHeadline, summarize } from "./view.mjs";
import { checkDocs, planDocs } from "./sync-docs.mjs";
import { checkOg, checkPublicData, checkReleaseTags, readOgStamp, releaseGaps, validateCatalog, validateCell, validatePublicCheckpoint, validateShape, validateSnapshot, verifyBenchmarks } from "./verify.mjs";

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
  const { ctx, vfVersion, checkpoint, ...metrics } = point("m5-ultra", "q27", "vf", "200K");
  assert.equal(ctx, "200K");
  assert.equal(vfVersion ?? projected("m5-ultra", "q27").seriesVersion.vf, q27.engineVersion);
  assert.equal(checkpoint, q27.checkpoint);
  assert.deepStrictEqual(metrics, q27.metrics);
  assert.equal(q27.provenance.source, "measured");
  const q27Four = series("m5-ultra", "q27", "vf").streams[4]["200K"];
  assert.deepStrictEqual(q27Four.provenance.inputTokens, [199947, 200075, 199528, 190810]);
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

test("every release series has approved public checkpoint candidates", () => {
  const { catalog } = loadBenchmarkStore();
  for (const machine of catalog.machines) {
    for (const panel of machine.panels) {
      for (const series of ["vf", ...Object.keys(panel.seriesTargets ?? {})]) {
        assert.ok(panel.publicCheckpoints?.[series]?.length, `${machine.id}/${panel.id}/${series}`);
      }
    }
  }

  const getPanel = (machine, model) => catalog.machines.find(({ id }) => id === machine)
    .panels.find(({ id }) => id === model);
  for (const [machine, model, checkpoint] of [
    ...["m5-ultra", "m5-max", "m5-pro"].map((id) => [id, "qwen4", "ggml-org/Qwen4-35B-A3B-GGUF"]),
    ["m5-pro", "q27", "unsloth/Qwen3.8-27B-GGUF"],
  ]) {
    const panel = getPanel(machine, model);
    assert.deepStrictEqual(panel.publicCheckpoints.vf_gguf, [checkpoint]);
    validatePublicCheckpoint(checkpoint, panel, "vf_gguf", model);
    assert.throws(() => validatePublicCheckpoint(checkpoint, panel, "vf", model), /not an approved public checkpoint/);
    assert.throws(() => validatePublicCheckpoint(panel.publicCheckpoints.vf[0], panel, "vf_gguf", model),
      /not an approved public checkpoint/);
  }
  assert.deepStrictEqual(getPanel("m5-ultra", "ling32").publicCheckpoints.vf, ["inclusionAI/Ling-3.2-air"]);
});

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
    [{ vf_bf16: ["Owner/Weights"] }, /must name a supported Vesperforge release series/],
    [{ unknown_rival: ["Owner/Weights"] }, /must name a supported Vesperforge release series/],
  ]) {
    panel.publicCheckpoints = allowed;
    assert.throws(() => validateCatalog(sample), error);
  }
  panel.publicCheckpoints = { comfy: ["Owner/Weights"] };
  validateCatalog(sample);
});

test("M5 Ultra checkpoint candidates are scoped to their series and preserve recorded labels", () => {
  const { catalog, results } = loadBenchmarkStore();
  const machine = catalog.machines.find(({ id }) => id === "m5-ultra");
  const { models } = loadBenchmarkView().machines.find(({ id }) => id === machine.id);
  const flash = machine.panels.find(({ id }) => id === "flash");
  const candidates = {
    q27: "Jundot/Qwen3.8-27B-oQ4e-mtp",
    qwen4: "mlx-community/Qwen4-35B-A3B-oQ4e-mtp",
    glm: "Jundot/GLM-5.3-Flash-oQ4e-mtp",
    deepseek41: "ddalcu/DeepSeek-V4.1-Flash-1017-MLX-Serve-iQ-MLX-3.0bpw",
  };
  for (const [id, checkpoint] of Object.entries(candidates)) {
    const panel = machine.panels.find((panel) => panel.id === id);
    validatePublicCheckpoint(checkpoint, panel, "vf", id);
    assert.throws(() => validatePublicCheckpoint(checkpoint, panel, "vf_gguf", id), /not an approved public checkpoint/);
    assert.throws(() => validatePublicCheckpoint(checkpoint, flash, "vf", flash.id), /not an approved public checkpoint/);

    const model = models.find((model) => model.id === id);
    assert.equal(model.checkpoint, panel.checkpoint);
    assert.notEqual(model.seriesCheckpoint?.vf, checkpoint);
    assert.equal(Object.hasOwn(model, "publicCheckpoints"), false);
    const snapshot = results.get(`${machine.id}/${id}`);
    const selected = selectHeadline(panel, snapshot, catalog.engines);
    for (const [width, cells] of Object.entries(snapshot.series.vf.streams)) {
      for (const point of model.scaling[width].vf.filter(Boolean)) {
        assert.equal(point.checkpoint, cells[point.ctx].checkpoint, `${id} ${width}:${point.ctx}`);
      }
      assert.equal(model.runs[width].vf.checkpoint, selected[width].vf.cell.checkpoint);
    }
  }
});

test("the preferred Qwen headline keeps its checkpoint when the longer point has no label", async (t) => {
  const root = fixture(t);
  const catalogFile = join(root, "benchmarks", "catalog.json");
  const catalog = readJson(catalogFile);
  const machine = catalog.machines.find(({ id }) => id === "m5-ultra");
  const panel = machine.panels.find(({ id }) => id === "q27");
  panel.defaultStop = "128K";
  writeJson(catalogFile, catalog);

  const options = { machine: machine.id, model: panel.id };
  const [checkpoint] = q27Checkpoints;
  await ingestReceipt(receipt("128K", { ...options, checkpoint }), { root });
  await ingestReceipt(receipt("200K", options), { root });

  const { models } = loadBenchmarkView(root).machines.find(({ id }) => id === machine.id);
  const model = models.find(({ id }) => id === panel.id);
  assert.equal(model.scaling.defaultStop, "128K");
  assert.equal(model.runs[1].vf.checkpoint, checkpoint);
  const points = model.scaling[1].vf;
  assert.equal(points.find((point) => point?.ctx === "128K").checkpoint, checkpoint);
  assert.equal(Object.hasOwn(points.find((point) => point?.ctx === "200K"), "checkpoint"), false);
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

test("ingest CLI reminds only when it writes successful points without a repository", async (t) => {
  const root = fixture(t);
  const input = join(root, "receipt.json");
  const cli = () => exec(process.execPath, [join(root, "benchmarks", "ingest.mjs"), input]);
  const original = receipt();
  original.cells.push(receipt("64K").cells[0]);
  writeJson(input, original);
  const updated = await cli();
  assert.equal(updated.stdout, "Updated 2 benchmark cells\n");
  assert.equal(updated.stderr, "m5-pro/q27/vf wrote successful points with no recorded public checkpoint repository. " +
    "Pass --checkpoint to tools/bench run after verifying the source.\n");

  assert.deepStrictEqual(await cli(), { stdout: "Updated 0 benchmark cells\n", stderr: "" });
  const result = resultFile(root, "m5-pro", "q27");
  const snapshot = readJson(result);
  snapshot.series.vf.streams[1]["8K"].checkpoint = q27Checkpoints[0];
  writeJson(result, snapshot);
  assert.deepStrictEqual(await cli(), { stdout: "Updated 0 benchmark cells\n", stderr: "" });
  assert.deepStrictEqual(readJson(result), snapshot);

  writeJson(input, receipt("200K", { checkpoint: q27Checkpoints[0] }));
  assert.deepStrictEqual(await cli(), { stdout: "Updated 1 benchmark cells\n", stderr: "" });
  const before = readFileSync(result);
  const invalid = receipt("8K", { releaseTag: "v1.2.4" });
  invalid.cells.push(receipt("200K", { streams: 4, releaseTag: "v1.2.4" }).cells[0]);
  writeJson(input, invalid);
  await assert.rejects(cli(), (error) => {
    assert.match(error.stderr, /falls outside the series targets/);
    assert.doesNotMatch(error.stderr, /Pass --checkpoint/);
    return true;
  });
  assert.deepStrictEqual(readFileSync(result), before);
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
  assert.throws(() => validateSnapshot(snapshot, machine, panel, catalog), /omlx\/1\/8K measured provenance requires a Vesperforge series/);
  assert.throws(() => validateShape({
    checkpoint: q27Checkpoints[0], status: "timeout", memory: null, timeoutSeconds: 900,
    provenance: { source: "legacy_imported_0065b411" },
  }, "cell", "fixture"), /checkpoint is not allowed/);
});

const externalCheckpoint = "Example/Weights";
const externalRoutes = {
  qwen4: { omlx: ["8K", "32K", "128K"], omlx_spec: ["8K", "32K"] },
  q27: { omlx: ["8K", "64K"], inferd: ["8K", "64K"], inferd_fast: ["8K"] },
};

function seedExternalLegacyCell(points, stop) {
  const { checkpoint, ...cell } = points[stop];
  points[stop] = { ...cell, engineVersion: "0.1.0", provenance: { source: "legacy_imported_0065b411" } };
}

function externalFixture(t) {
  const root = fixture(t);
  const file = join(root, "benchmarks", "catalog.json");
  const catalog = readJson(file);
  const max = catalog.machines.find(({ id }) => id === "m5-max");
  for (const [model, series] of Object.entries(externalRoutes)) {
    const panel = max.panels.find(({ id }) => id === model);
    const resultPath = resultFile(root, max.id, model);
    const snapshot = readJson(resultPath);
    panel.publicCheckpoints ??= {};
    for (const [id, stops] of Object.entries(series)) {
      panel.publicCheckpoints[id] = [...new Set([...(panel.publicCheckpoints[id] ?? []), externalCheckpoint])];
      for (const stop of stops) seedExternalLegacyCell(snapshot.series[id].streams[4], stop);
    }
    writeJson(resultPath, snapshot);
  }
  writeJson(file, catalog);
  return root;
}

function externalReceipt(overrides = {}) {
  const identity = {
    kind: "externalText", machine: "m5-max", model: "qwen4", series: "omlx",
    engineVersion: "0.8.6rc1", checkpoint: externalCheckpoint, streams: 4, stop: "8K", ...overrides,
  };
  const lanes = [[0, 2, 5], [0.25, 1.5, 3], [0.5, 6, 8], [0.75, 3.5, 4]].slice(0, identity.streams);
  return { ...identity, evidence: {
    artifactSha256: hash("external artifact"), modelSha256: hash("external model"),
    fixtureSha256: hash("external fixture"), configSha256: hash("external config"),
    clock: "sse", measuredAt: "2026-01-02T03:04:05.123456789Z", wallNs: 9e9,
    peakBytes: 16 * 2 ** 30 + 1024, benchGuardOk: true, swapDeltaMib: 0,
    lanes: lanes.map(([admitted, first, last], index) => ({
      admittedNs: admitted * 1e9, firstNs: first * 1e9, lastNs: last * 1e9,
      inputTokens: Number.parseInt(identity.stop, 10) * 1000 + index * 100, outputTokens: 128, cachedTokens: 0,
    })),
  } };
}

test("external text receipts refresh ten existing W=4 cells and sync exact metrics", async (t) => {
  const root = externalFixture(t);
  const before = loadBenchmarkStore(root);
  const input = externalReceipt();
  const file = join(root, "external.json");
  writeJson(file, input);
  const { stdout, stderr } = await exec(process.execPath, [join(root, "benchmarks", "ingest.mjs"), file, "--sync-docs"]);
  assert.match(stdout, /Updated 1 benchmark cells/);
  assert.equal(stderr, "");
  const unordered = JSON.parse(JSON.stringify(input, (_, value) => value && typeof value === "object" && !Array.isArray(value)
    ? Object.fromEntries(Object.entries(value).reverse()) : value));
  assert.equal(await ingestReceipt(unordered, { root }), 0);
  const initial = verifyBenchmarks(root).results.get("m5-max/qwen4").series.omlx.streams[4]["8K"];
  assert.deepStrictEqual(initial.metrics, {
    prefill: 32600 / 6, decode: 508 / 5.5, memory: 16 + 1024 / 2 ** 30, tg_active: null,
    ttft_min: 1.5, ttft_max: 6, e2e: 8,
  });
  assert.equal(initial.engineVersion, input.engineVersion);
  assert.equal(initial.checkpoint, externalCheckpoint);
  assert.deepStrictEqual(initial.provenance, { source: "external", cellDigest: initial.provenance.cellDigest, ...input.evidence });
  assert.match(initial.provenance.cellDigest, /^[a-f0-9]{64}$/);

  let changed = 1;
  for (const [model, series] of Object.entries(externalRoutes)) {
    for (const [id, stops] of Object.entries(series)) {
      for (const stop of stops) {
        if (model === input.model && id === input.series && stop === input.stop) continue;
        changed += await ingestReceipt(externalReceipt({ model, series: id, stop }), { root, syncDocs: true });
      }
    }
  }
  assert.equal(changed, 10);
  const after = verifyBenchmarks(root);
  assert.doesNotMatch(JSON.stringify(loadBenchmarkView(root)), /artifactSha256|wallNs|cellDigest/);
  for (const [key, snapshot] of before.results) {
    const previous = structuredClone(snapshot);
    const current = after.results.get(key);
    const allowed = key.startsWith("m5-max/") ? externalRoutes[snapshot.model] : undefined;
    for (const [id, stops] of Object.entries(allowed ?? {})) {
      for (const stop of stops) {
        const measured = current.series[id].streams[4][stop];
        assert.equal(measured.provenance.source, "external");
        assert.equal(measured.status, "ok");
        previous.series[id].streams[4][stop] = measured;
      }
    }
    assert.deepStrictEqual(current, previous);
  }
});

function guardedExternalReceipt(overrides, identity = {}) {
  const input = externalReceipt(identity);
  const { lanes, ...evidence } = input.evidence;
  return { ...input, evidence: { ...evidence, benchGuardOk: false, ...overrides } };
}

test("external engine receipts derive active decode only with measured active time", async (t) => {
  const root = externalFixture(t);
  const input = externalReceipt();
  input.evidence.clock = "engine";
  input.evidence.activeDecodeNs = 4e9;
  assert.equal(await ingestReceipt(input, { root, syncDocs: true }), 1);
  assert.equal(await ingestReceipt(input, { root }), 0);

  const { catalog, results } = verifyBenchmarks(root);
  const machine = catalog.machines.find(({ id }) => id === "m5-max");
  const panel = machine.panels.find(({ id }) => id === "qwen4");
  const snapshot = results.get("m5-max/qwen4");
  const point = snapshot.series.omlx.streams[4]["8K"];
  assert.equal(point.metrics.decode, 508 / 5.5);
  assert.equal(point.metrics.tg_active, 127);
  assert.equal(point.provenance.activeDecodeNs, 4e9);

  point.provenance.activeDecodeNs = 5e9;
  assert.throws(() => validateSnapshot(snapshot, machine, panel, catalog), /metrics that differ/);
  point.metrics.tg_active = 508 / 5;
  assert.throws(() => validateSnapshot(snapshot, machine, panel, catalog), /digest that differs/);
});

test("external guard receipts verify and display measured peaks for proven aborts", async (t) => {
  const root = externalFixture(t);
  const { catalog } = loadBenchmarkStore(root);
  const machine = catalog.machines.find(({ id }) => id === "m5-max");
  const panel = machine.panels.find(({ id }) => id === "qwen4");
  const cases = [
    ["8K", 48.5, 0.5, "swap_guard", "48.5 (swap guard)"],
    ["32K", 53.4, 0, "memory_guard", "53.4 (aborted)"],
    ["128K", 53.4, 1, "swap_guard", "53.4 (swap guard)"],
  ];
  const file = resultFile(root, machine.id, panel.id);
  for (const [stop, peakGiB, swapDeltaMib, abortReason] of cases) {
    const peakBytes = Math.round(peakGiB * 2 ** 30);
    const input = guardedExternalReceipt({ peakBytes, swapDeltaMib }, { stop });
    assert.equal(await ingestReceipt(input, { root, syncDocs: true }), 1);
    const saved = readFileSync(file);
    assert.equal(await ingestReceipt(input, { root }), 0);
    assert.deepStrictEqual(readFileSync(file), saved);
    const cell = readJson(file).series.omlx.streams[4][stop];
    assert.deepStrictEqual(cell, {
      status: "aborted", engineVersion: input.engineVersion, checkpoint: input.checkpoint, abortReason,
      memory: peakBytes / 2 ** 30,
      provenance: { source: "external", cellDigest: cell.provenance.cellDigest, ...input.evidence },
    });
  }

  const snapshot = verifyBenchmarks(root).results.get("m5-max/qwen4");
  const view = loadBenchmarkView(root);
  const model = view.machines.find(({ id }) => id === machine.id).models.find(({ id }) => id === panel.id);
  const guide = readFileSync(join(root, "docs", "benchmarks.md"), "utf8").split("\n");
  for (const [stop, , , abortReason, label] of cases) {
    const point = model.scaling[4].omlx[model.scaling.stops.indexOf(stop)];
    assert.deepStrictEqual(point, {
      ctx: stop, aborted: true, memory: snapshot.series.omlx.streams[4][stop].memory,
      ...(abortReason === "swap_guard" ? { abortReason } : {}),
    });
    assert.ok(guide.includes("| " + stop + " | 4 | oMLX `0.8.6rc1` | n/a | n/a | n/a | n/a | n/a | " + label + " |"));
  }
  assert.deepStrictEqual(model.runs[4].omlx, {
    aborted: true, abortReason: "swap_guard", memory: snapshot.series.omlx.streams[4]["128K"].memory, runtimeVersion: "0.8.6rc1",
  });
  const readme = readFileSync(join(root, "README.md"), "utf8");
  assert.ok(readme.includes("| Qwen4-35B-A3B | SafeTensors | 128K | 4 | oMLX `0.8.6rc1` | n/a | n/a | n/a | n/a | 53.4 (swap guard) |"));

  for (const [mutate, error] of [
    [(cell) => { cell.abortReason = "memory_guard"; }, /abort reason that differs/],
    [(cell) => { cell.abortReason = "engine_error"; }, /abortReason is outside the allowed values/],
    [(cell) => { delete cell.memory; }, /memory is required/],
    [(cell) => { cell.memory = null; }, /memory must have type number/],
    [(cell) => { cell.memory += 1 / 2 ** 30; }, /memory that differs from external evidence/],
    [(cell) => { cell.provenance.peakBytes++; }, /memory that differs from external evidence/],
    [(cell) => { cell.metrics = receipt("32K").cells[0].metrics; }, /metrics is not allowed/],
    [(cell) => {
      cell.status = "ok";
      delete cell.abortReason;
      delete cell.memory;
      cell.metrics = receipt("32K").cells[0].metrics;
    }, /benchGuardOk must equal true/],
    [(cell) => { cell.checkpoint = "Example/Other"; }, /not an approved public checkpoint/],
    [(cell) => { cell.provenance.swapDeltaMib = 0; }, /no memory or swap guard violation/],
    [(cell) => { cell.provenance.configSha256 = hash("different config"); }, /digest that differs/],
  ]) {
    const invalid = structuredClone(snapshot);
    mutate(invalid.series.omlx.streams[4]["8K"]);
    assert.throws(() => validateSnapshot(invalid, machine, panel, catalog), error);
  }

  const moved = structuredClone(snapshot);
  moved.series.omlx_spec.streams[4]["32K"] = moved.series.omlx.streams[4]["32K"];
  assert.throws(() => validateSnapshot(moved, machine, panel, catalog), /digest that differs/);
  moved.series.vf.streams[4]["32K"] = moved.series.omlx.streams[4]["32K"];
  assert.throws(() => validateSnapshot(moved, machine, panel, catalog), /vf.*status must equal "ok"/);

  const legacy = { status: "aborted", abortReason: "memory_guard", memory: 53.4,
    provenance: { source: "legacy_imported_0065b411" } };
  assert.throws(() => validateCell(legacy, machine, panel, catalog.engines.omlx, "legacy fixture"), /exceeds the host memory guard/);
  const own = structuredClone(snapshot.series.vf.streams[4]["8K"]);
  own.metrics.memory = 53.4;
  assert.throws(() => validateCell(own, machine, panel, catalog.engines.vf, "self fixture"), /exceeds the host memory guard/);
});

test("external receipts reject invalid scopes, timing, hashes and guards before writing", async (t) => {
  const root = externalFixture(t);
  const file = resultFile(root, "m5-max", "qwen4");
  const before = readFileSync(file);
  const cases = [
    [{ series: "vf" }, /must name a text rival series/],
    [{ model: "moss", series: "mflux" }, /must name a text rival series/],
    [{ stop: "256K" }, /must match an existing result cell/],
    [{ checkpoint: "Example/Other" }, /not an approved public checkpoint/],
    [{ engineVersion: "0.8.6-beta1" }, /engineVersion has an invalid format/],
    [{ streams: "4" }, /streams is outside/],
    [{ cells: [] }, /cells is not allowed/],
    [(x) => { x.evidence.lanes.pop(); }, /must contain 4 lanes/],
    [(x) => { x.evidence.lanes[0].admittedNs = 1; }, /earliest admission to zero/],
    [(x) => { x.evidence.lanes[0].admittedNs = x.evidence.lanes[0].firstNs;
      x.evidence.lanes[1].admittedNs = 0; }, /has invalid timing/],
    [(x) => { x.evidence.lanes[0].lastNs = x.evidence.lanes[0].firstNs; }, /has invalid timing/],
    [(x) => { x.evidence.lanes[2].admittedNs = x.evidence.lanes[1].firstNs; }, /admit every lane before the first token/],
    [(x) => { x.evidence.lanes = x.evidence.lanes.map((lane, index) => ({ ...lane,
      admittedNs: index * 2e9, firstNs: index * 2e9 + 1, lastNs: index * 2e9 + 2,
    })); }, /admit every lane before the first token/],
    [(x) => { x.evidence.wallNs = 7e9; }, /has invalid timing/],
    [(x) => { x.evidence.wallNs = Number.MAX_SAFE_INTEGER + 1; }, /wallNs must have type integer/],
    [(x) => { x.evidence.lanes[0].inputTokens = 24000; }, /must contain 6000 to 12000 prompt tokens/],
    [(x) => { x.evidence.lanes[1].cachedTokens = 1; }, /cachedTokens must equal 0/],
    [(x) => { x.evidence.lanes[0].outputTokens = 127; }, /outputTokens must equal 128/],
    [(x) => { x.evidence.lanes[0].request = "example"; }, /request is not allowed/],
    [(x) => { x.evidence.benchGuardOk = false; }, /benchGuardOk must equal true/],
    [(x) => { x.evidence.swapDeltaMib = 1; }, /swapDeltaMib must equal 0/],
    [(x) => { x.evidence.peakBytes = 0; }, /peakBytes is below its minimum/],
    [(x) => { x.evidence.peakBytes = 64 * 2 ** 30; }, /exceeds the host memory guard/],
    [(x) => { x.evidence.clock = "host"; }, /clock is outside the allowed values/],
    [(x) => { x.evidence.activeDecodeNs = 4e9; }, /clock must equal "engine"/],
    [(x) => { x.evidence.clock = "engine"; x.evidence.activeDecodeNs = 0; }, /activeDecodeNs is below its minimum/],
    [(x) => { x.evidence.clock = "engine"; x.evidence.activeDecodeNs = 1.5; }, /activeDecodeNs must have type integer/],
    [(x) => { x.evidence.clock = "engine"; x.evidence.activeDecodeNs = 5.5e9 + 1; }, /above the interval union/],
    [(x) => { x.evidence.measuredAt = "2026-02-30T03:04:05Z"; }, /valid UTC/],
    [(x) => { x.evidence.configSha256 = "A".repeat(64); }, /configSha256 has an invalid format/],
    [(x) => { x.evidence.cellDigest = hash("fake"); }, /cellDigest is not allowed/],
  ];
  for (const [change, error] of cases) {
    const input = externalReceipt(typeof change === "function" ? {} : change);
    if (typeof change === "function") change(input);
    await assert.rejects(ingestReceipt(input, { root }), error);
  }
  for (const [evidence, error] of [
    [{}, /no memory or swap guard violation/],
    [{ swapDeltaMib: -0.5 }, /swapDeltaMib is below its minimum/],
    [{ swapDeltaMib: 1, lanes: [] }, /lanes is not allowed/],
    [{ swapDeltaMib: 1, clock: "engine", activeDecodeNs: 1 }, /activeDecodeNs is not allowed/],
    [{ swapDeltaMib: 1, abortReason: "engine_error" }, /abortReason is not allowed/],
  ]) {
    await assert.rejects(ingestReceipt(guardedExternalReceipt(evidence), { root }), error);
  }
  assert.deepStrictEqual(readFileSync(file), before);
});

test("external snapshot validation checks provenance roles, metrics and digest", async (t) => {
  const root = externalFixture(t);
  assert.equal(await ingestReceipt(externalReceipt(), { root }), 1);
  const { catalog, results } = loadBenchmarkStore(root);
  const machine = catalog.machines.find(({ id }) => id === "m5-max");
  const panel = machine.panels.find(({ id }) => id === "qwen4");
  const snapshot = results.get("m5-max/qwen4");
  const check = (result) => validateSnapshot(result, machine, panel, catalog);
  for (const [mutate, error] of [
    [(cell) => { cell.memory = cell.metrics.memory; }, /memory is not allowed/],
    [(cell) => { cell.metrics.memory = 53.4; }, /exceeds the host memory guard/],
    [(cell) => { cell.metrics.prefill++; }, /metrics that differ/],
    [(cell) => { cell.provenance.clock = "engine"; }, /digest that differs/],
    [(cell) => { cell.provenance.benchGuardOk = false; }, /benchGuardOk must equal true/],
    [(cell) => { cell.provenance.lanes[1].inputTokens = 24000; }, /prompt tokens/],
    [(cell) => { cell.provenance.lanes[2].admittedNs = 1.5e9; }, /admit every lane before the first token/],
    [(cell) => { cell.provenance.peakBytes = 0; }, /peakBytes is below its minimum/],
    [(cell) => { cell.checkpoint = "Example/Other"; }, /not an approved public checkpoint/],
  ]) {
    const invalid = structuredClone(snapshot);
    mutate(invalid.series.omlx.streams[4]["8K"]);
    assert.throws(() => check(invalid), error);
  }

  const moved = structuredClone(snapshot);
  moved.series.omlx_spec.streams[4]["8K"] = moved.series.omlx.streams[4]["8K"];
  assert.throws(() => check(moved), /digest that differs/);
  moved.series.vf.streams[4]["8K"] = { ...moved.series.omlx.streams[4]["8K"], engineVersion: "0.8.6" };
  assert.throws(() => check(moved), /m5-max\/qwen4\.series\.vf.*provenance/);
  const absent = structuredClone(snapshot);
  delete absent.series.omlx_spec;
  assert.throws(() => check(absent), /public checkpoints require an existing text rival series/);
});

test("external receipt replacement checks release candidates and requires explicit conflict resolution", async (t) => {
  const root = externalFixture(t);
  const file = resultFile(root, "m5-max", "qwen4");
  const previous = readJson(file);
  seedExternalLegacyCell(previous.series.omlx.streams[1], "8K");
  writeJson(file, previous);
  const original = externalReceipt({ streams: 1 });
  assert.equal(await ingestReceipt(original, { root }), 1);
  const updated = structuredClone(original);
  updated.evidence.configSha256 = hash("new config");
  await assert.rejects(ingestReceipt(updated, { root }), /different evidence/);
  await assert.rejects(ingestReceipt(updated, { root, expectedPrev: hash("wrong"), force: true }), /changed since/);
  const digest = readJson(file).series.omlx.streams[1]["8K"].provenance.cellDigest;
  assert.equal(await ingestReceipt(updated, { root, expectedPrev: digest }), 1);
  const release = (engineVersion) => externalReceipt({ streams: 1, engineVersion });
  assert.equal(await ingestReceipt(release("0.8.6rc10"), { root }), 1);
  await assert.rejects(ingestReceipt(release("0.8.6rc2"), { root }), /would downgrade/);
  assert.equal(await ingestReceipt(release("0.8.6"), { root }), 1);
  await assert.rejects(ingestReceipt(release("0.8.6rc10"), { root }), /would downgrade/);
  assert.equal(await ingestReceipt(release("0.8.6rc10"), { root, force: true }), 1);
  assert.equal(await ingestReceipt(release("0.8.6rc10"), { root }), 0);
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
  const catalogPath = join(root, "benchmarks/catalog.json");
  const catalog = readJson(catalogPath);
  catalog.machines.find(({ id }) => id === "m5-ultra").panels.find(({ id }) => id === "qwen4").fixedInputTokens = { "1M": 1040000 };
  writeJson(catalogPath, catalog);
  const resultPath = resultFile(root, "m5-ultra", "qwen4");
  const current = readJson(resultPath);
  for (const cells of Object.values(current.series.vf.streams)) delete cells["1M"];
  writeJson(resultPath, current);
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
  assert.equal(oldStatus.stderr, "m5-pro/q27/vf points without a recorded public checkpoint repository (W=1 [8K, 64K, 200K], W=4 [8K, 64K])\n");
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
  assert.equal(verified.stderr, oldStatus.stderr);
});

test("release status groups successful points that lack a recorded checkpoint for an approved series", async (t) => {
  const root = fixture(t);
  const result = seedLegacyTextCurve(root);
  const cli = (...args) => exec(process.execPath, [join(root, "benchmarks", "verify.mjs"), ...args]);
  const scope = ["--machine", "m5-pro", "--model", "q27"];
  const releaseTag = "v1.2.3";
  const [checkpoint] = q27Checkpoints;
  const syncDocs = { root, syncDocs: true };
  const ingest = (routes, options) => ingestReceipt({
    ...receipt("8K", options),
    cells: routes.flatMap(([streams, stop]) => receipt(stop, { ...options, streams }).cells),
  }, syncDocs);

  await ingest([[1, "8K"], [1, "200K"], [4, "8K"]], { releaseTag });
  await ingest([[1, "64K"]], { releaseTag, checkpoint });
  await ingest([[4, "64K"]], { releaseTag, series: "vf_gguf" });
  const report = await cli("--release", releaseTag, ...scope);
  assert.equal(report.stderr, "");
  await assert.rejects(cli("status", "--release", releaseTag, ...scope), (error) => {
    assert.equal(error.code, 1);
    assert.equal(error.stdout, report.stdout);
    assert.match(error.stdout, /m5-pro\/q27\/vf\/W=4\/64K v1\.2\.2 ok/);
    assert.equal(error.stderr,
      "m5-pro/q27/vf points without a recorded public checkpoint repository (W=1 [8K, 200K], W=4 [8K])\n" +
      "m5-pro/q27/vf_gguf points without a recorded public checkpoint repository (W=4 [64K])\n");
    return true;
  });

  const routes = Object.entries(readJson(result).series.vf.streams).flatMap(([width, points]) =>
    Object.keys(points).map((stop) => [Number(width), stop]));
  const completeTag = "v1.2.4";
  await ingest(routes, { releaseTag: completeTag, checkpoint });
  const complete = await cli("status", "--release", completeTag, ...scope, "--series", "vf");
  assert.match(complete.stdout, /v1\.2\.4 has 0 benchmark gaps/);
  assert.equal(complete.stderr, "");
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

test("external Markdown uses each cell's runtime version once the series records a checkpoint", () => {
  const store = loadBenchmarkStore();
  const machine = store.catalog.machines.find(({ id }) => id === "m5-max");
  const panel = machine.panels.find(({ id }) => id === "q27");
  const { series: results } = store.results.get("m5-max/q27");
  panel.defaultStop = "64K";
  const legacy = {
    inferd: "Old exact label",
    "4:inferd": "Old exact width-four label",
    inferd_fast: "Old fast label",
  };
  panel.readme.readmeRuntime = legacy;
  const provenance = { source: "legacy_imported_0065b411" };
  const finished = (engineVersion) => ({
    status: "ok", engineVersion, provenance,
    metrics: { prefill: 200, decode: 40, memory: 12, tg_active: 39, e2e: 6, ttft_min: 2, ttft_max: 3 },
  });
  results.vf.streams = { 1: { "64K": finished("1.2.3") }, 4: { "64K": finished("1.2.3") } };
  // Seed both rivals from scratch so the comparison starts without published checkpoint labels.
  const exact = { display: "curve_and_table", streams: { 1: {}, 4: {} } };
  const fast = { display: "curve_and_table", streams: { 1: {}, 4: {} } };
  results.inferd = exact;
  results.inferd_fast = fast;
  const cases = [
    { series: exact, name: "inferd exact", width: "1", stop: "8K", version: "6.1.0" },
    { series: exact, name: "inferd exact", width: "1", stop: "64K", version: "6.1.1", readme: legacy.inferd },
    { series: exact, name: "inferd exact", width: "4", stop: "8K", version: "6.2.1", tagged: true },
    { series: exact, name: "inferd exact", width: "4", stop: "64K", version: "6.2.3", readme: legacy["4:inferd"] },
    { series: fast, name: "inferd fast", width: "1", stop: "8K", version: "6.0.1", tagged: true },
    { series: fast, name: "inferd fast", width: "1", stop: "64K", version: "6.0.2", readme: legacy.inferd_fast },
    { series: fast, name: "inferd fast", width: "4", stop: "8K", version: "6.0.3" },
    { series: fast, name: "inferd fast", width: "4", stop: "64K", version: null, stopped: true, readme: legacy.inferd_fast },
  ];
  for (const { series, width, stop, version, stopped } of cases) {
    series.streams[width][stop] = stopped
      ? { status: "aborted", engineVersion: version, abortReason: "memory_guard", memory: 51, provenance }
      : finished(version);
  }

  const project = () => {
    const changed = new Map(planDocs(defaultRepoRoot, store));
    return new Map(["README.md", "docs/benchmarks.md"].map((name) => {
      const file = join(defaultRepoRoot, name);
      return [file, changed.get(file) ?? readFileSync(file, "utf8")];
    }));
  };
  const original = project();
  for (const { series, width, stop, tagged } of cases) {
    if (tagged) series.streams[width][stop].checkpoint = "ExampleOrg/External-Weights";
  }
  const updated = project();
  for (const [file, markdown] of original) {
    const readme = file === join(defaultRepoRoot, "README.md");
    const start = markdown.indexOf("### Apple M5 Max");
    const end = markdown.indexOf("### Apple M5 Pro", start);
    assert.ok(start >= 0 && end > start);
    let section = markdown.slice(start, end);
    for (const { name, width, stop, version, readme: oldRuntime } of cases) {
      if (readme && !oldRuntime) continue;
      const prefix = readme ? "| " + panel.name + " | SafeTensors | " : "| ";
      const route = prefix + stop + " | " + width + " | ";
      const previous = route + (readme ? oldRuntime : name) + " |";
      const next = route + name + (version ? " `" + version + "`" : "") + " |";
      assert.equal(section.split(previous).length, 2, previous);
      section = section.replace(previous, next);
    }
    assert.equal(updated.get(file), markdown.slice(0, start) + section + markdown.slice(end));
  }
});

test("external text engine version ranges use raw cells from every machine and family", async () => {
  const { projectBenchmarkView } = await import("./view.mjs");
  const engines = {
    vf: { name: "Primary", self: true },
    omlx: { name: "oMLX", version: "0.8.4 to 0.8.6rc1" },
    inferd: { name: "inferd exact", family: "inferd" },
    inferd_fast: { name: "inferd fast", family: "inferd" },
    llama: { name: "llama.cpp" },
    unknown: { name: "Unknown", version: "old catalog label" },
    image: { name: "Image runner", version: "2.0.0" },
  };
  const panel = (modality, seriesEngines) => ({
    id: modality, modality, seriesEngines, stops: ["8K", "64K"], seriesFormat: {},
    seriesCheckpoint: {}, methodologyNotes: [],
  });
  const catalog = {
    engines,
    machines: [
      { id: "first", panels: [panel("text"), panel("image")] },
      { id: "second", panels: [panel("text", { exact: "inferd" })] },
    ],
  };
  const cell = (engineVersion, status = "ok") => ({ engineVersion, status });
  const series = (streams) => ({ display: "table_only", streams });
  const snapshot = (rivals) => ({ series: { vf: series({}), ...rivals } });
  const measured = { "8K": cell("0.8.6rc10"), "64K": cell("0.8.6rc2", "aborted") };
  const results = new Map([
    ["first/text", snapshot({
      omlx: series({ 1: { "8K": cell("0.8.4") } }),
      inferd_fast: series({ 4: { "64K": cell("0.7.0", "timeout") } }),
      llama: series({ 1: { "8K": cell("b999", "stalled"), "64K": cell("b1000") } }),
      unknown: series({ 1: { "8K": cell(null), "64K": { status: "aborted" } }, 4: { "8K": cell("") } }),
    })],
    ["first/image", snapshot({
      image: series({ 1: { "1024×1024": cell("8.0.0") } }),
      omlx: series({ 1: { "1024×1024": cell("9.0.0") } }),
    })],
    ["second/text", snapshot({
      omlx: series({ 4: measured }),
      exact: series({ 4: { "8K": cell("0.7.3") } }),
    })],
  ]);

  const versions = ({ engines }) => Object.fromEntries(Object.entries(engines)
    .filter(([, engine]) => engine.version).map(([id, engine]) => [id, engine.version]));
  const before = projectBenchmarkView({ catalog, results });
  assert.deepEqual(versions(before), {
    omlx: "0.8.4 to 0.8.6rc10",
    inferd: "0.7.0 to 0.7.3",
    inferd_fast: "0.7.0 to 0.7.3",
    llama: "b999 to b1000",
    image: "2.0.0",
    exact: "0.7.0 to 0.7.3",
  });
  measured["8K"] = cell("0.8.6");
  const after = projectBenchmarkView({ catalog, results });
  assert.deepEqual(versions(after), { ...versions(before), omlx: "0.8.4 to 0.8.6" });
  assert.equal(catalog.engines.omlx.version, "0.8.4 to 0.8.6rc1");
  assert.equal(catalog.engines.inferd.version, undefined);
});

test("external engine version comparison preserves numeric release ordering and validation", async () => {
  const { compareExternalVersions } = await import("./verify.mjs");
  const path = "example/text/engine/4/8K";
  for (const [one, other, expected] of [
    ["0.8.6", null, 1],
    ["0.8.6", "0.8.6rc10", 1],
    ["0.8.6rc2", "0.8.6rc10", -1],
    ["0.8.6rc2", "0.8.6rc2", 0],
    ["0.10.0rc1", "0.9.10", 1],
    ["b600", "b580", 1],
    ["b580", "b600", -1],
    ["b580", "b580", 0],
    ["master-590-deadbee", "master-580-3f2a1b4", 1],
    ["master-580-3f2a1b4", "master-590-deadbee", -1],
    ["master-580-deadbee", "master-580-3f2a1b4", 0],
  ]) assert.equal(compareExternalVersions(one, other, path), expected);
  assert.throws(() => compareExternalVersions("0.8.6", "b13132", path),
    /example\/text\/engine\/4\/8K has an incomparable previous engine version\. Use --force to replace it/);
  assert.throws(() => compareExternalVersions("master-580-3f2a1b4", "0.24.0", path),
    /example\/text\/engine\/4\/8K has an incomparable previous engine version\. Use --force to replace it/);
});

function externalImageReceipt(overrides = {}) {
  const { evidence: evidenceOverrides, ...identityOverrides } = overrides;
  const identity = {
    kind: "externalImage",
    machine: "m6",
    model: "anima-turbo",
    series: "sdcpp",
    engineVersion: "master-580-3f2a1b4",
    checkpoint: "circlestone-labs/Anima + circlestone-labs/Anima-Base-v1.0-Diffusers",
    streams: 1,
    stop: "512×512",
    ...identityOverrides,
  };
  return {
    ...identity,
    evidence: {
      artifactSha256: hash("sdcpp binary"),
      modelSha256: hash("anima weights"),
      configSha256: hash("sdcpp flash vae-on-cpu 512"),
      measuredAt: "2026-12-18T12:00:00.123456Z",
      wallNs: 18500000000,
      generationNs: 17250000000,
      peakBytes: Math.round(4.8 * 2 ** 30),
      benchGuardOk: true,
      swapDeltaMib: 0,
      ...evidenceOverrides,
    },
  };
}

function guardedExternalImageReceipt(evidenceOverrides, identityOverrides = {}) {
  const input = externalImageReceipt(identityOverrides);
  const { generationNs, ...evidence } = input.evidence;
  return {
    ...input,
    evidence: {
      ...evidence,
      benchGuardOk: false,
      ...evidenceOverrides,
    },
  };
}

test("external image receipts add a new image rival series with ok and aborted cells", async (t) => {
  const root = fixture(t);
  const snapshotPath = join(root, "benchmarks", "results", "m6", "anima-turbo.json");
  const initialSnapshot = readJson(snapshotPath);
  delete initialSnapshot.series.sdcpp;
  writeJson(snapshotPath, initialSnapshot);
  const okInput = externalImageReceipt();
  const file = join(root, "external-image.json");
  writeJson(file, okInput);
  const { stdout, stderr } = await exec(process.execPath, [join(root, "benchmarks", "ingest.mjs"), file, "--sync-docs"]);
  assert.match(stdout, /Updated 1 benchmark cells/);
  assert.equal(stderr, "");
  assert.equal(await ingestReceipt(okInput, { root }), 0);

  const swapAbort = guardedExternalImageReceipt(
    { peakBytes: Math.round(11.9 * 2 ** 30), swapDeltaMib: 12.5 },
    { stop: "1536×1536" },
  );
  const memAbort = guardedExternalImageReceipt(
    { peakBytes: Math.round(13.5 * 2 ** 30), swapDeltaMib: 0 },
    { stop: "2048×2048" },
  );
  assert.equal(await ingestReceipt(swapAbort, { root, syncDocs: true }), 1);
  assert.equal(await ingestReceipt(memAbort, { root, syncDocs: true }), 1);
  assert.equal(await ingestReceipt(memAbort, { root }), 0);

  const verified = verifyBenchmarks(root);
  const snapshot = verified.results.get("m6/anima-turbo");
  assert.deepStrictEqual(Object.keys(snapshot.series), ["vf", "sdcpp"]);

  const okCell = snapshot.series.sdcpp.streams[1]["512×512"];
  assert.equal(okCell.status, "ok");
  assert.equal(okCell.engineVersion, okInput.engineVersion);
  assert.equal(okCell.checkpoint, okInput.checkpoint);
  assert.deepStrictEqual(okCell.metrics, {
    seconds: 17.25,
    memory: okInput.evidence.peakBytes / 2 ** 30,
  });
  assert.deepStrictEqual(okCell.provenance, {
    source: "external",
    cellDigest: okCell.provenance.cellDigest,
    ...okInput.evidence,
  });
  assert.match(okCell.provenance.cellDigest, /^[a-f0-9]{64}$/);

  const swapCell = snapshot.series.sdcpp.streams[1]["1536×1536"];
  assert.equal(swapCell.status, "aborted");
  assert.equal(swapCell.abortReason, "swap_guard");
  assert.equal(swapCell.memory, swapAbort.evidence.peakBytes / 2 ** 30);

  const memCell = snapshot.series.sdcpp.streams[1]["2048×2048"];
  assert.equal(memCell.status, "aborted");
  assert.equal(memCell.abortReason, "memory_guard");
  assert.equal(memCell.memory, memAbort.evidence.peakBytes / 2 ** 30);

  const { catalog } = verified;
  const machine = catalog.machines.find(({ id }) => id === "m6");
  const panel = machine.panels.find(({ id }) => id === "anima-turbo");
  for (const [mutate, error] of [
    [(snap) => { snap.series.sdcpp.streams[1]["512×512"].metrics.seconds += 1; }, /metrics that differ/],
    [(snap) => { snap.series.sdcpp.streams[1]["512×512"].provenance.configSha256 = hash("tampered"); }, /digest that differs/],
    [(snap) => { snap.series.sdcpp.streams[1]["1536×1536"].abortReason = "memory_guard"; }, /abort reason that differs/],
    [(snap) => { snap.series.sdcpp.streams[1]["2048×2048"].memory += 0.1; }, /memory that differs/],
    [(snap) => { snap.series.sdcpp.streams[1]["768×768"] = snap.series.sdcpp.streams[1]["512×512"]; }, /digest that differs/],
  ]) {
    const invalid = structuredClone(snapshot);
    mutate(invalid);
    assert.throws(() => validateSnapshot(invalid, machine, panel, catalog), error);
  }
});

test("external image receipts reject invalid scopes, missing hashes, bad timing and guard violations", async (t) => {
  const root = fixture(t);
  const file = resultFile(root, "m6", "anima-turbo");
  const before = readFileSync(file);
  const cases = [
    [{ series: "vf" }, /must name an image rival series/],
    [{ machine: "m5-max", model: "qwen4", series: "omlx", stop: "512×512" }, /must name an image rival series/],
    [{ stop: "4096×4096" }, /has an unknown stop/],
    [{ streams: 4 }, /streams must equal 1/],
    [{ checkpoint: "Example/Other" }, /not an approved public checkpoint/],
    [{ engineVersion: "0.8.6-beta1" }, /engineVersion has an invalid format/],
    [(x) => { delete x.evidence.artifactSha256; }, /artifactSha256 is required/],
    [(x) => { delete x.evidence.modelSha256; }, /modelSha256 is required/],
    [(x) => { delete x.evidence.configSha256; }, /configSha256 is required/],
    [(x) => { delete x.evidence.generationNs; }, /generationNs is required/],
    [(x) => { x.evidence.generationNs = x.evidence.wallNs + 1; }, /generation time above wall time/],
    [(x) => { x.evidence.peakBytes = 14 * 2 ** 30; }, /exceeds the host memory guard/],
    [(x) => { x.evidence.swapDeltaMib = 0.5; }, /swapDeltaMib must equal 0/],
    [(x) => { x.evidence.cellDigest = hash("fake"); }, /cellDigest is not allowed/],
    [(x) => { x.evidence.source = "external"; }, /source is not allowed/],
  ];
  for (const [change, error] of cases) {
    const input = externalImageReceipt(typeof change === "function" ? {} : change);
    if (typeof change === "function") change(input);
    await assert.rejects(ingestReceipt(input, { root }), error);
  }
  for (const [evidence, error] of [
    [{}, /no memory or swap guard violation/],
    [{ swapDeltaMib: 1, generationNs: 1000 }, /generationNs is not allowed/],
    [{ swapDeltaMib: -1 }, /swapDeltaMib is below its minimum/],
  ]) {
    await assert.rejects(ingestReceipt(guardedExternalImageReceipt(evidence), { root }), error);
  }
  assert.deepStrictEqual(readFileSync(file), before);
});

test("OG fourNote describes each oMLX abort reason", async () => {
  const { projectBenchmarkView, selectHeadline } = await import("./view.mjs");
  const store = loadBenchmarkStore();
  const { catalog, results } = store;
  const [machine] = catalog.machines;
  const panel = machine.panels.find(({ id }) => id === catalog.hero.model);
  const snapshot = results.get(machine.id + "/" + panel.id);
  const { stop } = selectHeadline(panel, snapshot, catalog.engines)[4].omlx;
  const points = snapshot.series.omlx.streams[4];
  const provenance = { source: "legacy_imported_0065b411" };

  for (const [abortReason, memory, expected] of [
    ["memory_guard", null, "oMLX stopped at " + machine.abortGiB + " GiB"],
    ["swap_guard", null, "oMLX hit the swap guard"],
    ["swap_guard", 48.5, "oMLX hit the swap guard at 48.5 GiB"],
    ["engine_error", 48.5, "oMLX stopped after an engine error"],
  ]) {
    points[stop] = { status: "aborted", abortReason, memory, provenance };
    validateSnapshot(snapshot, machine, panel, catalog);
    assert.equal(projectBenchmarkView(store).ogReadouts().fourNote, expected);
  }
});
