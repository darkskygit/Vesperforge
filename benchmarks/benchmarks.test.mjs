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
import { defaultRepoRoot, loadBenchmarkStore, loadBenchmarkView, readJson, resultFile } from "./project.mjs";
import { withRepositoryLock } from "./storage.mjs";
import { headlineRuns, summarize } from "./view.mjs";
import { checkDocs, planDocs } from "./sync-docs.mjs";
import { checkOg, checkPublicData, checkReleaseTags, readOgStamp, releaseGaps, validateCell, validateShape, verifyBenchmarks } from "./verify.mjs";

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
    machine = "m5-pro", model = "q27", series = "vf", streams = 1, releaseTag = "v0.0.35", prefill = 545.3,
  } = options;
  const cell = {
    streams, stop, status: "ok",
    metrics: { prefill, decode: 25.6, memory: 31.5, tg_active: 26.8, e2e: 12.1, ttft_min: 8.3, ttft_max: 8.3 },
    swapDeltaMib: 0, benchGuardOk: true, wallSeconds: 15.4, measuredAt: "2026-01-02T03:04:05.678Z",
    cellDigest: hash(JSON.stringify([machine, model, series, streams, stop, releaseTag, prefill])),
  };
  return { machine, model, series, releaseTag, tarballSha256: hash("archive"), binarySha256: hash("binary"), cells: [cell] };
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
  assert.doesNotMatch(JSON.stringify(view), /provenance|cellDigest|binarySha256/);
});

test("benchmark corrections keep measured data and methods in their declared records", () => {
  const { catalog, results } = verifyBenchmarks();
  const panel = (machine, model) => catalog.machines.find((entry) => entry.id === machine).panels.find((entry) => entry.id === model);
  const series = (machine, model, id) => results.get(machine + "/" + model).series[id];
  const q27 = series("m5-ultra", "q27", "vf").streams[1]["200K"];
  assert.equal(q27.engineVersion, "0.0.35");
  assert.equal(q27.metrics.tg_active, 46.8);
  assert.equal(q27.provenance.source, "measured");
  assert.doesNotMatch(panel("m5-max", "moss").methodologyNotes.join(" "), /prescaled|FP16/);
  for (const [model, stop, memory] of [
    ["anima-base", "1024×1024", 49.2], ["anima-turbo", "1024×1024", 49.2],
    ["krea2", "1024×1024", null], ["moss", "2048×2048", null],
  ]) {
    const mflux = series("m5-max", model, "mflux").streams[1][stop];
    assert.deepStrictEqual([mflux.status, mflux.abortReason, mflux.memory], ["aborted", "swap_guard", memory]);
  }
  const sdcpp = series("m5-max", "anima-base", "sdcpp").streams[1];
  assert.deepStrictEqual(sdcpp["1024×1024"].metrics, { seconds: 92.1, memory: 4.7 });
  assert.equal(sdcpp["2048×2048"].status, "timeout");
  assert.equal(sdcpp["2048×2048"].timeoutSeconds, 900);
  const bf16 = series("m5-pro", "krea2", "mflux_bf16");
  assert.equal(bf16.display, "table_only");
  assert.deepStrictEqual(bf16.streams[1]["1024×1024"].metrics, { seconds: 83.6, memory: 50 });
  const moss = panel("m5-pro", "moss");
  assert.equal(moss.capExcludedSeconds, 1200);
  assert.equal(moss.capExcludedStop, "2048×2048");
  assert.ok(!moss.stops.includes(moss.capExcludedStop));
  let records = 0;
  for (const snapshot of results.values()) {
    assert.ok(!Object.hasOwn(snapshot, "legacyNoteSummary"));
    assert.ok(!Object.hasOwn(snapshot, "methodologyDetails"));
    for (const { streams } of Object.values(snapshot.series)) {
      for (const points of Object.values(streams)) records += Object.keys(points).length;
    }
  }
  assert.equal(records, 420);
  const model = loadBenchmarkView().machines[1].models.find((m) => m.id === "anima-base");
  assert.match(model.scaling.note.summary, /as fast as stable-diffusion\.cpp/);
  assert.match(model.scaling.note.details.join(" "), /swap guard at 49\.2 GiB/);
  assert.match(readFileSync(join(defaultRepoRoot, "README.md"), "utf8"), /\| n\/a \| 49\.2 \(swap guard\) \|/);
  assert.match(readFileSync(join(defaultRepoRoot, "docs", "benchmarks.md"), "utf8"), /\(benchmark-history\.md\)/);
});

test("format headlines use independent stops within each stream width", () => {
  const view = loadBenchmarkView();
  const max = view.machines[1].models.find((m) => m.id === "qwen4");
  assert.equal(max.runs[1].vf_gguf.ctx, "128K");
  assert.equal(max.runs[1].vf_gguf.decode, 69.5);
  assert.equal(max.runs[4].vf.decode, 229.2);
  const moss = view.machines[0].models.find((m) => m.id === "moss");
  assert.deepStrictEqual(moss.runs[4].vf, { seconds: 64.2, memory: 23.3, vfVersion: "0.0.17" });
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
  const receipts = [receipt("8K"), receipt("64K"), receipt("8K", { series: "vf_gguf" })];
  const inputs = receipts.map((item, index) => {
    const input = join(root, "receipt-" + index + ".json");
    writeJson(input, item);
    return input;
  });
  const outputs = await Promise.all(inputs.map((input) =>
    exec(process.execPath, [join(root, "benchmarks", "ingest.mjs"), input], { cwd: tmpdir() })));
  for (const { stdout } of outputs) assert.match(stdout, /Updated 1 benchmark cells/);
  const snapshot = readJson(resultFile(root, "m5-pro", "q27"));
  assert.deepStrictEqual(Object.keys(snapshot.series), ["vf", "vf_gguf", "omlx", "llama"]);
  for (const item of receipts) {
    const { streams, stop, cellDigest } = item.cells[0];
    assert.equal(snapshot.series[item.series].streams[streams][stop].provenance.cellDigest, cellDigest);
  }
  assert.equal(snapshot.series.omlx.streams[1]["8K"].provenance.source, "legacy_imported_0065b411");
});

test("ingest prevents downgrades, conflicts, cross-series writes and partial receipts", async (t) => {
  const root = fixture(t);
  const original = receipt();
  assert.equal(await ingestReceipt(original, { root }), 1);
  const digest = original.cells[0].cellDigest;
  assert.equal(await ingestReceipt(original, { root, expectedPrev: digest }), 0);
  await assert.rejects(ingestReceipt(receipt("8K", { prefill: 572 }), { root }), /different evidence/);
  await assert.rejects(ingestReceipt(receipt("8K", { prefill: 572 }), { root, expectedPrev: hash("other") }), /changed since/);
  assert.equal(await ingestReceipt(receipt("8K", { prefill: 572 }), { root, expectedPrev: digest }), 1);
  const older = receipt("8K", { releaseTag: "v0.0.34" });
  await assert.rejects(ingestReceipt(older, { root }), /downgrade/);
  assert.equal(await ingestReceipt(older, { root, force: true }), 1);
  await assert.rejects(ingestReceipt(receipt("8K", { series: "omlx" }), { root }), /Vesperforge series/);
  const wrongSeries = receipt();
  wrongSeries.cells[0].series = "vf_gguf";
  await assert.rejects(ingestReceipt(wrongSeries, { root }), /another series/);
  const file = resultFile(root, "m5-pro", "q27");
  const before = readFileSync(file);
  const badBatch = receipt("64K");
  badBatch.cells.push(receipt("200K", { streams: 4 }).cells[0]);
  await assert.rejects(ingestReceipt(badBatch, { root }), /outside the series targets/);
  assert.deepStrictEqual(readFileSync(file), before);
  const sparse = receipt("32K", { machine: "m5-ultra", model: "qwen4", series: "vf_gguf" });
  await assert.rejects(ingestReceipt(sparse, { root }), /outside the series targets/);
});

test("same-release measured evidence upgrades a legacy cell without weakening conflict checks", async (t) => {
  const root = fixture(t);
  const file = resultFile(root, "m5-pro", "q27");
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

test("sync refreshes both documents and the summary, and checks all anchors before ingest", async (t) => {
  const root = fixture(t);
  const before = loadBenchmarkView(root).machines[2].models[1].scaling.note.summary;
  const item = receipt("64K", { streams: 4, prefill: 333.3 });
  assert.equal(await ingestReceipt(item, { root, syncDocs: true }), 1);
  assert.doesNotThrow(() => checkDocs(root));
  assert.notEqual(loadBenchmarkView(root).machines[2].models[1].scaling.note.summary, before);
  assert.match(readFileSync(join(root, "README.md"), "utf8"), /333\.3/);
  const doc = join(root, "docs/benchmarks.md");
  const content = readFileSync(doc, "utf8");
  assert.match(content, /\| 1024×1024 \| 64\.2 \| 23\.3 \| 90\.2 \| 34\.8 \|/);
  writeFileSync(doc, content.replace("| 58.4 |", "| 0.0 |"));
  assert.throws(() => checkDocs(root), /docs\/benchmarks\.md/);
  writeFileSync(doc, content.replace("<!-- /benchmarks:moss-image-scaling -->", ""));
  const result = resultFile(root, "m5-pro", "q27");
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
  assert.equal(key, stamp.replace(/^mark=a;og=x;/, "mark=b;og=z;"));
  assert.deepStrictEqual(readouts, Object.fromEntries(Object.entries(ogReadouts()).filter(([key]) => key !== "key")));
});

test("release status catches missing entire curves, reporting each eligible stop", async () => {
  const store = loadBenchmarkStore();
  const snapshot = store.results.get("m5-pro/qwen4");
  delete snapshot.series.vf_gguf;
  const gaps = releaseGaps(store, "v0.0.35");
  const missing = gaps.filter((g) => g.machine === "m5-pro" && g.model === "qwen4" && g.series === "vf_gguf");
  assert.deepStrictEqual(missing.map((g) => [g.width, g.stop, g.reason]), [
    ["1", "8K", "missing"], ["1", "32K", "missing"], ["1", "128K", "missing"], ["1", "256K", "missing"],
    ["4", "8K", "missing"], ["4", "32K", "missing"], ["4", "128K", "missing"],
  ]);
  const sparse = { machine: "m5-ultra", model: "qwen4", series: "vf_gguf" };
  assert.deepStrictEqual(releaseGaps(store, "v0.0.35", sparse).map((g) => [g.width, g.stop]), [
    ["1", "8K"], ["1", "128K"], ["1", "1M"], ["4", "8K"], ["4", "128K"], ["4", "1M"],
  ]);
  delete store.results.get("m5-ultra/qwen4").series.vf_gguf;
  const missingSparse = releaseGaps(store, "v0.0.35", sparse);
  assert.equal(missingSparse.length, 6);
  assert.ok(missingSparse.every((gap) => gap.reason === "missing"));
  const moss = store.catalog.machines[0].panels.find(({ id }) => id === "moss");
  moss.streamTargets[4] = "1024×1024";
  const mossGaps = releaseGaps(store, "v0.0.35", { machine: "m5-ultra", model: "moss", series: "vf" });
  assert.deepStrictEqual([...new Set(mossGaps.map(({ width }) => width))], ["1"]);
  assert.ok(!gaps.some((g) => g.machine === "m5-ultra" && g.model === "inkling2" && g.width === "4" && g.stop === "1M"));
  assert.ok(!gaps.some((g) => g.machine === "m5-pro" && g.model === "moss" && g.stop === "2048×2048"));
  const tool = join(defaultRepoRoot, "benchmarks", "verify.mjs");
  const report = await exec(process.execPath, [tool, "--release", "v0.0.35"], { cwd: tmpdir() });
  assert.match(report.stdout, /m5-ultra\/glm\/vf\/W=1\/200K v0\.0\.[0-9]+ ok/);
  const scope = ["--machine", "m5-ultra", "--model", "qwen4", "--series", "vf_gguf"];
  const { stdout } = await exec(process.execPath, [tool, "--release", "v0.0.35", ...scope]);
  assert.equal(stdout.split("\n").filter((line) => line.startsWith("m5-ultra/qwen4/vf_gguf/W=")).length, 6);
  assert.match(stdout, /v0\.0\.35 has 6 benchmark gaps/);
  await assert.rejects(exec(process.execPath, [tool, "status", "--release", "v0.0.35", "--model", "unknown"]),
    /matches no benchmark series/);
  await assert.rejects(exec(process.execPath, [tool, "status", "--release", "v0.0.35"]), (error) =>
    error.code === 1 && /v0\.0\.35 has \d+ benchmark gaps/.test(error.stdout));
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
