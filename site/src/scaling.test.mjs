// The context-scaling charts (src/scaling.js): the data's shape, the geometry, the readouts, and
// that any model with `scaling`, at any number of stops and runtimes, renders without code naming it.
import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync, existsSync } from "node:fs";
import { preparePublicCell } from "../../benchmarks/public-cell.mjs";
import { engineFor, projectBenchmarkView, recordedRuntimeNames } from "../../benchmarks/view.mjs";
import { models, machines, abortGiB, machine, headlineRuns, engines } from "./data/index.js";
import { METRICS, IMAGE_METRICS, metricsForScaling, VB, TICKS, axis, r1, xAt, stopAt, stopMarkerPath, stopMarkerY, rivalStops, series, seriesIds, seriesLabel, shortStop, isFinished, isSelf, firstStop, defaultAt, compareSemver, formatVersionSpan, checkpointDisplay, pointCheckpoint, pointVersion, seriesVersionSpan, modelVersionSpan } from "./scaling.js";
import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { gain, num } from "./format.js";

const prerender = new URL("../node_modules/.cache/vesperforge-site/prerender.cjs", import.meta.url);
const built = new URL("../dist/index.html", import.meta.url);
if (!existsSync(prerender) || !existsSync(built)) {
  throw new Error("run npm run build first to generate the prerenderer and dist/index.html");
}
const { default: components } = await import(prerender);

const render = (Component, props) => renderToStaticMarkup(createElement(Component, props));
const benchmarks = () => render(components.Benchmarks);
const benchNote = () => render(components.BenchNote);
const fullTable = () => render(components.FullTable);
const leadTag = (value, rival, lowerWins) => render(components.LeadTag, { value, rival, lowerWins });
const readout = (model, streams, metricKey, index, hw) => render(components.ScalingReadout, { model, streams, metricKey, index, hw });
const scaleChart = (model, streams, hw) => render(components.ScalingChart, { model, streams, hw });
const scalePanel = (model, hw) => render(components.ScalePanel, { model, hw });

const strip = ({ ctx, res, ...rest }) => rest;

test("both 256 GB M5 Ultra and 64 GB M5 Max carry scaling models", () => {
  assert.ok(machines.length >= 2);
  for (const hw of machines) {
    const scaled = hw.models.filter((m) => m.scaling);
    assert.ok(scaled.length >= 2, `${hw.chip} has at least two scaled models`);
  }
});

for (const hw of machines) {
  for (const m of hw.models.filter((x) => x.scaling)) {
    test(`${hw.chip} / ${m.name}: scaling points align with stops and headline runs`, () => {
      const { stops } = m.scaling;
      assert.ok(stops.length >= 2);
      const ids = seriesIds(m.scaling);
      assert.equal(ids[0], "vf", "Vesperforge is first");
      assert.ok(ids.length >= 1, "at least Vesperforge");

      const streamsList = ["1", "4"].filter((w) => m.scaling[w]?.vf);
      assert.ok(streamsList.includes("1"), `${hw.id}/${m.id} missing W=1`);
      const stopKey = m.image ? "res" : "ctx";

      for (const w of streamsList) {
        const bucket = m.scaling[w];
        assert.ok(bucket?.vf, `${hw.id}/${m.id} W=${w} missing vf`);
        const defIdx = m.scaling.defaultStop ? stops.indexOf(m.scaling.defaultStop) : -1;
        let lastVf = defIdx;
        if (lastVf < 0 || !bucket.vf[lastVf] || bucket.vf[lastVf].aborted || bucket.vf[lastVf].stalled || bucket.vf[lastVf].timeout) {
          lastVf = stops.length - 1;
          while (lastVf > 0 && (!bucket.vf[lastVf] || bucket.vf[lastVf].aborted || bucket.vf[lastVf].stalled || bucket.vf[lastVf].timeout)) lastVf--;
        }
        assert.ok(bucket.vf[lastVf] && !bucket.vf[lastVf].aborted, `${hw.id}/${m.id} W=${w} vf finished`);

        for (const [id, pts] of Object.entries(bucket)) {
          assert.equal(pts.length, stops.length, `${hw.id}/${m.id} W=${w}/${id}`);
          pts.forEach((p, i) => {
            if (!p) return;
            assert.equal(p[stopKey], stops[i], `${hw.id}/${m.id} W=${w}/${id} point ${i}`);
            if (!p.aborted && !p.stalled && !p.timeout) {
              if (m.image) assert.ok(p.seconds > 0, `${hw.id}/${m.id} W=${w}/${id} ${p[stopKey]} seconds`);
              else assert.ok(p.prefill > 0 && p.decode > 0, `${hw.id}/${m.id} W=${w}/${id} ${p[stopKey]} speeds`);
              assert.ok(p.memory === null || p.memory > 0, `${hw.id}/${m.id} W=${w}/${id} ${p[stopKey]} memory`);
            }
          });
          // Once a run aborts it stays aborted at every longer measured stop.
          const s = pts.findIndex((p) => Boolean(p?.aborted));
          if (s >= 0) assert.ok(pts.slice(s).filter(Boolean).every((p) => p.aborted), `${hw.id}/${m.id} W=${w}/${id} resumes after aborting`);
          let headPt = pts[lastVf];
          let headIdx = lastVf;
          if (!headPt) {
            for (let j = lastVf - 1; j >= 0; j--) {
              const prev = pts[j];
              if (!prev) continue;
              if (engines[id]?.self || prev.aborted || prev.stalled || prev.timeout) {
                headPt = prev;
                headIdx = j;
              }
              break;
            }
          }
          if (headPt) {
            const want = strip(headPt);
            if (headIdx !== lastVf) want[stopKey] = stops[headIdx];
            assert.deepEqual(m.runs[w][id], want, `${hw.id}/${m.id} W=${w}/${id} runs`);
          } else {
            assert.equal(m.runs[w][id], undefined, `${hw.id}/${m.id} W=${w}/${id} omits unmeasured non-self earlier stop`);
          }
        }
        assert.equal(firstStop(bucket.vf), -1, `${hw.id}/${m.id} W=${w}: Vesperforge never stops`);
      }
    });
  }
}

test("the value axis starts at 0 and gives the top point room on each machine", () => {
  for (const values of [[136.2, 186], [5520, 3229.5], [0.9, 0.4], [452]]) {
    const { top, ticks } = axis(values, "decode");
    assert.equal(ticks.length, TICKS + 1);
    assert.equal(ticks[0], 0);
    assert.equal(ticks[TICKS], top);
    assert.ok(top >= Math.max(...values) * 1.04, `${top} for ${values}`);
    assert.ok(top <= Math.max(...values) * 2.5, `${top} is too loose for ${values}`);
  }
  assert.deepEqual(axis([64, 131.6], "memory", 256), { top: 256, ticks: [0, 64, 128, 192, 256] });
  assert.deepEqual(axis([22.7, 41.1], "memory", 64), { top: 64, ticks: [0, 16, 32, 48, 64] });
});

test("stops are spaced evenly and a pointer picks the nearest", () => {
  for (const n of [2, 3, 5, 7, 9]) {
    assert.equal(xAt(0, n), 0);
    assert.equal(xAt(n - 1, n), VB.w);
    assert.equal(stopAt(-0.2, n), 0);
    assert.equal(stopAt(1.3, n), n - 1);
    for (let i = 0; i < n; i++) assert.equal(stopAt(xAt(i, n) / VB.w, n), i);
  }
  assert.equal(stopAt(0.24, 3), 0);
  assert.equal(stopAt(0.26, 3), 1);
});

test("a series handles sparse stops, aborts and stalls inside the plot", () => {
  const pts = [{ decode: 100, memory: 20 }, null, { decode: 25, memory: 40 }, { aborted: true }];
  const s = series(pts, "decode", 200);
  assert.deepEqual(s.coords[0], { i: 0, x: 0, y: 100 });
  assert.equal(s.coords[1], null);
  assert.deepEqual(s.coords[2], { i: 2, x: 400, y: 175 });
  assert.equal(s.coords[3], null);
  assert.equal(s.line, "M0 100 L400 175");
  assert.equal(s.solid, "");
  assert.equal(s.gap, "M0 100 L400 175");
  assert.equal(s.area, "M0 100 L400 175 L400 200 L0 200 Z");
  for (const c of s.coords.filter(Boolean)) assert.ok(c.y >= 0 && c.y <= VB.h);

  const stalledPts = [{ decode: 50, memory: 24 }, { stalled: true, memory: 122.7 }];
  assert.equal(series(stalledPts, "decode", 100).coords[1], null);
  assert.ok(series(stalledPts, "memory", 256).coords[1] !== null);

  const timeoutPts = [{ decode: 50, memory: 186.9 }, { timeout: 1800, memory: 188.9 }];
  assert.equal(series(timeoutPts, "decode", 100).coords[1], null);
  assert.ok(series(timeoutPts, "memory", 256).coords[1] !== null);
  assert.equal(firstStop(timeoutPts), 1);
});

test("leads are signed, and a trailing lead is not drawn as a win", () => {
  assert.equal(gain(1876.9, 1936.5), "−3%");
  assert.equal(gain(178.3, 180.1, true), "−1%");
  assert.equal(gain(110, 100, true), "+10%");
  assert.equal(gain(249.6, 100), "2.5×");
  assert.match(leadTag(1876.9, 1936.5), /class="lead-tag is-behind"/);
  assert.match(leadTag(64, 96.5, true), /class="lead-tag">/);
});

test("the readout shows all measured runtimes, honest trailing leads, and stops", () => {
  const ultra = machines[0];
  const q = ultra.models[0];
  const last = defaultAt(q.scaling);
  const one = readout(q, "1", "decode", last, ultra);
  assert.ok(one.includes(`>${num(q.runs[1].vf.decode)}<`));
  assert.ok(one.includes(`>${num(q.runs[1].omlx.decode)}<`));
  assert.ok(one.includes(`>${num(q.runs[1].omlx_spec.decode)}<`));
  assert.ok(one.includes(`>${num(q.runs[1].inferd.decode)}<`));
  assert.ok(one.includes(`At ${q.scaling.stops[last]}<`));

  const comparison = synthetic(2);
  comparison.scaling[1].vf[0].decode = 90;
  comparison.scaling[1].vf[1].decode = 120;
  for (const point of comparison.scaling[1].omlx) point.decode = 100;
  assert.match(readout(comparison, "1", "decode", 0, ultra), /class="lead-tag is-behind">−10%/);
  assert.match(readout(comparison, "1", "decode", 1, ultra), /class="lead-tag">\+20%/);

  // On Flash-Next 1M W=4 both oMLX modes aborted above 218 GiB.
  const flash = ultra.models[1];
  const fourFlash = readout(flash, "4", "memory", defaultAt(flash.scaling), ultra);
  assert.ok(fourFlash.includes("Others stopped"));
  assert.ok(fourFlash.includes(`&gt;${abortGiB}`));

  // On M5 Max Qwen4 256K W=4 was not run (single-session only), handled cleanly without crashing.
  const max = machines[1];
  const maxQ = max.models[0];
  assert.equal(defaultAt(maxQ.scaling), 2, "M5 Max Qwen4 opens on 128K where both W=1 and W=4 ran");
  const max256W4 = readout(maxQ, "4", "decode", 3, max);
  assert.ok(max256W4.includes("Not run at 256K"));
  assert.doesNotMatch(max256W4, />v\d+\.\d+\.\d+</, "untested stop must not display a Vesperforge version badge");
});

/** A model the code has never seen, with `n` stops and a runtime that stops before the end. */
function synthetic(n) {
  const stops = Array.from({ length: n }, (_, i) => `${8 * 2 ** i}K`);
  const pts = (scale, stopFrom = n) => stops.map((ctx, i) => (i >= stopFrom ? { ctx, aborted: true } : { ctx, prefill: 4000 - i * scale, decode: 200 - i * scale, memory: 20 + i * scale }));
  return { id: `new-${n}`, name: "New", scaling: { stops, 1: { vf: pts(5), omlx: pts(9) }, 4: { vf: pts(7), omlx: pts(11, n - 1) } } };
}

for (const n of [2, 3, 5, 6, 9]) {
  test(`any model with scaling renders at ${n} stops`, () => {
    const m = synthetic(n);
    const html = scalePanel(m, machine);
    assert.doesNotMatch(html, /\sstyle=/);
    assert.doesNotMatch(html, /[\u00b7\u2022\u22c5]/);
    assert.equal((html.match(/class="stop"/g) ?? []).length, n, "stop buttons");
    assert.equal((html.match(/aria-checked="true"/g) ?? []).length, 2, "one metric and one stop checked");
    assert.match(html, new RegExp(`class="stop" data-i="${n - 1}" aria-checked="true"`));
    assert.match(html, /data-show="decode"/);
    const chart = scaleChart(m, 4, machine);
    assert.equal((chart.match(/class="scale-cursor[^"]*"/g) ?? []).length, n);
    assert.equal((chart.match(/class="tick[^"]*" data-i=/g) ?? []).length, n, "x labels");
    assert.equal((chart.match(/class="scale-ring[^"]*"/g) ?? []).length, n * METRICS.length);
    assert.equal((chart.match(/class="scale-cursor is-at"/g) ?? []).length, 1);
    assert.equal((chart.match(/class="scale-ring is-at"/g) ?? []).length, METRICS.length);
    assert.match(chart, new RegExp(`class="scale-cursor is-at" data-i="${n - 1}" x1="${VB.w}"`));
    assert.match(chart, /class="scale-zone"/, "the stopped zone");
    assert.match(chart, /class="scale-limit"/, "the memory limit line");
    assert.doesNotMatch(scaleChart(m, 1, machine), /class="scale-zone"/, "no zone when nothing stopped");
  });
}

test("swap and engine stops only mark the memory axis when they recorded a peak", () => {
  const hw = machines.find(({ id }) => id === "m5-max");
  const model = synthetic(4);
  const { scaling } = model;
  scaling[4].omlx = [...scaling[1].omlx];
  const swap = { aborted: true, abortReason: "swap_guard" };
  const error = { aborted: true, abortReason: "engine_error", memory: hw.abortGiB - 4 };
  scaling[4].omlx[1] = swap;
  scaling[4].omlx[2] = error;
  const memory = METRICS.find(({ key }) => key === "memory");
  const chart = scaleChart(model, 4, hw);
  const layer = chart.match(/<g class="scale-layer" data-metric="memory">[\s\S]*?<\/g>/)?.[0] ?? "";
  const mark = stopMarkerPath(r1(xAt(2, scaling.stops.length)), r1(VB.h - (error.memory / hw.memoryGiB) * VB.h));
  assert.equal(stopMarkerY(swap, memory, hw.memoryGiB, hw.abortGiB), null);
  assert.ok(layer.includes(`d="${mark}"`));
  assert.equal((layer.match(/class="scale-stop-mark /g) ?? []).length, 1);
  assert.doesNotMatch(chart, /class="scale-limit"/);
  assert.doesNotMatch(scalePanel(model, hw), /Memory guard/);
  assert.match(readout(model, "4", "memory", 1, hw), />Swap guard</);
  assert.match(readout(model, "4", "decode", 2, hw), />Engine error</);
});

test("swap marks clamp to the memory axis while readouts keep the measured peak and reason", () => {
  const hw = machines.find(({ id }) => id === "m5-max");
  const model = synthetic(4);
  const { scaling } = model;
  const measured = { aborted: true, abortReason: "swap_guard", memory: 48.5 };
  const aboveCapacity = { ...measured, memory: hw.memoryGiB + 24 };
  scaling[4].omlx = [scaling[1].omlx[0], measured, aboveCapacity, scaling[1].omlx[3]];
  const memory = METRICS.find(({ key }) => key === "memory");
  const measuredY = r1(VB.h - (measured.memory / hw.memoryGiB) * VB.h);
  const guardY = r1(VB.h - (hw.abortGiB / hw.memoryGiB) * VB.h);
  assert.notEqual(measuredY, guardY);
  assert.equal(stopMarkerY(measured, memory, hw.memoryGiB, hw.abortGiB), measuredY);
  assert.equal(stopMarkerY(aboveCapacity, memory, hw.memoryGiB, hw.abortGiB), 0);

  const chart = scaleChart(model, 4, hw);
  const layer = chart.match(/<g class="scale-layer" data-metric="memory">[\s\S]*?<\/g>/)?.[0] ?? "";
  const measuredMark = stopMarkerPath(r1(xAt(1, scaling.stops.length)), measuredY);
  const clampedMark = stopMarkerPath(r1(xAt(2, scaling.stops.length)), 0);
  assert.ok(layer.includes(`d="${measuredMark}"`));
  assert.ok(layer.includes(`d="${clampedMark}"`));
  assert.doesNotMatch(chart, /class="scale-limit"/);
  assert.doesNotMatch(scalePanel(model, hw), /Memory guard/);

  for (const [index, point] of [[1, measured], [2, aboveCapacity]]) {
    assert.ok(readout(model, "4", "memory", index, hw).includes(`>${num(point.memory)} stopped</span><span class="scale-fig-unit">GiB</span>`));
    assert.match(readout(model, "4", "decode", index, hw), />Swap guard</);
  }
  const rows = render(components.ResultRows, { model, streams: "4", guard: hw.abortGiB,
    run: { vf: scaling[4].vf[1], omlx: measured } });
  assert.ok(rows.includes(`Swap guard at ${num(measured.memory)} GiB`));
});

test("mixed trailing stops preserve memory marks and give the shaded zone a neutral legend", () => {
  const hw = machines.find(({ id }) => id === "m5-max");
  const model = synthetic(3);
  const { scaling } = model;
  const memoryStop = { aborted: true };
  const swapStop = { aborted: true, abortReason: "swap_guard" };
  scaling[4].omlx[2] = memoryStop;
  scaling[4].inferd = [scaling[1].omlx[0], scaling[1].omlx[1], swapStop];
  const { zone, memoryGuard, memoryZone } = rivalStops(scaling[4], scaling.stops.length);
  assert.equal(zone, 2);
  assert.equal(memoryGuard, true);
  assert.equal(memoryZone, false);
  const chart = scaleChart(model, 4, hw);
  const layer = chart.match(/<g class="scale-layer" data-metric="memory">[\s\S]*?<\/g>/)?.[0] ?? "";
  const limitY = r1(VB.h - (hw.abortGiB / hw.memoryGiB) * VB.h);
  const mark = stopMarkerPath(VB.w, limitY);
  assert.ok(layer.includes(`class="scale-limit" x1="0" x2="${VB.w}" y1="${limitY}" y2="${limitY}"`));
  assert.ok(layer.includes(`d="${mark}"`));
  assert.equal((layer.match(/class="scale-stop-mark /g) ?? []).length, 1);
  const panel = scalePanel(model, hw);
  assert.match(panel, /class="legend-limit" aria-hidden="true"><\/span>Memory guard/);
  assert.match(panel, /class="legend-zone" aria-hidden="true"><\/span><span class="legend-stop" aria-hidden="true">×<\/span>Stopped/);

  scaling[4].omlx[2] = swapStop;
  const pure = scalePanel(model, hw);
  assert.match(pure, /class="legend-zone" aria-hidden="true"><\/span>Stopped/);
  assert.doesNotMatch(pure, /class="scale-limit"|Memory guard/);
  assert.match(scalePanel(synthetic(3), hw), /class="legend-zone" aria-hidden="true"><\/span>Memory guard/);
});

test("the chart code names no model and counts no stops", () => {
  const allIds = new Set(machines.flatMap((hw) => hw.models.map((m) => m.id)));
  for (const f of ["scaling.js", "components/ScalingChart.jsx", "components/ScalingReadout.jsx"]) {
    const src = readFileSync(new URL(f, import.meta.url), "utf8");
    for (const id of allIds) assert.ok(!src.includes(`"${id}"`), `${f} names ${id}`);
    assert.doesNotMatch(src, /\b7\b/, `${f} has a literal 7`);
  }
  const css = readFileSync(new URL("site.css", import.meta.url), "utf8");
  assert.doesNotMatch(css, /\.scale[^{]*\[data-i=/, "site.css places a stop by index");
});

test("the built page draws every machine's scaled models as charts and the rest as bars", () => {
  const html = readFileSync(built, "utf8");
  for (const [hi, hw] of machines.entries()) {
    assert.ok(html.includes(`data-hw-panel="${hw.id}"`), `missing hardware panel ${hw.id}`);
    for (const m of hw.models) {
      const pid = hi === 0 ? `panel-${m.id}` : `panel-${hw.id}-${m.id}`;
      const start = html.indexOf(`id="${pid}"`);
      assert.ok(start > 0, `missing ${pid}`);
      const panel = html.slice(start).split('role="tabpanel"')[0];
      if (m.scaling) {
        const wantMetric = m.image ? "seconds" : "decode";
        const wantCharts = ["1", "4"].filter((w) => m.scaling[w]?.vf).length;
        assert.match(panel, new RegExp(`class="scale" data-hw="${hw.id}" data-model="${m.id}" data-show="${wantMetric}"`));
        assert.equal((panel.match(/class="scale-chart"/g) ?? []).length, wantCharts);
        for (const { key } of metricsForScaling(m)) {
          const layers = panel.match(new RegExp(`class="scale-layer" data-metric="${key}"`, "g"));
          assert.equal(layers?.length, wantCharts, `${pid}: ${key} layers`);
        }
      } else {
        assert.doesNotMatch(panel, /class="scale"/);
        if (!m.image) assert.equal((panel.match(/Prefill speed/g) ?? []).length, 2, `${hw.id}/${m.name}: prefill in the panel`);
      }
    }
  }
});

test("merged GGUF variant renders as secondary self series without affecting rival leads or stop zones", () => {
  const ultra = machines[0];
  const q = ultra.models[0];
  const ids = seriesIds(q.scaling);
  assert.equal(ids[0], "vf");
  assert.equal(ids[1], "vf_gguf");
  assert.ok(isSelf("vf") && isSelf("vf_gguf"));
  assert.ok(!isSelf("llama") && !isSelf("omlx"));

  const one = readout(q, "1", "decode", defaultAt(q.scaling), ultra);
  assert.match(one, /class="scale-figures is-wide"/);
  assert.ok(one.includes("Vesperforge (SafeTensors)"));
  assert.ok(one.includes("Vesperforge (GGUF)"));
  assert.match(one, /class="scale-fig is-self-alt"/);

  // Synthetic dual-self model where the only rival stalls at 1M while vf_gguf finishes:
  // vf_gguf must NOT suppress the stopped zone or count as a rival lead.
  const dual = {
    id: "dual-self",
    name: "Dual",
    seriesFormat: { vf: "SafeTensors", vf_gguf: "GGUF", llama: "GGUF" },
    scaling: {
      stops: ["8K", "1M"],
      1: {
        vf: [{ ctx: "8K", prefill: 5000, decode: 200, memory: 40 }, { ctx: "1M", prefill: 4000, decode: 150, memory: 60 }],
        vf_gguf: [{ ctx: "8K", prefill: 4500, decode: 100, memory: 38 }, { ctx: "1M", prefill: 3500, decode: 80, memory: 58 }],
        llama: [{ ctx: "8K", prefill: 2000, decode: 250, memory: 30 }, { ctx: "1M", stalled: true, memory: 120 }],
      },
      4: {
        vf: [{ ctx: "8K", prefill: 5000, decode: 280, memory: 45 }, { ctx: "1M", prefill: 4000, decode: 240, memory: 120 }],
        vf_gguf: [{ ctx: "8K", prefill: 4500, decode: 180, memory: 42 }, { ctx: "1M", prefill: 3500, decode: 150, memory: 118 }],
        llama: [{ ctx: "8K", prefill: 2000, decode: 50, memory: 35 }, { ctx: "1M", stalled: true, memory: 122 }],
      },
    },
  };
  const chart = scaleChart(dual, 4, ultra);
  assert.match(chart, /class="scale-zone"/, "stopped zone still renders when vf_gguf finished");
  const ro = readout(dual, "4", "decode", 1, ultra);
  assert.ok(ro.includes("Other stalled"), "lead ignores vf_gguf and reports rival stall");
});

test("M5 Max Qwen4 W=1 preserves 128K fallback for GGUF in runs and fullTable", () => {
  const max = machines[1];
  const maxQ = max.models.find((m) => m.id === "qwen4");
  assert.equal(maxQ.runs[1].vf_gguf.ctx, "128K");
  assert.equal(maxQ.runs[4].vf_gguf.ctx, undefined);
  const tableHtml = fullTable();
  assert.ok(tableHtml.includes("Vesperforge (SafeTensors)"));
  assert.ok(tableHtml.includes("Vesperforge (GGUF, 128K)"));
  assert.ok(tableHtml.includes("Vesperforge (GGUF)"));
});

test("image resolution scaling supports lowerWins, defaultStop, shortStop, y=10 failure markers, and decimal ticks", () => {
  const stops = ["512×512", "768×768", "1280×768", "1024×1024", "1536×1536", "2048×2048"];
  assert.equal(shortStop("1024×1024"), "1024²");
  assert.equal(shortStop("1280×768"), "1280×768");

  const imgModel = {
    id: "synth-img",
    name: "SynthImg",
    image: true,
    seriesFormat: { vf: "BF16", vf_gguf: "INT8", comfy: "BF16", llama: "BF16" },
    scaling: {
      stops,
      defaultStop: "1024×1024",
      note: { summary: "Synthetic multi-resolution image test." },
      1: {
        vf: stops.map((res, i) => ({ res, seconds: (18 + i * 6) / 10, memory: 12 + i * 4 })),
        vf_gguf: stops.map((res, i) => ({ res, seconds: (12 + i * 4) / 10, memory: 9 + i * 3 })),
        comfy: [
          { res: "512×512", seconds: 2.5, memory: 20 },
          { res: "768×768", seconds: 3.1, memory: 24 },
          { res: "1280×768", seconds: 3.6, memory: 28 },
          { res: "1024×1024", seconds: 4.2, memory: 32 },
          { res: "1536×1536", aborted: true },
          null,
        ],
        llama: stops.map((res, i) => ({ res, seconds: 2.4 + i * 0.5, memory: 18 + i * 5 })),
      },
      4: {
        vf: stops.map((res, i) => ({ res, seconds: 2.0 + i * 0.6, memory: 18 + i * 6 })),
        comfy: stops.map((res, i) => ({ res, seconds: 4.0 + i * 0.8, memory: 30 + i * 8 })),
      },
    },
  };

  assert.equal(metricsForScaling(imgModel), IMAGE_METRICS);
  assert.equal(defaultAt(imgModel.scaling), 3, "opens at defaultStop 1024x1024 instead of 2048x2048");

  const panel = scalePanel(imgModel, machine);
  assert.ok(panel.includes("Synthetic multi-resolution image test."));
  assert.ok(!panel.includes("undefined"));
  assert.match(panel, /data-show="seconds"/);
  assert.ok(panel.includes("Resolution"));
  assert.ok(panel.includes("Time per image"));
  assert.ok(panel.includes("Peak memory"));
  assert.ok(!panel.includes("Prefill"));
  assert.ok(panel.includes("Lower is better"));
  assert.ok(panel.includes("At 1024×1024"));
  assert.ok(panel.includes(">512²<") && panel.includes(">1024²<") && panel.includes(">1280×768<"));
  assert.doesNotMatch(panel, /class="scale-area"/, "lowerWins metrics suppress area fill");

  const chart1 = scaleChart(imgModel, 1, machine);
  const secondsLayer = chart1.match(/<g class="scale-layer" data-metric="seconds">[\s\S]*?<\/g>/)?.[0] ?? "";
  // comfy aborts at index 4 (x = 480); for lowerWins seconds, failure marker must sit at y = 10 (y1=5, y2=15), NOT bottom 190.
  assert.match(secondsLayer, /class="scale-stop-mark tone-1" d="M471 5 L489 15 M471 15 L489 5"/);

  const ticksBlock = chart1.match(/<span class="scale-ticks" data-metric="seconds">[\s\S]*?<\/span><\/span>/)?.[0] ?? "";
  assert.ok(ticksBlock.includes(">1.5<") || ticksBlock.includes(">1.2<"), `expected decimal ticks in ${ticksBlock}`);

  const runs = headlineRuns(imgModel.scaling);
  assert.equal(runs[1].vf.seconds, 3.6);
});

test("single-stream image scaling omits W=4 and renders .scale-charts.is-single", () => {
  const singleImg = {
    id: "single-img",
    name: "SingleImg",
    image: true,
    scaling: {
      stops: ["512×512", "1024×1024"],
      defaultStop: "1024×1024",
      1: {
        vf: [{ res: "512×512", seconds: 10.2, memory: 12.0 }, { res: "1024×1024", seconds: 24.5, memory: 15.0 }],
        comfy: [{ res: "512×512", seconds: 15.0, memory: 18.0 }, { res: "1024×1024", seconds: 35.0, memory: 24.0 }],
      },
    },
  };
  const panel = scalePanel(singleImg, machine);
  assert.match(panel, /class="scale-charts is-single"/);
  assert.equal((panel.match(/class="scale-chart"/g) ?? []).length, 1);
  const runs = headlineRuns(singleImg.scaling);
  assert.ok(runs[1] && !runs[4]);
});

test("headlineRuns never mutates shared ABORTED entries across models when falling back to an earlier stop", () => {
  const synth = {
    stops: ["512×512", "1024×1024"],
    defaultStop: "1024×1024",
    1: {
      vf: [{ res: "512×512", seconds: 10.0, memory: 12.0 }, { res: "1024×1024", seconds: 22.0, memory: 15.0 }],
      comfy: [{ res: "512×512", aborted: true }, null],
    },
  };
  const runs = headlineRuns(synth);
  assert.deepEqual(runs[1].comfy, { aborted: true, res: "512×512" });
  const q27 = models.find((m) => m.id === "q27");
  assert.ok(q27.runs[4].sglang.aborted);
  assert.ok(!("res" in q27.runs[4].sglang) && !("ctx" in q27.runs[4].sglang));

  // Unmeasured non-self earlier stops (e.g. M5 Max Qwen27 inferd stopped sweeping at 64K) do not mix into 200K headline runs.
  const maxQ27 = machines[1].models.find((m) => m.id === "q27");
  assert.equal(maxQ27.runs[1].inferd, undefined);
  assert.equal(maxQ27.runs[1].inferd_fast, undefined);
  assert.ok(maxQ27.runs[4].inferd);
});

test("transparency metrics (tg_active, e2e, ttft_max) render cleanly and show em-dash when unmeasured", () => {
  const keys = METRICS.map((m) => m.key);
  assert.deepEqual(keys, ["decode", "tg_active", "prefill", "e2e", "ttft_max", "memory"]);
  const m = {
    id: "synth-tr",
    name: "SynthTr",
    scaling: {
      stops: ["8K", "64K"],
      1: {
        vf: [
          { ctx: "8K", prefill: 1000, decode: 100, memory: 20, tg_active: 102, e2e: 9.5, ttft_min: 8.2, ttft_max: 8.2 },
          { ctx: "64K", prefill: 900, decode: 80, memory: 30, tg_active: null, e2e: null, ttft_min: null, ttft_max: 71.1 },
        ],
        omlx: [
          { ctx: "8K", prefill: 950, decode: 60, memory: 22, tg_active: 90, e2e: 11.2, ttft_min: 5.0, ttft_max: 9.8 },
          { ctx: "64K", prefill: 850, decode: 40, memory: 34, tg_active: 65, e2e: null, ttft_min: null, ttft_max: 75.3 },
        ],
      },
    },
  };
  const roTtft = readout(m, "1", "ttft_max", 0, machine);
  assert.ok(roTtft.includes(">8.2 / 8.2<"));
  assert.ok(roTtft.includes(">5.0 / 9.8<"));
  const roMiss = readout(m, "1", "e2e", 1, machine);
  assert.ok(roMiss.includes(">—<"));
  const roTtftMiss = readout(m, "1", "ttft_max", 1, machine);
  assert.ok(roTtftMiss.includes(">— / 71.1<"));
  for (const mod of machines.flatMap((h) => h.models).filter((x) => !x.image && x.scaling)) {
    for (const w of ["1", "4"]) {
      for (const [id, pts] of Object.entries(mod.scaling[w] ?? {})) {
        if (!Array.isArray(pts)) continue;
        for (const p of pts) {
          if (!p || p.aborted || p.stalled || p.timeout) continue;
          if (p.tg_active != null) assert.ok(p.decode <= p.tg_active, `${mod.id} W=${w} ${id} ${p.ctx}: decode ${p.decode} > tg_active ${p.tg_active}`);
          if (p.ttft_min != null && p.ttft_max != null) assert.ok(p.ttft_min <= p.ttft_max, `${mod.id} W=${w} ${id} ${p.ctx}: ttft_min ${p.ttft_min} > ttft_max ${p.ttft_max}`);
          if (p.ttft_max != null && p.e2e != null) assert.ok(p.ttft_max <= p.e2e, `${mod.id} W=${w} ${id} ${p.ctx}: ttft_max ${p.ttft_max} > e2e ${p.e2e}`);
          if (p.ttft_min != null && p.e2e != null) assert.ok(p.ttft_min <= p.e2e, `${mod.id} W=${w} ${id} ${p.ctx}: ttft_min ${p.ttft_min} > e2e ${p.e2e}`);
        }
      }
    }
  }
  for (const hw of machines) {
    for (const mod of hw.models.filter((x) => x.scaling)) {
      const rivals = seriesIds(mod.scaling).filter((id) => !isSelf(id));
      for (const w of ["1", "4"].filter((k) => mod.scaling[k]?.vf)) {
        const pts = mod.scaling[w];
        for (let i = 0; i < mod.scaling.stops.length; i++) {
          const self = pts.vf?.[i];
          const anyRivalFinished = rivals.some((id) => {
            const rp = pts[id]?.[i];
            return Boolean(rp && !rp.aborted && !rp.stalled && !rp.timeout);
          });
          for (const metric of metricsForScaling(mod)) {
            const selfVal = self && !self.aborted && !self.stalled && !self.timeout ? self[metric.key] : null;
            if (selfVal == null || anyRivalFinished) {
              const html = readout(mod, w, metric.key, i, hw);
              assert.ok(
                !html.includes("Others stopped") && !html.includes("Other stalled") && !html.includes("Others timed out"),
                `${hw.id}/${mod.id} W=${w} stop=${mod.scaling.stops[i]} metric=${metric.key} must not show stopped/stalled badge`,
              );
            }
          }
        }
      }
    }
  }
});

test("timeout state renders cleanly in readouts and the summary table for inferd 1M W=4", () => {
  const ultra = machines[0];
  const q = ultra.models[0];
  const last = defaultAt(q.scaling);
  const fourDecode = readout(q, "4", "decode", last, ultra);
  assert.ok(fourDecode.includes(">timeout (1,800 s)<"));
  const fourMem = readout(q, "4", "memory", last, ultra);
  assert.ok(fourMem.includes(">188.9 timeout<"));

  const table = fullTable();
  assert.match(table, /inferd exact \(SafeTensors\)<\/td><td class="na" colSpan="2">timeout \(1,800 s\)<\/td><td>188\.9<\/td>/);
  assert.match(table, /inferd fast \(SafeTensors\)<\/td><td class="na" colSpan="2">timeout \(1,800 s\)<\/td><td>183\.4<\/td>/);
});

test("every machine and model stamps audited Vesperforge version metadata across panels, legends, readouts and table", () => {
  assert.ok(compareSemver("0.0.3", "0.0.14") < 0);
  assert.equal(formatVersionSpan(["0.0.14", "0.0.3", "0.0.14"]), "v0.0.3 to v0.0.14");
  assert.equal(formatVersionSpan(["0.0.22"]), "v0.0.22");

  const semverRe = /^\d+\.\d+\.\d+$/;
  const panelVersions = [];
  const tableVersions = [];
  for (const hw of machines) {
    for (const m of hw.models) {
      assert.ok(m.seriesVersion?.vf, `${hw.id}/${m.id} missing seriesVersion.vf`);
      for (const [id, v] of Object.entries(m.seriesVersion)) {
        assert.ok(isSelf(id), `${hw.id}/${m.id} seriesVersion key ${id} must be self`);
        assert.match(v, semverRe, `${hw.id}/${m.id} seriesVersion.${id} invalid semver ${v}`);
      }
      const panelVersion = modelVersionSpan(m);
      assert.ok(panelVersion.startsWith("v"), `${hw.id}/${m.id} modelVersionSpan`);
      panelVersions.push("Vesperforge " + panelVersion);
      for (const run of Object.values(m.runs)) {
        for (const [id, point] of Object.entries(run)) {
          if (!isSelf(id)) {
            if (point.runtimeVersion) tableVersions.push(point.runtimeVersion);
            continue;
          }
          const version = point.vfVersion ?? m.seriesVersion[id];
          assert.match(version ?? "", semverRe);
          tableVersions.push("v" + version);
        }
      }
      for (const w of ["1", "4"]) {
        for (const [id, pts] of Object.entries(m.scaling?.[w] ?? {})) {
          if (!isSelf(id) || !Array.isArray(pts)) continue;
          for (const p of pts) {
            if (!p || p.aborted || p.stalled || p.timeout) continue;
            const pv = pointVersion(m, id, p);
            assert.match(pv ?? "", semverRe, `${hw.id}/${m.id} W=${w} ${id} missing pointVersion`);
          }
        }
      }
    }
  }

  assert.deepEqual([...benchmarks().matchAll(/class="panel-ver">([^<]+)</g)].map((match) => match[1]), panelVersions);
  assert.deepEqual([...fullTable().matchAll(/class="t-ver">([^<]+)</g)].map((match) => match[1]), tableVersions);

  const mixed = synthetic(2);
  mixed.seriesVersion = { vf: "1.2.3" };
  mixed.scaling[1].vf[1].vfVersion = "1.2.4";
  assert.equal(seriesVersionSpan(mixed, "vf", ["1", "4"]), "v1.2.3 to v1.2.4");
  assert.ok(scalePanel(mixed, machine).includes('class="legend-ver">v1.2.3 to v1.2.4<'));
  assert.ok(readout(mixed, "1", "decode", 0, machine).includes(">v1.2.3<"));
  assert.ok(readout(mixed, "1", "decode", 1, machine).includes(">v1.2.4<"));
});

test("the version legend covers finished curve points while the panel and table include table-only runs", () => {
  const model = synthetic(3);
  delete model.scaling[4];
  model.checkpoint = "Legacy SafeTensors";
  model.seriesVersion = { vf: "1.2.3" };
  model.scaling[1].vf[1].vfVersion = "1.2.4";
  model.scaling[1].vf[2] = { aborted: true, vfVersion: "1.2.6" };
  model.runs = { ...headlineRuns(model.scaling), 4: { vf: { decode: 123, vfVersion: "1.2.5" } } };

  assert.equal(seriesVersionSpan(model, "vf", ["1"]), "v1.2.3 to v1.2.4");
  const panel = render(components.ModelPanel, { model, hw: machine, primary: true });
  assert.match(panel, /class="panel-ver">Vesperforge v1\.2\.3 to v1\.2\.5<\/span>/);
  assert.match(panel, /class="legend-ver">v1\.2\.3 to v1\.2\.4<\/span>/);
  assert.match(readout(model, "1", "decode", 1, machine), /class="scale-also-num">v1\.2\.4<\/span>/);
  const rows = render(components.ResultRows, { model, streams: "4", run: model.runs[4], guard: machine.abortGiB });
  assert.match(rows, /class="t-ver">v1\.2\.5<\/span>/);
});

test("partial rival refreshes keep stopped versions in the table and successful sources in static run notes", () => {
  const readJson = (path) => JSON.parse(readFileSync(new URL(path, import.meta.url), "utf8"));
  const catalog = readJson("../../benchmarks/catalog.json");
  const hardware = catalog.machines.find(({ id }) => id === "m5-max");
  const panel = hardware.panels.find(({ id }) => id === "qwen4");
  const snapshot = readJson("../../benchmarks/results/m5-max/qwen4.json");
  const [early, middle, headline] = panel.stops;
  panel.defaultStop = headline;
  const legacyCheckpoint = "ExampleOrg/Legacy";
  const legacyFormat = "NVFP4/MXFP8";
  panel.seriesCheckpoint = { ...panel.seriesCheckpoint, omlx: legacyCheckpoint, omlx_spec: legacyFormat };
  const primary = snapshot.series.omlx.streams;
  const variant = snapshot.series.omlx_spec.streams;
  const legacyVersion = "8.0.0";
  for (const streams of [primary, variant]) {
    for (const points of Object.values(streams)) {
      for (const point of Object.values(points)) delete point.checkpoint;
    }
    for (const point of Object.values(streams[1])) point.engineVersion = legacyVersion;
  }
  variant[1][early].engineVersion = null;
  variant[4][headline] = { status: "aborted", abortReason: "memory_guard", engineVersion: "9.9.9" };

  const project = () => projectBenchmarkView({
    catalog: { ...catalog, machines: [{ ...hardware, panels: [panel] }] },
    results: new Map([[`${hardware.id}/${panel.id}`, snapshot]]),
  }).models[0];
  const legacy = project();
  assert.equal(recordedRuntimeNames(panel, snapshot, catalog.engines).size, 0);
  assert.equal(legacy.runs[1].omlx.runtimeVersion, undefined);
  const stoppedCheckpoint = "ExampleOrg/Stopped";
  const stoppedVersion = "9.9.9";
  const oldStoppedVersion = "7.9.0";
  variant[4][headline].checkpoint = stoppedCheckpoint;
  const oldVariant = variant[1][headline];
  variant[1][headline] = { status: "timeout", timeoutSeconds: 30, engineVersion: oldStoppedVersion };
  assert.deepEqual([...recordedRuntimeNames(panel, snapshot, catalog.engines).keys()], ["omlx_spec"]);
  const stopped = project();
  assert.deepEqual(stopped.runs[1].omlx_spec, { timeout: 30, runtimeVersion: oldStoppedVersion });
  assert.deepEqual(stopped.runs[4].omlx_spec, { aborted: true, runtimeVersion: stoppedVersion });
  assert.deepEqual(stopped.scaling[4].omlx_spec.find((point) => point?.ctx === headline), { ctx: headline, aborted: true });
  const stoppedRows = (streams) => render(components.ResultRows, {
    model: stopped, streams, run: stopped.runs[streams], guard: hardware.abortGiB,
  });
  assert.ok(stoppedRows("1").includes(`<span class="t-ver">${oldStoppedVersion}</span></td>`));
  assert.ok(stoppedRows("4").includes(`<span class="t-ver">${stoppedVersion}</span></td>`));
  const stoppedPanel = render(components.ModelPanel, { model: stopped, hw: hardware, primary: true });
  for (const value of [stoppedCheckpoint, stoppedVersion, oldStoppedVersion]) assert.ok(!stoppedPanel.includes(value));
  variant[1][headline] = oldVariant;

  const firstVersion = "v9.1.0-rc.1";
  const lastVersion = "9.2.0";
  const firstCheckpoint = "ExampleOrg/Model + ExampleTeam/Adapter";
  const lastCheckpoint = "ExampleTeam/Model-v2";
  const variantCheckpoint = "ExampleOrg/Variant";
  for (const stop of [early, middle, headline]) {
    primary[4][stop] = { ...primary[1][stop], engineVersion: stop === headline ? lastVersion : firstVersion,
      checkpoint: stop === headline ? lastCheckpoint : firstCheckpoint };
  }
  variant[4][early] = { ...variant[1][early], engineVersion: firstVersion, checkpoint: variantCheckpoint };
  variant[4][middle] = { ...variant[1][middle], engineVersion: lastVersion, checkpoint: variantCheckpoint };
  assert.deepEqual(recordedRuntimeNames(panel, snapshot, catalog.engines), new Map([
    ["omlx", engineFor(panel, catalog.engines, "omlx").name],
    ["omlx_spec", engineFor(panel, catalog.engines, "omlx_spec").name],
  ]));
  assert.equal(recordedRuntimeNames({ ...panel, modality: "image" }, snapshot, catalog.engines).size, 0);

  const model = project();
  assert.deepEqual(model.seriesVersion, legacy.seriesVersion);
  assert.deepEqual(model.runs[4].vf, legacy.runs[4].vf);
  assert.deepEqual(model.scaling[4].vf, legacy.scaling[4].vf);
  assert.equal(model.runs[1].omlx.runtimeVersion, legacyVersion);
  assert.equal(model.runs[1].omlx.checkpoint, undefined);
  assert.equal(model.runs[4].omlx.runtimeVersion, lastVersion);
  assert.equal(model.runs[4].omlx.checkpoint, lastCheckpoint);
  assert.equal(model.scaling[4].omlx[0].runtimeVersion, firstVersion);
  assert.equal(model.scaling[4].omlx[0].checkpoint, firstCheckpoint);
  assert.equal(model.scaling[1].omlx_spec[0].runtimeVersion, undefined);
  assert.deepEqual(model.runs[4].omlx_spec, { aborted: true, runtimeVersion: stoppedVersion });

  const html = render(components.ModelPanel, { model, hw: hardware, primary: true });
  const [charts, notes] = html.split('<details class="scale-details"><summary>Run notes</summary>');
  for (const value of [firstCheckpoint, lastCheckpoint, variantCheckpoint, firstVersion, lastVersion]) {
    assert.ok(!charts.includes(value), value);
  }
  const metadata = (version, checkpoint) => `<span class="scale-also-num">${version}</span> <span class="scale-also-num">${checkpoint}</span>`;
  const label = seriesLabel(model, "omlx");
  const variantLabel = seriesLabel(model, "omlx_spec");
  assert.ok(notes.includes(`${label}, One session, ${early} to ${panel.stops.at(-1)} ${metadata(legacyVersion, legacyCheckpoint)}`));
  assert.ok(notes.includes(`${label}, Four sessions at once, ${early} to ${middle} ${metadata(firstVersion, firstCheckpoint)}`));
  assert.ok(notes.includes(`${label}, Four sessions at once, ${headline} ${metadata(lastVersion, lastCheckpoint)}`));
  assert.ok(notes.includes(`${variantLabel}, One session, ${early} <span class="scale-also-num">${legacyFormat}</span>`));
  assert.ok(notes.includes(`${variantLabel}, Four sessions at once, ${early} ${metadata(firstVersion, variantCheckpoint)}`));
  assert.ok(notes.includes(`${variantLabel}, Four sessions at once, ${middle} ${metadata(lastVersion, variantCheckpoint)}`));
  assert.ok(!notes.includes(stoppedVersion) && !notes.includes(stoppedCheckpoint));

  const rows = (streams) => render(components.ResultRows, { model, streams, run: model.runs[streams], guard: hardware.abortGiB });
  assert.ok(rows("1").includes(`<span class="t-ver">${legacyVersion}</span><span class="t-ckpt">${legacyCheckpoint}</span>`));
  assert.ok(rows("1").includes(`<span class="t-ver">${legacyVersion}</span><span class="t-ckpt">${legacyFormat}</span>`));
  assert.ok(!rows("1").includes(firstCheckpoint) && !rows("1").includes(lastCheckpoint));
  const queue = rows("4");
  assert.ok(queue.includes(`<span class="t-ver">${lastVersion}</span><span class="t-ckpt">${lastCheckpoint}</span>`));
  assert.ok(queue.includes(`<span class="t-ver">${stoppedVersion}</span></td>`));
  assert.ok(!queue.includes(variantCheckpoint) && !queue.includes(stoppedCheckpoint));
});

test("old rival rows keep format and shared labels when only Vesperforge records a new repository", () => {
  const model = synthetic(2);
  const ownCheckpoint = "ExampleOrg/Released";
  const historicCheckpoint = "ExampleOrg/Shared";
  const format = "NVFP4/MXFP8";
  model.checkpoint = historicCheckpoint;
  const rival = model.scaling[1].omlx.at(-1);
  assert.equal(pointCheckpoint(model, "omlx", rival), historicCheckpoint);
  model.checkpoint = format;
  assert.equal(pointCheckpoint(model, "omlx", rival), format);

  model.checkpoint = ownCheckpoint;
  model.scaling[1].vf[0].checkpoint = ownCheckpoint;
  assert.equal(pointCheckpoint(model, "omlx", rival), undefined);
  model.seriesFormat = { omlx: format };
  assert.equal(pointCheckpoint(model, "omlx", rival), format);
  const run = headlineRuns(model.scaling)[1];
  const rows = (model) => render(components.ResultRows, { model, streams: "1", run, guard: machine.abortGiB });
  assert.ok(rows(model).includes(`${seriesLabel(model, "omlx")}<span class="t-ckpt">${format}</span>`));

  const shared = { ...model, seriesCheckpoint: { omlx: historicCheckpoint } };
  assert.equal(pointCheckpoint(shared, "omlx", rival), historicCheckpoint);
  assert.ok(rows(shared).includes(`${seriesLabel(shared, "omlx")}<span class="t-ckpt">${historicCheckpoint}</span>`));
});

test("a chart caption renders its takeaway and optional native run notes", () => {
  const model = models[0];
  const render = (note) => scalePanel({ ...model, scaling: { ...model.scaling, note } }, machine);
  assert.doesNotMatch(render(undefined), /class="scale-note"|Run notes/);
  const short = render({ summary: "Four sessions complete." });
  assert.match(short, /class="scale-note"><p>Four sessions complete\.<\/p>/);
  assert.doesNotMatch(short, /<details|Run notes/);
  const withDetails = render({ summary: "Four sessions complete.", details: ["0.0 MiB swap.", "Memory < 218 GiB."] });
  assert.match(withDetails, /<details class="scale-details"><summary>Run notes<\/summary><ul><li>0\.0 MiB swap\.<\/li><li>Memory &lt; 218 GiB\.<\/li><\/ul><\/details>/);
});

test("every measured curve has a brief takeaway and retains its run details", () => {
  for (const hw of machines) {
    for (const model of hw.models) {
      const where = `${hw.id}/${model.id}`;
      const { summary, details } = model.scaling.note;
      assert.ok(summary.length > 0 && summary.length <= 100, `${where} takeaway length`);
      assert.ok(details.length && details.every((item) => item.trim()), `${where} run details`);
    }
  }
});

test("panel headers and table rows retain the legacy checkpoint labels", () => {
  const heads = [...benchmarks().matchAll(/<div class="panel-head-main">([\s\S]*?)<\/div>/g)].map((m) => m[1]);
  assert.equal(heads.length, machines.flatMap((hw) => hw.models).length);
  let i = 0;
  for (const hw of machines) {
    for (const model of hw.models) {
      assert.ok(model.checkpoint, `${hw.id}/${model.id} missing checkpoint`);
      const head = heads[i++];
      const runs = Object.values(model.runs);
      const curves = ["1", "4"].flatMap((width) => Object.values(model.scaling?.[width] ?? {}).flat());
      if ([...runs.flatMap(Object.values), ...curves].some((point) => point?.checkpoint !== undefined)) continue;
      const ids = new Set(runs.flatMap(Object.keys));
      for (const id of ids) {
        if (!isSelf(id)) continue;
        const checkpoint = model.seriesCheckpoint?.[id] ?? model.checkpoint;
        assert.ok(head.includes(render("span", { className: "panel-ckpt", children: checkpoint })), `${hw.id}/${model.id}/${id}`);
      }
      assert.match(head, /class="panel-ver">Vesperforge v[^<]+<\/span><span class="panel-ckpt">/);
    }
  }
  const table = fullTable();
  assert.match(table, /<span class="t-sub">200K, 1 session<\/span><span class="t-ckpt">4-bit MLX SafeTensors<\/span><\/th>/);
  const pro = machines.find(({ id }) => id === "m5-pro");
  for (const id of ["qwen4", "q27"]) {
    const model = pro.models.find((entry) => entry.id === id);
    const run = model.runs[1].vf_gguf;
    const version = run.vfVersion ?? model.seriesVersion.vf_gguf;
    const stop = run.ctx === model.contextByStream?.[1] ? undefined : run.ctx;
    const label = seriesLabel(model, "vf_gguf", stop);
    const checkpoint = render("span", { className: "t-ckpt", children: pointCheckpoint(model, "vf_gguf", run) });
    assert.ok(table.includes(`${label} <span class="t-ver">v${version}</span>${checkpoint}`), `${pro.id}/${id}`);
  }
  assert.doesNotMatch(table, /table-note/);
});

for (const [machineId, modelId, id] of [
  ["m5-ultra", "inkling2", "vf"],
  ["m5-ultra", "krea2", "vf"],
  ["m5-max", "qwen4", "vf_gguf"],
]) {
  test(`${modelId} marks an unrecorded measured checkpoint across charts and the full table`, () => {
    const readJson = (path) => JSON.parse(readFileSync(new URL(path, import.meta.url), "utf8"));
    const catalog = readJson("../../benchmarks/catalog.json");
    const hw = catalog.machines.find(({ id }) => id === machineId);
    const panel = hw.panels.find(({ id }) => id === modelId);
    const snapshot = readJson(`../../benchmarks/results/${machineId}/${modelId}.json`);
    const fallback = panel.seriesCheckpoint[id] ?? panel.checkpoint;
    const points = snapshot.series[id].streams[1];
    const eligible = panel.stops.filter((stop) => points[stop]?.status === "ok");
    const selected = panel.defaultStop ?? eligible[1];
    const historical = eligible.find((stop) => stop !== selected);
    const mark = (cell, source) => {
      delete cell.checkpoint;
      cell.provenance = { source };
    };
    panel.defaultStop = selected;
    for (const width of Object.values(snapshot.series[id].streams)) {
      for (const cell of Object.values(width)) mark(cell, "legacy_imported_0065b411");
    }
    mark(points[selected], "measured");
    const newSource = "ExampleOrg/Recorded";
    if (modelId === "inkling2") {
      const explicit = eligible.find((stop) => stop !== selected && stop !== historical);
      mark(points[explicit], "measured");
      points[explicit].checkpoint = newSource;
      const stopped = snapshot.series[id].streams[4][historical];
      stopped.status = "aborted";
      stopped.provenance = { source: "measured" };
    }
    if (modelId === "krea2") {
      for (const width of Object.values(snapshot.series.vf_bf16.streams)) {
        for (const cell of Object.values(width)) mark(cell, "legacy_imported_0065b411");
      }
    }
    const rivalSource = "ExampleOrg/Rival";
    if (id === "vf_gguf") {
      panel.seriesCheckpoint.vf = panel.seriesFormat.vf = "NVFP4/MXFP8";
      mark(snapshot.series.vf.streams[1][selected], "measured");
      mark(snapshot.series.omlx.streams[1][selected], "external");
      snapshot.series.omlx.streams[1][selected].checkpoint = rivalSource;
    }

    const project = (data) => projectBenchmarkView({
      catalog: { ...catalog, machines: [{ ...hw, panels: [panel] }] },
      results: new Map([[`${machineId}/${modelId}`, data]]),
    }).models[0];
    const prepared = JSON.parse(JSON.stringify(snapshot), (_, value) =>
      value && typeof value === "object" && Object.hasOwn(value, "provenance") ? preparePublicCell(value) : value);
    assert.doesNotMatch(JSON.stringify(prepared), /provenance/);
    const model = project(snapshot);
    assert.deepEqual(project(prepared), model);
    const selectedIndex = panel.stops.indexOf(selected);
    const series = model.scaling[1][id];
    assert.equal(model.runs[1][id].checkpoint, null);
    assert.equal(series[selectedIndex].checkpoint, null);
    assert.equal(pointCheckpoint(model, id, series[panel.stops.indexOf(historical)]), fallback);
    const rows = render(components.ResultRows, { model, streams: "1", run: model.runs[1], guard: hw.abortGiB });
    assert.match(rows, /class="t-ckpt">Source not recorded<\/span>/);
    const { mixed } = checkpointDisplay(model);
    const chart = render(components.ScalingChart, { model, streams: "1", hw, shown: selectedIndex, checkpointSeries: mixed });
    assert.match(chart, /class="scale-also-num">Source not recorded<\/span>/);

    if (modelId === "inkling2") {
      assert.ok(series.some((point) => point?.checkpoint === newSource));
      const stopped = model.scaling[4][id][panel.stops.indexOf(historical)];
      assert.equal(stopped.checkpoint, undefined);
      assert.equal(pointCheckpoint(model, id, stopped), undefined);
    }
    if (modelId === "krea2") {
      const html = render(components.ModelPanel, { model, hw, primary: true });
      const name = seriesLabel(model, "vf_bf16");
      const checkpoint = panel.seriesCheckpoint.vf_bf16;
      assert.ok(html.includes(`<span class="panel-ckpt"><span>${name}</span> <span>${checkpoint}</span></span>`));
    }
    if (id === "vf_gguf") {
      assert.equal(model.runs[1].vf.checkpoint, undefined);
      assert.equal(pointCheckpoint(model, "vf", model.runs[1].vf), "NVFP4/MXFP8");
      assert.equal(model.runs[1].omlx.checkpoint, rivalSource);
      assert.ok(rows.includes(rivalSource));
    }
  });
}

test("a partial checkpoint refresh keeps stable badges and lists mixed sources at their own stops", () => {
  const legacy = synthetic(6);
  legacy.checkpoint = "Legacy SafeTensors";
  legacy.seriesFormat = { vf: "SafeTensors", vf_gguf: "GGUF" };
  legacy.seriesCheckpoint = { vf_gguf: "Legacy GGUF" };
  for (const width of [1, 4]) legacy.scaling[width].vf_gguf = legacy.scaling[width].vf.map((point) => ({ ...point }));
  legacy.runs = headlineRuns(legacy.scaling);
  const renderPanel = (model) => render(components.ModelPanel, { model, hw: machine, primary: true });
  const legacyPanel = renderPanel(legacy);
  assert.match(legacyPanel, /class="panel-ckpt">Legacy SafeTensors<\/span><span class="panel-ckpt">Legacy GGUF<\/span>/);
  assert.doesNotMatch(legacyPanel, /Run notes|scale-checkpoint/);

  const first = "ExampleOrg/Model + ExampleTeam/Tuned";
  const last = "ExampleTeam/Model-v2";
  const model = { ...legacy, scaling: { ...legacy.scaling, 4: { ...legacy.scaling[4] } } };
  const [early, next, halted, later, old, final] = model.scaling[4].vf;
  model.scaling[4].vf = [
    { ...early, checkpoint: first }, { ...next, checkpoint: first }, { ctx: halted.ctx, aborted: true },
    { ...later, checkpoint: first }, old, { ...final, checkpoint: last },
  ];
  model.runs = headlineRuns(model.scaling);
  const { mixed } = checkpointDisplay(model);
  const override = { ...model, seriesCheckpoint: { vf: "Legacy MLX" } };
  assert.equal(pointCheckpoint(override, "vf", old), "Legacy MLX");
  assert.equal(pointCheckpoint(override, "vf", model.scaling[4].vf[0]), first);
  assert.equal(pointCheckpoint(override, "vf", model.scaling[4].vf[2]), undefined);
  const panel = renderPanel(model);
  const [charts, notes] = panel.split('<details class="scale-details"><summary>Run notes</summary>');
  assert.equal((panel.match(/class="panel-ckpt"/g) ?? []).length, 1);
  assert.ok(panel.includes(`<span class="panel-ckpt"><span>${seriesLabel(model, "vf_gguf")}</span> <span>Legacy GGUF</span></span>`));
  const displayed = (markup) => [...markup.matchAll(/class="scale-checkpoint"><span>([^<]*)<\/span> <span class="scale-also-num">([^<]*)</g)]
    .map(([, labels, checkpoint]) => [labels, checkpoint]);
  const own = seriesLabel(model, "vf");
  assert.deepEqual(displayed(charts), [[own, model.checkpoint], [own, last]]);
  assert.ok(!charts.includes(first));
  assert.ok(notes.includes(`${own}, Four sessions at once, ${early.ctx} to ${next.ctx}, ${later.ctx} <span class="scale-also-num">${first}</span>`));
  assert.ok(!notes.includes(halted.ctx));

  const selected = (streams, shown, metricKey) => displayed(render(components.ScalingChart, {
    model, hw: machine, streams, shown, metricKey, checkpointSeries: mixed,
  }));
  assert.deepEqual(selected("4", 0, "decode"), [[own, first]]);
  assert.deepEqual(selected("4", 1, "memory"), [[own, first]]);
  assert.deepEqual(selected("4", 2, "decode"), []);
  assert.deepEqual(selected("4", 4, "decode"), [[own, model.checkpoint]]);
  assert.deepEqual(selected("4", 5, "decode"), [[own, last]]);
  assert.deepEqual(selected("1", 1, "decode"), [[own, model.checkpoint]]);
});

test("a checkpoint shared by all own curves survives rivals with different formats", () => {
  const model = synthetic(2);
  const checkpoint = "ExampleOrg/Model";
  model.checkpoint = "Legacy SafeTensors";
  model.seriesFormat = { vf: "SafeTensors", vf_gguf: "GGUF" };
  delete model.scaling[4];
  for (const point of model.scaling[1].vf) point.checkpoint = checkpoint;
  model.scaling[1].vf_gguf = model.scaling[1].vf.map((point) => ({ ...point, checkpoint: undefined }));
  model.seriesCheckpoint = { vf_gguf: checkpoint };
  model.runs = headlineRuns(model.scaling);
  model.context = model.scaling.stops.at(-1);
  const panel = render(components.ModelPanel, { model, hw: machine, primary: true });
  assert.match(panel, /class="panel-ckpt">ExampleOrg\/Model<\/span>/);
  assert.equal((panel.match(/class="panel-ckpt"/g) ?? []).length, 1);
  assert.doesNotMatch(panel, /scale-checkpoint|Legacy SafeTensors/);
  const different = { ...model, seriesCheckpoint: { vf_gguf: "Legacy GGUF" } };
  const distinctPanel = render(components.ModelPanel, { model: different, hw: machine, primary: true });
  assert.ok(distinctPanel.includes(`<span class="panel-ckpt"><span>${seriesLabel(model, "vf")}</span> <span>${checkpoint}</span></span>`));
  assert.ok(distinctPanel.includes(`<span class="panel-ckpt"><span>${seriesLabel(model, "vf_gguf")}</span> <span>Legacy GGUF</span></span>`));

  const rowsFor = (run) => render(components.ResultRows, { model, streams: "1", run, guard: machine.abortGiB });
  const split = rowsFor(model.runs[1]);
  assert.match(split, /class="t-engine">[^<]+<span class="t-ckpt">Legacy SafeTensors<\/span>/);
  assert.doesNotMatch(split, /class="t-ckpt">[^<]+<\/span><\/th>/);
  const rows = rowsFor({ ...model.runs[1], omlx: { timeout: 30 } });
  assert.match(rows, /class="t-ckpt">ExampleOrg\/Model<\/span><\/th>/);
  assert.equal((rows.match(/class="t-ckpt"/g) ?? []).length, 1);
  assert.doesNotMatch(rows, /Legacy SafeTensors/);
  assert.doesNotMatch(rowsFor({ vf: { aborted: true } }), /class="t-ckpt"/);
});

test("the MOSS panel header follows the single-image checkpoint", () => {
  const hw = machines.find(({ id }) => id === "m5-ultra");
  const model = structuredClone(hw.models.find(({ id }) => id === "moss"));
  const legacyCheckpoint = "Legacy SafeTensors";
  const queueCheckpoint = "ExampleOrg/Queue + ExampleTeam/Adapter";
  model.checkpoint = legacyCheckpoint;
  model.seriesCheckpoint = { ...model.seriesCheckpoint, vf: legacyCheckpoint };
  for (const point of model.scaling[1].vf) {
    if (point) delete point.checkpoint;
  }
  delete model.runs[1].vf.checkpoint;
  model.runs[4].vf.checkpoint = queueCheckpoint;

  const renderPanel = (model) => render(components.ModelPanel, { model, hw, primary: true });
  const panelLabels = (panel) => [...panel.matchAll(/class="panel-ckpt">(.*?)<\/span>/g)].map((match) => match[1]);
  const panel = renderPanel(model);
  assert.deepEqual(panelLabels(panel), [legacyCheckpoint]);
  assert.ok(!panel.includes(queueCheckpoint));
  const queue = render(components.ResultRows, { model, streams: "4", run: model.runs[4], guard: hw.abortGiB });
  assert.ok(queue.includes(`<span class="t-ckpt">${queueCheckpoint}</span>`));

  const refreshed = structuredClone(model);
  for (const point of refreshed.scaling[1].vf.filter(isFinished)) point.checkpoint = queueCheckpoint;
  refreshed.runs[1].vf.checkpoint = queueCheckpoint;
  assert.deepEqual(panelLabels(renderPanel(refreshed)), [queueCheckpoint]);
});

test("bars attach a mixed checkpoint to its own runtime and stream once", () => {
  const result = { prefill: 10, decode: 20, memory: 30 };
  const first = "ExampleOrg/Model";
  const last = "ExampleTeam/Model-v2";
  const model = {
    id: "bar-test", name: "Bar test", checkpoint: "Legacy SafeTensors",
    seriesFormat: { vf: "SafeTensors", vf_gguf: "GGUF" },
    seriesCheckpoint: { vf_gguf: "Legacy GGUF" },
    runs: {
      1: { vf: { ...result, checkpoint: first }, vf_gguf: result, omlx: result },
      4: { vf: { ...result, checkpoint: last }, vf_gguf: { aborted: true }, omlx: result },
    },
  };
  const panel = render(components.ModelPanel, { model, hw: machine, primary: true });
  assert.ok(panel.includes(`<span class="panel-ckpt"><span>${seriesLabel(model, "vf_gguf")}</span> <span>Legacy GGUF</span></span>`));
  assert.deepEqual([...panel.matchAll(/class="bar-name">([^<]+)<span class="bar-ckpt">([^<]+)/g)].map(([, label, checkpoint]) => [label, checkpoint]), [
    [seriesLabel(model, "vf"), first], [seriesLabel(model, "vf"), last],
  ]);
});

test("benchmark definitions fold under three visible lines of benchmark metadata", () => {
  const html = benchNote();
  const [overview, details] = html.split('<details class="bench-details">');
  assert.equal((overview.match(/<p>/g) ?? []).length, 3);
  assert.match(overview, /0\.0 MiB host swap growth/);
  assert.match(overview, />Methodology<\/a>/);
  assert.match(details.trimStart(), /^<summary>Metric definitions<\/summary>/);
  for (const name of ["Union generation", "Steady decode", "Batch E2E", "TTFT"]) {
    assert.ok(details.includes(`<dt>${name}</dt>`));
  }
});
