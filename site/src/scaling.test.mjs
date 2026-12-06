// The context-scaling charts (src/scaling.js): the data's shape, the geometry, the readouts, and
// that any model with `scaling`, at any number of stops and runtimes, renders without code naming it.
import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync, existsSync } from "node:fs";
import { models, machines, abortGiB, machine } from "./data/benchmarks.js";
import { METRICS, VB, TICKS, axis, xAt, stopAt, series, seriesIds, firstStop, readout, scaleChart, scalePanel, defaultAt } from "./scaling.js";
import { gain, leadTag, num } from "./format.js";

const strip = ({ ctx, ...rest }) => rest;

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
      assert.ok(ids.length >= 2, "at least one compared runtime");

      for (const w of ["1", "4"]) {
        const bucket = m.scaling[w];
        assert.ok(bucket?.vf, `${hw.id}/${m.id} W=${w} missing vf`);
        // Last stop where vf ran in this stream must match m.runs[w].
        let lastVf = stops.length - 1;
        while (lastVf > 0 && (!bucket.vf[lastVf] || bucket.vf[lastVf].aborted || bucket.vf[lastVf].stalled)) lastVf--;
        assert.ok(bucket.vf[lastVf] && !bucket.vf[lastVf].aborted, `${hw.id}/${m.id} W=${w} vf finished`);

        for (const [id, pts] of Object.entries(bucket)) {
          assert.equal(pts.length, stops.length, `${hw.id}/${m.id} W=${w}/${id}`);
          pts.forEach((p, i) => {
            if (!p) return;
            assert.equal(p.ctx, stops[i], `${hw.id}/${m.id} W=${w}/${id} point ${i}`);
            if (!p.aborted && !p.stalled) {
              assert.ok(p.prefill > 0 && p.decode > 0, `${hw.id}/${m.id} W=${w}/${id} ${p.ctx} speeds`);
              assert.ok(p.memory === null || p.memory > 0, `${hw.id}/${m.id} W=${w}/${id} ${p.ctx} memory`);
            }
          });
          // Once a run aborts it stays aborted at every longer measured stop.
          const s = pts.findIndex((p) => Boolean(p?.aborted));
          if (s >= 0) assert.ok(pts.slice(s).filter(Boolean).every((p) => p.aborted), `${hw.id}/${m.id} W=${w}/${id} resumes after aborting`);
          if (pts[lastVf]) {
            const expected = strip(pts[lastVf]);
            const want = expected.aborted ? (expected.memory != null ? { aborted: true, memory: expected.memory } : { aborted: true }) : expected;
            assert.deepEqual(m.runs[w][id], want, `${hw.id}/${m.id} W=${w}/${id} runs`);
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
  // At 1M W=1 decode, VF leads every runtime including inferd (161.9 vs 157.0 exact).
  assert.doesNotMatch(one, /class="lead-tag is-behind"/);
  // At 8K W=1 decode, inferd (exact) leads VF (311.1 vs 212.0), so lead tag must be neutral is-behind.
  const one8k = readout(q, "1", "decode", 0, ultra);
  assert.match(one8k, /class="lead-tag is-behind"/);
  assert.ok(one.includes(`At ${q.scaling.stops[last]}<`));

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

test("the chart code names no model and counts no stops", () => {
  const allIds = new Set(machines.flatMap((hw) => hw.models.map((m) => m.id)));
  for (const f of ["scaling.js", "site.js"]) {
    const src = readFileSync(new URL(f, import.meta.url), "utf8");
    for (const id of allIds) assert.ok(!src.includes(`"${id}"`), `${f} names ${id}`);
    assert.doesNotMatch(src, /\b7\b/, `${f} has a literal 7`);
  }
  const css = readFileSync(new URL("site.css", import.meta.url), "utf8");
  assert.doesNotMatch(css, /\.scale[^{]*\[data-i=/, "site.css places a stop by index");
});

const built = new URL("../dist/index.html", import.meta.url);
test("the built page draws every machine's scaled models as charts and the rest as bars", { skip: !existsSync(built) && "run npm run build first" }, () => {
  const html = readFileSync(built, "utf8");
  for (const [hi, hw] of machines.entries()) {
    assert.ok(html.includes(`data-hw-panel="${hw.id}"`), `missing hardware panel ${hw.id}`);
    for (const m of hw.models) {
      const pid = hi === 0 ? `panel-${m.id}` : `panel-${hw.id}-${m.id}`;
      const start = html.indexOf(`id="${pid}"`);
      assert.ok(start > 0, `missing ${pid}`);
      const panel = html.slice(start).split('role="tabpanel"')[0];
      if (m.scaling) {
        assert.match(panel, new RegExp(`class="scale" data-hw="${hw.id}" data-model="${m.id}" data-show="decode"`));
        assert.equal((panel.match(/class="scale-chart"/g) ?? []).length, 2);
      } else {
        assert.doesNotMatch(panel, /class="scale"/);
        if (!m.image) assert.equal((panel.match(/Prefill speed/g) ?? []).length, 2, `${hw.id}/${m.name}: prefill in the panel`);
      }
    }
  }
});
