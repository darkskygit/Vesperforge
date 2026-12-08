// Every number on the page lives here. The hero readout, the memory map, the benchmark panels and
// the full table are all rendered from this file at build time (src/render.js), so a figure is
// changed once, in one place. Values are as measured; the page computes the ratios.

/** Runtimes compared, in the order they are drawn. `self` is this project; `tone` picks the chart stroke. */
export const engines = {
  vf: { name: "Vesperforge", self: true },
  omlx: { name: "oMLX", version: "0.8.5 at 1M and M5 Max, 0.8.4 to 0.8.5 at 8K to 200K", tone: "tone-1" },
  omlx_spec: { name: "oMLX Lightning", version: "0.8.5 with speculative decoding", tone: "tone-2" },
  inferd: { name: "inferd (exact)", version: "0.7.0, BF16 KV", tone: "tone-3" },
  inferd_fast: { name: "inferd (fast)", version: "0.7.0, 8-bit KV", tone: "tone-4" },
  llama: { name: "llama.cpp", version: "b13019 Metal, GGUF Q4_K_M", tone: "tone-3" },
  vllm: { name: "vllm-metal", version: "0.34.0", tone: "tone-2" },
  sglang: { name: "SGLang-MLX", tone: "tone-3" },
  comfy: { name: "ComfyUI", version: "warm runs", tone: "tone-1" },
};

/**
 * One measurement: a number, `{ aborted: true, memory? }` when the run hit the host memory guard
 * and was stopped, or `{ stalled: true, memory }` when a runtime stalled with 0% GPU utilization.
 * `null` at a scaling stop means that runtime was not swept at that intermediate context length.
 * Rows: `prefill` and `decode` in tok/s (or `seconds` per image), `memory` in GiB (peak process
 * physical footprint). `streams` is the number of concurrent sessions.
 */
const ABORTED = { aborted: true };

const STOPS_1M = ["8K", "32K", "64K", "128K", "256K", "512K", "1M"];
const STOPS_200K = ["8K", "32K", "64K", "128K", "200K"];
const STOPS_GGUF = ["8K", "128K", "1M"];
const STOPS_M5MAX_QWEN4 = ["8K", "32K", "128K", "256K"];
const STOPS_M5MAX_GGUF = ["8K", "128K"];
const STOPS_M5MAX_Q27 = ["8K", "64K", "200K"];

/**
 * Extract the headline `runs` of a scaled model from the last stop where `vf` ran in each stream,
 * keeping curves and summary tables in lockstep. Optional `extraRuns` append table-only variants
 * (such as different KV precision presets) without cluttering same-precision charts.
 */
function headlineRuns(scaling, extraRuns = {}) {
  const runs = {};
  for (const streams of ["1", "4"]) {
    const bucket = scaling[streams];
    let idx = scaling.stops.length - 1;
    while (idx > 0 && (!bucket.vf[idx] || bucket.vf[idx].aborted || bucket.vf[idx].stalled)) idx--;
    runs[streams] = {};
    for (const [id, points] of Object.entries(bucket)) {
      const pt = points[idx];
      if (!pt) continue;
      const { ctx, ...rest } = pt;
      runs[streams][id] = rest.aborted ? (rest.memory != null ? { aborted: true, memory: rest.memory } : ABORTED) : rest;
    }
    if (extraRuns[streams]) {
      for (const [id, val] of Object.entries(extraRuns[streams])) runs[streams][id] = val;
    }
  }
  return runs;
}

const QWEN4_ULTRA_SCALING = {
  stops: STOPS_1M,
  note: "All 14 Vesperforge stops (8K to 1M at W=1 and W=4) run on the 0.0.14 release build with M5 matrix-accelerated sparse-attention prefill scoring, tiled 1M sparse-attention decode selection, default 6-gram copy drafting and 0.0 MiB host swap delta, so single-session decode speed varies with real prompt-tail repetition across depths. Non-power-of-two prefill checkpoints (3,438 and 23,918 tokens) are reported in docs/benchmarks.md. oMLX Lightning (speculative decoding enabled) was measured at 8K, 128K, 512K and 1M. inferd (exact, BF16 KV) ran with --agents 4 --context 1048576 --spill off at 8K, 128K and 1M, pre-allocating a 186.6 GiB pool at startup (physical footprint directly measured at 8K and 128K W=1 and 8K W=4, unprobed longer cells left blank). Dotted spans bridge unmeasured stops.",
  1: {
    vf: [
      { ctx: "8K", prefill: 10110.9, decode: 293.6, memory: 35.1 },
      { ctx: "32K", prefill: 9910.8, decode: 216.5, memory: 35.8 },
      { ctx: "64K", prefill: 9739.5, decode: 220.1, memory: 38.1 },
      { ctx: "128K", prefill: 9423.7, decode: 211.8, memory: 44.0 },
      { ctx: "256K", prefill: 8936.7, decode: 279.5, memory: 46.9 },
      { ctx: "512K", prefill: 8136.0, decode: 221.7, memory: 52.6 },
      { ctx: "1M", prefill: 6934.9, decode: 235.3, memory: 64.1 },
    ],
    omlx: [
      { ctx: "8K", prefill: 7481.3, decode: 122.4, memory: 36.1 },
      { ctx: "32K", prefill: 9209.7, decode: 133.1, memory: 37.1 },
      { ctx: "64K", prefill: 9489.7, decode: 106.6, memory: 38.2 },
      { ctx: "128K", prefill: 9149.9, decode: 140.5, memory: 40.5 },
      { ctx: "256K", prefill: 8390.5, decode: 129.9, memory: 45.8 },
      { ctx: "512K", prefill: 7097.2, decode: 108.7, memory: 59.0 },
      { ctx: "1M", prefill: 5325.7, decode: 90.6, memory: 96.5 },
    ],
    omlx_spec: [
      { ctx: "8K", prefill: 9319.7, decode: 43.0, memory: 36.8 },
      null,
      null,
      { ctx: "128K", prefill: 8757.4, decode: 83.7, memory: 41.4 },
      null,
      { ctx: "512K", prefill: 6730.0, decode: 71.8, memory: 54.8 },
      { ctx: "1M", prefill: 4989.7, decode: 43.1, memory: 83.6 },
    ],
    inferd: [
      { ctx: "8K", prefill: 5263.3, decode: 311.1, memory: 186.6 },
      null,
      null,
      { ctx: "128K", prefill: 5979.4, decode: 146.1, memory: 186.6 },
      null,
      null,
      { ctx: "1M", prefill: 2205.3, decode: 157.0, memory: null },
    ],
  },
  4: {
    vf: [
      { ctx: "8K", prefill: 9959.5, decode: 353.0, memory: 37.2 },
      { ctx: "32K", prefill: 9867.0, decode: 349.7, memory: 39.8 },
      { ctx: "64K", prefill: 9714.2, decode: 350.5, memory: 44.2 },
      { ctx: "128K", prefill: 9358.4, decode: 342.9, memory: 53.4 },
      { ctx: "256K", prefill: 8603.7, decode: 315.5, memory: 64.1 },
      { ctx: "512K", prefill: 7468.7, decode: 321.5, memory: 86.9 },
      { ctx: "1M", prefill: 6082.2, decode: 314.3, memory: 131.7 },
    ],
    omlx: [
      { ctx: "8K", prefill: 7604.6, decode: 110.3, memory: 36.4 },
      { ctx: "32K", prefill: 9155.6, decode: 105.4, memory: 41.3 },
      { ctx: "64K", prefill: 9165.9, decode: 95.3, memory: 46.5 },
      { ctx: "128K", prefill: 8896.8, decode: 78.7, memory: 55.6 },
      { ctx: "256K", prefill: 8215.7, decode: 57.9, memory: 74.1 },
      { ctx: "512K", prefill: 6993.2, decode: 36.9, memory: 118.5 },
      { ctx: "1M", aborted: true },
    ],
    omlx_spec: [
      { ctx: "8K", prefill: 7880.7, decode: 90.5, memory: 38.0 },
      null,
      null,
      { ctx: "128K", prefill: 8345.2, decode: 55.5, memory: 56.0 },
      null,
      { ctx: "512K", prefill: 6559.9, decode: 26.0, memory: 116.8 },
      { ctx: "1M", prefill: 4903.6, decode: 11.9, memory: 183.2 },
    ],
    inferd: [
      { ctx: "8K", prefill: 8847.3, decode: 153.8, memory: 186.7 },
      null,
      null,
      { ctx: "128K", prefill: 7021.6, decode: 6.8, memory: null },
      null,
      null,
      { ctx: "1M", prefill: 2944.5, decode: 2.5, memory: null },
    ],
  },
};

const FLASH_ULTRA_SCALING = {
  stops: STOPS_1M,
  note: "All 14 Vesperforge stops (8K to 1M at W=1 and W=4) run on the 0.0.14 release build with M5 matrix-accelerated sparse-attention prefill scoring, tiled 1M sparse-attention decode selection, default 6-gram copy drafting and 0.0 MiB host swap delta, so single-session decode speed varies with real prompt-tail repetition across depths. At four 1M sessions, Vesperforge keeps the 29.1 GiB per-layer embedding tables resident within the 240 GiB headroom budget (210.2 GiB physical peak, 178.4 tok/s active decode, measured standalone with zero environment overrides) and drops to 180.7 GiB automatically under pressure or with disk streaming forced. oMLX Lightning runs the same checkpoint with speculative decoding enabled at 8K, 128K and 1M. Both oMLX configurations hit the 218 GiB memory guard at four 1M sessions. Dotted spans bridge unmeasured stops.",
  1: {
    vf: [
      { ctx: "8K", prefill: 5175.6, decode: 122.8, memory: 103.4 },
      { ctx: "32K", prefill: 5145.6, decode: 122.6, memory: 105.0 },
      { ctx: "64K", prefill: 5098.8, decode: 124.8, memory: 107.2 },
      { ctx: "128K", prefill: 4994.2, decode: 121.0, memory: 111.9 },
      { ctx: "256K", prefill: 4832.8, decode: 119.8, memory: 115.3 },
      { ctx: "512K", prefill: 4551.1, decode: 127.1, memory: 122.0 },
      { ctx: "1M", prefill: 4115.7, decode: 146.5, memory: 134.1 },
    ],
    omlx: [
      { ctx: "8K", prefill: 4943.9, decode: 117.3, memory: 103.3 },
      { ctx: "32K", prefill: 5139.3, decode: 110.9, memory: 104.2 },
      { ctx: "64K", prefill: 5092.9, decode: 105.1, memory: 105.5 },
      { ctx: "128K", prefill: 4963.7, decode: 94.8, memory: 107.9 },
      { ctx: "256K", prefill: 4681.5, decode: 88.3, memory: 113.2 },
      { ctx: "512K", prefill: 4159.7, decode: 77.4, memory: 127.6 },
      { ctx: "1M", prefill: 3408.0, decode: 65.4, memory: 163.5 },
    ],
    omlx_spec: [
      { ctx: "8K", prefill: 4841.6, decode: 48.0, memory: 105.0 },
      null,
      null,
      { ctx: "128K", prefill: 4798.7, decode: 86.3, memory: 109.9 },
      null,
      null,
      { ctx: "1M", prefill: 3253.5, decode: 33.5, memory: 152.7 },
    ],
  },
  4: {
    vf: [
      { ctx: "8K", prefill: 4738.5, decode: 201.8, memory: 105.7 },
      { ctx: "32K", prefill: 4730.6, decode: 194.7, memory: 108.4 },
      { ctx: "64K", prefill: 4690.5, decode: 191.7, memory: 113.4 },
      { ctx: "128K", prefill: 4604.7, decode: 183.0, memory: 121.6 },
      { ctx: "256K", prefill: 4463.1, decode: 180.2, memory: 134.8 },
      { ctx: "512K", prefill: 4217.7, decode: 171.7, memory: 161.6 },
      { ctx: "1M", prefill: 3833.9, decode: 169.6, memory: 210.2 },
    ],
    omlx: [
      { ctx: "8K", prefill: 3438.0, decode: 58.9, memory: 103.2 },
      { ctx: "32K", prefill: 4795.2, decode: 58.6, memory: 108.3 },
      { ctx: "64K", prefill: 4876.5, decode: 54.0, memory: 112.5 },
      { ctx: "128K", prefill: 4823.7, decode: 47.0, memory: 124.6 },
      { ctx: "256K", prefill: 4579.9, decode: 36.5, memory: 146.9 },
      { ctx: "512K", prefill: 4077.7, decode: 25.9, memory: 194.4 },
      { ctx: "1M", aborted: true },
    ],
    omlx_spec: [
      { ctx: "8K", prefill: 2688.1, decode: 42.1, memory: 105.3 },
      null,
      null,
      { ctx: "128K", prefill: 4620.6, decode: 38.8, memory: 126.1 },
      null,
      null,
      { ctx: "1M", aborted: true },
    ],
  },
};

const DSV41_ULTRA_SCALING = {
  stops: STOPS_200K,
  note: "Measured on the community 3.0-bit mixed-precision MLX checkpoint (no speculative draft weights) with default flags (lossless 3-gram copy drafting at K=3 and barrier-free W=2..4 fused MoE) and 0.0 MiB host swap delta on real multi-turn sessions cut at natural conversation turns. Single-session decode varies with natural prompt-tail repetition across depths (2.29 tok/step at 8K and 1.31 tok/step at 200K). Because the four natural prompts differ in length by 1,000 to 4,700 tokens, the union-window four-session rate includes sibling prefill overlap while timed active decode steps (127/127 full-width ticks, excluding warm-up requests) run at 58.0 to 80.5 tok/s across 8K to 200K. On the 0.0.10 binary, 8K single-session (256 tokens) and four-session (4x128 tokens) runs match their unaccelerated baselines across every raw u32 token ID, and under --precision exact all 20/20 short-prompt lanes across all five model families plus 4/4 DeepSeek 128K lanes (127 four-wide ticks at 62.22 tok/s) match their W=1 raw u32 token ID sequences identically. oMLX 0.8.4 did not serve this checkpoint.",
  1: {
    vf: [
      { ctx: "8K", prefill: 871.2, decode: 56.0, memory: 206.4 },
      { ctx: "32K", prefill: 1214.0, decode: 34.2, memory: 206.4 },
      { ctx: "64K", prefill: 1294.7, decode: 37.1, memory: 207.2 },
      { ctx: "128K", prefill: 1350.6, decode: 25.4, memory: 208.6 },
      { ctx: "200K", prefill: 1332.9, decode: 28.4, memory: 210.1 },
    ],
  },
  4: {
    vf: [
      { ctx: "8K", prefill: 961.9, decode: 32.1, memory: 210.6 },
      { ctx: "32K", prefill: 1328.5, decode: 50.3, memory: 210.8 },
      { ctx: "64K", prefill: 1396.0, decode: 27.2, memory: 211.0 },
      { ctx: "128K", prefill: 1438.9, decode: 36.0, memory: 213.5 },
      { ctx: "200K", prefill: 1398.0, decode: 53.2, memory: 215.7 },
    ],
  },
};

const GLM_ULTRA_SCALING = {
  stops: STOPS_200K,
  note: "Measured on real multi-turn sessions cut at natural conversation turns with 0.0 MiB Vesperforge swap delta against cached oMLX 0.8.4 and 0.8.5 baselines on the exact same prompts. The 8K to 200K single-session stops and 200K four-session stop reflect the 0.0.12 vectorized transition-band sparse indexer build, while the 8K to 128K four-session stops carry forward 0.0.8 measurements.",
  1: {
    vf: [
      { ctx: "8K", prefill: 1815.0, decode: 72.5, memory: 176.5 },
      { ctx: "32K", prefill: 1951.3, decode: 70.0, memory: 176.6 },
      { ctx: "64K", prefill: 1969.5, decode: 67.5, memory: 177.1 },
      { ctx: "128K", prefill: 1940.4, decode: 68.1, memory: 177.9 },
      { ctx: "200K", prefill: 1906.3, decode: 64.8, memory: 178.9 },
    ],
    omlx: [
      { ctx: "8K", prefill: 2030.0, decode: 60.0, memory: 180.2 },
      { ctx: "32K", prefill: 2065.2, decode: 59.1, memory: 180.2 },
      { ctx: "64K", prefill: 1990.9, decode: 57.9, memory: 180.2 },
      { ctx: "128K", prefill: 2002.7, decode: 55.9, memory: 180.2 },
      { ctx: "200K", prefill: 1936.5, decode: 55.2, memory: 180.1 },
    ],
  },
  4: {
    vf: [
      { ctx: "8K", prefill: 1652.6, decode: 101.9, memory: 176.6 },
      { ctx: "32K", prefill: 1937.7, decode: 104.4, memory: 177.9 },
      { ctx: "64K", prefill: 1951.0, decode: 103.3, memory: 179.4 },
      { ctx: "128K", prefill: 1933.6, decode: 103.4, memory: 182.6 },
      { ctx: "200K", prefill: 1936.1, decode: 96.5, memory: 185.7 },
    ],
    omlx: [
      { ctx: "8K", prefill: 1553.3, decode: 40.3, memory: 180.2 },
      { ctx: "32K", prefill: 1896.8, decode: 31.3, memory: 180.2 },
      { ctx: "64K", prefill: 2007.4, decode: 57.4, memory: 182.8 },
      { ctx: "128K", prefill: 1962.5, decode: 34.6, memory: 187.1 },
      { ctx: "200K", prefill: 1949.7, decode: 23.7, memory: 193.1 },
    ],
  },
};

const Q27_ULTRA_SCALING = {
  stops: STOPS_200K,
  note: "Intermediate stops (8K, 32K, 64K and 128K) run on real multi-turn sessions cut at natural conversation turns against oMLX 0.8.5 with 0.0 MiB host swap delta on both runtimes. The 200K stop carries the paired 200K headline run (vllm-metal and SGLang-MLX at 200K are listed in the full table below).",
  1: {
    vf: [
      { ctx: "8K", prefill: 1769.7, decode: 76.0, memory: 18.2 },
      { ctx: "32K", prefill: 1571.4, decode: 63.6, memory: 20.0 },
      { ctx: "64K", prefill: 1363.0, decode: 60.4, memory: 22.0 },
      { ctx: "128K", prefill: 1064.2, decode: 49.0, memory: 26.3 },
      { ctx: "200K", prefill: 870.6, decode: 39.9, memory: 30.4 },
    ],
    omlx: [
      { ctx: "8K", prefill: 1624.8, decode: 45.0, memory: 20.2 },
      { ctx: "32K", prefill: 1495.2, decode: 40.9, memory: 21.7 },
      { ctx: "64K", prefill: 1299.9, decode: 37.4, memory: 23.6 },
      { ctx: "128K", prefill: 1014.3, decode: 32.1, memory: 27.8 },
      { ctx: "200K", prefill: 862.0, decode: 26.6, memory: 34.0 },
    ],
  },
  4: {
    vf: [
      { ctx: "8K", prefill: 1760.4, decode: 94.8, memory: 23.0 },
      { ctx: "32K", prefill: 1567.7, decode: 78.7, memory: 29.3 },
      { ctx: "64K", prefill: 1358.7, decode: 69.7, memory: 37.7 },
      { ctx: "128K", prefill: 1057.8, decode: 54.4, memory: 55.0 },
      { ctx: "200K", prefill: 839.4, decode: 43.1, memory: 75.4 },
    ],
    omlx: [
      { ctx: "8K", prefill: 1446.4, decode: 49.8, memory: 23.5 },
      { ctx: "32K", prefill: 1426.9, decode: 35.6, memory: 32.1 },
      { ctx: "64K", prefill: 1263.7, decode: 30.5, memory: 42.6 },
      { ctx: "128K", prefill: 1004.0, decode: 24.2, memory: 69.7 },
      { ctx: "200K", prefill: 833.1, decode: 5.2, memory: 105.6 },
    ],
  },
};

const QWEN4_GGUF_ULTRA_SCALING = {
  stops: STOPS_GGUF,
  note: "Both runtimes load the exact same three-shard community Q4_K_M GGUF checkpoint (no speculative draft weights). llama.cpp stalled at four 1M sessions at 122.7 GiB with 0% GPU utilization. With disk streaming enabled for GGUF per-layer embedding tables, single-session Vesperforge drops to 24.2 / 34.3 / 52.3 GiB and four 128K sessions drop to 39.6 GiB with bit-identical output.",
  1: {
    vf: [
      { ctx: "8K", prefill: 8481.6, decode: 89.2, memory: 34.7 },
      { ctx: "128K", prefill: 7910.9, decode: 81.6, memory: 44.9 },
      { ctx: "1M", prefill: 5077.1, decode: 61.3, memory: 62.7 },
    ],
    llama: [
      { ctx: "8K", prefill: 2621.2, decode: 99.1, memory: 21.4 },
      { ctx: "128K", prefill: 2402.7, decode: 77.5, memory: 29.0 },
      { ctx: "1M", prefill: 1580.5, decode: 33.5, memory: 56.5 },
    ],
  },
  4: {
    vf: [
      { ctx: "8K", prefill: 8258.5, decode: 207.9, memory: 37.3 },
      { ctx: "128K", prefill: 8263.4, decode: 187.7, memory: 52.6 },
      { ctx: "1M", prefill: 4648.0, decode: 158.3, memory: 124.0 },
    ],
    llama: [
      { ctx: "8K", prefill: 2606.9, decode: 51.0, memory: 24.1 },
      { ctx: "128K", prefill: 2362.9, decode: 3.0, memory: 44.0 },
      { ctx: "1M", stalled: true, memory: 122.7 },
    ],
  },
};

const QWEN4_M5MAX_SCALING = {
  stops: STOPS_M5MAX_QWEN4,
  note: "On 64 GB unified memory, Vesperforge streams large per-layer embedding tables from disk with zero swap, saving 7.5 to 13.5 GiB against oMLX default (up to 14.2 GiB against oMLX Lightning) while running four 128K sessions at 229.2 tok/s. Prefill on this 64 GB host ran at 2,862.8 to 3,843.1 tok/s against oMLX 5,162.8 to 6,131.6 tok/s. oMLX Lightning exceeded the 52 GiB memory guard on four 128K sessions. 256K was measured on one session only.",
  1: {
    vf: [
      { ctx: "8K", prefill: 2862.8, decode: 148.3, memory: 22.7 },
      { ctx: "32K", prefill: 3028.8, decode: 150.3, memory: 23.7 },
      { ctx: "128K", prefill: 3458.1, decode: 143.1, memory: 32.5 },
      { ctx: "256K", prefill: 3269.4, decode: 104.0, memory: 35.3 },
    ],
    omlx: [
      { ctx: "8K", prefill: 6131.6, decode: 72.7, memory: 36.2 },
      { ctx: "32K", prefill: 5980.2, decode: 106.4, memory: 37.2 },
      { ctx: "128K", prefill: 5667.6, decode: 104.0, memory: 40.0 },
      { ctx: "256K", prefill: 5162.8, decode: 96.7, memory: 45.3 },
    ],
    omlx_spec: [
      { ctx: "8K", prefill: 5922.7, decode: 156.1, memory: 36.6 },
      { ctx: "32K", prefill: 5762.2, decode: 149.4, memory: 37.9 },
      { ctx: "128K", prefill: 5423.1, decode: 116.7, memory: 40.8 },
      { ctx: "256K", prefill: 4914.6, decode: 91.9, memory: 45.3 },
    ],
  },
  4: {
    vf: [
      { ctx: "8K", prefill: 3352.1, decode: 246.1, memory: 25.3 },
      { ctx: "32K", prefill: 3565.4, decode: 241.9, memory: 27.8 },
      { ctx: "128K", prefill: 3843.1, decode: 229.2, memory: 41.1 },
      null,
    ],
    omlx: [
      { ctx: "8K", prefill: 5317.4, decode: 80.4, memory: 36.2 },
      { ctx: "32K", prefill: 5781.9, decode: 73.2, memory: 40.6 },
      { ctx: "128K", prefill: 5443.4, decode: 46.7, memory: 52.0 },
      null,
    ],
    omlx_spec: [
      { ctx: "8K", prefill: 4556.4, decode: 68.4, memory: 37.3 },
      { ctx: "32K", prefill: 5404.2, decode: 61.5, memory: 42.1 },
      { ctx: "128K", aborted: true },
      null,
    ],
  },
};

const QWEN4_GGUF_M5MAX_SCALING = {
  stops: STOPS_M5MAX_GGUF,
  note: "Clean-idle 64 GB measurement loading the three-shard community Q4_K_M GGUF (no speculative draft weights) with default flags, warm converted shard cache and zero host swap growth (-8.0 MiB swap delta). Prompts are real multi-turn sessions cut at natural conversation turns (7,620 to 11,057 tokens at 8K and 128,697 to 133,530 tokens at 128K); four-session active decode steps reach 84.8 tok/s at 8K and 128.8 tok/s at 128K.",
  1: {
    vf: [
      { ctx: "8K", prefill: 4456.1, decode: 77.2, memory: 25.3 },
      { ctx: "128K", prefill: 4374.8, decode: 69.5, memory: 34.0 },
    ],
  },
  4: {
    vf: [
      { ctx: "8K", prefill: 3825.6, decode: 76.0, memory: 30.4 },
      { ctx: "128K", prefill: 4497.5, decode: 105.1, memory: 41.8 },
    ],
  },
};

const Q27_M5MAX_SCALING = {
  stops: STOPS_M5MAX_Q27,
  note: "On 64 GB unified memory, inferd 0.7.0 pre-allocates 50.2 to 51.4 GiB (host-monitored job footprint) even for a 15 GiB dense checkpoint. inferd (fast, 8-bit KV) was halted by the host memory guard at 51.4 GiB on four 64K sessions while Vesperforge ran at 40.1 tok/s in 32.8 GiB. 200K was measured on one session only.",
  1: {
    vf: [
      { ctx: "8K", prefill: 1130.4, decode: 32.7, memory: 16.1 },
      { ctx: "64K", prefill: 847.8, decode: 26.7, memory: 19.6 },
      { ctx: "200K", prefill: 482.4, decode: 18.1, memory: 28.2 },
    ],
    omlx: [
      { ctx: "8K", prefill: 932.8, decode: 30.8, memory: 19.3 },
      { ctx: "64K", prefill: 817.6, decode: 24.7, memory: 22.9 },
      { ctx: "200K", prefill: 486.0, decode: 16.9, memory: 31.3 },
    ],
    inferd: [
      { ctx: "8K", prefill: 1036.7, decode: 30.2, memory: 51.1 },
      { ctx: "64K", prefill: 908.5, decode: 22.4, memory: 51.1 },
      null,
    ],
    inferd_fast: [
      { ctx: "8K", prefill: 848.3, decode: 24.0, memory: 50.2 },
      { ctx: "64K", prefill: 783.5, decode: 18.4, memory: 50.2 },
      null,
    ],
  },
  4: {
    vf: [
      { ctx: "8K", prefill: 878.7, decode: 94.6, memory: 18.8 },
      { ctx: "64K", prefill: 679.8, decode: 40.1, memory: 32.8 },
      null,
    ],
    omlx: [
      { ctx: "8K", prefill: 737.3, decode: 28.2, memory: 21.7 },
      { ctx: "64K", prefill: 670.8, decode: 9.2, memory: 42.9 },
      null,
    ],
    inferd: [
      { ctx: "8K", prefill: 1188.5, decode: 15.7, memory: 51.4 },
      { ctx: "64K", prefill: 916.9, decode: 1.7, memory: 51.4 },
      null,
    ],
    inferd_fast: [
      { ctx: "8K", prefill: 1087.5, decode: 13.7, memory: 51.4 },
      { ctx: "64K", aborted: true, memory: 51.4 },
      null,
    ],
  },
};

/** Every measured machine, primary first. Each carries its own memory ceiling and model suite. */
export const machines = [
  {
    id: "m5-ultra",
    name: "Mac Studio",
    chip: "Apple M5 Ultra",
    spec: "256 GB unified memory",
    memoryGiB: 256,
    abortGiB: 218,
    models: [
      {
        id: "qwen4",
        name: "Qwen4-35B-A3B",
        kind: "Mixture of experts",
        inputs: "Text, images",
        weights: "MLX, Hugging Face SafeTensors, GGUF",
        context: "1M",
        contextNote: "1,040,000-token engineering sessions",
        scaling: QWEN4_ULTRA_SCALING,
        runs: headlineRuns(QWEN4_ULTRA_SCALING, {
          1: { inferd_fast: { prefill: 2222.2, decode: 158.0, memory: null } },
          4: { inferd_fast: { prefill: 2883.4, decode: 3.5, memory: null } },
        }),
      },
      {
        id: "flash",
        name: "Qwen3.8-Flash-Next",
        kind: "Mixture of experts",
        inputs: "Text, images",
        weights: "MLX, Hugging Face SafeTensors, GGUF",
        context: "1M",
        contextNote: "998,000-token engineering sessions",
        scaling: FLASH_ULTRA_SCALING,
        runs: headlineRuns(FLASH_ULTRA_SCALING),
      },
      {
        id: "qwen4-gguf",
        name: "Qwen4-35B-A3B (GGUF)",
        variantOf: "qwen4",
        kind: "Mixture of experts",
        inputs: "Text",
        weights: "Community Q4_K_M GGUF (3 shards, no speculative head)",
        context: "1M",
        contextNote: "Same Q4_K_M GGUF file, 8K to 1M sessions",
        scaling: QWEN4_GGUF_ULTRA_SCALING,
        runs: headlineRuns(QWEN4_GGUF_ULTRA_SCALING),
      },
      {
        id: "glm",
        name: "GLM-5.3-Flash",
        kind: "Mixture of experts",
        inputs: "Text, images",
        weights: "MLX, Hugging Face SafeTensors, GGUF",
        context: "200K",
        contextNote: "8K to 200K engineering sessions",
        scaling: GLM_ULTRA_SCALING,
        runs: headlineRuns(GLM_ULTRA_SCALING),
      },
      {
        id: "deepseek41",
        name: "DeepSeek-V4.1-Flash",
        kind: "Mixture of experts",
        inputs: "Text",
        weights: "MLX (affine 2, 3-bit g64, mxfp8/mxfp4 g32, BF16) with packed Engram tensors",
        context: "200K",
        contextNote: "8K to 200K engineering sessions (3.0-bit MLX checkpoint)",
        scaling: DSV41_ULTRA_SCALING,
        runs: headlineRuns(DSV41_ULTRA_SCALING),
      },
      {
        id: "q27",
        name: "Qwen3.8-27B",
        kind: "Dense",
        inputs: "Text, images",
        weights: "MLX, Hugging Face SafeTensors, GGUF",
        context: "200K",
        contextNote: "8K to 200K engineering sessions",
        scaling: Q27_ULTRA_SCALING,
        runs: headlineRuns(Q27_ULTRA_SCALING, {
          1: {
            vllm: { prefill: 646.5, decode: 27.4, memory: 71.7 },
            sglang: { prefill: 815.5, decode: 29.4, memory: 58.1 },
          },
          4: {
            vllm: { prefill: 548.1, decode: 0.4, memory: 97.8 },
            sglang: ABORTED,
          },
        }),
      },
      {
        id: "moss",
        name: "MOSS-Image",
        kind: "Image generation",
        inputs: "Text to image",
        weights: "BF16 transformer, FP32 VAE, LoRA",
        context: "1024 × 1024",
        contextNote: "1024 × 1024, 50 steps",
        image: true,
        runs: {
          1: {
            vf: { seconds: 65.3, memory: 16.0 },
            comfy: { seconds: 90.1, memory: 33.0 },
          },
          4: {
            vf: { seconds: 64.2, memory: 23.3 },
            comfy: { seconds: 90.2, memory: 34.8 },
          },
        },
      },
    ],
  },
  {
    id: "m5-max",
    name: "Mac Studio",
    chip: "Apple M5 Max",
    spec: "64 GB unified memory",
    memoryGiB: 64,
    abortGiB: 52,
    models: [
      {
        id: "qwen4",
        name: "Qwen4-35B-A3B",
        kind: "Mixture of experts",
        inputs: "Text, images",
        context: "128K / 256K",
        contextNote: "8K to 256K sessions on 64 GB unified memory",
        contextByStream: { 1: "256K", 4: "128K" },
        scaling: QWEN4_M5MAX_SCALING,
        runs: headlineRuns(QWEN4_M5MAX_SCALING),
      },
      {
        id: "qwen4-gguf",
        name: "Qwen4-35B-A3B (GGUF)",
        variantOf: "qwen4",
        kind: "Mixture of experts",
        inputs: "Text",
        weights: "Community Q4_K_M GGUF (3 shards, no speculative head)",
        context: "128K",
        contextNote: "Community Q4_K_M GGUF, 8K to 128K sessions on 64 GB unified memory",
        scaling: QWEN4_GGUF_M5MAX_SCALING,
        runs: headlineRuns(QWEN4_GGUF_M5MAX_SCALING),
      },
      {
        id: "q27",
        name: "Qwen3.8-27B",
        kind: "Dense",
        inputs: "Text, images",
        context: "64K / 200K",
        contextNote: "8K to 200K sessions on 64 GB unified memory",
        contextByStream: { 1: "200K", 4: "64K" },
        scaling: Q27_M5MAX_SCALING,
        runs: headlineRuns(Q27_M5MAX_SCALING),
      },
      {
        id: "moss",
        name: "MOSS-Image",
        kind: "Image generation",
        inputs: "Text to image",
        context: "1024 × 1024",
        contextNote: "1024 × 1024, 50 steps, 64 GB unified memory",
        image: true,
        runs: {
          1: {
            vf: { seconds: 163.3, memory: 14.9 },
          },
          4: {
            vf: { seconds: 169.5, memory: 14.1 },
          },
        },
      },
    ],
  },
];

/** Primary machine exports preserved for hero, memory map, model catalog and OG preview. */
export const machine = machines[0];
export const abortGiB = machine.abortGiB;
export const models = machine.models;

/** Catalog entries without benchmark rows, listed with the supported models. */
export const catalogExtras = [
  {
    name: "MiniMax-H3-Image",
    stripNames: ["MiniMax-H3-Image"],
    kind: "Image generation",
    inputs: "Text to image",
    weights: "Diffusers BF16 transformer, 50-layer Qwen3-VL encoder, FP32 ViT-VAE",
    context: "1024 × 1024",
  },
  {
    name: "Real-ESRGAN, Real-CUGAN",
    stripNames: ["Real-ESRGAN", "Real-CUGAN"],
    kind: "Super-resolution",
    inputs: "Image to image",
    weights: "F32, F16 or BF16 (.safetensors, .pth)",
    context: "2×, 3×, 4×",
  },
];

/** The figure the hero leads with. */
export const hero = { model: "qwen4", streams: 1 };
