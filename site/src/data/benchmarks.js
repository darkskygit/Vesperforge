// Every number on the page lives here. The hero readout, the memory map, the benchmark panels and
// the full table are all rendered from this file at build time (src/render.js), so a figure is
// changed once, in one place. Values are as measured; the page computes the ratios.

/** Runtimes compared, in the order they are drawn. `self` is this project; `tone` picks the chart stroke. */
export const engines = {
  vf: { name: "Vesperforge", self: true },
  vf_gguf: { name: "Vesperforge", self: true, tone: "is-self-alt" },
  vf_bf16: { name: "Vesperforge", self: true, tone: "is-self-alt" },
  omlx: { name: "oMLX", version: "0.8.4 to 0.8.5", tone: "tone-1" },
  omlx_spec: { name: "oMLX Lightning", version: "0.8.5", tone: "tone-2" },
  inferd: { name: "inferd exact", version: "0.7.0, BF16 KV", tone: "tone-3" },
  inferd_fast: { name: "inferd fast", version: "0.7.0, 8-bit KV", tone: "tone-4" },
  llama: { name: "llama.cpp", version: "b13019 to b13077 Metal", tone: "tone-4" },
  vllm: { name: "vllm-metal", version: "0.34.0", tone: "tone-2" },
  sglang: { name: "SGLang-MLX", tone: "tone-3" },
  comfy: { name: "ComfyUI", tone: "tone-1" },
  diffusers: { name: "Diffusers MPS", version: "0.43.0", tone: "tone-1" },
  mflux: { name: "mflux", version: "0.24.0", tone: "tone-1" },
  sdcpp: { name: "stable-diffusion.cpp", tone: "tone-2" },
};

/**
 * One measurement: a number, `{ aborted: true, memory? }` when the run hit the host memory guard
 * and was stopped, or `{ stalled: true, memory }` when a runtime stalled with 0% GPU utilization.
 * `null` at a scaling stop means that runtime was not swept at that intermediate context length.
 * Rows: `prefill` and `decode` in tok/s (or `seconds` per image), `memory` in GiB (peak process
 * physical footprint). `streams` is the number of concurrent sessions.
 */
const ABORTED = Object.freeze({ aborted: true });

const STOPS_1M = ["8K", "32K", "64K", "128K", "256K", "512K", "1M"];
const STOPS_200K = ["8K", "32K", "64K", "128K", "200K"];
const STOPS_3_1M = ["8K", "200K", "1M"];
const STOPS_M5MAX_QWEN4 = ["8K", "32K", "128K", "256K"];
const STOPS_M5MAX_Q27 = ["8K", "64K", "200K"];
const STOPS_IMG_3 = ["512×512", "768×768", "1024×1024"];
const STOPS_IMG_4 = ["512×512", "768×768", "1024×1024", "1536×1536"];
const STOPS_IMG_5 = ["512×512", "768×768", "1024×1024", "1536×1536", "2048×2048"];

/**
 * Extract the headline `runs` of a scaled model from `defaultStop` (when finished) or the last
 * stop where `vf` ran in each stream, keeping curves and summary tables in lockstep. When a
 * secondary Vesperforge variant stopped at an earlier stop, or another runtime aborted or stalled
 * before the headline stop, fall back to its last measured stop and keep `ctx` (or `res`) so the
 * full table shows the exact stop. Optional `extraRuns` append table-only variants without
 * cluttering charts.
 */
export function headlineRuns(scaling, extraRuns = {}) {
  const runs = {};
  for (const streams of ["1", "4"]) {
    const bucket = scaling[streams];
    if (!bucket?.vf) continue;
    const defIdx = scaling.defaultStop ? scaling.stops.indexOf(scaling.defaultStop) : -1;
    let idx = defIdx;
    if (idx < 0 || !bucket.vf[idx] || bucket.vf[idx].aborted || bucket.vf[idx].stalled) {
      idx = scaling.stops.length - 1;
      while (idx > 0 && (!bucket.vf[idx] || bucket.vf[idx].aborted || bucket.vf[idx].stalled)) idx--;
    }
    runs[streams] = {};
    for (const [id, points] of Object.entries(bucket)) {
      let pt = points[idx];
      let ptIdx = idx;
      if (!pt) {
        for (let j = idx - 1; j >= 0; j--) {
          const prev = points[j];
          if (!prev) continue;
          if (engines[id]?.self || prev.aborted || prev.stalled) {
            pt = prev;
            ptIdx = j;
          }
          break;
        }
      }
      if (!pt) continue;
      const { ctx, res, ...rest } = pt;
      const entry = rest.aborted ? (rest.memory != null ? { aborted: true, memory: rest.memory } : { aborted: true }) : { ...rest };
      if (ptIdx !== idx) {
        if (ctx) entry.ctx = ctx;
        else if (res) entry.res = res;
      }
      runs[streams][id] = entry;
    }
    if (extraRuns[streams]) {
      for (const [id, val] of Object.entries(extraRuns[streams])) runs[streams][id] = val;
    }
  }
  return runs;
}

const QWEN4_ULTRA_SCALING = {
  stops: STOPS_1M,
  note: "Measured on real multi-turn sessions cut at natural conversation turns with 0.0 MiB host swap growth. SafeTensors rows run a 4-bit quantized checkpoint with a speculative head. GGUF rows run the three-shard Q4_K_M checkpoint (without a speculative head) on both Vesperforge and llama.cpp, where llama.cpp stalled at four 1M sessions (122.7 GiB, 0% GPU). On a GGUF checkpoint with a native speculative head (Unsloth UD-Q4_K_XL), Vesperforge reaches 194.9 tok/s at one 1M session (69.0 GiB) and 234.6 tok/s across four 1M sessions (136.7 GiB). oMLX Lightning was measured at 8K, 128K, 512K and 1M. inferd exact (BF16 KV) pre-allocated a 186.6 GiB pool at startup (footprint probed at 8K and 128K W=1 and 8K W=4). Dotted spans bridge unmeasured stops.",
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
    vf_gguf: [
      { ctx: "8K", prefill: 8481.6, decode: 89.2, memory: 34.7 },
      null,
      null,
      { ctx: "128K", prefill: 7910.9, decode: 81.6, memory: 44.9 },
      null,
      null,
      { ctx: "1M", prefill: 6565.2, decode: 91.2, memory: 63.0 },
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
    llama: [
      { ctx: "8K", prefill: 2621.2, decode: 99.1, memory: 21.4 },
      null,
      null,
      { ctx: "128K", prefill: 2402.7, decode: 77.5, memory: 29.0 },
      null,
      null,
      { ctx: "1M", prefill: 1580.5, decode: 33.5, memory: 56.5 },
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
    vf_gguf: [
      { ctx: "8K", prefill: 8258.5, decode: 207.9, memory: 37.3 },
      null,
      null,
      { ctx: "128K", prefill: 8263.4, decode: 187.7, memory: 52.6 },
      null,
      null,
      { ctx: "1M", prefill: 5711.3, decode: 198.2, memory: 124.2 },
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
    llama: [
      { ctx: "8K", prefill: 2606.9, decode: 51.0, memory: 24.1 },
      null,
      null,
      { ctx: "128K", prefill: 2362.9, decode: 3.0, memory: 44.0 },
      null,
      null,
      { ctx: "1M", stalled: true, memory: 122.7 },
    ],
  },
};

const FLASH_ULTRA_SCALING = {
  stops: STOPS_1M,
  note: "Measured on real multi-turn sessions cut at natural conversation turns with 0.0 MiB host swap growth on a 4-bit quantized SafeTensors checkpoint with a speculative head. At four 1M sessions, Vesperforge keeps the 29.1 GiB per-layer embedding tables resident within the 240 GiB budget (210.2 GiB peak) and automatically streams from disk under memory pressure (180.7 GiB). Both oMLX configurations hit the 218 GiB memory guard at four 1M sessions. Dotted spans bridge unmeasured stops.",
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
  note: "Measured on real multi-turn sessions cut at natural conversation turns with 0.0 MiB host swap growth. Single-session runs use the 3-bit mixed-precision SafeTensors checkpoint with its native 3-layer DSpark speculative drafter (bit-exact verification, adaptive 4 drafts below 64K / 3 drafts at 64K and above, confidence cutoff 0.4). Four-session throughput is measured over the union of active decode windows. The 200K W=4 run peaks at 208.7 GiB with DSpark disabled. The 8K to 128K W=4 curves are from the 0.0.20 baseline. oMLX did not serve this checkpoint.",
  1: {
    vf: [
      { ctx: "8K", prefill: 1073.1, decode: 65.1, memory: 210.8 },
      { ctx: "32K", prefill: 1369.8, decode: 67.8, memory: 211.1 },
      { ctx: "64K", prefill: 1414.0, decode: 41.5, memory: 211.4 },
      { ctx: "128K", prefill: 1392.8, decode: 35.2, memory: 212.1 },
      { ctx: "200K", prefill: 1355.7, decode: 40.5, memory: 212.7 },
    ],
  },
  4: {
    vf: [
      { ctx: "8K", prefill: 831.1, decode: 80.2, memory: 205.7 },
      { ctx: "32K", prefill: 1347.4, decode: 75.6, memory: 205.8 },
      { ctx: "64K", prefill: 1397.8, decode: 72.2, memory: 205.9 },
      { ctx: "128K", prefill: 1444.0, decode: 67.0, memory: 207.2 },
      { ctx: "200K", prefill: 1406.7, decode: 60.4, memory: 208.7 },
    ],
  },
};

const GLM_ULTRA_SCALING = {
  stops: STOPS_200K,
  note: "Measured on real multi-turn sessions cut at natural conversation turns with 0.0 MiB host swap growth on a 4-bit quantized SafeTensors checkpoint with a speculative head, against oMLX on the exact same prompts.",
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
  note: "Measured on real multi-turn sessions cut at natural conversation turns with 0.0 MiB host swap growth on a 4-bit SafeTensors checkpoint against oMLX on the exact same prompts. Additional 200K comparisons against vllm-metal and SGLang-MLX appear in the full table below.",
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

const LING32_ULTRA_SCALING = {
  stops: STOPS_3_1M,
  note: "Measured on real multi-turn sessions cut at natural conversation turns with 0.0 MiB host swap growth on the native FP8 SafeTensors checkpoint (120.4 GiB) with its native NextN speculative head at one session (87.0% acceptance at 8K, 77.8% at 200K, 60.0% at 1M with 4x YaRN). Four-session runs decode without drafting across 4M live tokens in 152.2 GiB.",
  1: {
    vf: [
      { ctx: "8K", prefill: 3313.9, decode: 83.0, memory: 126.2 },
      { ctx: "200K", prefill: 2011.5, decode: 54.8, memory: 126.7 },
      { ctx: "1M", prefill: 746.8, decode: 19.2, memory: 132.7 },
    ],
  },
  4: {
    vf: [
      { ctx: "8K", prefill: 3406.0, decode: 138.5, memory: 123.3 },
      { ctx: "200K", prefill: 1885.1, decode: 78.6, memory: 127.3 },
      { ctx: "1M", prefill: 652.0, decode: 28.4, memory: 152.2 },
    ],
  },
};

const INKLING2_ULTRA_SCALING = {
  stops: STOPS_3_1M,
  note: "Measured on real multi-turn sessions cut at natural conversation turns with 0.0 MiB host swap growth on the native NVFP4 and MXFP8 SafeTensors checkpoint (18.3 GiB) with its native 3-layer DSpark speculative head at one session. Four-session runs decode without drafting. 1M was measured on one session only.",
  1: {
    vf: [
      { ctx: "8K", prefill: 2880.6, decode: 71.7, memory: 23.9 },
      { ctx: "200K", prefill: 2548.6, decode: 55.3, memory: 30.0 },
      { ctx: "1M", prefill: 980.3, decode: 6.7, memory: 58.2 },
    ],
  },
  4: {
    vf: [
      { ctx: "8K", prefill: 4902.8, decode: 91.5, memory: 24.8 },
      { ctx: "200K", prefill: 2804.1, decode: 51.4, memory: 47.5 },
      null,
    ],
  },
};

const MOSS_ULTRA_SCALING = {
  stops: STOPS_IMG_5,
  defaultStop: "1024×1024",
  note: "Measured on 256 GB Apple M5 Ultra at 50 steps (CFG 3, all 84 layers per step, no skipped layers) with 0.0 MiB host swap growth. Vesperforge runs an FP32 residual trunk with dynamically prescaled FP16 projections and staged unloading (16.0 to 43.9 GiB, saving 21% to 38% memory vs mflux across all five resolutions while leading in speed at 512×512 to 1024×1024 and tying at 1536×1536). mflux runs unscaled BF16 with the 9B text encoder resident (25.3 to 66.0 GiB). Single-image and four-image queue ComfyUI baselines (1024×1024) appear in the full table below.",
  1: {
    vf: [
      { res: "512×512", seconds: 16.3, memory: 16.0 },
      { res: "768×768", seconds: 34.7, memory: 16.0 },
      { res: "1024×1024", seconds: 63.9, memory: 16.0 },
      { res: "1536×1536", seconds: 177.8, memory: 31.6 },
      { res: "2048×2048", seconds: 394.8, memory: 43.9 },
    ],
    mflux: [
      { res: "512×512", seconds: 19.1, memory: 25.3 },
      { res: "768×768", seconds: 36.2, memory: 25.3 },
      { res: "1024×1024", seconds: 64.8, memory: 25.6 },
      { res: "1536×1536", seconds: 177.8, memory: 40.2 },
      { res: "2048×2048", seconds: 385.7, memory: 66.0 },
    ],
  },
};

const KREA2_ULTRA_SCALING = {
  stops: STOPS_IMG_5,
  defaultStop: "1024×1024",
  note: "Measured on 256 GB Apple M5 Ultra at 8 steps (Turbo, CFG 1) with 0.0 MiB host swap growth. Vesperforge runs both the 8-bit rotated checkpoint and the BF16 checkpoint across all five resolutions. mflux is plotted in 8-bit (in BF16 mflux measured 8.1 s at 512×512, 13.1 s at 768×768, 20.7 s at 1024×1024 in 70.5 GiB, 48.8 s at 1536×1536 and 100.0 s at 2048×2048 in 162.8 GiB). stable-diffusion.cpp is plotted in 8-bit with flash attention and CPU VAE offloading (in BF16 it measured 30.8 s to 645.0 s across 512×512 to 2048×2048 in 28.1 to 29.0 GiB). Diffusers MPS 0.43.0 (BF16, 1024×1024) appears in the full table below.",
  1: {
    vf: [
      { res: "512×512", seconds: 2.5, memory: 14.1 },
      { res: "768×768", seconds: 4.4, memory: 14.2 },
      { res: "1024×1024", seconds: 9.3, memory: 14.8 },
      { res: "1536×1536", seconds: 22.7, memory: 16.7 },
      { res: "2048×2048", seconds: 48.2, memory: 19.4 },
    ],
    vf_bf16: [
      { res: "512×512", seconds: 3.8, memory: 25.0 },
      { res: "768×768", seconds: 7.1, memory: 25.1 },
      { res: "1024×1024", seconds: 12.6, memory: 25.8 },
      { res: "1536×1536", seconds: 31.1, memory: 27.5 },
      { res: "2048×2048", seconds: 62.2, memory: 30.3 },
    ],
    mflux: [
      { res: "512×512", seconds: 6.9, memory: 33.1 },
      { res: "768×768", seconds: 12.0, memory: 40.5 },
      { res: "1024×1024", seconds: 20.3, memory: 59.3 },
      { res: "1536×1536", seconds: 48.5, memory: 89.0 },
      { res: "2048×2048", seconds: 101.1, memory: 151.6 },
    ],
    sdcpp: [
      { res: "512×512", seconds: 39.8, memory: 14.6 },
      { res: "768×768", seconds: 48.0, memory: 14.6 },
      { res: "1024×1024", seconds: 77.6, memory: 14.7 },
      { res: "1536×1536", seconds: 336.4, memory: 15.1 },
      { res: "2048×2048", seconds: 664.2, memory: 15.5 },
    ],
  },
};

const ANIMA_TURBO_ULTRA_SCALING = {
  stops: STOPS_IMG_5,
  defaultStop: "1024×1024",
  note: "Measured on 256 GB Apple M5 Ultra at 10 steps (Turbo, CFG 1, Euler) with 0.0 MiB host swap growth. Tiled VAE decoding keeps Vesperforge between 5.0 and 6.0 GiB across all five resolutions (up to 23.8× less memory than mflux at 2048×2048, while leading mflux in speed at every stop). stable-diffusion.cpp is plotted with flash attention and CPU VAE offloading (its first 512×512 stop recorded a cold CPU VAE spike of 36.2 s before settling to 21.9 s CPU VAE at 768×768).",
  1: {
    vf: [
      { res: "512×512", seconds: 0.8, memory: 5.0 },
      { res: "768×768", seconds: 1.7, memory: 5.0 },
      { res: "1024×1024", seconds: 2.7, memory: 5.0 },
      { res: "1536×1536", seconds: 7.1, memory: 5.2 },
      { res: "2048×2048", seconds: 15.6, memory: 6.0 },
    ],
    mflux: [
      { res: "512×512", seconds: 2.8, memory: 24.3 },
      { res: "768×768", seconds: 4.3, memory: 31.6 },
      { res: "1024×1024", seconds: 5.6, memory: 50.3 },
      { res: "1536×1536", seconds: 10.7, memory: 80.0 },
      { res: "2048×2048", seconds: 20.9, memory: 142.6 },
    ],
    sdcpp: [
      { res: "512×512", seconds: 39.3, memory: 4.7 },
      { res: "768×768", seconds: 27.2, memory: 5.1 },
      { res: "1024×1024", seconds: 43.8, memory: 8.3 },
      { res: "1536×1536", seconds: 229.8, memory: 5.2 },
      { res: "2048×2048", seconds: 438.8, memory: 5.6 },
    ],
  },
};

const ANIMA_BASE_ULTRA_SCALING = {
  stops: STOPS_IMG_5,
  defaultStop: "1024×1024",
  note: "Measured on 256 GB Apple M5 Ultra at 30 steps (Base, CFG 4, Euler) with 0.0 MiB host swap growth. Vesperforge leads mflux at every resolution while using 4.9× to 24.1× less unified memory (5.9 GiB vs 142.6 GiB at 2048×2048). stable-diffusion.cpp is plotted with flash attention and CPU VAE offloading.",
  1: {
    vf: [
      { res: "512×512", seconds: 3.2, memory: 5.0 },
      { res: "768×768", seconds: 7.4, memory: 5.0 },
      { res: "1024×1024", seconds: 13.5, memory: 5.1 },
      { res: "1536×1536", seconds: 37.3, memory: 5.3 },
      { res: "2048×2048", seconds: 85.0, memory: 5.9 },
    ],
    mflux: [
      { res: "512×512", seconds: 5.5, memory: 24.3 },
      { res: "768×768", seconds: 10.1, memory: 31.6 },
      { res: "1024×1024", seconds: 17.0, memory: 50.3 },
      { res: "1536×1536", seconds: 42.0, memory: 80.0 },
      { res: "2048×2048", seconds: 93.8, memory: 142.6 },
    ],
    sdcpp: [
      { res: "512×512", seconds: 17.0, memory: 4.7 },
      { res: "768×768", seconds: 35.1, memory: 5.1 },
      { res: "1024×1024", seconds: 61.7, memory: 8.3 },
      { res: "1536×1536", seconds: 323.8, memory: 5.2 },
      { res: "2048×2048", seconds: 666.3, memory: 5.6 },
    ],
  },
};

const QWEN4_M5MAX_SCALING = {
  stops: STOPS_M5MAX_QWEN4,
  note: "Measured on 64 GB unified memory with 0.0 MiB host swap growth. SafeTensors rows run a 4-bit quantized checkpoint with a speculative head, streaming per-layer embedding tables from disk to save 7.5 to 13.5 GiB against oMLX (up to 14.2 GiB against oMLX Lightning, which hit the 52 GiB memory guard at four 128K sessions). GGUF rows run the three-shard Q4_K_M checkpoint (without a speculative head). SafeTensors 256K was measured on one session only, and GGUF was measured at 8K and 128K. Dotted spans bridge unmeasured stops.",
  1: {
    vf: [
      { ctx: "8K", prefill: 2862.8, decode: 148.3, memory: 22.7 },
      { ctx: "32K", prefill: 3028.8, decode: 150.3, memory: 23.7 },
      { ctx: "128K", prefill: 3458.1, decode: 143.1, memory: 32.5 },
      { ctx: "256K", prefill: 3269.4, decode: 104.0, memory: 35.3 },
    ],
    vf_gguf: [
      { ctx: "8K", prefill: 4456.1, decode: 77.2, memory: 25.3 },
      null,
      { ctx: "128K", prefill: 4374.8, decode: 69.5, memory: 34.0 },
      null,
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
    vf_gguf: [
      { ctx: "8K", prefill: 3825.6, decode: 76.0, memory: 30.4 },
      null,
      { ctx: "128K", prefill: 4497.5, decode: 105.1, memory: 41.8 },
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

const Q27_M5MAX_SCALING = {
  stops: STOPS_M5MAX_Q27,
  note: "Measured on 64 GB unified memory on a 4-bit SafeTensors checkpoint with 0.0 MiB host swap growth. inferd pre-allocates 50.2 to 51.4 GiB even for a 15 GiB dense checkpoint, and inferd fast was halted by the host memory guard at 51.4 GiB on four 64K sessions. 200K was measured on one session only.",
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

const MOSS_M5MAX_SCALING = {
  stops: STOPS_IMG_5,
  defaultStop: "1024×1024",
  note: "Measured on 64 GB unified memory at 50 steps (CFG 3, all 84 layers per step, no skipped layers) with 0.0 MiB host swap growth for every published point. Vesperforge runs an FP32 residual trunk with dynamically prescaled FP16 128×64 cooperative projections, sequential CFG above 4,096 latent tokens and staged unloading through 2048×2048 (15.9 to 34.5 GiB, saving 33% to 41% memory vs mflux). mflux runs unscaled BF16 with the 9B text encoder resident (25.2 to 40.2 GiB) and tripped the host swap guard at 2048×2048.",
  1: {
    vf: [
      { res: "512×512", seconds: 25.4, memory: 15.9 },
      { res: "768×768", seconds: 54.7, memory: 15.9 },
      { res: "1024×1024", seconds: 122.9, memory: 17.0 },
      { res: "1536×1536", seconds: 434.6, memory: 23.6 },
      { res: "2048×2048", seconds: 1102.3, memory: 34.5 },
    ],
    mflux: [
      { res: "512×512", seconds: 30.3, memory: 25.2 },
      { res: "768×768", seconds: 58.7, memory: 25.2 },
      { res: "1024×1024", seconds: 112.7, memory: 25.5 },
      { res: "1536×1536", seconds: 397.1, memory: 40.2 },
      { res: "2048×2048", aborted: true },
    ],
  },
};

const KREA2_M5MAX_SCALING = {
  stops: STOPS_IMG_5,
  defaultStop: "1024×1024",
  note: "Measured on 64 GB Apple M5 Max at 8 steps (Turbo, CFG 1) with 0.0 MiB host swap growth for every published point. Vesperforge runs both the 8-bit rotated checkpoint and the BF16 checkpoint across all five resolutions. mflux is plotted in 8-bit (completing 512×512 and 768×768 in 33.0 to 40.4 GiB before tripping the host swap guard at 1024×1024, and in BF16 it measured 23.2 s at 512×512 in 44.2 GiB before swapping at 768×768). stable-diffusion.cpp (with flash attention enabled) ran the 8-bit checkpoint at 512×512 to 1024×1024 (and 355.7 s at 1024×1024 in BF16, 27.2 GiB) before exceeding the 600 s wall cap at 1536×1536.",
  1: {
    vf: [
      { res: "512×512", seconds: 3.5, memory: 14.1 },
      { res: "768×768", seconds: 7.8, memory: 14.4 },
      { res: "1024×1024", seconds: 14.3, memory: 14.9 },
      { res: "1536×1536", seconds: 40.8, memory: 17.0 },
      { res: "2048×2048", seconds: 96.7, memory: 20.0 },
    ],
    vf_bf16: [
      { res: "512×512", seconds: 8.1, memory: 24.9 },
      { res: "768×768", seconds: 13.6, memory: 25.1 },
      { res: "1024×1024", seconds: 22.6, memory: 25.8 },
      { res: "1536×1536", seconds: 54.3, memory: 27.7 },
      { res: "2048×2048", seconds: 114.5, memory: 30.6 },
    ],
    mflux: [
      { res: "512×512", seconds: 13.2, memory: 33.0 },
      { res: "768×768", seconds: 19.7, memory: 40.4 },
      { res: "1024×1024", aborted: true },
      null,
      null,
    ],
    sdcpp: [
      { res: "512×512", seconds: 24.4, memory: 14.0 },
      { res: "768×768", seconds: 54.4, memory: 14.1 },
      { res: "1024×1024", seconds: 99.8, memory: 14.2 },
      null,
      null,
    ],
  },
};

const ANIMA_TURBO_M5MAX_SCALING = {
  stops: STOPS_IMG_5,
  defaultStop: "1024×1024",
  note: "Measured on 64 GB Apple M5 Max at 10 steps (Turbo, CFG 1, Euler) with 0.0 MiB host swap growth for every published point. Tiled VAE decoding keeps 1536×1536 and 2048×2048 under 5.8 GiB. mflux ran 512×512 and 768×768 in 24.2 to 31.5 GiB before tripping the host swap guard at 1024×1024 (49.2 GiB peak). stable-diffusion.cpp is plotted with flash attention and CPU VAE offloading (faster than its Metal 3D VAE fallback: 66.0 s at 1024×1024, 379.9 s at 1536×1536 and 700.4 s at 2048×2048).",
  1: {
    vf: [
      { res: "512×512", seconds: 1.1, memory: 4.8 },
      { res: "768×768", seconds: 2.2, memory: 5.6 },
      { res: "1024×1024", seconds: 4.1, memory: 9.9 },
      { res: "1536×1536", seconds: 11.4, memory: 5.1 },
      { res: "2048×2048", seconds: 26.3, memory: 5.8 },
    ],
    mflux: [
      { res: "512×512", seconds: 3.6, memory: 24.2 },
      { res: "768×768", seconds: 4.7, memory: 31.5 },
      { res: "1024×1024", aborted: true },
      null,
      null,
    ],
    sdcpp: [
      { res: "512×512", seconds: 15.2, memory: 4.5 },
      { res: "768×768", seconds: 31.9, memory: 4.8 },
      { res: "1024×1024", seconds: 57.6, memory: 8.0 },
      null,
      null,
    ],
  },
};

const ANIMA_BASE_M5MAX_SCALING = {
  stops: STOPS_IMG_5,
  defaultStop: "1024×1024",
  note: "Measured on 64 GB Apple M5 Max at 30 steps (Base, CFG 4, Euler) with 0.0 MiB host swap growth for every published point. mflux ran 512×512 and 768×768 in 24.2 to 31.5 GiB before being halted by host memory pressure at 1024×1024 (49.2 GiB peak). stable-diffusion.cpp exceeded the 900 s wall cap at 2048×2048 (with CPU VAE offloading it measured 22.6 s at 512×512, 49.6 s at 768×768 and 103.7 s at 1024×1024).",
  1: {
    vf: [
      { res: "512×512", seconds: 5.0, memory: 4.8 },
      { res: "768×768", seconds: 11.3, memory: 5.6 },
      { res: "1024×1024", seconds: 22.1, memory: 9.9 },
      { res: "1536×1536", seconds: 64.9, memory: 5.2 },
      { res: "2048×2048", seconds: 171.8, memory: 5.8 },
    ],
    mflux: [
      { res: "512×512", seconds: 8.5, memory: 24.2 },
      { res: "768×768", seconds: 15.2, memory: 31.5 },
      { res: "1024×1024", aborted: true },
      null,
      null,
    ],
    sdcpp: [
      { res: "512×512", seconds: 23.4, memory: 4.5 },
      { res: "768×768", seconds: 50.3, memory: 4.5 },
      { res: "1024×1024", seconds: 92.1, memory: 4.7 },
      { res: "1536×1536", seconds: 477.8, memory: 5.0 },
      null,
    ],
  },
};

const QWEN4_M5PRO_SCALING = {
  stops: STOPS_M5MAX_QWEN4,
  note: "Measured on 64 GB Apple M5 Pro with 0.0 MiB host swap growth. SafeTensors rows run a 4-bit quantized checkpoint with a speculative head. GGUF rows run the three-shard Q4_K_M checkpoint (without a speculative head) on both Vesperforge and llama.cpp. On a GGUF checkpoint with a native speculative head (Unsloth UD-Q4_K_XL), Vesperforge reaches 68.0 tok/s at one 256K session (41.8 GiB) and 73.7 tok/s across four 128K sessions (47.9 GiB vs 1.0 tok/s on llama.cpp). Both oMLX and oMLX Lightning hit the 52 GiB host memory guard at four 128K sessions (oMLX Lightning four-stream 8K recorded 0.31 MiB swap and is omitted). 256K was measured on one session only.",
  1: {
    vf: [
      { ctx: "8K", prefill: 2322.2, decode: 88.9, memory: 35.3 },
      { ctx: "32K", prefill: 2009.4, decode: 83.9, memory: 24.8 },
      { ctx: "128K", prefill: 2106.2, decode: 79.2, memory: 39.1 },
      { ctx: "256K", prefill: 1766.3, decode: 76.8, memory: 40.2 },
    ],
    vf_gguf: [
      { ctx: "8K", prefill: 2119.2, decode: 54.6, memory: 24.9 },
      { ctx: "32K", prefill: 2143.0, decode: 53.7, memory: 26.1 },
      { ctx: "128K", prefill: 2069.9, decode: 51.3, memory: 33.8 },
      { ctx: "256K", prefill: 1973.8, decode: 49.4, memory: 37.1 },
    ],
    omlx: [
      { ctx: "8K", prefill: 1662.4, decode: 69.7, memory: 37.0 },
      { ctx: "32K", prefill: 2056.4, decode: 65.6, memory: 38.0 },
      { ctx: "128K", prefill: 1912.4, decode: 57.9, memory: 41.2 },
      { ctx: "256K", prefill: 1748.0, decode: 55.1, memory: 47.7 },
    ],
    omlx_spec: [
      { ctx: "8K", prefill: 2119.3, decode: 51.2, memory: 37.8 },
      { ctx: "32K", prefill: 1974.3, decode: 73.2, memory: 38.7 },
      { ctx: "128K", prefill: 1761.2, decode: 54.5, memory: 42.1 },
      { ctx: "256K", prefill: 1642.7, decode: 39.0, memory: 48.3 },
    ],
    llama: [
      { ctx: "8K", prefill: 924.3, decode: 54.1, memory: 21.6 },
      { ctx: "32K", prefill: 889.7, decode: 51.3, memory: 24.6 },
      { ctx: "128K", prefill: 808.0, decode: 45.7, memory: 30.6 },
      { ctx: "256K", prefill: 744.9, decode: 38.6, memory: 36.7 },
    ],
  },
  4: {
    vf: [
      { ctx: "8K", prefill: 1917.2, decode: 111.5, memory: 28.0 },
      { ctx: "32K", prefill: 1947.4, decode: 109.0, memory: 29.5 },
      { ctx: "128K", prefill: 2100.0, decode: 81.0, memory: 41.9 },
      null,
    ],
    vf_gguf: [
      { ctx: "8K", prefill: 2125.8, decode: 116.2, memory: 29.3 },
      { ctx: "32K", prefill: 2141.7, decode: 116.3, memory: 30.6 },
      { ctx: "128K", prefill: 2130.4, decode: 80.7, memory: 42.5 },
      null,
    ],
    omlx: [
      { ctx: "8K", prefill: 1563.2, decode: 33.2, memory: 37.4 },
      { ctx: "32K", prefill: 1898.6, decode: 33.7, memory: 42.3 },
      { ctx: "128K", aborted: true },
      null,
    ],
    omlx_spec: [
      null,
      { ctx: "32K", prefill: 1752.8, decode: 29.0, memory: 43.4 },
      { ctx: "128K", aborted: true },
      null,
    ],
    llama: [
      { ctx: "8K", prefill: 920.7, decode: 20.1, memory: 25.0 },
      { ctx: "32K", prefill: 873.2, decode: 4.8, memory: 31.1 },
      { ctx: "128K", prefill: 801.3, decode: 0.9, memory: 44.3 },
      null,
    ],
  },
};

const Q27_M5PRO_SCALING = {
  stops: STOPS_M5MAX_Q27,
  note: "Measured on 64 GB Apple M5 Pro with 0.0 MiB host swap growth on public long-context source prompts (60.8K to 83.3K tokens across the four 64K sessions). Vesperforge SafeTensors and oMLX 0.8.5 run the 4-bit SafeTensors checkpoint. Vesperforge GGUF and llama.cpp b13077 run the exact same Unsloth Q4_0 GGUF checkpoint (Vesperforge automatically activates its embedded speculative head at 82.6% to 87.4% acceptance, while llama.cpp exceeded the 1200 s wall cap at 200K W=1 and returned HTTP 400 at four 64K sessions). 200K was measured on one session only.",
  1: {
    vf: [
      { ctx: "8K", prefill: 453.3, decode: 17.3, memory: 17.1 },
      { ctx: "64K", prefill: 333.4, decode: 13.9, memory: 20.5 },
      { ctx: "200K", prefill: 199.8, decode: 8.7, memory: 29.7 },
    ],
    vf_gguf: [
      { ctx: "8K", prefill: 452.7, decode: 22.1, memory: 20.0 },
      { ctx: "64K", prefill: 342.2, decode: 17.9, memory: 23.2 },
      { ctx: "200K", prefill: 205.8, decode: 11.5, memory: 32.3 },
    ],
    omlx: [
      { ctx: "8K", prefill: 407.7, decode: 16.9, memory: 19.2 },
      { ctx: "64K", prefill: 324.1, decode: 13.6, memory: 22.6 },
      { ctx: "200K", prefill: 207.5, decode: 8.5, memory: 32.2 },
    ],
    llama: [
      { ctx: "8K", prefill: 306.9, decode: 16.0, memory: 16.0 },
      { ctx: "64K", prefill: 221.1, decode: 12.4, memory: 20.1 },
      null,
    ],
  },
  4: {
    vf: [
      { ctx: "8K", prefill: 425.6, decode: 52.7, memory: 21.0 },
      { ctx: "64K", prefill: 314.9, decode: 16.6, memory: 35.4 },
      null,
    ],
    vf_gguf: [
      { ctx: "8K", prefill: 429.7, decode: 24.0, memory: 24.3 },
      { ctx: "64K", prefill: 325.0, decode: 18.3, memory: 40.1 },
      null,
    ],
    omlx: [
      { ctx: "8K", prefill: 360.6, decode: 16.4, memory: 22.7 },
      { ctx: "64K", prefill: 302.5, decode: 6.0, memory: 38.4 },
      null,
    ],
    llama: [
      { ctx: "8K", prefill: 302.5, decode: 7.3, memory: 19.2 },
      null,
      null,
    ],
  },
};

const KREA2_M5PRO_SCALING = {
  stops: STOPS_IMG_5,
  defaultStop: "1024×1024",
  note: "Measured on 64 GB Apple M5 Pro at 8 steps (Turbo, CFG 1) with 0.0 MiB host swap growth. Vesperforge runs both the 8-bit rotated checkpoint and the BF16 checkpoint across all five resolutions. mflux is plotted in 8-bit (hitting the 52 GiB host memory guard at 2048×2048 with 53.1 GiB, and in BF16 mflux measured 83.6 s at 1024×1024 in 50.0 GiB and tripped the swap guard at 2048×2048). stable-diffusion.cpp (with flash attention enabled) ran BF16 up to 1024×1024 before exceeding the 900 s wall cap at 1536×1536.",
  1: {
    vf: [
      { res: "512×512", seconds: 7.4, memory: 13.8 },
      { res: "768×768", seconds: 16.0, memory: 14.0 },
      { res: "1024×1024", seconds: 33.4, memory: 14.6 },
      { res: "1536×1536", seconds: 101.1, memory: 16.5 },
      { res: "2048×2048", seconds: 219.1, memory: 19.2 },
    ],
    vf_bf16: [
      { res: "512×512", seconds: 12.2, memory: 24.8 },
      { res: "768×768", seconds: 26.2, memory: 24.9 },
      { res: "1024×1024", seconds: 46.6, memory: 25.6 },
      { res: "1536×1536", seconds: 117.7, memory: 27.4 },
      { res: "2048×2048", seconds: 240.8, memory: 30.1 },
    ],
    mflux: [
      { res: "512×512", seconds: 17.8, memory: 32.9 },
      { res: "768×768", seconds: 38.6, memory: 40.3 },
      { res: "1024×1024", seconds: 74.3, memory: 49.5 },
      { res: "1536×1536", seconds: 201.5, memory: 49.9 },
      { res: "2048×2048", aborted: true },
    ],
    sdcpp: [
      { res: "512×512", seconds: 67.2, memory: 26.8 },
      { res: "768×768", seconds: 140.3, memory: 26.9 },
      { res: "1024×1024", seconds: 218.3, memory: 27.0 },
      null,
      null,
    ],
  },
};

const ANIMA_TURBO_M5PRO_SCALING = {
  stops: STOPS_IMG_5,
  defaultStop: "1024×1024",
  note: "Measured on 64 GB Apple M5 Pro at 10 steps (Turbo, CFG 1, Euler) with 0.0 MiB host swap growth. Tiled VAE decoding keeps 1024×1024 through 2048×2048 at 4.8 to 5.7 GiB (8.7× to 10.2× less memory than mflux, while outperforming mflux across all five resolutions). stable-diffusion.cpp is plotted with flash attention and CPU VAE offloading (faster than its default Metal 3D VAE fallback: 133.8 s at 1024×1024) and exceeded the 900 s wall cap at 2048×2048.",
  1: {
    vf: [
      { res: "512×512", seconds: 2.1, memory: 4.7 },
      { res: "768×768", seconds: 4.8, memory: 5.5 },
      { res: "1024×1024", seconds: 9.3, memory: 4.8 },
      { res: "1536×1536", seconds: 26.5, memory: 5.0 },
      { res: "2048×2048", seconds: 62.1, memory: 5.7 },
    ],
    mflux: [
      { res: "512×512", seconds: 4.3, memory: 24.1 },
      { res: "768×768", seconds: 8.0, memory: 31.4 },
      { res: "1024×1024", seconds: 13.6, memory: 49.1 },
      { res: "1536×1536", seconds: 32.2, memory: 51.2 },
      { res: "2048×2048", seconds: 74.1, memory: 49.7 },
    ],
    sdcpp: [
      { res: "512×512", seconds: 19.9, memory: 4.4 },
      { res: "768×768", seconds: 46.5, memory: 4.8 },
      { res: "1024×1024", seconds: 86.0, memory: 8.0 },
      { res: "1536×1536", seconds: 542.7, memory: 4.9 },
      null,
    ],
  },
};

const ANIMA_BASE_M5PRO_SCALING = {
  stops: STOPS_IMG_5,
  defaultStop: "1024×1024",
  note: "Measured on 64 GB Apple M5 Pro at 30 steps (Base, CFG 4, Euler) with 0.0 MiB host swap growth. Vesperforge beats mflux across all five resolutions (1.06× to 1.25× faster) while using 5.1× to 10.1× less unified memory (4.8 GiB vs 49.1 GiB at 1024×1024). stable-diffusion.cpp is plotted with flash attention and CPU VAE offloading (faster than its default Metal 3D VAE fallback: 221.8 s at 1024×1024) and exceeded the 900 s wall cap at 2048×2048.",
  1: {
    vf: [
      { res: "512×512", seconds: 11.0, memory: 4.7 },
      { res: "768×768", seconds: 26.3, memory: 5.5 },
      { res: "1024×1024", seconds: 52.3, memory: 4.8 },
      { res: "1536×1536", seconds: 149.9, memory: 5.1 },
      { res: "2048×2048", seconds: 359.2, memory: 5.7 },
    ],
    mflux: [
      { res: "512×512", seconds: 13.7, memory: 24.1 },
      { res: "768×768", seconds: 30.6, memory: 31.4 },
      { res: "1024×1024", seconds: 60.4, memory: 49.1 },
      { res: "1536×1536", seconds: 161.3, memory: 51.4 },
      { res: "2048×2048", seconds: 382.1, memory: 49.6 },
    ],
    sdcpp: [
      { res: "512×512", seconds: 40.3, memory: 4.4 },
      { res: "768×768", seconds: 93.9, memory: 4.8 },
      { res: "1024×1024", seconds: 189.3, memory: 8.0 },
      { res: "1536×1536", seconds: 831.8, memory: 4.9 },
      null,
    ],
  },
};

const MOSS_M5PRO_SCALING = {
  stops: STOPS_IMG_4,
  defaultStop: "1024×1024",
  note: "Measured on 64 GB Apple M5 Pro at 50 steps (CFG 3, all 84 layers per step, no skipped layers) with 0.0 MiB host swap growth. Vesperforge runs an FP32 residual trunk with dynamically prescaled FP16 projections and staged unloading (15.8 to 29.2 GiB, saving 27% to 38% memory, and beating mflux at 512×512), while mflux runs unscaled BF16 keeping the 9B text encoder resident (25.2 to 40.1 GiB). Both runtimes exceeded the 1200 s single-image wall cap at 2048×2048.",
  1: {
    vf: [
      { res: "512×512", seconds: 54.5, memory: 15.8 },
      { res: "768×768", seconds: 141.1, memory: 15.8 },
      { res: "1024×1024", seconds: 312.8, memory: 15.8 },
      { res: "1536×1536", seconds: 853.8, memory: 29.2 },
    ],
    mflux: [
      { res: "512×512", seconds: 58.6, memory: 25.2 },
      { res: "768×768", seconds: 134.7, memory: 25.2 },
      { res: "1024×1024", seconds: 255.5, memory: 25.4 },
      { res: "1536×1536", seconds: 735.2, memory: 40.1 },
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
        weights: "SafeTensors, GGUF",
        context: "1M",
        contextNote: "1,040,000-token engineering sessions (SafeTensors and GGUF)",
        seriesFormat: {
          vf: "SafeTensors",
          vf_gguf: "GGUF",
          omlx: "SafeTensors",
          omlx_spec: "SafeTensors",
          inferd: "SafeTensors",
          inferd_fast: "SafeTensors",
          llama: "GGUF",
        },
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
        weights: "SafeTensors, GGUF",
        context: "1M",
        contextNote: "998,000-token engineering sessions",
        scaling: FLASH_ULTRA_SCALING,
        runs: headlineRuns(FLASH_ULTRA_SCALING),
      },
      {
        id: "glm",
        name: "GLM-5.3-Flash",
        kind: "Mixture of experts",
        inputs: "Text, images",
        weights: "SafeTensors, GGUF",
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
        weights: "SafeTensors",
        context: "200K",
        contextNote: "8K to 200K engineering sessions (3-bit MLX checkpoint)",
        scaling: DSV41_ULTRA_SCALING,
        runs: headlineRuns(DSV41_ULTRA_SCALING),
      },
      {
        id: "ling32",
        name: "Ling-3.2-air",
        kind: "Mixture of experts",
        inputs: "Text",
        weights: "SafeTensors",
        context: "1M",
        contextNote: "8K to 1M engineering sessions (native FP8 checkpoint)",
        scaling: LING32_ULTRA_SCALING,
        runs: headlineRuns(LING32_ULTRA_SCALING),
      },
      {
        id: "inkling2",
        name: "Inkling-2-Mini",
        kind: "Looped mixture of experts",
        inputs: "Text",
        weights: "SafeTensors",
        context: "200K / 1M",
        contextNote: "8K to 1M engineering sessions (native NVFP4 and MXFP8 checkpoint)",
        contextByStream: { 1: "1M", 4: "200K" },
        scaling: INKLING2_ULTRA_SCALING,
        runs: headlineRuns(INKLING2_ULTRA_SCALING),
      },
      {
        id: "q27",
        name: "Qwen3.8-27B",
        kind: "Dense",
        inputs: "Text, images",
        weights: "SafeTensors, GGUF",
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
        weights: "SafeTensors, LoRA",
        context: "1024 × 1024",
        contextNote: "512² to 2048², 50 steps (CFG 3, Euler)",
        image: true,
        scaling: MOSS_ULTRA_SCALING,
        runs: {
          ...headlineRuns(MOSS_ULTRA_SCALING, {
            1: {
              comfy: { seconds: 90.1, memory: 33.0 },
            },
          }),
          4: {
            vf: { seconds: 64.2, memory: 23.3 },
            comfy: { seconds: 90.2, memory: 34.8 },
          },
        },
      },
      {
        id: "krea2",
        name: "Krea 2",
        kind: "Image generation",
        inputs: "Text to image",
        weights: "SafeTensors, LoRA",
        context: "1024 × 1024",
        contextNote: "512² to 2048², 8 steps (Turbo, 8-bit vs BF16)",
        image: true,
        seriesFormat: {
          vf: "8-bit",
          vf_bf16: "BF16",
          mflux: "8-bit",
          sdcpp: "8-bit",
          diffusers: "BF16",
        },
        scaling: KREA2_ULTRA_SCALING,
        runs: headlineRuns(KREA2_ULTRA_SCALING, {
          1: {
            diffusers: { seconds: 29.5, memory: 28.5 },
          },
        }),
      },
      {
        id: "anima-turbo",
        name: "Anima Turbo",
        kind: "Image generation",
        inputs: "Text to image",
        weights: "SafeTensors, LoRA",
        context: "1024 × 1024",
        contextNote: "512² to 2048², 10 steps (CFG 1)",
        image: true,
        scaling: ANIMA_TURBO_ULTRA_SCALING,
        runs: headlineRuns(ANIMA_TURBO_ULTRA_SCALING),
      },
      {
        id: "anima-base",
        name: "Anima Base",
        kind: "Image generation",
        inputs: "Text to image",
        weights: "SafeTensors, LoRA",
        context: "1024 × 1024",
        contextNote: "512² to 2048², 30 steps (CFG 4)",
        image: true,
        scaling: ANIMA_BASE_ULTRA_SCALING,
        runs: headlineRuns(ANIMA_BASE_ULTRA_SCALING),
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
        contextNote: "8K to 256K sessions on 64 GB unified memory (SafeTensors and GGUF)",
        contextByStream: { 1: "256K", 4: "128K" },
        seriesFormat: {
          vf: "SafeTensors",
          vf_gguf: "GGUF",
          omlx: "SafeTensors",
          omlx_spec: "SafeTensors",
        },
        scaling: QWEN4_M5MAX_SCALING,
        runs: headlineRuns(QWEN4_M5MAX_SCALING),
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
        contextNote: "512² to 2048², 50 steps on 64 GB unified memory",
        image: true,
        scaling: MOSS_M5MAX_SCALING,
        runs: headlineRuns(MOSS_M5MAX_SCALING),
      },
      {
        id: "krea2",
        name: "Krea 2",
        kind: "Image generation",
        inputs: "Text to image",
        context: "1024 × 1024",
        contextNote: "512² to 2048², 8 steps (Turbo) on 64 GB unified memory",
        image: true,
        seriesFormat: {
          vf: "8-bit",
          vf_bf16: "BF16",
          mflux: "8-bit",
          sdcpp: "8-bit",
        },
        scaling: KREA2_M5MAX_SCALING,
        runs: headlineRuns(KREA2_M5MAX_SCALING),
      },
      {
        id: "anima-turbo",
        name: "Anima Turbo",
        kind: "Image generation",
        inputs: "Text to image",
        context: "1024 × 1024",
        contextNote: "512² to 2048², 10 steps (CFG 1) on 64 GB unified memory",
        image: true,
        scaling: ANIMA_TURBO_M5MAX_SCALING,
        runs: headlineRuns(ANIMA_TURBO_M5MAX_SCALING),
      },
      {
        id: "anima-base",
        name: "Anima Base",
        kind: "Image generation",
        inputs: "Text to image",
        context: "1024 × 1024",
        contextNote: "512² to 2048², 30 steps (CFG 4) on 64 GB unified memory",
        image: true,
        scaling: ANIMA_BASE_M5MAX_SCALING,
        runs: headlineRuns(ANIMA_BASE_M5MAX_SCALING),
      },
    ],
  },
  {
    id: "m5-pro",
    name: "Mac mini",
    chip: "Apple M5 Pro",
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
        contextNote: "8K to 256K sessions on 64 GB unified memory (SafeTensors and GGUF)",
        contextByStream: { 1: "256K", 4: "128K" },
        seriesFormat: {
          vf: "SafeTensors",
          vf_gguf: "GGUF",
          omlx: "SafeTensors",
          omlx_spec: "SafeTensors",
          llama: "GGUF",
        },
        scaling: QWEN4_M5PRO_SCALING,
        runs: headlineRuns(QWEN4_M5PRO_SCALING),
      },
      {
        id: "q27",
        name: "Qwen3.8-27B",
        kind: "Dense",
        inputs: "Text, images",
        context: "64K / 200K",
        contextNote: "8K to 200K sessions on 64 GB unified memory (SafeTensors and GGUF)",
        contextByStream: { 1: "200K", 4: "64K" },
        seriesFormat: {
          vf: "SafeTensors",
          vf_gguf: "GGUF",
          omlx: "SafeTensors",
          llama: "GGUF",
        },
        scaling: Q27_M5PRO_SCALING,
        runs: headlineRuns(Q27_M5PRO_SCALING),
      },
      {
        id: "krea2",
        name: "Krea 2",
        kind: "Image generation",
        inputs: "Text to image",
        context: "1024 × 1024",
        contextNote: "512² to 2048², 8 steps (Turbo) on 64 GB unified memory",
        image: true,
        seriesFormat: {
          vf: "8-bit",
          vf_bf16: "BF16",
          mflux: "8-bit",
          sdcpp: "BF16",
        },
        scaling: KREA2_M5PRO_SCALING,
        runs: headlineRuns(KREA2_M5PRO_SCALING),
      },
      {
        id: "anima-turbo",
        name: "Anima Turbo",
        kind: "Image generation",
        inputs: "Text to image",
        context: "1024 × 1024",
        contextNote: "512² to 2048², 10 steps (CFG 1) on 64 GB unified memory",
        image: true,
        scaling: ANIMA_TURBO_M5PRO_SCALING,
        runs: headlineRuns(ANIMA_TURBO_M5PRO_SCALING),
      },
      {
        id: "anima-base",
        name: "Anima Base",
        kind: "Image generation",
        inputs: "Text to image",
        context: "1024 × 1024",
        contextNote: "512² to 2048², 30 steps (CFG 4) on 64 GB unified memory",
        image: true,
        scaling: ANIMA_BASE_M5PRO_SCALING,
        runs: headlineRuns(ANIMA_BASE_M5PRO_SCALING),
      },
      {
        id: "moss",
        name: "MOSS-Image",
        kind: "Image generation",
        inputs: "Text to image",
        context: "1024 × 1024",
        contextNote: "512² to 1536², 50 steps on 64 GB unified memory",
        image: true,
        scaling: MOSS_M5PRO_SCALING,
        runs: headlineRuns(MOSS_M5PRO_SCALING),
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
    weights: "SafeTensors",
    context: "1024 × 1024",
  },
  {
    name: "Real-ESRGAN, Real-CUGAN",
    stripNames: ["Real-ESRGAN", "Real-CUGAN"],
    kind: "Super-resolution",
    inputs: "Image to image",
    weights: "SafeTensors, PyTorch",
    context: "2×, 3×, 4×",
  },
];

/** The figure the hero leads with. */
export const hero = { model: "qwen4", streams: 1 };
