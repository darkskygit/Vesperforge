// Every number on the page lives here. The hero readout, the memory map, the benchmark panels and
// the full table are all rendered from this file at build time (src/render.js), so a figure is
// changed once, in one place. Values are as measured; the page computes the ratios.

/** Runtimes compared, in the order they are drawn. `self` is this project; `tone` picks the chart stroke. */
export const engines = {
  vf: { name: "Vesperforge", self: true },
  vf_gguf: { name: "Vesperforge", self: true, tone: "is-self-alt" },
  vf_bf16: { name: "Vesperforge", self: true, tone: "is-self-alt" },
  omlx: { name: "oMLX", version: "0.8.4 to 0.8.6rc1", tone: "tone-1" },
  omlx_spec: { name: "oMLX Lightning", version: "0.8.5 to 0.8.6rc1", tone: "tone-2" },
  inferd: { name: "inferd exact", family: "inferd", version: "0.7.0 to 0.7.3", tone: "tone-3" },
  inferd_fast: { name: "inferd fast", family: "inferd", version: "0.7.0 to 0.7.3", tone: "tone-4" },
  llama: { name: "llama.cpp", version: "b13019 to b13132", tone: "tone-4" },
  vllm: { name: "vllm-metal", version: "0.34.0", tone: "tone-2" },
  sglang: { name: "SGLang-MLX", tone: "tone-3" },
  comfy: { name: "ComfyUI", tone: "tone-1" },
  diffusers: { name: "Diffusers MPS", version: "0.43.0", tone: "tone-1" },
  mflux: { name: "mflux", version: "0.24.0", tone: "tone-1" },
  sdcpp: { name: "stable-diffusion.cpp", tone: "tone-2" },
};

/**
 * One measurement: a number, `{ aborted: true, memory? }` when the run hit the host memory guard
 * and was stopped, `{ stalled: true, memory }` when a runtime stalled with 0% GPU utilization, or
 * `{ timeout: seconds, memory? }` when a runtime exceeded its event timeout.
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
    if (idx < 0 || !bucket.vf[idx] || bucket.vf[idx].aborted || bucket.vf[idx].stalled || bucket.vf[idx].timeout) {
      idx = scaling.stops.length - 1;
      while (idx > 0 && (!bucket.vf[idx] || bucket.vf[idx].aborted || bucket.vf[idx].stalled || bucket.vf[idx].timeout)) idx--;
    }
    runs[streams] = {};
    for (const [id, points] of Object.entries(bucket)) {
      let pt = points[idx];
      let ptIdx = idx;
      if (!pt) {
        for (let j = idx - 1; j >= 0; j--) {
          const prev = points[j];
          if (!prev) continue;
          if (engines[id]?.self || prev.aborted || prev.stalled || prev.timeout) {
            pt = prev;
            ptIdx = j;
          }
          break;
        }
      }
      if (!pt) continue;
      const { ctx, res, ...rest } = pt;
      const entry = rest.aborted
        ? (rest.memory != null ? { aborted: true, memory: rest.memory } : { aborted: true })
        : rest.timeout
          ? { timeout: rest.timeout, ...(rest.memory != null ? { memory: rest.memory } : {}) }
          : { ...rest };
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
  note: {
    summary: "At four 1M sessions, oMLX hits the 218 GiB guard and inferd times out at 1,800 s.",
    details: [
      "Offline multi-turn engineering sessions were cut to fixed lengths, from 8192 through 524288 tokens and 1,040,000 at 1M. Host swap growth was 0.0 MiB.",
      "The 4-bit SafeTensors checkpoint includes a speculative head. Vesperforge and llama.cpp use three-shard Q4_K_M GGUF without one. llama.cpp used b13132 with unified KV (-kvu), except for its b13019 four-session 1M stall at 122.7 GiB and 0% GPU.",
      "With the native speculative head in unsloth/Qwen4-35B-A3B-GGUF (UD-Q4_K_XL), Vesperforge reaches 194.9 tok/s in one 1M session (69.0 GiB) and 234.6 tok/s across four (136.7 GiB).",
      "oMLX Lightning ran at 8K, 128K, 512K and 1M. inferd 0.7.3 used a fresh server per cell (186.7 to 187.2 GiB exact, 181.2 to 181.7 GiB fast). Its default event timeout hit the fourth stream (188.9 GiB exact, 183.4 GiB fast).",
      "Dotted spans bridge unmeasured stops.",
    ],
  },
  1: {
    vf: [
      { ctx: "8K", prefill: 10110.9, decode: 293.6, memory: 35.1, tg_active: 295.7, e2e: 1.2, ttft_min: 0.8, ttft_max: 0.8 },
      { ctx: "32K", prefill: 9910.8, decode: 216.5, memory: 35.8, tg_active: 219.3, e2e: 3.9, ttft_min: 3.3, ttft_max: 3.3 },
      { ctx: "64K", prefill: 9739.5, decode: 220.1, memory: 38.1, tg_active: 224.2, e2e: 7.3, ttft_min: 6.7, ttft_max: 6.7 },
      { ctx: "128K", prefill: 9423.7, decode: 211.8, memory: 44.0, tg_active: 220.2, e2e: 14.5, ttft_min: 13.9, ttft_max: 13.9 },
      { ctx: "256K", prefill: 8936.7, decode: 279.5, memory: 46.9, tg_active: 299.0, e2e: 29.8, ttft_min: 29.3, ttft_max: 29.3 },
      { ctx: "512K", prefill: 8136.0, decode: 221.7, memory: 52.6, tg_active: 233.2, e2e: 65.0, ttft_min: 64.4, ttft_max: 64.4 },
      { ctx: "1M", prefill: 6934.9, decode: 235.3, memory: 64.1, tg_active: 248.7, e2e: 150.5, ttft_min: 150.0, ttft_max: 150.0 },
    ],
    vf_gguf: [
      { ctx: "8K", prefill: 8968.9, decode: 105.2, memory: 35.8, tg_active: 105.6, e2e: 2.1, ttft_min: 0.9, ttft_max: 0.9 },
      null,
      null,
      { ctx: "128K", prefill: 8698.1, decode: 99.0, memory: 45.1, tg_active: 100.6, e2e: 16.4, ttft_min: 15.1, ttft_max: 15.1 },
      null,
      null,
      { ctx: "1M", prefill: 6522.5, decode: 90.8, memory: 63.6, tg_active: 92.5, e2e: 160.8, ttft_min: 159.4, ttft_max: 159.4 },
    ],
    omlx: [
      { ctx: "8K", prefill: 9379.2, decode: 181.8, memory: 36.2, tg_active: 181.8, e2e: 1.6, ttft_min: 0.9, ttft_max: 0.9 },
      { ctx: "32K", prefill: 9702.1, decode: 170.1, memory: 37.1, tg_active: 170.1, e2e: 4.1, ttft_min: 3.4, ttft_max: 3.4 },
      { ctx: "64K", prefill: 9679.9, decode: 161.2, memory: 38.2, tg_active: 161.2, e2e: 7.6, ttft_min: 6.8, ttft_max: 6.8 },
      { ctx: "128K", prefill: 9496.8, decode: 141.1, memory: 40.5, tg_active: 141.1, e2e: 14.7, ttft_min: 13.8, ttft_max: 13.8 },
      { ctx: "256K", prefill: 9057.4, decode: 130.2, memory: 46.0, tg_active: 130.2, e2e: 29.9, ttft_min: 28.9, ttft_max: 28.9 },
      { ctx: "512K", prefill: 8121.3, decode: 112.0, memory: 58.6, tg_active: 112.0, e2e: 65.7, ttft_min: 64.6, ttft_max: 64.6 },
      { ctx: "1M", prefill: 6522.6, decode: 90.5, memory: 96.4, tg_active: 90.5, e2e: 160.8, ttft_min: 159.4, ttft_max: 159.4 },
    ],
    omlx_spec: [
      { ctx: "8K", prefill: 9128.6, decode: 93.8, memory: 37.2, tg_active: 93.8, e2e: 2.3, ttft_min: 0.9, ttft_max: 0.9 },
      null,
      null,
      { ctx: "128K", prefill: 9094.0, decode: 98.5, memory: 41.7, tg_active: 98.5, e2e: 15.7, ttft_min: 14.4, ttft_max: 14.4 },
      null,
      { ctx: "512K", prefill: 7711.8, decode: 75.7, memory: 55.4, tg_active: 75.7, e2e: 69.7, ttft_min: 68.0, ttft_max: 68.0 },
      { ctx: "1M", prefill: 6147.1, decode: 61.3, memory: 84.0, tg_active: 61.3, e2e: 171.3, ttft_min: 169.2, ttft_max: 169.2 },
    ],
    inferd: [
      { ctx: "8K", prefill: 6102.5, decode: 337.8, memory: 186.7, tg_active: null, e2e: 1.7, ttft_min: 1.3, ttft_max: 1.3 },
      null,
      null,
      { ctx: "128K", prefill: 5745.9, decode: 159.4, memory: 186.7, tg_active: null, e2e: 23.6, ttft_min: 22.8, ttft_max: 22.8 },
      null,
      null,
      { ctx: "1M", prefill: 2208.1, decode: 114.6, memory: 187.2, tg_active: null, e2e: 472.1, ttft_min: 471.0, ttft_max: 471.0 },
    ],
    llama: [
      { ctx: "8K", prefill: 2658.5, decode: 97.9, memory: 21.3, tg_active: null, e2e: 4.4, ttft_min: 3.1, ttft_max: 3.1 },
      null,
      null,
      { ctx: "128K", prefill: 2412.6, decode: 77.4, memory: 29.0, tg_active: null, e2e: 56.0, ttft_min: 54.3, ttft_max: 54.3 },
      null,
      null,
      { ctx: "1M", prefill: 1599.3, decode: 33.4, memory: 57.5, tg_active: null, e2e: 653.9, ttft_min: 650.1, ttft_max: 650.1 },
    ],
  },
  4: {
    vf: [
      { ctx: "8K", prefill: 9959.5, decode: 353.0, memory: 37.2, tg_active: 356.1, e2e: 4.7, ttft_min: 3.3, ttft_max: 3.3 },
      { ctx: "32K", prefill: 9867.0, decode: 349.7, memory: 39.8, tg_active: 353.1, e2e: 14.7, ttft_min: 13.3, ttft_max: 13.3 },
      { ctx: "64K", prefill: 9714.2, decode: 350.5, memory: 44.2, tg_active: 357.2, e2e: 28.4, ttft_min: 27.0, ttft_max: 27.0 },
      { ctx: "128K", prefill: 9358.4, decode: 342.9, memory: 53.4, tg_active: 352.1, e2e: 57.5, ttft_min: 56.0, ttft_max: 56.0 },
      { ctx: "256K", prefill: 8603.7, decode: 315.5, memory: 64.1, tg_active: 327.8, e2e: 123.5, ttft_min: 121.9, ttft_max: 121.9 },
      { ctx: "512K", prefill: 7468.7, decode: 321.5, memory: 86.9, tg_active: 334.8, e2e: 282.4, ttft_min: 280.8, ttft_max: 280.8 },
      { ctx: "1M", prefill: 6082.2, decode: 314.3, memory: 131.7, tg_active: 320.1, e2e: 685.6, ttft_min: 684.0, ttft_max: 684.0 },
    ],
    vf_gguf: [
      { ctx: "8K", prefill: 9211.1, decode: 246.1, memory: 36.7, tg_active: 247.0, e2e: 5.6, ttft_min: 3.6, ttft_max: 3.6 },
      null,
      null,
      { ctx: "128K", prefill: 8648.5, decode: 225.7, memory: 53.1, tg_active: 230.1, e2e: 62.9, ttft_min: 60.6, ttft_max: 60.6 },
      null,
      null,
      { ctx: "1M", prefill: 6118.6, decode: 196.3, memory: 125.3, tg_active: 198.9, e2e: 682.3, ttft_min: 679.7, ttft_max: 679.7 },
    ],
    omlx: [
      { ctx: "8K", prefill: 4282.4, decode: 90.5, memory: 36.5, tg_active: 216.9, e2e: 9.0, ttft_min: 3.4, ttft_max: 7.7 },
      { ctx: "32K", prefill: 9025.8, decode: 108.6, memory: 41.7, tg_active: 226.6, e2e: 15.8, ttft_min: 11.2, ttft_max: 14.5 },
      { ctx: "64K", prefill: 9226.5, decode: 96.4, memory: 46.8, tg_active: 204.3, e2e: 29.9, ttft_min: 24.6, ttft_max: 28.4 },
      { ctx: "128K", prefill: 9214.2, decode: 79.8, memory: 55.9, tg_active: 154.1, e2e: 59.0, ttft_min: 52.6, ttft_max: 56.9 },
      { ctx: "256K", prefill: 8828.7, decode: 60.5, memory: 74.3, tg_active: 110.8, e2e: 121.7, ttft_min: 113.3, ttft_max: 118.8 },
      { ctx: "512K", prefill: 7932.4, decode: 40.2, memory: 118.1, tg_active: 73.8, e2e: 268.8, ttft_min: 256.2, ttft_max: 264.4 },
      { ctx: "1M", aborted: true },
    ],
    omlx_spec: [
      { ctx: "8K", prefill: 6118.1, decode: 92.7, memory: 38.2, tg_active: 198.8, e2e: 6.6, ttft_min: 1.1, ttft_max: 5.4 },
      null,
      null,
      { ctx: "128K", prefill: 8723.9, decode: 60.6, memory: 56.1, tg_active: 105.3, e2e: 63.2, ttft_min: 54.8, ttft_max: 60.1 },
      null,
      { ctx: "512K", prefill: 7501.1, decode: 28.6, memory: 118.2, tg_active: 49.4, e2e: 286.8, ttft_min: 269.0, ttft_max: 279.6 },
      { ctx: "1M", prefill: 6041.8, decode: 11.8, memory: 183.7, tg_active: 16.9, e2e: 715.0, ttft_min: 672.0, ttft_max: 688.5 },
    ],
    inferd: [
      { ctx: "8K", prefill: 7156.2, decode: 153.7, memory: 186.7, tg_active: null, e2e: 5.6, ttft_min: 2.3, ttft_max: 4.6 },
      null,
      null,
      { ctx: "128K", prefill: 5128.5, decode: 6.4, memory: 186.9, tg_active: null, e2e: 103.3, ttft_min: 24.2, ttft_max: 102.2 },
      null,
      null,
      { ctx: "1M", timeout: 1800, memory: 188.9 },
    ],
    llama: [
      { ctx: "8K", prefill: 2617.4, decode: 55.6, memory: 23.8, tg_active: null, e2e: 14.5, ttft_min: 5.4, ttft_max: 12.5 },
      null,
      null,
      { ctx: "128K", prefill: 2269.0, decode: 2.9, memory: 44.1, tg_active: null, e2e: 233.5, ttft_min: 57.4, ttft_max: 231.0 },
      null,
      null,
      { ctx: "1M", stalled: true, memory: 122.7 },
    ],
  },
};

const FLASH_ULTRA_SCALING = {
  stops: STOPS_1M,
  note: {
    summary: "Both oMLX runs hit the 218 GiB guard at four 1M sessions, while Vesperforge finishes.",
    details: [
      "Offline multi-turn engineering sessions were cut to fixed lengths, from 8192 through 524288 tokens and 998,000 at 1M. The 4-bit SafeTensors checkpoint has a speculative head. Host swap growth was 0.0 MiB.",
      "At four 1M sessions, Vesperforge keeps the 29.1 GiB per-layer embedding tables resident within the 240 GiB budget (210.2 GiB peak). Under memory pressure it streams from disk automatically (180.7 GiB).",
      "Dotted spans bridge unmeasured stops.",
    ],
  },
  1: {
    vf: [
      { ctx: "8K", prefill: 5175.6, decode: 122.8, memory: 103.4, tg_active: 123.4, e2e: 2.6, ttft_min: 1.6, ttft_max: 1.6 },
      { ctx: "32K", prefill: 5145.6, decode: 122.6, memory: 105.0, tg_active: 123.6, e2e: 7.4, ttft_min: 6.4, ttft_max: 6.4 },
      { ctx: "64K", prefill: 5098.8, decode: 124.8, memory: 107.2, tg_active: 126.2, e2e: 13.9, ttft_min: 12.9, ttft_max: 12.9 },
      { ctx: "128K", prefill: 4994.2, decode: 121.0, memory: 111.9, tg_active: 122.0, e2e: 27.3, ttft_min: 26.2, ttft_max: 26.2 },
      { ctx: "256K", prefill: 4832.8, decode: 119.8, memory: 115.3, tg_active: 120.8, e2e: 55.3, ttft_min: 54.2, ttft_max: 54.2 },
      { ctx: "512K", prefill: 4551.1, decode: 127.1, memory: 122.0, tg_active: 129.0, e2e: 116.2, ttft_min: 115.2, ttft_max: 115.2 },
      { ctx: "1M", prefill: 4115.7, decode: 146.5, memory: 134.1, tg_active: 148.0, e2e: 243.4, ttft_min: 242.5, ttft_max: 242.5 },
    ],
    omlx: [
      { ctx: "8K", prefill: 4911.8, decode: 117.6, memory: 103.1, tg_active: 117.6, e2e: 2.7, ttft_min: 1.7, ttft_max: 1.7 },
      { ctx: "32K", prefill: 5124.1, decode: 111.5, memory: 104.1, tg_active: 111.5, e2e: 7.5, ttft_min: 6.4, ttft_max: 6.4 },
      { ctx: "64K", prefill: 5127.0, decode: 105.2, memory: 105.2, tg_active: 105.2, e2e: 14.0, ttft_min: 12.8, ttft_max: 12.8 },
      { ctx: "128K", prefill: 5074.6, decode: 95.1, memory: 107.9, tg_active: 95.1, e2e: 27.2, ttft_min: 25.8, ttft_max: 25.8 },
      { ctx: "256K", prefill: 4919.6, decode: 88.7, memory: 113.8, tg_active: 88.7, e2e: 54.7, ttft_min: 53.3, ttft_max: 53.3 },
      { ctx: "512K", prefill: 4553.0, decode: 77.8, memory: 127.6, tg_active: 77.8, e2e: 116.8, ttft_min: 115.2, ttft_max: 115.2 },
      { ctx: "1M", prefill: 3951.7, decode: 65.6, memory: 163.5, tg_active: 65.6, e2e: 254.5, ttft_min: 252.5, ttft_max: 252.5 },
    ],
    omlx_spec: [
      { ctx: "8K", prefill: 4798.4, decode: 77.1, memory: 105.4, tg_active: 77.1, e2e: 3.4, ttft_min: 1.7, ttft_max: 1.7 },
      null,
      null,
      { ctx: "128K", prefill: 4913.0, decode: 87.2, memory: 110.4, tg_active: 87.2, e2e: 28.1, ttft_min: 26.7, ttft_max: 26.7 },
      null,
      null,
      { ctx: "1M", prefill: 3782.6, decode: 34.4, memory: 153.1, tg_active: 34.4, e2e: 267.5, ttft_min: 263.8, ttft_max: 263.8 },
    ],
  },
  4: {
    vf: [
      { ctx: "8K", prefill: 4738.5, decode: 201.8, memory: 105.7, tg_active: 202.8, e2e: 9.4, ttft_min: 6.9, ttft_max: 6.9 },
      { ctx: "32K", prefill: 4730.6, decode: 194.7, memory: 108.4, tg_active: 196.2, e2e: 30.3, ttft_min: 27.7, ttft_max: 27.7 },
      { ctx: "64K", prefill: 4690.5, decode: 191.7, memory: 113.4, tg_active: 193.4, e2e: 58.5, ttft_min: 55.9, ttft_max: 55.9 },
      { ctx: "128K", prefill: 4604.7, decode: 183.0, memory: 121.6, tg_active: 184.6, e2e: 116.6, ttft_min: 113.9, ttft_max: 113.9 },
      { ctx: "256K", prefill: 4463.1, decode: 180.2, memory: 134.8, tg_active: 183.5, e2e: 237.8, ttft_min: 234.9, ttft_max: 234.9 },
      { ctx: "512K", prefill: 4217.7, decode: 171.7, memory: 161.6, tg_active: 176.6, e2e: 500.2, ttft_min: 497.2, ttft_max: 497.2 },
      { ctx: "1M", prefill: 3833.9, decode: 169.6, memory: 210.2, tg_active: 178.4, e2e: 1044.2, ttft_min: 1041.2, ttft_max: 1041.2 },
    ],
    omlx: [
      { ctx: "8K", prefill: 2755.2, decode: 51.5, memory: 103.6, tg_active: 144.7, e2e: 13.6, ttft_min: 3.7, ttft_max: 11.9 },
      { ctx: "32K", prefill: 4826.6, decode: 61.2, memory: 108.7, tg_active: 138.9, e2e: 29.2, ttft_min: 20.9, ttft_max: 27.2 },
      { ctx: "64K", prefill: 4938.6, decode: 56.7, memory: 112.5, tg_active: 128.1, e2e: 55.3, ttft_min: 46.3, ttft_max: 53.1 },
      { ctx: "128K", prefill: 4931.6, decode: 48.1, memory: 124.9, tg_active: 102.4, e2e: 109.2, ttft_min: 98.7, ttft_max: 106.3 },
      { ctx: "256K", prefill: 4816.3, decode: 38.2, memory: 147.2, tg_active: 77.8, e2e: 221.6, ttft_min: 208.3, ttft_max: 217.7 },
      { ctx: "512K", prefill: 4486.9, decode: 27.2, memory: 194.4, tg_active: 54.0, e2e: 473.2, ttft_min: 454.6, ttft_max: 467.4 },
      { ctx: "1M", aborted: true },
    ],
    omlx_spec: [
      { ctx: "8K", prefill: 2897.1, decode: 45.3, memory: 105.4, tg_active: 109.0, e2e: 13.3, ttft_min: 2.1, ttft_max: 11.3 },
      null,
      null,
      { ctx: "128K", prefill: 4731.8, decode: 39.6, memory: 126.6, tg_active: 81.1, e2e: 114.4, ttft_min: 101.5, ttft_max: 110.8 },
      null,
      null,
      { ctx: "1M", aborted: true },
    ],
  },
};

const DSV41_ULTRA_SCALING = {
  stops: STOPS_200K,
  note: {
    summary: "Four 200K sessions peak at 208.7 GiB with speculative drafting disabled.",
    details: [
      "Real multi-turn sessions were cut at natural conversation turns, with 0.0 MiB host swap growth.",
      "One session uses the native 3-layer DSpark drafter on 3-bit mixed-precision SafeTensors, with bit-exact verification, 4 drafts below 64K, 3 at 64K and above, and a 0.4 confidence cutoff.",
      "Four-session throughput uses the union of active decode windows. The 8K to 128K four-session curves use the 0.0.20 baseline. oMLX did not serve this checkpoint.",
    ],
  },
  1: {
    vf: [
      { ctx: "8K", prefill: 1073.1, decode: 65.1, memory: 210.8, tg_active: 65.2, e2e: 7.7, ttft_min: 5.7, ttft_max: 5.7 },
      { ctx: "32K", prefill: 1369.8, decode: 67.8, memory: 211.1, tg_active: 68.1, e2e: 26.1, ttft_min: 24.2, ttft_max: 24.2 },
      { ctx: "64K", prefill: 1414.0, decode: 41.5, memory: 211.4, tg_active: 41.7, e2e: 51.1, ttft_min: 48.0, ttft_max: 48.0 },
      { ctx: "128K", prefill: 1392.8, decode: 35.2, memory: 212.1, tg_active: 35.3, e2e: 98.6, ttft_min: 95.0, ttft_max: 95.0 },
      { ctx: "200K", prefill: 1355.7, decode: 40.5, memory: 212.7, tg_active: 40.5, e2e: 150.5, ttft_min: 147.3, ttft_max: 147.3 },
    ],
  },
  4: {
    vf: [
      { ctx: "8K", prefill: 831.1, decode: 80.2, memory: 205.7, tg_active: 80.2, e2e: 45.6, ttft_min: 39.3, ttft_max: 39.3, vfVersion: "0.0.20" },
      { ctx: "32K", prefill: 1347.4, decode: 75.6, memory: 205.8, tg_active: 75.6, e2e: 104.6, ttft_min: 97.9, ttft_max: 97.9, vfVersion: "0.0.20" },
      { ctx: "64K", prefill: 1397.8, decode: 72.2, memory: 205.9, tg_active: 72.3, e2e: 194.3, ttft_min: 187.3, ttft_max: 187.3, vfVersion: "0.0.20" },
      { ctx: "128K", prefill: 1444.0, decode: 67.0, memory: 207.2, tg_active: 67.0, e2e: 372.8, ttft_min: 365.2, ttft_max: 365.2, vfVersion: "0.0.20" },
      { ctx: "200K", prefill: 1406.7, decode: 60.4, memory: 208.7, tg_active: 60.4, e2e: 576.4, ttft_min: 567.9, ttft_max: 567.9, vfVersion: "0.0.22" },
    ],
  },
};

const GLM_ULTRA_SCALING = {
  stops: STOPS_200K,
  note: {
    summary: "At four 200K sessions, Vesperforge generates 96.5 tok/s and oMLX generates 23.7 tok/s.",
    details: [
      "Vesperforge and oMLX use the same 4-bit SafeTensors checkpoint with a speculative head. Real multi-turn prompts were cut at natural conversation turns, with 0.0 MiB host swap growth.",
    ],
  },
  1: {
    vf: [
      { ctx: "8K", prefill: 1815.0, decode: 72.5, memory: 176.5, tg_active: 72.5, e2e: 5.6, ttft_min: 3.8, ttft_max: 3.8 },
      { ctx: "32K", prefill: 1951.3, decode: 70.0, memory: 176.6, tg_active: 70.0, e2e: 18.5, ttft_min: 16.7, ttft_max: 16.7 },
      { ctx: "64K", prefill: 1969.5, decode: 67.5, memory: 177.1, tg_active: 67.5, e2e: 35.2, ttft_min: 33.3, ttft_max: 33.3 },
      { ctx: "128K", prefill: 1940.4, decode: 68.1, memory: 177.9, tg_active: 68.1, e2e: 69.3, ttft_min: 67.5, ttft_max: 67.5 },
      { ctx: "200K", prefill: 1906.3, decode: 64.8, memory: 178.9, tg_active: 64.8, e2e: 105.7, ttft_min: 103.7, ttft_max: 103.7 },
    ],
    omlx: [
      { ctx: "8K", prefill: 2030.0, decode: 60.0, memory: 180.2, tg_active: 60.0, e2e: 5.6, ttft_min: 3.4, ttft_max: 3.4 },
      { ctx: "32K", prefill: 2065.2, decode: 59.1, memory: 180.2, tg_active: 59.1, e2e: 17.9, ttft_min: 15.8, ttft_max: 15.8 },
      { ctx: "64K", prefill: 1990.9, decode: 57.9, memory: 180.2, tg_active: 57.9, e2e: 35.2, ttft_min: 33.0, ttft_max: 33.0 },
      { ctx: "128K", prefill: 2002.7, decode: 55.9, memory: 180.2, tg_active: 55.9, e2e: 67.6, ttft_min: 65.4, ttft_max: 65.4 },
      { ctx: "200K", prefill: 1936.5, decode: 55.2, memory: 180.1, tg_active: 55.2, e2e: 104.4, ttft_min: 102.1, ttft_max: 102.1 },
    ],
  },
  4: {
    vf: [
      { ctx: "8K", prefill: 1652.6, decode: 101.9, memory: 176.6, tg_active: null, e2e: 23.1, ttft_min: 18.1, ttft_max: 18.1, vfVersion: "0.0.8" },
      { ctx: "32K", prefill: 1937.7, decode: 104.4, memory: 177.9, tg_active: null, e2e: 74.1, ttft_min: 69.2, ttft_max: 69.2, vfVersion: "0.0.8" },
      { ctx: "64K", prefill: 1951.0, decode: 103.3, memory: 179.4, tg_active: null, e2e: 139.3, ttft_min: 134.3, ttft_max: 134.3, vfVersion: "0.0.8" },
      { ctx: "128K", prefill: 1933.6, decode: 103.4, memory: 182.6, tg_active: null, e2e: 275.6, ttft_min: 270.7, ttft_max: 270.7, vfVersion: "0.0.8" },
      { ctx: "200K", prefill: 1936.1, decode: 96.5, memory: 185.7, tg_active: 96.9, e2e: 398.0, ttft_min: 392.7, ttft_max: 392.7 },
    ],
    omlx: [
      { ctx: "8K", prefill: 1553.3, decode: 40.3, memory: 180.2, tg_active: 88.2, e2e: 22.5, ttft_min: 9.8, ttft_max: 19.3 },
      { ctx: "32K", prefill: 1896.8, decode: 31.3, memory: 180.2, tg_active: 87.6, e2e: 73.7, ttft_min: 57.5, ttft_max: 70.7 },
      { ctx: "64K", prefill: 2007.4, decode: 57.4, memory: 182.8, tg_active: 89.9, e2e: 134.6, ttft_min: 125.7, ttft_max: 130.6 },
      { ctx: "128K", prefill: 1962.5, decode: 34.6, memory: 187.1, tg_active: 73.7, e2e: 270.5, ttft_min: 255.8, ttft_max: 266.7 },
      { ctx: "200K", prefill: 1949.7, decode: 23.7, memory: 193.1, tg_active: 65.6, e2e: 395.3, ttft_min: 373.9, ttft_max: 390.0 },
    ],
  },
};

const Q27_ULTRA_SCALING = {
  stops: STOPS_200K,
  note: {
    summary: "At four 200K sessions, Vesperforge generates 43.1 tok/s and oMLX generates 5.2 tok/s.",
    details: [
      "Real multi-turn sessions were cut at natural conversation turns. Vesperforge and oMLX use the same 4-bit SafeTensors checkpoint and prompts, with 0.0 MiB host swap growth.",
      "The full table includes 200K runs with vllm-metal and SGLang-MLX.",
    ],
  },
  1: {
    vf: [
      { ctx: "8K", prefill: 1769.7, decode: 76.0, memory: 18.2, tg_active: null, e2e: 5.7, ttft_min: 4.0, ttft_max: 4.0 },
      { ctx: "32K", prefill: 1571.4, decode: 63.6, memory: 20.0, tg_active: null, e2e: 22.8, ttft_min: 20.8, ttft_max: 20.8 },
      { ctx: "64K", prefill: 1363.0, decode: 60.4, memory: 22.0, tg_active: null, e2e: 49.8, ttft_min: 47.7, ttft_max: 47.7 },
      { ctx: "128K", prefill: 1064.2, decode: 49.0, memory: 26.3, tg_active: null, e2e: 126.5, ttft_min: 123.9, ttft_max: 123.9 },
      { ctx: "200K", prefill: 870.6, decode: 39.9, memory: 30.4, tg_active: 40.0, e2e: 233.5, ttft_min: 230.2, ttft_max: 230.2, vfVersion: "0.0.3" },
    ],
    omlx: [
      { ctx: "8K", prefill: 1624.8, decode: 45.0, memory: 20.2, tg_active: 45.0, e2e: 7.2, ttft_min: 4.3, ttft_max: 4.3 },
      { ctx: "32K", prefill: 1495.2, decode: 40.9, memory: 21.7, tg_active: 40.9, e2e: 25.0, ttft_min: 21.9, ttft_max: 21.9 },
      { ctx: "64K", prefill: 1299.9, decode: 37.4, memory: 23.6, tg_active: 37.4, e2e: 53.4, ttft_min: 50.0, ttft_max: 50.0 },
      { ctx: "128K", prefill: 1014.3, decode: 32.1, memory: 27.8, tg_active: 32.1, e2e: 134.0, ttft_min: 130.0, ttft_max: 130.0 },
      { ctx: "200K", prefill: 862.0, decode: 26.6, memory: 34.0, tg_active: 26.6, e2e: 237.3, ttft_min: 232.5, ttft_max: 232.5 },
    ],
  },
  4: {
    vf: [
      { ctx: "8K", prefill: 1760.4, decode: 94.8, memory: 23.0, tg_active: null, e2e: 23.5, ttft_min: 18.2, ttft_max: 18.2 },
      { ctx: "32K", prefill: 1567.7, decode: 78.7, memory: 29.3, tg_active: null, e2e: 90.9, ttft_min: 84.4, ttft_max: 84.4 },
      { ctx: "64K", prefill: 1358.7, decode: 69.7, memory: 37.7, tg_active: null, e2e: 200.3, ttft_min: 193.0, ttft_max: 193.0 },
      { ctx: "128K", prefill: 1057.8, decode: 54.4, memory: 55.0, tg_active: null, e2e: 505.4, ttft_min: 496.1, ttft_max: 496.1 },
      { ctx: "200K", prefill: 839.4, decode: 43.1, memory: 75.4, tg_active: null, e2e: 1019.7, ttft_min: 1007.8, ttft_max: 1007.8, vfVersion: "0.0.3" },
    ],
    omlx: [
      { ctx: "8K", prefill: 1446.4, decode: 49.8, memory: 23.5, tg_active: 86.3, e2e: 26.1, ttft_min: 15.9, ttft_max: 22.1 },
      { ctx: "32K", prefill: 1426.9, decode: 35.6, memory: 32.1, tg_active: 68.5, e2e: 97.4, ttft_min: 83.1, ttft_max: 92.8 },
      { ctx: "64K", prefill: 1263.7, decode: 30.5, memory: 42.6, tg_active: 56.7, e2e: 213.1, ttft_min: 196.4, ttft_max: 207.5 },
      { ctx: "128K", prefill: 1004.0, decode: 24.2, memory: 69.7, tg_active: 41.4, e2e: 531.4, ttft_min: 510.4, ttft_max: 522.7 },
      { ctx: "200K", prefill: 833.1, decode: 5.2, memory: 105.6, tg_active: 21.9, e2e: 1028.8, ttft_min: 931.2, ttft_max: 1015.3 },
    ],
  },
};

const LING32_ULTRA_SCALING = {
  stops: STOPS_3_1M,
  note: {
    summary: "Vesperforge decodes four sessions across 4M live tokens in 152.2 GiB without drafting.",
    details: [
      "Multi-turn engineering transcripts were re-tokenized and capped at target minus 256 tokens: 7,936 at 8K, 199,744 at 200K and 999,744 at 1M. Longer transcripts were truncated without repetition. Host swap growth was 0.0 MiB.",
      "The native FP8 SafeTensors checkpoint uses 120.4 GiB. One session uses its NextN speculative head with 87.0% acceptance at 8K, 77.8% at 200K and 60.0% at 1M with 4× YaRN.",
    ],
  },
  1: {
    vf: [
      { ctx: "8K", prefill: 3313.9, decode: 82.3, memory: 126.2, tg_active: 82.3, e2e: 3.9, ttft_min: 2.3, ttft_max: 2.3 },
      { ctx: "200K", prefill: 2011.5, decode: 54.4, memory: 126.7, tg_active: 54.4, e2e: 101.6, ttft_min: 99.3, ttft_max: 99.3 },
      { ctx: "1M", prefill: 746.8, decode: 19.0, memory: 132.7, tg_active: 19.0, e2e: 1345.5, ttft_min: 1338.8, ttft_max: 1338.8 },
    ],
  },
  4: {
    vf: [
      { ctx: "8K", prefill: 3406.0, decode: 137.4, memory: 123.3, tg_active: 137.4, e2e: 13.0, ttft_min: 9.3, ttft_max: 9.3 },
      { ctx: "200K", prefill: 1885.1, decode: 78.0, memory: 127.3, tg_active: 78.0, e2e: 430.4, ttft_min: 423.8, ttft_max: 423.8 },
      { ctx: "1M", prefill: 652.0, decode: 28.1, memory: 152.2, tg_active: 28.1, e2e: 6151.6, ttft_min: 6133.6, ttft_max: 6133.6 },
    ],
  },
};

const INKLING2_ULTRA_SCALING = {
  stops: STOPS_3_1M,
  note: {
    summary: "One session reaches 1M tokens with the native 3-layer DSpark speculative head.",
    details: [
      "Multi-turn engineering transcripts were re-tokenized and capped at target minus 256 tokens: 7,936 at 8K, 199,744 at 200K and 999,744 at 1M. Shorter token sequences were concatenated with themselves before truncation. Host swap growth was 0.0 MiB.",
      "The native NVFP4 and MXFP8 SafeTensors checkpoint uses 18.3 GiB. Four sessions decode without drafting. Only one session was measured at 1M.",
    ],
  },
  1: {
    vf: [
      { ctx: "8K", prefill: 2880.6, decode: 71.1, memory: 23.9, tg_active: 71.1, e2e: 4.5, ttft_min: 2.8, ttft_max: 2.8 },
      { ctx: "200K", prefill: 2548.6, decode: 54.8, memory: 30.0, tg_active: 54.8, e2e: 80.7, ttft_min: 78.4, ttft_max: 78.4 },
      { ctx: "1M", prefill: 980.3, decode: 6.7, memory: 58.2, tg_active: 6.7, e2e: 1038.9, ttft_min: 1019.9, ttft_max: 1019.9 },
    ],
  },
  4: {
    vf: [
      { ctx: "8K", prefill: 4902.8, decode: 90.7, memory: 24.8, tg_active: 90.8, e2e: 12.1, ttft_min: 6.5, ttft_max: 6.5 },
      { ctx: "200K", prefill: 2804.1, decode: 51.0, memory: 47.5, tg_active: 51.0, e2e: 294.9, ttft_min: 284.9, ttft_max: 284.9 },
      null,
    ],
  },
};

const MOSS_ULTRA_SCALING = {
  stops: STOPS_IMG_5,
  defaultStop: "1024×1024",
  note: {
    summary: "Vesperforge runs 7.4% to 12.7% faster than mflux and uses 21% to 38% less memory.",
    details: [
      "The 256 GB M5 Ultra ran five resolutions at 50 steps (CFG 3, all 84 layers per step, with no skipped layers). Host swap growth was 0.0 MiB.",
      "Vesperforge uses native BF16 block projections, an FP32 residual trunk, direct Diffusers compact VAE loading and staged unloading (16.0 to 43.9 GiB). mflux runs unscaled BF16 and keeps the 9B text encoder resident (25.3 to 66.0 GiB).",
      "Single-image and four-image queue ComfyUI baselines at 1024×1024 appear in the full table.",
    ],
  },
  1: {
    vf: [
      { res: "512×512", seconds: 17.2, memory: 16.0 },
      { res: "768×768", seconds: 31.6, memory: 16.0 },
      { res: "1024×1024", seconds: 58.4, memory: 16.0 },
      { res: "1536×1536", seconds: 156.3, memory: 31.6 },
      { res: "2048×2048", seconds: 357.3, memory: 43.9 },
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
  note: {
    summary: "Vesperforge completes all five resolutions in both rotated 8-bit and BF16.",
    details: [
      "The 256 GB M5 Ultra ran Turbo at 8 steps (CFG 1), with 0.0 MiB host swap growth.",
      "The mflux curve shows 8-bit. In BF16 it took 8.1 s at 512×512, 13.1 s at 768×768, 20.7 s at 1024×1024 (70.5 GiB), 48.8 s at 1536×1536 and 100.0 s at 2048×2048 (162.8 GiB).",
      "The stable-diffusion.cpp curve shows 8-bit with flash attention and CPU VAE offloading. BF16 took 30.8 s to 645.0 s across 512×512 to 2048×2048 in 28.1 to 29.0 GiB.",
      "Diffusers MPS 0.43.0 (BF16, 1024×1024) appears in the full table.",
    ],
  },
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
  note: {
    summary: "Tiled VAE decoding keeps Vesperforge at 5.0 to 6.0 GiB across all five resolutions.",
    details: [
      "The 256 GB M5 Ultra ran Turbo at 10 steps (CFG 1, Euler), with 0.0 MiB host swap growth.",
      "Vesperforge leads mflux in speed at every stop. At 2048×2048, mflux uses 23.8× as much memory.",
      "stable-diffusion.cpp uses flash attention and CPU VAE offloading. The first 512×512 run recorded a 36.2 s cold CPU VAE spike before settling to 21.9 s CPU VAE at 768×768.",
    ],
  },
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
  note: {
    summary: "Vesperforge leads mflux at all five stops, using 5.9 GiB vs 142.6 GiB at 2048×2048.",
    details: [
      "The 256 GB M5 Ultra ran Base at 30 steps (CFG 4, Euler), with 0.0 MiB host swap growth.",
      "mflux uses 4.9× to 24.2× as much unified memory. stable-diffusion.cpp uses flash attention and CPU VAE offloading.",
    ],
  },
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
  note: {
    summary: "Streaming embedding tables saves 7.5 to 13.5 GiB against oMLX.",
    details: [
      "Multi-turn engineering sessions used fixed token lengths for SafeTensors and natural conversation cuts for GGUF on 64 GB unified memory, with 0.0 MiB host swap growth.",
      "The 4-bit SafeTensors checkpoint includes a speculative head. Disk streaming saves up to 14.2 GiB against oMLX Lightning, which hit the 52 GiB guard at four 128K sessions.",
      "Three-shard Q4_K_M GGUF excludes the speculative head and was measured at 8K and 128K. SafeTensors 256K was measured on one session only.",
      "Dotted spans bridge unmeasured stops.",
    ],
  },
  1: {
    vf: [
      { ctx: "8K", prefill: 2862.8, decode: 148.3, memory: 22.7, tg_active: null, e2e: 3.7, ttft_min: 2.9, ttft_max: 2.9 },
      { ctx: "32K", prefill: 3028.8, decode: 150.3, memory: 23.7, tg_active: null, e2e: 11.7, ttft_min: 10.8, ttft_max: 10.8 },
      { ctx: "128K", prefill: 3458.1, decode: 143.1, memory: 32.5, tg_active: null, e2e: 38.8, ttft_min: 37.9, ttft_max: 37.9 },
      { ctx: "256K", prefill: 3269.4, decode: 104.0, memory: 35.3, tg_active: null, e2e: 81.4, ttft_min: 80.2, ttft_max: 80.2 },
    ],
    vf_gguf: [
      { ctx: "8K", prefill: 4456.1, decode: 77.2, memory: 25.3, tg_active: null, e2e: 3.4, ttft_min: 1.7, ttft_max: 1.7 },
      null,
      { ctx: "128K", prefill: 4374.8, decode: 69.5, memory: 34.0, tg_active: null, e2e: 31.8, ttft_min: 30.0, ttft_max: 30.0 },
      null,
    ],
    omlx: [
      { ctx: "8K", prefill: 6131.6, decode: 72.7, memory: 36.2, tg_active: 72.7, e2e: 3.1, ttft_min: 1.3, ttft_max: 1.3 },
      { ctx: "32K", prefill: 5980.2, decode: 106.4, memory: 37.2, tg_active: 106.4, e2e: 6.7, ttft_min: 5.5, ttft_max: 5.5 },
      { ctx: "128K", prefill: 5667.6, decode: 104.0, memory: 40.0, tg_active: 104.0, e2e: 24.3, ttft_min: 23.1, ttft_max: 23.1 },
      { ctx: "256K", prefill: 5162.8, decode: 96.7, memory: 45.3, tg_active: 96.7, e2e: 52.1, ttft_min: 50.8, ttft_max: 50.8 },
    ],
    omlx_spec: [
      { ctx: "8K", prefill: 5922.7, decode: 156.1, memory: 36.6, tg_active: 156.1, e2e: 2.2, ttft_min: 1.4, ttft_max: 1.4 },
      { ctx: "32K", prefill: 5762.2, decode: 149.4, memory: 37.9, tg_active: 149.4, e2e: 6.5, ttft_min: 5.7, ttft_max: 5.7 },
      { ctx: "128K", prefill: 5423.1, decode: 116.7, memory: 40.8, tg_active: 116.7, e2e: 25.3, ttft_min: 24.2, ttft_max: 24.2 },
      { ctx: "256K", prefill: 4914.6, decode: 91.9, memory: 45.3, tg_active: 91.9, e2e: 54.7, ttft_min: 53.3, ttft_max: 53.3 },
    ],
  },
  4: {
    vf: [
      { ctx: "8K", prefill: 3352.1, decode: 246.1, memory: 25.3, tg_active: null, e2e: 11.8, ttft_min: 9.8, ttft_max: 9.8 },
      { ctx: "32K", prefill: 3565.4, decode: 241.9, memory: 27.8, tg_active: null, e2e: 38.9, ttft_min: 36.8, ttft_max: 36.8 },
      { ctx: "128K", prefill: 3843.1, decode: 229.2, memory: 41.1, tg_active: null, e2e: 138.6, ttft_min: 136.4, ttft_max: 136.4 },
      null,
    ],
    vf_gguf: [
      { ctx: "8K", prefill: 3825.6, decode: 76.0, memory: 30.4, tg_active: null, e2e: 17.0, ttft_min: 10.3, ttft_max: 10.3 },
      null,
      { ctx: "128K", prefill: 4497.5, decode: 105.1, memory: 41.8, tg_active: null, e2e: null, ttft_min: null, ttft_max: 116.7 },
      null,
    ],
    omlx: [
      { ctx: "8K", prefill: 5317.4, decode: 80.4, memory: 36.2, tg_active: 163.8, e2e: null, ttft_min: null, ttft_max: 6.2 },
      { ctx: "32K", prefill: 5781.9, decode: 73.2, memory: 40.6, tg_active: 152.0, e2e: null, ttft_min: null, ttft_max: 22.7 },
      { ctx: "128K", prefill: 5443.4, decode: 46.7, memory: 52.0, tg_active: 87.6, e2e: null, ttft_min: null, ttft_max: 96.3 },
      null,
    ],
    omlx_spec: [
      { ctx: "8K", prefill: 4556.4, decode: 68.4, memory: 37.3, tg_active: 141.8, e2e: null, ttft_min: null, ttft_max: 7.2 },
      { ctx: "32K", prefill: 5404.2, decode: 61.5, memory: 42.1, tg_active: 124.8, e2e: null, ttft_min: null, ttft_max: 24.3 },
      { ctx: "128K", aborted: true },
      null,
    ],
  },
};

const Q27_M5MAX_SCALING = {
  stops: STOPS_M5MAX_Q27,
  note: {
    summary: "inferd pre-allocates 50.2 to 51.4 GiB for the 15 GiB dense checkpoint.",
    details: [
      "The 4-bit SafeTensors checkpoint ran on 64 GB unified memory with 0.0 MiB host swap growth.",
      "At four 64K sessions, inferd fast hit the host memory guard at 51.4 GiB. Only one session was measured at 200K.",
    ],
  },
  1: {
    vf: [
      { ctx: "8K", prefill: 1130.4, decode: 32.7, memory: 16.1, tg_active: null, e2e: 11.1, ttft_min: 7.2, ttft_max: 7.2 },
      { ctx: "64K", prefill: 847.8, decode: 26.7, memory: 19.6, tg_active: null, e2e: 82.1, ttft_min: 77.3, ttft_max: 77.3 },
      { ctx: "200K", prefill: 482.4, decode: 18.1, memory: 28.2, tg_active: null, e2e: 421.6, ttft_min: 414.6, ttft_max: 414.6 },
    ],
    omlx: [
      { ctx: "8K", prefill: 932.8, decode: 30.8, memory: 19.3, tg_active: 30.8, e2e: 12.9, ttft_min: 8.8, ttft_max: 8.8 },
      { ctx: "64K", prefill: 817.6, decode: 24.7, memory: 22.9, tg_active: 24.7, e2e: 85.3, ttft_min: 80.2, ttft_max: 80.2 },
      { ctx: "200K", prefill: 486.0, decode: 16.9, memory: 31.3, tg_active: 16.9, e2e: 419.0, ttft_min: 411.5, ttft_max: 411.5 },
    ],
    inferd: [
      { ctx: "8K", prefill: 1036.7, decode: 30.2, memory: 51.1, tg_active: null, e2e: 12.2, ttft_min: 8.0, ttft_max: 8.0 },
      { ctx: "64K", prefill: 908.5, decode: 22.4, memory: 51.1, tg_active: null, e2e: 77.8, ttft_min: 72.2, ttft_max: 72.2 },
      null,
    ],
    inferd_fast: [
      { ctx: "8K", prefill: 848.3, decode: 24.0, memory: 50.2, tg_active: null, e2e: 15.0, ttft_min: 9.7, ttft_max: 9.7 },
      { ctx: "64K", prefill: 783.5, decode: 18.4, memory: 50.2, tg_active: null, e2e: 90.6, ttft_min: 83.7, ttft_max: 83.7 },
      null,
    ],
  },
  4: {
    vf: [
      { ctx: "8K", prefill: 878.7, decode: 94.6, memory: 18.8, tg_active: null, e2e: 42.7, ttft_min: 37.3, ttft_max: 37.3 },
      { ctx: "64K", prefill: 679.8, decode: 40.1, memory: 32.8, tg_active: null, e2e: 398.3, ttft_min: 385.6, ttft_max: 385.6 },
      null,
    ],
    omlx: [
      { ctx: "8K", prefill: 737.3, decode: 28.2, memory: 21.7, tg_active: 58.2, e2e: null, ttft_min: null, ttft_max: 44.4 },
      { ctx: "64K", prefill: 670.8, decode: 9.2, memory: 42.9, tg_active: 13.8, e2e: null, ttft_min: null, ttft_max: 390.8 },
      null,
    ],
    inferd: [
      { ctx: "8K", prefill: 1188.5, decode: 15.7, memory: 51.4, tg_active: null, e2e: null, ttft_min: null, ttft_max: 27.7 },
      { ctx: "64K", prefill: 916.9, decode: 1.7, memory: 51.4, tg_active: null, e2e: null, ttft_min: null, ttft_max: 286.1 },
      null,
    ],
    inferd_fast: [
      { ctx: "8K", prefill: 1087.5, decode: 13.7, memory: 51.4, tg_active: null, e2e: null, ttft_min: null, ttft_max: 30.3 },
      { ctx: "64K", aborted: true, memory: 51.4 },
      null,
    ],
  },
};

const MOSS_M5MAX_SCALING = {
  stops: STOPS_IMG_5,
  defaultStop: "1024×1024",
  note: {
    summary: "Vesperforge reaches 2048×2048 within 34.5 GiB, where mflux trips the host swap guard.",
    details: [
      "On 64 GB unified memory, all published points ran at 50 steps (CFG 3, all 84 layers per step, with no skipped layers) and 0.0 MiB host swap growth.",
      "Vesperforge uses an FP32 residual trunk, dynamically prescaled FP16 128×64 cooperative projections, sequential CFG above 4,096 latent tokens and staged unloading. It uses 15.9 to 34.5 GiB, saving 33% to 41% vs mflux.",
      "mflux runs unscaled BF16 with its 9B text encoder resident (25.2 to 40.2 GiB).",
    ],
  },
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
  note: {
    summary: "Both Vesperforge formats reach 2048×2048, while 8-bit mflux hits the swap guard at 1024×1024.",
    details: [
      "The 64 GB M5 Max ran Turbo at 8 steps (CFG 1), with 0.0 MiB host swap growth for all published points.",
      "The mflux 8-bit curve completes 512×512 and 768×768 in 33.0 to 40.4 GiB. In BF16 it took 23.2 s at 512×512 in 44.2 GiB and swapped at 768×768.",
      "stable-diffusion.cpp with flash attention ran 8-bit from 512×512 to 1024×1024, took 355.7 s at 1024×1024 in BF16 (27.2 GiB), and passed the 600 s cap at 1536×1536.",
    ],
  },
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
  note: {
    summary: "Tiled decoding keeps both 1536×1536 and 2048×2048 under 5.8 GiB.",
    details: [
      "The 64 GB M5 Max ran Turbo at 10 steps (CFG 1, Euler), with 0.0 MiB host swap growth on all published points.",
      "mflux ran 512×512 and 768×768 in 24.2 to 31.5 GiB and hit the host swap guard at 1024×1024 (49.2 GiB peak).",
      "stable-diffusion.cpp uses flash attention and CPU VAE offloading. Its slower Metal 3D VAE fallback took 66.0 s at 1024×1024, 379.9 s at 1536×1536 and 700.4 s at 2048×2048.",
    ],
  },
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
  note: {
    summary: "Vesperforge reaches 2048×2048, where stable-diffusion.cpp exceeds the 900 s cap.",
    details: [
      "The 64 GB M5 Max ran Base at 30 steps (CFG 4, Euler), with 0.0 MiB host swap growth on all published points.",
      "mflux ran 512×512 and 768×768 in 24.2 to 31.5 GiB before host memory pressure stopped it at 1024×1024 (49.2 GiB peak).",
      "With CPU VAE offloading, stable-diffusion.cpp took 22.6 s at 512×512, 49.6 s at 768×768 and 103.7 s at 1024×1024.",
    ],
  },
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
  note: {
    summary: "Both oMLX runs hit the 52 GiB guard at four 128K sessions.",
    details: [
      "The 64 GB M5 Pro had 0.0 MiB host swap growth. The 4-bit SafeTensors checkpoint includes a speculative head. Vesperforge ran 0.0.24 and both oMLX variants ran 0.8.6rc1.",
      "Vesperforge 0.0.24 ran three-shard Q4_K_M GGUF without a speculative head, with 0.0.19 retained at four 8K and 32K sessions. llama.cpp b13132 used unified KV (-kvu). Only one session was measured at 256K.",
      "With the native speculative head in unsloth/Qwen4-35B-A3B-GGUF (UD-Q4_K_XL), Vesperforge reaches 68.0 tok/s in one 256K session (41.8 GiB) and 73.7 tok/s across four 128K sessions (47.9 GiB). llama.cpp reached 0.9 tok/s at four 128K sessions on Q4_K_M.",
    ],
  },
  1: {
    vf: [
      { ctx: "8K", prefill: 2191.1, decode: 93.0, memory: 35.6, tg_active: 94.1, e2e: 5.9, ttft_min: 4.5, ttft_max: 4.5 },
      { ctx: "32K", prefill: 2465.2, decode: 88.0, memory: 37.3, tg_active: 91.5, e2e: 15.6, ttft_min: 14.2, ttft_max: 14.2 },
      { ctx: "128K", prefill: 1962.7, decode: 86.1, memory: 32.4, tg_active: 87.6, e2e: 66.9, ttft_min: 65.4, ttft_max: 65.4 },
      { ctx: "256K", prefill: 1892.0, decode: 80.9, memory: 38.4, tg_active: 82.9, e2e: 148.9, ttft_min: 147.4, ttft_max: 147.4 },
    ],
    vf_gguf: [
      { ctx: "8K", prefill: 2472.4, decode: 54.6, memory: 35.7, tg_active: 54.8, e2e: 6.3, ttft_min: 4.0, ttft_max: 4.0 },
      { ctx: "32K", prefill: 2357.7, decode: 54.2, memory: 37.2, tg_active: 54.6, e2e: 17.1, ttft_min: 14.8, ttft_max: 14.8 },
      { ctx: "128K", prefill: 2018.9, decode: 52.7, memory: 38.7, tg_active: 53.4, e2e: 66.0, ttft_min: 63.6, ttft_max: 63.6 },
      { ctx: "256K", prefill: 1994.3, decode: 51.0, memory: 38.4, tg_active: 51.9, e2e: 142.3, ttft_min: 139.8, ttft_max: 139.8 },
    ],
    omlx: [
      { ctx: "8K", prefill: 1723.2, decode: 73.7, memory: 36.9, tg_active: 73.7, e2e: 7.5, ttft_min: 5.8, ttft_max: 5.8 },
      { ctx: "32K", prefill: 2071.3, decode: 70.7, memory: 37.9, tg_active: 70.7, e2e: 18.6, ttft_min: 16.8, ttft_max: 16.8 },
      { ctx: "128K", prefill: 1858.1, decode: 64.1, memory: 41.1, tg_active: 64.1, e2e: 71.0, ttft_min: 69.1, ttft_max: 69.1 },
      { ctx: "256K", prefill: 1761.8, decode: 54.3, memory: 47.6, tg_active: 54.3, e2e: 160.6, ttft_min: 158.2, ttft_max: 158.2 },
    ],
    omlx_spec: [
      { ctx: "8K", prefill: 2126.7, decode: 68.1, memory: 37.8, tg_active: 68.1, e2e: 6.5, ttft_min: 4.7, ttft_max: 4.7 },
      { ctx: "32K", prefill: 1985.2, decode: 75.7, memory: 38.8, tg_active: 75.7, e2e: 19.2, ttft_min: 17.6, ttft_max: 17.6 },
      { ctx: "128K", prefill: 1777.9, decode: 68.9, memory: 42.2, tg_active: 68.9, e2e: 74.0, ttft_min: 72.2, ttft_max: 72.2 },
      { ctx: "256K", prefill: 1624.6, decode: 50.0, memory: 48.4, tg_active: 50.0, e2e: 174.1, ttft_min: 171.6, ttft_max: 171.6 },
    ],
    llama: [
      { ctx: "8K", prefill: 953.3, decode: 54.2, memory: 21.8, tg_active: null, e2e: 12.7, ttft_min: 10.4, ttft_max: 10.4 },
      { ctx: "32K", prefill: 912.5, decode: 52.4, memory: 24.6, tg_active: null, e2e: 40.7, ttft_min: 38.2, ttft_max: 38.2 },
      { ctx: "128K", prefill: 818.2, decode: 46.3, memory: 30.6, tg_active: null, e2e: 159.6, ttft_min: 156.8, ttft_max: 156.8 },
      { ctx: "256K", prefill: 758.7, decode: 39.1, memory: 36.7, tg_active: null, e2e: 370.7, ttft_min: 367.4, ttft_max: 367.4 },
    ],
  },
  4: {
    vf: [
      { ctx: "8K", prefill: 1970.5, decode: 112.0, memory: 28.1, tg_active: 113.0, e2e: 21.5, ttft_min: 17.0, ttft_max: 17.0 },
      { ctx: "32K", prefill: 2013.4, decode: 107.9, memory: 31.6, tg_active: 109.1, e2e: 68.8, ttft_min: 64.1, ttft_max: 64.1 },
      { ctx: "128K", prefill: 2098.3, decode: 80.2, memory: 42.2, tg_active: 106.2, e2e: 272.9, ttft_min: 266.5, ttft_max: 268.0 },
      null,
    ],
    vf_gguf: [
      { ctx: "8K", prefill: 2125.8, decode: 116.2, memory: 29.3, tg_active: 118.1, e2e: 20.1, ttft_min: 15.7, ttft_max: 15.7, vfVersion: "0.0.19" },
      { ctx: "32K", prefill: 2141.7, decode: 116.3, memory: 30.6, tg_active: 117.0, e2e: 64.6, ttft_min: 60.3, ttft_max: 60.3, vfVersion: "0.0.19" },
      { ctx: "128K", prefill: 2132.2, decode: 81.4, memory: 42.7, tg_active: 110.4, e2e: 268.4, ttft_min: 262.2, ttft_max: 263.7 },
      null,
    ],
    omlx: [
      { ctx: "8K", prefill: 1669.0, decode: 36.3, memory: 37.2, tg_active: 103.4, e2e: 22.1, ttft_min: 8.1, ttft_max: 20.0 },
      { ctx: "32K", prefill: 1903.8, decode: 35.5, memory: 42.2, tg_active: 93.6, e2e: 70.2, ttft_min: 55.9, ttft_max: 67.7 },
      { ctx: "128K", aborted: true },
      null,
    ],
    omlx_spec: [
      { ctx: "8K", prefill: 1518.5, decode: 31.2, memory: 39.9, tg_active: 96.3, e2e: 24.0, ttft_min: 7.7, ttft_max: 21.9 },
      { ctx: "32K", prefill: 1761.8, decode: 30.8, memory: 43.2, tg_active: 91.4, e2e: 75.5, ttft_min: 59.0, ttft_max: 73.2 },
      { ctx: "128K", aborted: true },
      null,
    ],
    llama: [
      { ctx: "8K", prefill: 935.0, decode: 22.6, memory: 25.0, tg_active: null, e2e: 39.6, ttft_min: 17.1, ttft_max: 35.6 },
      { ctx: "32K", prefill: 880.8, decode: 4.8, memory: 31.1, tg_active: null, e2e: 150.4, ttft_min: 44.8, ttft_max: 146.4 },
      { ctx: "128K", prefill: 779.2, decode: 0.9, memory: 43.7, tg_active: null, e2e: 725.2, ttft_min: 184.7, ttft_max: 721.6 },
      null,
    ],
  },
};

const Q27_M5PRO_SCALING = {
  stops: STOPS_M5MAX_Q27,
  note: {
    summary: "On the same Q4_0 GGUF, Vesperforge finishes at 200K where llama.cpp times out.",
    details: [
      "The 64 GB M5 Pro used public long-context prompts (60.8K to 83.3K tokens across four 64K sessions) with 0.0 MiB host swap growth. Only one session was measured at 200K.",
      "Vesperforge and oMLX 0.8.5 use the same 4-bit SafeTensors checkpoint. For the Unsloth Q4_0 GGUF, Vesperforge automatically uses its embedded speculative head (82.6% to 87.4% acceptance).",
      "llama.cpp b13132 used unified KV (-kvu), passed the 1200 s cap at one 200K session and returned HTTP 400 at four 64K sessions.",
    ],
  },
  1: {
    vf: [
      { ctx: "8K", prefill: 453.3, decode: 17.3, memory: 17.1, tg_active: 17.3, e2e: 29.2, ttft_min: 21.9, ttft_max: 21.9 },
      { ctx: "64K", prefill: 333.4, decode: 13.9, memory: 20.5, tg_active: 13.9, e2e: 202.1, ttft_min: 193.0, ttft_max: 193.0 },
      { ctx: "200K", prefill: 199.8, decode: 8.7, memory: 29.7, tg_active: 8.7, e2e: 1113.1, ttft_min: 1098.5, ttft_max: 1098.5 },
    ],
    vf_gguf: [
      { ctx: "8K", prefill: 452.7, decode: 22.1, memory: 20.0, tg_active: 22.1, e2e: 27.7, ttft_min: 21.9, ttft_max: 21.9 },
      { ctx: "64K", prefill: 342.2, decode: 17.9, memory: 23.2, tg_active: 17.9, e2e: 195.1, ttft_min: 188.0, ttft_max: 188.0 },
      { ctx: "200K", prefill: 205.8, decode: 11.5, memory: 32.3, tg_active: 11.5, e2e: 1051.5, ttft_min: 1040.5, ttft_max: 1040.5 },
    ],
    omlx: [
      { ctx: "8K", prefill: 407.7, decode: 16.9, memory: 19.2, tg_active: 16.9, e2e: 31.9, ttft_min: 24.3, ttft_max: 24.3 },
      { ctx: "64K", prefill: 324.1, decode: 13.6, memory: 22.6, tg_active: 13.6, e2e: 207.8, ttft_min: 198.5, ttft_max: 198.5 },
      { ctx: "200K", prefill: 207.5, decode: 8.5, memory: 32.2, tg_active: 8.5, e2e: 1072.4, ttft_min: 1057.7, ttft_max: 1057.7 },
    ],
    llama: [
      { ctx: "8K", prefill: 307.4, decode: 15.5, memory: 16.0, tg_active: null, e2e: 40.4, ttft_min: 32.3, ttft_max: 32.3 },
      { ctx: "64K", prefill: 219.1, decode: 9.1, memory: 20.1, tg_active: null, e2e: 307.5, ttft_min: 293.6, ttft_max: 293.6 },
      null,
    ],
  },
  4: {
    vf: [
      { ctx: "8K", prefill: 425.6, decode: 52.7, memory: 21.0, tg_active: 52.7, e2e: 88.0, ttft_min: 78.4, ttft_max: 78.4 },
      { ctx: "64K", prefill: 314.9, decode: 16.6, memory: 35.4, tg_active: 16.6, e2e: 895.6, ttft_min: 865.0, ttft_max: 865.0 },
      null,
    ],
    vf_gguf: [
      { ctx: "8K", prefill: 429.7, decode: 24.0, memory: 24.3, tg_active: 24.0, e2e: 98.8, ttft_min: 77.6, ttft_max: 77.6 },
      { ctx: "64K", prefill: 325.0, decode: 18.3, memory: 40.1, tg_active: 18.3, e2e: 865.8, ttft_min: 838.1, ttft_max: 838.1 },
      null,
    ],
    omlx: [
      { ctx: "8K", prefill: 360.6, decode: 16.4, memory: 22.7, tg_active: 33.0, e2e: 102.0, ttft_min: 71.0, ttft_max: 92.4 },
      { ctx: "64K", prefill: 302.5, decode: 6.0, memory: 38.4, tg_active: 24.5, e2e: 910.3, ttft_min: 825.6, ttft_max: 900.3 },
      null,
    ],
    llama: [
      { ctx: "8K", prefill: 302.8, decode: 6.5, memory: 19.2, tg_active: null, e2e: 124.4, ttft_min: 45.9, ttft_max: 110.0 },
      null,
      null,
    ],
  },
};

const KREA2_M5PRO_SCALING = {
  stops: STOPS_IMG_5,
  defaultStop: "1024×1024",
  note: {
    summary: "At 2048×2048, Vesperforge finishes in both formats and 8-bit mflux hits the memory guard.",
    details: [
      "The 64 GB M5 Pro ran Turbo at 8 steps (CFG 1), with 0.0 MiB host swap growth for all published points.",
      "The 8-bit mflux curve crosses the 52 GiB guard at 53.1 GiB. In BF16, mflux took 83.6 s at 1024×1024 in 50.0 GiB and hit the swap guard at 2048×2048.",
      "stable-diffusion.cpp ran BF16 with flash attention through 1024×1024 and passed the 900 s cap at 1536×1536.",
    ],
  },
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
  note: {
    summary: "Tiled decoding keeps 1024×1024 through 2048×2048 between 4.8 and 5.7 GiB.",
    details: [
      "The 64 GB M5 Pro ran Turbo at 10 steps (CFG 1, Euler), with 0.0 MiB host swap growth. Vesperforge leads mflux in speed at all five resolutions, with mflux using 8.7× to 10.2× as much memory.",
      "stable-diffusion.cpp uses flash attention and CPU VAE offloading. Its slower default Metal 3D VAE fallback took 133.8 s at 1024×1024. It exceeded the 900 s cap at 2048×2048.",
    ],
  },
  1: {
    vf: [
      { res: "512×512", seconds: 2.1, memory: 4.7 },
      { res: "768×768", seconds: 4.8, memory: 5.5 },
      { res: "1024×1024", seconds: 9.3, memory: 4.8, vfVersion: "0.0.22" },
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
  note: {
    summary: "At 1024×1024, Vesperforge uses 4.8 GiB and mflux uses 49.1 GiB.",
    details: [
      "The 64 GB M5 Pro ran Base at 30 steps (CFG 4, Euler), with 0.0 MiB host swap growth.",
      "Vesperforge is 1.06× to 1.25× faster than mflux across all five resolutions. mflux uses 5.1× to 10.2× as much unified memory.",
      "stable-diffusion.cpp uses flash attention and CPU VAE offloading. Its slower default Metal 3D VAE fallback took 221.8 s at 1024×1024. It exceeded the 900 s cap at 2048×2048.",
    ],
  },
  1: {
    vf: [
      { res: "512×512", seconds: 11.0, memory: 4.7 },
      { res: "768×768", seconds: 26.3, memory: 5.5 },
      { res: "1024×1024", seconds: 52.3, memory: 4.8, vfVersion: "0.0.22" },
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
  note: {
    summary: "On all four completed resolutions, Vesperforge uses 36.9% to 41.9% less memory than mflux.",
    details: [
      "The 64 GB M5 Pro ran at 50 steps (CFG 3, all 84 layers per step, with no skipped layers) and 0.0 MiB host swap growth.",
      "Vesperforge uses native BF16 block projections, an FP32 residual trunk, direct Diffusers compact VAE loading and staged unloading (15.8 to 23.3 GiB), running 9.7% to 12.3% faster than mflux.",
      "mflux runs unscaled BF16 and keeps the 9B text encoder resident (25.2 to 40.1 GiB). Both runtimes passed the 1200 s single-image cap at 2048×2048.",
    ],
  },
  1: {
    vf: [
      { res: "512×512", seconds: 51.4, memory: 15.9 },
      { res: "768×768", seconds: 120.3, memory: 15.8 },
      { res: "1024×1024", seconds: 230.6, memory: 15.9 },
      { res: "1536×1536", seconds: 656.6, memory: 23.3 },
    ],
    mflux: [
      { res: "512×512", seconds: 58.6, memory: 25.2 },
      { res: "768×768", seconds: 134.7, memory: 25.2 },
      { res: "1024×1024", seconds: 255.5, memory: 25.4 },
      { res: "1536×1536", seconds: 735.2, memory: 40.1 },
    ],
  },
};

// Checkpoints shared across machines. Use the recorded quantization when the run has no public
// repository on record. Runtime overrides identify series that use another checkpoint.
const MLX_4BIT = "4-bit MLX SafeTensors";
const QWEN4_GGUF = "ggml-org/Qwen4-35B-A3B-GGUF (Q4_K_M)";
const Q27_GGUF = "unsloth/Qwen3.8-27B-GGUF (Q4_0)";
const KREA2_8BIT = "Comfy-Org/Krea-2 Turbo (rotated 8-bit)";
const KREA2_BF16 = "Comfy-Org/Krea-2 Turbo (BF16)";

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
        checkpoint: MLX_4BIT,
        seriesCheckpoint: { vf_gguf: QWEN4_GGUF, llama: QWEN4_GGUF },
        name: "Qwen4-35B-A3B",
        kind: "Mixture of experts",
        inputs: "Text, images",
        weights: "SafeTensors, GGUF",
        context: "1M",
        contextNote: "1,040,000-token engineering sessions",
        seriesFormat: {
          vf: "SafeTensors",
          vf_gguf: "GGUF",
          omlx: "SafeTensors",
          omlx_spec: "SafeTensors",
          inferd: "SafeTensors",
          inferd_fast: "SafeTensors",
          llama: "GGUF",
        },
        seriesVersion: { vf: "0.0.14", vf_gguf: "0.0.29" },
        scaling: QWEN4_ULTRA_SCALING,
        runs: headlineRuns(QWEN4_ULTRA_SCALING, {
          1: { inferd_fast: { prefill: 2214.9, decode: 114.8, memory: 181.7, tg_active: null, e2e: 470.7, ttft_min: 469.6, ttft_max: 469.6 } },
          4: { inferd_fast: { timeout: 1800, memory: 183.4 } },
        }),
      },
      {
        id: "flash",
        checkpoint: MLX_4BIT,
        name: "Qwen3.8-Flash-Next",
        kind: "Mixture of experts",
        inputs: "Text, images",
        weights: "SafeTensors, GGUF",
        context: "1M",
        contextNote: "998,000-token engineering sessions",
        seriesVersion: { vf: "0.0.14" },
        scaling: FLASH_ULTRA_SCALING,
        runs: headlineRuns(FLASH_ULTRA_SCALING),
      },
      {
        id: "glm",
        checkpoint: MLX_4BIT,
        name: "GLM-5.3-Flash",
        kind: "Mixture of experts",
        inputs: "Text, images",
        weights: "SafeTensors, GGUF",
        context: "200K",
        contextNote: "8K to 200K engineering sessions",
        seriesVersion: { vf: "0.0.12" },
        scaling: GLM_ULTRA_SCALING,
        runs: headlineRuns(GLM_ULTRA_SCALING),
      },
      {
        id: "deepseek41",
        checkpoint: "iQ-MLX 3.0 bpw SafeTensors",
        name: "DeepSeek-V4.1-Flash",
        kind: "Mixture of experts",
        inputs: "Text",
        weights: "SafeTensors",
        context: "200K",
        contextNote: "8K to 200K engineering sessions",
        seriesVersion: { vf: "0.0.21" },
        scaling: DSV41_ULTRA_SCALING,
        runs: headlineRuns(DSV41_ULTRA_SCALING),
      },
      {
        id: "ling32",
        checkpoint: "inclusionAI/Ling-3.2-air (FP8)",
        name: "Ling-3.2-air",
        kind: "Mixture of experts",
        inputs: "Text",
        weights: "SafeTensors",
        context: "1M",
        contextNote: "8K to 1M engineering sessions",
        seriesVersion: { vf: "0.0.22" },
        scaling: LING32_ULTRA_SCALING,
        runs: headlineRuns(LING32_ULTRA_SCALING),
      },
      {
        id: "inkling2",
        checkpoint: "thinkingmachines/Inkling-2-Mini (NVFP4/MXFP8)",
        name: "Inkling-2-Mini",
        kind: "Looped mixture of experts",
        inputs: "Text",
        weights: "SafeTensors",
        context: "200K / 1M",
        contextNote: "8K to 1M engineering sessions",
        contextByStream: { 1: "1M", 4: "200K" },
        seriesVersion: { vf: "0.0.22" },
        scaling: INKLING2_ULTRA_SCALING,
        runs: headlineRuns(INKLING2_ULTRA_SCALING),
      },
      {
        id: "q27",
        checkpoint: MLX_4BIT,
        name: "Qwen3.8-27B",
        kind: "Dense",
        inputs: "Text, images",
        weights: "SafeTensors, GGUF",
        context: "200K",
        contextNote: "8K to 200K engineering sessions",
        seriesVersion: { vf: "0.0.8" },
        scaling: Q27_ULTRA_SCALING,
        runs: headlineRuns(Q27_ULTRA_SCALING, {
          1: {
            vllm: { prefill: 646.5, decode: 27.4, memory: 71.7, tg_active: 27.4, e2e: 314.6, ttft_min: 310.0, ttft_max: 310.0 },
            sglang: { prefill: 815.5, decode: 29.4, memory: 58.1, tg_active: 29.4, e2e: 250.1, ttft_min: 245.7, ttft_max: 245.7 },
          },
          4: {
            vllm: { prefill: 548.1, decode: 0.4, memory: 97.8, tg_active: 1.6, e2e: 1548.7, ttft_min: 397.5, ttft_max: 1543.5 },
            sglang: ABORTED,
          },
        }),
      },
      {
        id: "moss",
        checkpoint: "MOSS-Image-SFT SafeTensors",
        name: "MOSS-Image",
        kind: "Image generation",
        inputs: "Text to image",
        weights: "SafeTensors, LoRA",
        context: "1024 × 1024",
        contextNote: "512² to 2048², 50 steps (CFG 3, Euler)",
        image: true,
        seriesVersion: { vf: "0.0.24" },
        scaling: MOSS_ULTRA_SCALING,
        runs: {
          ...headlineRuns(MOSS_ULTRA_SCALING, {
            1: {
              comfy: { seconds: 90.1, memory: 33.0 },
            },
          }),
          4: {
            vf: { seconds: 64.2, memory: 23.3, vfVersion: "0.0.17" },
            comfy: { seconds: 90.2, memory: 34.8 },
          },
        },
      },
      {
        id: "krea2",
        checkpoint: KREA2_8BIT,
        seriesCheckpoint: {
          vf_bf16: KREA2_BF16,
          mflux: "Krea 2 Turbo (8-bit)",
          sdcpp: "Krea 2 Turbo (8-bit)",
          diffusers: KREA2_BF16,
        },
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
        seriesVersion: { vf: "0.0.22", vf_bf16: "0.0.22" },
        scaling: KREA2_ULTRA_SCALING,
        runs: headlineRuns(KREA2_ULTRA_SCALING, {
          1: {
            diffusers: { seconds: 29.5, memory: 28.5 },
          },
        }),
      },
      {
        id: "anima-turbo",
        checkpoint: "Anima Turbo SafeTensors",
        name: "Anima Turbo",
        kind: "Image generation",
        inputs: "Text to image",
        weights: "SafeTensors, LoRA",
        context: "1024 × 1024",
        contextNote: "512² to 2048², 10 steps (CFG 1)",
        image: true,
        seriesVersion: { vf: "0.0.22" },
        scaling: ANIMA_TURBO_ULTRA_SCALING,
        runs: headlineRuns(ANIMA_TURBO_ULTRA_SCALING),
      },
      {
        id: "anima-base",
        checkpoint: "Anima Base SafeTensors",
        name: "Anima Base",
        kind: "Image generation",
        inputs: "Text to image",
        weights: "SafeTensors, LoRA",
        context: "1024 × 1024",
        contextNote: "512² to 2048², 30 steps (CFG 4)",
        image: true,
        seriesVersion: { vf: "0.0.22" },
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
        checkpoint: MLX_4BIT,
        seriesCheckpoint: { vf_gguf: QWEN4_GGUF },
        name: "Qwen4-35B-A3B",
        kind: "Mixture of experts",
        inputs: "Text, images",
        context: "128K / 256K",
        contextNote: "8K to 256K sessions on 64 GB unified memory",
        contextByStream: { 1: "256K", 4: "128K" },
        seriesFormat: {
          vf: "SafeTensors",
          vf_gguf: "GGUF",
          omlx: "SafeTensors",
          omlx_spec: "SafeTensors",
        },
        seriesVersion: { vf: "0.0.3", vf_gguf: "0.0.8" },
        scaling: QWEN4_M5MAX_SCALING,
        runs: headlineRuns(QWEN4_M5MAX_SCALING),
      },
      {
        id: "q27",
        checkpoint: MLX_4BIT,
        name: "Qwen3.8-27B",
        kind: "Dense",
        inputs: "Text, images",
        context: "64K / 200K",
        contextNote: "8K to 200K sessions on 64 GB unified memory",
        contextByStream: { 1: "200K", 4: "64K" },
        seriesVersion: { vf: "0.0.3" },
        scaling: Q27_M5MAX_SCALING,
        runs: headlineRuns(Q27_M5MAX_SCALING),
      },
      {
        id: "moss",
        checkpoint: "MOSS-Image-SFT SafeTensors",
        name: "MOSS-Image",
        kind: "Image generation",
        inputs: "Text to image",
        context: "1024 × 1024",
        contextNote: "512² to 2048², 50 steps on 64 GB unified memory",
        image: true,
        seriesVersion: { vf: "0.0.21" },
        scaling: MOSS_M5MAX_SCALING,
        runs: headlineRuns(MOSS_M5MAX_SCALING),
      },
      {
        id: "krea2",
        checkpoint: KREA2_8BIT,
        seriesCheckpoint: {
          vf_bf16: KREA2_BF16,
          mflux: "Krea 2 Turbo (8-bit)",
          sdcpp: "Krea 2 Turbo (8-bit)",
        },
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
        seriesVersion: { vf: "0.0.19", vf_bf16: "0.0.19" },
        scaling: KREA2_M5MAX_SCALING,
        runs: headlineRuns(KREA2_M5MAX_SCALING),
      },
      {
        id: "anima-turbo",
        checkpoint: "Anima Turbo SafeTensors",
        name: "Anima Turbo",
        kind: "Image generation",
        inputs: "Text to image",
        context: "1024 × 1024",
        contextNote: "512² to 2048², 10 steps (CFG 1) on 64 GB unified memory",
        image: true,
        seriesVersion: { vf: "0.0.21" },
        scaling: ANIMA_TURBO_M5MAX_SCALING,
        runs: headlineRuns(ANIMA_TURBO_M5MAX_SCALING),
      },
      {
        id: "anima-base",
        checkpoint: "Anima Base SafeTensors",
        name: "Anima Base",
        kind: "Image generation",
        inputs: "Text to image",
        context: "1024 × 1024",
        contextNote: "512² to 2048², 30 steps (CFG 4) on 64 GB unified memory",
        image: true,
        seriesVersion: { vf: "0.0.21" },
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
        checkpoint: MLX_4BIT,
        seriesCheckpoint: { vf_gguf: QWEN4_GGUF, llama: QWEN4_GGUF },
        name: "Qwen4-35B-A3B",
        kind: "Mixture of experts",
        inputs: "Text, images",
        context: "128K / 256K",
        contextNote: "8K to 256K sessions on 64 GB unified memory",
        contextByStream: { 1: "256K", 4: "128K" },
        seriesFormat: {
          vf: "SafeTensors",
          vf_gguf: "GGUF",
          omlx: "SafeTensors",
          omlx_spec: "SafeTensors",
          llama: "GGUF",
        },
        seriesVersion: { vf: "0.0.24", vf_gguf: "0.0.24" },
        scaling: QWEN4_M5PRO_SCALING,
        runs: headlineRuns(QWEN4_M5PRO_SCALING),
      },
      {
        id: "q27",
        checkpoint: MLX_4BIT,
        seriesCheckpoint: { vf_gguf: Q27_GGUF, llama: Q27_GGUF },
        name: "Qwen3.8-27B",
        kind: "Dense",
        inputs: "Text, images",
        context: "64K / 200K",
        contextNote: "8K to 200K sessions on 64 GB unified memory",
        contextByStream: { 1: "200K", 4: "64K" },
        seriesFormat: {
          vf: "SafeTensors",
          vf_gguf: "GGUF",
          omlx: "SafeTensors",
          llama: "GGUF",
        },
        seriesVersion: { vf: "0.0.19", vf_gguf: "0.0.20" },
        scaling: Q27_M5PRO_SCALING,
        runs: headlineRuns(Q27_M5PRO_SCALING),
      },
      {
        id: "krea2",
        checkpoint: KREA2_8BIT,
        seriesCheckpoint: {
          vf_bf16: KREA2_BF16,
          mflux: "Krea 2 Turbo (8-bit)",
          sdcpp: "Krea 2 Turbo (BF16)",
        },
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
        seriesVersion: { vf: "0.0.21", vf_bf16: "0.0.21" },
        scaling: KREA2_M5PRO_SCALING,
        runs: headlineRuns(KREA2_M5PRO_SCALING),
      },
      {
        id: "anima-turbo",
        checkpoint: "Anima Turbo SafeTensors",
        name: "Anima Turbo",
        kind: "Image generation",
        inputs: "Text to image",
        context: "1024 × 1024",
        contextNote: "512² to 2048², 10 steps (CFG 1) on 64 GB unified memory",
        image: true,
        seriesVersion: { vf: "0.0.21" },
        scaling: ANIMA_TURBO_M5PRO_SCALING,
        runs: headlineRuns(ANIMA_TURBO_M5PRO_SCALING),
      },
      {
        id: "anima-base",
        checkpoint: "Anima Base SafeTensors",
        name: "Anima Base",
        kind: "Image generation",
        inputs: "Text to image",
        context: "1024 × 1024",
        contextNote: "512² to 2048², 30 steps (CFG 4) on 64 GB unified memory",
        image: true,
        seriesVersion: { vf: "0.0.21" },
        scaling: ANIMA_BASE_M5PRO_SCALING,
        runs: headlineRuns(ANIMA_BASE_M5PRO_SCALING),
      },
      {
        id: "moss",
        checkpoint: "MOSS-Image-SFT SafeTensors",
        name: "MOSS-Image",
        kind: "Image generation",
        inputs: "Text to image",
        context: "1024 × 1024",
        contextNote: "512² to 1536², 50 steps on 64 GB unified memory",
        image: true,
        seriesVersion: { vf: "0.0.24" },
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
    name: "ERNIE-5.5-Flash-Preview",
    stripNames: ["ERNIE-5.5-Flash-Preview"],
    kind: "Mixture of experts",
    inputs: "Text",
    weights: "SafeTensors",
    context: "200K to 1M tokens",
  },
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
