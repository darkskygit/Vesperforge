// Every number on the page lives here. The hero readout, the memory map, the benchmark panels and
// the full table are all rendered from this file at build time (src/render.js), so a figure is
// changed once, in one place. Values are as measured; the page computes the ratios.

/** The machine every row was measured on. */
export const machine = {
  name: "Mac Studio",
  chip: "Apple M5 Ultra",
  memoryGiB: 256,
};

/** Runtimes compared, in the order they are drawn. `self` is this project. */
export const engines = {
  vf: { name: "Vesperforge", self: true },
  omlx: { name: "oMLX", version: "0.8.5 at 1M, 0.8.4 at 200K" },
  vllm: { name: "vllm-metal", version: "0.34.0" },
  sglang: { name: "SGLang-MLX" },
  comfy: { name: "ComfyUI", version: "warm runs" },
};

/** The memory at which the other runtimes stopped on this machine. */
export const abortGiB = 218;

/**
 * One measurement: a number, or `{ aborted: true }` when the run exceeded `abortGiB` and was
 * stopped. `null` means the runtime does not run that model.
 * Rows: `prefill` and `decode` in tok/s (or `seconds` per image), `memory` in GiB (peak process
 * footprint). `streams` is the number of concurrent sessions.
 */
const ABORTED = { aborted: true };

export const models = [
  {
    id: "qwen4",
    name: "Qwen4-35B-A3B",
    kind: "Mixture of experts",
    inputs: "Text, images",
    weights: "MLX affine 2 to 8-bit (g32/64/128, mixed) or BF16",
    context: "1M",
    contextNote: "1,040,000-token engineering sessions",
    runs: {
      1: {
        vf: { prefill: 5363.7, decode: 136.2, memory: 64.0 },
        omlx: { prefill: 5325.7, decode: 90.6, memory: 96.5 },
      },
      4: {
        vf: { prefill: 4836.2, decode: 249.6, memory: 131.6 },
        omlx: ABORTED,
      },
    },
  },
  {
    id: "flash",
    name: "Qwen3.8-Flash-Next",
    kind: "Mixture of experts",
    inputs: "Text, images",
    weights: "MLX affine 2 to 8-bit (g32/64/128, mixed) or BF16",
    context: "1M",
    contextNote: "998,000-token engineering sessions",
    runs: {
      1: {
        vf: { prefill: 3431.4, decode: 95.7, memory: 133.7 },
        omlx: { prefill: 3408.0, decode: 65.4, memory: 163.5 },
      },
      4: {
        vf: { prefill: 3229.5, decode: 158.2, memory: 180.4 },
        omlx: ABORTED,
      },
    },
  },
  {
    id: "glm",
    name: "GLM-5.3-Flash",
    kind: "Mixture of experts",
    inputs: "Text, images",
    weights: "MLX affine 2 to 8-bit (g32/64/128, sharded)",
    context: "200K",
    contextNote: "200K-token engineering sessions",
    runs: {
      1: {
        vf: { prefill: 1876.9, decode: 64.2, memory: 178.3 },
        omlx: { prefill: 1936.5, decode: 55.2, memory: 180.1 },
      },
      4: {
        vf: { prefill: 1904.1, decode: 80.3, memory: 185.6 },
        omlx: { prefill: 1949.7, decode: 23.7, memory: 193.1 },
      },
    },
  },
  {
    id: "q27",
    name: "Qwen3.8-27B",
    kind: "Dense",
    inputs: "Text, images",
    weights: "MLX affine 2 to 8-bit (g32/64/128) or BF16",
    context: "200K",
    contextNote: "200K-token engineering sessions",
    runs: {
      1: {
        vf: { prefill: 868.8, decode: 36.6, memory: 30.4 },
        omlx: { prefill: 862.0, decode: 26.6, memory: 34.0 },
        vllm: { prefill: 646.5, decode: 27.4, memory: 71.7 },
        sglang: { prefill: 815.5, decode: 29.4, memory: 58.1 },
      },
      4: {
        vf: { prefill: 834.7, decode: 39.9, memory: 75.3 },
        omlx: { prefill: 833.1, decode: 5.2, memory: 105.6 },
        vllm: { prefill: 548.1, decode: 0.4, memory: 97.8 },
        sglang: ABORTED,
      },
    },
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
        vf: { seconds: 83.7, memory: 32.6 },
        comfy: { seconds: 90.1, memory: 33.0 },
      },
      4: {
        vf: { seconds: 83.9, memory: 32.6 },
        comfy: { seconds: 90.2, memory: 34.8 },
      },
    },
  },
];

/** Upscalers: no benchmark rows, listed with the models. */
export const upscalers = {
  name: "Real-ESRGAN, Real-CUGAN",
  kind: "Super-resolution",
  inputs: "Image to image",
  weights: "F32, F16 or BF16 (.safetensors, .pth)",
  context: "2×, 3×, 4×",
};

/** The figure the hero leads with. */
export const hero = { model: "qwen4", streams: 1 };
