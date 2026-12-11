import { abortGiB, engines, hero, machine, models } from "./index.js";
import { MARK, OG_THEME } from "../brand.js";
import { gain, num } from "../format.js";

/**
 * The figures the link preview (public/og.png, scripts/render-og.mjs) prints, from the same data as
 * the hero. `key` is stamped into the PNG; scripts/check.mjs fails when the data moves past it.
 */
export function ogReadouts() {
  const m = models.find((model) => model.id === hero.model);
  const one = m.runs[1];
  const four = m.runs[4];
  const batchRatios = models
    .filter((x) => !x.image && x.runs[4]?.omlx && !x.runs[4].omlx.aborted)
    .map((x) => ({ model: x, ratio: x.runs[4].vf.decode / x.runs[4].omlx.decode }))
    .sort((a, b) => a.ratio - b.ratio);
  const maxBatch = batchRatios[batchRatios.length - 1];
  const minBatch = batchRatios[0];
  const readouts = {
    model: m.name,
    context: m.context,
    prefill: Math.round(one.vf.prefill).toLocaleString("en-US"),
    decode: num(one.vf.decode),
    lead: `${gain(one.vf.decode, one.omlx.decode)} vs ${engines.omlx.name}`,
    fourDecode: num(four.vf.decode),
    maxSpeedup: `${num(maxBatch.ratio)}×`,
    speedupNote: `${num(minBatch.ratio)}× GLM, ${num(maxBatch.ratio)}× Qwen at ${maxBatch.model.context}`,
    fourNote: four.omlx?.aborted ? `${engines.omlx.name} stopped at ${abortGiB} GiB` : `${engines.omlx.name} ${num(four.omlx.decode)}`,
    memory: num(one.vf.memory),
    machine: `${machine.name}, ${machine.chip}, ${machine.memoryGiB} GB`,
    chip: machine.chip.replace(/^Apple /, ""),
    box: `${machine.name}, ${machine.memoryGiB} GB`,
  };
  return { ...readouts, key: `mark=${MARK};og=${OG_THEME};${Object.entries(readouts).map(([k, v]) => `${k}=${v}`).join(";")}` };
}
