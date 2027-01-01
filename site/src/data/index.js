import catalog from "../../../benchmarks/catalog.json" with { type: "json" };
import { projectBenchmarkView } from "../../../benchmarks/view.mjs";
import m5_ultra_qwen4 from "../../../benchmarks/results/m5-ultra/qwen4.json" with { type: "json" };
import m5_ultra_flash from "../../../benchmarks/results/m5-ultra/flash.json" with { type: "json" };
import m5_ultra_glm from "../../../benchmarks/results/m5-ultra/glm.json" with { type: "json" };
import m5_ultra_deepseek41 from "../../../benchmarks/results/m5-ultra/deepseek41.json" with { type: "json" };
import m5_ultra_ling32 from "../../../benchmarks/results/m5-ultra/ling32.json" with { type: "json" };
import m5_ultra_inkling2 from "../../../benchmarks/results/m5-ultra/inkling2.json" with { type: "json" };
import m5_ultra_q27 from "../../../benchmarks/results/m5-ultra/q27.json" with { type: "json" };
import m5_ultra_moss from "../../../benchmarks/results/m5-ultra/moss.json" with { type: "json" };
import m5_ultra_krea2 from "../../../benchmarks/results/m5-ultra/krea2.json" with { type: "json" };
import m5_ultra_anima_turbo from "../../../benchmarks/results/m5-ultra/anima-turbo.json" with { type: "json" };
import m5_ultra_anima_base from "../../../benchmarks/results/m5-ultra/anima-base.json" with { type: "json" };
import m5_max_qwen4 from "../../../benchmarks/results/m5-max/qwen4.json" with { type: "json" };
import m5_max_q27 from "../../../benchmarks/results/m5-max/q27.json" with { type: "json" };
import m5_max_moss from "../../../benchmarks/results/m5-max/moss.json" with { type: "json" };
import m5_max_krea2 from "../../../benchmarks/results/m5-max/krea2.json" with { type: "json" };
import m5_max_anima_turbo from "../../../benchmarks/results/m5-max/anima-turbo.json" with { type: "json" };
import m5_max_anima_base from "../../../benchmarks/results/m5-max/anima-base.json" with { type: "json" };
import m5_pro_qwen4 from "../../../benchmarks/results/m5-pro/qwen4.json" with { type: "json" };
import m5_pro_q27 from "../../../benchmarks/results/m5-pro/q27.json" with { type: "json" };
import m5_pro_krea2 from "../../../benchmarks/results/m5-pro/krea2.json" with { type: "json" };
import m5_pro_anima_turbo from "../../../benchmarks/results/m5-pro/anima-turbo.json" with { type: "json" };
import m5_pro_anima_base from "../../../benchmarks/results/m5-pro/anima-base.json" with { type: "json" };
import m5_pro_moss from "../../../benchmarks/results/m5-pro/moss.json" with { type: "json" };
import m5_pro_minimax_h3_image from "../../../benchmarks/results/m5-pro/minimax-h3-image.json" with { type: "json" };
import m6_q27 from "../../../benchmarks/results/m6/q27.json" with { type: "json" };
import m6_krea2 from "../../../benchmarks/results/m6/krea2.json" with { type: "json" };
import m6_anima_turbo from "../../../benchmarks/results/m6/anima-turbo.json" with { type: "json" };
import m6_anima_base from "../../../benchmarks/results/m6/anima-base.json" with { type: "json" };
import m6_moss from "../../../benchmarks/results/m6/moss.json" with { type: "json" };

const results = new Map([
  ["m5-ultra/qwen4", m5_ultra_qwen4],
  ["m5-ultra/flash", m5_ultra_flash],
  ["m5-ultra/glm", m5_ultra_glm],
  ["m5-ultra/deepseek41", m5_ultra_deepseek41],
  ["m5-ultra/ling32", m5_ultra_ling32],
  ["m5-ultra/inkling2", m5_ultra_inkling2],
  ["m5-ultra/q27", m5_ultra_q27],
  ["m5-ultra/moss", m5_ultra_moss],
  ["m5-ultra/krea2", m5_ultra_krea2],
  ["m5-ultra/anima-turbo", m5_ultra_anima_turbo],
  ["m5-ultra/anima-base", m5_ultra_anima_base],
  ["m5-max/qwen4", m5_max_qwen4],
  ["m5-max/q27", m5_max_q27],
  ["m5-max/moss", m5_max_moss],
  ["m5-max/krea2", m5_max_krea2],
  ["m5-max/anima-turbo", m5_max_anima_turbo],
  ["m5-max/anima-base", m5_max_anima_base],
  ["m5-pro/qwen4", m5_pro_qwen4],
  ["m5-pro/q27", m5_pro_q27],
  ["m5-pro/krea2", m5_pro_krea2],
  ["m5-pro/anima-turbo", m5_pro_anima_turbo],
  ["m5-pro/anima-base", m5_pro_anima_base],
  ["m5-pro/moss", m5_pro_moss],
  ["m5-pro/minimax-h3-image", m5_pro_minimax_h3_image],
  ["m6/q27", m6_q27],
  ["m6/krea2", m6_krea2],
  ["m6/anima-turbo", m6_anima_turbo],
  ["m6/anima-base", m6_anima_base],
  ["m6/moss", m6_moss],
]);

export const { abortGiB, catalogExtras, engines, hero, machine, machines, models, ogReadouts } =
  projectBenchmarkView({ catalog, results });
export { headlineRuns } from "../../../benchmarks/view.mjs";
