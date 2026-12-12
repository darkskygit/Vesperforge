import schema from "../../benchmarks/schema.json" with { type: "json" };
import { streamWidths } from "../../benchmarks/view.mjs";
import { isFinished, pointCheckpoint } from "../src/scaling.js";

const PUBLIC_CHECKPOINT = new RegExp(schema.$defs.publicCheckpoint.pattern);
const JARGON = ["Sinkhorn", "seg_nax", "HC_BULK", "row_exact_qmv", "ULP", "KDA", "QSA", "GDN", "MLA", "F_NOCACHE", "NOCACHE", "MTP", "NAX", "Gumbel", "DiT", "SessionTransaction", "cohort", "QMV", "PLE", "minijinja", "oQ4e", "oQ4", "int8_convrot", "u32"];

function projectedCheckpoints(machines) {
  const checkpoints = new Set();
  const add = (label) => {
    if (label && PUBLIC_CHECKPOINT.test(label)) checkpoints.add(label);
  };
  for (const { models } of machines) {
    for (const model of models) {
      for (const width of streamWidths) {
        for (const [id, point] of Object.entries(model.runs[width] ?? {})) {
          add(pointCheckpoint(model, id, point));
        }
        for (const [id, points] of Object.entries(model.scaling?.[width] ?? {})) {
          for (const point of points.filter(isFinished)) add(pointCheckpoint(model, id, point));
        }
      }
    }
  }
  return checkpoints;
}

export function pageJargon(index, machines) {
  const checkpoints = projectedCheckpoints(machines);
  // Checkpoint labels render as complete text items. Keep surrounding copy in the scan.
  const text = index
    .replace(/<head>[\s\S]*?<\/head>/, " ")
    .replace(/<(script|svg)\b[\s\S]*?<\/\1>/g, " ")
    .split(/<[^>]+>/g)
    .map((item) => checkpoints.has(item.trim()) ? " " : item)
    .join(" ");
  return JARGON.filter((term) => new RegExp(`(^|[^\\w-])${term}([^\\w-]|$)`).test(text));
}
