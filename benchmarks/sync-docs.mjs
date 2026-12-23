import { readFileSync } from "node:fs";
import { join } from "node:path";
import { defaultRepoRoot, formatNumber, isMain, loadBenchmarkStore, selectHeadline, streamWidths } from "./project.mjs";
import { replaceFiles, withRepositoryLock } from "./storage.mjs";

function readmeHero({ catalog, results }) {
  const [machine] = catalog.machines;
  const panel = machine.panels.find(({ id }) => id === catalog.hero.model);
  const headlines = selectHeadline(panel, results.get(machine.id + "/" + panel.id), catalog.engines);
  const runs = streamWidths.map((width) => ({ width, ...headlines[width].vf }));
  const [{ stop }] = runs;
  if (runs.some((run) => run.stop !== stop)) throw new Error("README hero rows need the same context length");
  return [
    panel.name + " on a " + machine.memoryGiB + " GB " + machine.name + " with " + machine.chip + ", at " + stop + " tokens of context per session:",
    "",
    "| Sessions | Prefill | Decode | Peak memory |",
    "| --: | --: | --: | --: |",
    ...runs.map(({ width, cell: { metrics } }) => "| " + [
      width,
      formatNumber(metrics.prefill) + " tok/s",
      formatNumber(metrics.decode) + " tok/s",
      formatNumber(metrics.memory) + " GiB",
    ].join(" | ") + " |"),
  ];
}

function replaceHero(content, block) {
  const lines = content.split("\n");
  const anchors = lines.flatMap((line, index) => /<!--\s*\/?benchmarks:/.test(line) ? [index] : []);
  const [start, end] = anchors;
  if (anchors.length !== 2 || lines[start] !== "<!-- benchmarks:hero -->" || lines[end] !== "<!-- /benchmarks:hero -->") {
    throw new Error("README.md is missing paired benchmarks:hero anchors or has unexpected ones");
  }
  lines.splice(start + 1, end - start - 1, ...block);
  return lines.join("\n");
}

export function planDocs(root = defaultRepoRoot, store = loadBenchmarkStore(root)) {
  const file = join(root, "README.md");
  const content = readFileSync(file, "utf8");
  const generated = replaceHero(content, readmeHero(store));
  return content === generated ? [] : [[file, generated]];
}

export function checkDocs(root, store) {
  if (planDocs(root, store).length) throw new Error("Generated benchmark summary differs in README.md");
}

if (isMain(import.meta.url)) {
  try {
    const args = process.argv.slice(2);
    if (!args.length) {
      await withRepositoryLock(defaultRepoRoot, () => replaceFiles(planDocs()));
    } else if (args.length === 1 && args[0] === "--check") {
      checkDocs(defaultRepoRoot);
    } else {
      throw new Error("Usage: node benchmarks/sync-docs.mjs [--check]");
    }
  } catch (error) {
    process.exitCode = 1;
    console.error(error.message);
  }
}
