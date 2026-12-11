import { existsSync, readFileSync, realpathSync } from "node:fs";
import { join } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

import { projectBenchmarkView } from "./view.mjs";

export * from "./view.mjs";

export const defaultRepoRoot = fileURLToPath(new URL("..", import.meta.url));
export const readJson = (file) => JSON.parse(readFileSync(file, "utf8"));
const idPattern = /^[a-z][a-z0-9]*(?:[-_][a-z0-9]+)*$/;
export function resultFile(root, machine, model) {
  if (!idPattern.test(machine) || !idPattern.test(model)) throw new Error("Invalid benchmark result identity");
  return join(root, "benchmarks", "results", machine, model + ".json");
}
export function isMain(url) {
  const entry = process.argv[1];
  return entry !== undefined && existsSync(entry) && url === pathToFileURL(realpathSync(entry)).href;
}
export function loadBenchmarkStore(repoRoot = defaultRepoRoot, catalog = readJson(join(repoRoot, "benchmarks", "catalog.json"))) {
  const results = new Map();
  for (const machine of catalog.machines) {
    for (const panel of machine.panels) {
      results.set(machine.id + "/" + panel.id, readJson(resultFile(repoRoot, machine.id, panel.id)));
    }
  }
  return { catalog, results };
}

export function loadBenchmarkView(repoRoot = defaultRepoRoot) {
  return projectBenchmarkView(loadBenchmarkStore(repoRoot));
}
