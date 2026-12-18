import { createHash } from "node:crypto";

function sortedJson(value) {
  return JSON.stringify(value, (_, item) => {
    if (item === null || typeof item !== "object" || Array.isArray(item)) return item;
    return Object.fromEntries(Object.keys(item).sort().map((key) => [key, item[key]]));
  });
}

export function externalImageCell(receipt, capGiB, path) {
  const { engineVersion, checkpoint, evidence } = receipt;
  const { benchGuardOk, generationNs, peakBytes, swapDeltaMib, wallNs } = evidence;
  const memory = peakBytes / 2 ** 30;
  const provenance = {
    source: "external",
    cellDigest: createHash("sha256").update(sortedJson(receipt)).digest("hex"),
    ...evidence,
  };
  if (!benchGuardOk) {
    if (swapDeltaMib > 0) return { status: "aborted", engineVersion, checkpoint, abortReason: "swap_guard", memory, provenance };
    if (memory > capGiB) return { status: "aborted", engineVersion, checkpoint, abortReason: "memory_guard", memory, provenance };
    throw new Error(path + " has no memory or swap guard violation");
  }
  if (memory > capGiB) throw new Error(path + " exceeds the host memory guard");
  if (generationNs > wallNs) throw new Error(path + " has generation time above wall time");
  return {
    status: "ok",
    engineVersion,
    checkpoint,
    metrics: {
      seconds: generationNs / 1e9,
      memory,
    },
    provenance,
  };
}
