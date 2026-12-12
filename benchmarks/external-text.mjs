import { createHash } from "node:crypto";

function sortedJson(value) {
  return JSON.stringify(value, (_, item) => {
    if (item === null || typeof item !== "object" || Array.isArray(item)) return item;
    return Object.fromEntries(Object.keys(item).sort().map((key) => [key, item[key]]));
  });
}

export function externalTextCell(receipt, [min, max], capGiB, path) {
  const { streams, engineVersion, checkpoint, evidence } = receipt;
  const { activeDecodeNs, benchGuardOk, lanes, peakBytes, swapDeltaMib, wallNs } = evidence;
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
  if (lanes.length !== streams) throw new Error(path + " must contain " + streams + " lanes");
  if (Math.min(...lanes.map(({ admittedNs }) => admittedNs)) !== 0) {
    throw new Error(path + " must set the earliest admission to zero");
  }

  let tokens = 0;
  for (const [index, { admittedNs, firstNs, lastNs, inputTokens }] of lanes.entries()) {
    if (!(admittedNs < firstNs && firstNs < lastNs && lastNs <= wallNs)) {
      throw new Error(path + ".lanes[" + index + "] has invalid timing");
    }
    if (inputTokens < min || inputTokens > max) {
      throw new Error(path + ".lanes[" + index + "] must contain " + min + " to " + max + " prompt tokens");
    }
    tokens += inputTokens;
  }

  const byFirst = lanes.toSorted((a, b) => a.firstNs - b.firstNs);
  const earliestFirst = byFirst[0].firstNs;
  if (lanes.some(({ admittedNs }) => admittedNs >= earliestFirst)) {
    throw new Error(path + " must admit every lane before the first token");
  }
  let decodeNs = 0;
  let last = 0;
  for (const { firstNs, lastNs } of byFirst) {
    decodeNs += Math.max(0, lastNs - Math.max(firstNs, last));
    last = Math.max(last, lastNs);
  }
  if (activeDecodeNs !== undefined && activeDecodeNs > decodeNs) {
    throw new Error(path + " has active decode time above the interval union");
  }
  const first = byFirst.at(-1).firstNs;
  const generated = 127 * streams;
  return {
    status: "ok", engineVersion, checkpoint,
    metrics: {
      prefill: tokens * 1e9 / first,
      decode: generated * 1e9 / decodeNs,
      memory,
      tg_active: activeDecodeNs === undefined ? null : generated * 1e9 / activeDecodeNs,
      ttft_min: earliestFirst / 1e9,
      ttft_max: first / 1e9,
      e2e: last / 1e9,
    },
    provenance,
  };
}
