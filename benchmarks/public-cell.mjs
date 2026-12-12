export function preparePublicCell(cell) {
  const { provenance, ...result } = cell;
  if (cell.status === "ok" && cell.checkpoint === undefined && provenance?.source === "measured") {
    result.checkpoint = null;
  }
  return result;
}
