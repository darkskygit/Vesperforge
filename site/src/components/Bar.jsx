import { ahead, gain } from "../format.js";

export function Bar({ value, max, stopped = false }) {
  const width = value == null ? "0%" : `${Math.max(0.6, Math.min(100, (value / max) * 100)).toFixed(2)}%`;
  return (
    <svg className="bar" aria-hidden="true" focusable="false">
      <rect className="bar-track" width="100%" height="100%" />
      <rect className={stopped ? "bar-fill bar-stopped" : "bar-fill"} width={width} height="100%" />
    </svg>
  );
}

export function LeadTag({ value, rival, lowerWins }) {
  return <span className={ahead(value, rival, lowerWins) ? "lead-tag" : "lead-tag is-behind"}>{gain(value, rival, lowerWins)}</span>;
}
