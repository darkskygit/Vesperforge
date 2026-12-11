/** 128.8, 5,361.4: one decimal, grouped thousands. */
export const num = (n) => n.toLocaleString("en-US", { minimumFractionDigits: 1, maximumFractionDigits: 1 });

export const MINUS = "−";

/**
 * `self` against `other` as a signed change: "+42%", "2.9×" past double, "−34%" for less. With
 * `lowerWins` (memory, seconds) less is the lead, so it never turns into a multiple.
 */
export function gain(self, other, lowerWins) {
  const r = self / other;
  if (!lowerWins && r >= 2) return `${num(r)}×`;
  const p = Math.round(Math.abs(r - 1) * 100);
  return r >= 1 ? `+${p}%` : `${MINUS}${p}%`;
}

/** Whether `self` leads `other` (ties lead): the lead tag is drawn in the accent only then. */
export const ahead = (self, other, lowerWins) => (lowerWins ? self <= other : self >= other);
