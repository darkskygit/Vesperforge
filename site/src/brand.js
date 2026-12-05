// The Vesperforge mark: one filled path on a 32 × 32 grid, drawn in currentColor (the page sets
// fill: var(--ink)), so it follows the theme. Three candidates; `MARK` picks the one the site ships.
// Changing `MARK` changes the header and footer (src/render.js) and, after `npm run og`, the
// favicon, the touch icon and the link preview image in public/.

export const MARKS = {
  // A: a press-brake punch above its split V-die. The punch is the V; the gap between punch and
  // die is a constant 3 units, parallel on both sides (slope 2:3).
  a: { name: "Press-brake V-die", d: "M4 5h24L16 23ZM3 16h5l8 12H7ZM29 16h-5l-8 12h9Z" },
  // B: Vesper, the evening star at the horizon: a disc sliced by a 2-unit horizon and the two
  // halves set 4 units apart, like a billet sheared and slid.
  b: { name: "Vesper horizon", d: "M3 15a11 11 0 0 1 22 0ZM7 17h22a11 11 0 0 1-22 0Z" },
  // C: two forgings of equal 5-unit width, the V's left arm and an F whose stem is the V's right
  // arm, both at 1:4, parted by 2 units at the base.
  c: { name: "Interlocked VF", d: "M2 6h5l5 20H7ZM14 26l5-20h11v4.5h-7.1l-.75 3H27V18h-5.95l-2.05 8Z" },
};

/** The mark the site ships. */
export const MARK = "a";

/**
 * The link preview layout public/og.png ships (scripts/render-og.mjs): "x" anodized silver
 * monolith, "y" white spec card on silver, "z" cobalt blueprint.
 */
export const OG_THEMES = { x: "Anodized silver monolith", y: "Spec card on silver", z: "Cobalt blueprint" };
export const OG_THEME = "x";

export const markPath = (id = MARK) => {
  const m = MARKS[id];
  if (!m) throw new Error(`no mark "${id}" (one of ${Object.keys(MARKS).join(", ")})`);
  return m.d;
};

/** The header (22 px) and footer (16 px) mark. */
export const brandMark = (cls = "brand-mark", id = MARK) =>
  `<svg viewBox="0 0 32 32" class="${cls}" aria-hidden="true"><path d="${markPath(id)}" /></svg>`;

/** The favicon: the mark in the page's ink on a graphite tile, legible on light and dark tab bars. */
export const faviconSvg = (id = MARK) => `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 32 32">
  <rect width="32" height="32" rx="8" fill="#16181b" />
  <g transform="translate(4 4) scale(0.75)"><path fill="#f6f7f9" d="${markPath(id)}" /></g>
</svg>
`;
