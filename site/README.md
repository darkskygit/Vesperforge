# vesperforge.dev

Rspack prerenders the Vesperforge landing page and the 404 page at build time. The Cloudflare
Worker serves both from `dist/`. React hydrates the landing page from a hashed script, and the 404
page loads only the prepaint theme script. The site builds independently of the Rust workspace.

```sh
npm ci
npm run dev             # watch and serve through the Worker on :5173
npm run build           # prerender HTML and extract hashed assets to dist/
npm test                # after a build: the Worker's headers, the rendered numbers, no inline styles
npm run check           # after a build: the static gates (scripts/check.mjs)
npm run og              # redraw public/og.png, apple-touch-icon.png, favicon.svg (needs Chrome)
npm run serve -- 8788   # dist/ through the Worker, with its real headers and CSP
npm run preview         # build and start wrangler dev
npm run deploy          # build, test, check, then wrangler deploy
```

The dev server rebuilds the static pages on source changes. Refresh the browser to load a new build.

## Numbers

The site reads the canonical [benchmark data](../benchmarks/) through `src/data/index.js`.
The site and link preview share the benchmark view. The browser build omits receipt evidence.
The build renders the hero readout, the memory map,
all benchmark panels and the full table so the page paints complete without script.
The leads (`+42%`, `2.9×`) are computed from the values. To change them, ingest
the measurements and rebuild.

A `machines` array holds each hardware profile in the catalog with its own unified memory ceiling,
safety guard and model list. The benchmark panel switches between machines
and models without script layout shift, and the expandable full table renders every machine in its
own `<tbody>`.

A model with `scaling` gets interactive multi-runtime charts instead of bars (`src/scaling.js`):

- Text models plot context lengths. Their `stops` hold
  `{ ctx, prefill, decode, memory, tg_active?, e2e?, ttft_min?, ttft_max? }`,
  `{ ctx, aborted: true, memory? }`, `{ ctx, stalled: true, memory }` or `null`.
- Image models (`image: true`) plot output resolutions. Their `stops` hold `{ res, seconds, memory }`,
  `{ res, aborted: true, memory? }` or `null`.

Models with multiple formats or precisions (such as SafeTensors and GGUF) share one panel via
`self` engine variants (`vf_gguf`) and `seriesFormat` labels. Set `checkpoint` to the recorded
public repository or the measured weight format and use `seriesCheckpoint` for runtime overrides.

For a successful cell with a recorded public checkpoint, the view supplies `point.checkpoint`.
The site uses that label for the cell, then falls back to the series label and the model label.
A newly measured Vesperforge result without a checkpoint shows `Source not recorded` in place of a
repository fallback. Format labels and the labels on older results keep their existing meaning.

When another text runtime recorded the model label as its checkpoint, the site uses the comparison
series' format if there is no recorded checkpoint or series label for that result.
The table shares a label when all successful rows in the group use it. Failed rows carry no checkpoint.

The panel heading groups stable labels by visible Vesperforge series, or by successful Vesperforge
runs on bar panels. For a series with mixed sources, the chart readout names the checkpoint at the
selected point. Run notes lists adjacent stop ranges by series and stream count. Older results keep
their existing format labels.

Each model stamps its measured Vesperforge release via `seriesVersion` with optional per-point
`vfVersion` overrides for mixed-version cells. The chart legend spans finished points in the
displayed curves. The release range in the heading covers both chart and table results.

When a comparison runtime records a public checkpoint for a text series, the table shows each row's
recorded `runtimeVersion` when available, including stopped runs. Run notes groups successful chart
points by runtime, stream count, and adjacent stops that share the same version and checkpoint label.

Charts draw one metric at a time
(union generation, steady decode, prefill, batch E2E, TTFT and peak memory for text, or time per
image and peak memory with a `Lower is better` direction indicator for images), one stream beside
four (or a single centered chart when only `1` is present), faint dotted connectors across unmeasured
spans, and explicit `×` stop markers where a runtime halted.

Each panel opens at `defaultAt(scaling)` (the configured
`defaultStop` when finished, or the last stop measured across available streams), and `runs` pulls
each stream's headline row from that stop (falling back to the last measured stop when a format
stops earlier). The chart and table views do not hardcode model names or stop counts. When you add
a new machine or model file under `benchmarks/results/`, add its static import and `results` map
entry in `src/data/index.js` before rebuilding (`scripts/check.mjs` verifies that the static
imports match every JSON file in `benchmarks/results/`).

A chart caption uses `note.summary` for its takeaway and `note.details`
for the optional list under Run notes. Every metric and stop is in the built page. React switches `data-show`,
`aria-checked`, `hidden` and `.is-at` and updates the readouts.

## Design

- Colors are OKLCH tokens in `src/tokens.css`, dark by default with a light theme.
  `public/theme.js` applies the saved choice before paint. `src/site.css` holds no color values.
- Newsreader for display, Geist for reading, Geist Mono for numbers, labels and code. Use
  weights 400 and 500 only.
- Nothing animates on first paint. Transitions start after `data-ready` and respect
  `prefers-reduced-motion`.

## Mark and link preview

The mark is one filled path on a 32 × 32 grid in `src/brand.js`, drawn in `currentColor`. Three
candidates live there (`a` press-brake V-die, `b` Vesper horizon, `c` interlocked VF). `MARK` picks
the one the header and footer render at build time (`src/components/Brand.jsx`).

`npm run og` draws `public/og.png` (1200 × 630, `og:image` and `twitter:image`),
`public/apple-touch-icon.png` (180 × 180) and `public/favicon.svg` from that mark, the tokens and
the site's fonts, with the hero figures from the benchmark view.

The mark, the name, a short
line and one plate of three figures sit in a single block under 600 px wide in the middle, so chat
apps that crop the preview to a centered square (often shown at 108 px) keep all of it, and the
ground is never near-black, so the card keeps its edge on dark chat themes. `OG_THEME` in
`src/brand.js` picks the layout (`x` anodized silver, `y` white spec card on silver, `z` cobalt).

`npm run og -- --og-theme=z --out=shots/z` or `npm run og -- --mark=b --out=shots/b` draws a
candidate elsewhere. og.png carries the figures it was drawn from. `npm run check` fails when
the benchmark figures, `MARK` or `OG_THEME` change without a redraw.

## Worker

`worker/index.js` sends `www.` to the apex, answers `/healthz` with a plain-text `ok`, and adds
security and cache headers, including a CSP with `style-src 'self'`: no `style=` attributes and no
inline scripts in the pages (bars are SVG rects sized by attribute). Misses get `404.html` with a
404 status (`wrangler.jsonc`, `not_found_handling`). `wrangler deploy` attaches `vesperforge.dev`
and `www.vesperforge.dev` as custom domains.

## Static gates

`scripts/check.mjs` fails on any of these:

- a `style=` attribute, `<style>` or inline script in `dist`
- a middle dot joining text
- a link or load to anywhere but the repository and the site
- a `$` prompt or markup inside a copied `<code>`
- build-from-source instructions or implementation jargon in the page copy
- local paths, addresses or receipt evidence in shipped files
- a color literal outside `src/tokens.css`
- a font weight other than 400 or 500
- an animation or a transition outside the reduced-motion gate
- a CSP, `/healthz`, redirect, `wrangler.jsonc` or 404 that differs from the above
- a missing or stale `og:image`, `twitter:image`, touch icon or favicon
- a `benchmarks/results/` JSON file missing from or extra in `src/data/index.js`
