# vesperforge.dev

The Vesperforge landing page: static HTML built by Vite, served by a Cloudflare Worker. It lives
apart from the Rust workspace and shares nothing with it.

```sh
npm ci
npm run dev             # Vite on :5173
npm run build           # dist/
npm test                # after a build: the Worker's headers, the rendered numbers, no inline styles
npm run check           # after a build: the static gates (scripts/check.mjs)
npm run serve -- 8788   # dist/ through the Worker, with its real headers and CSP
npm run deploy          # build, test, check, then wrangler deploy
```

## Numbers

Every figure on the page is in `src/data/benchmarks.js`. `src/render.js` turns it into the hero
readout, the memory map, the benchmark panels and the full table at build time (`vite.config.js`
replaces each `<!-- render:name -->` in `index.html`), so the page paints complete without script.
The leads (`+42%`, `2.9×`) are computed from the values; change a value and rebuild.

## Design

- Colors are OKLCH tokens in `src/tokens.css`, dark by default with a light theme;
  `public/theme.js` applies the saved choice before paint. `src/site.css` holds no color values.
- Newsreader for display, Geist for reading, Geist Mono for numbers, labels and code; weights
  400 and 500 only.
- Nothing animates on first paint. Transitions start after `data-ready` and respect
  `prefers-reduced-motion`.

## Worker

`worker/index.js` sends `www.` to the apex, answers `/healthz` with a plain-text `ok`, and adds
security and cache headers, including a CSP with `style-src 'self'`: no `style=` attributes and no
inline scripts in the pages (bars are SVG rects sized by attribute). Misses get `404.html` with a
404 status (`wrangler.jsonc`, `not_found_handling`). `wrangler deploy` attaches `vesperforge.dev`
and `www.vesperforge.dev` as custom domains.

## Static gates

`scripts/check.mjs` fails on: a `style=` attribute, `<style>` or inline script in `dist`; a middle
dot joining text; a link or load to anywhere but the repository and the site; a `$` prompt inside a
copied `<code>`; implementation jargon in the page copy; a color literal outside `src/tokens.css`;
a font weight other than 400 or 500; an animation, or a transition outside the reduced-motion gate;
and a CSP, `/healthz`, redirect or 404 that differs from the above.
