import { defineConfig } from "vite";
import { blocks } from "./src/render.js";

// Two static pages, no framework: the landing page and the Worker's 404 page (wrangler.jsonc).
// `<!-- render:name -->` in the HTML is replaced at build time by src/render.js, from the numbers
// in src/data/benchmarks.js.
const renderBlocks = {
  name: "vesperforge-render",
  transformIndexHtml(html) {
    return html.replace(/<!-- render:([\w-]+) -->/g, (_, name) => {
      if (!blocks[name]) throw new Error(`no render block "${name}"`);
      return blocks[name]();
    });
  },
};

export default defineConfig({
  plugins: [renderBlocks],
  build: {
    outDir: "dist",
    emptyOutDir: true,
    assetsInlineLimit: 0,
    rollupOptions: { input: { index: "index.html", notFound: "404.html" } },
  },
});
