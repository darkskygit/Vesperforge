// Serves dist/ through the Worker (worker/index.js), with a local stand-in for the ASSETS binding
// that behaves like wrangler.jsonc's (index.html for directories, 404.html for misses), so a
// browser sees the real headers and CSP. Usage: node scripts/serve.mjs [port]  (after npm run build)
import { createServer } from "node:http";
import { readFile, stat } from "node:fs/promises";
import { extname, join, normalize } from "node:path";
import { fileURLToPath } from "node:url";
import worker from "../worker/index.js";

const dist = fileURLToPath(new URL("../dist/", import.meta.url));

const TYPES = {
  ".html": "text/html; charset=utf-8",
  ".css": "text/css; charset=utf-8",
  ".js": "text/javascript; charset=utf-8",
  ".svg": "image/svg+xml",
  ".woff2": "font/woff2",
  ".txt": "text/plain; charset=utf-8",
  ".xml": "application/xml",
};

async function file(path) {
  try {
    const s = await stat(path);
    if (s.isDirectory()) return file(join(path, "index.html"));
    return { body: await readFile(path), type: TYPES[extname(path)] ?? "application/octet-stream" };
  } catch {
    return null;
  }
}

/** The ASSETS binding: a file from dist, or 404.html with status 404. */
export const ASSETS = {
  async fetch(request) {
    const { pathname } = new URL(request.url);
    const path = normalize(join(dist, decodeURIComponent(pathname)));
    const found = path.startsWith(dist) ? await file(path) : null;
    if (found) return new Response(found.body, { headers: { "content-type": found.type } });
    const page = await file(join(dist, "404.html"));
    return new Response(page?.body ?? "not found", { status: 404, headers: { "content-type": TYPES[".html"] } });
  },
};

export function serve(port) {
  const server = createServer(async (req, res) => {
    const request = new Request(`http://localhost:${port}${req.url}`, { method: req.method, headers: req.headers });
    const out = await worker.fetch(request, { ASSETS });
    res.writeHead(out.status, Object.fromEntries(out.headers));
    res.end(Buffer.from(await out.arrayBuffer()));
  });

  server.listen(port, "127.0.0.1", () => console.log(`http://127.0.0.1:${port}/ (pid ${process.pid})`));
}

if (process.argv[1] === fileURLToPath(import.meta.url)) {
  serve(Number(process.argv[2] ?? process.env.PORT ?? 8788));
}
