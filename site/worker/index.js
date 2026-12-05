// vesperforge.dev's Worker: www to the apex, /healthz, then the static assets with security and
// cache headers.

export const HOST = "vesperforge.dev";

export const CSP = [
  "default-src 'self'",
  "script-src 'self'",
  // No inline styles anywhere: scripts/check.mjs and worker/index.test.mjs check dist.
  "style-src 'self'",
  "img-src 'self' data:",
  "font-src 'self'",
  "connect-src 'self'",
  "object-src 'none'",
  "base-uri 'none'",
  "form-action 'none'",
  "frame-ancestors 'none'",
].join("; ");

/** Headers every response carries. */
function secure(h) {
  h.set("x-content-type-options", "nosniff");
  h.set("x-frame-options", "DENY");
  h.set("referrer-policy", "strict-origin-when-cross-origin");
  h.set("strict-transport-security", "max-age=31536000; includeSubDomains");
  h.set("permissions-policy", "camera=(), microphone=(), geolocation=()");
  h.set("cross-origin-opener-policy", "same-origin");
}

export default {
  /** @param {Request} request @param {{ ASSETS: { fetch: typeof fetch } }} env */
  async fetch(request, env) {
    const url = new URL(request.url);
    if (url.hostname === `www.${HOST}`) {
      url.hostname = HOST;
      return Response.redirect(url.toString(), 301);
    }
    if (url.pathname === "/healthz") {
      const res = new Response(request.method === "HEAD" ? null : "ok", {
        headers: { "content-type": "text/plain; charset=utf-8", "cache-control": "no-store" },
      });
      secure(res.headers);
      return res;
    }
    const res = await env.ASSETS.fetch(request);
    const out = new Response(res.body, res);
    const h = out.headers;
    secure(h);
    if ((h.get("content-type") ?? "").startsWith("text/html")) {
      h.set("content-security-policy", CSP);
      h.set("cache-control", "public, max-age=300");
    } else if (url.pathname.startsWith("/assets/") && res.ok) {
      // Vite's content-hashed files never change under their name.
      h.set("cache-control", "public, max-age=31536000, immutable");
    } else if (res.ok) {
      // public/: favicon.svg, og.png, apple-touch-icon.png, theme.js, robots.txt, under fixed names.
      h.set("cache-control", "public, max-age=3600");
    }
    return out;
  },
};
