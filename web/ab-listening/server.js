import { statSync } from "node:fs";
import { join, normalize, extname } from "node:path";

const ROOT = "/opt/amphion-ab-web";
const MIME = {
  ".html": "text/html; charset=utf-8",
  ".js": "application/javascript; charset=utf-8",
  ".css": "text/css; charset=utf-8",
  ".json": "application/json; charset=utf-8",
  ".mp3": "audio/mpeg",
  ".wav": "audio/wav",
  ".png": "image/png",
  ".webp": "image/webp",
  ".jpg": "image/jpeg",
  ".jpeg": "image/jpeg",
  ".svg": "image/svg+xml",
  ".ico": "image/x-icon",
  ".txt": "text/plain; charset=utf-8"
};
const CORS = {
  "Access-Control-Allow-Origin": "*",
  "Access-Control-Allow-Methods": "GET, HEAD, OPTIONS",
  "Access-Control-Allow-Headers": "Range, Content-Type",
  "Access-Control-Expose-Headers": "Content-Range, Accept-Ranges, Content-Length"
};

Bun.serve({
  hostname: "127.0.0.1",
  port: 3200,
  async fetch(req) {
    if (req.method === "OPTIONS") return new Response(null, { status: 204, headers: CORS });
    const url = new URL(req.url);
    let rel;
    try {
      rel = decodeURIComponent(url.pathname);
    } catch {
      return new Response("Bad Request", { status: 400, headers: CORS });
    }
    if (rel === "/" || rel === "/ab" || rel === "/ab/") rel = "/index.html";
    if (rel.startsWith("/v1/audio/")) rel = rel.slice(3);
    const safeRel = normalize(rel).replace(/^(\.\.(\/|\\|$))+/, "");
    const full = join(ROOT, safeRel);
    if (full !== ROOT && !full.startsWith(ROOT + "/")) {
      return new Response("Forbidden", { status: 403, headers: CORS });
    }
    let st;
    try {
      st = statSync(full);
      if (!st.isFile()) throw new Error("not file");
    } catch {
      return new Response("Not Found", { status: 404, headers: { ...CORS, "Cache-Control": "no-store" } });
    }
    const ext = extname(full).toLowerCase();
    const ctype = MIME[ext] || "application/octet-stream";
    const size = st.size;
    const range = req.headers.get("range");
    const cache = "private, no-store, no-cache, must-revalidate";
    const etag = `W/"${size}-${Math.trunc(st.mtimeMs)}"`;
    if (!range && req.headers.get("if-none-match") === etag) {
      return new Response(null, { status: 304, headers: { ...CORS, "Cache-Control": cache, "ETag": etag } });
    }
    if (range && range.startsWith("bytes=")) {
      const parts = range.slice(6).split("-");
      let start = parts[0] ? parseInt(parts[0], 10) : 0;
      let end = parts[1] ? parseInt(parts[1], 10) : size - 1;
      if (Number.isNaN(start)) start = 0;
      if (Number.isNaN(end) || end >= size) end = size - 1;
      if (start < 0 || start > end || start >= size) {
        return new Response(null, { status: 416, headers: { ...CORS, "Content-Range": "bytes */" + size } });
      }
      const chunkLen = end - start + 1;
      const headers = {
        ...CORS,
        "Content-Type": ctype,
        "Accept-Ranges": "bytes",
        "Content-Range": "bytes " + start + "-" + end + "/" + size,
        "Content-Length": String(chunkLen),
        "Cache-Control": cache,
        "ETag": etag
      };
      if (req.method === "HEAD") return new Response(null, { status: 206, headers });
      return new Response(Bun.file(full).slice(start, end + 1), { status: 206, headers });
    }
    const headers = {
      ...CORS,
      "Content-Type": ctype,
      "Accept-Ranges": "bytes",
      "Content-Length": String(size),
      "Cache-Control": cache,
      "ETag": etag
    };
    if (req.method === "HEAD") return new Response(null, { status: 200, headers });
    return new Response(Bun.file(full), { status: 200, headers });
  }
});
console.log("amphion-ab-web listening on http://127.0.0.1:3200");
