// Runs after `next build`. Lets each finished page run its own scripts and no others:
// Next writes inline scripts, and a static host cannot give them a nonce, so they go by hash.
import { createHash } from "node:crypto";
import { globSync, readFileSync, writeFileSync } from "node:fs";

for (const file of globSync("out/**/*.html")) {
  const html = readFileSync(file, "utf8");
  const inline = [...html.matchAll(/<script(?![^>]*\ssrc=)[^>]*>([\s\S]*?)<\/script>/g)];
  const hashes = inline.map(([, code]) => `'sha256-${createHash("sha256").update(code).digest("base64")}'`);
  const policy = `script-src 'self' ${[...new Set(hashes)].join(" ")}`;
  writeFileSync(file, html.replace("<head>", `<head><meta http-equiv="Content-Security-Policy" content="${policy}"/>`));
}
