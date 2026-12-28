// Runs before the public build. Copies the newest data files from the bucket into `.data/`.
// Without SITE_DATA_URL it stops: the build would show the sample races instead.
import { createHash } from "node:crypto";
import { mkdirSync, rmSync, writeFileSync } from "node:fs";
import { dirname, join } from "node:path";

const FOLDER = ".data";
const from = process.env.SITE_DATA_URL?.replace(/\/+$/, "") ?? "";
if (!/^(https:\/\/|http:\/\/127\.0\.0\.1:)/.test(from)) {
  throw new Error("Set SITE_DATA_URL to the public https address of the bucket");
}

async function read(path) {
  const answer = await fetch(`${from}/${path}`, { signal: AbortSignal.timeout(30_000), redirect: "error" });
  if (!answer.ok) throw new Error(`${path}: the bucket answered ${answer.status}`);
  return Buffer.from(await answer.arrayBuffer());
}

// `cacheNonce` is Supabase's own way past the network in front, which may still hold an old copy.
const manifest = await read(`manifest.json?cacheNonce=${Date.now()}`);
rmSync(FOLDER, { recursive: true, force: true });
const entries = Object.values(JSON.parse(manifest.toString("utf8")).files);
await Promise.all(
  entries.map(async ({ path, sha256 }) => {
    if (!/^[a-z]+\/[a-z0-9-]+\.[0-9a-f]{16}\.json$/.test(path)) throw new Error(`The manifest names a strange path: ${path}`);
    const content = await read(path);
    if (createHash("sha256").update(content).digest("hex") !== sha256) throw new Error(`${path} does not match its hash`);
    mkdirSync(dirname(join(FOLDER, path)), { recursive: true });
    writeFileSync(join(FOLDER, path), content);
  }),
);
// Last, so that a copy cut short cannot be built.
writeFileSync(join(FOLDER, "manifest.json"), manifest);
console.log(`${entries.length} data files from the bucket`);
