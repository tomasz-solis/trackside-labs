import assert from "node:assert/strict";
import { execFile } from "node:child_process";
import { existsSync, mkdtempSync, readFileSync, rmSync, statSync } from "node:fs";
import { createServer } from "node:http";
import type { AddressInfo } from "node:net";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { after, before, test } from "node:test";

const script = join(import.meta.dirname, "../scripts/fetch.mjs");
const fixtures = join(import.meta.dirname, "../fixtures");
const manifest = JSON.parse(readFileSync(join(fixtures, "manifest.json"), "utf8")) as { files: Record<string, { path: string; sha256: string }> };
const paths = Object.values(manifest.files).map((one) => one.path);

let change: (path: string, content: Buffer) => Buffer | null = (_path, content) => content;
const asked: string[] = [];
const changed = "Mon, 28 Dec 2026 17:44:04 GMT";
const bucket = createServer((request, response) => {
  asked.push(request.url!);
  const path = request.url!.replace(/^\/bucket\//, "").split("?")[0]!;
  const file = join(fixtures, path);
  const content = existsSync(file) ? change(path, readFileSync(file)) : null;
  response.writeHead(content ? 200 : 400, path === paths[0] ? { "last-modified": changed } : {}).end(content);
});
before(() => new Promise<void>((ready) => bucket.listen(0, "127.0.0.1", ready)));
after(() => bucket.close());

/** Runs the download in an empty folder, or in `folder`. */
function fetchData(setting?: string, folder = mkdtempSync(join(tmpdir(), "bucket-"))) {
  const env = { ...process.env, SITE_DATA_URL: setting ?? `http://127.0.0.1:${(bucket.address() as AddressInfo).port}/bucket/` };
  return new Promise<{ code: number; error: string; folder: string }>((done) => {
    execFile(process.execPath, [script], { cwd: folder, env }, (failed, _out, error) => done({ code: failed ? 1 : 0, error, folder }));
  });
}

test("the public build gets every file the manifest names, unchanged", async () => {
  change = (_path, content) => content;
  const { code, error, folder } = await fetchData();
  assert.equal(code, 0, error);
  for (const path of ["manifest.json", ...paths]) {
    assert.deepEqual(readFileSync(join(folder, ".data", path)), readFileSync(join(fixtures, path)));
  }
  // The day a file changed comes along. Without one it is 0, which the sitemap leaves out.
  const times = paths.slice(0, 2).map((path) => statSync(join(folder, ".data", path)).mtimeMs);
  assert.deepEqual(times, [Date.parse(changed), 0]);
  assert.match(asked[0]!, /^\/bucket\/manifest\.json\?cacheNonce=\d+$/);

  // A later copy that fails must not leave the old one to be built.
  change = (path, content) => (path === paths[1] ? null : content);
  assert.equal((await fetchData(undefined, folder)).code, 1);
  assert.equal(existsSync(join(folder, ".data/manifest.json")), false);
  rmSync(folder, { recursive: true });
});

const renamed = (path: string) => (name: string, content: Buffer) =>
  name === "manifest.json" ? Buffer.from(content.toString("utf8").replace(paths[0]!, path)) : content;
const cases: [string, typeof change, RegExp][] = [
  ["a changed file", (path, content) => (path === paths[0] ? Buffer.concat([content, Buffer.from(" ")]) : content), /does not match its hash/],
  ["a path out of the folder", renamed("races/../../../stolen.0123456789abcdef.json"), /strange path/],
  ["no manifest", (path, content) => (path === "manifest.json" ? null : content), /manifest\.json.*answered 400/],
];
for (const [name, broken, message] of cases) {
  test(`the public build stops at ${name}`, async () => {
    change = broken;
    const { code, error, folder } = await fetchData();
    assert.equal(code, 1);
    assert.match(error, message);
    assert.equal(existsSync(join(folder, ".data/manifest.json")), false);
    rmSync(folder, { recursive: true });
  });
}

test("the public build stops without the bucket's https address", async () => {
  for (const setting of ["", "fixtures", "http://bucket.example/site"]) {
    const { code, error, folder } = await fetchData(setting);
    assert.equal(code, 1);
    assert.match(error, /Set SITE_DATA_URL/);
    rmSync(folder, { recursive: true });
  }
});
