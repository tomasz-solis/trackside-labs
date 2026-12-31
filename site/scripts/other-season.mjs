// Writes the sample races again as another season, one year on and with two drivers in each other's
// place, so that a test that only holds for one season or one predicted winner fails before the real
// data changes. Usage: node scripts/other-season.mjs <folder>
import { createHash } from "node:crypto";
import { mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { dirname, join } from "node:path";

const [, , to] = process.argv;
if (!to) throw new Error("Name the folder to write to");
const other = { ANT: "VER", VER: "ANT", Antonelli: "Verstappen", Verstappen: "Antonelli" };
const move = (text) =>
  text.replace(/\b(ANT|VER|Antonelli|Verstappen)\b/g, (name) => other[name]).replace(/\b202[67]\b/g, (year) => String(Number(year) + 1));

const manifest = JSON.parse(readFileSync("fixtures/manifest.json", "utf8"));
const files = Object.entries(manifest.files).map(([name, { path }]) => {
  const content = move(readFileSync(join("fixtures", path), "utf8"));
  const sha256 = createHash("sha256").update(content).digest("hex");
  const moved = `${move(name)}.${sha256.slice(0, 16)}.json`;
  mkdirSync(dirname(join(to, moved)), { recursive: true });
  writeFileSync(join(to, moved), content);
  return [move(name), { path: moved, sha256 }];
});
writeFileSync(join(to, "manifest.json"), JSON.stringify({ ...manifest, files: Object.fromEntries(files) }));
