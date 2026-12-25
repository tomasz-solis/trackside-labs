import { createHash } from "node:crypto";
import { readFileSync } from "node:fs";
import { join } from "node:path";
import type { RacePage, SeasonPage } from "./schema.ts";

const SCHEMA_VERSION = 1;
const FOLDER = process.env.SITE_DATA ?? "fixtures";

/** True when the build shows the few sample races kept in this folder. */
export const isSample = process.env.SITE_DATA === undefined;

type Manifest = { schema_version: number; files: Record<string, { path: string; sha256: string }> };

function manifest(): Manifest {
  const read = JSON.parse(readFileSync(join(FOLDER, "manifest.json"), "utf8")) as Manifest;
  if (read.schema_version !== SCHEMA_VERSION) {
    throw new Error(`${FOLDER} has schema ${read.schema_version}, this site reads ${SCHEMA_VERSION}`);
  }
  return read;
}

function page<T>(name: string): T {
  const entry = manifest().files[name];
  if (!entry) throw new Error(`${FOLDER} has no ${name}`);
  const content = readFileSync(join(FOLDER, entry.path));
  if (createHash("sha256").update(content).digest("hex") !== entry.sha256) {
    throw new Error(`${entry.path} does not match its hash in the manifest`);
  }
  return JSON.parse(content.toString("utf8")) as T;
}

/** The newest season in the manifest. */
export function season(): SeasonPage {
  const names = Object.keys(manifest().files).filter((name) => name.startsWith("seasons/"));
  const newest = names.sort().at(-1);
  if (!newest) throw new Error(`${FOLDER} has no season`);
  return page(newest);
}

export function race(slug: string): RacePage {
  return page(`races/${slug}`);
}

/** The last race of a season with a result. */
export function lastRace(of: SeasonPage): RacePage {
  const done = of.races.filter((item) => item.winner !== null).at(-1);
  if (!done) throw new Error(`no finished race in ${of.year}`);
  return race(done.slug);
}
