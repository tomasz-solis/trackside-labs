import { createHash } from "node:crypto";
import { readFileSync } from "node:fs";
import { join } from "node:path";
import type { DriversPage, RacePage, SeasonPage, SeasonRace } from "./schema.ts";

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

/** Every season in the manifest, the newest first. */
export function seasons(): SeasonPage[] {
  const names = Object.keys(manifest().files).filter((name) => name.startsWith("seasons/"));
  return names.sort().reverse().map((name) => page<SeasonPage>(name));
}

/** The seasons with a finished race. Each has its own pages, at addresses that never change. */
export const raced = (): SeasonPage[] => seasons().filter((one) => one.races.length > 0);

/** Whether a season is old enough for its review. Points and orders after a race or two say little. */
export const reviewed = ({ races, season_order_from_race }: SeasonPage): boolean => races.length >= season_order_from_race;

/** One season, or the newest with a finished race. */
export function season(year?: number): SeasonPage {
  const found = raced().find((one) => year === undefined || one.year === year);
  if (!found) throw new Error(`${FOLDER} has no finished race${year ? ` in ${year}` : ""}`);
  return found;
}

/** The races without a result, the next one first. */
export const upcoming = (): SeasonRace[] => seasons().reverse().flatMap((one) => one.upcoming);

const BUILT = Date.now();
/** Whether a race had started when the site was built. */
export const begun = (slug: string): boolean => Date.parse(race(slug).sessions.R!) <= BUILT;

/** Driver codes to names. Before a season's first race they come from the one before it. */
export const names = (): Record<string, string> => Object.assign({}, ...seasons().reverse().map((one) => one.names));

/** What it takes to compare any two drivers of a season. */
export function drivers(year: number): DriversPage {
  return page(`drivers/${year}`);
}

export function race(slug: string): RacePage {
  return page(`races/${slug}`);
}

/** The last race of a season with a result. */
export const lastRace = (of: SeasonPage): RacePage => race(of.races.at(-1)!.slug);

/** One page per season with a finished race, for `generateStaticParams`. */
export const years = () => raced().map(({ year }) => ({ year: String(year) }));
