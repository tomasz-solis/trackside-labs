import type { SeasonRace } from "../lib/schema.ts";

/** A finished race by its place, leading to its page. */
export function RaceName({ race }: { race: SeasonRace }) {
  return <a href={`/races/${race.slug}`}>{race.place}</a>;
}
