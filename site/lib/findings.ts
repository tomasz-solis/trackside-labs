import type { SeasonPage } from "./schema.ts";
import { fastest, isClear, teamOrder } from "./teams.ts";

// One sentence above a chart: what it shows, for a reader who looks no further.

type Order = readonly { driver: string; position: number }[];

export const listed = (names: readonly string[]): string =>
  names.length < 2 ? (names[0] ?? "") : `${names.slice(0, -1).join(", ")} and ${names.at(-1)}`;

/** Pass only cars that reached the flag as the result. */
export function predictionFinding(predicted: Order, result: Order): string {
  const finished = new Map(result.map((row) => [row.driver, row.position]));
  const shared = predicted.filter((row) => finished.has(row.driver));
  const close = shared.filter((row) => Math.abs(row.position - finished.get(row.driver)!) <= 2);
  return `${close.length} of ${shared.length} finishers were within two places of our prediction.`;
}

/** Who gained the most places. Pass only cars that reached the flag. */
export function gainFinding(from: Order, to: Order, names: Readonly<Record<string, string>>): string {
  const start = new Map(from.map((row) => [row.driver, row.position]));
  const gains = to.map((row) => ({ driver: row.driver, places: (start.get(row.driver) ?? row.position) - row.position }));
  const most = Math.max(0, ...gains.map((gain) => gain.places));
  if (most === 0) return "Nobody gained a place.";
  const best = gains.filter((gain) => gain.places === most).map((gain) => names[gain.driver] ?? gain.driver);
  return `${listed(best)} gained the most: ${most} ${most === 1 ? "place" : "places"}.`;
}

/** The fastest team, or every team whose likely range overlaps the fastest one's. */
export function paceFinding(season: SeasonPage): string {
  const order = teamOrder(season).filter((team) => team.median !== null);
  const [first, next] = order;
  if (!first || !next) return `Too early for an order: that starts at race ${season.season_order_from_race}.`;
  const level = fastest(season);
  if (level.length > 1) return `${listed(level.map((team) => team.team))} were the fastest, too close to separate.`;
  return `${first.team} was the fastest, ${(next.median! - first.median!).toFixed(2)} s a lap ahead of ${next.team}.`;
}

/** Which teams clearly stood out through the speed trap, or whether this one did. */
export function speedFinding(season: SeasonPage, about?: string): string {
  const known = season.team_pace.flatMap(({ team, top_speed_middle: middle }) => (middle ? [{ team, middle }] : []));
  if (known.length === 0) return "Too early to compare: one weekend of top speed says little about a car.";
  const own = known.find((one) => one.team === about);
  if (own && !isClear(own.middle)) return `${own.team} was level with the middle car.`;
  if (own) {
    const { median } = own.middle;
    return `${own.team} was typically ${Math.abs(median).toFixed(1)} km/h ${median > 0 ? "faster" : "slower"} than the middle car.`;
  }
  const names = (sign: number) =>
    listed(known.filter(({ middle }) => isClear(middle) && middle.median * sign > 0).map((one) => one.team));
  const [faster, slower] = [names(1), names(-1)];
  if (!faster && !slower) return "No team clearly stood out.";
  return `Clearly faster than the middle car: ${faster || "nobody"}. Clearly slower: ${slower || "nobody"}.`;
}
