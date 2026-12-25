import type { Middle, SeasonPage, TeamPace } from "./schema.ts";

/** Laps without a stop or safety car in the race, or the best lap of qualifying. */
export type Measure = "by_round" | "qualifying";

const middle = (values: readonly number[]): number => {
  const sorted = [...values].sort((a, b) => a - b);
  const half = sorted.length / 2;
  return sorted.length % 2 ? sorted[Math.floor(half)]! : (sorted[half - 1]! + sorted[half]!) / 2;
};

/** Teams, fastest first: over the season once it has an order, before that in the last race. */
export function teamOrder(season: SeasonPage): TeamPace[] {
  const last = season.races.findLast((race) => season.team_pace.some((team) => String(race.round) in team.by_round));
  const settled = season.team_pace.some((team) => team.median !== null);
  const pace = (team: TeamPace) => (settled ? team.median : team.by_round[String(last?.round)]) ?? Infinity;
  return [...season.team_pace].sort((a, b) => pace(a) - pace(b));
}

/** The fastest team over the season, with every team whose likely range overlaps its own. */
export function fastest(season: SeasonPage): TeamPace[] {
  const order = teamOrder(season).filter((team) => team.median !== null);
  return order.filter((team) => team.low! <= order[0]!.high!);
}

/** Whether a middle is on one side of zero over its whole likely range. */
export const isClear = ({ low, high }: Middle): boolean => low * high > 0;

/** "Red Bull" as it stands in a web address: "red-bull". */
export const slugOf = (team: string): string => team.toLowerCase().replaceAll(" ", "-");

/** Seconds a lap slower than the benchmark in each round; minus is faster. */
export function paceTo(team: TeamPace, benchmark: TeamPace, measure: Measure, rounds: readonly number[]) {
  return rounds.map((round) => {
    const [own, other] = [team[measure][String(round)], benchmark[measure][String(round)]];
    return own === undefined || other === undefined ? null : own - other;
  });
}

/** The median of the last `races` gaps at each round. Nothing until there are that many. */
export function recent(gaps: readonly (number | null)[], races: number): (number | null)[] {
  return gaps.map((_, index) => {
    const known = gaps.slice(0, index + 1).filter((gap) => gap !== null);
    return known.length < races ? null : middle(known.slice(-races));
  });
}

export type Record = { faster: number; races: number; typical: number };

/** How often a team was faster than the benchmark, and by how much in the middle race. */
export function record(gaps: readonly (number | null)[]): Record | undefined {
  const known = gaps.filter((gap) => gap !== null);
  if (known.length === 0) return undefined;
  return { faster: known.filter((gap) => gap < 0).length, races: known.length, typical: middle(known) };
}

/** How much of the season the numbers cover. */
export function raced(season: SeasonPage): string {
  const races = season.races.filter((race) => race.winner !== null).length;
  return `${season.year}, after ${races} ${races === 1 ? "race" : "races"}.`;
}

/** Who a team is first compared with: the fastest other team, and the one just ahead of it in the order. */
export function rivals(order: readonly TeamPace[], about = order[1]!.team) {
  const names = order.map((team) => team.team);
  const others = names.filter((name) => name !== about);
  return { benchmark: others[0]!, first: about, second: others[Math.max(1, names.indexOf(about) - 1)]! };
}
