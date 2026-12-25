import type { SeasonPage, TeamPace } from "./schema.ts";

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
