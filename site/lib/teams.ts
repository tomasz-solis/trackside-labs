import { listed } from "./findings.ts";
import type { Middle, SeasonPage, TeamPace } from "./schema.ts";

/** Laps without a stop or a (virtual) safety car in the race, or the best lap of qualifying. */
export type Measure = "by_round" | "qualifying";

const middle = (values: readonly number[]): number => {
  const sorted = [...values].sort((a, b) => a - b);
  const half = sorted.length / 2;
  return sorted.length % 2 ? sorted[Math.floor(half)]! : (sorted[half - 1]! + sorted[half]!) / 2;
};

export type Range = Pick<Middle, "median" | "low" | "high">;
/** How much slower a car was than another in each round, and the middle of that. */
export type Gaps = { by_round: { readonly [round: string]: number }; middle: Range | null };
export type Read = (team: TeamPace) => Gaps;

export const pace: Read = ({ by_round, median, low, high }) => ({
  by_round,
  middle: median !== null && low !== null && high !== null ? { median, low, high } : null,
});

export const qualifying: Read = (team) => ({ by_round: team.qualifying, middle: team.qualifying_middle });

/** The last race in which any team has a value. */
export const lastRace = (season: SeasonPage, read: Read = pace) =>
  season.races.findLast((race) => season.team_pace.some((team) => String(race.round) in read(team).by_round));

/**
 * Teams in one order, whoever the reader measures from: the fastest in a measure, then by the typical gap to it. A team
 * that missed races keeps its place by the races it has. Before the season has an order it is that of the last race.
 */
export function teamOrder(season: SeasonPage, read: Read = pace): TeamPace[] {
  const last = String(lastRace(season, read)?.round);
  const settled = season.team_pace.some((team) => read(team).middle);
  const gap = (team: TeamPace) => (settled ? read(team).middle?.median : read(team).by_round[last]) ?? Infinity;
  const order = [...season.team_pace].sort((a, b) => gap(a) - gap(b));
  const [top] = order;
  if (!top || !settled) return order;
  const typical = (team: TeamPace) => medianOf(Object.values(against(read(team), read(top)).by_round)) ?? 1e9;
  const behind = new Map(order.map((team) => [team, team === top ? -1e9 : typical(team)]));
  return order.sort((a, b) => behind.get(a)! - behind.get(b)!);
}

/** The middle one of the values, or halfway between the two in the middle. */
function medianOf(values: readonly number[]): number | null {
  const sorted = [...values].sort((a, b) => a - b);
  const [low, high] = [sorted[Math.floor((sorted.length - 1) / 2)], sorted[Math.floor(sorted.length / 2)]];
  return low === undefined || high === undefined ? null : (low + high) / 2;
}

/** How many measured races it takes to compare teams in a measure. */
const needed = (season: SeasonPage, read: Read) => (read === pace ? season.season_order_from_race : 6);

/** Why some teams have no number where others have one: over the season, or in one race. */
export function unmeasured(season: SeasonPage, read: Read, race?: { round: string; place: string }): string {
  const out = season.team_pace.filter((team) => (race ? !(race.round in read(team).by_round) : !read(team).middle));
  if (!out.length || out.length === season.team_pace.length) return "";
  if (race) return `Not measured in ${race.place}: ${listed(out.map(({ team }) => team))}.`;
  const held = out.map((team) => `${team.team} has ${Object.keys(read(team).by_round).length}`);
  return `A number takes ${needed(season, read)} measured races: ${listed(held)}.`;
}

/** From when a measure can be compared. `team` may have missed races the season already had. */
export function starts(season: SeasonPage, read: Read, team?: string, races = 0): string {
  const from = needed(season, read);
  return team && season.races.length >= from
    ? `that takes ${from} measured races, and ${team} has ${races}`
    : `that starts at race ${from}`;
}

/**
 * The median and its 95% range over races: the rule of `_middle` in src/pipeline/site_data.py. Five races, where the
 * season order starts, give their whole range, which is 94%. `tail` is the chance of being wrong on each side.
 */
export function middleOf(values: readonly number[], tail = 0.025): Range | null {
  const races = values.length;
  if (races < 5) return null;
  const sorted = [...values].sort((a, b) => a - b);
  let outside = 0;
  for (let ways = 1, below = 1; below / 2 ** races <= tail; below += ways) {
    outside++;
    ways = (ways * (races - outside + 1)) / outside;
  }
  outside = Math.max(outside, 1);
  return { median: medianOf(values)!, low: sorted[outside - 1]!, high: sorted[races - outside]! };
}

/** The gaps to the fastest car, measured from one team instead, over the races both have. */
export function against(own: Gaps, other: Gaps): Gaps {
  const by_round = Object.fromEntries(
    Object.entries(own.by_round).flatMap(([round, gap]) => {
      const zero = other.by_round[round];
      // Rounded, so that two equal gaps are level and not a hair apart.
      return zero === undefined ? [] : [[round, Number((gap - zero).toFixed(3))]];
    }),
  );
  return { by_round, middle: own.middle && other.middle && middleOf(Object.values(by_round)) };
}

/** What a chart draws of one row, for its scale: every race, or the picked one and the usual one. */
export const drawn = ({ by_round, middle }: Gaps, race?: string): number[] =>
  race ? [by_round[race], middle?.median].flatMap((value) => value ?? []) : Object.values(by_round);

/** The fastest team in a measure, with every team that was not clearly slower race for race. */
export function level(season: SeasonPage, read: Read): TeamPace[] {
  const [top, ...others] = teamOrder(season, read).filter((team) => read(team).middle);
  if (!top) return [];
  return [top, ...others.filter((team) => (against(read(team), read(top)).middle?.low ?? Infinity) <= 0)];
}

/** The fastest teams over a race distance. */
export const fastest = (season: SeasonPage): TeamPace[] => level(season, pace);

export const COUNT = ["", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven"];

/** Whether a middle is on one side of zero over its whole likely range. */
export const isClear = ({ low, high }: Pick<Middle, "low" | "high">): boolean => low * high > 0;

/** "Red Bull" as it stands in a web address: "red-bull". */
export const slugOf = (team: string): string => team.toLowerCase().replaceAll(" ", "-");
export const pageOf = (year: number, team: string): string => `/teams/${year}/${slugOf(team)}`;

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
export function covered(season: SeasonPage): string {
  const races = season.races.length;
  return `${season.year}, after ${races} ${races === 1 ? "race" : "races"}.`;
}

/** Who a team is first compared with: the fastest other team, and the one just ahead of it in the order. */
export function rivals(order: readonly TeamPace[], about = order[1]!.team) {
  const names = order.map((team) => team.team);
  const others = names.filter((name) => name !== about);
  return { benchmark: others[0]!, first: about, second: others[Math.max(1, names.indexOf(about) - 1)]! };
}
