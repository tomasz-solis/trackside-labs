import { ordinal } from "./story.ts";
import type { Versus } from "./drivers.ts";
import type { SeasonPage, TeamPace } from "./schema.ts";
import { listed } from "./findings.ts";
import { corner, CORNERS } from "./gaps.ts";
import { against, COUNT, fastest, isClear, lastRace, level, pace, qualifying, starts, teamOrder, type Gaps, type Range } from "./teams.ts";

// The words of a team page, by fixed rule. An unclear difference never names a winner.

const place = (season: SeasonPage, round: string) => season.races.find((race) => String(race.round) === round)?.place ?? "";

/** How fast the car was: against the fastest team of the season, or in its last race before there is an order. */
export function teamStory(season: SeasonPage, name: string): { headline: string; lead: string } {
  const team = season.team_pace.find((one) => one.team === name)!;
  const rounds = Object.keys(team.by_round).sort((a, b) => Number(a) - Number(b));
  const last = rounds.at(-1);
  if (last === undefined) return { headline: name, lead: "No race pace has been measured yet." };

  if (team.median === null) {
    const quicker = season.team_pace.filter((one) => (one.by_round[last] ?? Infinity) < team.by_round[last]!).length;
    return {
      headline: `${name} was ${quicker ? `${ordinal(quicker + 1)} fastest` : "the fastest"} in ${place(season, last)}`,
      lead: `That is one race, not a season order: ${starts(season, pace, name, rounds.length)}.`,
    };
  }
  const [first, ...close] = fastest(season) as [TeamPace, ...TeamPace[]];
  // The charts below measure from the same team, so the numbers agree.
  const to = against(pace(team), pace(first));
  const { median } = to.middle ?? pace(team).middle!;

  const wins = (gaps: Record<string, number>) => Object.values(gaps).filter((gap) => gap === 0).length;
  const [raceWins, qualifyingWins] = [wins(team.by_round), wins(team.qualifying)];
  const saturday = against(qualifying(team), qualifying(first)).middle?.median;
  // "0.00 s behind itself" says nothing; how often the team was the quickest does.
  if (team === first) {
    return {
      headline: `${name} was the fastest`,
      lead:
        `The quickest car on race day in ${raceWins} of ${rounds.length} races, and in qualifying in ${qualifyingWins} of ${Object.keys(team.qualifying).length}.` +
        (close.length ? ` Too close to separate from it in the race: ${listed(close.map((one) => one.team))}.` : ""),
    };
  }
  const [ahead, behind] = score(to.by_round);
  const near = close.includes(team);
  const gap = near
    ? `${median < 0 ? `Ahead of ${first.team} in ${ahead}` : `Behind ${first.team} in ${behind}`} of ${Object.keys(to.by_round).length} races, typically by ${Math.abs(median).toFixed(2)}\u00a0s a lap`
    : `That is the typical gap over ${rounds.length} races`;
  const closest = rounds.reduce((best, round) => (team.by_round[round]! < team.by_round[best]! ? round : best));
  return {
    headline: near ? `${name} was too close to separate from ${first.team}` : `${name} was ${median.toFixed(2)}\u00a0s a lap slower than ${first.team}`,
    lead:
      gap +
      (saturday === undefined ? "." : `; in qualifying it was ${Math.abs(saturday).toFixed(2)}\u00a0s${saturday < 0 ? " faster" : ""}.`) +
      (raceWins
        ? ` In ${raceWins} ${raceWins === 1 ? "race" : "races"} ${name} was the quickest.`
        : ` Its closest race was ${place(season, closest)}, ${team.by_round[closest]!.toFixed(2)}\u00a0s a lap behind the quickest car.`),
  };
}

/** Who had the best race pace and who was too close to separate from it, or the best of the last race. */
export function paceHeadline(season: SeasonPage): string {
  const [sunday, saturday] = [pace, qualifying].map((read) => level(season, read).map((team) => team.team)) as [string[], string[]];
  const [top, ...close] = sunday;
  if (!top) {
    const race = lastRace(season);
    return race ? `${teamOrder(season)[0]!.team} had the best race pace in ${race.place}` : "No race pace has been measured yet";
  }
  if (close.length) return `${top} had the best race pace, ${close.length > 2 ? `${COUNT[close.length]} teams` : listed(close)} too close to separate`;
  if (saturday.length !== 1) return `${top} had the best race pace`;
  return saturday[0] === top ? `${top} had the best pace, in qualifying and in the race` : `${top} had the best race pace, ${saturday[0]} the best in qualifying`;
}

/** The fastest team in each kind of corner, and how many teams were too close to it to separate. */
export function cornersFinding(season: SeasonPage): string {
  const kinds = CORNERS.map((kind) => ({ kind, tops: level(season, corner(kind)) }));
  if (kinds.some(({ tops }) => tops.length === 0)) return "Too early to compare: that starts at race 6.";
  const best = [...new Set(kinds.map(({ tops }) => tops[0]!))].map((team, index) => {
    const own = listed(kinds.filter(({ tops }) => tops[0] === team).map(({ kind }) => kind));
    return index ? `${team.team} in ${own} ones` : `${team.team} was the fastest in ${own} corners`;
  });
  const close = kinds.filter(({ tops }) => tops.length > 1).map(({ kind, tops }) => `${COUNT[tops.length - 1]} in ${kind}`);
  return `${listed(best)}.${close.length ? ` Teams too close behind to separate: ${listed(close)} corners.` : ""}`;
}

/** In how many teams one driver was clearly faster, in qualifying or in the race. */
export function driversHeadline(season: SeasonPage): string {
  const pairs = season.team_pace.flatMap((team) => team.pairs.slice(0, 1));
  const days = pairs.map((pair) => [pair.qualifying_middle, pair.race_middle].filter((middle) => middle !== null));
  if (days.every((middles) => middles.length === 0)) return "Teammates, race by race";
  const clear = days.filter((middles) => middles.some(isClear)).length;
  return clear ? `In ${clear} of ${pairs.length} teams one driver was clearly faster` : "No driver was clearly faster than their teammate";
}

/** The drivers who were clearly faster than their teammate, from the fastest team. */
export function driversLead(season: SeasonPage): string {
  const clear = teamOrder(season).flatMap(({ pairs: [pair] }) => {
    const middles = pair ? [pair.qualifying_middle, pair.race_middle].filter((middle) => middle !== null && isClear(middle)) : [];
    return middles.map((middle) => season.names[middle!.median < 0 ? pair!.first : pair!.second]!);
  });
  const names = [...new Set(clear)];
  return `${names.length ? `${names.length === 1 ? "That is" : "They are"} ${listed(names)}. ` : ""}Pick any two drivers, teammates or not, to see who is faster and where on the lap.`;
}

/** Which of two drivers was faster, on each day. */
export function pairFinding(
  pair: Pick<Versus, "first" | "second" | "rounds" | "qualifying" | "race">,
  names: Readonly<Record<string, string>>,
): string {
  const faster = (middle: Range) => names[middle.median < 0 ? pair.first : pair.second]!;
  const by = (middle: Range) => `${Math.abs(middle.median).toFixed(2)}\u00a0s`;
  if (!pair.rounds.length) return `${names[pair.first]} and ${names[pair.second]} were never in the same race.`;
  /** The count behind a middle that is not clear. */
  const count = ({ by_round }: Gaps, what: string) => {
    const [own, other] = score(by_round);
    const who = own === other ? "Each" : names[own > other ? pair.first : pair.second]!;
    return [who, `in ${Math.max(own, other)} of ${Object.keys(by_round).length} ${what}`] as const;
  };
  const [saturday, sunday] = [pair.qualifying.middle, pair.race.middle];
  if (!saturday && !sunday) return "Too early to compare: that takes six races with enough laps driven alike.";
  const [first, second] = [saturday, sunday].map((middle) => (middle && isClear(middle) ? middle : undefined));
  if (first && second && faster(first) === faster(second)) {
    return `${faster(first)} was faster on both days: typically ${by(first)} in qualifying and ${by(second)} a lap in the race.`;
  }
  const [often, oftenToo] = [count(pair.qualifying, "qualifying sessions"), count(pair.race, "races")];
  if (saturday && sunday && !first && !second) {
    return `${often[0]} was faster ${often[1]} and ${oftenToo[0] === often[0] ? "" : `${oftenToo[0]} `}${oftenToo[1]}: both too close to call.`;
  }
  const day = (name: string, clear: Range | undefined, middle: Range | null, [who, times]: typeof often, unit: string) =>
    clear
      ? `${faster(clear)} was faster in ${name}, typically ${by(clear)}${unit}.`
      : middle
        ? `${who} was faster ${times}: too close to call.`
        : `${name === "qualifying" ? "Qualifying" : "The race"} is too early to call.`;
  const days = [day("qualifying", first, saturday, often, ""), day("the race", second, sunday, oftenToo, " a lap")];
  return (second && !first ? days.reverse() : days).join(" ");
}

/** Weekends each driver was ahead. Level ones count for nobody. */
export function score(gaps: Readonly<Record<string, number>>): [first: number, second: number] {
  const all = Object.values(gaps);
  return [all.filter((gap) => gap < 0).length, all.filter((gap) => gap > 0).length];
}

/**
 * How far a pair's chart reaches: nine in ten of its weekends fit. Fitted to the pair, since two drivers who are always
 * close would look level on a scale made for the largest gaps on the grid.
 */
export function reachOf(gaps: readonly number[], limits: readonly number[] = [0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1, 1.5, 2, 3]): number {
  const sorted = gaps.map(Math.abs).sort((a, b) => a - b);
  const most = sorted[Math.ceil(sorted.length * 0.9) - 1] ?? 0;
  return limits.find((limit) => limit >= most) ?? limits.at(-1)!;
}
