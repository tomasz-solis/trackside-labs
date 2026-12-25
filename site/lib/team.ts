import { ordinal } from "./story.ts";
import type { Middle, Pair, SeasonPage } from "./schema.ts";
import { fastest, isClear } from "./teams.ts";

// The words of a team page, by fixed rule. An unclear difference never names a winner.

const COUNT = ["", "one", "two", "three", "four", "five"];
const place = (season: SeasonPage, round: string) => season.races.find((race) => String(race.round) === round)?.place ?? "";

/** How fast the car was: against the fastest over the season, or in its last race before there is an order. */
export function teamStory(season: SeasonPage, name: string): { headline: string; lead: string } {
  const team = season.team_pace.find((one) => one.team === name)!;
  const rounds = Object.keys(team.by_round).sort((a, b) => Number(a) - Number(b));
  const last = rounds.at(-1);
  if (last === undefined) return { headline: name, lead: "No race pace has been measured yet." };

  if (team.median === null) {
    const quicker = season.team_pace.filter((one) => (one.by_round[last] ?? Infinity) < team.by_round[last]!).length;
    return {
      headline: `${name} was ${quicker ? `${ordinal(quicker + 1)} fastest` : "the fastest"} in ${place(season, last)}`,
      lead: `That is one race, not a season order: that starts at race ${season.season_order_from_race}.`,
    };
  }
  const level = fastest(season);
  const top = level.includes(team);
  const headline = !top
    ? `${name} was ${team.median.toFixed(2)}\u00a0s a lap off the pace`
    : level.length === 1
      ? `${name} was the fastest`
      : `${name} was one of the ${COUNT[level.length] ?? level.length} fastest`;

  const wins = (gaps: Record<string, number>) => Object.values(gaps).filter((gap) => gap === 0).length;
  const [raceWins, qualifyingWins] = [wins(team.by_round), wins(team.qualifying)];
  const qualifying = team.qualifying_middle?.median;
  // "0.01 s behind the fastest" says less than how often the team was the fastest.
  if (top && team.median < 0.05) {
    return {
      headline,
      lead: `The quickest car on race day in ${raceWins} of ${rounds.length} races, and in qualifying in ${qualifyingWins} of ${Object.keys(team.qualifying).length}.`,
    };
  }
  const gap = top ? `Typically ${team.median.toFixed(2)}\u00a0s a lap behind` : "That is the typical gap to";
  const closest = rounds.reduce((best, round) => (team.by_round[round]! < team.by_round[best]! ? round : best));
  return {
    headline,
    lead:
      `${gap} the fastest team over ${rounds.length} races` +
      (qualifying === undefined ? "." : `; in qualifying it was ${qualifying.toFixed(2)}\u00a0s.`) +
      (raceWins
        ? ` In ${raceWins} ${raceWins === 1 ? "race" : "races"} ${name} was the quickest.`
        : ` The closest race was ${place(season, closest)}, ${team.by_round[closest]!.toFixed(2)}\u00a0s a lap away.`),
  };
}

/** Which teammate was faster, on each day. */
export function pairFinding(pair: Pair, names: Readonly<Record<string, string>>): string {
  const faster = (middle: Middle) => names[middle.median < 0 ? pair.first : pair.second]!;
  const by = (middle: Middle) => `${Math.abs(middle.median).toFixed(2)}\u00a0s`;
  const { qualifying_middle: saturday, race_middle: sunday } = pair;
  if (!saturday && !sunday) return "Too early to compare: that takes six races with enough laps driven alike.";
  const [first, second] = [saturday, sunday].map((middle) => (middle && isClear(middle) ? middle : undefined));
  if (first && second && faster(first) === faster(second)) {
    return `${faster(first)} was faster on both days: typically ${by(first)} in qualifying and ${by(second)} a lap in the race.`;
  }
  if (saturday && sunday && !first && !second) return "Too close to call, in qualifying and in the race.";
  const day = (name: string, clear: Middle | undefined, middle: Middle | null, unit: string) =>
    clear
      ? `${faster(clear)} was faster in ${name}, typically ${by(clear)}${unit}.`
      : `${name === "qualifying" ? "Qualifying" : "The race"} is too ${middle ? "close" : "early"} to call.`;
  const days = [day("qualifying", first, saturday, ""), day("the race", second, sunday, " a lap")];
  return (second && !first ? days.reverse() : days).join(" ");
}

/** Weekends each teammate was ahead. Level ones count for nobody. */
export function score(gaps: Readonly<Record<string, number>>): [first: number, second: number] {
  const all = Object.values(gaps);
  return [all.filter((gap) => gap < 0).length, all.filter((gap) => gap > 0).length];
}
