import type { Accuracy, Miss, ScoredForecast, SeasonPage } from "./schema.ts";
import { listed } from "./findings.ts";
import { ordinal } from "./story.ts";
import { isClear } from "./teams.ts";
import { VERSIONS } from "./versions.ts";

// How far off the last predictions were, in places a driver, beside guesses anyone could have made as the session started.
// The words name the prediction, never who made it, and never brag.

export type Scored = "race" | "qualifying";
type ByRound = { readonly [round: string]: number };

/** Each way to predict a session: its name in the chart, and in a sentence. */
const WAYS: Record<Scored, readonly (readonly [key: Exclude<keyof Accuracy, "by_checkpoint" | "forecasts">, name: string, said: string])[]> = {
  race: [
    ["ours", "Last prediction", "the last prediction"],
    ["qualifying_order", "Qualifying order", "the qualifying order"],
    ["last_five", "Last five races", "the average of the last five races"],
    ["last_one", "Last race", "the last race"],
  ],
  qualifying: [
    ["ours", "Last prediction", "the last prediction"],
    ["last_practice", "Last practice", "the last practice"],
    ["last_five", "Last five", "the average of the last five"],
    ["last_one", "Last qualifying", "the last qualifying"],
  ],
};

/** When in a normal or sprint weekend a prediction was made. */
const MADE = [
  ["PRE", "Pre-weekend", "the prediction before the weekend"],
  ["FP1", "After FP1", "the prediction after FP1"],
  ["SQ", "After sprint quali", "the prediction after sprint qualifying"],
  ["FP2", "After FP2", "the prediction after FP2"],
  ["FP3", "After FP3", "the prediction after FP3"],
  ["Q", "After qualifying", "the prediction after qualifying"],
] as const;

export const LAST = WAYS.race[0]![1];
export const accuracyOf = (season: SeasonPage, session: Scored): Accuracy =>
  session === "race" ? season.race_accuracy : season.qualifying_accuracy;

const capital = (words: string) => words[0]!.toUpperCase() + words.slice(1);
const roundsOf = (...all: { readonly [round: string]: unknown }[]) =>
  Object.keys(all[0]!)
    .filter((round) => all.every((one) => round in one))
    .sort((a, b) => Number(a) - Number(b));

/** An average, and the range that holds the true one 95% of the time. */
export type Average = { at: number; low: number; high: number };

const mean = (values: readonly number[]) => values.reduce((sum, value) => sum + value, 0) / values.length;
/** The variance of the mean of these values. */
const doubt = (values: readonly number[]) => {
  const centre = mean(values);
  return values.reduce((sum, value) => sum + (value - centre) ** 2, 0) / (values.length - 1) / values.length;
};
/** The 97.5% point of Student's t by its series in 1/df, right to 0.005 from five degrees of freedom on. */
export const student = (df: number) => {
  const z = 1.959964;
  return z + (z ** 3 + z) / (4 * df) + (5 * z ** 5 + 16 * z ** 3 + 3 * z) / (96 * df ** 2) + (3 * z ** 7 + 19 * z ** 5 + 17 * z ** 3 - 15 * z) / (384 * df ** 3);
};
const around = (at: number, half: number): Average => ({ at, low: at - half, high: at + half });

/** Nothing under six races: too few for a range. */
export function average(values: readonly number[]): Average | null {
  return values.length < 6 ? null : around(mean(values), student(values.length - 1) * Math.sqrt(doubt(values)));
}

/** How much an average moved from one set of races to another, by Welch's t. Give at least six of each. */
export function moved(from: readonly number[], to: readonly number[]): Average {
  const [a, b] = [doubt(from), doubt(to)];
  const df = (a + b) ** 2 / (a ** 2 / (from.length - 1) + b ** 2 / (to.length - 1));
  return around(mean(to) - mean(from), a + b ? student(df) * Math.sqrt(a + b) : 0);
}

/** One row per way to predict, best first, with the number to show: the average, or the last race's before there is one. */
export function ways(season: SeasonPage, session: Scored) {
  const accuracy = accuracyOf(season, session);
  const last = lastScored(season, session)?.round;
  const settled = average(Object.values(accuracy.ours));
  return WAYS[session]
    .map(([key, name]) => {
      const typical = average(Object.values(accuracy[key]));
      const value = settled ? typical?.at : accuracy[key][String(last)];
      return { name, by_round: accuracy[key], typical, value, number: value?.toFixed(1) ?? "–" };
    })
    .sort((a, b) => (a.value ?? Infinity) - (b.value ?? Infinity));
}

/** From zero to the largest miss in either session, so the two charts can be compared. */
export const oneScale = (rows: (session: Scored) => readonly { by_round: Readonly<Record<string, number>> }[]) => ({
  low: 0,
  high: Math.max(...[...rows("race"), ...rows("qualifying")].flatMap(({ by_round }) => Object.values(by_round))) + 0.4,
});

/** The last race with a prediction that could be scored. */
export const lastScored = (season: SeasonPage, session: Scored) =>
  season.races.findLast((race) => String(race.round) in accuracyOf(season, session).ours);

/** Which guesses the last prediction clearly beat, lost to or cannot be told apart from, race for race. */
export function verdict(season: SeasonPage, session: Scored) {
  const accuracy = accuracyOf(season, session);
  const sides = { better: [] as string[], worse: [] as string[], level: [] as string[] };
  for (const [key, , said] of WAYS[session]) {
    const gap = average(roundsOf(accuracy.ours, accuracy[key]).map((round) => accuracy.ours[round]! - accuracy[key][round]!));
    if (key === "ours" || !gap) continue;
    sides[!isClear(gap) ? "level" : gap.at < 0 ? "better" : "worse"].push(said);
  }
  return sides;
}

/** One sentence above the simple guesses. */
export function accuracyFinding(season: SeasonPage, session: Scored): string {
  const ours = average(Object.values(accuracyOf(season, session).ours));
  if (!lastScored(season, session)) return "No prediction to check yet.";
  if (!ours) return "Too early to compare: that takes six races.";
  const { better, worse, level } = verdict(season, session);
  if (!better.length && !worse.length) {
    const [best] = ways(season, session);
    if (best!.name === LAST) return "The last prediction was the closest, but too close to separate from the simple guesses.";
    const said = WAYS[session].find(([, name]) => name === best!.name)![2];
    return `${capital(said)} was ${best!.number} places off and the last prediction ${ours.at.toFixed(1)}, too close to separate.`;
  }
  const parts = [
    better.length && `clearly closer than ${listed(better)}`,
    worse.length && `clearly further off than ${listed(worse)}`,
    level.length && `too close to separate from ${listed(level)}`,
  ].filter((part) => typeof part === "string");
  return `The last prediction was ${listed(parts)}.`;
}

/** The races with a predicted winner. */
export const named = (season: SeasonPage) => season.races.filter((race) => race.favourite_won !== null);

/** How often the predicted winner won, beside the driver who was fastest in qualifying, over the same races. */
export function favouriteFinding(season: SeasonPage): string {
  const races = named(season);
  if (races.length === 0) return "No predicted winner to check yet.";
  const fastest = races.filter((race) => race.fastest_in_qualifying === race.winner).length;
  return `The predicted winner won ${season.favourites_won} of ${races.length} ${races.length === 1 ? "race" : "races"}. The driver fastest in qualifying won ${fastest}.`;
}

/** One line of the season chart: its name, how it reads in a sentence, and places off by round. */
export type Track = { key: string; name: string; said: string; by_round: ByRound };

const isSprint = (season: SeasonPage, round: string) => season.races.find((race) => String(race.round) === round)?.sprint ?? false;

/** Whether a later session could still have informed the last prediction, but none made then was saved. */
export function madeEarly(season: SeasonPage, session: Scored, round: string): boolean {
  const step = (code: string) => MADE.findIndex(([key]) => key === code);
  const made = step(accuracyOf(season, session).forecasts[round]?.after ?? "Q");
  return made >= 0 && made < step(session === "race" ? "Q" : isSprint(season, round) ? "SQ" : "FP3");
}

/** The races without a prediction to score, by the reason. */
export function missing(season: SeasonPage, session: Scored): string | undefined {
  const { ours } = accuracyOf(season, session);
  const byReason = new Map<string, string[]>();
  for (const race of season.races) {
    if (race.winner === null || String(race.round) in ours) continue;
    const reason = race.no_forecast_reason ?? "No prediction was saved in time.";
    byReason.set(reason, [...(byReason.get(reason) ?? []), race.place]);
  }
  return [...byReason].map(([reason, places]) => `${listed(places)}: ${reason[0]!.toLowerCase()}${reason.slice(1)}`).join(" ") || undefined;
}

/** Everything the season chart can show: the last prediction, the earlier ones, then the simple guesses. */
export function tracks(season: SeasonPage, session: Scored): Track[] {
  const accuracy = accuracyOf(season, session);
  const [ours, ...guesses] = WAYS[session].map(([key, name, said]) => ({ key, name, said, by_round: accuracy[key] }));
  const earlier = MADE.flatMap(([key, name, said]) => {
    const by_round = accuracy.by_checkpoint[key];
    // A race prediction made after qualifying is always the last one, so it is there already.
    return by_round && key !== "Q" ? [{ key, name, said, by_round }] : [];
  });
  return [ours!, ...earlier, ...guesses];
}

/** The simple guess that is hardest to beat, over the season so far. */
export const hardest = (season: SeasonPage, session: Scored): Track => {
  const best = ways(season, session).find(({ name }) => name !== LAST)!.name;
  return tracks(season, session).find(({ name }) => name === best)!;
};

/** The average of the last three races at each race. Nothing until there are three. */
export const smooth = (values: readonly (number | null)[]) =>
  values.map((_, index) => {
    const known = values.slice(0, index + 1).filter((value) => value !== null);
    return known.length < 3 ? null : mean(known.slice(-3));
  });

/** The straight line closest to these races, from the first to the last that is known. Nothing until there are six. */
export function straight(values: readonly (number | null)[]): (number | null)[] {
  const known = values.flatMap((value, index) => (value === null ? [] : [[index, value] as const]));
  if (known.length < 6) return values.map(() => null);
  const [x, y] = [mean(known.map(([at]) => at)), mean(known.map(([, value]) => value))];
  const slope = known.reduce((sum, [at, value]) => sum + (at - x) * (value - y), 0) / known.reduce((sum, [at]) => sum + (at - x) ** 2, 0);
  return values.map((_, index) => (index < known[0]![0] || index > known.at(-1)![0] ? null : y + slope * (index - x)));
}

/** In how many of their shared races one was closer to the result than the other: first half, then second. */
export function trendFinding(first: Track, second: Track): string {
  const both = roundsOf(first.by_round, second.by_round);
  if (both.length === 0) return "No race to compare.";
  const closer = (rounds: readonly string[]) => rounds.filter((round) => first.by_round[round]! < second.by_round[round]!).length || "none";
  const start = `${capital(first.said)} was closer than ${second.said} in`;
  if (both.length < 12) return `${start} ${closer(both)} of ${both.length} ${both.length === 1 ? "race" : "races"}.`;
  const half = Math.floor(both.length / 2);
  return `${start} ${closer(both.slice(0, half))} of the first ${half} races and ${closer(both.slice(half))} of the last ${both.length - half}.`;
}

/** Under this many places an average counts as steady. */
const STEADY = 0.2;

/**
 * Whether predictions came closer from the first half of the season to the second, and why. Races are not equally
 * hard, so the test is the gap to the best simple guess on the same races; the guess also shows how hard they were.
 */
export function change(season: SeasonPage, session: Scored): { way: "better" | "worse" | "steady"; title: string; text: string } {
  const [ours, guess] = [tracks(season, session)[0]!.by_round, hardest(season, session)];
  const rounds = roundsOf(ours, guess.by_round);
  const who = capital(session);
  const sessions = session === "race" ? "races" : "sessions";
  if (rounds.length < 12) return { way: "steady", title: `${who}: too early for a trend`, text: "That takes twelve races." };
  const half = Math.floor(rounds.length / 2);
  const halves = (of: (round: string) => number) => [rounds.slice(0, half).map(of), rounds.slice(half).map(of)] as const;
  const own = halves((round) => ours[round]!);
  const other = halves((round) => guess.by_round[round]!);
  const gap = moved(...halves((round) => ours[round]! - guess.by_round[round]!));
  const [ownMove, otherMove] = [mean(own[1]) - mean(own[0]), mean(other[1]) - mean(other[0])];
  const [way, title, why] = !isClear(gap)
    ? (["steady", "no clear change", "too little between the two to call a trend"] as const)
    : gap.at < 0
      ? ownMove > -STEADY
        ? (["steady", "steady while it got harder", "so the result got harder to predict and the predictions lost less"] as const)
        : (["better", "closer in the second half", otherMove > -STEADY ? `so easier ${sessions} do not explain it` : `so easier ${sessions} explain part of it`] as const)
      : ownMove < STEADY
        ? (["steady", "steady while it got easier", "so the result got easier to predict and the predictions gained less"] as const)
        : (["worse", "further off in the second half", otherMove < STEADY ? `so harder ${sessions} do not explain it` : `so harder ${sessions} explain part of it`] as const);
  const said = ([from, to]: readonly [number[], number[]]) => [mean(from).toFixed(1), mean(to).toFixed(1)];
  const [[a, b], [c, d]] = [said(own), said(other)];
  const parts = [rounds.slice(0, half), rounds.slice(half)];
  const informed = parts.map((some) => (session === "race" ? some.filter((round) => !madeEarly(season, "race", round)).length : 0));
  const out = parts.map((some) => mean(some.map((round) => season.race_accuracy.forecasts[round]?.out.length ?? 0)).toFixed(1));
  const also = [
    session === "race" && out[0] !== out[1] && `cars that retired, did not start or were disqualified went from ${out[0]} to ${out[1]} a race`,
    // A prediction that has seen qualifying knows more, so more of them in one half is part of the reason.
    informed[0] !== informed[1] && `races predicted after qualifying went from ${informed[0]} to ${informed[1]}`,
  ].filter((part) => typeof part === "string");
  return {
    way,
    title: `${who}: ${title}`,
    text:
      `${a} places off in the first ${half} races, ${b} in the last ${rounds.length - half}. The best simple guess, ${guess.said}, went from ${c} to ${d}, ${why}.` +
      (also.length ? ` What else changed: ${listed(also)}.` : ""),
  };
}

/** Every model version of the season, what it changed, and the first race whose last prediction it made, if any. */
export function versions(season: SeasonPage, session: Scored): { version: string; what: string; round?: string }[] {
  const { forecasts } = accuracyOf(season, session);
  const first = new Map<string, string>();
  for (const round of roundsOf(forecasts)) {
    const { model_version: version } = forecasts[round]!;
    if (version && !first.has(version)) first.set(version, round);
  }
  const at = VERSIONS.flatMap(([version], index) => (first.has(version) ? [index] : []));
  // Versions between two that served are part of the story, even when none of their predictions was the last one.
  const known = at.length ? VERSIONS.slice(at[0], at.at(-1)! + 1) : [];
  const other = [...first.keys()].filter((version) => !known.some(([one]) => one === version)).map((version) => [version, ""] as const);
  return [...known, ...other].map(([version, what]) => ({ version, what, round: first.get(version) }));
}

const middle = (values: readonly number[]) => [...values].sort((a, b) => a - b)[Math.floor(values.length / 2)] ?? 0;
/** This many above the season's middle race is unusual. */
const UNUSUAL = 2;
/** From this many cars on wet tyres it was a wet session, not a gamble by a few. */
const WET = 5;

/** What the last practice said about a driver the prediction got wrong. Close means within three places of where they qualified. */
const saw = (miss: Miss) => miss.practice !== null && Math.abs(miss.practice - miss.position) <= 3 && Math.abs(miss.predicted - miss.position) >= 5;

const ENDED = { retired: ["retired", "retired"], not_started: ["did not start", "did not start"], disqualified: ["was disqualified", "were disqualified"] } as const;

/** Cars without a finish, each way in its own words: "3 cars retired and 4 did not start". */
function ended(out: ScoredForecast["out"]): string[] {
  const all = (["retired", "not_started", "disqualified"] as const).map((finish) => [finish, out.filter((car) => car.finish === finish).length] as const);
  return all.filter(([, count]) => count > 0).map(([finish, count], index) => `${count}${index ? "" : count === 1 ? " car" : " cars"} ${ENDED[finish][count === 1 ? 0 : 1]}`);
}

/** What happened in a session that the last prediction did not see coming. */
export function why(season: SeasonPage, session: Scored, round: string): string[] {
  const { forecasts } = accuracyOf(season, session);
  const one = forecasts[round];
  if (!one) return [];
  const name = ({ driver }: Miss) => season.names[driver] ?? driver;
  const usual = (of: (forecast: ScoredForecast) => number) => middle(Object.values(forecasts).map(of));
  const [worst] = one.misses;
  const said: (string | false | undefined)[] = [];
  if (session === "race") {
    const gone = one.out.length;
    const usualGone = usual(({ out }) => out.length);
    const front = one.out.filter(({ predicted }) => predicted <= 10);
    const slow = one.neutral_laps ?? 0;
    const usualSlow = usual(({ neutral_laps }) => neutral_laps ?? 0);
    said.push(
      (gone >= usualGone + UNUSUAL || front.length > 0) &&
        `${listed(ended(one.out))}${gone >= usualGone + UNUSUAL ? `, against the usual ${usualGone}${ended(one.out).length > 1 ? " in all" : ""}` : ""}.` +
          (front.length ? ` From the predicted top ten: ${listed(front.map(name))}.` : ""),
      one.red_flag && "A red flag stopped the race.",
      slow >= usualSlow + UNUSUAL && `${slow} laps ran behind a (virtual) safety car${one.red_flag ? " or under the red flag" : ""}, against the usual ${usualSlow}.`,
      one.wet_cars >= WET && `Rain: ${one.wet_cars} cars used wet tyres.`,
      worst && `Biggest miss among the finishers: ${name(worst)}, predicted ${ordinal(worst.predicted)}, came ${ordinal(worst.position)}.`,
    );
    return said.filter((line) => typeof line === "string");
  }
  const guide = isSprint(season, round) ? "sprint qualifying" : "practice";
  const shown = one.misses.filter(saw).slice(0, 2);
  shown.forEach((miss, index) =>
    said.push(
      `${index ? "So had" : `${capital(guide)} had shown it:`} ${name(miss)}${index ? ":" : " was"} ${ordinal(miss.practice!)} there, then qualified ${ordinal(miss.position)}. Predicted: ${ordinal(miss.predicted)}.`,
    ),
  );
  for (const miss of one.misses) {
    if (shown.includes(miss)) continue;
    if (one.no_time.includes(miss.driver)) said.push(`${name(miss)} set no time when it counted and came ${ordinal(miss.position)}. Predicted: ${ordinal(miss.predicted)}.`);
    else if (miss === worst)
      said.push(
        `${name(miss)} qualified ${ordinal(miss.position)}. Predicted: ${ordinal(miss.predicted)}.` +
          (miss.practice === null ? "" : ` ${capital(guide)} had ${ordinal(miss.practice)}, so ${Math.abs(miss.practice - miss.position) > 3 ? "it missed this too" : "it was closer"}.`),
      );
  }
  said.push(one.red_flag && "A red flag interrupted it.", one.wet_cars >= WET && `Rain: ${one.wet_cars} cars used wet tyres.`);
  return said.filter((line) => typeof line === "string");
}

/** The races furthest off in a session, and what happened in each. */
export function worst(season: SeasonPage, session: Scored, count = 3) {
  const { ours } = accuracyOf(season, session);
  return roundsOf(ours)
    .sort((a, b) => ours[b]! - ours[a]!)
    .slice(0, count)
    .map((round) => {
      const race = season.races.find((one) => String(one.round) === round)!;
      return { race, off: `${ours[round]!.toFixed(1)} places off`, reasons: why(season, session, round) };
    });
}

/** The page's opening: how far off predictions were, and whether that beat a simple guess. Whether they came closer stands below it. */
export function accuracyStory(season: SeasonPage): { headline: string; lead: string } {
  const [race, qualifying] = [season.race_accuracy.ours, season.qualifying_accuracy.ours].map((one) => average(Object.values(one)));
  const last = lastScored(season, "race");
  if (!last) return { headline: "No race prediction to check yet", lead: "The first check comes with the first predicted race." };
  if (!race) {
    return {
      headline: `The race prediction was ${season.race_accuracy.ours[String(last.round)]!.toFixed(1)}\u00a0places off in ${last.place}`,
      lead: "That is the average driver. Whether it beats a simple guess takes six races to say.",
    };
  }
  const sessions = ["qualifying", "race"] as const;
  const beat = verdict(season, "race");
  // The best of the simple guesses that were clearly ahead, in each session where one was.
  const lost = sessions.flatMap((session) => {
    const { worse } = verdict(season, session);
    const best = ways(season, session).flatMap(({ name }) => WAYS[session].filter(([, one, said]) => one === name && worse.includes(said)))[0];
    return best ? [`${best[2]} for ${session === "race" ? "the race" : "qualifying"}`] : [];
  });
  return {
    headline: qualifying
      ? `Predictions were ${qualifying.at.toFixed(1)}\u00a0places off in qualifying, ${race.at.toFixed(1)} in the race`
      : `Race predictions were ${race.at.toFixed(1)}\u00a0places off`,
    lead:
      "That is the average driver over the season. " +
      (lost.length
        ? `A simple guess still did better: ${listed(lost)}.`
        : beat.level.length
          ? `For the race they have not clearly beaten a simple guess such as ${beat.level[0]} yet.`
          : "For the race they were clearly closer than every simple guess."),
  };
}

/** Predictions as a normal weekend went on, over the races that have every one of them. */
export function weekend(season: SeasonPage, session: Scored) {
  const { by_checkpoint } = accuracyOf(season, session);
  const steps = MADE.filter(([key]) => key !== "SQ" && (key !== "Q" || session === "race"));
  const rounds = roundsOf(...steps.map(([key]) => by_checkpoint[key] ?? {}));
  const rows = steps.map(([key, name]) => {
    const by_round = Object.fromEntries(rounds.map((round) => [round, by_checkpoint[key]![round]!]));
    const typical = average(Object.values(by_round));
    return { name, by_round, typical, number: (typical?.at ?? by_round[rounds.at(-1)!])?.toFixed(1) ?? "–" };
  });
  return { rounds, rows };
}

/** Whether predictions got closer from the start of a weekend to its end, race for race. */
export function weekendFinding(season: SeasonPage, session: Scored): string {
  const { rounds, rows } = weekend(season, session);
  const [start, end] = [rows[0]!, rows.at(-1)!];
  const gain = average(rounds.map((round) => end.by_round[round]! - start.by_round[round]!));
  if (!gain) return rounds.length ? "Too early to compare: that takes six races." : "No full weekend to compare yet.";
  const from = `${start.number} places off before the weekend, ${end.number} ${end.name.toLowerCase().replace("fp", "FP")}`;
  if (!isClear(gain)) return `${from}: too close to separate.`;
  return `${from}: clearly ${gain.at < 0 ? "closer" : "further off"}.`;
}
