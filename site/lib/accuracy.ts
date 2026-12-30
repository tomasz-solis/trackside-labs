import type { Accuracy, Miss, RacePage, ScoredForecast, SeasonPage, SeasonRace } from "./schema.ts";
import { listed } from "./findings.ts";
import { ordinal } from "./story.ts";
import { isClear } from "./teams.ts";
import { VERSIONS } from "./versions.ts";

// How far off predictions were, in places a driver, beside guesses anyone could have made at the same time.
// The words name the prediction, never who made it, and never brag.

export type Scored = "race" | "qualifying";

/** Each way to predict a session: its name in the chart, and in a sentence. */
const WAYS: Record<Scored, readonly (readonly [key: Exclude<keyof Accuracy, "by_checkpoint" | "forecasts">, name: string, said: string])[]> = {
  race: [
    ["ours", "Prediction", "the prediction"],
    ["last_five", "Last five races", "the average of the last five races"],
    ["last_one", "Last race", "the last race"],
  ],
  qualifying: [
    ["ours", "Prediction", "the prediction"],
    ["last_practice", "Last practice", "the last practice"],
    ["last_five", "Last five", "the average of the last five"],
    ["last_one", "Last qualifying", "the last qualifying"],
  ],
};

/**
 * When a prediction was made. Practice is the most any of them has seen: predicting from that alone is the challenge
 * (Tomasz, 2026-12-30), so predictions made after sprint qualifying or qualifying are left out.
 */
export const MOMENTS = [
  ["PRE", "Pre-weekend"],
  ["FP1", "After FP1"],
  ["FP2", "After FP2"],
  ["FP3", "After FP3"],
] as const;
export type Moment = (typeof MOMENTS)[number][0];

export const OWN = WAYS.race[0]![1];
export const accuracyOf = (season: SeasonPage, session: Scored): Accuracy =>
  session === "race" ? season.race_accuracy : season.qualifying_accuracy;

/** How far off the average of the last few results was, ranking the predicted drivers. It knows only results from before the weekend. */
function guessed(pages: readonly RacePage[], code: "R" | "Q", page: RacePage, moment: Moment, count: number): number | null {
  // A sprint session tells as much about the next one as its full-length twin.
  const known = pages
    .filter(({ round }) => round < page.round)
    .sort((a, b) => a.round - b.round)
    .flatMap(({ results }) => [results[code === "R" ? "SPRINT" : "SQ"], results[code]])
    .filter((rows) => rows !== undefined)
    .slice(-count)
    .map((rows) => new Map(rows.map(({ driver, position }) => [driver, position])));
  const result = new Map(page.results[code]!.map(({ driver, position }) => [driver, position]));
  const usual = (driver: string) => {
    const places = known.flatMap((one) => one.get(driver) ?? []);
    return places.length ? mean(places) : Infinity;
  };
  // Drivers level on average, and new ones, stand in the order of the prediction.
  const predicted = page.forecasts.find(({ session, after }) => session === code && after === moment)!.rows.toSorted((a, b) => a.position - b.position);
  const ranked = predicted.map(({ driver }) => ({ driver, at: usual(driver) })).sort((a, b) => (a.at === b.at ? 0 : a.at - b.at));
  const misses = ranked.flatMap(({ driver }, index) => (result.has(driver) ? [Math.abs(index + 1 - result.get(driver)!)] : []));
  return known.length && misses.length ? Math.round(mean(misses) * 100) / 100 : null;
}

/** What a session's predictions made at one moment missed, beside the simple guesses for the same races. */
function accuracyAt(season: SeasonPage, pages: readonly RacePage[], session: Scored, moment: Moment): Accuracy {
  const all = accuracyOf(season, session);
  const ours = all.by_checkpoint[moment] ?? {};
  const code = session === "race" ? "R" : "Q";
  const same = (guess: Record<string, number>) => Object.fromEntries(Object.entries(guess).filter(([round]) => round in ours));
  // The published guesses may use the sprint of the same weekend, which these predictions never saw.
  const last = (count: number) =>
    Object.fromEntries(
      pages.flatMap((page) => {
        const off = String(page.round) in ours ? guessed(pages, code, page, moment, count) : null;
        return off === null ? [] : [[String(page.round), off]];
      }),
    );
  const forecasts = Object.fromEntries(
    Object.keys(ours).map((round): [string, ScoredForecast] => {
      const page = pages.find((one) => String(one.round) === round)!;
      const forecast = page.forecasts.find((one) => one.session === code && one.after === moment)!;
      const result = new Map(page.results[code]!.map(({ driver, position }) => [driver, position]));
      const finish = new Map(page.cars.map((car) => [car.driver, car.finish]));
      const rows = forecast.rows.flatMap(({ driver, position: predicted }) => {
        const position = result.get(driver);
        // Only a prediction made after the last practice could have listened to it.
        const heard = session === "qualifying" && moment === "FP3" ? page.practice_order.indexOf(driver) + 1 : 0;
        return position === undefined ? [] : [{ driver, predicted, position, practice: heard || null }];
      });
      const out = rows.flatMap((row) => {
        const how = finish.get(row.driver);
        return session === "race" && how && how !== "finished" && how !== "lapped" ? [{ ...row, finish: how }] : [];
      });
      const misses = rows
        .filter((row) => row.predicted !== row.position && !out.some(({ driver }) => driver === row.driver))
        .sort((a, b) => Math.abs(b.predicted - b.position) - Math.abs(a.predicted - a.position))
        .slice(0, 3);
      return [round, { ...all.forecasts[round]!, after: moment, model_version: forecast.model_version, misses, out }];
    }),
  );
  return {
    ...all,
    ours,
    forecasts,
    last_five: last(5),
    last_one: last(1),
    // Nobody knew the order of the last practice before it was over.
    last_practice: moment === "FP3" ? same(all.last_practice) : {},
  };
}

/** The season as the predictions made at one moment saw it. Every rule below then speaks of those predictions only. */
export function madeAt(season: SeasonPage, pages: readonly RacePage[], moment: Moment): SeasonPage {
  const races = season.races.map((race) => {
    const forecast = pages.find(({ round }) => round === race.round)?.forecasts.find((one) => one.session === "R" && one.after === moment);
    const favourite = forecast?.rows.find(({ position }) => position === 1)?.driver ?? null;
    return {
      ...race,
      favourite,
      favourite_won: favourite && race.winner ? favourite === race.winner : null,
      no_forecast_reason:
        race.no_forecast_reason ?? (race.sprint && (moment === "FP2" || moment === "FP3") ? "Sprint weekends have no FP2 or FP3." : null),
    };
  });
  return {
    ...season,
    races,
    favourites_won: races.filter(({ favourite_won }) => favourite_won).length,
    favourites_named: races.filter(({ favourite_won }) => favourite_won !== null).length,
    race_accuracy: accuracyAt(season, pages, "race", moment),
    qualifying_accuracy: accuracyAt(season, pages, "qualifying", moment),
  };
}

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

/** One row per way to predict, best first, with the number to show: the average, or the last race's before there is one. */
export function ways(season: SeasonPage, session: Scored) {
  const accuracy = accuracyOf(season, session);
  const last = lastScored(season, session)?.round;
  const settled = average(Object.values(accuracy.ours));
  return WAYS[session]
    .filter(([key]) => key === "ours" || Object.keys(accuracy[key]).length > 0)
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

/** Which guesses the predictions clearly beat, lost to or cannot be told apart from, race for race. */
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
    if (best!.name === OWN) return "The prediction was the closest, but too close to separate from the simple guesses.";
    const said = WAYS[session].find(([, name]) => name === best!.name)![2];
    return `${capital(said)} was ${best!.number} places off and the prediction ${ours.at.toFixed(1)}, too close to separate.`;
  }
  const parts = [
    better.length && `clearly closer than ${listed(better)}`,
    worse.length && `clearly further off than ${listed(worse)}`,
    level.length && `too close to separate from ${listed(level)}`,
  ].filter((part) => typeof part === "string");
  return `The prediction was ${listed(parts)}.`;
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

/** Under this many places two halves of a season count as the same. */
const STEADY = 0.2;

/** One session's heading and the sentence under it: how far off, and whether later races were closer than earlier ones. */
export function sessionFinding(season: SeasonPage, session: Scored): { title: string; text: string } {
  const { ours, forecasts } = accuracyOf(season, session);
  const [rounds, last, who] = [roundsOf(ours), lastScored(season, session), capital(session)];
  if (!last) return { title: `${who}: no prediction yet`, text: "The first check comes with the first predicted race." };
  if (rounds.length < 6) return { title: `${who}: ${ours[String(last.round)]!.toFixed(1)}\u00a0places off in ${last.place}`, text: "An average takes six races." };
  const title = `${who}: ${mean(Object.values(ours)).toFixed(1)}\u00a0places off`;
  if (rounds.length < 12) return { title, text: "Whether predictions get closer takes twelve races to say." };
  const half = Math.floor(rounds.length / 2);
  const parts = [rounds.slice(0, half), rounds.slice(half)];
  const [early, late] = parts.map((some) => mean(some.map((round) => ours[round]!)));
  const [before, after] = parts.map((some) => mean(some.map((round) => forecasts[round]!.out.length)).toFixed(1));
  const way = Math.abs(late! - early!) < STEADY ? "About the same in both halves" : late! < early! ? "Closer in the later races" : "Further off in the later races";
  return {
    title,
    text:
      `${way}: ${early!.toFixed(1)} places off in the first ${half} races, ${late!.toFixed(1)} in the last ${rounds.length - half}.` +
      // Cars out of the race are the largest part of a miss nobody could see coming.
      (session === "race" && before !== after ? ` Cars out of the race went from ${before} to ${after} a race.` : ""),
  };
}

/** Every model version of the season, what it changed, and the first race it predicted, if any. */
export function versions(season: SeasonPage, session: Scored): { version: string; what: string; round?: string }[] {
  const { forecasts } = accuracyOf(season, session);
  const first = new Map<string, string>();
  for (const round of roundsOf(forecasts)) {
    const { model_version: version } = forecasts[round]!;
    if (version && !first.has(version)) first.set(version, round);
  }
  const at = VERSIONS.flatMap(([version], index) => (first.has(version) ? [index] : []));
  // Versions between two that served are part of the story, even when no race here used them.
  const known = at.length ? VERSIONS.slice(at[0], at.at(-1)! + 1) : [];
  const other = [...first.keys()].filter((version) => !known.some(([one]) => one === version)).map((version) => [version, ""] as const);
  return [...known, ...other].map(([version, what]) => ({ version, what, round: first.get(version) }));
}

/** The races a chart of one moment has room for: a sprint weekend has no FP2 or FP3, so nothing is missing there. */
export const racesAt = (season: SeasonPage, moment: Moment) =>
  season.races.filter(({ sprint }) => !(sprint && (moment === "FP2" || moment === "FP3")));

/** This many races make one point of the thick line: one race alone is mostly luck. */
const RUN = 5;

/** The season as a line: what each race missed, and the average of the last five predicted ones. */
export function trend(season: SeasonPage, session: Scored, races: readonly SeasonRace[]) {
  const { ours } = accuracyOf(season, session);
  const values = races.map(({ round }) => ours[round] ?? null);
  const line = values.map((_, index) => {
    // A race without a prediction leaves the average where it was.
    const known = values.slice(0, index + 1).filter((value) => value !== null);
    return known.length < RUN ? null : mean(known.slice(-RUN));
  });
  const from = new Map(versions(season, session).flatMap(({ version, round }) => (round ? [[round, version] as const] : [])));
  return {
    races: races.map(({ slug, place }) => ({ slug, place })),
    values,
    line,
    notes: races.map(({ round, no_forecast_reason }, index) =>
      values[index] === null ? [no_forecast_reason ?? "No prediction was saved in time."] : why(season, session, String(round)),
    ),
    marks: races.flatMap(({ round }, index) => (from.has(String(round)) ? [{ at: index + 1, text: from.get(String(round))! }] : [])),
  };
}
export type TrendData = ReturnType<typeof trend>;

/** Where the thick line starts and where it ends. */
export function trendFinding({ line }: Pick<TrendData, "line">): string {
  const known = line.filter((value) => value !== null);
  if (known.length < 2) return "The trend starts after six predicted races.";
  return `The average of five races went from ${known[0]!.toFixed(1)} to ${known.at(-1)!.toFixed(1)} places off.`;
}

/** One driver in one session: where predicted, where they came, and whether the car was out of the race. */
export type Called = readonly [driver: string, predicted: number, position: number | null, out: boolean];
/** One race: null where no prediction was saved. */
export type Call = { place: string; rows: Called[] | null };

/** Every driver's prediction and result, race by race, for the predictions made at one moment. */
export function calls(races: readonly SeasonRace[], pages: readonly RacePage[], session: Scored, moment: Moment): Call[] {
  const code = session === "race" ? "R" : "Q";
  return races.map(({ round, place }) => {
    const page = pages.find((one) => one.round === round);
    const forecast = page?.forecasts.find((one) => one.session === code && one.after === moment);
    const result = page?.results[code];
    if (!forecast || !result) return { place, rows: null };
    const position = new Map(result.map((row) => [row.driver, row.position]));
    const out = new Set(page.cars.filter(({ finish }) => session === "race" && finish !== "finished" && finish !== "lapped").map(({ driver }) => driver));
    const rows = forecast.rows.toSorted((a, b) => a.position - b.position);
    return { place, rows: rows.map((row): Called => [row.driver, row.position, position.get(row.driver) ?? null, out.has(row.driver)]) };
  });
}

/** One row per driver, the easiest to predict first. An average takes six races the car finished; drivers without one come last. */
export function gridOf(calls: readonly Call[]) {
  const drivers = [...new Set(calls.toReversed().flatMap(({ rows }) => rows?.map(([driver]) => driver) ?? []))];
  return drivers
    .map((driver) => {
      const cells = calls.map(({ rows }) => rows?.find((row) => row[0] === driver && row[2] !== null) ?? null);
      const misses = cells.flatMap((cell) => (cell && !cell[3] ? [Math.abs(cell[1] - cell[2]!)] : []));
      return { driver, cells, average: misses.length < 6 ? null : mean(misses) };
    })
    .sort((a, b) => (a.average ?? 99) - (b.average ?? 99));
}

/** Who was the easiest to predict, and who the hardest. */
export function gridFinding(calls: readonly Call[], names: Record<string, string>): string {
  const known = gridOf(calls).filter(({ average }) => average !== null);
  if (known.length < 2) return "Who is easy to predict takes six races to say.";
  const [first, last] = [known[0]!, known.at(-1)!];
  const said = ({ driver, average }: (typeof known)[number]) => `${names[driver] ?? driver}, ${average!.toFixed(1)}\u00a0places off on average`;
  return `Easiest to predict: ${said(first)}. Hardest: ${said(last)}.`;
}

/** A cell of the grid in words. */
export const places = ([, predicted, position, out]: Called) =>
  `predicted ${ordinal(predicted)}, ${out ? "out of the race" : `came ${ordinal(position!)}`}`;

/** How many drivers a prediction had nearly right. Cars out of the race say nothing about it. */
export function closeFinding(rows: readonly Called[]): string {
  const finished = rows.filter(([, , position, out]) => position !== null && !out);
  const close = finished.filter(([, predicted, position]) => Math.abs(predicted - position!) <= 2).length;
  const out = rows.filter((row) => row[3]).length;
  return `${close} of ${finished.length} drivers within two places.${out ? ` ${out} out of the race.` : ""}`;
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

/** What happened in a session that the prediction did not see coming. */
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
  const shown = one.misses.filter(saw).slice(0, 2);
  shown.forEach((miss, index) =>
    said.push(
      `${index ? "So had" : "Practice had shown it:"} ${name(miss)}${index ? ":" : " was"} ${ordinal(miss.practice!)} there, then qualified ${ordinal(miss.position)}. Predicted: ${ordinal(miss.predicted)}.`,
    ),
  );
  for (const miss of one.misses) {
    if (shown.includes(miss)) continue;
    if (one.no_time.includes(miss.driver)) said.push(`${name(miss)} set no time when it counted and came ${ordinal(miss.position)}. Predicted: ${ordinal(miss.predicted)}.`);
    else if (miss === worst)
      said.push(
        `${name(miss)} qualified ${ordinal(miss.position)}. Predicted: ${ordinal(miss.predicted)}.` +
          (miss.practice === null ? "" : ` Practice had ${ordinal(miss.practice)}, so ${Math.abs(miss.practice - miss.position) > 3 ? "it missed this too" : "it was closer"}.`),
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

/** The page's opening: how far off predictions were, and whether that beat a simple guess. Give it one moment's season. */
export function accuracyStory(season: SeasonPage): { headline: string; lead: string } {
  const [race, qualifying] = [season.race_accuracy.ours, season.qualifying_accuracy.ours].map((one) => average(Object.values(one)));
  const last = lastScored(season, "race");
  if (!last) return { headline: "No race prediction to check yet", lead: "The first check comes with the first predicted race." };
  if (!race) {
    return {
      headline: `The pre-weekend race prediction was ${season.race_accuracy.ours[String(last.round)]!.toFixed(1)}\u00a0places off in ${last.place}`,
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
      ? `Pre-weekend predictions were ${qualifying.at.toFixed(1)}\u00a0places off in qualifying, ${race.at.toFixed(1)} in the race`
      : `Pre-weekend race predictions were ${race.at.toFixed(1)}\u00a0places off`,
    lead:
      "That is the average driver over the season. " +
      (lost.length
        ? `A simple guess still did better: ${listed(lost)}.`
        : beat.level.length
          ? `${qualifying ? "They" : "For the race they"} have not clearly beaten a simple guess such as ${beat.level[0]} yet.`
          : "For the race they were clearly closer than every simple guess."),
  };
}

/** Predictions as practice went on, over the races that have every one of them. */
export function weekend(season: SeasonPage, session: Scored) {
  const { by_checkpoint } = accuracyOf(season, session);
  const rounds = roundsOf(...MOMENTS.map(([key]) => by_checkpoint[key] ?? {}));
  const rows = MOMENTS.map(([key, name]) => {
    const by_round = Object.fromEntries(rounds.map((round) => [round, by_checkpoint[key]![round]!]));
    const typical = average(Object.values(by_round));
    return { name, by_round, typical, number: (typical?.at ?? by_round[rounds.at(-1)!])?.toFixed(1) ?? "–" };
  });
  return { rounds, rows };
}

/** Whether practice brought predictions closer, race for race. */
export function weekendFinding(season: SeasonPage, session: Scored): string {
  const { rounds, rows } = weekend(season, session);
  const [start, end] = [rows[0]!, rows.at(-1)!];
  const gain = average(rounds.map((round) => end.by_round[round]! - start.by_round[round]!));
  if (!gain) return rounds.length ? "Too early to compare: that takes six races." : "No full weekend to compare yet.";
  const from = `${start.number} places off before the weekend, ${end.number} ${end.name.toLowerCase().replace("fp", "FP")}`;
  if (!isClear(gain)) return `${from}: too close to separate.`;
  return `${from}: clearly ${gain.at < 0 ? "closer" : "further off"}.`;
}
