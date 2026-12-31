import "./sample.ts";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";
import {
  accuracyFinding, accuracyOf, accuracyStory, average, calls, closeFinding, favouriteFinding, gridFinding, gridOf, madeAt, missing, MOMENTS, racesAt,
  sessionFinding, student, trend, trendFinding, versions, ways, weekend, type Call,
  weekendFinding, why, worst,
} from "../lib/accuracy.ts";
import { race, season as published } from "../lib/data.ts";
import type { RacePage, SeasonPage } from "../lib/schema.ts";
import { VERSIONS } from "../lib/versions.ts";

const misses = (values: number[]) => Object.fromEntries(values.map((value, index) => [String(index + 1), value]));
const none = { ours: {}, qualifying_order: {}, last_practice: {}, last_five: {}, last_one: {}, by_checkpoint: {}, forecasts: {} };
const season = (ours: number[], five: number[], one: number[]) =>
  ({
    names: { VER: "Max Verstappen", LEC: "Charles Leclerc" },
    races: ours.map((_, index) => ({
      round: index + 1, place: `Race ${index + 1}`, winner: "VER", favourite_won: index % 2 === 0, fastest_in_qualifying: "VER",
      sprint: false, no_forecast_reason: null,
    })),
    favourites_won: Math.ceil(ours.length / 2),
    race_accuracy: { ...none, ours: misses(ours), last_five: misses(five), last_one: misses(one) },
    qualifying_accuracy: none,
  }) as unknown as SeasonPage;

const ours = [3, 2, 4, 3, 2, 4];
const mixed = season(ours, [2, 1, 3, 2, 1, 3], [5, 4, 6, 5, 4, 6]);

test("the best way to predict comes first, the predictions not favoured", () => {
  assert.deepEqual(ways(mixed, "race").map(({ name, number }) => `${name} ${number}`), [
    "Last five races 2.0", "Prediction 3.0", "Last race 5.0",
  ]);
});

test("each simple guess is called better, worse or level race for race", () => {
  assert.equal(
    accuracyFinding(mixed, "race"),
    "The prediction was clearly closer than the last race and clearly further off than the average of the last five races.",
  );
  const near = season(ours, [2, 3, 3, 4, 1, 1], [4, 3, 4, 2, 3, 4]);
  assert.equal(accuracyFinding(near, "race"), "The average of the last five races was 2.3 places off and the prediction 3.0, too close to separate.");
  assert.equal(accuracyFinding(season(ours, ours, ours), "race"), "The prediction was the closest, but too close to separate from the simple guesses.");
});

test("the opening says so when a simple guess did as well or better", () => {
  assert.equal(accuracyStory(mixed).headline, "Pre-weekend race predictions were 3.0\u00a0places off");
  assert.match(accuracyStory(mixed).lead, /A simple guess still did better: the average of the last five races for the race\.$/);
  assert.match(accuracyStory(season(ours, ours, ours)).lead, /For the race they have not clearly beaten a simple guess such as the average of the last five races yet\.$/);
  const far = [5, 4, 6, 5, 4, 6];
  assert.match(accuracyStory(season(ours, far, far)).lead, /For the race they were clearly closer than every simple guess\.$/);
});

test("before six races it speaks of the last one, and before any it says there is none", () => {
  const early = season([3, 2.6], [2, 2], [4, 4]);
  assert.equal(accuracyStory(early).headline, "The pre-weekend race prediction was 2.6\u00a0places off in Race 2");
  assert.equal(accuracyFinding(early, "race"), "Too early to compare: that takes six races.");
  assert.equal(ways(early, "race")[0]!.number, "2.0");
  assert.deepEqual(sessionFinding(early, "race"), { title: "Race: 2.6\u00a0places off in Race 2", text: "An average takes six races." });
  const empty = season([], [], []);
  assert.equal(sessionFinding(empty, "race").title, "Race: no prediction yet");
  assert.equal(accuracyStory(empty).headline, "No race prediction to check yet");
  assert.equal(accuracyFinding(empty, "race"), "No prediction to check yet.");
  assert.equal(favouriteFinding(empty), "No predicted winner to check yet.");
});

test("the predicted winner stands beside the driver fastest in qualifying", () => {
  assert.equal(favouriteFinding(mixed), "The predicted winner won 3 of 6 races. The driver fastest in qualifying won 6.");
});

test("a session says how far off it was, and whether later races were closer", () => {
  const halves = (first: number, last: number) => season([...Array(6).fill(first), ...Array(6).fill(last)], [], []);
  const made = (all: SeasonPage) => {
    all.race_accuracy.forecasts = Object.fromEntries(all.races.map(({ round }) => [round, { ...calm, out: round === 1 ? [gone("LEC", 2, 22)] : [] }]));
    return sessionFinding(all, "race");
  };
  const closer = made(halves(4, 3));
  assert.equal(closer.title, "Race: 3.5\u00a0places off");
  assert.equal(closer.text, "Closer in the later races: 4.0 places off in the first 6 races, 3.0 in the last 6. Cars out of the race went from 0.2 to 0.0 a race.");
  assert.match(made(halves(3, 4)).text, /^Further off in the later races/);
  assert.match(made(halves(3, 3.1)).text, /^About the same in both halves/);
  assert.match(sessionFinding(mixed, "race").text, /twelve races/);
});

test("a moment in the weekend brings only its own predictions, and none that saw qualifying", () => {
  const all = published(2026);
  const pages: RacePage[] = all.races.map(({ slug }) => race(slug));
  assert.deepEqual(MOMENTS.map(([key]) => key), ["PRE", "FP1", "FP2", "FP3"]);
  for (const [moment] of MOMENTS) {
    const one = madeAt(all, pages, moment);
    for (const session of ["race", "qualifying"] as const) {
      const { ours, forecasts, last_five, last_practice } = accuracyOf(one, session);
      assert.deepEqual(ours, accuracyOf(all, session).by_checkpoint[moment] ?? {});
      assert.deepEqual(Object.keys(forecasts), Object.keys(ours));
      assert.ok(Object.keys(last_five).every((round) => round in ours));
      if (moment !== "FP3") assert.deepEqual(last_practice, {});
      for (const [round, { model_version, misses, out }] of Object.entries(forecasts)) {
        const page = pages.find((one) => String(one.round) === round)!;
        const saved = page.forecasts.find((one) => one.after === moment && one.session === (session === "race" ? "R" : "Q"))!;
        assert.equal(model_version, saved.model_version);
        for (const { driver, predicted } of [...misses, ...out]) assert.equal(saved.rows.find((row) => row.driver === driver)!.position, predicted);
      }
    }
    for (const { round, favourite } of one.races) {
      const saved = pages.find((page) => page.round === round)!.forecasts.find((one) => one.after === moment && one.session === "R");
      assert.equal(favourite, saved?.rows.find(({ position }) => position === 1)?.driver ?? null);
    }
  }
});

test("the season line averages the last five predicted races and holds still over a race without one", () => {
  const all = season([5, 4, 3, 2, 1, 6, 0], [], []);
  delete (all.race_accuracy.ours as Record<string, number>)["6"];
  const { values, line, notes } = trend(all, "race", all.races);
  assert.deepEqual(values, [5, 4, 3, 2, 1, null, 0]);
  assert.deepEqual(line, [null, null, null, null, 3, 3, 2]);
  assert.equal(trendFinding({ line }), "The average of five races went from 3.0 to 2.0 places off.");
  assert.match(trendFinding({ line: line.slice(0, 5) }), /six predicted races/);
  assert.deepEqual(notes[5], ["No prediction was saved in time."]);
});

test("sprint weekends take no room in the charts after FP2 and FP3", () => {
  const all = { ...mixed, races: mixed.races.map((one) => ({ ...one, sprint: one.round === 2 })) };
  assert.deepEqual(racesAt(all, "FP1").length, 6);
  assert.deepEqual(racesAt(all, "FP3").map(({ round }) => round), [1, 3, 4, 5, 6]);
});

test("the grid puts the easiest driver first, and a car out of the race counts for nothing", () => {
  const one = (stopped: boolean): Call => ({ place: "Spain", rows: [["VER", 1, 4, false], ["LEC", 2, stopped ? 22 : 3, stopped], ["NEW", 3, null, false]] });
  const all = [{ place: "Monaco", rows: null }, one(true), ...Array.from({ length: 6 }, () => one(false))];
  const rows = gridOf(all);
  assert.deepEqual(rows.map(({ driver, average }) => [driver, average]), [["LEC", 1], ["VER", 3], ["NEW", null]]);
  assert.equal(rows[0]!.cells[0], null);
  assert.equal(gridFinding(all, {}), "Easiest to predict: LEC, 1.0\u00a0places off on average. Hardest: VER, 3.0\u00a0places off on average.");
  assert.match(gridFinding(all.slice(0, 3), {}), /six races/);
  assert.equal(closeFinding(all[1]!.rows!), "0 of 1 drivers within two places. 1 out of the race.");
});

test("every called place is the saved prediction and the published result", () => {
  const all = published(2026);
  const pages: RacePage[] = all.races.map(({ slug }) => race(slug));
  for (const [moment] of MOMENTS)
    for (const session of ["race", "qualifying"] as const)
      calls(all.races, pages, session, moment).forEach(({ rows }, index) => {
        const off = accuracyOf(all, session).by_checkpoint[moment]?.[String(all.races[index]!.round)];
        if (!rows) return assert.equal(off, undefined);
        const misses = rows.flatMap(([, predicted, position]) => (position === null ? [] : [Math.abs(predicted - position)]));
        assert.ok(Math.abs(misses.reduce((sum, one) => sum + one, 0) / misses.length - off!) < 0.0051, all.races[index]!.place);
      });
});

test("a simple guess knows only results from before the weekend", () => {
  const rows = (...drivers: string[]) => drivers.map((driver, index) => ({ driver, position: index + 1 }));
  const page = (round: number, results: object) =>
    ({ round, results, cars: [], practice_order: [], forecasts: [{ session: "R", after: "PRE", model_version: "3.0", rows: rows("LEC", "VER") }] }) as unknown as RacePage;
  // The sprint of round 2 had the drivers the other way round.
  const pages = [page(1, { R: rows("VER", "LEC") }), page(2, { SPRINT: rows("LEC", "VER"), R: rows("VER", "LEC") }), page(3, { R: rows("VER", "LEC") })];
  const all = season([1, 1, 1], [], []);
  all.race_accuracy = { ...none, by_checkpoint: { PRE: misses([1, 1, 1]) }, forecasts: { 1: calm, 2: calm, 3: calm }, last_one: { 2: 1 } };
  assert.deepEqual(madeAt(all, pages, "PRE").race_accuracy.last_one, { 2: 0, 3: 0 });
  // Level on average over three results, bar one: round 3 counts the sprint too.
  assert.deepEqual(madeAt(all, pages, "PRE").race_accuracy.last_five, { 2: 0, 3: 0 });
});

test("a sprint weekend says why it has no prediction after FP2 or FP3", () => {
  const all = { ...mixed, races: mixed.races.map((one) => ({ ...one, sprint: one.round === 2 })) };
  assert.equal(madeAt(all, [], "FP2").races[1]!.no_forecast_reason, "Sprint weekends have no FP2 or FP3.");
  assert.equal(madeAt(all, [], "FP1").races[1]!.no_forecast_reason, null);
  assert.equal(madeAt(all, [], "FP2").races[0]!.no_forecast_reason, null);
});

test("a weekend counts only races with a prediction at every step, sprints left out", () => {
  const withSteps = (first: number[], last: number[]) =>
    ({
      ...mixed,
      race_accuracy: {
        ...mixed.race_accuracy,
        by_checkpoint: { PRE: misses(first), FP1: misses(first), FP2: misses(first), FP3: misses(last), Q: misses([1]), SQ: misses([1]) },
      },
    }) as SeasonPage;
  // The seventh race has no prediction after FP3.
  const closer = withSteps([5, 6, 5, 6, 5, 6, 9], [3, 3, 3, 3, 3, 3]);
  assert.deepEqual(weekend(closer, "race").rounds, ["1", "2", "3", "4", "5", "6"]);
  assert.deepEqual(weekend(closer, "race").rows.map(({ name, number }) => `${name} ${number}`), [
    "Pre-weekend 5.5", "After FP1 5.5", "After FP2 5.5", "After FP3 3.0",
  ]);
  assert.equal(weekendFinding(closer, "race"), "5.5 places off before the weekend, 3.0 after FP3: clearly closer.");
  assert.match(weekendFinding(withSteps([5, 2, 5, 2, 5, 2], [3, 3, 3, 3, 3, 3]), "race"), /too close to separate\.$/);
  assert.equal(weekendFinding(withSteps([5, 2], [3, 3]), "race"), "Too early to compare: that takes six races.");
  assert.equal(weekendFinding(mixed, "race"), "No full weekend to compare yet.");
});

test("the ranges match Student's t and Welch's test", () => {
  // Two-sided 95% points from a printed table.
  for (const [df, point] of [[5, 2.571], [10, 2.228], [13, 2.16], [19, 2.093]] as const) assert.ok(Math.abs(student(df) - point) < 0.005, `${df}`);
  assert.equal(average([1, 2, 3, 4, 5]), null);
  const six = average([1, 2, 3, 4, 5, 6])!;
  assert.deepEqual([six.at, six.low, six.high].map((value) => value.toFixed(2)), ["3.50", "1.54", "5.46"]);
});

const miss = (driver: string, predicted: number, position: number, practice: number | null = null) => ({ driver, predicted, position, practice });
type Finish = "retired" | "not_started" | "disqualified";
const gone = (driver: string, predicted: number, position: number, finish: Finish = "retired") => ({ ...miss(driver, predicted, position), finish });
const calm = { after: "Q" as const, model_version: "2.4", misses: [], out: [], out_percent: 0, neutral_laps: 4, red_flag: false, wet_cars: 0, no_time: [] };

test("a race says what happened in it, and only what was unusual", () => {
  const all = season([3, 2, 5, 2, 2], [], []);
  const three = [gone("LEC", 2, 22), gone("BOT", 14, 21), gone("STR", 20, 20)];
  all.race_accuracy.forecasts = {
    1: { ...calm, out: three, neutral_laps: 6, misses: [miss("VER", 1, 5)] },
    2: { ...calm, out: [gone("BOT", 14, 21)], neutral_laps: 5 },
    3: { ...calm, model_version: "3.0", out: three, red_flag: true, neutral_laps: 6, wet_cars: 7, misses: [miss("VER", 3, 12)] },
    4: { ...calm, out: [gone("BOT", 14, 21)] },
    5: { ...calm, out: [gone("BOT", 14, 21)] },
  };
  assert.deepEqual(why(all, "race", "1"), [
    "3 cars retired, against the usual 1. From the predicted top ten: Charles Leclerc.",
    "Biggest miss among the finishers: Max Verstappen, predicted first, came fifth.",
  ]);
  assert.deepEqual(why(all, "race", "2"), []);
  assert.deepEqual(why(all, "race", "9"), []);
  assert.deepEqual(worst(all, "race", 1), [
    {
      race: all.races.find((one) => one.round === 3)!,
      off: "5.0 places off",
      reasons: [
        "3 cars retired, against the usual 1. From the predicted top ten: Charles Leclerc.",
        "A red flag stopped the race.",
        "Rain: 7 cars used wet tyres.",
        "Biggest miss among the finishers: Max Verstappen, predicted third, came 12th.",
      ],
    },
  ]);
  all.race_accuracy.forecasts["1"]!.neutral_laps = 9;
  assert.equal(why(all, "race", "1")[1], "9 laps ran behind a (virtual) safety car, against the usual 5.");
  // A car that never started did not retire.
  all.race_accuracy.forecasts["1"]!.out = [gone("LEC", 2, 22, "not_started"), gone("BOT", 14, 21), gone("STR", 20, 20, "not_started"), gone("VER", 11, 19, "disqualified")];
  assert.equal(
    why(all, "race", "1")[0],
    "1 car retired, 2 did not start and 1 was disqualified, against the usual 1 in all. From the predicted top ten: Charles Leclerc.",
  );
});

test("a qualifying says whether practice had shown it, and who set no time", () => {
  const all = season([3, 3, 3], [], []);
  all.qualifying_accuracy = {
    ...none,
    forecasts: {
      1: { ...calm, after: "FP3", neutral_laps: null, red_flag: true, no_time: ["LEC"], misses: [miss("VER", 20, 7, 6), miss("LEC", 1, 16, 2)] },
      2: { ...calm, after: "FP1", neutral_laps: null, misses: [miss("VER", 9, 18, 18), miss("LEC", 19, 11, 11)] },
      3: { ...calm, after: "FP3", neutral_laps: null, wet_cars: 20, misses: [miss("VER", 3, 11, 4), miss("LEC", 5, 1, 9)] },
    },
  };
  assert.deepEqual(why(all, "qualifying", "1"), [
    "Practice had shown it: Max Verstappen was sixth there, then qualified seventh. Predicted: 20th.",
    "Charles Leclerc set no time when it counted and came 16th. Predicted: first.",
    "A red flag interrupted it.",
  ]);
  assert.deepEqual(why(all, "qualifying", "2"), [
    "Practice had shown it: Max Verstappen was 18th there, then qualified 18th. Predicted: ninth.",
    "So had Charles Leclerc: 11th there, then qualified 11th. Predicted: 19th.",
  ]);
  assert.deepEqual(why(all, "qualifying", "3"), [
    "Max Verstappen qualified 11th. Predicted: third. Practice had fourth, so it missed this too.",
    "Rain: 20 cars used wet tyres.",
  ]);
});

test("every model version between two that served is listed, with the first race that used it", () => {
  const all = season([1, 2, 3, 4], [], []);
  const by = (...of: (string | null)[]) => Object.fromEntries(of.map((model_version, index) => [index + 1, { ...calm, model_version }]));
  all.race_accuracy.forecasts = by(null, "2.4", "3.0", "3.3");
  assert.deepEqual(versions(all, "race").map(({ version, round }) => [version, round]), [["2.4", "2"], ["3.0", "3"], ["3.1", undefined], ["3.2", undefined], ["3.3", "4"]]);
  assert.ok(versions(all, "race").every(({ what }) => what.length > 0));
  // A version without a line still shows up, with its race.
  all.race_accuracy.forecasts = by("3.10", "99.0");
  assert.deepEqual(versions(all, "race").map(({ version, round }) => [version, round]), [["3.10", "1"], ["99.0", "2"]]);
  all.race_accuracy.forecasts = {};
  assert.deepEqual(versions(all, "race"), []);
});

test("the version that runs now has its line", () => {
  const now = readFileSync("../config/default.yaml", "utf8").match(/^\s+version: "([\d.]+)"/m)![1];
  assert.equal(VERSIONS.at(-1)![0], now);
});

test("races without a prediction are named, not left as a silent gap", () => {
  assert.equal(missing(mixed, "race"), undefined);
  const gap = season(ours, ours, ours);
  delete gap.race_accuracy.ours["1"];
  delete gap.race_accuracy.ours["3"];
  assert.equal(missing(gap, "race"), "Race 1 and Race 3: no prediction was saved in time.");
});
