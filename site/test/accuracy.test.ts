import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";
import {
  accuracyFinding, accuracyStory, average, change, favouriteFinding, hardest, missing, moved, smooth, straight, student, tracks, trendFinding, versions, ways, weekend,
  weekendFinding, why, worst, type Track,
} from "../lib/accuracy.ts";
import type { SeasonPage } from "../lib/schema.ts";
import { VERSIONS } from "../lib/versions.ts";

const misses = (values: number[]) => Object.fromEntries(values.map((value, index) => [String(index + 1), value]));
const none = { ours: {}, qualifying_order: {}, last_practice: {}, last_five: {}, last_one: {}, by_checkpoint: {}, forecasts: {} };
const season = (ours: number[], grid: number[], five: number[], one: number[]) =>
  ({
    names: { VER: "Max Verstappen", LEC: "Charles Leclerc" },
    races: ours.map((_, index) => ({
      round: index + 1, place: `Race ${index + 1}`, winner: "VER", favourite_won: index % 2 === 0, fastest_in_qualifying: "VER",
      sprint: false, no_forecast_reason: null,
    })),
    favourites_won: Math.ceil(ours.length / 2),
    race_accuracy: { ...none, ours: misses(ours), qualifying_order: misses(grid), last_five: misses(five), last_one: misses(one) },
    qualifying_accuracy: none,
  }) as unknown as SeasonPage;

const ours = [3, 2, 4, 3, 2, 4];
const mixed = season(ours, [2, 1, 3, 2, 1, 3], [3, 2.5, 3, 3.5, 2, 4], [5, 4, 6, 5, 4, 6]);

test("the best way to predict comes first, the predictions not favoured", () => {
  assert.deepEqual(ways(mixed, "race").map(({ name, number }) => `${name} ${number}`), [
    "Qualifying order 2.0", "Last prediction 3.0", "Last five races 3.0", "Last race 5.0",
  ]);
});

test("each simple guess is called better, worse or level race for race", () => {
  assert.equal(
    accuracyFinding(mixed, "race"),
    "The last prediction was clearly closer than the last race, clearly further off than the qualifying order and too close to separate from the average of the last five races.",
  );
  const near = season(ours, [2, 3, 3, 4, 1, 1], [4, 3, 4, 2, 3, 4], [4, 3, 4, 2, 3, 4]);
  assert.equal(accuracyFinding(near, "race"), "The qualifying order was 2.3 places off and the last prediction 3.0, too close to separate.");
  const same = season(ours, ours, ours, ours);
  assert.equal(accuracyFinding(same, "race"), "The last prediction was the closest, but too close to separate from the simple guesses.");
});

test("the opening says so when a simple guess did as well or better", () => {
  assert.equal(accuracyStory(mixed).headline, "Race predictions were 3.0\u00a0places off");
  assert.match(accuracyStory(mixed).lead, /A simple guess still did better: the qualifying order for the race\.$/);
  assert.match(accuracyStory(season(ours, ours, ours, ours)).lead, /For the race they have not clearly beaten a simple guess such as the qualifying order yet\.$/);
  // The qualifying order was the closest on average, but not clearly; the last five races were.
  const lucky = season(ours, [1, 0, 0, 6, 1, 2.5], [2.5, 1.5, 3.6, 2.4, 1.5, 3.5], ours);
  assert.match(accuracyStory(lucky).lead, /A simple guess still did better: the average of the last five races for the race\.$/);
  const far = [5, 4, 6, 5, 4, 6];
  assert.match(accuracyStory(season(ours, far, far, far)).lead, /For the race they were clearly closer than every simple guess\.$/);
});

test("before six races it speaks of the last one, and before any it says there is none", () => {
  const early = season([3, 2.6], [2, 2], [3, 3], [4, 4]);
  assert.equal(accuracyStory(early).headline, "The race prediction was 2.6\u00a0places off in Race 2");
  assert.equal(accuracyFinding(early, "race"), "Too early to compare: that takes six races.");
  assert.equal(ways(early, "race")[0]!.number, "2.0");
  const empty = season([], [], [], []);
  assert.equal(accuracyStory(empty).headline, "No race prediction to check yet");
  assert.equal(accuracyFinding(empty, "race"), "No prediction to check yet.");
  assert.equal(favouriteFinding(empty), "No predicted winner to check yet.");
});

test("the predicted winner stands beside the driver fastest in qualifying", () => {
  assert.equal(favouriteFinding(mixed), "The predicted winner won 3 of 6 races. The driver fastest in qualifying won 6.");
});

const track = (said: string, values: number[]): Track => ({ key: said, name: said, said, by_round: misses(values) });

test("a trend counts who was closer in each half of the races both have", () => {
  const guess = track("the last race", Array(13).fill(3));
  const better = track("the last prediction", [4, 4, 4, 3, 4, 4, 2, 2, 4, 2, 2, 2, 2]);
  assert.equal(trendFinding(better, guess), "The last prediction was closer than the last race in none of the first 6 races and 6 of the last 7.");
  assert.equal(trendFinding(track("the last prediction", [2, 4]), guess), "The last prediction was closer than the last race in 1 of 2 races.");
  assert.equal(trendFinding(track("the last prediction", []), guess), "No race to compare.");
});

test("the season chart starts against the simple guess that is hardest to beat", () => {
  assert.equal(hardest(mixed, "race").key, "qualifying_order");
  assert.deepEqual(tracks(mixed, "race").map(({ key }) => key), ["ours", "qualifying_order", "last_five", "last_one"]);
});

test("a weekend counts only races with a prediction at every step, sprints left out", () => {
  const withSteps = (first: number[], last: number[]) =>
    ({
      ...mixed,
      race_accuracy: {
        ...mixed.race_accuracy,
        by_checkpoint: { PRE: misses(first), FP1: misses(first), FP2: misses(first), FP3: misses(first), Q: misses(last), SQ: misses([1]) },
      },
    }) as SeasonPage;
  // The seventh race has no prediction after qualifying.
  const closer = withSteps([5, 6, 5, 6, 5, 6, 9], [3, 3, 3, 3, 3, 3]);
  assert.deepEqual(weekend(closer, "race").rounds, ["1", "2", "3", "4", "5", "6"]);
  assert.deepEqual(weekend(closer, "race").rows.map(({ name, number }) => `${name} ${number}`), [
    "Pre-weekend 5.5", "After FP1 5.5", "After FP2 5.5", "After FP3 5.5", "After qualifying 3.0",
  ]);
  assert.equal(weekendFinding(closer, "race"), "5.5 places off before the weekend, 3.0 after qualifying: clearly closer.");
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
  // scipy.stats.ttest_ind(equal_var=False) gives -2.41 to 2.41 here.
  const same = moved([1, 2, 3, 4, 5, 6], [6, 5, 4, 3, 2, 1]);
  assert.deepEqual([same.at, same.low, same.high].map((value) => value.toFixed(2)), ["0.00", "-2.41", "2.41"]);
});

test("a trend needs a clear move against the best simple guess, and says whether the races explain it", () => {
  const wobble = [0.1, -0.1, 0.2, -0.2, 0.1, -0.1];
  const halves = (first: number, last: number) => [...wobble.map((by) => first + by), ...wobble.map((by) => last - by)];
  const far = Array(12).fill(9);
  const told = (ours: number[], guess: number[]) => change(season(ours, guess, far, far), "race");
  const cases = [
    [halves(4, 3), halves(3, 3), "better", "closer in the second half", "so easier races do not explain it."],
    [halves(4, 2), halves(3, 2.5), "better", "closer in the second half", "so easier races explain part of it."],
    [halves(3, 3), halves(2, 3), "steady", "steady while it got harder", "so the result got harder to predict and the predictions lost less."],
    [halves(3, 4), halves(3, 3), "worse", "further off in the second half", "so harder races do not explain it."],
    [halves(3, 5), halves(3, 3.5), "worse", "further off in the second half", "so harder races explain part of it."],
    [halves(3, 3), halves(3, 2), "steady", "steady while it got easier", "so the result got easier to predict and the predictions gained less."],
    [halves(3, 3), halves(2, 2), "steady", "no clear change", "too little between the two to call a trend."],
  ] as const;
  for (const [ours, guess, way, title, why] of cases) {
    const said = told(ours, guess);
    assert.deepEqual([said.way, said.title], [way, `Race: ${title}`]);
    assert.ok(said.text.endsWith(why), said.text);
  }
  assert.match(told(halves(4, 3), halves(3, 3)).text, /^4\.0 places off in the first 6 races, 3\.0 in the last 6\. The best simple guess, the qualifying order, went from 3\.0 to 3\.0,/);
  assert.equal(change(mixed, "race").title, "Race: too early for a trend");
});

test("the thin line waits for three races, the trend for six, and both skip the ones without a prediction", () => {
  assert.deepEqual(smooth([1, 2, null, 3, 5, 10]), [null, null, null, 2, 10 / 3, 6]);
  assert.deepEqual(straight([1, 2, 3, 4, 5]), Array(5).fill(null));
  // numpy.polyfit gives slope 1 here; the gap keeps its place in time.
  assert.deepEqual(straight([null, 2, 3, null, 5, 6, 7, 8, null]), [null, 2, 3, 4, 5, 6, 7, 8, null]);
});

const miss = (driver: string, predicted: number, position: number, practice: number | null = null) => ({ driver, predicted, position, practice });
type Finish = "retired" | "not_started" | "disqualified";
const gone = (driver: string, predicted: number, position: number, finish: Finish = "retired") => ({ ...miss(driver, predicted, position), finish });
const calm = { after: "Q" as const, model_version: "2.4", misses: [], out: [], out_percent: 0, neutral_laps: 4, red_flag: false, wet_cars: 0, no_time: [] };

test("a race says what happened in it, and only what was unusual", () => {
  const all = season([3, 2, 5, 2, 2], [2.8, 2, 3, 2, 2], [], []);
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
  const all = season([3, 3, 3], [], [], []);
  all.qualifying_accuracy = {
    ...none,
    forecasts: {
      1: { ...calm, after: "FP3", neutral_laps: null, red_flag: true, no_time: ["LEC"], misses: [miss("VER", 20, 7, 6), miss("LEC", 1, 16, 2)] },
      2: { ...calm, after: "FP1", neutral_laps: null, misses: [miss("VER", 9, 18, 18), miss("LEC", 19, 11, 11)] },
      3: { ...calm, after: "FP3", neutral_laps: null, wet_cars: 20, misses: [miss("VER", 3, 11, 4), miss("LEC", 5, 1, 9)] },
    },
  };
  all.races[1]!.sprint = true;
  assert.deepEqual(why(all, "qualifying", "1"), [
    "Practice had shown it: Max Verstappen was sixth there, then qualified seventh. Predicted: 20th.",
    "Charles Leclerc set no time when it counted and came 16th. Predicted: first.",
    "A red flag interrupted it.",
  ]);
  assert.deepEqual(why(all, "qualifying", "2"), [
    "Sprint qualifying had shown it: Max Verstappen was 18th there, then qualified 18th. Predicted: ninth.",
    "So had Charles Leclerc: 11th there, then qualified 11th. Predicted: 19th.",
  ]);
  assert.deepEqual(why(all, "qualifying", "3"), [
    "Max Verstappen qualified 11th. Predicted: third. Practice had fourth, so it missed this too.",
    "Rain: 20 cars used wet tyres.",
  ]);
});

test("a trend says how many races were predicted after qualifying, since those know more", () => {
  const wobble = [0.1, -0.1, 0.2, -0.2, 0.1, -0.1];
  const all = season([...wobble.map((by) => 4 + by), ...wobble.map((by) => 3 - by)], [...wobble.map((by) => 3 - by), ...wobble.map((by) => 3 + by)], [], []);
  const made = (after: "FP1" | "SQ" | "Q", model_version: string | null) => ({
    ...calm, after, model_version, out: after === "Q" ? [] : [gone("BOT", 14, 21)],
  });
  all.race_accuracy.forecasts = Object.fromEntries(
    all.races.map(({ round }) => [round, round === 1 ? made("FP1", null) : round === 2 ? made("SQ", "2.0") : made("Q", "2.3")]),
  );
  assert.ok(change(all, "race").text.endsWith(" What else changed: cars that retired, did not start or were disqualified went from 0.3 to 0.0 a race and races predicted after qualifying went from 4 to 6."));
});

test("every model version between two that served is listed, with the first race that used it", () => {
  const all = season([1, 2, 3, 4], [], [], []);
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
  const gap = season(ours, ours, ours, ours);
  delete gap.race_accuracy.ours["1"];
  delete gap.race_accuracy.ours["3"];
  assert.equal(missing(gap, "race"), "Race 1 and Race 3: no prediction was saved in time.");
});
