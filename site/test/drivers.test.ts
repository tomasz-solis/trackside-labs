import assert from "node:assert/strict";
import { test } from "node:test";
import { carsFinding, lineups, mateOf, pedalFinding, pedalsOfRace, SHARES, shareFinding, versus } from "../lib/drivers.ts";
import type { DriversPage, LapSplit, SeasonPage, TeamPace } from "../lib/schema.ts";

const range = (from: number, to: number) => Array.from({ length: to - from + 1 }, (_, index) => from + index);
/** A lap `gap` seconds behind, lost in slow corners, with `won` of it back on the straights. */
const lap = (gap: number, won = 0): LapSplit => ({ gap, slow: gap + won, medium: 0, straights: -won });
const names = { ANN: "Ann", BOB: "Bob", CAT: "Cat", DAN: "Dan" };

/** Ann and Bob share a car for seven races, then Dan replaces Bob, who moves to Cat's team for two. */
const page: DriversPage = {
  schema_version: 1,
  year: 2026,
  seats: [
    { driver: "ANN", team: "One", rounds: range(1, 9) },
    { driver: "BOB", team: "One", rounds: range(1, 7) },
    { driver: "BOB", team: "Two", rounds: [8, 9] },
    { driver: "CAT", team: "Two", rounds: range(1, 9) },
    { driver: "DAN", team: "One", rounds: [8, 9] },
  ],
  qualifying: Object.fromEntries(
    range(1, 9).map((round): [number, Record<string, Record<string, LapSplit>>] => [
      round,
      {
        Q1: { ANN: lap(0.5), BOB: lap(0.1), CAT: lap(round / 10) },
        ...(round < 9 && { Q2: { ANN: lap(0), BOB: lap(0.3, 0.1) } }),
        ...(round === 2 && { Q3: { ANN: lap(0) } }),
      },
    ]),
  ),
  race: { "ANN-BOB": { 1: -0.2, 9: 0.4 }, "ANN-CAT": { 1: -0.5 } },
};
const middle = (median: number, low = median - 0.1, high = median + 0.1) => ({ low, median, high, races: 9 });
const team = (name: string, median: number) =>
  ({ team: name, by_round: Object.fromEntries(range(1, 9).map((round) => [round, median])), qualifying: Object.fromEntries(range(1, 9).map((round) => [round, median])), median, low: median, high: median, qualifying_middle: middle(median) }) as unknown as TeamPace;
const season = { year: 2026, names, races: [], team_pace: [team("Two", 0.4), team("One", 0)] } as unknown as SeasonPage;

test("teammates are compared in the same car only, and in the last part both drove", () => {
  const two = versus(page, "ANN", "BOB");
  assert.deepEqual([two.rounds, two.together, two.left, two.teams], [range(1, 7), 7, 2, ["One", "One"]]);
  // Q3 of round 2 has no lap of Bob, so Q2 counts there too.
  assert.deepEqual(two.qualifying.by_round, Object.fromEntries(range(1, 7).map((round) => [round, -0.3])));
  assert.deepEqual([two.qualifying.middle, two.race.middle], [{ low: -0.3, median: -0.3, high: -0.3 }, null]);
  assert.deepEqual(two.race.by_round, { 1: -0.2 });
  assert.equal(carsFinding(season, two), undefined);
});

test("one race in a shared car does not hide the others, and a team page keeps to its own races", () => {
  const seats = [
    { driver: "ANN", team: "One", rounds: range(1, 5) },
    { driver: "CAT", team: "Two", rounds: range(1, 4) },
    { driver: "CAT", team: "One", rounds: [5] },
  ];
  const moved = { ...page, seats };
  assert.deepEqual([versus(moved, "ANN", "CAT").rounds, versus(moved, "ANN", "CAT").together], [range(1, 5), 1]);
  assert.match(carsFinding(season, versus(moved, "ANN", "CAT"))!, /^Different cars in 4 of 5 races, .* The One was the faster car/);
  assert.deepEqual(versus(moved, "ANN", "CAT", "One").rounds, [5]);
});

test("the parts of a lap add up to the gap, and a part the circuit does not have stays empty", () => {
  const { qualifying, shares } = versus(page, "BOB", "ANN");
  for (const [round, gap] of Object.entries(qualifying.by_round)) {
    const sum = SHARES.reduce((sum, name) => sum + (shares[name].by_round[round] ?? 0), 0);
    assert.equal(sum.toFixed(3), gap.toFixed(3));
  }
  assert.deepEqual(shares.fast, { by_round: {}, middle: null });
});

test("swapping two drivers only turns the signs", () => {
  const [one, other] = [versus(page, "ANN", "CAT"), versus(page, "CAT", "ANN")];
  assert.deepEqual([one.race.by_round, other.race.by_round], [{ 1: -0.5 }, { 1: 0.5 }]);
  for (const round of one.rounds) assert.equal(one.qualifying.by_round[round]! + other.qualifying.by_round[round]!, 0);
});

test("drivers of different teams are compared in every race, and the cars are named", () => {
  const two = versus(page, "ANN", "CAT");
  assert.deepEqual([two.rounds, two.together, two.left], [range(1, 9), 0, 0]);
  assert.equal(
    carsFinding(season, two),
    "Different cars, so the gap is car and driver together. The One was the faster car in qualifying and in the race.",
  );
  const even = { ...season, team_pace: [{ ...team("Two", 0.4), qualifying: { ...team("One", 0).qualifying, 1: 1 } }, team("One", 0)] };
  assert.equal(
    carsFinding(even, two),
    "Different cars, so the gap is car and driver together. The two cars were too close to separate in qualifying. The One was the faster car in the race.",
  );
  assert.equal(shareFinding(versus(page, "CAT", "DAN"), names), "Too early to say: that takes 8 weekends with a clear speed trace from both.");
});

test("a gain is named only where the whole range says so, from eight races on", () => {
  const together = (last: number) => ({ ...page, seats: ["ANN", "BOB"].map((driver) => ({ driver, team: "One", rounds: range(1, last) })) });
  assert.match(shareFinding(versus(together(7), "ANN", "BOB"), names), /^Too early to say/);
  const two = versus(together(8), "ANN", "BOB");
  assert.equal(
    shareFinding(two, names).replaceAll("\u00a0", " "),
    "Ann typically gained 0.40 s in slow corners. Bob typically gained 0.10 s on the straights. Too close to call in medium corners.",
  );
  const open = { by_round: {}, middle: { median: 0.1, low: -0.1, high: 0.2 } };
  assert.equal(shareFinding({ ...two, shares: { slow: open, medium: open, fast: open, straights: open } }, names), "Too close to call in every part of the lap.");
});

test("the pedals come from the same two laps, on the side of the driver who had more", () => {
  const feet = structuredClone(page) as unknown as { seats: object[]; qualifying: Record<string, Record<string, Record<string, object>>> };
  feet.seats = ["ANN", "BOB"].map((driver) => ({ driver, team: "One", rounds: range(1, 9) }));
  for (const [round, parts] of Object.entries(feet.qualifying)) {
    // Q1 is not the last part both drove, except in race 9. In race 3 Bob's signal was stuck.
    Object.assign(parts.Q1!.ANN!, { full_throttle: 10, braking: 10 });
    Object.assign(parts.Q1!.BOB!, { full_throttle: 90, braking: 90 });
    if (!parts.Q2) continue;
    Object.assign(parts.Q2.ANN!, { full_throttle: 61.5, braking: 18 });
    if (round !== "3") Object.assign(parts.Q2.BOB!, { full_throttle: 60.1, braking: Number(round) % 2 ? 17 : 19 });
  }
  const two = versus(feet as unknown as DriversPage, "ANN", "BOB");
  assert.deepEqual(two.pedals.full_throttle.own[1], [61.5, 60.1]);
  assert.deepEqual(two.pedals.full_throttle.by_round, { 1: -1.4, 2: -1.4, 4: -1.4, 5: -1.4, 6: -1.4, 7: -1.4, 8: -1.4, 9: 80 });
  assert.equal(pedalsOfRace(two, names, "1", "Italy"), "Italy: Ann was at full throttle for 61.5% of the lap, Bob for 60.1%. Ann braked for 18.0%, Bob for 17.0%.");
  assert.equal(pedalsOfRace(two, names, "3", "Japan"), "Japan: data not available.");
  const half = { ...two, pedals: { ...two.pedals, braking: { ...two.pedals.braking, own: {} } } };
  assert.equal(pedalsOfRace(half, names, "1", "Italy"), "Italy: Ann was at full throttle for 61.5% of the lap, Bob for 60.1%. Braking: data not available.");

  const middle = (median: number, low: number, high: number) => ({ by_round: {}, own: {}, middle: { median, low, high } });
  const say = (full_throttle: ReturnType<typeof middle>, braking: ReturnType<typeof middle>) => pedalFinding({ ...two, pedals: { full_throttle, braking } }, names);
  assert.equal(say(middle(-1.4, -2, -1), middle(0.5, -1, 1)), "Ann is typically at full throttle for 1.4% more of the lap. Too close to call: braking.");
  assert.equal(say(middle(0, -1, 1), middle(0.5, 0.2, 1)), "Bob typically brakes for 0.5% more of the lap. Too close to call: full throttle.");
  assert.match(pedalFinding(versus(page, "ANN", "BOB"), names), /^Too early to say/);
});

test("drivers are listed by team from the fastest, and the first rival is the usual teammate", () => {
  assert.deepEqual(lineups(season, page), [
    { team: "One", drivers: ["ANN", "DAN"] },
    { team: "Two", drivers: ["BOB", "CAT"] },
  ]);
  assert.deepEqual(["ANN", "BOB", "CAT", "DAN"].map((driver) => mateOf(page, driver)), ["BOB", "ANN", "BOB", "ANN"]);
});
