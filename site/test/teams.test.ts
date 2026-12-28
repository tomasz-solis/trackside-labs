import assert from "node:assert/strict";
import { test } from "node:test";
import type { SeasonPage, TeamPace } from "../lib/schema.ts";
import { pace, paceTo, recent, record, teamOrder, unmeasured } from "../lib/teams.ts";

const none = { by_round: {}, middle: null };
const team = (name: string, by_round: Record<string, number>, median: number | null = null): TeamPace => ({
  team: name, by_round, qualifying: { "1": 0.5 }, median, low: median, high: median,
  top_speed: {}, qualifying_middle: null, top_speed_middle: null, pairs: [],
  corners: { slow: none, medium: none, fast: none },
});

test("a race either team missed has no gap", () => {
  const [a, b] = [team("A", { "1": 0.5, "3": 0.2 }), team("B", { "1": 0.2, "2": 0.1, "3": 0.5 })];
  const gaps = paceTo(a, b, "by_round", [1, 2, 3]);
  assert.deepEqual(gaps.map((gap) => gap && Number(gap.toFixed(3))), [0.3, null, -0.3]);
  assert.deepEqual(paceTo(a, b, "qualifying", [1, 2]), [0, null]);
});

test("a team without a number has its reason, unless nobody has one", () => {
  const all = (...team_pace: TeamPace[]) => ({ races: Array(6), season_order_from_race: 5, team_pace }) as unknown as SeasonPage;
  const [full, short, other] = [team("A", { "1": 0, "2": 0 }, 1), team("B", { "1": 0.2 }), team("C", {})];
  assert.equal(unmeasured(all(full, short, other), pace), "A number takes 5 measured races: B has 1 and C has 0.");
  assert.equal(unmeasured(all(full, short, other), pace, { round: "2", place: "China" }), "Not measured in China: B and C.");
  assert.equal(unmeasured(all(full), pace), "");
  assert.equal(unmeasured(all(short, other), pace), "");
});

test("the line waits for enough races and then follows only the last ones", () => {
  assert.deepEqual(recent([1, 9, null, 3, 5], 3), [null, null, null, 3, 5]);
  assert.deepEqual(recent([1, 2, 3], 5), [null, null, null]);
});

test("the record counts races won on pace and names the middle one", () => {
  assert.deepEqual(record([-0.2, null, 0.1, 0.4]), { faster: 1, races: 3, typical: 0.1 });
  assert.equal(record([-1, 1, 2, 4])!.typical, 1.5);
  assert.equal(record([null]), undefined);
});

test("early in a season the last race decides which teams come first", () => {
  const season = (median: number | null) =>
    ({ races: [{ round: 1 }, { round: 2 }], team_pace: [team("A", { "1": 0, "2": 1 }, median), team("B", { "1": 1, "2": 0 }, median && 2)] }) as unknown as SeasonPage;
  assert.deepEqual(teamOrder(season(null)).map((one) => one.team), ["B", "A"]);
  assert.deepEqual(teamOrder(season(1)).map((one) => one.team), ["A", "B"]);
});
