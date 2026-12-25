import assert from "node:assert/strict";
import { test } from "node:test";
import type { SeasonPage, TeamPace } from "../lib/schema.ts";
import { paceTo, recent, record, teamOrder } from "../lib/teams.ts";

const team = (name: string, by_round: Record<string, number>, median: number | null = null): TeamPace => ({
  team: name, by_round, qualifying: { "1": 0.5 }, median, low: null, high: null,
  top_speed: {}, qualifying_middle: null, top_speed_middle: null, pairs: [],
});

test("a race either team missed has no gap", () => {
  const [a, b] = [team("A", { "1": 0.5, "3": 0.2 }), team("B", { "1": 0.2, "2": 0.1, "3": 0.5 })];
  const gaps = paceTo(a, b, "by_round", [1, 2, 3]);
  assert.deepEqual(gaps.map((gap) => gap && Number(gap.toFixed(3))), [0.3, null, -0.3]);
  assert.deepEqual(paceTo(a, b, "qualifying", [1, 2]), [0, null]);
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
