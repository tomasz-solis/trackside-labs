import assert from "node:assert/strict";
import { test } from "node:test";
import type { SeasonPage } from "../lib/schema.ts";
import { headToHead, leftOut } from "../lib/teammates.ts";

const middle = (low: number, median: number, high: number) => ({ low, median, high, races: 6 });
const pair = (first: string, second: string, rounds: number[], rest = {}) => ({
  first, second, rounds, qualifying: {}, qualifying_middle: null, race: {}, race_middle: null, ...rest,
});
const team = (name: string, median: number, pairs: unknown[]) => ({ team: name, by_round: { "1": median }, ...middle(median, median, median), pairs });
const season = {
  races: [{ round: 1 }],
  names: { ANN: "Ann", BOB: "Bob", CAT: "Cat" },
  team_pace: [
    team("Slow", 1, [
      pair("ANN", "CAT", [4]),
      pair("ANN", "BOB", [1, 2, 3], {
        qualifying: { "1": -0.2, "2": 0.1, "3": 0 },
        qualifying_middle: middle(-0.3, -0.21, -0.1),
        race: { "1": 0.4 },
        race_middle: middle(-0.1, 0.4, 0.5),
      }),
    ]),
    team("Alone", 0, []),
  ],
} as unknown as SeasonPage;

test("the score counts sessions, and a typical gap is only given when it is clear who is faster", () => {
  const rows = headToHead(season);
  assert.deepEqual(rows.map((row) => row.team), ["Slow"]);
  assert.deepEqual(rows[0]!.names, ["Ann", "Bob"]);
  assert.deepEqual(rows[0]!.qualifying, { score: [1, 1], gap: "Ann by 0.21\u00a0s" });
  assert.deepEqual(rows[0]!.race, { score: [0, 1], gap: "Too close to call" });
  assert.match(leftOut(rows), /Left out: Ann and Cat\.$/);
});
