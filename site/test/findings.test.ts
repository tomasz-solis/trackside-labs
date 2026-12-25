import assert from "node:assert/strict";
import { test } from "node:test";
import { gainFinding, paceFinding, predictionFinding } from "../lib/findings.ts";
import type { SeasonPage } from "../lib/schema.ts";

const order = (...drivers: string[]) => drivers.map((driver, index) => ({ driver, position: index + 1 }));

test("a prediction counts as close within two places, for drivers in both lists", () => {
  assert.equal(
    predictionFinding(order("A", "B", "C", "D", "X"), order("D", "A", "B", "C")),
    "3 of 4 finishers were within two places of our prediction.",
  );
});

test("the biggest gain names everyone who shares it", () => {
  const names = { C: "Cee", D: "Dee" };
  assert.equal(gainFinding(order("A", "B", "C", "D"), order("C", "D", "A", "B"), names), "Cee and Dee gained the most: 2 places.");
  assert.equal(gainFinding(order("A", "B"), order("B", "A"), names), "B gained the most: 1 place.");
  assert.equal(gainFinding(order("A", "B"), order("A", "B"), names), "Nobody gained a place.");
});

test("teams whose ranges overlap are not put in order", () => {
  const season = (...teams: [string, number, number, number][]) =>
    ({
      races: [], season_order_from_race: 5,
      team_pace: teams.map(([team, low, median, high]) => ({ team, low, median, high, by_round: {} })),
    }) as unknown as SeasonPage;
  assert.equal(paceFinding(season(["A", 0, 0.1, 0.2], ["B", 0.1, 0.2, 0.3], ["C", 0.4, 0.5, 0.6])), "A and B were the fastest, too close to separate.");
  assert.equal(paceFinding(season(["A", 0, 0.1, 0.2], ["C", 0.4, 0.5, 0.6])), "A was the fastest, 0.40 s a lap ahead of C.");
  assert.equal(paceFinding(season()), "Too early for an order: that starts at race 5.");
});
