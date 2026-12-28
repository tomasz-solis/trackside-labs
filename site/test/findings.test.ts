import assert from "node:assert/strict";
import { test } from "node:test";
import { gainFinding, predictionFinding } from "../lib/findings.ts";

const order = (...drivers: string[]) => drivers.map((driver, index) => ({ driver, position: index + 1 }));

test("a prediction counts as close within two places, for drivers in both lists", () => {
  assert.equal(
    predictionFinding(order("A", "B", "C", "D", "X"), order("D", "A", "B", "C")),
    "3 of 4 finishers were within two places of the prediction.",
  );
});

test("the biggest gain names everyone who shares it", () => {
  const names = { C: "Cee", D: "Dee" };
  assert.equal(gainFinding(order("A", "B", "C", "D"), order("C", "D", "A", "B"), names), "Cee and Dee gained the most: 2 places.");
  assert.equal(gainFinding(order("A", "B"), order("B", "A"), names), "B gained the most: 1 place.");
  assert.equal(gainFinding(order("A", "B"), order("A", "B"), names), "Nobody gained a place.");
  assert.equal(gainFinding(order("A", "B"), order("B", "A"), names, true), "Nobody is predicted to gain more than one place.");
  assert.equal(gainFinding(order("A", "B", "C"), order("C", "A", "B"), names, true), "Cee is predicted to gain the most: 2 places.");
});
