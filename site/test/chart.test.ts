import assert from "node:assert/strict";
import { test } from "node:test";
import { around, dayOf, outcome, percent, running, segments, signed, spread, ticks, timeOf, tyreAfter } from "../lib/chart.ts";
import type { Car } from "../lib/schema.ts";

const car = (extra: Partial<Car>): Car => ({
  driver: "ANT", name: "Antonelli", team: "Mercedes", position: 2, grid: 2, after_lap_1: 7, finish: "finished",
  laps_completed: 58, gap: 2.97, split: null, biggest_loss: null, why_not: null, line: "", gaps: null,
  neutral_laps: [], pit_laps: [], tyres: [], ...extra,
});

test("a value sits where the bounds put it", () => {
  assert.equal(percent(5, { low: 0, high: 20 }), "25.00%");
  assert.deepEqual(around([-2, 7], 1), { low: -3, high: 8 });
});

test("lost time has a plus, gained time a minus, nothing has neither", () => {
  assert.deepEqual([4.27, -5.44, 0.04, -0.04].map(signed), ["+4.3", "−5.4", "0.0", "0.0"]);
});

test("the axis has round marks and always a zero", () => {
  assert.deepEqual(ticks({ low: -18, high: 25 }), [-10, 0, 10, 20]);
  assert.deepEqual(ticks({ low: 0, high: 5.2 }), [0, 1, 2, 3, 4, 5]);
  assert.deepEqual(ticks({ low: -0.35, high: 0.3 }), [-0.3, -0.2, -0.1, 0, 0.1, 0.2, 0.3]);
});

test("names at the line ends keep their order and never touch or fall off", () => {
  for (const ends of [[40, 41, 42], [95, 96, 97], [10, 50, 90]]) {
    const placed = spread(ends, 5, 98);
    placed.slice(1).forEach((place, index) => assert.ok(place - placed[index]! >= 5));
    assert.ok(placed.at(-1)! <= 98);
  }
  assert.deepEqual(spread([10, 50, 90], 5, 98), [10, 50, 90]);
});

test("a lap without a time breaks the line", () => {
  assert.deepEqual(segments([1, null, 3, 4]), [[[1, 1]], [[3, 3], [4, 4]]]);
  assert.deepEqual(segments([null, null]), []);
});

test("a stop shows the tyre fitted, not the one taken off", () => {
  const stopped = car({
    tyres: [
      { compound: "SOFT", from_lap: 1, to_lap: 12 },
      { compound: "HARD", from_lap: 13, to_lap: 58 },
    ],
  });
  assert.equal(tyreAfter(stopped, 12)?.compound, "HARD");
  assert.equal(tyreAfter(stopped, 58), undefined);
});

test("a car without a finish says why", () => {
  assert.equal(outcome(car({ finish: "retired", laps_completed: 23 })), "Out, 23 laps");
  assert.equal(outcome(car({ finish: "retired", laps_completed: 1 })), "Out, 1 lap");
  assert.equal(outcome(car({ finish: "not_started", laps_completed: 0 })), "Did not start");
});

test("each bar starts where the last one ended", () => {
  assert.deepEqual(running([4, 3, -5]), [[0, 4], [4, 7], [7, 2]]);
});

test("a start reads in UTC, or in the reader's own day and time", () => {
  const start = "2027-11-21T04:00:00+00:00";
  assert.deepEqual([dayOf(start), timeOf(start)], ["Sunday 21 November", "04:00"]);
  assert.deepEqual([dayOf(start, "Europe/Warsaw"), timeOf(start, "Europe/Warsaw")], ["Sunday 21 November", "05:00"]);
  assert.deepEqual([dayOf(start, "America/Los_Angeles"), timeOf(start, "America/Los_Angeles")], ["Saturday 20 November", "20:00"]);
  assert.equal(timeOf("2027-03-14T00:00:00+00:00"), "00:00");
});
