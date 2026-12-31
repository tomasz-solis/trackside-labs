import "./sample.ts";
import assert from "node:assert/strict";
import { test } from "node:test";
import { choices, choose, finalGap, firstPicks, gapsTo, raceOf, resultTo, splitTo } from "../lib/compare.ts";
import { race, season } from "../lib/data.ts";
import type { Car } from "../lib/schema.ts";

const races = season().races.map((item) => race(item.slug));
const austria = raceOf(race("2026-austria"));
const by = (driver: string) => austria.cars.find((car) => car.driver === driver)!;
const laps = austria.laps!;

test("it starts with the first three, and not at all when the timing is unreliable", () => {
  assert.deepEqual(firstPicks(austria), { benchmark: "RUS", first: "VER", second: "ANT" });
  assert.equal(firstPicks(raceOf(race("2026-mexico-city"))), undefined);
});

test("picking a driver who is already shown swaps the two", () => {
  const picks = { benchmark: "RUS", first: "VER", second: "ANT" };
  assert.deepEqual(choose(austria, picks, "first", "HAM"), { ...picks, first: "HAM" });
  assert.deepEqual(choose(austria, picks, "benchmark", "VER"), { benchmark: "VER", first: "RUS", second: "ANT" });
  assert.deepEqual(choose(austria, picks, "first", "ANT"), { benchmark: "RUS", first: "ANT", second: "VER" });
});

test("a car that did not reach the flag cannot be the benchmark, not even by a swap", () => {
  assert.ok(choices(austria, "first").some((car) => car.driver === "SAI"));
  assert.ok(!choices(austria, "benchmark").some((car) => car.driver === "SAI"));
  const picks = { benchmark: "RUS", first: "SAI", second: "ANT" };
  assert.deepEqual(choose(austria, picks, "first", "RUS"), { benchmark: "VER", first: "RUS", second: "ANT" });
});

test("the split worked out from laps is the published one, in every sample race", () => {
  let checked = 0;
  for (const page of races) {
    const winner = page.cars.find((car) => car.position === 1)!;
    // A stand-in for the winner takes the path every other benchmark takes.
    const zero = { opening: 0, stops: 0, racing: 0, added: 0 };
    const standIn: Car = { ...winner, position: 99, split: zero, gaps: Array<number>(page.laps!).fill(0) };
    for (const car of page.cars.filter((one) => one.split)) {
      const split = splitTo(car, standIn, page.laps!)!;
      for (const part of ["opening", "stops", "racing", "added"] as const) {
        assert.ok(Math.abs(split[part] - car.split![part]) < 0.05, `${page.slug} ${car.driver} ${part}`);
      }
      checked++;
    }
  }
  assert.ok(checked > 30);
});

test("the parts add up to the final gap against any benchmark", () => {
  for (const page of races) {
    const cars = page.cars.filter((car) => car.split);
    for (const car of cars) {
      for (const benchmark of cars.filter((other) => other !== car)) {
        const { opening, stops, racing, added } = splitTo(car, benchmark, page.laps!)!;
        const gap = finalGap(car, benchmark, page.laps!)!;
        assert.ok(Math.abs(opening + stops + racing + added - gap) < 0.6, `${page.slug} ${car.driver} ${benchmark.driver}`);
      }
    }
  }
});

test("results read the same way round as the chart", () => {
  assert.equal(resultTo(by("RUS"), by("RUS"), laps), "Winner");
  assert.equal(resultTo(by("VER"), by("RUS"), laps), "+1.6");
  assert.equal(resultTo(by("RUS"), by("VER"), laps), "−1.6");
  assert.equal(resultTo(by("VER"), by("VER"), laps), "Benchmark");
  assert.equal(resultTo(by("LAW"), by("RUS"), laps), "+1 lap");
  assert.equal(resultTo(by("RUS"), by("ALO"), laps), "−3 laps");
  assert.equal(resultTo(by("SAI"), by("VER"), laps), "Out, 23 laps");
  assert.ok(choices(austria, "first").includes(by("SAI")));
  const early = { ...austria, cars: austria.cars.map((car) => (car.driver === "SAI" ? { ...car, gaps: [1.2, null] } : car)) };
  assert.ok(!choices(early, "first").some((car) => car.driver === "SAI"), "no line to draw, so no choice");
  assert.match(resultTo(by("LIN"), by("LAW"), laps), /^\+\d+\.\d$/);
});

test("a gap line stops where either car stopped", () => {
  const line = gapsTo(by("RUS"), by("SAI"), laps);
  assert.equal(line.findLastIndex((gap) => gap !== null), by("SAI").gaps!.findLastIndex((gap) => gap !== null));
  assert.ok(line.at(-1) === null);
  assert.equal(line[0], -by("SAI").gaps![0]!);
});
