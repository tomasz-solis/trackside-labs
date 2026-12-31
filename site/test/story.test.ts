import "./sample.ts";
import assert from "node:assert/strict";
import { test } from "node:test";
import { firstPicks, gapInWords, raceOf } from "../lib/compare.ts";
import { names, race, season, seasons, upcoming } from "../lib/data.ts";
import type { Car, RacePage, SeasonPage, SeasonRace } from "../lib/schema.ts";
import { lastPrediction, raceLine, story, winsFinding } from "../lib/story.ts";

const abuDhabi = race("2026-abu-dhabi");
const austria = race("2026-austria");

/** The same race with another driver first in its last race prediction. */
function favour(page: RacePage, driver: string): RacePage {
  const last = lastPrediction(page)!;
  return { ...page, forecasts: page.forecasts.map((item) => (item === last ? { ...item, rows: [{ ...item.rows[0]!, driver }, ...item.rows.slice(1)] } : item)) };
}

test("a favourite off the podium is the story", () => {
  assert.deepEqual(story(abuDhabi), {
    headline: "Favourite Hadjar finished eighth",
    lead: "Hadjar was the predicted winner in Abu Dhabi. Verstappen won from fourth, 1.7\u00a0s ahead of Piastri. Hadjar lost the most time over the racing laps: 12.0\u00a0s.",
    about: "HAD",
  });
});

test("where the favourite lost time is said only when one part of the race stands out", () => {
  const lost = (change: Partial<Car>) => story({ ...abuDhabi, cars: abuDhabi.cars.map((car) => (car.driver === "HAD" ? { ...car, ...change } : car)) }).lead;
  assert.ok(lost({ biggest_loss: "stops" }).endsWith("Hadjar lost the most time on laps with a stop or a (virtual) safety car: 11.1\u00a0s."));
  for (const change of [{ biggest_loss: null }, { split: null }, { finish: "retired" as const, split: null }]) assert.ok(lost(change).endsWith("ahead of Piastri."));
});

test("who won the most races, with ties and before anybody else has won", () => {
  const all = (wins: Record<string, number>, races: number) => ({ wins, names: { A: "Ann", B: "Bo" }, races: Array(races) }) as unknown as SeasonPage;
  assert.equal(winsFinding(all({ A: 5, B: 2 }, 8)), "Ann won 5 of 8 races, the most of any driver.");
  assert.equal(winsFinding(all({ A: 1, B: 1 }, 2)), "Ann and Bo won 1 of 2 races each.");
  assert.equal(winsFinding(all({ A: 2, B: 2, C: 1 }, 5)), "Ann and Bo won 2 of 5 races each, the most of any driver.");
  assert.equal(winsFinding(all({ A: 3 }, 3)), "Ann won 3 of 3 races.");
  assert.equal(winsFinding(all({}, 1)), "");
});

test("a race in one line says who won and whether that was predicted", () => {
  const line = (change: Partial<SeasonRace>) => raceLine({ winner: "A", margin: 3.24, favourite: "B", favourite_won: false, no_forecast_reason: null, ...change } as SeasonRace, { A: "Ann", B: "Bo" });
  assert.equal(line({}), "Ann won by 3.2\u00a0s. Predicted winner: Bo.");
  assert.equal(line({ favourite: "A", favourite_won: true }), "Ann won by 3.2\u00a0s, as predicted.");
  assert.equal(line({ margin: null, favourite: null, favourite_won: null, no_forecast_reason: "No prediction was saved before this race." }), "Ann won. No prediction was saved before this race.");
});

test("the last race prediction names the favourite, also when none was saved after qualifying", () => {
  const early = { ...abuDhabi, forecasts: abuDhabi.forecasts.filter((item) => item.after !== "Q") };
  assert.equal(lastPrediction(early)!.after, "FP3");
  assert.equal(story(favour(early, "SAI")).about, "SAI");
});

test("a favourite who retired, never started or was disqualified is said to have done just that", () => {
  const as = (finish: Car["finish"]) => ({ ...austria, cars: austria.cars.map((car) => (car.driver === "SAI" ? { ...car, finish } : car)) });
  const ends = { retired: "did not finish", not_started: "did not start", disqualified: "was disqualified" } as const;
  for (const [finish, words] of Object.entries(ends)) {
    assert.equal(story(favour(as(finish as Car["finish"]), "SAI")).headline, `Favourite Sainz ${words}`);
  }
});

test("a win from the front is from pole, and some places take an article", () => {
  const page = { ...abuDhabi, place: "Netherlands", cars: abuDhabi.cars.map((car) => (car.position === 1 ? { ...car, grid: 1 } : car)) };
  assert.ok(story(page).lead.startsWith("Hadjar was the predicted winner in the Netherlands. Verstappen won from pole, "));
  assert.ok(story({ ...page, forecasts: [] }).headline.startsWith("Verstappen won the Netherlands by "));
});

test("otherwise it is how the race was won and what the favourite did", () => {
  const { headline, lead, about } = story(austria);
  assert.equal(headline, "Russell won Austria by 1.6\u00a0s");
  assert.ok(lead.endsWith("Both stopped twice. Russell was the predicted winner."), lead);
  assert.equal(about, undefined);
  assert.ok(story(favour(austria, "ANT")).lead.endsWith("The predicted winner, Antonelli, finished third."));
});

test("stops are not counted after a red flag, and a race without a forecast says nothing about one", () => {
  const { lead } = story({ ...austria, red_flag: true, forecasts: [] });
  assert.doesNotMatch(lead, /stopped|predicted/);
});

test("before the race the predicted winner is the story, and without a prediction only the start is known", () => {
  const page = race("2027-bahrain");
  assert.deepEqual(story(page, names()), {
    headline: "Antonelli is the predicted winner in Bahrain",
    lead: "Verstappen and Leclerc are predicted second and third. The race starts on Sunday 14 March at 15:00 UTC.",
  });
  assert.deepEqual(story({ ...page, forecasts: [] }), { headline: "Bahrain is next", lead: "The race starts on Sunday 14 March at 15:00 UTC." });
});

test("a season without a finished race is not the one the site opens with", () => {
  assert.deepEqual(seasons().map(({ year }) => year), [2027, 2026]);
  assert.equal(season().year, 2026);
  assert.deepEqual(upcoming().map(({ slug }) => slug), ["2027-bahrain"]);
  assert.throws(() => season(2027), /no finished race in 2027/);
});

test("the driver in the headline starts as driver 1", () => {
  const start = (about?: string) => firstPicks(raceOf(abuDhabi), about);
  assert.deepEqual(start("HAD"), { benchmark: "VER", first: "HAD", second: "PIA" });
  assert.deepEqual(start("PIA"), start());
  assert.deepEqual(start("VER"), start());
});

test("a gap reads as words, from the driver's side", () => {
  assert.deepEqual([-9.61, 2.3, 0.02, null].map(gapInWords), ["9.6 s ahead", "2.3 s behind", "level", "no time"]);
});
