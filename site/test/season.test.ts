import assert from "node:assert/strict";
import { test } from "node:test";
import type { SeasonPage, SeasonRace, Standing } from "../lib/schema.ts";
import { marginFinding, seasonStory, titleFinding } from "../lib/season.ts";

const standing = (name: string, ...after: number[]) => ({ name, wins: 0, points: Object.fromEntries(after.map((sum, index) => [index + 1, sum])) }) as Standing;
const race = (round: number, place: string, change: Partial<SeasonRace> = {}) => ({ round, place, winner: "A", margin: round, ...change }) as SeasonRace;
const PLACES = ["Australia", "China", "Japan"];
const season = (drivers: Standing[], change: Partial<SeasonPage> = {}) =>
  ({
    races: PLACES.map((place, index) => race(index + 1, place)),
    names: { A: "Ann", B: "Bo" },
    wins: { A: 3 },
    driver_points: drivers,
    team_points: [standing("Audi", 1), standing("Haas", 1)],
    favourites_named: 2,
    favourites_won: 1,
    ...change,
  }) as SeasonPage;

test("the review opens with wins, points and predictions", () => {
  const { headline, lead } = seasonStory(season([standing("A", 25, 50, 60), standing("B", 18, 36, 59)]));
  assert.equal(headline, "Ann won 3 of 3 races");
  assert.equal(lead, "Ann has 60 points, 1 more than Bo. Audi and Haas both have 1 point. The predicted winner won 1 of 2 races.");
  assert.ok(!seasonStory(season([], { favourites_named: 0 })).lead.includes("predicted"));
});

test("the title race says from where on the leader led, and when by the most", () => {
  const says = (a: number[], b: number[]) => titleFinding(season([standing("A", ...a), standing("B", ...b)]));
  assert.equal(says([18, 50, 60], [25, 36, 59]), "Ann led from China on. The lead was largest after China: 14 points.");
  assert.equal(says([25, 50, 75], [18, 36, 54]), "Ann led from the first race on.");
  assert.equal(says([25, 25, 50], [18, 25, 43]), "Ann led from Japan on.");
  assert.equal(says([25, 43, 50], [18, 43, 50]), "The first two are level on points.");
});

test("the closest race and the largest margin leave out a race without one", () => {
  const races = [race(1, "Australia", { margin: 3 }), race(2, "China", { margin: null }), race(3, "Japan", { margin: 0.21, winner: "B" })];
  assert.equal(marginFinding(season([], { races })), "The closest race was Japan, where Bo won by 0.2\u00a0s. The largest margin was in Australia, where Ann won by 3.0\u00a0s.");
  assert.equal(marginFinding(season([], { races: races.slice(0, 2) })), "");
});
