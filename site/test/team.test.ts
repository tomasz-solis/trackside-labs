import assert from "node:assert/strict";
import { test } from "node:test";
import { speedFinding } from "../lib/findings.ts";
import type { Middle, Pair, SeasonPage, TeamPace } from "../lib/schema.ts";
import { pairFinding, score, teamStory } from "../lib/team.ts";
import { rivals } from "../lib/teams.ts";

const middle = (low: number, median: number, high: number): Middle => ({ low, median, high, races: 8 });
const names = { A: "Ann", B: "Bo" };
const pair = (qualifying_middle: Middle | null, race_middle: Middle | null): Pair =>
  ({ first: "A", second: "B", rounds: [1], race: {}, qualifying: {}, race_middle, qualifying_middle });

const team = (name: string, gaps: number[], range?: [number, number, number], speed: Middle | null = null) =>
  ({
    team: name,
    by_round: Object.fromEntries(gaps.map((gap, index) => [index + 1, gap])),
    qualifying: Object.fromEntries(gaps.map((gap, index) => [index + 1, gap])),
    low: range?.[0] ?? null, median: range?.[1] ?? null, high: range?.[2] ?? null,
    qualifying_middle: range ? middle(...range) : null,
    top_speed: {}, top_speed_middle: speed, pairs: [],
  }) as TeamPace;
const season = (...team_pace: TeamPace[]) =>
  ({
    year: 2027, season_order_from_race: 5, team_pace,
    races: ["Bahrain", "Japan"].map((place, index) => ({ round: index + 1, place, winner: "A" })),
  }) as unknown as SeasonPage;

test("a team off the pace is told by how much, and where it came closest", () => {
  const all = season(team("Fast", [0, 0], [0, 0, 0.1]), team("Slow", [1.5, 0.9], [0.8, 1.2, 1.6]));
  assert.deepEqual(teamStory(all, "Slow"), {
    headline: "Slow was 1.20\u00a0s a lap off the pace",
    lead: "That is the typical gap to the fastest team over 2 races; in qualifying it was 1.20\u00a0s. The closest race was Japan, 0.90\u00a0s a lap away.",
  });
  assert.deepEqual(teamStory(all, "Fast"), {
    headline: "Fast was the fastest",
    lead: "The quickest car on race day in 2 of 2 races, and in qualifying in 2 of 2.",
  });
});

test("teams too close to separate share the headline", () => {
  const all = season(team("One", [0, 0], [0, 0, 0.3]), team("Two", [0.4, 0.2], [0.1, 0.3, 0.5]), team("Three", [1, 1], [0.9, 1, 1.1]));
  assert.equal(teamStory(all, "One").headline, "One was one of the two fastest");
  assert.match(teamStory(all, "Two").lead, /^Typically 0\.30\u00a0s a lap behind the fastest team over 2 races/);
  assert.match(teamStory(all, "Three").headline, /off the pace$/);
});

test("before there is an order a team page speaks of its last race only", () => {
  const all = season(team("Fast", [0.5, 0]), team("Slow", [0, 0.9]));
  assert.equal(teamStory(all, "Slow").headline, "Slow was second fastest in Japan");
  assert.equal(teamStory(all, "Fast").headline, "Fast was the fastest in Japan");
  assert.equal(teamStory(all, "Fast").lead, "That is one race, not a season order: that starts at race 5.");
});

test("a driver is named as faster only when the whole range says so", () => {
  const [ahead, behind, open] = [middle(-0.3, -0.2, -0.1), middle(0.1, 0.2, 0.3), middle(-0.1, 0.1, 0.3)];
  assert.equal(pairFinding(pair(ahead, ahead), names), "Ann was faster on both days: typically 0.20\u00a0s in qualifying and 0.20\u00a0s a lap in the race.");
  assert.equal(pairFinding(pair(behind, open), names), "Bo was faster in qualifying, typically 0.20\u00a0s. The race is too close to call.");
  assert.equal(pairFinding(pair(open, ahead), names), "Ann was faster in the race, typically 0.20\u00a0s a lap. Qualifying is too close to call.");
  assert.equal(pairFinding(pair(ahead, behind), names), "Ann was faster in qualifying, typically 0.20\u00a0s. Bo was faster in the race, typically 0.20\u00a0s a lap.");
  assert.equal(pairFinding(pair(open, null), names), "Qualifying is too close to call. The race is too early to call.");
  for (const nobody of [pair(open, open), pair(null, null)]) assert.doesNotMatch(pairFinding(nobody, names), /Ann|Bo/);
});

test("a level weekend counts for neither driver", () => {
  assert.deepEqual(score({ "1": -0.1, "2": 0, "3": 0.2, "4": 0.3 }), [1, 2]);
});

test("top speed names a team only when it clearly stands out", () => {
  const all = season(team("Quick", [], undefined, middle(1, 2, 5)), team("Level", [], undefined, middle(-1, 1, 2)), team("Draggy", [], undefined, middle(-9, -8, -6)));
  assert.equal(speedFinding(all), "Clearly faster than the middle car: Quick. Clearly slower: Draggy.");
  assert.equal(speedFinding(all, "Level"), "Level was level with the middle car.");
  assert.equal(speedFinding(all, "Draggy"), "Draggy was typically 8.0 km/h slower than the middle car.");
});

test("a team starts against the fastest and the one just ahead of it", () => {
  const order = ["A", "B", "C", "D"].map((name) => team(name, []));
  assert.deepEqual(rivals(order), { benchmark: "A", first: "B", second: "C" });
  assert.deepEqual(rivals(order, "A"), { benchmark: "B", first: "A", second: "C" });
  assert.deepEqual(rivals(order, "D"), { benchmark: "A", first: "D", second: "C" });
});
