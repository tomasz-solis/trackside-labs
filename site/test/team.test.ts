import assert from "node:assert/strict";
import { test } from "node:test";
import type { Middle, Pair, SeasonPage, TeamPace } from "../lib/schema.ts";
import { cornersFinding, driversHeadline, driversLead, paceHeadline, pairFinding, reachOf, score, teamStory } from "../lib/team.ts";
import { rivals } from "../lib/teams.ts";

const middle = (low: number, median: number, high: number): Middle => ({ low, median, high, races: 8 });
const names = { A: "Ann", B: "Bo" };
const pair = (qualifying_middle: Middle | null, race_middle: Middle | null): Pair =>
  ({ first: "A", second: "B", rounds: [1], race: {}, qualifying: {}, race_middle, qualifying_middle });

const weekends = { 1: -0.1, 2: 0.2, 3: 0.3 };
const duo = (saturday: Middle | null, sunday: Middle | null) =>
  ({ first: "A", second: "B", rounds: [1, 2, 3], qualifying: { by_round: weekends, middle: saturday }, race: { by_round: weekends, middle: sunday } });

const team = (name: string, gaps: number[], range?: [number, number, number]) =>
  ({
    team: name,
    by_round: Object.fromEntries(gaps.map((gap, index) => [index + 1, gap])),
    qualifying: Object.fromEntries(gaps.map((gap, index) => [index + 1, gap])),
    low: range?.[0] ?? null, median: range?.[1] ?? null, high: range?.[2] ?? null,
    qualifying_middle: range ? middle(...range) : null,
    top_speed: {}, top_speed_middle: null, corners: {}, pairs: [],
  }) as unknown as TeamPace;
const season = (...team_pace: TeamPace[]) =>
  ({
    year: 2027, season_order_from_race: 5, team_pace, names,
    races: ["Bahrain", "Japan"].map((place, index) => ({ round: index + 1, place, winner: "A" })),
  }) as unknown as SeasonPage;

const five = [0, 0, 0, 0, 0];
test("a team off the pace is measured from the fastest team, and told where it came closest", () => {
  const all = season(team("Fast", five, [0, 0, 0.1]), team("Slow", [1.5, 0.9, 1.2, 1.4, 1.1], [0.8, 1.3, 1.6]));
  assert.deepEqual(teamStory(all, "Slow"), {
    headline: "Slow was 1.20\u00a0s a lap slower than Fast",
    lead: "That is the typical gap over 5 races; in qualifying it was 1.20\u00a0s. Its closest race was Japan, 0.90\u00a0s a lap behind the quickest car.",
  });
  assert.deepEqual(teamStory(all, "Fast"), {
    headline: "Fast was the fastest",
    lead: "The quickest car on race day in 5 of 5 races, and in qualifying in 5 of 5.",
  });
});

test("one team is the fastest, and a team too close to separate from it is never called one of the fastest", () => {
  const all = season(team("One", [0, 0, 0.5, 0, 0], [0, 0, 0.5]), team("Two", [0.4, 0.2, 0, 0.3, 0.3], [0, 0.3, 0.4]), team("Three", [1, 1, 1, 1, 1], [1, 1, 1]));
  assert.equal(teamStory(all, "One").headline, "One was the fastest");
  assert.match(teamStory(all, "One").lead, / Too close to separate from it in the race: Two\.$/);
  assert.equal(teamStory(all, "Two").headline, "Two was too close to separate from One");
  assert.match(teamStory(all, "Two").lead, /^Behind One in 4 of 5 races, typically by 0\.30\u00a0s a lap; /);
  assert.equal(teamStory(all, "Three").headline, "Three was 1.00\u00a0s a lap slower than One");
});

test("the headline on pace covers qualifying and the race", () => {
  const [one, two] = [team("One", five, [0, 0, 0]), team("Two", [1, 1, 1, 1, 1], [1, 1, 1])];
  assert.equal(paceHeadline(season(one, two)), "One had the best pace, in qualifying and in the race");
  const saturday = { ...two, qualifying: one.qualifying, qualifying_middle: one.qualifying_middle };
  const swapped = season({ ...one, qualifying: two.qualifying, qualifying_middle: two.qualifying_middle }, saturday);
  assert.equal(paceHeadline(swapped), "One had the best race pace, Two the best in qualifying");
  assert.equal(paceHeadline(season(team("Fast", [0.5, 0]), team("Slow", [0, 0.9]))), "Fast had the best race pace in Japan");
});

test("the headline names one team as the best, at most two more, and none before anything is measured", () => {
  const level = ["A", "B", "C", "D"].map((name) => team(name, five, [0, 0, 0]));
  assert.equal(paceHeadline(season(...level.slice(0, 3))), "A had the best race pace, B and C too close to separate");
  assert.equal(paceHeadline(season(...level)), "A had the best race pace, three teams too close to separate");
  assert.equal(paceHeadline({ ...season(), races: [] } as SeasonPage), "No race pace has been measured yet");
});

test("the corner finding names one fastest team in each kind and counts the ones too close to it", () => {
  const kind = (gap: number) => ({ by_round: Object.fromEntries([1, 2, 3, 4, 5, 6].map((round) => [round, gap])), middle: middle(gap, gap, gap) });
  const car = (name: string, slow: number, medium: number, fast: number) =>
    ({ ...team(name, five), corners: { slow: kind(slow), medium: kind(medium), fast: kind(fast) } }) as TeamPace;
  assert.equal(
    cornersFinding(season(car("One", 0, 0, 0), car("Two", 0, 0, 2))),
    "One was the fastest in slow, medium and fast corners. Teams too close behind to separate: one in slow and one in medium corners.",
  );
  assert.equal(cornersFinding(season(car("One", 0, 0, 1), car("Two", 1, 1, 0))), "One was the fastest in slow and medium corners and Two in fast ones.");
  const early = { by_round: { 1: 0 }, middle: null };
  const start = { ...team("One", [0]), corners: { slow: early, medium: early, fast: early } } as unknown as TeamPace;
  assert.equal(cornersFinding(season(start)), "Too early to compare: that starts at race 6.");
});

test("the driver headline counts teams with one clearly faster driver", () => {
  const car = (saturday: Middle | null, sunday: Middle | null) => ({ ...team("One", five), pairs: [pair(saturday, sunday)] }) as TeamPace;
  const [clear, close] = [middle(0.1, 0.2, 0.3), middle(-0.1, 0.1, 0.2)];
  assert.equal(driversHeadline(season(car(clear, close), car(close, close))), "In 1 of 2 teams one driver was clearly faster");
  assert.equal(driversHeadline(season(car(close, null))), "No driver was clearly faster than their teammate");
  assert.equal(driversHeadline(season(car(null, null))), "Teammates, race by race");
  assert.match(driversLead(season(car(clear, close), car(close, close))), /^That is Bo\. Pick any two drivers/);
  assert.match(driversLead(season(car(close, null))), /^Pick any two drivers/);
});

test("a pair's chart fits nine in ten of its weekends, so close drivers do not look level", () => {
  assert.equal(reachOf([0.1, -0.12, 0.2, -0.05, 0.15, 0.1, 0.1, 0.1, 0.28, 1.9]), 0.3);
  assert.equal(reachOf([1.2, -0.9]), 1.5);
  assert.equal(reachOf([]), 0.2);
  assert.equal(reachOf([4]), 3);
});

test("before there is an order a team page speaks of its last race only", () => {
  const all = season(team("Fast", [0.5, 0]), team("Slow", [0, 0.9]));
  assert.equal(teamStory(all, "Slow").headline, "Slow was second fastest in Japan");
  assert.equal(teamStory(all, "Fast").headline, "Fast was the fastest in Japan");
  assert.equal(teamStory(all, "Fast").lead, "That is one race, not a season order: that starts at race 5.");
});

test("a driver is named as faster only when the whole range says so", () => {
  const [ahead, behind, open] = [middle(-0.3, -0.2, -0.1), middle(0.1, 0.2, 0.3), middle(-0.1, 0.1, 0.3)];
  assert.equal(pairFinding(duo(ahead, ahead), names), "Ann was faster on both days: typically 0.20\u00a0s in qualifying and 0.20\u00a0s a lap in the race.");
  assert.equal(pairFinding(duo(behind, open), names), "Bo was faster in qualifying, typically 0.20\u00a0s. Bo was faster in 2 of 3 races: too close to call.");
  assert.equal(pairFinding(duo(open, ahead), names), "Ann was faster in the race, typically 0.20\u00a0s a lap. Bo was faster in 2 of 3 qualifying sessions: too close to call.");
  assert.equal(pairFinding(duo(ahead, behind), names), "Ann was faster in qualifying, typically 0.20\u00a0s. Bo was faster in the race, typically 0.20\u00a0s a lap.");
  assert.equal(pairFinding(duo(open, null), names), "Bo was faster in 2 of 3 qualifying sessions: too close to call. The race is too early to call.");
  // An unclear pair gets the count and the verdict together, and no seconds.
  assert.equal(pairFinding(duo(open, open), names), "Bo was faster in 2 of 3 qualifying sessions and in 2 of 3 races: both too close to call.");
  assert.doesNotMatch(pairFinding(duo(null, null), names), /Ann|Bo/);
  assert.equal(pairFinding({ ...duo(null, null), rounds: [] }, names), "Ann and Bo were never in the same race.");
});

test("a level weekend counts for neither driver", () => {
  assert.deepEqual(score({ "1": -0.1, "2": 0, "3": 0.2, "4": 0.3 }), [1, 2]);
});

test("a team starts against the fastest and the one just ahead of it", () => {
  const order = ["A", "B", "C", "D"].map((name) => team(name, []));
  assert.deepEqual(rivals(order), { benchmark: "A", first: "B", second: "C" });
  assert.deepEqual(rivals(order, "A"), { benchmark: "B", first: "A", second: "C" });
  assert.deepEqual(rivals(order, "D"), { benchmark: "A", first: "D", second: "C" });
});
