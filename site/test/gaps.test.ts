import assert from "node:assert/strict";
import { test } from "node:test";
import { cornerFinding, cornerGaps, gapFinding, speed, spreadFinding } from "../lib/gaps.ts";
import type { SeasonPage, TeamPace } from "../lib/schema.ts";
import { against, level, middleOf, pace, teamOrder } from "../lib/teams.ts";

const gaps = (values: number[]) => ({
  by_round: Object.fromEntries(values.map((value, index) => [String(index + 1), value])),
  middle: middleOf(values) && { ...middleOf(values)!, races: values.length },
});
/** The same values stand for top speed and, unless given, for every kind of corner. */
const team = (name: string, values: number[], fast = values) =>
  ({
    team: name, top_speed: gaps(values).by_round, top_speed_middle: gaps(values).middle,
    corners: { slow: gaps(values), medium: gaps(values), fast: gaps(fast) },
  }) as unknown as TeamPace;
const season = (...team_pace: TeamPace[]) => ({ team_pace, season_order_from_race: 5, races: [1, 2].map((round) => ({ round })) }) as unknown as SeasonPage;
const say = (gap: number) => `${gap.toFixed(1)} km/h`;

const quick = team("Quick", [0, 0, 1, 0, 2, 0, 0, 1]);
const close = team("Close", [1, 2, 0, 1, 0, 1, 2, 0]);
const slow = team("Slow", [6, 7, 6, 8, 7, 9, 6, 7], [0, 1, 0, 1, 0, 0, 1, 0]);
const all = season(slow, close, quick);

test("a range leaves out one race at each end from six races on, and none at five", () => {
  assert.equal(middleOf([1, 2, 3, 4]), null);
  assert.deepEqual(middleOf([1, 2, 3, 4, 5]), { median: 3, low: 1, high: 5 });
  assert.deepEqual(middleOf([6, 1, 5, 2, 4, 3]), { median: 3.5, low: 1, high: 6 });
  assert.deepEqual(middleOf([1, 2, 3, 4, 5, 6, 7, 8, 9]), { median: 5, low: 2, high: 8 });
  // A quarter of the chance to be wrong takes a wider range.
  assert.deepEqual(middleOf([1, 2, 3, 4, 5, 6, 7, 8, 9], 0.025 / 4), { median: 5, low: 1, high: 9 });
});

test("measured from a team, only the races both have count, and equal gaps are level", () => {
  assert.deepEqual(against(gaps([0.3, 0.5, 0.1]), gaps([0.1, 0.5])).by_round, { "1": 0.2, "2": 0 });
  // Without a published middle there is no typical gap yet, even with five races.
  assert.equal(against({ ...gaps([1, 1, 1, 1, 1]), middle: null }, gaps([0, 0, 0, 0, 0])).middle, null);
});

test("a team is level with the fastest unless it was clearly slower, race for race", () => {
  assert.deepEqual(level(all, speed).map((one) => one.team), ["Quick", "Close"]);
  assert.deepEqual(teamOrder(all, speed).map((one) => one.team), ["Quick", "Close", "Slow"]);
});

test("teams keep one order: by the gap to the fastest, race for race", () => {
  const top = team("Top", [0, 0, 0, 0, 5, 5, 5]);
  const [near, far] = [team("Near", [1, 1, 1, 9, 9, 9, 9]), team("Far", [6, 6, 6, 6, 6, 6, 6])];
  // Near's own middle is the higher one, yet it was typically closer to Top.
  assert.deepEqual(teamOrder(season(far, near, top), speed).map((one) => one.team), ["Top", "Near", "Far"]);
  // Too few races for a number of its own, but its dots stand between the two.
  const late = team("Late", [3, 3, 3, 8]);
  assert.deepEqual(teamOrder(season(far, late, near, top), speed).map((one) => one.team), ["Top", "Late", "Near", "Far"]);
  const long = { ...season(top, late), races: [1, 2, 3, 4, 5, 6, 7].map((round) => ({ round })) } as unknown as SeasonPage;
  assert.equal(gapFinding(long, speed, say, top, "Late"), "Too early to compare: that takes 6 measured races, and Late has 4.");
});

test("the spread is one sentence, and names only a last team far behind the rest", () => {
  assert.equal(spreadFinding(all, speed, say), "Quick was the fastest. Close was typically within 1.0 km/h of it, Slow 6.0 km/h slower.");
  assert.equal(spreadFinding(season(quick, close), speed, say), "Quick was the fastest. All others were typically within 1.0 km/h of it.");
  assert.equal(spreadFinding(season(team("New", [1, 2])), speed, say), "Too early to compare: that starts at race 6.");
});

test("a finding names the fastest, then how the rest compare with the team measured from", () => {
  assert.equal(gapFinding(all, speed, say, quick), "Quick was the fastest. Too close to Quick to separate: Close. Slow was clearly slower.");
  assert.equal(gapFinding(season(slow, quick), speed, say, quick), "Quick was the fastest. Slow was clearly slower.");
  assert.equal(gapFinding(all, speed, say, close), "Too close to Close to separate: Quick. Slow was clearly slower.");
  assert.equal(gapFinding(all, speed, say, slow), "Clearly faster than Slow: Quick and Close.");
  assert.equal(gapFinding(season(quick, close), speed, say, quick), "Quick was the fastest. Too close to Quick to separate: Close.");
  const also = team("Also", [6, 7, 6, 8, 7, 9, 6, 7]);
  assert.equal(gapFinding(season(quick, close, slow, also), speed, say, quick), "Quick was the fastest. Too close to Quick to separate: Close. The other 2 were clearly slower.");
});

test("on a team's page the finding is about that team", () => {
  assert.equal(gapFinding(all, speed, say, quick, "Close"), "Close was faster than Quick in 3 of 8 races: too close to separate.");
  assert.equal(gapFinding(all, speed, say, slow, "Quick"), "Quick was typically 6.0 km/h faster than Slow.");
  assert.equal(gapFinding(all, speed, say, quick, "Slow"), "Slow was typically 6.0 km/h slower than Quick.");
  assert.equal(gapFinding(all, speed, say, quick, "Quick"), gapFinding(all, speed, say, quick));
  assert.equal(gapFinding(season(team("New", [1, 2])), speed, say, team("New", [1, 2]), "New"), "Too early to compare: that starts at race 6.");
  const early = { ...team("New", [1, 2]), by_round: {}, median: null } as unknown as TeamPace;
  assert.equal(gapFinding(season(early), pace, say, early), "Too early to compare: that starts at race 5.");
});

test("a corner finding covers every kind once, each against the fastest team there", () => {
  assert.equal(cornerFinding(all, close), "Close was too close to the fastest to separate in slow, medium and fast corners.");
  assert.equal(cornerFinding(all, slow), "Slow was the fastest in fast corners and off the fastest in slow (6.0%) and medium (6.0%) ones.");
  assert.deepEqual(cornerGaps(all, slow).map(({ top }) => top.team), ["Quick", "Quick", "Slow"]);
  const late = team("Late", [3, 3, 3, 3, 3, 3], [1, 2]);
  assert.equal(cornerFinding(season(quick, late), late), "Late was off the fastest in slow (3.0%) and medium (3.0%) corners. Too early to say for fast ones.");
});
