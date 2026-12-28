import assert from "node:assert/strict";
import { test } from "node:test";
import { shareOfRace, type Versus } from "../lib/drivers.ts";
import { cornersOfRace, raceFinding, speed } from "../lib/gaps.ts";
import type { DriversPage, SeasonPage, TeamPace, Track } from "../lib/schema.ts";
import { drawn } from "../lib/teams.ts";
import { partsFinding, partsOf, partsTo, throttleFinding, throttleOf, trackFinding } from "../lib/track.ts";

const byRound = (values: number[]) => Object.fromEntries(values.map((value, index) => [String(index + 1), value]));
const plain = (text: string) => text.replaceAll("\u00a0", " ");
const lap = (slow: number, straights = 0) => ({ gap: slow + straights, slow, medium: 0, fast: 0, straights });

/** Eight races. Red loses 0.2 s in slow corners to Blue, and 0.5 s in the last one. Only one Red car drives race 2. */
const page = {
  seats: [
    { driver: "AAA", team: "Red", rounds: [1, 2, 3, 4, 5, 6, 7, 8] },
    { driver: "BBB", team: "Red", rounds: [1, 3, 4, 5, 6, 7, 8] },
    { driver: "CCC", team: "Blue", rounds: [1, 2, 3, 4, 5, 6, 7, 8] },
  ],
  qualifying: Object.fromEntries(
    [1, 2, 3, 4, 5, 6, 7, 8].map((round) => [
      String(round),
      { Q1: { AAA: lap(round === 8 ? 0.6 : 0.3), BBB: lap(round === 8 ? 0.4 : 0.1), CCC: lap(0) } },
    ]),
  ),
} as unknown as DriversPage;
const parts = partsOf(page);
const gaps = partsTo(parts, "Red", "Blue");

test("a team's time is the mean of the cars it had in Q1, against the picked team", () => {
  assert.equal(Number(gaps.slow.by_round["1"]!.toFixed(3)), 0.2);
  assert.equal(gaps.slow.by_round["2"], 0.3);
  assert.equal(Number(gaps.slow.middle!.median.toFixed(3)), 0.2);
  assert.deepEqual(Object.values(partsTo(parts, "Blue", "Blue").slow.by_round), Array(8).fill(0));
});

test("a car without a clear speed trace leaves its team to the other car, or out", () => {
  const cut = structuredClone(page) as unknown as { qualifying: Record<string, { Q1: Record<string, object> }> };
  cut.qualifying["1"]!.Q1.AAA = { gap: 0.3 };
  cut.qualifying["3"]!.Q1.AAA = cut.qualifying["3"]!.Q1.BBB = { gap: 0.3 };
  const left = partsOf(cut as unknown as DriversPage).Red!.slow;
  assert.equal(left["1"], 0.1);
  assert.equal("3" in left, false);
});

test("full throttle is ranked from the most, in one race or over the races every chosen team has", () => {
  const pedals = structuredClone(page) as unknown as { qualifying: Record<string, { Q1: Record<string, object> }> };
  for (const [round, { Q1 }] of Object.entries(pedals.qualifying)) {
    Object.assign(Q1.AAA!, { full_throttle: 58 });
    Object.assign(Q1.BBB!, { full_throttle: 60 });
    // Blue has no clear signal in race 3, and lifts far more in race 8.
    if (round !== "3") Object.assign(Q1.CCC!, { full_throttle: round === "8" ? 42 : 56 });
  }
  const own = partsOf(pedals as unknown as DriversPage);
  assert.deepEqual(throttleOf(own, ["Blue", "Red"], "1"), [{ name: "Red", value: 59 }, { name: "Blue", value: 56 }]);
  // A team without a clear signal keeps its row, at the end.
  assert.deepEqual(throttleOf(own, ["Blue", "Red"], "3"), [{ name: "Red", value: 59 }, { name: "Blue", value: undefined }]);
  // Seven shared races: Red drove race 2 with one car, at 58.
  assert.deepEqual(throttleOf(own, ["Blue", "Red"]).map(({ name, value }) => [name, Number(value!.toFixed(2))]), [["Red", 58.86], ["Blue", 54]]);
  assert.equal(throttleFinding(own, ["Red"], "Blue"), "Too early to compare: that takes 8 races.");
  assert.ok(throttleOf(parts, ["Blue", "Red"]).every(({ value }) => value === undefined));

  Object.assign(pedals.qualifying["3"]!.Q1.CCC!, { full_throttle: 56 });
  const eight = partsOf(pedals as unknown as DriversPage);
  assert.equal(throttleFinding(eight, ["Red"], "Blue"), "Clearly more than Blue: Red.");
  assert.equal(throttleFinding(eight, ["Blue"], "Red"), "Clearly less than Red: Blue.");
  assert.equal(throttleFinding(eight, ["Blue"], "Blue"), "Too close to Blue to separate: Blue.");
});

test("with one race picked, the scale fits that race and the usual one only", () => {
  const { slow } = gaps;
  assert.equal(drawn(slow).length, 8);
  assert.deepEqual(drawn(slow, "8").map((one) => Number(one.toFixed(3))), [0.5, 0.2]);
  assert.equal(drawn(slow, "9").length, 1);
  assert.deepEqual(drawn({ by_round: { "1": 0 }, middle: null }, "1"), [0]);
});

test("one race names what the team lost and the part that was unlike its usual race", () => {
  assert.equal(
    plain(partsFinding(gaps, "Red", "Blue", "8", "Monaco")),
    "Monaco: in Q1 Red was 0.50 s slower than Blue. Compared with usual it was 0.30 s worse in slow corners.",
  );
  assert.equal(
    plain(partsFinding(gaps, "Red", "Blue", "1", "Spain")),
    "Spain: in Q1 Red was 0.20 s slower than Blue. Every part of the lap was within 0.1 s of usual.",
  );
  assert.equal(partsFinding(gaps, "Red", "Blue", "9", "Italy"), "Italy: no clear speed trace of Red and Blue.");
});

test("a track is described by its corners and only by what is rare among the others", () => {
  const track = (slow: number, straights: number) =>
    ({ slow, medium: 20, fast: 20, straights, braking: 15, full_throttle: 60, top_speed: 330, corners: { slow: 3, medium: 6, fast: 0 } }) as Track;
  const season = (tracks: (Track | null)[]) => ({ races: tracks.map((one, index) => ({ round: index + 1, track: one })) }) as unknown as SeasonPage;
  const all = season([10, 20, 30, 40, 50, 60, 70, 80].map((slow) => track(slow, 90 - slow)));
  assert.equal(
    plain(trackFinding(all, "8", "Monaco")),
    "Monaco: 9 corners (3 slow and 6 medium). Cars reach 330 km/h. Of 8 tracks it has the most time in slow corners and the least time on straights.",
  );
  assert.equal(plain(trackFinding(season([track(10, 80)]), "1", "Spain")), "Spain: 9 corners (3 slow and 6 medium). Cars reach 330 km/h.");
  assert.equal(trackFinding(season([null]), "1", "Spain"), "Spain: no corner map yet, and without one a corner taken flat out counts as straight.");
  const wet = { races: [{ round: 1, track: null, wet_qualifying: true }] } as unknown as SeasonPage;
  assert.equal(trackFinding(wet, "1", "Brazil"), "Brazil: qualifying was wet, and a wet lap does not show what the track is made of.");
});

test("a value every track shares is neither the most nor the least", () => {
  const same = { slow: 20, medium: 20, fast: 20, straights: 40, braking: 15, full_throttle: 60, top_speed: 330, corners: { slow: 3 } } as unknown as Track;
  const season = { races: Array.from({ length: 8 }, (_, index) => ({ round: index + 1, track: same })) } as unknown as SeasonPage;
  assert.match(trackFinding(season, "1", "Spain"), /No part of the lap stands out among the others\.$/);
});

const team = (name: string, values: number[]) => {
  const own = { by_round: byRound(values), middle: values.length < 6 ? null : { median: values[0]!, low: 0, high: 9, races: values.length } };
  return { team: name, top_speed: own.by_round, top_speed_middle: own.middle, corners: { slow: own, medium: own, fast: { by_round: byRound(values.map((one) => 9 - one)), middle: null } } } as unknown as TeamPace;
};
const [quick, slow] = [team("Quick", [0, 0, 0, 0, 0, 0, 4]), team("Slow", [5, 5, 5, 5, 5, 5, 0])];
const both = { team_pace: [quick, slow], races: [] } as unknown as SeasonPage;
const say = (gap: number) => `${gap.toFixed(1)} km/h`;

test("one race names its fastest team and sets each picked team beside its usual race", () => {
  assert.equal(
    raceFinding(both, speed, say, quick, "7", "Italy", ["Slow"]),
    "Italy: Slow was the fastest. Slow was 4.0 km/h faster than Quick, 9.0 km/h better than usual.",
  );
  assert.equal(
    raceFinding(both, speed, say, quick, "1", "Spain", ["Slow"]),
    "Spain: Quick was the fastest. Slow was 5.0 km/h slower than Quick, as usual.",
  );
  assert.equal(raceFinding(both, speed, say, quick, "8", "Monaco", ["Slow"]), "Monaco: nothing fair to compare.");
});

test("the corners of one race name each fastest team once", () => {
  assert.equal(cornersOfRace(both, "1", "Spain"), "Spain: Quick was the fastest in slow and medium corners and Slow in fast ones.");
  assert.equal(cornersOfRace(both, "8", "Monaco"), "Monaco: no clear speed trace.");
  const slower = { ...both, team_pace: both.team_pace.map((one) => ({ ...one, corners: { ...one.corners, fast: { by_round: {}, middle: null } } })) };
  assert.equal(
    cornersOfRace(slower as unknown as SeasonPage, "1", "Spain"),
    "Spain: Quick was the fastest in slow and medium corners. No fast corner was measured there.",
  );
});

test("two drivers in one race: where each of them gained", () => {
  const share = (value: number) => ({ by_round: { "1": value }, middle: null });
  const two = { first: "AAA", second: "BBB", shares: { slow: share(-0.12), medium: share(0.05), fast: share(0), straights: share(-0.2) } } as unknown as Versus;
  assert.equal(
    plain(shareOfRace(two, { AAA: "Ann", BBB: "Bob" }, "1", "Spain")),
    "Spain: Ann gained 0.20 s on the straights and 0.12 s in slow corners; Bob gained 0.05 s in medium corners.",
  );
  assert.equal(shareOfRace(two, {}, "2", "Italy"), "Italy: no clear speed trace from both.");
});
