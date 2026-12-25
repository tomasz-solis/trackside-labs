import assert from "node:assert/strict";
import { test } from "node:test";
import { firstPicks, gapInWords, raceOf } from "../lib/compare.ts";
import { race } from "../lib/data.ts";
import type { RacePage } from "../lib/schema.ts";
import { story } from "../lib/story.ts";

const abuDhabi = race("2026-abu-dhabi");
const austria = race("2026-austria");

/** The same race with another driver first in our order. */
function favour(page: RacePage, driver: string, win: number | null = null): RacePage {
  return {
    ...page,
    forecasts: page.forecasts.map((item) =>
      item.session === "R" && item.after === "Q" ? { ...item, rows: [{ ...item.rows[0]!, driver, win }, ...item.rows.slice(1).map((row) => ({ ...row, win: 20 }))] } : item,
    ),
  };
}

test("a favourite off the podium is the story, with the odds we gave", () => {
  assert.deepEqual(story(abuDhabi), {
    headline: "The favourite finished eighth",
    lead: "We gave Hadjar a 69% chance of winning in Abu Dhabi. Verstappen won from fourth, 1.7\u00a0s ahead of Piastri.",
    about: "HAD",
  });
});

test("odds are left out when another driver had better ones", () => {
  assert.match(story(favour(abuDhabi, "HAD", 15)).lead, /^We had Hadjar first in Abu Dhabi\./);
});

test("a favourite who retired did not finish", () => {
  assert.equal(story(favour(austria, "SAI")).headline, "The favourite did not finish");
});

test("otherwise it is how the race was won and what our favourite did", () => {
  const { headline, lead, about } = story(austria);
  assert.equal(headline, "Russell won Austria by 1.6\u00a0s");
  assert.ok(lead.endsWith("Both stopped twice. Our favourite, Russell, won."), lead);
  assert.equal(about, undefined);
  assert.ok(story(favour(austria, "ANT")).lead.endsWith("Our favourite, Antonelli, finished third."));
});

test("stops are not counted after a red flag, and a race without a forecast says nothing about one", () => {
  const { lead } = story({ ...austria, red_flag: true, forecasts: [] });
  assert.doesNotMatch(lead, /stopped|favourite/);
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
