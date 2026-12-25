// Read the built pages. Run `npm run build` first.
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { existsSync, globSync, readFileSync } from "node:fs";
import { before, test } from "node:test";
import { signed, signedPace } from "../lib/chart.ts";
import { resultTo } from "../lib/compare.ts";
import { lastRace, race, season } from "../lib/data.ts";
import type { RacePage } from "../lib/schema.ts";
import { story } from "../lib/story.ts";
import { pairFinding, teamStory } from "../lib/team.ts";
import { slugOf } from "../lib/teams.ts";

/** Visible text only, as a browser without scripts shows it. */
function text(html: string): string {
  return html
    .replace(/<script[\s\S]*?<\/script>/g, "")
    .replace(/<!-- -->/g, "")
    .replace(/<[^>]+>/g, " ")
    .replace(/&nbsp;|\u00a0/g, " ")
    .replace(/\s+/g, " ");
}

let home = "";
let charts = "";
before(() => {
  assert.ok(existsSync("out/index.html"), "run `npm run build` first");
  home = readFileSync("out/index.html", "utf8");
  charts = readFileSync("out/charts.html", "utf8");
});

function assertGapTable(html: string, page: RacePage) {
  const winner = page.cars.find((car) => car.position === 1)!;
  const rows = [...html.matchAll(/<tr[^>]*>(<td[\s\S]*?)<\/tr>/g)].map(([, row]) => text(row!));
  assert.equal(rows.length, page.cars.length);
  page.cars.forEach((car, index) => {
    const parts = car.split ? [car.split.opening, car.split.stops, car.split.racing].map(signed) : [];
    for (const value of [String(car.position), car.name, ...parts, resultTo(car, winner, page.laps!)]) {
      assert.ok(rows[index]!.includes(` ${value} `), `${car.name}: ${value} not in "${rows[index]}"`);
    }
  });
}

test("home shows the last race, its state and every car as published", () => {
  const page = lastRace(season());
  assert.ok(text(home).includes(`${page.place}, round ${page.round} of ${page.year}. ${page.state_reason}`));
  assert.ok(text(home).includes(story(page).headline.replace("\u00a0", " ")));
  assertGapTable(home, page);
});

test("the charts page shows a full race as published", () => {
  assertGapTable(charts, race("2026-austria"));
});

test("a race with unreliable timing says so and draws no gap line", () => {
  const [, broken] = charts.split("where the timing cannot be trusted");
  assert.ok(charts.includes("<polyline"));
  assert.doesNotMatch(broken!, /<polyline/);
  assert.ok(text(charts).includes("No gap chart for this race: lap times are missing."));
});

test("every team page shows each race exactly as published", () => {
  const all = season();
  for (const team of all.team_pace) {
    const html = readFileSync(`out/teams/${slugOf(team.team)}.html`, "utf8");
    const words = text(html);
    assert.ok(words.includes(teamStory(all, team.team).headline.replaceAll("\u00a0", " ")), team.team);
    const pair = team.pairs[0]!;
    assert.ok(words.includes(pairFinding(pair, all.names).replaceAll("\u00a0", " ")), team.team);

    const rows = [...html.split("Every race in numbers")[1]!.matchAll(/<tr><th scope="row">([\s\S]*?)<\/tr>/g)];
    assert.equal(rows.length, all.races.length);
    all.races.forEach((race, index) => {
      const at = (values: Record<string, number>, write: (value: number) => string) => {
        const value = values[String(race.round)];
        return value === undefined ? "–" : write(value);
      };
      const plain = (value: number) => value.toFixed(2);
      const expected = [
        race.place, at(team.qualifying, plain), at(team.by_round, plain),
        at(pair.qualifying, signedPace), at(pair.race, signedPace), at(team.top_speed, signed),
      ];
      assert.equal(text(rows[index]![1]!).trim(), expected.join(" "), `${team.team}, ${race.place}`);
    });
  }
});

test("each page allows only its own scripts and links only to pages that exist", () => {
  for (const file of globSync("out/**/*.html")) {
    const html = readFileSync(file, "utf8");
    const policy = html.match(/<meta http-equiv="Content-Security-Policy" content="([^"]+)"/)?.[1] ?? "";
    assert.doesNotMatch(policy, /unsafe/, file);
    for (const [, code] of html.matchAll(/<script(?![^>]*\ssrc=)[^>]*>([\s\S]*?)<\/script>/g)) {
      assert.ok(policy.includes(createHash("sha256").update(code!).digest("base64")), file);
    }
    for (const [, path] of html.matchAll(/<a [^>]*href="\/([^"#]*)"/g)) {
      assert.ok(existsSync(`out/${path || "index"}.html`), `${file} links to /${path}`);
    }
  }
});

test("a build from the sample races says it is one", () => {
  assert.ok(text(home).includes("Sample data"));
});
