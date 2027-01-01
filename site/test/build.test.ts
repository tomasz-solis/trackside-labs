// Read the built pages. Run `npm run build` first.
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { existsSync, globSync, readFileSync } from "node:fs";
import { before, test } from "node:test";
import { signed, signedPace } from "../lib/chart.ts";
import { resultTo } from "../lib/compare.ts";
import { drivers, isSample, lastRace, names, race, raced, reviewed, season, seasons, upcoming } from "../lib/data.ts";
import { pedalFinding, PEDALS, shareFinding, SHARES, versus } from "../lib/drivers.ts";
import type { RacePage } from "../lib/schema.ts";
import { raceLine, story, winsFinding } from "../lib/story.ts";
import { accuracyOf, accuracyStory, calls, favouriteFinding, madeAt, missing, MOMENTS, sessionFinding, weekendFinding, worst } from "../lib/accuracy.ts";
import { cornerFinding, CORNERS, gapFinding, speed, spreadFinding } from "../lib/gaps.ts";
import { cornersFinding, driversHeadline, paceHeadline, pairFinding, teamStory } from "../lib/team.ts";
import { against, lastRace as lastPace, middleOf, pace, qualifying as saturday, rivals, slugOf, teamOrder } from "../lib/teams.ts";
import { marginFinding, seasonStory, titleFinding, total } from "../lib/season.ts";
import { partsOf } from "../lib/track.ts";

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
  assert.ok(text(home).includes(`Round ${page.round}. ${page.state_reason}`));
  assert.ok(text(home).includes(story(page).headline.replace("\u00a0", " ")));
  assertGapTable(home, page);
});

test("home goes on from the race to its season, and gives no team order before there is one", () => {
  const all = season();
  const [words, page] = [text(home), lastRace(all)];
  const [opening, below] = [home.split("</h1>")[1]!.split("<select")[0]!, home.split(/<h2>Team pace/)[1]!];
  assert.match(opening, new RegExp(`<a href="/races/${page.slug}">The whole race</a>`));
  const dots = new Set([...below.matchAll(/title="([^:"]+): [+−]?[\d.]+ s"/g)].map(([, place]) => place));
  if (all.team_pace.some((team) => team.median !== null)) {
    const [top] = teamOrder(all) as [ReturnType<typeof teamOrder>[number]];
    assert.ok(words.includes(`Team pace after ${all.races.length} races`));
    assert.ok(words.includes(gapFinding(all, pace, (gap) => `${gap.toFixed(2)} s a lap`, top)));
    assert.ok(dots.size > 1);
  } else {
    const { place } = lastPace(all)!;
    assert.ok(words.includes(`The order of the season starts at race ${all.season_order_from_race}.`));
    assert.deepEqual([...dots], [place]);
    assert.doesNotMatch(words, /Team pace after/);
  }
  // Team pace comes before the prediction, also on a phone.
  assert.ok(below.includes("Prediction against result"));
  const before = all.races.slice(-4, -1).reverse();
  assert.equal(words.includes("Race wins"), before.length > 0);
  if (before.length) assert.ok(words.includes(winsFinding(all)));
  const [, wins = ""] = below.split("Race wins");
  assert.deepEqual([...wins.matchAll(/<h3><a href="\/races\/([^"]+)"/g)].map(([, to]) => to), before.map(({ slug }) => slug));
  for (const race of before) assert.ok(words.includes(raceLine(race, all.names).replaceAll("\u00a0", " ")), race.slug);
});

const list = (html: string) =>
  [...html.match(/<ol id="races"[^>]*popover[^>]*>([\s\S]*?)<\/ol>/)![1]!.matchAll(/href="\/races\/([^"]+)"/g)].map(([, to]) => to);

/** A race page names its race and year in its title, above its heading and for search engines. */
function assertNamed(html: string, page: ReturnType<typeof race>, rest: string) {
  const name = `${page.race} ${page.year}`;
  assert.ok(html.includes(`<title>${name}${rest} | Trackside Labs</title>`), page.slug);
  assert.equal(text(html.match(/<hgroup>([\s\S]*?)<h1>/)![1]!).trim(), name);
  const about = JSON.parse(html.match(/<script type="application\/ld\+json">([\s\S]*?)<\/script>/)![1]!) as Record<string, unknown>;
  assert.deepEqual([about["@type"], about.name, about.startDate], ["SportsEvent", name, page.sessions.R]);
}

test("every finished race has its own page, and the dropdown on it leads to its whole season", () => {
  const { year, races } = season();
  for (const to of [`/races/${races.at(-1)!.slug}">Races`, `/teams/${year}">Teams`, `/accuracy/${year}">Accuracy`]) {
    assert.ok(home.includes(`<a href="${to}</a>`), to);
  }
  const pages = seasons().flatMap((one) => [...one.races, ...one.upcoming]);
  assert.equal(globSync("out/races/*.html").length, pages.length);
  for (const { slug, place } of raced().flatMap((one) => one.races)) {
    const html = readFileSync(`out/races/${slug}.html`, "utf8");
    const page = race(slug);
    const words = text(html);
    assertNamed(html, page, ": F1 result and race analysis");
    assert.equal(text(html.match(/<h1>([\s\S]*?)<\/h1>/)![1]!), story(page).headline.replaceAll("\u00a0", " "), slug);
    assertGapTable(html, page);
    assert.deepEqual(list(html), pages.filter((one) => one.slug.startsWith(`${page.year}-`)).map((one) => one.slug), slug);
    assert.match(html, new RegExp(`href="/races/${slug}" aria-current="page"`), slug);
    assert.ok(words.includes(`Race: ${place}`), slug);
    if (page.no_forecast_reason) assert.ok(words.includes(page.no_forecast_reason), slug);
    if (!page.cars.some((car) => car.gaps)) assert.ok(words.includes("No gap chart for this race"), slug);
  }
});

test("a race without a result has its page, its predictions and its times, and home links to it", () => {
  assert.ok(!isSample || upcoming().length > 0, "the sample data holds the next race");
  for (const { slug } of upcoming()) {
    const html = readFileSync(`out/races/${slug}.html`, "utf8");
    const [words, page] = [text(html), race(slug)];
    assert.ok(home.includes(`href="/races/${slug}"`), slug);
    assert.ok(words.includes(story(page, names()).headline), slug);
    assert.ok(words.includes(`Round ${page.round}. ${page.state_reason}`), slug);
    assertNamed(html, page, page.forecasts.length ? " predictions: F1 qualifying and race" : ": F1 session times");
    for (const start of Object.values(page.sessions)) assert.ok(html.includes(`<time dateTime="${start}">${start.slice(11, 16)}</time>`), start);
    const orders = [...html.matchAll(/<ol class="[^"]*(?:left|right)[^"]*">([\s\S]*?)<\/ol>/g)].map(([, order]) => text(order!).trim());
    // The race weekend's own pair first, then the sprint's. Half a pair is not drawn.
    const shown = ([["Q", "R"], ["SQ", "SPRINT"]] as const).flatMap((pair) => {
      const found = pair.flatMap((session) => page.forecasts.findLast((item) => item.session === session) ?? []);
      return found.length === 2 ? found : [];
    });
    assert.deepEqual(orders, shown.map(({ rows }) => rows.map((row) => `${names()[row.driver] ?? row.driver} ${row.position}`).join(" ")));
  }
});

test("each season keeps its own pages, and each page leads to the same one of the other seasons", () => {
  const every = raced().map(({ year }) => year);
  for (const { year, team_pace } of raced()) {
    for (const path of [`teams/${year}`, `teams/${year}/drivers`, `accuracy/${year}`, `teams/${year}/${slugOf(team_pace[0]!.team)}`]) {
      const html = readFileSync(`out/${path}.html`, "utf8");
      assert.ok(text(html).includes(`${year}, after `), path);
      const [, state] = html.match(/<p class="state">([\s\S]*?)<\/p>/)!;
      const linked = [...state!.matchAll(/<a href="[^"]*">(\d+)<\/a>/g)].map(([, to]) => Number(to));
      assert.deepEqual(linked, every.filter((other) => other !== year), path);
    }
  }
});

test("a season has its review once an order means something, with every race and all points", () => {
  assert.ok(raced().some(reviewed));
  for (const all of raced()) {
    const file = `out/${all.year}.html`;
    assert.equal(existsSync(file), reviewed(all), file);
    if (!reviewed(all)) continue;
    const html = readFileSync(file, "utf8");
    const words = text(html).replaceAll("\u00a0", " ");
    const { headline, lead } = seasonStory(all);
    for (const said of [headline, lead, titleFinding(all), marginFinding(all)]) assert.ok(said && words.includes(said.replaceAll("\u00a0", " ")), said);
    const rows = [...html.matchAll(/<tr><th scope="row">([\s\S]*?)<\/tr>/g)].map(([, row]) => text(row!).trim().replace(/\s+/g, " "));
    const standings = [...all.driver_points, ...all.team_points].map((one) => `${all.names[one.name] ?? one.name} ${one.wins} ${total(one)}`);
    assert.deepEqual(rows.slice(0, standings.length), standings);
    assert.deepEqual(rows.slice(standings.length).map((row) => all.races.findIndex(({ place }) => row.startsWith(`${place} `))), all.races.map((_, index) => index));
    for (const { slug } of all.races) assert.ok(html.includes(`href="/races/${slug}"`), slug);
  }
  assert.ok(home.includes(`href="/${raced().find(reviewed)!.year}"`));
});

test("the charts page shows a full race as published", () => {
  const shown = raced().flatMap((one) => one.races).find(({ slug }) => text(charts).includes(`${race(slug).race} ${race(slug).year}`));
  assertGapTable(charts, race(shown!.slug));
});

test("a race with unreliable timing says so and draws no gap line", () => {
  if (season().races.every(({ slug }) => race(slug).cars.some((car) => car.gaps))) return;
  const [, broken] = charts.split("where the timing cannot be trusted");
  assert.ok(charts.includes("<polyline"));
  assert.doesNotMatch(broken!, /<polyline/);
  assert.ok(text(charts).includes("No gap chart for this race: lap times are missing."));
});

const kmh = (gap: number) => `${gap.toFixed(1)} km/h`;

test("the teams tab is two pages, cars and drivers, each with one set of choices and a head for every part", () => {
  for (const all of raced()) {
    const views = {
      [`teams/${all.year}`]: [
        paceHeadline(all),
        ["Team 1", "Team 2", "Measured against", "Race", "Pace in"],
        ["Pace", "race by race", "Where the time goes in qualifying", "Top speed", "Corners"],
        ["Qualifying", "Race", "The track", "against", "Slow", "Medium", "Fast"],
      ],
      [`teams/${all.year}/drivers`]: [driversHeadline(all), ["Driver 1", "Driver 2", "Race"], ["Teammates head to head", "against", "Where the time goes in qualifying", "Full throttle and braking in qualifying"], ["Qualifying", "Race"]],
    } as const;
    for (const [path, [headline, boxes, parts, charts]] of Object.entries(views)) {
      const html = readFileSync(`out/${path}.html`, "utf8");
      assert.equal(text(html.match(/<h1>([\s\S]*?)<\/h1>/)![1]!), headline, path);
      assert.deepEqual([...html.matchAll(/<label[^>]*><span>([^<]*)<\/span>/g)].map(([, label]) => label), boxes, path);
      assert.match(html, new RegExp(`<a href="/${path}" aria-current="page">`), path);
      const heads = (level: number) => [...html.matchAll(new RegExp(`<h${level}[^>]*>([\\s\\S]*?)</h${level}>`, "g"))].map(([, head]) => text(head!));
      for (const [found, expected] of [[heads(2), parts], [heads(3), charts]] as const) {
        assert.equal(found.length, expected.length, path);
        expected.forEach((words, index) => assert.ok(found[index]!.includes(words), `${path}: ${found[index]}`));
      }
    }
    const cars = text(readFileSync(`out/teams/${all.year}.html`, "utf8"));
    for (const said of [cornersFinding(all), spreadFinding(all, speed, kmh), "All races", ...all.races.map((one) => one.place)]) assert.ok(cars.includes(said), said);
    // A dot names its race, on every chart that has one per race.
    const { round, place } = all.races[0]!;
    const paces = readFileSync(`out/teams/${all.year}.html`, "utf8");
    const zero = all.team_pace.find(({ team }) => team === rivals(teamOrder(all)).benchmark)!;
    for (const team of all.team_pace) {
      const gap = against(saturday(team), saturday(zero)).by_round[round];
      if (gap !== undefined) assert.ok(paces.includes(`title="${place}: ${signedPace(gap)}`), team.team);
    }
  }
});

test("teammates have the same gaps on the drivers page as in the season file", () => {
  for (const all of raced()) {
    for (const { team, pairs } of all.team_pace) {
      for (const pair of pairs.slice(0, 1)) {
        const two = versus(drivers(all.year), pair.first, pair.second, team);
        assert.deepEqual(two.qualifying.by_round, pair.qualifying, team);
        assert.deepEqual(two.race.by_round, pair.race, team);
      }
    }
  }
});

test("every team page shows each race exactly as published", () => {
  for (const all of raced()) {
    for (const team of all.team_pace) {
      const html = readFileSync(`out/teams/${all.year}/${slugOf(team.team)}.html`, "utf8");
      const words = text(html);
      assert.ok(words.includes(teamStory(all, team.team).headline.replaceAll("\u00a0", " ")), team.team);
      assert.ok(words.includes(cornerFinding(all, team)), team.team);
      const top = teamOrder(all, speed)[0]!;
      assert.ok(words.includes(team === top ? spreadFinding(all, speed, kmh) : gapFinding(all, speed, kmh, top, team.team)), team.team);
      const pair = versus(drivers(all.year), team.pairs[0]!.first, team.pairs[0]!.second, team.team);
      for (const said of [pairFinding(pair, all.names), shareFinding(pair, all.names), pedalFinding(pair, all.names)]) {
        assert.ok(words.includes(said.replaceAll("\u00a0", " ")), team.team);
      }

      // Three folded tables, one row per race in each: the drivers' seconds, their pedals, then the car.
      const rows = [...html.matchAll(/<tr><th scope="row">([\s\S]*?)<\/tr>/g)];
      assert.equal(rows.length, 2 * pair.rounds.length + all.races.length);
      all.races.forEach((race, index) => {
        const at = (values: Record<string, number>, write: (value: number) => string) => {
          const value = values[String(race.round)];
          return value === undefined ? "–" : write(value);
        };
        const plain = (value: number) => value.toFixed(2);
        const car = [
          race.place, at(team.qualifying, plain), at(team.by_round, plain),
          ...[team.top_speed, ...CORNERS.map((kind) => team.corners[kind].by_round)].map((values) => at(values, (value) => value.toFixed(1))),
        ];
        assert.equal(text(rows[index + 2 * pair.rounds.length]![1]!).trim(), car.join(" "), `${team.team}, ${race.place}`);
        const row = pair.rounds.indexOf(race.round);
        if (row < 0) return;
        const both = [pair.qualifying, ...SHARES.map((name) => pair.shares[name]), pair.race].map((gaps) => at(gaps.by_round, signedPace));
        assert.equal(text(rows[row]![1]!).trim(), [race.place, ...both].join(" "), `${team.team}, ${race.place}`);
        const feet = PEDALS.flatMap((name) => [0, 1].map((side) => pair.pedals[name].own[race.round]?.[side]?.toFixed(1) ?? "–"));
        assert.equal(text(rows[row + pair.rounds.length]![1]!).trim(), [race.place, ...feet].join(" "), `${team.team}, ${race.place}`);
      });
    }
  }
});

test("the accuracy page opens on the predictions made before the weekend, exactly as published", () => {
  for (const all of raced()) {
    const html = readFileSync(`out/accuracy/${all.year}.html`, "utf8");
    const words = text(html);
    const pages = all.races.map(({ slug }) => race(slug));
    const early = madeAt(all, pages, "PRE");
    const plain = (said: string) => said.replaceAll("\u00a0", " ");
    assert.ok(words.includes(plain(accuracyStory(early).headline)));
    assert.ok(words.includes(favouriteFinding(early)));
    assert.match(html, /<option value="PRE" selected="">Pre-weekend<\/option>/);
    assert.deepEqual([...html.split("</fieldset>")[0]!.matchAll(/<option value="(\w+)"/g)].map(([, key]) => key), MOMENTS.map(([key]) => key));
    // Practice is the most a prediction here has seen.
    assert.doesNotMatch(words, /after (sprint )?quali/i);
    const heads = [...html.matchAll(/<h2>([\s\S]*?)<\/h2>/g)].map(([, head]) => text(head!));
    for (const session of ["qualifying", "race"] as const) {
      const { title, text: why } = sessionFinding(early, session);
      const said = [title, why, missing(early, session) ?? "", weekendFinding(all, session), ...worst(early, session).flatMap(({ race, off, reasons }) => [`${race.place} , ${off}`, ...reasons])];
      for (const one of said) assert.ok(words.includes(plain(one)), one);
      // One bar per race, with the published number.
      const chart = html.split(`<h2>${title}</h2>`)[1]!.split("<ol>")[1]!.split("</ol>")[0]!;
      const rows = [...chart.matchAll(/<li[\s\S]*?<\/li>/g)].map(([row]) => text(row!).trim());
      assert.equal(rows.length, all.races.length);
      all.races.forEach(({ round, place }, index) => {
        const value = accuracyOf(all, session).by_checkpoint.PRE?.[String(round)];
        assert.ok(rows[index]!.startsWith(place), place);
        assert.ok(rows[index]!.endsWith(value === undefined ? "no prediction" : `${value.toFixed(1)} places off`), rows[index]);
      });
      // One dot per race with a prediction in the trend.
      const part = html.split(`<h2>${session === "race" ? "Race" : "Qualifying"}: the trend</h2>`)[1]!.split("</figure>")[0]!;
      const dots = [...part.matchAll(/title="([^"]+)"/g)].map(([, one]) => one);
      const published = accuracyOf(all, session).by_checkpoint.PRE ?? {};
      assert.deepEqual(
        dots,
        all.races.flatMap(({ round, place }) => (round in published ? [`${place}: Prediction ${published[round]!.toFixed(1)} places off`] : [])),
      );
      // One row per driver and one cell per race in the grid.
      const grid = html.split(": every driver in every race</h2>")[session === "race" ? 2 : 1]!.split("</table>")[0]!;
      const made = calls(all.races, pages, session, "PRE");
      const cells = [...grid.matchAll(/data-said="([^"]+)"/g)].map(([, one]) => one);
      assert.equal(cells.length, made.flatMap(({ rows }) => rows?.filter((row) => row[2] !== null) ?? []).length);
    }
    // The single race stays folded, and opens on the last one with a prediction.
    assert.match(html, /<details><summary>One race: predicted against the real result<\/summary>/);
    // Qualifying stands left of the race in every pair, as in a weekend.
    const [quali, final] = (["qualifying", "race"] as const).map((session) => plain(sessionFinding(early, session).title));
    assert.equal(heads.indexOf(final!), heads.indexOf(quali!) + 1);
    assert.equal(heads.indexOf("Race predictions as practice goes on"), heads.indexOf("Qualifying predictions as practice goes on") + 1);
    const rows = [...html.split("Every race in numbers")[1]!.matchAll(/<tr><th scope="row">([\s\S]*?)<\/tr>/g)];
    assert.equal(rows.length, all.races.length);
    early.races.forEach((race, index) => {
      const name = (driver: string | null) => (driver ? all.names[driver] : "–");
      const off = (values: Record<string, number>) => values[String(race.round)]?.toFixed(1) ?? "–";
      const expected = [race.place, name(race.favourite), name(race.winner), off(early.qualifying_accuracy.ours), off(early.race_accuracy.ours)];
      assert.equal(text(rows[index]![1]!).trim(), expected.join(" "), race.place);
    });
  }
});

test("the four parts of a lap add up, for every track and every team", () => {
  for (const all of raced()) {
    for (const { place, track } of all.races) {
      if (track) assert.ok(Math.abs(track.slow + track.medium + track.fast + track.straights - 100) < 0.25, place);
    }
    const page = drivers(all.year);
    const parts = partsOf(page);
    for (const { round, place } of all.races) {
      for (const [team, own] of Object.entries(parts)) {
        const laps = page.seats
          .filter((seat) => seat.team === team && seat.rounds.includes(round))
          .flatMap(({ driver }) => page.qualifying[String(round)]?.Q1?.[driver] ?? [])
          .filter((lap) => typeof lap.straights === "number");
        if (!laps.length) continue;
        const gap = laps.reduce((sum, lap) => sum + lap.gap, 0) / laps.length;
        // The parts are measured from the quickest lap that could be split, so every team shares one offset.
        const sum = SHARES.reduce((total, share) => total + (own[share][String(round)] ?? 0), 0);
        const [other] = Object.values(page.qualifying[String(round)]!.Q1!).filter((lap) => typeof lap.straights === "number");
        const offset = other!.gap - SHARES.reduce((total, share) => total + (other![share] ?? 0), 0);
        assert.ok(Math.abs(gap - offset - sum) < 0.006, `${team}, ${place}`);
      }
    }
  }
});

test("a middle worked out in the browser equals the published one", () => {
  for (const { qualifying, qualifying_middle, top_speed, top_speed_middle, corners } of raced().flatMap((one) => one.team_pace)) {
    for (const [values, published] of [[qualifying, qualifying_middle], [top_speed, top_speed_middle], [corners.slow.by_round, corners.slow.middle]] as const) {
      // The file has none before race 6, and the pages then draw none either.
      if (!published) continue;
      const own = middleOf(Object.values(values))!;
      assert.deepEqual({ ...own, median: Number(own.median.toFixed(3)) }, { median: published.median, low: published.low, high: published.high });
    }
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

test("no page speaks of its maker, or excuses a prediction for being one", () => {
  for (const file of globSync("out/**/*.html")) {
    const words = text(readFileSync(file, "utf8"));
    assert.doesNotMatch(words, /\b(we|our|ours|us)\b/i, file);
    assert.doesNotMatch(words, /grid was known|before the grid/i, file);
  }
});

test("a page shared as a link brings its own picture", () => {
  const races = seasons().flatMap((one) => [...one.races, ...one.upcoming]);
  assert.equal(globSync("out/share/*.png").length, races.length + 1);
  for (const [path, name] of [["index", "site"], ...races.map(({ slug }) => [`races/${slug}`, slug])]) {
    const html = readFileSync(`out/${path}.html`, "utf8");
    assert.ok(html.includes(`<meta property="og:image" content="https://www.tracksidelabs.com/share/${name}.png"/>`), path);
    assert.ok(html.includes('<meta name="twitter:card" content="summary_large_image"/>'), path);
    // The size every PNG file states in its first bytes.
    const picture = readFileSync(`out/share/${name}.png`);
    assert.deepEqual([picture.readUInt32BE(16), picture.readUInt32BE(20)], [1200, 630], name);
  }
  // Google does not list SVG among the icons it shows.
  assert.match(home, /<link rel="icon" href="\/icon\.png[^"]*" sizes="192x192" type="image\/png"\/>/);
});

test("every page leads to the season, the drivers and the method, and the method gives the published accuracy", () => {
  const all = season();
  const links = [...(reviewed(all) ? [`/${all.year}`] : []), `/teams/${all.year}/drivers`, "/how-it-works"];
  for (const file of globSync("out/**/*.html").filter((file) => !/_not-found/.test(file))) {
    const [, footer] = readFileSync(file, "utf8").split('<footer class="bottom">');
    assert.deepEqual([...footer!.split("</nav>")[0]!.matchAll(/href="([^"]+)"/g)].map(([, to]) => to), links, file);
  }
  const [, headline] = readFileSync(`out/accuracy/${all.year}.html`, "utf8").match(/<h1>([\s\S]*?)<\/h1>/)!;
  const method = text(readFileSync("out/how-it-works.html", "utf8"));
  for (const number of text(headline!).match(/\d+\.\d/g) ?? [text(headline!)]) assert.ok(method.includes(number), number);
});

test("the season prediction says what its saved forecast says, and home links to it without a chance", () => {
  const page = text(readFileSync("out/season-predictions/2027/early.html", "utf8"));
  const file = globSync("forecasts/*.json").sort().at(-1)!;
  const { drivers, teams, made } = JSON.parse(readFileSync(file, "utf8"));
  const chance = (rows: { name: string; title: number }[], name: string) => Math.round(100 * rows.find((row) => row.name === name)!.title);
  assert.equal(file.slice(-15, -5), made);
  assert.ok(page.includes(`Made on ${new Date(made).toLocaleDateString("en-GB", { dateStyle: "long", timeZone: "UTC" })}`));
  assert.deepEqual([chance(drivers, "VER"), chance(drivers, "ANT")], [25, 25]);
  assert.ok(chance(drivers, "RUS") < 25);
  assert.ok(page.includes(`another team wins in ${100 - chance(teams, "Mercedes")} of 100`));
  const [bar] = home.match(/<a [^>]*href="\/season-predictions\/2027\/early"><span>.*?<\/a>/s)!;
  assert.doesNotMatch(bar, /%/);
});

test("only a build from the sample races says it is one", () => {
  assert.equal(text(home).includes("Sample data"), isSample);
});

test("every page for readers names its own address, and the sitemap lists exactly those", () => {
  const host = "https://www.tracksidelabs.com";
  const expected = globSync("out/**/*.html")
    .map((file) => file.replaceAll("\\", "/").replace(/^out/, "").replace(/\.html$/, ""))
    .filter((path) => !["/404", "/_not-found", "/charts"].includes(path));
  for (const path of expected) {
    const html = readFileSync(`out${path}.html`, "utf8");
    const address = path === "/index" ? host : host + path;
    assert.ok(html.includes(`<link rel="canonical" href="${address}"/>`), path);
    assert.ok(html.includes(`<meta property="og:url" content="${address}"/>`), path);
    assert.match(html, /<meta property="og:title" content="[^"]+"/, path);
  }
  const titles = expected.map((path) => readFileSync(`out${path}.html`, "utf8").match(/<title>([^<]*)/)![1]!);
  assert.equal(new Set(titles).size, titles.length, "two pages share a title");
  for (const title of titles) assert.match(title, /\bF1\b.* \| Trackside Labs$/);
  const dates = [...readFileSync("out/sitemap.xml", "utf8").matchAll(/<lastmod>(\d{4}-\d\d-\d\d)<\/lastmod>/g)];
  assert.equal(dates.length, isSample ? 0 : expected.length - 1, "all but how-it-works, which has no data of its own");
  const listed = [...readFileSync("out/sitemap.xml", "utf8").matchAll(/<loc>([^<]+)<\/loc>/g)].map(([, address]) => address);
  assert.deepEqual(listed, expected.map((path) => (path === "/index" ? host : host + path)).sort());
  assert.ok(readFileSync("out/robots.txt", "utf8").includes(`Sitemap: ${host}/sitemap.xml`));
});

test("every page ends with one admin button, which leads to the app and not to a login on the site", () => {
  const button = '<a class="admin" href="https://app.tracksidelabs.com/?admin" rel="nofollow">Admin login</a></footer>';
  for (const file of globSync("out/**/*.html").filter((file) => !/_not-found/.test(file))) {
    assert.equal(readFileSync(file, "utf8").split(button).length, 2, file);
  }
});

test("a short address leads to the page the main menu opens", () => {
  const rules = readFileSync("out/_redirects", "utf8").trim().split("\n").map((line) => line.split(" "));
  assert.deepEqual(rules.map(([from]) => from), [
    ...["/races", "/teams", "/season-predictions", "/accuracy", "/season-predictions/2027", "/predictions/2027"].flatMap((from) => [from, `${from}/`]),
  ]);
  for (const [from, to, status] of rules) {
    assert.ok((to!.startsWith(`${from!.replace(/\/$/, "")}/`) || from!.startsWith("/predictions/")) && existsSync(`out${to}.html`), `${from} leads to ${to}`);
    assert.equal(status, "302");
  }
});

test("browsers keep only files that have their content in their name", () => {
  const kept = readFileSync("out/_headers", "utf8").split(/\n(?=\/)/).filter((rule) => rule.includes("Cache-Control"));
  assert.deepEqual(kept.map((rule) => rule.split(/\r?\n/)[0]), ["/_next/static/*"]);
  // The rule holds for "not found" too, so a long time would keep a page broken after an unlucky visit.
  assert.ok(Number(kept[0]!.match(/max-age=(\d+)/)![1]) <= 3600);
  assert.doesNotMatch(kept[0]!, /immutable/);
});
