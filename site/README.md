# Trackside Labs site

The public site: where each race was won and lost, and what we forecast before it. Next.js and TypeScript, built to static files. Every chart is SVG or HTML drawn at build time. Scripts only run the driver picker and the lap reading; without them the page still shows the opening comparison.

It calculates no results and calls no server. The Python side of this repository writes the data files; this folder draws them.

## Run it

```bash
npm ci
npm run dev
```

Without `SITE_DATA` the site shows six real races from `fixtures/` and says so in the footer. For the full season, export it first (from the repository root, needs access to the saved forecasts) and point the site at the folder:

```bash
uv run python scripts/export_site_data.py --year 2026 --out data/site
cd site
SITE_DATA=../data/site npm run build
```

The finished site is in `out/`.

## Where things are

| Path | Holds |
|---|---|
| `app/` | Pages. `/teams` and one page per team; `/charts` shows every race chart on one page, for judging and testing them |
| `components/` | One file per chart, each with its own styles, so a chart can be added or dropped alone |
| `lib/data.ts` | Reads the data files, checks their version and hash |
| `lib/compare.ts` | Who is compared, and the gap and split against any benchmark |
| `lib/story.ts` | The fixed rule for the headline and lead of a race page |
| `lib/team.ts` | The fixed rules for the words of a team page |
| `lib/teams.ts`, `lib/findings.ts` | Team against team, and the one-sentence finding above a chart |
| `lib/chart.ts` | Chart geometry and wording, no markup |
| `lib/schema.ts` | Types, generated from `schema.json` by `npm run types` |
| `public/_headers` | Security headers, read by Cloudflare |
| `scripts/csp.mjs` | Lets each finished page run its own scripts and no others |

Colours, type and chart rules are in [`DESIGN.md`](../DESIGN.md). A test fails when the colours here drift from it.

## Checks

```bash
npm run lint
npm run typecheck
npm run build
npm test
```

The tests read the built pages and compare every row of the gap table, and every race on every team page, with the data file. They also work out every split again from the lap gaps and compare it with the published one.

## When the data format changes

1. Change the models in `src/pipeline/site_data.py`.
2. Export the fixtures again and move the new `schema.json` here. `tests/test_site_data.py` fails until both match.
3. Run `npm run types`. The type check then lists every page that must follow.
