# Trackside Labs site

The public site: where each race was won and lost, and what we forecast before it. Next.js and TypeScript, built to static files. Every chart is SVG or HTML drawn at build time. Scripts only run the driver picker and the lap reading; without them the page still shows the opening comparison.

It calculates no results and calls no server. The Python side of this repository writes the data files; this folder draws them.

## Run it

```bash
npm ci
npm run dev
```

Without `SITE_DATA` the site shows six real races and a made-up next race from `fixtures/`, and says so in the footer. For the full season, export it first (from the repository root, needs access to the saved forecasts) and point the site at the folder. Name every season the site must show:

```bash
uv run python scripts/export_site_data.py --year 2026 2027 --out data/site
cd site
SITE_DATA=../data/site npm run build
SITE_DATA=../data/site npm test
```

The finished site is in `out/`.

The export replaces the last one only when it is as complete. It stops, changing nothing, when the prediction store cannot be read, or when a finished race would lose cars, laps, qualifying splits, session results or predictions. The message names the race and what it would lose. `--force` publishes anyway.

The race files come first, from `scripts/build_race_accounts.py`. With a database mode in `USE_DB_STORAGE` the export also reads the races and corner speeds the hourly run kept there; a file in `data/processed/race_accounts` wins over the database.

| Command | Does |
|---|---|
| `--year 2027 --rounds 1` | Measures a finished race. Skips one it has already measured |
| `--year 2027 --rounds 1 --rebuild` | Measures it again and replaces its file |
| `--year 2027 --finished --store` | Measures every finished race that is missing and keeps it in the database. The hourly run does this (`scripts/start_cron.sh`) |
| `--year 2027 --next` | Writes the name and session times of the next race and of any race still without a result, so that each has a page |

## Put it online

The hourly run (`scripts/start_cron.sh`) uploads new data to a public Supabase bucket and asks Cloudflare for a new build. The build copies the data from the bucket. Set it up once:

1. Supabase, Storage: create a public bucket named `site`. Add no upload policy, so that only the `service_role` key can write to it.
2. Cloudflare, Workers & Pages, Create application, From Git repository: pick this repository. Set the path to `site` and the build command to `npm run build:live`; keep the deploy command `npx wrangler deploy`. Add the variables `NODE_VERSION` = `24` and `SITE_DATA_URL` = `https://PROJECT.supabase.co/storage/v1/object/public/site`. Protect with Cloudflare Access is optional: it asks every visitor of the test address to sign in. The first build fails, because the bucket is still empty.
3. Cloudflare, the new Worker, Settings, Builds, Deploy Hooks: add one for `master`. Its address is a secret: whoever has it can start builds.
4. Render, the cron's environment: set `SITE_BUCKET` to `site` and `SITE_DEPLOY_HOOK` to that address.
5. Render, the cron's command: `bash scripts/start_cron.sh 2027`.

All five steps are done since 2026-12-29. To fill the bucket by hand, set the database variables, `SITE_BUCKET` and `SITE_DEPLOY_HOOK`, then run `python scripts/export_site_data.py --year 2026 2027 --publish`.

| When | What happens |
|---|---|
| Nothing changed | Nothing is uploaded and no build starts |
| A run dies during the upload | The site stays as it was; the next run finishes the upload |
| The deploy hook does not answer | The run fails and the next one asks again |
| A build fails, so the site keeps old data | The next run asks for a new build and fails, so an email goes out |
| A finished race would lose data | Nothing is uploaded; the log names the race. `--publish --force` uploads anyway, and also puts back a page that was deleted |
| A build finds a file that is missing or changed | The build stops and the last site stays online |

The schedule allows at most 96 runs a week, about 420 a month. Cloudflare's free plan allows 3,000 build minutes a month, so about 7 minutes a build at that rate.

## Where things are

| Path | Holds |
|---|---|
| `app/` | Pages. `/races/[race]` for each race, also one that is still to come. Per season: `/teams/2026` for the cars, `/teams/2026/drivers` for any two drivers, `/teams/2026/ferrari` for each team, `/accuracy/2026`, and from race 5 the review `/2026`; `/season-predictions/2027/early` for a season before its first race, drawn from a dated file in `forecasts/`, which `scripts/predict_season.py 2027 --runs 100000 --out site/forecasts` writes once per day and never replaces; `/charts` shows every race chart on one page, for judging and testing them, and is not in the menu |
| `components/` | One file per chart, each with its own styles, so a chart can be added or dropped alone |
| `components/RaceAccount.tsx` | What the home page and a race page share: driver picker, gap chart and gap table |
| `components/TeamOrder.tsx`, `components/RacesBefore.tsx` | The season on home: team pace (one race of it before race 5) and who has won |
| `components/TitleRace.tsx`, `components/Standings.tsx`, `components/SeasonRaces.tsx` | The season review: points after every race, the two tables, and every race in one row |
| `components/RaceAhead.tsx`, `components/NextRace.tsx` | The page of a race without a result, and the line on home that leads to it |
| `components/Covered.tsx` | How many races a season page covers, with links to the other seasons |
| `components/RacePicker.tsx`, `components/RaceName.tsx` | The race dropdown, and a race name that links to its page |
| `lib/data.ts` | Reads the data files, checks their version and hash, and picks the season: the newest with a finished race |
| `lib/compare.ts` | Who is compared, and the gap and split against any benchmark |
| `lib/story.ts` | The fixed rules for the headline and lead of a race page, and for a race in one line |
| `lib/season.ts` | The fixed rules for the words of a season review |
| `lib/team.ts` | The fixed rules for the words of a team page |
| `lib/drivers.ts` | Any two drivers: which races count, their gaps, and where on the lap each one gains |
| `lib/track.ts` | What a track's lap is made of, and each team's time in the same parts of it |
| `lib/teams.ts`, `lib/findings.ts` | Team against team, and the one-sentence finding above a chart |
| `lib/chart.ts` | Chart geometry and wording, no markup |
| `lib/schema.ts` | Types, generated from `schema.json` by `npm run types` |
| `public/_headers` | Security headers, read by Cloudflare |
| `scripts/csp.mjs` | Lets each finished page run its own scripts and no others |
| `scripts/sitemap.mjs` | Lists the finished pages for search engines, each with the day its data last changed |
| `app/how-it-works/page.tsx` | How the predictions are made and checked, in plain words. Change it when `README.md` or `LIMITATIONS.md` changes |
| `app/share/[file]/route.tsx`, `lib/sharing.ts` | The pictures and titles link previews show, drawn at build time |
| `components/Teammates.tsx`, `lib/teammates.ts` | Every pair of teammates in one table |
| `components/ForSearch.tsx` | Tells search engines which race a page is about, and the name of the site |
| `scripts/fetch.mjs` | Copies the data files from the public bucket for the public build and checks each one |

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
2. Run `uv run python scripts/export_site_samples.py`. It writes `fixtures/` and `schema.json`; `tests/test_site_data.py` fails until both match.
3. Run `npm run types`. The type check then lists every page that must follow.
