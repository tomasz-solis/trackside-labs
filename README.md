# Trackside Labs

Formula 1 qualifying and race predictions, and an account of where each race was won and lost. The site is [www.tracksidelabs.com](https://www.tracksidelabs.com). It updates itself.

The hard part is deciding how much to trust each source. Last season's order goes stale when the cars change. Testing is current, but teams hide pace. Practice is fresh, but noisy. The model is built around that trade-off.

Model version: `3.11`. Every model change and its measured result is in [`docs/MODEL_LEDGER.md`](docs/MODEL_LEDGER.md).

## How accurate it is

Average places between the predicted and the real position in 2026. Lower is better. Every row is a forecast made before the weekend.

| Forecast | Races | Qualifying | Race |
|---|---|---|---|
| Made at the time, model 2.0 to 3.10 | 22 | 2.91 | 4.00 |
| Simple guess: average of the last five sessions | the same 22 | 2.52 | 3.76 |
| Today's model, replayed on the season | 20 | 2.45 to 2.50 | 3.62 to 3.70 |
| Simple guess: average of the last five sessions | the same 20 | 2.57 | 3.84 |

The forecasts made during 2026 lost to the simple guess. Today's model, replayed, is slightly ahead of it, but that lead could be chance. After the last practice the replayed model beats the guess in qualifying by about a quarter of a place (2.31 to 2.32 against 2.57). Practice adds almost nothing to the race forecast. Once the grid is known, the model is no better than the grid itself: 3.69 places off, against 3.64 for the starting order.

The replay gives each forecast only the sessions before it, but the model was developed on this same season. The fair test is 2027. The two numbers in a range come from two random seeds. Method and intervals are in the ledger entry of 2026-12-31, and the published record is [on the site](https://www.tracksidelabs.com/accuracy/2026). [`LIMITATIONS.md`](LIMITATIONS.md) lists what the model does badly.

## How it works

Team strength blends three signals:

```text
strength = w_baseline * baseline + w_testing * testing + w_current * current_season
```

The weights move fast toward the current season (`rapid_adaptive` schedule):

| Race | Baseline | Testing | Current |
|------|----------|---------|---------|
| 1    | 35%      | 20%     | 45%     |
| 2    | 20%      | 10%     | 70%     |
| 3    | 8%       | 5%      | 87%     |
| 4+   | 5%       | 0%      | 95%     |

The baseline is where each team ended the season before. Before the first race the current-season term equals it. So does the testing term: track suitability from testing lost out of sample and was removed.

### Qualifying

Team strength, practice or sprint pace and driver skill go into a Monte Carlo simulation, adjusted for how each car suits the track. From race 5 a ridge regression, fitted again before each race on the earlier races of the season, sets the predicted order. In races 1 to 4 the order of the last practice counts for half.

### Race

Starts from the real or predicted grid and simulates the race lap by lap: tyre wear, fuel, pit strategy, traffic, overtaking difficulty, pit loss, safety cars, first-lap incidents and retirements. Each forecast uses 300 simulations. It gives the finishing order, a likely range for each driver, win and podium chances and the strategy mix.

### Learning

After each result the model scores its forecasts and learns how wide its ranges need to be. It skips duplicate runs and missing or partial results.

### Where the time went

After each race, the gap between two cars is split into the opening lap, stops and safety cars, and racing laps. The split says where time was lost, not why.

## The plan and how it turned out

The plan was to start from last year's order, add testing, and let each session's data take over.

| Plan | Outcome |
|------|---------|
| Blend baseline, testing and current results | Kept. Testing adds nothing of its own, so races 1 and 2 lean on last year's order. |
| Reuse the 2022 to 2025 calibration | Wrong after the 2026 rules. The model now refits strength to seconds after every qualifying and race. |
| Race order from simulated pace | The grid carries most of it. Halving its weight made the race forecast worse, and three extra pace terms were too small to measure. |
| Car traits by track | Adopted for qualifying in 3.2, a small gain. No measurable gain for the race. |
| Learn each driver's errors | Turned off in 3.6. A leak in the replay had made it look good; without the leak it made both forecasts slightly worse. |
| Train a model on the same data | Adopted in 3.8 for qualifying: the ridge cut the error by 0.13 to 0.15 places. It only tied for the race. |
| Use practice early in the season | Adopted in 3.11 for races 1 to 4, on the evidence of four weekends, mostly one of them. |

## What runs where

| Part | Code | Runs on |
|---|---|---|
| Public site, static pages | `site/` | Cloudflare |
| Hourly job, Thursday to Sunday | `scripts/start_cron.sh` | Render |
| Admin page, private | `src/admin/` | Render |
| Forecasts, results and learned state | `src/persistence/` | Supabase |

The hourly job has three steps:

1. `scripts/warmup_precompute.py` picks up new sessions, learns from results and saves the next forecasts.
2. `scripts/build_race_accounts.py` measures each finished race once.
3. `scripts/export_site_data.py` publishes the data and asks for a new build of the site when something changed.

The first dashboard, a Streamlit app (`app.py`), is offline and still runs locally. [`ARCHITECTURE.md`](ARCHITECTURE.md) has the components and data flow, [`CONFIGURATION.md`](CONFIGURATION.md) the settings and [`site/README.md`](site/README.md) the site.

## Run it

You need Python 3.11 and [uv](https://docs.astral.sh/uv/), and Node 24 for the site. Without any settings everything reads and writes local files only.

The site, with sample races:

```bash
cd site
npm ci
npm run dev
```

The model, from the repository root:

```bash
uv sync --extra dev
uv run python scripts/warmup_precompute.py --year 2027 --dry-run
```

The dry run shows which races it would predict and saves no forecast. Leave out `--dry-run` to make the forecasts, and see them in the old dashboard with `uv run streamlit run app.py`.

Update by hand after a race:

```bash
uv run python scripts/update_from_race.py "Bahrain Grand Prix" --year 2027
```

To use a database, set `USE_DB_STORAGE`, `SUPABASE_URL` and `SUPABASE_KEY` (see `CONFIGURATION.md`). `scripts/backup_database.py` copies it to a file on your computer.

## Checks

```bash
uv run ruff check .
uv run ruff format --check src tests scripts app.py predict_weekend.py
uv run mypy src
uv run pytest -q
```

`uv run pre-commit run --all-files` runs the same linting and types with a short set of tests. GitHub runs the full suite, and builds and tests the site when it changes.

A model change is measured on a replay of the 2026 season and must beat the noise between two seeds. The protocol is at the top of the ledger. The reports in `docs/MODEL_CALIBRATION.md` and `docs/MODEL_ERROR_ANALYSIS.md` are older snapshots and carry their own dates.

## Data

Timing data comes from [OpenF1](https://openf1.org) (CC BY-NC-SA 4.0, non-commercial) and [FastF1](https://github.com/theOehrly/Fast-F1). The site publishes derived figures, not raw laps. This is an independent project with no connection to Formula 1, the FIA or any team.
