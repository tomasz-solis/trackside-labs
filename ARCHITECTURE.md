# Architecture

## Design choices

Data is scarce at the start of a season and grows every race. Three choices follow from that:

1. **Blend signals, do not train a model.** Mid-season there is too little data to train one. The predictor blends three explicit signals (baseline, testing, current season) with a weight schedule that depends on the race number. The trust shift stays visible and auditable. Rechecked on 2026-10-31 on the leak-free replay: a ridge refitted before each race now beats the blend for qualifying (MAE 1.98 to 2.03 against 2.12) and ties for the race; gradient boosting is worse for the race. The ridge runs as the `qualifying_ridge` challenger and promotion is open (`docs/MODEL_LEDGER.md`).
2. **The dashboard only reads.** Background workers generate every forecast ahead of time, so users never wait on a simulation.
3. **One storage interface.** `ArtifactStore` writes local files in development and Supabase in production (Render), with the same code in both.

## Runtime map

```mermaid
flowchart TD
    A["app.py"] --> B["src/dashboard/layout.py"]
    A --> C["src/dashboard/pages.py"]

    C --> D["Prediction tab"]
    C --> E["Team Comparison tab"]
    C --> F["Prediction Accuracy tab"]
    C --> F2["Checkpoint Viewer tab"]
    C --> F3["Model Diagnostics tab"]
    C --> G["Model & Learning tab"]
    C --> H["Contact tab"]

    D --> I["src/pipeline/live_prediction_flow.py"]
    I --> J["src/pipeline/update_flow.py"]
    I --> K["src/pipeline/prediction_flow.py"]
    I --> L["src/pipeline/precomputed_predictions.py"]
    K --> M["src/utils/session_detector.py"]
    K --> N["src/data/actual_results_fetcher.py"]
    K --> O["src/utils/fastf1_resilience.py"]
    K --> P["Baseline2026Predictor"]
    P --> P1["baseline/data_mixin.py"]
    P --> P2["baseline/qualifying_mixin.py"]
    P --> P3["baseline/race/*.py"]
    P --> Q["src/systems/weight_schedule.py"]
    P --> R["src/utils/fp_blending.py"]
    P --> S["src/systems/systematic_learning.py"]
    I --> T["ArtifactStore"]
    I --> U["RuntimeStateStore"]
    I --> V["operational_observability"]
    I --> W["src/dashboard/rendering.py"]

    E --> X["src/dashboard/team_comparison.py"]
    F --> Y["src/dashboard/accuracy.py"]
    F --> Z["src/dashboard/accuracy_view.py"]
```

## Dashboard and pipeline modules

`src/pipeline` holds forecast orchestration and serving. The cron (`scripts/warmup_precompute.py`), the replay and the web read forecasts through it. `src/dashboard` only renders; the cron and the replay import nothing from it (`tests/test_pipeline_boundary.py`).

| File | Job |
|---|---|
| `src/pipeline/warmup.py` | Cron run: seed the season, learn finished races, refresh team pace, mapping and traits, precompute each checkpoint and weather, score finished races |
| `src/pipeline/cache.py` | FastF1 cache setup, artifact versions, cached predictor |
| `src/dashboard/layout.py` | Page config, theme, header, sidebar |
| `src/dashboard/pages.py` | Tab routing |
| `src/pipeline/live_prediction_flow.py` | Refresh logic and cache keys |
| `src/pipeline/prediction_flow.py` | Weekend forecast chain, actual vs predicted grid |
| `src/pipeline/precomputed_predictions.py` | Keys and storage for precomputed forecasts |
| `src/dashboard/rendering.py` | Qualifying and race tables and charts |
| `src/pipeline/update_flow.py` | Auto-update after races and practice |
| `src/dashboard/team_comparison.py` | Team comparison tab |
| `src/dashboard/accuracy.py` | Accuracy scores from saved forecasts and actuals |
| `src/dashboard/accuracy_view.py` | Accuracy tab charts and KPIs |
| `src/pipeline/contender_scores.py` | Scores the models that run beside the live one, for the admin page. `scripts/export_site_data.py --publish` saves the table; nothing of it is public. |
| `src/pipeline/site_data.py` | Data files for the public site: schema, build, hashed writer, and the check that an export loses nothing. Run by `scripts/export_site_data.py`, which writes to a folder or, through `src/persistence/site_bucket.py`, to the public bucket |

## Core components

**Predictor.** `src/predictors/baseline_2026.py`, built from mixins:

- `baseline/data_mixin.py`: artifact loading, blended team strength, compound helpers
- `baseline/qualifying_mixin.py`: qualifying and sprint qualifying
- `baseline/race/params_mixin.py`: race parameters
- `baseline/race/preparation_mixin.py`: driver and team context, compound choice
- `baseline/race/prediction_mixin.py`: lap-by-lap Monte Carlo

**Weight schedule.** `src/systems/weight_schedule.py`. Runs `rapid_adaptive`: 45% current season at race 1, 87% at race 3, 95% from race 4. See `docs/WEIGHT_SCHEDULE_GUIDE.md`.

**Practice blending.** `src/utils/fp_blending.py`. Builds the qualifying forecast from whatever sessions exist. More and cleaner sessions get more weight. Falls back to the testing profile, then to the model alone. See `docs/FP_BLENDING_SYSTEM.md`.

**Calendar.** `src/utils/season_calendar.py`. Every lookup of a season or a race goes through it. FastF1 comes first; while it lists no season with a start time for every race, the committed `data/calendars/YEAR.json` stands in, and FastF1 is asked again an hour later. When a race moves, change that file too. A season without a file is FastF1's alone.

**Race updates.** `src/utils/auto_updater.py`, `src/systems/updater.py`, `scripts/update_from_race.py`. Detects finished races and updates `current_season_performance`. Baseline and testing data stay separate.

**Testing and practice updates.** `src/systems/testing_updater.py`, `scripts/update_from_testing.py`. Extracts car metrics from testing and practice and writes them to car characteristics. The dashboard captures practice sessions automatically.

**Pre-season testing.** `src/extractors/testing_traits.py`. Measures each finished testing day once, by how the cars are driven and not by lap time, and gives a rough order of the pack with a range for every team. Warmup runs it until the first race; `scripts/measure_testing.py` runs it by hand. It is stored as `testing_traits` and no forecast reads it.

**Persistence.** `src/persistence/` (`artifact_store.py`, `config.py`, `db.py`, `runtime_state_store.py`) and `src/utils/operational_observability.py`. One load and save interface for all storage modes, runtime locks so practice updates are not applied twice, and event counters in `operational_events`.

**Learning.** `src/systems/systematic_learning.py`, `src/utils/prediction_logger.py`. Updates per-driver and teammate-gap error state from saved forecasts against actuals. Skips retrospective runs, duplicate run IDs and missing or partial actuals. The bounded adjustments feed the next forecast.

**Promotion and diagnostics.** `src/analysis/promotion_gate.py`, `src/analysis/component_diagnostics.py`, `src/models/shadow_challenger.py` and the `scripts/audit_*` and `scripts/generate_evaluation_report.py` scripts. A candidate model must lower MAE without hurting winner or top 3 accuracy or degrading many weekends. The gate writes `production_gate` to `data/evaluation/2026_evaluation_report.json`. See `docs/MODEL_PROMOTION.md`.

The public site is a separate app in `site/` (Next.js, static). It reads only the files `scripts/export_site_data.py` writes; its public build copies them from a Supabase bucket. See `site/README.md`.

## Data

| File | Holds |
|---|---|
| `data/calendars/2027.json` | The 2027 races, sprint weekends, testing and local start times, with their sources. Used while FastF1 has no calendar |
| `data/processed/car_characteristics/2026_car_characteristics.json` | Per team: baseline performance, testing metrics, in-season results, uncertainty, compound pace and wear by circuit |
| `data/processed/track_characteristics/2026_track_characteristics.json` | Track profile, overtaking difficulty and rate, pit loss, safety car odds |
| `data/processed/driver_characteristics.json` | Pre-season driver ratings: racecraft, pace, experience, DNF inputs |
| `data/processed/team_race_pace/2026_team_race_pace.json` | Per-race team pace gaps from green-flag laps. Seeds the `team_race_pace` store artifact, which warmup refreshes after each race (`src/extractors/team_race_pace.py`) |
| `data/processed/race_accounts/2026_NN.json` | The next race: name and session starts. Per finished race: session starts, official results, the last practice order, what disturbed qualifying, team pace, each car's gap, tyres and time lost by part, the race gap of every two drivers, where on the lap each one lost time in qualifying, and what the track's lap is made of. Written by `scripts/build_race_accounts.py`, which the hourly run also keeps as the `race_account` store artifact, read only by `scripts/export_site_data.py` |
| `data/processed/car_track_traits/2026_car_track_traits.json` | Per race: team traits (top speed, slow/medium/fast corner apex speed, braking, tyre deg) and track composition. Seeds the `car_track_traits` store artifact, refreshed in warmup (`src/extractors/car_track_traits.py`) |
| `data/processed/team_strength_seconds_mapping/latest.json` | Team strength to seconds conversion, fitted on 2026. Seeds the `team_strength_seconds_mapping` store artifact, which warmup refits after every Q and R (`src/models/team_strength_refresh.py`) |

## Qualifying flow

```text
lineups
  -> blended team strength (weight schedule)
  -> session pace blend (practice or sprint sessions)
  -> car traits x track adjustment (from race 5)
  -> team + driver skill
  -> Monte Carlo
  -> projected grid and likely range
```

## Race flow

```text
grid (actual or predicted)
  -> compound strengths from session history
  -> pit strategies (two-compound rule enforced)
  -> lap-by-lap simulation: tyre wear, fuel, fresh tyre window,
     traffic, pit loss, safety car, lap 1 incidents, retirements
  -> aggregate across simulations
  -> finish order (median simulated place), likely range,
     win and podium probability, strategy mix
```

## Caches

- FastF1: `data/raw/.fastf1_cache`, testing updater: `data/raw/.fastf1_cache_testing`
- Streamlit cache clears when artifact versions change or a session finishes.

## Not on the live path

- The Bayesian ranking modules are tested but unused by the dashboard.
- `src/systems/learning.py` is legacy. Live learning is `src/systems/systematic_learning.py`.
