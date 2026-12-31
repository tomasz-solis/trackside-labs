# Warmup precompute worker

Precomputes forecasts outside the Streamlit request, so the dashboard never computes on a click. The race dropdown shows only warmed races.

## Command

```bash
uv run python scripts/warmup_precompute.py --year 2026
```

| Flag | Effect |
|---|---|
| `--dry-run` | Plan only, no writes |
| `--verbose` | Per-target checkpoint detail and reuse counts |
| `--require-db` | Fail if storage is not database-backed or a write check warns |
| `--no-verify-writes` | Skip the read-back after each database write |

Exit code 0 means success, nothing to do, or checkpoint not ready. Anything else is a failure.

## What a run does

1. Picks the next race as the anchor and builds a 3-race horizon. Dates come from FastF1, or from `data/calendars/YEAR.json` while FastF1 has none.
2. Checks which checkpoints have real session data. Normal weekend: PRE, FP1, FP2, FP3, Q. Sprint weekend: PRE, FP1, SQ, Sprint, Q.
3. If the expected data is not ready, writes a small status and exits.
4. Otherwise, for each race: computes the base features once, then only the missing weather scenarios (`dry`, `rain`). Each race uses its own checkpoint key.
5. Takes a database lock so two workers do not overlap.
6. Updates the horizon index (`ready_races`) that filters the dropdown.
7. Rebuilds accuracy snapshots for recently finished races.

Each served payload, newly computed or reused, is also offered to `forecast_record` ([persistence](PERSISTENCE_SUPABASE.md)), one row per target still forecast, unless it is past its information cutoff. A failed write logs a warning and counts `forecast_record_write_failed_total`; it never stops the run.

Before computing, each run learns from finished races and refreshes three measured inputs: team race pace, the strength to seconds mapping and car traits. Until the first race it also measures each finished testing day, once: about 90 seconds and 40 MB a day, read from OpenF1 one car at a time (`src/extractors/testing_traits.py`). A slow first run after a deploy is a full recompute, not a stale lock.

PRE forecasts are computed on the first run. A logged PRE forecast is replaced when the model version changes, another race finishes or its inputs change (artifact hash), until the weekend's first session starts.

A sprint or race that has finished but has no published classification yet shows as pending and does not block the checkpoint. The payload is recomputed each run until the result is there. Once qualifying is done, qualifying is no longer forecast, and the race forecast uses the actual grid.

If any database read fails during a run, that run saves no new forecast and exits nonzero: it could have missed a grid penalty or used an old file. The last forecast stays, and the next run tries again. The same happens when a forecast has fewer than 18 cars, a driver or place twice, or a car without a pace on record: the model fills such gaps with neutral values, so the result would look normal.

Each run also saves the session start times of the races it forecasts. Scoring uses them to reject a forecast made after the next session had started.

## After the forecasts: finished races and the public site

`bash scripts/start_cron.sh 2027` runs the forecasts, measures every finished race that is not measured yet, and updates the public site. A measured race holds results, gaps, tyres, team and driver pace, corner times, full throttle and braking. Render runs it since 2026-12-29.

1. A race is measured from three hours after its scheduled start. On the 2027 calendar every race falls inside the Thursday to Sunday schedule on its own Sunday; Miami, Austin and Mexico City get one run (23:05 UTC) before the pause until Thursday.
2. Each race is kept once in the `artifacts` table as `race_account`, key `2027::01`, because the disk of a cron run is thrown away. `scripts/export_site_data.py` reads it from there.
3. A closed OpenF1 makes the race wait for the next run. A race without a full set of laps or without a result fails, is not kept and is tried again.
4. The three parts are separate processes. None stops another, none holds another's memory, and the run's exit code is the worst of the three. A step that hangs is stopped after 30, 20 or 10 minutes. Render sends an email when a run fails. The log gives the peak memory of each measured race and of the site update. On a Windows PC a cold run used 219 MB, 119 MB of it before any work. On Render the site update used 301 MB of the 512 MB limit; measuring a race there is not known yet.
5. A build that fails at Cloudflare is noticed by the next run: it compares `data.json` on the public site with the data it published at least 15 minutes ago. When they differ, it asks for a new build and fails, so an email goes out.
6. Race laps come from FastF1 when the F1 TV login works, else from OpenF1. The two agree closely in the dry; in the wet São Paulo race of 2026 OpenF1 moved a team's race pace by up to 0.4 s a lap and missed one pit stop.

The log also counts the qualifying laps without speed or pedal data, which the site shows as "data not available".

The site update (`scripts/export_site_data.py --publish`) builds every season since 2026, uploads the pages that changed to the public bucket, then the manifest that names them, and asks the site's host for one build. Without `SITE_BUCKET` it is skipped and the log says so. A rehearsal on a Windows PC with all of 2026 took 2 s and 175 MB. Setup and failure cases: `site/README.md`, "Put it online".

## Data sources

Session data comes from FastF1. Its archive needs an F1 TV login since 2026-10 (FastF1 #978). FastF1 3.9 signs in from `F1_USERNAME` and `F1_PASSWORD` (an F1 account with F1 TV Access) and stores the token, valid about 4 days, in its user data folder; locally `python -m fastf1 auth f1tv --authenticate` does the same once. Render starts each cron run with an empty disk, so the cron keeps the token in `runtime_state` (`fastf1_auth` / `f1tv_token`, readable only with `service_role`) and signs in only when it has expired. Without a login it answers 401 as before. When FastF1 cannot load a session, session completion, competitive results and the race starting grid come from OpenF1 (`src/data/openf1.py`). Those rows carry `source: "openf1"`, and the counter `openf1_fallback_used_total` records each use. Sprint qualifying goes the other way: OpenF1's classification first, FastF1 only when OpenF1 is closed. FastF1 builds that order from lap times and missed steward deletions at 2026 Miami (Albon P14, official P19) and Singapore (Pérez P22, official P20); OpenF1 matched the official order at both. OpenF1's grid is each driver's first race position, which matched FastF1's grid on all 20 2026 races; its published `starting_grid` kept Austin's pit-lane starter in his slot and is used only before the race has position data. Neither marks pit-lane starts. Set `TRACKSIDE_OPENF1_DISABLED=1` to turn the fallback off.

Practice laps, weather and car data for the FP blend and practice capture come from OpenF1 too (`src/data/openf1_session.py`): it fills the FastF1 session, so callers do not change. Measured against FastF1 on 2026 Singapore FP1, Italy FP2 and FP3 and Hungary FP2 (rerun 2026-11-20):

| Output | Match |
|---|---|
| Lap times, compounds, stints | identical where both have a time |
| Practice capture metrics (pace, corners, braking, tyre deg) | Spearman 0.95 to 1.00 |
| Top speed | Spearman 0.74 to 1.00; OpenF1 has no finish-line trap |
| FP blend short run | Spearman 0.67 to 1.00; OpenF1 tyre age is wrong on some refitted sets |

Car traits, track profiles, practice gaps, team race pace and the seconds mapping load qualifying and race sessions the same way (`openf1_session.get_session`). `TrackStatus` and `Deleted` come from race control messages; corners come from FastF1 circuit info placed on the fastest lap. Measured against cached FastF1:

| Output | Match |
|---|---|
| Green-lap mask (13 races, R and Q, 19,504 laps) | 99.8% |
| Track profile, quali gaps (Belgium, Hungary, Monaco, Italy) | identical |
| Team race pace | within 0.05 s |
| Corner-class and braking traits | correlation 0.93 to 1.00; Monaco 0.58 (fast) and 0.85 (braking) |
| Team tyre deg | correlation 0.91 to 1.00 |
| Deleted qualifying laps (4 sessions) | 10 of 11 |

Misses: about 16 single laps a season disagree at a flag change; Italy's red-flag restart marks 21 laps safety car that FastF1 calls green (they are dropped, not kept). Not filled: `Position`.

A session is loaded from OpenF1 only after its scheduled end and once every driver's laps reach their `session_result` lap count (true on 15 published 2026 sessions; Baku FP1 never qualifies, one driver stops a lap short). Otherwise the stage logs a warning and retries next run, so a partial session is never saved.

During a live session OpenF1 answers 401 to every free request, past sessions included. The lock starts before the session: on 2026-10-24 it was on 29 minutes before Austin FP3 and off 82 minutes before, and it lifted about 30 minutes after FP3's scheduled end. The client then fails fast for 5 minutes. Expect the cron run before, during and just after each session to skip OpenF1 work. A replay instead waits for the lock to lift, up to 6 hours per request. Cached responses expire after 10 minutes, so the web process picks up results published after its first look.

FastF1 allows 500 calls an hour per process, and a refused session load spends up to 11. On 2026-10-24 one cold cron run used all 500 before reaching OpenF1. The cron therefore installs `install_archive_guard()` (`src/utils/fastf1_resilience.py`): after a 401 for a season, or a 403 or 404 for a session's `SessionInfo`, the same archive requests get the same answer for 10 minutes without a call. Signed in, the F1 host answers 403 for a session it has not published, so only that session waits; a failed sign-in ends in a 401 and is retried once per 10 minutes. A cold replay of the cron's checks went from 501 calls (limit hit) to 138. If FastF1 still hits its limit, practice capture and `openf1_session.get_session` go to OpenF1.

## Scheduling

Production runs it hourly at minute 5, Thursday to Sunday UTC (`5 * * * 4,5,6,0` on the Render cron `trackside-labs-warmup`). The example below is a 5-minute schedule for a self-hosted worker:

```bash
*/5 * * * * cd /path/to/trackside-labs && .venv/bin/python scripts/warmup_precompute.py --year 2027 --require-db >> /tmp/f1_warmup.log 2>&1
```

Writes are idempotent, so several workers can share the schedule. With more than one instance (Render web plus worker), use a database-backed `USE_DB_STORAGE` mode; `file_only` does not share state.
