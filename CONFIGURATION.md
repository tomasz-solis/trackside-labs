# Configuration

Two config files:

- `config/default.yaml`: model and runtime parameters. The predictor reads it through `src/utils/config_loader.py`.
- `config/production_config.json`: strategy metadata and expected MAE references for `ProductionConfig` in `src/utils/config.py`. The predictor does not score with it.

Current values live in `config/default.yaml`. This page lists where to look, not the numbers.

## Sections that drive predictions

- `model.version` and `model.regulation_eras`
- `baseline_predictor.qualifying.*`
- `baseline_predictor.race.*`
- `baseline_predictor.compound_selection.*`
- `baseline_predictor.practice_capture.*` (dashboard practice auto-capture)
- `learning.*` (sample gates and caps for `src/systems/systematic_learning.py`)

`bayesian` and `qualifying` are used by other modules and scripts, not by the main simulation. Race knobs live only under `baseline_predictor.race.*`; the old top-level `race:` section was removed on 2026-09-02 because nothing read it.

## Common changes

| Change | Keys |
|---|---|
| Qualifying team vs driver weight | `baseline_predictor.qualifying.team_weight`, `skill_weight` (must sum to 1.0) |
| Car traits by track (qualifying, on since 3.2) | `baseline_predictor.qualifying.track_trait_adjustment`, `track_trait_features` (no braking since 3.3) |
| Measured and kept off | `baseline_predictor.race.track_trait_adjustment`, `tyre_deg_model`, `center_driver_lap_terms_by_team`, `practice_pace_adjustment` (race and qualifying). Verdicts are in `docs/MODEL_LEDGER.md` |
| Sprint qualifying result in main qualifying (on since 3.4) | `baseline_predictor.qualifying.sprint_quali_result_blend_weight` (0.7; 0 is off) |
| Last practice order in main qualifying, first 4 races only (on since 3.11) | `baseline_predictor.qualifying.practice_order_share` (0.5; 0 is off) |
| Race and sprint p5-p95 widening (on since 3.5) | `learning.race_interval_widening` |
| Built 2026-10-11, off | `baseline_predictor.race.sprint_distance_scaling` (`unresolvable`) |
| Adaptive learning on or off | `learning.apply_adaptive_calibration` (on; off is a replay arm only) |
| Learned driver and teammate shift (off since 3.6) | `learning.max_adjustment` (0 is off; 3.5 used 2.5) |
| Tyre compound choice | `baseline_predictor.compound_selection.*_threshold`, `default_stress_fallback` |
| Race randomness | `baseline_predictor.race.base_chaos.*`, `lap1_chaos.*`, `teammate_variance_std`, `track_chaos_multiplier` |
| Overtaking | `baseline_predictor.race.overtake_model.*`, `overtaking_transition.*`, `grid_weight_*`, `overtaking_skill_multiplier`, `final_blend.*`, `track_pass_cap_enabled` (A/B switch, on by default), `overtake_gap_from_lap_start` (on since 3.1), `overtake_pace_includes_tyres` (pass pace with tyre state, off until arm `C39_tyre_pass`) |
| Finish order and DNF draw | `baseline_predictor.race.finish_order_sort` (`median_rank` since 3.1), `dnf_per_lap_hazard` (off) |
| Retirements | `baseline_predictor.race.dnf_*` |
| Dashboard "Likely range" band | `baseline_predictor.race.likely_range.race`, `.sprint`, `.qualifying` (q25/q75 around the shown position, by position bucket, fitted by `scripts/fit_race_band_quantiles.py`) |
| Learning safeguards | `learning.min_samples`, `driver_error_scale`, `teammate_gap_scale`, `interval_*` |
| Tyres and fuel | `baseline_predictor.race.tire_physics.*`, `fuel.*` |
| Pit strategy | `baseline_predictor.race.tire_strategy.*`, `pit_stops.*`, `strategy_constraints.*` |
| Lap times | `baseline_predictor.race.lap_time.*` |
| Paths | `paths.*` |

Track overtaking difficulty comes from `data/processed/track_characteristics/2026_track_characteristics.json`. Harder circuits anchor the grid more and cap position changes.

## Environment variables

**Storage.** `USE_DB_STORAGE` picks the mode (`src/persistence/config.py`):

| Value | Behaviour |
|---|---|
| `file_only` (default) | Local files only |
| `fallback` | Read the database first, fall back to files; write to the database |
| `dual_write` | Write both (use this to migrate) |
| `db_only` | Supabase only |

Any mode other than `file_only` needs `SUPABASE_URL` (an `https://` URL) and `SUPABASE_KEY` (the `service_role` key). The same credentials cover the `artifacts`, `runtime_state`, `runtime_processing_locks`, `operational_events` and `app_events` tables. For a rollout, start with `dual_write`, then move to `fallback` or `db_only`. See `docs/PERSISTENCE_SUPABASE.md` and `migrations/`.

**Paths and overrides.** `F1_CONFIG` (another config file), `F1_DATA_DIR` (predictor data root), `F1_CACHE_DIR` (auto-updater FastF1 cache), `TEAM_STRENGTH_SECONDS_MAPPING_PATH` (another seconds mapping file; the historical replay uses it).

**Operator panel.** The dashboard is public, so the Admin tab shows only for an operator. Open `https://<host>/?admin` and sign in. Sign-in uses Streamlit's `st.login` (OpenID Connect): the account's verified email must be in `TL_ADMIN_EMAILS`, and admin lapses 12 hours after sign-in. The Admin tab has the grid penalty and driver substitution editors, precompute status, recent Render events, three buttons and a count of refused attempts.

Set up sign-in once, with Google:

1. In Google Cloud, create an OAuth client of type Web application. Authorised redirect URI: `https://<host>/oauth2callback`, where `<host>` is the address visitors use (`www.tracksidelabs.com`). The bare domain redirects to www and drops the path and query, so a callback sent there loses the sign-in code and the operator lands signed out.
2. On the Render web service, add a secret file named `secrets.toml` (it lands in `/etc/secrets/`), with your client ID and secret and a new random `cookie_secret` (`python -c "import secrets; print(secrets.token_hex(32))"`):

```toml
[auth]
redirect_uri = "https://<host>/oauth2callback"
cookie_secret = "<64 random hex characters>"
client_id = "<client ID>"
client_secret = "<client secret>"
server_metadata_url = "https://accounts.google.com/.well-known/openid-configuration"
```

3. Add `TL_ADMIN_EMAILS` (comma-separated), deploy, open `/?admin` and sign in.
4. Once sign-in works, delete `TL_ADMIN_TOKEN` from the service. Until then `?admin=<TL_ADMIN_TOKEN>` still opens the panel, and the token sits in browser history.

Locally, the same block goes in `.streamlit/secrets.toml` (gitignored) with `http://localhost:8501/oauth2callback`.

Sign in on the `redirect_uri` host: the login cookie is set there only. A signed-in viewer without access sees why on the page, and the web log gets one `Admin sign-in check:` line per decision, with the status, the deciding check (for example `email_not_listed` or `sign_in_too_old`), both hosts, whether a login cookie came and which claim names arrived. It holds no email, token or claim value.

| Variable | Used for |
|---|---|
| `TL_ADMIN_EMAILS` | Accounts allowed to sign in as operator |
| `TL_ADMIN_TOKEN` | Old URL token; delete it once sign-in works |
| `RENDER_API_KEY` | Render API token |
| `RENDER_PRECOMPUTE_CRON_ID` | The `trackside-labs-warmup` cron job, for "Trigger precompute run" |
| `RENDER_WEB_SERVICE_ID` | The web service, for "Restart web service" |

**Admin page.** `python -m src.admin.server` serves the admin page in the public site's look: grid penalties, stand-in drivers, the update button, the last updates and forecast status. It is built to replace the panel above on the same address; until the service's start command is changed, the panel is what runs.

It reads the same `secrets.toml` and `RENDER_*` variables, and it does not start when a setting is missing. Every request must carry Cloudflare Access's signature and a Google sign-in under 12 hours old. With a `redirect_uri` on localhost it skips the Cloudflare check and listens to this computer only.

| Variable | Used for |
|---|---|
| `TL_ADMIN_EMAILS` | Accounts allowed in, by both locks |
| `TL_ACCESS_TEAM` | The Cloudflare team name, the part before `.cloudflareaccess.com` |
| `TL_ACCESS_AUD` | The Application Audience (AUD) tag of the Access application |

The `RENDER_*` variables are optional for the operator panel. Without them the two Render buttons are disabled and say which variable is missing. "Clear dashboard caches" always works. Precompute never runs in the web process: the button starts the cron service, and a new trigger cancels a run in progress.

**Public site.** Set on the cron only, except the last one. Setup: `site/README.md`, "Put it online".

| Variable | Used for |
|---|---|
| `SITE_BUCKET` | Public Supabase bucket the hourly run uploads the site's data to. Unset: the site is not updated |
| `SITE_DEPLOY_HOOK` | Address that starts a build of the site. Secret. Needed once `SITE_BUCKET` is set |
| `SITE_DATA_URL` | Public address of that bucket. Set on Cloudflare, where the site is built |

## Validation

Startup checks the config in two layers and raises on any failure:

1. `src/utils/config_schema.py` (Pydantic): types, ranges, unknown keys and cross-field rules such as the qualifying weights summing to 1.0.
2. `src/utils/config_loader.py`: required sections and ordering rules the schema cannot express.

## Changing config safely

1. Edit `config/default.yaml`.
2. If storage uses the database, check the connection: `uv run python scripts/test_supabase_connection.py`.
3. Run `uv run pre-commit run --all-files`, `make test-focused` and `make evaluation-gate`.
4. If model behaviour changed, run `make candidate-audit` and `make shadow-challenger-audit`, and measure it with the replay protocol in `docs/MODEL_LEDGER.md`.

Live FastF1 tests are opt-in: set `FASTF1_LIVE_TESTS=1` and run `pytest tests/test_fastf1_live_refresh.py -m live_fastf1`.
