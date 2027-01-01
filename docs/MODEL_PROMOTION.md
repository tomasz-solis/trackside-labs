# Model promotion

A model change is a challenger until it proves it helps. Reset-year signals are easy to count twice: a testing seed, a residual model and a calibration layer can each look fine alone and hurt together.

## Current model

Version `3.11`. 3.1 to 3.11 are small: median-rank finish order, car traits by track for qualifying, braking dropped from those traits, the sprint qualifying result blended into main qualifying, learned widening of race bands, the learned driver and teammate shift switched off, a learned Grand Prix grid anchor weight, the `qualifying_ridge` order for main qualifying, the race movement floor switched off, the ridge fitted only on features the checkpoint sees, the last practice order mixed into qualifying in rounds 1 to 4 (champion history in `docs/MODEL_LEDGER.md`). 3.0 was the big one. It changed a mechanism, not a calibration. Positions in the race simulation used to change whenever a faster car's cumulative time passed another's, whether or not a pass happened (98.4% of simulated position changes at Monaco had no pass). Now a position change needs a completed pass. 3.0 also measured team race pace from green-flag laps, fitted `skill_improvement_max` to the real teammate gap, and stopped re-anchoring a penalised driver to their penalty grid slot. Numbers are in `docs/MODEL_LEDGER.md`.

Targets are judged separately: `main_qualifying`, `grand_prix_race`, `sprint_qualifying`, `sprint_race`. A challenger can win one target without being promoted for all.

## Safe defaults

- Residual models are off by default, and skipped when the team seed is `testing_model` unless an ablation opts in.
- Conformal calibration is judged as interval calibration, not as a ranking fix.
- Shadow challengers are saved for audits and never replace the champion without a promotion decision.

## Production gate

`scripts/generate_evaluation_report.py` writes `production_gate` to `data/evaluation/2026_evaluation_report.json` and `docs/MODEL_CALIBRATION.md`. It scores the forecasts as served, every round, each by the model version live at the time. It needs:

- a report newer than the last finished race
- at least 5 scored race weekends
- qualifying and race MAE better than the previous-race baseline
- qualifying interval coverage near 90%
- no unresolved large-miss bias group

```bash
make evaluation-gate
make candidate-audit
make shadow-challenger-audit
```

The served forecasts live in Supabase, and GitHub deliberately holds no Supabase secrets: the only key is a `service_role` key and the repo is public. Run the gate locally against production instead (read-only; write the reports outside the repo unless you mean to refresh the committed ones):

```bash
uv run python scripts/generate_evaluation_report.py --year 2026 --env-file .env.local --fail-on-gate --out <scratch>/report.md --error-out <scratch>/errors.md --json-out <scratch>/report.json
```

`.github/workflows/model-quality-gate.yml` runs only on manual dispatch, and skips the gate job when the secrets are absent.

## Challengers

A challenger forecasts beside the champion at every saved checkpoint and is scored, never served. Each one is a function in `src/models/challengers.py` that gets the champion's forecast, the checkpoint predictor and earlier events' results (never the current event's), and returns rows per target. `challengers.enabled` in `config/default.yaml` lists the ones that run; a challenger that fails is stored as `status: error` and the champion is unaffected.

| Where | Stored | Scored with |
|---|---|---|
| Production (warmup cron) | `challengers` in each saved forecast | `uv run python scripts/score_challengers.py --year 2026 --env-file .env.local` |
| Admin page | `contender_scores` in `runtime_state`, one row per season, rewritten by every hourly run | `src/pipeline/contender_scores.py`, race by race on the last forecast from practice, with the rule of 2027-01-01 |
| Replay | the same, plus snapshots under `<root>/challengers/<name>` | `compare_replay_arms.py --baseline <root> --candidate <root>/challengers/<name> --seed-floor <s42 root> <s43 root>` |

`previous_event_order` repeats the previous event's actual order for the same target: the naive baseline the champion has to beat. `qualifying_ridge` is the 2026-10-08 probe's stacked ridge for main qualifying, refitted on earlier events at every checkpoint. Since 3.8 it serves main qualifying (`baseline_predictor.qualifying.ridge_order`), so it no longer runs as a challenger. `qualifying_laptime` predicts each driver's qualifying gap in seconds from car pace, track fit, practice and driver form, without the champion's forecast. `recent_mix` is half the champion's order and half `recent_average`, each driver's average place in the last five sessions of the same kind. At the start of a season `data/last_results.json` fills up the five, so add a season to it once it has ended.

## Promotion gate

`src/analysis/promotion_gate.py`. A challenger must:

- improve combined race and qualifying MAE by enough to matter
- not make race or qualifying MAE worse beyond tolerance
- not lower winner accuracy, or top 3 accuracy beyond tolerance
- not be worse on more weekends than it is better, for race and for qualifying
- beat a measured seed floor on at least one target

It returns pass or fail with the reasons.

## The seed floor

Changing only the simulator seed moves the scores. A gain smaller than that is not a gain. Current floor (2026-09-27, leak-free replay, 14 rounds, seed 42 vs 43): qualifying MAE 0.054, race MAE 0.076, sprint MAE 0.100. Correlation floors are in `docs/MODEL_LEDGER.md`.

**Floor re-measured 2026-09-27.** The 2026-09-25 floor (race MAE 0.058) came from race seed streams that were 299 of 300 identical between seeds 42 and 43. The streams are now independent (`SeedSequence([base_seed, sim_idx])`), so the race floor is wider.

Correlation is the better primary metric. MAE rounds to whole positions, so in one comparison 7 of 46 checkpoints had different forecasts and identical MAE. Correlation resolves about twice as finely and barely moves with the seed.

Measure the floor for the comparison you are gating:

```bash
uv run python scripts/replay_historical_checkpoints.py --year 2026 --through-round 14 --seed 43 --output-root data/historical_replay_seed43
uv run python scripts/compare_replay_arms.py --baseline <baseline> --seed-floor <baseline> data/historical_replay_seed43 --candidate <candidate>
```

`compare_replay_arms.py` calls a result below the floor `unresolvable`, which is different from `noise`. The promotion gate takes `seed_floor={"race_mae": ..., "qualifying_mae": ...}` and fails without it. A floor belongs to its replay and does not transfer to other seasons or sample sizes. `scripts/evaluate_testing_team_seed_model.py` runs on one seed with no floor, so its comparisons stay blocked until one is measured.

**CI method (2026-09-27):** the bootstrap in `compare_replay_arms.py` now resamples whole race weekends, not individual checkpoints, because checkpoints (PRE/FP1/FP2/FP3/SQ) from the same weekend share one actual result and are not independent draws. Effective sample size is the number of race weekends (about 14 on the current replay), not the larger number of checkpoints (51), so CIs are wider than before. Any verdict measured with the old per-checkpoint bootstrap (everything in `docs/MODEL_LEDGER.md` before 2026-09-27) used a narrower, overstated CI and should be re-scored before being cited as confirmed; the recorded verdicts themselves are unchanged.

## Movement diagnostics

`src/analysis/component_diagnostics.py` compares champion, challenger and actual per race, session and driver: how many drivers moved closer, farther or not at all, MAE before and after, mean movement. A residual model that improves the mean but moves most drivers the wrong way is not promoted.

## Shadow challengers

`src/models/shadow_challenger.py`, `scripts/audit_shadow_challengers.py`, `scripts/audit_model_candidates.py`. Challengers use only earlier finished actuals and saved champion forecasts; same-race actuals are leakage. The audit reports champion vs challenger MAE per target, the number of comparable events, checkpoint MAE decay and the best candidate per target.

## Workflow

1. Run champion and challenger with separate data roots.
2. Run the ablations with `scripts/evaluate_testing_team_seed_model.py`.
3. Read the promotion gate and movement diagnostics together, then the audits.
4. Promote the smallest set of components that passes on holdouts and live races.
5. Before the push, write the rollback trigger in the ledger. After it, run `scripts/check_served_forecasts.py --race <next race> --model-version <new> --env-file .env.local` and roll back on a failure (example: ledger 2026-11-20).
