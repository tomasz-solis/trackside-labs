# Model ledger

What was tried, how it was measured, and whether it helped. `MODEL_PROMOTION.md` defines the gates; this file records what went through them.

Add new entries at the bottom. Never change a past verdict: when a later result contradicts one, mark it superseded and point to the new entry.

## Verdicts

| Verdict | Meaning |
|---|---|
| `adopted` | Measured better, now in the champion |
| `worse` | Measured, lost |
| `noise` | Measured, the effect straddles zero |
| `unresolvable` | Smaller than the seed floor: nothing was learned |
| `never activated` | Ran, but a guard made it identical to the champion: untested, not neutral |
| `refused` | Could not produce a scored result |
| `open` | Not measured yet |

`never activated` is the one that misleads: identical numbers look harmless but mean nobody tested the change. `unresolvable` is not `noise`: noise straddles zero, unresolvable means the comparison could not detect the effect at all.

## Baselines

Every result only compares to the champion it was measured against. On 2026-07-28 one bug fix moved qualifying MAE by 0.70 positions, about ten times the largest challenger effect recorded here. So every entry names its baseline, and old verdicts go stale when the champion changes.

## Measurement protocol

Rebuild the season from pre-season, change one thing, score on 2026 only (2022 to 2025 seasons cannot judge a 2026 calibration), and before adopting, check whether scaling an existing constant reproduces the gain.

```bash
# baseline and candidate, one variable apart, same round window
uv run python scripts/replay_historical_checkpoints.py --year 2026 --through-round 14 --output-root data/historical_replay_baseline
uv run python scripts/replay_historical_checkpoints.py --year 2026 --through-round 14 --output-root data/historical_replay_candidate

# seed floor: same code, second seed
uv run python scripts/replay_historical_checkpoints.py --year 2026 --through-round 14 --seed 43 --output-root data/historical_replay_seed43

# compare, gated on the floor
uv run python scripts/compare_replay_arms.py --baseline data/historical_replay_baseline --seed-floor data/historical_replay_baseline data/historical_replay_seed43 --candidate data/historical_replay_candidate
```

A 14-round replay takes 30 minutes to 3 hours depending on machine load. Run it in your own terminal; Claude Code's low-memory reaper has killed it as a background job.

**Correlation is the primary metric, MAE secondary.** Resolving power over 46 checkpoints (95% CI half-width on a paired delta divided by the metric's spread, lower is finer). Measured under the old per-checkpoint bootstrap; superseded 2026-09-27, when the bootstrap changed to resample race weekends (effective n about 14, not 46), which widens every CI and lowers this table's resolving power. Recomputed 2026-11-14 under the weekend bootstrap, below:

| Metric | Detectable / spread |
|---|---|
| **correlation** | **0.030** |
| overall_mae | 0.063 |
| top_3_pct | 0.076 |
| within_3 | 0.093 |
| top_10_pct | 0.160 |
| within_1 | 0.172 |
| exact_accuracy | 0.266 |

Correlation resolves about twice as finely as MAE and barely moves with the seed. MAE rounds to whole positions: in one comparison 7 of 46 checkpoints had different forecasts and identical MAE.

**Resolving power, 2026-11-14 (plan row 27).** Race-weekend bootstrap, 4,000 resamples, seed pair `C38_floor_off_s42` / `_s43` (model 3.9), 17 weekends (6 for the sprint). Each cell is the 95% CI half-width of the seed-pair delta divided by the metric's spread (sd of per-checkpoint values); lower is finer.

| Metric | Qualifying, 62 checkpoints | Race, 79 | Sprint race, 18 |
|---|---|---|---|
| **correlation** | **0.023** | **0.028** | **0.055** |
| overall_mae | 0.031 | 0.030 | 0.051 |
| top_10_pct | 0.100 | 0.049 | 0.090 |
| within_3 | 0.070 | 0.060 | 0.098 |
| within_1 | 0.096 | 0.073 | 0.115 |
| top_3_pct | 0.133 | 0.130 | 0.163 |
| exact_accuracy | 0.177 | 0.195 | 0.215 |

- The floor binds, not the interval. The floor (widest bound of the seed-pair CI) is 1.3 to 2.3 times the half-width, because the two seeds also differ in mean. A verdict needs the delta past the floor, so the minimum sizing result is the floor table above: correlation 0.0062 qualifying, 0.0076 race, 0.0147 sprint.
- The seed pair is a fair noise model. A real arm's interval is as wide: `C38_floor_off` against `C38_base`, race correlation half-width 0.0049 against 0.0051, MAE 0.036 against 0.038.
- For the race, correlation and MAE now resolve about equally (0.028 and 0.030). Qualifying correlation stays the finest instrument. The count metrics are 1.6 to 7 times coarser than correlation; use them for direction, not verdicts.
- The sprint resolves about half as finely as the Grand Prix: 6 weekends.

**Always pass `--seed-floor`.** Without it the script refuses to call anything `unresolvable`. The threshold is the widest bound of the seed pair's confidence interval, not its point estimate.

`compare_replay_arms.py` verdicts: `better` / `worse` (CI excludes zero and clears the floor), `noise` (CI includes zero), `unresolvable (below seed floor)`, `identical (never activated)` (every checkpoint tied, so the change provably did nothing, which is a finding).

**Removal arms (plan item 5), rule fixed 2026-10-31 before arms 3 and 4.** A hand-tuned layer goes unless switching it off leans worse on the primary metric on both seeds or widens the race tails (share of misses of 10 or more places). Nothing resolves at 17 races, and these layers were never validated, so keeping one needs evidence that it helps. Guardrails become logged alerts, not silent rewrites of the forecast. The rule judges order only; a layer that sets bands is judged on coverage (2026-10-31).

**Level check, added 2026-10-31.** Before quoting a replay level, compare its MAE at a checkpoint with the served accuracy snapshots at the same checkpoint. The learning leak showed as replay FP3 race MAE 3.01 against 3.76 served. A paired delta cannot catch a leak both arms share.

**Replay parity, added 2026-11-02.** The replay must learn like live. Each forecast is stamped at its information cutoff from the FastF1 schedule (`use_fastf1_schedule`), never from local runtime state, and `_learn_from_weekend` fails the replay when the learner skips a forecast. `compare_replay_arms.py` prints each root's health (weekends learned, forecasts off the replay clock) and the Grand Prix tails and coverage. A root with a health warning gives no verdict on a learned layer. Roots built before 2026-11-02 learned 15 of 17 weekends.

**Each fixed rule says why it fits, added 2026-11-02.** Name what the arm removes or adds, then the rule. The removal rule assumes the arm deletes hand-set decisions; the learned anchor deleted none (2026-11-01). "On both seeds" holds for the tails test too: misses of 10+ widen only when they rise on both seeds.

**Current floor: 2026-11-14**, seed pair `data/historical_replay_arms/C38_floor_off_s42` / `_s43` (model 3.9), `--through-round 17`, race-weekend bootstrap, with the `Q` checkpoint and no weather leak (entries 2026-11-12 to 2026-11-14). The threshold is the widest bound of the seed pair's interval. This pair is also the 3.9 baseline.

| Target | Correlation | MAE | 2026-11-13, `C38_base` (superseded) | 2026-11-03, `C37_parity` (superseded) | 2026-10-31, `C35_clean` (superseded) | 2026-09-27 (superseded) |
|---|---|---|---|---|---|---|
| Qualifying | 0.0062 | 0.051 | 0.0062, 0.051 | 0.0048, 0.039 | 0.0026, 0.040 | 0.0027, 0.054 |
| Race | 0.0076 | 0.049 | 0.0100, 0.075 | 0.0077, 0.050 | 0.0079, 0.078 | 0.0067, 0.076 |
| Sprint race | 0.0147 | 0.115 | 0.0147, 0.115 | 0.0077, 0.109 | 0.0064, 0.091 | 0.0080, 0.100 |

The race has 79 checkpoints: 62 before qualifying, 17 at `Q`. Qualifying between the two seeds is `worse` (CI -0.0062 to -0.0007), with seed 43 lower, so a qualifying arm needs a lean on both seeds.

The 2026-10-31 floor came from roots that learned 15 of 17 weekends (2026-11-02 entry).

The 2026-09-27 floor (`m1s42_r14` / `m1s43_r14`, 14 rounds) was measured on a replay that still leaked each race's result into its own practice checkpoints. The 2026-09-25 floor used race seed streams that were 299 of 300 identical between seeds, and a per-checkpoint bootstrap. See the 2026-09-27 entry.

Older floors (2026-09-12, 13 rounds; 2026-09-21, 14 rounds) were measured on a replay that leaked future inputs. Keep them only for reading the entries gated on them.

**Before 2026-09-12** entries used `scripts/run_challenger_research_walk_forward.py`: 9 events from `data/historical_replay/2026/event_catalog.json` (7 scored, two wet rounds excluded), checkpoint PRE, 3 seeds, 20 simulations. Champion-only entries used `predict_qualifying(..., practice_signal_mode="stored_profiles")` over the 9 events, after moving the prediction cache aside because its key ignored code version. That harness no longer exists.

## Champion history

| Date | Change | Effect | Commit |
|---|---|---|---|
| 2026-07-28 | Centre `quali_rating_mu_s` within each team when building the qualifying field. It carried a team component on top of team strength, so car pace counted twice. | Qualifying MAE 3.525 -> 2.828; mean per-driver \|bias\| 2.889 -> 1.677. HUL +6.11 -> +1.67, ALB -5.78 -> +0.11, GAS +4.33 -> +0.33 | `93bfbeb0` |
| 2026-08-04 | Refit `team_strength_seconds_mapping` on 2026 only. The 2022 to 2025 fit had never seen a 2026 lap and compressed team gaps all season. | Qualifying MAE 2.6599 -> 2.5724, \|bias\| 1.5017 -> 1.2997; race MAE 4.0606 -> 3.9192, \|bias\| 2.4242 -> 2.3434 (60 simulations). Slopes: qualifying 1.77417 -> 2.76281, race 1.97077 -> 3.89727 | `fdf7be6f` |
| 2026-10-02 | Model 3.1: finish order sorted by median rank; overtake gaps read from the start-of-lap snapshot. | Both `unresolvable` (below the seed floor), adopted on correctness. See the 2026-10-02 entry | `3d08b75d` |
| 2026-10-03 | Model 3.2: qualifying adds each team's car traits x track adjustment (top speed, corner classes, braking, deg, fitted walk-forward on qualifying gaps). | Qualifying corr +0.0048 / +0.0035 on seeds 42 / 43, both `better` beyond the floor; race unresolvable | `0eb55396` |
| 2026-10-07 | Model 3.3: braking removed from the qualifying track trait adjustment (`track_trait_features`). | Neutral on both seeds (quali corr -0.0000 / -0.0004), adopted on correctness: FastF1 Brake channel unreliable | `4b986f83` |
| 2026-10-18 | Model 3.4: main qualifying pulled 70% toward the actual sprint qualifying order. | Qualifying MAE at the SQ checkpoint 2.51 -> 1.87 / 2.50 -> 1.90 (leaky replay). See the 2026-10-18 entry | `efefb7e3` |
| 2026-10-27 | Model 3.5: race and sprint p5-p95 widened with the learned residual radius. | Coverage 81% -> 88% Grand Prix, 74% -> 90% sprint (leaky replay); 85% and 87% on the leak-free replay of 3.6 | `47a1c035` |
| 2026-11-14 | Model 3.9: race movement floor off (`main_race_movement_floor: 0.0`). 3.7 and 3.8 are in their own entries (2026-11-01, 2026-11-11). | Race corr +0.0078 / +0.0067, race MAE -0.078 / -0.047, misses of 10+ fall on both seeds. See the 2026-11-14 entry | `1b508f9a` |
| 2026-10-31 | Model 3.6: learned driver and teammate position shift off (`learning.max_adjustment: 0.0`). | Leak-free replay: race corr +0.0035 / +0.0057, race MAE -0.045 / -0.063, qualifying MAE -0.091 / -0.084. See the 2026-10-31 entries | `6305e9d5` |
| 2026-11-01 | Model 3.7: from round 5 the Grand Prix grid anchor weight is fitted on earlier races (`grid_anchor.learned: true`). | Race corr -0.0012 / +0.0034, both `unresolvable`; adopted under the removal rule. See the 2026-11-01 entries | `e47f213c` |
| 2026-11-11 | Model 3.8: the `qualifying_ridge` order serves predicted main qualifying, and the race starts from it. | Qualifying corr +0.0111 / +0.0092, MAE -0.151 / -0.133, `better` on both seeds; race `noise`. See the 2026-11-11 entry | `4e59af23` |
| 2026-11-28 | Model 3.10: the qualifying ridge is fitted only on features the checkpoint sees (`ridge_drop_unseen_features: true`). | PRE qualifying corr -0.0015 / +0.0004, PRE Grand Prix corr +0.0064 / +0.0007, all `unresolvable`; adopted on correctness. See the 2026-11-28 entry | `fc882f3c` |
| 2026-12-26 | Model 3.11: before the ridge has its 4 races, main qualifying at FP1 to FP3 is half the champion's order and half the last practice order (`practice_order_share` 0.5). | Adopted by decision on a `candidate`: qualifying MAE 3.52 to 3.05 and 3.64 to 3.08, race MAE 4.65 to 4.19 and 4.72 to 4.23, race order confidence `worse`; 8 checkpoints, mostly Australia. See the 2026-12-26 entry | `21811393` |

Residual after that, same measurement: SAI -5.67, LAW +6.44, BOR +4.44, ALO -4.11, VER -4.11. Team-strength errors (Williams over-rated, RB under-rated), which the centring fix does not touch.

## Challengers tested (2026-07-19/20)

Measured against the pre-centring champion and never re-baselined (see Blocked).

| Variant | Idea | Verdict | Evidence |
|---|---|---|---|
| `q0_driver_state` | Richer driver state for qualifying | worse | Qualifying MAE +0.19, 1 better / 5 worse |
| `q0_driver_state__baseline500` | Same, 500-simulation baseline | worse | +0.24, 2 / 13 |
| `q0_driver_state__fp_hisim2` | Same, more practice simulations | worse | +0.23, 2 / 7 |
| `q0_driver_state__pullcap025` | Same, pull cap 0.25 | worse | +0.24, 2 / 13 |
| `q0_driver_state__pullcap035` | Same, pull cap 0.35 | worse | +0.24, 2 / 13 |
| `r1_joint_grid` | Sample the race grid from the joint qualifying distribution | noise | Race MAE -0.074, but 4 better / 3 worse over 7 events |
| `r1_joint_grid__fp_hisim2` | Same, more simulations | noise | 5 / 4, mean 0.000 |
| `q1_qualifying_practice` | Practice one-lap pace to qualifying | never activated | `refused`: needs 4 prior dry same-class events, had 3; the retro run was identical and disclosed `no_raw_practice_laps` |
| `r0_long_run` | Practice long-run pace to race pace | never activated | 42 identity flags, `missing_race_practice_evidence` |
| `r0_long_run__fp_hisim2` | Same | never activated | 60 identity flags, `insufficient_field_evidence_coverage` |
| `r2_no_anchor`, `r1_r2_no_anchor` | Grid anchor variants | refused | A position fell outside its own p5 to p95 |
| `r2_source_anchor`, `r1_r2_source_anchor` | Grid anchor variants | refused | No eligible scored events |

309 champion vs challenger metric pairs, 179 identical, 130 different. Nothing beat the champion. Q0 lost under all four tunings.

Q1 and R0 match the core idea (one-lap pace for qualifying, long-run pace for the race) and neither has ever run: the replay feeds `stored_profiles`, so `session_laps_by_type = {}` and both fall back to the champion. So the honest summary is: the grid variants were tested and lost; the practice variants were never tested. `docs/RAW_LAPS_REPLAY_HANDOFF.md` is the fix.

## Blocked

Challenger work was shelved on 2026-07-29 and lives on the branch `shelved/challenger-research` (since 2026-07-31): `scripts/run_challenger_research_walk_forward.py`, `src/analysis/challenger_*`, `src/models/qualifying_practice_*`, their tests and the reports under `data/model_diagnostics/2026/race_mae_investigation/`. Nothing on `master` imports them (checked across 409 tracked Python files). The method docs stayed on `master`: `docs/QUALIFYING_RACE_CHALLENGER.md` and `docs/RAW_LAPS_REPLAY_HANDOFF.md`. The 27,340 lines of generated comparison JSON were not kept.

The walk-forward artifacts in `data/historical_replay/2026/` (909 MB, gitignored) are not on the branch. They exist only on local disk and back every number in the challenger table. Keep them.

Re-running the challengers on the fixed champion was stopped. The modules target production code that no longer exists:

| Gap | Outcome |
|---|---|
| `predict_qualifying(include_grid_scenarios=)` | Built, then reverted with the shelving |
| `predict_qualifying(include_challenger_evidence=)`, `q1_retrospective_diagnostic=` | Q1 only, cannot work in this harness |
| `QualifyingGridEntry.start_type` dropped by `validate_qualifying_grid` | Real bug, fixed in `3810c1ad` |
| `predict_race(grid_scenarios=)` | Stopped here |

The last one would mean inventing how scenarios map to simulation draws, how the marginal path stays seed-comparable and how the anchor is chosen, with no surviving source. A wrong reconstruction produces numbers that look valid.

## Open, worth testing

Ranked by expected value.

1. **Raw-laps replay** (`docs/RAW_LAPS_REPLAY_HANDOFF.md`). The only way to test Q1 and R0.
2. **Team-strength residual.** The largest known champion error. SAI -5.67 and LAW +6.44 are team-level, and `overall_performance` ranks Williams and Audi correctly while the blended strength does not.
3. **Centre driver seconds at fit time.** `_update_pair_constraint` only applies difference constraints, so the per-team level is unidentified and will drift again at the next seeding. Centre inside `attach_driver_rating_mus` before `team_target_s`, then refit the mapping. (The 2026-08-03 attempt at this lost; read it first.)
4. **Combinations.** Every variant was tested alone. No two changes have been tested together.

## 2026-07-30: learning-path fixes, measured separately

Baseline `3810c1ad`, rebuilt from the 2026-04-25 pre-season driver artifact (`710fb551`) with seconds re-seeded and all 11 rounds replayed: **qualifying MAE 2.6195, mean per-driver \|bias\| 1.5522**, 9 events x 3 seeds (594 driver-events).

Rebuilding matters. The same code scored against the stored 6-round artifact gives 2.8788, because practice capture had been resetting the season history every Friday. Comparing against that stale artifact credits the fixes with 0.164 MAE they did not earn.

| Variant | MAE | \|bias\| | Verdict |
|---|---|---|---|
| Database-first read + recency-weighted season mean + margin-scored fallback | **2.5993** | **1.4747** | `adopted` |
| Plus skipping unpaired drivers in the Bayesian update | 2.8148 | 1.6094 | `worse` |
| Same, with learn-time recency neutralised | 2.8013 | 1.6128 | `worse` |

As one package it looked like a 0.064 gain over the stale artifact and was really a 0.195 loss against a fair baseline. Reverting only the Bayesian change recovered 0.215.

Why skipping lost: `update_teammate_relative` gives a driver whose teammate retired a raw 1 to 22 rating, mixing that scale into a model centred on the field mean (32 such cases, one at the maximum 22.00). Dropping them costs more than the contamination. Next attempt should rescale them. Do not retest discarding.

Same day: turning off the `rating_mu` blend (`bayesian_quali_skill_blend_cap: 0.0`) scored 3.0505 against 2.8788. `rating_mu` correlates only -0.068 with qualifying position, but what it falls back to is worse.

### Bayesian update confidence rebalance: `worse`

`rating_mu` is one rating updated by race and qualifying, and it feeds the qualifying skill blend. Race observations carry confidence 0.35 and qualifying 0.15, so qualifying skill is shaped more by race results. It fits the 2026 pattern: backmarkers finish far better than they qualify (ALO -4.09, STR -4.00, PER -4.16), front-runners worse (ANT +2.78, RUS +0.94).

| Variant | MAE | \|bias\| | Verdict |
|---|---|---|---|
| Champion, quali 0.15 / race 0.35 | **2.5993** | **1.4747** | `adopted` |
| 0.35 / 0.35 | 2.6970 | 1.5354 | `worse` |
| 0.35 / 0.15 | 2.7811 | 1.6667 | `worse` |

Both directions lost. HUL's bias stayed between +4.5 and +5.3 in every arm. Do not retest without a new mechanism.

### Margin-scored telemetry race pace: `worse`

`extract_team_performance_from_telemetry` computes each team's median race lap, then throws it away for `1 - rank/(teams-1)`. This variant kept the margin (gap to the field median as a fraction of lap time, mapped to 0 to 1 by a spread setting).

| Variant | MAE | \|bias\| | Verdict |
|---|---|---|---|
| Champion, rank | **2.5993** | **1.4747** | `adopted` |
| Margin, spread 0.06 | 2.6700 | 1.7138 | `worse` |
| Margin, spread 0.10 | 2.7744 | 1.8586 | `worse` |

It worked as designed (Aston Martin's flat `[0.1, 0.0, ...]` became a visible climb to 0.447) and still lost, monotonically: the closer to rank, the better. The input is the problem. A race median lap carries strategy, traffic, fuel and safety cars; the team spread was 4.6 to 4.8 s, more than twice what the seconds mapping was fitted for. Rank is robust to that; margin passes it through. Do not retry margin scoring on race medians. The version worth testing converts the matched-lap construct the mapping was fitted on.

### Open after this entry

- The telemetry path still discards margin for most races; the 2026-07-30 fix only reached races without telemetry.
- HUL degrades as the season is learned (+1.52 at 6 rounds, +5.26 at 11); RUS +0.15 -> +2.19. **Superseded 2026-07-31:** not a learning-path problem, and HUL and RUS are not one problem.

## 2026-07-31: the HUL/RUS drift is not a driver-rating problem

No prediction run; everything comes from the shipped artifacts (`car_characteristics` v23 at 11 rounds, `driver_characteristics` v26, the seconds mapping), the 9-event catalog and code at `6771a8a5`. Written to stop runs on a path arithmetic already closes.

**The driver rating cannot produce this error.** HUL's centred `quali_rating_mu_s` is -0.1225 s. Qualifying projects it as `0.5 + delta / 1.9708`, so his driver term is 0.062 score units, at about 0.045 units per grid position: **about 1.4 positions of authority against a +5.26 bias.** All four failed hypotheses pulled that lever. Show a path has enough authority before testing another driver-rating variant.

**Both teammates share the sign, so it is a team offset.** HUL +5.26 / BOR +4.44, RUS +2.19 / ANT +2.78. "The HUL/RUS bias" is an Audi and Mercedes team-strength bias.

**HUL and RUS differ.** Model teammate order (centred rating) against actual head to head over the 9 events:

| Team | Model rates faster | Actual | Agrees |
|---|---|---|---|
| Audi | BOR (+0.1225) | HUL 5-4 | no |
| Red Bull | HAD (+0.0079) | VER 6-3 | no |
| RB | LIN (+0.0955) | LAW 6-3 | no |
| Cadillac | BOT (+0.1440) | PER 6-3 | no |
| Mercedes | ANT (+0.1003) | ANT 5-4 | yes |
| McLaren | NOR (+0.0878) | NOR 5-4 | yes |
| Ferrari | LEC (+0.0099) | LEC 5-4 | yes |
| Aston Martin | ALO (+0.3537) | ALO 7-2 | yes |
| Alpine | GAS (+0.0221) | GAS 6-3 | yes |
| Haas | BEA (+0.1161) | BEA 7-2 | yes |
| Williams | SAI (+0.0442) | SAI 7-2 | yes |

Four of eleven pairs are backwards, HUL among them. RUS is not: Antonelli really out-qualified him, so RUS's error comes from Mercedes team strength alone. Sign convention checked: positive seconds means faster.

**Observation count does not shrink teammate gaps.** Audi at 11 observations has the largest gap among well-observed teams (0.245 s), Red Bull at 12 the smallest (0.016 s), Aston Martin's 0.708 s sits on 3. Do not test "more learning shrinks gaps".

**Separate bug: qualifying used the race slope.** `team_strength_seconds_score_scale: 1.9707717329051126` is the race slope, applied in qualifying where the fitted slope is 1.7741686893278807, compressing qualifying by about 11%. Measure alone. (Fixed 2026-08-05.)

### Team vs driver decomposition

`identify_systematic_errors` already computes `team_bias` next to `driver_bias`; everything before read only the driver column. On cached champion predictions (`3f07ca70`, written 2026-07-19 to 22, before the centring fix `93bfbeb0`, so levels are stale), PRE qualifying, 7 events x 3 seeds, 462 observations, positive = too pessimistic:

| Team | Team bias | Driver 1 | Driver 2 | Spread |
|---|---|---|---|---|
| Audi | +6.71 | HUL +6.86 | BOR +6.57 | 0.29 |
| Williams | -7.10 | SAI -7.86 | ALB -6.33 | 1.53 |
| RB | +3.33 | LAW +2.48 | LIN +4.19 | 1.71 |
| McLaren | +1.74 | NOR +0.90 | PIA +2.57 | 1.67 |
| Mercedes | +1.14 | RUS +0.14 | ANT +2.14 | 2.00 |
| Alpine | +1.12 | GAS +1.48 | COL +0.76 | 0.72 |
| Cadillac | +0.05 | PER +1.29 | BOT -1.19 | 2.48 |
| Haas | -0.81 | OCO +0.62 | BEA -2.24 | 2.86 |
| Ferrari | -0.90 | LEC -0.76 | HAM -1.05 | 0.29 |
| Red Bull | -2.43 | VER -5.52 | HAD +0.67 | 6.19 |
| Aston Martin | -2.86 | ALO -5.52 | STR -0.19 | 5.33 |

**Correction, same day.** Audi +6.71 and Williams -7.10 are the uncentred driver rating that `93bfbeb0` already fixed, not open problems. The raw team-mean rating (Williams +0.412 s, Audi -0.387 s) alone implies +4.60 and -4.32 positions, an 8.9-position spread against an observed 9.67, on team strengths that are nearly equal (0.366 vs 0.354) and correctly ranked.

**The spread column is separation error, not driver-term size.** Bias is predicted minus actual, so the teammate spread is predicted gap minus actual gap.

**The clip binds at the front.** Score is `clip(0.5 + 1.7742*(strength-0.5)/1.9708 + mu/1.9708, 0, 1)`. Before the centring fix, ANT (1.136), LEC (1.060), HAM (1.050) and RUS (1.035) all clipped to 1.0, so their order was noise, and STR clipped to 0. After it, only STR. Any pre-fix result on the internal order of Mercedes or Ferrari reads noise. The clip does not explain Audi.

**Current order, and the one that is wrong** (current strengths and ratings, against head to head): Audi BOR 13th, HUL 18th while HUL leads 5-4, inverted by five places. Red Bull HAD 7th, VER 8th while VER leads 6-3. Mercedes, Williams and Aston Martin are correct. HUL/BOR is the largest live driver-level error, a sign error. Score order is not simulated position, so treat the sign as the finding.

### Mechanism: the rookie prior sigma sets the update gain

No sign bug (checked end to end: `matched_gap_s` positive means reference faster, positive innovation raises the reference). The prior had the right order; 2026 flipped it:

| Pair | Prior mu (a / b) | Prior sigma | Variance ratio | Now | Flipped |
|---|---|---|---|---|---|
| VER / HAD | +0.447 / -0.145 | 0.152 / 0.530 | 12.2 | +0.299 / +0.315 | yes |
| HUL / BOR | -0.461 / -0.554 | 0.231 / 0.530 | 5.3 | -0.509 / -0.264 | yes |
| RUS / ANT | +0.453 / +0.232 | 0.277 / 0.530 | 3.7 | +0.226 / +0.426 | yes |
| ALO / STR | +0.143 / -0.111 | 0.152 / 0.155 | 1.1 | +0.364 / -0.343 | no |
| LEC / HAM | +0.498 / +0.395 | 0.273 / 0.275 | 1.0 | +0.456 / +0.437 | no |
| SAI / ALB | +0.421 / +0.405 | 0.272 / 0.260 | 0.9 | +0.456 / +0.368 | no |

Every pair with a variance ratio above about 3 reordered; every pair near 1 held. The update splits each innovation by variance, so the wide-prior driver absorbs it (BOR +0.289 vs HUL -0.048; HAD +0.460 vs VER -0.148). BOR, HAD and ANT share sigma 0.5304206197376727 exactly, a default for low-observation drivers. Cadillac (ratio 12.2) did not flip because the prior already had BOT ahead. Correct Bayesian behaviour given those priors, and not always wrong (ANT does lead RUS). Most qualifying sessions give exactly 3 matched pairs, and 11 of 21 BOR/HUL sessions in 2025 gave none.

### Measured on current code

A champion-only scorer (production `predict_qualifying(..., practice_signal_mode="stored_profiles")` plus `identify_systematic_errors`), 7 dry events x 3 seeds x 20 simulations. Not a walk-forward: each event is predicted with its own result already in the artifacts, so levels are optimistic. MAE 2.6494, \|bias\| 1.7186.

| Team | Team bias | Driver 1 | Driver 2 | Spread |
|---|---|---|---|---|
| Audi | +2.26 | HUL +4.62 | BOR -0.10 | 4.71 |
| RB | +1.45 | LAW +3.38 | LIN -0.48 | 3.86 |
| Mercedes | +1.29 | RUS +3.14 | ANT -0.57 | 3.71 |
| Cadillac | +0.98 | PER +1.67 | BOT +0.29 | 1.38 |
| Ferrari | +0.55 | LEC +0.29 | HAM +0.81 | 0.52 |
| Haas | +0.31 | OCO +2.38 | BEA -1.76 | 4.14 |
| Alpine | -0.43 | GAS +0.24 | COL -1.10 | 1.33 |
| Williams | -1.38 | SAI -2.19 | ALB -0.57 | 1.62 |
| Red Bull | -1.52 | VER -3.95 | HAD +0.90 | 4.86 |
| McLaren | -1.69 | NOR -4.05 | PIA +0.67 | 4.71 |
| Aston Martin | -1.81 | ALO -4.14 | STR +0.52 | 4.67 |

The largest team offset fell from 7.10 to 2.26 and teammate spreads grew to 3.7 to 4.9, as predicted: the shared offset is gone and the driver error is what remains. Where a wide-prior rookie exists (Audi, RB, Mercedes, Haas), the veteran carries the positive bias and the rookie sits near zero. **It is overshoot, not only inversion**: Mercedes is ordered correctly and RUS still carries +3.14. Red Bull, McLaren and Aston Martin are a different problem (stronger driver predicted too well, near-equal sigmas); likely team strength.

### The prior sigma is a clamp

`_driver_sigma` in `scripts/build_teammate_network_prior.py` has three branches: unanchored or fewer than 24 observations gets `1.75 * population_sd` (0.530421, 14 of 31 drivers); otherwise `max(bootstrap, 0.5 * population_sd, floor)` (the 0.151549 floor binds for 9). **23 of 31 drivers carry a clamp.** DOO at 3 observations and LAW at 23 get the same sigma; LAW and RIC (31) differ by 8 observations and 3.5x in sigma.

Both tuning levers (raise the default, raise `min_matched_pairs_quali`) were rejected without scoring as counter-tuning a threshold artefact. The structural fix is a sigma continuous in evidence. Two caveats: nothing shows it converts to MAE, and `population_sd` is itself a fit output. Scoring a lever needs a prior rebuild, re-seed and full replay per arm, not a config edit.

### Open after this entry

- HUL/BOR is inverted by five places: overshoot from the rookie prior sigma. The open item is the continuous sigma, gated on a cheap proxy showing it pays.
- Red Bull, McLaren and Aston Martin: large spreads with no gain asymmetry; likely team strength.
- The walk-forward re-measure on current code was `refused` (`include_grid_scenarios`). The runner exits 0 after the traceback, so a "completed" rerun produced nothing.

## 2026-08-03: the low-observation prior sigma, scored: `noise`

Supersedes the unscored rejection above for the sigma lever. `min_matched_pairs_quali` stays unscored.

Change: the fallback multiplier `1.75 * population_sd` in `_driver_sigma`, exposed as `--low-observation-sigma-multiplier` (`2aafbfc2`). Baseline `b1381e06`, arms on `71fa3615`. Protocol: `scripts/champion_quali_bias.py` (deleted 2026-09-24, source at `71fa3615`), 9 events x 3 seeds x 20 simulations, wet rounds included, leakage-inclusive, so deltas only. Each arm rebuilt the prior and rookie fallback, restored the `710fb551` pre-season artifact, re-seeded and replayed 11 rounds: about 6 minutes per arm. The 1.75 arm reproduced the shipped artifact exactly (MAE 2.6734, HUL +4.89).

| Multiplier | Rookie vs veteran gain | MAE | \|bias\| | HUL | Audi spread |
|---|---|---|---|---|---|
| 1.75 (baseline) | 5.28x | 2.6734 | 1.4747 | +4.89 | 6.11 |
| 1.00 | 1.72x | 2.6734 | 1.4579 | +4.85 | 6.00 |
| 0.50 (bound only) | 0.43x | 2.6599 | 1.4141 | +4.74 | 5.81 |

**Verdict: `noise`.** Cutting rookie gain from 5.28x to 1.72x moves HUL 0.04 positions and leaves MAE identical. Even the indefensible 0.5 bound fixes about 3% of HUL's error. The scorer is deterministic, so these are real but immaterial. Direction is right (spreads shrink), the mechanism is real, and it is not load-bearing. RB moved most (LAW at 23 observations, one short of the cliff); Mercedes moved the wrong way; Aston Martin not at all. Fifth mechanism tested against this bias, fifth loss: the cause is not on the driver-rating path.

## 2026-08-03: centring the prior mu at fit time: `worse`, built and reverted

Built, measured, adopted, reverted the same day. It improved the headline metric and was still wrong.

The idea: finish what `93bfbeb0` started by centring inside `attach_driver_rating_mus` before `team_target_s`, then refit. Slopes steepened about 20% (qualifying 1.77417 -> 2.12643, race 1.97077 -> 2.33329). Qualifying MAE 2.6599 -> 2.5724, \|bias\| 1.5017 -> 1.3771 (60 simulations), suite green.

What killed it:

1. **The gain is a scalar.** Multiplying the shipped slopes by 1.1985, nothing else, reproduces MAE 2.5724 and \|bias\| 1.3771 exactly.
2. **The derived value is not the best one.**

   | Slope x | 0.8 | 1.0 | 1.1985 | 1.4 | 1.7 | 2.1 |
   |---|---|---|---|---|---|---|
   | MAE | 2.7845 | 2.6734 | 2.5993 | **2.5825** | 2.6162 | 2.7071 |
   | \|bias\| | 1.6566 | 1.4747 | 1.3906 | 1.3502 | **1.2492** | 1.3367 |

   \|bias\| and MAE optimise at different points; \|bias\| is not a proxy for MAE.
3. ~~Worse on held-out folds~~ (2025 qualifying r squared 0.3039 -> 0.1192). **Withdrawn the same day:** the folds are 2022 to 2025, which cannot judge a 2026 mapping.
4. **The premise was wrong.** About 82% of the prior's mu variance is between teams (within-team sd 0.2733, total 0.3014), largely real driver quality: fast drivers sit in fast cars. Centring moved real driver signal into `team_target_s`.

**Verdict: `worse`.** Reverted to the 2026-05-19 fit. Points 1, 2 and 4 are measured on 2026 and stand.

### The real finding: the mapping was fitted on the wrong regulations

`training_years` was 2022 to 2025. Fitting the same construct on 2026 alone (3,356 matched pairs, 242 aggregate rows, 11 rounds):

| Session | 2022 to 2025 slope | 2026 slope | Ratio |
|---|---|---|---|
| Qualifying | 1.77417 | 2.76281 | 1.557 |
| Race | 1.97077 | 3.89727 | 1.978 |

The 2026 field is about 56% more spread in qualifying and nearly twice in the race. That is why the centring hack seemed to work: it moved the slope a third of the way. Scored on champion `52dd79c6`, 60 simulations:

| Mapping | Source | MAE | \|bias\| |
|---|---|---|---|
| Shipped | 2022 to 2025 | 2.6599 | 1.5017 |
| Slope x1.1985 | Tuned | 2.5724 | 1.3771 |
| All 2026 | In sample | 2.5724 | 1.2997 |
| Rounds 10 and 11 only | Out of sample | 2.6263 | 1.3131 |

The last row fits on races outside the scoring catalog and still improves both. Three mappings landing on exactly 2.5724 shows MAE saturating. Left `open` that day; adopted the next.

## 2026-08-04: refit the seconds mapping on 2026: `adopted`

Champion `52dd79c6`, local artifacts equal to production (`car_characteristics` v101, `driver_characteristics` v26). Protocol: `scripts/champion_quali_bias.py` (deleted, source at `71fa3615`), 9 events x 3 seeds x 60 simulations, leakage-inclusive, deltas only; the mapping file is the only difference.

| | Champion | 2026 refit |
|---|---|---|
| Qualifying MAE | 2.6599 | **2.5724** |
| \|bias\| | 1.5017 | **1.2997** |
| Qualifying slope | 1.77417 | 2.76281 |
| Race slope | 1.97077 | 3.89727 |

Why 2026 only: per-season slopes are qualifying 1.895, 2.634, 1.351, 1.216 and race 2.165, 1.757, 1.902, 2.059 for 2022 to 2025. The race is a clean break (2026 nearly doubles any prior season); the pooled qualifying 1.774 is an average that describes no real field. Leave-one-round-out in 2026 (11 folds): slope range 2.662 to 2.853 (sd 0.068) qualifying and 3.813 to 4.040 (sd 0.069) race; held-out prediction slope 0.899 and 0.973. Held-out calibration beats the old mapping on its own seasons (mean \|slope - 1\| 0.101 vs 0.294 qualifying, 0.027 vs 0.093 race).

Also fixed or exposed:

- `PriorFitConfig` historical years were recorded but never applied, so adding 2026 to the shared observations would have pulled it into the historical prior. Now enforced.
- One-season fits had no valid validation; `evaluate_within_season_folds` adds leave-one-round-out as `primary_folds`.
- The golden fixtures are tolerance-based and passed both this change and the reverted one. They catch gross regressions, not recalibration.

## 2026-08-04: validate the race half, and scope calibration to a regulation era: `adopted`

`scripts/champion_race_bias.py` (deleted 2026-09-24, source at `ad77ae04`) predicts each event from its actual starting grid, so qualifying error cannot leak in. 9 events x 3 seeds x 60 simulations:

| | 2022 to 2025 mapping | 2026 refit | Delta |
|---|---|---|---|
| Race MAE | 4.0606 | **3.9192** | -0.1414 |
| Race \|bias\| | 2.4242 | **2.3434** | -0.0808 |

**Era policy.** `model.regulation_eras` replaces the hardcoded training years. Calibration is fitted within one era and never across a boundary; a new era is one config entry. It reproduced identical slopes.

**No decay for field compaction.** Per-round slope sd is about 0.73 and thirds of the season are not monotone (qualifying 2.481, 3.013, 2.777; race 4.420, 3.292, 4.082). An apparent -0.10 per round trend was one standard error from overlapping windows and was retracted. A drift diagnostic was built and removed the same day (0.14 and 0.96 SE: nothing to detect).

**Staleness guard.** `tests/test_team_strength_mapping_freshness.py` fails when refitting on current rows no longer reproduces the frozen slope within three standard errors of per-round scatter. Checked that it fires: a 40% perturbation reports `4.9 standard errors apart. Re-run scripts/freeze_team_strength_seconds_mapping.py`.

Race A/B arms take about 15 minutes against 4 for qualifying.

## 2026-08-05: couple the qualifying score scale to the mapping: `adopted`

Qualifying divides the seconds delta by `team_strength_seconds_score_scale` to reach its 0 to 1 score. That was a frozen constant, 1.9707717329051126: the old race slope, used for qualifying since `0590c376` (2026-05-19). The 2026-08-04 refit moved the mapping and not the divisor.

Saturation on the live Dutch GP state, 22 drivers:

| Scale | Drivers at a bound |
|---|---|
| 1.9708 frozen (after the refit) | 7 of 22: LEC, HAM, RUS, ANT, STR, PER, BOT |
| 1.9708 with the old slope | 1 (STR) |
| 2.7628 derived | 0 |

Saturation erases the driver rating (both teammates pin to the same value; Ferrari and Mercedes both hit 1.000). Dividing by the live qualifying slope recovers centred team strength exactly and keeps the signal inside 0 to 1. This also supersedes the 2026-07-31 claim that the team term alone cannot reach a bound.

Champion `76d26fcf`, `scripts/champion_quali_bias.py --all-events` (deleted, source at `71fa3615`), 9 x 3 x 20:

| | 1.9708 | 2.7628 |
|---|---|---|
| Qualifying MAE | 2.5758 | **2.5556** |
| \|bias\| | 1.2862 | **1.2660** |

| Scale | 1.9708 | 2.2 | 2.4 | 2.606 | 2.8 | 3.069 | 3.3 | 3.7 | 4.2 |
|---|---|---|---|---|---|---|---|---|---|
| MAE | 2.5758 | 2.5791 | 2.5791 | 2.5791 | **2.5488** | 2.5623 | 2.5657 | 2.5892 | 2.6027 |
| \|bias\| | 1.2862 | 1.2795 | 1.3064 | 1.2761 | 1.2559 | 1.2559 | 1.2458 | **1.2290** | 1.2458 |

The sweep spans 0.054 with no bowl, so the 0.0202 gain is jitter and is not claimed. **Adopted on the structural argument:** the two values were never coupled, so every refit would silently re-saturate. The race side divides nothing and cannot saturate. Tests: the scale must equal the live qualifying slope, must not be the race slope, and no strength in 0.02 to 0.98 may hit a bound (checked to fail under the old constant). An explicit config value still overrides for A/B arms.

## 2026-08-24: qualifying classification is not the starting grid: `never activated` on the replay, `adopted` for the residual dataset

Nothing read FastF1's `GridPosition`; every start position was the qualifying classification, which ignores penalties. `fetch_actual_starting_grid()` in `src/data/actual_results_fetcher.py` now produces the real grid and `start_type`.

Baseline `19085bd5`, fresh 12-round replay. 41 of 264 driver-races (15.5%) differ from the real grid:

| Error (positions) | -11 | -10 | -4 | -3 | -1 | +1 | +2 |
|---|---|---|---|---|---|---|---|
| Rows | 1 | 1 | 2 | 3 | 4 | 18 | 12 |

Worst: Spa, NOR qualified P3 and started P13; HAD P10 to P21.

**Replay: `never activated`.** Identical race MAE at all 42 checkpoints (3.8468). Every replay checkpoint is before qualifying, so the replay always predicts the grid. This corrects a planning claim that the ledger's race MAE had been scored on grids that never happened.

**Residual dataset: `adopted`.** `build_race_residual_dataset` built its grid feature and label from the classification, so 15.5% of rows were mislabelled. It now uses the real grid. The residual model is disabled, so no live forecast changes.

**Also fixed:** 2026 Barcelona FP1 has laps but no team names in FastF1 (refetch confirmed), and it aborted the whole replay at round 7. Practice sessions now log and skip (`skipped_sessions`); testing and competitive sessions still fail closed.

Side measurement, not walk-forward (3 seeds x 100): the six affected rounds averaged -0.056 MAE with the real grid; the six unaffected were identical. Inside noise, not claimed.

## 2026-08-26: track difficulty caps pass probability: `adopted`

Track difficulty only shifted a pass threshold and pace swamped it. At Monaco a car 3.4 s/lap quicker passed 95% of the time. The pass probability is now capped by the track's observed rate, `overtaking_avg_changes_per_lap / (field_size - 1)`: for a 4 s/lap edge, Monaco 0.048, Monza 0.142, Spa 0.200. Tracks without data keep 0.95.

Baseline `c7623714`, rebuilt: race MAE 3.6136 over 12 rounds from the actual qualifying classification, 100 simulations, seed 42. **Result 3.6136 -> 3.5909**, modest. (Below the later race floor; single seed.)

Rejected: a queue rule scored 3.5152 but broke four behaviours that pass on the champion (`test_higher_skill_driver_wins_majority_of_intra_team_battles` 58.8% vs 60%, `test_high_sc_probability_produces_variance` zero upsets, two plumbing tests where the faster car finished second). An MAE gain bought with false physics. (Adopted later, 2026-08-28, with a safety car exemption.)

Known limit: a penalised Mercedes from P22 is predicted P5 at Monza, P8 Hungary, P9 Monaco; Monaco is 4 to 6 places optimistic because the simulator retires 3.1 cars there against 6 in reality. `overtaking_observed_races` was 0 for all 25 tracks.

## 2026-08-26: the 2026 overtaking rates, measured: `adopted`

**Superseded 2026-09-25:** each 2026 value is the forecast race's own result, so the gain below is leakage, not evidence.

The cap's input came from 2022 to 2024 races. `scripts/extract_overtaking_rates.py` measured 2026 with the same counting rule:

| Race | 2026 | Prior | Race | 2026 | Prior |
|---|---:|---:|---|---:|---:|
| Australian | 2.30 | 2.81 | British | 3.14 | 2.53 |
| Chinese | 3.20 | 4.53 | Belgian | 3.16 | 5.15 |
| Japanese | 2.83 | 3.68 | Hungarian | 3.39 | 3.27 |
| Miami | 2.80 | 3.14 | Dutch | 3.56 | 3.11 |
| Canadian | 2.21 | 2.28 | Monaco | 1.26 | 1.12 |
| Austrian | 2.80 | 3.38 | Barcelona | 3.62 | n/a |

Nine of eleven circuits are lower in 2026 and the spread compressed from 4.03 to 2.36: the regulation change. The loader blends toward the previous era (12 to 19% weight at one race). **Result 3.5909 -> 3.5606** against the rebuilt `c7623714` baseline 3.6136. The transition schedule (`races_to_full_weight: 8`) was built for drift within an era, not an era break.

## 2026-08-26: retirements, both layers: `adopted`, and a probe whose evidence failed

Raw FastF1 has **42 retirements in 264 driver-races (0.201 each, 4.42 per race)**:

| Layer | Before | After | Actual |
|---|---:|---:|---:|
| Simulator input, field sum per race | 3.13 | 4.43 | 4.42 |
| Reported probability, mean | 0.064 | 0.200 | 0.201 |

The probe that justified shrinking the reported number (`dnf_calibration_probe.md`) counted 11 retirements across 13 events; its actuals predate `scripts/backfill_dnf_data.py`. Pooled Brier on complete actuals:

| λ | 0.00 | 0.25 | 0.50 | 0.75 | 1.00 |
|---|---:|---:|---:|---:|---:|
| Brier, true rate 0.201 | 0.16045 | 0.16086 | 0.16362 | 0.16875 | 0.17622 |
| Brier, probe's 0.038 | 0.18694 | 0.18409 | 0.18135 | 0.17873 | 0.17622 |

The ranking flips: the model under-forecasts. Changed: `dnf_probability_base_rate` 0.04 -> 0.20, and `dnf_season_calibration_multiplier` 1.415 scales the simulation input to the observed rate (relative order kept). λ stayed 0.25. **Cost 3.5606 -> 3.5758 race MAE**, the price of simulating retirements at the true rate. Per-track attrition was rejected: observed sd (1.68) is below Poisson noise (2.10) at one race per circuit. (λ moved to 1.0 on 2026-09-20; the constants are fitted on 2026, see 2026-09-25.)

## 2026-08-26: teammate setup offset into base pace: `worse`, reverted

Moving the persistent teammate spread into `base_lap_time` so the overtake model sees it. **3.5758 -> 3.6439**, worse than champion. The offset is a random draw, so feeding it to the overtake model turns noise into position changes. A comment at the call site now records this.

## 2026-08-28: position changes were not caused by passing: `adopted` (anchor removal), queue rule adopted after 2026-08-29

A penalised ANT was forecast P3 from P22. Position came from cumulative lap time, so cars crossed whether or not a pass fired:

| Circuit | Passes | Changes | Rate |
|---|---:|---:|---:|
| Monaco | 46 | 2949 | 1.6% |
| Hungarian | 196 | 3151 | 6.2% |
| Belgian | 357 | 2715 | 13.1% |

Baseline `566b5d3b`: race MAE 3.5758, 12 rounds, 100 simulations, seed 42. Four dead ends (each about 1% on churn): cap by contending pairs alone (MAE 3.5833, worse), dirty air at its measured size (churn ratio 1.76 -> 1.74), per-circuit lap 1 spread (1.69), pass probability x0.10 (1.75).

**Adopted: `resolve_pace_anchor` deleted.** It restored a penalised driver's qualifying slot as his anchor, erasing the penalty. ANT goes P3 -> P18, MAE unchanged (3.5758; no scored round had a penalty).

**Queue rule plus contending-pairs cap** (a position change needs a completed pass; pitted, retired and neutralised laps exempt): MAE 3.5758 -> 3.5227. Displacement ratio 2.07 -> 1.76, churn ratio 1.76 -> 1.25, churn correlation +0.273 -> +0.453 (target 0.617). Each part alone was worse (3.5833, 3.6364), so the pair may be two errors cancelling. Adopted once the skill calibration (2026-08-29) fixed the last failing test; suite green.

**MAE cannot judge any of this.** Per-race sd 1.339, standard error 0.387; every configuration (3.5152 to 3.6364) sits within 0.16 SE of champion. Decisions were made on the physics metrics. An earlier harness patched the wrong binding, inflating two figures (corrected: churn ratio 2.01 -> 1.76, correlation +0.389 -> +0.273). Churn reliability 0.595 (ceiling 0.771); displacement reliability -0.223, so per-track displacement cannot be judged until a second season.

Recovery from P15 or worse, 2022 to 2025, 401 driver-races ranked within finishers, by the car's season median finish:

| Car | n | Median | p75 | p90 | Max |
|---|---:|---:|---:|---:|---:|
| Top (6 or better) | 31 | +7 | +10 | +13 | +13 |
| Upper mid (7 to 11) | 99 | +3 | +5 | +8 | +12 |
| Backmarker (12+) | 271 | +1 | +3 | +4 | +12 |

2026 top cars: HAD P21 -> P6, VER P20 -> P6.

## 2026-08-29: the blend was discarding a correct simulation: `adopted`, model version 3.0

With the queue rule, the simulator recovers a penalised driver on its own (ANT at Monza: P14 by lap 4, P4 by lap 48), but the reported finish was P17. For drivers flagged `is_penalised` only: `resolve_pace_anchor` is gone, the grid anchor and the `max_gain` floor are skipped. A flag, not a substitute position, because a boolean cannot erase a penalty.

**Measured team race pace.** `team_strength` comes from classified results, which mix pace with reliability and luck. The simulator had Red Bull fastest and Mercedes third; measured 2026 race pace has Mercedes fastest and Red Bull fourth. `scripts/extract_team_race_pace.py` measures median green-flag laps per team and the simulator prefers it. (Its season average leaked into the replay; fixed 2026-09-25.)

**Driver skill.** `skill_improvement_max` 0.75 -> 1.75, fitted to two independent measurements:

| Target | Measured | Model at 0.75 | Model at 1.75 |
|---|---|---|---|
| Teammate lap gap (114 team-races) | 0.352 s/lap | 0.150 | 0.350 |
| Stronger driver win rate (34 team-seasons) | 0.667 | 0.546 | 0.692 |

Team to driver influence ratio 2.33 -> 1.00, inside the 2.40 cap.

```text
ANT P22 ->  Monza P7   Hungary P7   Monaco P8     (champion: P3 / P4 / P5)
BOT P22 ->  Monza P18  Hungary P20  Monaco P20
MAE 3.5758 -> 3.5152   (0.16 SE, not distinguishable)
suite 1762 passed, 5 skipped, 3 xfailed, 0 failed
```

Watch: BOT drifted P22 -> P19 -> P18 at Monza across the three changes, each step inside the envelope. Pooling all back-of-grid starts dragged the p90 to 4.8 and nearly sent this work into an unneeded refit; bucket by car quality.

## 2026-09-04: car x track fit: `rejected`; season-form construct: `candidate`

Prompted by a user report that the model "overweights recent performance instead of getting the characteristics of the car vs track".

**Car x track fit cannot be recovered.** Leave-one-race-out over the calibration observations, with a permutation null:

| Season | Races | Race | Qualifying |
|---|---|---|---|
| 2022 | 19 | -4.9% (p=0.72) | -6.2% (p=0.76) |
| 2023 | 21 | -5.1% (p=0.80) | -3.7% (p=0.61) |
| 2024 | 22 | -4.6% (p=0.73) | -3.5% (p=0.45) |
| 2025 | 22 | -1.4% (p=0.25) | -9.8% (p=0.96) |
| 2026 | 10 | +12.1% (p=0.034) | -14.7% (p=0.93) |

Negative in 9 of 10 cells. The one positive came from 48 looks against a null 95th percentile of +11.4% and does not survive selection. Archetype bins matched shuffled labels (p 0.44 to 0.67). `calculate_track_suitability` was removed from `get_blended_team_strength` (its weight was already 0 from race 4); `qualifying_residual_model` still uses it.

**Recency exponent 1.8 -> 0.3: `candidate`, directional.** Walk-forward over 2026, scored in seconds on the held-out race:

| Exponent | Race MAE | Qualifying MAE |
|---|---|---|
| 0.0 | 0.6583 s | 0.5670 s |
| 0.9 | 0.6676 s | 0.5747 s |
| 1.8 (shipped) | 0.6775 s | 0.5851 s |
| 2.5 | 0.6824 s | 0.5902 s |

Monotone in both. 0.3 keeps some sensitivity to upgrades. A team-clustered bootstrap on 1.8 -> 0.0 includes zero (race [-0.0212, +0.0553], qualifying [-0.0113, +0.0481]). Not scored on a rebuilt baseline.

**Team strength is a rank statistic.** `score_teams_from_actual_rows` gives the fastest team 1.0 and the slowest 0.0 regardless of gaps, and the mapping's calibration data ranks `team_median_s` away (374 rows, 27 distinct values). This is why margin scoring lost twice: the slope was fitted on rank.

**DNF exclusion from season form: `candidate`.** A car retiring on lap 3 scored as a slow car. `row_is_dnf` now gates the position mean. `scripts/backfill_dnf_data.py` wrote 62 DNF row labels across 11 files (3 races, about 18 distinct retirements) and re-derived no probabilities (archive: `~/Documents/trackside-labs-archive/predictions_pre_dnf_backfill_20260904_231119.tar.gz`). 14 of 28 target sets moved, all race or sprint; at Australia (6 retirements) McLaren 0.5 -> 0.8, Red Bull 0.4 -> 0.7, Haas 0.8 -> 0.6, Alpine 0.6 -> 0.3. Retirements were scoring fast cars as slow, and recency amplified it: this, more than the exponent, explains the user report. Ceilings: a team whose cars all retired keeps its unfiltered rows; one surviving car is not comparable to two.

## 2026-09-04: prediction-path stress pass: three unreported defects, one dominant

Adversarial probes on real 2026 data. Invariants hold: all schedules sum to 1.0, current weight rises with race number, team scoring ignores row order, replay state cannot leak into production.

1. **Rank costs 0.605 s RMS and dominates.** Real per-team gaps round-tripped through the rank score:

   | | Race | Qualifying |
   |---|---|---|
   | RMS error | 0.605 s | 0.522 s |
   | Mean absolute error | 0.464 s | 0.376 s |
   | Worst | 2.019 s | 1.731 s |
   | Real median adjacent gap | 0.302 s | 0.234 s |
   | Gap the model assigns (constant) | 0.476 s | 0.362 s |
   | Adjacent pairs where model > 4x reality | 20/90 | 19/84 |

   About 25x the value of the recency change (0.019 s). One position swap moves a team 0.390 s at the race slope whatever the real gap.
2. **Teams in one race were scored on different constructs**, chosen per team by list length. Live and saved sources disagree by 0.098 units (0.38 s) on average, up to 0.308 (1.20 s, Audi). McLaren was scored on rank, the other ten on pace.
3. **Bad rows dropped silently; one team left becomes 0.5.** An unmapped team name took a rank slot (Ferrari 0.667 -> 0.750, Williams 0.333 -> 0.250). Aliases resolved 28 of 32 variants.
4. **Latent:** recency weights by list position, not race number.
5. **Reported DNF probability confined to [0.150, 0.238]**; certain retirement and the cap look the same, and the simulation samples different rates.

Fix 1 and 2 before touching any weighting lever again.

## 2026-09-05: season-form construct defects fixed: `adopted` (mechanism), lead measured

1. **One construct per race.** The source is chosen once for the whole field by total coverage, memoised per `(year, race)`, ties `replayed > saved > live`. A team missing from it falls back to the pre-season baseline.
2. **Bad input.** Unknown teams are excluded and logged; if nothing resolves, ERROR and `{}`. The single-team fabricated `{team: 0.5}` now returns `{}`. Four aliases added (`Cadillac F1 Team`, `Mercedes-AMG`, `McLaren Formula 1 Team`, `General Motors`): 32 of 32 resolve.
3. **Recency by race number.** Saved and replayed observations carry a race ordinal. The first attempt made the newest race the least weighted when it was unmapped (ordinals `[5, 6, 3]`, weights 0.343 / 0.362 / 0.294); review caught it. The fallback is now relative to the last ordinal with a clamp. `live` keeps index weighting.

**Lead measured, not adopted: margin vs rank.** Using `team_target_s` (real gap to the field median), walk-forward, exponent 0.3:

| Season | Race | Qualifying |
|---|---|---|
| 2026 | +15.7% (CI [+0.005, +0.202]) | +23.0% (CI [+0.058, +0.209]) |
| 2025 | -8.8% (significant, margin worse) | +1.5% (ns) |
| 2024 | -0.6% (ns) | +2.0% (ns) |

Best blend weight (0 rank, 1 margin): race 0.0, 0.0, 0.25, 0.0, **1.0** and qualifying 1.0, 0.0, 0.75, 0.75, **1.0** for 2022 to 2026. Qualifying margin wins or ties in 4 of 5 seasons. Indicative only (standalone harness, 11 rounds); it needs a mapping refitted on a margin-native predictor first.

Not changed: the DNF output band (an output-layer decision) and two couplings (the source cache key ignores `self.teams`; the completed-race count ignores the chosen source).

## 2026-09-07: the qualifying matched-pair gate: defect confirmed, `worse` fix rejected

**Falsified: driver ratings do not carry a per-team offset into qualifying.** `qualifying_preparation.py` centres `quali_rating_mu_s` per team before its only consumer, so the per-team mean reaching the score is zero. This is the surviving half of `93bfbeb0`; the 2026-08-03 revert was the fit-time half only. All 11 teams have two finite values and all 29 drivers a full state, so nothing escapes. The -11.9 s slope was measuring team pace. `race_rating_mu_s` is not centred at all; no symptom yet.

**Confirmed: qualifying observations are gated in a way that tracks team pace.** `min_matched_pairs_quali = 3` drops team-sessions below 3 pairs, which Q1-out teams hit far more often. 2026, 132 team-sessions:

| Pairs | 0 | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|---|
| Team-sessions | 4 | 2 | **23** | 55 | 42 | 4 | 2 |

Qualifying updates that moved mu: Aston Martin 3 of 18, Cadillac 6 of 17 to 18, Williams 7 of 17, Haas 11 of 18, McLaren 18 of 18.

**Fix that loses: gate 3 -> 2.** Baseline `757087f3` plus season-form work, rebuilt, 13 rounds:

| Checkpoint | Gate 3 | Gate 2 |
|---|---|---|
| All | **2.3363** | 2.3931 |
| PRE | 2.5728 | 2.6141 |
| FP1 | 2.3959 | 2.4439 |
| FP2 | 2.1775 | 2.2738 |
| FP3 | 1.8831 | 1.9324 |
| SQ | 2.4545 | 2.6147 |

Mean delta +0.0633, CI [+0.0062, +0.1204], 12 better / 23 worse / 11 tied. Race: noise (-0.0179). Coverage equalised (Aston Martin 3 -> 13) and it still lost: at n=2 the SE understates uncertainty by 1.5 to 2x (|err|/SE median 1.20 against 0.674 expected), mean \|mu\| movement per update rose 25%, sigma collapsed field-wide and two teammate orders flipped (Haas, RB). **Verdict: `worse`, reverted.** Confirmed on correlation on 2026-09-12 (-0.0051, CI [-0.0095, -0.0009]). The test suite did not catch it.

**Follow-up sweep: inflate the n=2 SE by lambda.** Same baseline, 46 checkpoints:

| Arm | Qualifying MAE | Delta | CI | Verdict |
|---|---|---|---|---|
| Gate 3 (baseline) | 2.3363 | | | |
| Gate 2, λ 1 | 2.3931 | +0.0633 | [+0.0062, +0.1204] | `worse` |
| Gate 2, λ 2 | 2.3507 | +0.0221 | [-0.0285, +0.0749] | ~~`noise`~~ `unresolvable` (2026-09-12) |
| Gate 2, λ 4 | 2.3333 | +0.0023 | [-0.0448, +0.0471] | ~~`noise`~~ `unresolvable` (2026-09-12) |

Monotone toward the baseline, no interior optimum: the best the recovered rows can do is change nothing. PRE was the only consistently better checkpoint (λ2 -0.0360, λ4 -0.0280) with CIs including zero at n=13. **P0 closed.** The gate stands; reopen only by scoring PRE alone over more rounds. The sweep hooks were reverted.

Untested: `_selected_qualifying_matches` stops at the gate, so a team with three Q3 pairs never reads its Q2 and Q1 pairs.

## 2026-09-07: P1 deployment construct: `never activated`

`score_teams_from_actual_rows` changed from rank to the fixed-scale margin construct. Same baseline, 13 rounds: **46 of 46 checkpoints tied exactly.**

The field source resolves to `live` in 12 of 13 rounds (coverage 21 to 130), and to `replayed` with zero coverage at the opener. Production has 141 live observations. So the rank path runs only for backtests of other seasons. "Team strength is a rank statistic end to end" is false for the live path; `live` values are already margin-preserving. Reverted, because backtests of other seasons do use it and were not measured. Arm B (with a refitted mapping) was cancelled.

**Units mismatch, measured and dismissed.** Live values fed to the mapping vs the rank rows it was fitted on: mean 0.5041 vs 0.5000, sd 0.3128 vs 0.3233 (n 141 vs 196). +0.011 s qualifying, +0.016 s race. Immaterial. Live values also span exactly 0 to 1, so they saturate like rank.

What remains of P1: a construct in real lap-time seconds on both the calibration and live side, with the mapping refitted. On identical information, lap-time margin beats lap-time rank by +0.157 R squared in 2026 qualifying and +0.122 in race, and position-based constructs sit 0.10 to 0.25 below lap-time ones. Needs a per-team green-flag seconds source anchored on the field median.

## 2026-09-12: the protocol was unrunnable, and its seed floor was never measured

Not a model change. The protocol named `scripts/run_challenger_research_walk_forward.py` with 3 seeds from `DEFAULT_REPLAY_SEEDS`; neither exists (zero Python files), and two data paths are gone. So work fell back to `replay_historical_checkpoints.py`, which always ran seed 42: every verdict from 2026-09-04 to 2026-09-07 rests on one draw.

**Seed floor** (same code, seed 42 vs 43, 13 rounds, 46 checkpoints):

| Target | Metric | Mean delta | 95% CI |
|---|---|---|---|
| Qualifying | overall_mae | -0.0122 | [-0.0439, +0.0187] |
| Qualifying | correlation | -0.0007 | [-0.0039, +0.0024] |
| Race | overall_mae | +0.0342 | [-0.0184, +0.0868] |
| Race | correlation | -0.0009 | [-0.0076, +0.0059] |
| Sprint race | overall_mae | -0.0251 | [-0.1163, +0.0609] |

Per-checkpoint sd 0.11 qualifying, 0.18 race; the seed alone changes the score on 30 of 46 qualifying and 41 of 46 race checkpoints. Metric resolving power is the table in the protocol section.

**Tooling added.** `--seed` on the replay (default 42) threaded to the predictor, and `scripts/compare_replay_arms.py` (correlation first, floor-gated, separate `unresolvable` and `identical` verdicts).

**Verdicts revised** (qualifying correlation, 46 checkpoints):

| Arm | Delta | CI | Verdict |
|---|---|---|---|
| Seed floor | -0.0007 | [-0.0039, +0.0024] | noise |
| Gate 2, λ 1 | -0.0051 | [-0.0095, -0.0009] | worse |
| Gate 2, λ 2 | -0.0021 | [-0.0056, +0.0013] | unresolvable |
| Gate 2, λ 4 | -0.0008 | [-0.0038, +0.0021] | unresolvable |
| P1 margin construct | +0.0000 | [0, 0] | identical |

Gate 2 is confirmed worse and better evidenced than before (also MAE +0.0633, exact accuracy -3.85, top 10 -1.96). λ 2 and 4 were `noise` and are `unresolvable`. The P0 closure still holds.

Not done then: the promotion gate scored MAE only (fixed 2026-09-19 to 20, `d152509c`). The evaluation report and dashboard stay on MAE deliberately.

## 2026-09-21: baseline rebuilt over 14 rounds, floor re-measured, pipeline determinism proven

**Superseded 2026-09-25:** this replay leaked three future inputs. Its floor and levels are kept for reading entries gated on them.

No model change. Code `54810683` (the same day's λ 0.25 -> 1.0 moves only the reported DNF number). Pre-season reset from the committed flat `driver_characteristics.json` (sha256 `62ea9300…`, 2023 to 2025, `sessions_observed=0` for all 29 drivers). 14 of 25 events, last the Spanish GP on 2026-09-13; 51 paired checkpoints for qualifying and race, 15 for sprint.

| Root | Seed | Purpose |
|---|---|---|
| `data/historical_replay_base42_r14` | 42 | First run, inputs differ |
| `data/historical_replay_base42_r14_check` | 42 | Baseline |
| `data/historical_replay_base43_r14` | 43 | Floor partner |

**Determinism.** The two seed-42 runs gave byte-identical metrics in all 117 snapshots and identical predictions apart from timestamps and run IDs. Run 1 replayed 68 sessions and runs 2 and 3 replayed 69 (the extra `Spanish Grand Prix::R`, after the last scored forecast), so pair with `base42_r14_check`.

| Target | Metric | Mean delta | 95% CI | Verdict |
|---|---|---|---|---|
| Qualifying | correlation | -0.0003 | [-0.0035, +0.0026] | noise |
| Qualifying | overall_mae | -0.0157 | [-0.0458, +0.0141] | noise |
| Race | correlation | -0.0005 | [-0.0069, +0.0060] | noise |
| Race | overall_mae | +0.0327 | [-0.0190, +0.0840] | noise |
| Sprint race | correlation | -0.0019 | [-0.0094, +0.0042] | noise |
| Sprint race | overall_mae | -0.0251 | [-0.1114, +0.0606] | noise |

Floor then: qualifying correlation 0.0035 and MAE 0.046, race 0.0069 and 0.084, sprint 0.0094 and 0.111. Stable against 2026-09-12. Champion levels (leaky): qualifying correlation 0.8692 and MAE 2.3257, race 0.6652 and 3.5666, sprint 0.8366 and 2.5706.

Sprint `exact_accuracy` came back `better` (+3.03, CI [+0.30, +5.76]) with no model change: at n=15 that metric invents significance. Never let a sprint accuracy number carry a decision. Scoring seed 43 as a candidate returns `unresolvable` everywhere, confirming the gate fires.

## 2026-09-25: the replay leaked three future inputs; baseline and floor rebuilt without them

No model change. Code `66873af5` plus uncommitted changes: the three fixes below, `--through-round` on the replay, and `tests/test_forecast_information_cutoff.py`.

The 2026-09-21 replay reset driver and car state and built each checkpoint before later sessions, but read three inputs from the repository at their end-of-season state:

| Input | What leaked | Fix |
|---|---|---|
| `team_race_pace/2026_team_race_pace.json` (`lap_by_lap_simulator`) | A 12-race average used for every race forecast from round 1 PRE, preferred over the results-derived delta | Per-race gaps stored under `races`; the loader averages only races before the target and returns nothing for round 1, an unknown race or an old-format file |
| `team_strength_seconds_mapping/latest.json` | Slopes fitted on 11 rounds of 2026, used at every round, qualifying included | The replay refits per race on earlier 2026 rows, falling back to the 2022 to 2025 fit for round 1 (what live had then) |
| `overtaking_avg_changes_per_lap` in `2026_track_characteristics.json` | Each circuit's 2026 value is that race's own result | A measurement in the target season's own file is ignored (one race per circuit); the previous season's value is used |

The 2026-08-26 "2026 overtaking rates" gain was measured entirely on the third leak.

Protocol: `--through-round 14`, seeds 42 and 43, roots `data/historical_replay_wf42_r14` and `data/historical_replay_wf43_r14`, 14 races (Australia to Spain), 51 checkpoints, Barcelona FP1 skipped. Run in a separate terminal: two attempts inside Claude Code were killed for low memory, and a probe showed the replay flat at about 1.15 GB over four rounds.

**Seed floor, leak-free:**

| Target | Metric | Mean delta | 95% CI | Verdict |
|---|---|---|---|---|
| Qualifying | correlation | +0.0008 | [-0.0020, +0.0035] | noise |
| Qualifying | overall_mae | -0.0264 | [-0.0543, +0.0024] | noise |
| Race | correlation | +0.0042 | [-0.0025, +0.0110] | noise |
| Race | overall_mae | +0.0056 | [-0.0457, +0.0576] | noise |
| Sprint race | correlation | -0.0008 | [-0.0078, +0.0056] | noise |
| Sprint race | overall_mae | -0.0124 | [-0.0791, +0.0612] | noise |

Gate on the widest bound: qualifying correlation 0.0035 and MAE 0.054; race 0.0110 and 0.058; sprint 0.0078 and 0.079.

**What the leaks were worth** (old `base42_r14_check` vs new `wf42_r14`, same seed, gated on this floor):

| Target | Metric | Leaky | Leak-free | Delta | 95% CI | Verdict |
|---|---|---|---|---|---|---|
| Qualifying | correlation | 0.8692 | 0.8639 | -0.0053 | [-0.0096, -0.0018] | worse |
| Qualifying | overall_mae | 2.3257 | 2.3631 | +0.0374 | [+0.0125, +0.0677] | unresolvable |
| Race | correlation | 0.6652 | 0.6574 | -0.0079 | [-0.0141, -0.0023] | unresolvable |
| Race | overall_mae | 3.5666 | 3.6289 | +0.0623 | [+0.0250, +0.1054] | worse |
| Sprint race | correlation | 0.8366 | 0.8406 | +0.0040 | [-0.0039, +0.0143] | unresolvable |

The leaks flattered both main targets, by about 0.06 race positions and 0.005 qualifying correlation. Qualifying moved because the mapping slope sets the qualifying score scale.

**Champion levels:** qualifying correlation 0.8639 and MAE 2.3631; race 0.6574 and 3.6289; sprint 0.8406 and 2.5278.

**Still in sample:** constants fitted on 2026 and read at every round: `dnf_season_calibration_multiplier` 1.415 and `dnf_probability_base_rate` 0.20; `skill_improvement_max` 1.75 (its 114 team-races may include 2026, unchecked); `driver_rating_mu_s` in the calibration observations (source state unchecked). Removing them needs a per-round refit.

## 2026-09-26: old adopted changes re-measured on the leak-free replay

Six arms, each the leak-free baseline (`data/historical_replay_wf42_r14`, `--through-round 14`, seed 42) with one adopted change put back. Gated on the 2026-09-25 floor. Code `66873af5` plus uncommitted changes, including two A/B switches added for this: `--previous-era-mapping` on the replay and `baseline_predictor.race.track_pass_cap_enabled` (default on). Arm roots: `data/historical_replay_arms/`. An arm that scores worse means the adopted change helps.

| Arm (puts back) | Change on trial | Qualifying correlation | Race correlation | Race MAE | Verdict for the adopted change |
|---|---|---|---|---|---|
| E: 2022 to 2025 mapping at every round | 2026-08-04 mapping refit | -0.0041 [-0.0069, -0.0013], 14 / 28 / 9 | -0.0001 | +0.0168 | **qualifying `better`**, race `unresolvable` |
| B: qualifying scale frozen at 1.9708 | 2026-08-05 scale coupling | -0.0010 | -0.0023 | +0.0318 | `unresolvable` |
| C: recency exponent 1.8 | 2026-09-04 recency 0.3 | +0.0005 | -0.0019 | +0.0201 | `unresolvable` |
| F: track pass cap off | 2026-08-26 pass cap | identical | -0.0014 | +0.0072 | `unresolvable` (race only) |
| A: `skill_improvement_max` 0.75 | 2026-08-29 skill 1.75 | identical | **+0.0028** | **-0.0131** | `unresolvable` (race only) |
| D: DNF multiplier 1.0 | 2026-08-26 retirement calibration | identical | **+0.0024** | **-0.0223** | `unresolvable` (race only) |

Deltas are arm minus baseline, 51 checkpoints (15 for sprint). Better / worse / tied is from the arm's side. Qualifying is identical for A, D and F because those are race-only settings, which confirms the arms isolate what they claim to.

**What this settles.** The 2026 seconds mapping refit is the only old change with a measured, floor-clearing effect: fitting on earlier 2026 rounds beats the 2022 to 2025 mapping on qualifying correlation. Every other adopted change is below the floor on this replay, so their original gains (all single-seed, several on the deleted leaky scorer) were never evidence. The coupling (B) was adopted on structural grounds and stays; nothing here argues against it.

**Arms A and D leaned the other way at seed 42** (putting back the old value made the race slightly better: 29 / 17 and 28 / 16 checkpoints, inside the floor), so both were repeated at seed 43 against `data/historical_replay_wf43_r14`:

| Arm | Seed | Race correlation | Race MAE | Better / worse / tied |
|---|---|---|---|---|
| A: skill 0.75 | 42 | +0.0028 [-0.0013, +0.0069] | -0.0131 | 29 / 17 / 5 |
| A: skill 0.75 | 43 | +0.0007 [-0.0046, +0.0058] | -0.0089 | 19 / 24 / 8 |
| D: DNF multiplier 1.0 | 42 | +0.0024 [-0.0007, +0.0059] | -0.0223 | 28 / 16 / 7 |
| D: DNF multiplier 1.0 | 43 | -0.0046 [-0.0103, -0.0001] | +0.0119 | 18 / 26 / 7 |

D flips sign between seeds, so its seed-42 lean was noise. A keeps the sign but shrinks to almost nothing and loses the checkpoint majority. Both stay `unresolvable`; neither is a candidate to revert.

**Not measurable on this replay.** 2026 overtaking rates (inactive in-season since 2026-09-25), `resolve_pace_anchor` removal and the penalised-driver blend (every checkpoint is before qualifying, so no penalties apply), and `757087f3` (cannot be reverted alone on current code).

## 2026-09-27: 2026 Bahrain GP moved to Sepang: track priors from 1999-2017

Not a measured model change. Round 16 (2026-10-04) keeps the name "Bahrain Grand Prix" but runs at Sepang. Without changes the race was hidden (Bahrain was on the 2026 cancelled list) and would have resolved to Sakhir's track data.

- `src/utils/weekend.py`: Bahrain removed from the 2026 cancelled list; `Malaysian Grand Prix` added so Sepang's track-data key never shows up as a race.
- `src/data/circuit_registry.py`: new `sepang` circuit (locations `Sepang`, `Kuala Lumpur`, data key `Malaysian Grand Prix`) and a year rule: Bahrain GP is Sakhir, except 2026 at Sepang. An unregistered location for this race now stops the forecast instead of falling back to Sakhir.
- Priors from `scripts/extract_sepang_history.py` (Ergast, Malaysian GP 2011-2017, same counting rules as the baseline generator):

| Year | Changes per lap | Median pit lane time |
|---|---|---|
| 2011 | 4.873 | 23.2 s |
| 2012 | 4.655 | 24.7 s |
| 2013 | 4.836 | 22.4 s |
| 2014 | 3.309 | 25.3 s |
| 2015 | 4.909 | 25.6 s |
| 2016 | 3.255 | 24.7 s |
| 2017 | 2.745 | 24.4 s |

Written values: `overtaking_avg_changes_per_lap` 4.083, `pit_stop_loss` 24.2 s (outlier-filtered mean), `overtaking_difficulty` 0.53, race distance 56 laps.

**Safety car probability 0.16** (3 of 19 races, 1999-2017). Ergast has no flag data, so a safety car is inferred from lap times: a run of laps at least 1.25x the race's median pace during which the leader-to-P5 gap closes to under 0.8x its size. Detected: 2012 (L6-13, gap 20.1 to 7.4 s, then red flag), 2015 (L5-6, 9.7 to 5.9 s), 2016 (L2, 6.3 to 4.2 s). Rain runs are correctly excluded because the gaps grow (2001 L4-10, 4.5 to 6.5 s; 2009 L31, 31.5 to 47.4 s). Limits: a VSC cannot be told apart, a safety car during rain is missed, and pit stops under a safety car blur the gap (2016 L40-41 closed only to 0.80x). Treat 0.16 as a lower bound; 2011-2017 alone gives 3 of 7.

**Decisions (Tomasz, 2026-09-27):** tyre stress stays neutral; practice compound data (FP1 to FP3) updates Sepang's tyre model automatically. Rain is covered by the three weather scenarios. Churn stays the 2011-2017 Sepang value. The 2027 return to Sakhir is political; the year rule guesses Sakhir, and FastF1's location decides when available.

**Mechanism fixes, so the next venue move is caught automatically:**

- FastF1 is the source of truth for the schedule. The cancelled list now filters only the local fallback schedule, and logs a warning if FastF1 still lists a cancelled race. It had hidden Bahrain after it was reinstated.
- The warmup circuit check now fails on any schedule location that is not registered, even for a known GP name. A known name at an unknown venue is exactly a moved race. The check runs every 5 minutes over the next 3 races, so a move fails loudly weeks early. Historical scripts keep the lenient behaviour, because older seasons have unregistered venues (Hockenheim, Sochi).
- Tyre compound samples are keyed by physical circuit (`compound_track_key`), not GP name, so Sepang's 2026 tyre data is stored as `Malaysian Grand Prix` and never blends with Sakhir's.
- The evaluation report reads track type by circuit, so the 2026 Bahrain GP reads Sepang's entry.
- After the race, `extract_overtaking_rates.py` resolves by location and writes Sepang's measurement to the same entry; `extract_sepang_history.py` refuses to overwrite a measured race.

These come from older rules (V8 to 2013, V6 hybrid after). 2026 circuits showed less passing than their 2022-2024 values at 9 of 11 tracks, and Sepang churn itself fell from about 4.8 (2011-2015) to 2.7 (2017), so 4.083 likely overstates 2026 passing. The values carry `overtaking_observed_races: 0`, so the loader treats them as priors.

## 2026-09-27: race seed streams fixed, bootstrap by weekend, floor re-measured

Not a model change. It fixes how the floor and every CI are measured.

**Seed streams.** `_sim_rng` in `src/predictors/baseline/race/race_simulation.py` seeded each race sim with `default_rng(base_seed + sim_idx)`, so seed 43 sim i reused seed 42 sim i+1: 299 of 300 streams were shared. Now `default_rng(SeedSequence([base_seed, sim_idx]))`. Qualifying seeds through `sha256` and is untouched.

**Bootstrap.** `scripts/compare_replay_arms.py` now resamples race weekends, not checkpoints. Checkpoints of one weekend share one result, so the effective n is about 14 weekends, not 51 checkpoints.

**New floor** (widest CI bound, seed 42 vs 43, 14 rounds, 51 checkpoints, roots `m1s42_r14` / `m1s43_r14`):

| Target | Correlation | MAE | Point delta (corr, MAE) |
|---|---|---|---|
| Qualifying | 0.0027 | 0.054 | +0.0008, -0.0264 |
| Race | 0.0067 | 0.076 | +0.0013, +0.0310 |
| Sprint race | 0.0080 | 0.100 | -0.0031, +0.0332 |

Old streams under the new bootstrap (`wf42_r14` / `wf43_r14`): race 0.0116 and 0.055, sprint 0.0078 and 0.067. So the race MAE floor widened mainly from the stream fix, and the correlation floor narrowed.

Race MAE, seed 42: 3.633 on the new streams, 3.629 on the old. No regression.

**One seed pair is a noisy floor.** The same pair flagged race `exact_accuracy` and sprint `within_3` as "worse", about the 1 in 20 expected at 95%.

**Re-scoring needed.** Every verdict before 2026-09-27, including arms A to F on 2026-09-26, used the old streams and the per-checkpoint bootstrap. The verdicts stay as recorded; re-score an arm before building on it.

## 2026-09-27: dashboard "Likely range" column: a calibrated 50% band, separate from p5/p95

Not a model change: a display and config addition. No simulation or learning path is touched, and p5/p95 are unchanged and still used for evaluation.

**Why.** `scripts/fit_race_band_quantiles.py` on `data/historical_replay_m1s42_r14` (race finishers only, n=895) measured p5/p95 coverage at 86% overall against a 90% target (92/95/89/67% by predicted-position bucket 1-5/6-10/11-16/17-22; the back of the field, bucket 17-22, is worst). Closing that gap needs about 10 to 11 positions of width, too wide to read as "where a driver is likely to finish". The 50% band below is 3 to 5 positions wide.

**What was added.** `assign_likely_range` in `src/predictors/baseline/race/result_processing.py` attaches `likely_lo`/`likely_hi` to each race and sprint row: the point prediction (`position_blend_score`) plus the q25/q75 residual offset fitted for the row's predicted-position bucket, clipped to the field and to `lo <= hi`. Offsets live in `config/default.yaml` under `baseline_predictor.race.likely_range.race` / `.sprint` (schema: `LikelyRangeConfig` in `src/utils/config_schema.py`), fitted 2026-09-27 on the replay above. The dashboard (`src/dashboard/rendering_race.py`) labels this column "Likely range" and falls back to the old "90% Pos Range" (p5/p95) label only for cached predictions saved before this change. "DNF Risk %" is a separate column, unaffected.

**Leave-one-race-out coverage of the fitted 50% band** (fit on the other races, check the held-out one, pooled across races):

| Bucket | Race | Sprint |
|---|---|---|
| 1-5 | 49.1% | 46.7% |
| 6-10 | 49.8% | 47.2% |
| 11-16 | 48.1% | 47.4% |
| 17-22 | 50.0% | 44.4% |

Close to the nominal 50% in every bucket. Offsets are pooled over checkpoints (PRE, FP1, FP2, FP3, SQ); PRE likely under-covers and FP3 likely over-covers, but that split is inferred, not measured separately.

**Consequence.** The config change invalidates the prediction cache fingerprint, so predictions regenerate on the next deploy.

Partly superseded by 2026-10-01: the band is now anchored on the shown position, not `position_blend_score`.

## 2026-10-01: "Likely range" around the shown position, for qualifying too, plus Win %

Not a model change. Display and config only; the finish order, p5/p95 and the simulation are unchanged.

**Why.** The 2026-09-27 band sat around `position_blend_score` (mean rank). With the top four near-tied that score is about 3.9 for everyone, so the Sepang PRE showed P1 RUS with a "Likely range" of P2-P5. Qualifying still showed p5/p95, which covers 95.3% on the replay (n=784, target 90%).

**What changed.**

- `assign_likely_range` adds the offsets to the row's shown `position`. It takes `table_name` (`race`, `sprint`, `qualifying`). Qualifying rows now carry `likely_lo`/`likely_hi`.
- The dashboard recomputes the band from the shown position and current config at display time, so a cached or fallback payload never shows an old band or falls back to "90%". Sprint races use the sprint table (`starting_session_name` SQ).
- Qualifying table shows "Likely range". The "90% ranges spanning 8+ places" warnings are gone from both tables while the band is shown.
- Race rows carry `win_probability`: share of ranked draws a driver finishes first. Not smoothed, so the driver shown second can have the higher Win %.

**Refit** with `scripts/fit_race_band_quantiles.py` on `data/historical_replay_m1s42_r14`, residual = actual minus shown position, race and sprint finishers only. The band as shown is the shown position plus floor(q25) to ceil(q75), always including the shown position. Without that rule the race 17-22 band (q75 -1.25) excluded the driver's own place. Leave-one-race-out coverage of that displayed band:

| Bucket | Race | Sprint | Qualifying |
|---|---|---|---|
| 1-5 | 62.1% | 66.7% | 52.9% |
| 6-10 | 60.9% | 59.7% | 57.4% |
| 11-16 | 58.5% | 57.9% | 63.1% |
| 17-22 | 73.7% | 64.2% | 60.8% |
| Pooled | 63.3% | 62.2% | 58.9% |

Whole places and the include-the-shown-place rule push coverage above 50%, so the caption says "about 6 times in 10". The 2026-09-27 table measured 49-50% on fractional residuals, not on the band as shown. A 75% qualifying band was 4 to 8 places wide by bucket, so 50% stays. Sprint qualifying (10 checkpoints) uses the main qualifying table.

## 2026-10-02: model 3.1, five single-change arms, two adopted on correctness

Baseline `data/historical_replay_arms/Z_base_30` (3.0 code at `4c04c9a9` plus the switch commit, all switches off). Each arm changes one config line. Seed 42, `--through-round 14`, floor `data/historical_replay_m1s42_r14` vs `m1s43_r14` (race corr 0.0067 / MAE 0.076, qualifying 0.0027 / 0.054, sprint 0.0080 / 0.100).

| Arm | Change | Race corr | Race MAE | Qualifying | Verdict |
|---|---|---|---|---|---|
| G | Sort by median rank, mean as tie-break | +0.0006 | +0.0001 (42/51 tied) | not touched | `unresolvable`, adopted on correctness |
| H | Per-lap DNF hazard `1-(1-p)^(1/N)` | -0.0019 | +0.0119 | not touched | `unresolvable`, leans worse, off |
| I | `qualifying.session_confidence.fp1` 0.2 to 0.45 | +0.0001 | +0.0056 | identical | `never activated` for qualifying: the replay path does not read the key |
| J | `stabilization_strength` 1.0 to 0.0 | -0.0026 | -0.0131 | corr +0.0030, MAE -0.043 | `unresolvable` (qualifying corr inside the floor's CI) |
| K | Overtake gap from the start-of-lap snapshot | -0.0011 | -0.0154 | not touched | `unresolvable`, adopted on correctness |

**Why G and K ship without a measured gain.** Both fix logic, not a tuned number, and neither costs anything measurable. K: the lap loop runs the leader first, so a follower read the car ahead's time after it had already run the lap; every gap clamped to 0 and every follower paid dirty air and tried a pass every lap. G: mean rank let a driver's DNF tail push the usual winner down (Sepang 3.0 PRE: VER median P2 shown behind RUS median P3). Decision by Tomasz, 2026-10-02.

**What this does not show.** No arm resolves at n=14 races. K changed the pass mechanics the 3.0 overtaking calibration was tuned on, yet scored neutral: the calibration was not as coupled to the bug as expected. I needs a different test, because qualifying in the replay uses stored checkpoint profiles. J's qualifying lean is worth a seed-43 repeat before anyone reads it.

## 2026-10-02: C3, centring driver lap-time terms within each team: `worse`

Baseline `data/historical_replay_arms/Z_base_31_s42` (3.1 at `3d08b75d`, switches off). Seed 42, `--through-round 14`, same floor as the 3.1 entry. J2 is a seed-43 repeat against `Z_base_31_s43`.

**Premise.** Race team pace comes from measured lap times that already hold the drivers' average, yet the driver terms add a team-level offset on top. Live state 2026-10-02: driver-term spread sd 0.39 s/lap, 73% between teams, correlation with car strength 0.22 (Red Bull drivers +2.00 s/lap on average, Alpine +0.78; PER +0.93 at Cadillac from a Red Bull-era seed).

| Arm | Change | Race corr | Race MAE | Verdict |
|---|---|---|---|---|
| L | `center_driver_lap_terms_by_team: true` (race rating, skill, elite bonus, race advantage) | -0.0085 [-0.0162, -0.0019] | +0.0317 | `worse` |
| M | `final_blend` overtaking, race advantage, skill and elite scales 0 | -0.0017 | +0.0125 | `unresolvable`, leans worse |
| L+M | both | -0.0079 [-0.0152, -0.0013] | +0.0373 | `worse` |
| J2 | `stabilization_strength` 0, seed 43 | -0.0035 | +0.0045 | `unresolvable`; qualifying corr +0.0039 [-0.0010, +0.0116] `noise` |

**Reading.** The team part of the driver terms carries real signal. [Likely] it compensates for team-strength errors already on record (RB under-rated, Williams over-rated): the largest driver offset sits on Red Bull. Two errors cancel, and removing one exposes the other, the same shape as the 2026-08-03 loss. J leans better for qualifying on both seeds (+0.0030, +0.0039) and worse for the race on both (-0.0026, -0.0035); neither resolves.

**Next.** Fix team strength first (lap-time margins, C4), then re-test L on top of it. The L switch stays in the code, off, for that arm. Do not retry L alone against the current team strength.

## 2026-10-03: measured team race pace refreshes itself after each race

Not a model change: a data freshness fix. Live race forecasts read team pace from a committed file that only a manual script run updated, so the Sepang forecast used 14 races and missed Azerbaijan, and every later race would have gone stale too. The replay never saw this: its file already held every race, filtered to those before the target.

Now the measurement lives in `src/extractors/team_race_pace.py` and the pace sits in `ArtifactStore` (`team_race_pace`, `<year>::team_race_pace`; in file mode it is the committed file). Each warmup measures any completed race the artifact lacks, so live matches what the replay already assumed. The prediction cache fingerprint tracks the artifact. The committed file now holds 15 races; the 14 earlier gaps are byte-identical, and Azerbaijan has Mercedes fastest, Red Bull +0.09 s.

Still frozen the same way: `team_strength_seconds_mapping/latest.json` (fitted on 11 rounds) while the replay refits it per race. Next to fix. (Fixed the same day, entry below.)

## 2026-10-03: team strength seconds mapping refits itself after every Q and R

Not a model change in kind: the same fit on more rows. The mapping (team strength scalar to seconds, one slope per session kind) was frozen by hand at 11 rounds (Australia to Hungary, 2026-08-04).

`src/models/team_strength_refresh.py` now runs in warmup after the race pace refresh: it extracts matched-lap observations for every completed Q and R the store lacks, attaches the teammate-network prior mus, refits both slopes on this season, and saves the mapping to `ArtifactStore` (`team_strength_seconds_mapping`, key `latest`). The loader reads the store with a 10-minute in-process cache, falling back to the committed `latest.json`; the replay keeps its env-override file path. The admin trigger runs the same warmup.

**Parity, checked.** On the committed rows the live refit reproduces `latest.json` to 1e-15. Live extraction of Hungary Q and R reproduces the batch rows to 1e-16 (one extra row per session is the driver with no prior, dropped at fit as before). The same-session proxy is stored per session, computed on the full field, because recomputing it on post-drop rows moved it by up to 0.25.

**Size.** Refit on 15 rounds (adds Dutch, Italian, Spanish, Azerbaijan): race slope 3.897 to 3.889 (-0.2%), qualifying 2.763 to 2.749 (-0.5%). The staleness cost almost nothing this season; no replay pair was run because a change this size is far below the seed floor. The value is the mechanism for the next car change or season.

**Guardrails.** No save with fewer than 3 rounds, a non-positive slope, or a slope moving more than 2x from the current one; the rows are kept and the warmup summary names the reason. Main Q and R only, as in the batch construct; practice laps are not used (fuel and run plans make them noisy, and they already reach the forecast through the checkpoint blend).

## 2026-10-03: sizing, car traits x track composition: top speed carries a real track effect

Research only, nothing built. Target: each team's measured race pace at a track minus its own season average (`team_race_pace`, 15 races, 163 team-races, sd 0.473 s/lap). Track composition from each race's fastest-lap telemetry: share of lap time at full throttle (>=98%) and in slow (<140 km/h), medium and fast (>210) corners; full-throttle share runs from 0.36 (Hungary, Monaco) to 0.70 (Monza). Car traits from production `short_run` profiles. Scored leave-one-race-out against a 500 to 1000 draw track-shuffle null.

| Feature | LORO R2 | Predicted sd (s/lap) |
|---|---|---|
| Four traits x four shares | 0.159 | 0.253 |
| Overall pace x shares (does the field just spread more at some tracks?) | -0.001 | 0.143 |
| Top speed with overall pace regressed out, x full-throttle share | **0.163** (0.172 in % of lap) | 0.210 |
| Raw top speed x full-throttle share | 0.050 | 0.164 |

Null 95th percentile 0.042, p < 0.001. One sd of top-speed residual is worth 0.76 s/lap between the least and the most full-throttle track. Gainers at Monza and Spa: Alpine (+0.19), RB (+0.12); losers: Aston Martin (-0.31), Red Bull (-0.14), McLaren (-0.12).

**Corner traits carry nothing of their own.** Slow, medium and fast-corner scores correlate 0.99 to 1.00 with `overall_pace`; they are overall pace relabelled. The `testing_profile_weights` entries for them are overall-pace weight in disguise.

**Upper bound, not a result.** The profiles blend about 96 sessions including these races, and a team's top speed partly reflects its low-drag setup at the fast tracks themselves. A build must use the trait as known before each race, and track shares from that circuit's earlier races (Sepang has none from 2026), then pass a replay arm.

## 2026-10-03: car traits measured from telemetry; track trait adjustment built, `open`

The profile corner traits were overall pace relabelled, so traits are now measured directly (`src/extractors/car_track_traits.py`), per team relative to the field: top speed and apex speed at each circuit corner by class (slow < 140, medium, fast > 210 km/h) from fastest qualifying laps; time from brake onset to apex into heavy-braking corners; race tyre degradation per lap of tyre age after removing the field's per-lap trend. Track composition from a reference lap: full-throttle, corner-class and braking shares, plus the field's degradation. New circuits without FastF1 corner data (Madrid) find corners from the speed trace (10 of 14 Hungary corners recovered, the misses are flat-out kinks). Seed: 15 races in `data/processed/car_track_traits/2026_car_track_traits.json`.

**Walk-forward sizing** (traits from earlier races only, ridge coefficients fitted on earlier races only, scored on races 5 to 15, 200-draw shuffled-track null):

| Features | R2 | Null 95th | p |
|---|---|---|---|
| All six | 0.113 | 0.048 | 0.015 |
| Top speed | 0.100 | 0.051 | 0.005 |
| Corner classes | 0.016 | 0.031 | 0.135 |
| Braking | 0.008 | 0.024 | 0.25 |
| Tyre deg | 0.005 | 0.010 | 0.135 |

Built as `baseline_predictor.race.track_trait_adjustment` (off): `src/models/track_traits.py` refits the six-feature ridge on races before the target and adds the per-team seconds to measured race pace; no adjustment before 4 prior races or without a track profile. The upcoming track's profile comes from that weekend's latest completed session (warmup stage 0d); the replay uses each race's own qualifying lap, which is geometry, not a result. Race only; qualifying untested.

**Replay result, same day: `unresolvable` on both seeds, kept off.** Against `Z_base_31_s42`: race corr -0.0041 [-0.0065, -0.0018], MAE +0.0177. Against `Z_base_31_s43`: corr +0.0001 [-0.0045, +0.0047], MAE +0.0059. Floor 0.0067. Qualifying `never activated` (race only, by design).

Why the sizing and the replay disagree: the sizing explains 11% of track-specific lap-time deviation (about 0.14 s/lap); finishing order carries DNFs, strategy, safety cars and overtaking that dwarf that shift. The adjustment also only exists from round 5, on coefficients fitted on 4 to 13 races. The pace signal is real and too small to move positions at n=14. Worth one more test where pace dominates the order: qualifying.

**Qualifying version, same day.** Target: each team's best qualifying lap minus the fastest team's, per race (now stored as `quali_gaps` in the traits artifact). Walk-forward sizing on races 5 to 15: all six features R2 0.060 (null 95th 0.028, p 0.005), predicted sd 0.071 s/lap; top speed 0.041 (p < 0.005); corner classes 0.032 (p 0.005), which matter here unlike the race; braking and deg about 0. Built as `baseline_predictor.qualifying.track_trait_adjustment` (off), adding the per-team seconds to `team_strength_seconds_delta` before the qualifying score projection. **Replay: `adopted` as model 3.2.** Against `Z_base_31_s42`: qualifying corr +0.0048 [+0.0013, +0.0084] (21 better / 10 worse / 20 tied), MAE -0.0581 [-0.0985, -0.0213], both `better`. Against `Z_base_31_s43`: corr +0.0035 [+0.0007, +0.0063] (23 / 7 / 21) `better`, MAE -0.0497 `unresolvable` (just inside the 0.054 floor). Race leans slightly negative on both seeds (-0.0027, -0.0014) and resolves on neither; the race starts from the qualifying grid, so watch it. Sprint neutral.

Superseded for the corner classes: the 2026-12-25 entry shows their values were faulty and their gain was noise.

## 2026-10-03: sizing, practice pace: the model under-uses this weekend's practice

Research only. Per team per weekend: best-lap gap to the fastest team in each FP session (sprint weekends have FP1 only). Walk-forward, races 5 to 15, single ridge slope, 300-draw shuffled-weekend null.

| Signal | Race R2 | Qualifying R2 | Null 95th |
|---|---|---|---|
| Team-relative FP change (this FP vs the team's own earlier FPs of the same type; the upgrade idea) | 0.010 (p 0.07) | 0.008 | 0.018 / 0.031 |
| This weekend's FP gap vs the team's prior race pace | 0.151 | 0.283 | 0.013 / 0.018 |

The upgrade detector as designed does not work: practice against practice is too noisy. The second signal is strong, so the question was whether the model already has it. **Incremental test** on the existing baseline replays, FP checkpoints only: correlation between that signal and the model's own team-level position error (positive = team beat the forecast): race +0.30 (seed 42) and +0.32 (seed 43), qualifying +0.20 and +0.20, against a permutation 95th of about 0.115. The model leaves weekend practice pace on the table, the race far more than qualifying. Race team pace is the mean of earlier races; practice only enters through a long-run modifier clipped to +/-0.04 and through the predicted grid. Qualifying blends practice but caps its move at `fp_max_strength_move` / `stored_checkpoint_max_strength_move` 0.18.

Next: (1) a config-only arm raising those caps; (2) a race arm adding a walk-forward weighted practice term to measured race pace at FP checkpoints.

**Cap arm, same day: `never activated`.** `P_fp_cap_040_s42` / `_s43` (both caps 0.18 to 0.40) against new model 3.2 baselines `Z_base_32_s42` / `_s43`: all 51 checkpoints identical on every target and both seeds. The clamp reads both keys on both blend paths, so no session ever moved a team more than 0.18 from its prior in the replay. The cap is not what holds back practice in qualifying; the remaining under-use (+0.20) sits in how practice is weighted or measured. `Z_base_32_*` are the champion baselines from here on.

## 2026-10-03: tyre deg: field slope per compound plus a carried team estimate, `open`

**Why.** Race tyre slopes came per team from practice `compound_characteristics`: 1 to 3 sessions, no fuel or evolution correction, sometimes from another track (Sepang HARD measured at Baku). Live values 0.04 to 0.43 s/lap per lap, so simulated stints lost 3 to 6 s per lap by lap 20, and teams differed by up to about 4.5 s per stint. Observed 2026 race stints (median raw slope over 14 to 15 races, fuel burn included): SOFT +0.017, MEDIUM -0.006, HARD -0.001. Real team-to-team deg spread: sd 0.009 against one-race noise 0.032.

**What.** `baseline_predictor.race.tyre_deg_model: carry_over` (default `practice`): slope per compound = median observed raw stint slope over earlier races + `tire_physics.fuel_burn_gain_s_per_lap` (0.05, about 1.6 kg/lap x 0.03 s/kg), i.e. true wear, because the simulator gives every car the same fuel on a lap so only tyre age separates them. Team delta = a 1-D Kalman filter over earlier races' race-measured deg (true sd 0.009, noise 0.032, drift 0.002 per race). Practice slopes are not used. Sepang now: SOFT 0.067, MEDIUM 0.044, HARD 0.049; teams from Audi -0.010 to Aston Martin +0.017 (0.55 s over a 20-lap stint). No track factor: the Pirelli stress score correlates only 0.4 with measured deg over 15 races. Stint-level realism (net slope about 0) still needs the fuel fix (work plan item 6). Not touched: the per-compound pace modifier from the same practice data.

**Replay, 2026-10-04: `unresolvable`, leans worse, kept off.** Race corr -0.0057 [-0.0152, +0.0050] (17 better / 31 worse) on seed 42, -0.0041 [-0.0131, +0.0074] (20 / 29) on seed 43; MAE +0.039 / +0.016. Qualifying `never activated` (race only). By checkpoint, the same on both seeds: PRE improves (+0.0086, +0.0053) while FP1, FP3 and SQ get worse (FP1 -0.0099 / -0.0060, FP3 -0.0087 / -0.0072, SQ -0.0377 / -0.0178). Reading [Likely, 12 to 14 checkpoints each]: the practice slopes are implausible as tyre wear but are the one path by which this weekend's long runs reach the race model; removing them cuts it. Build the race practice term (work plan item 2) first, then re-run this arm on top.

## 2026-10-04: race practice term, `open`

**Why.** This weekend's practice pace against a team's prior race pace predicts the model's own race errors at FP checkpoints (corr +0.30 / +0.32, 2026-10-03 entry), and the race path barely uses practice. The tyre deg arm showed the practice slopes were the only channel left for it.

**What.** `baseline_predictor.race.practice_pace_adjustment` (off): per team, prior-races mean race pace gap minus its mean best-lap gap in this weekend's practice so far, centred; one slope fitted on earlier races (ridge) turns it into seconds per lap added to measured race pace (`src/models/practice_pace.py`). Practice gaps per session are stored as `fp_gaps` in the traits artifact (seed 15 races) and refreshed in warmup. **Information cutoff:** the replay gave every race prediction a context anchored to the race start, so a time cutoff would have let PRE see all practice. `PredictionContext` now carries `checkpoint_session`; the replay sets it for race predictions and the term keeps only sessions `session_is_available_at_checkpoint` allows (PRE none, FP1 FP1 only, ...). Live stores completed sessions only. A test pins that an FP1 checkpoint never reads FP2 or FP3.

**Walk-forward sizing of the module** (races 5 to 15): FP1 only R2 0.151 (109 rows), FP1+FP2 0.240, FP1 to FP3 0.252 (87 rows). **Replay, 2026-10-04: `unresolvable`, kept off.** Race corr +0.0008 [-0.0030, +0.0042] (MAE -0.018) on seed 42, -0.0017 [-0.0053, +0.0018] (MAE +0.003) on seed 43; qualifying `never activated` (race only). No consistent checkpoint pattern (FP3 +0.004 on 42, -0.013 on 43). Leak check: some PRE race forecasts moved (5 of 33 / 7 of 33), first at round 7; the cause is legitimate propagation, not leakage: `learning_state.json` differs only in `adaptive_calibration/driver_position_error` EMAs learned from earlier checkpoints' race errors, which feed later forecasts.

**Pattern across race-side pace changes.** Race track traits (sizing R2 0.113), carry-over tyre deg (physics fix) and this practice term (R2 0.15 to 0.25) all carry real lap-time signal and none moves finishing order; the qualifying track traits change, on a path with no grid anchor, won. [Likely] the race pipeline damps pace: 42 to 57% of each main-race position is pinned to the predicted grid (`grid_anchor.min` 0.42, `main_max` 0.57; sprint >= 0.85), then gain caps and the movement-floor re-rank. Next: config arms A (anchor halved) and B (anchor halved + practice term + carry-over deg) against `Z_base_32_*`.

## 2026-10-04: grid anchor arms: the anchor earns its keep, pace changes are genuinely small

Against `Z_base_32_*`, seeds 42 / 43. A = `grid_anchor` halved (base 0.14, track_scale 0.18, min 0.21, main_max 0.29; sprint untouched). B = A + `practice_pace_adjustment` + `tyre_deg_model: carry_over`.

| Comparison | Race corr | Race MAE | Verdict |
|---|---|---|---|
| A vs base | -0.0156 [-0.0301, -0.0022] / -0.0191 [-0.0352, -0.0045] | +0.100 / +0.095 | `worse` both seeds |
| B vs A | -0.0006 / +0.0041 | -0.011 / -0.023 | `unresolvable` |
| B vs base | -0.0162 / -0.0150 | +0.089 / +0.072 | `worse` |

The damping hypothesis (2026-10-04 practice entry) is rejected: a lighter anchor costs about 0.017 race correlation, and the pace changes add nothing measurable even with it. The predicted qualifying grid predicts race order better than the simulation's own pace, so race skill comes mostly through the grid. Biggest measured lead left: qualifying's use of practice (qualifying errors correlate +0.20 with the weekend practice signal; the 0.18 cap never binds). Do not retry a lighter anchor alone.

## 2026-10-04: qualifying practice term, `open`

**Why.** Biggest measured lead left: qualifying errors correlate +0.20 with the weekend practice signal, the 0.18 cap never binds, and the anchor arms showed race skill comes mostly through the predicted grid.

**What.** `baseline_predictor.qualifying.practice_pace_adjustment` (off): the practice model from the race term (`src/models/practice_pace.py`, now with `kind`), fitted against each race's team qualifying gaps; per team, prior-races mean qualifying gap minus this weekend's mean practice best-lap gap, one walk-forward slope, added to `team_strength_seconds_delta` before the score projection (same slot as the 3.2 track traits). The qualifying replay context now carries `checkpoint_session` too, so the term only sees practice the checkpoint allows; a test pins FP2 never reading FP3. Walk-forward sizing on qualifying gaps, races 5 to 15: FP1 R2 0.227 (110 rows), FP1+FP2 0.253, FP1 to FP3 0.293 (88 rows). Risk: qualifying already blends practice, so a slope fitted on raw deviations may double-count.

**Replay, 2026-10-04: `worse` on both seeds, kept off.** Qualifying corr -0.0094 [-0.0188, -0.0008] (12 better / 22 worse) on seed 42 and -0.0094 [-0.0186, -0.0010] (11 / 22) on seed 43; MAE +0.099 / +0.106. Race unresolvable (-0.0046 / -0.0070). Worst at FP1 (-0.029 on both seeds), shrinking by FP3 (-0.006 / -0.003): the double count. The slope was fitted on raw qualifying deviations, but qualifying already blends practice, so the term stacks practice on itself, hardest when FP1 is all there is. The +0.20 residual signal is real; using it needs a slope fitted against the model's own residuals (what the existing blend leaves), not raw gaps. Do not retry the raw-fitted version.

## 2026-10-06: car traits v2 (geometric corners, time per class): measures better, predicts worse; shelved

**Why.** v1 finds corners as speed dips, so corners taken flat or nearly flat are invisible (Sepang: zero fast corners; its T5-6, T7-8, T12-13 are aero corners), and it reads one apex sample at about 4 Hz (slow-corner apex: real spread 0, noise 10.6 km/h).

**v2** (`shelved/car-traits-v2`, `src/extractors/car_track_traits_v2.py`): corners from the reference lap's X/Y curvature (radius < 500 m, >= 30 m), classed by minimum speed; straights and braking zones from the same trace; each team's seconds gained per class versus the field median, on fastest qualifying laps, positions as lap fractions. Found Sepang's 11 corners incl. 3 fast (2 flat), Hungary 15 (official map 14).

**Gate 1, measurement: passed.** Real spread vs one-race noise, weight on a team's own data after 1 race: slow 0.07 (v1: 0, pure noise), medium 0.47 (v1 0.28), fast 0.45 (v1 0.27), braking 0.47 (v1 0.31), straight 0.22 (v1 top speed 0.43). **But** v2 class gains correlate 0.85 to 0.98 with overall pace; after removing it, the character left is braking 0.31 s, slow 0.14 s, straight 0.07 s, medium and fast 0.04 s.

**Gate 2, prediction: failed.** Walk-forward on qualifying gaps, races 5 to 15: v1 as adopted R2 0.060; v2 raw -0.005; v2 character -0.038; hybrid (v1 top speed + v2 corner character) 0.036; v1 top speed + deg only 0.042; **v1 without braking 0.064**. v1 stays; v2 not built into the model. Braking is noise (consistent with the Brake-channel check, r -0.09): dropping it from the adopted 3.2 adjustment is work-plan item 7 and needs a replay pair. v2 may pay off with more races or measured from the same weekend's practice at the same track.

## 2026-10-07: qualifying track traits without braking: neutral

Arm `Q_traits_no_braking_s42` / `_s43`: `baseline_predictor.qualifying.track_trait_features` without `braking`, against `Z_base_32_*`.

| Seed | Quali corr | Quali MAE | Tied checkpoints | Race corr |
|---|---|---|---|---|
| 42 | -0.0000 | -0.001 | 38 / 51 | -0.0020 |
| 43 | -0.0004 | +0.009 | 33 / 51 | +0.0025 |

`unresolvable` everywhere, no consistent direction: the fitted ridge already gave braking almost no weight. Braking is measured from FastF1's Brake channel, shown unreliable (practice vs qualifying braking share r -0.09). **Adopted as model 3.3 on correctness** (Tomasz, 2026-10-07): neutral, and it removes an input from a channel shown to be noise.

## 2026-10-08: ML challenger on all pace data: does not beat the live model; shelved as a probe

`src/models/ml_challenger.py`, `scripts/probe_ml_challenger.py`, report `data/model_diagnostics/2026/ml_challenger_probe.md`. One row per driver per race at the last checkpoint before qualifying: practice pace, corners, top speed, deg and teammate split (the team comparison tab data), recent results, DNF rate, measured race pace and quali gap, traits x track, track. Ridge and gradient boosting refitted before every race on earlier races only. Rounds 5 to 14, replay roots `Z_base_32_s42` / `_s43`.

| Target | Live model corr / MAE | Best challenger | Corr / MAE |
|---|---|---|---|
| Qualifying | 0.930 / 1.76 | Ridge, 7 simple features (incl. live forecast) | 0.935 / 1.64 |
| Race | 0.721 / 3.07 | 50/50 blend live + ridge | 0.725 / 3.04 |

Qualifying ridge MAE change -0.17 / -0.14 per race, CI crosses zero on both seeds (6 better, 4 worse): `unresolvable`. Race: every pure ML variant is worse (simple ridge +0.45 MAE, CI above zero); gradient boosting is worst everywhere (308 rows is too few). The blend is within noise.

**Superseded 2026-10-31:** the live model's numbers here came from a replay that leaked each race's result into its own practice checkpoints; the ML models never read that state. Rerun on the leak-free replay: entry "ML challengers on the leak-free replay".

Feature importance (pace-only ridge, group permutation): qualifying practice share falls from 56% (Canada) to 34% (Spain) while recent results rise from 26% to 47%; race follows the same pattern (practice 45% to 35%, results 36% to 49%). Practice pace and practice car traits are collinear, so their split between groups is not meaningful. Car traits x track and track features stay near 0%.

## 2026-10-10: the report's qualifying stabilizer was never live; on the replay it is `noise`, leaning worse

**What was wrong.** `scripts/generate_evaluation_report.py` re-ranked the saved qualifying forecasts (40% model rank, 60% previous-race actual rank, plus conformal interval widening), called the result "production" and gated on it. Nothing on the live path runs that rule. It dates from the v2.3 shadow challengers (`5cedae02`, 2026-06-16, weights set on 7 weekends).

**Fixed.** The report and the gate now score the forecasts as served; the stabilizer is a labelled candidate beside them. Published record, 16 weekends, latest checkpoint per target, every model version as it was live:

| Qualifying | Served | With stabilizer |
|---|---|---|
| MAE | 2.90 | 2.64 |
| MAE gain vs naive (previous race order) | -0.18 | +0.09 |
| p5/p95 coverage (target 87 to 93%) | 75.5% | 88.6% |

The gate fails on the served numbers (was a pass at 95/100): qualifying does not beat naive, coverage is outside the band.

**Does the current model have the same problem?** `scripts/probe_qualifying_stabilizer.py` on `Z_base_32_s42` / `_s43`, last checkpoint before qualifying, previous race's actual only. MAE change against the live forecast per race (positive = worse), 95% interval from resampling races:

| Rounds | Model | Corr | MAE | vs live, seed 42 | vs live, seed 43 |
|---|---|---|---|---|---|
| 2 to 14 | Live | 0.903 | 2.02 / 1.99 | | |
| 2 to 14 | Naive | 0.835 | 2.59 | +0.564 [+0.139, +0.993], 2 better / 11 worse | +0.599 [+0.168, +1.025], 2 / 10 |
| 2 to 14 | Stabilizer | 0.873 / 0.875 | 2.32 | +0.294 [-0.022, +0.610], 4 / 8 | +0.328 [+0.027, +0.635], 4 / 9 |
| 5 to 14 | Live | 0.931 / 0.929 | 1.77 / 1.76 | | |
| 5 to 14 | Naive | 0.856 | 2.45 | +0.679 [+0.119, +1.188], 2 / 8 | +0.687 [+0.115, +1.209], 2 / 7 |
| 5 to 14 | Stabilizer | 0.900 / 0.899 | 2.10 / 2.12 | +0.336 [-0.084, +0.726], 4 / 6 | +0.363 [-0.039, +0.745], 4 / 6 |

**Reading.** The current model beats naive by 0.56 to 0.69 places on both seeds, interval clear of zero. The stabilizer costs about 0.3 places; three of four intervals cross zero, so `noise`, leaning worse. Its gain on the published record came from older model versions that were worse than naive, not from the rule. Not built into the model. Do not retry at these weights.

**Limits.** Baseline is 3.2 (3.3 measured neutral against it). The replay ends at round 14; the published record has 16 weekends. A driver with no previous result keeps the model's place in both the naive and the stabilized order. The interval widening half was not replayed: qualifying p5/p95 already over-covers on the replay (95.3%).

## 2026-10-10: adaptive learning never persisted in production; the replay had it all season

**Found** while explaining why qualifying p5/p95 covers 75.5% on published forecasts and 95.3% on the replay.

`SystematicLearningSystem` (per-driver position errors, teammate gaps, interval residuals) read and wrote one local file, `data/learning_state.json`. Nothing synced it to the database. The replay keeps that file in its root, so it learns every round. Production has no shared disk.

| Evidence | Replay (`m1s42_r14`) | Production |
|---|---|---|
| Qualifying interval residuals in the state | 696 | 0 (`2026::learning_state`, last updated 2026-05-30) |
| Learned interval radius | 5.0 places | none applied |
| Tightest band at FP3, per race | +/-5 to +/-6 | +/-0 to +/-2 |
| Mean p5/p95 width, main qualifying | 9.40 | 6.80 |

Not a checkpoint or version effect: published bands are narrower at every checkpoint, and the 2026-10-03 Sepang forecasts are still 6.3 wide against 8.7 on the replay.

**Consequence for this ledger.** Every replay verdict was measured with this learning on, while the site ran without it. The size of the effect on finishing order is `open`: no arm has been run with learning off.

**Fixed.** The state now loads from and saves to `ArtifactStore` (`learning_state::learning_state`) in database modes. File mode is unchanged, so replay roots behave as before. `scripts/rebuild_learning_state.py` rebuilds the state from saved forecasts and actuals; a dry run on the published record learns from 54 of 72 forecasts (11 retrospective and 7 without actuals are skipped) and gives a qualifying radius of 6.0, the cap. Production gets the state when the fix is deployed and the script is run with `--apply`. Not applied yet.

**Is the radius itself wrong?** No. Walk-forward on the published bands (15 scored weekends, 1074 intervals, radius from earlier weekends only):

| Rule | Coverage | Mean width |
|---|---|---|
| Raw simulation band (what the site served) | 75.9% | 6.97 |
| Current rule: floor at median +/- radius | 90.3% | 10.34 |
| Widen both ends by a conformal margin | 92.3% | 11.52 |

The current rule lands on the 90% target there. On the replay it reads 95.3% because positions are whole places: +/-4 covers 87% of replay residuals and +/-5 covers 93%, so no radius gives 90%, and the simulated band adds about 2 points on top. Not retuned. p5/p95 is not shown on the dashboard (it shows "Likely range"), so a tighter rule would change the evaluation only.

## 2026-10-11: Singapore review fixes, built and not yet replayed

Five findings from the Singapore sprint weekend review, plus one replay leak. Code and tests are in; the replay arms wait for the Singapore race result. Nothing here is live.

**A. A finished sprint with no published result blocked the whole checkpoint: fixed.** Render cron log, 2026-10-10 15:10 UTC: `Invalid FastF1 competitive results for Singapore Grand Prix Sprint: position must be between 1 and 22, got None`, then `Warmup weather precompute failed` for all three weather scenarios, every hour until the official feed published. The Q checkpoint was saved at 2026-10-11 00:04 UTC, 10.5 hours after qualifying; no Sprint checkpoint was ever saved. Sprint and race positions only exist once the official results feed publishes. Rebuilding them from timing data is not an option: against official results the timing order differs for 5 of 22 at the Singapore sprint, 6 of 22 at Azerbaijan and 12 of 22 at Monaco. Now a finished race-style session without a result shows as pending (marked ACTUAL, so it is never saved or scored as a forecast) and the rest of the chain runs. A stored payload with a pending section is recomputed on the next run. A missing qualifying result still stops the chain, because a later forecast needs it as its grid.

The live cron runs hourly at minute 5, Friday to Sunday UTC (`5 * * * 5,6,0`), not every 5 minutes as `render.yaml` and the docs said.

**Replay leak, pit-lane starters: fixed, `never activated` in 2026.** Two or more pit-lane starters were ordered by the race's own finishing order. They are now ordered by driver code. FastF1 records no pit-lane start (grid slot 0) in any of the 16 completed 2026 races, so no baseline or verdict is affected.

**B. Learning-off switch: built, `open`.** `learning.apply_adaptive_calibration` (default true). Off makes forecasts ignore the learned driver, teammate and interval state, which is what production ran before the state was persisted. Arm `L0_learning_off` against the round 17 baselines sizes how much the learning moves the order and is the right comparison for forecasts served before the state went live.

**C. Sprint qualifying result into the main qualifying forecast: built, `open`.** Mechanism: sprint qualifying already reaches the forecast, but only as a team-level pace profile capped at 25% blend weight, the cap fitted on practice sessions; the driver order is not used. Sizing on `Z_base_32_*`, 5 sprint weekends, main qualifying forecast at the SQ checkpoint blended with the actual sprint qualifying order:

| Weight on the sprint qualifying order | 0 | 0.3 | 0.5 | 0.7 | 0.9 | 1.0 |
|---|---|---|---|---|---|---|
| Qualifying MAE, seed 42 | 2.52 | 2.21 | 2.01 | 1.77 | 1.72 | 1.74 |
| Qualifying MAE, seed 43 | 2.49 | 2.21 | 2.01 | 1.76 | 1.74 | 1.74 |

Walk-forward (weight chosen on earlier sprint weekends, weekends 2 to 5): 1.92 against 2.38 on seed 42, 1.97 against 2.36 on seed 43; three weekends better, one tied or 0.09 worse. In-sample for the curve, n=5, China carries much of it. Built as `baseline_predictor.qualifying.sprint_quali_result_blend_weight` (0 is off): each simulated main qualifying order is re-ranked toward the actual sprint qualifying order, so the median and the band stay consistent. Only the main qualifying forecast at the SQ or Sprint checkpoint reads it; a driver with no sprint qualifying place keeps the simulated one. Arm `C_sq_result_blend_07` at 0.7, the lowest weight on the flat part of the curve. Not a rerun of the 2026-10-10 stabilizer (previous race) or the 2026-10-04 practice term.

**Work list item 3, sprint distance scaling: built, `open`.** `baseline_predictor.race.sprint_distance_scaling` (off): retirement and safety car odds scaled by sprint laps over Grand Prix laps. Lap 1 incidents are not scaled. Arm `S_sprint_scaling`.

**D. Race and sprint bands never got the learned widening: cause fixed, widening built behind a switch, `open`.** The learner reads the saved top-level race rows, and the logger wrote them without `p5`, `p95` and `median_position`, so no race interval residual was ever recorded (0 samples in every replay state and in the 2026-10-10 rebuild). The rows now carry the band, and sprints keep their own history and radius. Walk-forward on the raw bands of `Z_base_32_s42`, radius from earlier weekends only:

| Target | Rule | Coverage | Mean width | At the SQ checkpoint |
|---|---|---|---|---|
| Sprint race (5 weekends, 264 intervals) | Raw band | 75.8% | 6.89 | 48% |
| Sprint race | Learned radius, sprint history | 90.5% | 9.44 | 88% |
| Sprint race | Learned radius, pooled with races | 93.6% | 10.45 | 92% |
| Grand Prix race (14 weekends, 1023 intervals) | Raw band | 80.4% | 9.76 | |
| Grand Prix race | Learned radius | 86.4% | 11.00 | |

Sprint bands land inside the 85 to 95% target with their own history. Grand Prix bands stay short of 90% because the radius cap of 6 binds. `learning.race_interval_widening` (off) turns the widening on; it changes bands only, never the order. No replay arm: recording is unconditional, so the round 17 baseline gives the residuals and the same walk-forward can be rerun on it. Limit: 5 sprint weekends, 4 scored.

**E. Logged PRE forecast never refreshed: fixed.** A PRE forecast is logged once, possibly weeks ahead (Singapore PRE: 2026-09-13, model 3.0). It is now replaced when its model version differs from the current one or another race has finished since, and only until the weekend's first session starts. Later checkpoints are never replaced. The dashboard's own PRE payload is keyed by the artifact hash and was already refreshed after each race.

**Round 17 runs.** Baseline `Z_base_33_r17_s42/_s43`, then three arms per seed. The replay folder is gitignored, so each arm config is rebuilt by copying `config/default.yaml` and changing one line:

| Arm | Line changed |
|---|---|
| `L0_learning_off` | `learning.apply_adaptive_calibration: false` |
| `C_sq_result_blend_07` | `baseline_predictor.qualifying.sprint_quali_result_blend_weight: 0.7` |
| `S_sprint_scaling` | `baseline_predictor.race.sprint_distance_scaling: true` |

Per run: `F1_CONFIG=<arm yaml>` (unset for the baseline), then `uv run python scripts/replay_historical_checkpoints.py --year 2026 --through-round 17 --seed <42 or 43> --overwrite --output-root data/historical_replay_arms/<arm>_s<seed>`. Compare with `scripts/compare_replay_arms.py --baseline ... --candidate ... --seed-floor <baseline s42> <baseline s43>`. The baseline pair becomes the champion baseline and the seed floor from here on.

**Status 2026-10-11, 21:00 UTC: B measured, C and item 3 not finished, D switch bug found and fixed.** The first round 17 runs were stopped part way: baseline and `L0_learning_off` finished on both seeds, `C_sq_result_blend_07` and `S_sprint_scaling` did not. Those outputs are on one machine only, so all four runs are to be redone before any verdict below is final.

B, learning off against `Z_base_33_r17_*` (17 rounds, 62 paired checkpoints, seed floor from the baseline pair):

| Target | Metric | Seed 42 | Seed 43 | Result |
|---|---|---|---|---|
| Main qualifying | MAE | 2.39 to 2.60 (+0.20) | 2.39 to 2.61 (+0.22) | worse |
| Main qualifying | Correlation | 0.857 to 0.838 | 0.857 to 0.836 | worse |
| Grand Prix race | MAE | 3.62 to 3.89 (+0.27) | 3.59 to 3.93 (+0.34) | worse |
| Grand Prix race | Correlation | 0.667 to 0.628 | 0.672 to 0.621 | worse |
| Sprint race | MAE | +0.02 | +0.06 | below the seed floor |

The site ran without the learned state all season, so its qualifying and race forecasts were about 0.2 to 0.3 places worse than the replay baseline. Verdict stays `open` until the rerun confirms it.

D switch bug. `learning.race_interval_widening: false` did nothing in those runs. The check sat in the race mixin's `_get_learned_interval_radius`, and `Baseline2026Predictor` resolves the qualifying mixin's method of the same name. So the first `Z_base_33_r17_*` pair has race and sprint widening on. Bands only: the order, MAE and correlation are unaffected, so the B table stands. Fixed in the method the predictor uses, with a test on the predictor class. It gives a direct replay read of D, walk-forward by construction:

| Target | `Z_base_32_s42`, no widening, 14 rounds | First `Z_base_33_r17`, widening on, seeds 42 and 43 |
|---|---|---|
| Sprint race coverage, mean width | 79.8%, 6.7 | 89.6% and 89.9%, 10.1 and 10.3 |
| Grand Prix race coverage, mean width | 83.1%, 9.7 | 88.5% and 88.3%, 11.3 |

Both are inside the 85 to 95% target. D stays `open`, switch off. To close it, run a fourth arm with `learning.race_interval_widening: true` against the rebuilt baseline.

**Update 2026-10-11, 21:05 UTC: C measured once.** `C_sq_result_blend_07` finished on both seeds against the first `Z_base_33_r17_*` pair (62 paired checkpoints, 6 of them change):

| Main qualifying | Seed 42 | Seed 43 | Result |
|---|---|---|---|
| MAE | 2.393 to 2.331 (-0.062) | 2.391 to 2.333 (-0.058) | better |
| Correlation | 0.857 to 0.861 | 0.857 to 0.861 | better |
| SQ checkpoint correlation, weekends better | 5 of 6 | 5 of 6 | Singapore worse by 0.02 |

Grand Prix race: below the seed floor. Sprint race: identical, as designed. Verdict stays `open` until the rerun confirms it. `S_sprint_scaling` did not finish. All replay outputs from this date stay on one machine, so the next machine reruns the baseline and all arms.

## 2026-10-16: sprint distance scaling: `unresolvable`; round 17 outputs reused

**Sprint distance scaling (work list item 3).** `S_sprint_scaling` finished on both seeds against the first `Z_base_33_r17_*` pair, seed floor from that pair:

| Target | Metric | Seed 42 | Seed 43 | Result |
|---|---|---|---|---|
| Sprint race (18 checkpoints) | MAE | 2.914 to 2.883 (7/3/8) | 2.879 to 2.868 (5/4/9) | below the seed floor |
| Sprint race | Correlation | 0.7917 to 0.7914 | 0.7923 to 0.7922 | below the seed floor |
| Grand Prix race (62 checkpoints) | MAE | +0.003 | +0.007 | below the seed floor |

Verdict `unresolvable`: the switch stays off. Grand Prix rows move slightly although the switch only touches sprints; cause not checked, below the floor either way.

**The rerun the 2026-10-11 entry asked for is not needed for B and C.** The outputs were on one machine, and that machine still has them. The widening bug changed bands only, so the order metrics behind B and C stand. B stays measured worse with learning off (the default is on); C stays measured better at 0.7 and off until adopted. D still needs a rebuilt baseline with widening off plus a widening-on arm, both seeds.

**Superseded 2026-10-31:** B was measured on a replay that leaked each race's result into its own practice checkpoints through this learning. On the clean replay, learning off leans better (entry "learning off, gain caps off and racecraft shift off on clean 3.5").

## 2026-10-18: sprint qualifying blend (C): per-weekend table and leak test, verdict for Tomasz

**Sprint qualifying result blend at 0.7 (Singapore item C).** Same outputs as the 2026-10-11 C entry: `C_sq_result_blend_07_s42` / `_s43` against `Z_base_33_r17_s42` / `_s43` (model 3.3, round 17, Windows laptop `data/historical_replay_arms/`). Of 142 snapshot files per seed, 12 change, all at the SQ checkpoint (main qualifying and Grand Prix race); no PRE, FP or other checkpoint moves.

Main qualifying at the SQ checkpoint, MAE:

| Weekend | Seed 42 | Seed 43 |
|---|---|---|
| China | 3.091 to 1.273 | 3.000 to 1.364 |
| Miami | 3.636 to 3.000 | 3.455 to 3.000 |
| Canada | 2.000 to 1.636 | 2.000 to 1.636 |
| Britain | 2.273 to 1.455 | 2.273 to 1.455 |
| Netherlands | 1.619 to 1.238 | 1.714 to 1.238 |
| Singapore | 2.455 to 2.636 | 2.545 to 2.727 |
| Mean, n=6 | 2.512 to 1.873 | 2.498 to 1.903 |

Better on 5 of 6 weekends on both seeds; Singapore worse by about 0.18 places. Grand Prix race at the SQ checkpoint, the knock-on through the predicted grid: MAE 4.266 to 4.162 and 4.221 to 4.056, correlation 0.602 to 0.577 and 0.600 to 0.592, split 3 better and 3 worse per seed. Below the seed floor, leaning worse on correlation.

Leak test: `tests/test_forecast_information_cutoff.py` pins that the replay reads no SQ classification at PRE or FP1 and that only the main qualifying forecast at the SQ checkpoint receives it; `tests/test_sprint_qualifying_result_blend.py` pins the blend's own checkpoint guard.

Verdict stays `open`: the adoption rule is met for qualifying (better on both seeds, every non-sprint checkpoint tied), the race side is below the floor. Adopting is Tomasz's call; it bumps the model version in three places.

## 2026-10-18: sprint qualifying blend adopted as model 3.4

`baseline_predictor.qualifying.sprint_quali_result_blend_weight: 0.7`, on the evidence in the entry above (`C_sq_result_blend_07` against `Z_base_33_r17_*`). Verdict `adopted`, decided by Tomasz. Version 3.3 to 3.4 in `config/default.yaml`, `src/utils/model_version.py` and `src/utils/config_schema.py`. New champion baseline for later arms: rebuild `Z_base_34_r17_*` before measuring anything that touches sprint weekends.

## 2026-10-18: naive previous-event challenger on the round 17 replay: champion clearly better

Challenger slot (`src/models/challengers.py`), challenger `previous_event_order`: the previous event's actual order for the same target. Run over the saved forecasts of `Z_base_33_r17_s42` (model 3.3), scored with `compare_replay_arms.py` against that root, seed floor from `Z_base_33_r17_s42` / `_s43`. 58 of 62 checkpoints paired (the first event has no previous result).

| Target | Metric | Champion | Naive | Result |
|---|---|---|---|---|
| Main qualifying | MAE | 2.264 | 2.911 | champion better, 43 of 58 checkpoints |
| Main qualifying | Correlation | 0.879 | 0.790 | champion better, 49 of 58 |
| Grand Prix race | Correlation | 0.684 | 0.436 | champion better, 55 of 58 |

The production gate's "qualifying does not beat naive" comes from the served record (older models, learning off), not from today's model. The naive challenger now runs on every saved forecast, so the replay has the naive baseline it lacked (work list item 13).

## 2026-10-18: qualifying ridge challenger on the round 17 replay: `unresolvable`, leaning better

Challenger `qualifying_ridge` (`src/models/challenger_ridge.py`): the 2026-10-08 probe's seven-feature ridge (champion position, driver and team qualifying form over 3 races, teammate gap, measured team qualifying gap, practice team gap and driver delta), refitted at every checkpoint on earlier events' last pre-qualifying forecasts; practice only from sessions up to the checkpoint; needs 4 earlier events. Run over the saved forecasts of `Z_base_33_r17_s42` / `_s43` (model 3.3), seed floor from that pair, main qualifying, 48 paired checkpoints:

| Metric | Seed 42 | Seed 43 |
|---|---|---|
| Correlation | 0.8920 to 0.8944 (26/22) | 0.8916 to 0.8940 (27/21) |
| MAE | 2.140 to 2.086 (24/20/4) | 2.147 to 2.094 (27/19/2) |

Verdict `unresolvable`: below the seed floor, same as the probe. It now runs on every saved forecast as a challenger; it is not served.

## 2026-10-18: sizing a car x track x driver qualifying model: car pace dominates, track fit and driver are real but small

`scripts/probe_car_track_driver.py`, 2026 only, walk-forward from race 5 (13 races scored), team qualifying gaps from the production `car_track_traits` artifact (17 races), driver laps from FastF1 qualifying (280 driver rows). Nulls: each race given another race's track profile (track fit); the sign of each earlier teammate gap flipped per team and race (driver). 100 draws each.

| Part | Size | Walk-forward R2 | Null 95th pct | p |
|---|---|---|---|---|
| Car pace: team's mean gap so far | team gap sd 1.22 s | 0.850 | | |
| Car x track: traits-by-track fit on what car pace leaves | residual sd 0.47 s | 0.068 | 0.049 | 0.02 |
| Driver: earlier gap to teammate, shrunk by 2 pseudo-races | sd 0.34% of pole | 0.079 (corr 0.28) | 0.055 | <0.01 |

Car pace by recency: season mean 0.850, half-life 2 races 0.848, last 3 races 0.834. No measurable upgrade drift in qualifying gaps.

Reading: the season-mean car pace explains 85% of team gaps. Track fit is real and worth about 0.12 s a lap (the 6.8% of a 0.47 s residual); the champion already carries it as `track_trait_adjustment` since 3.2. Driver form is real but noisy and needs strong shrinkage. About 14% of team-gap variance and most of the teammate gap stays unexplained by anything before the weekend; this weekend's practice is the remaining signal (ML probe 2026-10-08: practice was 34 to 56% of feature weight). A seconds-based challenger should be built on car pace plus this weekend's practice, with track fit and driver as shrunk terms. No model change; verdict `open` for the challenger.

## 2026-10-18: lap-time qualifying challenger: `noise` overall, better at PRE and SQ, worse at FP2 and FP3

Challenger `qualifying_laptime` (`src/models/challenger_laptime.py`), built on the sizing entry above. Predicted gap to pole in seconds = team part (season-mean car pace, the champion's traits-by-track fit, this weekend's practice gap) + driver part (shrunk earlier teammate gap from OpenF1 qualifying laps, practice driver delta). Weights fitted on earlier events only, ridge-shrunk toward car pace 1 and everything else 0. It does not see the champion's forecast. Learned at Singapore FP1 (seed 42): car pace 0.82, track fit 0.05, practice gap 0.23; driver history 0.95, practice delta 0.25.

Run over the saved forecasts of `Z_base_33_r17_s42` / `_s43`, main qualifying, 48 paired checkpoints, seed floor from that pair:

| Checkpoint | n | MAE seed 42 | MAE seed 43 | Better, s42 / s43 |
|---|---|---|---|---|
| PRE | 13 | 2.501 to 2.288 | 2.537 to 2.295 | 7 / 8 of 13 |
| FP1 | 13 | 2.137 to 2.162 | 2.116 to 2.154 | 5 / 6 of 13 |
| FP2 | 9 | 1.949 to 2.204 | 1.939 to 2.214 | 2 / 2 of 9 |
| FP3 | 9 | 1.839 to 2.234 | 1.839 to 2.234 | 2 / 2 of 9 |
| SQ | 4 | 2.087 to 1.881 | 2.133 to 1.881 | 3 / 3 of 4 |
| All | 48 | 2.140 to 2.194, corr 0.892 to 0.887 | 2.147 to 2.196, corr 0.892 to 0.887 | `noise` |

Reading: without practice, the seconds model orders the field better than the champion (PRE correlation 0.859 to 0.881 on both seeds). Once practice arrives the champion pulls ahead: its practice blend uses this weekend's data better than a single practice-gap term. Tried and rejected: training the practice weight only on the sessions the checkpoint can see (correlation 0.885, worse). Runs as a challenger; nothing served changes.

## 2026-10-18: lap-time challenger with a richer practice term: worse, not kept

Tried on `qualifying_laptime`: five team practice features (short-run, long-run, slow and fast corner gaps, top speed) and two driver deltas, each with its own weight at FP1, FP2, FP3 and SQ, trained on every earlier event at every practice level. Seed 42, same protocol as the entry above: correlation 0.892 to 0.884 (v1 0.887), MAE 2.140 to 2.230 (v1 2.194); FP2 and FP3 worse than v1 (MAE 2.25 and 2.24). Learned weights stay small: short-run gap 0.14 at FP1, 0.15 at FP2, 0.18 at FP3; long-run 0.07 to 0.14; car pace 0.88.

Reading: the snapshot practice gaps add little beyond car pace, while the champion gains 0.66 places of MAE from PRE to FP3 (2.50 to 1.84). Its practice signal is not in these team-level snapshot features. Do not retry richer snapshot features; find what the champion's practice path reads first. v1 stays live.

**Where the champion's practice gain comes from (same day).** Split of main qualifying on `Z_base_33_r17_s42`, champion vs `qualifying_laptime` v1, same checkpoints:

| Checkpoint | n | Team-rank MAE, champion / A | Teammate order right, champion / A |
|---|---|---|---|
| PRE | 13 | 0.88 / 0.87 | 54% / 53% |
| FP1 | 13 | 0.74 / 0.76 | 60% / 56% |
| FP2 | 9 | 0.81 / 0.87 | 71% / 59% |
| FP3 | 9 | 0.71 / 0.89 | 66% / 61% |

A's team order does not improve with practice; the champion's does, and it also orders teammates better. Giving A the champion's own short-run composite (`testing_characteristics_profiles.short_run`, weights 0.55/0.20/0.15/0.10) as its practice term was worse too (corr 0.882). In the replay each practice session is written into the season car characteristics (`update_from_testing_sessions`, new weight 0.25), and the checkpoint predictor reads that updated state plus the weekend's stored profiles through its confidence-weighted blend. The champion's practice signal is that whole updated state, not one snapshot feature; a structural challenger needs it as an input (stacking) or has to rebuild that path.

## 2026-10-18: lap-time challenger stacked on the champion's order: `noise`, still behind after practice

Challenger `qualifying_laptime_stacked` (`src/models/challenger_laptime_stacked.py`, registered, not enabled): the lap-time model plus the champion's checkpoint order (team mean position, teammate gap), each with a weight per checkpoint, trained on every earlier event's saved checkpoints. Main qualifying, `Z_base_33_r17_s42`, 48 checkpoints:

| Variant | Corr | MAE | FP2 MAE | FP3 MAE | SQ MAE |
|---|---|---|---|---|---|
| Champion | 0.8920 | 2.140 | 1.949 | 1.839 | 2.087 |
| Lap-time, live | 0.887 | 2.194 | 2.204 | 2.234 | 1.881 |
| Stacked, gaps in seconds | 0.8887 | 2.161 | 2.111 | 2.122 | 1.790 |
| Stacked, gaps scaled by each race's spread | 0.8895 | 2.155 | 2.101 | 2.091 | 1.789 |
| Stacked, team ranks | 0.8835 | 2.201 | 2.203 | 2.162 | 1.926 |

In seconds the champion inputs got about 0 weight (team 0.003): least squares on gaps is dominated by front-to-back distance, while the champion's edge is ordering close teams. Scaling each race by its spread helps a little; ranks lose the gap information and are worse. Every variant is within about 0.005 correlation of the others and below the seed floor, so tuning shrink strengths on these 13 races would fit noise. The kept version scales by spread. Next lever: more seasons for the car x track part (2023 to 2025 qualifying from OpenF1; the local FastF1 cache holds race results only for 2022 to 2024), trained on history and validated on 2026 only.

## 2026-10-25: replay track fit read the target race's own degradation; fixed, not measured

In the replay the track fit took the target's profile from the finished season file, so its `deg_severity` came from that race's own result. Live has only the median of earlier races before the race. The 2026-10-03 entry calls the replay profile "geometry, not a result"; geometry yes, degradation no. The qualifying track fit (on since model 3.2) uses `deg`, so every replay root since 3.2, `Z_base_33_r17_*` included, holds the leak, and so did the +0.0048 / +0.0035 correlation that adopted it. Fix: the replay uses the earlier races' median, as live does (`src/models/track_traits.py`). Same change, live only: the upcoming track's profile now moves to the weekend's latest dry session each warmup instead of keeping the first one measured (plan item 8). Verdict `open` until `Z_base_34_r17_*` is rebuilt on this code and compared with `Z_base_33_r17_*`; if the track fit's gain goes, retest it without `deg`.

## 2026-10-26: served vs replay at Singapore: `gap`, the replay had no qualifying track fit

Singapore item B, steps 2 and 3. A check, not a model change.

Served: production `prediction` artifacts, model 3.3, code `ad6f0b65` (cron live 2026-10-06 to 10-16), no learned state. Replay: `L0_learning_off_s42/_s43` (learning off, as production ran) on code `a036886c`. Metric: mean absolute rank difference over 22 drivers. Seed floor: the same metric between the two L0 seeds. MAE here is plain, all 22 drivers.

| Checkpoint | Target | Served vs L0, s42 / s43 | Seed floor | MAE served | MAE L0, s42 / s43 |
|---|---|---|---|---|---|
| FP1 | Main qualifying | 1.00 / 1.27 | 0.55 | 2.36 | 2.36 / 2.36 |
| FP1 | Sprint qualifying | 1.36 / 1.36 | 0.18 | 2.09 | 2.27 / 2.18 |
| FP1 | Sprint race | 1.18 / 1.18 | 0.73 | 4.45 | 5.09 / 4.91 |
| FP1 | Grand Prix race | 0.55 / 0.55 | 0.00 | 2.91 | 2.82 / 2.82 |
| SQ | Main qualifying | 1.18 / 1.27 | 0.36 | 2.73 | 2.45 / 2.55 |
| SQ | Sprint race | 0.00 / 0.00 | 0.00 | 4.91 | 4.91 / 4.91 |
| SQ | Grand Prix race | 0.73 / 0.82 | 0.64 | 3.00 | 2.91 / 3.18 |

**First differing input: the qualifying track fit.** The gap is team level: both Aston Martins sit 4 to 6 places higher in the served order, both Alpines 2 to 4 lower. Served applied the Singapore fit from production `car_track_traits` v2 (2026-10-09 10:02 UTC, with the weekend's track profile): Aston Martin +0.383 s/lap, Alpine -0.263, the other nine teams within 0.07. The replay forces file mode and reads the committed `data/processed/car_track_traits/2026_car_track_traits.json`, last updated 2026-10-03 with 15 races and no profiles, so rounds 16 and 17 (Bahrain, Singapore) got no track fit. Ranked without those two teams, served vs L0 falls to 0.33 to 0.56 against a floor of 0.22 to 0.33. The practice snapshots match field for field (FP1 1,087, SQ 948), and the qualifying code between the two commits differs only behind switches that were off.

No leak into the replay: it lacked an input live had. Which side scored better is mixed and one weekend, so no verdict on the fit.

**Step 3, Italy and Spain, lead only.** Served there is model 3.0, so code differs. Qualifying served vs L0 is 1.05 to 1.29 against a floor of 0.00 to 0.45 at all six FP checkpoints. Italy: served qualifying MAE 2.82 to 3.09 against L0 2.14 to 2.52. Spain: served 1.91 to 2.36 against 2.33 to 2.67. The own-race degradation leak (2026-10-25) moves the Italy and Spain fit by 0.004 and 0.009 s/lap at most, too small to matter. The 3.0 to 3.3 changes stay the lead.

**Consequence.** The committed traits file at HEAD is still the 2026-10-03 copy. `Z_base_34_r17_*` rebuilt on it would again run rounds 16 and 17 without the track fit live has every weekend. Adopt no qualifying verdict from a replay until the replay reads the traits live saw, then rerun this diff.

**Update 2026-10-26: replay traits built walk-forward, not replayed yet.** The replay now starts from empty traits and refreshes them before every checkpoint, as the live warmup does: the completed races, plus this weekend's track profile and practice gaps from the sessions run by the checkpoint. Check at Singapore FP1, traits rebuilt from FastF1 for the 16 earlier races: the track fit matches production v2 for all 11 teams to 0.001 s/lap (Aston Martin +0.383, Alpine -0.263). PRE has no fit, as live. At SQ the profile moves to the SQ session (plan item 8), so the fit shrinks (Aston Martin +0.335, Alpine -0.226). Cost: about 10 s per newly completed race and 10 to 40 s per checkpoint. Every root before `Z_base_34_r17_*` predates this.

## 2026-10-26: walk-forward car track traits and the own-race deg fix: `unresolvable`; `Z_base_34_r17_*` is the champion baseline

The replay now measures car track traits walk-forward, as live does (`26cee190`), and gives the target the earlier races' median deg (`265b3620`). Both fix the replay, so they stay whatever the score.

Roots: `Z_base_34_r17_s42` / `_s43`, model 3.4, code `26cee190`, round 17, Windows laptop, about 90 min per seed. 62 paired checkpoints (sprint race 18). Seed floor from that pair.

Traits alone, against `C_sq_result_blend_07_*` (the 3.4 settings on the old traits):

| Target | Metric | s42 delta, better/worse/tied | s43 delta, better/worse/tied | Floor delta |
|---|---|---|---|---|
| Main qualifying | Correlation | -0.0003, 19/17/26 | +0.0003, 19/22/21 | -0.0003 |
| Main qualifying | MAE | +0.0078, 10/13/39 | -0.0014, 12/13/37 | -0.0074 |
| Grand Prix race | Correlation | +0.0019, 28/24/10 | -0.0059, 18/30/14 | -0.0013 |
| Grand Prix race | MAE | -0.0088, 22/20/20 | +0.0237, 15/25/22 | -0.0045 |
| Sprint race | Correlation | +0.0025, 3/2/13 | +0.0013, 4/3/11 | -0.0008 |

Every cell is `unresolvable` except Grand Prix correlation on s43: `worse`, CI -0.0113 to -0.0013. On s42 it goes the other way. The code between the C roots and `26cee190` also differs by FastF1 3.9.0 and the OpenF1 learning fallback, so that race move has no single cause.

Against `Z_base_33_r17_*` (model 3.3): main qualifying correlation +0.0038 / +0.0042, MAE -0.054 / -0.059 (s43 `better`, CI -0.1325 to -0.0003). That is the 3.4 sprint qualifying blend, the same gain as the 2026-10-18 C entry. The traits add nothing on top.

Singapore served vs replay, rerun at FP1 (mean absolute rank difference, s42 / s43):

| Target | Served vs `Z_base_33` | Served vs `Z_base_34` | `Z_base_34` seed floor |
|---|---|---|---|
| Main qualifying | 1.55 / 1.45 | 1.00 / 1.09 | 0.36 |
| Sprint qualifying | 1.64 / 1.55 | 1.09 / 1.18 | 0.09 |
| Sprint race | 1.73 / 1.64 | 1.18 / 1.36 | 0.55 |
| Grand Prix race | 1.18 / 1.27 | 1.09 / 1.18 | 0.55 |

Aston Martin and Alpine now sit where served had them. The rest stays above the floor: the replay learns and served did not. SQ is not comparable, since 3.4 blends the SQ result and the profile moves to the SQ session. Served PRE was model 3.0.

What it means:

1. The own-race deg leak and the missing round 16 and 17 fit did not lift the replay's qualifying score. Nothing here reopens a qualifying verdict measured on `Z_base_33_r17_*`.
2. Whether the track fit still earns its place is not answered: both sides ran with the fit on. The 2026-10-25 entry stays `open` on that. It needs an arm on this code with `baseline_predictor.qualifying.track_trait_adjustment: false`.
3. Later arms compare against `Z_base_34_r17_*`.

## 2026-10-27: qualifying track fit off, on walk-forward traits: `worse`; the fit stays

Arm `TF_track_fit_off_s42` / `_s43`: `baseline_predictor.qualifying.track_trait_adjustment: false`, one line off `config/default.yaml`. Baseline `Z_base_34_r17_s42` / `_s43` (code `26cee190`, model 3.4), seed floor from that pair. 62 paired checkpoints, sprint race 18.

| Target | Metric | s42 delta, CI, better/worse/tied | s43 delta, CI, better/worse/tied | Floor delta |
|---|---|---|---|---|
| Main qualifying | Correlation | -0.0032, -0.0061 to -0.0004, 12/26/24, `worse` | -0.0025, -0.0050 to -0.0001, 16/21/25, `unresolvable` | -0.0003 |
| Main qualifying | MAE | +0.0334, +0.0027 to +0.0648, 11/19/32, `worse` | +0.0289, -0.0038 to +0.0594, 9/18/35, `unresolvable` | -0.0074 |
| Grand Prix race | Correlation | +0.0017, 22/22/18, `unresolvable` | +0.0027, 25/20/17, `unresolvable` | -0.0013 |
| Sprint race | Correlation | -0.0031, 3/3/12, `unresolvable` | -0.0014, 3/2/13, `unresolvable` | -0.0008 |

Turning the fit off loses on qualifying on both seeds. s42 is beyond the floor; s43 sits at its edge, same direction. The fit's gain is +0.0032 / +0.0025 correlation on honest traits, against +0.0048 / +0.0035 at adoption (2026-10-03) with the own-race deg leak. About two thirds of it was real.

This closes the 2026-10-25 entry: measured, the fit keeps its place. The retest without `deg` is not needed. The `config/default.yaml` comment on the switch still quotes the leaky +0.0048 / +0.0035.

## 2026-10-27: safety car leader noise fix: `unresolvable`, measured by a paired probe, not a replay

`e0b69b3d` stops safety car bunching from adding up to 0.12 s of noise to the leader. The fix has no switch, so instead of a replay arm the old function body was patched back in at run time and both versions predicted the same races.

Protocol: code `26cee190`, file mode. Every completed 2026 race (17, through the United States Grand Prix), grid from the actual qualifying result, dry, 300 simulations. Seed 42 new vs seed 42 old, beside seed 42 vs 43 on the new code. Metric: mean absolute rank difference over 22 drivers; MAE against the race result.

| | New vs old, seed 42 | Seed 42 vs 43 |
|---|---|---|
| Mean rank difference | 0.075 | 0.684 |
| Races with any move | 2 of 17 | 16 of 17 |

15 races are identical. Austria moves 14 drivers (1.18, its seed floor 1.09); Azerbaijan moves 2 (0.09). Both moved races score slightly better with the fix; MAE over all 17 is 3.406 new against 3.417 old. The leader and P2 cannot swap at the restart (gap 0.60 s, noise 0.12 s each), so the rare moves come from later draws that depend on the gap, which act like a reseed.

The effect is about a ninth of the seed floor, so a replay arm would be `unresolvable` too. The fix stays: it matches the docstring. Not checked: sprints, predicted grids, other seeds.

## 2026-10-27: race and sprint band widening (D): coverage into target on both seeds; verdict for Tomasz

Arm `D_widening_on_s42` / `_s43`: `learning.race_interval_widening: true`. Baseline `Z_base_34_r17_s42` / `_s43` (code `26cee190`, model 3.4), 62 checkpoints. The order is identical in all 154 target forecasts per seed; 78 race and sprint bands change. Metric: share of drivers whose actual position falls inside p5 to p95, and the mean width in places. Target 85 to 95% (the production gate uses 87 to 93%).

| Target, checkpoints | Coverage baseline, s42 / s43 | Coverage widening, s42 / s43 | Width baseline / widening |
|---|---|---|---|
| Sprint race, all | 74.4% / 73.4% | 90.1% / 90.4% | 6.8 / 10.0 to 10.4 |
| Sprint race, SQ (grid known) | 48% / 49% | 89% / 90% | 2.2 / 9.3 to 9.8 |
| Grand Prix race, all | 81.3% / 81.3% | 87.5% / 88.1% | 9.6 / 11.3 |
| Grand Prix race, PRE | 78% / 78% | 84% / 85% | 9.5 / 11.1 to 11.2 |
| Grand Prix race, SQ | 75% / 75% | 85% / 85% | 9.0 / 11.0 |

Main qualifying is unchanged at 94.1% / 94.2%. The learned radius ends at the 6.0 cap (`learning.interval_max_adjustment`) on both seeds for race and sprint, so the cap sets the width, and coverage still lands in target.

Live effect if adopted: the production learning state (read 2026-10-27) holds 110 race residuals, radius 6.0, and no sprint residuals. The sprint history started with `a036886c` (live 2026-10-17), after Singapore, the last 2026 sprint. So switching on now widens Grand Prix bands only; sprint bands change once 20 sprint residuals exist.

## 2026-10-27: band widening adopted as model 3.5; likely range refitted

`learning.race_interval_widening: true`, on the evidence in the entry above. Verdict `adopted`, decided by Tomasz. Version 3.4 to 3.5 in `config/default.yaml`, `src/utils/model_version.py` and `src/utils/config_schema.py`.

Shown on the dashboard: the order is unchanged and so is the likely range. The confidence column (chance of finishing within one place) is computed from the published p5/p95, so it drops where the band widens: on the replay 236 of 1,747 race rows (seed 42), from 77% to 47% on average, against 42% that actually finished within one place. Overall race confidence 44.6% to 40.5%, actual 34%.

Same change: the dashboard likely range is refitted on both seeds of `Z_base_34_r17_*` (`scripts/fit_race_band_quantiles.py` now pools several roots). Finishers only. "Holds" is on those same residuals; the last column holds each race out of its own fit:

| Table, bucket | Shown before | Shown now | Holds before | Holds now | Holds now, race held out |
|---|---|---|---|---|---|
| Grand Prix, all buckets | unchanged | unchanged | 55 to 73% | same | 57 to 73% |
| Sprint, 11-16 | -2 to +1 | -3 to +1 | 55.1% | 61.9% | 55.7% |
| Sprint, 17-22 | -4 to 0 | -5 to 0 | 61.8% | 76.3% | 65.3% |
| Qualifying, 1-5 | 0 to +2 | -1 to +3 | 47.6% | 69.2% | 62.7% |
| Qualifying, 6-10 | -2 to +2 | -2 to +1 | 61.0% | 53.7% | 54.3% |

Pooled: 63% race, 62% sprint, 59% qualifying, the same as the 2026-10-01 fit. Ranges stay 3 to 7 places wide.

## 2026-10-29: 2026 safety car and VSC rates refitted: `unresolvable`; shipped as a data correction

`scripts/refit_neutralisation_rates.py` counts races with a safety car and races with a VSC from race control messages (FastF1 cache, OpenF1 where FastF1 needs a login), with one rule for every season. The preseason file sat below even its own source years:

| | 2023-25 | 2026, 18 races | Preseason file, calendar mean | Refit |
|---|---|---|---|---|
| Safety car | 33/70 (47%) | 9/18 (50%) | 0.357 | 0.484 |
| VSC | 27/70 (39%) | 13/18 (72%) | 0.260 | 0.532 |

2023-25 counts as one extra season. Every calendar track moves by the same log-odds shift, so each keeps its preseason rank (Mexico City safety car 0.35 to 0.49, VSC 0.25 to 0.53). No track is refitted from its own race. Pit loss and the SC/VSC pit discounts are unchanged.

Arm `N_neutral_rates_s42` / `_s43`: code `47a1c035` plus the refitted file (model 3.5). Baseline `D_widening_on_s42` / `_s43` (the 3.5 logic with the old rates), 62 checkpoints.

| | s42 | s43 |
|---|---|---|
| Grand Prix correlation | +0.0013 [-0.0021, +0.0055] | +0.0013 [-0.0007, +0.0035] |
| Grand Prix MAE | -0.0023 | -0.0065 |
| Grand Prix p5-p95 coverage | 87.5% to 88.0% | 88.1% to 88.0% |
| Sprint p5-p95 coverage | 90.1% to 90.1% | 90.4% to 90.1% |

Every race and sprint metric is `unresolvable (below seed floor)`; qualifying is identical. Band width stays 11.3 places. Shipped because the rates now match the counted seasons and the bands hold. Not walk-forward: the 2026 count includes rounds after each checkpoint, but it is one season number per kind, so the leak is small.

Rejected on the way, by a paired probe (protocol of the 2026-10-27 safety car entry): per-track 2026 pit loss plus per-track rates shrunk with one race each moved orders 0.717 against a seed floor of 0.684, MAE 3.406 both, in-sample. Pit loss (in-lap start to out-lap end, minus the median of non-pitting cars on those laps) reads high where green stops are few: Australia 29.0 s from 9 stops, Canada 27.3 s. The SC and VSC pit discount cannot be measured this way, because the saving comes after the stop; config stays 12 s and 5 s.

Gaps: the Malaysian Grand Prix entry has no `vsc_prob`; the 2026 event named Spanish Grand Prix resolves to no track entry, so it counts in the season rate but is not refitted.

## 2026-10-29: track tyre deg severity (plan item 17): measured, not used yet

`scripts/extract_tyre_deg_severity.py` fits one regression per dry race over clean green laps: lap time = driver intercept + compound offset + deg x tyre age + trend x lap number. A stop resets tyre age while lap number keeps rising, so deg is separated from fuel burn and track evolution. Per-season measurements live in `data/processed/tyre_deg/`.

| Season | Races measured, dry | Median deg, s per lap of tyre age | Trend, s per lap |
|---|---|---|---|
| 2023 | 20, 18 | 0.027 | -0.08 to -0.03 |
| 2024 | 22, 21 | 0.037 | -0.11 to -0.03 |
| 2025 | 21, 21 | 0.044 | -0.08 to -0.02 |
| 2026 | 17, 16 | 0.044 | -0.07 to -0.01 |

A race is skipped when within-driver tyre age and lap number correlate above 0.95: one stop on the same lap for the whole field leaves deg and trend unidentified (Baku 2023 fitted -7.45 and +7.39, Spa 2025 -5.04 and +4.99). A race with more than 10% intermediate or wet laps is not dry.

`tyre_deg_severity` in the 2026 track file is each track's median of deg over its season median across 2023-25, pulled toward 1.0 as if two more seasons read 1.0. Range 0.60 (Qatar, Monaco) to 1.39 (Barcelona, Spa); Mexico City 1.14. Same-season values are not used: every track races once a season, so none exists before the race it would inform.

Check against the 16 dry 2026 races, the 2026 value being that race's deg over the 2026 median:

| Prior | Rank correlation | Mean abs error, relative |
|---|---|---|
| Flat 1.0 | - | 0.567 |
| 2025 only (13 tracks) | 0.70 | 0.485 |
| Shipped rule, 2023-25 | 0.61 | 0.491 |

A modest prior: 13% less error than flat. Largest misses: Barcelona 3.29 measured against 1.39, Austria 1.85 against 0.89, China 0.55 against 1.16, Canada below zero against 0.75. Qatar at 0.60 contradicts its reputation as a hard track on tyres (2023 ran a stint limit, 2024 fitted below zero); treat it as suspect. Single-race 2026 values are noisy, so part of the miss is the target. Nothing reads the field yet; plan item 1 is the first arm that does. Not checked: per-compound severity, traffic beyond the 3 s and 2 s trims, the 2026 Bahrain event at Sepang (no history).

## 2026-10-29: track top speed and energy clipping in the track profile: measured, not used yet

`track_profile` now adds `top_speed_kph` and `clipping` (median over every driver's fastest lap). Clipping is the share of full-throttle time above 200 km/h with the car slowing faster than 2 km/h per second: the 2026 car running out of deployable energy. The cron already re-measures the upcoming track's profile from the weekend's latest dry session before it predicts (stage 0d), so both fields follow each session.

| 2026 qualifying | Top speed, km/h | Clipping |
|---|---|---|
| Baku | 322 | 0.178 |
| Monza | 336 | 0.112 |
| Singapore | 307 | 0.010 |
| Monaco | 287 | 0.000 |

No model reads either field (`TRAIT_TO_SHARE` maps neither), so forecasts are unchanged. Races measured before this change lack both fields. Plan item 9 decides whether they enter the model, through a replay arm.

## 2026-10-30: carry-over tyre deg scaled by track severity (plan item 1): `unresolvable`; better before practice, worse after

Arm `T1_carry_over_severity_s42` / `_s43`: `baseline_predictor.race.tyre_deg_model: carry_over`. The field wear slope per compound is the median over earlier 2026 races of each race's slope divided by its track's `tyre_deg_severity`, times the target track's severity, plus the carry-over team factor; practice slopes are ignored. Baseline `N_neutral_rates_s42` / `_s43` (model 3.5, live; the three commits since change no forecast). Uncommitted code on `c8b49864`, `--through-round 17`, 62 checkpoints. Qualifying is identical (never activated).

| Race correlation delta | Seed 42 | Seed 43 |
|---|---|---|
| All 62 checkpoints | -0.0003 | -0.0026 |
| PRE (17) | +0.0128 | +0.0090 |
| FP1 (17) | -0.0009 | -0.0009 |
| FP2 (11) | -0.0078 | -0.0119 |
| FP3 (11) | -0.0021 | -0.0014 |
| SQ (6) | -0.0182 | -0.0255 |

Race MAE -0.0125 / +0.0194 and sprint correlation +0.0018 / +0.0004, all `unresolvable (below seed floor)`. Same split as the 2026-10-04 arm (PRE +0.0086 / +0.0053), with a larger PRE gain. Before practice the practice slopes come from another weekend; after it they are noisy but carry this weekend's long-run pace, which the carry-over drops.

PRE only, synthesized from the two runs (arm accuracy at PRE, baseline elsewhere; not a replay): race correlation +0.0035 / +0.0025, CI [+0.0011, +0.0060] / [+0.0006, +0.0047]; race MAE -0.025 / -0.020, CI excludes zero on both seeds; both still below the seed floor. Sprint correlation -0.0007 / -0.0013. Default stays `practice`; plan item 1 is closed. The PRE-only split is not pursued: it was picked after looking at the results, a replay on the same races and seeds would only repeat them, and the 5 PRE forecasts left in 2026 cannot resolve an effect this size. The severity scaling stays behind the switch.

## 2026-10-30: main race movement floor off (plan item 5, arm 1): `unresolvable`, leans worse; the floor stays

Arm `R5_floor_off_s42` / `_s43`: `main_race_movement_floor` and `main_race_movement_floor_track_scale` 0, so the re-rank by 20th-percentile samples never runs; the movement ceiling is unchanged. Baseline `N_neutral_rates_s42` / `_s43` (model 3.5), code `01759f2a`, `--through-round 17`, 62 checkpoints. Qualifying and sprint are identical on both seeds, so today's commits left the baseline valid.

| Grand Prix race | Seed 42 | Seed 43 |
|---|---|---|
| Checkpoints changed | 6 of 62 | 8 of 62 |
| Correlation delta | -0.0026 [-0.0059, +0.0000] | -0.0011 [-0.0032, +0.0004] |
| MAE delta | -0.0057 | +0.0037 |

All `unresolvable (below seed floor)`. The floor fires from Belgium on; the largest moves are Zandvoort SQ (-0.065 / -0.052 without it) and Spa FP3 (-0.092, seed 42). Removing it leans worse on correlation on both seeds, like arms J and M, so it stays, as they did.

## 2026-10-31: race gain caps off (plan item 5, arm 2): `unresolvable`, leans better on both seeds; verdict for Tomasz

Arm `R5b_gain_caps_off_s42` / `_s43`: `final_blend.max_gain_floor` and `max_gain_ceiling` 30, so no driver's position or samples are capped at 4 to 11 places ahead of the grid. Baseline `N_neutral_rates_s42` / `_s43` (model 3.5), code `01759f2a`, `--through-round 17`, 62 checkpoints. Qualifying identical on both seeds.

| Metric | Seed 42 | Seed 43 |
|---|---|---|
| Race correlation | +0.0035 [-0.0025, +0.0104] | +0.0003 [-0.0038, +0.0040] |
| Race MAE | -0.0191 [-0.0410, +0.0022] | -0.0170 [-0.0457, +0.0106] |
| Race within 3 | +0.73 | +0.44 |
| Sprint correlation | -0.0009 | +0.0003 |
| Race p5 to p95 coverage | 88.0% to 88.2% | 88.0% to 88.2% |
| Sprint coverage | 90.1% to 90.6% | 90.1% to 90.6% |

All `unresolvable (below seed floor)`; coverage stays inside 87 to 93%, ranges widen 0.1 to 0.4 places. Largest moves: Spa FP1 +0.10 (seed 42); Zandvoort SQ -0.060 / -0.046, where the movement floor also mattered.

Tails: race misses of 10 or more places 7.4% to 7.4% (seed 42) and 7.8% to 8.0% (seed 43), 15 or more 2.8% / 2.8% and 2.9% / 2.8%, worst miss 21 places either way ([Likely] DNFs, which no cap touches). Decision by Tomasz, 2026-10-31, under the removal rule: the caps go in model 3.6, shipped after Mexico City.

## 2026-10-31: racecraft position shift off (plan item 5, arm 3): `unresolvable`, removed under the rule

Arm `R5c_racecraft_off_s42` / `_s43`: `final_blend.max_driver_adjustment_positions` 0, so the post-simulation shift of up to 1.2 places from overtaking skill, race advantage, driver skill and elite status is zero. Skill and race pace still act inside the simulation. Baseline `R5b_gain_caps_off_s42` / `_s43` (model 3.6: the uncommitted 3.6 code gives identical output to that arm on fixed grids), `--through-round 17`, 62 checkpoints. Qualifying identical on both seeds.

| Metric | Seed 42 | Seed 43 |
|---|---|---|
| Race correlation | +0.0006 [-0.0003, +0.0016], 16/16/30 | +0.0016 [-0.0012, +0.0051], 17/17/28 |
| Race MAE | -0.0064 [-0.0172, +0.0047] | +0.0016 [-0.0149, +0.0179] |
| Race within 3 | +0.37 | -0.15 |
| Sprint correlation | +0.0016 | -0.0012 |
| Race p5 to p95 coverage | 88.2% to 88.2% | 88.2% to 88.3% |
| Sprint coverage | 90.6% to 90.6% | 90.6% to 90.6% |

All `unresolvable (below seed floor)`. Race correlation leans better on both seeds by the mean, with checkpoints split evenly. Tails: race misses of 10 or more places 100 to 101 (seed 42) and 108 to 107 (seed 43) of 1,353; 15 or more 38 to 39 and 38 to 38; worst miss 21 either way. Neither condition for keeping the layer holds, so it goes in model 3.6 with the gain caps. Arm M (2026-10-02) made the same change on 3.1, one seed, 14 rounds, with the caps still on, and leaned the other way (race corr -0.0017, MAE +0.0125). Neither result resolves; the rule decides on the current baseline. Code output with the layer deleted is identical to this arm on fixed grids.

## 2026-10-31: the replay leaked each race's result into its own later checkpoints; fixed

**Leak.** The replay attached actuals and updated the learning state after every checkpoint (`update_actuals` in `_build_race_checkpoint_record`). The next checkpoint of the same weekend loaded that state, so FP1 to FP3 and SQ forecasts were nudged by the race they were forecasting. Qualifying forecasts learned from the qualifying result the same way. Live never did this: results arrive after the session. Size on `R5c_racecraft_off_s42`, rebuilt from the saved records (race adjustment only, [Likely] on the exact sizes):

| Checkpoint | Mean shift per driver | Max | Toward the actual result |
|---|---|---|---|
| FP1 | 0.30 places | 1.70 | 67% |
| FP2 | 0.48 | 2.34 | 61% |
| FP3 | 0.65 | 2.83 | 61% |
| SQ | 0.42 | 1.49 | 48% |

**Fix.** The replay learns from a weekend after its last checkpoint, in checkpoint order (`_learn_from_weekend`). No replay checkpoint comes after qualifying or the sprint, so this matches live exactly. A 2-round smoke run learned Australia at 15:34:34, after its FP3 forecast (15:34:24) and before China PRE (15:35:04). Live code is unchanged.

**What it puts in doubt.** Every replay root before this fix. Paired arm verdicts are least affected (both sides leak, though not equally). Most affected: the learning-off result of 2026-10-11 (learning worth 0.2 to 0.3 places), the 3.5 band coverage (88% race, 90% sprint; the learned radius also used the same race's misses), and the README replay figures, which quote the FP3 checkpoint.

**Reruns, rules fixed before any result.** Leak-free roots `C36_clean_s42/_s43` (3.6, working tree), `C35_clean_s42/_s43` (3.5: `01759f2a` plus this fix, in a separate checkout) and `C36_L0_clean_s42/_s43` (3.6, `learning.apply_adaptive_calibration: false`).

- 3.6 against 3.5: the removal rule applies. If 3.6 leans worse on the race primary metric on both seeds, or widens the tails, 3.6 does not ship and the two removals are rerun one at a time.
- Learning off against 3.6: the learned driver and teammate adjustment and the learned band radius are hand-tuned layers too (scales 0.18, 0.10, 0.70, cap 2.5), so the same rule decides whether they stay.
- The README replay figures and the 3.5 coverage claim are restated from the clean roots.

**Measured size.** Same 3.6 code, leaky `R5c_racecraft_off` against clean `C36_clean`, 62 race checkpoints and 18 sprint checkpoints per seed. Every primary metric is `worse` on clean data on both seeds, so the leak flattered every replay figure before this fix.

| Metric | Seed 42 leaky to clean | Seed 43 leaky to clean |
|---|---|---|
| Race correlation | 0.672 to 0.616 (11/49/2) | 0.669 to 0.615 (10/49/3) |
| Race MAE | 3.57 to 3.96 | 3.57 to 3.98 |
| Qualifying correlation | 0.861 to 0.833 | 0.861 to 0.833 |
| Qualifying MAE | 2.34 to 2.64 | 2.33 to 2.63 |
| Sprint correlation | 0.796 to 0.783 | 0.794 to 0.783 |
| Race band coverage | 88.2% to 85.7% | 88.3% to 85.8% |
| Race misses of 10+ (of 1,353) | 101 to 119 | 107 to 123 |
| Sprint band coverage | 90.6% to 88.6% | 90.6% to 87.8% |

The 90% race band now covers 86%: it is too narrow on clean data.

**Where the leak sat, and the live check.** MAE by checkpoint on the 12 normal weekends (240 driver rows each, seed 42; seed 43 within 0.07). PRE barely moves, the practice checkpoints move a lot. Live forecasts never leaked: served accuracy snapshots on the 10 normal 2026 weekends with all four checkpoints (models 2.0 to 3.4, so level only) match the clean replay, not the leaky one.

| Race MAE | PRE | FP1 | FP2 | FP3 |
|---|---|---|---|---|
| Leaky replay | 3.83 | 3.38 | 3.10 | 3.01 |
| Clean replay | 3.86 | 3.81 | 3.78 | 3.90 |
| Served, live | 3.86 | 3.85 | 3.64 | 3.76 |

| Qualifying MAE | PRE | FP1 | FP2 | FP3 |
|---|---|---|---|---|
| Leaky replay | 2.77 | 2.50 | 2.20 | 1.95 |
| Clean replay | 2.82 | 2.88 | 2.65 | 2.73 |
| Served, live | 2.91 | 2.92 | 3.02 | 2.79 |

Practice sessions barely improve either forecast: about 0.1 places for qualifying and none for the race. The gain the leaky replay showed was the leak.

## 2026-10-31: model 3.6 against 3.5 on the clean replay: `unresolvable`, does not ship under the removal rule

Baseline `C35_clean_s42/_s43` (`01759f2a` plus the leak fix). Candidate `C36_clean_s42/_s43` (gain caps and racecraft shift removed). 62 race and 18 sprint checkpoints per seed. Qualifying is identical.

| Metric | Seed 42 | Seed 43 |
|---|---|---|
| Race correlation | -0.0040 [-0.0073, -0.0008] 22/29/11 | -0.0020 [-0.0043, -0.0000] 20/26/16 |
| Race MAE | +0.021 | +0.003 |
| Sprint correlation | -0.0012 | -0.0011 |
| Race band coverage | 85.0% to 85.7% | 85.2% to 85.8% |
| Race misses of 10+ (of 1,353) | 119 to 119 | 120 to 123 |
| Race misses of 15+ | 46 to 49 | 46 to 48 |

The seed floor on race correlation is 0.0079 (widest bound of the `C35_clean` seed pair's interval), so both deltas are below it. The rule fixed in the leak entry is a lean, not significance: race correlation leans worse on both seeds, which is enough. The rule's tail measure, misses of 10+, is flat on seed 42 and +3 on seed 43; misses of 15+ grow on both. 3.6 does not ship. On the leaky replay the cap removal led by 0.02 MAE on both seeds; on clean data the pair leans the other way.

**Next, rules fixed before any result.**

- Each removal reruns alone on clean 3.5 under the same rule against `C35_clean`: `C35_caps_off_*` (`R5b_gain_caps_off.yaml`, max_gain floor and ceiling 30) and `C35_racecraft_off_*` (`max_driver_adjustment_positions: 0.0`).
- Learning off is measured against 3.5, not 3.6, because 3.6 does not ship: `C35_L0_clean_*` (`apply_adaptive_calibration: false`). This replaces `C36_L0_clean_*` from the leak entry.

## 2026-10-31: learning off, gain caps off and racecraft shift off on clean 3.5: caps and racecraft stay, the learned position adjustment goes

Baseline `C35_clean_s42/_s43`. One change per arm, 62 race, 62 qualifying and 18 sprint checkpoints per seed. Seed floor on race correlation 0.0079. Every race delta is `unresolvable` (below the floor); the removal rule decides on the lean.

| Arm | Race corr s42 / s43 | Race MAE s42 / s43 | Race misses of 10+ s42 / s43 (base 119 / 120) | Decision |
|---|---|---|---|---|
| `C35_caps_off` (max_gain floor and ceiling 30) | -0.0039 / -0.0009 | +0.018 / -0.004 | 121 / 123 | Stays: leans worse on both, tails widen on both |
| `C35_racecraft_off` (`max_driver_adjustment_positions: 0.0`) | -0.0026 / -0.000006 | +0.008 / -0.002 | 118 / 120 | Stays: leans worse on both, by a hair on seed 43 (20 checkpoints better, 12 worse). The rule says lean, so it stays |
| `C35_L0_clean` (`apply_adaptive_calibration: false`) | +0.0069 / +0.0037 | -0.061 / -0.039 | 117 / 116 | Position adjustment goes |

Learning off also improves qualifying: correlation +0.0077 / +0.0067, MAE -0.091 / -0.084 (`noise`, 33/18 and 34/18 checkpoints better). Sprint correlation +0.0005 / +0.0017. Caps and racecraft never touch qualifying.

**The band half of learning stays, a deviation from the rule fixed above.** `apply_adaptive_calibration: false` also drops the learned band radius, and race band coverage falls from 85.0% / 85.2% to 73.2% / 72.9% (sprint 87.1% to 67.3% / 67.5%). The removal rule judges order (correlation, misses of 10+), so it cannot judge a band. The radius was adopted on coverage evidence (model 3.5, entry 2026-10-27), and this arm confirms it. The leak entry put the radius under the rule before any result; keeping it is a post-hoc call on a metric the rule does not cover.

**Next, fixed before the result.** Arm `C35_adjust_off_s42/_s43`: `learning.max_adjustment: 0.0`, which zeroes the learned driver and teammate adjustment in qualifying and race and keeps the radius. Expected: order metrics identical to `C35_L0_clean` on every checkpoint, race coverage within 1 point of `C35_clean`. If both hold it ships as model 3.6 after Mexico City. If the order differs, it gets its own read under the rule.

## 2026-10-31: learned position adjustment off, band kept (`C35_adjust_off`): passes the removal rule, model 3.6 after Mexico City

Arm `C35_adjust_off_s42/_s43`: `learning.max_adjustment: 0.0`. Qualifying is identical to `C35_L0_clean` on all 62 checkpoints. The race order is not: race grid sampling reads the qualifying p5 to p95 width (`grid_uncertainty.py`), and the learned qualifying radius widens it. So the arm gets its own read against `C35_clean`, as fixed above:

| Metric | Seed 42 | Seed 43 |
|---|---|---|
| Race correlation | +0.0035 (31/27/4) | +0.0057 (29/27/6) |
| Race MAE | -0.045 | -0.063 |
| Qualifying correlation | +0.0077 | +0.0067 |
| Qualifying MAE | -0.091 | -0.084 |
| Sprint correlation | -0.0011 | +0.0008 |
| Race band coverage | 85.0% to 84.8% | 85.2% to 84.6% |
| Race misses of 10+ (of 1,353) | 119 to 118 | 120 to 115 |
| Race misses of 15+ | 46 to 47 | 46 to 48 |

Race deltas are `unresolvable` (below the floor of 0.0079), qualifying is `noise`. Under the rule: removing it leans better on both seeds and the tail measure (10+) narrows, so the learned driver and teammate adjustment goes. Coverage stays within 1 point. Model 3.6 is 3.5 plus `learning.max_adjustment: 0.0`, shipped after Mexico City. Results are still learned from, so the band radius keeps updating.

## 2026-10-31: ML challengers on the leak-free replay: the qualifying ridge beats the live model

Replay `C35_adjust_off_s42/_s43` (model 3.6). The challengers never read the learned state, so the leak flattered only the live model in the 2026-10-08 probe.

Probe, `scripts/probe_ml_challenger.py`, rounds 5 to 17, last checkpoint before qualifying, mean of two seeds (report regenerated in `data/model_diagnostics/2026/ml_challenger_probe.md`):

| Target | Live model corr / MAE | Ridge, 7 simple features incl. the live forecast | 50/50 live + ridge |
|---|---|---|---|
| Qualifying | 0.887 / 2.12 | 0.899 / 1.98 | 0.894 / 1.98 |
| Race | 0.642 / 3.69 | 0.659 / 3.63 | 0.662 / 3.51 |

Ridge against live, MAE per race: qualifying -0.167 [-0.326, -0.018] (8 races better, 4 worse) and -0.161 [-0.311, -0.014] (7, 3); race -0.057 and -0.062, intervals cross zero.

The live challenger `qualifying_ridge` (stacked on the champion forecast, form, teammate gap and practice pace), every checkpoint it forecast, `compare_replay_arms.py` with the champion as baseline:

| Seed | Checkpoints | Corr | MAE | Better / worse |
|---|---|---|---|---|
| 42 | 48 | +0.0144 [+0.0049, +0.0238] | -0.189 [-0.303, -0.075] | 31 / 9 |
| 43 | 48 | +0.0123 [+0.0018, +0.0226] | -0.177 [-0.297, -0.061] | 29 / 11 |

`better` on both seeds, beyond the qualifying floor (0.0026, 0.040). `qualifying_laptime` is `noise`. The naive `previous_event_order` loses to the champion by 0.51 places in qualifying and 1.0 in the race.

Limits: the challengers barely depend on the seed, so two seeds are close to one draw for them. 17 races. Promotion follows `docs/MODEL_PROMOTION.md` and is Tomasz's call; not adopted until then.

## 2026-11-01: learned grid anchor weight, rules before results

**Idea.** The race order blends the simulated median with the predicted grid: `(1 - w) * sim + w * grid`, with `w` set by six hand-set constants (`grid_anchor.*`, 0.42 to 0.57 for a Grand Prix). Fit `w` instead, walk-forward, from earlier races.

**Data.** Race rows now keep the blend inputs (`sim_median_position`, `grid_reference_position`, `grid_anchor_weight`, `racecraft_adjustment`, `max_gain`); order is unchanged. Roots `C36_diag_s42/_s43`: 3.6 plus those fields. Check first: their metrics equal `C35_adjust_off` exactly.

**Sizing, fixed before any result.** Grand Prix rows, every race checkpoint. Rebuild the blend score from the row inputs, with the gain floor, for the current `w` and for a learned `w`. Learned `w` for race r: least squares over all rows of races before r, clipped to [0, 1], one weight for every track. Score rounds 5 to 17, race correlation primary, MAE secondary, learned against current on the rebuilt scores. Null: the same fit on training actuals shuffled within each race checkpoint, 200 draws.

- Learned beats hand-set on race correlation, and beats the null's 95th percentile, on both seeds: build the switch and run an arm pair. Beating the null alone is not enough: a fit on shuffled actuals lands far from a good weight, so the null sits below zero when the hand-set weight is already near its best.
- Otherwise the learned anchor is dead and the hand-set anchor stays.

**Arm rule, if built.** It removes six hand-set constants, so the removal rule applies: it replaces them unless it leans worse on race correlation on both seeds or widens misses of 10+.

## 2026-11-01: learned grid anchor sizing passes on both seeds; arm pair next

`C36_diag_s42/_s43` save the same order as `C35_adjust_off` on all 62 checkpoints and 154 target orders per seed, so the new row fields change nothing.

`scripts/probe_learned_grid_anchor.py`, rounds 5 to 17, 48 checkpoints per seed:

| | Seed 42 | Seed 43 |
|---|---|---|
| Rebuilt hand-set order vs saved, mean Spearman | 0.9915 | 0.9910 |
| Learned weight, round 5 to round 17 | 0.91 to 0.75 | 0.95 to 0.76 |
| Race correlation, learned minus hand-set | +0.0107 | +0.0047 |
| Race MAE, learned minus hand-set | -0.011 | -0.004 |
| Checkpoints better / worse / tied | 30 / 17 / 1 | 23 / 23 / 2 |
| Null 95th percentile, 200 shuffles | -0.0050 | -0.0079 |

Passes the rule fixed above on both seeds, so the switch is built and the arm pair runs.

The hand-set weight is 0.57 on all 1,353 Grand Prix rows of both seeds. The `main_max` cap binds every time, so `base`, `track_scale`, `min`, `low_confidence_scale` and `anchor_scale` do nothing for the Grand Prix on this replay. The fit wants more grid anchoring (about 0.75), not less. No replay row is penalised.

Limits: seed 43 is below the race floor (0.0079) and splits 23/23 by checkpoint. The rebuild leaves out the points floor and the rank-sample reorder. The arm pair decides.

**Switch.** `baseline_predictor.race.grid_anchor.learned` (default off) and `learned_min_races: 4`, since the sizing scored from round 5. The learning state sums the least-squares terms from every Grand Prix forecast it learns from. Forecasts without the blend inputs add nothing. Sprints keep `sprint_min`.

**Arm.** `C37_anchor_s42/_s43` (switch on) against `C36_diag_s42/_s43`, rule as fixed above.

**Before shipping, if it passes.** Live forecasts saved before this change have no blend inputs, so live needs 4 new races before the weight applies, unless the live state is seeded from the replay sums. [Unknown] whether live learns a forecast after qualifying and then skips its race result as a duplicate `run_id`; check `session_automation.py` first.

## 2026-11-01: learned grid anchor arm (`C37_anchor`): `unresolvable`, passes the removal rule

Arm `C37_anchor_s42/_s43`: `grid_anchor.learned: true`, against `C36_diag_s42/_s43` (same code, switch off). Qualifying and sprint are identical on every checkpoint. Rounds 1 to 4 keep 0.57; from round 5 the Grand Prix uses the fitted weight, 0.91 falling to 0.73 (seed 42) and 0.95 to 0.74 (seed 43).

| Metric, Grand Prix | Seed 42 | Seed 43 |
|---|---|---|
| Race correlation | -0.0012 [-0.0092, +0.0076] (22/24/16) | +0.0034 [-0.0028, +0.0097] (26/22/14) |
| Race MAE | +0.033 | -0.010 |
| Band coverage | 84.8% to 84.3% | 84.6% to 84.6% |
| Misses of 10+ (of 1,353) | 118 to 118 | 115 to 111 |
| Misses of 15+ | 47 to 44 | 48 to 45 |

Both race deltas are `unresolvable` (below the floor of 0.0079). Under the rule fixed above: it does not lean worse on both seeds and misses of 10+ do not widen, so the learned weight replaces the hand-set Grand Prix weight. Coverage stays within 1 point.

The sizing overstated the gain: +0.0107 and +0.0047 there, -0.0012 and +0.0034 here. The arm is a tie.

Limits:

- The switch removes no constant. The hand-set weight still serves rounds 1 to 4, and the sprint still reads `base`, `track_scale` and `sprint_min`. What it replaces is the 0.57 Grand Prix weight from round 5.
- The replay never learns from the Belgian or Dutch Grand Prix, in this arm and in every baseline: their checkpoints carry an `information_cutoff_at`, the replay stamps `predicted_at` with wall-clock time, and `_learning_skip_reason` reads that as retrospective. So the arm fitted on 15 races, the sizing on 17. Paired arms skip the same races, so verdicts stand; the replay's learned state differs from live. Separate fix.
- Not adopted yet. Live forecasts saved before this change carry no blend inputs, so live falls back to 0.57 until 4 new races are learned, unless its state is seeded from the replay sums. Turning it on is Tomasz's call.

## 2026-11-02: model 3.7 turns the learned grid anchor on, without seeding

Model 3.7 is 3.6 plus `grid_anchor.learned: true`, on the 2026-11-01 arm verdict. Live is not seeded from the replay sums, so live keeps 0.57 until 4 races with blend inputs are learned. The config schema keeps `learned` off by default, so older arm configs replay as before.

## 2026-11-02: the replay learned 15 of 17 weekends; fixed, rules fixed before the re-check

**Defect.** Every replay root, baselines included, never learned from the Belgian or Dutch Grand Prix (7 of 62 checkpoints). The replay took a forecast's information cutoff from `data/systems/event_boundary_refresh_state.json`, local runtime state that held only those two events on this machine, and stamped `predicted_at` with wall-clock time. `_learning_skip_reason` read `predicted_at > information_cutoff_at` as a forecast made after the fact. The other 15 weekends had no cutoff, so they passed. The same file chose round 1's PRE car snapshot: live would use the Testing 2 snapshot, the replay found none. So the replay depended on the machine and learned less than live.

**Fix.** Inside the replay, `_scheduled_session_start` reads the FastF1 schedule. Each forecast is stamped at its cutoff, the latest moment live could have made it, so it passes the same learning check as live. `_learn_from_weekend` raises on a skipped or missing forecast; a missing schedule raises too. `compare_replay_arms.py` reports replay health, tails and coverage.

**Checked on a 2-round replay (`T_audit_s42`).** 7 of 7 forecasts learned, all on the replay clock. Against `C37_anchor_s42` only Australian PRE changed (both targets): the Testing 2 snapshot. A file-open audit found no read of `data/systems/`; inputs are tracked files, the FastF1 cache, the root itself, and the untracked `data/processed/driver_characteristics.json`, read for metadata only [Likely: the 2026 driver file it falls back from exists].

**Exposed verdicts.** Only verdicts on learned layers: the learned driver shift (off since 3.6, 2026-10-31), the learned anchor (3.7, 2026-11-01) and race band widening (3.5). Paired arms skipped the same weekends, so order-only verdicts stand.

**Re-check, rules fixed before any result.** Model 3.7 on the fixed replay, `--through-round 17`, seeds 42 and 43:

| Root | Change from 3.7 | What it re-checks |
|---|---|---|
| `C37_parity` | none | baseline and new floor |
| `C37_shift_on` | `learning.max_adjustment: 2.5` | 3.6 |
| `C37_anchor_off` | `grid_anchor.learned: false` | 3.7 |
| `C37_widening_off` | `learning.race_interval_widening: false` | 3.5 |

1. Health: every root 17 of 17 weekends learned, 0 forecasts off the replay clock. Otherwise stop.
2. Isolation: `C37_parity` against `C37_anchor` has the same `main_qualifying` order on every checkpoint except Australian PRE, and the same scored checkpoints per target. Otherwise stop and find the cause before any verdict.
3. Floor: from `C37_parity_s42` / `_s43`, recorded here.
4. Shift. It adds learned corrections to qualifying and race order. It stays off unless `C37_shift_on` leans better than `C37_parity` on race or qualifying correlation on both seeds, or has fewer race misses of 10+ on both seeds. Same test as the 3.6 removal, from the other side.
5. Anchor. It replaces the 0.57 Grand Prix weight from round 5. It stays unless `C37_parity` leans worse than `C37_anchor_off` on race correlation on both seeds, or has more race misses of 10+ on both seeds.
6. Widening. A band layer: it stays unless `C37_widening_off` puts race band coverage closer to 90% on both seeds.
7. A layer that flips is reverted in config with a version bump before any push. 3.6, 3.7 and this fix ship on Tomasz's "push" only after all three hold.

Not re-checked: the learned qualifying radius has no verdict of its own; it sits under `learning.apply_adaptive_calibration`.

## 2026-11-03: parity re-check, 3.6, 3.7 and band widening hold

Rules fixed in the 2026-11-02 entry. 8 roots, `--through-round 17`, seeds 42 and 43, commit `0dec60da`.

1. Health: all 8 roots learned 17 of 17 weekends, 0 forecasts off the replay clock.
2. Isolation: `C37_parity` against `C37_anchor` differs in `main_qualifying` only at Australian PRE, on both seeds; scored checkpoints 62 / 18 / 62 on both. Grand Prix orders also differ at 15 and 12 later checkpoints, including before Belgium [Likely: Australian PRE now uses the Testing 2 snapshot, and its forecast feeds the learned anchor and band fits].
3. Floor: table at the top.

| Arm, against `C37_parity` | Metric | Seed 42 | Seed 43 | Rule result |
|---|---|---|---|---|
| `C37_shift_on` | Qualifying corr | -0.0067 | -0.0048 | leans worse on both |
| | Race corr | -0.0006 | -0.0012 | leans worse on both |
| | Race misses of 10+ | 118 to 117 | 111 to 114 | not fewer on both |
| `C37_anchor_off` | Race corr | +0.0004 | -0.0007 | split |
| | Race misses of 10+ | 118 to 118 | 111 to 115 | parity not higher on both |
| `C37_widening_off` | Grand Prix coverage | 84.1% to 77.7% | 84.5% to 78.1% | further from 90% |
| | Sprint coverage | 86.3% to 71.6% | 86.8% to 72.3% | further from 90% |

Verdicts:

- Learned shift stays off: 3.6 holds.
- Learned anchor stays: 3.7 holds. Against the rule: race MAE leans toward anchor off on both seeds (-0.030, -0.010), under the 0.050 floor, and misses of 15+ lean toward the anchor (45 to 47, 46 to 48). Neither is in the rule.
- Band widening stays. Its arm leaves every order identical, as a band-only layer should.

The anchor arm is `identical` on qualifying and sprint; it only touches the Grand Prix. 3.6, 3.7 and the parity fix may ship.

## 2026-11-08: challengers re-scored on 3.7, and the first live record

Baseline `C37_parity_s42` / `_s43` (commit `0dec60da`). `compare_replay_arms.py` with each `<root>/challengers/<name>` as candidate, the seed floor, `--targets main_qualifying`: 48 checkpoints, 17 races. Both champion roots learned 17 of 17 weekends; the health warning on the challenger roots (0 of 0) is expected, they hold no learning state.

| Challenger | Seed | Corr | MAE | MAE better / worse | Verdict |
|---|---|---|---|---|---|
| `qualifying_ridge` | 42 | +0.0144 [+0.0049, +0.0238] | -0.189 [-0.303, -0.075] | 31 / 9 | better |
| `qualifying_ridge` | 43 | +0.0123 [+0.0018, +0.0226] | -0.177 [-0.297, -0.061] | 29 / 11 | better |
| `qualifying_laptime` | 42 | +0.0119 [-0.0027, +0.0261] | -0.138 [-0.338, +0.063] | 29 / 17 | noise |
| `qualifying_laptime` | 43 | +0.0112 [-0.0026, +0.0260] | -0.115 [-0.311, +0.076] | 27 / 20 | noise |

The numbers equal the 2026-10-31 run on `C35_adjust_off`: 3.7 changed only the Grand Prix, so the qualifying champion did not move.

Live, `score_challengers.py --year 2026` on 2026-11-08: 7 forecasts with actuals from 2 weekends (Austin PRE to FP3, Mexico City PRE to FP2; Mexico City FP3 and Q were never saved).

| Challenger | Champion MAE | Challenger MAE | Better / worse / tied |
|---|---|---|---|
| `qualifying_laptime` | 2.314 | 1.938 | 4 / 2 / 1 |
| `qualifying_ridge` | 2.314 | 2.099 | 3 / 4 / 0 |

Ridge is worse at every Austin checkpoint and better at every Mexico City one: 1 weekend each way.

Verdict: the replay `better` holds for ridge. Live has too few weekends to confirm it. Not adopted; promotion is Tomasz's call (`docs/MODEL_PROMOTION.md`).

## 2026-11-09: live car traits measured from OpenF1 car data

Forced, not measured for gain. Signed in to F1 TV, FastF1 loaded every car's position data for São Paulo's wet qualifying and took the 512 MiB cron over its limit; every run from 2026-11-08 20:05 died retrying it. Live now loads telemetry sessions from OpenF1, as local runs and the replay do without an F1 TV login. Races measured before São Paulo keep their FastF1 values.

Mexico City Grand Prix, OpenF1 against the stored FastF1 traits (11 teams):

| Trait | Mean abs diff | Team spread (sd) | Rank corr |
|---|---|---|---|
| top_speed | 0.00 | 2.57 | 1.00 |
| slow | 0.48 | 1.49 | 0.93 |
| medium | 3.06 | 5.80 | 0.86 |
| fast | 0.95 | 4.91 | 0.94 |
| braking | 0.20 | 0.22 | 0.94 |

Track profile within 0.003 on every field. Corner classes move because the two paths place corners differently. The qualifying trait adjustment (on since 3.2) reads `top_speed`, `slow`, `medium`, `fast`, `deg`; from São Paulo on it gets OpenF1-measured traits. Not replayed.

## 2026-11-10: qualifying_ridge live after São Paulo, and the promotion call

Baseline: the champion as served, per forecast: 3.4 at Austin, 3.5 at Mexico City, 3.7 at São Paulo (3.7 kept the 3.6 qualifying order, ledger 2026-11-08). `score_challengers.py --year 2026 --env-file .env.local` on 2026-11-10: 11 `main_qualifying` forecasts with actuals from 3 weekends, all logged on the dry scenario.

| Challenger | Champion MAE | Challenger MAE | Better / worse / tied |
|---|---|---|---|
| `qualifying_ridge` | 3.071 | 3.116 | 3 / 8 / 0 |
| `qualifying_laptime` | 3.071 | 3.056 | 4 / 6 / 1 |

Mean MAE per weekend:

| Weekend | Checkpoints | Champion | Ridge | Laptime |
|---|---|---|---|---|
| Austin | PRE to FP3 | 1.73 | 1.87 | 1.80 |
| Mexico City | PRE to FP2 | 3.09 | 2.41 | 2.13 |
| São Paulo | PRE to FP3 | 4.40 | 4.90 | 5.01 |

São Paulo qualifying was wet, and every São Paulo forecast seated OCO, who did not race (CAM did). Both apply to all three models.

Verdict: replay `better` stands (ledger 2026-11-08). Live, ridge is better on 1 weekend and worse on 2, so it fails the gate rule "not worse on more weekends than better"; 3 weekends give no interval. Tomasz promotes ridge for `main_qualifying` anyway, on the replay evidence. `open` until the served change is built and replayed.

## 2026-11-11: model 3.8 serves the qualifying_ridge order, and the race starts from it

The ridge reorders the predicted main qualifying grid. Each driver's `median_position`, `p5` and `p95` move with them, so the Grand Prix simulation starts from the ridge grid. `champion_position` keeps the champion's slot, which the ridge reads as a feature at later events. Switch `baseline_predictor.qualifying.ridge_order`; `qualifying_ridge` left `challengers.enabled`.

Baseline `C37_parity_s42` / `_s43` (commit `0dec60da`), seed floor from the same pair. Candidate `C38_ridge_s42` / `_s43` on `e6fa5cc3` plus this change, `--through-round 17`. Health: 17 of 17 weekends learned on all four roots, 62 checkpoints each, Barcelona FP1 skipped in all four.

Isolation: the ridge served at 48 checkpoints on both seeds, the same 48 the challenger scored; the first 4 weekends keep the champion order (fewer than 4 earlier events). At those 14 checkpoints, 3.7 and 3.8 forecasts are identical for every target on both seeds, so the 16 commits since `0dec60da` changed nothing there.

| Target | Metric | Seed 42 | Seed 43 | Verdict |
|---|---|---|---|---|
| `main_qualifying` | corr | +0.0111 [+0.0033, +0.0196], 34 / 14 / 14 | +0.0092 [+0.0007, +0.0181], 32 / 15 / 15 | better |
| `main_qualifying` | MAE | -0.151 [-0.247, -0.063], 33 / 9 / 20 | -0.133 [-0.233, -0.043], 29 / 12 / 21 | better |
| `grand_prix_race` | corr | +0.0127 [-0.0019, +0.0299], 28 / 19 / 15 | +0.0092 [-0.0085, +0.0290], 28 / 20 / 14 | noise |
| `grand_prix_race` | MAE | -0.058 [-0.185, +0.058], 25 / 19 / 18 | -0.046 [-0.177, +0.084], 24 / 20 / 18 | noise / unresolvable |
| `sprint_race` | corr | -0.0016 | +0.0016 | unresolvable |

Counts are checkpoints better / worse / tied. Grand Prix misses of 10+: 118 to 113 and 111 to 116. Race p5 to p95 coverage: 84.1% to 83.6% and 84.5% to 83.9%.

The qualifying gain equals the challenger's diluted over 62 checkpoints: -0.19 and -0.18 on its 48 are -0.147 and -0.139 here.

Verdict: `adopted` as 3.8. Qualifying `better` on both seeds; the race leans better on both seeds but stays inside noise. Not yet live.

## 2026-11-11: fuel effect set to the measured 2026 lap time trend (plan item 6)

Not a model change in output: lap times only. The simulator gained 0.0035 s/kg per lap, and `calculate_fuel_delta` ignored the configured burn rate (hardcoded 1.5 kg/lap). Now it reads `burn_rate_kg_per_lap`, and `fuel.effect_per_lap` is 0.31 s per 10 kg: 0.047 s gained per lap, the median lap time trend over 16 dry 2026 races (fuel plus track evolution, item 17 regression).

Every car gets the same fuel delta on a lap, so the finish order cannot move. Checked on `4e59af23` plus this change, seed 42, 50 qualifying and 200 race simulations: Australia and Singapore race forecasts (position, median, p5, p95 for all 22 drivers) are identical at 0.035 and 0.31. An extreme 50 changes 21 of 22 rows (lap time bounds clip), so the knob is wired.

Verdict: `adopted` on correctness, no replay. Item 4 (compound offsets) stays open: it needs strategy choice to use pace first.

## 2026-11-11: top speed and practice against the leak-free 3.8 misses (plan items 9 and 10)

Not a model change: research on `C38_ridge_s42` / `_s43`. Residual = team mean (actual - predicted) position. CIs bootstrap whole races.

**Item 9, top speed x track (closed, no arm).** Feature: the team's speed-trap deficit on its fastest Q lap (km/h vs field median), averaged over earlier races (3+), times the track's field median trap speed, z-scored. Against main qualifying at the last checkpoint before Q, 154 team-races over 14 races: corr +0.100 [-0.090, +0.246] on seed 42, +0.102 [-0.083, +0.238] on 43, R2 0.010, and the sign is the wrong way for an energy deficit. Same-weekend Q deficit (leaky upper bound): +0.016 / +0.026. Clipping itself was not tested: it is measured only since `c8b49864`, and the trap speed it would lower explains nothing.

**Item 10, practice sizing redo.** Signal: `practice_pace._signal` (prior qualifying gap minus this weekend's practice gap over the sessions the checkpoint may see). 15 races in the traits file, 11 with 4+ earlier races. Negative = teams quicker than usual in practice beat the forecast.

| Target | Checkpoint | Seed 42 | Seed 43 |
|---|---|---|---|
| `main_qualifying` | FP1 | -0.040 [-0.135, +0.078] | -0.041 [-0.129, +0.064] |
| `main_qualifying` | FP3 | -0.166 [-0.243, -0.039] | -0.167 [-0.243, -0.035] |
| `main_qualifying` | FP pooled | -0.082 [-0.169, +0.041] | -0.082 [-0.168, +0.037] |
| `grand_prix_race` | FP2 | -0.227 [-0.429, -0.002] | -0.256 [-0.442, -0.060] |
| `grand_prix_race` | FP pooled | -0.203 [-0.394, +0.016] | -0.219 [-0.413, -0.011] |

Reading: the qualifying lead (+0.20 on leaky roots, 2026-10-04) is mostly gone; the existing blend uses practice. The race forecast still leaves practice unused, about the size seen before the leak fix. Track evolution FP to Q is uniform across teams, so it cannot move positions; the session pattern above (FP3 strongest for qualifying) is the measurable part.

Next: arm `C38_race_practice` (`baseline_predictor.race.practice_pace_adjustment: true`) against `C38_ridge_*`. Its 2026-10-04 `unresolvable` ran on the leaky replay. The qualifying term stays off: raw-fitted was `worse`, and the residual signal is too weak to fit a slope on.

## 2026-11-11: per-compound race pace modifier off (plan item 5b, `C38_compound_off`): `unresolvable`, stays under the removal rule

The arm removes a hand-set layer: `baseline_predictor.race.compound_pace_modifier: false` drops the per-compound multiplier on race team strength and keeps the deg slope. The removal rule applies.

Baseline `C38_ridge_s42` / `_s43`. Candidate: `4e59af23` plus the working tree of 2026-11-11, which also holds the item 6 fuel fix. Floor `C37_parity`. Health: 17 of 17 weekends learned on all roots.

| Target | Metric | Seed 42 | Seed 43 | Verdict |
|---|---|---|---|---|
| `grand_prix_race` | corr | +0.0011 [-0.0035, +0.0051], 10 / 6 / 46 | +0.0023 [-0.0007, +0.0054], 8 / 8 / 46 | unresolvable |
| `grand_prix_race` | MAE | +0.0073, 5 / 3 / 54 | -0.0252, 8 / 3 / 51 | unresolvable |
| `main_qualifying` | corr | -0.0002 | -0.0000 | unresolvable |
| `sprint_race` | all | identical | identical | never activated |

Grand Prix misses of 10+: 113 to 114 and 116 to 117. Misses of 15+: 46 to 44 and 41 to 40. Coverage 83.6% to 83.7% and 83.9% to 84.0%.

Verdict: the layer stays. Correlation leans better without it on both seeds, but misses of 10+ rise on both seeds (by 1 of 1,353), which the rule counts as widening the tails. The switch stays in config, default on.

Notes:
- Sprint forecasts are byte-identical on both seeds, win and podium odds included, though the sprint runs through the same simulator. So the fuel fix moved no sprint forecast in 18 checkpoints, which supports the Australia and Singapore check that it is order-neutral. Why the modifier never reaches the sprint is [Unknown]. Partial cause, from code (2026-11-12): from round 2 the lap loop takes base pace from measured team race pace (`_resolve_team_pace_delta_seconds`), which skips the compound delta; the Grand Prix still moved at later rounds, so another path carries it there.
- `main_qualifying` order moved at 2 checkpoints per seed, adjacent near-tied drivers swapping (Austria FP1, Bahrain FP3; Bahrain FP2, Belgium FP1). Cause [Unknown]: the qualifying forecast reads nothing from the race simulation that this arm changes.
- Both causes found 2026-11-13 (entry "replay inputs depended on OpenF1 transport luck"). The verdict holds without the affected weekends.

## 2026-11-12: race practice term on, leak-free retest (plan item 2, `C38_race_practice`): `unresolvable`, stays off

The arm adds a hand-set layer: `baseline_predictor.race.practice_pace_adjustment: true` (qualifying term stays off). The removal rule's mirror applies: an added layer needs evidence that it helps and must not widen the race tails.

Baseline `C38_ridge_s42` / `_s43`. Candidate: `4e59af23` plus the working tree of 2026-11-11 (fuel fix included; `C38_compound_off` showed it moves no sprint forecast). Floor `C37_parity`. Health: 17 of 17 weekends learned on all roots.

| Target | Metric | Seed 42 | Seed 43 | Verdict |
|---|---|---|---|---|
| `grand_prix_race` | corr | +0.0006 [-0.0025, +0.0044], 17 / 17 / 28 | +0.0014 [-0.0032, +0.0059], 17 / 17 / 28 | unresolvable |
| `grand_prix_race` | MAE | -0.0132 [-0.0457, +0.0250], 17 / 8 / 37 | -0.0175 [-0.0656, +0.0303], 13 / 11 / 38 | unresolvable |
| `sprint_race` | corr | +0.0010, 3 / 1 / 14 | +0.0016, 4 / 0 / 14 | unresolvable |
| `main_qualifying` | corr | -0.0001 | +0.0001 | unresolvable |

Grand Prix misses of 10+: 113 to 122 and 116 to 118. Misses of 15+: 46 to 41 and 41 to 42. Coverage 83.6% to 83.7% and 83.9% to 83.7%.

Verdict: stays off. Every race metric leans better on both seeds, but all sit below the floor and misses of 10+ rise on both seeds (+9 and +2). Checkpoint moves are large and split both ways (Italy FP1 +0.05 / +0.10, Azerbaijan FP3 +0.06 / -0.07). Item 10 sized the unused race practice signal at about -0.2 correlation with the residual; this term is not the way to capture it. Item 2 closes.

PRE race forecasts moved from round 2 on (12 of 17 on both seeds). The term itself never reaches PRE: the learned grid anchor weight differs at every moved PRE (Bahrain 0.775 to 0.760, seed 42), carried from earlier races' forecasts, and Australia PRE, with nothing learned yet, is identical. Since 3.7 a PRE move is no longer a sign of a leak.

## 2026-11-12: replay protocol: post-qualifying race checkpoint, session weather by checkpoint (plan item 13)

Not a model change: the replay now measures what live serves.

- Every weekend gains a `Q` checkpoint: the Grand Prix forecast from the actual starting grid, stamped 1 s before the race start, and learned from with the weekend's other forecasts. Live has always served and learned from it. Without it no verdict covered the race forecast shown on race day, and the replay's learned grid anchor never saw an actual-grid forecast. Through round 17 that adds 17 race checkpoints.
- Leak fixed. The replay clock is the target session's start, so a race forecast at PRE to FP3 or SQ read track temperature from qualifying and practice weather from the last practice. The smoke log shows Australia PRE at 34.7 C "using Q session signal". `_visible_at_active_checkpoint` (`track_data_loader.py`) now skips sessions after the checkpoint; live sets no checkpoint and is unchanged. Qualifying forecasts read stored profiles and never leaked.
- Learning up to 5 times per race is by design: the learner keys on `run_id`, so each checkpoint's forecast is one sample, as live. With `learning.max_adjustment: 0.0` the per-driver averages move no order. Closed.

Smoke, rounds 1 to 2, seed 42: Australia Q and China Q saved with grid source `ACTUAL` and scored; 2 of 2 weekends learned, 0 forecasts off the replay clock.

Every root before this entry lacks the `Q` checkpoint and carries the leak. Paired verdicts stand (both sides read the same future weather); levels and any verdict on a learned layer need the new pair. New baseline and floor: `C38_base_s42` / `_s43`, on `4e59af23` plus the working tree of 2026-11-12 (fuel fix included).

## 2026-11-13: new baseline and floor `C38_base` (plan item 13 closes)

`C38_base_s42` / `_s43`: default config on `4e59af23` plus the working tree of 2026-11-12. Against `C38_ridge` (same model, old replay). Health: 17 of 17 weekends learned, 0 forecasts off the replay clock, on all four roots.

| Target | Seed 42 | Seed 43 |
|---|---|---|
| Race corr, 62 paired checkpoints | -0.0007 [-0.0067, +0.0055], 25 / 30 / 7 | +0.0010 [-0.0071, +0.0096], 33 / 24 / 5 |
| Race MAE | -0.028 | -0.048 |
| Race misses of 10+ / 15+ | 113 to 115 / 46 to 44 | 116 to 117 / 41 to 45 |
| Race coverage | 83.6% to 83.8% | 83.9% to 83.6% |
| Sprint corr | -0.0001 | +0.0004 |
| Qualifying | identical | identical |

All `unresolvable`. The two replay changes split exactly:

- Weather leak alone. Rounds 1 to 4 use the configured anchor weight 0.57 in both roots, so their 14 race checkpoints differ only by the leak fix: corr +0.0051 / +0.0035 (6 / 5 and 8 / 5 checkpoints), MAE -0.033 / -0.026. Small, inside the floor.
- Learning from the `Q` forecast. From round 5 the learned anchor weight is 0.036 / 0.045 lower on average (season end 0.757 to 0.687, seed 42). Fitted on `C38_base` by grid type: 0.764 / 0.757 on predicted grids, 0.579 / 0.574 on the actual grid. One weight serves both.

The race-day forecast (`Q`, actual grid) scores corr 0.633 / 0.632 and MAE 3.75 / 3.71. The last forecast before it (FP3 or SQ) scores 0.639 / 0.639 and 3.84 / 3.79. Knowing the grid buys 0.1 places of MAE and no correlation; see the entry on the grid input below.

`compare_replay_arms.py` fix: the tails line counted every saved forecast, so the 17 new `Q` forecasts showed as misses of 10+ rising 113 to 147. It now counts only checkpoints both roots saved (`test_race_tails_count_only_the_given_checkpoints`).

## 2026-11-13: replay inputs depended on OpenF1 transport luck; fixed

The weekend track profile comes from car data the replay fetches from OpenF1 at every checkpoint. `measure_weekend_profile` and `measure_practice_gaps` caught every exception and moved to an older session or skipped it. A failed fetch looked like a session not run yet, and the forecast used an older profile with no warning.

Failure modes, reproduced 2026-11-13:

- Rate limit. Pacing is per process (one request per 2.1 s, about 28 a minute) against a free tier of 30 a minute. Two processes loading Bahrain FP3 car data at once each got 3 HTTP 429 answers in 33 requests. The old retries waited 30 s in total, less than the one-minute window.
- Cut read. A 3 MB car data body ended early with `http.client.IncompleteRead`. That is not an `OSError`, so it was neither retried nor wrapped.
- DNS. A smoke replay lost name resolution once (`getaddrinfo failed`) in about ten minutes.

Affected roots, found where a race-only arm changed the served qualifying forecast (a race-only arm must leave it identical):

| Root | Checkpoints |
|---|---|
| `C38_compound_off_s42` | Austria FP1, Bahrain FP3 |
| `C38_compound_off_s43` | Belgium FP1, Bahrain FP2 |
| `C38_race_practice_s42` / `_s43` | Monaco FP1, Barcelona FP3 |

This explains both [Unknown] notes in the 2026-11-11 compound entry. The qualifying near-tie swaps are these checkpoints. The compound modifier changes the simulation only at Australia, where no measured race pace exists yet. Later Grand Prix forecasts move only through the learned anchor weight (Canada 0.9127 to 0.9052, seed 42, simulation medians identical). Sprints use their own fixed anchor, so they never moved.

Verdicts re-checked without the affected weekends. Both hold: correlation leans the same way and misses of 10+ still rise on both seeds.

| Arm | Race corr, seeds 42 / 43 | Misses of 10+, seeds 42 / 43 |
|---|---|---|
| `C38_compound_off` | +0.0031 / +0.0011 | 104 to 105 / 103 to 104 |
| `C38_race_practice` | +0.0016 / +0.0024 | 85 to 90 / 90 to 92 |

`C38_base` against `C38_ridge`: the served qualifying forecast is identical at all 62 shared checkpoints on both seeds, and every final profile in `C38_base` comes from `Q`. The new baseline is clean.

Fix (`src/data/openf1.py`, `src/extractors/car_track_traits.py`):

- `OpenF1TransportError`, a subclass of `OpenF1Unavailable`, marks "no usable answer" (rate limit, server error, network failure, live lock) apart from "no data".
- 429, 5xx and network failures retry with waits of 5, 10, 20 and 40 s (75 s, past the one-minute window). 404, the live-session 401 and other 4xx fail at once.
- With `sessions` given (the replay), a transport failure now stops the replay instead of falling back. Live passes none and retries on its next run, as before.

Do not run a replay during a live session: OpenF1 answers 401 to free users then, and the replay now stops on it.

## 2026-11-13: the race forecast loses to its own grid input; movement floor retest queued

Check on `C38_base`: rank drivers by `grid_reference_position` alone. Before qualifying that is the predicted grid; at `Q` it is the actual grid. Grid order beats the served race order at most checkpoint types:

| Checkpoint | Seed 42: model / grid corr | Seed 43: model / grid corr | Model beats grid, races |
|---|---|---|---|
| PRE | 0.623 / 0.622 | 0.617 / 0.628 | 10 / 17, 6 / 17 |
| FP1 | 0.625 / 0.618 | 0.617 / 0.624 | 9 / 17, 8 / 17 |
| FP2 | 0.667 / 0.703 | 0.680 / 0.693 | 2 / 11, 5 / 11 |
| FP3 | 0.672 / 0.695 | 0.667 / 0.682 | 1 / 11, 2 / 11 |
| SQ | 0.581 / 0.597 | 0.587 / 0.597 | 1 / 6, 2 / 6 |
| Q | 0.633 / 0.647 | 0.632 / 0.647 | 5 / 17, 3 / 17 |

At `Q`, grid order MAE is 3.50 against the model's 3.75 / 3.71.

The loss happens after the blend. Re-ranking the saved blend inputs, `(1 - w) * sim + w * grid - racecraft` at the weight used, gives MAE 3.745 / 3.739 before qualifying, against 3.838 / 3.826 served. [Likely] cause: the movement floor (`main_race_movement_floor`). When drivers move less than 0.70 to 0.95 places on average from the grid, it re-ranks by the 20th percentile of the samples, or by one simulation sample. It fired at 34 / 36 of 79 checkpoints (the saved mean ranks no longer sum to n(n+1)/2).

| Served order minus blend | Floor fired | Floor not fired |
|---|---|---|
| Corr, seeds 42 / 43 | -0.021 / -0.014 | +0.009 / +0.002 |
| MAE, seeds 42 / 43 | +0.24 / +0.17 | -0.02 / +0.00 |

Where the floor did not fire, the blend matches the served order, so the proxy holds. The floor also makes the order jump: anchor weight changes of 0.003 to 0.008 moved 15 to 18 drivers (Canada SQ, Azerbaijan FP2 and FP3, `C38_compound_off_s42`), because they flipped whether it fired.

The floor stayed on 2026-10-30 (`R5_floor_off`, leans worse). That arm ran on a leaky baseline, before the leak fix and before the learned anchor, when the floor fired at 6 to 8 of 62 checkpoints. The learned weight (0.69 to 0.91, above the old 0.57 cap) now triggers it at 34 to 36 of 79. Both are reasons to retest.

Arm `C38_floor_off`: `main_race_movement_floor` and `main_race_movement_floor_track_scale` set to 0; the ceiling is unchanged. The anchor fit reads the blend inputs, not the final order, so nothing else moves. Removal rule. Baseline and floor `C38_base`.

Retest done 2026-11-14: the floor goes (entry 2026-11-14, model 3.9).

## 2026-11-14: model 3.9 turns off the race movement floor (plan row GR closes)

Arm `C38_floor_off_s42` / `_s43`: the default config of 2026-11-13 with `main_race_movement_floor` and `main_race_movement_floor_track_scale` at 0. Baseline and seed floor `C38_base`. Health: 17 of 17 weekends learned, 0 forecasts off the replay clock, on all four roots. Removal rule.

| Target | Seed 42 | Seed 43 |
|---|---|---|
| Race corr, 79 checkpoints | +0.0078 [+0.0029, +0.0127], 24 / 10 / 45 | +0.0067 [+0.0018, +0.0124], 24 / 11 / 44 |
| Race MAE | -0.078 [-0.114, -0.042], `better` | -0.047 [-0.082, -0.014] |
| Race misses of 10+ / 15+ | 147 to 146 / 56 to 54 | 152 to 150 / 57 to 56 |
| Race coverage | 83.7% to 83.7% | 83.4% to 83.4% |
| Qualifying, sprint | identical | identical |

Both correlation intervals sit above zero but inside the 0.0100 floor: `unresolvable`. Switching the floor off leans better on both seeds and misses of 10+ fall on both, so it goes under the removal rule.

Checks on the saved forecasts:

- Race-only arm: served qualifying and sprint forecasts are identical at all 79 checkpoints (full JSON), so no OpenF1 input differed.
- The blend inputs (simulation median, grid reference, anchor weight, racecraft, gain cap) are identical for every driver, so learning did not move. The anchor fit reads those inputs, not the served order.
- The floor fired at 34 / 36 checkpoints in `C38_base` and at 0 in the arm. The ceiling is unchanged; its minimum defaults to the floor, but the ceiling is at least 1.8 places, so it never binds.
- `config/default.yaml` now equals the arm config apart from `model.version`.

The floor also added seed noise: it re-ranked by one simulation sample. Seed 42 against seed 43 of the arm gives race corr CI [-0.0076, +0.0026] and MAE [-0.026, +0.049], against [-0.0100, +0.0072] and [-0.075, +0.036] for `C38_base`. The floor table above now uses the arm pair.

Grid order against the served race order, after the change (corr; MAE):

| Checkpoint | Seed 42: model / grid | Seed 43: model / grid |
|---|---|---|
| PRE | 0.626 / 0.622; 3.90 / 3.90 | 0.622 / 0.628; 3.92 / 3.83 |
| FP2 | 0.683 / 0.703; 3.47 / 3.32 | 0.681 / 0.693; 3.46 / 3.37 |
| Q | 0.645 / 0.647; 3.63 / 3.50 | 0.644 / 0.647; 3.64 / 3.50 |

The gap to grid order at `Q` shrank from 0.014 to 0.002 or 0.003 correlation. What is left is small and flat in the anchor weight.

Second half of row GR, sized and not built: one learned anchor weight per grid type. The online fit was replicated from the saved rows (served weight matched to 0.00005), then split into predicted-grid forecasts (PRE to SQ) and actual-grid forecasts (`Q`), each fitted on earlier races only. Changes are scored on the median blend, which matches the served order where the floor did not fire (entry 2026-11-13).

| Grid type | Checkpoints | Weight, one fit / split | Corr change, seeds 42 / 43 | MAE change |
|---|---|---|---|---|
| Predicted | 48 | 0.73 to 0.74 / 0.79 to 0.80 | +0.0014 / -0.0011 | -0.016 / +0.021 |
| Actual (`Q`) | 13 | 0.74 to 0.75 / 0.66 | +0.0059 / +0.0103 | -0.056 / -0.063 |

Over all 79 race checkpoints that is +0.002 / +0.001 correlation, far below the 0.0076 floor. A fixed-weight scan at `Q` is flat: corr 0.647 to 0.657 for weights 0.4 to 1.0, best near 0.5, while MAE is best at 0.9 to 1.0. Correlation and MAE disagree on the direction, so no arm.

Verdict: `adopted` as 3.9 on the removal rule, not committed. Rollback: `main_race_movement_floor: 0.70`, `main_race_movement_floor_track_scale: 0.25`. Baseline and floor for later arms: `C38_floor_off`.

## 2026-11-14: size the replay's optimism from 2026-fitted constants (plan row 28), rule fixed before results

Two constants that move the race forecast were fitted on 2026 and are read at every replay round:

| Constant | 2026 fit | Value before 2026 | Fitted on |
|---|---|---|---|
| `dnf_season_calibration_multiplier` | 1.415 | 1.0 | 42 retirements over 12 rounds (2026-08-26) |
| `lap_time.skill_improvement_max` | 1.75 | 0.75 | 2026 teammate lap gaps, 114 team-races (2026-08-29) |

`dnf_probability_base_rate` (0.20) is also a 2026 fit but unused while `dnf_probability_shrinkage_lambda` is 1.0.

The 2026-09-26 arms A and D put each prior value back on a replay that still had the learning leak, seed 42 only: race corr +0.0028 and +0.0024, both leaning better without the 2026 fit. That is no longer evidence on the current replay.

Arm `C39_prior_constants`: model 3.9 with both prior values at once, seeds 42 and 43, against `C38_floor_off`. A per-round refit would start at the prior value and move toward the 2026 fit, so the arm bounds what a refit could change. Both constants act only in the race simulation, so served qualifying must stay identical; a difference marks a contaminated input.

Rule, fixed now:

- Race corr and MAE inside the floor on both seeds: the optimism is below the floor. `LIMITATIONS.md` section 6 says so with the numbers, and row 28 closes without a refit.
- The prior values worse past the floor on both seeds: the 2026 fits flatter the replay by up to that much. A per-round refit is needed before replay levels are quoted.
- The prior values better past the floor on both seeds: the 2026 fits hurt the forecast. Each constant then gets its own removal arm.
- Mixed seeds: treated as inside the floor.

## 2026-11-15: row 28 verdict: the 2026-fitted constants do not flatter the replay

`C39_prior_constants_s42` / `_s43` against `C38_floor_off`, rule from the 2026-11-14 entry. Health: 17 of 17 weekends learned, 0 forecasts off the replay clock, on all four roots.

| Target | Seed 42 | Seed 43 |
|---|---|---|
| Race corr | +0.0015 [-0.0017, +0.0041], 37 / 26 / 16 | +0.0018 [-0.0010, +0.0054], 34 / 26 / 19 |
| Race MAE | -0.020 [-0.044, +0.006] | -0.027 [-0.054, -0.005] |
| Race misses of 10+ / 15+ | 146 to 146 / 54 to 58 | 150 to 144 / 56 to 56 |
| Race coverage | 83.7% to 83.4% | 83.4% to 83.6% |
| Sprint corr | +0.0027 | -0.0003 |
| Qualifying | identical (full JSON, 79 of 79) | identical (full JSON, 79 of 79) |

Inside the floor (0.0076, 0.049) on both seeds: the optimism from the two 2026 fits is below the floor. The prior values lean slightly better on both seeds, as the 2026-09-26 arms A and D did, so the 2026 fits do not make replay accuracy look better than it is. Row 28 closes without a refit.

Both constants stay. They were adopted to match measured 2026 behaviour (retirement rate 0.201 per driver-race, teammate lap gap 0.352 s), not to improve the order, and the lean is inside the floor. The pre-written rule calls for removal arms only past the floor.

The last in-sample item named on 2026-09-25, `driver_rating_mu_s` in the seconds-mapping observations, is out of sample: the teammate-network prior (`data/processed/teammate_network_prior/latest.json`) has `historical_scope` 2022 to 2025, and all 374 rows of 2026 in `calibration_observations.csv` carry exactly its values.

## 2026-11-15: shown odds are scored as served; smoothing and resampling go (plan row O08)

The finish order does not change, only the shown odds and captions, so this folds into 3.9 (not pushed).

- Podium % is no longer smoothed down the order. It is the share of simulation draws that put the driver in the top 3, so the podium chances of one forecast add up to 300% before rounding.
- Draws are always ranked jointly. The path that resampled each driver's draws on its own below 250 draws is deleted. Live and replay run 300 draws and never used it. `scripts/reconstruct_checkpoint_prediction.py` did, at 100 draws from a wrong config key (now `dashboard.prediction_precompute`, 300), and so did `scripts/backfill_dnf_data.py` at 200.
- Win %, podium % and order confidence are whole percentages at the source. With 300 draws a shown chance has a standard error of up to 2.9 points.
- The accuracy snapshot scores what is shown: `win_brier`, `podium_brier` and `order_confidence_brier`, lower is better. A row without the value is not scored. `scripts/compare_replay_arms.py` reports them; roots saved before this date lack them.
- Captions give each band's target and what it held on the replay, and say the race odds run high.

Baseline on the saved `C38_floor_off` rows (one decimal, podium smoothed), seeds 42 / 43:

| Band or score | Target | Grand Prix | Sprint race | Qualifying | Sprint qualifying |
|---|---|---|---|---|---|
| Likely range | 50% | 54.8% / 54.0% | 58.1% / 58.6% | 57.9% / 58.5% | 60.3% / 60.3% |
| p5 to p95 | 90% | 83.7% / 83.4% | 86.3% / 86.8% | 91.1% / 91.4% | 96.6% / 96.2% |
| Win Brier | | 0.0404 / 0.0404 | 0.0337 / 0.0328 | | |
| Podium Brier | | 0.0901 / 0.0920 | 0.0724 / 0.0720 | | |
| Order confidence Brier | | 0.2328 / 0.2355 | 0.2847 / 0.2870 | 0.2655 / 0.2661 | 0.2340 / 0.2394 |

Grand Prix odds, shown against what happened, seeds 42 / 43:

| Shown | Rows | Mean shown | Happened |
|---|---|---|---|
| Podium below 5% | 1,168 / 1,190 | 0.1% / 0.2% | 1.2% / 1.6% |
| Podium 50 to 80% | 145 / 141 | 64.6% / 64.8% | 55.2% / 53.2% |
| Podium 80% or more | 54 / 57 | 86.1% / 86.4% | 48.1% / 49.1% |
| Win 50% or more | 26 / 24 | 69.3% / 71.4% | 26.9% / 25.0% |
| Order confidence 50 to 80% | 324 / 317 | 60.7% / 60.4% | 44.4% / 42.0% |
| Order confidence 80% or more | 31 / 39 | 86.6% / 86.8% | 35.5% / 28.2% |

On average the race odds are right: win 4.6% shown and 4.6% happened, podium 13.6% and 13.7%. They are too sharp at both ends: favourites come through far less often than shown, long shots more often. Race order confidence is also high on average, 40.5% shown and 32.5% happened. In qualifying it separates drivers little: 17% shown happened 41% / 38% of the time, 60% shown 54%.

Cause, a guess: the grid anchor pulls each simulation draw toward the grid with weight w, about 0.7. That moves the median, as intended, but it also shrinks each driver's spread of draws, to (1 - w) of the simulation's spread where the grid is fixed (the `Q` checkpoint). Against it: the gap is about the same with a sampled grid (before qualifying: podium 50%+ shown 68%, happened 51% / 49%) as with the fixed one (`Q`: 77% / 78% shown, 60% / 59% happened). Plan row OC sizes this before any arm.

Verdict: `adopted` into 3.9, shown values only. The smoothing and resampling code is in git history.

## 2026-11-16: why race odds are too sharp, and arm `C39_spread` with its rule fixed before results (plan row OC)

The grid anchor averages each simulation draw with a grid draw: `(1 - w) * sim + w * grid`. The two are close to independent, so the average also shrinks each driver's spread. Measured on round 1 (Australia, seed 42, 300 draws), mean over drivers:

| Checkpoint | Grid draws | w | Sim sd | Grid sd | Served sd | Shift sd |
|---|---|---|---|---|---|---|
| PRE | sampled | 0.57 | 4.45 | 3.13 | 2.53 | 4.94 |
| FP1 | sampled | 0.57 | 4.77 | 3.12 | 2.56 | 5.16 |
| FP2 | sampled | 0.57 | 4.77 | 2.96 | 2.49 | 5.12 |
| FP3 | sampled | 0.57 | 4.71 | 2.84 | 2.49 | 5.04 |
| Q | fixed | 0.46 | 4.74 | 0 | 2.46 | 4.74 |

Sim and grid draws correlate at 0.01 to 0.05. The served spread is about half the simulation's at every checkpoint, which fits the gap between shown and happened being the same before and after qualifying (entry 2026-11-15). On `C38_floor_off` the Grand Prix forecast misses by 3.6 to 3.8 places on average, with a standard deviation of 5.4 places on both seeds: near the simulation's spread, twice the served one.

The switch `baseline_predictor.race.grid_anchor_keeps_spread` (default off) moves every draw by the same amount instead: `sim + w * (grid - median sim)`. The median lands about where it does now, the learned anchor fit reads the same inputs, and the spread stays the simulation's. At the `Q` checkpoint above, Norris's podium chance drops from 91% to 65%.

Arm `C39_spread_s42` / `_s43`: the 3.9 default with the switch on, one line different. Baseline `C38_floor_off`, whose snapshots lack the odds scores, so its saved forecasts are rescored at whole percent through `PredictionMetrics.calculate_target_metrics` (its podium is still smoothed). Seed floor of that rescoring, seed 43 against 42, Grand Prix: win Brier 0.0016, podium Brier 0.0020, order confidence Brier 0.0130.

Rule, fixed before results:

1. Health: 17 of 17 weekends learned and 0 forecasts off the clock, on both roots.
2. Isolation: served `main_qualifying` and `sprint_qualifying` identical to `C38_floor_off` at every checkpoint once order confidence is rounded to whole percent.
3. Adopt as 3.10 when both hold on both seeds:
   - Odds: Grand Prix podium Brier `better` (interval below zero and the drop beyond 0.0020), and win Brier not `worse`.
   - Order: Grand Prix correlation not `worse`, and misses of 10+ places do not rise on both seeds.
4. Odds pass and order fails: reject; the next arm ranks odds from the shifted draws and keeps the order from the current blend.
5. Anything else: reject, the switch stays off.

Reported, not decisive: sprint odds, order confidence Brier, coverage of p5 to p95 and of the likely range, and podium shown at 80% or more against how often it happened.

## 2026-11-18: arm `C39_spread` verdict: `noise`, the switch stays off (plan row OC)

The Brier rows and the `noise` verdict are corrected on 2026-12-27.

Roots `C39_spread_s42` / `_s43` against `C38_floor_off`, rule of 2026-11-16. Intervals are the weekend bootstrap.

| Check | Seed 42 | Seed 43 |
|---|---|---|
| Health | 17 of 17 learned, 0 off the clock | 17 of 17 learned, 0 off the clock |
| Grand Prix podium Brier | -0.0038 [-0.0099, +0.0026] | -0.0063 [-0.0135, +0.0010] |
| Grand Prix win Brier | -0.0048 [-0.0121, +0.0026] | -0.0052 [-0.0125, +0.0018] |
| Grand Prix order confidence Brier | -0.0053 [-0.0254, +0.0160] | -0.0084 [-0.0246, +0.0081] |
| Grand Prix corr | -0.0006 [-0.0035, +0.0024] | -0.0011 [-0.0054, +0.0034] |
| Grand Prix misses of 10+ | 146 to 146 | 150 to 150 |
| Grand Prix p5 to p95 coverage | 83.7% to 93.5% | 83.4% to 93.4% |
| Grand Prix likely range | 54.8% to 54.3% | 54.0% to 54.3% |
| Main qualifying corr | -0.0001, 2 of 62 checkpoints moved | -0.0001, 1 of 62 moved |

Steps 2 and 3 of the rule fail.

- Step 2: qualifying moved. The cause is row 29, not the switch. The arm ran on code that stores live form with its round. McLaren missed round 2 and Cadillac round 8, so their team strength now weights later races by round (McLaren 0.8411 to 0.8419 at Miami PRE). Those two values are the only learned state that differs across all 79 checkpoints, the same on both seeds.
- Step 3: podium Brier is lower on both seeds, but both intervals include zero: `noise`, not `better`.

Reported, not decisive: sprint order confidence Brier 0.381 to 0.238 and 0.385 to 0.231, intervals below zero. Grand Prix podium shown at 50% or more: shown 70% / 71% and happened 54% / 52% before; shown 62% / 63% and happened 54% / 53% with the switch. Rows shown at 80% or more fall from 54 / 59 to 9 / 11.

Verdict: `noise`. The odds lean better on every score and both seeds and the order holds, but 17 weekends cannot resolve the gain. The switch stays off and the captions keep their warning. Row 29's own effect, measured here on qualifying: corr -0.0001 on both seeds, inside the floor. The next arm needs a baseline on today's code, since `C38_floor_off` predates O08 and row 29.

## 2026-11-20: rollback trigger for the 3.9 push (plan row 18), fixed before the deploy

Not a model change. The push replaces `398120d6` (3.7) with `1b508f9a` (3.9) on the web and the cron. Every check runs `scripts/check_served_forecasts.py --race "Qatar Grand Prix" --model-version 3.9 --env-file .env.local`, which reads the newest served payload per checkpoint and weather scenario.

| When | What must hold |
|---|---|
| Within 2 hours of the deploy, before Friday 2026-11-27 | Qatar PRE passes in all three weather scenarios: model 3.9, positions 1 to N, three-letter codes, one field across sections, win and podium chances 0 to 100 that sum to 100 and 300 within 0.5 per driver, podium at least win, qualifying grid served by the ridge with `champion_position` |
| After each Qatar checkpoint | The same checks pass |
| Friday to Sunday | No failed cron run (row W) |
| After the race | No target below 0 correlation (worse than a random order) at every checkpoint |

Any failure before Friday: roll the web and cron back to the `398120d6` deploy in Render, then find the cause. A failure from Friday on is reported to Tomasz: a rollback is a deploy, and nothing deploys mid-weekend unless he decides.

No accuracy threshold beyond that. One weekend cannot tell 3.9 from 3.7: live 2026 race correlation ran from 0.014 (Monaco FP3) to medians of 0.53 to 0.73 per checkpoint, while 3.9 moved replay race correlation by +0.007. No 2026 weekend was below 0 at every checkpoint; Monaco, the worst, stayed between 0.014 and 0.234.

Checked on 3.7 on 2026-11-20: Las Vegas and São Paulo pass everything except the ridge, which 3.7 does not have. São Paulo FP3 and Q also served VER at 72% to win and 12% to finish on the podium, the podium smoothing removed in 3.9 (entry 2026-11-15); 3.9 counts both from the same ranked draws. Qatar PRE fails on model version and ridge until the push.

A rollback loses no state. 3.9 adds `current_season_performance_rounds` beside each team's live form list; 3.7 leaves the key alone, and when it appends a score without a round 3.9 drops the rounds and weights by list order, as it already does for the unlabelled 2026 lists in production.

## 2026-11-20: sprint qualifying results from OpenF1 first (correctness fix)

Not a model change on the replay. FastF1 builds a sprint qualifying order from lap times, and at 2 of 6 2026 sprint weekends it missed steward deletions: Miami had Albon P14 (official P19, his SQ2 laps deleted) and Singapore Pérez P22 (official P20). OpenF1's classification matched formula1.com at both, all positions. Production stored and learned from the FastF1 order; the replay already read OpenF1, because without an F1 TV login FastF1 has no sprint qualifying.

Now `fetch_actual_session_results` and the updater's `load_competitive_session` take sprint qualifying from OpenF1 first and fall back to FastF1 when OpenF1 is closed (`openf1.CLASSIFICATION_FIRST`). No 2026 sprint weekend is left, so nothing served changes before 2027. Replay roots stay valid.

The stored Miami and Singapore rows are still the FastF1 order. Against the official order the four scored sprint qualifying forecasts move by 0.09 to 0.18 MAE (Miami FP1 3.27 to 3.45, PRE 3.00 to 2.91; Singapore FP1 2.09 to 2.18, PRE 2.55 to 2.64). Open: correct them in place, or as a marked correction record once row 21 exists. The export of 2026-11-20 keeps the stored values either way.

## 2026-11-21: 2027 prospective protocol, set on 2026-11-21 (plan row 23)

Drafted by an agent; Tomasz set all five choices on 2026-11-21. In force from the first 2027 forecast. It fixes, before the first 2027 forecast, what counts as the record, what the champion is compared with and when a verdict is called. The 2026 numbers size it; they do not show that 2026 parameters carry into 2027.

**What counts**

1. Only `forecast_record` rows (migration 007). A weekend without rows is never scored later from another store.
2. Per target, checkpoint and weather scenario, the scored row is the newest one issued before its information cutoff. The rows it `replaces` stay, unscored.
3. The cron serves two scenarios, `dry` and `rain` (shown as wet); `mixed` was dropped on 2026-11-21. The scored scenario follows the target session by a fixed rule: `rain` when any driver set a timed lap on intermediate or wet tyres (FastF1 lap compounds, OpenF1 stints when FastF1 has none), otherwise `dry`. A session with neither source is scored `dry` and flagged. Nobody judges the weather after the race.
4. Results are the official classification, from the result rows of row O07 (sprint qualifying from OpenF1 first, entry 2026-11-20). A corrected result is a new marked row; both scores are kept.

**Champion**

Frozen when the cron switches to 2027 (runbook step 2, plan row 26). Recorded in this entry at the freeze, not before: git commit, model version, and the `config/default.yaml` and learning-state hashes after the 2027 seed, as `get_artifact_versions` reports them. Today that would be 3.9.

A later change becomes champion only through the measurement protocol above (replay arm, seed floor, verdict), deploys between weekends and is followed by `scripts/check_served_forecasts.py`. Every row carries its model version. A new champion starts its own verdict from its first scored weekend; a change never rewrites an earlier row.

**Compared with**

The naive forecast: the most recent official result of the same kind issued before the forecast's information cutoff. Qualifying and sprint qualifying compare with the last one-lap session (Q or SQ); the Grand Prix and the sprint with the last race (GP or sprint). Drivers missing from it follow in the champion's order, as in `previous_event_order`. The 2027 opener compares with the 2026 Abu Dhabi results (same regulations), so round 1 counts too.

Why not the same target, as `previous_event_order` does: for the sprint race that is the previous sprint, often five weeks old. On the 3.9 replay it is the weaker baseline. Sprint race correlation, 5 weekends: champion 0.768, last sprint 0.681, last Grand Prix 0.752 (seed 42; seed 43 the same to 0.01). Against the last Grand Prix the champion's margin falls from +0.09 to +0.02. Sprint qualifying barely moves (last SQ 0.839, last Q 0.830, champion 0.883).

Other challengers are reported, never decisive: their forecasts sit in the mutable `prediction` artifact, not in the record.

**Metrics**

Primary: Spearman correlation per checkpoint. A weekend's value is the mean over its scored checkpoints of champion minus naive. Secondary, reported: MAE in places, win and podium Brier.

**Verdict, champion against naive, per target**

Checked after every compared weekend from the 4th. A one-sample t-test of the weekend values so far against zero: `better` when p is 0.0082 or less and the mean is above zero, `worse` when p is 0.0082 or less and the mean is below zero. Until then the page and the report show the running margin and the weekend count, labelled provisional, from the first compared weekend. A season that ends without a verdict is `noise`. A verdict stands for that champion's season.

The threshold keeps false verdicts at 5% per target per season with up to 24 looks: 60,000 simulated seasons with no difference, 4.8% with normal weekend values, 3.3% with heavy tails (t, 3 degrees of freedom). Using p below 0.05 at every look would give 24%. The same rule covers all four targets, sprint qualifying included, so no target needs sizing before its verdict.

Sizing on the 3.9 replay (`C38_floor_off_s42` / `_s43`, naive = same target, 4,000 simulated seasons per row for the median):

| Target | Weekends | Mean margin, seed 42 / 43 | sd | Verdict at weekend, replay order | Simulated median weekend |
|---|---|---|---|---|---|
| Qualifying | 16 | +0.088 / +0.085 | 0.093 | 15 / 15 | 10 |
| Grand Prix | 16 | +0.216 / +0.214 | 0.139 | 9 / 9 | 6 |
| Sprint qualifying | 5 | +0.062 / +0.065 | 0.082 | none in 5 | not sized |
| Sprint race | 5 | +0.082 / +0.089 | 0.094 | none in 5 | not sized |

Against the earlier draft (one look at 6 weekends) the rule is earlier on average and misses less: it reaches a verdict within the season in 97% of simulated seasons at the qualifying margin and 100% at the Grand Prix margin; one look at 6 reaches 47% and 86%. The replay's first weekends were weaker than its average, which is why the replay order lands later than the median.

The live record holds the naive beside the champion on 4 weekends only (United States to Las Vegas, models 3.4 to 3.7): Grand Prix correlation 0.820 against 0.779. At a +0.04 Grand Prix margin, 18% of simulated seasons reach a verdict within 24 weekends; `noise` is then the expected result, not a failure. At the replay's Grand Prix margin even one single look at 3 weekends gives p = 0.11, so no verdict at that margin comes before the 4th or 5th weekend.

**Coverage**

Decisive: the Likely range, the band the page shows, which claims 50%. A weekend's value is the share of drivers whose result fell inside it, minus 0.50. `too narrow` when p is 0.0082 or less and the mean is below zero, with the same t-test and looks as the verdict. Covering more than 50% is not a failure: whole-place ranges held 54 to 60% on the replay (ledger 2026-11-15). A `too narrow` verdict refits that target's table with `scripts/fit_race_band_quantiles.py` on the 2027 record and deploys it between weekends.

Reported, never decisive: p5 to p95 coverage against 90%, and the interval score (Gneiting and Raftery 2007; width plus a penalty for each miss) to compare versions.

**A `worse` verdict**

From the next weekend's PRE checkpoint, that target shows the naive forecast with the label "Model paused: it trailed repeating the last result over N weekends." The switch is a stored flag the cron reads, so it needs no deploy and never changes mid-weekend. The model keeps writing its forecasts to the record, unseen. The target returns only with a new champion that passes the measurement protocol; its verdict starts fresh. When the two models are equal, a false `worse` happens in under 2.5% of seasons per target.

**Rollback**

The 2026-11-20 trigger stays the only automatic rollback, and the `worse` switch the only automatic change to what is shown: `check_served_forecasts.py` after every deploy and checkpoint; a failure before a weekend rolls back to the previous deploy, from Friday on it goes to Tomasz.

**Choices**

| # | Choice | Set |
|---|---|---|
| 1 | Scored scenario | the observed one, by the tyre rule above; `mixed` dropped (Tomasz, 2026-11-21) |
| 2 | When a verdict is called | after every compared weekend from the 4th, p of 0.0082 or less (Tomasz asked for the earliest valid one) |
| 3 | Coverage | the shown Likely range, `too narrow` is decisive (Tomasz, 2026-11-21) |
| 4 | A `worse` verdict | the target shows the naive forecast, labelled, until a new champion passes (Tomasz, 2026-11-21) |
| 5 | Sprint qualifying | same verdict rule as the other targets (Tomasz asked for one that needs no later fix) |

The opener's sprint p5 to p95 is unwidened while production holds 0 sprint residuals (`LIMITATIONS.md` section 8); Tomasz chose the sprint-only rebuild (`scripts/rebuild_learning_state.py --sprint-only`) on 2026-11-21, so this lifts once he applies it.

## 2026-11-21: line-up from the session entry list (correctness fix, plan row 24)

Not a model change. For the current season `get_lineups` read `data/current_lineups.json` plus swaps typed into the admin page. From FP2 on (sprint qualifying on a sprint weekend) it now seats the drivers entered in the latest session before the checkpoint: FastF1 first, OpenF1 when FastF1 has none. Swaps are one for one per team and go through the admin path (`swap_drivers`); an admin entry still applies last, so it overrides the list. PRE and FP1 keep the configured line-up: FP1 lists rookies who drive only that session.

Every 2026 weekend through Las Vegas, read on 2026-11-21:

| Round | Entry list seats | Stored admin entry |
|---|---|---|
| 12 Dutch | LAW at Red Bull, TSU at RB, HAD out | none: the admin editor came on 2026-09-02 (`801e4eaf`), after the weekend |
| 13 Italian, 14 Spanish | the same chain | the same chain |
| 19 Mexico City | HIR for OCO | the same |
| 20 São Paulo, 21 Las Vegas | CAM for OCO | the same |

The other 15 weekends do not change. HIR and CAM are in every session of their weekends, FP1 to the race, so they were race substitutes, not practice outings.

Replay: the replay reads no stored admin entry, so roots built before this seat HAD at Red Bull and leave TSU out at rounds 12 to 14 at every checkpoint (`C38_floor_off_s42`, FP1 of all three). From now on those weekends are right from FP2; PRE and FP1 stay wrong in the replay. `C38_floor_off` and older roots therefore predate this fix at 3 weekends; a baseline rebuilt on today's code includes it.

## 2026-11-22: 2027 protocol thresholds corrected; naive and tyre rule checked (plan row 45)

Drafted by an agent on 2026-11-22. Supersedes the threshold and the sizing of the 2026-11-21 protocol entry; its other rules stand. Choice 2 keeps its intent, the earliest valid verdict: 0.0082 is not valid on the series that drift.

**Thresholds in force**

| Series | Null | p at or below | False verdicts per series per season |
|---|---|---|---|
| Grand Prix and sprint margins | independent weekends | 0.0079 | 5.00% |
| Qualifying and sprint qualifying margins | drifting: AR(1), autocorrelation 0.66 | 4.9e-6 | 4.99% |
| Likely range coverage, every target | drifting | 4.9e-6 | 4.99% |

`scripts/calibrate_protocol_threshold.py`, 400,000 simulated seasons per null, looks at weekends 4 to 24, champion and naive exchangeable. A false `worse` is half of each rate.

Why it changed:

1. 0.0082 came from 60,000 seasons. 1,000,000 give 5.17% at 0.0082 and 5.00% at 0.0079.
2. The 2026 weekend series are not independent. A t-test that assumes they are calls false verdicts far above 5% when weekends drift: 17% at autocorrelation 0.3, 51% at 0.66. An alternating series only lowers it (0.27% at -0.7). Newey-West (lag 1) does not fix it: 39% at 0.6 and the same p.

Lag-1 autocorrelation on the 3.9 replay, 16 or 17 weekends, seed 42 / 43 (16 independent values give -0.53 to +0.42, 95%):

| Series | Raw | Linear trend removed |
|---|---|---|
| Grand Prix margin | -0.69 / -0.68 | -0.68 / -0.67 |
| Qualifying margin | +0.61 / +0.57 | +0.46 / +0.41 |
| Qualifying coverage | +0.41 / +0.38 | +0.43 / +0.39 |
| Grand Prix coverage | +0.24 / +0.30 | +0.15 / +0.26 |

The drifting null's 0.66 is the autocorrelation whose 16-weekend samples average 0.48, above the worst detrended series (0.46): a short series understates it. The qualifying trend (+0.010 a weekend, p = 0.04) is the champion's lead growing, so it belongs to the alternative, not the null. Both nulls are symmetric, as a margin is when champion and naive are exchangeable and coverage is at its 50% claim.

Residual risk, false verdicts at 4.9e-6: 17.7% if 2027 weekends drift at 0.8; 16.6% at 0.66 with skewness 1.75, which is what the 2026 sample skewness (up to 0.84) implies if it were noise. A later first look for drifting series does not help (threshold 5.0e-6 from weekend 4, 6.3e-6 from weekend 12, same median verdict weekend), so every series starts at the 4th.

**Sizing against the same-kind naive**

`C38_floor_off_s42` / `_s43`, cutoffs from `compute_information_cutoff_at`. Simulated: 40,000 seasons at the seed 42 mean and sd, with the null's dependence (race targets also at -0.69), over the 2027 calendar: 24 Grands Prix, 10 sprint weekends.

| Target | Weekends | Mean margin, s42 / s43 | sd | Replay verdict | Simulated: verdict in season, median weekend |
|---|---|---|---|---|---|
| Grand Prix | 16 | +0.209 / +0.207 | 0.144 | `better` at 10 / 10 | 100%, 7 |
| Qualifying | 16 | +0.074 / +0.071 | 0.089 | none | 38%, 17 |
| Sprint qualifying | 6 | +0.055 / +0.055 | 0.060 | none | 6%, 9 |
| Sprint race | 6 | +0.043 / +0.048 | 0.151 | none | 2 to 6%, 6 to 7 |

At half the Grand Prix margin (+0.105) a verdict comes in 81 to 86% of seasons, median weekend 13 to 14; at half the qualifying margin in 13%. Sprints report the provisional margin; a verdict there is not expected within a season.

The same-kind naive is the stronger baseline: against the same-target naive of the 2026-11-21 sizing the qualifying margin falls from +0.088 to +0.074 and the sprint race from +0.082 to +0.043. The module's Spearman equals `compute_prediction_accuracy` at every replay checkpoint.

Coverage gives no verdict on the replay: qualifying +0.085 / +0.090 (wider than claimed), Grand Prix +0.046 / +0.038. A range that covers 40% instead of 50% (sd 0.11) is called `too narrow` in 43% of seasons, median weekend 16.

**Tyre rule on every scored 2026 session through Las Vegas**

54 sessions, all 54 with compounds (FastF1, or OpenF1 stints). 5 are `rain`:

| Round | Session | Laps on wet tyres | Drivers | Rain flag share |
|---|---|---|---|---|
| 5 Canada | Race | 14 | 7 | 0% |
| 16 Bahrain | Race | 107 | 15 | 31% |
| 17 Singapore | Sprint | 214 | 15 | 16% |
| 20 São Paulo | Qualifying | 295 | 22 | 66% |
| 20 São Paulo | Race | 494 | 21 | 4.4% |

The rain sensor (`classify_session_weather`: over 5% of weather samples with Rainfall) gets 5 of 54 wrong. It calls Canada (a damp start, laps 1 to 3 on intermediates) and the São Paulo race dry, and the Dutch sprint (9%), qualifying (6%) and race (17%) not dry, though every timed lap there was on slicks. No 2026 session turned on one driver's gamble.

**Built, not wired**

`src/analysis/prospective_protocol.py` (naive, Spearman, coverage, weekend value, verdicts, the two nulls and their critical t; no scipy, so the cron can load it) and `src/data/session_conditions.py` (the tyre rule; it raises when OpenF1 cannot be reached, so nothing is scored from a guess). 14 deliberate breaks of the code each fail a test. Still to build (plan row 45, after O07 writes result rows live): scoring each weekend into the record, the provisional label on the page and the stored `worse` flag.

| # | Choice | Set |
|---|---|---|
| 2 | When a verdict is called | after every compared weekend from the 4th: p of 0.0079 or less for Grand Prix and sprint margins, 4.9e-6 for qualifying and sprint qualifying margins and for coverage |

## 2026-11-22: earlier seasons do not carry into 2026 qualifying (plan row CH, sizing, no arm)

Sizing only, so no arm follows. `scripts/probe_history_carryover.py`, official qualifying times from FastF1, walk-forward. 2023 into 2024 and 2023 to 2024 into 2025 are the positive controls within one rule set; 2026 is the target. Every p is two-sided, 1,000 null draws.

**Car x track** (Tomasz's idea, 2026-10-18). A team's residual at a circuit: its gap to the fastest team in % of pole, minus its car pace. Set against its mean residual at the same circuit in the history seasons. Null: its residual at another circuit.

| Target, from | Team rows | Corr | Null 95th | p | Walk-forward R2 |
|---|---|---|---|---|---|
| 2024, from 2023 | 167 | +0.305 | 0.165 | <0.001 | +0.088 |
| 2025, from 2023 and 2024 | 189 | -0.031 | 0.153 | 0.70 | -0.043 |
| 2026, from 2023 to 2025 | 135 | +0.071 | 0.168 | 0.42 | -0.035 |

It carried once in the old rules and failed the next year. Across the 2026 break it is noise and hurts as a predictor. The 2026 traits fit in the champion (R2 0.068, ledger 2026-10-18) stays the only car x track term. Not tested: pooling similar circuits by track profile, which needs 2023 to 2025 telemetry; with same-circuit history at noise it does not earn the build.

**Driver.** A driver's teammate gap: best lap minus the team mean, % of pole. Candidates from history: the mean teammate gap (shrunk by 2 sessions of zero) and qualifying sessions entered. Benchmark: the earlier target-season gap, shrunk the same way, which the champion's driver term already holds.

| Target | History gap corr, all / races 1 to 4 | Sessions entered corr | R2 earlier gap / with history as prior, all | Same, races 1 to 4 |
|---|---|---|---|---|
| 2024 | +0.400 / +0.440 | -0.111 (p 0.046) | 0.185 / 0.197 | 0.134 / 0.127 |
| 2025 | +0.382 / +0.501 | -0.145 (p 0.027) | 0.267 / 0.287 | 0.150 / 0.266 |
| 2026 | +0.154 (p 0.012) / +0.251 (p 0.24) | -0.051 (p 0.54) | 0.047 / 0.033 | -0.082 / -0.225 |

Within one rule set a driver's history is a good prior, best before the season has data (2025, races 1 to 4: R2 0.150 to 0.266). Across the break it hurts: 2026 teammate gaps are far less predictable (R2 0.047 against 0.19 to 0.27) and the history prior lowers that further. Experience adds nothing in 2026.

What follows:

1. Row CH closes: neither part earns an arm for 2026.
2. 2027 keeps the 2026 rules. The rollover seed already carries 2026 car and driver state into 2027 (`1557e05f`); on the old-rules controls that is the right prior for the first races.
3. Row 15: 2023 to 2025 teammate gaps are no better a 2026 driver prior than zero, so a re-seed with the car removed cannot lean on them.

## 2026-11-22: race passes read tyre state; arm `C39_tyre_pass` with its rule fixed before results (open risk B2, correctness fix)

The overtake score compares the two cars' base pace (`_get_traffic_overtake_effect` in `src/utils/lap_by_lap_simulator.py`). Their lap times also carry tyre wear and the fresh-tyre bonus, so a car lapping faster on fresher tyres scores no pace edge, fails the pass threshold and stays queued behind. The switch `baseline_predictor.race.overtake_pace_includes_tyres` (default off) adds this lap's wear and fresh-tyre bonus to the compared pace. Fuel is the same for every car on a lap and cancels.

Sizing, `scripts/probe_tyre_offset_passes.py`: 16 dry 2026 races through Singapore (Canada and São Paulo wet; the United States, Mexico City and Las Vegas laps are not in the local cache). Close pair-laps: adjacent, 1.2 s or less apart at the start of the lap, both laps green, no pit stop by either car, from lap 3. 3,115 pair-laps, 371 passes. Pace is each driver's median green lap in that race. Intervals from a race bootstrap, 1,000 resamples.

| Term in the pass odds | Worth, seconds of pace a lap | 95% interval |
|---|---|---|
| Follower on tyres 3+ laps fresher | 0.53 | 0.21 to 0.91 |
| Follower on tyres 3+ laps older | 0.08 | -0.24 to 0.40 |
| Each lap of offset, clipped to 10 | 0.042 | 0.012 to 0.083 |

Held-out log loss (each race predicted from the others): pace and gap 0.2514, adding the offset 0.2502 (per lap) or 0.2495 (3+ laps).

| Pass rate | Follower 0 to 0.3 s faster | 0.3 s or more faster |
|---|---|---|
| Tyres within 3 laps | 8.7% (462) | 20.5% (591) |
| Follower 3+ laps fresher | 23.5% (81) | 46.7% (227) |

The model's own deg slopes, 6 sampled 2026 races, are 0.035 to 0.081 s per lap of age, team deltas up to 0.017. That sits inside the measured price of a lap of offset, so the switch feeds existing lap-time terms into the pass score and adds no tuned constant.

Mechanism check, not a verdict: today's live state, real grids, 8 dry races (Bahrain, Spanish, Hungarian, Italian, Singapore, Belgian, Austrian, Dutch), 300 simulations, switch off then on.

- 62 of 176 served positions move. Mean move from the grid: 0.79 to 1.11 places; the races moved 2.57.
- Race correlation with the result: 0.795 to 0.785, lower at 6 of 8 races. The state has seen these races, so this is in-sample.
- The moves point weakly toward the result: sim median shift against the miss, corr +0.09. Grid 1 to 5 lose 0.75 places (sim median), grid 16 to 22 gain 0.50. By team the shift follows the measured deg delta: Ferrari +1.8 places, Haas -1.7.

Why it can still lean worse: each draw picks strategies at random (strategy choice does not use pace, plan row 4), so the simulated tyre offsets are drawn, not predicted.

Arm `C39_tyre_pass_s42` / `_s43`: today's code with the switch on, one line different (`data/historical_replay_arms/configs/C39_tyre_pass.yaml`). Baseline and seed floor: `C39_lineup_s42` / `_s43` (plan row 24) on the same commit, switch off. All four `--through-round 21`.

Rule, fixed before results. The arm adds no layer and no tuned constant: one term changes source, like arm K (2026-10-02), which shipped on correctness.

1. Health: every weekend learned and 0 forecasts off the clock, on all four roots.
2. Isolation: main and sprint qualifying identical to `C39_lineup` at every checkpoint. The switch only touches the race simulation.
3. Adopt as 3.10 on correctness when, on both seeds, none of these is `worse`: Grand Prix correlation, Grand Prix MAE, sprint correlation; and misses of 10+ do not rise on both seeds.
4. Any of those `worse` on either seed: reject. The switch stays off and B2 waits for strategy choice from pace (plan row 4), when the offset is predicted rather than drawn.
5. Step 1 or 2 fails: no verdict; fix the cause and rerun.

Reported, not decisive: mean move from the grid against the races, p5 to p95 and likely-range coverage, Grand Prix win and podium Brier.

## 2026-11-23: serving fixes before the Qatar push (correctness fixes, no model change)

Las Vegas 2026 served its FP2 forecast through FP3, qualifying and the race. An admin penalty for `BER` (BEA mistyped) made `apply_grid_penalties` raise in every cron run from 2026-11-21 00:11 UTC. Each run logged `partial_success` and raised no alert. Six fixes, each with a test that fails without it:

| Fix | Before | After |
|---|---|---|
| Penalty save (admin) | any code stored | a code outside the race line-up is refused with an error |
| Penalty apply | unknown code raised, race not computed | unknown code skipped, `grid_penalty_unknown_driver` alert, other penalties apply |
| Race not computed | warning in the log only | `warmup_race_failed` alert |
| Entry-list line-up | a FastF1 `NaN` code would be seated as `NAN` (one São Paulo 2026 Q load named CAM `nan`, ledger 2026-11-20) | a list with any code that is not three capital letters is refused, OpenF1 tried, a bad list never cached |
| OpenF1 results | a part-published classification was renumbered from 1 | positions must run 1 to k, else `OpenF1Unavailable` |
| Forecast record | written only when the payload was computed | also offered on a reused payload; the writer skips identical content |

`check_served_forecasts.py` now also fails when a payload has no starting grid or qualifying grid, PRE is not served, or a served checkpoint lacks one of `dashboard.prediction_precompute.weather_scenarios` (dry and rain; the 2026-11-20 rule said three scenarios before `c22a848a`).

No replay needed. The replay reads no admin penalty: its store is file-only under the replay root and `config/default.yaml` has no `grid.penalties`. The entry-list check changes a line-up only when a code is malformed; the local FastF1 cache has all 22 codes at São Paulo and Las Vegas, FP2 to R, checked 2026-11-23.

## 2026-11-24: Codex fixes 3, 6, 7 and 8, replay guard, investigation backtest script (correctness fixes, no model change)

A Codex review of the Qatar push rated four bugs "fix before 2027". Each fix has a test that fails without it:

| Fix | Before | After |
|---|---|---|
| Admin swap against the entry list (Codex 6) | an entry list that put someone else in the swapped seat (Haas `BEA, HIR` against a saved `OCO` to `CAM`) failed the saved map's validation, so the swap never applied | the admin swap is keyed to the configured seat; an entry-list swap that touches the same seat or driver is skipped, so the admin swap wins |
| Late session (Codex 3) | a session with no telemetry yet when a later one landed (FP1 after FP2) was skipped for good | it is retried without alerts for 6 hours from the first miss, then skipped |
| Forecast record (Codex 7) | forecasts A, B, then A again stored A and B only, so the latest record read B | the writer inserts; migration `008` stores the returning A as a third row. Before `008` it is counted in `forecast_record_duplicate_total` and skipped; any other database error raises |
| 2027 naive (Codex 8) | a correction issued after the cutoff could reach the naive | each `OfficialResult` carries `issued_at`; only results issued by the cutoff count |
| Replay plan | a session missing from the local FastF1 cache at start was left out without a word (first C39 roots: seed 42 missed 9 sessions, seed 43 missed 3, kept as `*_cachegap`) | the replay refuses to start and names each missing session; only the last weekend may be partial, and only without `--through-round` |

`scripts/investigation_backtest.py` (plan row 33) is built and tested on synthetic data only. It has not run on real data. Its bar goes in this ledger before it does.

No replay needed. The replay has no admin swap (`grid.substitutions: {}`, no stored substitution in the replay roots, checked 2026-11-24), so its line-ups do not change. The late-session rule lives in the cron's update flow, the naive scores 2027 only, and the guard only refuses to start.

## 2026-11-25: ridge form counts every earlier result; checker skips dropped scenarios (correctness fixes, no model change)

Live Qatar PRE put teammates side by side for 9 of 11 teams. Real 2026 qualifying did it for 37% of pairs over 17 rounds (1 to 8 of 11 per weekend); replay PRE forecasts for 42 to 45%.

Cause: the ridge built recent form (`drv_q_mean3`, `team_q_mean3`, `drv_vs_mate_q`) only from weekends with a saved last pre-qualifying forecast. Live has none for Japan, Mexico City (FP3 lost to the OCO to HIR swap) and Las Vegas (frozen at FP2 by the `BER` penalty), so Qatar's form came from Singapore, the US and São Paulo. Rebuilt read-only from production, the old code gives the served order exactly; the fixed code gives 5 of 11.

| Fix | Before | After |
|---|---|---|
| Ridge recent form | weekends with an FP3 (sprint: SQ) forecast only | every earlier weekend with a qualifying result; a training row still needs the forecast |
| `check_served_forecasts.py` | a stored row of a dropped weather scenario failed the check (Qatar's 3.7 `mixed` PRE of 2026-11-23) | listed as `skip`; only `dashboard.prediction_precompute.weather_scenarios` is checked |

No replay change: a complete replay saves the training forecast at every weekend (`C38_floor_off_s42`: 17 of 17), so old and new form are the same there. The void `*_cachegap` C39 roots miss some through their missing sessions; check the C39 reruns before their verdict. The lap-time challengers share the skip; they are shadow-only and left as is.

Open for 2027, found the same day: live never captures Q or R car snapshots. `SessionDetector` lists FP1 to FP3 (sprint: FP1, SQ, Sprint), while the capture has expected Q and R since `6989c6a9` (2026-03-11). Live state stops before Q at every weekend since Japan; the replay captures both. Every replay verdict so far measured a system that learns from Q and R, and live does not. Tomasz, 2026-11-25: fix for 2027.

## 2026-11-26: tyre-aware pass score rejected (arm `C39_tyre_pass`, open risk B2); entry-list line-up checked on the round 21 replay (plan row 24)

Verdict: `worse`, by rule 4 of 2026-11-22: Grand Prix correlation is `worse` on seed 42. The switch stays off; B2 waits for strategy choice from pace (plan row 4).

Roots: `C39_lineup_s42` / `_s43` (baseline and seed floor) and `C39_tyre_pass_s42` / `_s43`, all on `0bab4fd3`, `--through-round 21`. Seed 43 of both arms was rerun from scratch on 2026-11-26: the PC slept at 23:20 and Windows Update rebooted it at 05:20. Seed 42 had finished at 22:27.

| Rule step | Seed 42 | Seed 43 |
|---|---|---|
| 1. Health | 21 of 21 learned, 0 off the clock, both arms | the same |
| 2. Isolation, main and sprint qualifying | identical at 90 of 90 | identical at 90 of 90 |
| Grand Prix correlation | 0.6656 to 0.6607, -0.0050 [-0.0113, -0.0002], better/worse/tied 33/51/15: `worse` | 0.6643 to 0.6603, -0.0040 [-0.0086, +0.0002], 32/48/19: `unresolvable` |
| Grand Prix MAE | 3.6765 to 3.7085: `unresolvable` | 3.6815 to 3.6960: `unresolvable` |
| Sprint correlation | 0.7820 to 0.7830: `unresolvable` | 0.7887 to 0.7862: `unresolvable` |
| Grand Prix misses of 10+ | 163 to 168 | 166 to 166 |

Seed floor, `C39_lineup_s42` against `_s43`: Grand Prix correlation -0.0014 [-0.0049, +0.0027], qualifying correlation -0.0022 [-0.0050, +0.0001], all `noise`.

Reported, not decisive:

| Metric | Seed 42 | Seed 43 |
|---|---|---|
| Mean move from the grid, 21 Q checkpoints (the races moved 3.08) | 0.74 to 0.75 | 0.76 to 0.77 |
| p5 to p95 coverage | 83.8% to 84.0% | 83.8% to 83.7% |
| Grand Prix win Brier | 0.0406 to 0.0406 | 0.0404 to 0.0406 |
| Grand Prix podium Brier | 0.0906 to 0.0925 | 0.0914 to 0.0934 |

Both seeds lean the same way: correlation down, MAE and podium Brier up. In the replay the switch moves cars 0.01 places more off the grid, against 0.32 in the in-sample check of 2026-11-22.

Line-up, plan row 24: `C39_lineup_s42` seats the drivers of the real qualifying at 35 of the 36 checkpoints from FP2 (sprint: SQ) to FP3. The other one is right too: Mexico City FP2 seats OCO, and the FastF1 cache lists Haas as HIR and BEA in FP1, OCO and BEA in FP2, HIR and BEA from FP3 to the race. This corrects one line of 2026-11-21: HIR did not drive every session of that weekend.

Next baseline: the `C39_lineup` pair. `46ac80f` and `6b6e3c94` change no replay output (entries 2026-11-24 and 2026-11-25), so it stands for today's code.

## 2026-11-27: DNF sampling and per-driver risk sized on the round 21 replay (plan row 12, sizing, no arm)

Not a model change. Steps 2 and 3 of row 12, measured on `C39_lineup_s42` / `_s43` (`0bab4fd3`): the Grand Prix forecast at each `Q` checkpoint, 21 races, 462 driver-races, labels complete (ledger 2026-11-22).

| Check | Seed 42 | Seed 43 |
|---|---|---|
| Mean DNF probability sampled, against the real rate 0.182 (84 of 462) | 0.170 | 0.169 |
| Pooled Brier, per-driver risk | 0.1482 | 0.1471 |
| Pooled Brier, flat rate from earlier races (0.17 at round 1) | 0.1503 | 0.1503 |
| Difference, 95% CI by race (4,000 resamples) | -0.0022 [-0.0078, +0.0035] | -0.0032 [-0.0091, +0.0027] |
| Races where per-driver risk scores better | 13 of 21 | 11 of 21 |

Step 2: the sampled rate sits 0.012 per driver-race under the real one, 0.26 retirements a race. `dnf_season_calibration_multiplier` 1.415 was fitted on 12 rounds at 0.201; refitted on 21 it would be about 1.415 x 0.182 / 0.170 = 1.51. Too small to move the finish order beyond the seed floor, so no arm. The refit belongs in the January runbook (plan row 26), as its config comment asks for each new season.

Step 3: per-driver risk now leans better than a flat rate on both seeds, unlike the 2026-09-20 check on incomplete labels, but both intervals straddle zero. `SHOW_DNF_RISK` stays off. Rescore on the 2027 record.

Row 12 closes. Row 14 no longer waits on it.

## 2026-11-27: ridge fitted only on features the checkpoint sees; arm `C39_ridge_seen` with its rule fixed before results (plan row RP, correctness fix)

The served qualifying ridge (3.8) trains on each earlier event's last forecast before qualifying (FP3, or SQ at a sprint), where practice features exist. At PRE no practice is visible, so both practice features are missing for every driver and the median stand-in adds the same amount to every score. The order then comes from the other weights, which were fitted beside practice, not without it. The switch `baseline_predictor.qualifying.ridge_drop_unseen_features` (default off) leaves out of the fit any feature missing for every driver at the checkpoint, so PRE is fitted without practice. FP1 to FP3 and SQ see practice and keep every feature, so the switch adds no layer and no tuned constant.

Arm `C39_ridge_seen_s42` / `_s43`: today's code with the switch on, one line different (`data/historical_replay_arms/configs/C39_ridge_seen.yaml`). Baseline and seed floor: `C39_lineup_s42` / `_s43` (switch off is the same code path). All four `--through-round 21`. Scored with `compare_replay_arms.py --checkpoints PRE`, because the switch moves only PRE. The baseline pair's own PRE floor: main qualifying correlation CI [-0.0085, +0.0014].

Rule, fixed before results:

1. Health: every weekend learned and 0 forecasts off the clock, on all four roots.
2. Isolation: main qualifying identical to `C39_lineup` (same seed) at every checkpoint but PRE, and sprint qualifying identical everywhere. The ridge serves from the fifth event, so PRE differs from round 5 on.
3. Adopt as 3.10 on correctness when, on both seeds at PRE, none of these is `worse`: main qualifying correlation, main qualifying MAE, Grand Prix correlation.
4. Any of those `worse` on either seed: reject. The switch stays off.
5. Step 1 or 2 fails: no verdict; fix the cause and rerun.

Reported, not decisive: the same metrics over every checkpoint, Grand Prix misses of 10+, PRE qualifying movers.

## 2026-11-27: live form without rounds never beats saved results (correctness fix, no arm)

The field reads current-season form from one source: live updater scores, saved results or replayed results, whichever covers more races before the target. Production 2026 stores 33 live entries per team after 21 races, without rounds (early runs took the same race more than once). Without rounds the list is cut by order, so it serves early-season form. At Abu Dhabi (round 23) it covers 22 races against 21 saved results until Qatar's are stored, so it wins: Mercedes 0.925 against 0.856 from saved results (about 0.27 s a lap on the race mapping), Aston Martin 0.122 against 0.177, and RB with Alpine and Haas with Williams swap places. Qatar sat on a 231 to 231 tie.

Fix in `_resolve_field_observation_source`: a live list without rounds is used only when saved and replayed results hold no observation. Live lists with rounds keep the coverage rule.

Check on production data, every race in the 2026 order map: 22 of 24 identical; Abu Dhabi and Emilia Romagna (round 24 in the map) move from live to saved. Replay roots store rounds (`C39_lineup_s42`: one labelled entry per race), so no replay root changes and arm comparisons stand. Goldens pass. `test_live_form_without_rounds_never_beats_saved_actuals` fails on the old code.

## 2026-11-27: team form from lap-time margins sized, no arm; the qualifying mapping is too flat (plan row 14, sizing)

Not a model change. `scripts/probe_team_form_construct.py` on production data: 21 races with stored qualifying gaps (`car_track_traits`), green-flag race pace (`team_race_pace`) and saved results. Walk-forward: each target race sees only earlier races, with the served recency weights (round ^ 0.3) and the served 0.3 / 0.7 qualifying and race blend. Gaps are to the field median. 95% CI by race, 4,000 resamples. Baseline: the served construct, ranks of classified positions.

Team order at the next race, mean correlation, rounds 5 to 21 (17 races); differences against position rank:

| Target | Position rank | Lap-time rank | Lap-time margin | Served strength |
|---|---|---|---|---|
| Race pace gap | 0.910 | -0.002 [-0.008, +0.003] | +0.008 [-0.012, +0.026] | -0.002 [-0.006, +0.002] |
| Finish position | 0.802 | -0.004 [-0.030, +0.021] | -0.000 [-0.019, +0.019] | -0.001 [-0.006, +0.003] |
| Qualifying gap | 0.898 | +0.000 [-0.006, +0.006] | +0.014 [-0.000, +0.028] | -0.004 [-0.008, -0.000] |

From round 2 (20 races) margins resolve on qualifying gap only, +0.020 [+0.005, +0.035]; race pace +0.014 [-0.004, +0.032]; served strength on qualifying gap -0.008 [-0.018, -0.001].

One line per construct fitted on earlier races, as the seconds mapping does, scored within each later race (R squared, rounds 5 to 21). The last column keeps the served mapping's slope:

| Target | Position rank | Lap-time rank | Lap-time margin | Served strength | Served strength, served slope |
|---|---|---|---|---|---|
| Race pace gap | 0.735 | 0.733 | 0.749 | 0.726 (4.63 s/unit) | 0.722 (3.93 s/unit) |
| Finish position | 0.645 | 0.655 | 0.616 | 0.647 | |
| Qualifying gap | 0.704 | 0.705 | 0.722 | 0.701 (4.33 s/unit) | 0.609 (2.73 s/unit) |

Margin minus position rank: race pace +0.014 [-0.024, +0.044], finish position -0.029 [-0.062, +0.008], qualifying gap +0.018 [-0.006, +0.042]. Served slope minus position rank on qualifying gap: -0.095 [-0.120, -0.071].

1. Lap-time margins: no lead at the next race on any target. The +0.157 and +0.122 R squared of 2026-09-07 do not reproduce walk-forward. The qualifying lead sits where the ridge already reads measured gaps (`team_quali_gap_s`), and the ridge serves main qualifying from round 5. No arm.
2. Saturation (the fastest team always 1.0): covered by 1, ranks predict as well as margins.
3. Double shrink toward the preseason prior: served strength trails unshrunk ranks by 0.002 to 0.009 R squared, inside noise. No arm.
4. Race mapping: 3.93 s/unit served against 4.63 refitted, 0.004 R squared. No change.
5. New lead, the qualifying mapping. Fitted on matched teammate laps against each session's own rank, it gives 2.73 s/unit; served strength against measured qualifying gaps needs 4.2 to 4.6 at every round from 5 to 21. The champion's qualifying score adds this team term to the track-trait and practice terms, which are fitted on measured gaps, and to driver seconds, so team gaps come out about 37% flat beside them. It reaches sprint qualifying (champion-served), main qualifying rounds 1 to 4, the ridge's `champion_q` feature and the grids those set. Next: an arm with its rule fixed first (plan row QM).

Row 14 closes.

## 2026-11-27: qualifying team seconds from measured gaps; arm `C39_quali_slope` with its rule fixed before results (plan row QM)

Sized in the row 14 entry above, item 5. The switch `baseline_predictor.qualifying.team_seconds_slope_from_gaps` (default off) replaces the qualifying mapping's slope (2.73 s/unit) with one fitted at each forecast on earlier races only: each race's measured qualifying gaps to the field median against the strength the predictor served for that race. It needs three earlier races, so rounds 1 to 3 keep the mapping. On production data it gives 4.70 at round 4, 4.29 to 4.51 from round 8 to 16 and 4.32 at Qatar, in about 0.3 s per race. The fit pairs gaps with PRE strength; at FP1 to FP3 and SQ the served strength also blends practice ranks, so the slope fits PRE exactly and the practice checkpoints approximately.

The protocol's scaled-constant check: a fixed 4.3 would be fitted on the season the replay then scores (look-ahead). The switch is that constant refitted race by race, so the arm is the check.

Arm `C39_quali_slope_s42` / `_s43`: the switch on, one line different from its baseline config. Baseline and seed floor: `C39_lineup_s42` / `_s43` if RP is rejected; `C39_ridge_seen_s42` / `_s43` if RP is adopted, and then the arm config also carries `ridge_drop_unseen_features: true`. All four `--through-round 21`, scored over every checkpoint.

Reach: sprint qualifying (champion-served, 6 weekends), main qualifying at round 4 (the ridge serves from the fifth event), the ridge's `champion_q` feature from round 5, and the sprint and Grand Prix grids these set. The sprint resolves least, so `unresolvable` is a likely outcome.

Rule, fixed before results:

1. Health: every weekend learned and 0 forecasts off the clock, on all four roots.
2. Isolation: every target identical to the baseline (same seed) at every checkpoint of rounds 1 to 3.
3. Adopt when, on both seeds, main qualifying correlation or sprint qualifying correlation is `better`, and on neither seed is any of these `worse`: main qualifying correlation, sprint qualifying correlation, Grand Prix correlation, sprint race correlation.
4. Any of those `worse` on either seed: `worse`, the switch stays off. Otherwise without a `better`: `noise` or `unresolvable`, the switch stays off.
5. Step 1 or 2 fails: no verdict; fix the cause and rerun.

Reported, not decisive: PRE alone, main qualifying MAE, Grand Prix misses of 10+.

## 2026-11-27: a replay waits out a live session instead of stopping (tooling, no arm)

Both `C39_ridge_seen` seeds stopped at round 10 (Belgian Grand Prix) at about 13:00 UTC, when OpenF1 closed for Qatar FP1. `replay_historical_checkpoints.py` now lets each OpenF1 request wait up to 6 hours for the lock to lift, asking once per 5-minute lock period. Web and cron still fail fast. Data and outputs do not change, so roots built before and after compare as before. This replaces the 2026-11-13 rule "Do not run a replay during a live session".

## 2026-11-28: the ridge fitted only on features the checkpoint sees is adopted for 3.10 (arm `C39_ridge_seen`, plan row RP)

Verdict: adopt on correctness, by rule 3 of 2026-11-27. At PRE, no gate metric is `worse` on either seed. Rule 2 failed as worded; Tomasz approved amending it after the results (see below). `ridge_drop_unseen_features` turns on in 3.10.

Roots: the candidate is `C39_ridge_seen_s42` / `_s43` on `e9d7c642`. The baseline and seed floor are `C39_lineup_s42` / `_s43` on `0bab4fd3`. All four ran with `--through-round 21`. Every target is identical at rounds 1 to 5 on both seeds, so the commits between the two change no output before the switch acts.

| Rule step | Seed 42 | Seed 43 |
|---|---|---|
| 1. Health | 21 of 21 learned, 0 off the clock, both arms | the same |
| 2. Isolation | failed as worded, see below | the same |
| PRE qualifying correlation | 0.8356 to 0.8342, -0.0015 [-0.0039, +0.0011], better/worse/tied 6/11/4: `unresolvable` | 0.8326 to 0.8330, +0.0004 [-0.0026, +0.0037], 8/5/8: `unresolvable` |
| PRE qualifying MAE | 2.5883 to 2.6056: `unresolvable` | 2.5890 to 2.5669: `unresolvable` |
| PRE Grand Prix correlation | 0.6615 to 0.6679, +0.0064 [+0.0012, +0.0122], 10/5/6: `unresolvable` | 0.6559 to 0.6566, +0.0007 [-0.0068, +0.0083], 6/8/7: `unresolvable` |

Seed floor at PRE, `C39_lineup_s42` against `_s43`: qualifying correlation -0.0031 [-0.0085, +0.0014] and Grand Prix correlation -0.0056 [-0.0158, +0.0050], both `noise`.

Rule 2 as worded required main qualifying to be identical at every checkpoint except PRE. It moved at Barcelona FP1 (both seeds) and Las Vegas FP1 (seed 43). Both sessions were skipped (`skipped_sessions` in all four roots), so no driver had practice there. That is the case the switch is built for; the rule assumed every FP1 has practice.

Every checkpoint with practice is identical: FP1 19 of 19, FP2 15 of 15, FP3 15 of 15, SQ 6 of 6, and sprint qualifying 12 of 12. PRE is identical at rounds 1 to 4 on both seeds, because the ridge serves from round 5. Las Vegas FP1 barely ran, so a rerun would fail the old wording again.

Amended rule 2: identical wherever any driver has practice. The three moved FP1 checkpoints change qualifying correlation by -0.003 and -0.010 (Barcelona, seeds 42 and 43) and +0.001 (Las Vegas, seed 43).

Reported, not decisive. All of these are `unresolvable` (below the seed floor):

| Metric, all checkpoints | Seed 42 | Seed 43 |
|---|---|---|
| Qualifying correlation, 78 checkpoints | 0.8409 to 0.8404 | 0.8386 to 0.8386 |
| Grand Prix correlation, 99 checkpoints | 0.6656 to 0.6673 | 0.6643 to 0.6645 |
| Grand Prix MAE | 3.6765 to 3.6640 | 3.6815 to 3.6801 |
| Grand Prix misses of 10+ | 163 to 162 | 166 to 166 |
| p5 to p95 coverage | 83.8% to 84.1% | 83.8% to 83.8% |

The Grand Prix forecast also moves at 14 checkpoints (seed 42) and 5 (seed 43) where qualifying does not, all from round 6 on. [Likely] the switch reaches later weekends through learned state.

## 2026-11-28: blank FastF1 team names filled from OpenF1 (correctness fix, no arm)

FastF1 serves 2026 Barcelona FP1 with all 544 laps but every team name blank, in laps and results. Practice readers group laps by team, so every replay root skipped the session (`skipped_sessions`). Live reads the same FastF1 data, so it [Likely] lost the session too, at the FP1 checkpoint and in the FP blend; not checked on production data. OpenF1 has the full session with teams.

`openf1_session.fill_blank_teams` now fills lap team names from the OpenF1 entry list when every lap is blank. It runs at the three places that accept FastF1 laps: `get_session`, the practice update loader and the FP blend loader. It costs one OpenF1 request, only for a blank session. Checked on the cache: Barcelona FP1 now loads with 21 of 21 drivers filled and 11 teams updated (before: 0 mapped).

Replay effect: the FP1 update feeds the season state, so any checkpoint from round 7 (Barcelona) on can move. Roots built before this fix compare only with each other, and the next arm needs a rebuilt baseline.

The QM arm (rule of 2026-11-27) therefore gets a new baseline and seed floor, set before any QM result: `C40_base_s42` / `_s43`. That is this fix with `ridge_drop_unseen_features: true`, i.e. 3.10 before its version bump, which changes no output (config `data/historical_replay_arms/configs/C40_base.yaml`). The arm is `C40_quali_slope_s42` / `_s43`, one line different (`C40_quali_slope.yaml`). All four run with `--through-round 21`; the rule is otherwise unchanged. `C40_base` against `C39_ridge_seen` (same seed) also sizes this fix.

The other skipped session, Las Vegas FP1 (round 21), is genuine: OpenF1 has 20 laps in total (1 to 2 per driver) and no classification.

## 2026-11-30: arm `C40_quali_slope` verdict: `unresolvable`, the switch stays off (plan row QM)

Verdict: `unresolvable` by rule 4 of 2026-11-27. No gate correlation is `better` or `worse` on either seed. `team_seconds_slope_from_gaps` stays off.

Roots: the candidate is `C40_quali_slope_s42` / `_s43`, the baseline and seed floor `C40_base_s42` / `_s43` (entry of 2026-11-28), all four on the code of `019c4cfc` with `--through-round 21`. `_s43` was killed by a restart at 18 of 21 rounds and rerun from scratch with `--overwrite`.

| Rule step | Seed 42 | Seed 43 |
|---|---|---|
| 1. Health | 21 of 21 learned, 0 off the clock, both roots | the same |
| 2. Isolation, rounds 1 to 3 | 30 target checkpoints, full payloads, 0 differ | the same |
| Main qualifying correlation, 78 checkpoints | 0.8405 to 0.8412, +0.0006 [-0.0024, +0.0035], better/worse/tied 31/32/15: `unresolvable` | 0.8390 to 0.8384, -0.0006 [-0.0031, +0.0022], 30/32/16: `unresolvable` |
| Sprint qualifying correlation, 12 checkpoints | 0.8750 to 0.8821, +0.0070 [+0.0001, +0.0159], 7/3/2: `unresolvable` | 0.8757 to 0.8816, +0.0058 [+0.0026, +0.0094], 6/3/3: `unresolvable` |
| Grand Prix correlation, 99 checkpoints | 0.6669 to 0.6634, -0.0036 [-0.0076, +0.0003], 29/37/33: `unresolvable` | 0.6635 to 0.6635, +0.0001 [-0.0029, +0.0033], 33/36/30: `unresolvable` |
| Sprint race correlation, 18 checkpoints | 0.7820 to 0.7866, +0.0046 [-0.0034, +0.0127], 8/2/8: `unresolvable` | 0.7887 to 0.7803, -0.0084 [-0.0196, -0.0005], 2/8/8: `unresolvable` |

Seed floor, `C40_base_s42` against `_s43`: main qualifying correlation -0.0016 [-0.0044, +0.0009], sprint qualifying +0.0007 [-0.0051, +0.0071], Grand Prix -0.0035 [-0.0067, -0.0002], sprint race +0.0067 [-0.0028, +0.0179], main qualifying MAE -0.0029 [-0.0295, +0.0247].

Replays save sprint qualifying unscored, so its metrics were computed from the saved forecasts and actuals with `PredictionMetrics.calculate_prediction_target_metrics(..., is_sprint=True)` and judged with the compare script's own `analyze_arm` and `assign_verdicts`.

Reported, not decisive:

| Metric | Seed 42 | Seed 43 |
|---|---|---|
| Main qualifying MAE | 2.5087 to 2.5191: `unresolvable` | 2.5057 to 2.5455, +0.0397 [+0.0119, +0.0674], 17/29/32: `worse` |
| Main qualifying order-confidence Brier | +0.0105 [+0.0026, +0.0191]: `worse` | +0.0105 [+0.0019, +0.0191]: `worse` |
| Sprint qualifying MAE | 2.3615 to 2.3308: `unresolvable` | 2.3005 to 2.2850: `unresolvable` |
| Grand Prix misses of 10+ | 163 to 166 | 166 to 167 |
| PRE main qualifying correlation | 0.8342 to 0.8329 | 0.8330 to 0.8291 |
| PRE main qualifying MAE | +0.0421 | +0.1053 |
| PRE Grand Prix correlation | 0.6675 to 0.6536 | 0.6550 to 0.6503 |

Every PRE metric is `unresolvable`. Steeper team gaps did not rank qualifying better, and on both seeds they made the order confidence worse. Sprint qualifying leans better on both seeds, but on 12 checkpoints it stays under the floor.

## 2026-11-30: blank FastF1 team names fix sized (`C40_base` against `C39_ridge_seen`, no arm)

Barcelona FP1 is no longer skipped: `skipped_sessions` lists Barcelona FP1 and Las Vegas FP1 in `C39_ridge_seen`, Las Vegas FP1 only in `C40_base`. Same seed, floor `C40_base_s42` against `_s43`. Every metric is `unresolvable`:

| Metric | Seed 42 | Seed 43 |
|---|---|---|
| Main qualifying correlation | +0.0001, 73 of 78 tied | +0.0003, 74 of 78 tied |
| Main qualifying MAE | -0.0012 | -0.0035 |
| Grand Prix correlation | -0.0004, 73 of 99 tied | -0.0011, 76 of 99 tied |
| Grand Prix MAE | +0.0083 | +0.0092 |
| Sprint race | identical | identical |
| Grand Prix misses of 10+ | 162 to 163 | 166 to 166 |

A correctness fix, so it stays.

## 2026-12-17: the 2027 rollover keeps each driver's teammate gaps (correctness fix, no arm)

The 2026-11-22 entry says the rollover seed carries 2026 car and driver state into 2027. It carried the car but wiped every driver's seconds state (`race_rating_mu_s`, `quali_rating_mu_s` and their sigmas) along with the Bayesian block. Updates skip a pair when either driver has no state, so 2027 would have run the whole season with no teammate gap and learned none. Read-only on the production 2026 state: 29 of 29 drivers have the state, 0 of 29 after the old rollover, 29 of 29 after the fix.

The fix keeps the means and widens each sigma to at least the median of the 2022 to 2025 network prior, the uncertainty 2026 started from (race 0.204 s, qualifying 0.275 s). 2026 ended at medians of 0.023 and 0.038 s, which would freeze 2027 learning. The state carries only into the next season of the same rule set. Going back (a replay of an earlier season) or across a rule change, it is still dropped, as the 2026-11-22 controls ask. The Bayesian position rating still restarts from `PriorsFactory`, car plus driver term (open risk B1, plan row 15).

Baseline `8dc736e`. No replay can measure 2027; fixed-seed 2026 forecasts are byte-identical (Abu Dhabi race, Abu Dhabi and Chinese PRE). A new 2027 driver has no 2026 entry and needs a seed before race 1, or the teammate's updates skip too.

## 2026-12-25: corner speeds matched to a sound reference lap (correctness fix, replay `open`)

Plan row TQ. A lap's distance is summed from its own speed signal, and two faults in the feed break it:

- The signal sticks, for 24 s on Antonelli's pole lap in Japan. Every later corner is then up to 400 m out of place. In Japan and Italy the stuck lap was the pole lap, which places the corners for all cars and gives the track profile.
- In Austria seven cars sit about 95 m off for the whole lap.

China had both kinds, spread over several cars. In the other ten races with position data 95% of the corners were within 18 to 38 m, inside the 75 m window.

**Fix.** The reference is the quickest lap whose speed never repeats for 12 samples. Each lap is slid along the reference speed trace around every corner, up to 300 m; a match left more than 10 km/h apart, or an apex more than 25 km/h from the field, is stored as not measured. On 14 races with position data the match lands 4 to 10 m from GPS at the median. Thirteen other settings of the five constants gave the same reliability within 0.01.

**Measurement**, all 23 races of 2026 through the live OpenF1 path, old code (`4ff1c40`) and new on the same data. Reliability is one half of the races against the other:

| | Old | New |
|---|---|---|
| Slow | -0.27 | 0.95 |
| Medium | 0.88 | 0.97 |
| Fast | 0.84 | 0.93 |
| Fast minus slow, percent | not measured | 0.66 |
| Largest team value, slow / medium / fast, km/h | 67 / 37 / 50 | 6 / 14 / 14 |

Top speed, tyre wear and qualifying gaps are unchanged. The file also stores the three classes in percent of the field's speed, for the public site; no forecast reads them. The slow-corner share of the lap goes from 0.049 to 0.097 in Japan and from 0.080 to 0.101 in Italy.

**Forecast.** Walk-forward sizing of the qualifying track fit, races 5 to 23, same targets:

| Traits | Old R2 | New R2 |
|---|---|---|
| Served set (top speed, three corner classes, deg) | 0.085 | 0.059 |
| Three corner classes only | 0.032 | -0.008 |
| Top speed and deg only | 0.074 | 0.069 |

New against old: -0.026, 95% interval by weekend -0.103 to +0.031, better on 7 of 19. The shuffled-track 95th percentile is 0.054 for old and 0.039 for new. So the right values do not predict better, and the corner classes add nothing: their 0.032 here and on 2026-10-03 came from faulty values. The term moves by 0.022 s a lap at the median, 0.28 at most. Main qualifying is ordered by the ridge, which sees the term only through the champion order.

Verdict: the measurement is a correctness fix and stays. Its effect on served forecasts is `open` until a replay pair. A second arm should drop the three corner classes from `track_trait_features`. Both are due before 2027 round 5, the first race that uses the traits.

## 2026-12-26: the last practice order beats our served qualifying forecasts (measurement, no arm)

Found while explaining our worst qualifyings on the public site. The guess is the order of the last session before qualifying: FP3 by best lap, or sprint qualifying. Ours is the last served forecast saved before qualifying, from whichever model ran then. 21 races of 2026; Australia and Japan have no original forecast left. Places off, mean over drivers:

| Races | Ours | Last practice | Ours minus practice |
|---|---|---|---|
| All 21 | 2.80 | 2.10 | 0.70, 95% interval 0.27 to 1.13; practice closer in 16 |
| First 10 | 3.08 | 1.62 | 1.46 |
| Last 11 | 2.54 | 2.53 | 0.01 |

Averaging the two orders half and half, on the 18 races whose forecast was made after that practice: 2.75 to 2.24, better by 0.51 (0.28 to 0.73) and in 15 races. On the 9 of them from round 13 on, which model 3.0 made: 2.43 to 2.29, better by 0.14 (-0.01 to 0.29) and in 6. The half share was picked by eye; a share of 0.25 to 0.75 gives 2.29 to 2.37 on those 9.

Limits: served forecasts, not a replay, so the first half mixes old models and bugs since fixed. The next entry shows that this explains nearly all of the gap. Verdict for model 3.10: `noise`, except in rounds 1 to 4.

## 2026-12-26: the last practice order at the start of a season; arm `C41_practice_start` with its rule fixed before race results

**Sizing on model 3.10.** The served ridge was refitted offline on every saved forecast of `C40_base_s42` / `_s43`. It gives the served order exactly at 64 of 64 checkpoints on both seeds, so main qualifying can be scored without a replay. The practice order comes from OpenF1, always the last session the checkpoint may see. Negative is better, 95% intervals by weekend, seed 42 / 43.

| Rounds 5 to 21 | Checkpoints | Half share, MAE | Half share, correlation |
|---|---|---|---|
| FP3 or SQ | 17 | -0.091 [-0.203, +0.027] / -0.075 [-0.182, +0.032] | +0.0052 / +0.0047, both span 0 |
| FP1 | 16 | +0.102 / +0.131 | -0.0154 / -0.0150, both `worse` |
| FP2 | 13 | +0.210 / +0.221 | -0.0270 / -0.0287, both `worse` |

At FP3 or SQ the practice order alone is level with 3.10 (+0.043 on both seeds). Shares of 0.25 and 0.75, the practice place as an eighth ridge feature, and that place instead of the two practice features do not resolve on both seeds at FP3 or SQ, and all but the 0.25 share are worse at FP1 and FP2. From round 5 the ridge already uses practice.

**Rounds 1 to 4.** The ridge needs 4 earlier events, so the champion serves alone, with a practice weight of 0.25 at team level. The half share there, seed 42 / 43:

| Weekend | Checkpoint | Champion MAE | Half share MAE |
|---|---|---|---|
| Australia | FP1 | 4.91 / 4.91 | 4.00 / 4.00 |
| Australia | FP2 | 4.64 / 4.64 | 3.55 / 3.45 |
| Australia | FP3 | 4.64 / 4.82 | 3.45 / 3.55 |
| China | FP1 | 3.18 / 3.36 | 2.64 / 2.64 |
| Japan | FP1 | 2.64 / 2.82 | 2.55 / 2.64 |
| Japan | FP2 | 2.45 / 2.55 | 3.00 / 3.09 |
| Japan | FP3 | 2.64 / 2.82 | 2.09 / 2.09 |
| Miami | FP1 | 3.09 / 3.18 | 3.09 / 3.18 |

Australia, the first race of a new rule set, gives 3.2 of the 3.8 places gained over the eight checkpoints on seed 42. Japan FP2 is worse and Miami is level. 2027 keeps the rules, so the same mix was checked on rounds 1 to 4 of 2024 and 2025. The stand-in for our forecast is last season's team order (mean of the last five qualifyings), which is weaker than the champion because it sees no practice:

| Practice | n | Last season's order | Half share | Practice alone |
|---|---|---|---|---|
| FP1 | 8 | 3.72 | 3.19 | 3.55 |
| FP2 | 7 | 3.74 | 3.32 | 4.03 |
| FP3 | 7 | 3.74 | 2.58 | 2.27 |

The half share is better in 19 of 22 and worse in 2. The order rebuilt from our stored practice snapshots does less well than the official one (3.03 against 2.86 on the early checkpoints of seed 42, SQ included), so the switch reads OpenF1.

**Switch.** `baseline_predictor.qualifying.practice_order_share` (built off, 0). Before the ridge has its 4 events, the served grid is re-ranked on `(1 - share) * champion place + share * practice place` at FP1, FP2 and FP3. The interval moves with the driver and `champion_position` keeps the champion's slot, as with the ridge, so the ridge trains on the same rows. SQ is left out because the champion already blends that result. PRE has no practice. An OpenF1 outage keeps the champion's order (changed at adoption, below).

**Arm.** `C41_practice_start_s42` / `_s43`, share 0.5, one line different from the default (`data/historical_replay_arms/configs/C41_practice_start.yaml`), `--through-round 4`. The share was fixed at 0.5 in the entry above, before this sizing. Baseline and seed floor: `C40_base_s42` / `_s43`.

Rule, fixed before any race result:

1. Health: 4 of 4 weekends learned and 0 forecasts off the clock, on both roots.
2. Isolation, same seed: main qualifying identical to `C40_base` at PRE and SQ, `champion_position` equal to the baseline order everywhere, and the mix served at all 8 practice checkpoints.
3. Race gate, at FP1 to FP3: reject when Grand Prix correlation is lower on both seeds, or misses of 10+ go up on both seeds.
4. Otherwise the arm is a candidate, not adopted. Four weekends cannot pass the usual gate of `better` past the seed floor, so turning it on for 2027 is Tomasz's decision, on this entry and the 2024 and 2025 check.
5. Step 1 or 2 fails: no verdict; fix the cause and rerun.

Smoke run after the rule, round 1 only, seed 42 (404 s): PRE and Q identical to the baseline, the champion's slots identical at every checkpoint, the mix served at FP1, FP2 and FP3 with the sized errors. It is one weekend and gives no verdict.

**Result, 2026-12-26: `candidate`.** Not rejected, not adopted. Seeds 42 / 43, eight practice checkpoints in rounds 1 to 4:

| Step | Seed 42 | Seed 43 |
|---|---|---|
| 1. Health | 4 of 4 learned, 0 off the clock | the same |
| 2. Isolation | PRE, SQ, sprint race and champion slots identical; mix served at 8 of 8 | the same |
| Qualifying MAE | 3.52 to 3.05 (CI -0.95 to -0.02), 6 better, 1 worse, 1 tied | 3.64 to 3.08 (CI -1.02 to -0.09), 6 / 1 / 1 |
| Qualifying correlation | +0.0702 (CI -0.0003 to +0.1459), `noise` | +0.0771 (CI +0.0059 to +0.1502), `better` |
| 3. Race correlation | +0.0350 (CI -0.0113 to +0.0805), 6 better, 2 worse | +0.0508 (CI -0.0059 to +0.1076), 7 / 1 |
| Race MAE | 4.65 to 4.19 (CI -0.93 to -0.05) | 4.72 to 4.23 (CI -1.02 to +0.05) |
| 3. Misses of 10+ | 42 to 41 | 47 to 42 |
| Race order confidence, Brier | +0.0179, `worse` | +0.0300, `worse` |

- Qualifying errors equal the sizing at all 16 checkpoints.
- Australia gives 3.2 of 3.8 and 3.4 of 4.5 qualifying places gained, and 3.1 of 3.6 and 3.3 of 3.9 race places. Over the other five checkpoints the gain is 0.13 / 0.22 in qualifying and 0.11 / 0.13 in the race. Japan FP2 is worse in both.
- The served order is closer, but its stated confidence fits it less well. Look at that before showing confidence in rounds 1 to 4.
- The 2027 opener is a sprint weekend, so there the mix acts after FP1 only.

**Decision, 2026-12-26: on, as model 3.11** (Tomasz, rule 4). `practice_order_share` 0.5. Rollback: 0.0.

One gap closed with it. A saved practice forecast is never replaced, OpenF1 answers nobody around a live session, and FastF1 can have the laps by then. The mix would have been missing for that checkpoint for good. Now the fastest laps give the order when OpenF1 does not: among drivers with a time, the same order in 43 of 53 cached 2026 practices, all 8 of rounds 1 to 4 included. Drivers in the session without a time come last, as in OpenF1. One without any lap keeps the champion's place.

Check of the shipped config on all 78 predicted qualifying orders of `C40_base`, per seed:

| OpenF1 | Same as the arm at the 8 practice checkpoints | Same as the baseline elsewhere |
|---|---|---|
| Answers | 8 of 8, both seeds | 70 of 70, both seeds |
| Closed | 6 of 8, both seeds: Australia FP1 (Alonso set no lap) and FP3 (last two places swapped) | 70 of 70, both seeds |

`check_served_forecasts.py` accepts `practice_mix`; PRE and SQ of rounds 1 to 4 still fail it by design. The rollback trigger is in the 2026-12-28 entry.

## 2026-12-27: correction, arm `C39_spread` was scored on 17 of 79 forecasts

The Brier rows of the 2026-11-18 entry are wrong. The scoring script named each forecast by `checkpoint_session`, which saved forecasts do not have (they say `session_name`). Every weekend kept only its last file, so 17 Grand Prix forecasts were compared instead of 79. The old script still returns the old numbers; with the key fixed, on the same roots:

| Grand Prix, 79 forecasts, 17 weekends | Seed 42 | Seed 43 | Seed floor |
|---|---|---|---|
| Podium Brier | 0.0900 to 0.0854, -0.0046 [-0.0080, -0.0013] | 0.0918 to 0.0858, -0.0060 [-0.0088, -0.0032] | +0.0018 [-0.0004, +0.0040] |
| Win Brier | -0.0028 [-0.0068, +0.0010] | -0.0033 [-0.0071, +0.0004] | +0.0000 [-0.0009, +0.0009] |
| Order confidence Brier | -0.0135 [-0.0327, +0.0040] | -0.0141 [-0.0315, +0.0017] | +0.0027 [-0.0019, +0.0074] |

The other rows of that entry (correlation, misses, coverage, the shown against happened shares) read all 79 and stand.

- Step 3 of the 2026-11-16 rule passes: podium Brier is `better` on both seeds and past 0.0020, win Brier is not `worse`, the order holds.
- Step 2 still fails: qualifying moved, because the arm ran on newer code than its baseline. By step 5 the arm stays rejected and the switch stays off.

Verdict: `better` on podium odds, not adopted. Next: the pair again on one commit, same rule.

## 2026-12-27: research, the order of the pack from pre-season testing

Question: does the way cars are driven in testing show the order, when lap times may be hidden? No model change, no replay.

The sign is speed carried through medium corners, with tyre, tyre age, laps still to run (least fuel) and time of day taken out. It was chosen on 39 practice sessions of 2026, where it matched that race's pace order at 0.81 (rank correlation, worst session 0.52). Speed in all corners gave 0.80, slow corners 0.59, throttle signs about 0.2, coasting and lap-to-lap spread about 0. The quickest tenth of lap times gave 0.87, so lap time was the better sign in practice; corners were taken because the question was about driving, not lap times.

The 2026 tests had been read before that choice, with all-corner speed as the sign named beforehand (0.83 there). So 2026 is not a clean check; 2023 to 2025 are. Then the job's own code ran on all 15 testing days of 2023 to 2026. Truth: team race pace over the first four races.

| Rank correlation | 2023 | 2024 | 2025 | 2026 | Mean | Mean 2023 to 2025 | Mean places off |
|---|---|---|---|---|---|---|---|
| Medium corners, testing | 0.33 | 0.63 | 0.72 | 0.87 | 0.64 | 0.56 | 1.9 |
| Best lap, testing | 0.38 | 0.43 | 0.73 | 0.96 | 0.62 | 0.51 | 1.7 |
| Median lap, testing | 0.56 | 0.19 | 0.56 | 0.89 | 0.55 | 0.44 | 2.0 |
| Last season's standings | 0.72 | 0.77 | 0.72 | 0.69 | 0.72 | 0.74 | 1.6 |

- Corners name the quickest team in 2023, 2024 and 2025; in 2026 they put Ferrari first and Mercedes second, and all four front teams in front.
- Beside last season's standings, corners get a weight of 0.26 [0.00, 0.56] and the best lap 0.36 [0.11, 0.58]. On a season left out, no mix beats last season alone (0.71 against 0.73).
- Top speed barely repeats from day to day (0.07, 0.19, 0.25, 0.55 for 2023 to 2026), so it is not stored. Medium corners repeat at 0.55 to 0.82.
- Ranges built from day-to-day spread held 29 of 41 places. Doubled, 37 of 41; that factor was set on the same four seasons.

Limits: 41 team seasons. The first four races are not all of a season. Last season is the final constructors standings, with Cadillac, new in 2026, placed last.

Verdict: `noise` as an addition to last season's order. Built as its own record, `testing_traits`; no forecast reads it. Look again after 2027 round 4.

## 2026-12-27: research, does a track suit a car

Asked for the site: may a page say that a track suits a team? Tested on the qualifying of 2026, 22 races. Round 14 has no split of the lap.

Each team's time in slow, medium and fast corners and on straights in the other races was multiplied by how much of each the track has. That was compared with the team's gap in Q1.

| Guess for a team's gap at a track | Mean miss |
|---|---:|
| Its usual gap | 0.294 s |
| Its usual gap, scaled by the length of the lap | 0.282 s |
| Its strengths, times what the track has | 0.285 s |

- Track fit goes with a better than usual weekend at 0.28 [0.13, 0.40]. Lap length alone gives 0.27. Beyond lap length 0.18 [0.04, 0.28] is left.
- Where a team lost time on one weekend is real: its two cars agree on what differed from usual at 0.71 in medium corners, 0.61 in fast, 0.40 in slow and 0.38 on straights.
- Tyre wear by track: the mean of 2023 to 2025 against 2026 gives 0.44, and 7 races of 2026 have no value.

Limits: one season, 11 teams. Q1 only. Qualifying in round 20 was wet; without it the three misses are 0.289, 0.279 and 0.281 s, so the verdict stands.

Verdict: `noise` against lap length. The site shows the track beside the cars and says where time went, never that a track suits a car. Tyre wear stays off the page. No forecast reads any of it.

## 2026-12-27: research, braking and full throttle of a team

Asked for the site: may a page show a team's braking and full throttle? Best Q1 lap of every driver in 20 dry sessions of 2026, from FastF1's files on disk. Laps with a stuck speed signal are left out, which leaves 381, and for the first three measures also laps that lost over 1% of their samples, which leaves 369. "Repeats" is one random half of the races against the other, by team. "Two cars" is how alike two cars of one team are in one session, once the team's own average is taken out.

| Measure | Repeats | Two cars |
|---|---:|---:|
| Full throttle, percent of the lap | 0.90 | 0.09 |
| Brake pedal, percent of the lap | 0.81 | 0.08 |
| Slowing by over 15 km/h a second, percent of the lap | 0.42 | 0.10 |
| Seconds over the last 100 m into the corners a car brakes hard for | 0.94 | 0.04 |
| The same, without what the whole corner already says | 0.37 | -0.03 |

- In one session the brake share of two cars of one team differs by 1.1 points, and that of cars of two teams by 1.4. Measured from the speed it is 1.0 against 1.2. For full throttle it is 1.4 against 2.2.
- The brake pedal repeats partly because teams record it differently: Ferrari shows brake and throttle together for 4.0% of a lap, McLaren for 0.3%.
- The seconds into a corner repeat because slow teams are slow everywhere. What is left for braking is 0.03 s and does not repeat.

Verdict: full throttle is shown for a team, as an average over the season and as what happened in one session. Braking is `noise` for a team and stays a value of the track. No forecast reads either.

Then for two drivers, on the same laps: the middle weekend of their difference, one half of the races against the other. "Clear" is the number of pairs whose 95% range leaves zero out.

| Difference between two drivers | Any two: repeats | Clear, of 231 | Teammates: repeats | Clear, of 11 |
|---|---:|---:|---:|---:|
| Full throttle | 0.85 | 115 | 0.70 | 6 |
| Brake pedal | 0.71 | 77 | 0.57 | 1 |
| Slowing by over 15 km/h a second | 0.30 | 18 | 0.39 | 0 |

The site shows the first two between drivers. More is not faster: over Q1, Q2 and Q3 the quicker of two teammates had more full throttle in 185 of 362 cases and braked more in 155. Between two teams part of a brake gap can be how each car records the pedal.

Without data the feed sends a throttle of 104 with the brake on. Until this was fixed the same day, such samples counted as both pedals at once: in 55 of 898 laps with a moving speed signal, up to 3.4% of the lap. They are left out now, and a lap that lost over 1% has no pedals. No verdict changed. OpenF1 and FastF1 lose the same laps, so neither fills the other's holes: China keeps the pedals of 12 of 48 laps, Japan 14, Italy 35. One more lap has none because its brake signal stuck: Hülkenberg, Austria Q1, braking for 34% of the lap, 17% of it on the throttle. No other lap in 21 sessions passes 6%. The forecast's track values still count these samples; of the 21 sessions on disk only China's reference lap has any, 1.5% of it.

Limits: one season. Corner entry and exit are split at the slowest point, which is off by some metres on each lap.

## 2026-12-27: fix, the start line of Madrid counted as a corner

Without a corner map, corners are found where the reference lap slows. The rule asked for a dip of 20 km/h but not for slowing first, so the start of the lap, 248 km/h and rising, passed as a fast corner. It is now a corner only if the car is faster on both sides of it.

- Madrid (round 14) goes from 9 corners to 8. It has no fast corner left, so the fast values of all teams are empty; before, they put Cadillac first and Mercedes last. Slow and medium values stay as they were (measured again from OpenF1, committed file only; the live store keeps the old fast values).
- The stored file had no split of the lap for any driver in that session. 19 of 20 in Q1 have one now, and all in Q2 and Q3.
- Sakhir (round 16), the other track without a map, keeps its 7 corners. Tracks with a map do not use this rule.

Local files only. The forecast reads these values, and no replay was run for this one race.

## 2026-12-28: rollback trigger for the 3.11 push, fixed before the deploy

Not a model change. The push replaces `4ff1c409` (3.10) with 3.11 on the web and the cron. The mix acts only at FP1 to FP3 of rounds 1 to 4 and the 2026 season is over, so the first forecast it can change is Bahrain FP1 2027. That is a sprint weekend, so FP1 is its only checkpoint there.

| When | What must hold |
|---|---|
| After the deploy | Both Render services are live on the new commit and the web app answers |
| Next cron run | It ends `successful` |
| After Bahrain FP1 2027 | `scripts/check_served_forecasts.py --race "Bahrain Grand Prix" --model-version 3.11 --env-file .env.local` reports nothing for FP1, and FP1 is served by `practice_mix` |
| PRE and SQ of rounds 1 to 4 | The only failure is `qualifying grid not served by the ridge`, which is by design there |

A failure before the Thursday of a race weekend: set `practice_order_share` to 0.0, or roll both services back to `4ff1c409`, then find the cause. From Thursday on it is reported to Tomasz: nothing deploys mid-weekend unless he decides. The switch stores no state, so a rollback loses none.

No accuracy threshold. One weekend cannot tell 3.11 from 3.10: over 8 replay checkpoints Japan FP2 was worse and Miami was level.

## 2026-12-28: fix, missing forecasts could start the 3.11 practice mix after round 4

The mix ran whenever the ridge had fewer than 4 earlier races with a saved forecast. That is rounds 1 to 4 with a full history, but a lost or incomplete history could start it in any later round. There the evidence is against it: from round 5 the half share is `worse` after FP1 and FP2 (2026-12-26 entry).

Now it also needs the race to be in rounds 1 to 4 of the calendar. In a later round without a ridge, or for a race the calendar does not list, the champion's order serves, as in 3.10. A missing race is logged.

With a full history nothing changes: the 8 practice checkpoints of `C41_practice_start` are Australia, China, Japan and Miami, rounds 1 to 4 of 2026. So the version stays 3.11 and no replay was run.

## 2026-12-28: fix, a driver without a profile was never learned

A driver who joined during a season had no profile, so every teammate gap of that pair was skipped. Câmara drove the last four races of 2026 for Haas and neither Haas learned from them.

Now the first dry race or qualifying with a usable teammate gap adds a profile. Pace, racecraft and retirement risk are what the forecast already assumed for a missing driver. The seconds start at the committed rookie fallback (race -0.191 s, sigma 0.529; qualifying -0.031 s, sigma 0.530), then the same gap is learned.

On the live 2026 state, files only, the four races move Câmara to -0.412 s a lap in races (sigma 0.081) and Bearman from +0.021 to +0.030. None of the four qualifying sessions gave a usable gap, so Câmara's qualifying stays at the fallback.

No replay was run, so the effect on accuracy is not measured. The version stays 3.11: no stored forecast changes, and a season without a new driver gives the same state.

Rollback trigger: a 2027 driver who raced in 2026 gets `prior_source: new_driver`, or a run fails in `src/systems/new_drivers.py`. Then revert the commit. A profile already saved stays until the previous version of the driver state is saved again.

## 2026-12-29: fix, 2027 started from the ratings of before 2026

Before race 1 the forecast reads `preseason_overall_performance`. The rollover copied that field from 2026 unchanged, so the first 2027 forecasts used the ratings 2026 itself started from and ignored the end state. The 2026-11-22 entry, which says the seed carries 2026 car state into 2027, was wrong on this point.

Now the rollover sets the field to `overall_performance`, last season's end state. The largest moves: Aston Martin 0.47 to 0.12, Cadillac 0.35 to 0.06, Williams 0.55 to 0.28, Ferrari 0.70 to 0.88, Mercedes 0.75 to 0.90, McLaren 0.85 to 0.80.

On the site Verstappen stays the predicted Bahrain Grand Prix winner. Norris and Piastri drop from second and third to sixth and eighth, Leclerc and Russell take their places, and Alonso drops from tenth to 18th.

No replay was run: replays of 2026 do not pass through the rollover, and accuracy on 2027 cannot be measured yet. The version stays 3.11. The three PRE forecasts saved on 2026-12-29 at 08:43 to 08:46 UTC used the old ratings; the run at 15:48 UTC replaced them, with version 2 of the car state.

Rollback trigger: before race 1, a 2027 team's `preseason_overall_performance` differs from its 2026 end state. Then save version 1 of `2027::car_characteristics` again and revert the commit.

## 2026-12-30: fix, race length at Madrid, Portimão and Istanbul

These three circuits have no track data, so their Grand Prix ran 60 laps in the simulation. Now 57, 66 and 58. The Bahrain and Saudi Arabian forecasts of 2027 are the same number for number, in the dry and in the rain, sprint included. The version stays 3.11 and no replay was run: the change reaches three races of 2027, the first on 20 June, and Spain 2026 in a replay.

The same change passes the season and the circuit to the sprint, and stops a retry that dropped the circuit after any `TypeError`. Neither changes a 2026 or 2027 circuit today.

Rollback trigger: a forecast for one of the three races fails or shows another lap count. Then revert the commit.

## 2026-12-31: fix, the 2027 Grands Prix are shorter

The FIA Sporting Regulations of 2027 (issue 2, 10 December 2026, B2.5.2) set the Grand Prix distance at 290 km. It was 305 km. The simulation still used the old lap counts, also at Madrid, Portimão and Istanbul in the entry above.

Each 2027 Grand Prix now has its own count, two or three laps fewer. The counts are worked out from the lap length and the last full race distance (Wikipedia race pages, read 2026-12-31). The same sum at 305 km gives the real lap count of all 23 circuits. Monaco stays at 260 km and a sprint at 100 km. Other seasons do not change.

In Bahrain, 54 laps instead of 57 keep the dry order. In the wet, third and fourth swap. Win chances move by 2 points at most and podium chances by 4. The other races were not compared. No replay was run, because no 2027 race exists to score. The version stays 3.11.

Retirement and safety car odds are still those of a 305 km race.

Open: replace a count when the FIA publishes the event. Jeddah (48) and Suzuka (50) are within 0.1 km of another count. The same document has 305 km again in its text for 2028.

Rollback trigger: a published 2027 lap count differs from the table. Then correct that number.

## Adding an entry

- What changed, in one line: the idea, not the code.
- The baseline, by commit and replay root.
- The protocol, if it differs from the one above.
- The numbers, including how many checkpoints went each way. A mean alone hides a 4-3 split.
- A verdict from the table at the top.
- For `never activated` or `refused`, the reason word for word.

A result without its baseline cannot be reused. That is how logs like this go stale.

## 2026-12-31: after qualifying, the model overrules pole and loses (measurement, no arm)

Saved replays `C40_base_s42` / `_s43` (model 3.10, 21 races, checkpoint `Q`), rescored without a new replay. "Pole first" puts the car on pole first and keeps the served order of the rest.

| Order | Winners, seed 42 / 43 | Places off | Against served, 95% by race |
|---|---|---|---|
| Served | 8 / 9 of 21 | 3.69 / 3.69 | |
| Pole first | 15 / 15 | 3.65 / 3.65 | -0.04 [-0.08, -0.02] / -0.03 [-0.07, 0.00] |
| Starting grid | 15 / 15 | 3.64 / 3.64 | -0.06 [-0.25, +0.12] / -0.05 [-0.24, +0.14] |

The served order put another car first in 8 / 10 races. It was right in 0 / 1 of them, and pole won 7 / 7.

- The grid the model reads equals the real one, apart from cars sent to the pit lane later (Lawson in Las Vegas, Bortoleto in Monaco).
- On seed 42 the 7 lost winners are all Mercedes (Antonelli 5, Russell 2), and 4 of the 7 fall in rounds 1 to 4. So the cause may be a rating that was too low, and not the weight of pole. `[Guessing]`
- The rule was found on the races it is scored on, so this is no proof. A higher grid weight for the whole field (0.80 to 0.95) does not resolve.

Verdict: `open`, nothing changed. A test needs races the rule has not seen: the 2027 rounds, or a replay of 2025. New arms wait until after the opener.

## 2026-12-31: against a simple guess, before the weekend (measurement, no arm)

The guess ranks drivers by their average place in the last five sessions of the same kind, sprints included, before the weekend. It is the one on the accuracy page. Places off, mean over races; intervals are 95%, by race.

Made at the time, 22 races (Australia has no forecast from before the weekend):

| Session | Forecast | Guess |
|---|---|---|
| Qualifying | 2.91 | 2.52 |
| Race | 4.00 | 3.76 |

Replayed, `C40_base_s42` / `_s43` (3.10; 3.11 changes only practice forecasts of rounds 1 to 4), rounds 2 to 21:

| Session | Checkpoint | Forecast | Guess | Difference |
|---|---|---|---|---|
| Qualifying | PRE | 2.50 / 2.45 | 2.57 | -0.06 [-0.27, +0.13] / -0.11 [-0.29, +0.05] |
| Race | PRE | 3.62 / 3.70 | 3.84 | -0.22 [-0.45, +0.02] / -0.14 [-0.36, +0.09] |
| Qualifying | Last practice | 2.31 / 2.32 | 2.57 | -0.26 [-0.45, -0.07] / -0.25 [-0.46, -0.05] |
| Race | Last practice | 3.60 / 3.63 | 3.84 | -0.24 [-0.50, +0.02] / -0.21 [-0.48, +0.06] |

Last practice is the latest of PRE, FP1, FP2 and FP3 with a forecast. Against the last single result the replay is 0.65 to 1.00 places closer everywhere, and no interval reaches zero.

The model was developed on this season, so the replay is not an independent test. Verdict: `noise` before the weekend. Nothing changed.

## 2026-12-31: season forecast, first version

`src/analysis/season_forecast.py`, run by `scripts/predict_season.py`. It is separate from the race model and reads official results from 2010 only. Each simulated season draws one winter change per team that lasts all season, then a slow drift, then the luck of each race. All sizes are measured on earlier seasons.

Check, 11 seasons (2016 to 2026), each forecast from the seasons before it, with the line-up of its first race:

| Measure | Drivers | Teams |
|---|---|---|
| Favourite won the title | 6 of 11 | 8 of 11 |
| Average chance given to the favourite | 40% | 57% |
| Champion among the two highest chances (added 2027-01-01) | 10 of 11 | |
| Last champion won again | 6 of 11 | 8 of 11 |
| Final points inside the 80% range | 81% | 79% |
| Points off, forecast | 47 | 82 |
| Points off, last season repeated | 50 | 81 |

- The ranges hold. The order is hardly better than last season's table.
- The favourite's own chances add up to 4.4 titles in 11 seasons, so 6 is no failure of the ranges. Eleven other settings give 5 to 7 (2027-01-01). None is right in 2016, 2021 or 2026, so tuning cannot fix this. Last season's top two in points held the champion in 9 of 11.
- Results of the new season help more: the points leader after 6 races became champion in 9 of 11 seasons, after 3 races in 7.
- Every car retires at one rate, 12.7% a Grand Prix (2023 to 2026), a third of that in a sprint. Retirements repeat a little from one year to the next: correlation 0.40 by team and 0.23 by driver, since 2016. A rate per team, keeping 0.4 of its difference in 2026, moves no title chance by more than 2 points (Antonelli 24.8% to 26.6%, Norris 12.8% to 11.3%; 40,000 seasons). Not adopted; a candidate for the version after testing, checked on past seasons first (2027-01-01).
- Two champions came from far back: McLaren 2024 had 5%, Antonelli 2026 had 2%.
- Champions score more than simulated ones: 18% of all points on average against 16 to 17%. Lap time gaps are not in finishing places, so a dominant car looks less dominant.
- Other values of the fixed choices (weight of qualifying, half-lives, driver shrinkage) change the scores by less than 11 seasons can tell apart.

Driver rating changed the same day, before any version was locked. Tomasz asked why Russell stood above Antonelli after 2026. The cause was 2025, Antonelli's first season, in which Russell was far ahead. A season's weight for drivers now halves every half season instead of every season, the shrinkage is 10 sessions instead of 20, and a team's season counts half when one of its drivers is a rookie.

| Measure | First rating | Current rating |
|---|---|---|
| Next season's teammate gap, error over 117 pairs since 2013 | 0.315 | 0.314 |
| The same, 29 pairs with a second-year driver | 0.286 | 0.283 |
| Drivers' favourite won, 11 seasons | 7 | 6 |
| Drivers' points off | 47.3 | 46.8 |
| 2027 title: Verstappen, Antonelli, Russell | 25%, 18%, 23% | 25%, 25%, 16% |

This is a judgement made after seeing the 2027 numbers. The checks cannot tell the two ratings apart. A slower fade, with older seasons counting more, scored slightly better on teammate gaps (0.306 to 0.309) and would put Russell ahead. Halving only the rookie season, without the faster fade, scored slightly worse (0.318). No earlier pair went from as far behind to clearly ahead, so the data has no example of Antonelli's case.

Rollback: set `driver_half_life` 1.0, `driver_ridge` 20 and `rookie_share` 1.0. Trigger: at the end of 2027, if the first rating's forecast, run on the same data, scores better on the final points of the drivers.

2027, 100,000 seasons, seed 42: Antonelli 25.4%, Verstappen 24.7%, Russell 16%, Norris 13%, Leclerc 9%; Mercedes 46%, Red Bull 19%, McLaren 17%, Ferrari 17%. With the winter of a big rule change instead, Mercedes has 40% and no driver moves by more than 3 points.

Verdict: `open`. The first version is locked in `site/forecasts/2027-01-01.json` and scored at the end of 2027. A second one follows testing, in a file of its own.

## 2027-01-01: two contenders beside the champion, rule fixed before their results (plan row SB)

Both are forecast at every checkpoint and never served.

- `recent_average` ranks drivers by their average place in the last five sessions of the same kind. Sprint qualifying counts as qualifying and a sprint as a race. It ignores practice.
- `recent_mix` averages that order and the champion's order, half and half. The share was set beforehand and is not tuned.

Early in a season the five are filled up with the last results of the season before, from `data/last_results.json`, so both run from round 1. Neither forecasts a race once its grid is known, because an average of old results ignores the grid.

What was known before: on rounds 2 to 21 of 2026 the average alone is level with the champion before the weekend and loses to it in qualifying after the last practice (2026-12-31, against a simple guess). The mix had not been scored.

Rule. The 2026 replay only shows whether a contender runs and whether it is worth watching; the champion was developed on that season. A swap is decided on 2027 races alone, per target, on the last forecast from practice: at least 10 races, places off lower by race with a 95% interval below zero, and no more misses of 10 places or more. Then Tomasz decides. With a spread like 2026, a whole season can only show a gap of about 0.2 places in qualifying and 0.3 in the race.

Result on the saved replays `C40_base_s42` / `_s43` (3.10, 21 races). Places off, difference to the champion with the 95% interval by race; above zero the contender is worse.

| Session | Forecast made | Champion | `recent_average` minus champion | `recent_mix` minus champion |
|---|---|---|---|---|
| Qualifying | before the weekend | 2.61 / 2.57 | +0.17 [0.02, 0.33] / +0.22 [0.08, 0.37] | +0.06 [-0.02, 0.14] / +0.08 [0.02, 0.15] |
| Qualifying | after the last practice | 2.42 / 2.44 | +0.33 [0.19, 0.48] / +0.32 [0.16, 0.47] | +0.07 [0.00, 0.13] / +0.06 [-0.02, 0.13] |
| Race | before the weekend | 3.70 / 3.76 | +0.35 [0.17, 0.53] / +0.29 [0.11, 0.47] | +0.09 [0.00, 0.19] / +0.07 [0.00, 0.14] |
| Race | after the last practice | 3.71 / 3.75 | +0.32 [0.10, 0.54] / +0.28 [0.03, 0.52] | +0.05 [-0.06, 0.17] / +0.02 [-0.11, 0.14] |

`compare_replay_arms.py` over every checkpoint, correlation: `recent_average` is `worse` for qualifying (-0.026 / -0.025) and the race (-0.043 / -0.040). `recent_mix` is `noise` / `unresolvable` for both (-0.005 / -0.004 and -0.007 / -0.007), and no difference leans its way. Sprint races (6) resolve nothing.

- The average matches an independent count race by race from round 5 on. In rounds 2 to 4 the results of 2025 cost it places, because 2026 brought new rules. Over 2011 to 2025 without rule changes, filling up neither helps nor hurts in rounds 2 to 5: +0.10 places in qualifying, better in 4 of 12 seasons; 0.00 in the race, 5 of 12.
- Without the fill, rounds 2 to 21 give 2.60 / 3.89. The entry of 2026-12-31 has 2.57 / 3.84. That offset is not explained; it does not change either verdict.
- `data/last_results.json` has no sprint qualifying, because the source has none. The last five of 2026 held no sprint weekend, so 2027 starts on the right five.
- The mix differs less from the champion than the average does, so a season of 2027 can show a gap of about 0.1 places, and not only the 0.2 to 0.3 stated in the rule.

Verdict: `recent_average` `worse`, `recent_mix` `noise`. The mix runs from round 1 of 2027. The average stays registered for the mix and is not run alone; the accuracy page already scores the same guess. On the 97 forecasts served in 2026 both ran without an error, at about 0.1 seconds each. The champion and the site do not change.

Since the same day every hourly run scores the contenders on the admin page, for qualifying and the race. Given the two replays it returns the champion and contender numbers of the table above within 0.01 places. Sprints are not on the page; `scripts/score_challengers.py` has them.
