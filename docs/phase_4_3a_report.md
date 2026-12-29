# Phase 4.3A — Robustness and forecast error analysis

**Delay-adjusted pseudo-real-time evaluation · submitted for human review**

## Finding

HPI and GDP added **limited, uneven predictive value** for national paid-rent inflation. On the primary +110 paired sample, adding both indicators to Ridge reduced MAE by 0.0124 points (0.53%) and RMSE by 0.2069 (5.86%). Delaying either macro series by ten days reversed the MAE gain. Two adjacent origin quarters accounted for 75% of the net RMSE gain. The rent-only Ridge performed better on both measures in the last third.

**Persistence remains competitive.** Ridge B reduced primary RMSE by 0.3398 relative to persistence, while its MAE was 0.0160 higher and its median absolute error was 1.466 versus 1.033. The evidence supports a reduction in some large errors. Confidence in a general accuracy advantage is low.

## Experiment and reproduction of Phase 4.2

The [protocol](backtesting_protocol.md), [ledger](availability_ledger_report.md), [split design](backtesting_infrastructure_report.md) and [accepted experiment](phase_4_2_report.md) govern every run. Austria, Czechia, Germany, Hungary and Poland remain in the national panel. Each quarterly rent index R is the arithmetic mean of three monthly HICP actual-rent observations (`prc_hicp_minr / I25 / CP0411`). The target is `100 * ln(R[t+4] / R[t])`. The four quarters start at reference quarter t. Issuance at 23:59:59 Europe/Brussels 110 or 45 calendar days after quarter-end shortens the effective forecast horizon.

- **Persistence (P)** predicts trailing four-quarter rent log growth in percentage points. **Ridge A** uses that growth alone. **Ridge B** adds four-quarter log growth in HPI (`prc_hpi_q / I25_Q / TOTAL`) and the published real year-on-year GDP growth measure (`namq_10_gdp / B1GQ / CLV_PCH_SM / SCA`). Each macro feature uses its latest eligible quarter. Missing HPI bases invalidate growth. No national flash substitutions or imputation enter the experiment.
- Each scenario rebuilds historical features at their own cutoffs, maturity and expanding assignments using Phase 4.1. All countries in a quarter stay together. Training labels require all six monthly rents in quarters s and s+4 by the split cutoff, with s+4 strictly earlier than t. Both Ridge fits share complete training rows and require 20 distinct eligible quarters. All three models share test keys.
- Phase 4.2 supplies the prediction pipeline. Ridge fits an intercept and standardizes within each training fold. Inner expanding validation repeats the maturity, purge and 20-quarter rules inside outer training. Each Ridge selects alpha separately by pooled MAE from 0.1, 1 and 10. Fewer than two eligible validation quarters triggers alpha 1. Ties within 1e-12 favor 1, then the smaller alpha.
- The frozen loader checks the accepted inputs. Separate scenario checks validate policy, eligible tests, train/test boundaries, pairing and common targets without requiring baseline counts for alternative runs. Baseline feature frames and assignments matched exactly. Paired country-quarter keys, targets, model coverage, selected alphas, fallback status and training counts matched the accepted run.

All error measures below are in **log-growth percentage points**. Signed error is prediction minus actual. Positive gains are reference error metric minus Ridge B's metric. Entries separated by a slash give **MAE / RMSE**. Each count refers to observations per model.

| Baseline sample | Rows | Origin quarters | Persistence | Ridge A | Ridge B |
|---|---:|---:|---:|---:|---:|
| +110 paired, primary | 165 | 33 | 2.3130 / 3.6633 | 2.3414 / 3.5304 | 2.3290 / 3.3236 |
| +45 paired | 165 | 33 | 2.3130 / 3.6633 | 2.3458 / 3.5379 | 2.4499 / 3.4277 |
| +110 full | 170 | 34 | 2.2671 / 3.6149 | 2.3031 / 3.4858 | 2.2898 / 3.2791 |

The paired origins span 2017-Q2 through 2025-Q2, with endpoints from 2018-Q2 through 2026-Q2. The first paired fit uses 105 rows across 21 quarters at +110 and 100 across 20 at +45. The additional five +110 **structural** rows occur in 2011-Q1. The earlier training history enables five extra **test** rows in 2017-Q1. Only the full evaluation includes that test quarter.

Across 1,005 baseline predictions and 63 metric records, maximum absolute differences from Phase 4.2 were 1.78e-15 for predictions, 4.44e-16 for MAE and 8.88e-16 for RMSE. These are consistent with floating-point rounding under absolute tolerance 1e-12 and zero relative tolerance.

## Publication timing

Delays are calendar days after month-end for HICP and quarter-end for HPI and GDP. Date-only availability normally starts at 23:59:59 local time. The strict run moves only HICP +45 to midnight the following day. The same HICP convention determines rent features and target maturity.

Coverage cells give **structural rows → eligible tests (quarters)**. Scores use the exact intersection of country-quarter keys across all feasible timing runs and the paired baseline, 165 rows per model. The strict +110 run can be scored against that intersection but has zero within-scenario pairs.

| HICP / HPI / GDP delays | +45 coverage | +110 coverage | +110 Ridge A | +110 Ridge B | +110 gain over A |
|---|---:|---:|---:|---:|---:|
| 30 / 110 / 110 | 285 → 165 (33) | 290 → 170 (34) | 2.3414 / 3.5304 | 2.3290 / 3.3236 | +0.0124 / +0.2069 |
| 45 / 110 / 110 | 285 → 165 (33) | 290 → 170 (34) | 2.3414 / 3.5304 | 2.3290 / 3.3236 | +0.0124 / +0.2069 |
| 30 / 120 / 110 | 285 → 165 (33) | 285 → 165 (33) | 2.3458 / 3.5379 | 2.3901 / 3.3672 | −0.0443 / +0.1707 |
| 30 / 110 / 120 | 285 → 165 (33) | 290 → 170 (34) | 2.3414 / 3.5304 | 2.3943 / 3.3794 | −0.0529 / +0.1510 |
| 30 / 120 / 120 | 285 → 165 (33) | 285 → 165 (33) | 2.3458 / 3.5379 | 2.4499 / 3.4277 | −0.1042 / +0.1101 |
| 45 / 120 / 120 | 285 → 165 (33) | 285 → 165 (33) | 2.3458 / 3.5379 | 2.4499 / 3.4277 | −0.1042 / +0.1101 |
| Strict 45 / 110 / 110 | 0 → 0 (0) | 290 → 170 (34) | 2.3414 / 3.5304 | 2.3290 / 3.3236 | +0.0124 / +0.2069 |

All six feasible +45 runs give the paired +45 scores above. Both macro series already lag to t−1. At +110, delaying a macro series to day 120 moves it from t to t−1. The earlier HPI base then falls outside the panel at the first structural origin, reducing shared training history even for Ridge A. Persistence stays at 2.3130 / 3.6633 on common keys.

**Strict HICP +45 makes +45 issuance unavailable.** For all 310 labeled rows the quarter's final rent month becomes available after issuance. No denominator or eligible forecast remains. At +110 the boundary has passed. The inclusive runs lose 20 or 25 labeled rows to incomplete early features. No unavailable run receives a score.

## Provisional observations

A provisional flag on any monthly rent in either trailing-growth quarter, either HPI endpoint, the selected GDP observation or either rent target quarter excludes the row. The first check scores existing Phase 4.2 predictions only. The second filters before generating splits, rechecking maturity, tuning and refitting. Both comparisons use the same **151** clean paired keys across 33 origins (AT 33, CZ 33, DE 23, HU 29, PL 33).

| Policy and treatment | Persistence | Ridge A | Ridge B |
|---|---:|---:|---:|
| +110 score only | 2.4093 / 3.7452 | 2.4377 / 3.6557 | 2.3830 / 3.4101 |
| +110 refit | 2.4093 / 3.7452 | 2.4374 / 3.6557 | 2.3858 / 3.4113 |
| +45 score only | 2.4093 / 3.7452 | 2.4434 / 3.6637 | 2.5116 / 3.5242 |
| +45 refit | 2.4093 / 3.7452 | 2.4431 / 3.6637 | 2.5139 / 3.5251 |

Filtering the full frames removes 19 rows at +45 and 22 at +110. Structural counts become 274 and 277. Eligible tests number 154 and 157 respectively, including five +110-only rows from 2017-Q1. Within baseline paired dates 154 and 152 survive independently. Their intersection accounts for the 14 lost keys.

At +110, B's MAE relative to persistence changes from a 0.0160 loss to a 0.0236 gain after clean refitting. Ten excluded keys come from Germany, where persistence is unusually accurate. Restricting the scoring sample changes the result more than refitting does. The latter shifts B's MAE by less than 0.003 at either cutoff. Future endpoint flags are retrospective diagnostics and cannot guide issuance.

## Country differences

Primary paired +110 results follow. The local `countries.csv` includes both policies. Each row covers all 33 paired origins. Negative mean error indicates underprediction.

| Country | Model | n | MAE | RMSE | Mean signed error | Median absolute error |
|---|---|---:|---:|---:|---:|---:|
| AT | P | 33 | 2.696 | 3.708 | −0.050 | 1.636 |
| AT | A | 33 | 2.120 | 2.935 | −0.427 | 1.631 |
| AT | B | 33 | 2.198 | 2.881 | −0.916 | 1.498 |
| CZ | P | 33 | 1.223 | 1.486 | −0.448 | 1.026 |
| CZ | A | 33 | 1.458 | 1.778 | −1.058 | 1.112 |
| CZ | B | 33 | 1.371 | 1.873 | −0.959 | 0.842 |
| DE | P | 33 | 0.163 | 0.222 | −0.063 | 0.102 |
| DE | A | 33 | 0.642 | 0.664 | +0.642 | 0.641 |
| DE | B | 33 | 1.090 | 1.338 | +0.149 | 0.866 |
| HU | P | 33 | 4.146 | 5.051 | −0.299 | 3.511 |
| HU | A | 33 | 4.574 | 5.325 | −2.706 | 4.223 |
| HU | B | 33 | 4.280 | 4.846 | −2.312 | 4.292 |
| PL | P | 33 | 3.337 | 5.057 | −0.102 | 1.055 |
| PL | A | 33 | 2.914 | 4.664 | −2.064 | 1.608 |
| PL | B | 33 | 2.706 | 4.260 | −1.869 | 1.424 |

**Germany.** Actual growth ranged from 1.287 to 2.277 with sample standard deviation 0.341. Trailing growth tracked this narrow range closely. Persistence MAE was 0.096, 0.303 and 0.089 in successive thirds, best in each. The pooled rent-only fit systematically overpredicted. B's small overall bias hides a change from +0.826 in the middle to −1.224 in the final third. No model uses country identifiers.

**Poland.** Actual growth ranged from 2.730 to 17.223 with standard deviation 3.910. B improved MAE / RMSE by 0.208 / 0.404 over A and 0.631 / 0.797 over persistence. Persistence still had lower median absolute error. In the middle third B's MAE was 5.737 against A's 6.206 and persistence's 5.690. In the final third B scored 1.065 against A's 0.905 and persistence's 3.436. Persistence overshot the 2024-Q1 endpoint by 11.404 at origin 2023-Q1. The advantage over persistence during that reversal also appears in A.

**Country omission sensitivity.** Each row rescores the existing Phase 4.2 +110 forecasts on 132 keys. Training still includes all five countries. This measures sensitivity to the scoring mix and cannot assess generalization to an unseen country.

| Country omitted from scoring | B gain over A, MAE / RMSE | B gain over P, MAE / RMSE |
|---|---:|---:|
| AT | +0.035 / +0.239 | −0.145 / +0.227 |
| CZ | −0.006 / +0.250 | +0.017 / +0.432 |
| DE | +0.128 / +0.278 | +0.212 / +0.439 |
| HU | −0.058 / +0.097 | +0.014 / +0.407 |
| PL | −0.036 / +0.140 | −0.178 / +0.177 |

B's RMSE advantage survives each single omission. Its MAE advantage over A disappears without Hungary, Poland or Czechia. Germany strongly favors persistence, while Poland and Austria account for much of B's RMSE advantage over persistence.

## When errors occurred

The protocol's chronological thirds use origin quarters, with 11 quarters and 55 rows per third. Results below use paired +110 forecasts. The accompanying `quarters.csv` reports every origin and endpoint, and `country_thirds.csv` crosses each country with each period for both policies.

| Origins | Target endpoints | Persistence | Ridge A | Ridge B |
|---|---|---:|---:|---:|
| 2017-Q2–2019-Q4 | 2018-Q2–2020-Q4 | 1.350 / 2.251 | 1.621 / 2.297 | 1.443 / 2.091 |
| 2020-Q1–2022-Q3 | 2021-Q1–2023-Q3 | 3.806 / 5.094 | 3.872 / 5.239 | 3.323 / 4.507 |
| 2022-Q4–2025-Q2 | 2023-Q4–2026-Q2 | 1.783 / 3.040 | 1.531 / 2.162 | 2.221 / 2.908 |

Cumulative MAE at these boundaries was 1.443, 2.383 and 2.329 for B versus 1.621, 2.747 and 2.341 for A. Nearly all of B's cumulative advantage disappeared in the final third. Trailing four-origin RMSE for B peaked at 5.843 ending 2022-Q1 and finished at 1.549 against A's 1.361. Both summaries pool individual losses before taking the square root. Rolling statistics start only when four quarters are present.

All three models reached peak quarterly RMSE at **origin 2021-Q4, endpoint 2022-Q4**. P, A and B recorded 7.080, 7.636 and 6.400. In Poland the actual target was 17.223 and signed errors were −12.008, −13.560 and −12.262 respectively. B reduced the pooled quarterly loss while still missing much of Poland's increase.

Two descriptive endpoint windows put these errors in context. These exploratory slices overlap the thirds and cannot identify economic causes.

| Endpoint window | Origins | n | Persistence | Ridge A | Ridge B |
|---|---|---:|---:|---:|---:|
| Pandemic period, 2020 | 2019 | 20 | 1.790 / 3.043 | 1.688 / 2.351 | 1.761 / 2.512 |
| Inflation shock period, 2022–23 | 2021–22 | 40 | 4.472 / 5.694 | 4.674 / 5.948 | 3.956 / 5.086 |

A had the lowest errors for 2020 endpoints. All three underpredicted on average in the 2022–23 window, with signed errors of −2.924, −3.976 and −2.759 for P, A and B.

## Concentration and dependence

For each paired observation the contribution to pooled RMSE gain is
`(error_reference² − error_B²) / [n × (RMSE_reference + RMSE_B)]`.
Summing contributions gives the exact difference. The five largest errors are ranked by the larger absolute error of the two models on each key. The five largest gains rank by signed contribution instead. These overlapping selections should never be added together.

| +110 reference | Net gain | Five largest errors | Five largest gains | Quarters favoring B |
|---|---:|---:|---:|---:|
| Ridge A | +0.2069 | +0.1342 | +0.1588 | 17 / 33 |
| Persistence | +0.3398 | +0.1054 | +0.3413 | 21 / 33 |

Relative to A, the five largest errors account for 65% of net improvement. Origins 2021-Q4 and 2022-Q1 together contribute 0.1543 (75%). Country contributions are HU +0.1419, PL +0.1052, AT +0.0092, DE −0.0394 and CZ −0.0100. Against persistence, PL contributes +0.2127 and AT +0.1560. Contributions may exceed the net gain when other keys offset them.

Four-quarter targets overlap. Neighboring forecasts also share training data, and countries can move together. The 165 keys represent 33 origin quarters. Eight disjoint four-origin blocks and one final single quarter are summarized in `quarter_blocks.csv`. The +110 RMSE gain over A was +1.036 in the block beginning 2021-Q2 and −1.510 in the block beginning 2023-Q2.

For each policy, 5,000 moving-block draws (NumPy seed 4301) sample contiguous, non-wrapping origin blocks uniformly with replacement. All countries and models travel together. The last block is truncated to 33 quarters. Each draw recomputes paired metric differences from fixed predictions. Four quarters match the growth horizon. Eight check longer dependence. These are descriptive 2.5th–97.5th percentile ranges in points.

| +110 gain over | Metric | Four-quarter blocks | Eight-quarter blocks |
|---|---|---:|---:|
| A | MAE | [−0.442, +0.433] | [−0.511, +0.453] |
| A | RMSE | [−0.355, +0.644] | [−0.376, +0.644] |
| P | MAE | [−0.397, +0.324] | [−0.435, +0.398] |
| P | RMSE | [+0.014, +0.607] | [−0.002, +0.626] |

Both ranges against A include zero for each measure. The lower bound for RMSE against persistence crosses zero with longer blocks. All +45 ranges include zero. Few independent stretches of history are available, and resampling cannot recreate different regimes, publication histories or model fits. No statistical significance claim follows.

## Limits of interpretation

The 24 November 2026 extraction supplies latest-revised values for predictors and labels. All 1,650 ledger dates rely on assumptions and zero are verified for the exact observations. Real publication schedules may differ by country and period. Revision leakage remains possible throughout. Retrospective ECOICOP v2 classification limits historical comparability before 2026. Timing checks cannot recover original vintages.

Results concern predictive associations for a national paid-rent inflation proxy. They establish neither economic causality nor forecasts of asking rents, individual properties or investment returns. The short panel, different policy training histories, overlapping targets, retrospective flags and concentration in a few periods limit extrapolation.

## Reproduction and local artifacts

Use the repository environment with the analysis and development extras, the frozen data tree and the accepted Phase 4.1 and 4.2 outputs. From the repository root, reproduce offline into a **new** directory. The command refuses an existing destination.

```sh
PYTHONPATH=src .venv/bin/python -m reii.robustness --output-dir data/outputs/phase4_3a_repeat
diff -qr data/outputs/phase4_3a data/outputs/phase4_3a_repeat
.venv/bin/python -m pytest -q
.venv/bin/ruff check .
.venv/bin/ruff format --check .
git diff --check
```

The [reader notebook](../notebooks/03_forecast_robustness.ipynb) uses the default local [output directory](../data/outputs/phase4_3a/). When generating from scratch, omit the output argument to create that directory. Generated files are local and ignored by Git. The [experiment module](../src/reii/robustness.py) computes the results and the [plotting module](../src/reii/robustness_figures.py) renders them offline.

| Local artifacts | Contents |
|---|---|
| `manifest.json`, `analysis.json` | Input SHA-256 hashes, dependency versions, accepted configuration, delay settings, reproduction differences, periods, units and resampling parameters |
| `features.parquet`, `assignments.parquet`, `split_summary.parquet`, `coverage.csv` | Pre-filter feature frames, eligible assignments, exclusions, maturity, purge and coverage by scenario and policy |
| `tuning.parquet`, `predictions.parquet`, `comparison_predictions.parquet` | 1,000 Ridge tuning records, 7,428 forecasts across 500 eligible scenario-policy splits, and matched scoring subsets |
| `full_metrics.csv`, `common_metrics.csv`, `common_country.csv`, `clean_metrics.csv`, `clean_country.csv` | Full, timing-matched and flag-matched results |
| `countries.csv`, `target_dispersion.csv`, `omissions.csv`, `quarters.csv`, `thirds.csv`, `country_thirds.csv`, `windows.csv` | Both policies, including individual quarterly, rolling and cumulative results |
| `largest_errors.csv`, `contributions.csv`, `concentration.csv`, `quarter_blocks.csv`, `intervals.csv` | Largest misses, exact RMSE attribution and dependence summaries |

The local figures are available in 240 dpi PNG and matching vector SVG. Open [country forecasts](../data/outputs/phase4_3a/figures/01_forecasts.png), [country errors](../data/outputs/phase4_3a/figures/02_country_errors.png), [errors over time](../data/outputs/phase4_3a/figures/03_errors.png), [rolling errors](../data/outputs/phase4_3a/figures/04_rolling.png), [timing sensitivity](../data/outputs/phase4_3a/figures/05_delays.png), [error distributions](../data/outputs/phase4_3a/figures/06_distribution.png) and [RMSE contributions](../data/outputs/phase4_3a/figures/07_contributions.png).

## Validation and review status

- **91 tests passed** in the full suite. [New tests](../tests/test_robustness.py) cover unavailable and empty samples, partial country coverage, target mismatches, endpoint flags, maturity, strict overlap exclusion, temporal ordering, paired contributions and reproducible block draws.
- Two offline runs produced **40 byte-identical files** each, including all 14 figure files. SHA-256 comparisons confirmed that all 34 protected files remained unchanged across raw, processed and analytical data and both prior output directories. The notebook passed schema validation and all five code cells ran offline in IPython.
- Ruff lint and formatting passed on the new modules, tests and notebook. Repository-wide lint still reports the pre-existing unused `targets` variable at `src/reii/data/availability.py:66`. Formatting still flags that file and the example in `docs/temporal_availability_audit.md`. These files were left untouched. `git diff --check` passed.

Phase 4.2 is accepted. **Phase 4.3A awaits review.** Phase 4.3B and later phases remain outside this work.
