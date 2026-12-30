# Phase 4.3B — Exploratory nonlinear model comparison

**Delay-adjusted pseudo-real-time evaluation · submitted for review**

All results below use assumed availability dates and latest-revised inputs and outcomes. Later revisions may leak into historical forecasts. The fixed forest is exploratory.

## Decision for review

**Keep Ridge B as the main reference when large misses matter and pooled RMSE is the criterion.** It has the lowest pooled RMSE at both issuance dates. The forest has the lowest primary MAE (2.2890) and macro-country RMSE (3.0070), but its pooled RMSE exceeds Ridge B's by 0.1125 points. It underpredicts every observation in the highest growth decile. Its gains against Ridge B disappear in the last third of the evaluation.

**Retain persistence as the benchmark for typical absolute error.** It has the smallest pooled median absolute error, wins on 94 of 165 primary keys against the forest and has the lowest +45 MAE. The forest's primary MAE advantage over persistence is just 0.0240 points and changes sign after excluding five large misses. There is no consistent winner. The block comparisons support caution about generalizing any ranking.

This comparison tests a different functional form with Ridge B's predictors. The Ridge A versus B comparison in the [accepted robustness study](phase_4_3a_report.md) remains the direct test of the incremental value of HPI and GDP.

## Frozen experiment

The [protocol](backtesting_protocol.md) and [Phase 4.2 experiment](phase_4_2_report.md) define the national panel for Austria, Czechia, Germany, Hungary and Poland. The target is `100 * ln(R[t+4] / R[t])`. Each R averages all three monthly HICP actual-rent observations (`prc_hicp_minr / I25 / CP0411`). The target spans four quarters from reference quarter t. Issuance 110 or 45 calendar days after quarter-end at 23:59:59 Europe/Brussels shortens the remaining horizon.

- **Persistence (P)** predicts trailing four-quarter rent log growth. **Ridge A** uses that growth alone. **Ridge B** adds four-quarter log growth of the latest eligible HPI (`prc_hpi_q / I25_Q / TOTAL`) and selected real GDP year-on-year growth (`namq_10_gdp / B1GQ / CLV_PCH_SM / SCA`). The comparison reads their saved predictions.
- **Random Forest (RF)** uses only `rent_growth_4q`, `hpi_growth_4q` and `gdp_growth`. The [decision log](decisions.md) records the configuration frozen before fitting. Every eligible split gets a fresh scikit-learn `RandomForestRegressor` with `n_estimators=300`, `max_depth=2`, `min_samples_leaf=5`, `min_samples_split=10`, `max_features=1.0`, `bootstrap=True`, `random_state=43`, `criterion="squared_error"` and `n_jobs=1`. There is no search, scaling, country identifier or outcome-driven adjustment.
- Each fit uses the accepted expanding assignment. All eligible countries from an origin stay together. Each feature row retains its own historical cutoff. A label enters only after all six monthly rents at its two endpoints are available by assumption, with `s+4 < t` and at least 20 eligible training quarters. Missing features are never filled. The model sees only training outcomes. Held-out labels enter eligibility checks and scoring.
- Baseline keys come from Phase 4.1. Sensitivities use Phase 4.3A frames and assignments. Recomputing eligibility reproduced the saved assignments and split summaries. Ridge B's training keys are established from the shared assignments and their provenance. The original prediction files record counts rather than individual training keys. Independent checks matched the forest's train and test key hashes to both partitions of every accepted split. All models agree on forecast keys, cutoff, truth, training counts and paired membership.

### Coverage and support

| Base policy | Structural rows | Eligible test rows | Eligible quarters | No complete test rows¹ | Insufficient training¹ | First paired training rows / quarters |
|---|---:|---:|---:|---:|---:|---:|
| +110 primary | 290 | 170 | 34 | 8 | 24 | 105 / 21 |
| +45 sensitivity | 285 | 165 | 33 | 9 | 24 | 100 / 20 |

¹ Counts of excluded origin quarters out of 66 per policy, including early missing predictors and the unlabeled tail. Across the 33 common splits, each policy excludes 495 immature training rows and purges another 165, counting repeated exclusions across fits.

The paired sample has **165 identical country-quarter keys** per policy from 2017-Q2 through 2025-Q2, with endpoints from 2018-Q2 through 2026-Q2. The five extra +110 structural keys are in 2011-Q1. The five extra +110 test keys are in 2017-Q1. Training histories differ across policies.

Across eight assignment scenarios and two policies, 500 of 1,056 candidate splits were eligible. The remaining 556 had insufficient training quarters (360) or no complete test rows (196). The local `support.csv` lists each excluded quarter and reason. Training ranged from 100 to 265 rows. The smallest observed tree leaf had five distinct training observations. **No otherwise eligible split failed forest support.** The 500 fits produced 2,476 forest forecasts, including repeated keys under different timing assumptions.

## Comparison

Errors are predictions minus observed growth, in log-growth percentage points. Negative mean error indicates underprediction. Macro scores average the individual country statistics equally, including each country's median. The balanced samples have identical pooled and macro MAE and signed means. Pooled RMSE weights each squared miss equally before taking a single square root, giving larger misses more influence than averaging country RMSEs.

| Sample | Model | MAE | Pooled RMSE | Median absolute error | Mean error | Macro RMSE | Macro median absolute error |
|---|---|---:|---:|---:|---:|---:|---:|
| Paired +110 | P | 2.3130 | 3.6633 | 1.0331 | −0.1924 | 3.1049 | 1.4660 |
| | A | 2.3414 | 3.5304 | 1.2152 | −1.1227 | 3.0732 | 1.8428 |
| | B | 2.3290 | **3.3236** | 1.4663 | −1.1815 | 3.0396 | 1.7845 |
| | RF | **2.2890** | 3.4360 | 1.2621 | −1.2765 | **3.0070** | 1.9187 |
| Paired +45 | P | **2.3130** | 3.6633 | 1.0331 | −0.1924 | 3.1049 | 1.4660 |
| | A | 2.3458 | 3.5379 | 1.2332 | −1.1391 | 3.0755 | 1.8504 |
| | B | 2.4499 | **3.4277** | 1.6048 | −1.2927 | 3.0831 | 2.0192 |
| | RF | 2.3289 | 3.4750 | 1.2523 | −1.4078 | **3.0286** | 1.9612 |
| Full +110 | P | 2.2671 | 3.6149 | 1.0182 | −0.2088 | 3.0633 | 1.4501 |
| | A | 2.3031 | 3.4858 | 1.1815 | −1.1162 | 3.0340 | 1.7578 |
| | B | 2.2898 | **3.2791** | 1.4236 | −1.1494 | 3.0012 | 1.7839 |
| | RF | **2.2424** | 3.3878 | 1.2111 | −1.2351 | **2.9699** | 1.7815 |

The five unpaired +110 observations alone give MAE / RMSE of 0.7510 / 1.2018 for P, 1.0371 / 1.3506 for A, 0.9962 / 1.0308 for B and 0.7039 / 0.7915 for RF. This single quarter is excluded from paired scores.

### How often did the forest improve?

Positive gain means lower forest error. Percentage gain is `100 × (reference metric − forest metric) / reference metric`. Strict wins count country-quarter keys with lower absolute error or origin quarters with lower pooled RMSE. The full comparison keeps all four models matched within +110.

| Sample | Reference | MAE gain | RMSE gain | Absolute error wins | Quarter wins |
|---|---|---:|---:|---:|---:|
| Paired +110 | P | +1.04% | +6.20% | 71/165 (43.03%) | 18/33 |
| | A | +2.24% | +2.67% | 97/165 (58.79%) | 22/33 |
| | B | +1.72% | −3.38% | 87/165 (52.73%) | 15/33 |
| Paired +45 | P | −0.69% | +5.14% | 72/165 (43.64%) | 17/33 |
| | A | +0.72% | +1.78% | 101/165 (61.21%) | 23/33 |
| | B | +4.94% | −1.38% | 94/165 (56.97%) | 17/33 |
| Full +110 | P | +1.09% | +6.28% | 73/170 (42.94%) | 19/34 |
| | A | +2.64% | +2.81% | 100/170 (58.82%) | 23/34 |
| | B | +2.07% | −3.32% | 91/170 (53.53%) | 16/34 |

## Countries and time

Paired +110 entries give MAE / RMSE. Each country has 33 test observations. The final two columns describe the forest. The local metrics and comparison files include all four statistics, gains and wins by country and policy.

| Country | P | A | B | RF | RF median absolute error | RF mean error |
|---|---:|---:|---:|---:|---:|---:|
| AT | 2.696 / 3.708 | 2.120 / 2.935 | 2.198 / 2.881 | 1.930 / 2.693 | 1.289 | −0.380 |
| CZ | 1.223 / 1.486 | 1.458 / 1.778 | 1.371 / 1.873 | 1.466 / 1.862 | 1.262 | −0.845 |
| DE | 0.163 / 0.222 | 0.642 / 0.664 | 1.090 / 1.338 | 0.655 / 0.755 | 0.644 | +0.604 |
| HU | 4.146 / 5.051 | 4.574 / 5.325 | 4.280 / 4.846 | 4.594 / 5.339 | 5.018 | −3.409 |
| PL | 3.337 / 5.057 | 2.914 / 4.664 | 2.706 / 4.260 | 2.800 / 4.386 | 1.380 | −2.353 |

Austria is the only country where RF beats all three references on both measures. In stable Germany (target SD 0.341), RF beats B but improves on persistence on only one key. In more volatile Hungary and Poland (SD 4.163 and 3.910), RF forecast SDs are only 1.334 and 0.875. Both countries show substantial negative mean errors. Hungary accounts for −0.1485 points of the forest's pooled RMSE difference against B, offset in part by Austria and Germany.

**Country omission** rescores existing predictions on 132 keys per omission. The fits still use all five countries. Removing Austria or Germany reverses RF's MAE gain against B (−0.017 and −0.059). Only omitting Hungary reverses the RMSE deficit against B (+0.055). Against persistence, the MAE gain reverses without Austria (−0.162) or Poland (−0.104), while the RMSE gain survives every single omission.

| Origin third, 55 keys each | P | A | B | RF |
|---|---:|---:|---:|---:|
| 2017-Q2–2019-Q4 | 1.350 / 2.251 | 1.621 / 2.297 | 1.443 / 2.091 | 1.168 / 1.880 |
| 2020-Q1–2022-Q3 | 3.806 / 5.094 | 3.872 / 5.239 | 3.323 / 4.507 | 3.214 / 4.480 |
| 2022-Q4–2025-Q2 | 1.783 / 3.040 | 1.531 / 2.162 | 2.221 / 2.908 | 2.485 / 3.437 |

RF leads both measures in the first two thirds and ranks last on both in the final third. Its trailing four-origin RMSE peaks at 5.784 ending 2022-Q1 and falls to 1.433 at the last origin. The final four forecasts therefore give a different impression from the entire last third.

## Timing and provisional observations

Delays in the table are days after month-end for HICP and quarter-end for HPI and GDP. Scores are on 165 matched keys for each feasible timing run. The two counts give full eligible rows before matching. The strict run has no within-scenario cutoff pairs. Its +110 results use the same common baseline keys.

| HICP / HPI / GDP | Full +45 / +110 rows | +110 RF MAE / RMSE | +110 B MAE / RMSE |
|---|---:|---:|---:|
| 30 / 110 / 110 | 165 / 170 | 2.2890 / 3.4360 | 2.3290 / 3.3236 |
| 45 / 110 / 110 | 165 / 170 | 2.2890 / 3.4360 | 2.3290 / 3.3236 |
| 30 / 120 / 110 | 165 / 165 | 2.3501 / 3.4754 | 2.3901 / 3.3672 |
| 30 / 110 / 120 | 165 / 170 | 2.2802 / 3.4287 | 2.3943 / 3.3794 |
| 30 / 120 / 120 | 165 / 165 | 2.3289 / 3.4750 | 2.4499 / 3.4277 |
| 45 / 120 / 120 | 165 / 165 | 2.3289 / 3.4750 | 2.4499 / 3.4277 |
| Strict 45 / 110 / 110 | 0 / 170 | 2.2890 / 3.4360 | 2.3290 / 3.3236 |

All feasible +45 runs give RF 2.3289 / 3.4750 because both macro series already lag by a quarter. With strict next-day rent eligibility, the denominator's final month misses +45 issuance and all 66 candidate +45 splits are ineligible. Under +110, delaying HPI or both macro indicators reverses RF's MAE advantage over persistence (2.3130). RF retains lower MAE and higher pooled RMSE than B in every feasible timing comparison.

**Provisional flags.** Scoring existing predictions on the clean subset isolates composition. Clean refitting uses assignments after removing flagged rows from training and testing. The filter covers all monthly rent inputs to trailing growth and both target quarters, both HPI endpoints and selected GDP. Each method uses the same 151 common keys over 33 quarters (AT 33, CZ 33, DE 23, HU 29, PL 33). Full clean refits yield 154 tests at +45 and 157 at +110.

| Policy and treatment | P | A | B | RF |
|---|---:|---:|---:|---:|
| +110 score only | 2.4093 / 3.7452 | 2.4377 / 3.6557 | 2.3830 / 3.4101 | 2.3760 / 3.5504 |
| +110 refit | 2.4093 / 3.7452 | 2.4374 / 3.6557 | 2.3858 / 3.4113 | 2.3750 / 3.5501 |
| +45 score only | 2.4093 / 3.7452 | 2.4434 / 3.6637 | 2.5116 / 3.5242 | 2.4388 / 3.5808 |
| +45 refit | 2.4093 / 3.7452 | 2.4431 / 3.6637 | 2.5139 / 3.5251 | 2.4378 / 3.5804 |

At +110 the MAE gain over B shrinks to 0.0108 after clean refitting. RF's own MAE shifts by about 0.001 between the two clean treatments. The scoring mix matters more than retraining here. Endpoint flags are retrospective and cannot be used to select forecasts at issuance.

## Diagnostics and concentration

**Range and high growth.** Actual paired growth ranges from −2.186 to 17.223. At +110 RF spans only 1.516 to 7.493, A spans 0.785 to 9.148 and B spans −0.730 to 8.372. A squared-error forest averages training leaf outcomes and cannot extrapolate beyond its training target range. For Poland at origin 2021-Q4, the largest available training target was 9.975. The forest predicted 4.658 against 17.223 at endpoint 2022-Q4.

The predeclared upper decile uses the 90th percentile of the 165 unique paired actuals (9.888). All 17 high-growth outcomes across 13 origins were underpredicted by RF. Their +110 MAE / RMSE was **8.286 / 8.487**, versus 4.967 / 6.328 for P, 7.500 / 8.266 for A and 7.069 / 7.481 for B. This retrospective diagnostic cannot identify high-growth cases in advance.

**Training and generalization.** Across paired +110 splits, the arithmetic means of split-level training MAE and RMSE were 0.961 and 1.356. The corresponding held-out means were 2.289 and 2.972. At +45 these pairs were 0.963 / 1.377 and 2.329 / 3.029. Averaging quarterly RMSE differs from pooling squared errors across quarters. Test MAE exceeded training MAE in 27 of 33 primary splits, and the same count held for RMSE. The gap is consistent with some overfitting, but in-sample optimism, changing growth ranges and shared shocks also matter. The narrow forecasts suggest difficulty representing extremes even with a shallow model. Reusing the same short histories across 300 trees does not create independent information.

**Training-only importance.** Average normalized impurity reductions across paired fits were 50.6% rent, 31.5% HPI and 17.8% GDP at +110, and 51.6%, 24.6% and 23.8% at +45. These shares reflect the splits chosen on training data. Correlated predictors, available split points and changing histories can shift them. They measure neither causal influence nor incremental out-of-sample benefit. No diagnostic changed the configuration.

**Large errors.** On each comparison, rank the 165 keys by the larger absolute miss of the two models. Each key contributes `(reference error² − RF error²) / [n × (reference RMSE + RF RMSE)]` to the net pooled RMSE gain. The final column independently recomputes both gains after excluding the five largest misses for that pair from scoring only.

| +110 reference | Net RMSE gain | Five largest misses' contribution | Remaining 160 MAE / RMSE gain |
|---|---:|---:|---:|
| P | +0.2273 | +0.1379 | −0.0526 / +0.1044 |
| A | +0.0944 | +0.0447 | +0.0453 / +0.0601 |
| B | −0.1125 | −0.0671 | +0.0689 / −0.0546 |

The five largest misses explain about 61% of the RMSE gain over P and 60% of the deficit against B. The RMSE rankings survive removal, while the MAE advantage over persistence depends on those observations. Against P, the 2020-Q1 and 2021-Q1 origins contribute a combined +0.1653 to the net RMSE gain. Against B, 2022-Q3 and 2022-Q4 contribute approximately −0.092. These are descriptive decompositions of the full scores.

## Uncertainty and limits

The [Phase 4.3A](phase_4_3a_report.md) moving-block procedure resamples contiguous, non-wrapping origin blocks with replacement, keeping countries and model forecasts together. Each of 5,000 draws (seed 4301) truncates the last block to 33 quarters. Four quarters match the target horizon. Eight allow longer dependence. These descriptive 2.5th–97.5th percentiles apply to paired reference-minus-forest differences.

| +110 reference | Metric | Four quarters | Eight quarters |
|---|---|---:|---:|
| B | MAE | [−0.209, +0.300] | [−0.249, +0.342] |
| B | RMSE | [−0.465, +0.276] | [−0.510, +0.362] |
| P | MAE | [−0.534, +0.537] | [−0.639, +0.646] |
| P | RMSE | [−0.407, +0.830] | [−0.479, +0.929] |

Every interval at both cutoffs includes zero. Adjacent four-quarter targets overlap, training samples expand and countries share shocks. The 33 quarters provide few independent blocks. Resampling fixed errors cannot recreate unseen regimes or estimation uncertainty. The results do not establish statistical superiority.

The 24 November 2026 extraction has zero verified observation-level publication dates among 1,650 ledger records. Real national delays may differ. Latest-revised feature and target values may leak later revisions. Pre-2026 ECOICOP v2 HICP classifications are retrospective. The results cover national paid-rent inflation only. They support no causal, asking-rent, individual-property or investment-return inference.

## Reproduction and review

Use the repository environment with analysis and development extras and the accepted local files through Phase 4.3A. The [experiment](../src/reii/forest.py) refuses existing destinations. Omit the output argument on a first run to create the default directory. For an independent offline repeat from the repository root use a fresh path.

```sh
PYTHONPATH=src .venv/bin/python -m reii.forest --output-dir data/outputs/phase4_3b_repeat
diff -qr data/outputs/phase4_3b data/outputs/phase4_3b_repeat
.venv/bin/python -m pytest -q
.venv/bin/ruff check .
.venv/bin/ruff format --check .
git diff --check
```

The [notebook](../notebooks/04_random_forest_comparison.ipynb) reads [local outputs](../data/outputs/phase4_3b/) without fitting. Generated artifacts are ignored by Git.

| Files | Contents |
|---|---|
| `manifest.json`, `support.csv`, `diagnostics.csv` | Input SHA-256 hashes, packages, parameters, seeds, eligibility, exclusions, assignment digests, training and test errors, leaf support and importances |
| `predictions.parquet`, `matched.parquet` | All 9,904 model forecasts and the matched timing and clean subsets |
| `metrics.csv`, `comparisons.csv`, `scenario_full.csv` | Scores, gains and wins by evaluation sample, policy, aggregation and country, with separate full scenario scores. Macro rows use the underlying pooled win counts. |
| `quarters.csv`, `ranges.csv`, `high_growth.csv` | Quarterly, cumulative and trailing errors, ranges and upper-decile misses |
| `intervals.csv`, `contributions.csv`, `concentration.csv` | Paired resampling, individual RMSE contributions and exclusion sensitivity |

The [figure module](../src/reii/forest_figures.py) produces 240 dpi PNG and matching vector SVG files for [country forecasts](../data/outputs/phase4_3b/figures/01_forecasts.png), [pooled accuracy](../data/outputs/phase4_3b/figures/02_accuracy.png), [thirds](../data/outputs/phase4_3b/figures/03_thirds.png), [rolling errors](../data/outputs/phase4_3b/figures/04_rolling.png), [scatter plots](../data/outputs/phase4_3b/figures/05_scatter.png), [country errors](../data/outputs/phase4_3b/figures/06_countries.png) and [training diagnostics](../data/outputs/phase4_3b/figures/07_training.png).

- **104 tests passed**, including 13 [forest cases](../tests/test_forest.py). All six notebook code cells ran offline and the notebook schema validated.
- Separate temporary runs reproduced all **28 files byte for byte**. Hashes of all 74 protected data and prior experiment files remained unchanged. The shared block and contribution functions reproduced the original Phase 4.3A results within 1e-12 absolute tolerance.
- Ruff lint and formatting passed on all changed files. Repository-wide lint still reports the existing unused `targets` at `src/reii/data/availability.py:66`. Formatting still flags that file and the example at `docs/temporal_availability_audit.md:137`. Both files remain untouched. `git diff --check` passed.

**Phase 4.3A is accepted. Phase 4.3B awaits human review.** Phase 5 has not started.
