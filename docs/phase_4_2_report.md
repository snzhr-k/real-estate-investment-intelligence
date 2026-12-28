# Phase 4.2 — Persistence Baseline and Ridge Regression

**Status:** implementation and delay-adjusted pseudo-real-time evaluation completed; awaiting human review. Phase 4.1 infrastructure was accepted before this experiment. No Phase 4.3 work is included.

## 1. Experimental methodology

The experiment compares whether housing-market and macroeconomic predictors improve forecasts of four-quarter national paid-rent index growth over historical rental dynamics. It consumes the frozen Phase 4.1 feature frames and split assignments. It does not rebuild features, alter assignments, or use one outer test cutoff to reconstruct earlier feature rows.

An origin is a country-quarter row with a forecast cutoff at quarter-end plus 45 or 110 calendar days, at 23:59:59 Europe/Brussels. The target remains `100 * ln(R[t+4] / R[t])`, where each quarterly HICP actual-rent index is the arithmetic mean of its three monthly observations. This measures four quarters from reference quarter `t`; it does not measure four full quarters from the delayed forecast issuance date.

The +110-day policy is primary and +45 days is a timing sensitivity. The paired cutoff comparison uses the intersection of accepted Phase 4.1 country-quarter test assignments. Full +110 results, including eligible observations outside that paired set, are reported separately. Split assignments, target maturity, strict overlap purge, the 20-quarter outer training gate, feature timing, and policy-specific training histories are retained exactly.

### Predeclared inner Ridge tuning rule

Each Ridge configuration selects alpha separately for every outer split from `[0.1, 1.0, 10.0]`. Inner validation expands chronologically within the outer training assignment. Inner training rows must be earlier than the validation quarter, have labels mature by that validation quarter's cutoff under the selected policy, and satisfy `training_origin + 4 quarters < validation_origin`. Country rows remain grouped by quarter. A candidate inner split requires at least 20 distinct mature, purged training quarters. Alpha selection requires at least two eligible inner validation quarters; otherwise alpha `1.0` is used and marked as a fallback. Selection minimizes pooled inner validation MAE. For ties within `1e-12`, prefer `1.0`, then the smaller alpha. Standardization is fitted only on each inner training set and, after alpha selection, refitted on the complete eligible outer training set.

Inner validation rows are drawn only from the accepted outer training assignment. Their target values are used as validation truth after they have matured by the outer cutoff; maturity filtering at each inner cutoff applies to the inner **training labels**, while the inner validation target is necessarily future relative to its own forecast origin. The inner model's features remain those stored on that historical origin row.

## 2. Model definitions

| Configuration | Predictors | Fitting |
|---|---|---|
| Persistence | `rent_growth_4q` | Prediction equals the feature; no fitting |
| Ridge A — rent only | `rent_growth_4q` | `StandardScaler` fitted on training rows, followed by scikit-learn Ridge with intercept |
| Ridge B — rent, HPI and GDP | `rent_growth_4q`, `hpi_growth_4q`, `gdp_growth` | Same training-only pipeline, with alpha selected independently from Ridge A |

The model code uses explicit allowlists. Country, quarter, target, maturity timestamps, support periods, flags, cutoff fields and all other diagnostics are excluded. Ridge A and B use identical outer training rows and all three configurations use identical eligible test keys within each policy.

## 3. Coverage and split behavior

Phase 4.1 provides 285 shared structural origins and 290 full +110 structural origins, with five +110-only structural origins. The eligible outer test sample contains 165 +45 observations and 170 full +110 observations. The primary paired comparison contains 165 observations over 33 quarters under each policy. Full +110 results contain 170 observations; its five extra eligible test observations are reported separately from the five additional structural origins. All five countries remain grouped within each quarterly split.

At the first common test quarter, 2017-Q2, +45 uses 100 mature, purged training rows across 20 quarters, while +110 uses 105 rows across 21 quarters. Training histories continue to differ by policy. They are not represented as identical in paired results. Ridge split diagnostics record selected alpha, fallback status, inner validation coverage and outer training rows/quarters.

## 4. Metrics and interpretation

Metrics are MAE and RMSE in target log-growth percentage points. The report presents pooled metrics, country-specific metrics and the unweighted macro-average of country MAE/RMSE. Positive improvement means lower error: `baseline error − comparison error`; percentage improvement divides that difference by the baseline error and multiplies by 100. Ridge B is compared with Ridge A and both Ridge configurations are compared with persistence. All temporal metrics are descriptive; adjacent four-quarter test targets overlap.

## 5. Results

### Coverage

| Evaluation set | Policy | Eligible test rows | Quarters | Train/test assignment behavior |
|---|---|---:|---:|---|
| Paired cutoff comparison | +45 | 165 | 33 | Same paired country-quarter keys as +110; policy-specific training history |
| Paired cutoff comparison | +110 | 165 | 33 | Same paired country-quarter keys as +45; policy-specific training history |
| Full +110 evaluation | +110 | 170 | 34 | Includes five eligible test rows outside the paired set |

The structural universe is 285 shared origin rows and 290 full +110 origin rows (five +110-only structural origins). Thus the five additional eligible +110 test rows are reported separately from the five additional structural origins. At 2017-Q2, the first paired test quarter, +45 uses 100 training rows/20 quarters and +110 uses 105 rows/21 quarters. Across the accepted outer assignments, 67 test quarters were evaluated (33 +45 and 34 +110).

### Pooled and macro-country metrics

Values are MAE / RMSE in target log-growth percentage points. The paired rows are identical across the two policy columns.

| Evaluation set | Model | Rows | Pooled MAE | Pooled RMSE | Macro-country MAE | Macro-country RMSE |
|---|---|---:|---:|---:|---:|---:|
| Paired +45 | Persistence | 165 | 2.3130 | 3.6633 | 2.3130 | 3.1049 |
| Paired +45 | Ridge A | 165 | 2.3458 | 3.5379 | 2.3458 | 3.0755 |
| Paired +45 | Ridge B | 165 | 2.4499 | 3.4277 | 2.4499 | 3.0831 |
| Paired +110 | Persistence | 165 | 2.3130 | 3.6633 | 2.3130 | 3.1049 |
| Paired +110 | Ridge A | 165 | 2.3414 | 3.5304 | 2.3414 | 3.0732 |
| Paired +110 | Ridge B | 165 | 2.3290 | 3.3236 | 2.3290 | 3.0396 |
| Full +110 | Persistence | 170 | 2.2671 | 3.6149 | 2.2671 | 3.0633 |
| Full +110 | Ridge A | 170 | 2.3031 | 3.4858 | 2.3031 | 3.0340 |
| Full +110 | Ridge B | 170 | 2.2898 | 3.2791 | 2.2898 | 3.0012 |

### Does adding HPI and GDP improve accuracy?

Improvement is defined as comparison error subtracted from the baseline error, so a positive value means lower error for Ridge B.

| Evaluation set | Ridge B vs Ridge A MAE improvement | MAE improvement % | Ridge B vs Ridge A RMSE improvement | RMSE improvement % | B vs persistence MAE improvement | MAE improvement % | B vs persistence RMSE improvement | RMSE improvement % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Paired +45 | -0.1042 | -4.44% | +0.1101 | +3.11% | -0.1369 | -5.92% | +0.2356 | +6.43% |
| Paired +110 | +0.0124 | +0.53% | +0.2069 | +5.86% | -0.0160 | -0.69% | +0.3398 | +9.28% |
| Full +110 | +0.0133 | +0.58% | +0.2068 | +5.93% | -0.0227 | -1.00% | +0.3358 | +9.29% |

On the primary paired +110 sample, Ridge B is slightly better than Ridge A on both metrics, with a larger RMSE difference. Ridge B's MAE is still slightly worse than persistence, while its RMSE is lower. The +45 sensitivity does not repeat the MAE gain: Ridge B has higher MAE than Ridge A and persistence, though lower RMSE than both. The incremental MAE gains under +110 are small and should not be treated as conclusive evidence that HPI and GDP improve forecasts. These are descriptive predictive comparisons; they do not establish causal effects.

### Country-specific paired +110 results

Each country has 33 paired test observations. Entries are MAE / RMSE.

| Country | Persistence | Ridge A | Ridge B |
|---|---:|---:|---:|
| AT | 2.6964 / 3.7080 | 2.1200 / 2.9350 | 2.1982 / 2.8810 |
| CZ | 1.2229 / 1.4861 | 1.4579 / 1.7784 | 1.3705 / 1.8727 |
| DE | 0.1627 / 0.2216 | 0.6416 / 0.6645 | 1.0904 / 1.3379 |
| HU | 4.1462 / 5.0514 | 4.5742 / 5.3246 | 4.2803 / 4.8464 |
| PL | 3.3368 / 5.0573 | 2.9136 / 4.6637 | 2.7057 / 4.2598 |

Country results vary materially. Ridge B lowers MAE relative to Ridge A in CZ, HU and PL, and raises it in AT and DE. Its RMSE is lower in AT, HU and PL, and higher in CZ and DE. Ridge B does not outperform persistence uniformly across countries.

### Alpha selection and fallback

Alpha was selected independently for Ridge A and Ridge B on every outer split. Six of 33 +45 splits and six of 34 +110 splits used the documented `alpha=1.0` fallback for each Ridge configuration because fewer than two inner validation quarters met the rule. For each Ridge configuration, the remaining 55 outer fits used inner expanding validation. The selected-alpha distributions, including fallback selections, were:

| Policy | Model | Alpha 0.1 | Alpha 1.0 | Alpha 10.0 | Fallback splits |
|---|---|---:|---:|---:|---:|
| +45 | Ridge A | 21 | 8 | 4 | 6 |
| +45 | Ridge B | 19 | 7 | 7 | 6 |
| +110 | Ridge A | 24 | 6 | 4 | 6 |
| +110 | Ridge B | 28 | 6 | 0 | 6 |

The diagnostic artifact contains 134 outer/model alpha records and 1,682 inner validation records. Each record keeps validation quarter, training row and quarter counts, validation row count, and candidate alpha MAEs. Alpha selection never uses outer test performance.

## 6. Limitations

- Results are **delay-adjusted pseudo-real-time evaluation**, not genuine real-time or first-release backtesting.
- Availability dates are assumptions rather than verified observation-level publication timestamps.
- Features and target values are latest revised and may contain revision leakage.
- Pre-2026 HICP actual-rent values have the retrospective ECOICOP v2 classification limitation.
- Adjacent test targets overlap, observations share country/time shocks, and the sample is short and dependent.
- +45 and +110 use different eligible training histories; even the first paired test quarter has 20 versus 21 training quarters.
- The target begins at reference quarter `t`, not at the delayed forecast issuance date.
- Predictive differences do not establish causal effects. The target is not asking-rent growth or an investment-return forecast.

## 7. Reproducibility

From the repository root, run:

```sh
PYTHONPATH=src ./.venv/bin/python -m reii.forecasting
```

Inputs are read from `data/outputs/phase4_1/`. Outputs are written locally under `data/outputs/phase4_2/`: predictions, metrics, split hyperparameter diagnostics, inner validation diagnostics and an experiment configuration with Phase 4.1 artifact hashes and source provenance. The files are ignored experimental outputs; raw, processed and analytical inputs remain unchanged.

## 8. Validation

The full project suite passed **74 tests** after the pairing correction. The forecasting tests cover persistence, explicit feature allowlists, training-only scaling, inner chronological/maturity/purge rules, alpha fallback and tie-breaking, outer-target isolation, identical evaluation keys, unique predictions, independent MAE/RMSE and macro-metric calculations, repeated-run determinism, and unchanged Phase 4.1 input hashes through a full run. The generated full evaluation has 1,005 prediction rows (three configurations across 165 +45 and 170 +110 test rows), including 165 paired observations per policy and five additional +110 observations.

Ruff lint and formatting checks pass for the changed Python files. Repository-wide Ruff still flags an existing unused assignment in `src/reii/data/availability.py`; repository-wide formatting also flags that file and a fenced example in `docs/temporal_availability_audit.md`. These unrelated files were not changed. `git diff --check` passes. Phase 4.1 artifact SHA-256 values match those recorded in `data/outputs/phase4_2/experiment_config.json` and remained unchanged during the automated full-run test.

## 9. Paired coverage review correction

The original loader checked the size of the paired sample. A +110-only key could replace a shared key without changing that count. The supplied patch passed `git apply --check` and applied cleanly. Before fitting, the loader now checks the exact intersection of the two test assignments, each policy's five-country quarterly coverage, agreement between origin and test quarters, and finite, identical targets aligned by country and quarter. It also rejects duplicate test assignments and checks any eligibility flag and target copies in the paired artifact. Six regression cases cover these failure modes, including a key substitution that preserves the row count.

For each model and cutoff, the evaluator checks the keys explicitly marked as paired. The configuration reports counts calculated from validated keys and full +110 predictions. Independent checks on the real assignments confirmed **165 identical paired keys across 33 quarters** for both policies, with zero actual-target mismatches. Full +110 has **170 test keys across 34 quarters**. Its five additional test rows come from 2017-Q1. The five additional structural origins come from 2011-Q1. Training counts matched the assignments in all 67 policy splits, including 100 rows over 20 quarters at +45 and 105 over 21 at +110 in 2017-Q2.

### Comparison with the preserved Phase 4.2 outputs

The corrected run and a control using the original `forecasting.py` from commit `36fab87` used separate temporary directories and the same Phase 4.1 artifacts. SHA-256 checks confirmed that all nine Phase 4.1 files and all five original Phase 4.2 files remained unchanged.

| Comparison with the original saved run | Result |
|---|---|
| 1,005 predictions | 45 Ridge B predictions differed by at most 1.78 × 10⁻¹⁵ log-growth percentage points. Persistence and Ridge A matched exactly. |
| 63 metric rows | Four MAEs and three RMSEs differed by at most 4.45 × 10⁻¹⁶ and 8.89 × 10⁻¹⁶ points respectively. Both paired pooled comparisons matched exactly. |
| 134 Ridge selections | All selected alphas and fallback flags matched. Pooled inner candidate MAEs differed in 12 records by at most 8.89 × 10⁻¹⁶ points. |
| 1,682 inner validation records | All split keys and counts matched. Of the candidate MAEs, 422 values in 349 records differed by at most 8.89 × 10⁻¹⁶ points. |
| Coverage and configuration | All training counts, test keys, paired membership, actual targets and the configuration matched exactly. |

**The corrected and unpatched control runs produced byte-identical copies of all five outputs.** The control reproduced the small differences from the original saved run. They are consistent with floating-point rounding in Ridge B. The precise source of that variation between runs is unresolved. The largest change in a derived percentage improvement was below 2 × 10⁻¹⁴ percentage points. No reported score, alpha choice or conclusion changed at the displayed precision. Phase 4.2 remains pending human review.
