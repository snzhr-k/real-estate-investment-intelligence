# Phase 4.1 — Backtesting Infrastructure Validation

**Status:** implementation and sample-generation infrastructure complete for review. This phase produces no model predictions or performance metrics. All coverage below is for a **delay-adjusted pseudo-real-time evaluation** based on documented timing assumptions and latest-revised values.

## Input inspection and validation

The implementation loaded the actual analytical artifacts and adjacent metadata:

| Input | Rows | Validation result |
|---|---:|---|
| `pilot_dataset.parquet` | 330 | Five approved countries, 2010-Q1–2026-Q2, unique country-quarter keys, expected rent/HPI/GDP columns |
| `candidate_targets.parquet` | 330 | Keys match the panel; 310 non-null labels; values match `100 * ln(R[t+4] / R[t])` |
| `rent_monthly.parquet` | 990 | Unique country-month keys; three month values support each quarterly mean |
| `availability_ledger.parquet` | 1,650 | 990 HICP, 330 HPI, 330 GDP rows; unique indicator-country-reference-period keys |

The loader checks file hashes against metadata, the ledger's input hashes, source selectors, source-to-indicator mappings, frequency, geography and period grids. It cross-checks ledger values against the Phase 2 monthly rent and quarterly panel values, and recomputes quarterly rent means and target labels. No source selector or value was changed. Zero observation-level publication dates are verified. No raw or analytical source artifact was modified.

## Implemented timing and feature rules

Forecast cutoffs are quarter-end +45 or +110 calendar days at **23:59:59 Europe/Brussels**, with timezone-aware timestamps. Each quarterly rent mean requires all three monthly observations. HICP base availability uses month-end +30 days; HPI and GDP base availability use quarter-end +110 days. Where an exact verified date exists, the resolver uses it; otherwise it reads the appropriate ledger assumption. Missing/unverified values remain missing.

The feature builder emits only:

- `rent_growth_4q = 100 * ln(R[t] / R[t-4])`, requiring both quarterly means and all six monthly observations at the origin cutoff.
- `hpi_growth_4q = 100 * ln(H[q] / H[q-4])`, using the latest eligible HPI quarter `q` whose two endpoints are available by the cutoff.
- `gdp_growth`, using the latest eligible value from the selected Eurostat `B1GQ / CLV_PCH_SM / SCA` series.

Feature rows carry their cutoff, source identifiers, support quarters/months, target support quarters, target maturity time and provisional flags. HPI and GDP references are constrained to quarters at or before the forecast origin. No forward fill, backward fill or imputation is used. Historical values remain latest revised, including the retrospective ECOICOP v2 classification limitation.

For HPI growth, the resolver first chooses the latest HPI observation eligible by the cutoff. It then checks that observation's four-quarter base. If the base is absent, invalid, or unavailable, the feature is missing; the resolver does not switch to an earlier growth window. If the current HPI observation itself is not eligible, the resolver may still choose the latest earlier eligible observation.

Target input validation now checks label presence as well as the approved formula. A label must exist when both rent endpoints are present, finite and positive; it must be missing when an endpoint is unavailable. The final four quarters of target origins remain legitimately unlabeled because their endpoints are outside the analytical panel.

## Expanding-window and paired sample results

| Sample | Structural origins | Eligible test rows | Test quarters | First eligible test quarter |
|---|---:|---:|---:|---|
| +45-day policy | 285 | 165 | 33 | 2017-Q2 |
| +110-day full universe | 290 | 170 | 34 | 2017-Q1 |
| Shared paired test sample | 285 shared structural origins | 165 | 33 | 2017-Q2 |
| Paired sample after excluding provisional rows under both policies | — | 151 | 33 | 2017-Q2 |

The five additional +110 structural origins are kept in a separate artifact and are not included in paired scores. All five countries in each test quarter are assigned together. No predictions are emitted.

The paired test set is created from actual country-quarter keys assigned to test under both policies; the reported 33 paired quarters are counted from those paired keys. The `paired_structural_sample.parquet` distinguishes shared structural origins and paired-test eligibility, `paired_test_sample.parquet` contains paired outer test rows, `split_assignments.parquet` records policy-specific train and test assignments, and `plus110_full_structural_sample.parquet` retains the full +110 evaluation universe. The +110-only origins remain separately listed. Pairing test rows does **not** make training histories identical: at the first common test quarter, 2017-Q2, +45 uses 20 mature, purged training quarters (100 country-quarter rows), while +110 uses 21 (105 rows). This difference is retained in the JSON diagnostics and must be considered when interpreting later paired model comparisons.

| Policy | Distinct mature, purged training quarters per eligible split (min / median / max) | Repeated immature-label exclusions across eligible splits | Repeated strict-overlap purge exclusions | Structural rows excluded before the 20-quarter gate |
|---|---:|---:|---:|---:|
| +45 | 20 / 36 / 52 | 495 | 165 | 120 |
| +110 full | 20 / 36.5 / 53 | 510 | 170 | 120 |

The maturity counts are repeated across expanding splits, not unique rows. Each label maturity check requires all three monthly observations in both `R[s]` and `R[s+4]`. A label must mature by the test cutoff, and the strict purge independently requires `s+4 < T0`; a target endpoint equal to `T0` is excluded. Test quarters begin only after the 20-distinct-quarter training gate.

## Missingness and provisional flags

Feature values missing among labeled candidate origins occur only at the start of the available history:

| Policy | Rent growth missing | HPI growth missing | GDP growth missing | Labeled origins missing at least one feature |
|---|---:|---:|---:|---:|
| +45 | 20 | 25 | 5 | 25 |
| +110 | 20 | 20 | 0 | 20 |

Each individual feature-missing count is 4 or 5 rows per country as shown in `backtesting_infrastructure_report.json`. Within the structural universes, provisional flags affect 11 (+45) and 13 (+110) rows. In the paired test set, 154 rows pass the +45 flag filter, 152 pass +110, and 151 pass both.

## Timing sensitivities

- Timing controls are independent: HICP monthly +30/+45, HPI quarterly +110/+120, GDP quarterly +110/+120, and the date-only strict next-day boundary can be selected separately. The same HICP choice drives both rent feature availability and label maturity.
- With HICP month-end +45 days and inclusive date-only treatment at 23:59:59, +45 retains 285 complete structural origins. Under the strict next-day interpretation, the last monthly observation of `R[t]` falls after the cutoff: **zero +45 origins** retain an eligible denominator and complete feature row.
- At a +110 cutoff, HPI +120 alone contracts the full universe from 290 to 285 complete origins. GDP +120 alone retains 290. Setting both HPI and GDP to +120 retains 285. These are separate timing diagnostics; they do not train models or calculate robustness metrics.

These are assumption sensitivities. They do not reconstruct first-release vintages or establish that a given observation was historically available.

## Artifacts and reproducibility

Run from the repository root:

```sh
PYTHONPATH=src ./.venv/bin/python -m reii.backtesting
```

The command writes local, ignored artifacts to `data/outputs/phase4_1/`:

- `features_plus45.parquet` and `features_plus110.parquet`
- `plus110_full_structural_sample.parquet`
- `paired_structural_sample.parquet` and `paired_test_sample.parquet`
- `plus110_only_structural_origins.parquet`
- `split_summary.parquet` and `split_assignments.parquet`
- `backtesting_infrastructure_report.json`

Validation for the review corrections completed with the full project suite (56 tests passing), including regressions for missing and unavailable HPI bases, target missingness/formula checks, date-only type normalization and timezone boundaries, independent delay controls, shared HICP maturity timing, and mismatched country-level paired assignments. Ruff checks and formatting checks pass for the changed Python files. Repository-wide checks still report pre-existing issues outside this correction: Ruff flags an unused `targets` assignment in `src/reii/data/availability.py`, and Ruff formatting identifies `src/reii/data/availability.py` plus a fenced example in `docs/temporal_availability_audit.md` as unformatted. Those unrelated files were left untouched. The rebuilt artifacts retain the accepted counts: 285 shared structural origins, 165 paired test rows over 33 paired quarters, 290 full +110 origins (five additional), 151 flag-clean paired rows, and at least 20 mature, purged training quarters at the first paired test origin. The first common quarter's policy-specific training histories are 20 quarters/100 rows (+45) and 21 quarters/105 rows (+110). `git diff --check` passes. The split assignments contain only sample keys and partition roles; there are no prediction or metric columns. This implementation keeps the accepted country scope, national geography, quarterly frequency, HICP rent aggregation, target and selectors fixed. It does not claim genuine real-time or first-release backtesting, and predictive associations are not causal effects.
