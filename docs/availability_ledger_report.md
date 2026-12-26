# Phase 3.3 — Historical Availability Ledger

**Status:** completed for review. This is a delay-adjusted pseudo-real-time availability audit. It is not a first-release or genuine real-time backtest. The source values are latest revised values from the frozen Phase 2 extraction; publication timing below is assumed unless a date is explicitly marked verified.

## Scope and inputs

The audit preserves the approved national scope (AT, CZ, DE, HU, PL), quarterly arithmetic mean of three monthly HICP actual-rent observations, target `100 * ln(R[t+4] / R[t])`, and Phase 2 selectors:

| Indicator | Exact selected source | Ledger observations |
|---|---|---:|
| HICP actual rents | Eurostat `prc_hicp_minr`, `I25 / CP0411`, monthly | 990 |
| HPI | Eurostat `prc_hpi_q`, `I25_Q / TOTAL`, quarterly | 330 |
| GDP | Eurostat `namq_10_gdp`, `B1GQ / CLV_PCH_SM / SCA`, quarterly | 330 |
| **Total** |  | **1,650** |

Inputs are the 330-row `pilot_dataset.parquet`, 330-row `candidate_targets.parquet`, 990-row `rent_monthly.parquet`, and their extraction metadata. The frozen build was made at `2026-11-24T15:27:27.166453Z` from Eurostat requests made 2026-11-24. Dataset `source_updated` and extraction timestamps identify the snapshot, not historical observation release dates. The selected values are latest revised.

The ledger is [`data/analytical/availability_ledger.parquet`](../data/analytical/availability_ledger.parquet); its build metadata is [`availability_ledger.metadata.json`](../data/analytical/availability_ledger.metadata.json). Rebuild it with `PYTHONPATH=src ./.venv/bin/python -m reii.data.availability`.

## Ledger fields and date status

Each row is one source observation keyed by country, indicator and reference period. It preserves value, source flag, selector, source dataset, source update time, extraction timestamp and source-response SHA-256. `publication_date_verified` is null for all 1,650 records: the frozen extraction has no observation-level release date, and the audited archive evidence does not establish a date for each exact country-period selected observation. A Eurostat release notice or a national flash headline is not treated as an observation-level date for this exact series.

The `evidence_type` is `assumed_availability` for present values and `unavailable_unverified` for a missing value. Assumed dates are not written into the verified-date field. No values are missing in this frozen panel, so all 1,650 records carry an assumption and zero carry verified publication dates. The four `eligible_at_reference_plus...` fields describe a source observation against its own reference period's +45/+110 date; forecast-origin selection still compares its assumed availability date with that origin's actual cutoff.

| Source | Primary availability assumption | Sensitivity | Limitation |
|---|---|---|---|
| Monthly HICP actual rent | Month-end +30 calendar days, applied separately to each month | Month-end +45 days; strict next-day rule where same-date availability is ambiguous | No exact selected-series dates. ECOICOP v2 back-series before its 2026 introduction is retrospectively classified; it is not evidence that v2 values existed historically. |
| Quarterly HPI | Quarter-end +110 calendar days | +120 days | No complete observation-specific Eurostat first-release/revision history. An individual dated release example does not certify every country and quarter. |
| Selected quarterly Eurostat GDP | Quarter-end +110 calendar days | +120 days | No national GDP vintage series in `ei_na_q_vtg` for the required countries. National flash estimates are not equivalent to this Eurostat selector. |

These are common fallback delays, not findings of common release behavior across countries. No unverified date was inferred from another country, a European aggregate, a dataset update timestamp or a differently defined national release.

## Target maturity and chronological sample

For quarter `q`, let `A(i,m)` be the assumed availability date of monthly rent observation `m` for country `i`. The assumed availability of quarterly rent is `D(i,q) = max(A(i,m))` over all three months in `q`; the quarterly mean is usable only if all three monthly values exist. A training target from origin `s` is eligible at test cutoff `C(i,t)` only when both of its quarterly indices are available:

`M(i,s) = max(D(i,s), D(i,s+4)) <= C(i,t)`.

This explicitly checks the three denominator months and three endpoint months. The future endpoint is not available at forecast origin `s`; it becomes a training label only at a later test cutoff after the assumed publication dates for all endpoint months. The target value itself still comes from the current latest-revised extract, so label timing does not remove revision leakage.

After the maturity check, apply the accepted strict overlap purge for a test block beginning at `T0`: keep a training origin only when `s+4 < T0`. All five country rows for a quarter remain together. On the common paired evaluation window, the first test quarter is 2017-Q2, with 20 distinct purged training quarters (100 country-quarter rows) under +45 and 21 (105 rows) under +110. The extra initial +110 quarter is outside the paired comparison.

If the +110 structural universe is reported on its own, its first gated test quarter is 2017-Q1 and its full test span is 2017-Q1–2025-Q2 (34 quarters, 170 candidate rows). The paired comparison deliberately uses the later shared start, 2017-Q2.

Across the 33 common evaluation quarters (2017-Q2–2025-Q2), the fallback maturity calculation drops 3 not-yet-mature origin quarters per test split (15 country rows per split, 495 repeated split-level row exclusions in total). The strict overlap purge then removes the one mature origin quarter ending at the test quarter (5 rows per split, 165 repeated split-level exclusions). These are repeated expanding-window exclusions, not counts of unique source rows. The minimum of 20 distinct mature, purged training quarters is met at the first paired test quarter. With complete-case predictor selection and the 20-quarter gate, the delay-adjusted pseudo-real-time sample is structurally sufficient for the planned small comparison, subject to the limitations below; this does not establish stable or independent observations.

Training row counts increase as the window expands. The table shows minimum, median and maximum eligible country-quarter rows across the 33 paired test splits; the clean column removes training rows with any provisional input/label endpoint flag. These counts apply the 20-quarter gate, maturity and strict purge; rows are reused across expanding splits.

| Policy | Training rows, flags retained (min / median / max) | Training rows, provisional flags excluded (min / median / max) |
|---|---:|---:|
| +45 | 100 / 180 / 260 | 100 / 180 / 256 |
| +110 | 105 / 185 / 265 | 105 / 185 / 260 |

## Cutoff coverage from the ledger

Feature definitions follow the accepted protocol. `X_R = 100 * ln(R[t] / R[t-4])`. `X_H = 100 * ln(H[q_H] / H[q_H-4])`, with `q_H` the latest assumed-eligible HPI quarter. `X_G` is the latest assumed-eligible observation of the exact selected GDP year-on-year growth series. Under the fallback, HPI and GDP end at `t-1` for +45 and at `t` for +110. The rent denominator `R[t]` and the trailing-rent endpoint requirements are checked under monthly dates; no values are filled forward or interpolated.

Each origin cutoff is quarter-end plus the stated number of calendar days, at 23:59:59 in `Europe/Brussels`; weekends and holidays do not shift it. Ledger dates are date-only assumptions. Same-date inclusion follows that cutoff convention, with the strict next-day sensitivity described below.

| Cutoff policy | Structural origin window | Structural rows | Complete predictor and target rows under base assumptions | Rows missing a value among required endpoints | Rows with any `p` flag at input or target endpoints | Paired test rows on common quarters | Paired test rows after provisional-flag exclusion |
|---|---|---:|---:|---:|---:|---:|---:|
| +45 days | 2011-Q2–2025-Q2 | 285 (57 quarters) | 285 | 0 | 11 | 165 | 154 |
| +110 days, full structural universe | 2011-Q1–2025-Q2 | 290 (58 quarters) | 290 | 0 | 13 | 170 full-window candidates; 165 on paired quarters | 152 on paired quarters |
| +110 days, paired structural universe | 2011-Q2–2025-Q2 | 285 (57 quarters) | 285 | 0 | 12 | 165 | 152 |

The common forecast/evaluation quarters are 2017-Q2–2025-Q2, so the primary cutoff comparison uses the same 165 country-quarter rows before flag sensitivity. The +110-only 2017-Q1 test quarter is not added to paired scores. Five +110 structural origins are additional only because current-quarter HPI/GDP growth can be formed with the longer available history; their timing remains assumed, so they are not five historically verified forecasts. There are no missing current values among the required endpoints in these structural windows. This is a property of the frozen dataset, not proof of historical release availability.

The provisional-flag sensitivity uses source flags at predictor endpoints and both HICP target endpoints. The HICP monthly rows have no `p` flags in the audited window; observed provisional flags affect HPI and GDP features. On the paired test set, 154 rows pass the +45 flag filter, 152 pass +110, and 151 pass both filters. The clean paired sensitivity therefore has 151 country-quarter rows. Retaining flagged rows is the base coverage result; flags are disclosed rather than interpreted as proof of revision status.

By country, paired test coverage before provisional exclusion is 33 rows per country. Flag-clean paired coverage is AT 33, CZ 33, DE 24, HU 31, and PL 33 under +45; and AT 33, CZ 33, DE 23, HU 30, and PL 33 under +110. The intersection passing both cutoff flag filters is AT 33, CZ 33, DE 23, HU 29, PL 33 (151 total).

### Alternative delay sensitivity

With HPI and GDP set to quarter-end +120 rather than +110, both the +45 and +110 cutoff dates admit those sources only through `t-1`. The +110 full structural count consequently contracts from 290 to the common 285 origin rows; there is no corresponding five-row extension. The paired evaluation window remains 165 candidate rows under the base data-completeness rule.

With monthly HICP set to month-end +45, the last month of `R[t]` has an assumed availability date exactly equal to the quarter-end +45 cutoff. It is included only under the protocol's date-only convention (cutoff 23:59:59 Europe/Brussels). Under the strict next-day treatment, `R[t]` is not yet eligible at +45, so no +45 origin can satisfy the required denominator on that date. This is a timing sensitivity, not a reason to silently shift the origin or target. At +110, the full denominator quarter remains eligible under either HICP delay rule.

## Assumptions, evidence and limitations

| Assumption | Evidence used | Limitation / implication |
|---|---|---|
| Exact selectors and values match Phase 2 | Source request URLs, parameters and response hashes in pilot metadata; processed schemas; data dictionary | These establish the current extraction and definition, not when each observation was first public. |
| HICP observations arrive month-end +30 days | Accepted Phase 3.1/3.2 fallback; all three monthly source values exist in the frozen 2010–2026 grid | Assumed timing only. Date is not a release timestamp. +45-day/strict same-day sensitivity can remove +45 origins. |
| HPI and GDP arrive quarter-end +110 days | Accepted Phase 3.2 fallback; historical release audits show timing varies and selected GDP dates are not fully reconstructed | Country-period eligibility is not independently verified. +120 sensitivity is reported. |
| Current flags are used for provisional sensitivity | `rent_flags`, `house_price_index_flag`, `gdp_growth_flag` in the panel and monthly rent source | A missing flag is not proof of no revision, and current status may differ from historical status. |
| Latest-revised values stand in for historical values | Frozen Phase 2 snapshot and accepted Phase 3.1 fallback | Revision leakage remains in predictors and targets. Never call this first-release backtesting. |
| HICP ECOICOP v2 values cover older periods | Phase 2 selected v2 table and Phase 3.1 classification audit | Older values are retrospective v2 back-series; do not infer historical availability in v2. No legacy ECOICOP series is spliced into the approved target. |
| The exact Eurostat GDP selector remains in force | Metadata documents `namq_10_gdp / B1GQ / CLV_PCH_SM / SCA` | National flash estimates do not satisfy this definition and are not substituted. |

## Evaluation feasibility and interpretation

The base delay assumptions leave 285 common paired origin rows and 165 common paired test rows before provisional exclusions. Thirty-three chronological test quarters remain, beginning after 20 distinct purged training quarters. That supports the planned persistence/Ridge comparison as a small exploratory predictive experiment, with the fixed shallow Random Forest only exploratory. It is not a large-sample claim. Per-country clean coverage is uneven, test targets overlap by three quarters, and chronological errors are dependent. Report MAE/RMSE pooled and by country, preserve quarter groups, and use quarter-block summaries for uncertainty rather than naïve independent-row standard errors. Make no causal claims about GDP or HPI.

The evidence ledger certifies **zero** observation-level historical release dates. Thus the computed sample counts are availability under documented fallbacks, not counts verified from historical vintages. Every later result must disclose latest-revision leakage, assumed delays, the HICP ECOICOP v2 historical-classification limitation and the selected GDP series' unverified exact release dates.

## Sources and related decisions

- [Eurostat HICP actual-rents dataset `prc_hicp_minr`](https://ec.europa.eu/eurostat/databrowser/product/page/prc_hicp_minr)
- [Eurostat HPI dataset `prc_hpi_q`](https://ec.europa.eu/eurostat/databrowser/product/page/prc_hpi_q)
- [Eurostat GDP dataset `namq_10_gdp`](https://ec.europa.eu/eurostat/databrowser/product/page/namq_10_gdp)
- [Phase 3.1 historical vintage audit](historical_vintage_audit.md)
- [Phase 3.2 backtesting protocol](backtesting_protocol.md)
- [Temporal availability audit](temporal_availability_audit.md)
