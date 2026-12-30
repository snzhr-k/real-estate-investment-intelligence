# Architectural decisions

## Phase 0

- **Modular monolith:** one Python package with directories reserved for future data, feature, model, risk and scenario modules. Implement each only in its planned phase.
- **Data first:** review official dataset metadata and feasibility before downloads, modelling or selecting a final geography, frequency or target. Candidate rent concepts cannot be assumed comparable.
- **Local storage:** separate raw, processed, analytical and output directories. Ignore their contents in Git; preserve original files and extraction metadata when ingestion begins.
- **Python tooling:** Python 3.11+, a `src` layout, setuptools with `pyproject.toml`, pytest and Ruff. Runtime dependencies are intentionally empty until required. Compatible version ranges are recorded, but exact dependency resolution is not locked.
- **Configuration and logging:** use the standard library and an optional environment variable; configure logging explicitly at an entry point. `.env.example` documents the variable and is not automatically loaded.
- **Deferred:** machine learning, dashboards, source ingestion and processing, databases, API services, containers, cloud infrastructure and portfolio optimization. Streamlit comes only after an independent working data and forecasting pipeline.
- **Integrity:** preserve stable geography identifiers and source metadata; document missingness and transformations. Evaluate chronologically without leaking future information. Scenario outputs are not causal estimates, and model error is not complete investment risk.

## Phase 1 feasibility recommendation — 24 November 2026

- **Conditional national pilot:** the selected Eurostat data support a five-country, quarterly paid-rent inflation prototype. Use HICP ECOICOP v2 main-residence actual rents as a clearly labelled proxy, not an asking-rent or new-lease index. Four-quarter log growth is the proposed target; retain house-price growth and economic indicators only as publication-aware, lagged candidates.
- **Regional analysis deferred:** selected regional rental and HPI tables have no same-code observations in the five candidate countries; other-source boundaries and methods require investigation. A regional model or Hungary-only market-rent case study requires a separate reviewed scope.
- **No premature forecasting claim:** the common raw panel has 330 rows before horizon, lag and validation losses; current revised histories and release lags prevent assuming that all observations were available at their reference dates. A separate first-released HICP dataset exists and warrants investigation, but other series' vintages remain unresolved.
- **Next phase:** after review, build and validate only a small reproducible raw-to-analytical pilot with rental index, HPI and one economic indicator. Preserve source files, flags and extraction times; do not impute silently or mix asking rents with paid rents.

## Phase 1.1 — November 2026 Eurostat Regional Dataset Review

- **Retain the national pilot recommendation:** filtered Eurostat observations support the five-country national HICP actual-rent proxy and national HPI panel. The new subnational and capital HPI tables return no numeric series or geography categories for AT, CZ, DE, HU or PL, so a matched five-country regional or capital HRI + HPI panel is not currently available.
- **Record a separate regional alternative:** Hungary has eight NUTS 2 HRI series, each with 118 monthly values in 2017-01–2026-10, and matching annual regional economic series. This offers a possible future Hungary-only paid-rent study, but does not establish a matched regional HPI or a representative new-lease / asking-rent target. Do not silently change the approved geographic scope or combine national and regional targets.
- **Protect geography and time integrity:** distinguish `HU001C` greater city from `HU11` NUTS 2 pending a documented boundary crosswalk. Do not aggregate subregional price indices by simple averages or pool parent and child regions. A series' historical reference periods and 2025 index base are not evidence it was available in a historical data vintage; verify release dates, flags, classifications and boundary versions.
- **Next step remains review:** after review, the national Phase 2 pilot can be considered; no dataset construction, pipeline or modelling has been started in Phase 1.1.

## Phase 2 — National pilot data engineering

- **Approved data only:** Eurostat ECOICOP v2 HICP main-residence actual rents, total HPI and seasonally/calendar-adjusted year-on-year real GDP growth for AT, CZ, DE, HU and PL, 2010-Q1–2026-Q2. The selectors in `configs/sources.yaml` are checked before requests and rebuilds; mismatches fail rather than changing the research definition silently.
- **Immutable raw snapshots:** one bounded request per source and run, saved as original JSON-stat with request metadata, timestamps and SHA-256. Failures are reported; each download gets a new snapshot directory. Raw data and generated artifacts are ignored by Git.
- **Explicit data quality:** require three rent months per quarter, keep missing periods as null and preserve source flags. Validate dimensions, units, geography, periods, values and unique country-quarter keys; do not impute. Processed and analytical Parquet outputs carry metadata and source provenance.
- **Labels separated from features:** the candidate four-quarter growth target is generated by exact country-period joins into a separate keys-and-labels file. The panel contains contemporaneous reference-quarter values and is not an as-of feature matrix. Counts for one- and two-quarter lags describe data presence, not verified release availability. No models are trained.
- **Reproducibility:** saved payloads can be rebuilt offline and are checksum-verified. Record runtime package versions and artifact hashes; versions currently use compatible ranges rather than a dependency lock. See [the build report](data_build_report.md) for coverage, results and release-vintage limitations.

## Phase 3 — Exploratory analysis and forecast design

- **Retain the target and national scope:** the pilot is a national paid-rent inflation study, not an asking-rent or investment-return forecast. Keep the approved four-quarter log-growth label, with 310 non-null labels in this snapshot, and document any alternative horizon separately.
- **Compare, do not certify, cutoffs:** the initial Phase 3 proposal of 23:59 Europe/Brussels at +45 calendar days remains a candidate; Phase 3.1 compares it with +110 days using the same local cutoff convention. Contemporaneous quarterly rent needs all three monthly observations; every required value, including the target denominator, must be checked against actual publication times and vintages. The label endpoint remains future information.
- **Compare explicit feature timings:** the initial source-specific proposal uses rent growth through `t`, house-price growth through `t−1`, and GDP growth at `t−1`, with one- and two-quarter lag policies as sensitivities. There are respectively 285, 285 and 280 structurally complete rows for source-specific, one-quarter and two-quarter policies, but none is certified as an as-of vector. Compare on the same 280 origins and never infer release availability merely from the lag.
- **Vintages remain a material limitation:** HICP first-published data and some aggregate GDP vintage resources exist, but a synchronized five-country archive for all selected variables and classifications was not established. Backtests using the existing revised values must be called pseudo-real-time until verified otherwise. See the [temporal availability audit](temporal_availability_audit.md).
- **Evaluation must account for dependence:** all five countries in a quarter stay together; training labels must mature and be released before the test cutoff; use an overlap purge and chronological tuning. Report country/time variation and flag sensitivities. Overlapping targets and common shocks mean 310 labels are not 310 independent examples.
- **Next phase is conditional on review:** use the [EDA report](eda_report.md) and timing audit to decide whether to first build a verified historical availability inventory or explicitly accept a pseudo-real-time experiment. No model was trained in Phase 3.

## Phase 3.1 — Historical Data Vintages & Forecast Timing

- **Keep the approved research definition:** no target, country scope or Phase 2 selector has been changed. The requested target remains four-quarter growth in national HICP actual rents from the ECOICOP v2 Phase 2 series.
- **Do not call the current panel real time:** it contains latest-revised values. `prc_hpi_q` has no historical vintage dimension, and `ei_na_q_vtg` contains EU/EA aggregates only, with no vintage series for the five selected countries and no selected GDP growth unit.
- **Treat HICP versions separately:** old `CP0411` (“actual rentals paid by tenants”) maps conceptually to v2 `CP0411` (“actual rental payments made by tenants for main residence”); v2 group `CP041` is broader. This correspondence does not prove identical sub-index values or historical availability. `prc_hicp_fpd` has reference periods back to 1996, but v2 was introduced in 2026. Discontinued legacy `prc_hicp_fp` yields 688/960 expected monthly values in the 2010–2025 five-country window and 206 four-quarter candidate labels, but that partial old-classification series is not a replacement for the approved v2 target. Do not splice the datasets or silently substitute the legacy target.
- **Cutoff comparison is structural only:** the +45-day candidate (rent t, HPI/GDP t−1) has 285 rows, 11 rows with any source flag and 274 without flagged inputs. The +110-day candidate (all predictors through t) has 290 rows, 13 flagged and 277 without flagged inputs. These use the latest-revised pilot, not historical vintages. **Zero complete feature rows are yet certified** by a full source-by-country release/vintage trail; this is an evidence gap, not proof the observations were unavailable.
- **Timing evidence favors investigating +110 first:** Q1 2025 HPI was published on 4 July, after its +45 cutoff (15 May) but before +110 (19 July). The selected vintage archive has only aggregate GDP; national first-release dates exist but do not by themselves prove the exact selected Eurostat GDP series was in the API by the cutoff. The recommendation is to test +110 as the primary prospective collection cutoff and keep +45 as sensitivity, both pending validation and review.
- **Phase 4 gate:** first seek dated country-level HICP release evidence with the correct classification, historical HPI releases/revisions, and exact-definition GDP releases/vintages. If those archives cannot be recovered, any subsequently approved evaluation must be called pseudo-real-time, use common origins, disclose latest-revised-value leakage, enforce date-based feature availability and label maturity, group all countries by quarter, purge overlapping four-quarter targets and report cutoff/flag sensitivities. No model or dashboard is authorized by this decision.

## Phase 3.2 — Backtesting Protocol Design

- **Protocol proposal:** define a delay-adjusted pseudo-real-time expanding-window evaluation with +110 days after quarter-end as primary and +45 days as sensitivity. Keep the 285 shared structural country-quarter keys for paired comparison; report the 290-row +110 structural set only as a separate coverage sensitivity. Neither count is a historically certified sample.
- **Fixed design:** preserve AT/CZ/DE/HU/PL, national scope, Phase 2 selectors, quarterly three-month rent mean, and `100 * ln(R[t+4] / R[t])`. Candidate features are trailing four-quarter rent growth, trailing four-quarter HPI growth at the latest eligible quarter, and selected Eurostat seasonally adjusted GDP y/y growth. National flashes do not substitute for the exact GDP selector.
- **Timing and maturity:** use country/source/quarter release evidence where available, disclosed delay assumptions otherwise, and no imputation for unavailable values. Training labels enter only after denominator and endpoint quarterly rent means have matured. Use latest-revised values with revision-leakage disclosure, quarter-grouped expanding splits, and a target-window overlap purge.
- **Models and reporting:** compare rent-growth persistence, Ridge, and at most one fixed shallow Random Forest. Report MAE/RMSE pooled and by country, paired cutoff rows, flags, and temporal variation. Dependence-aware uncertainty must recognize overlapping four-quarter outcomes. See the [backtesting protocol](backtesting_protocol.md).
- **Phase gate:** this is a design document only. No backtest code, model training, dashboard, source selector, target, or raw/analytical data changes are authorized by this phase.

## Phase 3.3 — Historical Availability Ledger

- **Retain the fixed research definition and source selectors.** The ledger covers the five national series and approved four-quarter paid-rent target; it does not substitute national GDP flashes or the legacy HICP classification.
- **Record date evidence separately from timing assumptions.** The 1,650 source records have zero verified observation-level publication dates. For present values, the ledger applies the accepted HICP month-end +30 days and HPI/GDP quarter-end +110 days assumptions, with +45-day HICP and +120-day HPI/GDP sensitivities. Values remain latest revised; this is delay-adjusted pseudo-real-time coverage, not first-release or genuine real-time coverage.
- **Use the calculated paired sample and preserve its limitations.** Base assumptions yield 285 common structural origin rows and 165 paired candidate test rows across 33 test quarters. The +110 full structural universe has 290 rows, including five unpaired origins. Provisional-flag exclusion leaves 151 common paired test rows. Training labels require all three monthly observations at both quarterly endpoints, then the strict quarter-grouped target-overlap purge applies; the first paired test quarter retains 20 distinct purged training quarters.
- **Keep Phase 4 conditional.** These counts support proceeding to review of the proposed small comparison, but do not validate historical vintages or eliminate revision leakage. No model implementation or training is authorized by this ledger phase. See the [availability ledger report](availability_ledger_report.md) and [backtesting protocol](backtesting_protocol.md).

## Phase 4.1 — Backtesting infrastructure (accepted)

- **Accept the generated delay-adjusted pseudo-real-time samples and assignments.** Phase 4.1 retains the fixed target, countries, source selectors, feature timing, label maturity and strict overlap purge. Its review corrections preserve 285 shared structural origins, 165 paired test rows over 33 quarters, and 290 full +110 structural origins with five additional rows. The five +110-only structural origins are not automatically the same concept as five additional eligible +110 test rows.
- **Preserve policy-specific training histories.** The first paired test quarter has 20 training quarters/100 rows under +45 and 21/105 under +110. Paired outer test rows do not imply identical training samples. The accepted report is `docs/backtesting_infrastructure_report.md`.

## Phase 4.2 — Persistence and Ridge implementation (accepted)

- **Limit the comparison to three configurations.** Persistence predicts `rent_growth_4q`; Ridge A uses only `rent_growth_4q`; Ridge B uses that feature plus `hpi_growth_4q` and `gdp_growth`. Ridge uses an intercept and a `StandardScaler` fitted only on its training rows. No other predictor or model family is added.
- **Tune alpha within each outer training history.** Ridge A and B independently select from `{0.1, 1.0, 10.0}` using inner expanding quarter-grouped validation and pooled MAE. Inner training requires 20 mature, purged quarters and selection requires two eligible validation quarters; otherwise use alpha 1.0. Ties within `1e-12` prefer alpha 1.0, then the smaller alpha.
- **Keep comparisons paired and report coverage separately.** The primary +110 comparison and +45 sensitivity each score the same 165 paired country-quarter rows over 33 quarters. The complete +110 evaluation is separately reported on 170 eligible rows. Report pooled, country-specific and macro-country MAE/RMSE, target overlap, revision leakage, assumed timing and the cutoff-specific training histories.
- **Phase 4.2 accepted after pairing review.** Preserve the frozen loader, eligible keys, training histories, forecasts and metrics. See the [accepted report](phase_4_2_report.md).

## Phase 4.3A — Robustness and forecast errors (accepted)

- Rebuild timing and split eligibility for each policy. Isolate strict next-day HICP at +45 monthly delay, retaining inclusive macro dates. Compare available runs on common keys from the paired baseline. Keep full coverage separate.
- Compare scoring existing forecasts on clean keys with removing flagged rows before splitting, tuning and refitting. Use country omissions for scoring only.
- Use chronological thirds of the 33 paired origin quarters, trailing four-quarter errors and paired moving-block summaries. Resample all countries and models together in four-quarter blocks with eight-quarter sensitivity. Treat intervals as descriptive.
- Phase 4.3A passed independent review. Preserve its scenario assignments, comparison samples and outputs.

## Phase 4.3B — Exploratory nonlinear comparison

- Freeze one scikit-learn RandomForestRegressor before fitting. Use 300 trees, depth 2, minimum leaf 5, minimum split 10, max_features 1.0, bootstrap enabled, squared_error, random_state 43 and n_jobs 1. No search or adjustment based on outer outcomes.
- Fit anew on each eligible Ridge B assignment with only its three predictors. Compare against frozen predictions on the same keys. Retain the Phase 4.3A timing, flag, thirds, omission and moving-block checks.
- Define unusually high growth descriptively as the top decile of paired actuals. Assess sensitivity by removing the five largest paired errors ranked by the larger absolute miss for each comparison. Neither diagnostic alters fitting or the primary scores.
- Phase 4.3B requires human review. Phase 5 remains gated.
