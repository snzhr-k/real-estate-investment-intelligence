# Phase 3 — exploratory analysis of the national pilot

**Snapshot:** 24 November 2026. **Status:** descriptive review; no model has been trained. The executable [notebook](../notebooks/02_panel_eda.ipynb) contains the calculations, country plots, source labels and checks. Results describe the saved, latest-revised data, not what would necessarily have been known at each historical date. See the [temporal availability audit](temporal_availability_audit.md) before designing a forecast.

## What was checked

The independent review read `data/analytical/pilot_dataset.parquet` and `candidate_targets.parquet` without changing raw or processed files. The panel has **330 unique country-quarter rows**, 66 for each of AT, CZ, DE, HU and PL, from 2010-Q1 through 2026-Q2. Country and period are text (`YYYY-Qn`); the three indicators are floating-point numbers, the month count is integer, and flags are text or null. Keys are valid, complete and unique. All 330 rents, house-price indices and GDP growth observations are numeric and present; both indices are positive, and all quarterly rent averages have three monthly values. Negative GDP growth is valid.

The target file has the same 330 unique keys and a floating-point target. Independently joining rent at exactly `t+4` to rent at `t` reproduces all **310** stored non-null values within floating-point tolerance. The final four origins per country, 20 in total, have no label because `t+4` falls outside the saved panel. This is right-censoring, not imputed missing data. Target values cover origins 2010-Q1–2025-Q2. No raw or processed source files were changed for this review.

The 990 monthly rent observations have no source status returned. HPI has 10 provisional (`p`) quarterly observations: AT 2026-Q2; DE 2026-Q1–Q2; HU 2024-Q2 and 2025-Q1–2026-Q2. GDP has 20: DE 2023-Q1–2026-Q2 and HU 2025-Q1–2026-Q2. They remain included. A missing flag means no status was returned, not a guarantee that an observation will never be revised. See the [build report](data_build_report.md) for exact source selectors, extraction details and flags.

## How to read the indicators

Quarterly rent is the arithmetic mean of the three monthly Eurostat HICP actual-rent indices. It describes changes in rents paid under existing and new tenancies; it is not an asking-rent index, a new-lease-only price or an investment return. House prices describe residential purchases; GDP is real, seasonally and calendar-adjusted growth compared with the same quarter a year earlier. The notebook rebases both price-index plots to each country's 2010-Q1 value to make paths visible; that is a graphical transformation, not a comparison of rent or house-price levels in euros.

The table below uses **arithmetic year-on-year percentage growth**, `100 * (index[t] / index[t-4] - 1)`, for 62 quarters per country from 2011-Q1 to 2026-Q2. GDP statistics use all 66 source values per country. Volatility is the sample standard deviation of those quarterly observations, not risk of an individual investment. Figures are rounded.

| Country | Rent growth mean / standard deviation | Rent growth minimum → maximum | House growth mean / standard deviation | House growth minimum → maximum | GDP growth mean / standard deviation |
|---|---:|---:|---:|---:|---:|
| Austria | 3.95% / 2.00 pp | −2.16% → 9.28% | 5.30% / 3.85 pp | −5.36% → 14.27% | 1.26% / 3.43 pp |
| Czechia | 3.50% / 2.08 pp | 0.44% → 7.69% | 6.80% / 6.68 pp | −3.47% → 25.69% | 1.93% / 2.87 pp |
| Germany | 1.58% / 0.37 pp | 1.07% → 2.30% | 4.08% / 4.75 pp | −10.19% → 12.73% | 1.35% / 2.57 pp |
| Hungary | 5.65% / 4.45 pp | −1.42% → 14.37% | 9.92% / 8.32 pp | −5.85% → 24.88% | 2.31% / 3.70 pp |
| Poland | 4.53% / 3.94 pp | 1.18% → 18.80% | 5.10% / 5.62 pp | −5.59% → 18.01% | 3.50% / 2.91 pp |

These national series behave differently. Germany's paid-rent growth is relatively smooth, while Hungarian and Polish rent growth is substantially more volatile. Austria's rent growth falls to −2.16% in 2022-Q1 then reaches 9.28% in 2023-Q4; its house growth falls to −5.36% in 2023-Q3 after a 14.27% peak in 2022-Q1. Czech house growth peaks at 25.69% in 2021-Q4 and falls to −3.47% in 2023-Q3. Germany's house growth reaches −10.19% in 2023-Q3. Hungarian house growth ranges from −5.85% in 2013-Q1 to 24.88% in 2022-Q2; Polish house growth ranges from −5.59% in 2013-Q1 to 18.01% in 2024-Q1. Growth rates describe changes in an index, not price levels or yields.

## Events, latest observations and possible breaks

- **COVID-19:** in 2020-Q2 the saved annual GDP growth values were AT −14.3%, CZ −10.6%, DE −10.6%, HU −12.9% and PL −7.1%. This quarter coincides with the pandemic shock; a simultaneous national rental response is not established. Eurostat reported a major economic contraction in its [2020-Q2 release](https://ec.europa.eu/eurostat/documents/2995521/11156775/2-31072020-BP-EN.pdf/cbe7522c-ebfa-ef08-be60-b1c9d1bd385b?t=1596183169000).
- **2022 inflation and energy shock:** Poland's rent growth reached 18.80% in 2022-Q4 and Hungary's 14.37% in 2023-Q2; German house prices fell year on year through 2023, with the trough above. Eurostat documents a sharp [increase in household energy prices](https://ec.europa.eu/eurostat/web/products-eurostat-news/w/ddn-20230426-2). The panel does not include energy prices or headline inflation, so neither a causal mechanism nor their contribution can be estimated from this evidence.
- **2026 classification change:** Eurostat introduced ECOICOP version 2 with revised and back-calculated histories and a 2025 index reference year; its [transition explanation](https://ec.europa.eu/eurostat/documents/272892/11336726/HICP%2Bimprovements%2B-%2BQuestions%2Band%2BAnswers-2026-EN.pdf) distinguishes classification and rebasing. The saved pilot uses the current series throughout, without splicing an archived classification. A consistent rescaling cancels in growth ratios; changed definitions and historical revisions do not. Only two 2026 quarters appear here, so no break test or claim about a transition effect is justified.

For the latest saved quarter, **2026-Q2**, rent year-on-year growth was AT 5.01%, CZ 6.15%, DE 2.15%, HU 4.16%, PL 4.11%; house-price growth was 5.06%, 8.59%, 0.60%, 10.17% and 6.29% respectively. The current-period HPI level was provisional for AT, DE and HU, and GDP was provisional for DE and HU. Growth uses two endpoints, so an endpoint's flag must be considered when assessing any derived rate. Latest does not mean currently released today: these are the deliberately bounded saved observations.

These periods warrant sensitivity analyses, but the visual comparisons are descriptive screens, not formal tests of structural breaks. Short country histories, multiple potential break dates, changing methods and overlapping windows make definitive break dating difficult. Nothing here proves that a particular event caused an observed change.

## Relationships and target

The pooled contemporaneous correlation between rent and house-price year-on-year growth is **0.297**, and between rent growth and GDP growth **−0.102** (310 matched observations each). Rent/house correlations differ markedly by country: AT −0.811, CZ −0.026, DE −0.567, HU 0.430, PL 0.538. These are descriptive associations over a selected period, with pooled statistics mixing within-country and between-country variation. They are not causal effects, are not evidence of predictive power, and do not control for common shocks or serial dependence.

The approved candidate target remains `100 * [ln(R[t+4]) − ln(R[t])]`, where `R` is the quarterly paid-rent index. It is four-quarter **log growth in percentage points**, which differs slightly from the arithmetic growth above. A value of 5 means a log change of 0.05; the corresponding arithmetic change is about 5.13%. The overall distribution has mean 3.73, median 3.02, sample standard deviation 3.03, 5th percentile 0.89 and 95th percentile 10.21. There are 303 positive and 7 negative observations, with no zero values; a direction-only analysis must account for this imbalance.

| Country | Targets | Mean | Median | Std. dev. | Minimum | Maximum | Positive / negative |
|---|---:|---:|---:|---:|---:|---:|---:|
| AT | 62 | 3.85 | 3.94 | 1.93 | −2.19 | 8.87 | 59 / 3 |
| CZ | 62 | 3.42 | 3.31 | 2.00 | 0.44 | 7.41 | 62 / 0 |
| DE | 62 | 1.57 | 1.50 | 0.36 | 1.06 | 2.28 | 62 / 0 |
| HU | 62 | 5.41 | 4.28 | 4.17 | −1.43 | 13.43 | 58 / 4 |
| PL | 62 | 4.37 | 3.71 | 3.63 | 1.17 | 17.22 | 62 / 0 |

The minimum is Austria's 2021-Q1 origin, whose endpoint is 2022-Q1; the maximum is Poland's 2021-Q4 origin, ending 2022-Q4. The date attached to a target is its **origin**, not its ending quarter. Four quarters may be useful for smoothing and a medium-term research question, but adjacent targets share three of their four quarter-to-quarter rent changes and are strongly dependent. Observed within-country lag-one target autocorrelations range from 0.876 to 0.971. There are 310 numerical labels, **not 310 independent examples**.

The proposed cutoff is 45 calendar days after the origin quarter ends, after the typical rent release. The remaining time to the target endpoint is therefore about 10.5 months, not a full year after the decision date. An alternative `t+5` endpoint could answer a closer-to-one-year-ahead question from that cutoff, but it changes the approved target and would need separate review, availability checks and sample calculations; it has not been adopted.

## Implications for future evaluation

There are only five countries, common macroeconomic shocks, substantial differences in national paths, serial dependence and overlapping labels. The three-feature configurations in the [timing audit](temporal_availability_audit.md) have 280–285 structurally complete rows before evaluation losses, not confirmed real-time rows. Compare configurations on their common 280 origins; preserve provisional flags and separately report a flagged-input exclusion sensitivity. Assess country and calendar-period results as well as aggregate errors, including comparisons with simple pre-specified benchmarks.

If Phase 4 is approved, use expanding or rolling chronological splits with every country from the same quarter assigned together. Require all training labels to have matured **and actually been released** by each test cutoff; a conservative purge can exclude training origins whose target windows overlap the test target window. Tune only inside earlier time splits, reserve later periods for evaluation, and report country-specific and time-block results. Any uncertainty analysis should account for both serial and common-time dependence; only five countries make simple large-cluster approximations unreliable. Inspect stability with provisional observations and shock windows handled transparently. These are a design recommendation, not completed model results.

Before treating a backtest as real time, obtain release-level historical vintages or explicitly label the exercise **pseudo-real-time using latest-revised values**. Scope remains national paid-rent inflation; individual investments, regional asking rents and investment returns are outside what this panel identifies.
