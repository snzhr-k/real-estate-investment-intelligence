# Phase 3.2 — backtesting protocol design

**Status:** proposed protocol for review. This document specifies a delay-adjusted pseudo-real-time evaluation. It does not claim that the historical values were actually available in these vintages. It preserves the approved countries, national scope, Phase 2 selectors, rent aggregation and target. No model or evaluation code is implemented here.

## 1. Fixed research definition

Countries are Austria (AT), Czechia (CZ), Germany (DE), Hungary (HU) and Poland (PL), at national level. The rent series is the existing Eurostat Phase 2 ECOICOP v2 main-residence actual-rent selector. For country `i` and quarter `q`, define the rent index only when all three monthly observations are present:

`R[i,q] = (I[i,month1(q)] + I[i,month2(q)] + I[i,month3(q)]) / 3`.

The target for origin quarter `t` is unchanged:

`Y[i,t] = 100 * ln(R[i,t+4] / R[i,t])`.

This target is four-quarter growth in the national paid-rent index. It is not asking-rent growth or an investment-return measure. Phase 2 selectors remain `prc_hicp_minr / I25 / CP0411`, `prc_hpi_q / I25_Q / TOTAL`, and `namq_10_gdp / B1GQ / CLV_PCH_SM / SCA`.

## 2. Forecast origin and information set

### Origin and cutoff

One forecast origin is one country-quarter key `(i,t)`. Its forecast is made after the calendar quarter `t` ends. The information date is quarter-end plus the relevant offset in calendar days; weekends and holidays do not move it. Use the IANA timezone `Europe/Brussels` and cutoff timestamp **23:59:59 local time** on that date. DST is resolved by the timezone database. The primary offset is +110 days; +45 days is the planned timing sensitivity.

At the cutoff, the forecast is conditional on the eligible data through that instant. The test target still uses the fixed future endpoint `t+4`. A forecast origin is not eligible if the denominator `R[i,t]` cannot be established as available under the chosen timing rule. This keeps both cutoff experiments on the same target definition and prevents using a future, not-yet-released baseline index as though the forecaster knew it.

### Candidate predictors

The model has exactly three candidate predictor columns:

| Predictor | Formula | Timing rule |
|---|---|---|
| Trailing paid-rent growth | `X_R[i,t] = 100 * ln(R[i,t] / R[i,t-4])` | Require three available monthly HICP observations for each quarterly index. `R[i,t]` is also required as target denominator. Use the origin-quarter value only if the information rule admits it. |
| Trailing HPI growth | `X_H[i,t] = 100 * ln(H[i,q_H] / H[i,q_H-4])` | `H` is the selected national total HPI index. `q_H` is the latest quarter whose selected Eurostat HPI observation is eligible by the origin cutoff. Growth is calculated over four quarters ending at `q_H`, which may be earlier than `t`. |
| Real GDP growth | `X_G[i,t] = G[i,q_G]` | `G` is the selected `B1GQ / CLV_PCH_SM / SCA` series, already expressed as year-on-year percent change. `q_G` is the latest quarter of this exact selected Eurostat series eligible by the cutoff. Do not substitute a national flash headline unless it is independently shown to reproduce the selected definition and adjustment. |

For all three predictors, calculate changes from the values actually selected under that cutoff rule. Do not calculate a growth rate from one endpoint available at the cutoff and a later endpoint that was not available. No feature uses the target endpoint `t+4`.

### Availability rules and country-specific delays

Availability is tracked per `(source, country, reference period)`, not from a single panel-wide lag. Store an evidence class with each selected observation:

1. **Dated evidence:** an official publication timestamp/date for the exact selected series and reference period. A date-only release on the cutoff date is counted only under the explicit 23:59:59 convention; record the intraday time as unknown.
2. **Assumed delay:** no exact observation timestamp is recoverable, so apply the declared source-country delay table below. This makes the experiment pseudo-real-time, not a reconstruction of actual release vintages.
3. **Unavailable/unverified:** no dated evidence and no approved delay rule can be applied. Leave the feature missing; do not infer availability from a neighboring country, an EU aggregate, or a national flash with a different definition.

For dates that are recovered, use actual country- and quarter-specific release dates, including later dates where those exceed the fallback. The fallback assumptions are:

| Source | Fallback eligibility rule | How it affects +45 / +110 | Evidence and limitation |
|---|---|---|---|
| Monthly HICP actual rent | Treat each month as eligible 30 calendar days after its month-end. A quarterly mean is eligible only after its third month is eligible and all three values exist. | Under the base assumption, `R[t]` and `X_R[t]` can be used at both cutoffs. | Eurostat commonly publishes HICP around 15–18 days after a month; 30 is a conservative planning delay, not an observation-specific historical timestamp. Run a 45-day monthly delay sensitivity; same-day timestamp uncertainty may make the +45 origin ineligible. Version 2 did not exist historically before 2026. |
| HPI | For an exact official Eurostat observation date, use it. Otherwise assume the selected observation is eligible 110 days after its quarter-end. | Fallback yields HPI through `t−1` at +45 and permits `t` at +110 by the assumed date. | The audited Q1 2025 Eurostat example arrived at T+95; metadata describes national transmission around T+85. The 110-day fallback is a transparent conservative assumption for this design, not proof for every country/quarter. Run T+120 as a stricter sensitivity. |
| GDP | For an exact dated release of the selected Eurostat `CLV_PCH_SM / SCA` observation, use it. Otherwise assume eligibility at quarter-end +110 days. | Fallback yields selected GDP through `t−1` at +45 and allows `t` at +110 by assumption. | National first releases differ and do not establish availability of this exact Eurostat series. `ei_na_q_vtg` covers EU/EA only. Do not use a national flash to satisfy the selected GDP feature. Run T+120 sensitivity; unverified national observations remain marked assumed. |

The country release ledger takes precedence over these fallback values. A later documented release date delays availability. Delays are represented per country, source, and quarter; the fallback number is a documented assumption for missing evidence, not a finding that countries release uniformly. The fallback makes a reproducible eligibility rule where the archive is incomplete; it cannot erase revision leakage or turn the simulation into real-time evaluation.

### Missing and not-yet-published data

Never forward-fill, interpolate, or set a missing observation to zero. If a candidate predictor or required growth endpoint is missing/not yet eligible, mark that predictor missing. The primary model comparison uses complete-case rows under each cutoff and an additional **paired test set** containing only origin-country rows complete under both cutoff policies. Report each policy's unpaired available rows separately. Do not silently drop one country from a quarter in a split; if a quarter has missing eligible country rows, preserve the missingness and state the actual test composition. A strict five-country quarter summary requires all five countries.

Current provisional flags remain attached to the relevant feature/label endpoints. The main run includes observations available in the chosen latest-revised extract, with flags disclosed. A separate clean sensitivity removes an origin row if any input endpoint or target endpoint has a `p` flag. A missing flag is not proof of no revision.

## 3. Target maturity and label vintage

For training origin `s`, the label is not eligible merely because its reference period is `s+4`. It becomes eligible at the first time that both quarterly indices in its definition are available:

`M[i,s] = max(available_time(R[i,s]), available_time(R[i,s+4]))`.

Each `available_time(R[i,q])` is the maximum of the publication times of the three monthly HICP observations used in that quarterly arithmetic mean. This explicitly requires publication of every denominator month and every endpoint month. A label may enter training at test origin `t` only when `M[i,s] <= cutoff(i,t)` under the same evidence/assumption ledger. Thus `R[i,t+4]` is never available to a forecast at `t`; it can become a training endpoint only at a later test cutoff after all three endpoint months are eligible.

If exact monthly publication dates cannot be recovered, the base maturity assumption is month-end +30 days, applied separately to each month in both `s` and `s+4`. The maturity sensitivity is month-end +45 days (and a strict next-day treatment for same-date ambiguity). Do not use the quarter-end date alone as proof that the quarterly mean is mature.

The current data are latest-revised. Since complete historical target vintages are unavailable, the pseudo-real-time implementation uses the latest-revised `R` values from one frozen extraction both to construct training labels and to score test labels. Training-label eligibility uses the maturity rule above, but the label **value** is still a later revised estimate. Mark this as revision leakage in every table/text; do not label it a first-release target. The test truth is therefore latest-revised target growth, not the value first published after `t+4`.

## 4. Expanding-window evaluation

### Outer split

Use an expanding window over unique origin quarters. A quarter is the split unit; all five countries in that quarter belong to the same test block. Never shuffle or split country-quarter rows randomly. At each outer test quarter `t`, build the country-specific training set from prior origin quarters only, apply label maturity at that test cutoff, and apply the overlap purge below. Fit one model to the remaining country-quarter training rows and predict eligible country rows for `t`. Advance one quarter and expand the training history. Report only origins meeting a predeclared minimum of 20 distinct mature training quarters; this is a stability gate, not a claim that the sample is large.

For an outer test block spanning multiple quarters, all countries in every test quarter are held out together. Feature selection, preprocessing choices, and any hyperparameter choice use only training quarters earlier than that test block. If tuning is performed, use inner expanding quarter-grouped splits inside the outer training history, with inner-cutoff label maturity and the same purge. Never tune on country-level rows from a quarter that appears in the outer test block.

### Maturity and overlap purge

Maturity is necessary to prevent training on a target not yet observed at the test cutoff, but it does not always prevent overlap: an unusually early release could make a label whose endpoint is after test origin `t` available before the +110 cutoff. Therefore also purge any training origin `s` whose four-quarter target interval intersects any outer test target interval. For a test block beginning at `T0`, retain only training origins with `s+4 < T0` (strict inequality avoids even a shared endpoint index). Apply the same rule inside each tuning split. Document the number of labels removed by maturity and by purge separately.

The four-quarter labels for adjacent test origins also overlap each other. Keep the requested quarterly forecast stream, but do not treat those losses as independent observations. Use quarter-blocked uncertainty summaries (moving/block bootstrap by quarter if inferential intervals are reported), and clearly label them descriptive given the short timeline. Report raw metric values without naïve i.i.d. standard errors.

## 5. Cutoff comparison

Use the **same 285 structural origin-country keys** identified in Phase 3.1 as the starting candidate universe for the paired comparison. They share the same target definition and represent 57 candidate quarters. Apply the release ledger, target-denominator rule, label maturity, missingness rules, split quarters, model specs and evaluation quarters to both policies. The final paired score set is the intersection of country-quarter test rows with eligible outcomes and complete features under both cutoffs. Report this actual paired count and missingness; it is not currently known and must not be reported as 285 without constructing the availability table.

| Policy | Cutoff | Candidate information set | Existing structural count | Interpretation |
|---|---|---|---:|---|
| Sensitivity | Quarter-end +45 days | Rent through `t` if eligible; HPI and GDP latest eligible, historically proposed as `t−1` under the fallback. | 285 | The exact latest quarter can differ by country and release evidence. No claim that all 285 are historically available. |
| Primary candidate | Quarter-end +110 days | Rent through `t` if eligible; HPI and selected Eurostat GDP latest eligible, with `t` as the fallback candidate. | 290 | Compare on the shared 285 structural keys first. The additional five are not automatically historically valid: they need the same as-of evidence, denominator, mature training labels, and complete predictors. |

The 285/290 counts come from a latest-revised panel. +45's HPI/GDP features through `t−1` require an additional prior quarter of history for their trailing growth endpoints; +110's through-`t` policy therefore has one extra structural origin quarter (five country rows). They do not demonstrate five real-time observations or five usable test forecasts. Separately report the full +110 structural universe (290) as a coverage sensitivity, but do not use its five extra origins in the paired cutoff comparison.

## 6. Baselines, models, and metrics

Use a small predeclared comparison:

1. **Persistence baseline:** predict four-quarter rent growth using the latest available trailing four-quarter rent growth, `ŷ[i,t] = X_R[i,t]`. This is a transparent no-new-information benchmark. When `X_R` is unavailable, the row is unavailable for this benchmark and paired model comparison.
2. **Ridge regression:** standardize predictors using training data only, include the three candidate predictors, and use a small predeclared `alpha` grid `{0.1, 1, 10}` selected only through inner chronological splits. If the training history cannot support inner selection, use `alpha=1` and report that fallback.
3. **One shallow tree model:** Random Forest with fixed shallow settings (`max_depth=2`, `min_samples_leaf=5`, fixed seed), without broad hyperparameter search. Treat it as exploratory; omit its score for an outer split if the training sample cannot satisfy the leaf minimum. No ensembles or deep models.

Primary metrics are MAE and RMSE in target log-growth percentage points. Report (a) pooled country-quarter metrics, (b) macro-average of the five country-specific metrics, and (c) each country's metrics. Use exactly the paired test rows for the primary +45/+110 comparison. Also show counts and metrics for each policy's unpaired rows as descriptive coverage results. Report each test quarter's mean absolute error and the chronological evolution of cumulative/rolling errors; summarize early/middle/late evaluation eras using predeclared chronological thirds of the eligible test quarters. Do not claim GDP or HPI effects are causal; predictive comparisons only assess forecast performance.

## 7. Robustness and reporting

Report these checks:

- +45 versus +110 on common paired country-quarter origins, then +110's full structural universe separately.
- HICP 30-day versus 45-day monthly publication delay; HPI and GDP default T+110 versus T+120; country/date overrides shown explicitly.
- Label maturity at 30-day versus 45-day monthly delay, including strict handling where a publication and cutoff share a date.
- Base sample with source flags retained versus exclusion of any row with a `p` flag at a predictor or outcome endpoint.
- Country-level MAE/RMSE and country/quarter coverage, plus pooled and macro-country summaries.
- Errors by chronological thirds and quarter-block uncertainty summaries. State that adjacent four-quarter targets overlap and that the number of independent time blocks is small.
- Number of candidate origins, rows missing each predictor, rows lacking eligible `R[t]`, rows dropped for immature labels, rows removed by overlap purge, and paired test rows, separately for each cutoff.

Every result must use the phrase **delay-adjusted pseudo-real-time** (or more specific pseudo-real-time wording). Accompany it with the fact that latest-revised feature and target values can leak later revisions. Do not describe the method as a real-time, vintage-based, or first-release backtest.

## 8. Assumptions, evidence, and limitations

| Assumption | Evidence | Limitation / treatment |
|---|---|---|
| Quarter-end +110 is the primary candidate; +45 is sensitivity. | Phase 3.1: Q1 2025 HPI was published T+95, after +45 and before +110; source release schedules differ. | One example does not validate all country-periods. Use country/source dates where available and retain explicit fallback sensitivities. |
| Main rent index may be available by +45 using a 30-day monthly delay. | Eurostat HICP generally publishes about 15–18 days after month-end. | Not a dated historical record for each component/country. Use 45-day and strict same-day sensitivities; pre-2026 v2 values are retrospective classifications. |
| HPI through `t` may be eligible by +110. | Q1 2025 HPI release occurred on 4 July (T+95); metadata describes roughly T+85 transmission. | National transmission is not Eurostat public availability; use T+110 fallback only as an assumption, and T+120 sensitivity. |
| GDP through `t` may be eligible by +110 under the fallback. | National first estimates exist; Eurostat GDP timing has multiple reporting stages. | National flashes are not the selected Eurostat `B1GQ / CLV_PCH_SM / SCA` value. `ei_na_q_vtg` lacks national geographies. Use exact selected-series dates or mark assumed; do not convert the claim into first-release equivalence. |
| Latest-revised values stand in for historical feature and label values in the fallback. | This is the available Phase 2 panel and the accepted Phase 3.1 fallback. | Revision leakage is unavoidable and must be prominent in every result. Freeze extraction date and disclose it. |
| A label matures after all three endpoint-quarter months are published. | Definition follows the existing quarterly arithmetic mean and target. | Exact historical publication dates may be missing. Apply explicit 30-day base delay and 45-day sensitivity month by month. |
| All five countries share each temporal split. | Phase 0 integrity rule and panel design. | Some eligible observations may be missing. Keep quarter grouping; disclose actual country count in each test quarter rather than randomly redistributing rows. |
| A shallow tree is at most exploratory. | Only 57 shared candidate quarters before as-of losses. | Small and dependent sample makes tree performance unstable. Ridge and persistence are the core comparison. |

## 9. Stop conditions before implementation

Before a later phase implements this protocol, produce and review the country/source/period availability ledger, resolve exact selected-series publication dates where possible, freeze the latest-revised extraction used for features and labels, and confirm the fallback delay table. If the primary paired test set or mature expanding training windows are too small after these rules, report the evaluation as infeasible at the requested granularity rather than weakening the target or mixing countries/quarters. This document is a design only; code, training and dashboard work are outside Phase 3.2.

## Sources carried forward

- [Phase 3.1 historical vintage audit](historical_vintage_audit.md)
- [Phase 3 temporal availability audit](temporal_availability_audit.md)
- [Phase 2 data dictionary](data_dictionary.md)
- [Eurostat HICP release timing and classification](https://ec.europa.eu/eurostat/web/hicp/information-data)
- [Eurostat HPI metadata](https://ec.europa.eu/eurostat/cache/metadata/EN/prc_hpi_inx_esms.htm)
- [Eurostat national accounts timing](https://ec.europa.eu/eurostat/web/national-accounts/methodology/european-accounts/main-aggregates)
