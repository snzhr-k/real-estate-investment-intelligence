# ENGINEERING EXECUTION PLAN
## European Real Estate Market Intelligence & Investment Decision Support

**Document type:** Technical specification and implementation roadmap  
**Project stage:** Phase 4.2 implementation and evaluation complete; awaiting review
**Primary user:** Investment analyst  
**Development approach:** Incremental, data-first, modular monolith

---

# 1. Project overview

## 1.1. Product objective

The long-term product vision is a software system that helps investment analysts evaluate and compare European real estate markets using:

- Historical housing-market data.
- Economic and demographic indicators.
- Machine-learning-based rental-market forecasts.
- Market risk indicators.
- Economic scenario analysis.
- Transparent market comparisons at compatible geographic levels.

The current research prototype is narrower: national-level quarterly analysis of Austria, Czechia, Germany, Hungary and Poland, using Eurostat HICP actual rents as a proxy for paid-rent inflation and four-quarter rental-index growth as the prediction target. It tests predictive value; it does not explain causal effects.

Possible future extensions include regional analysis, additional indicators, scenario analysis, property-level inputs and a user interface, each subject to separate data feasibility and approval. The long-term investment decision-support vision remains in scope as a direction, not as a claim about what the current prototype can measure.

## 1.2. Core problem

Investment analysts need to understand not only the current state of a real estate market but also its possible future development.

Rental prices and housing-market conditions are influenced by interconnected factors such as:

- Wage growth.
- Inflation.
- Interest rates.
- Economic growth.
- Employment and unemployment.
- Population growth and migration.
- Housing prices.
- Construction and housing supply.

This list describes the broader motivation, not the approved feature set. The current experiment is limited to the predictors in Section 3.3.

The central research question is:

> Do housing-market and macroeconomic indicators improve four-quarter rental-price growth forecasts compared with models relying only on historical rental dynamics?

The study evaluates predictive relationships. It does not interpret model coefficients or feature importance as causal explanations.

## 1.3. Initial project scope

The approved research scope is national, quarterly analysis for AT, CZ, DE, HU and PL. The rent measure is the Eurostat HICP actual-rent index, used as a proxy for paid-rent inflation, not as a market asking-rent series.

The current prototype is not:

- An individual-property rent prediction system.
- An asking-rent forecast.
- A direct investment-return prediction system.

The wider vision may eventually support transparent investment decision-making, but current outputs must remain national market indicators and evaluated paid-rent growth forecasts. Property-level valuation and portfolio optimization require separate data and research designs.

Portfolio optimization is a possible future extension, not an MVP requirement.

---

# 2. Core functional requirements and long-term vision

The system will eventually contain five functional modules.

| Module | Responsibility | Priority |
|---|---|---|
| Data Integration | Collect, validate and combine statistical data | Current foundation and Phase 3.3 availability ledger completed |
| Market Intelligence | Analyze compatible national or regional market conditions | Long-term |
| Forecasting Engine | Evaluate four-quarter national rent-growth predictions | Phase 4.1 accepted; Phase 4.2 complete and awaiting review |
| Risk & Scenario Analysis | Evaluate market instability and alternative scenarios | Future, conditional |
| Investment Decision Support | Compare markets and provide transparent analytical indicators | Long-term |

Portfolio optimization, property-level valuation and dynamic rental pricing are deferred extensions.

## 2.1. Expected user workflow

1. The analyst selects a supported national market.
2. The system displays historical paid-rent, housing-price and macroeconomic indicators.
3. After research validation and approval, the forecasting engine evaluates four-quarter rental-index growth forecasts.
4. The system identifies indicators that contribute to the model's predictions.
5. The risk module evaluates historical volatility and forecast uncertainty.
6. In possible future extensions, the analyst may compare compatible regions and explore documented scenarios.
7. The long-term product may present transparent market comparisons while communicating uncertainty and limitations.

---

# 3. Approved research definition

This definition is fixed for the current research experiment. Changes require an explicit research decision.

## 3.1. Geographic scope

Countries: Austria (AT), Czechia (CZ), Germany (DE), Hungary (HU) and Poland (PL). Geography: national only. Frequency: quarterly.

A regional extension using NUTS geography is a possible future study and must not be mixed into this panel.

**Important:** Do not mix country-level and regional-level observations in the same model without explicitly accounting for their different geographical definitions.

## 3.2. Approved current data sources

| Source | Intended use |
|---|---|
| Eurostat `prc_hicp_minr` | `freq=M`, `unit=I25`, `coicop18=CP0411`; HICP ECOICOP v2 main-residence actual rents, monthly index aggregated to quarterly arithmetic means |
| Eurostat `prc_hpi_q` | `freq=Q`, `unit=I25_Q`, `purchase=TOTAL`; national quarterly total HPI |
| Eurostat `namq_10_gdp` | `freq=Q`, `na_item=B1GQ`, `unit=CLV_PCH_SM`, `s_adj=SCA`; national real GDP y/y growth |

OECD, KSH, ECB and MNB remain possible future or validation sources, not approved replacements for the Phase 2 selectors.

Official documentation:

- Eurostat API: https://ec.europa.eu/eurostat/en/web/user-guides/data-browser/api-data-access/api-introduction
- Eurostat API getting started: https://ec.europa.eu/eurostat/web/user-guides/data-browser/api-data-access/api-getting-started
- OECD data API: https://www.oecd.org/en/data/insights/data-explainers/2024/09/api.html

Prefer official APIs or downloadable statistical datasets.

Manual downloads are acceptable for the initial feasibility prototype.

Do not scrape restricted websites or rely on unverified third-party datasets.

## 3.3. Approved candidate predictors

### Housing indicators

| Variable | Meaning |
|---|---|
| Trailing paid-rent growth | Historical four-quarter log growth of quarterly mean HICP actual-rent indices |
| Trailing HPI growth | Historical four-quarter log growth of the selected national HPI index |

### Economic indicators

| Variable | Meaning |
|---|---|
| `gdp_growth` | Selected Eurostat real GDP y/y growth (`B1GQ`, `CLV_PCH_SM`, `SCA`) |

These are candidate predictive features, not causal drivers. Additional variables are outside the approved initial experiment unless separately reviewed.

---

# 4. Fixed forecasting target

For country `i` and quarter `q`, `R[i,q]` is the arithmetic mean of the three monthly observations from the approved HICP actual-rent selector. The fixed prediction target is `100 * ln(R[i,t+4] / R[i,t])`. There is no alternative annual target in this approved experiment. HICP actual-rent inflation is a paid-rent proxy; it is not asking-rent growth, an individual property rent, or investment return. See `docs/data_dictionary.md` for the verified definition and limitations.

---

# 5. Technical architecture

## 5.1. Architectural approach

Use a **modular monolithic architecture**.

The initial system should be one Python project divided into independent logical modules.

Do not introduce microservices, distributed processing, Kubernetes, Kafka or complex infrastructure.

The architecture should remain simple enough for one student to understand, maintain, test and demonstrate.

## 5.2. High-level architecture

```text
                OFFICIAL DATA SOURCES
        Eurostat | OECD | KSH | ECB | MNB
                         |
                         v
              1. DATA INGESTION
             API clients / CSV imports
                         |
                         v
                 2. RAW STORAGE
             Original files + metadata
                         |
                         v
              3. DATA PROCESSING
          Cleaning / Validation / Mapping
                         |
                         v
              4. PANEL DATASET
           Geography × Time observations
                         |
                         v
              5. FEATURE ENGINEERING
              Lags / Growth / Indicators
                         |
                         v
              6. FORECASTING ENGINE
          Baselines / Regression / ML models
                         |
             +-----------+-----------+
             |                       |
             v                       v
       7. RISK ANALYSIS        8. EXPLAINABILITY
       Volatility              Feature importance
       Forecast uncertainty    Model diagnostics
             |                       |
             +-----------+-----------+
                         |
                         v
               9. SCENARIO ENGINE
              Alternative assumptions
                         |
                         v
             10. DECISION SUPPORT
             Regional market comparison
                         |
                         v
                11. USER INTERFACE
                 Streamlit dashboard
```

This is the target architecture. Implementation must happen incrementally.

## 5.3. Technology decisions

| Layer | Proposed technology | Reason |
|---|---|---|
| Programming language | Python | Existing project skills and ML ecosystem |
| Data processing | Pandas, NumPy | Statistical data manipulation |
| Data formats | CSV, Parquet | Interoperable and efficient local storage |
| API integration | Requests or HTTPX | HTTP-based statistical data retrieval |
| Machine learning | Scikit-learn | Baselines, regression and tree-based models |
| Visualization | Matplotlib / Plotly | Exploratory analysis and interactive charts |
| Dashboard | Streamlit | Minimal frontend development |
| Testing | Pytest | Automated testing |
| Code quality | Ruff | Linting and formatting |
| Project configuration | pyproject.toml | Dependency and tooling configuration |
| Version control | Git | Reproducibility and version history |

Python 3.11 or newer is acceptable. Select package versions compatible with the available environment and record them in the project dependency configuration.

### Explicitly deferred technologies

Do not implement these in the initial stages:

- PostgreSQL
- FastAPI
- Docker
- Kubernetes
- MLflow
- Distributed processing frameworks
- Cloud infrastructure
- Separate frontend frameworks

They may be introduced only when a concrete requirement justifies them.

Parquet files and local processing are sufficient for the initial prototype.

Streamlit should be introduced only after the data and forecasting pipeline works independently.

---

# 6. Data architecture and storage

## 6.1. Storage layers

Use three logical data layers.

**Layer 1 — Raw**

Original downloaded data. Preserve source files without modifying them.

**Layer 2 — Processed**

Cleaned datasets with standardized geography, period, units and variable definitions.

**Layer 3 — Analytical**

The final panel dataset prepared for exploratory analysis and machine learning.

## 6.2. Standard observation structure

The standardized dataset should support at least these fields:

| Field | Description |
|---|---|
| `geo_code` | ISO country or NUTS regional code |
| `geo_name` | Human-readable geographical name |
| `geo_level` | Country, NUTS 2 or another documented level |
| `period` | Year or quarter |
| `frequency` | Annual or quarterly |
| `indicator_code` | Standardized indicator identifier |
| `value` | Numeric observation |
| `unit` | Measurement unit |
| `source` | Original data provider |
| `source_dataset` | Official dataset identifier |
| `extraction_date` | Date data were obtained |

The exact schema may be adjusted after inspecting the selected sources.

Do not join datasets using country or region names alone. Use stable geographical identifiers and document boundary/version differences.

## 6.3. Metadata requirements

Every variable must have a documented definition.

The data dictionary must contain:

- Variable name.
- Description.
- Economic interpretation.
- Original dataset name.
- Original variable or dimension code.
- Source URL.
- Geographical level.
- Time frequency.
- Available time range.
- Units.
- Known limitations.
- Transformation applied.

Missing values must never be silently replaced.

Any imputation or frequency conversion must be documented.

---

# 7. Target data and temporal integrity

The forecasting system must only use information available at the forecast origin.

Important rules:

1. The future target must never appear among the model features.
2. Data must not be randomly shuffled before temporal evaluation.
3. Future observations must not be used to impute historical missing values.
4. Lags and rolling statistics must be calculated without future information.
5. Every transformation must be reproducible.

Phase 3.1 found that complete synchronized historical vintages are unavailable. The accepted fallback is delay-adjusted pseudo-real-time evaluation: +110 calendar days after quarter-end as primary and +45 days as sensitivity, with country/source availability assumptions documented and latest-revised values explicitly identified. Training labels require maturity checks; country-quarter splits and an overlap purge are required. Follow `docs/backtesting_protocol.md`; do not claim first-release or genuine real-time backtesting.

---

# 8. Machine Learning architecture

## 8.1. Approved initial model comparison (conditional on Phase 4 gates)

Do not start with sophisticated models.

Implement them in this order:

| Model | Purpose |
|---|---|
| Rent-growth persistence baseline | Predict the target using the latest eligible trailing four-quarter rent growth |
| Ridge Regression | Regularized linear baseline using the approved candidate predictors |
| One fixed shallow Random Forest | Exploratory nonlinear comparison in Phase 4.3 only |

Do not add Gradient Boosting, deep learning, ensembles or broad hyperparameter searches to the initial experiment.

## 8.2. Main experiment

The core scientific experiment is:

**Experiment A — Historical rental dynamics only**

Use the trailing four-quarter rental-index growth predictor.

**Experiment B — Historical rental dynamics plus housing and macroeconomic indicators**

Add the selected HPI growth and GDP growth predictors.

Compare both experiments using the same temporal evaluation procedure.

Research question: “Do housing-market and macroeconomic indicators improve four-quarter rental-price growth forecasts compared with models relying only on historical rental dynamics?” Predictive performance comparisons are not causal explanations.

## 8.3. Model evaluation

Use expanding-window chronological evaluation with quarter-grouped splits across all five countries, label-maturity checks, and a strict target-window overlap purge. The primary candidate cutoff is +110 days; +45 days is a sensitivity. Report MAE and RMSE pooled and by country on paired cutoff origins. Follow the accepted protocol in `docs/backtesting_protocol.md`. Do not randomly split panel rows.

---

# 9. Risk analysis (future extension)

Only consider risk analysis after forecast evaluation is reviewed. Initial measures would be national-market instability proxies, not property-level investment risk.

Possible later work:

### 9.1. Historical market instability

- Volatility of rental-price growth.
- Frequency of negative rental growth.
- Historical periods of significant market decline.
- Variability of house-price growth, where available.

### 9.2. Forecast uncertainty

- Forecast errors on historical test periods.
- Variability across validation windows.
- Prediction intervals if the chosen methodology supports them.
- Comparison of forecast reliability between regions.

Do not label model error as the complete investment risk.

### 9.3. Risk classification

An optional dashboard classification can summarize market instability as low, medium or high.

Thresholds must be calculated from documented data or explicitly configured. Do not invent arbitrary classifications.

---

# 10. Scenario analysis (future extension)

Scenario analysis should be implemented after the forecasting model has been validated.

Any scenario variables beyond the approved HPI and GDP predictors are future candidates only and require separate approval; this section does not expand the current predictor set.

Initial scenarios may include:

- Interest rates increase.
- Wage growth slows.
- Unemployment rises.
- GDP growth decreases.
- Population growth changes.
- Housing construction accelerates or slows.

The system should show how predicted rental-market growth changes under alternative input assumptions.

Important limitation:

Changing a feature in a predictive model does not automatically prove that the corresponding economic variable causally changes rents.

Scenario outputs must be labelled as model-based conditional projections, not causal estimates.

The first version should use simple, documented scenarios within historically plausible ranges.

---

# 11. Decision-support module (long-term vision)

The long-term product may compare markets using transparent indicators. The current national research prototype does not implement a recommendation or investment ranking.

Potential comparison criteria:

- Expected rental-price growth.
- Historical rental-market volatility.
- Forecast uncertainty.
- Housing-price growth.
- Economic and demographic conditions.

A regional market attractiveness score may be introduced only after the criteria and weights have been justified.

The score must be transparent and configurable.

If comparable purchase-price and rental-income levels are unavailable, the system must not claim to calculate actual investment yield or net return.

Portfolio optimization is a future extension requiring appropriate expected-return, risk and correlation estimates.

---

# 12. Repository structure

Create the project using the following structure:

```text
real-estate-investment-intelligence/
│
├── README.md
├── pyproject.toml
├── .gitignore
├── .env.example
│
├── configs/
│   └── sources.yaml
│
├── data/
│   ├── raw/
│   ├── processed/
│   ├── analytical/  # local/ignored analytical files, including Phase 3.3 ledger
│   └── outputs/
│
├── docs/
│   ├── project_scope.md
│   ├── architecture.md
│   ├── data_dictionary.md
│   ├── data_feasibility_report.md
│   ├── historical_vintage_audit.md
│   ├── backtesting_protocol.md
│   ├── availability_ledger_report.md
│   └── decisions.md
│
├── notebooks/
│   └── 02_panel_eda.ipynb
│
├── src/
│   └── reii/
│       ├── __init__.py
│       │
│       ├── data/
│       │   ├── catalog.py
│       │   ├── download.py
│       │   ├── validation.py
│       │   ├── processing.py
│       │   └── availability.py  # Phase 3.3 ledger builder
│       │
│       ├── features/
│       │   └── engineering.py
│       │
│       ├── models/
│       │   ├── baseline.py
│       │   ├── train.py
│       │   └── evaluate.py
│       │
│       ├── risk/
│       │   └── metrics.py
│       │
│       └── scenarios/
│           └── analysis.py
│
├── app/
│   └── dashboard.py
│
└── tests/
    ├── test_data_validation.py
    ├── test_processing.py
    ├── test_features.py
    └── test_models.py
```

Not every directory needs to contain code immediately. Create modules only when their corresponding development stage begins.

---

# 13. Development roadmap

## Progress to date

- **Phase 0 — Project foundation:** completed.
- **Phase 1 — Data feasibility:** completed; see `docs/data_feasibility_report.md`.
- **Phase 1.1 — Regional data verification:** completed; national scope retained; see `docs/data_feasibility_report.md`.
- **Phase 2 — Dataset engineering:** completed; see `docs/data_build_report.md` and `docs/data_dictionary.md`.
- **Phase 3 — EDA and forecast design:** completed; see `docs/eda_report.md`.
- **Phase 3.1 — Historical data vintage and timing audit:** completed; see `docs/historical_vintage_audit.md` and `docs/temporal_availability_audit.md`.
- **Phase 3.2 — Backtesting protocol design:** completed and accepted; see `docs/backtesting_protocol.md`.
- **Phase 3.3 — Historical availability ledger:** completed and accepted for next-stage planning; see `docs/availability_ledger_report.md` and `docs/temporal_availability_audit.md`.
- **Phase 4.1 — Backtesting infrastructure:** completed and accepted; see `docs/backtesting_infrastructure_report.md`.
- **Phase 4.2 — Persistence baseline and Ridge Regression:** implementation and evaluation completed; see `docs/phase_4_2_report.md`. Awaiting review before Phase 4.3.

The next pending task is human review of Phase 4.2. Phase 4.3 remains blocked until that review and explicit approval. This list records status; detailed findings remain in the linked reports.

## Phase 0 — Project initialization (completed)

**Goal:** Establish a clean and reproducible development environment.

Tasks:

1. Inspect the existing development environment.
2. Check the installed Python version.
3. Create the repository structure.
4. Configure `pyproject.toml`.
5. Configure Git and `.gitignore`.
6. Add a README.
7. Add basic logging and configuration handling.
8. Add Pytest and Ruff.
9. Verify that the project can be installed and tests can run.

Deliverables:

- Working project skeleton.
- Dependency configuration.
- Initial documentation.
- One passing smoke test.

Acceptance criteria:

- Project imports successfully.
- Development dependencies install.
- Tests execute successfully.
- No unnecessary frameworks are introduced.

## Phase 1 — Data feasibility investigation (completed)

**Outcome:** public data supported a five-country national quarterly paid-rent inflation pilot. The accepted sources and limitations are documented in `docs/data_feasibility_report.md` and `docs/data_dictionary.md`.

## Phase 1.1 — Regional data verification (completed)

**Outcome:** national scope retained. The selected regional tables did not establish a matched five-country rent and HPI panel. See `docs/data_feasibility_report.md`.

## Phase 2 — National pilot dataset engineering (completed)

**Outcome:** immutable raw snapshots and reproducible processed/analytical pilot files were built and validated. Dataset coverage, transformations and limits are in `docs/data_build_report.md`; the exact schema and selectors are in `docs/data_dictionary.md`. Data files are local/ignored and are not changed by this roadmap update.

## Phase 3 — Exploratory data analysis and forecast design (completed)

**Outcome:** national-panel EDA and forecast-design review were completed. The target and country scope were retained; no model was trained. See `docs/eda_report.md`, `docs/data_build_report.md`, and `docs/data_dictionary.md`.

## Phase 3.1 — Historical data vintage and timing audit (completed)

**Outcome:** complete synchronized historical vintages are unavailable. The project must not claim real-time or first-release backtesting. See `docs/historical_vintage_audit.md` and `docs/temporal_availability_audit.md`.

## Phase 3.2 — Backtesting protocol design (completed and accepted)

**Outcome:** accepted delay-adjusted pseudo-real-time design, +110-day primary candidate and +45-day sensitivity, with maturity, quarter grouping and overlap purge. See `docs/backtesting_protocol.md`.

## Phase 3.3 — Historical availability ledger (completed and accepted for next-stage planning)

**Outcome:** the ledger contains 1,650 source observations: 990 monthly HICP rent, 330 quarterly HPI and 330 quarterly selected Eurostat GDP observations. Zero observation-level historical publication dates were verified; availability dates are based on approved delay assumptions, not reconstructed first-release vintages. Source values are latest revised, so revision leakage remains. Older ECOICOP v2 HICP back-series have a retrospective classification limitation.

The base delay-adjusted pseudo-real-time sample has 285 shared structural origin rows and 165 common paired test rows across 33 quarters. The +110-day full structural universe has 290 rows, including five outside the paired comparison. Provisional-flag exclusion leaves 151 paired test rows clean under both policies. The strict overlap purge leaves 20 distinct training quarters at the first paired test origin. Under the strict next-day interpretation, HICP month-end +45 makes the current-quarter rent denominator unavailable at the +45 cutoff. These findings are assumptions-based sample counts, not proof of genuine historical availability or model performance. See `docs/availability_ledger_report.md`, `docs/backtesting_protocol.md`, `docs/temporal_availability_audit.md`, and `docs/decisions.md`.

## Phase 4 — Forecasting experiment (controlled, conditional)

Phase 4 is divided into three review gates. Do not begin a later subphase until the previous subphase's deliverables have been reviewed and accepted. The Phase 3.2 protocol remains the authoritative technical specification; the roadmap below sets implementation boundaries and acceptance criteria.

### Phase 4.1 — Backtesting infrastructure (completed and accepted)

**Goal:** implement and validate temporal evaluation infrastructure without training forecasting models or calculating model performance.

Tasks:

1. Inspect the analytical panel, candidate targets, Phase 3.3 availability ledger and metadata before implementation.
2. Implement the approved feature construction: trailing four-quarter rent growth, trailing four-quarter HPI growth using the latest eligible observation, and the exact selected Eurostat GDP year-on-year growth series.
3. Implement the +110-day primary cutoff and +45-day sensitivity, using source-specific ledger availability and only the approved delay assumptions.
4. Require all three monthly observations for each quarterly rent mean used in a feature or target endpoint.
5. Implement target maturity for both target endpoint quarters using all six monthly observations and the approved availability evidence/assumptions.
6. Implement quarter-grouped expanding-window chronological splits, keeping all five countries in each quarter together.
7. Apply the strict target-window overlap purge and enforce at least 20 distinct mature training quarters.
8. Generate paired +45/+110 samples from the shared structural origins; keep the +110-only structural origins separate.
9. Produce transparent diagnostics for missing features, immature labels, excluded rows and train/test sample sizes.
10. Ensure preprocessing interfaces support fitting transformations, including feature scaling, on training data only in the later model phase.

Restrictions:

- Do not train models or calculate/report model performance.
- Do not add predictors, change the target, countries, source selectors or cutoff assumptions.
- Do not randomly split country-quarter rows or impute unavailable observations.

Deliverables:

- Reproducible feature-construction and temporal sample-generation infrastructure.
- Automated tests for temporal availability, target maturity, quarter grouping and overlap purge.
- A report documenting generated sample structure and validation results against Phase 3.2 and Phase 3.3.

**Acceptance gate:** all temporal and sample-generation tests passed, and generated samples agreed with the accepted protocol and ledger findings. Phase 4.1 was reviewed and accepted before Phase 4.2 began. It produced no model predictions or performance metrics.

### Phase 4.2 — Persistence baseline and Ridge Regression (implementation complete; review required)

**Goal:** evaluate whether HPI and GDP improve four-quarter paid-rent growth forecasts over historical rental dynamics, using the accepted delay-adjusted pseudo-real-time infrastructure.

Models and experiments:

- Persistence baseline using the latest eligible trailing four-quarter rent growth.
- Ridge A with `rent_growth_4q` only.
- Ridge B with `rent_growth_4q`, `hpi_growth_4q` and `gdp_growth`.
- No other predictors; use exact feature allowlists and training-only standardization.

Requirements:

1. Use the exact splits produced by Phase 4.1 and identical paired test observations for feature-set comparisons.
2. Fit standardization on training data only.
3. Tune Ridge alpha separately per model and outer split inside inner expanding validation using `{0.1, 1, 10}`. Require 20 mature, purged inner training quarters and two eligible inner validation quarters; otherwise use alpha `1` and report fallback.
4. Never use outer test data for tuning or model selection.
5. Preserve +110-day primary and +45-day sensitivity comparisons.
6. Report pooled, country-level and macro-country MAE/RMSE; report paired +45/+110 results and the full +110 universe separately; disclose target overlap, assumed availability, latest-revision leakage and different policy training histories.
7. Do not add other model families in this subphase.

Deliverables:

- Reproducible persistence and Ridge training/evaluation implementation in `src/reii/forecasting.py`.
- Local experimental outputs under `data/outputs/phase4_2/`.
- Results and validation in `docs/phase_4_2_report.md`.

**Acceptance gate:** implementation and evaluation are complete, but Phase 4.2 is not accepted. Review results and implementation before proceeding to Phase 4.3.

### Phase 4.3 — Robustness and exploratory model (conditional on Phase 4.2 review)

**Goal:** evaluate robustness of the initial results and, only if justified by sample support and implementation quality, conduct one limited nonlinear comparison.

Tasks:

1. Compare +45 and +110 results on identical paired origins; report the +110 full structural universe separately.
2. Evaluate provisional-flag exclusion sensitivity.
3. Evaluate the approved HICP 30/45-day and HPI/GDP 110/120-day delay sensitivities, including the strict next-day interpretation when a monthly availability date falls on the +45 cutoff.
4. Report country-specific and chronological-period results.
5. Analyze forecast errors and dependence caused by overlapping four-quarter targets; use quarter-block summaries rather than naïve independent-row standard errors.
6. Optionally implement one fixed shallow Random Forest (`max_depth=2`, `min_samples_leaf=5`, fixed seed), exploratory only and without broad hyperparameter tuning. It must not replace persistence or Ridge.

Deliverables:

- Robustness report.
- Country and temporal error analysis.
- Optional shallow Random Forest comparison, only if justified.

**Acceptance gate:** review the full experiment before Phase 5 risk and scenario analysis.

## Phase 5 — Risk and scenario modules (future, conditional)

**Goal:** Extend validated national forecasts into market analysis only after Phase 4.3 review and approval. Regional comparisons and new indicators require separate feasibility and scope review.

Tasks:

1. Calculate historical volatility.
2. Analyze downside periods.
3. Quantify forecast uncertainty where possible.
4. Implement initial economic scenarios.
5. Compare national country responses, or regional responses only after separate approval.
6. Document limitations of scenario interpretation.

Deliverable:

Working analytical risk and scenario modules.

## Phase 6 — Decision-support interface (future, conditional)

**Goal:** Build a user-facing investment decision-support prototype only after the data, evaluation, and risk work is validated and separately approved. The current research prototype is not a dashboard.

Tasks:

1. Create selection for supported national markets (regional selection only after separate approval).
2. Display historical indicators.
3. Display model forecasts.
4. Display model diagnostics and explanatory indicators.
5. Display market instability metrics.
6. Add scenario selection.
7. Add market comparisons only where definitions and geographies are comparable.
8. Document the scoring methodology if a ranking is implemented.

Technology: Streamlit.

Deliverable:

A functioning local dashboard.

## Phase 7 — Final validation and documentation

Tasks:

1. Verify data reproducibility.
2. Verify chronological evaluation.
3. Check model performance.
4. Test the complete data-to-dashboard workflow.
5. Document architectural decisions.
6. Document research limitations.
7. Prepare final thesis materials and demonstration.

Deliverables:

- Complete source code.
- Reproducible data pipeline.
- Working prototype.
- Technical documentation.
- Thesis methodology and experimental results.

---

# 14. Instructions for the AI engineering agent

The following rules apply throughout development.

1. Work incrementally, one phase at a time.
2. Do not implement the entire roadmap in one operation.
3. Never invent datasets, API endpoints, variable definitions or observations.
4. Use official statistical sources whenever possible.
5. Verify the metadata of every dataset before using it.
6. Preserve original source files and record extraction dates.
7. Do not silently impute missing data.
8. Prevent future information leakage in every forecasting experiment.
9. Distinguish correlation, prediction and causality.
10. Do not claim real investment returns without sufficient financial data.
11. Write automated tests for data transformations and model pipelines.
12. Document major architectural decisions in `docs/decisions.md`.
13. Keep functions modular and use type hints.
14. Do not introduce infrastructure or dependencies without a clear requirement.
15. Do not expand the project scope without documenting the reason and requesting approval.

At the end of every phase, provide:

- What was implemented.
- Files created or modified.
- Decisions made.
- Tests executed and their results.
- Known limitations.
- Remaining tasks.
- Whether the phase acceptance criteria have been satisfied.

If data feasibility fails, do not fabricate a solution. Present the problem and possible alternatives, but do not change the fixed geography, frequency, target, or selectors without explicit research approval.

---

# 15. Current execution gate

Phases 0 through 3.3 and Phase 4.1 are complete; Phase 4.1 was accepted. Phase 4.2 implementation and evaluation are complete and awaiting human review; Phase 4.2 is not accepted. Phase 4.3 depends on explicit Phase 4.2 review and approval. Phase 5 remains conditional on review of Phase 4.3, Phase 6 remains a future conditional stage, and Phase 7 remains final validation and thesis documentation.

Do not begin Phase 4.3 until Phase 4.2 has been reviewed and explicitly approved. Preserve the five-country national scope, quarterly rent aggregation, approved four-quarter target and Phase 2 selectors. Do not claim genuine real-time or first-release backtesting; results must disclose assumed availability, latest-revision leakage, the ECOICOP v2 historical-classification limitation, overlapping targets and policy-specific training histories.

---

# 16. Definition of success

The current research prototype succeeds if it delivers a reproducible and honest evaluation of whether selected HPI and GDP predictors improve four-quarter paid-rent inflation proxy forecasts over historical rent dynamics. It must communicate that the target is not asking rent, an individual property rent or investment return, and that evaluation is delay-adjusted pseudo-real-time rather than a genuine vintage backtest.

The long-term product vision is a system that:

- Integrates compatible official housing and economic data.
- Produces statistically evaluated market forecasts.
- Demonstrates whether economic indicators improve forecasting.
- Provides meaningful market instability and scenario analysis.
- Helps an investment analyst compare markets and make better-informed decisions.
- Clearly communicates uncertainty and limitations.

The priority is not the number of algorithms, dashboard features or technologies.

The priority is a reliable connection between:

**Real economic data → forecasting → risk analysis → investment decision support.**
