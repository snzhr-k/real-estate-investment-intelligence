# ENGINEERING EXECUTION PLAN
## Regional Real Estate Investment Intelligence

**Document type:** Technical specification and implementation roadmap  
**Project stage:** Initial development  
**Primary user:** Investment analyst  
**Development approach:** Incremental, data-first, modular monolith

---

# 1. Project overview

## 1.1. Product objective

Develop a software prototype that helps investment analysts evaluate and compare European regional real estate markets using:

- Historical housing-market data.
- Economic and demographic indicators.
- Machine-learning-based rental-market forecasts.
- Market risk indicators.
- Economic scenario analysis.
- Transparent regional market comparisons.

The system should convert publicly available economic and housing data into useful analytical information for investment decision-making.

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

The system should investigate whether these indicators improve rental-market forecasting and whether the resulting forecasts can support more informed regional market comparisons.

## 1.3. Initial project scope

The first version must focus on regional or national market analysis.

It must NOT attempt to:

- Predict the rental price of an individual apartment.
- Recommend prices for individual buildings.
- Reproduce commercial platforms such as Oxford Economics or BONARD.
- Calculate actual net investment returns without sufficient property-level financial data.
- Build a production-grade investment portfolio management system.

Portfolio optimization is a possible future extension, not an MVP requirement.

---

# 2. Core functional requirements

The system will eventually contain five functional modules.

| Module | Responsibility | Priority |
|---|---|---|
| Data Integration | Collect, validate and combine statistical data | Mandatory |
| Market Intelligence | Analyze historical regional market conditions | Mandatory |
| Forecasting Engine | Predict future rental-market changes | Mandatory |
| Risk & Scenario Analysis | Evaluate market instability and alternative scenarios | Mandatory |
| Investment Decision Support | Compare regional markets and provide transparent analytical indicators | Mandatory |

Portfolio optimization, property-level valuation and dynamic rental pricing are deferred extensions.

## 2.1. Expected user workflow

1. The analyst selects a country or regional market.
2. The system displays historical rental and housing indicators.
3. The forecasting engine generates a future rental-market forecast.
4. The system identifies indicators that contribute to the model's predictions.
5. The risk module evaluates historical volatility and forecast uncertainty.
6. The analyst compares regions and explores alternative economic scenarios.
7. The system presents analytical results and a transparent market comparison.

---

# 3. Initial research and data assumptions

These assumptions must be verified before implementing the forecasting engine.

## 3.1. Geographic scope

Initial preference: European countries.

The first data feasibility experiment should investigate a small sample of approximately 3–5 countries.

Potential candidates:

- Hungary
- Austria
- Germany
- Czechia
- Poland

These are candidate markets, not a final selection. The agent must determine which countries have compatible and sufficiently complete data.

A regional extension using NUTS 2 or NUTS 3 geography may be investigated separately.

**Important:** Do not mix country-level and regional-level observations in the same model without explicitly accounting for their different geographical definitions.

## 3.2. Candidate data sources

| Source | Intended use |
|---|---|
| Eurostat | GDP, inflation, employment, unemployment, population and regional statistics |
| OECD | Housing prices, rental prices and international housing indicators |
| KSH | More detailed Hungarian housing and rental statistics |
| ECB | Interest rates and financial conditions |
| MNB | Hungarian financial and housing-market indicators |

Official documentation:

- Eurostat API: https://ec.europa.eu/eurostat/en/web/user-guides/data-browser/api-data-access/api-introduction
- Eurostat API getting started: https://ec.europa.eu/eurostat/web/user-guides/data-browser/api-data-access/api-getting-started
- OECD data API: https://www.oecd.org/en/data/insights/data-explainers/2024/09/api.html

Prefer official APIs or downloadable statistical datasets.

Manual downloads are acceptable for the initial feasibility prototype.

Do not scrape restricted websites or rely on unverified third-party datasets.

## 3.3. Candidate variables

### Housing indicators

| Variable | Meaning |
|---|---|
| `rent_index` | Rental price index |
| `house_price_index` | Residential property price index |
| `housing_transactions` | Number of housing transactions, where available |
| `construction_activity` | Building permits or construction activity |
| `housing_stock` | Available housing stock, where available |

### Economic indicators

| Variable | Meaning |
|---|---|
| `gdp_growth` | GDP growth |
| `inflation` | Consumer price inflation |
| `wage_growth` | Wage growth |
| `unemployment_rate` | Unemployment rate |
| `employment_rate` | Employment rate |
| `interest_rate` | Relevant interest-rate indicator |

### Demographic indicators

| Variable | Meaning |
|---|---|
| `population_growth` | Population growth |
| `migration` | Net migration, where available |
| `population_density` | Population density |

This is a candidate feature list, not a requirement to collect every variable.

Select features based on source availability, economic relevance, compatible geography and frequency.

---

# 4. Key research decision: forecasting target

The initial forecasting task should predict future rental-price growth rather than the absolute monthly rent of an individual apartment.

Proposed target:

**Future rental price index growth.**

For quarterly data, a possible four-quarter forecasting target is:

`target_rent_growth_4q = 100 * (ln(rent_index[t+4]) - ln(rent_index[t]))`

For annual data, a possible one-year forecasting target is:

`target_rent_growth_1y = 100 * (ln(rent_index[t+1]) - ln(rent_index[t]))`

The final target definition depends on the frequency and availability of the selected rental-price series.

Do not mix different types of rental indicators without checking their statistical definitions. For example, a consumer price index for actual rents and an advertised market rent index may represent different concepts.

The final choice must be documented in `docs/data_dictionary.md`.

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

For a conservative initial experiment, candidate economic features should be lagged by one reporting period. Exact reporting lags should be investigated and documented.

Eurostat currently provides access to the latest dataset versions without a historical version archive in its standard database. Record extraction timestamps and document this limitation when interpreting historical backtests.

---

# 8. Machine Learning architecture

## 8.1. Initial models

Do not start with sophisticated models.

Implement them in this order:

| Model | Purpose |
|---|---|
| Naive / persistence baseline | Establish a minimum forecasting benchmark |
| Linear Regression or Ridge | Interpretable statistical baseline |
| Random Forest Regressor | Model nonlinear feature relationships |
| HistGradientBoostingRegressor | Compare a boosting-based model |

Do not add XGBoost, deep learning or neural networks unless the dataset size and research question justify them.

## 8.2. Main experiment

The core scientific experiment is:

**Experiment A — Historical market information only**

Use the historical rental-price index and its lagged changes.

**Experiment B — Historical market information plus economic indicators**

Add economic, demographic and housing-market features.

Compare both experiments using the same temporal evaluation procedure.

Research question:

Do economic and demographic indicators improve future rental-price forecasting compared with using rental-market history alone?

## 8.3. Model evaluation

Use:

- MAE.
- RMSE.
- Forecast direction accuracy, as a supplementary measure.
- Improvement relative to the baseline.

Use chronological validation.

For panel datasets, split observations by unique time periods so that every geographical unit from the test period is excluded from training.

Do not blindly apply a random train/test split.

Scikit-learn's TimeSeriesSplit documentation explains why chronological validation is necessary and notes its equally spaced sample assumption:

https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.TimeSeriesSplit.html

For our panel structure, implement a suitable date-based splitter if necessary.

---

# 9. Risk analysis

Risk analysis must initially focus on regional market risk proxies rather than property-level investment risk.

Implement:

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

# 10. Scenario analysis

Scenario analysis should be implemented after the forecasting model has been validated.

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

# 11. Decision-support module

The initial version should compare regional markets using transparent indicators.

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
│   ├── analytical/
│   └── outputs/
│
├── docs/
│   ├── project_scope.md
│   ├── architecture.md
│   ├── data_dictionary.md
│   ├── data_feasibility_report.md
│   └── decisions.md
│
├── notebooks/
│   └── 01_initial_data_exploration.ipynb
│
├── src/
│   └── reii/
│       ├── __init__.py
│       │
│       ├── data/
│       │   ├── catalog.py
│       │   ├── download.py
│       │   ├── validation.py
│       │   └── processing.py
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

## Phase 0 — Project initialization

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

## Phase 1 — Data feasibility investigation

**Goal:** Determine whether the planned research can be supported by public data.

Tasks:

1. Inspect OECD housing and rental indicators.
2. Inspect relevant Eurostat datasets.
3. Identify available KSH datasets.
4. Identify relevant ECB indicators.
5. Check the geography of every dataset.
6. Check the time coverage and frequency.
7. Check variable definitions and units.
8. Identify missing observations and methodological differences.
9. Prepare the initial data dictionary.
10. Recommend the most feasible geographical and temporal scope.

Deliverable:

`docs/data_feasibility_report.md`

The report must include:

| Indicator | Dataset ID | Geography | Frequency | Time range | Source |
|---|---|---|---|---|---|

Acceptance criteria:

- Every proposed variable has a verifiable source.
- Dataset IDs and definitions are documented.
- Geographical and temporal compatibility is assessed.
- The proposed target can actually be constructed.
- The report identifies unresolved data limitations.

**Do not begin full ML development before this phase is approved.**

## Phase 2 — First dataset prototype

**Goal:** Build the smallest useful real dataset.

Tasks:

1. Select a small group of compatible geographical units.
2. Download the rental-price indicator.
3. Download one or two economic indicators.
4. Store raw files.
5. Build standardized processed datasets.
6. Merge them by geography and time.
7. Validate the resulting dataset.
8. Document missingness and transformations.

Deliverable:

`data/analytical/pilot_dataset.parquet`

Acceptance criteria:

- The dataset contains real observations from documented sources.
- Geography and period identifiers are valid.
- Missing values are reported.
- Dataset creation is reproducible.

## Phase 3 — Exploratory data analysis

**Goal:** Understand the structure of the dataset before modelling.

Tasks:

1. Analyze the rental-price index over time.
2. Calculate rental-price growth.
3. Compare regions.
4. Examine correlations.
5. Inspect lagged relationships.
6. Investigate missingness and outliers.
7. Review candidate economic hypotheses.

Deliverables:

- Initial EDA notebook.
- EDA report.
- Final preliminary feature list.

## Phase 4 — Baseline forecasting and ML

**Goal:** Establish and evaluate forecasting capability.

Tasks:

1. Define the forecasting horizon.
2. Build lagged features.
3. Create chronological train/test splits.
4. Implement a naive baseline.
5. Implement Linear Regression or Ridge.
6. Implement Random Forest.
7. Implement Gradient Boosting.
8. Compare experiments A and B.
9. Evaluate the results.
10. Document model limitations.

Deliverables:

- Reproducible training pipeline.
- Evaluation results.
- Saved model artifact.
- Forecast comparison.

## Phase 5 — Risk and scenario modules

**Goal:** Extend validated forecasts into market analysis.

Tasks:

1. Calculate historical volatility.
2. Analyze downside periods.
3. Quantify forecast uncertainty where possible.
4. Implement initial economic scenarios.
5. Compare regional market responses.
6. Document limitations of scenario interpretation.

Deliverable:

Working analytical risk and scenario modules.

## Phase 6 — Decision-support interface

**Goal:** Build the first user-facing prototype.

Tasks:

1. Create regional market selection.
2. Display historical indicators.
3. Display model forecasts.
4. Display model diagnostics and explanatory indicators.
5. Display market instability metrics.
6. Add scenario selection.
7. Add regional comparisons.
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

If data feasibility fails, do not fabricate a solution. Present the problem and recommend alternatives such as changing geographical scope, frequency or target definition.

---

# 15. FIRST EXECUTION TASK — START HERE

The AI engineering agent must execute only Phase 0 and prepare the work required for Phase 1.

Do not build ML models or dashboards.

### Task 0.1 — Environment inspection

- Inspect the available Python environment.
- Check Git availability.
- Identify the existing working directory.
- Report the environment before changing it.

### Task 0.2 — Repository initialization

Create the repository structure defined in Section 12.

Configure:

- Python package.
- `pyproject.toml`.
- Dependencies.
- `.gitignore`.
- README.
- Basic test setup.

### Task 0.3 — Initial documentation

Create:

- `docs/project_scope.md`
- `docs/architecture.md`
- `docs/decisions.md`

Record the initial architectural choices and deferred functionality.

### Task 0.4 — Data investigation preparation

Create:

- `configs/sources.yaml`
- `docs/data_feasibility_report.md`
- `docs/data_dictionary.md`

These files may initially contain documented templates, not invented data.

Prepare the methodology for reviewing official Eurostat, OECD, KSH and ECB datasets.

### Task 0.5 — Verify the project

Run the installation and test commands.

Confirm that the empty application package can be imported and that the smoke test passes.

### Final report

Return a concise implementation report with:

1. Environment details.
2. Repository structure.
3. Dependencies selected.
4. Architectural decisions.
5. Test results.
6. Initial data feasibility investigation plan.
7. Outstanding questions or blockers.

**STOP after Phase 0. Do not continue to downloading and merging the full datasets until the project foundation has been reviewed.**

---

# 16. Definition of success

The project is successful if it delivers a reproducible system that:

- Integrates authentic regional housing and economic data.
- Produces statistically evaluated future rental-market forecasts.
- Demonstrates whether economic indicators improve forecasting.
- Provides meaningful market instability and scenario analysis.
- Helps an investment analyst compare regional market conditions.
- Clearly communicates uncertainty and limitations.

The priority is not the number of algorithms, dashboard features or technologies.

The priority is a reliable connection between:

**Real economic data → forecasting → risk analysis → investment decision support.**