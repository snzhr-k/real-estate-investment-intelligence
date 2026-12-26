# Architecture

The planned system is a single modular Python project: official sources → ingestion and immutable raw files → validated, standardized processed observations → an analytical geography-by-time panel → features and evaluated forecasting → risk, scenarios and decision support → a later Streamlit interface. This is a target architecture; only package and configuration scaffolding exists today.

The local `data/raw`, `data/processed`, `data/analytical`, and `data/outputs` directories separate source files, cleaned data, analysis-ready data and generated results. They are ignored by Git except for directory markers. Future ingestion must retain source metadata and extraction dates; missingness, transformations, units, geographical identifiers and boundaries must be documented. CSV and Parquet are planned formats, subject to data feasibility.

Temporal evaluation must split by time across all geographies, avoid future information in features and imputation, and record reporting and extraction limitations. Country and regional observations must not be mixed without explicitly accounting for geographic differences. Scenarios are conditional projections, not causal estimates.

The skeleton uses standard-library environment configuration and explicit logging setup. Proposed future tools include Pandas, NumPy, an HTTP client, scikit-learn, visualization libraries and Streamlit when their respective stages justify them. No database, API server, containers, distributed or cloud infrastructure is required now.
