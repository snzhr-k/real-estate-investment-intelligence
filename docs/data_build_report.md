# Phase 2 data extraction and build report

**Build reviewed:** 24 November 2026. **Status:** complete for the defined retrospective pilot; it is not a real-time forecasting dataset or model. The report describes the snapshot currently in the workspace. Source data and build artifacts are intentionally ignored by Git.

## Scope and retrieval

The pilot covers AT, CZ, DE, HU and PL from 2010-Q1 through 2026-Q2. On 2026-11-24 UTC, three bounded public Eurostat API requests were made with the exact approved selectors from `configs/sources.yaml`. No selector changes or source metadata discrepancies were detected. The current ECOICOP v2 series is used throughout; the archived old-classification series is not concatenated.

| Indicator | Dataset and exact filters | Reference periods requested | Extraction timestamp (UTC) | Response | Observed / expected | Flags |
|---|---|---|---|---|---:|---|
| Actual rents | `prc_hicp_minr`, `freq=M`, `unit=I25`, `coicop18=CP0411` | 2010-01–2026-06 | 2026-11-24 15:19:07.388101 | HTTP 200 | 990 / 990 | None returned |
| House prices | `prc_hpi_q`, `freq=Q`, `unit=I25_Q`, `purchase=TOTAL` | 2010-Q1–2026-Q2 | 2026-11-24 15:19:08.333804 | HTTP 200 | 330 / 330 | 10 `p` |
| GDP growth | `namq_10_gdp`, `freq=Q`, `unit=CLV_PCH_SM`, `na_item=B1GQ`, `s_adj=SCA` | 2010-Q1–2026-Q2 | 2026-11-24 15:19:09.452778 | HTTP 200 | 330 / 330 | 20 `p` |

`p` is Eurostat's provisional flag. House-price flags: AT 2026-Q2; DE 2026-Q1–Q2; HU 2024-Q2 and 2025-Q1–2026-Q2. GDP flags: DE 2023-Q1–2026-Q2 and HU 2025-Q1–2026-Q2. They are retained in processed data, in the panel, and with period-level detail in the machine-readable report; no flagged value was removed. The 990 monthly rent cells have no returned flags. No observation is missing in these selected raw grids.

Original JSON-stat payloads and adjacent metadata are in [the extraction snapshot](../data/raw/20261124T151906277507Z-41d9be01). Each metadata file records the exact request URL and parameters, HTTP status, extraction timestamp, source update timestamp and SHA-256. Failures also generate metadata; an HTTP error response body is retained when received. Each new download creates a uniquely named snapshot and never overwrites an existing raw file.

Source `updated` values are distinct from extraction and reference periods: rent `2026-11-18T11:00:00+0100`, HPI `2026-10-01T11:00:00+0200`, GDP `2026-11-20T23:00:00+0100`. Original source checksums:

- Rent: `5eda6121f29020dae67aa460f4ba65d1b7bef52f10650650fd231b99e02f6af5`.
- HPI: `9e564f243b648df58cc07605839e1531eba454c0b8d5f5ea7d125f6e47826dac`.
- GDP: `5f17f250bb4d48db1c8f6239c79f78add661ed71c28da5999f2e836b430322ef`.

## Processing and validation

Monthly rents are averaged to quarters only when **all three monthly numeric observations exist**. Any monthly flags are preserved in the quarterly `rent_flags` JSON object, keyed by month; an incomplete quarter retains its observed-month count and has a null rent index. Quarterly HPI and GDP observations retain their flags. Numeric values, positivity for indices, units and selected dimensions, expected geography and time range, duplicate country-period keys and the final country-quarter grid are validated. GDP growth can be negative. No missing values are imputed, and all missing expected cells are explicit.

| Artifact | Rows | Description |
|---|---:|---|
| `data/processed/rent_monthly.parquet` | 990 | Monthly rent values, status, unit and source. |
| `data/processed/rent_quarterly.parquet` | 330 | Quarterly rent means, monthly flag map and count of months. |
| `data/processed/house_price_quarterly.parquet` | 330 | HPI values and original flags. |
| `data/processed/gdp_growth_quarterly.parquet` | 330 | GDP growth values and original flags. |
| [pilot_dataset.parquet](../data/analytical/pilot_dataset.parquet) | 330 | One unique country-quarter row; the five requested countries each have 66 quarters and no missing core values. |
| [candidate_targets.parquet](../data/analytical/candidate_targets.parquet) | 330 | Keys and candidate labels only, separate from features. |

Each Parquet artifact has an adjacent `.metadata.json` with source provenance, version information and its SHA-256. The complete [machine-readable extraction/build report](../data/outputs/extraction_build_report.json) lists coverage and flags by country and period, target counts and artifact hashes. The panel's additional columns are `rent_months_available`, `rent_flags`, `house_price_index_flag` and `gdp_growth_flag`; source metadata remain available alongside the artifacts.

## Target and temporal alignment

For country `g` and quarter `t`, the candidate label is `100 * (ln(rent_index[g,t+4]) - ln(rent_index[g,t]))`. The function joins on the exact country and four-quarter-offset period, not the next available row, and returns only keys and labels. It never exposes the future rent index as a feature. Positive index endpoints are required. Within this bounded panel **310 labels** are defined (62 quarters per country, 2010-Q1–2025-Q2); the final four quarters for each country yield **20 null labels** because their future endpoints are outside the requested snapshot.

| Candidate structural alignment | Complete rows | Meaning |
|---|---:|---|
| Rent target endpoints `t` and `t+4` | 310 | Mathematical availability within the saved panel. |
| Target plus HPI and GDP at `t−1` | 305 | Five 2010-Q1 origins lack in-window lagged values. |
| Target plus HPI and GDP at `t−2` | 300 | Ten early origins lack in-window lagged values. |

These are **presence counts**, not release-safe features or evaluation sample sizes. Phase 1's 308 unbalanced one-quarter-lag count included 2009-Q4 HPI values for three countries; this Phase 2 request deliberately starts at 2010-Q1, so those pre-window observations are not retrieved. No candidate feature has been certified as actually available at a historical forecast origin. The analytical panel contains contemporaneous observations indexed by reference quarter, not an as-of feature table.

A future experiment must set an explicit forecast date for each origin, use only inputs with verified publication times on or before that date, and ensure training labels had matured and been published before the training cutoff. Quarter-end alone is insufficient: HICP releases generally follow the reference month by about 15–18 days ([HICP metadata](https://ec.europa.eu/eurostat/cache/metadata/en/prc_hicp_esms.htm)); national HPI is generally released about one quarter and one week after its reference quarter ([HPI metadata](https://ec.europa.eu/eurostat/cache/metadata/EN/prc_hpi_inx_esms.htm)); GDP flash, regular and complete releases have different timetables and vary by country ([Eurostat national accounts](https://ec.europa.eu/eurostat/web/national-accounts/methodology/european-accounts/main-aggregates)). Thus even `t−1` HPI may not be available at the end of `t`. A `t−2` lag is a sensitivity count, **not proof** of availability. Record actual historical releases or apply an independently justified conservative delay and disclose uncertainty.

These are latest revised observations, not historical vintages. The 2026 ECOICOP v2 transition introduced recalculated back series and possible breaks. The 2025 base cancels algebraically in consistently rebased log growth, but it does not prevent revision, classification or information-vintage leakage. Phase 3.1 verified Eurostat first-released actual-rent records: the legacy ECOICOP table contains 688/960 monthly values for the five-country 2010–2025 window, while the current version 2 first-released endpoint returns historical reference periods as far back as 1996 but does not establish that version 2 values were historically published under that classification before its 2026 introduction. Eurostat's GDP vintage table covers EU and euro-area aggregates only, not the five selected national GDP series; the standard HPI table has no vintage dimension. See the [temporal availability audit](temporal_availability_audit.md) for exact queries, dates, status flags and limits. Time-based evaluation must keep all countries of a period together, and overlapping four-quarter labels require purging or a suitable gap when labels have not matured.

## Reproduction and limitations

From the repository root, after `python -m pip install -e '.[dev]'`:

```sh
# Rebuild from this exact saved response set without network access:
python -m reii.data.build --snapshot data/raw/20261124T151906277507Z-41d9be01

# Or create a new extraction snapshot and build from it:
python -m reii.data.build --download
```

The optional `--data-dir PATH` redirects processed, analytical and output files. A checksum or selector mismatch aborts the build. A structurally valid but incomplete extraction yields explicit nulls and a report, logs a warning and exits with status 2; a failed or invalid request exits with status 1. A complete build exits with status 0. Request timeouts are 10 seconds for connection and 60 seconds for reading; no automatic retries are made. Processed and analytical outputs are regenerated; raw snapshots remain immutable.

An offline rebuild into a separate directory produced identical DataFrames and SHA-256 hashes for all six Parquet artifacts using Python 3.12.1, pandas 2.3.3, NumPy 2.5.5, PyArrow 23.0.1, PyYAML 6.0.4 and requests 2.34.2. Dependency ranges are configured rather than locked, so exact byte identity across future environments is not guaranteed; package versions and hashes are recorded per build. Fresh downloads can differ because official data are revised. Paid-rent HICP is not an asking-rent or newly signed market-rent index and cannot establish investment yield. The small panel, provisional values, structural breaks and retrospective vintages limit subsequent inference.
