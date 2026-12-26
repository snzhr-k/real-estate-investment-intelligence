# Regional Real Estate Investment Intelligence

A data-first Python prototype for comparing European national or regional real estate markets. The intended workflow connects official housing and economic statistics to evaluated rental-growth forecasts, market instability measures and transparent comparisons. It does not estimate individual property prices or actual investment returns.

The project is at **Phase 3 review**: the national paid-rent pilot has been independently checked and explored, and a proposed forecasting cutoff has been audited. No model or dashboard has been built. See [AGENT_PLAN.md](AGENT_PLAN.md) for the roadmap and [project scope](docs/project_scope.md) for boundaries.

## Setup

Requires Python 3.11 or newer and Git. From the repository root:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev,analysis]'
python -c 'import reii; print(reii.__name__)'
python -m pytest
ruff check .
ruff format --check .
```

On Windows, activate with `.venv\Scripts\activate`. The optional `analysis` extra supplies the notebook execution and plotting packages; `dev` supplies test and lint tools. Dependency ranges are specified in `pyproject.toml`, not locked, so installations can resolve different compatible versions over time. Runtime packages support the Eurostat requests, configuration, data processing and Parquet storage.

The optional `REII_LOG_LEVEL` environment variable accepts `DEBUG`, `INFO`, `WARNING`, `ERROR` or `CRITICAL` (default `INFO`). See [.env.example](.env.example); it is a reference and is not automatically loaded. Application entry points can call `Settings.from_env()` and `configure_logging()` from `reii.config`; importing the package does not configure logging. Python's `logging.basicConfig` respects existing root logger handlers.

## Layout and next step

- `src/reii/`: package and placeholders for future analytical modules.
- `configs/`: official-source investigation template.
- `data/`: ignored local raw, processed, analytical and output files; directory markers are tracked.
- `docs/`: scope, architecture, decisions and data investigation templates.
- `notebooks/`: reproducible exploratory notebook with embedded results; `app/` remains reserved.
- `tests/`: data pipeline, target and validation checks.

Review the [EDA report](docs/eda_report.md), [temporal availability audit](docs/temporal_availability_audit.md), [data build report](docs/data_build_report.md), [feasibility report](docs/data_feasibility_report.md) and [data dictionary](docs/data_dictionary.md). Rebuild this workspace's pilot without network access using:

```sh
python -m reii.data.build --snapshot data/raw/20261124T151906277507Z-41d9be01
```

Use `python -m reii.data.build --download` to create a new, immutable raw snapshot and regenerate the outputs. Raw and generated files are ignored by Git; the build report records the results and limitations. The national HICP target measures paid-rent inflation, not asking rents or investment returns. The panel is not a release-aware forecasting feature table.

Open [the EDA notebook](notebooks/02_panel_eda.ipynb) in a Jupyter-capable editor and run its cells from the repository root after creating the pilot and installing the `analysis` extra. To execute it without a notebook interface, run from the repository root:

```sh
python - <<'PY'
import nbformat
from nbclient import NotebookClient

path = 'notebooks/02_panel_eda.ipynb'
notebook = nbformat.read(path, as_version=4)
NotebookClient(notebook, timeout=120, kernel_name='python3',
               resources={'metadata': {'path': '.'}}).execute()
nbformat.write(notebook, path)
PY
```

The notebook reads the local analytical Parquet files. A fresh checkout does not contain ignored raw or analytical data; reproduce them from an available saved snapshot or perform a new download. A fresh extraction may differ because source observations are revised.
