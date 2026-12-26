"""Build from synthetic saved JSON-stat snapshots, without network access."""

import hashlib
import json
from pathlib import Path

import pandas as pd
import pytest

from reii.data.build import build_from_snapshot
from reii.data.catalog import SOURCES, request_params
from reii.data.validation import DataValidationError


def write_snapshot(snapshot: Path) -> None:
    for spec in SOURCES:
        dimensions = {
            "freq": [spec.frequency],
            **{k: [v] for k, v in spec.filters.items()},
            "geo": ["AT"],
            "time": [spec.start],
        }
        payload = {
            "class": "dataset",
            "version": "2.0",
            "id": list(dimensions),
            "size": [1] * len(dimensions),
            "dimension": {
                key: {"category": {"index": {values[0]: 0}}} for key, values in dimensions.items()
            },
            "value": {"0": 100.0 if spec.name != "gdp" else -2.0},
            "status": {"0": "p"},
        }
        raw = json.dumps(payload).encode()
        (snapshot / f"{spec.name}.json").write_bytes(raw)
        meta = {
            "status": "downloaded",
            "dataset_id": spec.dataset,
            "parameters": request_params(spec),
            "sha256": hashlib.sha256(raw).hexdigest(),
        }
        (snapshot / f"{spec.name}.metadata.json").write_text(json.dumps(meta))


def test_offline_build_reports_incomplete_and_preserves_flag(tmp_path: Path) -> None:
    snapshot = tmp_path / "snapshot"
    snapshot.mkdir()
    write_snapshot(snapshot)
    report = build_from_snapshot(snapshot, tmp_path / "data", Path("configs/sources.yaml"))
    assert report["status"] == "incomplete"
    assert report["panel"]["rows"] == 330
    assert report["source_coverage"]["rent_monthly"]["missing"] == 989
    panel = pd.read_parquet(tmp_path / "data/analytical/pilot_dataset.parquet")
    first = panel[(panel.country == "AT") & (panel.period == "2010-Q1")].iloc[0]
    assert pd.isna(first.rent_index) and first.rent_months_available == 1
    assert json.loads(first.rent_flags) == {"2010-01": "p"}
    assert first.house_price_index_flag == "p" and first.gdp_growth_flag == "p"
    assert (
        pd.read_parquet(tmp_path / "data/analytical/candidate_targets.parquet")[
            "target_rent_growth_4q"
        ]
        .isna()
        .all()
    )


def test_checksum_change_blocks_rebuild(tmp_path: Path) -> None:
    snapshot = tmp_path / "snapshot"
    snapshot.mkdir()
    write_snapshot(snapshot)
    (snapshot / "rent.json").write_text("{}")
    with pytest.raises(DataValidationError, match="checksum"):
        build_from_snapshot(snapshot, tmp_path / "data", Path("configs/sources.yaml"))
