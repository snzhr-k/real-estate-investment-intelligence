"""Build the Phase 2 pilot from saved, checksummed Eurostat snapshots."""

import argparse
import hashlib
import json
import logging
import platform
from collections import Counter
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path

import pandas as pd

from reii.config import Settings, configure_logging
from reii.data.catalog import COUNTRIES, SOURCES, validate_inventory
from reii.data.download import SourceDownloadError, download_all
from reii.data.jsonstat import load_snapshot
from reii.data.processing import build_panel, process_quarterly, process_rents
from reii.data.validation import DataValidationError
from reii.features.targets import make_forward_rent_target

LOGGER = logging.getLogger(__name__)


def _save_json(path: Path, obj: dict) -> None:
    path.write_text(json.dumps(obj, indent=2, sort_keys=True, ensure_ascii=False) + "\n")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _source_summary(frame: pd.DataFrame, value_column: str, flag_column: str) -> dict:
    flags = Counter(str(x) for x in frame[flag_column].dropna())
    by_country = {}
    for country, group in frame.groupby("country", sort=True):
        missing = group[group[value_column].isna()]["period"].tolist()
        flagged = [
            {"period": period, "flag": flag}
            for period, flag in group[["period", flag_column]].itertuples(index=False, name=None)
            if pd.notna(flag)
        ]
        by_country[country] = {
            "expected": len(group),
            "observed": int(group[value_column].notna().sum()),
            "missing_periods": missing,
            "flagged": flagged,
        }
    return {
        "expected": len(frame),
        "observed": int(frame[value_column].notna().sum()),
        "missing": int(frame[value_column].isna().sum()),
        "flags": dict(sorted(flags.items())),
        "countries": by_country,
    }


def _lagged_complete_count(panel: pd.DataFrame, targets: pd.DataFrame, lag: int) -> int:
    """Count structural alignment only; publication availability is not verified."""
    keys = panel[["country", "period", "house_price_index", "gdp_growth"]].copy()
    keys["period"] = keys["period"].map(
        lambda value: str(pd.Period(value, freq="Q") + lag).replace("Q", "-Q")
    )
    data = targets.merge(keys, on=["country", "period"], how="left", validate="one_to_one")
    return int(
        data[["target_rent_growth_4q", "house_price_index", "gdp_growth"]].notna().all(axis=1).sum()
    )


def build_from_snapshot(snapshot: Path, data_dir: Path, inventory: Path) -> dict:
    """Validate, process and write a pilot from exactly one immutable extraction."""
    validate_inventory(inventory)
    source_data, source_meta = {}, {}
    for spec in SOURCES:
        source_data[spec.name], source_meta[spec.name] = load_snapshot(snapshot, spec)
    rent_monthly, rent_quarterly = process_rents(source_data["rent"], SOURCES[0])
    house = process_quarterly(source_data["house_price"], SOURCES[1], "house_price_index")
    gdp = process_quarterly(source_data["gdp"], SOURCES[2], "gdp_growth")
    panel = build_panel(rent_quarterly, house, gdp)
    targets = make_forward_rent_target(panel)
    summaries = {
        "rent_monthly": _source_summary(rent_monthly, "value", "flag"),
        "house_price": _source_summary(house, "house_price_index", "house_price_index_flag"),
        "gdp": _source_summary(gdp, "gdp_growth", "gdp_growth_flag"),
    }
    incomplete = any(summary["missing"] for summary in summaries.values())
    if incomplete:
        LOGGER.warning("Source observations are incomplete; missing values remain null")
    versions = {
        name: version(name) for name in ("numpy", "pandas", "pyarrow", "PyYAML", "requests")
    }
    common_metadata = {
        "snapshot": str(snapshot.resolve()),
        "built_at_utc": datetime.now(UTC).isoformat(),
        "python_version": platform.python_version(),
        "package_versions": versions,
        "inventory_sha256": _sha256(inventory),
        "sources": source_meta,
        "status": "incomplete" if incomplete else "complete",
    }
    processed = data_dir / "processed"
    analytical = data_dir / "analytical"
    output = data_dir / "outputs"
    for directory in (processed, analytical, output):
        directory.mkdir(parents=True, exist_ok=True)
    files = {
        processed / "rent_monthly.parquet": rent_monthly,
        processed / "rent_quarterly.parquet": rent_quarterly,
        processed / "house_price_quarterly.parquet": house,
        processed / "gdp_growth_quarterly.parquet": gdp,
        analytical / "pilot_dataset.parquet": panel,
        analytical / "candidate_targets.parquet": targets,
    }
    artifacts = {}
    for path, frame in files.items():
        frame.to_parquet(path, index=False, engine="pyarrow")
        artifacts[str(path.relative_to(data_dir))] = {"sha256": _sha256(path), "rows": len(frame)}
        _save_json(
            path.with_suffix(".metadata.json"),
            {**common_metadata, "artifact": artifacts[str(path.relative_to(data_dir))]},
        )
    report = {
        **common_metadata,
        "countries": list(COUNTRIES),
        "source_coverage": summaries,
        "panel": {
            "rows": len(panel),
            "unique_country_quarter_keys": len(panel.drop_duplicates(["country", "period"])),
            "missing": {
                c: int(panel[c].isna().sum())
                for c in ("rent_index", "house_price_index", "gdp_growth")
            },
        },
        "targets": {
            "complete": int(targets.target_rent_growth_4q.notna().sum()),
            "missing": int(targets.target_rent_growth_4q.isna().sum()),
            "complete_with_hpi_and_gdp_1q_lag": _lagged_complete_count(panel, targets, 1),
            "complete_with_hpi_and_gdp_2q_lag": _lagged_complete_count(panel, targets, 2),
            "lag_counts_are_not_proof_of_release_availability": True,
        },
        "artifacts": artifacts,
    }
    _save_json(output / "extraction_build_report.json", report)
    LOGGER.info("Built %d country-quarter rows, status %s", len(panel), report["status"])
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--download", action="store_true", help="Create a new source snapshot")
    group.add_argument("--snapshot", type=Path, help="Rebuild offline from a source snapshot")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--inventory", type=Path, default=Path("configs/sources.yaml"))
    args = parser.parse_args()
    configure_logging(Settings.from_env())
    try:
        validate_inventory(args.inventory)
        snapshot = download_all(args.data_dir / "raw") if args.download else args.snapshot
        report = build_from_snapshot(snapshot, args.data_dir, args.inventory)
    except (SourceDownloadError, DataValidationError, ValueError, OSError) as exc:
        LOGGER.error("Build failed: %s", exc)
        return 1
    print(
        json.dumps(
            {
                "snapshot": str(snapshot),
                "status": report["status"],
                "panel": report["panel"],
                "targets": report["targets"],
            },
            indent=2,
        )
    )
    return 2 if report["status"] == "incomplete" else 0


if __name__ == "__main__":
    raise SystemExit(main())
