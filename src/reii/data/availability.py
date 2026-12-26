"""Build the Phase 3.3 source-observation availability ledger.

Dates in this ledger are delay assumptions, not reconstructed historical release
timestamps. The latest-revised values come from the frozen Phase 2 extraction.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

COUNTRIES = ("AT", "CZ", "DE", "HU", "PL")
SPECS = {
    "HICP actual rents": {
        "dataset": "prc_hicp_minr",
        "selector": "I25 / CP0411; monthly",
        "base_delay_days": 30,
        "sensitivity_delay_days": 45,
        "source_key": "rent",
    },
    "HPI": {
        "dataset": "prc_hpi_q",
        "selector": "I25_Q / TOTAL; quarterly",
        "base_delay_days": 110,
        "sensitivity_delay_days": 120,
        "source_key": "house_price",
    },
    "GDP": {
        "dataset": "namq_10_gdp",
        "selector": "B1GQ / CLV_PCH_SM / SCA; quarterly",
        "base_delay_days": 110,
        "sensitivity_delay_days": 120,
        "source_key": "gdp",
    },
}


def _period_end(period: str, frequency: str) -> pd.Timestamp:
    p = pd.Period(period, freq=frequency)
    return p.end_time.normalize()


def _date(value: pd.Timestamp) -> str:
    return value.date().isoformat()


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_ledger(data_dir: Path) -> tuple[pd.DataFrame, dict]:
    analytical = data_dir / "analytical"
    processed = data_dir / "processed"
    panel_path = analytical / "pilot_dataset.parquet"
    targets_path = analytical / "candidate_targets.parquet"
    monthly_path = processed / "rent_monthly.parquet"
    inputs = {
        "pilot_dataset": json.loads(panel_path.with_suffix(".metadata.json").read_text()),
        "candidate_targets": json.loads(targets_path.with_suffix(".metadata.json").read_text()),
    }
    panel = pd.read_parquet(panel_path)
    targets = pd.read_parquet(targets_path)
    monthly = pd.read_parquet(monthly_path)
    if set(panel.country) != set(COUNTRIES) or len(panel) != 330:
        raise ValueError("Unexpected pilot panel scope or row count")
    if len(monthly) != 990 or monthly.duplicated(["country", "period"]).any():
        raise ValueError("Unexpected monthly rent grid")

    records: list[dict] = []

    def add_record(country: str, period: str, frequency: str, value, flag, source: str,
                   source_updated: str, extracted_at: str, source_hash: str) -> None:
        spec = SPECS[source]
        end = _period_end(period, frequency)
        present = not pd.isna(value)
        base = end + pd.Timedelta(f"{spec['base_delay_days']}D")
        sensitivity = end + pd.Timedelta(f"{spec['sensitivity_delay_days']}D")
        records.append({
            "country": country,
            "indicator": source,
            "source_dataset": spec["dataset"],
            "selector": spec["selector"],
            "reference_period": period,
            "frequency": frequency,
            "value": None if pd.isna(value) else float(value),
            "status_flag": None if pd.isna(flag) or flag == "" else str(flag),
            "publication_date_verified": None,
            "evidence_type": "assumed_availability" if present else "unavailable_unverified",
            "evidence_url": None,
            "evidence_note": "No exact country-period public release date was present in the frozen extraction or audited archive evidence.",
            "availability_rule": f"reference-period end + {spec['base_delay_days']} calendar days" if present else "value missing in frozen extraction",
            "assumed_available_date": _date(base) if present else None,
            "sensitivity_rule": f"reference-period end + {spec['sensitivity_delay_days']} calendar days",
            "sensitivity_available_date": _date(sensitivity) if present else None,
            "eligible_at_reference_plus45_base": bool(present and base <= end + pd.Timedelta("45D")),
            "eligible_at_reference_plus110_base": bool(present and base <= end + pd.Timedelta("110D")),
            "eligible_at_reference_plus45_sensitivity": bool(present and sensitivity <= end + pd.Timedelta("45D")),
            "eligible_at_reference_plus110_sensitivity": bool(present and sensitivity <= end + pd.Timedelta("110D")),
            "extracted_at_utc": extracted_at,
            "source_dataset_updated": source_updated,
            "source_sha256": source_hash,
            "value_vintage": "latest_revised_frozen_extraction",
            "classification_note": (
                "ECOICOP v2 historical back-series; pre-2026 classification was not historically available as v2."
                if source == "HICP actual rents" else None
            ),
        })

    rent_meta = inputs["pilot_dataset"]["sources"]["rent"]
    for row in monthly.itertuples(index=False):
        add_record(row.country, row.period, "M", row.value, row.flag,
                   "HICP actual rents", rent_meta["source_updated"], rent_meta["extracted_at_utc"], rent_meta["sha256"])

    for source, value_col, flag_col in (
        ("HPI", "house_price_index", "house_price_index_flag"),
        ("GDP", "gdp_growth", "gdp_growth_flag"),
    ):
        meta = inputs["pilot_dataset"]["sources"][SPECS[source]["source_key"]]
        for row in panel[["country", "period", value_col, flag_col]].itertuples(index=False, name=None):
            add_record(row[0], row[1], "Q", row[2], row[3], source,
                       meta["source_updated"], meta["extracted_at_utc"], meta["sha256"])

    ledger = pd.DataFrame.from_records(records).sort_values(
        ["indicator", "country", "reference_period"], kind="stable"
    ).reset_index(drop=True)
    meta = {
        "artifact": "availability_ledger.parquet",
        "rows": len(ledger),
        "built_from": {
            "pilot_dataset_sha256": inputs["pilot_dataset"]["artifact"]["sha256"],
            "candidate_targets_sha256": inputs["candidate_targets"]["artifact"]["sha256"],
            "rent_monthly_sha256": _sha(monthly_path),
        },
        "extraction_built_at_utc": inputs["pilot_dataset"]["built_at_utc"],
        "publication_dates_verified": 0,
        "records_by_indicator": ledger.groupby("indicator").size().to_dict(),
        "interpretation": "Availability dates are explicit delay assumptions; values are latest revised and are not historical first releases.",
    }
    return ledger, meta


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    args = parser.parse_args()
    ledger, meta = build_ledger(args.data_dir)
    output = args.data_dir / "analytical" / "availability_ledger.parquet"
    ledger.to_parquet(output, index=False, engine="pyarrow")
    meta["artifact_sha256"] = _sha(output)
    output.with_suffix(".metadata.json").write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n")
    print(json.dumps(meta, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
