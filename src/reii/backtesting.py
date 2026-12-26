"""Delay-adjusted pseudo-real-time feature and split infrastructure.

This module generates auditable samples and split assignments only. It does not
fit models, create predictions, or calculate forecast metrics.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from reii.data.catalog import COUNTRIES

TIMEZONE = ZoneInfo("Europe/Brussels")
POLICIES = {"plus45": 45, "plus110": 110}
SOURCE_FOR_INDICATOR = {
    "HICP actual rents": "prc_hicp_minr",
    "HPI": "prc_hpi_q",
    "GDP": "namq_10_gdp",
}
EXPECTED_SPECS = {
    "prc_hicp_minr": ("I25 / CP0411; monthly", "M"),
    "prc_hpi_q": ("I25_Q / TOTAL; quarterly", "Q"),
    "namq_10_gdp": ("B1GQ / CLV_PCH_SM / SCA; quarterly", "Q"),
}


class BacktestingDataError(ValueError):
    """An analytical input or its metadata violates an approved invariant."""


@dataclass(frozen=True)
class AvailabilityScenario:
    """Select each source delay independently and date-only boundary treatment."""

    hicp_delay_days: int = 30
    hpi_delay_days: int = 110
    gdp_delay_days: int = 110
    strict_date_only: bool = False

    def __post_init__(self) -> None:
        if self.hicp_delay_days not in (30, 45):
            raise ValueError("HICP monthly delay must be 30 or 45 days")
        if self.hpi_delay_days not in (110, 120):
            raise ValueError("HPI quarterly delay must be 110 or 120 days")
        if self.gdp_delay_days not in (110, 120):
            raise ValueError("GDP quarterly delay must be 110 or 120 days")


@dataclass(frozen=True)
class BacktestingInputs:
    """Validated or synthetic frames needed by the temporal infrastructure."""

    panel: pd.DataFrame
    targets: pd.DataFrame
    monthly_rents: pd.DataFrame
    ledger: pd.DataFrame
    panel_metadata: dict[str, Any] | None = None
    target_metadata: dict[str, Any] | None = None
    ledger_metadata: dict[str, Any] | None = None
    monthly_metadata: dict[str, Any] | None = None


@dataclass(frozen=True)
class QuarterlyRent:
    """A quarterly mean plus the dates and months supporting its availability."""

    country: str
    period: str
    value: float | None
    available_at: datetime | None
    month_periods: tuple[str, ...]
    available: bool
    provisional: bool


def cutoff_timestamp(period: str, offset_days: int) -> datetime:
    """Return quarter-end plus calendar days at 23:59:59 Europe/Brussels."""
    if offset_days not in POLICIES.values():
        raise ValueError(f"Unsupported forecast cutoff offset: {offset_days}")
    quarter = pd.Period(period, freq="Q")
    quarter_end = quarter.end_time.date()
    cutoff_date = quarter_end + timedelta(days=offset_days)
    return datetime.combine(cutoff_date, time(23, 59, 59), tzinfo=TIMEZONE)


def _quarter_ordinal(period: str) -> int:
    return int(pd.Period(period, freq="Q").ordinal)


def _quarter_string(ordinal: int) -> str:
    base = pd.Period("1970Q1", freq="Q")
    value = base + (ordinal - base.ordinal)
    return f"{value.year}-Q{value.quarter}"


def _month_periods(quarter: str) -> tuple[str, str, str]:
    start = pd.Period(quarter, freq="Q").asfreq("M", how="start")
    return tuple(str(start + i) for i in range(3))  # type: ignore[return-value]


def _is_missing(value: Any) -> bool:
    return value is None or pd.isna(value) or value == ""


def _parse_ledger_date(value: Any, strict_date_only: bool) -> datetime | None:
    """Normalize date-only types identically while preserving explicit timestamps."""
    if _is_missing(value):
        return None
    date_only = False
    if isinstance(value, str):
        date_only = "T" not in value and " " not in value
    elif isinstance(value, pd.Period):
        date_only = value.freqstr.upper().startswith("D")
    elif isinstance(value, np.datetime64):
        date_only = np.datetime_data(value.dtype)[0] in {"Y", "M", "W", "D"}
    elif isinstance(value, pd.Timestamp):
        # Timestamp has no retained lexical precision; a naive midnight value is
        # treated as the pandas representation of a date. Explicit strings,
        # Python datetimes, and timezone-aware timestamps retain their timestamp.
        date_only = value.tzinfo is None and value == value.normalize()
    elif isinstance(value, datetime):
        date_only = False
    elif isinstance(value, date):
        date_only = True

    if date_only:
        parsed_date = (
            value.to_timestamp().date()
            if isinstance(value, pd.Period)
            else pd.Timestamp(value).date()
        )
        if strict_date_only:
            return datetime.combine(parsed_date + timedelta(days=1), time.min, tzinfo=TIMEZONE)
        return datetime.combine(parsed_date, time(23, 59, 59), tzinfo=TIMEZONE)

    parsed = pd.Timestamp(value).to_pydatetime()
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=TIMEZONE)
    else:
        parsed = parsed.astimezone(TIMEZONE)
    return parsed


def _ledger_available_at(
    record: pd.Series | dict[str, Any], scenario: AvailabilityScenario
) -> datetime | None:
    """Use a verified date when present, otherwise the selected ledger assumption."""
    verified = record.get("publication_date_verified")
    if not _is_missing(verified):
        return _parse_ledger_date(verified, scenario.strict_date_only)
    dataset = record.get("source_dataset")
    delay = {
        "prc_hicp_minr": scenario.hicp_delay_days,
        "prc_hpi_q": scenario.hpi_delay_days,
        "namq_10_gdp": scenario.gdp_delay_days,
    }.get(dataset)
    if delay is None:
        return None
    base_delay = 30 if dataset == "prc_hicp_minr" else 110
    column = "assumed_available_date" if delay == base_delay else "sensitivity_available_date"
    return _parse_ledger_date(record.get(column), scenario.strict_date_only)


def validate_input_frames(inputs: BacktestingInputs, strict_scope: bool = True) -> None:
    """Fail closed on schemas, keys, scope, coverage, selectors, and provenance."""
    panel_required = {
        "country",
        "period",
        "rent_index",
        "rent_months_available",
        "rent_flags",
        "house_price_index",
        "house_price_index_flag",
        "gdp_growth",
        "gdp_growth_flag",
    }
    target_required = {"country", "period", "target_rent_growth_4q"}
    monthly_required = {
        "country",
        "period",
        "value",
        "flag",
        "quarter",
        "source_dataset",
        "unit",
        "frequency",
    }
    ledger_required = {
        "country",
        "indicator",
        "source_dataset",
        "selector",
        "reference_period",
        "frequency",
        "value",
        "status_flag",
        "publication_date_verified",
        "evidence_type",
        "availability_rule",
        "assumed_available_date",
        "sensitivity_available_date",
        "eligible_at_reference_plus45_base",
        "eligible_at_reference_plus110_base",
        "eligible_at_reference_plus45_sensitivity",
        "eligible_at_reference_plus110_sensitivity",
        "source_sha256",
    }
    for label, frame, required in (
        ("panel", inputs.panel, panel_required),
        ("targets", inputs.targets, target_required),
        ("monthly rents", inputs.monthly_rents, monthly_required),
        ("availability ledger", inputs.ledger, ledger_required),
    ):
        missing = required - set(frame.columns)
        if missing:
            raise BacktestingDataError(f"{label} is missing required columns: {sorted(missing)}")
    exact_schemas = {
        "panel": panel_required,
        "targets": target_required,
        "monthly rents": monthly_required,
        "availability ledger": {
            "country",
            "indicator",
            "source_dataset",
            "selector",
            "reference_period",
            "frequency",
            "value",
            "status_flag",
            "publication_date_verified",
            "evidence_type",
            "evidence_url",
            "evidence_note",
            "availability_rule",
            "assumed_available_date",
            "sensitivity_rule",
            "sensitivity_available_date",
            "eligible_at_reference_plus45_base",
            "eligible_at_reference_plus110_base",
            "eligible_at_reference_plus45_sensitivity",
            "eligible_at_reference_plus110_sensitivity",
            "extracted_at_utc",
            "source_dataset_updated",
            "source_sha256",
            "value_vintage",
            "classification_note",
        },
    }
    if strict_scope:
        for label, frame, expected_columns in (
            ("panel", inputs.panel, exact_schemas["panel"]),
            ("targets", inputs.targets, exact_schemas["targets"]),
            ("monthly rents", inputs.monthly_rents, exact_schemas["monthly rents"]),
            ("availability ledger", inputs.ledger, exact_schemas["availability ledger"]),
        ):
            if set(frame.columns) != expected_columns:
                raise BacktestingDataError(f"Unexpected {label} schema: {sorted(frame.columns)}")
    if inputs.panel.duplicated(["country", "period"]).any():
        raise BacktestingDataError("Duplicate panel country-period keys")
    if inputs.targets.duplicated(["country", "period"]).any():
        raise BacktestingDataError("Duplicate target country-period keys")
    if inputs.monthly_rents.duplicated(["country", "period"]).any():
        raise BacktestingDataError("Duplicate monthly rent country-period keys")
    ledger_key = ["indicator", "country", "reference_period"]
    if inputs.ledger.duplicated(ledger_key).any():
        raise BacktestingDataError("Duplicate availability ledger indicator-country-period keys")

    if strict_scope:
        quarters = [f"{p.year}-Q{p.quarter}" for p in pd.period_range("2010Q1", "2026Q2", freq="Q")]
        months = [str(p) for p in pd.period_range("2010-01", "2026-06", freq="M")]
        expected_panel = {(country, period) for country in COUNTRIES for period in quarters}
        expected_monthly = {(country, period) for country in COUNTRIES for period in months}
        if set(inputs.panel.country) != set(COUNTRIES):
            raise BacktestingDataError(
                "Panel country scope differs from approved five-country scope"
            )
        if set(map(tuple, inputs.panel[["country", "period"]].to_numpy())) != expected_panel:
            raise BacktestingDataError("Panel does not match the approved 2010-Q1–2026-Q2 grid")
        if set(map(tuple, inputs.targets[["country", "period"]].to_numpy())) != expected_panel:
            raise BacktestingDataError("Target keys do not match panel keys")
        if (
            set(map(tuple, inputs.monthly_rents[["country", "period"]].to_numpy()))
            != expected_monthly
        ):
            raise BacktestingDataError(
                "Monthly rent data do not match the approved 2010-01–2026-06 grid"
            )
        expected_ledger_keys = {
            "prc_hicp_minr": {(country, period) for country in COUNTRIES for period in months},
            "prc_hpi_q": expected_panel,
            "namq_10_gdp": expected_panel,
        }
        for dataset, expected_keys in expected_ledger_keys.items():
            source_rows = inputs.ledger[inputs.ledger.source_dataset == dataset]
            keys = set(map(tuple, source_rows[["country", "reference_period"]].to_numpy()))
            if keys != expected_keys:
                raise BacktestingDataError(
                    f"Ledger keys do not match the approved grid for {dataset}"
                )
    if not set(inputs.ledger["country"]).issubset(COUNTRIES):
        raise BacktestingDataError("Ledger contains an unapproved country code")

    for dataset, (selector, frequency) in EXPECTED_SPECS.items():
        subset = inputs.ledger[inputs.ledger.source_dataset == dataset]
        if (
            subset.empty
            or set(subset.selector) != {selector}
            or set(subset.frequency) != {frequency}
        ):
            raise BacktestingDataError(f"Ledger definition differs for selected source {dataset}")
    expected_indicator_dataset = {
        "HICP actual rents": "prc_hicp_minr",
        "HPI": "prc_hpi_q",
        "GDP": "namq_10_gdp",
    }
    for indicator, dataset in expected_indicator_dataset.items():
        if set(inputs.ledger.loc[inputs.ledger.indicator == indicator, "source_dataset"]) != {
            dataset
        }:
            raise BacktestingDataError(f"Ledger indicator {indicator} maps to an unexpected source")
    allowed_evidence = {"assumed_availability", "unavailable_unverified", "dated_evidence"}
    if not set(inputs.ledger.evidence_type).issubset(allowed_evidence):
        raise BacktestingDataError("Ledger contains an unknown evidence type")

    if inputs.panel_metadata:
        source_meta = inputs.panel_metadata.get("sources", {})
        source_expectations = {
            "rent": ("prc_hicp_minr", {"freq": "M", "unit": "I25", "coicop18": "CP0411"}),
            "house_price": ("prc_hpi_q", {"freq": "Q", "unit": "I25_Q", "purchase": "TOTAL"}),
            "gdp": (
                "namq_10_gdp",
                {"freq": "Q", "unit": "CLV_PCH_SM", "na_item": "B1GQ", "s_adj": "SCA"},
            ),
        }
        for key, (dataset, parameters) in source_expectations.items():
            metadata = source_meta.get(key, {})
            actual_parameters = metadata.get("parameters", {})
            if (
                metadata.get("dataset_id") != dataset
                or any(actual_parameters.get(k) != v for k, v in parameters.items())
                or set(actual_parameters.get("geo", [])) != set(COUNTRIES)
            ):
                raise BacktestingDataError(
                    f"Phase 2 extraction metadata does not match approved selector for {key}"
                )

    monthly_copy = inputs.monthly_rents.copy()
    monthly_copy["period"] = monthly_copy["period"].map(
        lambda value: f"{pd.Period(value, freq='M').year}-Q{pd.Period(value, freq='M').quarter}"
    )
    if not monthly_copy.quarter.eq(monthly_copy.period).all():
        raise BacktestingDataError("Monthly rent quarter labels do not match their month periods")
    if (
        not inputs.monthly_rents.source_dataset.eq("prc_hicp_minr").all()
        or not inputs.monthly_rents.unit.eq("I25").all()
        or not inputs.monthly_rents.frequency.eq("M").all()
    ):
        raise BacktestingDataError(
            "Processed monthly rents do not match the approved HICP selector"
        )
    means = monthly_copy.groupby(["country", "period"], sort=True).value.mean().rename("rent_mean")
    counts = monthly_copy.groupby(["country", "period"]).value.count().rename("rent_count")
    check = (
        inputs.panel.set_index(["country", "period"])[["rent_index", "rent_months_available"]]
        .join(means)
        .join(counts)
    )
    complete = check.rent_count.eq(3)
    if not check.rent_months_available.eq(check.rent_count).all():
        raise BacktestingDataError(
            "Panel rent month counts disagree with non-missing monthly values"
        )
    if not np.allclose(
        check.loc[complete, "rent_index"], check.loc[complete, "rent_mean"], rtol=0, atol=1e-10
    ):
        raise BacktestingDataError(
            "Panel quarterly rent values differ from three-month arithmetic means"
        )
    if not check.loc[complete, "rent_months_available"].eq(3).all():
        raise BacktestingDataError("Panel rent month counts disagree with monthly source rows")
    if check.loc[~complete, "rent_index"].notna().any():
        raise BacktestingDataError(
            "Panel contains a quarterly rent value with fewer than three monthly values"
        )
    for label, series, positive in (
        ("monthly rent", inputs.monthly_rents.value, True),
        ("quarterly HPI", inputs.panel.house_price_index, True),
        ("GDP growth", inputs.panel.gdp_growth, False),
    ):
        observed = series.dropna()
        if not np.isfinite(observed).all() or (positive and (observed <= 0).any()):
            raise BacktestingDataError(f"Invalid non-missing values in {label}")
    rent_lookup = inputs.panel.set_index(["country", "period"]).rent_index
    target_check = inputs.targets.copy()
    endpoint = target_check.period.map(lambda period: _quarter_string(_quarter_ordinal(period) + 4))
    target_check["endpoint_rent"] = [
        rent_lookup.get((country, period), np.nan)
        for country, period in zip(target_check.country, endpoint, strict=True)
    ]
    target_check["origin_rent"] = [
        rent_lookup.get((country, period), np.nan)
        for country, period in zip(target_check.country, target_check.period, strict=True)
    ]
    endpoint_valid = (
        target_check.endpoint_rent.notna()
        & np.isfinite(target_check.endpoint_rent)
        & target_check.endpoint_rent.gt(0)
    )
    origin_valid = (
        target_check.origin_rent.notna()
        & np.isfinite(target_check.origin_rent)
        & target_check.origin_rent.gt(0)
    )
    valid_endpoints = endpoint_valid & origin_valid
    target_present = target_check.target_rent_growth_4q.notna()
    if (target_present & ~valid_endpoints).any():
        raise BacktestingDataError(
            "Target is present despite an unavailable or invalid rent endpoint"
        )
    if (valid_endpoints & ~target_present).any():
        raise BacktestingDataError("Unexpected missing target despite both valid rent endpoints")
    if (
        target_present.any()
        and not np.isfinite(target_check.loc[target_present, "target_rent_growth_4q"]).all()
    ):
        raise BacktestingDataError("Target contains a non-finite value")
    expected_target = 100.0 * (
        np.log(target_check.endpoint_rent) - np.log(target_check.origin_rent)
    )
    observed_mask = target_present
    if not np.allclose(
        target_check.loc[observed_mask, "target_rent_growth_4q"],
        expected_target.loc[observed_mask],
        rtol=0,
        atol=1e-10,
    ):
        raise BacktestingDataError(
            "Candidate targets differ from the approved four-quarter rent-growth formula"
        )

    value_sources = (
        ("prc_hicp_minr", inputs.monthly_rents, "value"),
        ("prc_hpi_q", inputs.panel, "house_price_index"),
        ("namq_10_gdp", inputs.panel, "gdp_growth"),
    )
    for dataset, frame, value_column in value_sources:
        source_keys = "period" if "period" in frame.columns else "reference_period"
        expected_values = frame.set_index(["country", source_keys])[value_column]
        ledger_values = inputs.ledger.loc[inputs.ledger.source_dataset == dataset].set_index(
            ["country", "reference_period"]
        )["value"]
        aligned = (
            expected_values.rename_axis(index={source_keys: "reference_period"})
            .sort_index()
            .compare(ledger_values.sort_index())
        )
        if not aligned.empty:
            raise BacktestingDataError(
                f"Availability ledger values differ from selected source values for {dataset}"
            )
        flag_column = {
            "prc_hicp_minr": "flag",
            "prc_hpi_q": "house_price_index_flag",
            "namq_10_gdp": "gdp_growth_flag",
        }[dataset]
        expected_flags = frame.set_index(["country", source_keys])[flag_column]
        expected_flags.index = expected_flags.index.set_names(["country", "reference_period"])
        ledger_flags = (
            inputs.ledger.loc[inputs.ledger.source_dataset == dataset]
            .set_index(["country", "reference_period"])
            .status_flag
        )
        if not expected_flags.fillna("").sort_index().equals(ledger_flags.fillna("").sort_index()):
            raise BacktestingDataError(
                f"Availability ledger flags differ from selected source flags for {dataset}"
            )

    if (
        inputs.panel_metadata
        and inputs.target_metadata
        and inputs.ledger_metadata
        and inputs.monthly_metadata
    ):
        expected_hashes = {
            "pilot_dataset_sha256": inputs.panel_metadata.get("artifact", {}).get("sha256"),
            "candidate_targets_sha256": inputs.target_metadata.get("artifact", {}).get("sha256"),
            "rent_monthly_sha256": inputs.monthly_metadata.get("artifact", {}).get("sha256"),
        }
        recorded = inputs.ledger_metadata.get("built_from", {})
        if expected_hashes != recorded:
            raise BacktestingDataError(
                "Availability ledger provenance hashes do not match analytical inputs"
            )
        frames = {
            "panel": inputs.panel,
            "target": inputs.targets,
            "ledger": inputs.ledger,
            "monthly rents": inputs.monthly_rents,
        }
        for label, meta in (
            ("panel", inputs.panel_metadata),
            ("target", inputs.target_metadata),
            ("ledger", inputs.ledger_metadata),
            ("monthly rents", inputs.monthly_metadata),
        ):
            artifact_meta = meta.get("artifact")
            recorded_rows = (
                artifact_meta.get("rows", -1)
                if isinstance(artifact_meta, dict)
                else meta.get("rows", -1)
            )
            if int(recorded_rows) != len(frames[label]):
                raise BacktestingDataError(f"{label} metadata row count does not match data")


def load_backtesting_inputs(data_dir: Path = Path("data")) -> BacktestingInputs:
    """Load Phase 2/3.3 files, require metadata, and validate their linkages."""
    paths = {
        "panel": data_dir / "analytical" / "pilot_dataset.parquet",
        "targets": data_dir / "analytical" / "candidate_targets.parquet",
        "monthly_rents": data_dir / "processed" / "rent_monthly.parquet",
        "ledger": data_dir / "analytical" / "availability_ledger.parquet",
    }
    missing = [str(path) for path in paths.values() if not path.is_file()]
    if missing:
        raise BacktestingDataError(f"Required Phase 2/3.3 data files are absent: {missing}")
    metas: dict[str, dict[str, Any]] = {}
    for name, path in paths.items():
        meta_path = path.with_suffix(".metadata.json")
        if not meta_path.is_file():
            raise BacktestingDataError(f"Required metadata file is absent: {meta_path}")
        metas[name] = json.loads(meta_path.read_text(encoding="utf-8"))
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        artifact_meta = metas[name].get("artifact")
        expected = (
            artifact_meta.get("sha256") if isinstance(artifact_meta, dict) else None
        ) or metas[name].get("artifact_sha256")
        if expected and digest != expected:
            raise BacktestingDataError(f"Artifact hash does not match metadata for {path}")
    inputs = BacktestingInputs(
        panel=pd.read_parquet(paths["panel"]),
        targets=pd.read_parquet(paths["targets"]),
        monthly_rents=pd.read_parquet(paths["monthly_rents"]),
        ledger=pd.read_parquet(paths["ledger"]),
        panel_metadata=metas["panel"],
        target_metadata=metas["targets"],
        ledger_metadata=metas["ledger"],
        monthly_metadata=metas["monthly_rents"],
    )
    validate_input_frames(inputs)
    return inputs


class AvailabilityResolver:
    """Resolve selected source observations and rent-quarter availability."""

    def __init__(self, inputs: BacktestingInputs, scenario: AvailabilityScenario | None = None):
        self.inputs = inputs
        self.scenario = scenario or AvailabilityScenario()
        self._ledger = {
            (row.source_dataset, row.country, row.reference_period): pd.Series(row._asdict())
            for row in inputs.ledger.itertuples(index=False)
        }
        self._monthly = {
            (row.country, row.period): row for row in inputs.monthly_rents.itertuples(index=False)
        }
        self._panel = {
            (row.country, row.period): row for row in inputs.panel.itertuples(index=False)
        }

    def observation(
        self, source_dataset: str, country: str, period: str
    ) -> tuple[float | None, datetime | None, str | None]:
        """Return value, availability timestamp and current source flag."""
        record = self._ledger.get((source_dataset, country, period))
        if record is None or _is_missing(record.get("value")):
            return None, None, None
        timestamp = _ledger_available_at(record, self.scenario)
        if timestamp is None:
            return None, None, None
        flag = record.get("status_flag")
        return float(record["value"]), timestamp, None if _is_missing(flag) else str(flag)

    def quarterly_rent(
        self, country: str, period: str, cutoff: datetime | None = None
    ) -> QuarterlyRent:
        """Require all three monthly observations and return their arithmetic mean."""
        months = _month_periods(period)
        values: list[float] = []
        dates: list[datetime] = []
        flags: list[str] = []
        for month in months:
            value, available_at, flag = self.observation("prc_hicp_minr", country, month)
            if value is None or available_at is None:
                return QuarterlyRent(country, period, None, None, months, False, bool(flags))
            values.append(value)
            dates.append(available_at)
            if flag:
                flags.append(flag)
        available_at = max(dates)
        available = cutoff is None or available_at <= cutoff
        return QuarterlyRent(
            country, period, float(np.mean(values)), available_at, months, available, "p" in flags
        )

    def label_maturity(self, country: str, origin_period: str) -> datetime | None:
        """Return max availability across all six months in target endpoints."""
        endpoint = _quarter_string(_quarter_ordinal(origin_period) + 4)
        first = self.quarterly_rent(country, origin_period)
        last = self.quarterly_rent(country, endpoint)
        if (
            first.value is None
            or last.value is None
            or first.available_at is None
            or last.available_at is None
        ):
            return None
        return max(first.available_at, last.available_at)

    def label_is_mature(self, country: str, origin_period: str, test_cutoff: datetime) -> bool:
        """Check both quarterly rent endpoints are mature by the test cutoff."""
        maturity = self.label_maturity(country, origin_period)
        return maturity is not None and maturity <= test_cutoff

    def latest_eligible_quarter(
        self,
        source_dataset: str,
        country: str,
        origin_period: str,
        cutoff: datetime,
        growth: bool = False,
    ) -> tuple[str | None, float | None, float | None, str | None, str | None]:
        """Select latest eligible quarterly source; for HPI require its four-quarter base."""
        origin = _quarter_ordinal(origin_period)
        minimum = min(
            (_quarter_ordinal(p) for p in self.inputs.panel.period.unique()), default=origin
        )
        for ordinal in range(origin, minimum - 1, -1):
            period = _quarter_string(ordinal)
            value, available_at, flag = self.observation(source_dataset, country, period)
            if value is None or available_at is None or available_at > cutoff:
                continue
            if not growth:
                return period, value, None, flag, None
            base_period = _quarter_string(ordinal - 4)
            base, base_at, base_flag = self.observation(source_dataset, country, base_period)
            if base is None or base_at is None or base_at > cutoff or base <= 0 or value <= 0:
                return None, None, None, None, None
            return period, 100.0 * math.log(value / base), base, flag, base_flag
        return None, None, None, None, None


def build_feature_frame(
    inputs: BacktestingInputs,
    cutoff_days: int,
    scenario: AvailabilityScenario | None = None,
) -> pd.DataFrame:
    """Build deterministic as-of feature rows with endpoint provenance and flags."""
    if cutoff_days not in POLICIES.values():
        raise ValueError(f"Unsupported cutoff offset: {cutoff_days}")
    resolver = AvailabilityResolver(inputs, scenario)
    targets = inputs.targets.sort_values(["period", "country"], kind="stable")
    rows: list[dict[str, Any]] = []
    for target in targets.itertuples(index=False):
        country, period = target.country, target.period
        cutoff = cutoff_timestamp(period, cutoff_days)
        q = _quarter_ordinal(period)
        rent_now = resolver.quarterly_rent(country, period, cutoff)
        rent_lag_period = _quarter_string(q - 4)
        rent_lag = resolver.quarterly_rent(country, rent_lag_period, cutoff)
        rent_value = None
        if rent_now.available and rent_lag.available and rent_now.value and rent_lag.value:
            rent_value = 100.0 * math.log(rent_now.value / rent_lag.value)

        hpi_period, hpi_growth, _, hpi_flag_now, hpi_flag_lag = resolver.latest_eligible_quarter(
            "prc_hpi_q", country, period, cutoff, growth=True
        )
        hpi_lag_period = _quarter_string(_quarter_ordinal(hpi_period) - 4) if hpi_period else None
        gdp_period, gdp_value, _, gdp_flag, _ = resolver.latest_eligible_quarter(
            "namq_10_gdp", country, period, cutoff, growth=False
        )
        target_period = _quarter_string(q + 4)
        maturity = resolver.label_maturity(country, period)
        rent_feature_provisional = rent_now.provisional or rent_lag.provisional
        target_provisional = (
            resolver.quarterly_rent(country, period).provisional
            or resolver.quarterly_rent(country, target_period).provisional
        )
        hpi_feature_provisional = hpi_flag_now == "p" or hpi_flag_lag == "p"
        gdp_feature_provisional = gdp_flag == "p"
        values = {
            "rent_growth_4q": rent_value,
            "hpi_growth_4q": hpi_growth,
            "gdp_growth": gdp_value,
        }
        rows.append(
            {
                "country": country,
                "period": period,
                "cutoff_days": cutoff_days,
                "cutoff_at": cutoff.isoformat(),
                "target_rent_growth_4q": target.target_rent_growth_4q,
                **values,
                "rent_growth_source_dataset": "prc_hicp_minr",
                "rent_growth_source_selector": "I25 / CP0411",
                "hpi_growth_source_dataset": "prc_hpi_q",
                "hpi_growth_source_selector": "I25_Q / TOTAL",
                "gdp_source_dataset": "namq_10_gdp",
                "gdp_source_selector": "B1GQ / CLV_PCH_SM / SCA",
                "rent_denominator_available": rent_now.available,
                "rent_growth_support_period": json.dumps(
                    {
                        "quarterly": [rent_lag_period, period],
                        "monthly": [*_month_periods(rent_lag_period), *_month_periods(period)],
                    }
                ),
                "hpi_growth_support_period": json.dumps([hpi_lag_period, hpi_period])
                if hpi_period
                else None,
                "gdp_support_period": gdp_period,
                "target_support_period": json.dumps([period, target_period]),
                "target_maturity_at": maturity.isoformat() if maturity else None,
                "rent_feature_provisional": bool(rent_feature_provisional),
                "hpi_feature_provisional": bool(hpi_feature_provisional),
                "gdp_feature_provisional": bool(gdp_feature_provisional),
                "target_provisional": bool(target_provisional),
                "provisional_flag_any": bool(
                    rent_feature_provisional
                    or hpi_feature_provisional
                    or gdp_feature_provisional
                    or target_provisional
                ),
                "complete_features": all(pd.notna(values[name]) for name in values),
            }
        )
    return (
        pd.DataFrame(rows).sort_values(["period", "country"], kind="stable").reset_index(drop=True)
    )


def strict_overlap_kept(train_origin: str, test_start: str) -> bool:
    """Return whether the training target ends strictly before test start."""
    return _quarter_ordinal(train_origin) + 4 < _quarter_ordinal(test_start)


def compare_structural_origins(
    feature_frames: dict[str, pd.DataFrame],
) -> tuple[set[tuple[str, str]], set[tuple[str, str]], set[tuple[str, str]]]:
    """Return shared, +45-only and +110-only complete structural origin keys."""
    origin_sets: dict[str, set[tuple[str, str]]] = {}
    for policy in ("plus45", "plus110"):
        frame = feature_frames[policy]
        eligible = frame[frame.complete_features & frame.target_rent_growth_4q.notna()]
        origin_sets[policy] = set(map(tuple, eligible[["country", "period"]].to_numpy()))
    shared = origin_sets["plus45"] & origin_sets["plus110"]
    only45 = origin_sets["plus45"] - origin_sets["plus110"]
    only110 = origin_sets["plus110"] - origin_sets["plus45"]
    return shared, only45, only110


def paired_test_origin_keys(
    assignments: pd.DataFrame, shared_structural_keys: set[tuple[str, str]]
) -> set[tuple[str, str]]:
    """Return country-quarter keys assigned to test under both cutoff policies."""
    test_rows = assignments[
        assignments.cutoff_policy.isin(("plus45", "plus110")) & assignments.partition.eq("test")
    ]
    keys_by_policy = {
        policy: set(
            map(
                tuple,
                test_rows.loc[
                    test_rows.cutoff_policy.eq(policy), ["country", "origin_period"]
                ].to_numpy(),
            )
        )
        for policy in ("plus45", "plus110")
    }
    return keys_by_policy["plus45"] & keys_by_policy["plus110"] & shared_structural_keys


def generate_expanding_splits(
    feature_frames: dict[str, pd.DataFrame], min_training_quarters: int = 20
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Create quarter-grouped split diagnostics and assignments without fitting models."""
    summaries: list[dict[str, Any]] = []
    assignments: list[dict[str, Any]] = []
    for policy in ("plus45", "plus110"):
        frame = feature_frames[policy].copy()
        frame["qord"] = frame.period.map(_quarter_ordinal)
        periods = sorted(frame.period.unique(), key=_quarter_ordinal)
        for test_period in periods:
            test_ord = _quarter_ordinal(test_period)
            test_all = frame[frame.qord == test_ord]
            test_candidates = test_all[test_all.target_rent_growth_4q.notna()]
            test_complete = test_candidates[test_candidates.complete_features]
            prior = frame[(frame.qord < test_ord) & frame.target_rent_growth_4q.notna()]
            missing_features = prior[~prior.complete_features]
            feature_complete = prior[prior.complete_features]
            test_cutoff = cutoff_timestamp(test_period, POLICIES[policy])
            maturity = pd.to_datetime(
                feature_complete.target_maturity_at, errors="coerce", utc=True
            )
            cutoff_utc = pd.Timestamp(test_cutoff).tz_convert("UTC")
            mature_mask = maturity.notna() & maturity.le(cutoff_utc)
            immature = feature_complete[~mature_mask]
            mature = feature_complete[mature_mask].copy()
            purge_mask = (
                mature["period"]
                .map(
                    lambda origin, test_period=test_period: (
                        not strict_overlap_kept(origin, test_period)
                    )
                )
                .astype(bool)
            )
            purged = mature[purge_mask]
            train = mature[~purge_mask]
            train_quarters = int(train["period"].nunique())
            is_eligible = train_quarters >= min_training_quarters and len(test_complete) > 0
            if is_eligible:
                for row in train.itertuples(index=False):
                    assignments.append(
                        {
                            "cutoff_policy": policy,
                            "test_period": test_period,
                            "country": row.country,
                            "origin_period": row.period,
                            "partition": "train",
                        }
                    )
                for row in test_complete.itertuples(index=False):
                    assignments.append(
                        {
                            "cutoff_policy": policy,
                            "test_period": test_period,
                            "country": row.country,
                            "origin_period": row.period,
                            "partition": "test",
                        }
                    )
            summaries.append(
                {
                    "cutoff_policy": policy,
                    "test_period": test_period,
                    "cutoff_at": test_cutoff.isoformat(),
                    "eligible_split": bool(is_eligible),
                    "ineligible_reason": None
                    if is_eligible
                    else (
                        "no_complete_test_rows"
                        if test_candidates.empty or test_complete.empty
                        else "insufficient_mature_training_quarters"
                    ),
                    "candidate_test_rows": len(test_candidates),
                    "eligible_test_rows": len(test_complete) if is_eligible else 0,
                    "test_rows_missing_features": int((~test_candidates.complete_features).sum()),
                    "test_rows_missing_target": int(test_all.target_rent_growth_4q.isna().sum()),
                    "prior_training_candidates": len(prior),
                    "training_rows_missing_features": len(missing_features),
                    "immature_training_labels": len(immature),
                    "overlap_purged_rows": len(purged),
                    "training_rows_after_maturity_and_purge": len(train),
                    "distinct_training_quarters": train_quarters,
                    "minimum_training_quarters": min_training_quarters,
                    "test_provisional_rows": int(test_complete.provisional_flag_any.sum()),
                    "test_rows_clean_under_flag_rule": int(
                        (~test_complete.provisional_flag_any).sum()
                    )
                    if is_eligible
                    else 0,
                    "test_countries": ",".join(sorted(test_complete.country.unique()))
                    if is_eligible
                    else "",
                }
            )
    summary = (
        pd.DataFrame(summaries)
        .sort_values(["cutoff_policy", "test_period"], kind="stable")
        .reset_index(drop=True)
    )
    assignment_frame = pd.DataFrame(
        assignments,
        columns=["cutoff_policy", "test_period", "country", "origin_period", "partition"],
    )
    if not assignment_frame.empty:
        assignment_frame = assignment_frame.sort_values(
            ["cutoff_policy", "test_period", "partition", "origin_period", "country"], kind="stable"
        ).reset_index(drop=True)
    return summary, assignment_frame


def _feature_missing_counts(frame: pd.DataFrame) -> dict[str, dict[str, int]]:
    cols = ("rent_growth_4q", "hpi_growth_4q", "gdp_growth")
    result: dict[str, dict[str, int]] = {}
    for country, group in frame.groupby("country", sort=True):
        result[country] = {column: int(group[column].isna().sum()) for column in cols}
    return result


def build_infrastructure(
    data_dir: Path = Path("data"), output_dir: Path | None = None
) -> dict[str, Any]:
    """Build as-of samples, split assignments, and machine-readable diagnostics."""
    inputs = load_backtesting_inputs(data_dir)
    feature_frames = {
        name: build_feature_frame(inputs, offset) for name, offset in POLICIES.items()
    }
    split_summary, assignments = generate_expanding_splits(feature_frames)
    f45, f110 = feature_frames["plus45"], feature_frames["plus110"]
    structural45 = f45[f45.complete_features & f45.target_rent_growth_4q.notna()]
    structural110 = f110[f110.complete_features & f110.target_rent_growth_4q.notna()]
    key_cols = ["country", "period"]
    shared, only45, extra110 = compare_structural_origins(feature_frames)
    eligible45 = split_summary[
        (split_summary.cutoff_policy == "plus45") & split_summary.eligible_split
    ]
    eligible110 = split_summary[
        (split_summary.cutoff_policy == "plus110") & split_summary.eligible_split
    ]
    common_test_quarters = sorted(
        set(eligible45.test_period) & set(eligible110.test_period), key=_quarter_ordinal
    )
    test45 = assignments[
        (assignments.cutoff_policy == "plus45")
        & (assignments.partition == "test")
        & assignments.test_period.isin(common_test_quarters)
    ]
    test110 = assignments[
        (assignments.cutoff_policy == "plus110")
        & (assignments.partition == "test")
        & assignments.test_period.isin(common_test_quarters)
    ]
    paired_test_keys = paired_test_origin_keys(pd.concat([test45, test110]), shared)
    paired_test_quarters = {period for _, period in paired_test_keys}
    clean45 = set(
        map(tuple, structural45.loc[~structural45.provisional_flag_any, key_cols].to_numpy())
    )
    clean110 = set(
        map(tuple, structural110.loc[~structural110.provisional_flag_any, key_cols].to_numpy())
    )
    paired_test_clean = paired_test_keys & clean45 & clean110
    strict_rent45 = build_feature_frame(
        inputs, 45, AvailabilityScenario(hicp_delay_days=45, strict_date_only=True)
    )
    hicp45_date_only = build_feature_frame(inputs, 45, AvailabilityScenario(hicp_delay_days=45))
    hpi120_110 = build_feature_frame(inputs, 110, AvailabilityScenario(hpi_delay_days=120))
    gdp120_110 = build_feature_frame(inputs, 110, AvailabilityScenario(gdp_delay_days=120))
    quarterly120_110 = build_feature_frame(
        inputs, 110, AvailabilityScenario(hpi_delay_days=120, gdp_delay_days=120)
    )
    strict_structural_rows = int(
        (strict_rent45.complete_features & strict_rent45.target_rent_growth_4q.notna()).sum()
    )
    hicp45_inclusive_rows = int(
        (hicp45_date_only.complete_features & hicp45_date_only.target_rent_growth_4q.notna()).sum()
    )
    quarterly120_rows = int(
        (quarterly120_110.complete_features & quarterly120_110.target_rent_growth_4q.notna()).sum()
    )
    hpi120_rows = int(
        (hpi120_110.complete_features & hpi120_110.target_rent_growth_4q.notna()).sum()
    )
    gdp120_rows = int(
        (gdp120_110.complete_features & gdp120_110.target_rent_growth_4q.notna()).sum()
    )

    common_output = []
    feature_cols = [
        "target_rent_growth_4q",
        "rent_growth_4q",
        "hpi_growth_4q",
        "gdp_growth",
        "rent_growth_source_dataset",
        "rent_growth_source_selector",
        "hpi_growth_source_dataset",
        "hpi_growth_source_selector",
        "gdp_source_dataset",
        "gdp_source_selector",
        "cutoff_at",
        "rent_growth_support_period",
        "hpi_growth_support_period",
        "gdp_support_period",
        "target_support_period",
        "target_maturity_at",
        "provisional_flag_any",
    ]
    left = f45.set_index(key_cols)
    right = f110.set_index(key_cols)
    for country, period in sorted(shared, key=lambda x: (_quarter_ordinal(x[1]), x[0])):
        record: dict[str, Any] = {"country": country, "period": period}
        for col in feature_cols:
            record[f"{col}_plus45"] = left.loc[(country, period), col]
            record[f"{col}_plus110"] = right.loc[(country, period), col]
        record["paired_test_eligible"] = (country, period) in paired_test_keys
        record["provisional_clean_both"] = (country, period) in clean45 and (
            country,
            period,
        ) in clean110
        common_output.append(record)
    paired_frame = pd.DataFrame(common_output)
    extra_frame = structural110[
        structural110[key_cols].apply(lambda row: (row.country, row.period) in extra110, axis=1)
    ].sort_values(key_cols, kind="stable")

    common_clean_test_count = len(paired_test_clean)
    report: dict[str, Any] = {
        "title": "Phase 4.1 backtesting infrastructure validation",
        "evaluation_label": "delay-adjusted pseudo-real-time evaluation",
        "models_trained": 0,
        "model_predictions_produced": 0,
        "model_performance_metrics_calculated": 0,
        "inputs": {
            "panel_rows": len(inputs.panel),
            "target_rows": len(inputs.targets),
            "monthly_rent_rows": len(inputs.monthly_rents),
            "availability_ledger_rows": len(inputs.ledger),
            "verified_publication_dates": int(
                inputs.ledger.publication_date_verified.notna().sum()
            ),
        },
        "input_metadata": {
            "panel_built_at_utc": (inputs.panel_metadata or {}).get("built_at_utc"),
            "target_built_at_utc": (inputs.target_metadata or {}).get("built_at_utc"),
            "ledger_extraction_built_at_utc": (inputs.ledger_metadata or {}).get(
                "extraction_built_at_utc"
            ),
            "panel_sha256": (inputs.panel_metadata or {}).get("artifact", {}).get("sha256"),
            "target_sha256": (inputs.target_metadata or {}).get("artifact", {}).get("sha256"),
            "ledger_sha256": (inputs.ledger_metadata or {}).get("artifact_sha256"),
        },
        "structural_origins": {
            "plus45": len(structural45),
            "plus110_full": len(structural110),
            "shared": len(shared),
            "plus45_only": len(only45),
            "plus110_only": len(extra110),
        },
        "test_samples": {
            "plus45_eligible_test_rows": int(eligible45.eligible_test_rows.sum()),
            "plus110_full_eligible_test_rows": int(eligible110.eligible_test_rows.sum()),
            "paired_test_rows": len(paired_test_keys),
            "paired_test_quarters": len(paired_test_quarters),
            "paired_test_rows_clean_under_both_flag_filters": common_clean_test_count,
            "plus45_first_eligible_test_quarter": eligible45.test_period.min()
            if not eligible45.empty
            else None,
            "plus110_full_first_eligible_test_quarter": eligible110.test_period.min()
            if not eligible110.empty
            else None,
            "first_common_test_quarter": min(paired_test_quarters, key=_quarter_ordinal)
            if paired_test_quarters
            else None,
            "first_common_training_history": {
                policy: {
                    "training_quarters": int(
                        split_summary.loc[
                            (split_summary.cutoff_policy == policy)
                            & split_summary.test_period.eq(
                                min(paired_test_quarters, key=_quarter_ordinal)
                                if paired_test_quarters
                                else ""
                            ),
                            "distinct_training_quarters",
                        ].iloc[0]
                    )
                    if paired_test_quarters
                    else 0,
                    "training_rows": int(
                        split_summary.loc[
                            (split_summary.cutoff_policy == policy)
                            & split_summary.test_period.eq(
                                min(paired_test_quarters, key=_quarter_ordinal)
                                if paired_test_quarters
                                else ""
                            ),
                            "training_rows_after_maturity_and_purge",
                        ].iloc[0]
                    )
                    if paired_test_quarters
                    else 0,
                }
                for policy in ("plus45", "plus110")
            },
        },
        "approved_delay_sensitivity_coverage": {
            "plus45_hicp45_inclusive_boundary_complete_origins": hicp45_inclusive_rows,
            "plus45_hicp45_strict_next_day_complete_origins": strict_structural_rows,
            "plus110_hpi120_only_full_complete_origins": hpi120_rows,
            "plus110_gdp120_only_full_complete_origins": gdp120_rows,
            "plus110_hpi120_gdp120_full_complete_origins": quarterly120_rows,
        },
        "missing_feature_counts_by_country": {
            "plus45": _feature_missing_counts(f45),
            "plus110": _feature_missing_counts(f110),
        },
        "rows_excluded_for_unavailable_features_among_labeled_origins": {
            "plus45": int((f45.target_rent_growth_4q.notna() & ~f45.complete_features).sum()),
            "plus110": int((f110.target_rent_growth_4q.notna() & ~f110.complete_features).sum()),
        },
        "provisional_flag_exclusions": {
            "plus45_structural_rows": int(structural45.provisional_flag_any.sum()),
            "plus110_full_structural_rows": int(structural110.provisional_flag_any.sum()),
            "paired_test_rows_clean_plus45": int(sum(key in clean45 for key in paired_test_keys)),
            "paired_test_rows_clean_plus110": int(sum(key in clean110 for key in paired_test_keys)),
            "paired_test_rows_clean_both": common_clean_test_count,
        },
        "split_exclusions_repeated_across_common_test_splits": {
            "immature_training_label_rows_plus45": int(eligible45.immature_training_labels.sum()),
            "overlap_purged_rows_plus45": int(eligible45.overlap_purged_rows.sum()),
            "immature_training_label_rows_plus110_on_full_window": int(
                eligible110.immature_training_labels.sum()
            ),
            "overlap_purged_rows_plus110_on_full_window": int(
                eligible110.overlap_purged_rows.sum()
            ),
            "structural_rows_excluded_for_insufficient_training_plus45": int(
                structural45.period.isin(
                    set(
                        split_summary.loc[
                            (split_summary.cutoff_policy == "plus45")
                            & ~split_summary.eligible_split,
                            "test_period",
                        ]
                    )
                ).sum()
            ),
            "structural_rows_excluded_for_insufficient_training_plus110": int(
                structural110.period.isin(
                    set(
                        split_summary.loc[
                            (split_summary.cutoff_policy == "plus110")
                            & ~split_summary.eligible_split,
                            "test_period",
                        ]
                    )
                ).sum()
            ),
        },
        "training_quarters_per_eligible_split": {
            policy: {
                "min": int(group.distinct_training_quarters.min()),
                "median": float(group.distinct_training_quarters.median()),
                "max": int(group.distinct_training_quarters.max()),
            }
            for policy, group in split_summary[split_summary.eligible_split].groupby(
                "cutoff_policy", sort=True
            )
        },
        "splits": split_summary.to_dict(orient="records"),
        "limitations": [
            "Availability dates are approved assumptions; zero observation-level historical publication dates were verified.",
            "Feature and target values are latest revised and may leak later revisions.",
            "Pre-2026 ECOICOP v2 HICP observations have a retrospective classification limitation.",
            "No model predictions or performance metrics are produced in Phase 4.1.",
        ],
    }

    out = output_dir or data_dir / "outputs" / "phase4_1"
    out.mkdir(parents=True, exist_ok=True)
    f45.to_parquet(out / "features_plus45.parquet", index=False, engine="pyarrow")
    f110.to_parquet(out / "features_plus110.parquet", index=False, engine="pyarrow")
    structural110.to_parquet(
        out / "plus110_full_structural_sample.parquet", index=False, engine="pyarrow"
    )
    paired_frame.to_parquet(out / "paired_structural_sample.parquet", index=False, engine="pyarrow")
    paired_frame[paired_frame.paired_test_eligible].to_parquet(
        out / "paired_test_sample.parquet", index=False, engine="pyarrow"
    )
    extra_frame.to_parquet(
        out / "plus110_only_structural_origins.parquet", index=False, engine="pyarrow"
    )
    split_summary.to_parquet(out / "split_summary.parquet", index=False, engine="pyarrow")
    assignments.to_parquet(out / "split_assignments.parquet", index=False, engine="pyarrow")
    (out / "backtesting_infrastructure_report.json").write_text(
        json.dumps(report, indent=2, default=str) + "\n", encoding="utf-8"
    )
    return report


def main() -> int:
    """Generate Phase 4.1 sample artifacts and diagnostics without fitting models."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    report = build_infrastructure(args.data_dir, args.output_dir)
    summary = {key: value for key, value in report.items() if key != "splits"}
    print(json.dumps(summary, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
