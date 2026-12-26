"""Synthetic edge-case tests for delay-adjusted pseudo-real-time infrastructure."""

from __future__ import annotations

import json
import math
from dataclasses import replace
from datetime import UTC, date, datetime, timedelta

import numpy as np
import pandas as pd
import pytest

from reii.backtesting import (
    AvailabilityResolver,
    AvailabilityScenario,
    BacktestingDataError,
    BacktestingInputs,
    _parse_ledger_date,
    build_feature_frame,
    compare_structural_origins,
    cutoff_timestamp,
    generate_expanding_splits,
    paired_test_origin_keys,
    strict_overlap_kept,
    validate_input_frames,
)


def _end_date(period: str, frequency: str) -> pd.Timestamp:
    return pd.Period(period, freq=frequency).end_time.normalize()


def _inputs(quarters: int = 36) -> BacktestingInputs:
    """Build a small five-country panel and fully synthetic delay ledger."""
    countries = ("AT", "CZ", "DE", "HU", "PL")
    qperiods = [
        f"{p.year}-Q{p.quarter}" for p in pd.period_range("2010Q1", periods=quarters, freq="Q")
    ]
    panel_rows, target_rows, monthly_rows, ledger_rows = [], [], [], []
    rent_values: dict[tuple[str, str], float] = {}
    q_index = {period: index for index, period in enumerate(qperiods)}
    for country_index, country in enumerate(countries):
        for period in qperiods:
            qi = q_index[period]
            start_month = pd.Period(period, freq="Q").asfreq("M", how="start")
            monthly = [str(start_month + month) for month in range(3)]
            rent_month_values = [
                100.0 + 0.4 * qi + country_index + month * 0.03 for month in range(3)
            ]
            rent_mean = float(np.mean(rent_month_values))
            rent_values[(country, period)] = rent_mean
            hpi = 80.0 + 1.1 * qi + country_index
            gdp = float(country_index * 100 + qi + 0.25)
            panel_rows.append((country, period, rent_mean, 3, "{}", hpi, None, gdp, None))
            for month, value in zip(monthly, rent_month_values, strict=True):
                monthly_rows.append(
                    (country, month, value, None, period, "prc_hicp_minr", "I25", "M")
                )
                end = _end_date(month, "M")
                ledger_rows.append(
                    (
                        country,
                        "HICP actual rents",
                        "prc_hicp_minr",
                        "I25 / CP0411; monthly",
                        month,
                        "M",
                        value,
                        None,
                        None,
                        "assumed_availability",
                        "reference-period end + 30 calendar days",
                        str((end + timedelta(days=30)).date()),
                        str((end + timedelta(days=45)).date()),
                        True,
                        True,
                        True,
                        True,
                        "synthetic",
                    )
                )
            for name, dataset, selector, value, flag in (
                ("HPI", "prc_hpi_q", "I25_Q / TOTAL; quarterly", hpi, None),
                ("GDP", "namq_10_gdp", "B1GQ / CLV_PCH_SM / SCA; quarterly", gdp, None),
            ):
                end = _end_date(period, "Q")
                ledger_rows.append(
                    (
                        country,
                        name,
                        dataset,
                        selector,
                        period,
                        "Q",
                        value,
                        flag,
                        None,
                        "assumed_availability",
                        "reference-period end + 110 calendar days",
                        str((end + timedelta(days=110)).date()),
                        str((end + timedelta(days=120)).date()),
                        False,
                        True,
                        False,
                        False,
                        "synthetic",
                    )
                )
    for country in countries:
        for i, period in enumerate(qperiods):
            endpoint = qperiods[i + 4] if i + 4 < len(qperiods) else None
            target = (
                100 * math.log(rent_values[(country, endpoint)] / rent_values[(country, period)])
                if endpoint
                else np.nan
            )
            target_rows.append((country, period, target))
    panel = pd.DataFrame(
        panel_rows,
        columns=[
            "country",
            "period",
            "rent_index",
            "rent_months_available",
            "rent_flags",
            "house_price_index",
            "house_price_index_flag",
            "gdp_growth",
            "gdp_growth_flag",
        ],
    )
    targets = pd.DataFrame(target_rows, columns=["country", "period", "target_rent_growth_4q"])
    monthly = pd.DataFrame(
        monthly_rows,
        columns=[
            "country",
            "period",
            "value",
            "flag",
            "quarter",
            "source_dataset",
            "unit",
            "frequency",
        ],
    )
    ledger_columns = [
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
    ]
    ledger = pd.DataFrame(ledger_rows, columns=ledger_columns)
    return BacktestingInputs(panel=panel, targets=targets, monthly_rents=monthly, ledger=ledger)


def _row(frame: pd.DataFrame, country: str, period: str) -> pd.Series:
    return frame[(frame.country == country) & (frame.period == period)].iloc[0]


def test_quarterly_rent_uses_exact_three_month_arithmetic_mean() -> None:
    data = _inputs(8)
    result = AvailabilityResolver(data).quarterly_rent("AT", "2010-Q1")
    assert result.value == pytest.approx(data.panel.iloc[0].rent_index)
    assert result.month_periods == ("2010-01", "2010-02", "2010-03")
    assert result.available


def test_missing_month_prevents_quarterly_rent_availability() -> None:
    data = _inputs(8)
    mask = (
        (data.ledger.source_dataset == "prc_hicp_minr")
        & (data.ledger.country == "AT")
        & (data.ledger.reference_period == "2010-02")
    )
    data.ledger.loc[mask, "value"] = np.nan
    result = AvailabilityResolver(data).quarterly_rent("AT", "2010-Q1")
    assert result.value is None
    assert not result.available


def test_observation_after_cutoff_is_not_available() -> None:
    data = _inputs(12)
    cutoff = cutoff_timestamp("2010-Q2", 45)
    value, available_at, _ = AvailabilityResolver(data).observation("prc_hpi_q", "AT", "2010-Q2")
    assert value is not None and available_at is not None
    assert available_at > cutoff


def test_feature_uses_latest_hpi_that_is_available_by_cutoff() -> None:
    data = _inputs(20)
    features = build_feature_frame(data, 45)
    row = _row(features, "AT", "2012-Q2")
    support = json.loads(row.hpi_growth_support_period)
    # Current-quarter HPI is not yet eligible, so the prior eligible reference remains usable.
    assert support[-1] == "2012-Q1"


@pytest.mark.parametrize("missing_kind", ["missing", "unavailable"])
def test_latest_hpi_with_missing_or_unavailable_base_returns_missing(missing_kind: str) -> None:
    data = _inputs(20)
    mask = (
        data.ledger.source_dataset.eq("prc_hpi_q")
        & data.ledger.country.eq("AT")
        & data.ledger.reference_period.eq("2011-Q2")
    )
    if missing_kind == "missing":
        data.ledger.loc[mask, "value"] = np.nan
    else:
        data.ledger.loc[mask, "assumed_available_date"] = "2030-01-01"
    result = AvailabilityResolver(data).latest_eligible_quarter(
        "prc_hpi_q", "AT", "2012-Q2", cutoff_timestamp("2012-Q2", 110), growth=True
    )
    assert result == (None, None, None, None, None)


def test_feature_calculation_never_uses_future_reference_quarters() -> None:
    data = _inputs(20)
    cutoff = cutoff_timestamp("2012-Q2", 110)
    resolver = AvailabilityResolver(data)
    hpi_period, *_ = resolver.latest_eligible_quarter(
        "prc_hpi_q", "AT", "2012-Q2", cutoff, growth=True
    )
    gdp_period, *_ = resolver.latest_eligible_quarter("namq_10_gdp", "AT", "2012-Q2", cutoff)
    assert pd.Period(hpi_period, freq="Q") <= pd.Period("2012-Q2", freq="Q")
    assert pd.Period(gdp_period, freq="Q") <= pd.Period("2012-Q2", freq="Q")


def test_selected_gdp_series_is_used_without_substitution() -> None:
    data = _inputs(20)
    mask = (
        (data.ledger.source_dataset == "namq_10_gdp")
        & (data.ledger.country == "AT")
        & (data.ledger.reference_period == "2012-Q2")
    )
    data.ledger.loc[mask, "value"] = 987.25
    features = build_feature_frame(data, 110)
    assert _row(features, "AT", "2012-Q2").gdp_growth == pytest.approx(987.25)


def test_label_maturity_uses_both_rent_endpoint_quarters() -> None:
    data = _inputs(16)
    resolver = AvailabilityResolver(data)
    maturity = resolver.label_maturity("AT", "2010-Q1")
    endpoint = resolver.quarterly_rent("AT", "2011-Q1").available_at
    assert maturity == endpoint


def test_label_maturity_is_later_endpoint_availability_not_quarter_end() -> None:
    data = _inputs(16)
    mask = (
        (data.ledger.source_dataset == "prc_hicp_minr")
        & (data.ledger.country == "AT")
        & data.ledger.reference_period.str.startswith("2010-")
    )
    data.ledger.loc[mask, "assumed_available_date"] = "2022-01-15"
    maturity = AvailabilityResolver(data).label_maturity("AT", "2010-Q1")
    assert maturity == datetime.fromisoformat("2022-01-15T23:59:59+01:00")


def test_label_maturity_requires_all_six_monthly_observations() -> None:
    data = _inputs(16)
    mask = (
        (data.ledger.source_dataset == "prc_hicp_minr")
        & (data.ledger.country == "AT")
        & (data.ledger.reference_period == "2011-02")
    )
    data.ledger.loc[mask, "value"] = np.nan
    assert AvailabilityResolver(data).label_maturity("AT", "2010-Q1") is None


def test_label_maturing_after_test_cutoff_is_excluded() -> None:
    data = _inputs(16)
    resolver = AvailabilityResolver(data)
    assert not resolver.label_is_mature("AT", "2010-Q1", cutoff_timestamp("2010-Q4", 110))
    assert resolver.label_is_mature("AT", "2010-Q1", cutoff_timestamp("2011-Q1", 45))


def test_overlap_purge_excludes_equal_endpoint_boundary() -> None:
    assert not strict_overlap_kept("2016-Q2", "2017-Q2")


def test_overlap_purge_keeps_only_strictly_prior_endpoint() -> None:
    assert strict_overlap_kept("2016-Q1", "2017-Q2")
    assert not strict_overlap_kept("2016-Q2", "2017-Q2")


def _split_frame(
    quarters: int, countries: tuple[str, ...] = ("AT", "CZ", "DE", "HU", "PL")
) -> pd.DataFrame:
    rows = []
    periods = [
        f"{p.year}-Q{p.quarter}" for p in pd.period_range("2010Q1", periods=quarters, freq="Q")
    ]
    for period in periods:
        for country in countries:
            rows.append((country, period, 1.0, 1.0, 1.0, True, "1999-01-01T00:00:00+01:00", False))
    return pd.DataFrame(
        rows,
        columns=[
            "country",
            "period",
            "target_rent_growth_4q",
            "rent_growth_4q",
            "hpi_growth_4q",
            "complete_features",
            "target_maturity_at",
            "provisional_flag_any",
        ],
    )


def test_split_generator_keeps_all_countries_in_test_quarter() -> None:
    frame = _split_frame(34)
    summary, assignments = generate_expanding_splits({"plus45": frame, "plus110": frame})
    eligible = summary[(summary.cutoff_policy == "plus45") & summary.eligible_split]
    test = assignments[(assignments.cutoff_policy == "plus45") & (assignments.partition == "test")]
    assert not eligible.empty
    assert all(group.country.nunique() == 5 for _, group in test.groupby("test_period"))
    train = assignments[
        (assignments.cutoff_policy == "plus45") & (assignments.partition == "train")
    ]
    for test_period, train_group in train.groupby("test_period"):
        test_quarter = pd.Period(test_period, freq="Q")
        assert all(
            pd.Period(origin, freq="Q") < test_quarter for origin in train_group.origin_period
        )


def test_minimum_training_history_counts_distinct_quarters_not_rows() -> None:
    frame = _split_frame(24)
    summary, _ = generate_expanding_splits(
        {"plus45": frame, "plus110": frame}, min_training_quarters=20
    )
    result = summary[(summary.cutoff_policy == "plus45") & (summary.test_period == "2015-Q4")].iloc[
        0
    ]
    assert result.distinct_training_quarters < 20
    assert not result.eligible_split
    assert result.ineligible_reason == "insufficient_mature_training_quarters"


def test_training_split_excludes_labels_that_mature_after_cutoff() -> None:
    frame = _split_frame(31)
    frame.loc[frame.period == "2010-Q1", "target_maturity_at"] = "2025-01-01T00:00:00+01:00"
    summary, _ = generate_expanding_splits({"plus45": frame, "plus110": frame})
    result = summary[(summary.cutoff_policy == "plus45") & (summary.test_period == "2017-Q2")].iloc[
        0
    ]
    assert result.immature_training_labels == 5


def test_ineligible_splits_are_explicitly_reported() -> None:
    frame = _split_frame(12)
    summary, assignments = generate_expanding_splits({"plus45": frame, "plus110": frame})
    assert not summary.eligible_split.any()
    assert summary.ineligible_reason.eq("insufficient_mature_training_quarters").all()
    assert assignments.empty


def test_paired_structural_origins_and_plus110_only_are_separate() -> None:
    base = _split_frame(2, countries=("AT",))
    plus45 = base.iloc[[0]].copy()
    plus110 = base.copy()
    shared, only45, only110 = compare_structural_origins({"plus45": plus45, "plus110": plus110})
    assert shared == {("AT", "2010-Q1")}
    assert only45 == set()
    assert only110 == {("AT", "2010-Q2")}


def test_missing_feature_is_preserved_as_missing_not_imputed() -> None:
    data = _inputs(20)
    mask = (
        (data.ledger.source_dataset == "namq_10_gdp")
        & (data.ledger.country == "AT")
        & (data.ledger.reference_period <= "2012-Q2")
    )
    data.ledger.loc[mask, "value"] = np.nan
    row = _row(build_feature_frame(data, 110), "AT", "2012-Q2")
    assert pd.isna(row.gdp_growth)
    assert not row.complete_features


def test_feature_build_is_deterministic() -> None:
    data = _inputs(20)
    first = build_feature_frame(data, 45)
    second = build_feature_frame(data, 45)
    pd.testing.assert_frame_equal(first, second)


def test_duplicate_ledger_key_fails_validation() -> None:
    data = _inputs(8)
    data = replace(data, ledger=pd.concat([data.ledger, data.ledger.iloc[[0]]], ignore_index=True))
    with pytest.raises(BacktestingDataError, match="Duplicate availability ledger"):
        validate_input_frames(data, strict_scope=False)


def test_target_validation_rejects_unexpected_missing_label() -> None:
    data = _inputs(8)
    mask = data.targets.country.eq("AT") & data.targets.period.eq("2010-Q1")
    data.targets.loc[mask, "target_rent_growth_4q"] = np.nan
    with pytest.raises(BacktestingDataError, match="Unexpected missing target"):
        validate_input_frames(data, strict_scope=False)


def test_target_validation_rejects_invalid_non_null_label() -> None:
    data = _inputs(8)
    mask = data.targets.country.eq("AT") & data.targets.period.eq("2010-Q1")
    data.targets.loc[mask, "target_rent_growth_4q"] = 999.0
    with pytest.raises(BacktestingDataError, match="approved four-quarter rent-growth formula"):
        validate_input_frames(data, strict_scope=False)


def test_target_validation_accepts_missing_tail_labels() -> None:
    validate_input_frames(_inputs(8), strict_scope=False)


def test_strict_next_day_date_rule_excludes_same_cutoff_date() -> None:
    data = _inputs(8)
    scenario = AvailabilityScenario(hicp_delay_days=45, strict_date_only=True)
    resolver = AvailabilityResolver(data, scenario)
    cutoff = cutoff_timestamp("2010-Q1", 45)
    result = resolver.quarterly_rent("AT", "2010-Q1", cutoff)
    assert not result.available


@pytest.mark.parametrize(
    "date_value",
    [
        "2025-01-01",
        date(2025, 1, 1),
        pd.Timestamp("2025-01-01"),
        pd.Period("2025-01-01", freq="D"),
        np.datetime64("2025-01-01", "D"),
    ],
)
def test_date_only_inputs_have_equivalent_availability_boundaries(date_value: object) -> None:
    base = _parse_ledger_date(date_value, False)
    strict = _parse_ledger_date(date_value, True)
    assert base == datetime(2025, 1, 1, 23, 59, 59, tzinfo=base.tzinfo)
    assert strict == datetime(2025, 1, 2, 0, 0, 0, tzinfo=strict.tzinfo)
    assert base.utcoffset() == strict.utcoffset()


def test_explicit_timestamp_and_timezone_are_preserved_by_parser() -> None:
    explicit = datetime(2025, 1, 1, 13, 30, tzinfo=UTC)
    parsed = _parse_ledger_date(explicit, True)
    assert parsed == pd.Timestamp(explicit).tz_convert("Europe/Brussels").to_pydatetime()


def test_date_only_inclusive_and_strict_cutoff_boundaries() -> None:
    date_value = "2025-01-01"
    base = _parse_ledger_date(date_value, False)
    cutoff_at_end = datetime(2025, 1, 1, 23, 59, 59, tzinfo=base.tzinfo)
    assert base <= cutoff_at_end
    assert _parse_ledger_date(date_value, True) > cutoff_at_end


def test_cutoffs_are_timezone_aware_and_use_local_end_of_day() -> None:
    cutoff = cutoff_timestamp("2025-Q1", 110)
    assert cutoff.isoformat() == "2025-07-19T23:59:59+02:00"
    assert cutoff.tzinfo is not None


def test_availability_scenario_selects_source_delays_independently() -> None:
    data = _inputs(8)
    base = AvailabilityResolver(data)
    hicp45 = AvailabilityResolver(data, AvailabilityScenario(hicp_delay_days=45))
    hpi120 = AvailabilityResolver(data, AvailabilityScenario(hpi_delay_days=120))
    gdp120 = AvailabilityResolver(data, AvailabilityScenario(gdp_delay_days=120))
    base_hicp = base.observation("prc_hicp_minr", "AT", "2010-03")[1]
    assert hicp45.observation("prc_hicp_minr", "AT", "2010-03")[1] > base_hicp
    assert (
        hpi120.observation("prc_hpi_q", "AT", "2010-Q1")[1]
        > base.observation("prc_hpi_q", "AT", "2010-Q1")[1]
    )
    assert (
        gdp120.observation("namq_10_gdp", "AT", "2010-Q1")[1]
        > base.observation("namq_10_gdp", "AT", "2010-Q1")[1]
    )
    assert (
        hicp45.observation("prc_hpi_q", "AT", "2010-Q1")[1]
        == base.observation("prc_hpi_q", "AT", "2010-Q1")[1]
    )
    assert (
        hpi120.observation("namq_10_gdp", "AT", "2010-Q1")[1]
        == base.observation("namq_10_gdp", "AT", "2010-Q1")[1]
    )


def test_hicp_delay_scenario_is_shared_by_feature_and_label_maturity() -> None:
    data = _inputs(16)
    base = AvailabilityResolver(data)
    delayed = AvailabilityResolver(data, AvailabilityScenario(hicp_delay_days=45))
    assert delayed.label_maturity("AT", "2010-Q1") > base.label_maturity("AT", "2010-Q1")
    assert (
        delayed.quarterly_rent("AT", "2010-Q1").available_at
        > base.quarterly_rent("AT", "2010-Q1").available_at
    )


def test_paired_test_keys_require_same_country_quarter_under_both_policies() -> None:
    assignments = pd.DataFrame(
        [
            ("plus45", "2017-Q2", "AT", "2017-Q2", "test"),
            ("plus110", "2017-Q2", "CZ", "2017-Q2", "test"),
        ],
        columns=["cutoff_policy", "test_period", "country", "origin_period", "partition"],
    )
    shared = {("AT", "2017-Q2"), ("CZ", "2017-Q2")}
    assert paired_test_origin_keys(assignments, shared) == set()
