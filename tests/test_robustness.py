"""Protocol checks for Phase 4.3A, independent of the local forecast outputs."""

from dataclasses import replace

import pandas as pd
import pytest
from test_backtesting import _inputs
from test_forecasting import _synthetic_frame

from reii import robustness as r
from reii.backtesting import AvailabilityResolver, generate_expanding_splits
from reii.forecasting import ForecastingDataError


def _frames():
    return {p: _synthetic_frame(27).assign(cutoff_days=d) for p, d in r.bt.POLICIES.items()}


def test_strict_rent_only_delays_maturity_and_denominator() -> None:
    data = _inputs(12)
    original = data.ledger.copy()
    scenario = r.SCENARIOS["strict_hicp45"]
    delayed = r.strict_hicp(data)
    resolver = AvailabilityResolver(delayed, scenario)
    assert resolver.label_maturity("AT", "2010-Q1").isoformat() == "2011-05-16T00:00:00+02:00"
    frames = {p: r.bt.build_feature_frame(delayed, d, scenario) for p, d in r.bt.POLICIES.items()}
    assert not frames["plus45"].rent_denominator_available.any()
    assert frames["plus110"].rent_denominator_available.all()
    assert frames["plus110"].gdp_support_period.equals(frames["plus110"].period)
    pd.testing.assert_frame_equal(data.ledger, original)


def test_empty_policy_keeps_other_policy_without_pairing() -> None:
    frames = _frames()
    frames["plus45"]["complete_features"] = False
    _, a = generate_expanding_splits(frames)
    assert r.validate_scenario(frames, a) == set()
    assert not r.test_keys(a, "plus45") and len(r.test_keys(a, "plus110")) == 15
    frames["plus110"]["complete_features"] = False
    _, a = generate_expanding_splits(frames)
    assert a.empty and not r.validate_scenario(frames, a)


def test_partial_country_coverage_and_conflicting_targets() -> None:
    frames = _frames()
    f = frames["plus45"]
    f.loc[f.index[-1], "complete_features"] = False
    _, a = generate_expanding_splits(frames)
    shared = r.validate_scenario(frames, a)
    assert len(shared) == 14 and ("PL", "2016-Q3") not in shared
    f.loc[f.index[-2], r.fc.TARGET] += 1
    with pytest.raises(ValueError, match="Mismatched"):
        r.validate_scenario(frames, a)


@pytest.mark.parametrize("flag", r.FLAGS)
def test_flag_filter_precedes_training_gate(flag: str) -> None:
    frames = _frames()
    f = frames["plus45"]
    f[r.FLAGS] = False
    f.loc[f.period.eq("2010-Q1"), [flag, "provisional_flag_any"]] = True
    _, before = generate_expanding_splits(frames)
    frames["plus45"] = r.clean_rows(f)
    _, after = generate_expanding_splits(frames)
    assert len(r.test_keys(before, "plus45")) - len(r.test_keys(after, "plus45")) == 5
    assert "2010-Q1" not in set(after.loc[after.cutoff_policy.eq("plus45"), "origin_period"])
    assert len(f) == 135


@pytest.mark.parametrize(
    ("dataset", "period", "column"),
    [
        ("prc_hicp_minr", "2010-01", "rent_feature_provisional"),
        ("prc_hicp_minr", "2011-02", "target_provisional"),
        ("prc_hicp_minr", "2012-03", "target_provisional"),
        ("prc_hpi_q", "2010-Q1", "hpi_feature_provisional"),
        ("prc_hpi_q", "2011-Q1", "hpi_feature_provisional"),
        ("namq_10_gdp", "2011-Q1", "gdp_feature_provisional"),
    ],
)
def test_flag_propagation_from_source_endpoints(dataset: str, period: str, column: str) -> None:
    inputs = _inputs(10)
    ledger = inputs.ledger.copy()
    ledger.loc[
        ledger.source_dataset.eq(dataset)
        & ledger.reference_period.eq(period)
        & ledger.country.eq("AT"),
        "status_flag",
    ] = "p"
    f = r.bt.build_feature_frame(replace(inputs, ledger=ledger), 110)
    index = f.index[f.country.eq("AT") & f.period.eq("2011-Q1")][0]
    assert f.loc[index, column] and index not in r.clean_rows(f).index


def test_scenario_rejects_late_training_labels_and_overlap() -> None:
    frames = _frames()
    _, a = generate_expanding_splits(frames)
    f = frames["plus45"]
    f.loc[0, "target_maturity_at"] = "2040-01-01T00:00:00Z"
    with pytest.raises(ForecastingDataError, match="immature"):
        r.validate_scenario(frames, a)
    frames = _frames()
    extra = a.loc[a.partition.eq("train")].iloc[[0]].assign(origin_period="2015-Q1")
    with pytest.raises(ForecastingDataError, match="overlap"):
        r.validate_scenario(frames, pd.concat([a, extra]))


def _errors() -> pd.DataFrame:
    return pd.DataFrame(
        [
            (f"202{q // 4}-Q{1 + q % 4}", c, m, 1.0, e, abs(e))
            for q in range(8)
            for c in ("AT", "CZ")
            for m, e in zip(r.fc.MODEL_NAMES, (3.0, -2.0, 1.0), strict=True)
        ],
        columns=[r.Q, "country", "model", "actual_target", "forecast_error", "absolute_error"],
    )


def test_common_keys_require_same_country_and_target() -> None:
    a = _errors()
    b = a.loc[a.country.eq("AT")].copy()
    assert len(r.common_keys([a, b])) == 8
    assert not r.common_keys([a, b.iloc[:0]])
    b["actual_target"] = 5
    with pytest.raises(ValueError, match="Unequal"):
        r.common_keys([a, b])


def test_paired_contributions_and_block_resampling() -> None:
    a = _errors()
    gain = r.contributions(a).groupby("reference").rmse_gain.sum()
    assert gain[r.A] == pytest.approx(1) and gain[r.P] == pytest.approx(2)
    result = r.block_differences(a, 4, 50)
    assert result.loc[result.reference.eq(r.A), "low"].eq(1).all()
    assert result.loc[result.reference.eq(r.P), "high"].eq(2).all()
    with pytest.raises(ValueError, match="paired"):
        r.block_differences(a.iloc[1:], 4)
    with pytest.raises(ValueError, match="contiguous"):
        r.block_differences(a.loc[a.origin_quarter.ne("2020-Q2")], 4)
    with pytest.raises(ValueError, match="No paired"):
        r.block_differences(a.iloc[:0], 4)


def test_rolling_error_does_not_use_later_quarters() -> None:
    rows = _errors().assign(cutoff_policy="plus110")
    rows["endpoint"] = rows.origin_quarter.map(r.endpoint)
    first = r.temporal(rows)
    rows.loc[rows.origin_quarter.eq("2021-Q4"), ["forecast_error", "absolute_error"]] = 100
    changed = r.temporal(rows)
    pd.testing.assert_frame_equal(first.iloc[:-3], changed.iloc[:-3])
    assert first.rolling_mae.isna().sum() == 9
    assert changed.rolling_mae.iloc[-1] > 20
