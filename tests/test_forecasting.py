"""Tests for the Phase 4.2 persistence and Ridge evaluation protocol."""

from __future__ import annotations

from datetime import datetime, time, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pytest

from reii.backtesting import cutoff_timestamp, generate_expanding_splits
from reii.forecasting import (
    ALPHA_GRID,
    MODEL_FEATURES,
    MODEL_NAMES,
    PERSISTENCE,
    RIDGE_RENT_HPI_GDP,
    RIDGE_RENT_ONLY,
    ForecastingDataError,
    calculate_metrics,
    load_phase41_artifacts,
    make_inner_splits,
    make_ridge_pipeline,
    predict_outer_split,
    run_evaluation,
    select_alpha,
    sha256_file,
)

COUNTRIES = ("AT", "CZ", "DE", "HU", "PL")
TZ = ZoneInfo("Europe/Brussels")


def _synthetic_frame(quarters: int = 52) -> pd.DataFrame:
    periods = [
        f"{period.year}-Q{period.quarter}"
        for period in pd.period_range("2010Q1", periods=quarters, freq="Q")
    ]
    rows = []
    for quarter_index, period in enumerate(periods):
        endpoint = pd.Period(period, freq="Q") + 4
        maturity_date = endpoint.end_time.date() + timedelta(days=30)
        maturity = datetime.combine(maturity_date, time(23, 59, 59), tzinfo=TZ).isoformat()
        for country_index, country in enumerate(COUNTRIES):
            rent = 1.0 + quarter_index / 20 + country_index / 10
            hpi = 2.0 + quarter_index / 15 + country_index / 20
            gdp = (quarter_index % 7) - 3 + country_index / 10
            target = 0.3 * rent + 0.1 * hpi - 0.04 * gdp + country_index / 5
            rows.append(
                {
                    "country": country,
                    "period": period,
                    "target_rent_growth_4q": target,
                    "rent_growth_4q": rent,
                    "hpi_growth_4q": hpi,
                    "gdp_growth": gdp,
                    "complete_features": True,
                    "target_maturity_at": maturity,
                    "provisional_flag_any": False,
                }
            )
    return pd.DataFrame(rows)


def test_persistence_predictions_equal_rent_growth_feature() -> None:
    frame = _synthetic_frame(30)
    summary, assignments = generate_expanding_splits({"plus45": frame, "plus110": frame})
    test_period = summary.loc[
        summary.cutoff_policy.eq("plus45") & summary.eligible_split, "test_period"
    ].iloc[-1]
    predictions, _, _ = predict_outer_split(
        frame.assign(cutoff_at=""), assignments, "plus45", test_period, set()
    )
    persistence = predictions[predictions.model.eq(PERSISTENCE)]
    expected = frame[frame.period.eq(test_period)].set_index("country").rent_growth_4q
    observed = persistence.set_index("country").predicted_target
    pd.testing.assert_series_equal(observed.sort_index(), expected.sort_index(), check_names=False)


def test_model_predictor_allowlists_are_exact_and_disjoint_from_diagnostics() -> None:
    assert MODEL_FEATURES[PERSISTENCE] == ("rent_growth_4q",)
    assert MODEL_FEATURES[RIDGE_RENT_ONLY] == ("rent_growth_4q",)
    assert MODEL_FEATURES[RIDGE_RENT_HPI_GDP] == (
        "rent_growth_4q",
        "hpi_growth_4q",
        "gdp_growth",
    )
    assert all("target" not in column for columns in MODEL_FEATURES.values() for column in columns)
    assert all("country" not in columns for columns in MODEL_FEATURES.values())
    assert all("period" not in columns for columns in MODEL_FEATURES.values())
    assert ALPHA_GRID == (0.1, 1.0, 10.0)


def test_ridge_standardization_is_fitted_from_training_rows_only() -> None:
    train = pd.DataFrame({"rent_growth_4q": [1.0, 3.0, 5.0], "target": [1.0, 2.0, 3.0]})
    test = pd.DataFrame({"rent_growth_4q": [10000.0]})
    pipeline = make_ridge_pipeline(1.0)
    pipeline.fit(train[["rent_growth_4q"]], train.target)
    np.testing.assert_allclose(pipeline.named_steps["standardizer"].mean_, [3.0])
    assert pipeline.named_steps["standardizer"].mean_[0] != test.rent_growth_4q.mean()


def test_inner_splits_are_grouped_mature_and_overlap_purged() -> None:
    frame = _synthetic_frame(52)
    splits = make_inner_splits(frame, 110)
    assert len(splits) >= 2
    for validation_period, train, validation in splits:
        assert validation.period.eq(validation_period).all()
        assert validation.country.nunique() == 5
        assert train.period.nunique() >= 20
        assert all(
            pd.Period(period, freq="Q") < pd.Period(validation_period, freq="Q")
            for period in train.period
        )
        assert all(
            pd.Period(period, freq="Q") + 4 < pd.Period(validation_period, freq="Q")
            for period in train.period
        )
        cutoff = cutoff_timestamp(validation_period, 110)
        train_maturity = pd.to_datetime(train.target_maturity_at, utc=True)
        assert (train_maturity <= pd.Timestamp(cutoff).tz_convert("UTC")).all()


def test_alpha_fallback_is_one_when_inner_history_is_insufficient() -> None:
    alpha, fallback, inner, scores = select_alpha(_synthetic_frame(18), RIDGE_RENT_ONLY, 110)
    assert alpha == 1.0
    assert fallback
    assert len(inner) < 2
    assert set(scores) == set(ALPHA_GRID)


def test_alpha_tie_prefers_one_then_the_smaller_grid_value() -> None:
    frame = _synthetic_frame(52)
    frame["target_rent_growth_4q"] = 0.0
    alpha, fallback, inner, scores = select_alpha(frame, RIDGE_RENT_ONLY, 110)
    assert not fallback
    assert len(inner) >= 2
    assert scores == {value: pytest.approx(0.0) for value in ALPHA_GRID}
    assert alpha == 1.0


def test_outer_test_target_changes_do_not_change_fit_or_alpha() -> None:
    frame = _synthetic_frame(52).assign(cutoff_at="")
    _, assignments = generate_expanding_splits({"plus45": frame, "plus110": frame})
    test_period = assignments.loc[
        assignments.cutoff_policy.eq("plus110") & assignments.partition.eq("test"),
        "test_period",
    ].max()
    first, first_hyper, _ = predict_outer_split(frame, assignments, "plus110", test_period, set())
    changed = frame.copy()
    changed.loc[changed.period.eq(test_period), "target_rent_growth_4q"] += 1000
    second, second_hyper, _ = predict_outer_split(
        changed, assignments, "plus110", test_period, set()
    )
    for model in MODEL_NAMES:
        left = first[first.model.eq(model)].sort_values("country")
        right = second[second.model.eq(model)].sort_values("country")
        np.testing.assert_allclose(left.predicted_target, right.predicted_target)
    assert first_hyper == second_hyper
    assert not np.allclose(first.actual_target, second.actual_target)


def test_all_models_use_identical_outer_test_keys_and_predictions_are_unique() -> None:
    frame = _synthetic_frame(52).assign(cutoff_at="")
    _, assignments = generate_expanding_splits({"plus45": frame, "plus110": frame})
    test_period = assignments.loc[
        assignments.cutoff_policy.eq("plus110") & assignments.partition.eq("test"),
        "test_period",
    ].max()
    predictions, hyperparameters, _ = predict_outer_split(
        frame, assignments, "plus110", test_period, set()
    )
    assert set(predictions.model) == set(MODEL_NAMES)
    assert not predictions.duplicated(["model", "cutoff_policy", "country", "origin_quarter"]).any()
    assert predictions.groupby("model").size().nunique() == 1
    key_sets = [
        set(map(tuple, group[["country", "origin_quarter"]].to_numpy()))
        for _, group in predictions.groupby("model")
    ]
    assert all(keys == key_sets[0] for keys in key_sets[1:])
    ridge_diagnostics = pd.DataFrame(hyperparameters).set_index("model")
    assert (
        ridge_diagnostics.loc[RIDGE_RENT_ONLY, "training_key_count"]
        == ridge_diagnostics.loc[RIDGE_RENT_HPI_GDP, "training_key_count"]
    )
    assert (
        ridge_diagnostics.loc[RIDGE_RENT_ONLY, "training_rows"]
        == ridge_diagnostics.loc[RIDGE_RENT_HPI_GDP, "training_rows"]
    )


def test_metrics_match_independent_pooled_and_macro_examples() -> None:
    rows = []
    country_errors = {
        "AT": (1.0, 3.0),
        "CZ": (-2.0, 2.0),
        "DE": (0.5, -0.5),
        "HU": (4.0, 0.0),
        "PL": (-1.0, 1.0),
    }
    for policy in ("plus45", "plus110"):
        for country, errors in country_errors.items():
            for index, error in enumerate(errors):
                for model in MODEL_NAMES:
                    rows.append(
                        {
                            "country": country,
                            "origin_quarter": f"2020-Q{index + 1}",
                            "cutoff_policy": policy,
                            "model": model,
                            "paired_test_membership": True,
                            "forecast_error": error if model == PERSISTENCE else error / 2,
                        }
                    )
    metrics = calculate_metrics(pd.DataFrame(rows))
    pooled = metrics[
        metrics.evaluation_scope.eq("paired_cutoff")
        & metrics.cutoff_policy.eq("plus45")
        & metrics.model.eq(PERSISTENCE)
        & metrics.aggregation.eq("pooled")
    ].iloc[0]
    expected_errors = np.array([value for pair in country_errors.values() for value in pair])
    assert pooled.mae == pytest.approx(np.mean(np.abs(expected_errors)))
    assert pooled.rmse == pytest.approx(np.sqrt(np.mean(expected_errors**2)))
    country_maes = [np.mean(np.abs(pair)) for pair in country_errors.values()]
    country_rmses = [np.sqrt(np.mean(np.square(pair))) for pair in country_errors.values()]
    macro = metrics[
        metrics.evaluation_scope.eq("paired_cutoff")
        & metrics.cutoff_policy.eq("plus45")
        & metrics.model.eq(PERSISTENCE)
        & metrics.aggregation.eq("macro_country")
    ].iloc[0]
    assert macro.mae == pytest.approx(np.mean(country_maes))
    assert macro.rmse == pytest.approx(np.mean(country_rmses))
    pd.testing.assert_frame_equal(metrics, calculate_metrics(pd.DataFrame(rows)))


def test_phase41_artifacts_are_loaded_read_only() -> None:
    artifact_dir = Path("data/outputs/phase4_1")
    before = {
        name: sha256_file(artifact_dir / filename)
        for name, filename in {
            "features_plus45": "features_plus45.parquet",
            "features_plus110": "features_plus110.parquet",
            "split_assignments": "split_assignments.parquet",
            "paired_test_sample": "paired_test_sample.parquet",
        }.items()
    }
    frames, assignments, paired, recorded = load_phase41_artifacts(artifact_dir)
    after = {
        name: sha256_file(artifact_dir / filename)
        for name, filename in {
            "features_plus45": "features_plus45.parquet",
            "features_plus110": "features_plus110.parquet",
            "split_assignments": "split_assignments.parquet",
            "paired_test_sample": "paired_test_sample.parquet",
        }.items()
    }
    assert before == after
    assert len(paired) == 165
    assert len(assignments) == 12480
    assert set(frames) == {"plus45", "plus110"}
    assert recorded["features_plus45"] == before["features_plus45"]


def test_repeated_outer_predictions_are_equivalent() -> None:
    frame = _synthetic_frame(52).assign(cutoff_at="")
    _, assignments = generate_expanding_splits({"plus45": frame, "plus110": frame})
    test_period = assignments.loc[
        assignments.cutoff_policy.eq("plus45") & assignments.partition.eq("test"),
        "test_period",
    ].max()
    first, first_hyper, _ = predict_outer_split(frame, assignments, "plus45", test_period, set())
    second, second_hyper, _ = predict_outer_split(frame, assignments, "plus45", test_period, set())
    pd.testing.assert_frame_equal(first, second)
    assert first_hyper == second_hyper


def test_full_evaluation_preserves_phase41_input_artifacts(tmp_path: Path) -> None:
    artifact_dir = Path("data/outputs/phase4_1")
    filenames = (
        "features_plus45.parquet",
        "features_plus110.parquet",
        "split_assignments.parquet",
        "paired_test_sample.parquet",
        "backtesting_infrastructure_report.json",
    )
    before = {name: sha256_file(artifact_dir / name) for name in filenames}
    config = run_evaluation(artifact_dir, tmp_path / "phase4_2")
    after = {name: sha256_file(artifact_dir / name) for name in filenames}
    assert before == after
    assert config["primary_comparison"] == {
        "scope": "paired_cutoff",
        "rows_per_policy": 165,
        "quarters": 33,
    }
    predictions = pd.read_parquet(tmp_path / "phase4_2" / "predictions.parquet")
    assert len(predictions) == 1005
    metrics = pd.read_parquet(tmp_path / "phase4_2" / "metrics.parquet")
    primary = predictions[
        predictions.cutoff_policy.eq("plus110")
        & predictions.paired_test_membership
        & predictions.model.eq(PERSISTENCE)
    ]
    primary_error = primary.forecast_error.to_numpy()
    stored = metrics[
        metrics.evaluation_scope.eq("paired_cutoff")
        & metrics.cutoff_policy.eq("plus110")
        & metrics.aggregation.eq("pooled")
        & metrics.model.eq(PERSISTENCE)
    ].iloc[0]
    assert stored.mae == pytest.approx(np.mean(np.abs(primary_error)))
    assert stored.rmse == pytest.approx(np.sqrt(np.mean(primary_error**2)))


def _write_test_coverage_fixture(directory: Path) -> None:
    """Minimal frozen-size test partitions for loader checks, without local data."""
    frame = _synthetic_frame(34)
    paired = frame.loc[frame.period.ne("2010-Q1"), ["country", "period"]]
    paired.to_parquet(directory / "paired_test_sample.parquet", index=False)
    assignments = []
    for policy, days in (("plus45", 45), ("plus110", 110)):
        features = frame.assign(
            cutoff_days=days,
            cutoff_at=frame.period.map(lambda q, days=days: cutoff_timestamp(q, days).isoformat()),
        )
        features.to_parquet(directory / f"features_{policy}.parquet", index=False)
        keys = paired if days == 45 else frame[["country", "period"]]
        assignments.append(
            keys.rename(columns={"period": "origin_period"}).assign(
                cutoff_policy=policy, test_period=keys.period, partition="test"
            )
        )
    pd.concat(assignments).to_parquet(directory / "split_assignments.parquet", index=False)
    (directory / "backtesting_infrastructure_report.json").write_text("{}", encoding="utf-8")


def test_paired_loader_rejects_replaced_key_with_same_count(tmp_path: Path) -> None:
    _write_test_coverage_fixture(tmp_path)
    assert len(load_phase41_artifacts(tmp_path)[2]) == 165
    path = tmp_path / "paired_test_sample.parquet"
    paired = pd.read_parquet(path)
    paired.loc[0, "period"] = "2010-Q1"  # Valid only for +110
    paired.to_parquet(path, index=False)
    with pytest.raises(ForecastingDataError, match="intersection"):
        load_phase41_artifacts(tmp_path)


def test_paired_loader_rejects_one_sided_target_change(tmp_path: Path) -> None:
    _write_test_coverage_fixture(tmp_path)
    path = tmp_path / "features_plus45.parquet"
    frame = pd.read_parquet(path)
    frame.loc[5, "target_rent_growth_4q"] += 1
    frame.to_parquet(path, index=False)
    with pytest.raises(ForecastingDataError, match="actual targets"):
        load_phase41_artifacts(tmp_path)


def test_paired_loader_rejects_extra_plus45_test_row(tmp_path: Path) -> None:
    _write_test_coverage_fixture(tmp_path)
    path = tmp_path / "split_assignments.parquet"
    rows = pd.read_parquet(path)
    extra = rows.iloc[[0]].assign(origin_period="2009-Q4", test_period="2009-Q4")
    pd.concat([rows, extra]).to_parquet(path, index=False)
    with pytest.raises(ForecastingDataError, match="coverage for plus45"):
        load_phase41_artifacts(tmp_path)


@pytest.mark.parametrize(
    ("defect", "message"),
    [
        ("duplicate", "Duplicate test assignment"),
        ("eligibility", "ineligible row"),
        ("target", "artifact target disagrees"),
    ],
)
def test_invalid_pairing_stops_before_outer_fit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, defect: str, message: str
) -> None:
    _write_test_coverage_fixture(tmp_path)
    if defect == "duplicate":
        path = tmp_path / "split_assignments.parquet"
        rows = pd.read_parquet(path)
        pd.concat([rows, rows.tail(1)]).to_parquet(path, index=False)
    else:
        path = tmp_path / "paired_test_sample.parquet"
        paired = pd.read_parquet(path)
        if defect == "eligibility":
            paired["paired_test_eligible"] = True
            paired.loc[0, "paired_test_eligible"] = False
        else:
            paired["target_rent_growth_4q_plus110"] = 999.0
        paired.to_parquet(path, index=False)

    def unexpected_fit(*args: object) -> None:
        pytest.fail("Invalid pairing reached outer evaluation")

    monkeypatch.setattr("reii.forecasting.predict_outer_split", unexpected_fit)
    with pytest.raises(ForecastingDataError, match=message):
        run_evaluation(tmp_path, tmp_path / "results")
