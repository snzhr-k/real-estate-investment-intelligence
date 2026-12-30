"""Tests for the isolated Phase 4.3B comparison."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from test_forecasting import _synthetic_frame

from reii import forest as f
from reii import robustness as r
from reii.forecasting import ForecastingDataError


def split():
    frame = _synthetic_frame(25).assign(cutoff_at="synthetic", cutoff_days=45)
    q = frame.period.max()
    return frame.iloc[:100].copy(), frame.loc[frame.period.eq(q)].copy(), q


def test_fixed_configuration_and_allowlist(monkeypatch):
    expected = {
        "n_estimators": 300,
        "max_depth": 2,
        "min_samples_leaf": 5,
        "min_samples_split": 10,
        "max_features": 1.0,
        "bootstrap": True,
        "random_state": 43,
        "criterion": "squared_error",
        "n_jobs": 1,
    }
    assert f.PARAMS == expected
    train, test, q = split()
    fit = f.RandomForestRegressor.fit
    seen = []

    def audit(self, x, y):
        assert tuple(x.columns) == ("rent_growth_4q", "hpi_growth_4q", "gdp_growth")
        assert all(self.get_params()[k] == v for k, v in expected.items())
        pd.testing.assert_series_equal(y, train[f.fc.TARGET])
        assert set(x.index).isdisjoint(test.index)
        seen.append(self)
        return fit(self, x, y)

    monkeypatch.setattr(f.RandomForestRegressor, "fit", audit)
    first, diag = f.fit_split(train, test, "plus45", q, {("DE", q)})
    test[f.fc.TARGET] += 500
    test["target_maturity_at"] = "2099-01-01"
    second, changed = f.fit_split(train, test, "plus45", q, {("DE", q)})
    assert len(seen) == 2 and seen[0] is not seen[1]
    assert first.loc[first.paired_test_membership, "country"].tolist() == ["DE"]
    np.testing.assert_array_equal(first.predicted_target, second.predicted_target)
    assert diag["test_mae"] != changed["test_mae"]
    assert diag["min_leaf_support"] >= 5
    assert diag["train_mae"] == changed["train_mae"]
    assert sum(v for k, v in diag.items() if k.startswith("importance_")) == pytest.approx(1)


@pytest.mark.parametrize("reason", ["immature", "overlap", "20-quarter"])
def test_temporal_gates(reason):
    train, test, q = split()
    if reason == "immature":
        train.loc[0, "target_maturity_at"] = "2099-12-31"
    elif reason == "overlap":
        train.loc[0, "period"] = str(pd.Period(q, freq="Q") - 4).replace("Q", "-Q")
    else:
        train = train.iloc[5:]
    with pytest.raises(ForecastingDataError, match=reason):
        f.fit_split(train, test, "plus45", q, set())


def predictions():
    rows = []
    for model in (*f.fc.MODEL_NAMES, f.RF):
        for (c, q), e in zip(
            [("DE", "2020-Q1"), ("PL", "2020-Q1"), ("PL", "2020-Q2")],
            [1, -3, 2] if model == f.RF else [2, -2, 4],
            strict=True,
        ):
            rows.append(
                {
                    "scenario": "base",
                    "cutoff_policy": "plus110",
                    "model": model,
                    "sample": "paired",
                    "country": c,
                    "origin_quarter": q,
                    "actual_target": 1.0,
                    "forecast_cutoff": q,
                    "predicted_target": 1.0 + e,
                    "forecast_error": e,
                    "absolute_error": abs(e),
                    "training_rows": 100,
                    "training_quarters": 20,
                    "paired_test_membership": True,
                }
            )
    return pd.DataFrame(rows)


@pytest.mark.parametrize(
    ("column", "value"),
    [
        ("country", "HU"),
        ("actual_target", 12),
        ("paired_test_membership", False),
        ("training_rows", 99),
    ],
)
def test_comparison_requires_exact_ridge_keys_and_truth(column, value):
    data = predictions()
    f.verify_matches(data)
    data.loc[data.index[-1], column] = value
    with pytest.raises(ValueError, match="Unmatched"):
        f.verify_matches(data)


def test_absent_policy_gets_no_predictions_or_pairs():
    frame = _synthetic_frame(26)
    frames = {
        "plus110": frame.assign(cutoff_days=110),
        "plus45": frame.assign(cutoff_days=45, complete_features=False),
    }
    summary, assignments = f.bt.generate_expanding_splits(frames)
    assert not r.validate_scenario(frames, assignments)
    assert not summary.loc[summary.cutoff_policy.eq("plus45"), "eligible_split"].any()
    assert set(assignments.cutoff_policy) == {"plus110"}
    data = predictions()
    strict = data.assign(scenario="strict_hicp45", paired_test_membership=False)
    combined = pd.concat([data, strict], ignore_index=True)
    matched = f.matched_samples(combined, combined.loc[combined.model.ne(f.RF)])
    observed = matched.loc[matched.scenario.eq("strict_hicp45")]
    assert len(observed) == len(data) and not observed.paired_test_membership.any()
    assert set(observed.cutoff_policy) == {"plus110"}


def test_pooled_macro_and_paired_wins():
    data = predictions()
    table = f.metric_table(data, ["sample", "cutoff_policy"])
    forest = table.loc[table.model.eq(f.RF)]
    pooled = forest.loc[forest.aggregation.eq("pooled")].iloc[0]
    assert pooled.mae == 2 and pooled.rmse == pytest.approx(np.sqrt(14 / 3))
    assert pooled.bias == 0 and pooled.median_ae == 2
    macro = forest.loc[forest.aggregation.eq("macro")].iloc[0]
    assert macro.mae == 1.75 and macro.rmse == pytest.approx((1 + np.sqrt(6.5)) / 2)
    diff = f.comparisons(data, table)
    row = diff.loc[diff.aggregation.eq("pooled")].iloc[0]
    assert row.mae_gain_pct == pytest.approx(25)
    assert row.lower_absolute_error == 2 and row.lower_absolute_error_pct == pytest.approx(200 / 3)
    assert row.lower_quarter_rmse == 1
    contrib, sensitivity = f.extreme_errors(data, 1)
    assert contrib.loc[contrib.reference.eq(f.B), "rmse_gain"].sum() == pytest.approx(
        np.sqrt(8) - np.sqrt(14 / 3)
    )
    assert sensitivity.remaining_mae_gain.eq(0).all()


def test_bootstrap_preserves_paired_predictions():
    data = predictions().query("model!=@f.A")
    args = {"candidate": f.RF, "references": (f.B, f.P)}
    draws = r.block_differences(data, 2, draws=20, **args)
    assert set(draws.reference) == {f.B, f.P}
    assert draws.low.equals(draws.high)
    assert draws.loc[draws.metric.eq("mae"), "low"].to_numpy() == pytest.approx(2 / 3)
    with pytest.raises(ValueError, match="paired"):
        r.block_differences(data.iloc[1:], 2, **args)


def test_changed_hashes_rejected_before_scoring(tmp_path: Path):
    for name in ("phase4_1", "phase4_2", "phase4_3a"):
        folder = tmp_path / "outputs" / name
        folder.mkdir(parents=True)
        (folder / "predictions.parquet").write_bytes(b"accepted")
    hashes = f.protected_hashes(tmp_path)
    assert len(hashes) == 3
    (tmp_path / "manifest.json").write_text('{"input_sha256": {}}')
    with pytest.raises(ValueError, match="changed"):
        f.analyze(tmp_path, tmp_path)
    assert hashes == f.protected_hashes(tmp_path)


def test_real_accepted_hashes_unchanged_by_split():
    data = Path("data")
    old = data / "outputs/phase4_3a"
    if not (old / "manifest.json").exists():
        pytest.skip("Offline experimental artifacts unavailable")
    before = f.protected_hashes(data)
    with pytest.raises(FileExistsError):
        f.generate(data, old)
    frames, assigned, paired, _ = f.fc.load_phase41_artifacts(data / "outputs/phase4_1")
    q = min(q for _, q in paired)
    train, test = [
        f.fc._fetch_assignment_rows(frames["plus110"], assigned, "plus110", q, part)
        for part in ("train", "test")
    ]
    rows, diag = f.fit_split(train, test, "plus110", q, paired)
    assert (diag["training_rows"], diag["training_quarters"]) == (105, 21)
    assert rows.paired_test_membership.all()
    assert before == f.protected_hashes(data)
