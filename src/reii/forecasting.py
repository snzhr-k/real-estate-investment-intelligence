"""Phase 4.2 persistence and Ridge evaluation on accepted Phase 4.1 artifacts."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import sklearn
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from reii.backtesting import POLICIES, cutoff_timestamp, strict_overlap_kept

ALPHA_GRID = (0.1, 1.0, 10.0)
PERSISTENCE = "persistence"
RIDGE_RENT_ONLY = "ridge_rent_only"
RIDGE_RENT_HPI_GDP = "ridge_rent_hpi_gdp"
MODEL_FEATURES: dict[str, tuple[str, ...]] = {
    PERSISTENCE: ("rent_growth_4q",),
    RIDGE_RENT_ONLY: ("rent_growth_4q",),
    RIDGE_RENT_HPI_GDP: ("rent_growth_4q", "hpi_growth_4q", "gdp_growth"),
}
MODEL_NAMES = (PERSISTENCE, RIDGE_RENT_ONLY, RIDGE_RENT_HPI_GDP)
KEY_COLUMNS = ("country", "period")
TARGET = "target_rent_growth_4q"


class ForecastingDataError(ValueError):
    """An accepted Phase 4.1 artifact does not satisfy the Phase 4.2 contract."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _key_set(frame: pd.DataFrame, period_column: str = "period") -> set[tuple[str, str]]:
    return set(map(tuple, frame[["country", period_column]].to_numpy()))


def load_phase41_artifacts(
    artifact_dir: Path,
) -> tuple[dict[str, pd.DataFrame], pd.DataFrame, set[tuple[str, str]], dict[str, str]]:
    """Load and validate frozen Phase 4.1 inputs without modifying them."""
    paths = {
        "features_plus45": artifact_dir / "features_plus45.parquet",
        "features_plus110": artifact_dir / "features_plus110.parquet",
        "split_assignments": artifact_dir / "split_assignments.parquet",
        "paired_test_sample": artifact_dir / "paired_test_sample.parquet",
        "phase41_report": artifact_dir / "backtesting_infrastructure_report.json",
    }
    missing = [str(path) for path in paths.values() if not path.is_file()]
    if missing:
        raise ForecastingDataError(f"Missing accepted Phase 4.1 artifact(s): {missing}")
    hashes = {name: sha256_file(path) for name, path in paths.items()}
    feature_frames = {
        "plus45": pd.read_parquet(paths["features_plus45"]),
        "plus110": pd.read_parquet(paths["features_plus110"]),
    }
    assignments = pd.read_parquet(paths["split_assignments"])
    paired = pd.read_parquet(paths["paired_test_sample"])
    required_features = {
        "country",
        "period",
        "cutoff_at",
        "cutoff_days",
        TARGET,
        "rent_growth_4q",
        "hpi_growth_4q",
        "gdp_growth",
        "target_maturity_at",
        "complete_features",
    }
    for policy, frame in feature_frames.items():
        if not required_features.issubset(frame.columns):
            raise ForecastingDataError(f"{policy} feature frame lacks required columns")
        if frame.duplicated(list(KEY_COLUMNS)).any():
            raise ForecastingDataError(f"{policy} feature frame has duplicate country-quarter keys")
        if not frame.cutoff_days.eq(POLICIES[policy]).all():
            raise ForecastingDataError(f"{policy} feature frame has a conflicting cutoff")
    expected_assignment_columns = {
        "cutoff_policy",
        "test_period",
        "country",
        "origin_period",
        "partition",
    }
    if not expected_assignment_columns.issubset(assignments.columns):
        raise ForecastingDataError("Phase 4.1 split assignments have an unexpected schema")
    if not set(assignments.cutoff_policy).issubset(POLICIES):
        raise ForecastingDataError("Phase 4.1 assignments contain an unknown cutoff policy")
    if not set(KEY_COLUMNS).issubset(paired.columns):
        raise ForecastingDataError("Paired test artifact lacks country-quarter keys")
    paired_keys = _key_set(paired)
    if len(paired_keys) != len(paired) or len(paired_keys) != 165:
        raise ForecastingDataError("Paired test artifact does not contain 165 unique origin keys")
    # The frozen pilot has one extra +110 test quarter. Validate both sides
    # before fitting, even when counts and per-model coverage look correct.
    test = assignments.loc[assignments.partition.eq("test")]
    if not test.origin_period.eq(test.test_period).fillna(False).all():
        raise ForecastingDataError("Test assignments do not match their origin quarter")
    if test.duplicated(["cutoff_policy", "country", "origin_period"]).any():
        raise ForecastingDataError("Duplicate test assignment in frozen coverage")
    test_keys = {
        policy: _key_set(test.loc[test.cutoff_policy.eq(policy)], "origin_period")
        for policy in POLICIES
    }
    if paired_keys != test_keys["plus45"] & test_keys["plus110"]:
        raise ForecastingDataError("Paired test keys differ from the test assignment intersection")
    for policy, expected_quarters in (("plus45", 33), ("plus110", 34)):
        keys = test_keys[policy]
        quarters = {period for _, period in keys}
        if len(quarters) != expected_quarters or keys != {
            (country, period) for country in ("AT", "CZ", "DE", "HU", "PL") for period in quarters
        }:
            raise ForecastingDataError(f"Unexpected frozen test coverage for {policy}")
    if (
        "paired_test_eligible" in paired
        and not paired.paired_test_eligible.eq(True).fillna(False).all()
    ):
        raise ForecastingDataError("Paired test artifact includes an ineligible row")
    index = pd.MultiIndex.from_frame(paired[list(KEY_COLUMNS)])
    targets = [
        frame.set_index(list(KEY_COLUMNS))[TARGET].reindex(index).to_numpy(dtype=float)
        for frame in feature_frames.values()
    ]
    if not np.isfinite(targets).all() or not np.array_equal(targets[0], targets[1]):
        raise ForecastingDataError(
            "Paired actual targets must be finite and identical across policies"
        )
    for policy in POLICIES:
        column = f"{TARGET}_{policy}"
        if column in paired and not np.array_equal(
            paired[column].to_numpy(dtype=float), targets[0]
        ):
            raise ForecastingDataError(f"Paired artifact target disagrees with {policy} actuals")
    return feature_frames, assignments, paired_keys, hashes


def make_ridge_pipeline(alpha: float) -> Pipeline:
    """Create training-fitted standardization followed by Ridge with intercept."""
    if alpha not in ALPHA_GRID:
        raise ValueError(f"Unsupported Ridge alpha {alpha}; approved grid is {ALPHA_GRID}")
    return Pipeline(
        [
            ("standardizer", StandardScaler()),
            ("ridge", Ridge(alpha=alpha, fit_intercept=True)),
        ]
    )


def _mature_by(frame: pd.DataFrame, cutoff: Any) -> pd.Series:
    maturity = pd.to_datetime(frame.target_maturity_at, errors="coerce", utc=True)
    cutoff_utc = pd.Timestamp(cutoff).tz_convert("UTC")
    return maturity.notna() & maturity.le(cutoff_utc)


def make_inner_splits(
    outer_training_rows: pd.DataFrame, cutoff_days: int, minimum_training_quarters: int = 20
) -> list[tuple[str, pd.DataFrame, pd.DataFrame]]:
    """Build inner expanding splits only from rows assigned to the outer train set."""
    if minimum_training_quarters != 20:
        raise ValueError("Phase 4.2 fixes the inner training gate at 20 distinct quarters")
    splits: list[tuple[str, pd.DataFrame, pd.DataFrame]] = []
    if outer_training_rows.empty:
        return splits
    periods = sorted(outer_training_rows.period.unique(), key=lambda p: pd.Period(p, freq="Q"))
    for validation_period in periods:
        validation_cutoff = cutoff_timestamp(validation_period, cutoff_days)
        validation = outer_training_rows[outer_training_rows.period.eq(validation_period)]
        prior = outer_training_rows[
            outer_training_rows.period.map(lambda period: pd.Period(period, freq="Q"))
            < pd.Period(validation_period, freq="Q")
        ]
        mature_train = prior.loc[_mature_by(prior, validation_cutoff)]
        train = mature_train.loc[
            mature_train.period.map(
                lambda period, validation_period=validation_period: strict_overlap_kept(
                    period, validation_period
                )
            )
        ]
        if train.period.nunique() >= minimum_training_quarters and not validation.empty:
            splits.append((validation_period, train, validation))
    return splits


def select_alpha(
    outer_training_rows: pd.DataFrame,
    model: str,
    cutoff_days: int,
) -> tuple[float, bool, list[dict[str, Any]], dict[float, float | None]]:
    """Select alpha by inner expanding-window pooled MAE or apply the fixed fallback."""
    if model not in (RIDGE_RENT_ONLY, RIDGE_RENT_HPI_GDP):
        raise ValueError(f"Alpha selection is not defined for {model}")
    features = MODEL_FEATURES[model]
    inner_splits = make_inner_splits(outer_training_rows, cutoff_days)
    records: list[dict[str, Any]] = []
    absolute_errors: dict[float, list[float]] = {alpha: [] for alpha in ALPHA_GRID}
    for validation_period, train, validation in inner_splits:
        if (
            train[list(features)].isna().any().any()
            or validation[list(features)].isna().any().any()
        ):
            raise ForecastingDataError("Inner split contains a missing approved predictor")
        alpha_errors: dict[str, float] = {}
        for alpha in ALPHA_GRID:
            pipeline = make_ridge_pipeline(alpha)
            pipeline.fit(train[list(features)], train[TARGET])
            predicted = pipeline.predict(validation[list(features)])
            errors = np.abs(validation[TARGET].to_numpy(dtype=float) - predicted)
            absolute_errors[alpha].extend(errors.tolist())
            alpha_errors[str(alpha)] = float(errors.mean())
        records.append(
            {
                "inner_validation_period": validation_period,
                "training_rows": len(train),
                "training_quarters": int(train.period.nunique()),
                "validation_rows": len(validation),
                "alpha_mae": alpha_errors,
            }
        )
    candidate_mae = {
        alpha: (float(np.mean(errors)) if errors else None)
        for alpha, errors in absolute_errors.items()
    }
    fallback = len(inner_splits) < 2
    if fallback:
        return 1.0, True, records, candidate_mae
    best_mae = min(value for value in candidate_mae.values() if value is not None)
    tied = [
        alpha
        for alpha, value in candidate_mae.items()
        if value is not None and math.isclose(value, best_mae, rel_tol=1e-12, abs_tol=1e-12)
    ]
    alpha = min(tied, key=lambda value: (value != 1.0, value))
    return alpha, False, records, candidate_mae


def _fetch_assignment_rows(
    feature_frame: pd.DataFrame,
    assignment_rows: pd.DataFrame,
    policy: str,
    test_period: str,
    partition: str,
) -> pd.DataFrame:
    rows = assignment_rows[
        assignment_rows.cutoff_policy.eq(policy)
        & assignment_rows.test_period.eq(test_period)
        & assignment_rows.partition.eq(partition)
    ]
    if rows.duplicated(["country", "origin_period"]).any():
        raise ForecastingDataError(f"Duplicate {partition} assignment for {policy}/{test_period}")
    result = rows.merge(
        feature_frame,
        left_on=["country", "origin_period"],
        right_on=["country", "period"],
        how="left",
        validate="one_to_one",
    )
    if result.period.isna().any():
        raise ForecastingDataError("A split assignment has no corresponding feature row")
    return result


def _assert_outer_split(
    train: pd.DataFrame, test: pd.DataFrame, test_period: str, cutoff_days: int
) -> None:
    if test.empty:
        raise ForecastingDataError("An eligible outer split has no assigned test rows")
    if not test.period.eq(test_period).all():
        raise ForecastingDataError("Outer test assignments do not match their quarter")
    if train.empty or train.period.nunique() < 20:
        raise ForecastingDataError("Outer split violates its 20-quarter mature training gate")
    cutoff = cutoff_timestamp(test_period, cutoff_days)
    if not _mature_by(train, cutoff).all():
        raise ForecastingDataError("Outer train assignment contains an immature label")
    if not train.period.map(lambda period: strict_overlap_kept(period, test_period)).all():
        raise ForecastingDataError("Outer train assignment violates the strict overlap purge")
    if not train.complete_features.all() or not test.complete_features.all():
        raise ForecastingDataError("An assigned model row is incomplete")
    if train[TARGET].isna().any() or test[TARGET].isna().any():
        raise ForecastingDataError("An assigned model row has a missing target")


def predict_outer_split(
    feature_frame: pd.DataFrame,
    assignment_rows: pd.DataFrame,
    policy: str,
    test_period: str,
    paired_keys: set[tuple[str, str]],
) -> tuple[pd.DataFrame, list[dict[str, Any]], list[dict[str, Any]]]:
    """Fit and predict all approved configurations for one accepted outer split."""
    cutoff_days = POLICIES[policy]
    train = _fetch_assignment_rows(feature_frame, assignment_rows, policy, test_period, "train")
    test = _fetch_assignment_rows(feature_frame, assignment_rows, policy, test_period, "test")
    _assert_outer_split(train, test, test_period, cutoff_days)
    train_keys = _key_set(train, "origin_period")
    split_diagnostics: list[dict[str, Any]] = []
    inner_diagnostics: list[dict[str, Any]] = []
    prediction_rows: list[dict[str, Any]] = []
    for model in MODEL_NAMES:
        selected_alpha = None
        used_fallback = False
        if model == PERSISTENCE:
            predictions = test.rent_growth_4q.to_numpy(dtype=float)
        else:
            alpha, used_fallback, inner_records, candidate_mae = select_alpha(
                train, model, cutoff_days
            )
            selected_alpha = alpha
            pipeline = make_ridge_pipeline(alpha)
            features = MODEL_FEATURES[model]
            pipeline.fit(train[list(features)], train[TARGET])
            predictions = pipeline.predict(test[list(features)])
            for record in inner_records:
                inner_diagnostics.append(
                    {
                        "cutoff_policy": policy,
                        "outer_test_period": test_period,
                        "model": model,
                        **record,
                    }
                )
            split_diagnostics.append(
                {
                    "cutoff_policy": policy,
                    "outer_test_period": test_period,
                    "model": model,
                    "selected_alpha": alpha,
                    "alpha_fallback_used": used_fallback,
                    "inner_eligible_validation_quarters": len(inner_records),
                    "candidate_inner_mae": {
                        str(key): value for key, value in candidate_mae.items()
                    },
                    "training_rows": len(train),
                    "training_quarters": int(train.period.nunique()),
                    "training_key_count": len(train_keys),
                }
            )
        if len(predictions) != len(test):
            raise ForecastingDataError(
                "Model returned a different number of rows than the test set"
            )
        for row, predicted in zip(test.itertuples(index=False), predictions, strict=True):
            actual = float(getattr(row, TARGET))
            error = float(predicted - actual)
            prediction_rows.append(
                {
                    "country": row.country,
                    "origin_quarter": row.period,
                    "forecast_cutoff": row.cutoff_at,
                    "outer_test_quarter": test_period,
                    "cutoff_policy": policy,
                    "model": model,
                    "actual_target": actual,
                    "predicted_target": float(predicted),
                    "forecast_error": error,
                    "absolute_error": abs(error),
                    "selected_alpha": selected_alpha,
                    "alpha_fallback_used": used_fallback,
                    "training_rows": len(train),
                    "training_quarters": int(train.period.nunique()),
                    "paired_test_membership": (row.country, row.period) in paired_keys,
                }
            )
    prediction_frame = pd.DataFrame(prediction_rows)
    key_columns = ["model", "cutoff_policy", "country", "origin_quarter"]
    if prediction_frame.duplicated(key_columns).any():
        raise ForecastingDataError("Predictions are not unique by model/policy/country/origin")
    model_keys = {
        model: set(
            map(
                tuple,
                prediction_frame.loc[
                    prediction_frame.model.eq(model), ["country", "origin_quarter"]
                ].to_numpy(),
            )
        )
        for model in MODEL_NAMES
    }
    if len({frozenset(keys) for keys in model_keys.values()}) != 1:
        raise ForecastingDataError("Approved configurations used different outer test keys")
    return prediction_frame, split_diagnostics, inner_diagnostics


def _metric_row(
    predictions: pd.DataFrame,
    scope: str,
    policy: str,
    model: str,
    aggregation: str,
    country: str | None,
) -> dict[str, Any]:
    values = predictions[
        predictions.model.eq(model)
        & predictions.cutoff_policy.eq(policy)
        & (predictions.paired_test_membership if scope == "paired_cutoff" else True)
    ]
    if aggregation == "country":
        values = values[values.country.eq(country)]
    error = values.forecast_error.to_numpy(dtype=float)
    return {
        "evaluation_scope": scope,
        "cutoff_policy": policy,
        "model": model,
        "aggregation": aggregation,
        "country": country,
        "observation_count": len(values),
        "country_count": int(values.country.nunique()),
        "mae": float(np.mean(np.abs(error))) if len(error) else None,
        "rmse": float(np.sqrt(np.mean(np.square(error)))) if len(error) else None,
    }


def calculate_metrics(predictions: pd.DataFrame) -> pd.DataFrame:
    """Calculate pooled, country and macro-country descriptive metrics."""
    rows: list[dict[str, Any]] = []
    scopes = (
        ("paired_cutoff", "plus45"),
        ("paired_cutoff", "plus110"),
        ("full_plus110", "plus110"),
    )
    countries = sorted(predictions.country.unique())
    for scope, policy in scopes:
        for model in MODEL_NAMES:
            rows.append(_metric_row(predictions, scope, policy, model, "pooled", None))
            country_rows = [
                _metric_row(predictions, scope, policy, model, "country", country)
                for country in countries
            ]
            rows.extend(country_rows)
            present = [row for row in country_rows if row["observation_count"]]
            rows.append(
                {
                    "evaluation_scope": scope,
                    "cutoff_policy": policy,
                    "model": model,
                    "aggregation": "macro_country",
                    "country": None,
                    "observation_count": int(sum(row["observation_count"] for row in present)),
                    "country_count": len(present),
                    "mae": float(np.mean([row["mae"] for row in present])) if present else None,
                    "rmse": float(np.mean([row["rmse"] for row in present])) if present else None,
                }
            )
    metrics = pd.DataFrame(rows)
    comparison_cols = ["evaluation_scope", "cutoff_policy", "aggregation", "country"]
    lookup = metrics.set_index(comparison_cols + ["model"])
    for index, row in metrics.iterrows():
        if row.model == PERSISTENCE:
            continue
        baseline = lookup.loc[tuple(row[col] for col in comparison_cols) + (PERSISTENCE,)]
        metrics.loc[index, "mae_improvement_vs_persistence"] = baseline.mae - row.mae
        metrics.loc[index, "mae_improvement_pct_vs_persistence"] = (
            (baseline.mae - row.mae) / baseline.mae * 100 if baseline.mae else None
        )
        metrics.loc[index, "rmse_improvement_vs_persistence"] = baseline.rmse - row.rmse
        metrics.loc[index, "rmse_improvement_pct_vs_persistence"] = (
            (baseline.rmse - row.rmse) / baseline.rmse * 100 if baseline.rmse else None
        )
        if row.model == RIDGE_RENT_HPI_GDP:
            rent_only = lookup.loc[tuple(row[col] for col in comparison_cols) + (RIDGE_RENT_ONLY,)]
            metrics.loc[index, "mae_improvement_ridge_b_over_a"] = rent_only.mae - row.mae
            metrics.loc[index, "mae_improvement_pct_ridge_b_over_a"] = (
                (rent_only.mae - row.mae) / rent_only.mae * 100 if rent_only.mae else None
            )
            metrics.loc[index, "rmse_improvement_ridge_b_over_a"] = rent_only.rmse - row.rmse
            metrics.loc[index, "rmse_improvement_pct_ridge_b_over_a"] = (
                (rent_only.rmse - row.rmse) / rent_only.rmse * 100 if rent_only.rmse else None
            )
    return metrics


def run_evaluation(
    artifact_dir: Path = Path("data/outputs/phase4_1"),
    output_dir: Path = Path("data/outputs/phase4_2"),
) -> dict[str, Any]:
    """Run the approved Phase 4.2 models and write local experimental artifacts."""
    feature_frames, assignments, paired_keys, input_hashes = load_phase41_artifacts(artifact_dir)
    all_predictions: list[pd.DataFrame] = []
    hyperparameters: list[dict[str, Any]] = []
    inner_diagnostics: list[dict[str, Any]] = []
    for policy, frame in feature_frames.items():
        periods = sorted(
            assignments.loc[
                assignments.cutoff_policy.eq(policy) & assignments.partition.eq("test"),
                "test_period",
            ].unique(),
            key=lambda period: pd.Period(period, freq="Q"),
        )
        for test_period in periods:
            predictions, split_rows, inner_rows = predict_outer_split(
                frame, assignments, policy, test_period, paired_keys
            )
            all_predictions.append(predictions)
            hyperparameters.extend(split_rows)
            inner_diagnostics.extend(inner_rows)
    prediction_frame = pd.concat(all_predictions, ignore_index=True)
    metrics = calculate_metrics(prediction_frame)
    phase41_report = json.loads(
        (artifact_dir / "backtesting_infrastructure_report.json").read_text(encoding="utf-8")
    )
    for policy in POLICIES:
        policy_predictions = prediction_frame[prediction_frame.cutoff_policy.eq(policy)]
        if policy_predictions.duplicated(["model", "country", "origin_quarter"]).any():
            raise ForecastingDataError(f"Duplicate out-of-sample prediction in {policy}")
        for model in MODEL_NAMES:
            keys = _key_set(
                policy_predictions[policy_predictions.model.eq(model)], "origin_quarter"
            )
            if keys != _key_set(policy_predictions, "origin_quarter"):
                raise ForecastingDataError(f"{model} test key coverage differs under {policy}")
            paired_predictions = policy_predictions.loc[
                policy_predictions.model.eq(model) & policy_predictions.paired_test_membership
            ]
            if _key_set(paired_predictions, "origin_quarter") != paired_keys:
                raise ForecastingDataError(f"{model} paired test keys differ under {policy}")
    full_rows = prediction_frame[
        prediction_frame.cutoff_policy.eq("plus110") & prediction_frame.model.eq(PERSISTENCE)
    ]
    if len(full_rows) != 170:
        raise ForecastingDataError("Full +110 evaluation does not contain 170 test rows")
    output_dir.mkdir(parents=True, exist_ok=True)
    prediction_frame.to_parquet(output_dir / "predictions.parquet", index=False)
    metrics.to_parquet(output_dir / "metrics.parquet", index=False)
    pd.DataFrame(hyperparameters).to_parquet(
        output_dir / "split_hyperparameters.parquet", index=False
    )
    pd.DataFrame(inner_diagnostics).to_parquet(
        output_dir / "inner_validation_diagnostics.parquet", index=False
    )
    config: dict[str, Any] = {
        "phase": "4.2",
        "evaluation_label": "delay-adjusted pseudo-real-time evaluation",
        "target": TARGET,
        "target_definition": "100 * ln(R[t+4] / R[t])",
        "units": "target log-growth percentage points",
        "countries": ["AT", "CZ", "DE", "HU", "PL"],
        "frequency": "quarterly",
        "rent_measure": "arithmetic mean of the three monthly HICP actual-rent observations",
        "source_selectors": {
            "rent": "prc_hicp_minr / I25 / CP0411",
            "hpi": "prc_hpi_q / I25_Q / TOTAL",
            "gdp": "namq_10_gdp / B1GQ / CLV_PCH_SM / SCA",
        },
        "feature_definitions": {
            "rent_growth_4q": "100 * ln(R[t] / R[t-4])",
            "hpi_growth_4q": "100 * ln(H[q] / H[q-4]) at latest HPI quarter eligible at the row cutoff",
            "gdp_growth": "selected Eurostat real GDP year-on-year percent change",
        },
        "models": {
            PERSISTENCE: {
                "formula": "prediction = rent_growth_4q",
                "features": list(MODEL_FEATURES[PERSISTENCE]),
            },
            RIDGE_RENT_ONLY: {"features": list(MODEL_FEATURES[RIDGE_RENT_ONLY]), "intercept": True},
            RIDGE_RENT_HPI_GDP: {
                "features": list(MODEL_FEATURES[RIDGE_RENT_HPI_GDP]),
                "intercept": True,
            },
        },
        "ridge": {
            "estimator": "sklearn.linear_model.Ridge",
            "scaler": "sklearn.preprocessing.StandardScaler fitted within each training split",
            "alpha_grid": list(ALPHA_GRID),
            "selection_metric": "inner pooled MAE",
            "inner_minimum_training_quarters": 20,
            "inner_minimum_eligible_validation_quarters": 2,
            "fallback_alpha": 1.0,
            "tie_break": "prefer alpha 1.0, then smaller alpha",
        },
        "cutoffs_days": POLICIES,
        "primary_comparison": {
            "scope": "paired_cutoff",
            "rows_per_policy": len(paired_keys),
            "quarters": len({period for _, period in paired_keys}),
        },
        "full_plus110": {
            "eligible_test_rows": len(full_rows),
            "paired_test_rows": len(paired_keys),
        },
        "phase41_input_sha256": input_hashes,
        "phase41_source_provenance": phase41_report.get("input_metadata", {}),
        "scikit_learn_version": sklearn.__version__,
        "counts": {
            "predictions": len(prediction_frame),
            "outer_splits": int(
                prediction_frame[["cutoff_policy", "outer_test_quarter"]].drop_duplicates().shape[0]
            ),
            "hyperparameter_rows": len(hyperparameters),
            "inner_validation_diagnostic_rows": len(inner_diagnostics),
        },
        "limitations": [
            "Availability dates are assumed rather than verified observation-level historical release dates.",
            "Feature and target values are latest revised and may contain revision leakage.",
            "Pre-2026 HICP actual-rent values carry retrospective ECOICOP v2 classification.",
            "Adjacent four-quarter test targets overlap and observations are dependent.",
            "Cutoff policies have different training histories, including at the first common test quarter.",
            "The target spans four quarters from reference quarter t, not four full quarters from delayed issuance.",
        ],
    }
    (output_dir / "experiment_config.json").write_text(
        json.dumps(config, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return config


def main(argv: Iterable[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact-dir", type=Path, default=Path("data/outputs/phase4_1"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/outputs/phase4_2"))
    args = parser.parse_args(argv)
    print(json.dumps(run_evaluation(args.artifact_dir, args.output_dir), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
