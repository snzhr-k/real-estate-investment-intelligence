"""Phase 4.3B. Exploratory delay-adjusted pseudo-real-time forest comparison."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
from importlib.metadata import version
from pathlib import Path
from types import MappingProxyType

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

from reii import backtesting as bt
from reii import forecasting as fc
from reii import robustness as r
from reii.robustness import POLICY, A, B, P, Q

RF = "random_forest"
FEATURES = fc.MODEL_FEATURES[B]
PARAMS = MappingProxyType(
    {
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
)
ROOT = Path("data/outputs/phase4_3b")
SPLIT = ["scenario", POLICY, Q]
MEASURES = ["mae", "rmse", "median_ae", "bias"]


def protected_hashes(data: Path) -> dict[str, str]:
    hashes = r.input_hashes(data)
    for path in sorted((data / "outputs/phase4_3a").rglob("*")):
        if path.is_file() and not path.name.startswith("."):
            hashes[str(path.relative_to(data))] = fc.sha256_file(path)
    return hashes


def key_hash(frame: pd.DataFrame) -> str:
    keys = sorted(fc._key_set(frame))
    return hashlib.sha256(json.dumps(keys).encode()).hexdigest()


def fit_split(
    train: pd.DataFrame, test: pd.DataFrame, policy: str, quarter: str, paired: set
) -> tuple[pd.DataFrame, dict]:
    """Fit on mature training rows only. Actual outer outcomes enter scoring after prediction."""
    fc._assert_outer_split(train, test, quarter, bt.POLICIES[policy])
    if len(train) < max(PARAMS["min_samples_split"], 2 * PARAMS["min_samples_leaf"]):
        raise ValueError("Insufficient forest training rows")
    x, future = train[list(FEATURES)], test[list(FEATURES)]
    y = train[fc.TARGET]
    if not all(np.isfinite(v.to_numpy()).all() for v in (x, y, future)):
        raise ValueError("Nonfinite forest input")
    model = RandomForestRegressor(**PARAMS).fit(x, y)
    forecast = model.predict(future)
    fitted_error = model.predict(x) - y.to_numpy()
    errors = forecast - test[fc.TARGET].to_numpy()
    counts = {"training_rows": len(train), "training_quarters": train.period.nunique()}
    rows = pd.DataFrame(
        {
            "country": test.country,
            Q: quarter,
            POLICY: policy,
            "forecast_cutoff": test.cutoff_at,
            "model": RF,
            "predicted_target": forecast,
            "actual_target": test[fc.TARGET],
            "forecast_error": errors,
            "absolute_error": np.abs(errors),
            "paired_test_membership": [(c, quarter) in paired for c in test.country],
            **counts,
        }
    )
    diag = {
        POLICY: policy,
        Q: quarter,
        **counts,
        "test_rows": len(test),
        "train_keys_sha256": key_hash(train),
        "test_keys_sha256": key_hash(test),
        "train_mae": np.abs(fitted_error).mean(),
        "train_rmse": np.sqrt(np.mean(fitted_error**2)),
        "test_mae": np.abs(errors).mean(),
        "test_rmse": np.sqrt(np.mean(errors**2)),
        "train_min": y.min(),
        "train_max": y.max(),
        "min_leaf_support": min(
            tree.tree_.n_node_samples[tree.tree_.children_left == -1].min()
            for tree in model.estimators_
        ),
        **{f"importance_{k}": v for k, v in zip(FEATURES, model.feature_importances_, strict=True)},
    }
    return rows, diag


def verify_matches(pred: pd.DataFrame) -> None:
    """Require one forecast per model and key, with the same truth and split metadata."""
    index = [*SPLIT, "country"]
    fields = [
        "actual_target",
        "forecast_cutoff",
        "training_rows",
        "training_quarters",
        "paired_test_membership",
    ]

    def aligned(model: str) -> pd.DataFrame:
        return (
            pred.loc[pred.model.eq(model)]
            .set_index(index, verify_integrity=True)[fields]
            .sort_index()
        )

    if set(pred.model) != {*fc.MODEL_NAMES, RF}:
        raise ValueError("Incomplete model set")
    ref = aligned(B)
    for m in (P, A, RF):
        if not ref.equals(aligned(m)):
            raise ValueError(f"Unmatched Ridge B keys, truth or history for {m}")
    if not np.isfinite(pred[["actual_target", "predicted_target"]].to_numpy()).all():
        raise ValueError("Nonfinite forecast or target")
    np.testing.assert_allclose(
        pred.predicted_target - pred.actual_target, pred.forecast_error, rtol=0, atol=r.TOL
    )
    np.testing.assert_allclose(pred.forecast_error.abs(), pred.absolute_error, rtol=0, atol=r.TOL)


def generate(data: Path, out: Path) -> None:
    """Read accepted assignments, independently verify eligibility, then fit each split."""
    old = data / "outputs/phase4_3a"
    meta = json.loads((old / "manifest.json").read_text())
    hashes = protected_hashes(data)
    if meta["input_sha256"] != r.input_hashes(data):
        raise ValueError("Phase 4.3A input provenance mismatch")
    frozen, original, baseline_keys, source = fc.load_phase41_artifacts(data / "outputs/phase4_1")
    if source != meta["phase42"]["phase41_input_sha256"]:
        raise ValueError("Phase 4.1 input provenance mismatch")
    out.mkdir(parents=True, exist_ok=False)
    config = {
        "evaluation": meta["evaluation"],
        "input_sha256": hashes,
        "model": RF,
        "parameters": RandomForestRegressor(**PARAMS).get_params(),
        "features": FEATURES,
        "python": platform.python_version(),
        "packages": {k: version(k) for k in meta["packages"]},
        "scenarios": meta["scenarios"],
        "bootstrap_seed": r.SEED,
        "draws": r.DRAWS,
        "block_lengths": r.BLOCKS,
        "high_growth_quantile": 0.9,
        "largest_errors_removed": 5,
        "error": "predicted minus actual",
        "gain": "reference minus forest",
        "unit": "log-growth percentage points",
        "vintage": "latest revised, assumed delays, retrospective ECOICOP v2",
    }
    (out / "manifest.json").write_text(json.dumps(config, indent=2, sort_keys=True) + "\n")
    features = pd.read_parquet(old / "features.parquet")
    assignments = pd.read_parquet(old / "assignments.parquet")
    summary = pd.read_parquet(old / "split_summary.parquet")
    refs = pd.read_parquet(old / "predictions.parquet")
    prior = pd.read_parquet(data / "outputs/phase4_2/predictions.parquet")
    r.confirm_baseline(refs.loc[refs.scenario.eq("base")], data / "outputs/phase4_2")
    refs = pd.concat(
        [prior.assign(scenario="base"), refs.loc[refs.scenario.ne("base")]], ignore_index=True
    )
    diagnostics, forecasts = [], []
    for name in r.SCENARIOS:
        print("Checking and fitting", name, flush=True)
        scenario = features.loc[features.scenario.eq(name)]
        if name == "clean_refit":
            scenario = r.clean_rows(scenario)
        frames = {
            p: scenario.loc[scenario[POLICY].eq(p)]
            .drop(columns=["scenario", POLICY])
            .reset_index(drop=True)
            for p in bt.POLICIES
        }
        assigned = (
            assignments.loc[assignments.scenario.eq(name)]
            .drop(columns="scenario")
            .reset_index(drop=True)
        )
        if name == "base":
            pd.testing.assert_frame_equal(original, assigned, check_exact=True)
            for p, frame in frames.items():
                pd.testing.assert_frame_equal(frozen[p], frame, check_exact=True, check_dtype=False)
            frames, assigned = frozen, original
        # The stored assignments are the Ridge B key record. Recompute only to audit them.
        support, expected = bt.generate_expanding_splits(frames)
        pd.testing.assert_frame_equal(assigned, expected, check_exact=True)
        pd.testing.assert_frame_equal(
            support,
            summary.loc[summary.scenario.eq(name)].drop(columns="scenario").reset_index(drop=True),
            check_exact=True,
        )
        paired = r.validate_scenario(frames, assigned)
        if name == "base" and paired != baseline_keys:
            raise ValueError("Baseline pairing mismatch")
        r.check_predictions(refs.loc[refs.scenario.eq(name)], assigned, paired)
        for (policy, q), group in assigned.groupby([POLICY, "test_period"]):
            train, test = [
                fc._fetch_assignment_rows(frames[policy], group, policy, q, part)
                for part in ("train", "test")
            ]
            rows, diag = fit_split(train, test, policy, q, paired)
            diagnostics.append(dict(diag, scenario=name))
            forecasts.append(rows.assign(scenario=name))
    forest = pd.concat(forecasts, ignore_index=True)
    combined = pd.concat([refs[forest.columns], forest], ignore_index=True)
    verify_matches(combined)
    if hashes != protected_hashes(data):
        raise ValueError("Protected inputs changed during fitting")
    combined.to_parquet(out / "predictions.parquet", index=False)
    pd.DataFrame(diagnostics).to_csv(out / "diagnostics.csv", index=False)
    summary.to_csv(out / "support.csv", index=False)


def metric_table(pred: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    """Pooled and equal-country summaries. Macro medians average country medians."""
    pooled = r.scores(pred, by).assign(aggregation="pooled", country="ALL")
    country = r.scores(pred, [*by, "country"]).assign(aggregation="country")
    index = [*by, "model"]
    macro = (
        country.groupby(index)[MEASURES]
        .mean()
        .reset_index()
        .merge(pooled[[*index, "n", "quarters"]], on=index, validate="one_to_one")
        .assign(aggregation="macro", country="ALL")
    )
    return pd.concat([pooled, country, macro], ignore_index=True).drop(
        columns=["mae_gain_of_b", "rmse_gain_of_b"]
    )


def comparisons(pred: pd.DataFrame, metrics: pd.DataFrame) -> pd.DataFrame:
    """Positive gains favor the forest. Counts are literal keys, never fractional macro counts."""
    by = ["sample", POLICY, "aggregation", "country"]
    ref = metrics.loc[metrics.model.ne(RF)].rename(columns={"model": "reference"})
    forest = metrics.loc[metrics.model.eq(RF), [*by, *MEASURES]]
    diff = ref.merge(forest, on=by, suffixes=("_ref", "_forest"), validate="many_to_one")
    for metric in ("mae", "rmse", "median_ae"):
        baseline = diff[metric + "_ref"]
        diff[metric + "_gain"] = baseline - diff[metric + "_forest"]
        diff[metric + "_gain_pct"] = 100 * diff[metric + "_gain"] / baseline.where(baseline.ne(0))
    counts = []
    for (sample, policy), group in pred.groupby(["sample", POLICY]):
        wide = r.paired_losses(group, (*fc.MODEL_NAMES, RF))
        for country, rows in [("ALL", wide), *wide.groupby(level="country")]:
            squared = (rows**2).groupby(level=Q).mean()
            for model in fc.MODEL_NAMES:
                wins = rows[RF].abs() < rows[model].abs()
                counts.append(
                    {
                        "sample": sample,
                        "cutoff_policy": policy,
                        "country": country,
                        "reference": model,
                        "lower_absolute_error": wins.sum(),
                        "lower_absolute_error_pct": 100 * wins.mean(),
                        "lower_quarter_rmse": (squared[RF] < squared[model]).sum(),
                    }
                )
    return diff.merge(
        pd.DataFrame(counts), on=["sample", POLICY, "country", "reference"], validate="many_to_one"
    )


def matched_samples(pred: pd.DataFrame, accepted: pd.DataFrame) -> pd.DataFrame:
    """Intersect all feasible timing runs and compare both flag treatments on identical keys."""
    base = pred.loc[pred.scenario.eq("base") & pred.paired_test_membership]
    timing = pred.loc[pred.scenario.ne("clean_refit")]
    shared = r.common_keys([base, *(g for _, g in timing.groupby(["scenario", POLICY]))])
    refit = pred.loc[pred.scenario.eq("clean_refit") & pred.paired_test_membership]
    clean = r.common_keys([base, refit])
    common = r.subset(timing, shared)
    scored = r.subset(base, clean).assign(scenario="clean_score")
    result = pd.concat([common, scored, r.subset(refit, clean)], ignore_index=True)
    index = [*SPLIT, "country", "model"]
    checks = ["actual_target", "predicted_target", "training_rows", "training_quarters"]
    pd.testing.assert_frame_equal(
        result.loc[result.model.ne(RF)]
        .set_index(index, verify_integrity=True)[checks]
        .sort_index(),
        accepted.set_index(index, verify_integrity=True)[checks].sort_index(),
        atol=r.TOL,
        rtol=0,
    )
    verify_matches(result)
    return result


def extreme_errors(base: pd.DataFrame, k: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Quantify large-error influence without changing any forecasts."""
    parts, sensitivity = [], []
    for policy, group in base.groupby(POLICY):
        part = r.contributions(group, candidate=RF, references=fc.MODEL_NAMES)
        parts.append(part.assign(cutoff_policy=policy))
        for ref, rows in part.groupby("reference"):
            ranked = rows.sort_values("largest_abs_error", ascending=False, kind="stable")
            rest = ranked.iloc[k:]
            a, b = rest.reference_error, rest.candidate_error
            sensitivity.append(
                {
                    "cutoff_policy": policy,
                    "reference": ref,
                    "n_remaining": len(rest),
                    "net_gain": rows.rmse_gain.sum(),
                    "largest_errors_gain": ranked.head(k).rmse_gain.sum(),
                    "largest_gains": rows.nlargest(k, "rmse_gain").rmse_gain.sum(),
                    "remaining_mae_gain": a.abs().mean() - b.abs().mean(),
                    "remaining_rmse_gain": np.sqrt((a**2).mean()) - np.sqrt((b**2).mean()),
                }
            )
    return pd.concat(parts, ignore_index=True), pd.DataFrame(sensitivity)


def analyze(out: Path, data: Path = Path("data")) -> None:
    meta = json.loads((out / "manifest.json").read_text())
    if meta["input_sha256"] != protected_hashes(data):
        raise ValueError("Protected inputs changed")
    old = data / "outputs/phase4_3a"
    pred = pd.read_parquet(out / "predictions.parquet")
    verify_matches(pred)
    matched = matched_samples(pred, pd.read_parquet(old / "comparison_predictions.parquet"))
    base = matched.loc[matched.scenario.eq("base")].copy()
    thirds = json.loads((old / "analysis.json").read_text())["thirds"]
    if set(base[Q]) != set(thirds):
        raise ValueError("Incorrect chronological coverage")
    base["third"] = base[Q].map(thirds)
    base["endpoint"] = base[Q].map(r.endpoint)
    baseline = pred.loc[pred.scenario.eq("base")]
    extra = baseline.loc[~baseline.paired_test_membership]
    top = base.drop_duplicates(r.KEY).actual_target.quantile(meta["high_growth_quantile"])
    samples = pd.concat(
        [
            matched.assign(sample=matched.scenario.replace({"base": "paired"})),
            baseline.loc[baseline[POLICY].eq("plus110")].assign(sample="full"),
            extra.assign(sample="unpaired"),
            base.assign(sample=base.third),
            base.loc[base.actual_target.ge(top)].assign(sample="high_growth"),
            *(base.loc[base.country.ne(c)].assign(sample="omit_" + c) for c in bt.COUNTRIES),
        ],
        ignore_index=True,
    )
    metrics = metric_table(samples, ["sample", POLICY])
    intervals = pd.concat(
        [
            r.block_differences(
                group.loc[group.model.ne(A)], length, candidate=RF, references=(B, P)
            ).assign(cutoff_policy=p)
            for p, group in base.groupby(POLICY)
            for length in r.BLOCKS
        ]
    )
    contributions, concentration = extreme_errors(base, meta["largest_errors_removed"])
    ranges = (
        base.groupby([POLICY, "model", "country"])
        .agg(
            actual_min=("actual_target", "min"),
            actual_max=("actual_target", "max"),
            actual_sd=("actual_target", "std"),
            forecast_min=("predicted_target", "min"),
            forecast_max=("predicted_target", "max"),
            forecast_sd=("predicted_target", "std"),
        )
        .reset_index()
    )
    tables = {
        "metrics": metrics,
        "comparisons": comparisons(samples, metrics),
        "scenario_full": metric_table(pred, ["scenario", POLICY]),
        "quarters": r.temporal(base).drop(columns=["mae_gain_of_b", "rmse_gain_of_b"]),
        "intervals": intervals,
        "contributions": contributions,
        "concentration": concentration,
        "ranges": ranges,
        "high_growth": base.loc[base.actual_target.ge(top)],
    }
    for name, table in tables.items():
        table.to_csv(out / f"{name}.csv", index=False)
    matched.to_parquet(out / "matched.parquet", index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT, help="New directory only")
    out = parser.parse_args().output_dir
    generate(Path("data"), out)
    analyze(out)
    from reii.forest_figures import render

    render(out)


if __name__ == "__main__":
    main()
