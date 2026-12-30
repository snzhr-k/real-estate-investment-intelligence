"""Offline Phase 4.3A delay-adjusted pseudo-real-time evaluation."""

from __future__ import annotations

import argparse
import json
import platform
from dataclasses import asdict, replace
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd

from reii import backtesting as bt
from reii import forecasting as fc

SCENARIOS = {
    "base": bt.AvailabilityScenario(),
    "hicp45": bt.AvailabilityScenario(hicp_delay_days=45),
    "hpi120": bt.AvailabilityScenario(hpi_delay_days=120),
    "gdp120": bt.AvailabilityScenario(gdp_delay_days=120),
    "joint120": bt.AvailabilityScenario(hpi_delay_days=120, gdp_delay_days=120),
    "conservative": bt.AvailabilityScenario(45, 120, 120),
    "strict_hicp45": bt.AvailabilityScenario(hicp_delay_days=45),
    "clean_refit": bt.AvailabilityScenario(),
}
FLAGS = [
    "rent_feature_provisional",
    "hpi_feature_provisional",
    "gdp_feature_provisional",
    "target_provisional",
]
KEY = ["country", "origin_quarter"]
TOL = 1e-12
ROOT = Path("data/outputs/phase4_3a")


def input_hashes(data: Path) -> dict[str, str]:
    return {
        str(p.relative_to(data)): fc.sha256_file(p)
        for folder in ("raw", "processed", "analytical", "outputs/phase4_1", "outputs/phase4_2")
        for p in sorted((data / folder).rglob("*"))
        if p.is_file() and not p.name.startswith(".")
    }


def strict_hicp(inputs: bt.BacktestingInputs) -> bt.BacktestingInputs:
    """Resolve date-only rent dates in a copy. Leave HPI/GDP boundary rules intact."""
    ledger = inputs.ledger.copy()
    mask = ledger.source_dataset.eq("prc_hicp_minr")
    for col in ("sensitivity_available_date", "publication_date_verified"):
        ledger[col] = ledger[col].astype(object)
        ledger.loc[mask, col] = ledger.loc[mask, col].map(
            lambda value: bt._parse_ledger_date(value, strict_date_only=True)
        )
    return replace(inputs, ledger=ledger)


def clean_rows(frame: pd.DataFrame) -> pd.DataFrame:
    flagged = frame[FLAGS].any(axis=1)
    if not flagged.equals(frame.provisional_flag_any):
        raise ValueError("Inconsistent endpoint flags")
    return frame.loc[~flagged].copy()


def test_keys(assignments: pd.DataFrame, policy: str) -> set[tuple[str, str]]:
    rows = assignments.loc[assignments.cutoff_policy.eq(policy) & assignments.partition.eq("test")]
    keys = set(zip(rows.country, rows.origin_period, strict=True))
    if len(keys) != len(rows) or not rows.test_period.eq(rows.origin_period).all():
        raise ValueError("Invalid scenario test keys")
    return keys


def validate_scenario(frames: dict[str, pd.DataFrame], assignments: pd.DataFrame) -> set:
    """Check all eligible splits without imposing frozen baseline counts on alternatives."""
    if not set(assignments.cutoff_policy).issubset(bt.POLICIES) or not set(
        assignments.partition
    ).issubset({"train", "test"}):
        raise ValueError("Unknown scenario assignment")
    targets = []
    tests = {}
    for policy, days in bt.POLICIES.items():
        frame = frames[policy]
        eligible = frame.loc[frame.complete_features & frame[fc.TARGET].notna()]
        if frame.duplicated(["country", "period"]).any() or not frame.cutoff_days.eq(days).all():
            raise ValueError("Invalid scenario frame")
        tests[policy] = test_keys(assignments, policy)
        lookup = eligible.set_index(["country", "period"])[fc.TARGET]
        targets.append(lookup)
        policy_rows = assignments.loc[assignments.cutoff_policy.eq(policy)]
        for quarter, group in policy_rows.groupby("test_period"):
            train = fc._fetch_assignment_rows(frame, group, policy, quarter, "train")
            test = fc._fetch_assignment_rows(frame, group, policy, quarter, "test")
            fc._assert_outer_split(train, test, quarter, days)
            if set(test.country) != set(eligible.loc[eligible.period.eq(quarter), "country"]):
                raise ValueError("Incomplete eligible test quarter")
    paired = tests["plus45"] & tests["plus110"]
    if paired:
        idx = pd.MultiIndex.from_tuples(sorted(paired))
        left, right = [t.reindex(idx).to_numpy(float) for t in targets]
        if not np.isfinite(left).all() or not np.array_equal(left, right):
            raise ValueError("Mismatched paired scenario targets")
    return paired


def check_predictions(pred: pd.DataFrame, assignments: pd.DataFrame, paired: set) -> None:
    for policy in bt.POLICIES:
        expected = test_keys(assignments, policy)
        for model in fc.MODEL_NAMES:
            rows = pred.loc[pred.cutoff_policy.eq(policy) & pred.model.eq(model)]
            keys = pd.MultiIndex.from_frame(rows[KEY])
            if (
                not keys.is_unique
                or set(keys) != expected
                or set(keys[rows.paired_test_membership]) != paired
            ):
                raise ValueError("Prediction coverage differs from scenario assignments")


def confirm_baseline(pred: pd.DataFrame, previous: Path) -> dict:
    """Exact identifiers, counts, alphas and targets. Only computed results allow roundoff."""
    maxima = {}
    for name, result, keys, numeric in (
        (
            "predictions",
            pred,
            ["cutoff_policy", "model", *KEY],
            ["predicted_target", "forecast_error", "absolute_error"],
        ),
        (
            "metrics",
            fc.calculate_metrics(pred),
            ["evaluation_scope", "cutoff_policy", "model", "aggregation", "country"],
            ["mae", "rmse"],
        ),
    ):
        old = (
            pd.read_parquet(previous / f"{name}.parquet")
            .set_index(keys, verify_integrity=True)
            .sort_index()
        )
        current = (
            result[old.reset_index().columns].set_index(keys, verify_integrity=True).sort_index()
        )
        pd.testing.assert_index_equal(old.index, current.index)
        cols = [c for c in old if c not in numeric and "improvement" not in c]
        pd.testing.assert_frame_equal(old[cols], current[cols], check_exact=True)
        for col in numeric:
            np.testing.assert_allclose(old[col], current[col], atol=TOL, rtol=0)
            maxima[col] = float((old[col] - current[col]).abs().max())
    return maxima


def generate(data: Path, out: Path) -> None:
    """Rebuild features and assignments, fit both policies, and retain an audit trail."""
    out.mkdir(parents=True, exist_ok=False)
    hashes = input_hashes(data)
    previous = data / "outputs/phase4_2"
    frozen, original, baseline_keys, source = fc.load_phase41_artifacts(data / "outputs/phase4_1")
    config = json.loads((previous / "experiment_config.json").read_text())
    if source != config["phase41_input_sha256"]:
        raise ValueError("Phase 4.1 input hashes differ from accepted experiment")
    inputs = bt.load_backtesting_inputs(data)
    coverage, predictions, summaries, splits, features, tuning = [], [], [], [], [], []
    for name, delay in SCENARIOS.items():
        print(f"Regenerating {name}", flush=True)
        sample = strict_hicp(inputs) if name == "strict_hicp45" else inputs
        frames = {p: bt.build_feature_frame(sample, d, delay) for p, d in bt.POLICIES.items()}
        for p, frame in frames.items():
            features.append(frame.assign(scenario=name, cutoff_policy=p))
        if name == "clean_refit":
            frames = {p: clean_rows(frame) for p, frame in frames.items()}
        summary, assignments = bt.generate_expanding_splits(frames)
        paired = validate_scenario(frames, assignments)
        if name == "base":
            for p in frames:
                pd.testing.assert_frame_equal(frames[p], frozen[p], check_exact=True)
            pd.testing.assert_frame_equal(original, assignments, check_exact=True)
            if paired != baseline_keys:
                raise ValueError("Rebuilt paired keys differ from Phase 4.1")
        summaries.append(summary.assign(scenario=name))
        splits.append(assignments.assign(scenario=name))
        parts = []
        for p, frame in frames.items():
            valid = summary.loc[summary.cutoff_policy.eq(p) & summary.eligible_split]
            for q in valid.test_period:
                forecasts, diagnostics, _ = fc.predict_outer_split(frame, assignments, p, q, paired)
                parts.append(forecasts)
                tuning.extend(dict(record, scenario=name) for record in diagnostics)
            structural = frame[fc.TARGET].notna() & frame.complete_features
            coverage.append(
                {
                    "scenario": name,
                    "cutoff_policy": p,
                    "structural": int(structural.sum()),
                    "missing_features": int(
                        (frame[fc.TARGET].notna() & ~frame.complete_features).sum()
                    ),
                    "missing_denominator": int(
                        (frame[fc.TARGET].notna() & ~frame.rent_denominator_available).sum()
                    ),
                    "excluded_flags": len(inputs.targets) - len(frame),
                    "test_rows": int(valid.eligible_test_rows.sum()),
                    "test_quarters": len(valid),
                    "first": valid.test_period.min() if len(valid) else None,
                    "paired_rows": len(paired),
                    "paired_quarters": len({q for _, q in paired}),
                    "status": "available" if len(valid) else "unavailable",
                }
            )
        if parts:
            pred = pd.concat(parts, ignore_index=True)
            check_predictions(pred, assignments, paired)
            if name == "base":
                maxima = confirm_baseline(pred, previous)
                print("Verified Phase 4.2 baseline", maxima, flush=True)
            predictions.append(pred.assign(scenario=name))
    if hashes != input_hashes(data):
        raise ValueError("Protected inputs changed during evaluation")
    for label, tables in (
        ("predictions", predictions),
        ("features", features),
        ("split_summary", summaries),
        ("assignments", splits),
    ):
        pd.concat(tables, ignore_index=True).to_parquet(out / f"{label}.parquet", index=False)
    pd.DataFrame(tuning).to_parquet(out / "tuning.parquet", index=False)
    pd.DataFrame(coverage).to_csv(out / "coverage.csv", index=False)
    manifest = {
        "evaluation": "Delay-adjusted pseudo-real-time evaluation",
        "input_sha256": hashes,
        "phase42": config,
        "baseline_max_abs_difference": maxima,
        "absolute_tolerance": TOL,
        "relative_tolerance": 0,
        "python": platform.python_version(),
        "packages": {
            p: version(p)
            for p in ("pandas", "numpy", "pyarrow", "scikit-learn", "scipy", "matplotlib")
        },
        "scenarios": {
            k: {
                **asdict(v),
                "strict_hicp_only": k == "strict_hicp45",
                "exclude_provisional": k == "clean_refit",
            }
            for k, v in SCENARIOS.items()
        },
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")


SEED = 4301
DRAWS = 5000
BLOCKS = (4, 8)
P, A, B = fc.MODEL_NAMES
POLICY = "cutoff_policy"
Q = "origin_quarter"


def common_keys(groups: list[pd.DataFrame]) -> set:
    """Intersect nonempty or empty scoring sets explicitly, preserving the country key."""
    if not groups:
        return set()
    sets = [set(pd.MultiIndex.from_frame(g[KEY])) for g in groups]
    common = set.intersection(*sets)
    if common:
        idx = pd.MultiIndex.from_tuples(sorted(common))
        truth = None
        for g in groups:
            values = (
                g[[*KEY, "actual_target"]].drop_duplicates().set_index(KEY, verify_integrity=True)
            )
            actual = values.actual_target.reindex(idx).to_numpy()
            if not np.isfinite(actual).all() or (
                truth is not None and not np.array_equal(actual, truth)
            ):
                raise ValueError("Unequal targets on common scoring keys")
            truth = actual
    return common


def subset(frame: pd.DataFrame, keys: set) -> pd.DataFrame:
    return frame.loc[pd.MultiIndex.from_frame(frame[KEY]).isin(keys)]


def scores(rows: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    """Signed errors use forecast minus actual. Positive differences favor Ridge B."""
    grouped = rows.assign(squared=rows.forecast_error**2).groupby([*by, "model"], sort=True)
    stats = grouped.agg(
        n=("country", "size"),
        quarters=(Q, "nunique"),
        mae=("absolute_error", "mean"),
        rmse=("squared", "mean"),
        bias=("forecast_error", "mean"),
        median_ae=("absolute_error", "median"),
    ).reset_index()
    stats["rmse"] = np.sqrt(stats.rmse)
    for metric in ("mae", "rmse"):
        b = stats.loc[stats.model.eq(B)].set_index(by)[metric]
        stats[f"{metric}_gain_of_b"] = (
            stats[metric] - b.reindex(stats.set_index(by).index).to_numpy()
        )
    return stats


def paired_losses(rows: pd.DataFrame, models: tuple[str, ...] = fc.MODEL_NAMES) -> pd.DataFrame:
    if rows.empty:
        raise ValueError("No paired errors")
    wide = rows.pivot(index=[Q, "country"], columns="model", values="forecast_error").sort_index()
    if set(wide.columns) != set(models) or not np.isfinite(wide.to_numpy()).all():
        raise ValueError("Model errors must be paired")
    return wide


def block_differences(
    rows: pd.DataFrame,
    length: int,
    draws: int = DRAWS,
    *,
    candidate: str = B,
    references: tuple[str, ...] = (P, A),
) -> pd.DataFrame:
    """Sample consecutive quarter blocks jointly across countries and models."""
    wide = paired_losses(rows, (*references, candidate))
    quarters = pd.PeriodIndex(wide.index.unique(Q), freq="Q")
    n = len(quarters)
    if not 1 <= length <= n or not (np.diff(quarters.asi8) == 1).all():
        raise ValueError("Need contiguous quarters for moving blocks")
    rng = np.random.default_rng(SEED)
    starts = rng.integers(0, n - length + 1, size=(draws, (n + length - 1) // length))
    index = (starts[:, :, None] + np.arange(length)).reshape(draws, -1)[:, :n]
    counts = wide.groupby(level=Q).size().to_numpy()[index].sum(axis=1)
    records = []
    for metric, loss in (("mae", wide.abs()), ("rmse", wide**2)):
        totals = loss.groupby(level=Q).sum()
        means = totals.to_numpy()[index].sum(axis=1) / counts[:, None]
        samples = pd.DataFrame(
            np.sqrt(means) if metric == "rmse" else means, columns=totals.columns
        )
        for ref in references:
            lo, hi = np.quantile(samples[ref] - samples[candidate], [0.025, 0.975])
            records.append(
                {
                    "block_quarters": length,
                    "metric": metric,
                    "reference": ref,
                    "low": lo,
                    "high": hi,
                }
            )
    return pd.DataFrame(records)


def contributions(
    rows: pd.DataFrame, *, candidate: str = B, references: tuple[str, ...] = (A, P)
) -> pd.DataFrame:
    """Additive decomposition of pooled RMSE(reference) minus RMSE(candidate)."""
    wide = paired_losses(rows, (*references, candidate))
    rms = (wide**2).mean() ** 0.5
    output = []
    for ref in references:
        denom = len(wide) * (rms[ref] + rms[candidate])
        diff = wide[ref] ** 2 - wide[candidate] ** 2
        output.append(
            pd.DataFrame(
                {
                    "reference": ref,
                    "reference_error": wide[ref],
                    ("ridge_b_error" if candidate == B else "candidate_error"): wide[candidate],
                    "rmse_gain": diff / denom if denom else diff,
                    "largest_abs_error": wide[[ref, candidate]].abs().max(axis=1),
                }
            ).reset_index()
        )
    return pd.concat(output, ignore_index=True)


def temporal(rows: pd.DataFrame) -> pd.DataFrame:
    q = scores(rows, [POLICY, Q, "endpoint"])
    for _, g in q.groupby([POLICY, "model"]):
        for metric in ("mae", "rmse"):
            power = 2 if metric == "rmse" else 1
            total = (g[metric] ** power) * g.n
            q.loc[g.index, "rolling_" + metric] = (
                total.rolling(4).sum() / g.n.rolling(4).sum()
            ) ** (1 / power)
            q.loc[g.index, "cumulative_" + metric] = (total.cumsum() / g.n.cumsum()) ** (1 / power)
    return q


def endpoint(quarter: str) -> str:
    return f"{int(quarter[:4]) + 1}{quarter[4:]}"


def analyze(out: Path, data: Path = Path("data")) -> None:
    manifest = json.loads((out / "manifest.json").read_text())
    if input_hashes(data) != manifest["input_sha256"]:
        raise ValueError("Inputs differ from the scenario run")
    saved = pd.read_parquet(data / "outputs/phase4_2/predictions.parquet")
    saved = saved.loc[saved.paired_test_membership]
    forecasts = pd.read_parquet(out / "predictions.parquet")
    features = pd.read_parquet(out / "features.parquet")
    base = forecasts.loc[forecasts.scenario.eq("base") & forecasts.paired_test_membership].copy()
    by_policy = [g for _, g in base.groupby(POLICY)]
    base_keys = common_keys(by_policy)
    if len(base_keys) != 165 or base[Q].nunique() != 33:
        raise ValueError("Unexpected baseline coverage")
    # Scoring only uses the original fits. Clean retraining is independent by policy.
    clean = clean_rows(features.loc[features.scenario.eq("base")]).rename(
        columns={"period": Q, fc.TARGET: "actual_target"}
    )
    clean_keys = common_keys(
        [base, *(g for _, g in clean.dropna(subset=["actual_target"]).groupby(POLICY))]
    )
    if len(clean_keys) != 151:
        raise ValueError(f"Investigate clean coverage: {len(clean_keys)}")
    refit = forecasts.loc[forecasts.scenario.eq("clean_refit") & forecasts.paired_test_membership]
    flag_keys = common_keys([base, refit, subset(base, clean_keys)])
    flag_rows = pd.concat([subset(saved, clean_keys).assign(scenario="clean_score"), refit])
    flags = subset(flag_rows, flag_keys)
    timing = forecasts.loc[~forecasts.scenario.eq("clean_refit")]
    shared = common_keys([base, *(g for _, g in timing.groupby(["scenario", POLICY]))])
    common = subset(timing, shared)
    grouped = ["scenario", POLICY]
    tables = {
        "full_metrics": scores(forecasts, grouped),
        "common_metrics": scores(common, grouped),
        "clean_metrics": scores(flags, grouped),
        "clean_country": scores(flags, [*grouped, "country"]),
        "common_country": scores(common, [*grouped, "country"]),
    }
    pd.concat([common, flags], ignore_index=True).to_parquet(
        out / "comparison_predictions.parquet", index=False
    )
    periods = sorted(base[Q].unique())
    thirds = {
        q: label
        for label, qs in zip(("early", "middle", "late"), np.array_split(periods, 3), strict=True)
        for q in qs
    }
    base["third"] = base[Q].map(thirds)
    base["endpoint"] = base[Q].map(endpoint)
    base["block"] = base[Q].map({q: periods[i // 4 * 4] for i, q in enumerate(periods)})
    for name, groups in (
        ("countries", ["country"]),
        ("thirds", ["third"]),
        ("country_thirds", ["country", "third"]),
        ("quarter_blocks", ["block"]),
    ):
        tables[name] = scores(base, [POLICY, *groups])
    tables["quarters"] = temporal(base)
    tables["target_dispersion"] = (
        base.loc[base.model.eq(P) & base.cutoff_policy.eq("plus110")]
        .groupby("country")
        .actual_target.agg(["min", "max", "std"])
        .reset_index()
    )
    tables["omissions"] = pd.concat(
        [scores(saved.loc[saved.country.ne(c)], [POLICY]).assign(omitted=c) for c in bt.COUNTRIES]
    )
    tables["windows"] = pd.concat(
        [
            scores(base.loc[base.endpoint.between(start, end)], [POLICY]).assign(
                endpoint_window=label
            )
            for start, end, label in (
                ("2020-Q1", "2020-Q4", "2020"),
                ("2022-Q1", "2023-Q4", "2022-23"),
            )
        ]
    )
    tables["intervals"] = pd.concat(
        [
            block_differences(g, length).assign(cutoff_policy=p)
            for p, g in base.groupby(POLICY)
            for length in BLOCKS
        ]
    )
    gain = pd.concat(
        [contributions(g).assign(cutoff_policy=p) for p, g in base.groupby(POLICY)],
        ignore_index=True,
    )
    gain["endpoint"] = gain[Q].map(endpoint)
    tables["contributions"] = gain.sort_values("rmse_gain", ascending=False)
    tables["concentration"] = pd.DataFrame(
        [
            {
                POLICY: p,
                "reference": ref,
                "net_gain": g.rmse_gain.sum(),
                "five_largest_errors": g.nlargest(5, "largest_abs_error").rmse_gain.sum(),
                "five_largest_gains": g.nlargest(5, "rmse_gain").rmse_gain.sum(),
                "positive_quarters": int(g.groupby(Q).rmse_gain.sum().gt(0).sum()),
            }
            for (p, ref), g in gain.groupby([POLICY, "reference"])
        ]
    )
    tables["largest_errors"] = (
        base.sort_values("absolute_error", ascending=False).groupby([POLICY, "model"]).head(10)
    )
    for name, table in tables.items():
        table.to_csv(out / f"{name}.csv", index=False)
    metadata = {
        "common_rows": len(shared),
        "clean_paired": len(clean_keys),
        "clean_comparison": len(flag_keys),
        "bootstrap_seed": SEED,
        "draws": DRAWS,
        "block_lengths": BLOCKS,
        "rolling_quarters": 4,
        "thirds": thirds,
        "unit": "log-growth percentage points",
        "error": "predicted minus actual",
        "gain": "reference minus Ridge B",
        "method": "Delay-adjusted pseudo-real-time evaluation",
        "vintage": "latest revised, assumed delays, retrospective ECOICOP v2",
    }
    (out / "analysis.json").write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT, help="New directory only")
    out = parser.parse_args().output_dir
    generate(Path("data"), out)
    analyze(out)
    from reii.robustness_figures import render

    render(out)


if __name__ == "__main__":
    main()
