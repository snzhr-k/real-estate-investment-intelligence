"""Print and notebook figures for the Phase 4.3A evaluation."""

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

from reii.forecasting import MODEL_NAMES

P, A, B = MODEL_NAMES
NAMES = {P: "Persistence", A: "Ridge A", B: "Ridge B"}
INK, GRID = "#182C3E", "#DCE3EA"
COLORS = {P: "#BF5519", A: "#7057B4", B: "#00766F"}
PERIOD = "Paired origins 2017-Q2 – 2025-Q2   /   +110 days   /   165 country-quarters"
FOOT = "Delay-adjusted pseudo-real-time evaluation   •   Assumed timing and latest-revised values   •   Units: log-growth percentage points"
COUNTRIES = {"AT": "Austria", "CZ": "Czechia", "DE": "Germany", "HU": "Hungary", "PL": "Poland"}


def layout(title: str, subtitle: str = PERIOD, rows: int = 1, cols: int = 1, height: float = 5.5):
    fig, axes = plt.subplots(rows, cols, figsize=(11, height), squeeze=False)
    fig.subplots_adjust(
        left=0.095,
        right=0.965,
        top=1 - 1.4 / height,
        bottom=0.78 / height,
        hspace=0.48,
        wspace=0.27,
    )
    fig.text(0.055, 1 - 0.36 / height, title, weight="bold", fontsize=17)
    fig.text(0.055, 1 - 0.65 / height, subtitle, color="#4B6173", fontsize=10)
    fig.text(0.055, 0.15 / height, FOOT, fontsize=8.5, color="#455967")
    for ax in axes.flat:
        ax.grid(axis="y", color=GRID, linewidth=0.7)
        ax.set_axisbelow(True)
        ax.tick_params(length=0, pad=6)
        ax.yaxis.set_major_locator(MaxNLocator(5))
    return fig, axes.ravel()


def legend(fig, actual: bool = False) -> None:
    lines = [Line2D([], [], color=COLORS[m], label=NAMES[m], lw=2.5) for m in MODEL_NAMES]
    if actual:
        lines.insert(0, Line2D([], [], color=INK, label="Actual", lw=2.5))
    fig.legend(
        handles=lines,
        ncol=len(lines),
        loc="center left",
        bbox_to_anchor=(0.05, 1 - 0.93 / fig.get_figheight()),
        frameon=False,
    )


def time_axis(ax, periods: list[str]) -> None:
    ticks = np.arange(0, len(periods), 4)
    ax.set_xticks(ticks, [periods[i][:4] for i in ticks])
    ax.set_xlim(-0.3, len(periods) - 0.7)
    ax.axhline(0, color="#96A7B4", lw=0.8, zorder=1)


def save(fig, out: Path, name: str) -> None:
    for ext in ("png", "svg"):
        fig.savefig(out / f"{name}.{ext}", dpi=240, metadata={"Date": None} if ext == "svg" else {})
    plt.close(fig)


@mpl.rc_context(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "text.color": INK,
        "axes.labelcolor": INK,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.edgecolor": GRID,
        "xtick.color": INK,
        "ytick.color": INK,
        "svg.fonttype": "path",
        "svg.hashsalt": "reii43a",
    }
)
def render(root: Path) -> None:
    plt.switch_backend("Agg")
    out = root / "figures"
    out.mkdir(exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError(f"Figure directory must be empty: {out}")

    def primary(table):
        return table.loc[table.cutoff_policy.eq("plus110")]

    pred = primary(pd.read_parquet(root / "predictions.parquet"))
    base = pred.loc[pred.scenario.eq("base") & pred.paired_test_membership]
    periods = sorted(base.origin_quarter.unique())
    fig, axes = layout("Four-quarter paid-rent growth by forecast origin", rows=5, height=11.2)
    legend(fig, True)
    for ax, (country, label) in zip(axes, COUNTRIES.items(), strict=True):
        group = base.loc[base.country.eq(country)].sort_values("origin_quarter")
        ax.set_title(label, loc="left", weight="bold", fontsize=11)
        ax.plot(group.loc[group.model.eq(P), "actual_target"].to_numpy(), color=INK, lw=2.5)
        for model, style in zip(MODEL_NAMES, ("--", ":", "-"), strict=True):
            ax.plot(
                group.loc[group.model.eq(model), "predicted_target"].to_numpy(),
                style,
                color=COLORS[model],
                lw=1.8,
            )
        time_axis(ax, periods)
        ax.yaxis.set_major_locator(MaxNLocator(4))
    axes[-1].set_xlabel(
        "Reference quarter t (year ticks at Q2)  •  Outcome ends at t + 4  •  Country scales vary"
    )
    save(fig, out, "01_forecasts")

    countries = primary(pd.read_csv(root / "countries.csv"))
    fig, axes = layout("Forecast accuracy varies by country", cols=2, height=5.8)
    legend(fig)
    for ax, metric in zip(axes, ("mae", "rmse"), strict=True):
        for i, model in enumerate(MODEL_NAMES):
            values = (
                countries.loc[countries.model.eq(model)]
                .set_index("country")
                .loc[list(COUNTRIES), metric]
            )
            ax.bar(np.arange(5) + (i - 1) * 0.26, values, width=0.24, color=COLORS[model])
        ax.set_xticks(np.arange(5), COUNTRIES.keys())
        ax.set_ylabel(metric.upper() + " (points)")
    save(fig, out, "02_country_errors")

    quarters = primary(pd.read_csv(root / "quarters.csv"))
    for name, title, measures in (
        (
            "03_errors",
            "Quarterly forecast errors",
            (("bias", "Mean signed error"), ("mae", "Mean absolute error")),
        ),
        (
            "04_rolling",
            "Trailing and cumulative forecast errors",
            (
                ("rolling_mae", "Trailing four-quarter MAE"),
                ("rolling_rmse", "Trailing four-quarter RMSE"),
                ("cumulative_mae", "Cumulative MAE"),
            ),
        ),
    ):
        fig, axes = layout(title, rows=len(measures), height=2.25 * len(measures) + 2)
        legend(fig)
        for ax, (metric, label) in zip(axes, measures, strict=True):
            for m in MODEL_NAMES:
                g = quarters.loc[quarters.model.eq(m)].sort_values("origin_quarter")
                ax.plot(g[metric].to_numpy(), lw=2, marker="o", ms=3, color=COLORS[m])
            time_axis(ax, periods)
            ax.set_title(label, loc="left", fontsize=11, weight="bold")
        axes[-1].set_xlabel("Forecast origin (year ticks at Q2)")
        save(fig, out, name)

    metrics = pd.read_csv(root / "common_metrics.csv")
    order = ["base", "hicp45", "hpi120", "gdp120", "joint120", "conservative", "strict_hicp45"]
    labels = ["Base", "HICP 45", "HPI 120", "GDP 120", "Both 120", "All delayed", "HICP 45 strict"]
    fig, axes = layout(
        "Does Ridge B improve on rent-only Ridge?",
        "Common origins 2017-Q2 – 2025-Q2   /   165 rows per available policy   /   Positive values favor Ridge B",
        cols=2,
        height=6.4,
    )
    fig.subplots_adjust(left=0.17, wspace=0.15)
    for j, (ax, metric) in enumerate(zip(axes, ("mae", "rmse"), strict=True)):
        for policy, dy, color, marker in (
            ("plus110", 0.12, COLORS[B], "o"),
            ("plus45", -0.12, COLORS[A], "s"),
        ):
            vals = (
                metrics.loc[metrics.model.eq(A) & metrics.cutoff_policy.eq(policy)]
                .set_index("scenario")
                .reindex(order)[metric + "_gain_of_b"]
            )
            ax.scatter(
                vals,
                np.arange(len(order)) + dy,
                c=color,
                s=52,
                marker=marker,
                label=f"+{policy[4:]} days",
            )
            for i, v in enumerate(vals):
                if pd.isna(v):
                    ax.text(
                        0.2 if j else 0.02,
                        i + dy,
                        "Unavailable",
                        transform=ax.get_yaxis_transform(),
                        fontsize=9,
                        color=color,
                        va="center",
                    )
        ax.axvline(0, lw=1, color=INK)
        ax.set_yticks(range(len(order)), labels if j == 0 else [""] * len(order))
        ax.invert_yaxis()
        ax.margins(x=0.18, y=0.1)
        ax.set_xlabel(metric.upper() + " reduction (points)")
    axes[0].legend(loc="lower left", bbox_to_anchor=(0, 1.01), ncol=2, frameon=False)
    save(fig, out, "05_delays")

    fig, axes = layout("Distribution of signed forecast errors", rows=3, height=7.6)
    limit = int(np.ceil(base.forecast_error.abs().max()))
    bins = np.arange(-limit - 0.5, limit + 1.5)
    maximum = max(np.histogram(g.forecast_error, bins)[0].max() for _, g in base.groupby("model"))
    for ax, m in zip(axes, MODEL_NAMES, strict=True):
        values = base.loc[base.model.eq(m), "forecast_error"]
        ax.hist(
            values,
            bins=bins,
            color=COLORS[m],
            edgecolor="white",
            lw=0.8,
        )
        ax.set_ylabel("Count")
        ax.set_ylim(0, maximum * 1.1)
        ax.axvline(0, color=INK, lw=0.9, ls="--")
        ax.text(0.02, 0.8, NAMES[m], transform=ax.transAxes, weight="bold")
    axes[-1].set_xlabel(
        "Prediction minus actual (points)  •  Negative values indicate underprediction"
    )
    save(fig, out, "06_distribution")

    gains = primary(pd.read_csv(root / "contributions.csv"))
    fig, axes = layout("Largest contributions to Ridge B’s RMSE improvement", cols=2, height=6.6)
    fig.subplots_adjust(left=0.15, wspace=0.55)
    for ax, ref in zip(axes, (A, P), strict=True):
        part = gains[gains.reference.eq(ref)]
        part = part.loc[part.rmse_gain.abs().nlargest(10).index].sort_values("rmse_gain")
        ax.barh(
            np.arange(len(part)),
            part.rmse_gain,
            color=np.where(part.rmse_gain.gt(0), COLORS[B], COLORS[P]),
        )
        ax.axvline(0, color=INK, lw=0.8)
        ax.set_yticks(np.arange(len(part)), part.country + "   " + part.origin_quarter)
        ax.set_title("Relative to " + NAMES[ref], loc="left", fontsize=11, weight="bold")
        ax.set_xlabel("Contribution (points)  •  Positive favors B")
    save(fig, out, "07_contributions")
