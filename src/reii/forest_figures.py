"""Offline figures for the fixed shallow forest comparison."""

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from reii import robustness_figures as style
from reii.forest import RF

NAMES = {**style.NAMES, RF: "Random Forest"}
COLORS = {**style.COLORS, RF: "#2865B1"}
UNIT = "Growth (log pp)"
LABELS = {"mae": "MAE (log pp)", "rmse": "RMSE (log pp)"}


def legend(fig, actual: bool = False) -> None:
    items = {
        **({"Actual": style.INK} if actual else {}),
        **{NAMES[k]: v for k, v in COLORS.items()},
    }
    fig.legend(
        handles=[Line2D([], [], label=k, color=v, lw=2.5) for k, v in items.items()],
        ncol=len(items),
        loc="center left",
        bbox_to_anchor=(0.05, 1 - 0.94 / fig.get_figheight()),
        frameon=False,
    )


def grouped(
    root: Path, table: pd.DataFrame, column: str, labels: dict, title: str, name: str
) -> None:
    fig, axes = style.layout(title, rows=2, height=7.6)
    legend(fig)
    x = np.arange(len(labels))
    for ax, (metric, label) in zip(axes, LABELS.items(), strict=True):
        values = table.pivot(index=column, columns="model", values=metric).loc[list(labels)]
        for i, m in enumerate(NAMES):
            ax.bar(x + (i - 1.5) * 0.19, values[m], width=0.17, color=COLORS[m])
        ax.set_xticks(x, labels.values())
        ax.set_ylabel(label)
    style.save(fig, root, name)


@mpl.rc_context(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "text.color": style.INK,
        "axes.labelcolor": style.INK,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.edgecolor": style.GRID,
        "xtick.color": style.INK,
        "ytick.color": style.INK,
        "svg.fonttype": "path",
        "svg.hashsalt": "reii43b",
    }
)
def render(root: Path) -> None:
    plt.switch_backend("Agg")
    out = root / "figures"
    out.mkdir(exist_ok=False)

    def primary(table):
        return table.loc[table.cutoff_policy.eq("plus110")]

    pred = primary(pd.read_parquet(root / "matched.parquet"))
    base = pred.loc[pred.scenario.eq("base")].sort_values("origin_quarter")
    periods = sorted(base.origin_quarter.unique())
    fig, axes = style.layout("Four-quarter paid-rent growth by forecast origin", rows=5, height=12)
    legend(fig, True)
    for ax, (code, country) in zip(axes, style.COUNTRIES.items(), strict=True):
        data = base.loc[base.country.eq(code)]
        for model in NAMES:
            g = data.loc[data.model.eq(model)]
            ax.plot(g.predicted_target.to_numpy(), color=COLORS[model], lw=1.6)
        ax.plot(
            data.drop_duplicates("origin_quarter").actual_target.to_numpy(),
            color=style.INK,
            lw=2,
            ls="--",
        )
        ax.set_title(country, loc="left", weight="bold", fontsize=11)
        ax.set_ylabel(UNIT)
        style.time_axis(ax, periods)
    style.save(fig, out, "01_forecasts")

    scores = primary(pd.read_csv(root / "metrics.csv"))
    paired = scores.loc[scores["sample"].eq("paired")]
    fig, axes = style.layout("Forecast accuracy across the five countries", cols=2, height=5.1)
    for ax, (metric, label) in zip(axes, LABELS.items(), strict=True):
        values = (
            paired.loc[paired.aggregation.eq("pooled")].set_index("model").loc[list(NAMES), metric]
        )
        bars = ax.barh(list(NAMES.values()), values, color=list(COLORS.values()), height=0.59)
        ax.bar_label(bars, fmt="%.3f", padding=5)
        ax.set_xlim(0, values.max() * 1.23)
        ax.invert_yaxis()
        ax.set_title(label, loc="left")
        ax.grid(False)
    fig.subplots_adjust(left=0.16, wspace=0.42)
    style.save(fig, out, "02_accuracy")

    grouped(
        out,
        scores.loc[scores.aggregation.eq("pooled")],
        "sample",
        {"early": "2017-Q2 – 2019-Q4", "middle": "2020-Q1 – 2022-Q3", "late": "2022-Q4 – 2025-Q2"},
        "Forecast errors by chronological third",
        "03_thirds",
    )
    q = primary(pd.read_csv(root / "quarters.csv"))
    fig, axes = style.layout("Trailing four-quarter forecast errors", rows=2, height=7.3)
    legend(fig)
    for ax, (metric, label) in zip(axes, LABELS.items(), strict=True):
        for model in NAMES:
            ax.plot(
                q.loc[q.model.eq(model), "rolling_" + metric].to_numpy(), color=COLORS[model], lw=2
            )
        style.time_axis(ax, periods)
        ax.set_ylabel(label)
    style.save(fig, out, "04_rolling")

    fig, axes = style.layout("Observed growth and model predictions", rows=2, cols=2, height=9.7)
    for ax, model in zip(axes, NAMES, strict=True):
        d = base.loc[base.model.eq(model)]
        ax.plot([-4, 19], [-4, 19], ls="--", color=style.INK, lw=1)
        ax.scatter(
            d.actual_target,
            d.predicted_target,
            s=22,
            color=COLORS[model],
            alpha=0.63,
            edgecolors="none",
        )
        ax.set(
            xlim=(-4, 19),
            ylim=(-4, 19),
            xlabel="Observed growth (log pp)",
            ylabel="Forecast (log pp)",
        )
        ax.set_title(NAMES[model], loc="left", weight="bold", color=COLORS[model])
    style.save(fig, out, "05_scatter")
    grouped(
        out,
        paired.loc[paired.aggregation.eq("country")],
        "country",
        style.COUNTRIES,
        "Forecast errors by country",
        "06_countries",
    )

    diag = primary(pd.read_csv(root / "diagnostics.csv"))
    diag = diag.loc[diag.scenario.eq("base") & diag.origin_quarter.isin(periods)].sort_values(
        "origin_quarter"
    )
    fig, axes = style.layout("Random Forest errors inside and outside training", rows=2, height=7.2)
    for ax, (metric, label) in zip(axes, LABELS.items(), strict=True):
        ax.plot(
            diag["train_" + metric].to_numpy(),
            color=style.INK,
            ls="--",
            lw=2,
            label="Expanding training sample",
        )
        ax.plot(diag["test_" + metric].to_numpy(), color=COLORS[RF], lw=2, label="Held-out quarter")
        style.time_axis(ax, periods)
        ax.set_ylabel(label)
    axes[0].legend(frameon=False, ncol=2, loc="lower left", bbox_to_anchor=(0, 1.015))
    style.save(fig, out, "07_training")
