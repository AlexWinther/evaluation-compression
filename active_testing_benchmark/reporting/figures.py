"""Figures of the thesis analysis, saved as PDF for the report and 300 dpi PNG for slides."""

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import matplotlib as mpl
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.font_manager import FontProperties
from matplotlib.lines import Line2D
from matplotlib.textpath import TextPath
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd
import seaborn as sns

from active_testing_benchmark.reporting import statistics
from active_testing_benchmark.reporting.labels import (
    DISEASE_LABELS,
    METHOD_LABELS,
    TIER_COST_LABELS,
    TIER_LABELS,
)
from active_testing_benchmark.reporting.statistics import (
    ALL_GROUPS,
    ALPHA,
    BASELINE,
    NO_SURROGATE_TIER,
    OVERALL_GROUP,
)

# Resolution of the PNG copies, which are meant for the presentation slides.
PNG_DPI = 300
# Width of a figure that spans the text width of the report, in inches.
FULL_WIDTH = 7.5

# One colour per disease, used where the panels or points are split by disease.
DISEASE_COLORS = {"dr": "#2a78d6", "glaucoma": "#eb6834"}
# Colour of methods without a surrogate, of annotations and of legend markers.
NEUTRAL_COLOR = "#52514e"
# Shading of the region where a method beats uniform sampling (a ratio below 1).
BETTER_REGION_COLOR = "#f1f1f1"
# Colour and line style per method. Orange and green are hard to tell apart with red-green
# colour blindness, so the line style carries the identity as well.
METHOD_STYLES = {
    BASELINE: ("#0b0b0b", "-"),
    "StratifiedSampleMeanProportional": ("#2a78d6", "--"),
    "StratifiedSampleMeanBalanced": ("#1baf7a", ":"),
    "KossenActiveTesting": ("#eb6834", "-"),
    "PredictionPoweredActiveTesting": ("#008300", "--"),
    "ActiveSurrogateEstimator": ("#6250d6", "-."),
}
# Opacity of the fill of an interval band and the width of its edge, both in the colour of the
# band's line. A lighter fill without an edge is nearly invisible where no other band overlaps.
BAND_ALPHA = 0.3
BAND_EDGE_WIDTH = 0.4
# Ratio ticks shown on log axes, kept to those inside the axis limits.
RATIO_TICKS = (0.3, 0.4, 0.5, 0.6, 0.8, 1, 1.25, 1.5, 2, 3, 4, 5)


@dataclass(frozen=True)
class TierStyle:
    """How the points of one surrogate tier are drawn in every figure."""

    # Marker of the tier's points: circles for a surrogate, squares for no surrogate.
    marker: str
    # Hollow markers (white face) tell the cheap tier from the filled expensive one.
    hollow: bool
    # Vertical offset from a method's or group's row in an interval plot, so the tiers of one
    # row do not overlap.
    offset: float


TIER_STYLES = {
    "cheap": TierStyle(marker="o", hollow=True, offset=0.17),
    "expensive": TierStyle(marker="o", hollow=False, offset=-0.17),
    NO_SURROGATE_TIER: TierStyle(marker="s", hollow=False, offset=0.0),
}


def tier_face_color(tier: str, color: str) -> str:
    """Face colour of a tier's markers drawn in `color`: white when the tier is hollow."""
    return "white" if TIER_STYLES[tier].hollow else color


def tier_label(tier: str) -> str:
    """Legend label of a surrogate tier: its surrogate and its cost, as 'Forest (low-cost)'."""
    return f"{TIER_LABELS[tier]} ({TIER_COST_LABELS[tier]})"


def tier_legend_handles(tiers: tuple[str, ...], ms: float) -> list[Line2D]:
    """Legend markers of the surrogate tiers of an interval plot, in neutral colour."""
    labels = {
        tier: f"{TIER_LABELS[tier]} surrogate ({TIER_COST_LABELS[tier]})" for tier in TIER_LABELS
    }
    labels[NO_SURROGATE_TIER] = "No surrogate"
    return [
        Line2D(
            [], [], ls="", marker=TIER_STYLES[tier].marker, ms=ms, color=NEUTRAL_COLOR,
            mfc=tier_face_color(tier, NEUTRAL_COLOR), label=labels[tier],
        )
        for tier in tiers
    ]  # fmt: skip


def draw_interval(
    ax: Axes,
    row: pd.Series,
    y: float,
    color: str,
    size: dict[str, float],
    alpha: float | None = None,
    fontsize: float = 8,
) -> None:
    """Draw the geometric-mean MSE ratio of `row` with its interval at height `y` on `ax`.

    The marker follows `TIER_STYLES`, and methods without a surrogate are drawn in
    `NEUTRAL_COLOR` instead of `color`. `size` holds the `ms`, `lw` and `capsize` of the
    errorbar. With `alpha`, the ratio is printed next to the interval when its Holm-adjusted
    p-value is below `alpha`.
    """
    tier = row["surrogate_tier"]
    if tier == NO_SURROGATE_TIER:
        color = NEUTRAL_COLOR
    ratio = row["geo_mean_ratio"]
    ax.errorbar(
        ratio, y, xerr=[[ratio - row["lo"]], [row["hi"] - ratio]],
        fmt=TIER_STYLES[tier].marker, color=color, mfc=tier_face_color(tier, color),
        zorder=3, **size,
    )  # fmt: skip
    if alpha is not None and row["p_holm"] < alpha:
        left = ratio < 1
        ax.annotate(
            f"{ratio:.2f}", (row["lo"] if left else row["hi"], y),
            xytext=(-4 if left else 4, 0), textcoords="offset points",
            ha="right" if left else "left", va="center", fontsize=fontsize,
        )  # fmt: skip


def draw_band(ax: Axes, x: pd.Series, lo: pd.Series, hi: pd.Series, color: str) -> None:
    """Shade the interval band from `lo` to `hi` over `x` in the style shared by all figures."""
    ax.fill_between(
        x, lo, hi, facecolor=color, edgecolor=color, alpha=BAND_ALPHA, lw=BAND_EDGE_WIDTH
    )


# Methods of the ratio interval plot, from bottom to top. ASE is left out because its
# ratios (1.3 to 3.8 on the development suite) would compress the axis for the others.
RATIO_INTERVAL_METHODS = (
    "StratifiedSampleMeanProportional",
    "StratifiedSampleMeanBalanced",
    "PredictionPoweredActiveTesting",
    "KossenActiveTesting",
)
# Surrogate-based sampling methods drawn in the ratio curves.
RATIO_CURVE_METHODS = ("KossenActiveTesting", "PredictionPoweredActiveTesting")
# Columns of `statistics.ratio_curves` that bound each kind of band.
RATIO_BAND_COLUMNS = {"pointwise": ("lo", "hi"), "simultaneous": ("sim_lo", "sim_hi")}


@contextmanager
def figure_style() -> Iterator[None]:
    """Apply the shared figure style: seaborn's white axes in the paper context.

    The style keeps the sans-serif fonts already in force (matplotlib's default is DejaVu
    Sans). Seaborn's style puts Arial first, but figures are saved after this context closes
    and are then drawn in the fonts in force outside it, so a layout sized for Arial (tight
    layout, tick thinning, count columns) would not fit the wider text that is drawn.
    """
    style = {
        **sns.axes_style("white"),
        **sns.plotting_context("paper", font_scale=1.1),
        "font.sans-serif": mpl.rcParams["font.sans-serif"],
    }
    with mpl.rc_context(style):
        yield


def save_figure(figure: Figure, directory: Path, name: str) -> list[Path]:
    """Write `<name>.pdf` and a `PNG_DPI` `<name>.png` into `directory`. Returns the paths."""
    directory.mkdir(parents=True, exist_ok=True)
    paths = [directory / f"{name}.pdf", directory / f"{name}.png"]
    figure.savefig(paths[0], bbox_inches="tight")
    figure.savefig(paths[1], dpi=PNG_DPI, bbox_inches="tight")
    return paths


def present_diseases(frame: pd.DataFrame) -> list[str]:
    """The diseases in `frame`, in the panel order of `DISEASE_LABELS`."""
    return [disease for disease in DISEASE_LABELS if disease in set(frame["disease"])]


def set_ratio_ticks(axis, lower: float, upper: float) -> None:
    """Label a log ratio axis (`ax.xaxis` or `ax.yaxis`) with plain `RATIO_TICKS`."""
    ticks = [tick for tick in RATIO_TICKS if lower <= tick <= upper]
    axis.set_ticks(ticks, [f"{tick:g}" for tick in ticks])
    axis.set_minor_locator(mpl.ticker.NullLocator())


def label_better_region(ax: Axes, y: float, va: str) -> None:
    """Write 'better than uniform' at height `y` (axes coordinates) on the left of `ax`."""
    ax.text(
        0.02,
        y,
        "better than uniform",
        transform=ax.transAxes,
        fontsize=7.5,
        color=NEUTRAL_COLOR,
        va=va,
    )


def ratio_interval_plot(
    summary: pd.DataFrame,
    methods: tuple[str, ...] = RATIO_INTERVAL_METHODS,
    alpha: float = ALPHA,
    figsize: tuple[float, float] = (FULL_WIDTH, 3.0),
) -> Figure:
    """Geometric-mean MSE ratio with its 95% interval, one panel per disease.

    `summary` is the output of `statistics.geo_mean_ratio_summary`. Hollow circles are the
    cheap surrogate tier, filled circles the expensive one, and grey squares the methods that
    use no surrogate. Intervals are unadjusted, and the ratio is printed next to an interval
    when its Holm-adjusted p-value is below `alpha`.
    """
    shown = summary[summary["method"].isin(methods)]
    diseases = present_diseases(shown)
    row_of = {method: i for i, method in enumerate(methods)}

    with figure_style():
        figure = Figure(figsize=figsize)
        axes = figure.subplots(1, len(diseases), sharex=True, sharey=True, squeeze=False)[0]
        x_min, x_max = shown["lo"].min() / 1.12, shown["hi"].max() * 1.05
        for ax, disease in zip(axes, diseases):
            ax.axvspan(x_min, 1, color=BETTER_REGION_COLOR, lw=0, zorder=0)
            ax.axvline(1, color="black", lw=0.8, zorder=1)
            for _, row in shown[shown["disease"] == disease].iterrows():
                y = row_of[row["method"]] + TIER_STYLES[row["surrogate_tier"]].offset
                size = {"ms": 6, "lw": 1.3, "capsize": 2.5}
                draw_interval(ax, row, y, DISEASE_COLORS[disease], size, alpha)
            ax.set_xscale("log")
            ax.set_xlim(x_min, x_max)
            set_ratio_ticks(ax.xaxis, x_min, x_max)
            ax.set_yticks(range(len(methods)), [METHOD_LABELS[method] for method in methods])
            ax.set_ylim(-0.6, len(methods) - 0.4)
            ax.set_title(DISEASE_LABELS[disease], loc="left")
            ax.set_xlabel("MSE relative to uniform sampling\n(geometric mean over budgets)")
            ax.tick_params(length=2)
            sns.despine(ax=ax)
        label_better_region(axes[0], 0.985, va="top")
        handles = tier_legend_handles(("cheap", "expensive", NO_SURROGATE_TIER), ms=6)
        figure.legend(
            handles=handles, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.98)
        )
        figure.tight_layout()
    return figure


def ratio_curve_plot(
    curves: pd.DataFrame,
    methods: tuple[str, ...] = RATIO_CURVE_METHODS,
    band: str = "simultaneous",
    figsize: tuple[float, float] = (FULL_WIDTH, 3.0),
) -> Figure:
    """MSE ratio against uniform sampling versus budget, one panel per disease.

    `curves` holds the rows of `statistics.ratio_curves` for one surrogate tier. The shaded
    area is the simultaneous 95% band by default, which covers a method's whole curve at
    once, so the method beats uniform with 95% confidence at every budget where its band
    lies below 1. `band="pointwise"` draws the per-budget intervals instead.
    """
    lo, hi = RATIO_BAND_COLUMNS[band]
    shown = curves[curves["method"].isin(methods)].dropna(subset=["mse_ratio"])
    diseases = present_diseases(shown)

    with figure_style():
        figure = Figure(figsize=figsize)
        axes = figure.subplots(1, len(diseases), sharex=True, sharey=True, squeeze=False)[0]
        y_min, y_max = shown[lo].min() / 1.05, shown[hi].max() * 1.05
        for ax, disease in zip(axes, diseases):
            ax.axhspan(y_min, 1, color=BETTER_REGION_COLOR, lw=0, zorder=0)
            ax.axhline(1, color="black", lw=0.8, zorder=1)
            for method in methods:
                curve = shown[(shown["disease"] == disease) & (shown["method"] == method)]
                curve = curve.sort_values("budget")
                color, line_style = METHOD_STYLES[method]
                draw_band(ax, curve["budget"], curve[lo], curve[hi], color)
                ax.plot(
                    curve["budget"], curve["mse_ratio"], color=color, ls=line_style, lw=1.6,
                    label=METHOD_LABELS[method],
                )  # fmt: skip
            ax.set_yscale("log")
            ax.set_ylim(y_min, y_max)
            set_ratio_ticks(ax.yaxis, y_min, y_max)
            ax.set_xlim(0, shown["budget"].max())
            ax.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
            ax.set_title(DISEASE_LABELS[disease], loc="left")
            ax.set_xlabel("Labeled share of the pool")
            ax.tick_params(length=2)
            sns.despine(ax=ax)
        axes[0].set_ylabel("MSE relative to uniform sampling")
        label_better_region(axes[0], 0.03, va="bottom")
        handles, labels = axes[0].get_legend_handles_labels()
        figure.legend(
            handles, labels, loc="lower center", ncol=len(methods), frameon=False,
            bbox_to_anchor=(0.5, 0.98),
        )  # fmt: skip
        figure.tight_layout()
    return figure


# Ratio ticks of the band interval plot, sparse enough for a third of the text width.
BAND_RATIO_TICKS = (0.3, 0.4, 0.5, 0.7, 1, 1.5, 2, 3)


def band_ratio_interval_plot(
    band_summary: pd.DataFrame,
    methods: tuple[str, ...] = RATIO_INTERVAL_METHODS,
    alpha: float = ALPHA,
    figsize: tuple[float, float] = (FULL_WIDTH, 4.8),
) -> Figure:
    """The ratio interval plot per budget band: diseases in rows, bands in columns.

    `band_summary` is the output of `statistics.band_ratio_summary`. Markers and labels are
    as in `ratio_interval_plot`, and reading a row from left to right shows how a method
    changes as more of the pool is labeled.
    """
    shown = band_summary[band_summary["method"].isin(methods)]
    diseases = present_diseases(shown)
    present_bands = set(shown["band"])
    bands = [band for band in shown["band"].cat.categories if band in present_bands]
    row_of = {method: i for i, method in enumerate(methods)}

    with figure_style():
        figure = Figure(figsize=figsize, layout="constrained")
        figure.get_layout_engine().set(w_pad=0.1, h_pad=0.06)  # margins in inches
        axes = figure.subplots(len(diseases), len(bands), sharex=True, sharey=True, squeeze=False)
        x_min, x_max = shown["lo"].min() / 1.3, shown["hi"].max() * 1.05
        for row_axes, disease in zip(axes, diseases):
            for ax, band in zip(row_axes, bands):
                ax.axvspan(x_min, 1, color=BETTER_REGION_COLOR, lw=0, zorder=0)
                ax.axvline(1, color="black", lw=0.8, zorder=1)
                in_panel = shown[(shown["disease"] == disease) & (shown["band"] == band)]
                for _, row in in_panel.iterrows():
                    y = row_of[row["method"]] + TIER_STYLES[row["surrogate_tier"]].offset
                    size = {"ms": 5, "lw": 1.2, "capsize": 2}
                    draw_interval(ax, row, y, DISEASE_COLORS[disease], size, alpha, fontsize=7.5)
                ax.set_xscale("log")
                ax.set_xlim(x_min, x_max)
                # Fewer ticks than `RATIO_TICKS`, since three panels share the width.
                ticks = [tick for tick in BAND_RATIO_TICKS if x_min <= tick <= x_max]
                ax.set_xticks(ticks, [f"{tick:g}" for tick in ticks])
                ax.minorticks_off()
                ax.set_yticks(range(len(methods)), [METHOD_LABELS[method] for method in methods])
                ax.set_ylim(-0.6, len(methods) - 0.4)
                ax.set_title(f"{DISEASE_LABELS[disease]}, {band}", loc="left", fontsize=9)
                ax.tick_params(length=2)
                sns.despine(ax=ax)
        figure.supxlabel(
            "MSE relative to uniform sampling\n"
            "(geometric mean over the budgets of the band, a labeled share of the pool)",
            fontsize=9.5,
        )
        handles = tier_legend_handles(("cheap", "expensive", NO_SURROGATE_TIER), ms=5)
        # The constrained layout reserves room for the legend and the long row labels.
        figure.legend(handles=handles, loc="outside upper center", ncol=3, frameon=False)
    return figure


def write_ratio_figures(
    directory: Path, summary: pd.DataFrame, curves: pd.DataFrame
) -> list[Path]:
    """Write `ratio_intervals` and `ratio_curves_<tier>` for every surrogate tier."""
    written = save_figure(ratio_interval_plot(summary), directory, "ratio_intervals")
    for tier, tier_curves in curves.groupby("surrogate_tier"):
        written += save_figure(ratio_curve_plot(tier_curves), directory, f"ratio_curves_{tier}")
    return written


# The two rows of the label savings figures: column of `statistics.label_savings` -> axis label.
LABEL_SAVINGS_ROWS = {
    "labels_saved": "Labels saved",
    "share_saved": "Labels saved (% of uniform's)",
}
# Methods of the label savings figure with ASE.
LABEL_SAVINGS_ASE_METHODS = (*RATIO_CURVE_METHODS, statistics.ASE)
# Vertical limits of the figure with ASE. ASE's savings fall steeply with the budget (at 500
# labels of the glaucoma pools it has the error of uniform sampling with fewer than 20), so limits
# that held its whole curve would flatten the other methods. ASE therefore leaves the panels
# where it needs far more labels than uniform. The limits of the labels are shares of the
# pool: -200 to 250 labels for a pool of 1,000.
ASE_LABELS_SAVED_LIMITS = (-0.2, 0.25)
ASE_SHARE_SAVED_LIMITS = (-1.0, 1.0)


def label_savings_limits(
    savings: pd.DataFrame, methods: tuple[str, ...] = RATIO_CURVE_METHODS
) -> dict[str, tuple[float, float]]:
    """Vertical limits per row of `label_savings_plot` that hold zero and every band."""
    shown = savings[savings["method"].isin(methods)]
    return {
        column: (
            1.05 * min(shown[f"{column}_sim_lo"].min(), 0),
            1.05 * max(shown[f"{column}_sim_hi"].max(), 0),
        )
        for column in LABEL_SAVINGS_ROWS
    }


def label_savings_plot(
    savings: pd.DataFrame,
    methods: tuple[str, ...] = RATIO_CURVE_METHODS,
    limits: dict[str, tuple[float, float]] | None = None,
    figsize: tuple[float, float] = (FULL_WIDTH, 5.2),
) -> Figure:
    """Labels saved against uniform sampling versus labels acquired, one column per disease.

    `savings` holds the rows of `statistics.label_savings` for one surrogate tier. The top row
    shows the number of labels saved and the bottom row their share of the labels uniform
    sampling would need. `limits` gives the vertical limits of each row, and a curve is cut
    off where it leaves them. By default they hold every band (`label_savings_limits`).

    The shaded area is the simultaneous 95% band, as in `ratio_curve_plot`, because a curve is
    read over all its budgets at once: the method saves labels with 95% confidence at every
    budget where its band lies above zero. The label savings table
    (`tables.label_savings_table_latex`) has the narrower pointwise intervals instead, because
    each of its cells is read on its own. The two therefore differ at the same budget.
    """
    shown = savings[savings["method"].isin(methods)]
    diseases = present_diseases(shown)
    limits = limits or label_savings_limits(savings, methods)

    with figure_style():
        figure = Figure(figsize=figsize)
        axes = figure.subplots(
            len(LABEL_SAVINGS_ROWS), len(diseases), sharex="col", sharey="row", squeeze=False
        )
        for row_axes, (column, axis_label) in zip(axes, LABEL_SAVINGS_ROWS.items()):
            y_min, y_max = limits[column]
            for ax, disease in zip(row_axes, diseases):
                in_disease = shown[shown["disease"] == disease]
                ax.axhspan(0, y_max, color=BETTER_REGION_COLOR, lw=0, zorder=0)
                ax.axhline(0, color="black", lw=0.8, zorder=1)
                for method in methods:
                    curve = in_disease[in_disease["method"] == method].sort_values("n_labels")
                    color, line_style = METHOD_STYLES[method]
                    lo, hi = curve[f"{column}_sim_lo"], curve[f"{column}_sim_hi"]
                    draw_band(ax, curve["n_labels"], lo, hi, color)
                    ax.plot(
                        curve["n_labels"], curve[column], color=color, ls=line_style, lw=1.6,
                        label=METHOD_LABELS[method],
                    )  # fmt: skip
                ax.set_ylim(y_min, y_max)
                ax.set_xlim(0, in_disease["n_labels"].max())
                ax.tick_params(length=2)
                sns.despine(ax=ax)
            row_axes[0].set_ylabel(axis_label)
        # Written once, where the relative bands are narrow enough to leave the corner free.
        axes[1, 0].text(
            0.98, 0.96, "fewer labels than uniform", transform=axes[1, 0].transAxes,
            ha="right", va="top", fontsize=7.5, color=NEUTRAL_COLOR,
        )  # fmt: skip
        axes[1, 0].yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
        for top, bottom, disease in zip(axes[0], axes[1], diseases):
            pool_size = shown.loc[shown["disease"] == disease, "pool_size"].iloc[0]
            top.set_title(DISEASE_LABELS[disease], loc="left")
            bottom.set_xlabel(f"Labels acquired (pool of {pool_size:,})")
        handles, labels = axes[0, 0].get_legend_handles_labels()
        figure.legend(
            handles, labels, loc="lower center", ncol=len(methods), frameon=False,
            bbox_to_anchor=(0.5, 0.98),
        )  # fmt: skip
        figure.tight_layout()
    return figure


def write_label_savings_figures(directory: Path, savings: pd.DataFrame) -> list[Path]:
    """Write `label_savings_<tier>` for every surrogate tier, and `label_savings_ase`.

    `savings` is the output of `statistics.label_savings`. The tier figures show Kossen and
    PPAT, each with its own vertical limits, like `ratio_curves_<tier>`. `label_savings_ase`
    adds ASE to the expensive tier, with the limits of `ASE_LABELS_SAVED_LIMITS` and
    `ASE_SHARE_SAVED_LIMITS`.
    """
    written = []
    for tier, in_tier in savings.groupby("surrogate_tier"):
        figure = label_savings_plot(in_tier)
        written += save_figure(figure, directory, f"label_savings_{tier}")
    lower, upper = ASE_LABELS_SAVED_LIMITS
    pool_size = savings["pool_size"].max()
    ase_limits = {
        "labels_saved": (lower * pool_size, upper * pool_size),
        "share_saved": ASE_SHARE_SAVED_LIMITS,
    }
    expensive = savings[savings["surrogate_tier"] == "expensive"]
    figure = label_savings_plot(expensive, LABEL_SAVINGS_ASE_METHODS, ase_limits)
    return written + save_figure(figure, directory, "label_savings_ase")


# Line style of ASE per surrogate tier in the ASE RMSE figure.
ASE_TIER_LINE_STYLES = {"cheap": "--", "expensive": "-"}
# Symbols of the crossover markers in the panel notes: hollow (cheap) and filled (expensive).
CROSSOVER_SYMBOLS = {"cheap": "○", "expensive": "●"}
# RMSE ticks shown on the log axis of the ASE RMSE figure, kept to those inside the limits.
RMSE_TICKS = (0.005, 0.01, 0.02, 0.03, 0.05, 0.1, 0.2, 0.3, 0.5)


def ase_rmse_plot(
    curves: pd.DataFrame,
    crossover: pd.DataFrame,
    figsize: tuple[float, float] = (FULL_WIDTH, 3.2),
) -> Figure:
    """RMSE of ASE (one line per surrogate tier) and of uniform sampling versus budget.

    `curves` is the output of `statistics.rmse_curves` and `crossover` that of
    `statistics.ase_crossover`. ASE is left out of the ratio figures because its error barely
    changes with the budget. Uniform does not depend on the surrogate, so it is drawn once,
    from the first tier. Hollow (cheap) and filled (expensive) markers show the crossover
    budgets, which are also written in the corner of each panel. Bands are pointwise 95%
    bootstrap intervals.
    """
    ase = statistics.ASE
    crossover = crossover.set_index(["disease", "surrogate_tier"])
    tiers = [tier for tier in TIER_LABELS if tier in set(curves["surrogate_tier"])]
    shown = curves[curves["method"].isin([ase, BASELINE])]
    diseases = present_diseases(shown)
    ase_color = METHOD_STYLES[ase][0]
    uniform_color = METHOD_STYLES[BASELINE][0]

    def draw(ax: Axes, curve: pd.DataFrame, color: str, line_style: str) -> None:
        curve = curve.sort_values("budget")
        draw_band(ax, curve["budget"], curve["lo"], curve["hi"], color)
        ax.plot(curve["budget"], curve["rmse"], color=color, ls=line_style, lw=1.6)

    with figure_style():
        figure = Figure(figsize=figsize)
        axes = figure.subplots(1, len(diseases), sharex=True, sharey=True, squeeze=False)[0]
        y_min, y_max = shown["lo"].min() / 1.05, shown["hi"].max() * 1.05
        for ax, disease in zip(axes, diseases):
            in_disease = shown[shown["disease"] == disease]
            uniform = in_disease[
                (in_disease["method"] == BASELINE) & (in_disease["surrogate_tier"] == tiers[0])
            ]
            draw(ax, uniform, uniform_color, "-")
            notes = ["Uniform is better from"]
            for tier in tiers:
                curve = in_disease[
                    (in_disease["method"] == ase) & (in_disease["surrogate_tier"] == tier)
                ]
                draw(ax, curve, ase_color, ASE_TIER_LINE_STYLES[tier])
                row = crossover.loc[(disease, tier)]
                if pd.notna(row["crossover_budget"]):
                    ax.plot(
                        row["crossover_budget"], row["ase_rmse_at_crossover"], marker="o", ms=6,
                        color=ase_color, mfc=tier_face_color(tier, ase_color), zorder=4,
                    )  # fmt: skip
                    notes.append(
                        f"{CROSSOVER_SYMBOLS[tier]} {TIER_LABELS[tier].lower()}: "
                        f"{row['crossover_budget']:.0%}"
                    )
            ax.text(
                0.98, 0.97, "\n".join(notes), transform=ax.transAxes, ha="right", va="top",
                fontsize=8, linespacing=1.4,
            )  # fmt: skip
            ax.set_yscale("log")
            ax.set_ylim(y_min, y_max)
            ticks = [tick for tick in RMSE_TICKS if y_min <= tick <= y_max]
            ax.set_yticks(ticks, [f"{tick:g}" for tick in ticks])
            ax.yaxis.set_minor_locator(mpl.ticker.NullLocator())
            ax.set_xlim(0, shown["budget"].max())
            ax.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
            ax.set_title(DISEASE_LABELS[disease], loc="left")
            ax.set_xlabel("Labeled share of the pool")
            ax.tick_params(length=2)
            sns.despine(ax=ax)
        axes[0].set_ylabel("RMSE of the risk estimate")
        handles = [Line2D([], [], color=uniform_color, lw=1.6, label="Uniform")]
        handles += [
            Line2D(
                [], [], color=ase_color, lw=1.6, ls=ASE_TIER_LINE_STYLES[tier], marker="o", ms=6,
                mfc=tier_face_color(tier, ase_color),
                label=f"ASE, {TIER_LABELS[tier].lower()} ({TIER_COST_LABELS[tier]})",
            )
            for tier in tiers
        ]  # fmt: skip
        figure.legend(
            handles=handles, loc="lower center", ncol=len(handles), frameon=False,
            bbox_to_anchor=(0.5, 0.98), handlelength=3.2,
        )  # fmt: skip
        figure.tight_layout()
    return figure


# Reporting groups of the subgroup RMSE figure with their colour and line style. Each attribute
# has one hue, and its smaller groups are darker, so the order of the shades shows whether the
# error follows the size of the group.
GROUP_STYLES = {
    "race=white": ("#6da7ec", "-"),
    "race=black": ("#2a78d6", "-"),
    "race=asian": ("#0d366b", "-"),
    "gender=female": ("#ec835a", "--"),
    "gender=male": ("#a33a10", "--"),
}
SUBGROUP_RMSE_METHODS = (
    BASELINE,
    "KossenActiveTesting",
    "PredictionPoweredActiveTesting",
    "StratifiedSampleMeanBalanced",
)
# Lowest RMSE on the log axis. The error is zero once every member of a group is labelled, so
# a line leaves the panel there.
SUBGROUP_RMSE_FLOOR = 0.01


def subgroup_rmse_plot(
    rmse: pd.DataFrame,
    surrogate_tier: str = "expensive",
    figsize: tuple[float, float] = (FULL_WIDTH, 4.2),
) -> Figure:
    """RMSE of every reporting group versus budget, one panel per method and disease.

    `rmse` is the output of `statistics.subgroup_rmse`. The methods that use a surrogate are
    those of `surrogate_tier`. All panels share their axes.
    """
    shown = rmse[
        rmse["surrogate_tier"].isin((surrogate_tier, NO_SURROGATE_TIER))
        & rmse["method"].isin(SUBGROUP_RMSE_METHODS)
    ]
    diseases = present_diseases(shown)
    groups = [group for group in GROUP_STYLES if group in set(shown["group"])]
    method_labels = {BASELINE: "Uniform", **METHOD_LABELS}
    with figure_style():
        figure = Figure(figsize=figsize)
        axes = figure.subplots(
            len(diseases), len(SUBGROUP_RMSE_METHODS), sharex=True, sharey=True, squeeze=False
        )
        y_max = shown["rmse"].max() * 1.1
        ticks = [tick for tick in RMSE_TICKS if SUBGROUP_RMSE_FLOOR <= tick <= y_max]
        for row_axes, disease in zip(axes, diseases):
            for ax, method in zip(row_axes, SUBGROUP_RMSE_METHODS):
                in_panel = shown[(shown["disease"] == disease) & (shown["method"] == method)]
                for group in groups:
                    curve = in_panel[in_panel["group"] == group].sort_values("n_labels")
                    color, line_style = GROUP_STYLES[group]
                    ax.plot(
                        curve["n_labels"], curve["rmse"].where(curve["rmse"] > 0),
                        color=color, ls=line_style, lw=1.6,
                    )  # fmt: skip
                ax.set_yscale("log")
                ax.set_ylim(SUBGROUP_RMSE_FLOOR, y_max)
                ax.set_yticks(ticks, [f"{tick:g}" for tick in ticks])
                ax.yaxis.set_minor_locator(mpl.ticker.NullLocator())
                ax.set_xlim(0, shown["n_labels"].max())
                ax.grid(axis="y", color="#e4e3df", lw=0.6)
                ax.tick_params(length=2)
                sns.despine(ax=ax)
            row_axes[0].set_ylabel(f"RMSE, {DISEASE_LABELS[disease]}")
        for top, bottom, method in zip(axes[0], axes[-1], SUBGROUP_RMSE_METHODS):
            top.set_title(method_labels[method], loc="left")
            bottom.set_xlabel("Labels acquired")
        handles = [
            Line2D(
                [], [], color=GROUP_STYLES[group][0], ls=GROUP_STYLES[group][1], lw=1.6,
                label=group.split("=", 1)[1].capitalize(),
            )
            for group in groups
        ]  # fmt: skip
        figure.legend(
            handles=handles, loc="lower center", ncol=len(handles), frameon=False,
            bbox_to_anchor=(0.5, 0.98), handlelength=2.6,
        )  # fmt: skip
        figure.tight_layout()
    return figure


# Surrogate kinds whose runs form the oracle lines: the perfect oracle and the noisy oracles.
# Runs of the model-noisy oracle in an older suite are not drawn.
ORACLE_KINDS = ("oracle", "noisy_oracle")
# The label noise axis is linear below this level, the lowest one the thesis suite runs, and
# logarithmic above it, so that the perfect oracle can be drawn at zero.
ORACLE_NOISE_LINEAR_BELOW = 0.01
ORACLE_NOISE_TICKS = (0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5)
# The axis ends just outside the perfect oracle and the highest noise level (0.5, where a
# label says nothing about the class), so their markers are not cut off.
ORACLE_NOISE_LIMITS = (-0.0012, 0.56)
# Ratio ticks of the oracle figure, which spans three orders of magnitude.
ORACLE_RATIO_TICKS = (0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 4)


def _draw_oracle_line(ax: Axes, oracles: pd.DataFrame, method: str) -> None:
    """The MSE ratio of `method` at every measured noise level, with its interval band."""
    color, line_style = METHOD_STYLES[method]
    line = oracles[oracles["method"] == method].sort_values("oracle_noise")
    draw_band(ax, line["oracle_noise"], line["lo"], line["hi"], color)
    ax.plot(
        line["oracle_noise"], line["geo_mean_ratio"], color=color, ls=line_style, lw=1.4,
        marker="o", ms=3.5, label=f"{METHOD_LABELS[method]}, oracle", zorder=3,
    )  # fmt: skip


def _draw_realized_ratios(ax: Axes, realized: pd.DataFrame) -> None:
    """A labeled horizontal line at the MSE ratio each method reaches with the deep ensemble.

    The highest line is labeled above and the others below, so that close lines stay readable.
    """
    for _, row in realized.iterrows():
        color, line_style = METHOD_STYLES[row["method"]]
        ratio = row["geo_mean_ratio"]
        ax.axhline(ratio, color=color, ls=line_style, lw=0.9, alpha=0.75, zorder=2)
        above = ratio == realized["geo_mean_ratio"].max()
        ax.annotate(
            f"{METHOD_LABELS[row['method']]}, deep ensemble: {ratio:.2f}", (0, ratio),
            xytext=(2, 3 if above else -3), textcoords="offset points",
            va="bottom" if above else "top", fontsize=7, color=color,
        )  # fmt: skip


def oracle_noise_plot(
    quality: pd.DataFrame, figsize: tuple[float, float] = (FULL_WIDTH, 3.1)
) -> Figure:
    """MSE ratio with oracle surrogates against their label noise, one panel per disease.

    `quality` is the output of `statistics.surrogate_quality_summary`. Each method has one line
    over the noise levels, which starts at the perfect oracle (no noise) and shows how the MSE
    ratio rises as the surrogate degrades. Only the marked levels were measured, and the 95%
    bands join their intervals. The horizontal lines are the ratios the same methods reach with
    the deep ensemble. In a multi-seed set these combine every model seed, while the oracle
    lines cover only the seeds that ran the oracle sweeps.
    """
    oracles = quality[quality["surrogate_kind"].isin(ORACLE_KINDS)]
    realized = quality[quality["surrogate_tier"] == "expensive"]
    shown = pd.concat([oracles, realized])
    diseases = present_diseases(shown)
    with figure_style():
        figure = Figure(figsize=figsize)
        axes = figure.subplots(1, len(diseases), sharex=True, sharey=True, squeeze=False)[0]
        y_min, y_max = shown["lo"].min() / 1.25, shown["hi"].max() * 1.25
        for ax, disease in zip(axes, diseases):
            ax.axhline(1, color="black", lw=0.8, zorder=1)
            for method in statistics.SURROGATE_QUALITY_METHODS:
                _draw_oracle_line(ax, oracles[oracles["disease"] == disease], method)
            _draw_realized_ratios(ax, realized[realized["disease"] == disease])
            ax.set_xscale("symlog", linthresh=ORACLE_NOISE_LINEAR_BELOW, linscale=0.6)
            ax.set_xlim(ORACLE_NOISE_LIMITS)
            ax.set_xticks(ORACLE_NOISE_TICKS, [f"{tick:g}" for tick in ORACLE_NOISE_TICKS])
            ax.set_yscale("log")
            ax.set_ylim(y_min, y_max)
            _ticks_within(ax.yaxis, ORACLE_RATIO_TICKS, y_min, y_max)
            ax.minorticks_off()
            ax.set_title(DISEASE_LABELS[disease], loc="left")
            ax.set_xlabel("Label noise of the oracle ($p$)")
            ax.tick_params(length=2)
            sns.despine(ax=ax)
        axes[0].set_ylabel("MSE relative to uniform sampling")
        handles, labels = axes[0].get_legend_handles_labels()
        figure.legend(
            handles, labels, loc="lower center", ncol=len(handles), frameon=False,
            bbox_to_anchor=(0.5, 0.98),
        )  # fmt: skip
        figure.tight_layout()
    return figure


def write_surrogate_quality(directory: Path, quality: pd.DataFrame) -> list[Path]:
    """Write `surrogate_quality.csv` and the `oracle_noise` figure into `directory`."""
    directory.mkdir(parents=True, exist_ok=True)
    csv_path = directory / "surrogate_quality.csv"
    quality.to_csv(csv_path, index=False)
    return [csv_path, *save_figure(oracle_noise_plot(quality), directory, "oracle_noise")]


# Line style and legend label of the line where the MSE ratio equals the predicted one.
IDENTITY_LINE_STYLE = "--"
IDENTITY_LABEL = "MSE ratio = predicted variance ratio"
# Candidate ticks of a logarithmic diagnostic axis in the diagnostics scatter.
DIAGNOSTIC_LOG_TICKS = (0.8, 0.9, 1, 1.1, 1.2, 1.3)


def _decade_ticks(axis, lower: float, upper: float) -> None:
    """Label a log axis with every power of ten from below `lower` to above `upper`."""
    exponents = range(int(np.floor(np.log10(lower))), int(np.ceil(np.log10(upper))) + 1)
    ticks = [10.0**exponent for exponent in exponents]
    axis.set_ticks(ticks, [f"{tick:g}" for tick in ticks])


def _ticks_within(axis, candidates: tuple[float, ...], lower: float, upper: float) -> None:
    ticks = [tick for tick in candidates if lower < tick < upper]
    axis.set_ticks(ticks, [f"{tick:g}" for tick in ticks])


def diagnostics_scatter_plot(
    points: pd.DataFrame,
    fits: pd.DataFrame,
    bands: pd.DataFrame,
    panels: tuple,
    figsize: tuple[float, float] = (FULL_WIDTH, 3.0),
) -> Figure:
    """The measured MSE ratio of every model seed against the diagnostic that predicts it.

    `points`, `fits` and `bands` come from `seed_set.diagnostic_points` and
    `seed_set.diagnostic_fits`, and `panels` are the `seed_set.DiagnosticPanel`s to draw, one
    panel each. A point is one model seed in one disease (colour) and surrogate tier (hollow
    for the cheap tier, filled for the expensive one), with the 95% interval of its own MSE
    ratio as a thin bar. Each disease has its own least-squares line, solid within the range of
    its points and dotted from there to the edges of the panel. The extension is an
    extrapolation, drawn only so that the slope stays visible where the points of a disease
    lie close together. Each panel states, per disease, the correlation of the log MSE ratio with the diagnostic and
    its 95% bootstrap interval over model seeds. The interval carries the uncertainty of the
    fit, so the band of the line in `bands` is not drawn, which keeps the panel readable. A
    panel with an identity line marks with dashes where the measured ratio equals the
    predicted one. Panels with `shared_axes` get the limits of their points taken together
    on both axes, and only the first of them labels its y-axis ticks.
    """
    diseases = present_diseases(points)
    shared_methods = [panel.method for panel in panels if panel.shared_axes]
    in_shared_panels = points[points["method"].isin(shared_methods)]
    with figure_style():
        figure = Figure(figsize=figsize)
        axes = figure.subplots(1, len(panels), squeeze=False)[0]
        for ax, panel in zip(axes, panels):
            in_panel = points[points["method"] == panel.method]
            ax.axhline(1, color="black", lw=0.8, zorder=1)
            if panel.identity_line:
                ax.axline(
                    (1, 1), (1.1, 1.1), color=NEUTRAL_COLOR, ls=IDENTITY_LINE_STYLE, lw=0.8,
                    zorder=1,
                )  # fmt: skip
            # The points that set the limits of the panel.
            in_limits = in_shared_panels if panel.shared_axes else in_panel
            x_lower, x_upper = in_limits["value"].min(), in_limits["value"].max()
            if panel.log_x:
                x_lower, x_upper = x_lower / 1.03, x_upper * 1.03
            else:
                margin = 0.05 * (x_upper - x_lower)
                x_lower, x_upper = x_lower - margin, x_upper + margin
            panel_fits = fits[fits["method"] == panel.method].set_index("disease")
            for row, disease in enumerate(d for d in diseases if d in panel_fits.index):
                color = DISEASE_COLORS[disease]
                fit = panel_fits.loc[disease]
                band = bands[(bands["method"] == panel.method) & (bands["disease"] == disease)]
                # The fitted line across the whole panel, dotted where it leaves the points
                # of its disease.
                extent = np.array([x_lower, x_upper])
                fitted_extent = np.log(extent) if panel.log_x else extent
                ax.plot(
                    extent, np.exp(fit["slope"] * fitted_extent + fit["intercept"]),
                    color=color, lw=0.9, ls=":", zorder=2,
                )  # fmt: skip
                ax.plot(band["value"], band["fit"], color=color, lw=1.2, zorder=2)
                ax.text(
                    0.03, 0.97 - 0.07 * row,
                    f"r = {fit['correlation']:.2f} "
                    f"[{fit['correlation_lo']:.2f}, {fit['correlation_hi']:.2f}]",
                    transform=ax.transAxes, ha="left", va="top", fontsize=7, color=color,
                )  # fmt: skip
            for (disease, tier), group in in_panel.groupby(["disease", "surrogate_tier"]):
                color = DISEASE_COLORS[disease]
                ratio = group["geo_mean_ratio"]
                ax.errorbar(
                    group["value"], ratio, yerr=[ratio - group["lo"], group["hi"] - ratio],
                    fmt=TIER_STYLES[tier].marker, ms=4.5, color=color,
                    mfc=tier_face_color(tier, color), mec=color, mew=1.0, elinewidth=0.5,
                    alpha=0.9, zorder=3,
                )  # fmt: skip
            ax.set_yscale("log")
            lower, upper = in_limits["lo"].min(), in_limits["hi"].max()
            # Room above the points for one correlation per disease.
            ax.set_ylim(lower / 1.05, upper * (upper / lower) ** 0.2)
            if upper / lower > 20:
                _decade_ticks(ax.yaxis, lower, upper)
            else:
                set_ratio_ticks(ax.yaxis, lower, upper)
            if panel.log_x:
                ax.set_xscale("log")
                _ticks_within(ax.xaxis, DIAGNOSTIC_LOG_TICKS, x_lower, x_upper)
            ax.set_xlim(x_lower, x_upper)
            ax.minorticks_off()
            ax.set_title(METHOD_LABELS[panel.method], loc="left")
            ax.set_xlabel(panel.axis_label)
            ax.tick_params(length=2)
            if panel.shared_axes and panel.method != shared_methods[0]:
                ax.tick_params(labelleft=False)
            sns.despine(ax=ax)
        axes[0].set_ylabel("MSE relative to uniform sampling")
        marker = {"ls": "", "color": NEUTRAL_COLOR}
        # One legend column per encoding: the diseases, the surrogate tiers, then the lines.
        # The dotted extension of a fit has no entry. The caption of the figure explains it.
        columns = [
            [
                Line2D([], [], color=DISEASE_COLORS[d], lw=2, label=DISEASE_LABELS[d])
                for d in diseases
            ],
            [
                Line2D(
                    [], [], marker="o", ms=5, mfc="white", mew=1.0,
                    label=tier_label("cheap"), **marker,
                ),
                Line2D([], [], marker="o", ms=5, label=tier_label("expensive"), **marker),
            ],
            [Line2D([], [], color=NEUTRAL_COLOR, lw=1.2, label="Linear fit per disease")],
        ]  # fmt: skip
        if any(panel.identity_line for panel in panels):
            columns[-1].append(
                Line2D(
                    [], [], color=NEUTRAL_COLOR, ls=IDENTITY_LINE_STYLE, lw=0.8,
                    label=IDENTITY_LABEL,
                )
            )  # fmt: skip
        # Matplotlib fills a legend column by column, so every column gets the same number of
        # entries, with empty ones where it has fewer.
        empty = Line2D([], [], ls="", label="")
        n_rows = max(len(column) for column in columns)
        handles = [
            handle for column in columns for handle in column + [empty] * (n_rows - len(column))
        ]
        figure.legend(
            handles=handles, loc="lower center", ncol=len(columns), frameon=False,
            bbox_to_anchor=(0.5, 0.98),
        )  # fmt: skip
        figure.tight_layout()
    return figure


# Labels of the protected attributes in the subgroup interval plot, in row order.
ATTRIBUTE_LABELS = {
    "gender": "Gender",
    "race": "Race",
    "age_group": "Age",
    "ethnicity": "Ethnicity",
    "language": "Language",
    "maritalstatus": "Marital status",
}


def _group_label(group: str) -> str:
    """'Gender: Female' for the reporting group 'gender=female', other names unchanged.

    The group is capitalized as in the tables, as race groups are proper nouns.
    """
    if "=" not in group:
        return group
    attribute, value = group.split("=")
    return f"{ATTRIBUTE_LABELS.get(attribute, attribute)}: {value.capitalize()}"


# Count columns of the subgroup interval plot, left to right: the field of
# `pool_counts.expected_pool_counts` and its header.
COUNT_COLUMNS = (("n", "N"), ("pos", "pos."))
# Font sizes of the counts and of their headers in the subgroup interval plot.
COUNT_FONTSIZE = 7.5
COUNT_HEADER_FONTSIZE = 7
# Space in points between the axis and the `pos.` column, between the two columns, and
# between the `N` column and the group names.
COUNT_COLUMN_GAP = 6.0
# Smallest space in points between two ratio tick labels before one of them is dropped.
TICK_LABEL_GAP = 3.0
# Colour of a group that the label rule of ADR 0003 leaves out at every budget, and the note
# that stands where its interval would be.
LEFT_OUT_COLOR = "#a6a6a6"
LEFT_OUT_NOTE = "too few labels"


def text_width(text: str, font: FontProperties) -> float:
    """Width of `text` set in `font`, in points, without drawing a figure."""
    return TextPath((0, 0), text, prop=font).get_extents().width


def _count_column_offsets(counts: pd.DataFrame) -> tuple[list[float], float]:
    """Distance in points from the axis to the right edge of each column of `COUNT_COLUMNS`.

    Each column is as wide as its widest rounded count or header over every disease, so
    the columns line up between panels and three-digit counts never touch a neighbour.
    Also returns the distance from the axis to the right edge of the group names, which
    leaves `COUNT_COLUMN_GAP` between the names and the first column.
    """
    widths = {
        field: max(
            text_width(header, FontProperties(size=COUNT_HEADER_FONTSIZE, weight="bold")),
            *(
                text_width(f"{value:.0f}", FontProperties(size=COUNT_FONTSIZE))
                for value in counts[field]
            ),
        )
        for field, header in COUNT_COLUMNS
    }
    offsets = []
    offset = COUNT_COLUMN_GAP
    for field, _ in reversed(COUNT_COLUMNS):
        offsets.insert(0, offset)
        offset += widths[field] + COUNT_COLUMN_GAP
    return offsets, offset


def _draw_count_columns(
    ax: Axes,
    counts: pd.DataFrame,
    row_of: dict[str, int],
    offsets: list[float],
    left_out: set[str],
) -> None:
    """Write the rounded counts of each shown group in columns just left of `ax`.

    `counts` holds the groups of one disease, indexed by group. Positions are in points from
    the axis, so they do not depend on the panel width, and the texts belong to the axes,
    so `tight_layout` leaves room for them between the panels. The counts of the groups in
    `left_out` are drawn in `LEFT_OUT_COLOR`.
    """
    header_y = max(row_of.values()) + 0.75
    for (field, header), offset in zip(COUNT_COLUMNS, offsets):
        place = {
            "xycoords": ("axes fraction", "data"), "xytext": (-offset, 0),
            "textcoords": "offset points", "ha": "right", "va": "center",
        }  # fmt: skip
        ax.annotate(
            header, (0, header_y), fontsize=COUNT_HEADER_FONTSIZE, fontweight="bold",
            color=NEUTRAL_COLOR, **place,
        )  # fmt: skip
        for group, value in counts[field].items():
            if group in row_of:
                color = LEFT_OUT_COLOR if group in left_out else NEUTRAL_COLOR
                ax.annotate(
                    f"{value:.0f}", (0, row_of[group]), fontsize=COUNT_FONTSIZE, color=color,
                    **place,
                )  # fmt: skip


def thin_ratio_ticks(ax: Axes) -> None:
    """Drop ratio tick labels of `ax.xaxis` that would come closer than `TICK_LABEL_GAP`.

    Working outwards from the tick nearest to 1, a tick is kept only when its label clears
    the last kept one. Call it once the layout is final, since it uses the panel width.
    """
    ticks = list(ax.get_xticks())
    if len(ticks) < 2:
        return
    lower, upper = ax.get_xlim()
    figure = ax.get_figure()
    panel_width = ax.get_position().width * figure.get_figwidth() * 72

    def position(tick: float) -> float:
        return np.log(tick / lower) / np.log(upper / lower) * panel_width

    font = ax.get_xticklabels()[0].get_fontproperties()
    half_width = {tick: text_width(f"{tick:g}", font) / 2 for tick in ticks}
    anchor = min(ticks, key=lambda tick: abs(np.log(tick)))
    kept = [anchor]
    for side in ([t for t in ticks if t > anchor], [t for t in reversed(ticks) if t < anchor]):
        last = anchor
        for tick in side:
            if abs(position(tick) - position(last)) >= (
                half_width[tick] + half_width[last] + TICK_LABEL_GAP
            ):
                kept.append(tick)
                last = tick
    kept.sort()
    ax.xaxis.set_ticks(kept, [f"{tick:g}" for tick in kept])


def subgroup_ratio_interval_plot(
    summary: pd.DataFrame,
    counts: pd.DataFrame,
    alpha: float = ALPHA,
    figsize: tuple[float, float] | None = None,
) -> Figure:
    """Subgroup MSE ratios with their 95% intervals, one row per group and a panel per disease.

    `summary` is the output of `statistics.subgroup_ratio_summary` for one method, and
    `counts` the expected pool counts of `pool_counts.suite_pool_counts` (columns `disease`,
    `group`, `n` and `pos`). The overall risk and the geometric mean over the shown groups
    come first, then the reporting groups by attribute and by expected size. Left of each
    panel, `N` and `pos.` are the expected numbers of images and of positives of each group
    in one evaluation pool, rounded. The group names appear once, left of the first panel.
    Hollow circles are the cheap surrogate tier and filled circles the expensive one, as in
    the ratio interval plot. Intervals are unadjusted, and the ratio is printed next to an
    interval when its Holm-adjusted p-value is below `alpha`, as in the ratio interval plot.
    The overall risk is marked from the `p_holm` of the overall analysis that
    `statistics.with_overall_significance` carries into its row, and not marked without it.

    A group that the label rule leaves out at every budget (`n_budgets` 0 in `summary`)
    keeps its row in its usual place, greyed out: its counts are drawn in `LEFT_OUT_COLOR`
    and `LEFT_OUT_NOTE` stands where the interval would be, with no marker, interval or
    ratio. Its name is grey when it is left out in every panel. The x-limits and the
    significance marks come from the compared rows only. A group missing from `summary` is
    not shown at all.
    """
    expected_size = counts.groupby("group")["n"].max()
    groups = summary.loc[summary["attribute"] != "", ["attribute", "group"]].drop_duplicates()
    groups = groups.assign(size=groups["group"].map(expected_size).fillna(0))
    groups = groups.sort_values("size", ascending=False, kind="stable")
    attribute_order = {attribute: i for i, attribute in enumerate(ATTRIBUTE_LABELS)}
    groups = groups.sort_values("attribute", key=lambda a: a.map(attribute_order), kind="stable")
    order = [OVERALL_GROUP, ALL_GROUPS, *groups["group"]]
    row_of = {group: len(order) - 1 - i for i, group in enumerate(order)}  # first row on top
    diseases = present_diseases(summary)
    figsize = figsize or (FULL_WIDTH, 1.0 + 0.3 * len(order))
    left_out = summary[statistics.is_left_out(summary)]
    compared = summary[~statistics.is_left_out(summary)]
    left_out_by_disease = {
        disease: set(left_out.loc[left_out["disease"] == disease, "group"]) for disease in diseases
    }

    with figure_style():
        figure = Figure(figsize=figsize)
        axes = figure.subplots(1, len(diseases), sharex=True, sharey=True, squeeze=False)[0]
        # Room on both sides for the ratio printed next to a Holm-significant interval.
        x_min, x_max = compared["lo"].min() / 1.25, compared["hi"].max() * 1.25
        offsets, names_offset = _count_column_offsets(counts)
        for ax, disease in zip(axes, diseases):
            color = DISEASE_COLORS[disease]
            ax.axvspan(x_min, 1, color=BETTER_REGION_COLOR, lw=0, zorder=0)
            ax.axvline(1, color="black", lw=0.8, zorder=1)
            ax.axhline(row_of[ALL_GROUPS] - 0.5, color="#c8c8c8", lw=0.8)
            for _, row in compared[compared["disease"] == disease].iterrows():
                y = row_of[row["group"]] + TIER_STYLES[row["surrogate_tier"]].offset
                size = {"ms": 5, "lw": 1.1, "capsize": 2}
                draw_interval(ax, row, y, color, size, alpha, fontsize=COUNT_FONTSIZE)
            # The note is centred on a ratio of 1, so it leans to neither side, and its white
            # box hides the reference line and the shading behind it.
            for group in left_out_by_disease[disease]:
                ax.annotate(
                    LEFT_OUT_NOTE, (1, row_of[group]), ha="center", va="center",
                    fontsize=COUNT_FONTSIZE, color=LEFT_OUT_COLOR, zorder=2,
                    bbox={"boxstyle": "square,pad=0.3", "facecolor": "white", "lw": 0},
                )  # fmt: skip
            ax.set_xscale("log")
            ax.set_xlim(x_min, x_max)
            set_ratio_ticks(ax.xaxis, x_min, x_max)
            ax.set_yticks(range(len(order)), [_group_label(g) for g in reversed(order)])
            ax.set_ylim(-0.6, len(order) - 0.4)
            ax.set_title(DISEASE_LABELS[disease], loc="left")
            ax.set_xlabel("MSE relative to uniform sampling\n(geometric mean over budgets)")
            ax.tick_params(length=2)
            sns.despine(ax=ax)
            in_counts = counts[counts["disease"] == disease].set_index("group")
            _draw_count_columns(ax, in_counts, row_of, offsets, left_out_by_disease[disease])
        # The names sit left of the first panel's count columns and are hidden elsewhere. A
        # name is grey when its group is left out in every panel.
        axes[0].tick_params(axis="y", pad=names_offset)
        left_out_everywhere = set.intersection(*left_out_by_disease.values())
        for group, label in zip(reversed(order), axes[0].get_yticklabels()):
            if group in left_out_everywhere:
                label.set_color(LEFT_OUT_COLOR)
        for ax in axes[1:]:
            ax.tick_params(axis="y", labelleft=False)
        handles = tier_legend_handles(("cheap", "expensive"), ms=5)
        figure.legend(
            handles=handles, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 0.98)
        )
        figure.tight_layout()
        for ax in axes:
            thin_ratio_ticks(ax)
    return figure
