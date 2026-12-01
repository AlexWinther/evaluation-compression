"""How the loss of the model under test is spread over the images of its evaluation source.

Active testing gains most when a few images hold most of the loss, but only if the proposal
finds them. This module reads the per-image losses of each disease and turns them into the
loss-distribution figure (Appendix C.5) and the loss-concentration numbers that the text
cites.

Per-image loss file
-------------------
`experiments.per_image_losses` runs the model under test of each disease over its whole
evaluation source and writes one CSV per disease next to the suite's benchmark runs, at
`<suite_dir>/per_image_losses_<disease>.csv` (see `per_image_losses_path`). Reporting only
reads these files and never runs a model. One row per image, in the order of the evaluation
source, with the columns

- `sample_id`: the FairVision sample ID, the digits of `data_<id>.npz` in `metadata.csv`,
  kept as text so leading zeros survive.
- `image_path`: the absolute path of the image's SLO fundus JPEG when the file was written.
- `label`: the true class index (see `config.CLASS_TO_IDX`).
- `predicted`: the predicted class index, the class with the highest probability.
- `probability_<k>`: the model's softmax probability of class index `k`, one column per class.
- `loss`: the cross-entropy loss of the image, minus the log probability of its true class.
"""

from pathlib import Path

from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde
import seaborn as sns

from active_testing_benchmark.loss_concentration import (
    costliest_images,
    costliest_order,
    top_fraction_count,
)
from active_testing_benchmark.reporting.figures import (
    DISEASE_COLORS,
    FULL_WIDTH,
    NEUTRAL_COLOR,
    figure_style,
    save_figure,
)
from active_testing_benchmark.reporting.labels import DISEASE_LABELS
from active_testing_benchmark.reporting.suite import ExperimentSuite

# The share of the costliest images whose share of the total loss the text cites.
TOP_FRACTION = 0.05
# The number of costliest images whose errors and wrong-class confidence the text cites.
COSTLIEST_N = 50
# The CSV of the loss-concentration numbers, one row per disease, in the analysis directory.
NUMBERS_FILENAME = "loss_concentration.csv"
# The loss-distribution figure (Appendix C.5) in the analysis directory.
FIGURE_NAME = "loss_distribution"
# The density panel has a log loss axis. A correct prediction so confident that its loss
# rounds to zero is drawn at this loss instead, which lies far left of any real loss.
LOSS_FLOOR = 1e-6


def per_image_losses_path(suite_dir: Path, disease: str) -> Path:
    """Where the per-image losses of `disease` live in the experiment suite `suite_dir`."""
    return Path(suite_dir) / f"per_image_losses_{disease}.csv"


def per_image_losses_hint(suite_dir: Path) -> str:
    """The sentence that tells how to write the per-image losses of a suite."""
    return f"The per-image losses are written by `just per-image-losses {suite_dir}`."


def read_per_image_losses(path: Path) -> pd.DataFrame:
    """Read a per-image loss file (see the module docstring for its columns)."""
    return pd.read_csv(path, dtype={"sample_id": str})


def costliest_first(losses: pd.Series) -> pd.Series:
    """The losses sorted from the costliest image to the cheapest, ties in file order."""
    return losses.iloc[costliest_order(losses.to_numpy())]


def probability_matrix(table: pd.DataFrame) -> np.ndarray:
    """The `probability_<k>` columns of a per-image loss table, one column per class index."""
    n_classes = sum(column.startswith("probability_") for column in table.columns)
    return table[[f"probability_{index}" for index in range(n_classes)]].to_numpy()


def loss_concentration_numbers(
    table: pd.DataFrame, top_fraction: float = TOP_FRACTION, costliest_n: int = COSTLIEST_N
) -> dict[str, float]:
    """The loss-concentration numbers of one per-image loss table.

    - `top_loss_share`: the share of the total loss held by the costliest `top_fraction` of
      images, rounded to a whole number of images and at least one.
    - `costliest_misclassified`: how many of the `costliest_n` costliest images are
      misclassified. With fewer images than `costliest_n`, every image counts.
    - `costliest_median_wrong_class_confidence`: the median probability that the model gives
      its predicted, wrong class over those misclassified images. NaN when none of the
      costliest images is misclassified.

    The numbers come from `loss_concentration.costliest_images`, which the pool diagnostics
    use as well.
    """
    losses = table["loss"].to_numpy()
    labels = table["label"].to_numpy()
    probabilities = probability_matrix(table)
    top = costliest_images(
        losses, labels, probabilities, top_fraction_count(len(table), top_fraction)
    )
    costliest = costliest_images(losses, labels, probabilities, costliest_n)
    return {
        "n_images": len(table),
        "risk": float(losses.mean()),
        "top_fraction": top_fraction,
        "top_loss_share": top.loss_share,
        "costliest_n": costliest.count,
        "costliest_misclassified": costliest.misclassified,
        "costliest_median_wrong_class_confidence": costliest.median_wrong_class_confidence,
    }


def concentration_curve(losses: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    """The share of images, costliest first, against the share of the total loss they hold.

    Both start at 0 and end at 1. A curve along the diagonal means every image holds the same
    loss, and the higher the curve bends above it, the more concentrated the loss.
    """
    cumulative = np.cumsum(costliest_first(losses).to_numpy())
    image_share = np.arange(len(cumulative) + 1) / len(cumulative)
    loss_share = np.concatenate([[0.0], cumulative / cumulative[-1]])
    return image_share, loss_share


def loss_distribution_plot(
    tables: dict[str, pd.DataFrame], figsize: tuple[float, float] = (FULL_WIDTH, 3.0)
) -> Figure:
    """The loss of each disease's evaluation source, one line per disease in each panel.

    The left panel is the concentration curve (`concentration_curve`) with a dotted line at
    the costliest `TOP_FRACTION`. The right panel is a Gaussian kernel density of the
    per-image loss on a log axis (the density of log10 loss, Scott's bandwidth), which shows
    whether the loss comes from many moderate losses or a few confident errors.
    """
    diseases = [disease for disease in DISEASE_LABELS if disease in tables]
    with figure_style():
        figure = Figure(figsize=figsize)
        curve_ax, density_ax = figure.subplots(1, 2)
        curve_ax.plot([0, 1], [0, 1], color=NEUTRAL_COLOR, ls="--", lw=1)
        curve_ax.axvline(TOP_FRACTION, color=NEUTRAL_COLOR, ls=":", lw=1)
        for disease in diseases:
            losses = tables[disease]["loss"]
            color = DISEASE_COLORS[disease]
            curve_ax.plot(*concentration_curve(losses), color=color, lw=1.8)
            log_losses = np.log10(np.maximum(losses.to_numpy(), LOSS_FLOOR))
            grid = np.linspace(log_losses.min() - 0.5, log_losses.max() + 0.5, 400)
            density_ax.plot(10**grid, gaussian_kde(log_losses)(grid), color=color, lw=1.8)
        curve_ax.set(xlim=(0, 1), ylim=(0, 1))
        curve_ax.xaxis.set_major_formatter(PercentFormatter(1))
        curve_ax.yaxis.set_major_formatter(PercentFormatter(1))
        curve_ax.set_title("Loss concentration", loc="left")
        curve_ax.set_xlabel("Costliest images (share of the evaluation source)")
        curve_ax.set_ylabel("Share of the total loss")
        density_ax.set_xscale("log")
        density_ax.set_ylim(bottom=0)
        density_ax.set_title("Per-image loss", loc="left")
        density_ax.set_xlabel("Cross-entropy loss (log scale)")
        density_ax.set_ylabel("Density of log10 loss")
        for ax in (curve_ax, density_ax):
            ax.tick_params(length=2)
            sns.despine(ax=ax)
        handles = [
            Line2D([], [], color=DISEASE_COLORS[d], lw=2, label=DISEASE_LABELS[d])
            for d in diseases
        ]
        handles += [
            Line2D([], [], color=NEUTRAL_COLOR, ls="--", lw=1, label="Equal loss per image"),
            Line2D(
                [], [], color=NEUTRAL_COLOR, ls=":", lw=1,
                label=f"Costliest {TOP_FRACTION:.0%} of images",
            ),
        ]  # fmt: skip
        figure.legend(
            handles=handles, loc="lower center", ncol=len(handles), frameon=False,
            bbox_to_anchor=(0.5, 0.98),
        )  # fmt: skip
        figure.tight_layout()
    return figure


def write_loss_distribution(suite: ExperimentSuite) -> list[Path]:
    """Write the loss-distribution figure and `NUMBERS_FILENAME` into the analysis directory.

    Uses the diseases of `suite` that have a per-image loss file and prints which do not, with
    the command that writes them. Writes nothing when no disease has one.
    """
    paths = {
        disease: per_image_losses_path(suite.directory, disease) for disease in suite.diseases
    }
    missing = [disease for disease, path in paths.items() if not path.exists()]
    if missing:
        print(
            f"No per-image losses for {', '.join(missing)} in {suite.directory}, so the "
            f"loss distribution leaves them out. {per_image_losses_hint(suite.directory)}"
        )
    tables = {
        disease: read_per_image_losses(path)
        for disease, path in paths.items()
        if disease not in missing
    }
    if not tables:
        return []
    numbers = pd.DataFrame(
        [
            {"disease": disease, **loss_concentration_numbers(table)}
            for disease, table in tables.items()
        ]
    )
    suite.analysis_dir.mkdir(parents=True, exist_ok=True)
    numbers_path = suite.analysis_dir / NUMBERS_FILENAME
    numbers.to_csv(numbers_path, index=False)
    figure = loss_distribution_plot(tables)
    return [numbers_path, *save_figure(figure, suite.analysis_dir, FIGURE_NAME)]
