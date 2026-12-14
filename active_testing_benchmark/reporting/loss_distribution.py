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


# A multi-seed set evaluates one model per seed on the same evaluation source, so each image
# has one loss per model. An image is stably costly when it is among the costliest
# `TOP_FRACTION` of at least this share of the models.
STABLE_MODEL_SHARE = 0.8


def loss_matrix(tables: list[pd.DataFrame]) -> pd.DataFrame:
    """Per-image losses of several models on one evaluation source, images by models.

    `tables` holds the per-image loss table of each model. They must list the same images in
    the same order, which they do when every model is evaluated on the same source. The rows
    are indexed by `sample_id` and the columns number the models from 0.
    """
    sample_ids = tables[0]["sample_id"]
    for table in tables[1:]:
        if not table["sample_id"].equals(sample_ids):
            raise ValueError("The per-image loss tables do not list the same images in order.")
    return pd.DataFrame(
        {position: table["loss"].to_numpy() for position, table in enumerate(tables)},
        index=sample_ids.to_numpy(),
    )


def mean_loss_table(tables: list[pd.DataFrame]) -> pd.DataFrame:
    """One per-image loss table that averages several models, in the single-model format.

    `loss` and each `probability_<k>` are the mean over the models, and `predicted` is the
    class with the highest mean probability. The other columns are those of the first table.
    The costliest images of this table are the ones costly across the models, so the
    single-model summaries can be reused on it (`inspection_panel.inspection_selection`).
    """
    losses = loss_matrix(tables)
    mean = tables[0].copy()
    mean["loss"] = losses.mean(axis=1).to_numpy()
    probabilities = np.mean([probability_matrix(table) for table in tables], axis=0)
    for index in range(probabilities.shape[1]):
        mean[f"probability_{index}"] = probabilities[:, index]
    mean["predicted"] = probabilities.argmax(axis=1)
    return mean


def top_image_counts(losses: pd.DataFrame, top_fraction: float = TOP_FRACTION) -> pd.Series:
    """In how many models each image is among the costliest `top_fraction`, per image.

    `losses` is a `loss_matrix`. Images that are never among the costliest have a count of 0.
    """
    count = top_fraction_count(len(losses), top_fraction)
    in_top = np.zeros(losses.shape, dtype=bool)
    for column, model in enumerate(losses.columns):
        in_top[costliest_order(losses[model].to_numpy())[:count], column] = True
    return pd.Series(in_top.sum(axis=1), index=losses.index)


def seed_set_concentration_numbers(
    tables: list[pd.DataFrame], top_fraction: float = TOP_FRACTION
) -> dict[str, float]:
    """How the loss concentrates, and whether in the same images, across several models.

    - `risk_mean`: the mean risk of the models.
    - `top_loss_share_mean`, `_min`, `_max`: the share of a model's loss in its costliest
      `top_fraction` of images (`loss_concentration_numbers`), over the models.
    - `mean_loss_top_share`: that share for the per-image loss averaged over the models.
    - `top_misclassified_share_mean`: the share of a model's costliest `top_fraction` of
      images that it misclassifies, as the mean over the models.
    - `top_median_wrong_class_confidence_mean`, `_min`, `_max`: the median probability that a
      model gives its predicted, wrong class over those misclassified images
      (`loss_concentration_numbers`), over the models.
    - `top_overlap`: the mean share of images that the costliest `top_fraction` of two models
      have in common, over every pair of models. It is 1 when all models are wrong on the
      same images and near `top_fraction` when their costly images are unrelated.
    - `stable_top_images`: the images among the costliest `top_fraction` of at least
      `STABLE_MODEL_SHARE` of the models, and `stable_top_positive_share`, the share of them
      with label 1 (NaN without such images).
    - `image_variance_share`: the share of the variance of the loss that the image explains,
      the variance of the per-image mean loss over the total variance (a one-way analysis of
      variance, images as groups). The rest is variation between the models on one image.
    """
    losses = loss_matrix(tables)
    n_images, n_models = losses.shape
    count = top_fraction_count(n_images, top_fraction)
    # The costliest images whose errors are described are the costliest `top_fraction` of each
    # model, so the count follows the size of the evaluation source.
    per_model = [
        loss_concentration_numbers(table, top_fraction, costliest_n=count) for table in tables
    ]
    shares = np.array([numbers["top_loss_share"] for numbers in per_model])
    misclassified_shares = np.array(
        [numbers["costliest_misclassified"] / numbers["costliest_n"] for numbers in per_model]
    )
    wrong_class_confidences = np.array(
        [numbers["costliest_median_wrong_class_confidence"] for numbers in per_model]
    )
    counts = top_image_counts(losses, top_fraction)
    # Two models share the images both place among their costliest. Summing the pairs per
    # image counts every such pair once.
    shared_pairs = (counts * (counts - 1) / 2).sum()
    n_pairs = n_models * (n_models - 1) / 2
    stable = counts >= STABLE_MODEL_SHARE * n_models
    labels = pd.Series(tables[0]["label"].to_numpy(), index=losses.index)
    mean_loss = losses.mean(axis=1)
    within_image = losses.var(axis=1, ddof=1).mean() if n_models > 1 else 0.0
    between_images = mean_loss.var(ddof=1)
    return {
        "n_images": n_images,
        "n_models": n_models,
        "risk_mean": float(np.mean([numbers["risk"] for numbers in per_model])),
        "top_fraction": top_fraction,
        "top_loss_share_mean": float(shares.mean()),
        "top_loss_share_min": float(shares.min()),
        "top_loss_share_max": float(shares.max()),
        "mean_loss_top_share": float(mean_loss.nlargest(count).sum() / mean_loss.sum()),
        "top_misclassified_share_mean": float(misclassified_shares.mean()),
        "top_median_wrong_class_confidence_mean": float(np.nanmean(wrong_class_confidences)),
        "top_median_wrong_class_confidence_min": float(np.nanmin(wrong_class_confidences)),
        "top_median_wrong_class_confidence_max": float(np.nanmax(wrong_class_confidences)),
        "top_overlap": float(shared_pairs / (n_pairs * count)) if n_pairs else float("nan"),
        "stable_top_images": int(stable.sum()),
        "stable_top_positive_share": float(labels[stable].mean()) if stable.any() else np.nan,
        "image_variance_share": float(between_images / (between_images + within_image)),
    }


def seed_set_loss_distribution_plot(
    tables: dict[str, list[pd.DataFrame]], figsize: tuple[float, float] = (FULL_WIDTH, 3.0)
) -> Figure:
    """The loss concentration of every model and whether the models agree on the costly images.

    The left panel draws the concentration curve (`concentration_curve`) of each model as a
    thin line and that of the per-image loss averaged over the models as a thick one, per
    disease. The right panel counts, for the images that are among the costliest
    `TOP_FRACTION` of at least one model, in how many models they are. Bars at the right
    mean the models are wrong on the same images, bars at the left on different ones.
    """
    diseases = [disease for disease in DISEASE_LABELS if disease in tables]
    n_models = max(len(tables[disease]) for disease in diseases)
    with figure_style():
        figure = Figure(figsize=figsize)
        curve_ax, count_ax = figure.subplots(1, 2)
        curve_ax.plot([0, 1], [0, 1], color=NEUTRAL_COLOR, ls="--", lw=1)
        curve_ax.axvline(TOP_FRACTION, color=NEUTRAL_COLOR, ls=":", lw=1)
        bar_width = 0.8 / len(diseases)
        for position, disease in enumerate(diseases):
            color = DISEASE_COLORS[disease]
            for table in tables[disease]:
                curve_ax.plot(*concentration_curve(table["loss"]), color=color, lw=0.6, alpha=0.35)
            mean = mean_loss_table(tables[disease])
            curve_ax.plot(*concentration_curve(mean["loss"]), color=color, lw=1.8)
            counts = top_image_counts(loss_matrix(tables[disease]))
            images = (
                counts[counts > 0].value_counts().reindex(range(1, n_models + 1), fill_value=0)
            )
            offset = (position - (len(diseases) - 1) / 2) * bar_width
            count_ax.bar(images.index + offset, images.to_numpy(), width=bar_width, color=color)
        curve_ax.set(xlim=(0, 1), ylim=(0, 1))
        curve_ax.xaxis.set_major_formatter(PercentFormatter(1))
        curve_ax.yaxis.set_major_formatter(PercentFormatter(1))
        curve_ax.set_title("Loss concentration", loc="left")
        curve_ax.set_xlabel("Costliest images (share of the source)")
        curve_ax.set_ylabel("Share of the total loss")
        count_ax.set_xticks(range(1, n_models + 1))
        count_ax.set_title(f"Images among a model's costliest {TOP_FRACTION:.0%}", loc="left")
        count_ax.set_xlabel(f"Models (of {n_models}) that place the image there")
        count_ax.set_ylabel("Images")
        for ax in (curve_ax, count_ax):
            ax.tick_params(length=2)
            sns.despine(ax=ax)
        handles = [
            Line2D([], [], color=DISEASE_COLORS[d], lw=2, label=DISEASE_LABELS[d])
            for d in diseases
        ]
        handles += [
            Line2D([], [], color=NEUTRAL_COLOR, lw=0.6, alpha=0.6, label="One model"),
            Line2D([], [], color=NEUTRAL_COLOR, lw=1.8, label="Mean loss over the models"),
            Line2D([], [], color=NEUTRAL_COLOR, ls="--", lw=1, label="Equal loss per image"),
            Line2D(
                [], [], color=NEUTRAL_COLOR, ls=":", lw=1,
                label=f"Costliest {TOP_FRACTION:.0%} of images",
            ),
        ]  # fmt: skip
        figure.legend(
            handles=handles, loc="lower center", ncol=3, frameon=False,
            bbox_to_anchor=(0.5, 0.98),
        )  # fmt: skip
        figure.tight_layout()
    return figure


def write_seed_set_loss_distribution(
    analysis_dir: Path, tables: dict[str, list[pd.DataFrame]]
) -> list[Path]:
    """Write the loss-distribution figure and `NUMBERS_FILENAME` of a multi-seed set.

    `tables` maps each disease to the per-image loss tables of its models, one per model
    seed. The outputs have the names of `write_loss_distribution`, with the numbers of
    `seed_set_concentration_numbers` and the figure of `seed_set_loss_distribution_plot`.
    """
    numbers = pd.DataFrame(
        [
            {"disease": disease, **seed_set_concentration_numbers(disease_tables)}
            for disease, disease_tables in tables.items()
        ]
    )
    analysis_dir.mkdir(parents=True, exist_ok=True)
    numbers_path = analysis_dir / NUMBERS_FILENAME
    numbers.to_csv(numbers_path, index=False)
    figure = seed_set_loss_distribution_plot(tables)
    return [numbers_path, *save_figure(figure, analysis_dir, FIGURE_NAME)]
