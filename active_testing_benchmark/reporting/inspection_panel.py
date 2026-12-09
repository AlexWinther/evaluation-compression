"""The manual inspection panel: DR images on which the model under test is most wrong.

The loss of DR concentrates in a few confidently wrong images (see `loss_distribution`).
Discussion 7.3 looks at a sample of them by eye, next to a few correctly classified images
as a contrast. Without clinical expertise the text only judges whether an image looks
ungradable (dark, blurred) or normal, so the panel shows each image with its true label and
the model's prediction.

The images are chosen from the per-image loss file of DR (see `loss_distribution`) with a
fixed seed, and read from the `image_path` column read-only. Nothing is downloaded.
"""

from pathlib import Path

from matplotlib.axes import Axes
from matplotlib.figure import Figure
import numpy as np
import pandas as pd
from PIL import Image

from active_testing_benchmark.reporting.figures import FULL_WIDTH, figure_style, save_figure
from active_testing_benchmark.reporting.labels import CLASS_LABELS
from active_testing_benchmark.reporting.loss_distribution import (
    COSTLIEST_N,
    costliest_first,
    per_image_losses_hint,
    per_image_losses_path,
    read_per_image_losses,
)
from active_testing_benchmark.reporting.suite import ExperimentSuite

# The disease of the panel. DR is the disease whose loss concentrates in confident errors.
INSPECTION_DISEASE = "dr"
# The experiment whose suite the panel shows: the development protocol, whose evaluation
# source is the validation split. Images of the final protocol's test split are not shown.
INSPECTION_EXPERIMENT = "AT_dev"
# Seed of the random draw of the images, fixed so the panel is the same in every report run.
INSPECTION_SEED = 42
# How many of the `COSTLIEST_N` costliest images the panel shows.
N_COSTLY = 8
# How many correctly classified images the panel shows as a contrast row.
N_CORRECT = 4
# Images per row of the panel.
N_COLUMNS = 4
# The panel figure and the CSV of its images in the analysis directory.
FIGURE_NAME = "manual_inspection"
SELECTION_FILENAME = "manual_inspection.csv"


def inspection_selection(
    table: pd.DataFrame,
    seed: int = INSPECTION_SEED,
    n_costly: int = N_COSTLY,
    n_correct: int = N_CORRECT,
    costliest_n: int = COSTLIEST_N,
) -> pd.DataFrame:
    """The images of the panel, drawn from a per-image loss table with `seed`.

    `n_costly` images are drawn without replacement from the `costliest_n` costliest images,
    and `n_correct` from the correctly classified images outside them, so that the contrast
    row never repeats a costly image. Each row is sorted costliest first. The result keeps
    the columns of `table` and adds `row`, which is `costliest` or `correct`.
    """
    rng = np.random.default_rng(seed)
    costliest = costliest_first(table["loss"]).index[:costliest_n]
    outside = table.drop(index=costliest)
    correct = outside.index[outside["predicted"] == outside["label"]]
    if len(costliest) < n_costly or len(correct) < n_correct:
        raise ValueError(
            f"The panel needs {n_costly} of the {costliest_n} costliest images and "
            f"{n_correct} other correctly classified images, but the table has "
            f"{len(costliest)} and {len(correct)}."
        )
    rows = []
    for name, candidates, size in (
        ("costliest", costliest, n_costly),
        ("correct", correct, n_correct),
    ):
        drawn = table.loc[rng.choice(candidates, size=size, replace=False)]
        rows.append(drawn.sort_values("loss", ascending=False, kind="stable").assign(row=name))
    return pd.concat(rows)


def image_caption(image: pd.Series, disease: str) -> str:
    """The true label, and the predicted label with the model's probability of it."""
    labels = CLASS_LABELS[disease]
    predicted = int(image["predicted"])
    probability = image[f"probability_{predicted}"]
    return f"True: {labels[int(image['label'])]}\nPred.: {labels[predicted]} ({probability:.2f})"


def show_image(ax: Axes, image: pd.Series, disease: str) -> None:
    """Draw one SLO fundus image of the panel with its caption above it."""
    with Image.open(image["image_path"]) as file:
        pixels = np.asarray(file.convert("RGB"))
    ax.imshow(pixels)
    ax.set_title(image_caption(image, disease), fontsize=7)
    ax.set_axis_off()


def inspection_panel_plot(
    selection: pd.DataFrame, disease: str = INSPECTION_DISEASE, costliest_n: int = COSTLIEST_N
) -> Figure:
    """The images of `inspection_selection` in rows of `N_COLUMNS`, costly images on top."""
    sections = [
        (
            selection[selection["row"] == "costliest"],
            f"Drawn from the {costliest_n} costliest images",
        ),
        (selection[selection["row"] == "correct"], "Correctly classified, for contrast"),
    ]
    row_counts = [int(np.ceil(len(images) / N_COLUMNS)) for images, _ in sections]
    with figure_style():
        figure = Figure(figsize=(FULL_WIDTH, 2.1 * sum(row_counts)), layout="constrained")
        subfigures = figure.subfigures(len(sections), 1, height_ratios=row_counts)
        for subfigure, (images, title), n_rows in zip(subfigures, sections, row_counts):
            axes = subfigure.subplots(n_rows, N_COLUMNS, squeeze=False).ravel()
            for ax, (_, image) in zip(axes, images.iterrows()):
                show_image(ax, image, disease)
            for ax in axes[len(images) :]:
                ax.set_axis_off()
            subfigure.suptitle(title, x=0.01, ha="left", fontsize=9)
    return figure


def write_inspection_panel(suite: ExperimentSuite) -> list[Path]:
    """Write the panel figure and `SELECTION_FILENAME` into the analysis directory.

    The panel shows only a development suite, whose `INSPECTION_DISEASE` runs are all of
    `INSPECTION_EXPERIMENT`. For any other suite it prints a one-line note and writes
    nothing. It also writes nothing, and prints why and how to fix it, when the suite has no
    per-image loss file of `INSPECTION_DISEASE` or an image of the selection is not found.
    """
    experiments = {
        run.configuration.get("experiment")
        for run in suite.runs
        if run.setting.disease == INSPECTION_DISEASE
    }
    if experiments != {INSPECTION_EXPERIMENT}:
        ran = (
            f"ran {', '.join(sorted(map(str, experiments)))}"
            if experiments
            else f"has no {INSPECTION_DISEASE} runs"
        )
        print(
            f"The manual inspection panel is skipped, since it shows the development suite "
            f"({INSPECTION_EXPERIMENT}) and this suite {ran}."
        )
        return []
    losses_path = per_image_losses_path(suite.directory, INSPECTION_DISEASE)
    if not losses_path.exists():
        print(
            f"No {INSPECTION_DISEASE} loss file in {suite.directory}, so the manual "
            f"inspection panel is skipped. {per_image_losses_hint(suite.directory)}"
        )
        return []
    return write_panel_of_table(suite.analysis_dir, read_per_image_losses(losses_path))


def write_panel_of_table(analysis_dir: Path, table: pd.DataFrame) -> list[Path]:
    """Write the panel and `SELECTION_FILENAME` for the images of one per-image loss table.

    `table` is the per-image loss table of one model, or `loss_distribution.mean_loss_table`
    of the models of a multi-seed set, whose costliest images are costly across the models.
    Writes nothing, and prints why, when an image of the selection is not found.
    """
    selection = inspection_selection(table)
    missing = [path for path in selection["image_path"] if not Path(path).exists()]
    if missing:
        print(
            f"{len(missing)} of the {len(selection)} images of the manual inspection panel "
            f"are missing, for example {missing[0]}, so the panel is skipped. It reads the "
            "SLO images at the paths in the per-image loss file."
        )
        return []
    analysis_dir.mkdir(parents=True, exist_ok=True)
    selection_path = analysis_dir / SELECTION_FILENAME
    selection.to_csv(selection_path, index=False)
    figure = inspection_panel_plot(selection)
    return [selection_path, *save_figure(figure, analysis_dir, FIGURE_NAME)]
