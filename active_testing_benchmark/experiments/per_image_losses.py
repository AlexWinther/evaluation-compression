"""Save the per-image losses of each model under test on its evaluation source.

For every disease of an experiment suite, this runs the suite's model under test once over
the whole evaluation source (the validation split under the development protocol, the test
split under the final protocol) and writes the loss, label and predicted probabilities of
every image to `reporting.loss_distribution.per_image_losses_path`, next to the suite's
benchmark runs. The reporting package reads these files for the loss-distribution figure and
never runs a model itself. The file's columns are described in `reporting.loss_distribution`.

The benchmark already evaluates the model on the whole evaluation source for its reference
metrics, so this step uses no labels that the suite did not already use.
"""

import argparse
from pathlib import Path

from loguru import logger
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from active_testing_benchmark.config import CLASS_TO_IDX
from active_testing_benchmark.experiments.pool_diagnostics import predicted_log_probabilities
from active_testing_benchmark.experiments.utils import load_checkpoint, model_from_checkpoint
from active_testing_benchmark.loss_concentration import cross_entropy_losses
from active_testing_benchmark.modeling.data import FairVisionData
from active_testing_benchmark.modeling.models import create_image_transform
from active_testing_benchmark.modeling.train import TrainingConfig
from active_testing_benchmark.reporting.loss_distribution import per_image_losses_path
from active_testing_benchmark.reporting.suite import (
    BenchmarkRun,
    SuiteError,
    evaluation_split,
    load_suite,
)


def per_image_losses(
    model: torch.nn.Module, dataset: Dataset, device: torch.device | str, batch_size: int = 64
) -> pd.DataFrame:
    """One row per image of `dataset`, in the columns of a per-image loss file.

    `dataset` is a `FairVisionData` or anything with its `sample_ids` and `image_paths`
    attributes and items holding an `image` and a `label`.
    """
    log_probabilities, labels = predicted_log_probabilities(model, dataset, device, batch_size)
    table = pd.DataFrame(
        {
            "sample_id": list(dataset.sample_ids),
            "image_path": [str(path) for path in dataset.image_paths],
            "label": labels,
            "predicted": log_probabilities.argmax(1),
        }
    )
    for index in range(log_probabilities.shape[1]):
        table[f"probability_{index}"] = np.exp(log_probabilities[:, index])
    table["loss"] = cross_entropy_losses(log_probabilities, labels)
    return table


def model_under_test_run(runs: list[BenchmarkRun], disease: str) -> BenchmarkRun:
    """A benchmark run of `disease`, after checking that all of them share one checkpoint."""
    checkpoints = {run.metadata["training"]["checkpoint_path"] for run in runs}
    if len(checkpoints) != 1:
        raise SuiteError(
            f"The benchmark runs of {disease} use different models under test: "
            f"{', '.join(sorted(checkpoints))}."
        )
    return runs[0]


def write_per_image_losses(suite_dir: Path, device: str | None = None) -> list[Path]:
    """Write the per-image loss file of every disease in the suite. Returns their paths."""
    suite = load_suite(suite_dir)
    device = device or (
        "cuda"
        if torch.cuda.is_available()
        else "mps"
        if torch.backends.mps.is_available()
        else "cpu"
    )
    written = []
    for disease in suite.diseases:
        runs = [run for run in suite.runs if run.setting.disease == disease]
        run = model_under_test_run(runs, disease)
        configuration = run.configuration
        checkpoint_path = Path(run.metadata["training"]["checkpoint_path"])
        training = TrainingConfig(**configuration["training"])
        split = evaluation_split(configuration, run.metadata_path)
        evaluation_source = FairVisionData(
            disease=disease,
            split=split,
            transform=create_image_transform(training.image_size, training=False),
            class_to_idx=CLASS_TO_IDX[disease],
            fairvision_data_root=Path(configuration["data_root"]),
        )
        logger.info(
            f"Computing per-image losses of {checkpoint_path} on {len(evaluation_source)} "
            f"{disease} images of the {split} split"
        )
        model = model_from_checkpoint(load_checkpoint(checkpoint_path), device)
        table = per_image_losses(model, evaluation_source, device, training.batch_size)
        path = per_image_losses_path(suite.directory, disease)
        table.to_csv(path, index=False)
        logger.info(f"Saved per-image losses to {path}")
        written.append(path)
    return written


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("suite_dir", type=Path, help="Experiment suite (results) directory")
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"))
    args = parser.parse_args()
    try:
        write_per_image_losses(args.suite_dir, args.device)
    except SuiteError as error:
        raise SystemExit(f"error: {error}") from error


if __name__ == "__main__":
    main()
