"""Compute surrogate diagnostics for a finished benchmark run, including on its evaluation pool."""

import argparse
import json
from pathlib import Path

from loguru import logger
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from active_testing_benchmark.active_testing.diagnostics import surrogate_diagnostics
from active_testing_benchmark.config import CLASS_TO_IDX
from active_testing_benchmark.experiments.utils import (
    ensemble_cache_dir,
    load_checkpoint,
    model_from_checkpoint,
)
from active_testing_benchmark.loss_concentration import (
    costliest_images,
    cross_entropy_losses,
    top_fraction_count,
)
from active_testing_benchmark.modeling.data import FairVisionData
from active_testing_benchmark.modeling.models import create_image_transform
from active_testing_benchmark.modeling.train import (
    TrainingConfig,
    fit_auxiliary_models,
    split_dataset,
)
from active_testing_benchmark.reporting.suite import (
    default_diagnostics_path,
    evaluation_split,
    run_paths,
)


@torch.inference_mode()
def predicted_log_probabilities(
    model: torch.nn.Module, dataset: Dataset, device: torch.device | str, batch_size: int = 64
) -> tuple[np.ndarray, np.ndarray]:
    """The model's log class probabilities and the true labels of every image, in order.

    The log softmax is taken in double precision, so the loss of a confident prediction
    keeps its digits.
    """
    model.eval()
    log_probabilities, labels = [], []
    for batch in DataLoader(dataset, batch_size=batch_size, shuffle=False):
        log_probabilities.append(model(batch["image"].to(device)).cpu().double().log_softmax(1))
        labels.append(torch.as_tensor(batch["label"]).long())
    return torch.cat(log_probabilities).numpy(), torch.cat(labels).numpy()


def loss_concentration(
    model: torch.nn.Module,
    dataset: Dataset,
    device: torch.device | str,
    batch_size: int = 64,
    top_fraction: float = 0.05,
) -> dict[str, float]:
    """Describe how much of the pool's cross-entropy loss a few images hold.

    Active testing gains most when the loss is concentrated, but only if the
    proposal finds the images that hold it. Confident errors are hard to find for
    any proposal built from the classifier's confidence.
    """
    log_probabilities, labels = predicted_log_probabilities(model, dataset, device, batch_size)
    losses = cross_entropy_losses(log_probabilities, labels)
    misclassified = log_probabilities.argmax(1) != labels
    top = costliest_images(
        losses, labels, np.exp(log_probabilities), top_fraction_count(len(losses), top_fraction)
    )
    return {
        "risk": float(losses.mean()),
        "top_fraction": top_fraction,
        "top_loss_share": top.loss_share,
        "misclassified": int(misclassified.sum()),
        "misclassified_loss_share": float(losses[misclassified].sum() / losses.sum()),
        "top_misclassified": top.misclassified,
        # Confidence of the predicted class, high for confident errors.
        "top_median_confidence": top.median_confidence,
        "class_counts": np.bincount(labels).tolist(),
    }


def run_pool_diagnostics(run: Path, device: str | None = None, output: Path | None = None) -> dict:
    """Refit the run's surrogates and save holdout, pool, and loss diagnostics."""
    _, metadata_path = run_paths(run)
    metadata = json.loads(metadata_path.read_text())
    configuration = metadata["configuration"]
    disease = configuration["disease"]
    device = device or ("mps" if torch.backends.mps.is_available() else "cpu")
    checkpoint_path = Path(metadata["training"]["checkpoint_path"])
    checkpoint = load_checkpoint(checkpoint_path)
    model = model_from_checkpoint(checkpoint, device)
    run_config = TrainingConfig(**configuration["training"])
    checkpoint_seed = checkpoint["config"]["random_state"]

    transform = create_image_transform(run_config.image_size, training=False)
    data_root = Path(configuration["data_root"])

    def load(split: str) -> FairVisionData:
        return FairVisionData(
            disease=disease,
            split=split,
            transform=transform,
            class_to_idx=CLASS_TO_IDX[disease],
            fairvision_data_root=data_root,
        )

    pool_split = evaluation_split(configuration, metadata_path)
    development = load("train")
    pool = load(pool_split)

    def fit_surrogates(seed: int):
        fit, holdout = next(
            split_dataset(
                development,
                development.labels,
                validation_fraction=run_config.validation_fraction,
                random_state=seed,
            )
        )
        auxiliary = fit_auxiliary_models(
            fit,
            holdout,
            pool.classes,
            TrainingConfig(**{**configuration["training"], "random_state": seed}),
            device,
            surrogate_kind=configuration.get("surrogate_kind", "forest"),
            proxy_kind=configuration.get("proxy_kind", "resnet_ensemble"),
            ensemble_dir=ensemble_cache_dir(checkpoint_path, seed),
            oracle_noise=configuration.get("oracle_noise", 0.0),
        )
        return auxiliary, holdout

    run_seed = run_config.random_state
    logger.info(f"Refitting the run's surrogates with seed {run_seed}")
    auxiliary, run_holdout = fit_surrogates(run_seed)
    if list(auxiliary.seeds) != metadata["auxiliary_seeds"]:
        raise ValueError(
            f"Refitted surrogate seeds {auxiliary.seeds} differ from the run's "
            f"{metadata['auxiliary_seeds']}. Runs made before the surrogate rework "
            "cannot be refitted with the current pipeline."
        )
    batch_size = run_config.batch_size
    result = {
        "run": str(metadata_path),
        "checkpoint": str(checkpoint_path),
        "run_seed": run_seed,
        "checkpoint_seed": checkpoint_seed,
        "pool_split": pool_split,
        "pool": surrogate_diagnostics(
            model, auxiliary.surrogates, auxiliary.proxy, pool, device, batch_size
        ),
        "pool_loss": loss_concentration(model, pool, device, batch_size),
    }
    if run_seed != checkpoint_seed:
        logger.info(f"Run seed differs from checkpoint seed {checkpoint_seed}, refitting holdout")
        auxiliary, run_holdout = fit_surrogates(checkpoint_seed)
    result["holdout"] = surrogate_diagnostics(
        model, auxiliary.surrogates, auxiliary.proxy, run_holdout, device, batch_size
    )
    result["holdout_surrogate_seeds"] = list(auxiliary.seeds)

    output = output or default_diagnostics_path(run)
    output.write_text(json.dumps(result, indent=2) + "\n")
    logger.info(f"Saved diagnostics to {output}")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("run", type=Path, help="Benchmark run: its CSV, JSON, or their stem")
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"))
    parser.add_argument("--output", type=Path, help="Default: <run>-diagnostics.json")
    args = parser.parse_args()
    result = run_pool_diagnostics(args.run, args.device, args.output)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
