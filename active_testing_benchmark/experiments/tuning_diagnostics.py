"""Recompute the surrogate diagnostics of finished benchmark runs on their tuning split.

A benchmark run stores its surrogate diagnostics as numbers, so a diagnostic added to
`diagnostics.surrogate_diagnostics` after the run is missing from it. This experiment
rebuilds the auxiliary models of every run of a suite, computes all diagnostics again on the
tuning split and writes them next to the suite's runs. It runs no method, draws no pool and
reads no label of the evaluation source.

Only the final protocol is supported, where the fitting split is the official training split
and the tuning split the official validation split for every model seed.

How the auxiliary models are rebuilt
------------------------------------
- The model under test and the deep ensemble are loaded from the checkpoints the run cached.
  Nothing is trained (`replay_acquisitions.load_cached_ensemble`).
- Oracle surrogates and proxies need no fitting (`train.fit_auxiliary_models`).
- The forests and the ImageNet probe of the low-cost tier are not cached, so they are fitted
  again. `train.fit_forest_ensemble` lets each of the five forests run the frozen ImageNet
  backbone over the fitting split itself. Here the backbone runs once per disease and the
  forests and the probe read its features from a lookup. The backbone does not depend on the
  model seed, so the features are also shared between the suites of a multi-seed set. The
  fitting code itself is unchanged: `RandomForestModule.fit`, `calibrate` and
  `FrozenFeatureProbe.fit` run as in the benchmark, with the lookup in the place of the
  backbone.

The reproduction check
----------------------
Sharing the features is only valid if the refitted models are the models of the run. The run
stored its diagnostics, so every stored value is compared with the recomputed one
(`REPRODUCTION_TOLERANCE`). When one differs, nothing is written for the suite and the
experiment fails, unless `--allow-mismatch` is given. A new diagnostic has no stored value and
is not checked, but it is computed from the same per-image outputs as the checked ones.

Output, next to the suite's runs
--------------------------------
`tuning_diagnostics.csv`, one row per benchmark run and diagnostic: the setting columns
`disease`, `surrogate_kind`, `proxy_kind` and `oracle_noise`, then `diagnostic`,
`recomputed` and `stored` (missing for a diagnostic the run did not record). The reporting
package reads it (`reporting.suite.surrogate_diagnostics`) for every diagnostic that a run
did not record itself.

`tuning_outputs_<disease>.csv`, one row per image of the tuning split, in its order:
`sample_id`, `label`, the logits of the model under test (`model_logit_<k>`), and the class
probabilities of each fitted auxiliary model of the suite: `resnet_ensemble_probability_<k>`
and `forest_probability_<k>` (the mean over the members, which is what Kossen and PPAT score
with) and `imagenet_probe_probability_<k>`. A proxy's hard label is its most probable class.
"""

import argparse
from collections.abc import Sequence
from functools import lru_cache
import math
from pathlib import Path

from loguru import logger
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from active_testing_benchmark.active_testing.diagnostics import surrogate_diagnostics
from active_testing_benchmark.active_testing.prediction_cache import CachedOutputs
from active_testing_benchmark.active_testing.surrogate import (
    FrozenFeatureProbe,
    MeanProbabilityEnsemble,
    RandomForestModule,
)
from active_testing_benchmark.benchmark import PPAT_LAMBDA
from active_testing_benchmark.config import CLASS_TO_IDX, PROJ_ROOT
from active_testing_benchmark.experiments.per_image_losses import model_under_test_run
from active_testing_benchmark.experiments.replay_acquisitions import (
    load_cached_ensemble,
    suite_directories,
)
from active_testing_benchmark.experiments.utils import load_checkpoint, model_from_checkpoint
from active_testing_benchmark.modeling.data import FairVisionData
from active_testing_benchmark.modeling.models import FrozenImageNetFeatures, create_image_transform
from active_testing_benchmark.modeling.train import (
    AuxiliaryModels,
    TrainingConfig,
    fit_auxiliary_models,
    member_seeds,
)
from active_testing_benchmark.reporting.suite import (
    ORACLE_SURROGATE_KINDS,
    SETTING_COLUMNS,
    BenchmarkRun,
    SuiteError,
    load_suite,
    tuning_diagnostics_path,
    tuning_outputs_path,
)

# The experiment of the final protocol, the only one whose tuning split is a whole official
# split, with the splits that play its roles.
FINAL_EXPERIMENT = "AT_final"
FITTING_SPLIT = "train"
TUNING_SPLIT = "validation"
# How far a recomputed diagnostic may lie from the stored one, relative to its size. The
# cached models give the stored value up to the last digits, so a larger difference means
# that an auxiliary model was not rebuilt as the run fitted it.
REPRODUCTION_TOLERANCE = 1e-6


class IndexDataset(Dataset):
    """Items whose `image` is a position in cached outputs, with the label of that image.

    `CachedOutputs` modules turn the position back into the output of the model they stand
    for, so code written for images, such as `surrogate_diagnostics` and the forests' `fit`,
    runs unchanged on cached outputs.
    """

    def __init__(self, positions: np.ndarray, labels: np.ndarray) -> None:
        if len(positions) != len(labels):
            raise ValueError("Expected one label per position")
        self.positions = torch.as_tensor(positions, dtype=torch.long)
        self.labels = torch.as_tensor(labels, dtype=torch.float32)

    def __len__(self) -> int:
        return len(self.positions)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        return {"image": self.positions[index], "label": self.labels[index]}


def load_split(disease: str, split: str, image_size: int, data_root: Path) -> FairVisionData:
    """One official FairVision split of a disease, with the evaluation transform."""
    return FairVisionData(
        disease=disease,
        split=split,
        transform=create_image_transform(image_size, training=False),
        class_to_idx=CLASS_TO_IDX[disease],
        fairvision_data_root=data_root,
    )


@torch.inference_mode()
def predict_outputs(
    modules: dict[str, nn.Module], dataset: Dataset, device: str, batch_size: int
) -> dict[str, torch.Tensor]:
    """The outputs of every module for every image of `dataset`, in order, on the CPU.

    The images are read once and each batch passes through every module, as in
    `surrogate_diagnostics`.
    """
    for module in modules.values():
        module.to(device).eval()
    outputs: dict[str, list[torch.Tensor]] = {name: [] for name in modules}
    for batch in DataLoader(dataset, batch_size=batch_size, shuffle=False):
        images = batch["image"].to(device)
        for name, module in modules.items():
            outputs[name].append(module(images).cpu())
    return {name: torch.cat(batches) for name, batches in outputs.items()}


@lru_cache(maxsize=4)
def imagenet_features(
    disease: str, split: str, image_size: int, data_root: str, device: str, batch_size: int
) -> tuple[torch.Tensor, np.ndarray, tuple[str, ...]]:
    """The frozen ImageNet features, labels and sample IDs of one split of a disease.

    The backbone has no fitted weights, so the features depend on neither the model seed nor
    the suite. The two splits of two diseases are kept, so the suites of a multi-seed set
    share one extraction per disease.
    """
    dataset = load_split(disease, split, image_size, Path(data_root))
    logger.info(f"Extracting ImageNet features of {len(dataset)} {disease} {split} images")
    features = predict_outputs(
        {"features": FrozenImageNetFeatures()}, dataset, device, batch_size
    )["features"].flatten(1)
    return features, np.asarray(dataset.labels), tuple(dataset.sample_ids)


def fit_low_cost_models(
    config: TrainingConfig,
    num_classes: int,
    tuning_features: torch.Tensor,
    tuning_labels: np.ndarray,
    fitting_features: torch.Tensor,
    fitting_labels: np.ndarray,
) -> tuple[tuple[RandomForestModule, ...], FrozenFeatureProbe, tuple[int, ...]]:
    """Fit the forests and the probe of the low-cost tier from features extracted once.

    Follows `train.fit_forest_ensemble` and the probe of `train.fit_auxiliary_models`: five
    forests with the member seeds of `config.random_state`, each fitted on its own bootstrap
    of the fitting split and temperature-calibrated on the tuning split, and one probe fitted
    on the fitting split. Their feature extractor is a lookup with the tuning images first,
    so position `i` is tuning image `i` and the fitted models can be evaluated on an
    `IndexDataset` of the tuning split directly. Returns the forests, the probe and the
    forests' seeds.
    """
    lookup = CachedOutputs(torch.cat([tuning_features, fitting_features]))
    tuning = IndexDataset(np.arange(len(tuning_labels)), tuning_labels)
    fitting = IndexDataset(len(tuning_labels) + np.arange(len(fitting_labels)), fitting_labels)

    def loader(dataset: Dataset) -> DataLoader:
        return DataLoader(dataset, batch_size=config.batch_size, shuffle=False)

    seeds = member_seeds(config.random_state, "forest")
    forests = tuple(
        RandomForestModule(
            num_classes=num_classes,
            feature_extractor=lookup,
            random_state=seed,
            bootstrap_development=True,
        )
        .fit(loader(fitting), device="cpu")
        .calibrate(loader(tuning), device="cpu")
        for seed in seeds
    )
    probe = FrozenFeatureProbe(num_classes, lookup).fit(loader(fitting), device="cpu")
    return forests, probe, seeds


def mean_probabilities(outputs: Sequence[torch.Tensor]) -> np.ndarray:
    """The mean over members of their class probabilities, as `MeanProbabilityEnsemble`."""
    return torch.stack([output.double().softmax(dim=1) for output in outputs]).mean(0).numpy()


def compare_with_stored(
    recomputed: dict[str, float | None], stored: dict[str, float | None]
) -> pd.DataFrame:
    """One row per diagnostic with its recomputed and its stored value, and whether they agree.

    `reproduced` is missing for a diagnostic the run did not store. Two missing values (a
    diagnostic that is undefined for the setting) agree.
    """
    rows = []
    for name, value in recomputed.items():
        new = np.nan if value is None else float(value)
        if name not in stored:
            rows.append({"diagnostic": name, "recomputed": new, "stored": np.nan})
            continue
        old = np.nan if stored[name] is None else float(stored[name])
        reproduced = (math.isnan(new) and math.isnan(old)) or math.isclose(
            new, old, rel_tol=REPRODUCTION_TOLERANCE, abs_tol=REPRODUCTION_TOLERANCE**2
        )
        rows.append(
            {"diagnostic": name, "recomputed": new, "stored": old, "reproduced": reproduced}
        )
    return pd.DataFrame(rows, columns=["diagnostic", "recomputed", "stored", "reproduced"])


def disease_tuning_diagnostics(
    runs: list[BenchmarkRun], device: str | None = None
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The recomputed diagnostics and the per-image tuning outputs of one disease of a suite.

    `runs` are every benchmark run of the disease. They share the model under test, so its
    outputs and those of each kind of auxiliary model are computed once. Returns the
    diagnostics table (the columns of `tuning_diagnostics.csv` plus `reproduced`) and the
    outputs table (the columns of `tuning_outputs_<disease>.csv`).
    """
    disease = runs[0].setting.disease
    reference = model_under_test_run(runs, disease)
    configuration = reference.configuration
    if configuration.get("experiment") != FINAL_EXPERIMENT:
        raise SuiteError(
            f"{reference.metadata_path.name} records the experiment "
            f"{configuration.get('experiment')!r}. Only {FINAL_EXPERIMENT} is supported, "
            "since its tuning split is the same official split for every model seed."
        )
    device = device or configuration["resolved_device"]
    config = TrainingConfig(**configuration["training"])
    data_root = Path(configuration["data_root"])
    classes = list(reference.metadata["classes"])
    checkpoint_path = Path(reference.metadata["training"]["checkpoint_path"])
    if not checkpoint_path.is_absolute():
        checkpoint_path = PROJ_ROOT / checkpoint_path
    kinds = {run.setting.surrogate_kind for run in runs} | {run.setting.proxy_kind for run in runs}

    # One pass over the tuning images for the model under test and the cached deep ensemble.
    tuning = load_split(disease, TUNING_SPLIT, config.image_size, data_root)
    labels = np.asarray(tuning.labels)
    modules: dict[str, nn.Module] = {
        "model": model_from_checkpoint(load_checkpoint(checkpoint_path), device)
    }
    ensemble_seeds: tuple[int, ...] = ()
    if "resnet_ensemble" in kinds:
        members, ensemble_seeds = load_cached_ensemble(checkpoint_path, config, classes, device)
        modules.update({f"member_{index}": member for index, member in enumerate(members)})
    logger.info(f"Predicting {len(tuning)} {disease} tuning images with {len(modules)} models")
    outputs = predict_outputs(modules, tuning, device, config.batch_size)
    model = CachedOutputs(outputs["model"])
    ensemble = tuple(
        CachedOutputs(outputs[name]) for name in modules if name.startswith("member_")
    )
    index_dataset = IndexDataset(np.arange(len(labels)), labels)

    table = pd.DataFrame({"sample_id": list(tuning.sample_ids), "label": labels.astype(int)})
    for index in range(len(classes)):
        table[f"model_logit_{index}"] = outputs["model"][:, index].double().numpy()

    def add_probabilities(name: str, probabilities: np.ndarray) -> None:
        for index in range(len(classes)):
            table[f"{name}_probability_{index}"] = probabilities[:, index]

    if ensemble:
        add_probabilities("resnet_ensemble", mean_probabilities([m.outputs for m in ensemble]))

    forests: tuple[RandomForestModule, ...] = ()
    probe: FrozenFeatureProbe | None = None
    forest_seeds: tuple[int, ...] = ()
    if kinds & {"forest", "imagenet_probe"}:
        feature_arguments = (config.image_size, str(data_root), device, config.batch_size)
        tuning_features, feature_labels, feature_ids = imagenet_features(
            disease, TUNING_SPLIT, *feature_arguments
        )
        if feature_ids != tuple(tuning.sample_ids) or not np.array_equal(feature_labels, labels):
            raise SuiteError("The ImageNet features do not belong to the tuning images")
        fitting_features, fitting_labels, _ = imagenet_features(
            disease, FITTING_SPLIT, *feature_arguments
        )
        logger.info(f"Fitting the forests and the probe of {disease} from shared features")
        forests, probe, forest_seeds = fit_low_cost_models(
            config, len(classes), tuning_features, labels, fitting_features, fitting_labels
        )
        positions = index_dataset.positions
        with torch.inference_mode():
            add_probabilities("forest", mean_probabilities([f(positions) for f in forests]))
            add_probabilities("imagenet_probe", mean_probabilities([probe(positions)]))

    frames = []
    for run in runs:
        setting = run.setting
        if setting.surrogate_kind in ORACLE_SURROGATE_KINDS:
            auxiliary = fit_auxiliary_models(
                None,
                None,
                classes,
                config,
                device,
                surrogate_kind=setting.surrogate_kind,
                proxy_kind=setting.proxy_kind,
                oracle_noise=setting.oracle_noise,
            )
        elif (setting.surrogate_kind, setting.proxy_kind) == ("resnet_ensemble",) * 2:
            auxiliary = AuxiliaryModels(
                ensemble,
                MeanProbabilityEnsemble(ensemble),
                ensemble_seeds,
                *("resnet_ensemble",) * 2,
            )
        elif (setting.surrogate_kind, setting.proxy_kind) == ("forest", "imagenet_probe"):
            auxiliary = AuxiliaryModels(forests, probe, forest_seeds, "forest", "imagenet_probe")
        else:
            raise SuiteError(f"No rebuilt auxiliary models for the setting {setting}")
        if list(auxiliary.seeds) != list(run.metadata["auxiliary_seeds"]):
            raise SuiteError(
                f"The rebuilt auxiliary models of {setting} have other seeds than the run recorded"
            )
        recomputed = surrogate_diagnostics(
            model,
            auxiliary.surrogates,
            auxiliary.proxy,
            index_dataset,
            "cpu",
            config.batch_size,
            ppat_lambda=PPAT_LAMBDA,
        )
        comparison = compare_with_stored(
            recomputed, run.metadata.get("surrogate_diagnostics") or {}
        )
        frames.append(
            comparison.assign(
                disease=disease,
                surrogate_kind=setting.surrogate_kind,
                proxy_kind=setting.proxy_kind,
                oracle_noise=setting.oracle_noise,
            )
        )
    diagnostics = pd.concat(frames, ignore_index=True)
    return diagnostics[
        [*SETTING_COLUMNS, "diagnostic", "recomputed", "stored", "reproduced"]
    ], table


def write_tuning_diagnostics(
    suite_dir: Path, device: str | None = None, allow_mismatch: bool = False
) -> list[Path]:
    """Write the recomputed diagnostics and the tuning outputs of one suite. Returns the paths.

    Raises a SuiteError, and writes nothing, when a recomputed diagnostic differs from the
    stored one and `allow_mismatch` is false.
    """
    suite = load_suite(suite_dir)
    diagnostics, outputs = [], {}
    for disease in suite.diseases:
        runs = [run for run in suite.runs if run.setting.disease == disease]
        disease_diagnostics, outputs[disease] = disease_tuning_diagnostics(runs, device)
        diagnostics.append(disease_diagnostics)
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()
    diagnostics = pd.concat(diagnostics, ignore_index=True)
    checked = diagnostics.dropna(subset=["reproduced"])
    mismatches = checked[~checked["reproduced"].astype(bool)]
    logger.info(
        f"{len(checked) - len(mismatches)} of {len(checked)} stored diagnostics of "
        f"{suite.directory.name} are reproduced"
    )
    if not mismatches.empty:
        message = (
            f"{len(mismatches)} recomputed diagnostics of {suite.directory} differ from the "
            f"stored ones:\n{mismatches.drop(columns='reproduced').to_string(index=False)}"
        )
        if not allow_mismatch:
            raise SuiteError(message)
        logger.warning(message)
    path = tuning_diagnostics_path(suite.directory)
    diagnostics.drop(columns="reproduced").to_csv(path, index=False)
    written = [path]
    for disease, table in outputs.items():
        written.append(tuning_outputs_path(suite.directory, disease))
        table.to_csv(written[-1], index=False)
    logger.info(f"Saved {', '.join(path.name for path in written)} to {suite.directory}")
    return written


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "suite_dir", type=Path, help="Experiment suite, or multi-seed set of suites"
    )
    parser.add_argument(
        "--seed",
        type=int,
        action="append",
        dest="seeds",
        help="Only this model seed of a multi-seed set (repeatable, default: all)",
    )
    parser.add_argument(
        "--device",
        choices=("cpu", "mps", "cuda"),
        help="Device (default: the one the run recorded, which the reproduction check needs)",
    )
    parser.add_argument(
        "--allow-mismatch",
        action="store_true",
        help="Write the files even when a stored diagnostic is not reproduced",
    )
    args = parser.parse_args()
    try:
        for directory in suite_directories(args.suite_dir, args.seeds):
            write_tuning_diagnostics(directory, args.device, args.allow_mismatch)
    except SuiteError as error:
        raise SystemExit(f"error: {error}") from error


if __name__ == "__main__":
    main()
