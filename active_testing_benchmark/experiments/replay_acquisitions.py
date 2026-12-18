"""Replay the Kossen and PPAT trajectories of a finished benchmark run, logging acquisitions.

The benchmark keeps only the risk curves of a run: which images each method acquired is
computed and then discarded. A run is deterministic given its seed, its checkpoint, its cached
deep ensemble and its evaluation source, so this module rebuilds those and runs the same
trajectories again, now saving what each method acquires. It is a post-hoc step, kept out of
the benchmark, so that the benchmark code stays exactly as it ran.

Every replayed risk curve must equal the saved curve of the run, value for value, or the
replay stops with a `ReplayMismatchError` and writes nothing for that disease. The check is
what makes the saved acquisitions the ones the run made.

Scope (decision 2 of the final-run decisions, 9 December 2026): the expensive surrogate tier
only (the deep ensemble as surrogate and proxy), the methods Kossen and PPAT, every
repetition and every disease of a suite, for one suite or every model seed of a multi-seed
set. Extra replay seeds draw further trajectories on the same pools, with method seeds the run
never used (`method_seed`). They are an option and default to none.

The files are written next to the suite's runs. Their columns are described in
`reporting.replay_mechanism`, which reads them and never runs a model. They are CSV, like the
per-image loss files. On the development rehearsal a file holds 50,000 rows and about 5 MB.
Under the final protocol it holds about 200,000 rows (200 pools of 1,000 images, or 200
repetitions of 500 labels for each of two methods), about 20 MB, the size of one run's curves
file. Parquet would be a few times smaller but adds a dependency for no other gain, and CSV
reads every float back exactly (`float_precision="round_trip"`).

Run it with `just replay-acquisitions <suite or multi-seed set directory>`.
"""

import argparse
from collections.abc import Sequence
from copy import deepcopy
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from time import perf_counter
from typing import Any

from loguru import logger
import numpy as np
import pandas as pd
import torch
from torch import nn
from tqdm.auto import tqdm

from active_testing_benchmark.active_testing import (
    KossenActiveTesting,
    PredictionPoweredActiveTesting,
    run_active_evaluation,
)
from active_testing_benchmark.active_testing.interface import ActiveEvaluationMethod, Problem
from active_testing_benchmark.active_testing.prediction_cache import cache_pool_predictions
from active_testing_benchmark.active_testing.runner import (
    EvaluationPool,
    prepare_evaluation_pool,
    reporting_memberships,
    subset_evaluation_pool,
)
from active_testing_benchmark.active_testing.surrogate import MeanProbabilityEnsemble
from active_testing_benchmark.benchmark import (
    build_method_configs,
    class_stratified_positions,
    pool_rng,
)
from active_testing_benchmark.config import CLASS_TO_IDX, PROJ_ROOT
from active_testing_benchmark.experiments.seed_plan import seed_directory_name
from active_testing_benchmark.experiments.utils import (
    ensemble_cache_dir,
    load_checkpoint,
    model_from_checkpoint,
)
from active_testing_benchmark.modeling.data import FairVisionData
from active_testing_benchmark.modeling.models import create_image_transform
from active_testing_benchmark.modeling.train import (
    ENSEMBLE_SIZE,
    AuxiliaryModels,
    TrainingConfig,
    train_resnet_ensemble,
)
from active_testing_benchmark.reporting import seed_set
from active_testing_benchmark.reporting.replay_mechanism import (
    REPLAY_METHODS,
    replay_acquisitions_path,
    replay_pools_path,
)
from active_testing_benchmark.reporting.suite import (
    RISK_OBJECTIVE,
    BenchmarkRun,
    ExperimentSuite,
    Setting,
    SuiteError,
    evaluation_split,
    load_suite,
)

# The surrogate and proxy kind of the replayed setting: the expensive tier.
REPLAY_SURROGATE_KIND = "resnet_ensemble"
REPLAY_PROXY_KIND = "resnet_ensemble"
# The method classes replayed, in the order of `REPLAY_METHODS`.
REPLAY_METHOD_CLASSES: tuple[type[ActiveEvaluationMethod], ...] = (
    KossenActiveTesting,
    PredictionPoweredActiveTesting,
)
# Extra replay `k` of repetition `r` uses the method seed `seed + k * EXTRA_SEED_STRIDE + r`.
# The benchmark uses `seed + r` for every repetition, so with fewer than this many
# repetitions an extra seed never equals a seed the run used. A large prime, as in the
# prototype of ticket 11, so the extra seeds of different repetitions do not line up.
EXTRA_SEED_STRIDE = 1_000_003
# The batch size of `cache_pool_predictions` in `benchmark.run_benchmark`. Predictions on
# the GPU can depend on the batch, so the replay uses the same one.
PREDICTION_BATCH_SIZE = 256


class ReplayMismatchError(RuntimeError):
    """A replayed trajectory differs from the saved run, so the replay cannot be trusted."""


@dataclass(frozen=True)
class ReplayDesign:
    """The pool design and seed of a benchmark run, as its metadata records them.

    `pool_size` is None for a frozen pool, the whole evaluation source in every repetition.
    """

    seed: int
    repetitions: int
    pool_size: int | None
    budget: int
    batch_size: int
    protected_columns: tuple[str, ...]

    @classmethod
    def from_configuration(cls, configuration: dict[str, Any]) -> "ReplayDesign":
        """Read the design from a run's `configuration` (see `at_benchmarking`)."""
        if configuration.get("stratification_attribute") is not None:
            # The shared trajectories never depend on it, but a run stratified on one
            # attribute is not part of the thesis suites and is not replayed.
            raise SuiteError("The replay supports runs without a stratification attribute")
        frozen = configuration["pool_sampling"] == "fixed"
        return cls(
            seed=int(configuration["seed"]),
            repetitions=int(configuration["repetitions"]),
            pool_size=None if frozen else int(configuration["pool_size"]),
            budget=int(configuration["budget"]),
            batch_size=int(configuration["acquisition_batch_size"]),
            protected_columns=tuple(configuration["protected_columns"]),
        )


@dataclass(frozen=True)
class ReplayTables:
    """The outputs of one replayed run.

    `acquisitions` and `pools` have the columns described in `reporting.replay_mechanism`.
    `curves` has one row per trajectory and step: `repetition`, `method`, `replay`,
    `n_labels`, `risk` and `reference_risk` (the pool's mean true loss).
    """

    acquisitions: pd.DataFrame
    pools: pd.DataFrame
    curves: pd.DataFrame


def method_seed(seed: int, repetition: int, replay: int) -> int:
    """The method seed of repetition `repetition` (counted from 0) in replay `replay`.

    Replay 0 is the run itself, whose methods all use `seed + repetition`
    (`benchmark.run_benchmark`). Extra replays shift it by `EXTRA_SEED_STRIDE` per replay.
    """
    return int((seed + replay * EXTRA_SEED_STRIDE + repetition) % 2**32)


def per_item_losses(model: nn.Module, pool: EvaluationPool, loss_fn: nn.Module) -> np.ndarray:
    """The loss of every pool item, computed one item at a time on the CPU.

    This is how `benchmark.pool_reference_risks` computes the reference risk, so the mean
    over a pool equals the recorded `reference_risk` exactly.
    """
    with torch.inference_mode():
        logits = model(pool.X_pool).cpu()
    labels = pool.y_pool.cpu()
    loss_fn = deepcopy(loss_fn).to("cpu")
    with torch.inference_mode():
        return np.array(
            [loss_fn(logits[i : i + 1], labels[i : i + 1]).item() for i in range(len(labels))]
        )


def first_step_proposal(
    method: ActiveEvaluationMethod, pool: EvaluationPool, model: nn.Module, loss_fn: nn.Module
) -> np.ndarray:
    """The probability of each pool item under the method's proposal before its first draw.

    The proposal mixes the normalised acquisition scores with uniform sampling,
    `(1 - e) * s / sum(s) + e / N`, as in `KossenActiveTesting.acquire` and
    `PredictionPoweredActiveTesting.acquire`. The scores come from the methods' own scoring
    functions (Kossen: the surrogate's expected loss; PPAT: the RMS of the proxy-corrected
    loss). `method` must be a fresh instance: only `initialize` is called, which draws no
    random numbers.
    """
    problem = Problem(
        N=len(pool),
        budget=len(pool),
        X_pool=pool.X_pool,
        stratification_groups=None,
        model=model,
        loss_fn=loss_fn,
        subgroup_indices=reporting_memberships(pool),
    )
    state = method.initialize(problem)
    if isinstance(method, KossenActiveTesting):
        scores = method._acquisition_scores(state)
    elif isinstance(method, PredictionPoweredActiveTesting):
        scores = method._scores(state, np.arange(len(pool)))
    else:
        raise TypeError(f"No first-step proposal for {type(method).__name__}")
    if scores.sum() > 0:
        return (1 - method.exploration) * (scores / scores.sum()) + method.exploration / len(pool)
    return np.full(len(pool), 1 / len(pool))


def replay_run(
    source: EvaluationPool,
    model: nn.Module,
    auxiliary: AuxiliaryModels,
    design: ReplayDesign,
    device: torch.device | str,
    *,
    num_classes: int,
    sample_ids: Sequence[str],
    extra_seeds: int = 0,
) -> ReplayTables:
    """Replay the Kossen and PPAT trajectories of a benchmark run on its evaluation source.

    `source` is the prepared evaluation source (`prepare_evaluation_pool`), and `model` and
    `auxiliary` are the model under test and the deep ensemble as the run used them. The
    steps follow `benchmark.run_benchmark` and `benchmark.run_repetition`: the predictions
    are cached once, each repetition draws its pool from `pool_rng(seed, repetition)`, and
    each method gets a fresh instance with the method seed of `method_seed`. Only the
    unweighted cross-entropy objective is replayed, the one the analysis reports.
    """
    if extra_seeds < 0:
        raise ValueError("extra_seeds must be zero or positive")
    if len(sample_ids) != len(source):
        raise ValueError("Need one sample ID per image of the evaluation source")
    source, model, auxiliary = cache_pool_predictions(
        source, model, auxiliary, batch_size=PREDICTION_BATCH_SIZE
    )
    configs = [
        (method_class, kwargs)
        for method_class, kwargs in build_method_configs(auxiliary, num_classes, design.batch_size)
        if method_class in REPLAY_METHOD_CLASSES
    ]
    short_names = {method: name for name, method in REPLAY_METHODS.items()}
    loss_fn = nn.CrossEntropyLoss(reduction="sum")
    source_losses = per_item_losses(model, source, loss_fn)
    source_labels = source.y_pool.cpu().numpy()
    # The surrogate's expected loss does not depend on the pool, so it is computed once.
    kossen_class, kossen_kwargs = next(
        config for config in configs if config[0] is KossenActiveTesting
    )
    expected_losses = _expected_losses(kossen_class(**kossen_kwargs), source, model, loss_fn)

    pool_frames, acquisition_rows, curve_rows = [], [], []
    for repetition in tqdm(range(design.repetitions), desc="Repetitions", unit="repetition"):
        if design.pool_size is None:
            positions = np.arange(len(source))
            pool = source
        else:
            positions = class_stratified_positions(
                source_labels, design.pool_size, pool_rng(design.seed, repetition)
            )
            pool = subset_evaluation_pool(source, positions)
        pool_losses = source_losses[positions]
        pool_frame = pd.DataFrame(
            {
                "repetition": repetition + 1,
                "pool_position": np.arange(len(positions)),
                "source_position": positions,
                "sample_id": [sample_ids[position] for position in positions],
                "label": source_labels[positions],
                "loss": pool_losses,
                "surrogate_expected_loss": expected_losses[positions],
            }
        )
        for method_class, kwargs in configs:
            name = method_class.__name__
            proposal = first_step_proposal(method_class(**kwargs), pool, model, loss_fn)
            pool_frame[f"first_proposal_{short_names[name]}"] = proposal
            for replay in range(extra_seeds + 1):
                seed = method_seed(design.seed, repetition, replay)
                history = run_active_evaluation(
                    method=method_class(**kwargs, seed=seed),
                    model=model,
                    dataset=pool,
                    device=device,
                    loss_fn=loss_fn,
                    protected_column=list(design.protected_columns),
                    budget=design.budget,
                    progress_position=1,
                )
                first = history[0]["selection"]
                if not np.isclose(
                    first.selection_probabilities[0], proposal[first.indices[0]], rtol=1e-9
                ):
                    raise ReplayMismatchError(
                        f"The first draw of {name} in repetition {repetition + 1} has "
                        f"probability {first.selection_probabilities[0]!r}, but its first-step "
                        f"proposal gives {proposal[first.indices[0]]!r}."
                    )
                order = 0
                for step, record in enumerate(history, start=1):
                    selection = record["selection"]
                    estimate = record["estimate"]
                    for index, probability, loss in zip(
                        selection.indices, selection.selection_probabilities, record["losses"]
                    ):
                        order += 1
                        acquisition_rows.append(
                            {
                                "repetition": repetition + 1,
                                "method": name,
                                "replay": replay,
                                "method_seed": seed,
                                "step": step,
                                "order": order,
                                "pool_position": index,
                                "source_position": int(positions[index]),
                                "selection_probability": probability,
                                "loss": loss,
                                "risk": estimate.risk,
                            }
                        )
                    curve_rows.append(
                        {
                            "repetition": repetition + 1,
                            "method": name,
                            "replay": replay,
                            "n_labels": estimate.n_labels,
                            "risk": estimate.risk,
                            "reference_risk": pool_losses.mean(),
                        }
                    )
        pool_frames.append(pool_frame)
    return ReplayTables(
        acquisitions=pd.DataFrame(acquisition_rows),
        pools=pd.concat(pool_frames, ignore_index=True),
        curves=pd.DataFrame(curve_rows),
    )


def _expected_losses(
    kossen: KossenActiveTesting, source: EvaluationPool, model: nn.Module, loss_fn: nn.Module
) -> np.ndarray:
    """The surrogate's expected loss of every source image, Kossen's acquisition score.

    For cross-entropy the score is `sum_c p_s(c | x) * (-log p_f(c | x))`, the loss the
    model would have if the label followed the surrogate (Kossen et al., 2021, Eq. 12).
    """
    problem = Problem(
        N=len(source),
        budget=len(source),
        X_pool=source.X_pool,
        stratification_groups=None,
        model=model,
        loss_fn=loss_fn,
        subgroup_indices=reporting_memberships(source),
    )
    return kossen._acquisition_scores(kossen.initialize(problem))


def check_against_saved_curves(curves: pd.DataFrame, saved: pd.DataFrame) -> int:
    """Fail unless the replayed curves equal the saved curves of the run exactly.

    `curves` are `ReplayTables.curves`, of which replay 0 is compared. `saved` is the run's
    curves file read with `float_precision="round_trip"`, so a float reads back as written.
    Every (method, repetition, number of labels) of either side must be in the other, with
    the same risk and reference risk. Returns the number of compared curve points.
    """
    keys = ["method", "repetition", "n_labels"]
    replayed = curves[curves["replay"] == 0]
    saved = saved[
        (saved["risk_objective"] == RISK_OBJECTIVE) & saved["method"].isin(set(replayed["method"]))
    ]
    if saved.duplicated(keys).any():
        raise ReplayMismatchError("The saved curves hold a replayed method more than once")
    merged = replayed.merge(
        saved[keys + ["risk", "reference_risk"]],
        on=keys,
        how="outer",
        suffixes=("_replayed", "_saved"),
        indicator=True,
    )
    unmatched = merged[merged["_merge"] != "both"]
    if not unmatched.empty:
        example = unmatched.iloc[0]
        raise ReplayMismatchError(
            f"{len(unmatched)} curve points are only in the "
            f"{'replay' if example['_merge'] == 'left_only' else 'saved run'}, for example "
            f"{example['method']} repetition {example['repetition']} at "
            f"{example['n_labels']} labels."
        )
    for column in ("risk", "reference_risk"):
        differs = merged[f"{column}_replayed"] != merged[f"{column}_saved"]
        if differs.any():
            difference = (merged[f"{column}_replayed"] - merged[f"{column}_saved"]).abs()
            example = merged[differs].iloc[0]
            raise ReplayMismatchError(
                f"{int(differs.sum())} of {len(merged)} replayed {column} values differ from "
                f"the saved run (largest difference {difference.max():.3e}), for example "
                f"{example['method']} repetition {example['repetition']} at "
                f"{example['n_labels']} labels."
            )
    return len(merged)


def expensive_run(suite: ExperimentSuite, disease: str) -> BenchmarkRun:
    """The suite's benchmark run of `disease` with the deep ensemble as surrogate and proxy."""
    setting = Setting(disease, REPLAY_SURROGATE_KIND, REPLAY_PROXY_KIND, 0.0)
    runs = [run for run in suite.runs if run.setting == setting]
    if len(runs) != 1:
        raise SuiteError(f"{suite.directory} has {len(runs)} runs of {setting}, expected one")
    return runs[0]


def load_cached_ensemble(
    checkpoint_path: Path, config: TrainingConfig, classes: list[str], device: str
) -> tuple[tuple[nn.Module, ...], tuple[int, ...]]:
    """Load the deep ensemble that the run cached next to its checkpoint, never training it.

    `train_resnet_ensemble` trains any member whose cache file is missing, so every file is
    checked first. It then checks that each cached member matches the run's configuration.
    """
    cache_dir = ensemble_cache_dir(checkpoint_path, config.random_state)
    missing = [
        cache_dir / f"member-{index}.pt"
        for index in range(ENSEMBLE_SIZE)
        if not (cache_dir / f"member-{index}.pt").exists()
    ]
    if missing:
        raise FileNotFoundError(
            f"The cached deep ensemble is incomplete, {missing[0]} is missing. The replay "
            "never trains a surrogate."
        )
    return train_resnet_ensemble(None, None, classes, config, device, cache_dir)


@dataclass(frozen=True)
class LoadedRun:
    """What a finished benchmark run used, rebuilt from its metadata (`load_benchmark_run`).

    `source` is the prepared evaluation source before any predictions are cached, `model`
    the model under test and `auxiliary` the cached deep ensemble as surrogate and proxy.
    `sample_ids` gives the sample ID of every source image, in source order.
    """

    source: EvaluationPool
    model: nn.Module
    auxiliary: AuxiliaryModels
    design: ReplayDesign
    device: str
    num_classes: int
    sample_ids: tuple[str, ...]


@lru_cache(maxsize=1)
def load_evaluation_source(
    disease: str,
    split: str,
    image_size: int,
    data_root: str,
    device: str,
    protected_columns: tuple[str, ...],
) -> tuple[EvaluationPool, tuple[str, ...]]:
    """The prepared evaluation source of a disease on the device, with its sample IDs.

    Loading the images takes most of the setup time of a replay and does not depend on the
    model seed, so the last source is kept. The runs of one disease should follow each other.
    """
    dataset = FairVisionData(
        disease=disease,
        split=split,
        transform=create_image_transform(image_size, training=False),
        class_to_idx=CLASS_TO_IDX[disease],
        fairvision_data_root=Path(data_root),
    )
    source = prepare_evaluation_pool(dataset, device, list(protected_columns))
    return source, tuple(dataset.sample_ids)


def load_benchmark_run(run: BenchmarkRun, device: str | None = None) -> LoadedRun:
    """Rebuild the model under test, the cached deep ensemble and the evaluation source of a run.

    Everything comes from the run's metadata: the checkpoint, the seed, the pool design, the
    protected attributes, the evaluation split and the device. Another device than the
    recorded one can change the cached predictions in their last bits and so the draws.
    Nothing is trained (`load_cached_ensemble`).
    """
    configuration = run.configuration
    design = ReplayDesign.from_configuration(configuration)
    device = device or configuration["resolved_device"]
    training = TrainingConfig(**configuration["training"])
    checkpoint_path = Path(run.metadata["training"]["checkpoint_path"])
    if not checkpoint_path.is_absolute():
        checkpoint_path = PROJ_ROOT / checkpoint_path
    checkpoint = load_checkpoint(checkpoint_path)
    if int(checkpoint["config"]["random_state"]) != design.seed:
        raise SuiteError(f"{checkpoint_path} was not trained with the run's seed {design.seed}")
    classes = list(run.metadata["classes"])
    model = model_from_checkpoint(checkpoint, device)
    members, member_seeds = load_cached_ensemble(checkpoint_path, training, classes, device)
    if list(member_seeds) != list(run.metadata["auxiliary_seeds"]):
        raise SuiteError(f"The cached ensemble of {checkpoint_path} has other member seeds")
    auxiliary = AuxiliaryModels(
        surrogates=tuple(members),
        proxy=MeanProbabilityEnsemble(members),
        seeds=tuple(member_seeds),
        surrogate_kind=REPLAY_SURROGATE_KIND,
        proxy_kind=REPLAY_PROXY_KIND,
    )
    source, sample_ids = load_evaluation_source(
        configuration["disease"],
        evaluation_split(configuration, run.metadata_path),
        training.image_size,
        configuration["data_root"],
        device,
        design.protected_columns,
    )
    if len(source) != run.metadata["evaluation_size"]:
        raise SuiteError(
            f"The evaluation source has {len(source)} images, the run recorded "
            f"{run.metadata['evaluation_size']}"
        )
    return LoadedRun(source, model, auxiliary, design, device, len(classes), sample_ids)


def replay_benchmark_run(
    run: BenchmarkRun, *, extra_seeds: int = 0, device: str | None = None
) -> ReplayTables:
    """Rebuild a run (`load_benchmark_run`), replay it and check it against its saved curves.

    Raises a `ReplayMismatchError` when the replay differs from the saved curves, for
    example on another device than the recorded one.
    """
    loaded = load_benchmark_run(run, device)
    tables = replay_run(
        loaded.source,
        loaded.model,
        loaded.auxiliary,
        loaded.design,
        loaded.device,
        num_classes=loaded.num_classes,
        sample_ids=list(loaded.sample_ids),
        extra_seeds=extra_seeds,
    )
    saved = pd.read_csv(
        run.curves_path,
        usecols=["n_labels", "risk", "method", "risk_objective", "repetition", "reference_risk"],
        float_precision="round_trip",
    )
    points = check_against_saved_curves(tables.curves, saved)
    print(f"  Determinism check passed: {points} curve points equal the saved run exactly.")
    return tables


def write_replay(suite_dir: Path, disease: str, tables: ReplayTables) -> list[Path]:
    """Write the replay files of `disease` next to the suite's runs, never over a file."""
    paths = [replay_acquisitions_path(suite_dir, disease), replay_pools_path(suite_dir, disease)]
    for path, frame in zip(paths, (tables.acquisitions, tables.pools)):
        frame.to_csv(path, index=False, mode="x")
    return paths


def replay_suite(
    suite_dir: Path,
    *,
    diseases: Sequence[str] | None = None,
    extra_seeds: int = 0,
    device: str | None = None,
) -> list[Path]:
    """Replay every disease of one experiment suite. Returns the paths written.

    A disease whose replay files both exist already is skipped, so an interrupted replay of
    a multi-seed set can be continued. A disease with only one of them stops the replay,
    since that file was not written by a completed replay.
    """
    suite = load_suite(suite_dir)
    written = []
    for disease in diseases or suite.diseases:
        paths = [
            replay_acquisitions_path(suite_dir, disease),
            replay_pools_path(suite_dir, disease),
        ]
        existing = [path for path in paths if path.exists()]
        if len(existing) == len(paths):
            print(f"==> {suite_dir.name} {disease}: replay files exist, skipped.")
            continue
        if existing:
            raise SuiteError(f"{existing[0]} exists without its partner. Remove it and rerun.")
        print(f"==> {suite_dir.name} {disease}: replaying")
        start = perf_counter()
        tables = replay_benchmark_run(
            expensive_run(suite, disease), extra_seeds=extra_seeds, device=device
        )
        written += write_replay(suite_dir, disease, tables)
        print(f"  Wrote {len(tables.acquisitions)} acquisitions in {perf_counter() - start:.0f} s")
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()
    return written


def suite_directories(directory: Path, seeds: Sequence[int] | None = None) -> list[Path]:
    """The suite directories to replay: one suite, or the seeds of a multi-seed set.

    `seeds` selects model seeds of a multi-seed set (default: every seed of `seeds.json`).
    """
    directory = Path(directory)
    if not seed_set.is_seed_set(directory):
        if seeds:
            raise SuiteError(f"{directory} is one suite, so it takes no --seed")
        return [directory]
    planned = seed_set.load_seed_set(directory).seeds
    unknown = [seed for seed in seeds or () if seed not in planned]
    if unknown:
        raise SuiteError(f"Seed {unknown[0]} is not a model seed of {directory}")
    return [directory / seed_directory_name(seed) for seed in seeds or planned]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "suite_dir", type=Path, help="Experiment suite, or multi-seed set of suites, to replay"
    )
    parser.add_argument(
        "--seed",
        type=int,
        action="append",
        dest="seeds",
        help="Replay only this model seed of a multi-seed set (repeatable, default: all)",
    )
    parser.add_argument(
        "--disease",
        action="append",
        dest="diseases",
        choices=sorted(CLASS_TO_IDX),
        help="Replay only this disease (repeatable, default: every disease of the suite)",
    )
    parser.add_argument(
        "--extra-seeds",
        type=int,
        default=0,
        help="Further trajectories per pool with method seeds the run never used (default 0)",
    )
    parser.add_argument(
        "--device",
        choices=("cpu", "mps", "cuda"),
        help="Device (default: the one the run recorded, which the exact check needs)",
    )
    args = parser.parse_args()
    if args.extra_seeds < 0:
        parser.error("--extra-seeds must be zero or positive")
    # The runner logs every trajectory. The replay reports its own progress instead.
    logger.disable("active_testing_benchmark.active_testing")
    start = perf_counter()
    try:
        directories = suite_directories(args.suite_dir, args.seeds)
        written = []
        for directory in directories:
            written += replay_suite(
                directory,
                diseases=args.diseases,
                extra_seeds=args.extra_seeds,
                device=args.device,
            )
    except (SuiteError, ReplayMismatchError, FileNotFoundError) as error:
        raise SystemExit(f"error: {error}") from error
    print(
        f"==> Replayed {len(directories)} suites, wrote {len(written)} files in "
        f"{(perf_counter() - start) / 60:.1f} min."
    )


if __name__ == "__main__":
    main()
