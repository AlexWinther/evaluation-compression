"""Run PPAT without its proxy correction on the pools of a finished benchmark run.

PPAT differs from Kossen's active testing in two ways: its acquisition score (the root of the
surrogate-expected squared residual) and its correction of the estimate with the proxy loss.
With `lambda_value = 0` the correction disappears from both the score and the estimate, which
leaves LURE with the root-mean-square score. Kossen and this variant share the estimator, so
they differ only in the score, and full PPAT against this variant shows what the correction
adds to both. `reporting.ppat_ablation` compares the three.

The ablation is post hoc: it was chosen after the test results were known, on 16 December
2026. It covers the expensive surrogate tier (the deep ensemble as surrogate and proxy), every
repetition and every disease, for one suite or every model seed of a multi-seed set. Everything
but `lambda_value` is that of the run, rebuilt from its metadata (`load_benchmark_run`): the
pools from `pool_rng(seed, repetition)`, the method seed `seed + repetition`, the budget, the
batch size, the exploration and the recorded device. So every curve pairs with the run's own
curves on the same pool.

Two checks guard this, and the run stops with a `ReplayMismatchError` and writes nothing when
either fails. Every reference risk of the ablation must equal the saved one, so the pools are
those of the run. And unchanged PPAT (`benchmark.PPAT_LAMBDA`) on the first
`CHECK_REPETITIONS` pools, through the same code and the same loaded models, must reproduce
the saved risks, subgroup risks and labels per subgroup exactly. With `--check`, only the
second check runs, on as many repetitions as asked, and nothing is written.

The output is `ppat_ablation_<disease>.csv` next to the suite's runs
(`reporting.ppat_ablation.ppat_ablation_path`), one row per repetition and step, with the
columns `repetition` (counted from 1), `seed` (the method seed), `lambda_value`, `pool_size`,
`n_labels`, `risk`, one `risk <group>` and one `n_labels_<group>` per subgroup, and the
reference risks of the pool, named as in the run's curves. An existing file is skipped, so an
interrupted run continues where it stopped. Under the final protocol one disease of one model
seed takes about 3.5 minutes on an Apple M1, and the whole set about 70 minutes.

Run it with `just ppat-ablation <suite or multi-seed set directory>`.
"""

import argparse
from collections.abc import Sequence
from pathlib import Path
from time import perf_counter

from loguru import logger
import pandas as pd
import torch
from torch import nn

from active_testing_benchmark.active_testing import (
    PredictionPoweredActiveTesting,
    run_active_evaluation,
)
from active_testing_benchmark.active_testing.prediction_cache import cache_pool_predictions
from active_testing_benchmark.active_testing.runner import (
    EvaluationPool,
    subset_evaluation_pool,
)
from active_testing_benchmark.benchmark import (
    PPAT_LAMBDA,
    build_method_configs,
    class_stratified_positions,
    pool_reference_risks,
    pool_rng,
)
from active_testing_benchmark.config import CLASS_TO_IDX
from active_testing_benchmark.experiments.replay_acquisitions import (
    PREDICTION_BATCH_SIZE,
    LoadedRun,
    ReplayDesign,
    ReplayMismatchError,
    expensive_run,
    load_benchmark_run,
    method_seed,
    suite_directories,
)
from active_testing_benchmark.modeling.train import AuxiliaryModels
from active_testing_benchmark.reporting.ppat_ablation import ABLATION_LAMBDA, ppat_ablation_path
from active_testing_benchmark.reporting.suite import (
    RISK_OBJECTIVE,
    BenchmarkRun,
    SuiteError,
    load_suite,
)

PPAT_NAME = PredictionPoweredActiveTesting.__name__
# The repetitions of unchanged PPAT that every ablation of a run must reproduce exactly.
CHECK_REPETITIONS = 2
# The keys of a curve point.
CURVE_KEYS = ["repetition", "n_labels"]


def ppat_curves(
    source: EvaluationPool,
    model: nn.Module,
    auxiliary: AuxiliaryModels,
    design: ReplayDesign,
    device: torch.device | str,
    *,
    num_classes: int,
    lambda_value: float,
    repetitions: int | None = None,
) -> pd.DataFrame:
    """The risk curves of PPAT with `lambda_value` on the first `repetitions` pools of a run.

    The arguments are those of `replay_acquisitions.replay_run`, and None replays every
    repetition. The steps follow `benchmark.run_benchmark`: the predictions are cached once,
    each repetition draws its pool from `pool_rng(seed, repetition)`, and PPAT gets the
    method configuration of the run with only `lambda_value` replaced, and the method seed
    of `method_seed`. Returns the columns described in the module docstring.
    """
    source, model, auxiliary = cache_pool_predictions(
        source, model, auxiliary, batch_size=PREDICTION_BATCH_SIZE
    )
    kwargs = next(
        kwargs
        for method_class, kwargs in build_method_configs(auxiliary, num_classes, design.batch_size)
        if method_class is PredictionPoweredActiveTesting
    )
    kwargs = {**kwargs, "lambda_value": lambda_value}
    loss_fn = nn.CrossEntropyLoss(reduction="sum")
    labels = source.y_pool.cpu().numpy()
    rows = []
    for repetition in range(repetitions or design.repetitions):
        if design.pool_size is None:
            pool = source
        else:
            positions = class_stratified_positions(
                labels, design.pool_size, pool_rng(design.seed, repetition)
            )
            pool = subset_evaluation_pool(source, positions)
        with torch.inference_mode():
            references = pool_reference_risks(pool, model(pool.X_pool), loss_fn)
        seed = method_seed(design.seed, repetition, replay=0)
        history = run_active_evaluation(
            method=PredictionPoweredActiveTesting(**kwargs, seed=seed),
            model=model,
            dataset=pool,
            device=device,
            loss_fn=loss_fn,
            protected_column=list(design.protected_columns),
            budget=design.budget,
        )
        for record in history:
            estimate = record["estimate"]
            rows.append(
                {
                    "repetition": repetition + 1,
                    "seed": seed,
                    "lambda_value": lambda_value,
                    "pool_size": len(pool),
                    "n_labels": estimate.n_labels,
                    "risk": estimate.risk,
                    **{f"risk {g}": risk for g, risk in estimate.subgroup_risks.items()},
                    **{f"n_labels_{g}": n for g, n in estimate.subgroup_n_labels.items()},
                    **references,
                }
            )
    return pd.DataFrame(rows)


def ppat_curves_of_run(
    loaded: LoadedRun, lambda_value: float, repetitions: int | None = None
) -> pd.DataFrame:
    """`ppat_curves` on a run rebuilt by `load_benchmark_run`."""
    return ppat_curves(
        loaded.source,
        loaded.model,
        loaded.auxiliary,
        loaded.design,
        loaded.device,
        num_classes=loaded.num_classes,
        lambda_value=lambda_value,
        repetitions=repetitions,
    )


def saved_ppat_curves(curves_path: Path) -> pd.DataFrame:
    """The saved PPAT curves of a run, every float read back exactly as it was written."""
    saved = pd.read_csv(curves_path, float_precision="round_trip", low_memory=False)
    return saved[(saved["risk_objective"] == RISK_OBJECTIVE) & (saved["method"] == PPAT_NAME)]


def curve_columns(curves: pd.DataFrame, *, with_risks: bool) -> list[str]:
    """The columns of `curves` that a check compares with the saved run.

    The reference risks always, since they show that the pools are the run's. With
    `with_risks` also the overall and subgroup risks and the labels per subgroup, which only
    unchanged PPAT reproduces.
    """
    references = [column for column in curves.columns if column.startswith("reference_risk")]
    if not with_risks:
        return references
    risks = [column for column in curves.columns if column == "risk" or column.startswith("risk ")]
    counts = [column for column in curves.columns if column.startswith("n_labels_")]
    return references + risks + counts


def check_against_saved_ppat(curves: pd.DataFrame, saved: pd.DataFrame, columns: list[str]) -> int:
    """Fail unless `columns` of `curves` equal the saved PPAT curves of the run exactly.

    `saved` is `saved_ppat_curves`, of which the repetitions in `curves` are compared. Two
    missing values count as equal. Returns the number of values compared.
    """
    saved = saved[saved["repetition"].isin(curves["repetition"].unique())]
    replayed = curves.set_index(CURVE_KEYS)[columns].astype(float).sort_index()
    recorded = saved.set_index(CURVE_KEYS)[columns].astype(float).sort_index()
    if not replayed.index.equals(recorded.index):
        raise ReplayMismatchError("The ablation and the saved run have other curve points")
    equal = (replayed == recorded) | (replayed.isna() & recorded.isna())
    if not equal.all(axis=None):
        difference = (replayed - recorded).abs().max().max()
        raise ReplayMismatchError(
            f"{int((~equal).sum().sum())} of {equal.size} values differ from the saved run "
            f"(largest difference {difference:.3e}), in the columns "
            f"{', '.join(equal.columns[~equal.all()])}."
        )
    return int(equal.size)


def ablate_run(run: BenchmarkRun, device: str | None = None) -> tuple[pd.DataFrame, int]:
    """PPAT with `ABLATION_LAMBDA` on every pool of `run`, checked against the saved run.

    Returns the curves and the number of values that equal the saved run. Raises a
    `ReplayMismatchError` when a check of the module docstring fails.
    """
    loaded = load_benchmark_run(run, device)
    saved = saved_ppat_curves(run.curves_path)
    curves = ppat_curves_of_run(loaded, ABLATION_LAMBDA)
    compared = check_against_saved_ppat(curves, saved, curve_columns(curves, with_risks=False))
    unchanged = ppat_curves_of_run(loaded, PPAT_LAMBDA, CHECK_REPETITIONS)
    compared += check_against_saved_ppat(
        unchanged, saved, curve_columns(unchanged, with_risks=True)
    )
    return curves, compared


def check_run(run: BenchmarkRun, repetitions: int, device: str | None = None) -> int:
    """Check that unchanged PPAT reproduces the first `repetitions` pools of `run` exactly.

    Returns the number of values compared. Writes nothing.
    """
    loaded = load_benchmark_run(run, device)
    curves = ppat_curves_of_run(loaded, PPAT_LAMBDA, repetitions)
    return check_against_saved_ppat(
        curves, saved_ppat_curves(run.curves_path), curve_columns(curves, with_risks=True)
    )


def write_ablation(path: Path, curves: pd.DataFrame) -> None:
    """Write the curves through a partial file, so a file that exists is always complete."""
    partial = path.with_suffix(".partial")
    curves.to_csv(partial, index=False)
    partial.rename(path)


def run_ablation(
    directories: Sequence[Path],
    diseases: Sequence[str] | None = None,
    *,
    check_repetitions: int | None = None,
    device: str | None = None,
) -> list[Path]:
    """Run the ablation, or with `check_repetitions` only the check, for every suite.

    The diseases are visited in the outer loop, so the evaluation source is loaded once per
    disease (`load_evaluation_source`). A disease whose file exists is skipped. Returns the
    paths written.
    """
    suites = [load_suite(directory) for directory in directories]
    written = []
    for disease in diseases or suites[0].diseases:
        for directory, suite in zip(directories, suites):
            path = ppat_ablation_path(directory, disease)
            if check_repetitions is None and path.exists():
                print(f"==> {directory.name} {disease}: ablation exists, skipped.")
                continue
            start = perf_counter()
            run = expensive_run(suite, disease)
            if check_repetitions is not None:
                compared = check_run(run, check_repetitions, device)
                action = f"checked {check_repetitions} repetitions"
            else:
                curves, compared = ablate_run(run, device)
                write_ablation(path, curves)
                written.append(path)
                action = f"wrote {curves['repetition'].nunique()} repetitions"
            print(
                f"==> {directory.name} {disease}: {action}, {compared} values equal the "
                f"saved run, {perf_counter() - start:.0f} s"
            )
            if torch.backends.mps.is_available():
                torch.mps.empty_cache()
    return written


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "suite_dir", type=Path, help="Experiment suite, or multi-seed set of suites, to ablate"
    )
    parser.add_argument(
        "--seed",
        type=int,
        action="append",
        dest="seeds",
        help="Only this model seed of a multi-seed set (repeatable, default: all)",
    )
    parser.add_argument(
        "--disease",
        action="append",
        dest="diseases",
        choices=sorted(CLASS_TO_IDX),
        help="Only this disease (repeatable, default: every disease of the suite)",
    )
    parser.add_argument(
        "--check",
        type=int,
        metavar="REPETITIONS",
        help="Only check that unchanged PPAT reproduces this many repetitions, write nothing",
    )
    parser.add_argument(
        "--device",
        choices=("cpu", "mps", "cuda"),
        help="Device (default: the one the run recorded, which the exact check needs)",
    )
    args = parser.parse_args()
    if args.check is not None and args.check < 1:
        parser.error("--check needs at least one repetition")
    # The runner logs every trajectory. The ablation reports its own progress instead.
    logger.disable("active_testing_benchmark.active_testing")
    start = perf_counter()
    try:
        directories = suite_directories(args.suite_dir, args.seeds)
        written = run_ablation(
            directories, args.diseases, check_repetitions=args.check, device=args.device
        )
    except (SuiteError, ReplayMismatchError, FileNotFoundError) as error:
        raise SystemExit(f"error: {error}") from error
    print(
        f"==> {len(directories)} suites, wrote {len(written)} files in "
        f"{(perf_counter() - start) / 60:.1f} min."
    )


if __name__ == "__main__":
    main()
