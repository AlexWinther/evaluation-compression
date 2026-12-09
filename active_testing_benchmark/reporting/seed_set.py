"""Load a multi-seed set of experiment suites and combine their results across model seeds.

A multi-seed set is written by `just thesis-seeds-dev` or `just thesis-seeds-final`: one
results directory with a `seeds.json` (`experiments.seed_plan`) and one experiment suite per
model seed in `seed-<seed>`. Every seed trains its own model under test and surrogates, so
the set shows how much the results vary between the models that one training procedure
produces.

The combined analysis reports, for each comparison, the geometric mean of the per-seed MSE
ratios, so that every model counts equally. Its intervals and p-values come from a
two-level bootstrap over model seeds and then over the repetitions of each drawn seed
(`statistics.SeedBootstrap`). The combined tables carry a `statistics.MODEL_SEED` column,
which is what switches the statistics to that bootstrap.
"""

from collections.abc import Callable
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from active_testing_benchmark.experiments.seed_plan import SEED_PLAN_FILENAME, seed_directory_name
from active_testing_benchmark.reporting import statistics
from active_testing_benchmark.reporting.statistics import MODEL_SEED
from active_testing_benchmark.reporting.suite import (
    ANALYSIS_DIRNAME,
    DESIGN_KEYS,
    ExperimentSuite,
    SuiteError,
    load_suite,
    surrogate_diagnostics,
)

# Design fields that every seed of a set must share. The seed itself differs by design.
SET_DESIGN_KEYS = tuple(key for key in DESIGN_KEYS if key != "seed")
# The surrogate setting whose benchmark run describes the model under test of a disease in
# `model_table`. Every run of a disease evaluates the same model, so any setting would do.
MODEL_TABLE_SURROGATE_KIND = "resnet_ensemble"


@dataclass(frozen=True)
class SeedSet:
    """The experiment suites of one multi-seed set, in the order of `seeds.json`."""

    directory: Path
    plan: dict[str, Any]
    seeds: tuple[int, ...]
    suites: tuple[ExperimentSuite, ...]

    @property
    def analysis_dir(self) -> Path:
        return self.directory / ANALYSIS_DIRNAME

    def oracle_suites(self) -> list[tuple[int, ExperimentSuite]]:
        """The seeds whose suite ran the oracle sweeps, with their suites."""
        return [
            (seed, suite) for seed, suite in zip(self.seeds, self.suites) if suite.oracle_runs()
        ]


def is_seed_set(directory: Path) -> bool:
    """Whether `directory` is a multi-seed set, which holds a `seeds.json`."""
    return (Path(directory) / SEED_PLAN_FILENAME).exists()


def load_seed_set(directory: Path) -> SeedSet:
    """Load and check every experiment suite of the multi-seed set in `directory`.

    Every seed of `seeds.json` must have a completed suite in `seed-<seed>`, loaded in strict
    mode by `suite.load_suite`. The suites must run the same diseases and share the pool
    design (`SET_DESIGN_KEYS`), since their repetitions are combined.
    """
    directory = Path(directory)
    plan = json.loads((directory / SEED_PLAN_FILENAME).read_text())
    seeds = tuple(int(seed) for seed in plan["seeds"])
    suites = []
    for seed in seeds:
        suite_dir = directory / seed_directory_name(seed)
        if not suite_dir.is_dir():
            raise SuiteError(
                f"Seed {seed} of {directory} has no suite directory {suite_dir.name}. Run the "
                "multi-seed recipe again to continue the set."
            )
        suites.append(load_suite(suite_dir))
    reference = suites[0]
    for seed, suite in zip(seeds, suites):
        if suite.diseases != reference.diseases:
            raise SuiteError(
                f"Seed {seed} ran the diseases {suite.diseases}, but seed {seeds[0]} ran "
                f"{reference.diseases}."
            )
        for run, reference_run in zip(suite.tier_runs(), reference.tier_runs()):
            differing = [
                key
                for key in SET_DESIGN_KEYS
                if run.configuration.get(key) != reference_run.configuration.get(key)
            ]
            if run.setting != reference_run.setting or differing:
                raise SuiteError(
                    f"Seed {seed} does not match seed {seeds[0]}: {run.metadata_path.name} "
                    f"({run.setting}) differs from {reference_run.metadata_path.name} "
                    f"({reference_run.setting}) in {', '.join(differing) or 'its setting'}."
                )
    return SeedSet(directory, plan, seeds, tuple(suites))


def across_seeds(
    seed_set: SeedSet, table_of_suite: Callable[[ExperimentSuite], pd.DataFrame]
) -> pd.DataFrame:
    """The table of every suite, stacked, with the model seed in a `MODEL_SEED` column.

    `table_of_suite` is one of the suite readers, for example `suite.estimation_errors`.
    """
    return pd.concat(
        [
            table_of_suite(suite).assign(**{MODEL_SEED: seed})
            for seed, suite in zip(seed_set.seeds, seed_set.suites)
        ],
        ignore_index=True,
    )


def mean_surrogate_diagnostics(seed_set: SeedSet) -> pd.DataFrame:
    """The surrogate diagnostics of every setting, averaged over the model seeds that ran it.

    One row per setting (`statistics.RUN_KEYS`), like `suite.surrogate_diagnostics` of one
    suite. Real surrogate settings average over every seed and oracle settings over the seeds
    that ran the oracle sweeps. A variance gain is averaged geometrically, so that the
    predicted variance ratio shown in the report, its inverse, is the geometric mean of the
    per-seed ratios, like the MSE ratios it is compared with. Every other diagnostic is
    averaged arithmetically.
    """
    diagnostics = across_seeds(seed_set, surrogate_diagnostics).drop(columns=MODEL_SEED)
    names = [column for column in diagnostics.columns if column not in statistics.RUN_KEYS]
    numeric = diagnostics[names].apply(pd.to_numeric, errors="coerce")
    gains = [name for name in names if name.endswith(statistics.VARIANCE_GAIN_SUFFIX)]
    numeric[gains] = np.log(numeric[gains])
    means = (
        pd.concat([diagnostics[statistics.RUN_KEYS], numeric], axis=1)
        .groupby(statistics.RUN_KEYS, sort=False)
        .mean()
    )
    means[gains] = np.exp(means[gains])
    return means.reset_index()


def per_seed_ratio_summary(errors: pd.DataFrame, n_boot: int, seed: int) -> pd.DataFrame:
    """`statistics.geo_mean_ratio_summary` of each model seed on its own.

    `errors` is `across_seeds` of `suite.estimation_errors`. Each seed's ratios and intervals
    are those of its own suite, from the bootstrap over its repetitions. The Holm adjustment
    is left out, since the per-seed rows are a description of the models, not a family of
    tests. Returns the summary columns without `p_holm`, with `MODEL_SEED` in front.
    """
    frames = [
        statistics.geo_mean_ratio_summary(in_seed.drop(columns=MODEL_SEED), n_boot, seed)
        .drop(columns="p_holm")
        .assign(**{MODEL_SEED: model_seed})
        for model_seed, in_seed in errors.groupby(MODEL_SEED, sort=False)
    ]
    summary = pd.concat(frames, ignore_index=True)
    return summary[[MODEL_SEED, *[c for c in summary.columns if c != MODEL_SEED]]]


def model_table(seed_set: SeedSet) -> pd.DataFrame:
    """The model under test of every seed and disease: its selected epoch and performance.

    One row per model seed and disease with the columns `MODEL_SEED`, `disease`,
    `selected_epoch`, `checkpoint_metric` and the scalar reference metrics of the model on
    its evaluation source (`loss`, `accuracy`, `f1`, `auc`).
    """
    rows = []
    for seed, suite in zip(seed_set.seeds, seed_set.suites):
        for run in suite.tier_runs():
            if run.setting.surrogate_kind != MODEL_TABLE_SURROGATE_KIND:
                continue
            metrics = run.metadata.get("reference_metrics") or {}
            training = run.configuration.get("training") or {}
            rows.append(
                {
                    MODEL_SEED: seed,
                    "disease": run.setting.disease,
                    "selected_epoch": run.metadata.get("selected_epochs"),
                    "checkpoint_metric": training.get("checkpoint_metric"),
                    **{
                        name: value
                        for name, value in metrics.items()
                        if isinstance(value, int | float)
                    },
                }
            )
    return pd.DataFrame(rows)


def seed_set_provenance(seed_set: SeedSet, n_boot: int, bootstrap_seed: int) -> dict[str, Any]:
    """How the multi-seed set was produced and analysed."""
    invocations = [suite.invocation for suite in seed_set.suites]
    return {
        "suite_directory": str(seed_set.directory),
        "mode": "multi-seed set",
        "protocol": seed_set.plan["settings"].get("protocol"),
        "seed": seed_set.plan["base_seed"],
        "model_seeds": list(seed_set.seeds),
        "oracle_seeds": [seed for seed, _ in seed_set.oracle_suites()],
        "settings": seed_set.plan["settings"],
        # One commit when every suite ran on the same code, which a continued set may not.
        "git_commit": ", ".join(sorted({i.git_commit for i in invocations if i is not None})),
        "benchmark_runs": sum(len(suite.runs) for suite in seed_set.suites),
        "diseases": seed_set.suites[0].diseases,
        "bootstrap": {
            "n_boot": n_boot,
            "seed": bootstrap_seed,
            "levels": "model seeds, then repetitions within each drawn seed",
        },
    }
