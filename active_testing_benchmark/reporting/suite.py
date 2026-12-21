"""Discover the benchmark runs of an experiment suite and check that they belong together."""

from dataclasses import dataclass
from functools import cached_property
import json
from pathlib import Path
from typing import Any, Literal
import warnings

import pandas as pd

from active_testing_benchmark.experiments.suite_invocation import INVOCATION_FILENAME

# Subdirectory of the suite directory that receives every output. It is never searched for
# benchmark runs, so re-running the report on a suite never reads its own outputs.
ANALYSIS_DIRNAME = "analysis"
# Configuration fields that every benchmark run of one disease must share.
DESIGN_KEYS = ("seed", "repetitions", "pool_size", "budget", "pool_sampling")
# The real surrogate and proxy kinds of each surrogate tier (see GLOSSARY.md). Oracle
# surrogates and noisy oracles belong to no tier.
SURROGATE_TIERS = {
    ("forest", "imagenet_probe"): "cheap",
    ("resnet_ensemble", "resnet_ensemble"): "expensive",
}
# Surrogate kinds built from the true labels (oracle surrogates, see GLOSSARY.md): the
# noise-free oracle and the two noise sweeps. They serve as positive controls.
ORACLE_SURROGATE_KINDS = ("oracle", "noisy_oracle", "model_noisy_oracle")
# The evaluation source of each benchmark experiment (the run configuration's `experiment`):
# the official validation split under the development protocol and the test split under the
# final one, see `experiments.at_benchmarking`.
POOL_SPLITS = {"AT_dev": "validation", "AT_final": "test"}
# The risk the analysis reports. The benchmark currently records only this objective.
RISK_OBJECTIVE = "unweighted_cross_entropy"
# Stratified methods are run once per protected attribute. The overall analysis keeps the
# stratification on gender. The other methods do not depend on an attribute and appear once,
# with the protected attribute "shared" (`SHARED_GROUP`).
STRATIFICATION_ATTRIBUTE = "gender"
SHARED_GROUP = "shared"
# The method every ratio is taken against, by its name in the curves CSV. It equals
# `statistics.BASELINE`, which this module cannot import without a cycle.
BASELINE_METHOD = "UniformSampleMean"
# The checks that legacy mode cannot make without an invocation.json.
LEGACY_SKIPPED_CHECKS = (
    "the suite is marked completed",
    "every expected setting is present (the settings found are used instead)",
    "every benchmark run shares one recorded seed (seeds only have to agree within a disease)",
)
# How a suite was loaded: "strict" with an invocation.json, "legacy" without one.
SuiteMode = Literal["strict", "legacy"]


class SuiteError(ValueError):
    """The benchmark runs in a directory do not form one comparable experiment suite."""


class LegacySuiteWarning(UserWarning):
    """The suite was loaded in legacy mode, which skips some checks."""


def run_paths(run: Path) -> tuple[Path, Path]:
    """Return the curves CSV and metadata JSON for a run given by either file or their stem."""
    stem = run.with_suffix("") if run.suffix in {".csv", ".json"} else run
    return stem.with_name(stem.name + ".csv"), stem.with_name(stem.name + ".json")


def evaluation_split(configuration: dict[str, Any], metadata_path: Path) -> str:
    """The evaluation source split of a benchmark run, from its `experiment` (`POOL_SPLITS`).

    `metadata_path` is the run's metadata JSON, named in the error. Raises a SuiteError when
    the run records no experiment or one whose evaluation source is unknown.
    """
    experiment = configuration.get("experiment")
    if experiment not in POOL_SPLITS:
        raise SuiteError(
            f"{Path(metadata_path).name} records the experiment {experiment!r}, so its "
            f"evaluation source is unknown. Expected one of {', '.join(POOL_SPLITS)}."
        )
    return POOL_SPLITS[experiment]


def default_diagnostics_path(run_path: Path) -> Path:
    """Where `experiments.pool_diagnostics` saves the diagnostics for a run."""
    curves_path, _ = run_paths(run_path)
    return curves_path.with_name(curves_path.stem + "-diagnostics.json")


@dataclass(frozen=True, order=True)
class Setting:
    """What a benchmark run evaluates: its disease, surrogate kind, proxy kind and noise."""

    disease: str
    surrogate_kind: str
    proxy_kind: str
    oracle_noise: float

    def __str__(self) -> str:
        return (
            f"disease={self.disease} surrogate_kind={self.surrogate_kind} "
            f"proxy_kind={self.proxy_kind} oracle_noise={self.oracle_noise:g}"
        )

    @property
    def surrogate_tier(self) -> str | None:
        """'cheap' or 'expensive' for a real surrogate and proxy, otherwise None."""
        return SURROGATE_TIERS.get((self.surrogate_kind, self.proxy_kind))


@dataclass(frozen=True)
class BenchmarkRun:
    """One benchmark run of a suite: its setting, files and metadata."""

    setting: Setting
    curves_path: Path
    metadata_path: Path
    metadata: dict[str, Any]

    @property
    def configuration(self) -> dict[str, Any]:
        return self.metadata["configuration"]

    @property
    def design(self) -> dict[str, Any]:
        """The configuration fields that must agree between the runs of one disease."""
        return {key: self.configuration.get(key) for key in DESIGN_KEYS}

    def read_curves(self, columns: list[str]) -> pd.DataFrame:
        """Read only the given columns of the curves CSV, which can be large."""
        return pd.read_csv(self.curves_path, usecols=columns)


@dataclass(frozen=True)
class SuiteInvocation:
    """What `thesis-experiments-dev` recorded about a suite in its `invocation.json`.

    See `experiments.suite_invocation` for the writer and the schema.
    """

    seed: int | None
    git_commit: str
    protocol: str
    arguments: dict[str, str]
    extra_flags: tuple[str, ...]
    expected_settings: tuple[Setting, ...]
    completed: bool


def read_invocation(path: Path) -> SuiteInvocation:
    """Parse the `invocation.json` at `path`."""
    data = json.loads(path.read_text())
    return SuiteInvocation(
        seed=data["seed"],
        git_commit=data["git_commit"],
        protocol=data["protocol"],
        arguments=dict(data["arguments"]),
        extra_flags=tuple(data["extra_flags"]),
        expected_settings=tuple(sorted(_setting(s) for s in data["expected_settings"])),
        completed=bool(data["completed"]),
    )


@dataclass(frozen=True)
class ExperimentSuite:
    """The benchmark runs of one experiment suite directory, in setting order.

    `invocation` is the parsed `invocation.json` of a strict suite and None in legacy mode.
    """

    directory: Path
    runs: tuple[BenchmarkRun, ...]
    mode: SuiteMode
    skipped_checks: tuple[str, ...]
    invocation: SuiteInvocation | None = None

    @property
    def analysis_dir(self) -> Path:
        return self.directory / ANALYSIS_DIRNAME

    @cached_property
    def diseases(self) -> list[str]:
        return sorted({run.setting.disease for run in self.runs})

    def tier_runs(self) -> list[BenchmarkRun]:
        """The benchmark runs with a real surrogate tier, in setting order."""
        return [run for run in self.runs if run.setting.surrogate_tier is not None]

    def oracle_runs(self) -> list[BenchmarkRun]:
        """The benchmark runs with an oracle surrogate, noisy or not, in setting order."""
        return [run for run in self.runs if run.setting.surrogate_kind in ORACLE_SURROGATE_KINDS]


def _setting(configuration: dict[str, Any]) -> Setting:
    return Setting(
        disease=configuration["disease"],
        surrogate_kind=configuration["surrogate_kind"],
        proxy_kind=configuration["proxy_kind"],
        # Older runs may store no noise, which means a noise-free oracle.
        oracle_noise=float(configuration.get("oracle_noise") or 0.0),
    )


def discover_benchmark_runs(directory: Path) -> list[BenchmarkRun]:
    """Find every benchmark run directly in `directory`, in setting order.

    A benchmark run is a metadata JSON with a curves CSV of the same stem. Subdirectories
    (including the analysis directory), the suite's `invocation.json`, pool-diagnostics
    files and JSON files without a CSV are not benchmark runs.
    """
    runs = []
    for metadata_path in sorted(directory.glob("*.json")):
        if metadata_path.name == INVOCATION_FILENAME or metadata_path.stem.endswith(
            "-diagnostics"
        ):
            continue
        curves_path, _ = run_paths(metadata_path)
        if not curves_path.exists():
            continue
        metadata = json.loads(metadata_path.read_text())
        setting = _setting(metadata["configuration"])
        runs.append(BenchmarkRun(setting, curves_path, metadata_path, metadata))
    return sorted(runs, key=lambda run: run.setting)


def check_unique_settings(runs: list[BenchmarkRun]) -> None:
    """Fail when two benchmark runs share a setting, naming the setting and both files."""
    seen: dict[Setting, BenchmarkRun] = {}
    for run in runs:
        if run.setting in seen:
            raise SuiteError(
                f"Duplicate setting {run.setting}: {seen[run.setting].metadata_path.name} and "
                f"{run.metadata_path.name}. One directory must hold one experiment suite."
            )
        seen[run.setting] = run


def check_design_per_disease(runs: list[BenchmarkRun]) -> None:
    """Fail when a benchmark run's design differs from the first run of its disease."""
    reference: dict[str, BenchmarkRun] = {}
    for run in runs:
        first = reference.setdefault(run.setting.disease, run)
        differing = [key for key in DESIGN_KEYS if run.design[key] != first.design[key]]
        if differing:
            details = ", ".join(
                f"{key}={run.design[key]!r} vs {first.design[key]!r}" for key in differing
            )
            raise SuiteError(
                f"Design mismatch in disease {run.setting.disease}: {run.metadata_path.name} "
                f"({run.setting}) differs from {first.metadata_path.name} in {details}."
            )


def check_completed(directory: Path, invocation: SuiteInvocation) -> None:
    """Fail when the suite's last benchmark run never succeeded, for example after a crash."""
    if not invocation.completed:
        raise SuiteError(
            f"Experiment suite {directory} is not marked completed in {INVOCATION_FILENAME}: "
            "thesis-experiments-dev did not finish its last benchmark run."
        )


def check_expected_settings(runs: list[BenchmarkRun], invocation: SuiteInvocation) -> None:
    """Fail when an expected setting from `invocation.json` has no benchmark run, naming it."""
    found = {run.setting for run in runs}
    missing = [setting for setting in invocation.expected_settings if setting not in found]
    if missing:
        names = ", ".join(str(setting) for setting in missing)
        raise SuiteError(f"Missing expected setting {names}.")


def check_shared_seed(runs: list[BenchmarkRun], invocation: SuiteInvocation) -> None:
    """Fail when a benchmark run's seed differs from the seed recorded for the whole suite.

    Every disease of a strict suite uses one seed. When `invocation.json` records no seed
    (None), the runs must still share one, so the first run's seed is the reference.
    """
    # `invocation.json` records no seed when `thesis-experiments-dev` reused a trained model
    # without `--seed`: the recipe then draws no seed and each run takes the training seed of
    # its disease's reused checkpoint. A strict suite still shares one seed, so the first run
    # stands in for the missing record, and checkpoints of the two diseases that were trained
    # with different seeds fail here.
    expected = invocation.seed if invocation.seed is not None else runs[0].configuration["seed"]
    source = INVOCATION_FILENAME if invocation.seed is not None else runs[0].metadata_path.name
    for run in runs:
        seed = run.configuration.get("seed")
        if seed != expected:
            raise SuiteError(
                f"Seed mismatch: {run.metadata_path.name} ({run.setting}) has seed={seed!r} "
                f"but {source} has seed={expected!r}. Every benchmark run of a strict suite "
                "shares one seed."
            )


def load_suite(directory: Path) -> ExperimentSuite:
    """Load and check the experiment suite in `directory`.

    Strict mode is used when the directory holds an `invocation.json`, legacy mode otherwise.
    """
    directory = Path(directory)
    if not directory.is_dir():
        raise SuiteError(f"Experiment suite directory {directory} does not exist.")
    runs = discover_benchmark_runs(directory)
    if not runs:
        raise SuiteError(f"No benchmark runs (metadata JSON with a curves CSV) in {directory}.")
    check_unique_settings(runs)
    invocation_path = directory / INVOCATION_FILENAME
    if invocation_path.exists():
        invocation = read_invocation(invocation_path)
        check_completed(directory, invocation)
        check_expected_settings(runs, invocation)
        # Before the per-disease design check, so a seed that differs is reported as such.
        check_shared_seed(runs, invocation)
        check_design_per_disease(runs)
        return ExperimentSuite(directory, tuple(runs), "strict", (), invocation)
    check_design_per_disease(runs)
    warnings.warn(
        f"Legacy mode for {directory}: invocation.json is not checked, so these checks were "
        f"skipped: {', '.join(LEGACY_SKIPPED_CHECKS)}. Protocol and provenance are unknown.",
        LegacySuiteWarning,
        stacklevel=2,
    )
    return ExperimentSuite(directory, tuple(runs), "legacy", LEGACY_SKIPPED_CHECKS)


def _squared_errors(
    run: BenchmarkRun, protected_attributes: tuple[str, ...], labels: dict[str, Any]
) -> pd.DataFrame:
    """Squared overall estimation errors of one benchmark run, one row per curves row kept.

    Keeps the rows of the reported `RISK_OBJECTIVE` whose `protected_attribute` is one of
    `protected_attributes`. The budget is the number of labels as a share of the pool, and
    the error is measured against the exact risk of the pool that the repetition evaluated.
    The constant `labels` columns (for example the disease) come first.
    """
    curves = run.read_curves(
        [
            "n_labels",
            "risk",
            "method",
            "protected_attribute",
            "risk_objective",
            "repetition",
            "pool_size",
            "reference_risk",
        ]
    )
    curves = curves[
        (curves["risk_objective"] == RISK_OBJECTIVE)
        & curves["protected_attribute"].isin(protected_attributes)
    ]
    return pd.DataFrame(
        {
            **labels,
            "repetition": curves["repetition"],
            "budget": curves["n_labels"] / curves["pool_size"],
            "method": curves["method"],
            "squared_error": (curves["risk"] - curves["reference_risk"]) ** 2,
        }
    )


def estimation_errors(suite: ExperimentSuite) -> pd.DataFrame:
    """Squared overall estimation errors of every surrogate-tier benchmark run.

    One row per disease, surrogate tier, repetition, budget and method, in the format that
    `statistics` expects (see `_squared_errors` for the budget and the error). Stratified
    methods keep their stratification on `STRATIFICATION_ATTRIBUTE`.
    """
    frames = [
        _squared_errors(
            run,
            (SHARED_GROUP, STRATIFICATION_ATTRIBUTE),
            {"disease": run.setting.disease, "surrogate_tier": run.setting.surrogate_tier},
        )
        for run in suite.tier_runs()
    ]
    if not frames:
        raise SuiteError(f"No benchmark run with a surrogate tier in {suite.directory}.")
    return pd.concat(frames, ignore_index=True)


def pool_sizes(suite: ExperimentSuite) -> dict[str, int]:
    """The evaluation pool size of each disease, as its benchmark runs record it.

    Every run of a disease has the same pool size (`DESIGN_KEYS`), and so has every suite of a
    multi-seed set (`seed_set.SET_DESIGN_KEYS`).
    """
    return {run.setting.disease: int(run.configuration["pool_size"]) for run in suite.tier_runs()}


def surrogate_quality_errors(suite: ExperimentSuite) -> pd.DataFrame:
    """Squared overall estimation errors of every surrogate-tier and oracle benchmark run.

    Like `estimation_errors`, but each row also names its benchmark run's setting (columns
    `surrogate_kind`, `proxy_kind` and `oracle_noise`), so the oracle sweeps can be told
    apart. Only the `SHARED_GROUP` rows are kept, which leaves out the stratified methods:
    they use no surrogate, so surrogate quality cannot explain them.
    """
    frames = [
        _squared_errors(
            run,
            (SHARED_GROUP,),
            {
                "disease": run.setting.disease,
                "surrogate_kind": run.setting.surrogate_kind,
                "proxy_kind": run.setting.proxy_kind,
                "oracle_noise": run.setting.oracle_noise,
                "surrogate_tier": run.setting.surrogate_tier,
            },
        )
        for run in suite.tier_runs() + suite.oracle_runs()
    ]
    if not frames:
        raise SuiteError(f"No benchmark run with a surrogate tier or oracle in {suite.directory}.")
    return pd.concat(frames, ignore_index=True)


# The diagnostics that `experiments.tuning_diagnostics` recomputed on the tuning split after
# the suite ran, next to its runs, and the columns that identify a benchmark run in it.
TUNING_DIAGNOSTICS_FILENAME = "tuning_diagnostics.csv"
SETTING_COLUMNS = ["disease", "surrogate_kind", "proxy_kind", "oracle_noise"]


def tuning_diagnostics_path(suite_dir: Path) -> Path:
    """Where the recomputed tuning-split diagnostics live in the suite `suite_dir`."""
    return Path(suite_dir) / TUNING_DIAGNOSTICS_FILENAME


def tuning_outputs_path(suite_dir: Path, disease: str) -> Path:
    """Where the per-image tuning outputs of `disease` live in the suite `suite_dir`."""
    return Path(suite_dir) / f"tuning_outputs_{disease}.csv"


def recomputed_diagnostics(suite_dir: Path) -> pd.DataFrame:
    """The recomputed diagnostics of a suite, one row per run and one column per diagnostic.

    Reads `tuning_diagnostics_path`, which holds one row per run and diagnostic with the
    value `recomputed` on the tuning split (see `experiments.tuning_diagnostics`). Empty,
    with only the `SETTING_COLUMNS`, when the suite has no such file.
    """
    path = tuning_diagnostics_path(suite_dir)
    if not path.exists():
        return pd.DataFrame(columns=SETTING_COLUMNS)
    long = pd.read_csv(path, float_precision="round_trip")
    wide = long.pivot(index=SETTING_COLUMNS, columns="diagnostic", values="recomputed")
    return wide.rename_axis(columns=None).reset_index()


def surrogate_diagnostics(suite: ExperimentSuite) -> pd.DataFrame:
    """The surrogate diagnostics of every benchmark run, one row per run.

    The columns are the setting (`SETTING_COLUMNS`) and every diagnostic recorded under
    `surrogate_diagnostics` in the run's metadata. A diagnostic that a run did not record is
    missing (NaN).

    A diagnostic that was added to the benchmark after the suite ran is not in the metadata.
    When the suite holds recomputed diagnostics (`recomputed_diagnostics`), every value a
    run did not record is taken from there. A recorded value is never replaced: the
    experiment that writes the file has already checked that it reproduces each of them.
    """
    recorded = pd.DataFrame(
        [
            {
                "disease": run.setting.disease,
                "surrogate_kind": run.setting.surrogate_kind,
                "proxy_kind": run.setting.proxy_kind,
                "oracle_noise": run.setting.oracle_noise,
                **(run.metadata.get("surrogate_diagnostics") or {}),
            }
            for run in suite.runs
        ]
    )
    recomputed = recomputed_diagnostics(suite.directory)
    if recomputed.empty:
        return recorded
    added = recorded[SETTING_COLUMNS].merge(recomputed, on=SETTING_COLUMNS, how="left")
    added.index = recorded.index
    # `combine_first` keeps every recorded value and fills only what the run did not record.
    filled = recorded.combine_first(added)
    new_columns = [column for column in added.columns if column not in recorded.columns]
    return filled[[*recorded.columns, *new_columns]]


def subgroup_curves(suite: ExperimentSuite, attributes: tuple[str, ...]) -> pd.DataFrame:
    """Overall and subgroup risks of every surrogate-tier benchmark run, for `attributes`.

    One row per disease, surrogate tier, repetition, budget and method of the `SHARED_GROUP`
    rows (stratified methods are left out, since their strata change with the attribute). Besides
    `risk`, `reference_risk` and `pool_size`, each reporting group `<attribute>=<value>` of
    `attributes` keeps its `risk <group>`, `reference_risk <group>`, `n_labels_<group>` and
    `pool_n_<group>` columns, in the order of the curves CSV. Only these columns are read, since
    the CSV is large.
    """
    frames = []
    for run in suite.tier_runs():
        header = pd.read_csv(run.curves_path, nrows=0).columns
        group_columns = [
            column
            for column in header
            for prefix in ("risk ", "reference_risk ", "n_labels_", "pool_n_")
            if column.startswith(prefix)
            and column.removeprefix(prefix).split("=")[0] in attributes
        ]
        curves = run.read_curves(
            [
                "n_labels",
                "method",
                "protected_attribute",
                "risk_objective",
                "repetition",
                "pool_size",
                "risk",
                "reference_risk",
                *group_columns,
            ]
        )
        curves = curves[
            (curves["risk_objective"] == RISK_OBJECTIVE)
            & (curves["protected_attribute"] == SHARED_GROUP)
        ]
        frames.append(
            curves.drop(columns=["protected_attribute", "risk_objective"]).assign(
                disease=run.setting.disease, surrogate_tier=run.setting.surrogate_tier
            )
        )
    if not frames:
        raise SuiteError(f"No benchmark run with a surrogate tier in {suite.directory}.")
    return pd.concat(frames, ignore_index=True)


def stratified_subgroup_curves(
    suite: ExperimentSuite, attributes: tuple[str, ...], methods: tuple[str, ...], tier: str
) -> pd.DataFrame:
    """Overall and subgroup risks of the stratified `methods` and of uniform sampling.

    The format is that of `subgroup_curves`, so `statistics.subgroup_ratio_summary` can
    compare a stratified method with uniform sampling. A stratified method is run once per
    protected attribute. The risks of the reporting groups of an attribute are taken from
    the run stratified by that attribute, and the overall risk from the run stratified by
    `STRATIFICATION_ATTRIBUTE`, as in `estimation_errors`. Uniform sampling does not depend
    on an attribute and comes from its `SHARED_GROUP` rows.

    The stratified methods and uniform sampling use no surrogate, and the benchmark runs of
    one disease share their seed, so these rows are the same in every surrogate-tier run.
    They are read from the first tier run of each disease, and `surrogate_tier` is `tier`.
    """
    if STRATIFICATION_ATTRIBUTE not in attributes:
        raise SuiteError(
            f"The overall risk is stratified by {STRATIFICATION_ATTRIBUTE}, which is not "
            f"among the attributes {attributes}."
        )
    keys = ["n_labels", "method", "repetition"]
    prefixes = ("risk ", "reference_risk ", "n_labels_", "pool_n_")
    frames = []
    diseases_read = set()
    for run in suite.tier_runs():
        if run.setting.disease in diseases_read:
            continue
        diseases_read.add(run.setting.disease)
        header = pd.read_csv(run.curves_path, nrows=0).columns
        columns_of = {
            attribute: [
                column
                for column in header
                for prefix in prefixes
                if column.startswith(prefix)
                and column.removeprefix(prefix).split("=")[0] == attribute
            ]
            for attribute in attributes
        }
        overall_columns = ["pool_size", "risk", "reference_risk"]
        curves = run.read_curves(
            [
                *keys,
                "protected_attribute",
                "risk_objective",
                *overall_columns,
                *[column for columns in columns_of.values() for column in columns],
            ]
        )
        curves = curves[curves["risk_objective"] == RISK_OBJECTIVE]
        baseline = curves[curves["protected_attribute"] == SHARED_GROUP]
        baseline = baseline[baseline["method"] == BASELINE_METHOD]
        stratified = curves[curves["method"].isin(methods)]
        # One row per method, repetition and budget: the overall columns of the run
        # stratified by `STRATIFICATION_ATTRIBUTE`, then the group columns of each attribute
        # from the run stratified by it.
        merged = stratified.loc[
            stratified["protected_attribute"] == STRATIFICATION_ATTRIBUTE,
            [*keys, *overall_columns],
        ]
        for attribute, columns in columns_of.items():
            of_attribute = stratified.loc[
                stratified["protected_attribute"] == attribute, [*keys, *columns]
            ]
            merged = merged.merge(of_attribute, on=keys, validate="one_to_one")
        frames.append(
            pd.concat([baseline[merged.columns], merged], ignore_index=True).assign(
                disease=run.setting.disease, surrogate_tier=tier
            )
        )
    if not frames:
        raise SuiteError(f"No benchmark run with a surrogate tier in {suite.directory}.")
    return pd.concat(frames, ignore_index=True)


def label_allocation_curves(suite: ExperimentSuite, attribute: str) -> pd.DataFrame:
    """Labels per reporting group of `attribute` of every surrogate-tier benchmark run.

    One row per disease, surrogate tier, repetition, budget and method, with the
    `n_labels_<group>` and `pool_n_<group>` columns of each reporting group
    `<attribute>=<value>`. Unlike `subgroup_curves`, the stratified methods are kept, with
    their rows stratified on `attribute` itself, since those are the ones that set how many
    labels each group of `attribute` receives. Their rows stratified on other attributes are
    left out, so every method appears once.
    """
    frames = []
    for run in suite.tier_runs():
        header = pd.read_csv(run.curves_path, nrows=0).columns
        group_columns = [
            column
            for column in header
            for prefix in ("n_labels_", "pool_n_")
            if column.startswith(f"{prefix}{attribute}=")
        ]
        curves = run.read_curves(
            [
                "n_labels",
                "method",
                "protected_attribute",
                "risk_objective",
                "repetition",
                "pool_size",
                *group_columns,
            ]
        )
        curves = curves[
            (curves["risk_objective"] == RISK_OBJECTIVE)
            & curves["protected_attribute"].isin((SHARED_GROUP, attribute))
        ]
        frames.append(
            curves.drop(columns=["protected_attribute", "risk_objective"]).assign(
                disease=run.setting.disease, surrogate_tier=run.setting.surrogate_tier
            )
        )
    if not frames:
        raise SuiteError(f"No benchmark run with a surrogate tier in {suite.directory}.")
    return pd.concat(frames, ignore_index=True)
