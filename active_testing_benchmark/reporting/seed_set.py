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
    SURROGATE_TIERS,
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
    are those of its own suite, from the bootstrap over its repetitions. `p_holm` is adjusted
    within the seed, over the comparisons of that seed alone, as in the report of its own
    suite. Returns the summary columns with `MODEL_SEED` in front.
    """
    frames = [
        statistics.geo_mean_ratio_summary(in_seed.drop(columns=MODEL_SEED), n_boot, seed).assign(
            **{MODEL_SEED: model_seed}
        )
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


@dataclass(frozen=True)
class DiagnosticPanel:
    """One panel of the diagnostics scatter: a method against the diagnostic that predicts it.

    The diagnostic is measured on the tuning split before any label of the evaluation pool
    is acquired, so a relation with the measured MSE ratio means it can tell in advance
    whether the method will help. With `log_x` the diagnostic is itself a ratio and is
    fitted and drawn on a log scale. With `identity_line` it predicts the MSE ratio itself.
    Panels with `shared_axes` are drawn with the same limits on both axes, so that methods
    whose diagnostics lie on one scale can be compared across panels.
    """

    method: str
    diagnostic: str
    axis_label: str
    log_x: bool = False
    identity_line: bool = False
    shared_axes: bool = False


DIAGNOSTIC_PANELS = (
    DiagnosticPanel(
        method="KossenActiveTesting",
        diagnostic="kossen_predicted_variance_ratio",
        axis_label="Predicted variance ratio\n(tuning split)",
        log_x=True,
        identity_line=True,
        shared_axes=True,
    ),
    # PPAT has a predicted variance ratio on the scale of Kossen's (see GLOSSARY.md), so the
    # two panels share their axes. Its proxy correlation stays in the diagnostics table.
    DiagnosticPanel(
        method="PredictionPoweredActiveTesting",
        diagnostic="ppat_predicted_variance_ratio",
        axis_label="Predicted variance ratio\n(tuning split)",
        log_x=True,
        identity_line=True,
        shared_axes=True,
    ),
    DiagnosticPanel(
        method="ActiveSurrogateEstimator",
        diagnostic="ase_relative_bias",
        axis_label="Relative bias of the\nsurrogate risk (tuning split)",
    ),
)
# Points of the grid on which the band of each fitted line is evaluated.
FIT_GRID_POINTS = 50
# A panel with fewer points has no fit and is left out of the scatter.
MIN_FIT_POINTS = 3


def diagnostic_points(
    seed_set: SeedSet,
    per_seed: pd.DataFrame,
    panels: tuple[DiagnosticPanel, ...] = DIAGNOSTIC_PANELS,
) -> pd.DataFrame:
    """The diagnostic and the measured MSE ratio of every model seed, disease and tier.

    `per_seed` is `per_seed_ratio_summary`. One row per panel method, model seed, disease
    and surrogate tier with the columns `method`, `diagnostic` (its name), `MODEL_SEED`,
    `disease`, `surrogate_tier`, `value` (the diagnostic of that seed's own surrogates) and
    the seed's `geo_mean_ratio`, `lo` and `hi`. Rows without the diagnostic are left out.
    """
    diagnostics = statistics.with_predicted_variance_ratios(
        across_seeds(seed_set, surrogate_diagnostics)
    )
    tiers = [
        SURROGATE_TIERS.get((surrogate, proxy))
        for surrogate, proxy in zip(diagnostics["surrogate_kind"], diagnostics["proxy_kind"])
    ]
    diagnostics = diagnostics.assign(surrogate_tier=tiers).dropna(subset=["surrogate_tier"])
    keys = [MODEL_SEED, "disease", "surrogate_tier"]
    frames = []
    for panel in panels:
        ratios = per_seed.loc[
            per_seed["method"] == panel.method, [*keys, "geo_mean_ratio", "lo", "hi"]
        ]
        # A diagnostic that no run recorded gives the panel no points.
        values = diagnostics.reindex(columns=[*keys, panel.diagnostic]).rename(
            columns={panel.diagnostic: "value"}
        )
        merged = ratios.merge(values, on=keys).dropna(subset=["value"])
        frames.append(merged.assign(method=panel.method, diagnostic=panel.diagnostic))
    points = pd.concat(frames, ignore_index=True)
    return points[["method", "diagnostic", *keys, "value", "geo_mean_ratio", "lo", "hi"]]


def _line_and_correlation(x: np.ndarray, y: np.ndarray) -> tuple[float, float, float]:
    """Slope and intercept of the least-squares line of y on x, and their correlation."""
    slope, intercept = np.polyfit(x, y, 1)
    return float(slope), float(intercept), float(np.corrcoef(x, y)[0, 1])


def diagnostic_fits(
    points: pd.DataFrame,
    n_boot: int,
    seed: int,
    panels: tuple[DiagnosticPanel, ...] = DIAGNOSTIC_PANELS,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """A least-squares line of the log MSE ratio on each diagnostic, with bootstrap bands.

    `points` is `diagnostic_points`. Each panel fits one line per disease through the points
    of that disease, the log MSE ratio against the diagnostic (its log for a `log_x` panel).
    The diseases are fitted separately because their MSE ratios lie at different levels, so
    one line through both mostly measures the difference between the diseases. For ASE it
    even reverses the sign of the relation within each disease. The intervals come
    from a bootstrap over model seeds: a replicate draws seeds with replacement and takes
    every point of a drawn seed, since the points of one seed share a model. The repetition
    noise of each point is not resampled. It weakens the correlation that can be measured,
    because part of the spread of the MSE ratios is noise that no diagnostic can predict.

    Returns the fits, one row per panel and disease with `method`, `diagnostic`, `disease`,
    `n_points`, `slope`, `intercept` and `correlation`, each of the last three with `_lo`
    and `_hi`. And the bands, one row per panel, disease and grid point with `method`,
    `disease`, `value` (the diagnostic, within the range of that disease's points), `fit`,
    `lo` and `hi` (MSE ratios). A disease with fewer than `MIN_FIT_POINTS` points in a
    panel has no row in either.
    """
    rng = np.random.default_rng(seed)
    fits, bands = [], []
    panel_of_method = {panel.method: panel for panel in panels}
    in_panels = points[points["method"].isin(list(panel_of_method))]
    for (method, disease), in_panel in in_panels.groupby(["method", "disease"], sort=False):
        panel = panel_of_method[method]
        # A line needs at least three points to have a correlation worth reporting.
        if len(in_panel) < MIN_FIT_POINTS:
            continue
        x = np.log(in_panel["value"].to_numpy()) if panel.log_x else in_panel["value"].to_numpy()
        y = np.log(in_panel["geo_mean_ratio"].to_numpy())
        model_seeds = in_panel[MODEL_SEED].to_numpy()
        rows_of_seed = [np.flatnonzero(model_seeds == s) for s in np.unique(model_seeds)]
        grid = np.linspace(x.min(), x.max(), FIT_GRID_POINTS)
        slope, intercept, correlation = _line_and_correlation(x, y)
        replicates = []
        for _ in range(n_boot):
            drawn = rng.integers(len(rows_of_seed), size=len(rows_of_seed))
            rows = np.concatenate([rows_of_seed[position] for position in drawn])
            replicates.append(_line_and_correlation(x[rows], y[rows]))
        replicates = np.array(replicates)
        intervals = {
            name: statistics.percentile_interval(replicates[:, column])
            for column, name in enumerate(("slope", "intercept", "correlation"))
        }
        fits.append(
            {
                "method": panel.method,
                "diagnostic": panel.diagnostic,
                "disease": disease,
                "n_points": len(in_panel),
                "slope": slope,
                "intercept": intercept,
                "correlation": correlation,
                **{f"{name}_lo": float(lo) for name, (lo, _) in intervals.items()},
                **{f"{name}_hi": float(hi) for name, (_, hi) in intervals.items()},
            }
        )
        lines = replicates[:, [0]] * grid + replicates[:, [1]]
        lo, hi = statistics.percentile_interval(lines)
        bands.append(
            pd.DataFrame(
                {
                    "method": panel.method,
                    "disease": disease,
                    "value": np.exp(grid) if panel.log_x else grid,
                    "fit": np.exp(slope * grid + intercept),
                    "lo": np.exp(lo),
                    "hi": np.exp(hi),
                }
            )
        )
    if not fits:
        return pd.DataFrame(columns=["method", "disease"]), pd.DataFrame()
    return pd.DataFrame(fits), pd.concat(bands, ignore_index=True)
