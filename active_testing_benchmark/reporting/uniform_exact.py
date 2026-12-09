"""Uniform sampling's exact MSE, as a check on the estimated MSE that every ratio divides by.

Every MSE ratio divides a method's MSE by uniform sampling's MSE at the same budget, and both
are estimated from the benchmark's repetitions. For uniform sampling the MSE also has a
closed form given the losses of a pool. Uniform sampling draws `n` of the `N` images of a pool
without replacement and estimates the pool risk by their mean loss, so its squared error has
the expectation

    (1 - n / N) * S^2 / n,

where `S^2` is the variance of the pool's losses with divisor `N - 1` (Cochran, 1977,
Thm. 2.2). Averaged over the pools of a seed's repetitions, this is the exact MSE of uniform
sampling on those pools, free of the noise of its repetitions.

The thesis keeps the estimated MSE as the denominator of the primary ratio and reports this
exact value as a check only (decided on 9 December 2026, see the Experimental Setup). The
reason is symmetry: at low budgets the active methods' own MSE estimates are as skewed as
uniform's, Kossen's the most, so dividing an estimated numerator by an exact denominator
would favour the method in a typical run. The check reports by how much uniform's estimate
differs from its exact value per band, and every ratio recomputed against the exact value.

Reconstructing the pools
------------------------
A pool depends only on the run's seed and the repetition
(`benchmark.class_stratified_positions` with `benchmark.pool_rng`), and the per-image losses
of `<suite_dir>/per_image_losses_<disease>.csv` hold every image of the evaluation source in
source order. Each pool is drawn again from them, and its mean loss must equal the reference
risk that the benchmark recorded for the repetition, or the check fails.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from active_testing_benchmark.benchmark import class_stratified_positions, pool_rng
from active_testing_benchmark.reporting import loss_distribution, tables
from active_testing_benchmark.reporting.labels import DISEASE_LABELS
from active_testing_benchmark.reporting.statistics import (
    BASELINE,
    BUDGET_BANDS,
    MODEL_SEED,
    merge_surrogate_free_methods,
    repetition_matrix,
    rows_per_seed,
)
from active_testing_benchmark.reporting.suite import RISK_OBJECTIVE, SHARED_GROUP, ExperimentSuite

# The bands of the check: every budget, as in the ratio table, then the bands of ADR 0002.
ALL_BUDGETS = "All budgets"
CHECK_BANDS = {ALL_BUDGETS: (0.0, 1.0), **BUDGET_BANDS}

# The largest difference allowed between a reconstructed pool's mean loss and the reference
# risk the benchmark recorded. Both are means of the same float losses.
REFERENCE_TOLERANCE = 1e-6


def exact_uniform_mse(pool_losses: np.ndarray, n_labels: np.ndarray) -> np.ndarray:
    """Expected squared error of uniform sampling's mean loss for each number of labels.

    `pool_losses` holds the losses of every image of one pool. For `n` labels drawn without
    replacement, the expected squared error of their mean around the pool's mean loss is
    `(1 - n / N) * S^2 / n` (Cochran, 1977, Thm. 2.2), which is zero when `n = N`.
    """
    pool_losses = np.asarray(pool_losses, dtype=float)
    n_labels = np.asarray(n_labels, dtype=float)
    pool_size = len(pool_losses)
    return (1 - n_labels / pool_size) * pool_losses.var(ddof=1) / n_labels


def pool_losses(
    per_image_losses: pd.DataFrame, seed: int, repetition: int, pool_size: int
) -> np.ndarray:
    """Losses of the pool that the benchmark drew in `repetition` (counted from 1) of `seed`.

    `per_image_losses` is the per-image loss file of the evaluation source, in source order.
    The benchmark records repetitions from 1 and draws the pool of repetition `r` with
    `pool_rng(seed, r - 1)`.
    """
    labels = per_image_losses["label"].to_numpy()
    positions = class_stratified_positions(labels, pool_size, pool_rng(seed, repetition - 1))
    return per_image_losses["loss"].to_numpy()[positions]


def exact_uniform_errors(suite: ExperimentSuite) -> pd.DataFrame:
    """Uniform sampling's exact expected squared error per disease, repetition and budget.

    Uses one surrogate-tier run per disease, since every run of a disease shares its pools
    and uniform sampling ignores the surrogate. Returns the columns `disease`, `repetition`,
    `budget` (labels as a share of the pool, as in `suite.estimation_errors`) and
    `exact_squared_error`. Raises a ValueError when a disease has no per-image loss file, or
    when a reconstructed pool's mean loss differs from the recorded reference risk.
    """
    frames = []
    for disease in suite.diseases:
        run = next(run for run in suite.tier_runs() if run.setting.disease == disease)
        path = loss_distribution.per_image_losses_path(suite.directory, disease)
        if not path.exists():
            raise ValueError(
                f"No per-image losses of {disease} at {path}. "
                + loss_distribution.per_image_losses_hint(suite.directory)
            )
        per_image = loss_distribution.read_per_image_losses(path)
        curves = run.read_curves(
            ["n_labels", "method", "protected_attribute", "risk_objective", "repetition"]
            + ["pool_size", "reference_risk"]
        )
        uniform = curves[
            (curves["method"] == BASELINE)
            & (curves["protected_attribute"] == SHARED_GROUP)
            & (curves["risk_objective"] == RISK_OBJECTIVE)
        ]
        seed = int(run.configuration["seed"])
        pool_size = int(uniform["pool_size"].iloc[0])
        n_labels = np.sort(uniform["n_labels"].unique())
        for repetition, reference_risk in (
            uniform.groupby("repetition")["reference_risk"].first().items()
        ):
            losses = pool_losses(per_image, seed, int(repetition), pool_size)
            if abs(losses.mean() - reference_risk) > REFERENCE_TOLERANCE:
                raise ValueError(
                    f"The pool of {disease} repetition {repetition} (seed {seed}) has a mean "
                    f"loss of {losses.mean():.6f}, but the benchmark recorded a reference risk "
                    f"of {reference_risk:.6f}, so the per-image losses do not match the run."
                )
            frames.append(
                pd.DataFrame(
                    {
                        "disease": disease,
                        "repetition": repetition,
                        "budget": n_labels / pool_size,
                        "exact_squared_error": exact_uniform_mse(losses, n_labels),
                    }
                )
            )
    return pd.concat(frames, ignore_index=True)


def has_per_image_losses(suite: ExperimentSuite) -> bool:
    """Whether the suite holds the per-image loss file of every disease."""
    return all(
        loss_distribution.per_image_losses_path(suite.directory, disease).exists()
        for disease in suite.diseases
    )


def _seed_log_mean(values: np.ndarray, seeds: list[np.ndarray]) -> np.ndarray:
    """Mean over model seeds of the log of each seed's mean over its repetitions, per column."""
    return np.mean([np.log(values[rows].mean(axis=0)) for rows in seeds], axis=0)


def exact_denominator_check(
    errors: pd.DataFrame,
    exact: pd.DataFrame,
    bands: dict[str, tuple[float, float]] = CHECK_BANDS,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Every MSE ratio against uniform's estimated and against its exact MSE, per band.

    `errors` is `suite.estimation_errors`, and `exact` is `exact_uniform_errors`, both of one
    suite or stacked over the model seeds of a multi-seed set (with a `MODEL_SEED` column).
    The ratios are computed as in `statistics.band_ratio_summary`: per model seed the MSE is
    the mean over the repetitions that `statistics.repetition_matrix` keeps, the log ratio is
    averaged over the seeds and then over the budgets of a band. The exact ratio replaces
    uniform's MSE of each seed with the mean of its exact squared errors over the same
    repetitions. The two ratios therefore differ by one factor per disease and band, uniform's
    estimated MSE over its exact MSE (geometric mean over the seeds and budgets).

    Returns two tables. `ratios` has one row per disease, surrogate tier, method and band with
    `geo_mean_ratio` (estimated denominator, the primary ratio), `geo_mean_ratio_exact` and
    `side_changes`, which is true when the two lie on different sides of 1. Surrogate-free
    methods appear once, with tier `statistics.NO_SURROGATE_TIER`. `factors` has one row per
    disease and band with `uniform_estimated_over_exact` and its smallest and largest value
    over the model seeds (`seed_min`, `seed_max`).
    """
    ratio_rows, factor_rows = [], []
    for disease, in_disease in errors.groupby("disease"):
        exact_keys = [MODEL_SEED, "repetition"] if MODEL_SEED in exact.columns else ["repetition"]
        exact_matrix = exact[exact["disease"] == disease].pivot_table(
            index=exact_keys, columns="budget", values="exact_squared_error"
        )
        for tier, in_tier in in_disease.groupby("surrogate_tier"):
            matrix = repetition_matrix(in_tier)
            seeds = (
                rows_per_seed(matrix.index)
                if MODEL_SEED in matrix.index.names
                else [np.arange(len(matrix))]
            )
            budgets = matrix[BASELINE].columns.to_numpy()
            exact_values = exact_matrix.reindex(index=matrix.index, columns=budgets)
            if exact_values.isna().any().any():
                raise ValueError(
                    f"The exact uniform errors of {disease} miss repetitions or budgets of the "
                    f"{tier} tier."
                )
            log_uniform = _seed_log_mean(matrix[BASELINE].to_numpy(), seeds)
            log_exact = _seed_log_mean(exact_values.to_numpy(), seeds)
            # Uniform's errors do not depend on the tier, so its factor is taken once.
            if tier == in_disease["surrogate_tier"].min():
                per_seed_factor = [
                    np.log(matrix[BASELINE].to_numpy()[rows].mean(axis=0))
                    - np.log(exact_values.to_numpy()[rows].mean(axis=0))
                    for rows in seeds
                ]
                for band, in_band in _band_masks(budgets, bands).items():
                    seed_factors = np.exp([factor[in_band].mean() for factor in per_seed_factor])
                    factor_rows.append(
                        {
                            "disease": disease,
                            "band": band,
                            "n_seeds": len(seeds),
                            "uniform_estimated_over_exact": float(
                                np.exp((log_uniform - log_exact)[in_band].mean())
                            ),
                            "seed_min": float(seed_factors.min()),
                            "seed_max": float(seed_factors.max()),
                        }
                    )
            for method in matrix.columns.get_level_values("method").unique().drop(BASELINE):
                log_method = _seed_log_mean(matrix[method].to_numpy(), seeds)
                for band, in_band in _band_masks(budgets, bands).items():
                    estimated = float(np.exp((log_method - log_uniform)[in_band].mean()))
                    exact_ratio = float(np.exp((log_method - log_exact)[in_band].mean()))
                    ratio_rows.append(
                        {
                            "disease": disease,
                            "surrogate_tier": tier,
                            "method": method,
                            "band": band,
                            "geo_mean_ratio": estimated,
                            "geo_mean_ratio_exact": exact_ratio,
                            "side_changes": (estimated < 1) != (exact_ratio < 1),
                        }
                    )
    ratios = merge_surrogate_free_methods(
        pd.DataFrame(ratio_rows), keys=["disease", "method", "band"]
    )
    order = {band: position for position, band in enumerate(bands)}
    ratios = ratios.sort_values(
        ["disease", "method", "surrogate_tier", "band"],
        key=lambda column: column.map(order) if column.name == "band" else column,
        ignore_index=True,
    )
    return ratios, pd.DataFrame(factor_rows)


def _band_masks(
    budgets: np.ndarray, bands: dict[str, tuple[float, float]]
) -> dict[str, np.ndarray]:
    """The budgets in (lower, upper] of each band that holds any, after rounding to 6 decimals."""
    rounded = budgets.round(6)
    masks = {
        band: (rounded > lower) & (rounded <= upper) for band, (lower, upper) in bands.items()
    }
    return {band: mask for band, mask in masks.items() if mask.any()}


def uniform_exact_table_latex(factors: pd.DataFrame) -> str:
    """Uniform's estimated over exact MSE per band (rows) and disease (columns).

    Each cell shows the geometric mean over the model seeds and, with more than one seed,
    the range over the seeds in brackets.
    """
    diseases = [disease for disease in DISEASE_LABELS if disease in set(factors["disease"])]
    cells = factors.set_index(["band", "disease"])
    lines = [
        rf"\begin{{tabular}}{{l{'c' * len(diseases)}}}",
        r"\toprule",
        "Budget band & " + " & ".join(DISEASE_LABELS[disease] for disease in diseases) + r" \\",
        r"\midrule",
    ]
    for band in factors["band"].unique():
        entries = []
        for disease in diseases:
            row = cells.loc[(band, disease)]
            entry = f"{row['uniform_estimated_over_exact']:.2f}"
            if row["n_seeds"] > 1:
                entry += f" [{row['seed_min']:.2f}, {row['seed_max']:.2f}]"
            entries.append(entry)
        lines.append(band.replace("%", r"\%") + " & " + " & ".join(entries) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


def write_uniform_exact_check(
    analysis_dir: Path, errors: pd.DataFrame, exact: pd.DataFrame
) -> list[Path]:
    """Write `uniform_exact_table` (.tex and .csv) and `uniform_exact_ratios.csv`."""
    ratios, factors = exact_denominator_check(errors, exact)
    written = tables.write_table(
        analysis_dir, "uniform_exact_table", uniform_exact_table_latex(factors), factors
    )
    ratios.to_csv(analysis_dir / "uniform_exact_ratios.csv", index=False)
    changed = ratios[ratios["side_changes"]]
    for row in changed.itertuples():
        print(
            f"  The {row.disease} {row.surrogate_tier} {row.method} ratio in {row.band} lies on "
            f"the other side of 1 against uniform's exact MSE ({row.geo_mean_ratio:.3f} "
            f"estimated, {row.geo_mean_ratio_exact:.3f} exact)."
        )
    return written + [analysis_dir / "uniform_exact_ratios.csv"]
