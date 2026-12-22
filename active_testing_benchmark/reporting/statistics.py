"""Statistics of the thesis analysis: bootstrap intervals, p-values and the Holm adjustment."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

# Bootstrap resamples of every interval and p-value in the analysis.
N_BOOT = 10_000
# Confidence level of every bootstrap interval.
CONFIDENCE_LEVEL = 0.95
# Seed of the bootstrap draws. Each summary seeds a fresh generator per surrogate tier and
# then visits the diseases in sorted order, so changing that order changes the numbers.
BOOTSTRAP_SEED = 0
# Every MSE ratio compares a method with uniform sampling.
BASELINE = "UniformSampleMean"
# Family-wise error rate of the Holm-adjusted comparisons against the baseline.
ALPHA = 0.05

# Methods that do not use a surrogate. Their results do not depend on the surrogate tier.
SURROGATE_FREE_METHODS = ("StratifiedSampleMeanProportional", "StratifiedSampleMeanBalanced")
# Methods that sample or estimate with a surrogate, in table order.
SURROGATE_METHODS = (
    "KossenActiveTesting",
    "PredictionPoweredActiveTesting",
    "ActiveSurrogateEstimator",
)
# Every method of a surrogate-tier benchmark run in table order, uniform sampling first, as
# the method the others are read against.
ALL_METHODS = (BASELINE, *SURROGATE_FREE_METHODS, *SURROGATE_METHODS)
# The surrogate tier recorded for surrogate-free methods once the tiers are merged.
NO_SURROGATE_TIER = "none"


def holm_adjust(p_values: np.ndarray) -> np.ndarray:
    """Holm step-down adjusted p-values, which control the family-wise error rate.

    The smallest p-value is multiplied by the number of tests, the next by one less, and so
    on. A running maximum keeps the adjusted values in the order of the raw ones, and no
    adjusted value exceeds 1 (Holm, 1979).
    """
    p_values = np.asarray(p_values, dtype=float)
    order = np.argsort(p_values)
    scaled = (len(p_values) - np.arange(len(p_values))) * p_values[order]
    adjusted = np.empty_like(p_values)
    adjusted[order] = np.minimum(np.maximum.accumulate(scaled), 1.0)
    return adjusted


# Column that names the model seed of a repetition in the analysis of a multi-seed set
# (`reporting.seed_set`). Each model seed has its own trained model under test and
# surrogates. A table without this column describes one experiment suite, so one model.
MODEL_SEED = "model_seed"


def repetition_index(table: pd.DataFrame) -> list[str]:
    """The columns that identify one repetition: its number, and its model seed when given."""
    return [MODEL_SEED, "repetition"] if MODEL_SEED in table.columns else ["repetition"]


def repetition_matrix(errors: pd.DataFrame) -> pd.DataFrame:
    """Squared errors of one disease and tier as repetitions by (method, budget).

    Only repetitions with a value for every method and budget are kept, so every bootstrap
    replicate compares the methods on the same repetitions. With a `MODEL_SEED` column the
    rows are indexed by model seed and repetition.
    """
    return errors.pivot_table(
        index=repetition_index(errors), columns=["method", "budget"], values="squared_error"
    ).dropna()


@dataclass(frozen=True)
class SeedBootstrap:
    """The draws of a two-level bootstrap: over model seeds, then over their repetitions.

    A replicate first draws as many model seeds as there are, with replacement. Each drawn
    seed then draws its own repetitions with replacement (multinomial weights). The
    replicates therefore vary both with the trained model and with the repetitions of the
    benchmark, so an interval from them covers the variation between models that the same
    training procedure produces (Davison and Hinkley, 1997, Sec. 3.8).

    `drawn_seeds[k]` holds, for every replicate, the position of the seed drawn in draw `k`.
    `weights[k][s]` holds the repetition weights of the replicates whose draw `k` is seed
    `s`, in replicate order, one row per such replicate.
    """

    drawn_seeds: tuple[np.ndarray, ...]
    weights: tuple[tuple[np.ndarray, ...], ...]


def draw_seed_bootstrap(
    repetitions_per_seed: list[int], rng: np.random.Generator, n_boot: int
) -> SeedBootstrap:
    """Draw `n_boot` two-level bootstrap replicates for seeds with the given repetitions."""
    n_seeds = len(repetitions_per_seed)
    drawn_seeds, weights = [], []
    for _ in range(n_seeds):
        drawn = rng.integers(n_seeds, size=n_boot)
        drawn_seeds.append(drawn)
        weights.append(
            tuple(
                rng.multinomial(
                    n_reps, np.full(n_reps, 1 / n_reps), size=int(np.sum(drawn == position))
                )
                / n_reps
                for position, n_reps in enumerate(repetitions_per_seed)
            )
        )
    return SeedBootstrap(tuple(drawn_seeds), tuple(weights))


def seed_log_means(
    values: list[np.ndarray], counted: list[np.ndarray] | None = None
) -> np.ndarray:
    """Mean over model seeds of the log of each seed's mean over repetitions, per column.

    `values` holds one array per model seed, repetitions by columns. For squared errors this
    is the mean over seeds of the log MSE, and the difference of two methods is then the log
    of the geometric mean of the per-seed MSE ratios, in which every model counts equally.
    With `counted` (same shapes, boolean), each seed's mean is taken over its counted
    repetitions only.
    """
    if counted is None:
        return np.mean([np.log(seed_values.mean(axis=0)) for seed_values in values], axis=0)
    return np.mean(
        [
            np.log(np.where(seed_counted, seed_values, 0.0).sum(axis=0) / seed_counted.sum(axis=0))
            for seed_values, seed_counted in zip(values, counted)
        ],
        axis=0,
    )


def seed_bootstrap_log_means(
    draws: SeedBootstrap, values: list[np.ndarray], counted: list[np.ndarray] | None = None
) -> np.ndarray:
    """`seed_log_means` in every replicate of `draws`, replicates by columns."""
    n_boot, n_columns = len(draws.drawn_seeds[0]), values[0].shape[1]
    total = np.zeros((n_boot, n_columns))
    for drawn, draw_weights in zip(draws.drawn_seeds, draws.weights):
        for position, seed_weights in enumerate(draw_weights):
            replicates = np.flatnonzero(drawn == position)
            if counted is None:
                means = seed_weights @ values[position]
            else:
                # A repetition that does not count may hold no estimate (NaN), so it is
                # zeroed instead of multiplied by a zero weight.
                kept = counted[position]
                means = (seed_weights @ np.where(kept, values[position], 0.0)) / (
                    seed_weights @ kept.astype(float)
                )
            total[replicates] += np.log(means)
    return total / len(draws.drawn_seeds)


def rows_per_seed(index: pd.MultiIndex) -> list[np.ndarray]:
    """Row positions of each model seed in an index with a `MODEL_SEED` level, seeds sorted."""
    seeds = index.get_level_values(MODEL_SEED).to_numpy()
    return [np.flatnonzero(seeds == seed) for seed in np.unique(seeds)]


def bootstrap_log_mse(
    matrix: pd.DataFrame, rng: np.random.Generator, n_boot: int
) -> tuple[pd.Series, pd.DataFrame]:
    """Log MSE per (method, budget), estimated and in each bootstrap replicate.

    A replicate draws multinomial weights over the repetitions, which is the same as
    resampling whole repetitions with replacement. Returns the estimate (one value per
    column of `matrix`) and the replicates (`n_boot` rows with the same columns).

    When `matrix` is indexed by model seed and repetition (a multi-seed set), the estimate
    is the mean over the seeds of each seed's log MSE (`seed_log_means`) and the replicates
    come from the two-level bootstrap of `SeedBootstrap`. Every summary built on this
    function then reports the geometric mean of the per-seed MSE ratios, with intervals and
    p-values that include the variation between models.
    """
    if MODEL_SEED in matrix.index.names:
        values = [matrix.to_numpy()[rows] for rows in rows_per_seed(matrix.index)]
        draws = draw_seed_bootstrap([len(seed_values) for seed_values in values], rng, n_boot)
        estimate = pd.Series(seed_log_means(values), index=matrix.columns)
        replicates = pd.DataFrame(seed_bootstrap_log_means(draws, values), columns=matrix.columns)
        return estimate, replicates
    n_reps = len(matrix)
    weights = rng.multinomial(n_reps, np.full(n_reps, 1 / n_reps), size=n_boot) / n_reps
    estimate = np.log(matrix.mean())
    replicates = pd.DataFrame(np.log(weights @ matrix.to_numpy()), columns=matrix.columns)
    return estimate, replicates


def percentile_interval(
    replicates: np.ndarray, confidence_level: float = CONFIDENCE_LEVEL
) -> tuple[np.ndarray, np.ndarray]:
    """Percentile bootstrap interval of a statistic from its replicates (the first axis).

    For one statistic (1-D `replicates`) the bounds are scalars. For a curve (one column per
    budget) they hold one bound per column, which is the pointwise interval.
    """
    lo, hi = np.quantile(
        replicates, [(1 - confidence_level) / 2, (1 + confidence_level) / 2], axis=0
    )
    return lo, hi


def bootstrap_p_value(log_ratio_replicates: np.ndarray, n_boot: int) -> float:
    """Two-sided bootstrap p-value for a log ratio of 0 (a ratio of 1).

    Twice the smaller share of replicates on either side of 0. This inverts the percentile
    interval: p < 0.05 exactly when the 95% interval excludes a ratio of 1. With `n_boot`
    replicates it cannot be resolved below 1 / n_boot, which is the floor.
    """
    smaller_tail = min(np.mean(log_ratio_replicates <= 0), np.mean(log_ratio_replicates >= 0))
    return float(min(max(2 * smaller_tail, 1 / n_boot), 1.0))


def merge_surrogate_free_methods(summary: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    """Keep each surrogate-free method once, with tier `NO_SURROGATE_TIER`.

    Surrogate-free methods run in the benchmark run of every surrogate tier with the same
    seeds, so their results must agree across tiers. `keys` are the columns besides the tier
    that identify one comparison, for example disease and method. Raises a ValueError naming
    the method when the tiers disagree, since the benchmark runs are then not comparable.
    """
    surrogate_free = summary[summary["method"].isin(SURROGATE_FREE_METHODS)]
    spread = surrogate_free.groupby(keys)["geo_mean_ratio"].agg(np.ptp)
    differing = spread[~np.isclose(spread, 0)]
    if not differing.empty:
        raise ValueError(
            "Surrogate-free methods differ between the surrogate tiers, so the benchmark runs "
            f"are not comparable: {', '.join(map(str, differing.index))}"
        )
    surrogate_free = surrogate_free.drop_duplicates(keys).assign(surrogate_tier=NO_SURROGATE_TIER)
    return pd.concat(
        [surrogate_free, summary[~summary["method"].isin(SURROGATE_FREE_METHODS)]],
        ignore_index=True,
    )


def geo_mean_ratio_summary(
    errors: pd.DataFrame, n_boot: int = N_BOOT, seed: int = BOOTSTRAP_SEED
) -> pd.DataFrame:
    """Geometric-mean MSE ratio against `BASELINE` per disease, surrogate tier and method.

    The MSE ratio of a method is its MSE divided by the baseline's at the same budget, and the
    summary is the geometric mean of that ratio over every budget (the mean of the log
    ratios). A ratio below 1 means the method beats uniform sampling. The interval is the
    percentile interval of the bootstrap over whole repetitions, and `p` is the bootstrap
    p-value of `bootstrap_p_value`.

    Surrogate-free methods are kept once with tier `NO_SURROGATE_TIER`, and `p_holm` adjusts
    `p` over all remaining comparisons. Returns one row per comparison with the columns
    `disease`, `surrogate_tier`, `method`, `n_reps`, `geo_mean_ratio`, `lo`, `hi`, `p` and
    `p_holm`.
    """
    rows = []
    for tier, in_tier in errors.groupby("surrogate_tier"):
        rng = np.random.default_rng(seed)
        for disease, in_disease in in_tier.groupby("disease"):
            matrix = repetition_matrix(in_disease)
            log_mse, log_mse_replicates = bootstrap_log_mse(matrix, rng, n_boot)
            methods = matrix.columns.get_level_values("method").unique().drop(BASELINE)
            for method in methods:
                # Mean over budgets of the log ratio = log of the geometric-mean ratio.
                estimate = (log_mse[method] - log_mse[BASELINE]).mean()
                replicates = (log_mse_replicates[method] - log_mse_replicates[BASELINE]).mean(
                    axis=1
                )
                lo, hi = percentile_interval(replicates)
                rows.append(
                    {
                        "disease": disease,
                        "surrogate_tier": tier,
                        "method": method,
                        "n_reps": len(matrix),
                        "geo_mean_ratio": float(np.exp(estimate)),
                        "lo": float(np.exp(lo)),
                        "hi": float(np.exp(hi)),
                        "p": bootstrap_p_value(replicates.to_numpy(), n_boot),
                    }
                )
    summary = merge_surrogate_free_methods(pd.DataFrame(rows), keys=["disease", "method"])
    summary["p_holm"] = holm_adjust(summary["p"].to_numpy())
    return summary.sort_values(["disease", "method", "surrogate_tier"], ignore_index=True)


# Budget bands, as (lower, upper] labelled share of the pool, for the ratio within a band.
# The geometric mean over every budget hides a method that is worse than uniform with few
# labels and better with many. These bands were chosen on the development suite and fixed
# under the development protocol before the final suite ran, so they are not tuned to it.
BUDGET_BANDS = {"1-10%": (0.0, 0.10), "11-25%": (0.10, 0.25), "26-50%": (0.25, 0.50)}


def band_ratio_summary(
    errors: pd.DataFrame,
    bands: dict[str, tuple[float, float]] = BUDGET_BANDS,
    n_boot: int = N_BOOT,
    seed: int = BOOTSTRAP_SEED,
) -> pd.DataFrame:
    """Geometric-mean MSE ratio against `BASELINE` within each budget band.

    The computation of `geo_mean_ratio_summary`, with the mean of the log ratio taken over
    the budgets of one band instead of over every budget, so a single band that covers every
    budget reproduces that summary. All bands use the same bootstrap draws. A band holds the
    budgets in (lower, upper], compared after rounding to 6 decimals so that a budget share
    such as 0.1 is not lost to floating-point error. Bands without budgets are left out.

    `p_holm` adjusts over every comparison of every band together. Returns the columns of
    `geo_mean_ratio_summary` plus `band` (ordered as in `bands`) and `n_budgets`.
    """
    rows = []
    for tier, in_tier in errors.groupby("surrogate_tier"):
        rng = np.random.default_rng(seed)
        for disease, in_disease in in_tier.groupby("disease"):
            matrix = repetition_matrix(in_disease)
            log_mse, log_mse_replicates = bootstrap_log_mse(matrix, rng, n_boot)
            budgets = matrix[BASELINE].columns.to_numpy().round(6)
            methods = matrix.columns.get_level_values("method").unique().drop(BASELINE)
            for method in methods:
                log_ratio = (log_mse[method] - log_mse[BASELINE]).to_numpy()
                log_ratio_replicates = (
                    log_mse_replicates[method] - log_mse_replicates[BASELINE]
                ).to_numpy()
                for band, (lower, upper) in bands.items():
                    in_band = (budgets > lower) & (budgets <= upper)
                    if not in_band.any():
                        continue
                    replicates = log_ratio_replicates[:, in_band].mean(axis=1)
                    lo, hi = percentile_interval(replicates)
                    rows.append(
                        {
                            "disease": disease,
                            "surrogate_tier": tier,
                            "method": method,
                            "band": band,
                            "n_budgets": int(in_band.sum()),
                            "n_reps": len(matrix),
                            "geo_mean_ratio": float(np.exp(log_ratio[in_band].mean())),
                            "lo": float(np.exp(lo)),
                            "hi": float(np.exp(hi)),
                            "p": bootstrap_p_value(replicates, n_boot),
                        }
                    )
    summary = merge_surrogate_free_methods(pd.DataFrame(rows), keys=["disease", "method", "band"])
    summary["p_holm"] = holm_adjust(summary["p"].to_numpy())
    summary["band"] = pd.Categorical(summary["band"], categories=list(bands), ordered=True)
    return summary.sort_values(["disease", "method", "surrogate_tier", "band"], ignore_index=True)


def simultaneous_band(
    estimate: np.ndarray, replicates: np.ndarray, confidence_level: float = CONFIDENCE_LEVEL
) -> tuple[np.ndarray, np.ndarray]:
    """Simultaneous bootstrap band of a curve, on the scale of `estimate`.

    `estimate` holds one value per budget and `replicates` one row per bootstrap replicate.
    Each replicate's deviation is standardised by the bootstrap standard error per budget,
    and the band half-width is the `confidence_level` quantile of the largest standardised
    deviation over the budgets (a max-|t| band). The whole curve then lies inside the band
    in that share of the replicates, so a method beats the baseline at every budget where
    its band lies below a ratio of 1.
    """
    standard_error = replicates.std(axis=0, ddof=1)
    max_deviation = np.max(np.abs(replicates - estimate) / standard_error, axis=1)
    critical_value = np.quantile(max_deviation, confidence_level)
    return estimate - critical_value * standard_error, estimate + critical_value * standard_error


def ratio_curves(
    errors: pd.DataFrame, n_boot: int = N_BOOT, seed: int = BOOTSTRAP_SEED
) -> pd.DataFrame:
    """MSE ratio against `BASELINE` at every budget, with pointwise and simultaneous bands.

    Uses the same bootstrap over whole repetitions and the same draws as
    `geo_mean_ratio_summary` (a fresh generator per surrogate tier, diseases in sorted
    order). `lo` and `hi` are the pointwise percentile interval at each budget, and
    `sim_lo` and `sim_hi` the simultaneous band of `simultaneous_band`, computed on the log
    ratio. Returns one row per disease, surrogate tier, method and budget with the columns
    `disease`, `surrogate_tier`, `method`, `budget`, `mse_ratio`, `lo`, `hi`, `sim_lo` and
    `sim_hi`. Surrogate-free methods appear in every tier.
    """
    frames = []
    for tier, in_tier in errors.groupby("surrogate_tier"):
        rng = np.random.default_rng(seed)
        for disease, in_disease in in_tier.groupby("disease"):
            matrix = repetition_matrix(in_disease)
            log_mse, log_mse_replicates = bootstrap_log_mse(matrix, rng, n_boot)
            methods = matrix.columns.get_level_values("method").unique().drop(BASELINE)
            for method in methods:
                log_ratio = log_mse[method] - log_mse[BASELINE]
                log_ratio_replicates = (
                    log_mse_replicates[method] - log_mse_replicates[BASELINE]
                ).to_numpy()
                lo, hi = percentile_interval(log_ratio_replicates)
                sim_lo, sim_hi = simultaneous_band(log_ratio.to_numpy(), log_ratio_replicates)
                frames.append(
                    pd.DataFrame(
                        {
                            "disease": disease,
                            "surrogate_tier": tier,
                            "method": method,
                            "budget": log_ratio.index,
                            "mse_ratio": np.exp(log_ratio.to_numpy()),
                            "lo": np.exp(lo),
                            "hi": np.exp(hi),
                            "sim_lo": np.exp(sim_lo),
                            "sim_hi": np.exp(sim_hi),
                        }
                    )
                )
    return pd.concat(frames, ignore_index=True)


def uniform_equivalent_labels(
    mse_ratio: np.ndarray, n_labels: np.ndarray, pool_size: np.ndarray
) -> np.ndarray:
    """Labels that uniform sampling needs to reach the MSE of a method.

    Uniform sampling of M labels without replacement from a pool of N images has an MSE
    proportional to 1/M - 1/N (Cochran, 1977, Thm. 2.2, see `uniform_exact`). A method with
    MSE ratio r at M labels therefore has an MSE proportional to r * (1/M - 1/N), which
    uniform sampling reaches with

        M_uniform = 1 / (r * (1/M - 1/N) + 1/N)

    labels. A ratio of one gives M itself. Once the whole pool is labeled (M = N) uniform
    sampling has no error left and the ratio is 0/0, so the answer is N whatever the ratio.
    The result is not rounded to whole labels.
    """
    mse_ratio, n_labels, pool_size = (
        np.asarray(values, dtype=float) for values in (mse_ratio, n_labels, pool_size)
    )
    scaled_mse = np.where(n_labels == pool_size, 0.0, mse_ratio * (1 / n_labels - 1 / pool_size))
    return 1 / (scaled_mse + 1 / pool_size)


# The bound of the MSE ratio behind each column suffix of `label_savings`. Savings fall as the
# ratio grows, so the upper bound of the ratio gives the lower bound of the savings.
SAVINGS_RATIO_COLUMNS = {
    "": "mse_ratio",
    "_lo": "hi",
    "_hi": "lo",
    "_sim_lo": "sim_hi",
    "_sim_hi": "sim_lo",
}


def label_savings(curves: pd.DataFrame, pool_sizes: dict[str, int]) -> pd.DataFrame:
    """Labels that each method saves against uniform sampling at every budget.

    `curves` is the output of `ratio_curves` and `pool_sizes` the evaluation pool size of each
    disease (`suite.pool_sizes`). The savings restate the MSE ratio and are not a new
    estimate: after M labels, uniform sampling would need `uniform_equivalent_labels` to reach
    the method's MSE. `labels_saved` is M_uniform - M, and `share_saved` is
    (M_uniform - M) / M_uniform, the share of uniform sampling's labels that the method does
    without. Negative savings mean that the method needs more labels than uniform sampling.

    Both are monotone in the ratio, so the interval bounds of the ratio convert directly and
    savings above zero mean the same as a ratio below one. Returns the columns of `curves`
    with `n_labels`, `pool_size`, `labels_saved` and `share_saved`, the last two each with
    the suffixes `_lo` and `_hi` (pointwise interval) and `_sim_lo` and `_sim_hi`
    (simultaneous band). As in `ratio_curves`, surrogate-free methods appear in every tier.
    """
    pool_size = curves["disease"].map(pool_sizes)
    n_labels = (curves["budget"] * pool_size).round().astype(int)
    savings = curves.assign(n_labels=n_labels, pool_size=pool_size)
    for suffix, ratio_column in SAVINGS_RATIO_COLUMNS.items():
        uniform_labels = uniform_equivalent_labels(curves[ratio_column], n_labels, pool_size)
        savings[f"labels_saved{suffix}"] = uniform_labels - n_labels
        savings[f"share_saved{suffix}"] = 1 - n_labels / uniform_labels
    return savings


def bootstrap_mse(
    matrix: pd.DataFrame, rng: np.random.Generator, n_boot: int
) -> tuple[pd.Series, pd.DataFrame]:
    """MSE per (method, budget), estimated and in each bootstrap replicate.

    Over a multi-seed set, the MSE is the arithmetic mean of the per-seed MSEs, since it is an
    error and not a ratio. `bootstrap_log_mse` takes the geometric mean instead, which the
    MSE ratios need. Both use the same draws, and for one suite they agree.
    """
    if MODEL_SEED not in matrix.index.names:
        log_mse, log_replicates = bootstrap_log_mse(matrix, rng, n_boot)
        return np.exp(log_mse), np.exp(log_replicates)
    values = [matrix.to_numpy()[rows] for rows in rows_per_seed(matrix.index)]
    draws = draw_seed_bootstrap([len(seed_values) for seed_values in values], rng, n_boot)
    estimate = np.mean([seed_values.mean(axis=0) for seed_values in values], axis=0)
    total = np.zeros((n_boot, matrix.shape[1]))
    for drawn, draw_weights in zip(draws.drawn_seeds, draws.weights):
        for position, seed_weights in enumerate(draw_weights):
            total[drawn == position] += seed_weights @ values[position]
    replicates = pd.DataFrame(total / len(values), columns=matrix.columns)
    return pd.Series(estimate, index=matrix.columns), replicates


# The method whose RMSE is compared with uniform sampling in the ASE crossover.
ASE = "ActiveSurrogateEstimator"


def rmse_curves(
    errors: pd.DataFrame, n_boot: int = N_BOOT, seed: int = BOOTSTRAP_SEED
) -> pd.DataFrame:
    """RMSE of every method at every budget, with a pointwise percentile interval.

    Over a multi-seed set, the RMSE is the root of the arithmetic mean of the per-seed MSEs
    (`bootstrap_mse`). Uses the same bootstrap over whole repetitions and the same draws as
    `geo_mean_ratio_summary` (a fresh generator per surrogate tier, diseases in sorted
    order). The interval is the square root of the percentile interval of the MSE, which is
    the percentile interval of the RMSE because the square root is monotone. Returns one row
    per disease, surrogate tier, method and budget with the columns `disease`,
    `surrogate_tier`, `method`, `budget`, `rmse`, `lo` and `hi`.
    """
    frames = []
    for tier, in_tier in errors.groupby("surrogate_tier"):
        rng = np.random.default_rng(seed)
        for disease, in_disease in in_tier.groupby("disease"):
            matrix = repetition_matrix(in_disease)
            mse, mse_replicates = bootstrap_mse(matrix, rng, n_boot)
            for method in matrix.columns.get_level_values("method").unique():
                lo, hi = percentile_interval(mse_replicates[method].to_numpy())
                frames.append(
                    pd.DataFrame(
                        {
                            "disease": disease,
                            "surrogate_tier": tier,
                            "method": method,
                            "budget": mse[method].index,
                            "rmse": np.sqrt(mse[method].to_numpy()),
                            "lo": np.sqrt(lo),
                            "hi": np.sqrt(hi),
                        }
                    )
                )
    return pd.concat(frames, ignore_index=True)


def ase_crossover(curves: pd.DataFrame) -> pd.DataFrame:
    """First budget from which ASE has a larger RMSE than uniform at every larger budget.

    `curves` is the output of `rmse_curves`. ASE's error barely shrinks with the budget, so
    it beats uniform sampling with few labels and loses once uniform has caught up. The
    crossover is missing (NaN) when ASE is at least as good as uniform at the largest budget.
    Returns one row per disease and surrogate tier with the crossover budget, ASE's RMSE
    there, and the RMSE of ASE and uniform at the smallest and the largest budget.
    """
    rows = []
    for (disease, tier), in_disease_tier in curves.groupby(["disease", "surrogate_tier"]):
        rmse = in_disease_tier.pivot(index="budget", columns="method", values="rmse").sort_index()
        ase_worse = rmse[ASE] > rmse[BASELINE]
        # True at the budgets after the last one where ASE was at least as good as uniform.
        worse_from_here_on = ase_worse[::-1].cummin()[::-1]
        crossover = worse_from_here_on.idxmax() if worse_from_here_on.any() else np.nan
        rows.append(
            {
                "disease": disease,
                "surrogate_tier": tier,
                "crossover_budget": crossover,
                "ase_rmse_at_crossover": rmse[ASE].get(crossover, np.nan),
                "ase_rmse_smallest_budget": rmse[ASE].iloc[0],
                "ase_rmse_largest_budget": rmse[ASE].iloc[-1],
                "uniform_rmse_smallest_budget": rmse[BASELINE].iloc[0],
                "uniform_rmse_largest_budget": rmse[BASELINE].iloc[-1],
            }
        )
    return pd.DataFrame(rows)


def significance_direction(summary: pd.DataFrame, alpha: float = ALPHA) -> pd.Series:
    """'better', 'worse' or '' per comparison, from `p_holm` and the side of a ratio of 1."""
    significant = summary["p_holm"] < alpha
    direction = np.where(summary["geo_mean_ratio"] < 1, "better", "worse")
    return pd.Series(np.where(significant, direction, ""), index=summary.index)


# Surrogate-based sampling methods whose MSE ratio the surrogate-quality table relates to the
# surrogate diagnostics and the `oracle_noise` figure shows. ASE estimates rather than samples
# with its surrogate, so it is left out.
SURROGATE_QUALITY_METHODS = ("KossenActiveTesting", "PredictionPoweredActiveTesting")
# Columns of `suite.surrogate_quality_errors` that identify one benchmark run.
RUN_KEYS = ["disease", "surrogate_kind", "proxy_kind", "oracle_noise"]
# Suffixes of a variance diagnostic as the benchmark records it and as reporting shows it.
VARIANCE_GAIN_SUFFIX = "_variance_gain"
PREDICTED_VARIANCE_RATIO_SUFFIX = "_predicted_variance_ratio"


def with_predicted_variance_ratios(table: pd.DataFrame) -> pd.DataFrame:
    """Replace every `<name>_variance_gain` column by `<name>_predicted_variance_ratio`.

    The benchmark records each variance diagnostic as a variance gain, the variance of one
    uniform draw over that of one draw from the proposal (`active_testing.diagnostics`).
    Reporting shows its inverse, the predicted variance ratio (see GLOSSARY.md), so that it
    reads like the MSE ratio it predicts: below one means better than uniform sampling. The
    columns keep their place and every other column is unchanged.
    """
    renamed = {
        column: column.removesuffix(VARIANCE_GAIN_SUFFIX) + PREDICTED_VARIANCE_RATIO_SUFFIX
        for column in table.columns
        if column.endswith(VARIANCE_GAIN_SUFFIX)
    }
    inverted = table.assign(**{column: 1 / table[column] for column in renamed})
    return inverted.rename(columns=renamed)


# The diagnostic that predicts each method's gain in the oracle settings, and whether it is
# compared on a log scale. The predicted variance ratio is a ratio like the MSE ratio it
# predicts, so both are logged. The proxy correlation of PPAT is already on a linear scale.
ORACLE_DIAGNOSTICS = {
    "KossenActiveTesting": ("kossen_predicted_variance_ratio", True),
    "PredictionPoweredActiveTesting": ("ppat_proxy_correlation", False),
}
# The `disease` value of the row that pools the oracle settings of every disease.
ALL_DISEASES = "all"


def oracle_diagnostic_correlations(quality: pd.DataFrame) -> pd.DataFrame:
    """How well each diagnostic tracks the measured MSE ratio across the oracle settings.

    `quality` is the surrogate-quality table (`surrogate_quality_summary` merged with the
    surrogate diagnostics, variance gains shown as predicted variance ratios). The oracle
    settings are its rows without a surrogate tier: the perfect oracle and the noisy oracles
    at every noise level. For each method in `ORACLE_DIAGNOSTICS`, the Pearson and Spearman
    correlations relate its diagnostic to the logarithm of the measured MSE ratio over these
    settings, per disease and pooled over the diseases (`ALL_DISEASES`). The diagnostic is
    logged first when `ORACLE_DIAGNOSTICS` says so.

    Returns one row per method and disease with `method`, `diagnostic`, `diagnostic_scale`
    (`log` or `linear`), `disease`, `n_settings`, `pearson` and `spearman`. A method without
    its diagnostic column, or with fewer than three oracle settings, has no rows.
    """
    oracle = quality[quality["surrogate_tier"].isna()]
    rows = []
    for method, (diagnostic, logged) in ORACLE_DIAGNOSTICS.items():
        if diagnostic not in oracle.columns:
            continue
        of_method = oracle[oracle["method"] == method].dropna(
            subset=[diagnostic, "geo_mean_ratio"]
        )
        by_disease = [(disease, rows_) for disease, rows_ in of_method.groupby("disease")]
        for disease, settings in [*by_disease, (ALL_DISEASES, of_method)]:
            if len(settings) < 3:
                continue
            value = np.log(settings[diagnostic]) if logged else settings[diagnostic]
            log_ratio = np.log(settings["geo_mean_ratio"])
            rows.append(
                {
                    "method": method,
                    "diagnostic": diagnostic,
                    "diagnostic_scale": "log" if logged else "linear",
                    "disease": disease,
                    "n_settings": len(settings),
                    "pearson": float(value.corr(log_ratio, method="pearson")),
                    "spearman": float(value.corr(log_ratio, method="spearman")),
                }
            )
    return pd.DataFrame(rows)


# The predicted variance ratio of each method that has one. Both are the variance of one draw
# from the method's first proposal over that of one uniform draw, so they share a scale
# (`active_testing.diagnostics.variance_gain` and `ppat_variance_gain`).
PREDICTED_VARIANCE_RATIOS = {
    "KossenActiveTesting": "kossen_predicted_variance_ratio",
    "PredictionPoweredActiveTesting": "ppat_predicted_variance_ratio",
}


def predicted_variance_ratio_accuracy(quality: pd.DataFrame) -> pd.DataFrame:
    """How far a method's measured MSE ratio lies from its predicted variance ratio, per setting.

    `quality` is the surrogate-quality table, as in `oracle_diagnostic_correlations`. The
    predicted variance ratio of a method (`PREDICTED_VARIANCE_RATIOS`) is a direct prediction
    of its MSE ratio, so the two can be compared without a fit. A correlation only says
    whether the prediction orders the settings correctly, while `measured_over_predicted`
    also says whether its level is right. Below one the prediction was too pessimistic, above
    one too optimistic.

    The comparison is made per setting and not per model seed, because most of the spread
    between the seeds of a real setting is repetition noise, which no diagnostic can predict.
    In a multi-seed set both ratios of a setting are geometric means over the model seeds that
    ran it (`seed_set.mean_surrogate_diagnostics`), so their quotient is the geometric mean of
    the per-seed quotients.

    Returns one row per method and setting, oracle and real, by method and then in order of
    the prediction, with `method`, `RUN_KEYS`, `surrogate_tier` (missing for oracle settings),
    `predicted_variance_ratio`, `measured_mse_ratio`, `lo` and `hi` (the interval of the
    measured ratio, when `quality` has it), `measured_over_predicted`,
    `measured_minus_predicted` and `predicted_in_interval` (whether the prediction lies in
    that interval, in which case the repetitions cannot tell it from a correct one). A method
    whose diagnostic the runs did not record has no rows.
    """
    frames = []
    for method, diagnostic in PREDICTED_VARIANCE_RATIOS.items():
        if diagnostic not in quality.columns:
            continue
        settings = quality[quality["method"] == method].dropna(
            subset=[diagnostic, "geo_mean_ratio"]
        )
        interval = settings.reindex(columns=["lo", "hi"])
        accuracy = settings[["method", *RUN_KEYS, "surrogate_tier"]].assign(
            predicted_variance_ratio=settings[diagnostic],
            measured_mse_ratio=settings["geo_mean_ratio"],
            lo=interval["lo"],
            hi=interval["hi"],
            measured_over_predicted=settings["geo_mean_ratio"] / settings[diagnostic],
            measured_minus_predicted=settings["geo_mean_ratio"] - settings[diagnostic],
            predicted_in_interval=(settings[diagnostic] >= interval["lo"])
            & (settings[diagnostic] <= interval["hi"]),
        )
        frames.append(accuracy.sort_values("predicted_variance_ratio"))
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def surrogate_quality_summary(
    errors: pd.DataFrame,
    methods: tuple[str, ...] = SURROGATE_QUALITY_METHODS,
    n_boot: int = N_BOOT,
    seed: int = BOOTSTRAP_SEED,
) -> pd.DataFrame:
    """Geometric-mean MSE ratio against `BASELINE` per benchmark run and method.

    `errors` has the columns of `geo_mean_ratio_summary`'s input plus the setting columns in
    `RUN_KEYS`, as written by `suite.surrogate_quality_errors`. The ratio and its percentile
    interval are computed as in `geo_mean_ratio_summary`, but separately for every benchmark
    run (oracle runs included), with a fresh generator per run. Returns one row per run and
    method with the `RUN_KEYS`, `surrogate_tier` (missing for oracle runs), `method`,
    `n_reps`, `geo_mean_ratio`, `lo` and `hi`. No p-values are reported, since the
    `oracle_noise` figure only shows intervals.
    """
    rows = []
    for keys, in_run in errors.groupby(RUN_KEYS):
        rng = np.random.default_rng(seed)
        matrix = repetition_matrix(in_run)
        log_mse, log_mse_replicates = bootstrap_log_mse(matrix, rng, n_boot)
        for method in methods:
            estimate = (log_mse[method] - log_mse[BASELINE]).mean()
            replicates = (log_mse_replicates[method] - log_mse_replicates[BASELINE]).mean(axis=1)
            lo, hi = percentile_interval(replicates)
            rows.append(
                {
                    **dict(zip(RUN_KEYS, keys)),
                    "surrogate_tier": in_run["surrogate_tier"].iloc[0],
                    "method": method,
                    "n_reps": len(matrix),
                    "geo_mean_ratio": float(np.exp(estimate)),
                    "lo": float(np.exp(lo)),
                    "hi": float(np.exp(hi)),
                }
            )
    return pd.DataFrame(rows)


# Protected attributes whose reporting groups the subgroup analysis compares. Two attributes
# keep the subgroup interval plot readable. Every benchmark run also records four others.
SUBGROUP_ATTRIBUTES = ("gender", "race")
# The subgroup label rule of ADR 0003, fixed before the final runs. A reporting group is
# compared at a budget only when it has more than `SUBGROUP_LABEL_THRESHOLD` acquired labels in
# at least `SUBGROUP_LABEL_COVERAGE` of the repetitions, for both methods and both surrogate
# tiers. With fewer labels a subgroup risk estimate is too noisy for its MSE ratio to say much
# about the method. Seyyed-Kalantari et al. (2021) left out every subgroup with 15 or fewer
# members as too unreliable, and we apply the same count to labelled members, because they are
# what a subgroup estimate rests on. A group that never reaches the threshold is left out of
# the comparison, but keeps a row without estimates, so the figures can show it greyed out. The
# overall-risk row of the subgroup summary follows the same rule.
SUBGROUP_LABEL_THRESHOLD = 15
SUBGROUP_LABEL_COVERAGE = 0.9
# Group names of the overall risk and of the geometric mean over the shown reporting groups.
OVERALL_GROUP = "Overall risk"
ALL_GROUPS = "All shown groups (geo. mean)"
# The surrogate tiers of the subgroup analysis. All of them share one set of bootstrap draws.
SUBGROUP_TIERS = ("cheap", "expensive")


def _subgroup_error_matrix(curves: pd.DataFrame, method: str, group: str | None) -> pd.DataFrame:
    """Estimated minus exact pool risk of one group (or overall), repetitions by labels."""
    suffix = "" if group is None else f" {group}"
    rows = curves[curves["method"] == method]
    error = rows["risk" + suffix] - rows["reference_risk" + suffix]
    return rows.assign(error=error).pivot(
        index=repetition_index(curves), columns="n_labels", values="error"
    )


def _subgroup_label_matrix(curves: pd.DataFrame, method: str, group: str) -> pd.DataFrame:
    """Labels acquired inside one reporting group, repetitions by budget."""
    rows = curves[curves["method"] == method]
    return rows.pivot(
        index=repetition_index(curves), columns="n_labels", values=f"n_labels_{group}"
    )


def _subgroup_pool_matrix(curves: pd.DataFrame, method: str, group: str) -> pd.DataFrame:
    """Members of one reporting group in the pool, repetitions by budget."""
    rows = curves[curves["method"] == method]
    return rows.pivot(index=repetition_index(curves), columns="n_labels", values=f"pool_n_{group}")


def _compared_budgets(
    counted: np.ndarray, seed_rows: list[np.ndarray], label_coverage: float
) -> np.ndarray:
    """The budgets at which a group is compared, one boolean per budget.

    `counted` says for every repetition and budget whether the group counts. A budget is
    compared when the group counts in at least `label_coverage` of the repetitions of every
    model seed in `seed_rows` (one group of rows for a single suite). The smallest share
    decides, so the rule holds for each model.
    """
    return np.min([counted[rows].mean(axis=0) for rows in seed_rows], axis=0) >= label_coverage


def _compared_log_mse(errors: np.ndarray, counted: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Log MSE per budget over the repetitions that count towards the subgroup comparison.

    `errors` and `counted` are repetitions by budgets, and each row of `weights` weighs the
    repetitions (equal weights for the estimate, multinomial ones for a bootstrap replicate).
    """
    squared = np.where(counted, errors**2, 0.0)
    return np.log((weights @ squared) / (weights @ counted))


@dataclass(frozen=True)
class _RepetitionResampling:
    """The bootstrap draws that one disease of the subgroup summary shares.

    `seed_rows` holds the row positions of each model seed in the repetition matrices. One
    suite is a single group with every row, resampled with `weights` (replicates by
    repetitions). A multi-seed set has one group per model seed and uses the two-level
    `draws` instead.
    """

    seed_rows: list[np.ndarray]
    weights: np.ndarray | None
    draws: SeedBootstrap | None

    def _per_seed(self, matrix: np.ndarray) -> list[np.ndarray]:
        return [matrix[rows] for rows in self.seed_rows]

    def log_mse(self, errors: np.ndarray, counted: np.ndarray) -> np.ndarray:
        """Log MSE per budget over the counted repetitions (see `_compared_log_mse`)."""
        if self.draws is None:
            n_reps = len(errors)
            return _compared_log_mse(errors, counted, np.full((1, n_reps), 1 / n_reps))
        return seed_log_means(self._per_seed(errors**2), self._per_seed(counted))

    def log_mse_replicates(self, errors: np.ndarray, counted: np.ndarray) -> np.ndarray:
        """`log_mse` in every bootstrap replicate, replicates by budgets."""
        if self.draws is None:
            return _compared_log_mse(errors, counted, self.weights)
        return seed_bootstrap_log_means(
            self.draws, self._per_seed(errors**2), self._per_seed(counted)
        )


def _draw_repetition_resampling(
    repetitions: pd.Index, rng: np.random.Generator, n_boot: int
) -> _RepetitionResampling:
    """Draw the bootstrap of the repetitions in `repetitions`, two-level with model seeds."""
    n_reps = len(repetitions)
    if MODEL_SEED in repetitions.names:
        seed_rows = rows_per_seed(repetitions)
        draws = draw_seed_bootstrap([len(rows) for rows in seed_rows], rng, n_boot)
        return _RepetitionResampling(seed_rows, None, draws)
    weights = rng.multinomial(n_reps, np.full(n_reps, 1 / n_reps), size=n_boot) / n_reps
    return _RepetitionResampling([np.arange(n_reps)], weights, None)


def is_left_out(summary: pd.DataFrame) -> pd.Series:
    """Whether each row of a `subgroup_ratio_summary` is a group the label rule leaves out.

    Such a group is compared at no budget (`n_budgets` 0) and has no estimates. The
    `ALL_GROUPS` rows have no `n_budgets` and are never left out.
    """
    return summary["n_budgets"] == 0


def subgroup_ratio_summary(
    curves: pd.DataFrame,
    method: str,
    label_threshold: int = SUBGROUP_LABEL_THRESHOLD,
    label_coverage: float = SUBGROUP_LABEL_COVERAGE,
    n_boot: int = N_BOOT,
    seed: int = BOOTSTRAP_SEED,
    tiers: tuple[str, ...] = SUBGROUP_TIERS,
    exclude_fully_labeled: bool = False,
) -> pd.DataFrame:
    """Geometric-mean MSE ratio of `method` against `BASELINE` for each subgroup risk.

    `curves` comes from `suite.subgroup_curves`: the `SHARED_GROUP` rows of both surrogate
    tiers, with `risk <group>`, `reference_risk <group>`, `n_labels_<group>` and
    `pool_n_<group>` columns per reporting group. The overall risk is compared as well.

    A reporting group follows the label rule of ADR 0003. In one repetition and budget it
    counts when it has more than `label_threshold` acquired labels for both methods and both
    tiers. It is compared only at budgets where it counts in at least `label_coverage` of the
    repetitions, and the MSE at such a budget averages over the repetitions where it counts.
    A group compared at no budget is left out: it keeps a row per tier with `n_budgets` 0
    and empty `first_n_labels`, `geo_mean_ratio`, `lo`, `hi`, `p` and `p_holm`, so the
    summary records the exclusion. It is outside the Holm family and the geometric mean over
    the shown groups, so it changes no other row. The overall risk follows the same
    rule, and since its acquired labels are the budget in every repetition, it is compared at
    the budgets of more than `label_threshold` labels.

    One generator is drawn for all diseases, which are visited in sorted order. The bootstrap
    weights of a disease are shared by every group and both tiers, which keeps the
    comparisons paired and gives an interval for the geometric mean over the shown groups
    (group `ALL_GROUPS`).

    `p` is the bootstrap p-value of `bootstrap_p_value`, from the same replicates as the
    interval. `p_holm` adjusts `p` over the subgroup family of this method: every compared
    reporting group row and every `ALL_GROUPS` row, across diseases and tiers (24 tests for two
    diseases, two tiers and five groups that pass the label rule). The overall risk row has
    no `p_holm` here, since `geo_mean_ratio_summary` tests the overall risk in its own family.
    `with_overall_significance` carries that family's `p_holm` into the overall row.

    Returns one row per disease, tier and group with the columns `disease`,
    `surrogate_tier`, `attribute`, `group`, `pool_n` (mean group size in a pool),
    `first_n_labels` and `n_budgets` (the budgets compared), `geo_mean_ratio`, `lo`, `hi`,
    `p` and `p_holm`.

    With a `MODEL_SEED` column (a multi-seed set) the ratio is the geometric mean of the
    per-seed ratios and the replicates come from the two-level bootstrap of `SeedBootstrap`,
    as in `bootstrap_log_mse`. The label rule then holds per model: a group is compared at a
    budget only when it counts in at least `label_coverage` of the repetitions of every
    model seed, so that every model contributes to every compared budget.

    `tiers` names the `surrogate_tier` values of `curves` to summarise. The surrogate
    methods use both tiers. The stratified baselines use no surrogate and pass the single
    tier of `suite.stratified_subgroup_curves`.

    `exclude_fully_labeled` handles a method that can label a whole group, which balanced
    stratified sampling does for the small groups. Once every member of a group is labeled,
    the subgroup estimate equals the reference risk, the squared error is exactly zero and
    the MSE ratio is undefined. With the option set, a repetition counts at a budget only
    while `method` has labeled fewer members of the group than the pool holds, so such
    budgets fall under the same `label_coverage` rule as budgets with too few labels. The
    summary then also has the columns `n_budgets_fully_labeled`, the budgets that pass the
    label rule but are dropped because the group is fully labeled too often, and
    `fully_labeled_from`, the smallest of them (empty when there is none).
    """
    rng = np.random.default_rng(seed)
    rows = []
    for disease, in_disease in curves.groupby("disease"):
        by_tier = {tier: in_disease[in_disease["surrogate_tier"] == tier] for tier in tiers}
        repetitions = _subgroup_error_matrix(by_tier[tiers[0]], BASELINE, None).index
        resampling = _draw_repetition_resampling(repetitions, rng, n_boot)
        seed_rows = resampling.seed_rows
        groups = [
            column.removeprefix("reference_risk ")
            for column in in_disease.columns
            if column.startswith("reference_risk ")
        ]
        group_estimates: dict[str, list[float]] = {tier: [] for tier in tiers}
        group_replicates: dict[str, list[np.ndarray]] = {tier: [] for tier in tiers}
        for group in [None, *groups]:
            pool_n = in_disease["pool_size" if group is None else f"pool_n_{group}"].mean()
            # The columns that name the group, shared by its compared and left-out rows.
            group_columns = {
                "attribute": "" if group is None else group.split("=")[0],
                "group": OVERALL_GROUP if group is None else group,
                "pool_n": float(pool_n),
            }
            errors = {
                (tier, name): _subgroup_error_matrix(by_tier[tier], name, group).to_numpy()
                for tier in tiers
                for name in (method, BASELINE)
            }
            n_labels = _subgroup_error_matrix(by_tier[tiers[0]], BASELINE, group).columns
            # Budgets that pass the label rule but are dropped because the group is fully
            # labeled too often. Only filled with `exclude_fully_labeled`.
            fully_labeled = np.zeros(len(n_labels), dtype=bool)
            if group is None:
                # The overall risk rests on every acquired label, which is the budget itself, so
                # the label rule keeps the same budgets in every repetition.
                counted = np.broadcast_to(
                    np.asarray(n_labels) > label_threshold,
                    errors[(tiers[0], BASELINE)].shape,
                )
            else:
                counted = np.all(
                    [
                        _subgroup_label_matrix(by_tier[tier], name, group).to_numpy()
                        > label_threshold
                        for tier in tiers
                        for name in (method, BASELINE)
                    ],
                    axis=0,
                )
                if exclude_fully_labeled:
                    passes_label_rule = _compared_budgets(counted, seed_rows, label_coverage)
                    counted = counted & np.all(
                        [
                            _subgroup_label_matrix(by_tier[tier], method, group).to_numpy()
                            < _subgroup_pool_matrix(by_tier[tier], method, group).to_numpy()
                            for tier in tiers
                        ],
                        axis=0,
                    )
                    fully_labeled = passes_label_rule & ~_compared_budgets(
                        counted, seed_rows, label_coverage
                    )
            if exclude_fully_labeled:
                group_columns = {
                    **group_columns,
                    "n_budgets_fully_labeled": int(fully_labeled.sum()),
                    "fully_labeled_from": (
                        int(n_labels[fully_labeled].min()) if fully_labeled.any() else np.nan
                    ),
                }
            # The share of counted repetitions per budget, for one suite or for every model
            # seed. The smallest share decides, so the rule holds for each model.
            compared = _compared_budgets(counted, seed_rows, label_coverage)
            if not compared.any():
                # Left out at every budget: a row per tier records the exclusion, with no
                # estimates, so it joins neither the Holm family nor the across-group mean.
                rows += [
                    {"disease": disease, "surrogate_tier": tier, **group_columns, "n_budgets": 0}
                    for tier in tiers
                ]
                continue
            counted = counted[:, compared]
            errors = {key: error[:, compared] for key, error in errors.items()}

            for tier in tiers:
                method_errors, baseline_errors = errors[(tier, method)], errors[(tier, BASELINE)]
                estimate = (
                    resampling.log_mse(method_errors, counted)
                    - resampling.log_mse(baseline_errors, counted)
                ).mean()
                replicates = (
                    resampling.log_mse_replicates(method_errors, counted)
                    - resampling.log_mse_replicates(baseline_errors, counted)
                ).mean(axis=1)
                if group is not None:
                    group_estimates[tier].append(estimate)
                    group_replicates[tier].append(replicates)
                lo, hi = percentile_interval(replicates)
                rows.append(
                    {
                        "disease": disease,
                        "surrogate_tier": tier,
                        **group_columns,
                        "first_n_labels": int(n_labels[compared].min()),
                        "n_budgets": int(compared.sum()),
                        "geo_mean_ratio": float(np.exp(estimate)),
                        "lo": float(np.exp(lo)),
                        "hi": float(np.exp(hi)),
                        "p": bootstrap_p_value(replicates, n_boot),
                    }
                )
        for tier in tiers:
            if not group_estimates[tier]:
                continue
            across_group_replicates = np.mean(group_replicates[tier], axis=0)
            lo, hi = percentile_interval(across_group_replicates)
            rows.append(
                {
                    "disease": disease,
                    "surrogate_tier": tier,
                    "attribute": "",
                    "group": ALL_GROUPS,
                    "geo_mean_ratio": float(np.exp(np.mean(group_estimates[tier]))),
                    "lo": float(np.exp(lo)),
                    "hi": float(np.exp(hi)),
                    "p": bootstrap_p_value(across_group_replicates, n_boot),
                }
            )
    summary = pd.DataFrame(rows)
    family = (summary["group"] != OVERALL_GROUP) & ~is_left_out(summary)
    summary.loc[family, "p_holm"] = holm_adjust(summary.loc[family, "p"].to_numpy())
    return summary


def subgroup_rmse(curves: pd.DataFrame) -> pd.DataFrame:
    """RMSE of the risk estimate of every reporting group, per setting, method and budget.

    `curves` come from `suite.subgroup_curves` or `suite.stratified_subgroup_curves`. The
    squared error is averaged over the repetitions of each model seed, then over the seeds
    (arithmetic mean, as in `bootstrap_mse`), and the root is taken last. The label rule of
    `subgroup_ratio_summary` does not apply, since the table shows how large the error of a
    group with few labels is. A repetition without an estimate (no label in the group) is
    left out and counted in `n_undefined`. Returns one row per disease, surrogate tier,
    method, budget and group.
    """
    setting = ["disease", "surrogate_tier", "method", "n_labels", "pool_size"]
    seed_keys = [MODEL_SEED] if MODEL_SEED in curves.columns else []
    groups = [
        column.removeprefix("reference_risk ")
        for column in curves.columns
        if column.startswith("reference_risk ")
    ]
    frames = []
    for group in groups:
        squared_error = (curves[f"risk {group}"] - curves[f"reference_risk {group}"]) ** 2
        errors = curves[[*setting, *seed_keys]].assign(
            squared_error=squared_error, undefined=squared_error.isna()
        )
        per_seed = errors.groupby([*setting, *seed_keys], as_index=False).agg(
            mse=("squared_error", "mean"), n_undefined=("undefined", "sum")
        )
        rows = per_seed.groupby(setting, as_index=False).agg(
            mse=("mse", "mean"), n_undefined=("n_undefined", "sum")
        )
        frames.append(rows.assign(group=group, rmse=np.sqrt(rows["mse"])))
    return pd.concat(frames, ignore_index=True)[[*setting, "group", "rmse", "n_undefined"]]


def with_overall_significance(
    summary: pd.DataFrame, overall_summary: pd.DataFrame, method: str
) -> pd.DataFrame:
    """The subgroup summary of `method` with the overall analysis's `p_holm` in its overall row.

    `summary` comes from `subgroup_ratio_summary` and `overall_summary` from
    `geo_mean_ratio_summary`. The overall risk row takes the `p_holm` of the same disease,
    surrogate tier and method in the overall analysis, so the subgroup figures mark it as
    Holm-significant exactly when the overall analysis does. Its significance therefore
    comes from the overall analysis, and the overall row does not join the subgroup Holm
    family. The added column `p_holm_family` says which family each `p_holm` belongs to:
    `overall` for the overall row, empty for a group the label rule leaves out (`n_budgets`
    0), which is tested in no family, and `subgroup` for every other row.

    The overall row's ratio and interval are still those of `subgroup_ratio_summary`, which
    compares only the budgets of more than `SUBGROUP_LABEL_THRESHOLD` labels, whereas the
    overall analysis uses every budget. The two can therefore differ slightly.
    """
    keys = ["disease", "surrogate_tier"]
    overall_p_holm = overall_summary[overall_summary["method"] == method].set_index(keys)["p_holm"]
    marked = summary.copy()
    is_overall = marked["group"] == OVERALL_GROUP
    overall_keys = pd.MultiIndex.from_frame(marked.loc[is_overall, keys])
    marked.loc[is_overall, "p_holm"] = overall_p_holm.reindex(overall_keys).to_numpy()
    marked["p_holm_family"] = np.select(
        [is_overall, is_left_out(marked)], ["overall", ""], "subgroup"
    )
    return marked


# The label allocation of Appendix C.3: how many labels each method spends inside each group
# of `ALLOCATION_ATTRIBUTE` once `ALLOCATION_SHARE` of the evaluation pool is labelled. It
# answers whether the active methods starve small groups. One tier keeps the table small, and
# the expensive tier is the one whose Kossen gain carries over to the subgroups (decided on
# 1 December 2026). The budget is a share of the pool, like the label budget and the budget
# bands (ADR 0001 and 0002), so it carries over between protocols: 20% is 100 labels of the
# development pool of 500 and 200 labels of the final pool of 1,000 (decided on 9 December
# 2026, before the final runs).
ALLOCATION_ATTRIBUTE = "race"
ALLOCATION_SHARE = 0.2
ALLOCATION_TIER = "expensive"


def label_allocation(
    curves: pd.DataFrame,
    attribute: str = ALLOCATION_ATTRIBUTE,
    share: float = ALLOCATION_SHARE,
    surrogate_tier: str = ALLOCATION_TIER,
) -> pd.DataFrame:
    """Mean labels per reporting group of `attribute` once `share` of the pool is labelled.

    `curves` comes from `suite.label_allocation_curves`, with `n_labels_<group>` and
    `pool_n_<group>` columns per reporting group `<attribute>=<value>`. Only the rows of
    `surrogate_tier` whose number of labels is `share` of their pool size (rounded to whole
    labels) are used, and the counts are averaged over the repetitions. Returns one row per
    disease, method and group with the columns `disease`, `surrogate_tier`, `method`,
    `group`, `n_labels`, `mean_labels` and `pool_n` (mean group size in a pool). Methods
    follow `ALL_METHODS` and groups the descending pool size. Fails when no row of
    `surrogate_tier` has that number of labels.
    """
    prefix = f"n_labels_{attribute}="
    groups = [
        column.removeprefix("n_labels_") for column in curves.columns if column.startswith(prefix)
    ]
    n_labels_at_share = (share * curves["pool_size"]).round().astype(int)
    at_budget = curves[
        (curves["surrogate_tier"] == surrogate_tier) & (curves["n_labels"] == n_labels_at_share)
    ]
    if at_budget.empty:
        raise ValueError(
            f"No {surrogate_tier} tier rows at {share:.0%} of the pool for the label allocation."
        )
    rows = []
    for disease, in_disease in at_budget.groupby("disease"):
        pool_n = {group: in_disease[f"pool_n_{group}"].mean() for group in groups}
        by_size = sorted(groups, key=lambda group: pool_n[group], reverse=True)
        for method in ALL_METHODS:
            in_method = in_disease[in_disease["method"] == method]
            if in_method.empty:
                continue
            for group in by_size:
                rows.append(
                    {
                        "disease": disease,
                        "surrogate_tier": surrogate_tier,
                        "method": method,
                        "group": group,
                        "n_labels": int(in_method["n_labels"].iloc[0]),
                        "mean_labels": float(in_method[f"n_labels_{group}"].mean()),
                        "pool_n": float(pool_n[group]),
                    }
                )
    return pd.DataFrame(rows)
