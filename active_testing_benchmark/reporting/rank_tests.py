"""Rank-based tests over repetitions: the Friedman test and Wilcoxon tests against uniform."""

import numpy as np
import pandas as pd
from scipy import stats

from active_testing_benchmark.reporting.statistics import (
    BASELINE,
    SURROGATE_FREE_METHODS,
    SURROGATE_METHODS,
    holm_adjust,
)

# Every method of a surrogate-tier benchmark run, uniform sampling first.
ALL_METHODS = (BASELINE, *SURROGATE_FREE_METHODS, *SURROGATE_METHODS)


def repetition_scores(errors: pd.DataFrame, methods: tuple[str, ...]) -> pd.DataFrame:
    """Budget-averaged absolute error per repetition (rows) and method (columns).

    `errors` holds one disease and surrogate tier. Each absolute error is divided by the
    baseline's RMSE at its budget before averaging over budgets, so that the small budgets,
    where every error is large, do not dominate the score. Only repetitions with a value for
    every method and budget are kept.
    """
    absolute = errors.assign(absolute_error=np.sqrt(errors["squared_error"]))
    matrix = absolute.pivot_table(
        index="repetition", columns=["method", "budget"], values="absolute_error"
    ).dropna()
    baseline_rmse = np.sqrt((matrix[BASELINE] ** 2).mean())  # one value per budget
    return pd.DataFrame(
        {method: (matrix[method] / baseline_rmse).mean(axis=1) for method in methods}
    )


def _scores_per_disease_and_tier(errors: pd.DataFrame, methods: tuple[str, ...]):
    """Yield the disease, surrogate tier and repetition scores of every disease and tier pair."""
    for (disease, tier), in_disease_tier in errors.groupby(["disease", "surrogate_tier"]):
        yield disease, tier, repetition_scores(in_disease_tier, methods)


def friedman_test(errors: pd.DataFrame, methods: tuple[str, ...] = ALL_METHODS) -> pd.DataFrame:
    """Friedman test of `methods` over repetitions, per disease and surrogate tier.

    Methods are ranked within each repetition by their score of `repetition_scores` (rank 1
    is the smallest error). Returns one row per disease and surrogate tier with `n_reps`, the
    statistic `chi2`, its p-value `p`, Kendall's W (`chi2 / (n_reps (k - 1))` for k methods,
    from 0 for no agreement between repetitions to 1 for the same ranking in all of them) as
    effect size, and a `mean_rank_<method>` column per method.
    """
    rows = []
    for disease, tier, scores in _scores_per_disease_and_tier(errors, methods):
        n_reps, n_methods = scores.shape
        statistic, p_value = stats.friedmanchisquare(*(scores[method] for method in methods))
        mean_ranks = scores.rank(axis=1).mean()
        rows.append(
            {
                "disease": disease,
                "surrogate_tier": tier,
                "n_reps": n_reps,
                "chi2": statistic,
                "p": p_value,
                "kendall_w": statistic / (n_reps * (n_methods - 1)),
                **{f"mean_rank_{method}": mean_ranks[method] for method in methods},
            }
        )
    return pd.DataFrame(rows)


def wilcoxon_vs_uniform(
    errors: pd.DataFrame, methods: tuple[str, ...] = ALL_METHODS
) -> pd.DataFrame:
    """Paired Wilcoxon signed-rank test of every method against `BASELINE`.

    The post hoc test of `friedman_test`, on the same repetition scores. `p_holm` adjusts the
    p-values within each disease and surrogate tier. `win_rate` is the share of repetitions
    in which the method has a smaller score than the baseline. Returns one row per disease,
    surrogate tier and non-baseline method.
    """
    rows = []
    for disease, tier, scores in _scores_per_disease_and_tier(errors, methods):
        mean_ranks = scores.rank(axis=1).mean()
        others = [method for method in methods if method != BASELINE]
        p_values = [stats.wilcoxon(scores[method], scores[BASELINE]).pvalue for method in others]
        for method, p, p_holm in zip(others, p_values, holm_adjust(np.array(p_values))):
            rows.append(
                {
                    "disease": disease,
                    "surrogate_tier": tier,
                    "method": method,
                    "mean_rank": mean_ranks[method],
                    "baseline_mean_rank": mean_ranks[BASELINE],
                    "win_rate": (scores[method] < scores[BASELINE]).mean(),
                    "p": p,
                    "p_holm": p_holm,
                }
            )
    return pd.DataFrame(rows)
