"""Rank-based tests over repetitions: the Friedman test and Wilcoxon tests against uniform.

`gated_rank_tests` runs them as a gate. A Friedman test per real-surrogate setting (one
disease with the surrogate kind of one surrogate tier), Holm-adjusted over the settings,
decides where the methods differ at all, and only there are the methods compared with
uniform sampling by Wilcoxon signed-rank tests.
"""

import numpy as np
import pandas as pd
from scipy import stats

from active_testing_benchmark.reporting.statistics import (
    ALL_METHODS,
    ALPHA,
    ASE,
    BASELINE,
    MODEL_SEED,
    holm_adjust,
    repetition_matrix,
)

# Methods of the gated rank tests. ASE is left out: its ratios already show that it is worse
# than uniform sampling, and ranking last almost everywhere it alone would make every
# Friedman test significant.
GATED_METHODS = tuple(method for method in ALL_METHODS if method != ASE)
# Columns of `wilcoxon_vs_uniform`, also when no setting has a row.
WILCOXON_COLUMNS = (
    "disease",
    "surrogate_tier",
    "method",
    "mean_rank",
    "baseline_mean_rank",
    "win_rate",
    "p",
    "p_holm",
)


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


def seed_scores(errors: pd.DataFrame, methods: tuple[str, ...]) -> pd.DataFrame:
    """Budget-averaged log MSE per model seed (rows) and method (columns).

    `errors` holds one disease and surrogate tier of a multi-seed set, with a `MODEL_SEED`
    column. Repetitions of one seed share a trained model, so they are not independent
    units. The model seeds are, so each seed is reduced to one score per method: the mean
    over the budgets of the log of its MSE. The difference of two methods' scores is then
    the log of the seed's geometric-mean MSE ratio, the quantity of the ratio table.
    """
    log_mse = {
        model_seed: np.log(repetition_matrix(in_seed.drop(columns=MODEL_SEED)).mean())
        for model_seed, in_seed in errors.groupby(MODEL_SEED)
    }
    return pd.DataFrame(
        {
            method: {model_seed: values[method].mean() for model_seed, values in log_mse.items()}
            for method in methods
        }
    )


def _scores_per_disease_and_tier(errors: pd.DataFrame, methods: tuple[str, ...]):
    """Yield the disease, surrogate tier and scores of every disease and tier pair.

    The scores are `repetition_scores` for one suite and `seed_scores` for a multi-seed set,
    whose tests then rank and pair the model seeds instead of the repetitions. Their
    `n_reps` is then the number of model seeds.
    """
    for (disease, tier), in_disease_tier in errors.groupby(["disease", "surrogate_tier"]):
        if MODEL_SEED not in in_disease_tier.columns:
            yield disease, tier, repetition_scores(in_disease_tier, methods)
            continue
        yield disease, tier, seed_scores(in_disease_tier, methods)


def friedman_test(errors: pd.DataFrame, methods: tuple[str, ...] = ALL_METHODS) -> pd.DataFrame:
    """Friedman test of `methods` over repetitions, per disease and surrogate tier.

    Methods are ranked within each repetition by their score of `repetition_scores` (rank 1
    is the smallest error). Returns one row per disease and surrogate tier with `n_reps`, the
    statistic `chi2`, its p-value `p`, `p_holm` adjusted over every disease and surrogate tier
    in `errors` (the four settings of a suite), Kendall's W as effect size, and a
    `mean_rank_<method>` column per method. Kendall's W is `chi2 / (n_reps (k - 1))` for k
    methods, from 0 for no agreement between repetitions to 1 for the same ranking in all
    of them.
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
    friedman = pd.DataFrame(rows)
    friedman.insert(friedman.columns.get_loc("p") + 1, "p_holm", holm_adjust(friedman["p"]))
    return friedman


def wilcoxon_vs_uniform(
    errors: pd.DataFrame, methods: tuple[str, ...] = GATED_METHODS
) -> pd.DataFrame:
    """Paired Wilcoxon signed-rank test of every method against `BASELINE`.

    The post hoc test of `friedman_test`, on the same repetition scores, which
    `gated_rank_tests` runs only in the settings that pass the Friedman gate. `p_holm` adjusts the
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
    return pd.DataFrame(rows, columns=list(WILCOXON_COLUMNS))


def gated_rank_tests(
    errors: pd.DataFrame, methods: tuple[str, ...] = GATED_METHODS
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Friedman tests per setting as a gate for the Wilcoxon tests against `BASELINE`.

    Returns the Friedman table of `friedman_test` with `passes_gate`, whether its `p_holm`,
    adjusted over the settings, is below `ALPHA`. The Wilcoxon table of `wilcoxon_vs_uniform`
    holds only the settings that pass, with Holm still applied within each setting, and
    records the gate of its setting as `friedman_p_holm` and `passes_gate`. Gating
    the post hoc tests on the omnibus test keeps them from being read in a setting where the
    methods are not shown to differ (Demsar, 2006).
    """
    friedman = friedman_test(errors, methods)
    friedman["passes_gate"] = friedman["p_holm"] < ALPHA
    passing = friedman.loc[friedman["passes_gate"], ["disease", "surrogate_tier"]]
    wilcoxon = wilcoxon_vs_uniform(
        errors.merge(passing, on=["disease", "surrogate_tier"]), methods
    )
    gate = friedman[["disease", "surrogate_tier", "p_holm", "passes_gate"]].rename(
        columns={"p_holm": "friedman_p_holm"}
    )
    wilcoxon = wilcoxon.merge(gate, on=["disease", "surrogate_tier"], how="left")
    return friedman, wilcoxon
