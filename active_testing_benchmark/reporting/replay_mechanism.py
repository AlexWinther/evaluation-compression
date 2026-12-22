"""What the replay of acquisitions shows about Kossen and PPAT on the costliest images.

The benchmark records only the risk curves of a run, not which images each method acquired.
`experiments.replay_acquisitions` replays the Kossen and PPAT trajectories of the expensive
surrogate tier (the deep ensemble) and saves two files per disease next to a suite's runs:

`replay_acquisitions_<disease>.csv`, one row per acquired image:
    `repetition` (counted from 1, as in the curves), `method`, `replay` (0 for the saved
    trajectory, 1 and up for extra replay seeds on the same pool), `method_seed`, `step` (the
    acquisition step, counted from 1), `order` (the position `m` in the acquisition order,
    counted from 1), `pool_position`, `source_position` (the image's position in the
    evaluation source, as in the per-image loss file), `selection_probability` (the
    conditional probability `q_m` with which the image was drawn), `loss` (its true loss, as
    the estimator saw it) and `risk` (the method's estimate after the step that acquired it).

`replay_pools_<disease>.csv`, one row per image of each repetition's pool:
    `repetition`, `pool_position`, `source_position`, `sample_id`, `label`, `loss` (the true
    loss of the model under test), `surrogate_expected_loss` (the loss the deep ensemble
    expects, the Kossen acquisition score of Kossen et al., 2021, Eq. 12) and one
    `first_proposal_<method>` column per replayed method (`REPLAY_METHODS`): the probability
    of each pool image under the method's proposal before its first draw.

The LURE weight of a label depends on how many labels the estimate uses (its horizon), so
the acquisitions file stores its ingredients, the order and the selection probability, and
`lure_weights` computes the weights at any horizon.

From these files, `mechanism_metrics` describes, for one model seed, how the methods treat
the costliest `TOP_FRACTION` of each pool, and `mechanism_summary` reports each metric as the
mean over the model seeds with the range across them. With the per-image losses of the suite
(`loss_distribution.per_image_losses_path`) it also measures whether the deep ensemble shares
the confident mistakes of the model under test on those images (`ensemble_agreement`). This
module only reads files and never runs a model.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from active_testing_benchmark.loss_concentration import costliest_order, top_fraction_count
from active_testing_benchmark.reporting.loss_distribution import (
    TOP_FRACTION,
    per_image_losses_path,
    probability_matrix,
    read_per_image_losses,
)
from active_testing_benchmark.reporting.statistics import MODEL_SEED

# The replayed methods, by the short name of their `first_proposal_<name>` column and the
# method name of the curves.
REPLAY_METHODS = {"kossen": "KossenActiveTesting", "ppat": "PredictionPoweredActiveTesting"}
# The share of the pool at which the labeled count and the largest LURE weight are read: the
# upper end of the low-budget band of ADR 0002.
LABELED_SHARE = 0.10
# The analysis output of `write_replay_mechanism`.
MECHANISM_FILENAME = "replay_mechanism.csv"
# The bands of the deep ensemble's probability of the wrong class, predicted by the model under
# test, on its costliest mistakes. They were fixed before the measurement was first run. At or
# above `SHARED_MISTAKE_PROBABILITY` the ensemble makes the same mistake and is sure of it, at or
# below `FLAGGED_MISTAKE_PROBABILITY` it is sure of the true class, and in between it does not
# commit. 0.8 is a round value below the model's own median wrong-class confidence on these
# images (0.91 on DR, `loss_concentration.csv`).
SHARED_MISTAKE_PROBABILITY = 0.8
FLAGGED_MISTAKE_PROBABILITY = 0.2
# The metrics of `ensemble_agreement`, in the order of the output.
AGREEMENT_METRICS = (
    "top_misclassified_share",
    "top_ensemble_shared_mistake_share",
    "top_ensemble_unsure_share",
    "top_ensemble_flagged_mistake_share",
    "top_ensemble_same_prediction_share",
    "top_ensemble_true_class_probability",
    "same_label_ensemble_true_class_probability",
)
# The metrics of `mechanism_metrics`, in the order of the output.
METRICS = (
    "top_proposal_over_uniform",
    "top_variance_part_over_uniform",
    "loss_proportional_over_uniform",
    "top_surrogate_expected_loss",
    "top_true_loss",
    "top_labeled_at_share",
    "uniform_top_labeled_at_share",
    "max_lure_weight_at_share",
    *AGREEMENT_METRICS,
)
# The metrics that are averaged geometrically over the pools and the seeds, like the MSE ratios,
# since each pool has its own denominator. The other metrics "over uniform" divide by the same
# share in every pool, so they are rescaled shares and keep the arithmetic mean.
GEOMETRIC_METRICS = ("top_variance_part_over_uniform",)
# Images where the two class losses of the model under test differ by less than this are left
# out of `ensemble_probabilities`, since the recovery divides by that difference.
MIN_LOSS_GAP = 1e-6
# How far outside [0, 1] a recovered probability may lie from rounding before it is an error.
PROBABILITY_TOLERANCE = 1e-4


def replay_acquisitions_path(suite_dir: Path, disease: str) -> Path:
    """Where the replayed acquisitions of `disease` live in the experiment suite `suite_dir`."""
    return Path(suite_dir) / f"replay_acquisitions_{disease}.csv"


def replay_pools_path(suite_dir: Path, disease: str) -> Path:
    """Where the replayed pools of `disease` live in the experiment suite `suite_dir`."""
    return Path(suite_dir) / f"replay_pools_{disease}.csv"


def has_replay(suite_dir: Path, disease: str) -> bool:
    """Whether the suite holds both replay files of `disease`."""
    return (
        replay_acquisitions_path(suite_dir, disease).exists()
        and replay_pools_path(suite_dir, disease).exists()
    )


def replay_hint(directory: Path) -> str:
    """The sentence that tells how to write the replay files of a suite or multi-seed set."""
    return f"The replay files are written by `just replay-acquisitions {directory}`."


def read_replay_acquisitions(path: Path) -> pd.DataFrame:
    """Read a replay acquisitions file, keeping every float exactly as written."""
    return pd.read_csv(path, float_precision="round_trip")


def read_replay_pools(path: Path) -> pd.DataFrame:
    """Read a replay pools file, keeping every float exactly as written."""
    return pd.read_csv(path, dtype={"sample_id": str}, float_precision="round_trip")


def lure_weights(pool_size: int, selection_probabilities: np.ndarray, horizon: int) -> np.ndarray:
    """The LURE weights of the first `horizon` acquired labels, in acquisition order.

    Label `m` of `n = horizon`, drawn with conditional probability `q_m` from a pool of `N`
    images, gets the weight `1 + (N - n) / (N - m) * (1 / ((N - m + 1) q_m) - 1)` (Kossen et
    al., 2021, Eq. 4). A uniform draw has weight 1. At `n = N` every weight is 1. This is the
    weight of `KossenActiveTesting.estimate` and of PPAT's `_compute_lure_weights`.
    """
    q = np.asarray(selection_probabilities, dtype=np.float64)[:horizon]
    if len(q) != horizon:
        raise ValueError(f"Need {horizon} selection probabilities, got {len(q)}")
    if horizon == pool_size:
        return np.ones(horizon)
    m = np.arange(1, horizon + 1, dtype=np.float64)
    return 1.0 + (pool_size - horizon) / (pool_size - m) * (
        1.0 / ((pool_size - m + 1.0) * q) - 1.0
    )


def costliest_flags(pools: pd.DataFrame, top_fraction: float = TOP_FRACTION) -> np.ndarray:
    """Whether each row of `pools` is among the costliest `top_fraction` of its own pool.

    The costliest images are counted per repetition with `top_fraction_count` and ranked by
    their true loss, ties in pool order (`costliest_order`).
    """
    flags = np.zeros(len(pools), dtype=bool)
    losses = pools["loss"].to_numpy()
    # `indices` gives the row positions of each pool, which works for any index of `pools`.
    for in_pool in pools.groupby("repetition").indices.values():
        top = costliest_order(losses[in_pool])[: top_fraction_count(len(in_pool), top_fraction)]
        flags[in_pool[top]] = True
    return flags


def ensemble_probabilities(pools: pd.DataFrame, per_image: pd.DataFrame) -> np.ndarray:
    """The deep ensemble's mean probability of class 1 for each row of `pools`.

    The replay stores the ensemble's expected loss, not its probabilities, but with two
    classes one follows from the other. The expected loss is
    `E = pi_0 * l_0 + pi_1 * l_1` (Kossen et al., 2021, Eq. 12), with `pi` the ensemble's mean
    probability and `l_c = -log f_c` the cross-entropy of the model under test `f` if the
    label were `c`. Since `pi_0 = 1 - pi_1`,

        pi_1 = (E - l_0) / (l_1 - l_0).

    The mean probability is what both Kossen and PPAT score with (`MeanProbabilityEnsemble`,
    and the member mean in PPAT's `_scores`). `f` comes from `per_image`, the per-image loss
    table of the same model seed, whose rows the pools' `source_position` indexes. An image
    where `l_1` and `l_0` (nearly) coincide is NaN. Fails for more than two classes, when the
    pools and the table disagree on an image, or when a probability lies outside [0, 1] by
    more than rounding.
    """
    model_probabilities = probability_matrix(per_image)
    if model_probabilities.shape[1] != 2:
        raise ValueError("The ensemble probabilities can only be recovered for two classes")
    rows = pools["source_position"].to_numpy()
    if (per_image["sample_id"].to_numpy()[rows] != pools["sample_id"].to_numpy()).any() or (
        per_image["label"].to_numpy()[rows] != pools["label"].to_numpy()
    ).any():
        raise ValueError("The pools and the per-image losses disagree on an image")
    class_losses = -np.log(model_probabilities[rows])
    gap = class_losses[:, 1] - class_losses[:, 0]
    usable = np.abs(gap) >= MIN_LOSS_GAP
    expected = pools["surrogate_expected_loss"].to_numpy()
    probability_1 = np.full(len(pools), np.nan)
    probability_1[usable] = (expected[usable] - class_losses[usable, 0]) / gap[usable]
    outside = (probability_1 < -PROBABILITY_TOLERANCE) | (
        probability_1 > 1 + PROBABILITY_TOLERANCE
    )
    if outside.any():
        raise ValueError(
            f"{outside.sum()} recovered ensemble probabilities lie outside [0, 1], so the "
            "expected losses do not come from the per-image probabilities of this model seed"
        )
    return np.clip(probability_1, 0.0, 1.0)


def ensemble_agreement(
    pools: pd.DataFrame, per_image: pd.DataFrame, flags: np.ndarray
) -> pd.DataFrame:
    """Whether the deep ensemble shares the mistakes of the model under test on the costliest
    images of each pool.

    `flags` marks the costliest images (`costliest_flags`). On those the model under test
    misclassifies, `pi_w` is the ensemble's probability of the model's wrong prediction.
    Returns one row per repetition with `AGREEMENT_METRICS`:

    - `top_misclassified_share`: the share of the costliest images that are mistakes.
    - Three bands of `pi_w` over those mistakes, as shares that sum to one:
      `top_ensemble_shared_mistake_share` (`pi_w >= SHARED_MISTAKE_PROBABILITY`),
      `top_ensemble_unsure_share` (in between) and `top_ensemble_flagged_mistake_share`
      (`pi_w <= FLAGGED_MISTAKE_PROBABILITY`).
    - `top_ensemble_same_prediction_share`: the share with `pi_w > 0.5`, where the ensemble
      predicts the same wrong class. It does not depend on the bands' thresholds.
    - `top_ensemble_true_class_probability`: the ensemble's mean probability of the true
      class on all costliest images, and `same_label_ensemble_true_class_probability` the
      same on the other images of the pool with the same true label, weighted by the labels
      of the costliest images. The weighting matches the classes, since the costliest images
      of DR are almost all positives, and the ensemble gives the rare positive class a low
      probability on average.

    This shows whether the ensemble shares the confidence of the model under test, not why.
    """
    probability_1 = ensemble_probabilities(pools, per_image)
    labels = pools["label"].to_numpy()
    true_class_probability = np.where(labels == 1, probability_1, 1 - probability_1)
    predicted = per_image["predicted"].to_numpy()[pools["source_position"].to_numpy()]
    records = []
    for repetition, rows in pools.groupby("repetition").indices.items():
        top = flags[rows]
        pool_labels = labels[rows]
        pool_probability = true_class_probability[rows]
        mistakes = top & (predicted[rows] != pool_labels)
        # The wrong prediction of a two-class model is the class that is not the label.
        wrong_probability = 1 - pool_probability[mistakes]
        wrong_probability = wrong_probability[~np.isnan(wrong_probability)]
        # The class-matched reference: each costliest image is compared with the mean over the
        # other images of its label, so a label counts as often as it occurs among the
        # costliest images.
        same_label_means = {
            label: np.nanmean(pool_probability[~top & (pool_labels == label)])
            if (~top & (pool_labels == label)).any()
            else np.nan
            for label in np.unique(pool_labels[top])
        }
        same_label_reference = [same_label_means[label] for label in pool_labels[top]]
        records.append(
            {
                "repetition": repetition,
                "top_misclassified_share": mistakes.sum() / top.sum(),
                "top_ensemble_shared_mistake_share": np.mean(
                    wrong_probability >= SHARED_MISTAKE_PROBABILITY
                ),
                "top_ensemble_unsure_share": np.mean(
                    (wrong_probability > FLAGGED_MISTAKE_PROBABILITY)
                    & (wrong_probability < SHARED_MISTAKE_PROBABILITY)
                ),
                "top_ensemble_flagged_mistake_share": np.mean(
                    wrong_probability <= FLAGGED_MISTAKE_PROBABILITY
                ),
                "top_ensemble_same_prediction_share": np.mean(wrong_probability > 0.5),
                "top_ensemble_true_class_probability": np.nanmean(pool_probability[top]),
                "same_label_ensemble_true_class_probability": np.nanmean(same_label_reference),
            }
        )
    return pd.DataFrame(records).set_index("repetition")


def mechanism_metrics(
    acquisitions: pd.DataFrame,
    pools: pd.DataFrame,
    per_image: pd.DataFrame | None = None,
    top_fraction: float = TOP_FRACTION,
    labeled_share: float = LABELED_SHARE,
) -> pd.DataFrame:
    """How each replayed method treats the costliest images, for one model seed.

    Returns one row per method and metric (`METRICS`) with its `value`. Per pool, the
    costliest `top_fraction` of its images by true loss are "the costliest images", and
    `n` is `labeled_share` of the pool, rounded. The metrics are:

    - `top_proposal_over_uniform`: the probability mass that the method's first proposal puts
      on the costliest images, over their mass under uniform sampling (their share of the
      pool). It says how many times as often as uniform sampling the method draws them.
    - `top_variance_part_over_uniform`: the part the costliest images have in the variance of
      a single draw from the method's first proposal, over their part under uniform
      sampling. One draw from a proposal `q` on a pool of `N` images with losses `l` gives
      the estimate `l_i / (N q_i)` with variance `sum_i l_i^2 / (N^2 q_i) - R^2`, where `R`
      is the pool's risk (the variance of `diagnostics.variance_gain`). The sum splits into
      one term per image, and the part of the costliest images is the sum of theirs. Under
      uniform sampling `q_i = 1 / N`, so the ratio is `sum l_i^2 / (N q_i)` over `sum l_i^2`,
      both over the costliest images. Below one, the proposal makes the costliest images add
      less to the error of a draw than uniform sampling does. This differs from
      `top_proposal_over_uniform`, which is their total probability: a method can draw them
      more often in total and still have a larger part, when it draws a few of them much less
      often than uniform sampling. It describes one draw from the first proposal and ignores
      how the proposal changes as images are labeled.
    - `loss_proportional_over_uniform`: the same as `top_proposal_over_uniform` for a proposal proportional to the true
      loss, the share of the pool's loss the costliest images hold over their share of the
      pool. It does not depend on the method and is the ideal the surrogate aims at.
    - `top_surrogate_expected_loss` and `top_true_loss`: the deep ensemble's expected loss
      and the true loss, averaged over the costliest images. Both methods use the same
      ensemble, so these do not depend on the method either.
    - `top_labeled_at_share`: how many of the costliest images the method has labeled after
      `n` labels, and `uniform_top_labeled_at_share` the expected number under uniform
      sampling.
    - `max_lure_weight_at_share`: the largest LURE weight among the `n` labels of the
      estimate at `n` labels (`lure_weights`).
    - `AGREEMENT_METRICS`: whether the deep ensemble shares the mistakes of the model under
      test on the costliest images (`ensemble_agreement`), means over the pools. They need
      `per_image`, the per-image loss table of this model seed, and are missing without it.
      Like the surrogate metrics, they do not depend on the method.

    The first five are means over the pools (repetitions), geometric for the
    `GEOMETRIC_METRICS`, and `top_labeled_at_share` is a
    mean over every replayed trajectory. `max_lure_weight_at_share` is the median over the
    trajectories, the typical largest weight, since a single draw with a small probability
    makes the mean depend on one trajectory. The two at-share metrics are missing when the
    budget stops before `n` labels.
    """
    pools = pools.reset_index(drop=True)
    flags = costliest_flags(pools, top_fraction)
    per_pool = []
    for repetition, rows in pools.groupby("repetition").indices.items():
        top = flags[rows]
        losses = pools["loss"].to_numpy()[rows]
        uniform_share = top.sum() / len(rows)
        record = {
            "repetition": repetition,
            "pool_size": len(rows),
            "n_top": int(top.sum()),
            "loss_proportional_over_uniform": losses[top].sum() / losses.sum() / uniform_share,
            "top_surrogate_expected_loss": pools["surrogate_expected_loss"]
            .to_numpy()[rows][top]
            .mean(),
            "top_true_loss": losses[top].mean(),
        }
        for short_name in REPLAY_METHODS:
            proposal = pools[f"first_proposal_{short_name}"].to_numpy()[rows]
            record[short_name] = proposal[top].sum() / uniform_share
            squared_losses = losses[top] ** 2
            record[f"{short_name}_variance_part"] = (
                squared_losses / (len(rows) * proposal[top])
            ).sum() / squared_losses.sum()
        per_pool.append(record)
    per_pool = pd.DataFrame(per_pool).set_index("repetition")
    if per_image is None:
        agreement = pd.Series(np.nan, index=list(AGREEMENT_METRICS))
    else:
        agreement = ensemble_agreement(pools, per_image, flags).mean()

    acquired = acquisitions.merge(
        pools.assign(is_top=flags)[["repetition", "pool_position", "is_top"]],
        on=["repetition", "pool_position"],
        how="left",
        validate="many_to_one",
    )
    if acquired["is_top"].isna().any():
        raise ValueError("Some acquired images are not in the pool of their repetition")
    rows = []
    for short_name, method in REPLAY_METHODS.items():
        trajectories = acquired[acquired["method"] == method]
        if trajectories.empty:
            continue
        labeled, largest_weights = [], []
        for (repetition, _), trajectory in trajectories.groupby(["repetition", "replay"]):
            trajectory = trajectory.sort_values("order")
            pool_size = int(per_pool.loc[repetition, "pool_size"])
            n_labels = round(labeled_share * pool_size)
            if len(trajectory) < n_labels:
                continue
            labeled.append(trajectory["is_top"].to_numpy()[:n_labels].sum())
            weights = lure_weights(
                pool_size, trajectory["selection_probability"].to_numpy(), n_labels
            )
            largest_weights.append(weights.max())
        pool_size = per_pool["pool_size"].to_numpy()
        n_labels = np.round(labeled_share * pool_size)
        values = {
            "top_proposal_over_uniform": per_pool[short_name].mean(),
            "top_variance_part_over_uniform": np.exp(
                np.log(per_pool[f"{short_name}_variance_part"]).mean()
            ),
            "loss_proportional_over_uniform": per_pool["loss_proportional_over_uniform"].mean(),
            "top_surrogate_expected_loss": per_pool["top_surrogate_expected_loss"].mean(),
            "top_true_loss": per_pool["top_true_loss"].mean(),
            "top_labeled_at_share": np.mean(labeled) if labeled else np.nan,
            "uniform_top_labeled_at_share": np.mean(per_pool["n_top"] * n_labels / pool_size),
            "max_lure_weight_at_share": np.median(largest_weights) if largest_weights else np.nan,
            **agreement.to_dict(),
        }
        rows += [{"method": method, "metric": name, "value": values[name]} for name in METRICS]
    return pd.DataFrame(rows, columns=["method", "metric", "value"])


def mechanism_summary(per_seed: pd.DataFrame) -> pd.DataFrame:
    """Each metric as the mean over the model seeds, with the smallest and largest seed.

    `per_seed` stacks `mechanism_metrics` of every model seed and disease, with the columns
    `disease` and `MODEL_SEED`. Returns one row per disease, method and metric with `mean`,
    `seed_min`, `seed_max` and `n_seeds`, in the order of `METRICS`. The mean is geometric for
    the `GEOMETRIC_METRICS`.
    """
    order = {name: position for position, name in enumerate(METRICS)}
    summary = (
        per_seed.groupby(["disease", "method", "metric"])["value"]
        .agg(mean="mean", seed_min="min", seed_max="max", n_seeds="count")
        .reset_index()
    )
    geometric = per_seed[per_seed["metric"].isin(GEOMETRIC_METRICS)]
    log_means = (
        np.log(geometric["value"])
        .groupby([geometric[key] for key in ("disease", "method", "metric")])
        .mean()
    )
    is_geometric = summary["metric"].isin(GEOMETRIC_METRICS)
    # Both are sorted by disease, method and metric.
    summary.loc[is_geometric, "mean"] = np.exp(log_means.to_numpy())
    return summary.sort_values(
        ["disease", "method", "metric"],
        key=lambda column: column.map(order) if column.name == "metric" else column,
        ignore_index=True,
    )


def write_replay_mechanism(
    analysis_dir: Path, suite_dirs: dict[int, Path], diseases: list[str]
) -> list[Path]:
    """Write `replay_mechanism.csv` from the replay files of every model seed, if they exist.

    `suite_dirs` maps each model seed to its suite directory (one entry for a single suite).
    A disease is left out, with a note, unless every seed has both of its replay files, so
    the mean and range always cover the same models. Without any disease nothing is
    written. The agreement metrics (`ensemble_agreement`) are missing for a seed without the
    per-image losses of the disease.
    """
    frames = []
    for disease in diseases:
        missing = [
            directory for directory in suite_dirs.values() if not has_replay(directory, disease)
        ]
        if missing:
            print(
                f"No replay of {disease} for {len(missing)} of the {len(suite_dirs)} model "
                f"seeds, for example in {missing[0]}, so the replay metrics leave it out."
            )
            continue
        for seed, directory in suite_dirs.items():
            per_image_path = per_image_losses_path(directory, disease)
            metrics = mechanism_metrics(
                read_replay_acquisitions(replay_acquisitions_path(directory, disease)),
                read_replay_pools(replay_pools_path(directory, disease)),
                read_per_image_losses(per_image_path) if per_image_path.exists() else None,
            )
            frames.append(metrics.assign(disease=disease, **{MODEL_SEED: seed}))
    if not frames:
        print(
            "The replay metrics are skipped, since no disease has replay files. "
            + replay_hint(Path(analysis_dir).parent)
        )
        return []
    path = Path(analysis_dir) / MECHANISM_FILENAME
    mechanism_summary(pd.concat(frames, ignore_index=True)).to_csv(path, index=False)
    return [path]
