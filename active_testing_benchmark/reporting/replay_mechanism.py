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
mean over the model seeds with the range across them. This module only reads files and never
runs a model.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from active_testing_benchmark.loss_concentration import costliest_order, top_fraction_count
from active_testing_benchmark.reporting.loss_distribution import TOP_FRACTION
from active_testing_benchmark.reporting.statistics import MODEL_SEED

# The replayed methods, by the short name of their `first_proposal_<name>` column and the
# method name of the curves.
REPLAY_METHODS = {"kossen": "KossenActiveTesting", "ppat": "PredictionPoweredActiveTesting"}
# The share of the pool at which the labeled count and the largest LURE weight are read: the
# upper end of the low-budget band of ADR 0002.
LABELED_SHARE = 0.10
# The analysis output of `write_replay_mechanism`.
MECHANISM_FILENAME = "replay_mechanism.csv"
# The metrics of `mechanism_metrics`, in the order of the output.
METRICS = (
    "top_proposal_over_uniform",
    "loss_proportional_over_uniform",
    "top_surrogate_expected_loss",
    "top_true_loss",
    "top_labeled_at_share",
    "uniform_top_labeled_at_share",
    "max_lure_weight_at_share",
)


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


def mechanism_metrics(
    acquisitions: pd.DataFrame,
    pools: pd.DataFrame,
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
    - `loss_proportional_over_uniform`: the same for a proposal proportional to the true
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

    The first four are means over the pools (repetitions) and `top_labeled_at_share` is a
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
        per_pool.append(record)
    per_pool = pd.DataFrame(per_pool).set_index("repetition")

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
            "loss_proportional_over_uniform": per_pool["loss_proportional_over_uniform"].mean(),
            "top_surrogate_expected_loss": per_pool["top_surrogate_expected_loss"].mean(),
            "top_true_loss": per_pool["top_true_loss"].mean(),
            "top_labeled_at_share": np.mean(labeled) if labeled else np.nan,
            "uniform_top_labeled_at_share": np.mean(per_pool["n_top"] * n_labels / pool_size),
            "max_lure_weight_at_share": np.median(largest_weights) if largest_weights else np.nan,
        }
        rows += [{"method": method, "metric": name, "value": values[name]} for name in METRICS]
    return pd.DataFrame(rows, columns=["method", "metric", "value"])


def mechanism_summary(per_seed: pd.DataFrame) -> pd.DataFrame:
    """Each metric as the mean over the model seeds, with the smallest and largest seed.

    `per_seed` stacks `mechanism_metrics` of every model seed and disease, with the columns
    `disease` and `MODEL_SEED`. Returns one row per disease, method and metric with `mean`,
    `seed_min`, `seed_max` and `n_seeds`, in the order of `METRICS`.
    """
    order = {name: position for position, name in enumerate(METRICS)}
    summary = (
        per_seed.groupby(["disease", "method", "metric"])["value"]
        .agg(mean="mean", seed_min="min", seed_max="max", n_seeds="count")
        .reset_index()
    )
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
    written.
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
            metrics = mechanism_metrics(
                read_replay_acquisitions(replay_acquisitions_path(directory, disease)),
                read_replay_pools(replay_pools_path(directory, disease)),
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
