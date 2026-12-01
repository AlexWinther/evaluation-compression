"""Expected number of images and of positives of each reporting group in one evaluation pool.

The subgroup figures show next to each group how many images (`N`) and how many positives
(`pos.`) one evaluation pool holds on average, so a reader can see how few positives a
subgroup estimate rests on. Positives per group are not in the benchmark runs, so they are
computed from the FairVision metadata of the evaluation source.

A class-stratified pool (`benchmark.class_stratified_positions`) gives each class a fixed
number of places (`pool_allocation.class_allocation`) and fills them uniformly from that
class of the source. Every source image of class c therefore enters a pool with the same
probability, places of c / source images of c. By linearity of expectation, for a group g:

    E[N_g]   = sum over classes c of (images of class c in g) x (places of c / images of c)
    E[pos_g] = the same sum over the positive classes only

These are exact expectations for every pool, although the pools are stratified on the
label and not on the group. The mean group size over the repetitions of a suite converges
to E[N_g].
"""

from pathlib import Path

import numpy as np
import pandas as pd

from active_testing_benchmark.config import CLASS_TO_IDX
from active_testing_benchmark.pool_allocation import class_allocation
from active_testing_benchmark.reporting.statistics import OVERALL_GROUP, SUBGROUP_ATTRIBUTES
from active_testing_benchmark.reporting.suite import POOL_SPLITS, ExperimentSuite, SuiteError


def metadata_path(fairvision_root: Path, disease: str) -> Path:
    """Where `just fairvision-metadata <disease>` saves the metadata CSV of a disease."""
    return fairvision_root / disease / "metadata.csv"


def read_metadata(path: Path) -> pd.DataFrame:
    """Read a FairVision metadata CSV as text, as `modeling.data.FairVisionData` does."""
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def _attribute_value(value: object) -> str:
    """The value of a protected attribute as the benchmark names its reporting group.

    Mirrors `modeling.data._text`: surrounding spaces are removed and an empty or null
    value becomes 'unknown'.
    """
    text = str(value).strip()
    return "unknown" if not text or text.lower() in {"nan", "none", "null"} else text


def expected_pool_counts(
    metadata: pd.DataFrame,
    disease: str,
    split: str,
    pool_size: int,
    attributes: tuple[str, ...] = SUBGROUP_ATTRIBUTES,
) -> pd.DataFrame:
    """Expected images (`n`) and positives (`pos`) per reporting group in one pool.

    `metadata` is the FairVision metadata of `disease`, and the evaluation source is its
    rows whose `use` is `split`. A positive is any class other than the first of
    `config.CLASS_TO_IDX` (for DR and glaucoma, the one positive class). Returns one row
    per group, the overall pool (`OVERALL_GROUP`) first and then every `<attribute>=<value>`
    group of `attributes`, with the unrounded expectations.
    """
    source = metadata[metadata["use"] == split]
    if not 1 <= pool_size <= len(source):
        raise ValueError(
            f"The pool size {pool_size} must be between 1 and the {len(source)} {disease} "
            f"images of the {split} split"
        )
    class_to_idx = CLASS_TO_IDX[disease]
    labels = source[disease].str.strip().map(class_to_idx)
    if labels.isna().any():
        unknown = sorted(set(source.loc[labels.isna(), disease]))
        raise ValueError(f"Unknown {disease} labels in the metadata: {unknown}")
    labels = labels.astype(int)
    # The classes in sorted order, as `np.unique` gives them to `class_stratified_positions`.
    classes, class_counts = np.unique(labels.to_numpy(), return_counts=True)
    places = class_allocation(class_counts, pool_size)
    inclusion = dict(zip(classes, places / class_counts))
    expected = pd.DataFrame(
        {"n": labels.map(inclusion), "pos": np.where(labels > 0, labels.map(inclusion), 0.0)}
    )

    rows = [{"group": OVERALL_GROUP, **expected.sum().to_dict()}]
    for attribute in attributes:
        values = source[attribute].map(_attribute_value)
        for value, sums in expected.groupby(values.to_numpy()).sum().iterrows():
            rows.append({"group": f"{attribute}={value}", **sums.to_dict()})
    return pd.DataFrame(rows, columns=["group", "n", "pos"])


def suite_pool_counts(suite: ExperimentSuite, fairvision_root: Path) -> pd.DataFrame:
    """Expected pool counts of every disease of `suite`, from its FairVision metadata.

    Each disease uses the evaluation source and pool size of its surrogate-tier benchmark
    runs, which share the pool size (`suite.DESIGN_KEYS`). The metadata is read from
    `<fairvision_root>/<disease>/metadata.csv`. Fails before anything is computed when a
    disease has no metadata there, naming the recipe that downloads it.

    Returns the rows of `expected_pool_counts` with a `disease` column in front.
    """
    diseases = sorted({run.setting.disease for run in suite.tier_runs()})
    missing = [d for d in diseases if not metadata_path(fairvision_root, d).exists()]
    if missing:
        paths = ", ".join(str(metadata_path(fairvision_root, d)) for d in missing)
        recipes = ", ".join(f"`just fairvision-metadata {d}`" for d in missing)
        raise SuiteError(
            f"The subgroup figures need the FairVision metadata of each disease, but {paths} "
            f"is missing. Download it with {recipes}, which fetches no images."
        )
    frames = []
    for disease in diseases:
        run = next(run for run in suite.tier_runs() if run.setting.disease == disease)
        experiment = run.configuration.get("experiment")
        if experiment not in POOL_SPLITS:
            raise SuiteError(
                f"{run.metadata_path.name} records the experiment {experiment!r}, so its "
                f"evaluation source is unknown. Expected one of {', '.join(POOL_SPLITS)}."
            )
        counts = expected_pool_counts(
            read_metadata(metadata_path(fairvision_root, disease)),
            disease,
            POOL_SPLITS[experiment],
            int(run.configuration["pool_size"]),
        )
        frames.append(counts.assign(disease=disease))
    counts = pd.concat(frames, ignore_index=True)
    return counts[["disease", "group", "n", "pos"]]
