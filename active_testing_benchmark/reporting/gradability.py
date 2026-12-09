"""A blind count of ungradable images among the costliest images of a multi-seed set.

The loss of the model under test concentrates in a few confidently wrong images (see
`loss_distribution`). If those images are often of poor quality, the loss says more about the
images than about the model. The blind count asks one rater, the author, whether each image
is gradable, without knowing which images are costly (decision 5, "Blind count", of the
multi-seed final runs). It is one rater's judgement of image quality and not a clinical
grading.

The count compares two sets of images of one disease of a multi-seed set:

- The costly set: the `N_COSTLY` images with the highest loss averaged over the model seeds
  (`loss_distribution.mean_loss_table`).
- The contrast set: `N_CONTRAST` images outside the costly set, drawn at random from the
  cheaper half of each label (`in_cheaper_half`), with the costly set's share of each label.
  Matching the labels keeps the signs of disease from telling the sets apart, since the
  costly set is mostly positives on DR.

`build_rating_page` shuffles the two sets into one self-contained HTML page that shows every
image under an anonymous ID only, with no sample ID, loss, label or set. The page keeps the
ratings in the browser and downloads them as a CSV. The key, from anonymous ID to sample ID
and set, is written to a separate file that the page never reads. `analyse_ratings` joins a
downloaded ratings CSV with the key and tests whether the costly set holds more ungradable
images with Fisher's exact test.

The page embeds the images, so it holds FairVision images, whose licence is non-clinical and
non-commercial. It is a local file only and must not be uploaded or shared.

Usage, for a multi-seed set and one disease:

    python -m active_testing_benchmark.reporting.gradability build <set_dir> <disease>
    python -m active_testing_benchmark.reporting.gradability analyse <set_dir> <disease> \\
        <ratings.csv>
"""

import argparse
import base64
from dataclasses import dataclass
import hashlib
import html
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import fisher_exact

from active_testing_benchmark.experiments.seed_plan import SEED_PLAN_FILENAME, seed_directory_name
from active_testing_benchmark.reporting.labels import DISEASE_LABELS
from active_testing_benchmark.reporting.loss_distribution import (
    COSTLIEST_N,
    costliest_first,
    mean_loss_table,
    per_image_losses_path,
    read_per_image_losses,
)

# Size of the costly set: the images with the highest loss averaged over the models. It is
# the number of costliest images the loss-concentration numbers cite.
N_COSTLY = COSTLIEST_N
# Size of the contrast set, drawn from the cheaper half of each label.
N_CONTRAST = 50
# Seed of the draw of the contrast set and of the shuffle of the page, recorded in the
# selection file so the page can be rebuilt exactly.
GRADABILITY_SEED = 42
# The one-line definition shown on the page. The author writes the final wording before
# rating, so the default is a marked placeholder and the builder warns when it is used.
PLACEHOLDER_PREFIX = "PLACEHOLDER, write the final wording before rating."
DEFAULT_DEFINITION = (
    f"{PLACEHOLDER_PREFIX} Ungradable: the optic disc or the main vessels cannot be made out "
    "over most of the image."
)
# The three levels of the rating scale, in the order of the page's buttons and keys 1 to 3.
RATINGS = ("gradable", "ungradable", "unsure")
# The two sets, in the order of the count table.
COSTLY_SET = "costly"
CONTRAST_SET = "contrast"
# Files of one disease's rating page in its output directory.
PAGE_FILENAME = "gradability_page_{disease}.html"
KEY_FILENAME = "gradability_key_{disease}.csv"
SELECTION_FILENAME = "gradability_selection_{disease}.json"
COUNTS_FILENAME = "gradability_counts_{disease}.csv"
TEST_FILENAME = "gradability_fisher_{disease}.csv"
# Media types of the image files that the page embeds, by suffix.
IMAGE_MEDIA_TYPES = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png"}


class GradabilityError(ValueError):
    """The rating page cannot be built, or a ratings file does not match its key."""


def gradability_dir(set_dir: Path, disease: str) -> Path:
    """The default output directory of one disease's rating page in a multi-seed set."""
    return Path(set_dir) / "gradability" / disease


def seed_set_loss_tables(set_dir: Path, disease: str) -> list[pd.DataFrame]:
    """The per-image loss table of every model seed of a multi-seed set, for one disease.

    The seeds come from the set's `seeds.json` and each table from `seed-<seed>`. The loss
    files are read directly, without loading the benchmark runs, since the count needs only
    the per-image losses.
    """
    set_dir = Path(set_dir)
    plan_path = set_dir / SEED_PLAN_FILENAME
    if not plan_path.exists():
        raise GradabilityError(f"{set_dir} is not a multi-seed set: it has no {plan_path.name}.")
    seeds = json.loads(plan_path.read_text())["seeds"]
    paths = [per_image_losses_path(set_dir / seed_directory_name(seed), disease) for seed in seeds]
    missing = [path for path in paths if not path.exists()]
    if missing:
        raise GradabilityError(
            f"{len(missing)} of the {len(paths)} seeds of {set_dir} have no per-image losses "
            f"of {disease}, for example {missing[0]}. They are written by "
            "`just per-image-losses <suite_dir>`."
        )
    return [read_per_image_losses(path) for path in paths]


def in_cheaper_half(table: pd.DataFrame) -> pd.Series:
    """Whether each image of a `mean_loss_table` is in the cheaper half of its label.

    Within each label the images are ordered by their loss averaged over the models, ties in
    table order, and the first `n // 2` of a label's `n` images are its cheaper half. The
    contrast set is drawn at random from these images, outside the costly set.

    Why not "correctly classified" (decided on 9 December 2026): on DR every one of the
    costliest images is a positive the models miss, and the models classify almost no
    positives correctly (9 of 83 on the development rehearsal), so a label-matched contrast
    of correct images cannot be drawn. Comparing the costliest images with the cheaper half
    of the same label asks the question the count is for, whether a high loss goes with an
    ungradable image, without depending on the 0.5 decision threshold. The draw is random
    within the cheaper half, not the lowest-loss images, so that the contrast is not made of
    the clearest images only.
    """
    loss_rank = table.groupby("label")["loss"].rank(method="first")
    label_size = table.groupby("label")["loss"].transform("size")
    return loss_rank <= label_size // 2


def matched_label_counts(costly_labels: pd.Series, size: int) -> pd.Series:
    """How many images of each label a contrast set of `size` needs to match the costly set.

    Each label's count is its share of the costly set times `size`, rounded by the largest
    remainder so the counts add up to `size`. Ties go to the lower label. With equal set
    sizes the counts are exactly those of the costly set.
    """
    exact = costly_labels.value_counts(normalize=True).sort_index() * size
    counts = np.floor(exact).astype(int)
    remainders = (exact - counts).sort_values(ascending=False, kind="stable")
    counts[remainders.index[: size - counts.sum()]] += 1
    return counts


@dataclass(frozen=True)
class Feasibility:
    """Whether a contrast set can match the costly set's labels with eligible images.

    `needed` and `available` give, per label, the contrast images the match needs and the
    eligible images, those outside the costly set in the cheaper half of their label. `largest_size` is the largest
    contrast set, at most the requested size, that the available images can match.
    """

    costly_labels: pd.Series
    needed: pd.Series
    available: pd.Series
    largest_size: int

    @property
    def shortfall(self) -> pd.Series:
        """The labels whose needed images exceed the available ones, with the difference."""
        short = self.needed - self.available.reindex(self.needed.index, fill_value=0)
        return short[short > 0]

    def lines(self) -> list[str]:
        """The costly set's labels and the contrast images needed and available per label."""
        n_costly = int(self.costly_labels.size)
        costly_counts = self.costly_labels.value_counts()
        labels = sorted(set(costly_counts.index) | set(self.available.index))
        lines = []
        for label in labels:
            count = int(costly_counts.get(label, 0))
            lines.append(
                f"  label {label}: {count} of the {n_costly} costly images "
                f"({count / n_costly:.0%}), the contrast set needs "
                f"{self.needed.get(label, 0)} and {self.available.get(label, 0)} eligible "
                "images (outside the costly set, in the cheaper half of the label) are available"
            )
        return lines


def contrast_feasibility(table: pd.DataFrame, costly: pd.Index, size: int) -> Feasibility:
    """Check whether `size` eligible images outside `costly` can match the costly labels."""
    candidates = table[in_cheaper_half(table)].drop(index=costly, errors="ignore")
    available = candidates["label"].value_counts().sort_index()
    costly_labels = table.loc[costly, "label"]

    def fits(n: int) -> bool:
        needed = matched_label_counts(costly_labels, n)
        return bool((needed <= available.reindex(needed.index, fill_value=0)).all())

    largest = next((n for n in range(size, 0, -1) if fits(n)), 0)
    return Feasibility(
        costly_labels, matched_label_counts(costly_labels, size), available, largest
    )


def blind_selection(
    table: pd.DataFrame,
    seed: int = GRADABILITY_SEED,
    n_costly: int = N_COSTLY,
    n_contrast: int = N_CONTRAST,
) -> pd.DataFrame:
    """The costly and contrast images of one `mean_loss_table`, shuffled for blind rating.

    The costly set is the `n_costly` images with the highest mean loss. The contrast set is
    drawn without replacement from the images outside it in the cheaper half of their label
    (`in_cheaper_half`), label by label in the counts of `matched_label_counts`. When there
    are too few eligible images of a label, this raises `GradabilityError` with the
    shortfall instead of falling back to another rule, so the author decides what to do.

    One generator seeded with `seed` draws the contrast set and then shuffles the images.
    The result has one row per image in page order, with `anonymous_id` (`img-001` upwards
    in page order), `set`, and the columns of `table`.
    """
    rng = np.random.default_rng(seed)
    table = table.reset_index(drop=True)
    costly = costliest_first(table["loss"]).index[:n_costly]
    feasibility = contrast_feasibility(table, costly, n_contrast)
    if not feasibility.shortfall.empty:
        short = ", ".join(
            f"{count} images of label {label}" for label, count in feasibility.shortfall.items()
        )
        raise GradabilityError(
            f"The contrast set of {n_contrast} images cannot match the label share of the "
            f"{len(costly)} costly images with eligible images: it is short of "
            f"{short}.\n"
            + "\n".join(feasibility.lines())
            + f"\nThe largest contrast set that matches is {feasibility.largest_size} images. "
            "Choose a contrast size explicitly (--contrast-size) or change the design."
        )
    candidates = table[in_cheaper_half(table)].drop(index=costly, errors="ignore")
    contrast = []
    for label, count in feasibility.needed.items():
        pool = candidates.index[candidates["label"] == label]
        contrast.extend(rng.choice(pool, size=count, replace=False))
    selection = pd.concat(
        [
            table.loc[costly].assign(set=COSTLY_SET),
            table.loc[sorted(contrast)].assign(set=CONTRAST_SET),
        ]
    )
    selection = selection.iloc[rng.permutation(len(selection))].reset_index(drop=True)
    width = max(3, len(str(len(selection))))
    selection.insert(0, "anonymous_id", [f"img-{i + 1:0{width}d}" for i in selection.index])
    return selection


def page_id(selection: pd.DataFrame) -> str:
    """A short fingerprint of a selection, which ties a ratings file to its key.

    It hashes the anonymous IDs with their sample IDs and sets, so it reveals nothing about
    either, but a rebuilt page with another draw or order gets another ID.
    """
    rows = selection[["anonymous_id", "sample_id", "set"]].astype(str)
    text = "\n".join(",".join(row) for row in rows.itertuples(index=False))
    return hashlib.sha256(text.encode()).hexdigest()[:12]


def image_data_uri(path: Path) -> str:
    """The image file at `path` as a base64 data URI, with its bytes unchanged.

    The bytes are embedded as they are, not re-encoded, so the rater sees the image at its
    original quality. FairVision's SLO JPEGs carry only a JFIF header, with no metadata that
    could name the image.
    """
    path = Path(path)
    media_type = IMAGE_MEDIA_TYPES.get(path.suffix.lower())
    if media_type is None:
        raise GradabilityError(f"Unsupported image type {path.suffix} of {path}.")
    return f"data:{media_type};base64,{base64.b64encode(path.read_bytes()).decode('ascii')}"


def rating_page_html(
    images: list[dict[str, str]], identifier: str, disease: str, definition: str
) -> str:
    """The self-contained rating page for `images`, each an `id` and a `src` data URI.

    The page data is one JSON object in a script element, with `</` escaped so that no
    string can close the element. Every string reaches the page as text, never as HTML.
    """
    data = {
        "pageId": identifier,
        "disease": disease,
        "definition": definition,
        "ratings": list(RATINGS),
        "images": images,
    }
    payload = json.dumps(data).replace("</", "<\\/")
    title = f"Gradability rating, {DISEASE_LABELS.get(disease, disease)}"
    return PAGE_TEMPLATE.replace("__TITLE__", html.escape(title)).replace("__PAGE_DATA__", payload)


def build_rating_page(
    set_dir: Path,
    disease: str,
    out_dir: Path | None = None,
    definition: str = DEFAULT_DEFINITION,
    seed: int = GRADABILITY_SEED,
    n_costly: int = N_COSTLY,
    n_contrast: int = N_CONTRAST,
    overwrite: bool = False,
) -> list[Path]:
    """Write the rating page, its key and its selection record for one disease of a set.

    `out_dir` defaults to `gradability_dir`. The page shows the images only. The key CSV maps
    each anonymous ID to its sample ID, set, label, mean loss and mean-probability
    prediction, and the selection JSON records how the images were chosen. An existing key
    is never replaced unless `overwrite` is set, since ratings made on the old page would no
    longer match it.
    """
    out_dir = gradability_dir(set_dir, disease) if out_dir is None else Path(out_dir)
    key_path = out_dir / KEY_FILENAME.format(disease=disease)
    if key_path.exists() and not overwrite:
        raise GradabilityError(
            f"{key_path} exists. Ratings made on its page would not match a rebuilt key, so "
            "pass --overwrite to replace it."
        )
    tables = seed_set_loss_tables(set_dir, disease)
    table = mean_loss_table(tables)
    selection = blind_selection(table, seed=seed, n_costly=n_costly, n_contrast=n_contrast)
    missing = [path for path in selection["image_path"] if not Path(path).exists()]
    if missing:
        raise GradabilityError(
            f"{len(missing)} of the {len(selection)} images are missing, for example "
            f"{missing[0]}. The page reads the SLO images at the paths in the per-image "
            "loss files."
        )
    identifier = page_id(selection)
    images = [
        {"id": row.anonymous_id, "src": image_data_uri(Path(row.image_path))}
        for row in selection.itertuples()
    ]
    costly = costliest_first(table["loss"]).index[:n_costly]
    feasibility = contrast_feasibility(table, costly, n_contrast)

    out_dir.mkdir(parents=True, exist_ok=True)
    page_path = out_dir / PAGE_FILENAME.format(disease=disease)
    page_path.write_text(rating_page_html(images, identifier, disease, definition))
    probability_columns = [c for c in selection.columns if c.startswith("probability_")]
    key = selection[["anonymous_id", "sample_id", "set", "label", "predicted", "loss"]]
    key = key.rename(columns={"loss": "mean_loss", "predicted": "mean_predicted"})
    for column in probability_columns:
        key[f"mean_{column}"] = selection[column]
    key.insert(0, "page_id", identifier)
    key.to_csv(key_path, index=False)
    selection_path = out_dir / SELECTION_FILENAME.format(disease=disease)
    record = {
        "page_id": identifier,
        "set_dir": str(Path(set_dir).resolve()),
        "disease": disease,
        "n_models": len(tables),
        "n_images": len(table),
        "seed": seed,
        "n_costly": n_costly,
        "n_contrast": n_contrast,
        "definition": definition,
        "costly_rule": "highest loss averaged over the model seeds",
        "contrast_rule": "random draw, outside the costly set, from the cheaper half of each "
        "label by the loss averaged over the model seeds",
        "costly_label_counts": count_dict(feasibility.costly_labels.value_counts()),
        "contrast_label_counts": count_dict(feasibility.needed),
        "eligible_available_label_counts": count_dict(feasibility.available),
    }
    selection_path.write_text(json.dumps(record, indent=2) + "\n")
    return [page_path, key_path, selection_path]


def count_dict(counts: pd.Series) -> dict[str, int]:
    """A label count series as a JSON object with the labels as text keys."""
    return {str(label): int(count) for label, count in counts.sort_index().items()}


@dataclass(frozen=True)
class GradabilityAnalysis:
    """The ratings of one page joined with its key, and Fisher's exact test.

    `counts` has one row per set and one column per rating, plus `total`. The test compares
    ungradable against every other rating, so unsure counts with gradable in it.
    """

    counts: pd.DataFrame
    odds_ratio: float
    p_value: float
    alternative: str

    def test_table(self) -> pd.DataFrame:
        """The one-row test result, with the counts it used and how unsure was handled."""
        costly, contrast = self.counts.loc[COSTLY_SET], self.counts.loc[CONTRAST_SET]
        return pd.DataFrame(
            [
                {
                    "costly_ungradable": costly["ungradable"],
                    "costly_total": costly["total"],
                    "contrast_ungradable": contrast["ungradable"],
                    "contrast_total": contrast["total"],
                    "costly_unsure": costly["unsure"],
                    "contrast_unsure": contrast["unsure"],
                    "unsure_handling": "counted with gradable, as not ungradable",
                    "odds_ratio": self.odds_ratio,
                    "p_value": self.p_value,
                    "alternative": self.alternative,
                }
            ]
        )

    def summary_lines(self) -> list[str]:
        """The counts and the test, as the lines the command prints."""
        lines = ["Ratings per set (one rater's judgement of image quality, not a grading):"]
        lines += ["  " + line for line in self.counts.to_string().splitlines()]
        costly, contrast = self.counts.loc[COSTLY_SET], self.counts.loc[CONTRAST_SET]
        lines.append(
            f"Unsure: {costly['unsure']} costly and {contrast['unsure']} contrast images, "
            "counted with gradable in the test (ungradable against the rest)."
        )
        lines.append(
            f"Fisher's exact test ({self.alternative}): odds ratio {self.odds_ratio:.3g}, "
            f"p = {self.p_value:.3g}"
        )
        return lines


def read_ratings(path: Path) -> pd.DataFrame:
    """Read a ratings CSV downloaded from the page, with IDs and ratings as text."""
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def read_key(path: Path) -> pd.DataFrame:
    """Read a key CSV written by `build_rating_page`, with IDs as text."""
    return pd.read_csv(path, dtype={"page_id": str, "anonymous_id": str, "sample_id": str})


def analyse_ratings(
    ratings: pd.DataFrame, key: pd.DataFrame, alternative: str = "two-sided"
) -> GradabilityAnalysis:
    """Join `ratings` with `key` and test whether the costly set has more ungradable images.

    The ratings must come from the page of this key (the same `page_id`) and rate every
    image of it with one of `RATINGS`, so that the count is complete. Fisher's exact test
    (scipy) is applied to the 2 x 2 table of set by ungradable or not. Unsure is counted
    separately in `counts` and with gradable in the test, so the test asks whether images
    were judged clearly ungradable. `alternative` is passed on to `scipy.stats.fisher_exact`,
    where `greater` asks whether the costly set has the higher odds of ungradable.
    """
    expected_id = str(key["page_id"].iloc[0])
    found_ids = set(ratings["page_id"])
    if found_ids != {expected_id}:
        raise GradabilityError(
            f"The ratings come from page {', '.join(sorted(found_ids))}, but the key belongs "
            f"to page {expected_id}."
        )
    if ratings["anonymous_id"].duplicated().any():
        raise GradabilityError("The ratings list an image more than once.")
    joined = key.merge(ratings[["anonymous_id", "rating"]], on="anonymous_id", how="left")
    unknown = set(ratings["anonymous_id"]) - set(key["anonymous_id"])
    if unknown:
        raise GradabilityError(f"The ratings name {len(unknown)} images that the key lacks.")
    unrated = joined["rating"].isna() | (joined["rating"] == "")
    if unrated.any():
        raise GradabilityError(
            f"{int(unrated.sum())} of the {len(joined)} images have no rating. Rate every "
            "image on the page before the analysis."
        )
    invalid = set(joined["rating"]) - set(RATINGS)
    if invalid:
        raise GradabilityError(f"Unknown ratings {sorted(invalid)}, expected one of {RATINGS}.")
    counts = (
        pd.crosstab(joined["set"], joined["rating"])
        .reindex(index=[COSTLY_SET, CONTRAST_SET], columns=list(RATINGS), fill_value=0)
        .astype(int)
    )
    counts["total"] = counts[list(RATINGS)].sum(axis=1)
    counts.index.name = "set"
    counts.columns.name = None
    ungradable = counts["ungradable"]
    table = np.column_stack([ungradable, counts["total"] - ungradable])
    result = fisher_exact(table, alternative=alternative)
    return GradabilityAnalysis(counts, float(result.statistic), float(result.pvalue), alternative)


def write_analysis(
    set_dir: Path,
    disease: str,
    ratings_path: Path,
    out_dir: Path | None = None,
    alternative: str = "two-sided",
) -> tuple[GradabilityAnalysis, list[Path]]:
    """Analyse a ratings CSV against the key in `out_dir` and write the counts and test."""
    out_dir = gradability_dir(set_dir, disease) if out_dir is None else Path(out_dir)
    key_path = out_dir / KEY_FILENAME.format(disease=disease)
    if not key_path.exists():
        raise GradabilityError(f"No key at {key_path}. Build the rating page first.")
    analysis = analyse_ratings(read_ratings(ratings_path), read_key(key_path), alternative)
    counts_path = out_dir / COUNTS_FILENAME.format(disease=disease)
    analysis.counts.to_csv(counts_path)
    test_path = out_dir / TEST_FILENAME.format(disease=disease)
    analysis.test_table().to_csv(test_path, index=False)
    return analysis, [counts_path, test_path]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("build", help="Build the blind rating page of one disease")
    analyse = commands.add_parser("analyse", help="Join a ratings CSV with its key and test")
    for command in (build, analyse):
        command.add_argument("set_dir", type=Path, help="Directory of a multi-seed set")
        command.add_argument("disease", help="Disease of the page, for example dr or glaucoma")
        command.add_argument(
            "--out-dir",
            type=Path,
            default=None,
            help="Directory of the page and its key (default <set_dir>/gradability/<disease>)",
        )
    build.add_argument(
        "--definition",
        default=DEFAULT_DEFINITION,
        help="The one-line definition of the scale shown on the page",
    )
    build.add_argument(
        "--seed",
        type=int,
        default=GRADABILITY_SEED,
        help=f"Seed of the contrast draw and the shuffle (default {GRADABILITY_SEED})",
    )
    build.add_argument(
        "--costly-size", type=int, default=N_COSTLY, help=f"Costly images (default {N_COSTLY})"
    )
    build.add_argument(
        "--contrast-size",
        type=int,
        default=N_CONTRAST,
        help=f"Contrast images (default {N_CONTRAST})",
    )
    build.add_argument("--overwrite", action="store_true", help="Replace an existing key")
    analyse.add_argument("ratings", type=Path, help="Ratings CSV downloaded from the page")
    analyse.add_argument(
        "--alternative",
        choices=("two-sided", "greater", "less"),
        default="two-sided",
        help="Alternative of Fisher's exact test (default two-sided)",
    )
    args = parser.parse_args(argv)
    try:
        if args.command == "build":
            if args.definition.startswith(PLACEHOLDER_PREFIX):
                print("Warning: the page shows the placeholder definition. Pass --definition.")
            written = build_rating_page(
                args.set_dir,
                args.disease,
                args.out_dir,
                args.definition,
                args.seed,
                args.costly_size,
                args.contrast_size,
                args.overwrite,
            )
            record = json.loads(written[2].read_text())
            print(
                f"Wrote the rating page of {args.disease} with {args.costly_size} costly and "
                f"{args.contrast_size} contrast images (seed {args.seed}, page "
                f"{record['page_id']}):"
            )
            print(f"  page: {written[0]}\n  key (do not open before rating): {written[1]}")
            print(f"  selection: {written[2]}")
        else:
            analysis, written = write_analysis(
                args.set_dir, args.disease, args.ratings, args.out_dir, args.alternative
            )
            print("\n".join(analysis.summary_lines()))
            print(f"Wrote {', '.join(str(path) for path in written)}")
    except GradabilityError as error:
        raise SystemExit(f"error: {error}") from error


# The rating page. It runs offline from file://, keeps every rating in localStorage under a
# key named by the page ID (file:// pages may share one storage), and downloads the ratings
# as a CSV of page_id, anonymous_id and rating, one row per image, unrated ones empty.
PAGE_TEMPLATE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>__TITLE__</title>
<style>
  :root { color-scheme: dark; --bg: #111; --panel: #1d1d1d; --text: #eee; --muted: #aaa;
          --accent: #4c8dff; --border: #333; }
  * { box-sizing: border-box; }
  body { margin: 0; background: var(--bg); color: var(--text);
         font: 15px/1.4 system-ui, -apple-system, sans-serif; display: flex;
         flex-direction: column; height: 100vh; }
  header, footer { padding: 8px 16px; background: var(--panel); display: flex;
                   flex-wrap: wrap; gap: 8px 16px; align-items: center; }
  header { border-bottom: 1px solid var(--border); }
  footer { border-top: 1px solid var(--border); justify-content: center; }
  #definition { flex: 1 1 100%; font-weight: 600; }
  #progress, #status { color: var(--muted); }
  #status.warn { color: #ffb347; }
  main { flex: 1; min-height: 0; display: flex; align-items: center; justify-content: center;
         padding: 8px; }
  #image { max-width: 100%; max-height: 100%; object-fit: contain; }
  #done { display: none; text-align: center; }
  button { font: inherit; color: var(--text); background: #2a2a2a;
           border: 1px solid var(--border); border-radius: 6px; padding: 8px 14px;
           cursor: pointer; }
  button:hover { border-color: var(--accent); }
  button.chosen { background: var(--accent); border-color: var(--accent); color: #fff; }
  kbd { font: 12px ui-monospace, monospace; border: 1px solid var(--muted);
        border-radius: 3px; padding: 0 4px; margin-right: 4px; }
</style>
</head>
<body>
<header>
  <div id="definition"></div>
  <span id="imageId"></span>
  <span id="progress"></span>
  <span id="status"></span>
  <button id="download" type="button">Download ratings CSV</button>
</header>
<main>
  <img id="image" alt="Fundus image to rate">
  <div id="done">
    <p>Every image is rated. Download the ratings CSV and keep it with the key.</p>
  </div>
</main>
<footer>
  <button id="back" type="button"><kbd>&larr;</kbd>Back</button>
  <button data-rating="gradable" type="button"><kbd>1</kbd>Gradable</button>
  <button data-rating="ungradable" type="button"><kbd>2</kbd>Ungradable</button>
  <button data-rating="unsure" type="button"><kbd>3</kbd>Unsure</button>
  <button id="forward" type="button">Next<kbd style="margin:0 0 0 4px">&rarr;</kbd></button>
</footer>
<script id="page-data" type="application/json">__PAGE_DATA__</script>
<script>
(function () {
  "use strict";
  var page = JSON.parse(document.getElementById("page-data").textContent);
  var storageKey = "gradability-ratings-" + page.pageId;
  var images = page.images;
  var ratings = loadRatings();
  var index = firstUnrated();
  var showingDone = ratedCount() === images.length;

  function loadRatings() {
    var stored = {};
    try {
      var raw = window.localStorage.getItem(storageKey);
      stored = raw ? JSON.parse(raw) : {};
    } catch (error) {
      stored = {};
    }
    var clean = {};
    images.forEach(function (image) {
      if (stored && page.ratings.indexOf(stored[image.id]) >= 0) {
        clean[image.id] = stored[image.id];
      }
    });
    return clean;
  }

  function saveRatings() {
    var status = document.getElementById("status");
    try {
      window.localStorage.setItem(storageKey, JSON.stringify(ratings));
      status.textContent = "Saved in this browser";
      status.className = "";
    } catch (error) {
      status.textContent = "Autosave unavailable: download the CSV before closing";
      status.className = "warn";
    }
  }

  function ratedCount() {
    return images.filter(function (image) { return ratings[image.id]; }).length;
  }

  function firstUnrated() {
    for (var i = 0; i < images.length; i++) {
      if (!ratings[images[i].id]) { return i; }
    }
    return images.length - 1;
  }

  function render() {
    var image = images[index];
    var done = showingDone && ratedCount() === images.length;
    document.getElementById("image").style.display = done ? "none" : "";
    document.getElementById("done").style.display = done ? "block" : "none";
    document.getElementById("image").src = image.src;
    document.getElementById("imageId").textContent = done ? "" : image.id;
    document.getElementById("progress").textContent =
      "Image " + (index + 1) + " of " + images.length + ", " + ratedCount() + " rated";
    var buttons = document.querySelectorAll("button[data-rating]");
    for (var i = 0; i < buttons.length; i++) {
      var chosen = !done && buttons[i].getAttribute("data-rating") === ratings[image.id];
      buttons[i].className = chosen ? "chosen" : "";
    }
  }

  function rate(rating) {
    if (showingDone) { return; }
    ratings[images[index].id] = rating;
    saveRatings();
    if (index < images.length - 1) {
      index += 1;
    } else if (ratedCount() === images.length) {
      showingDone = true;
    }
    render();
  }

  function back() {
    if (showingDone) {
      showingDone = false;
    } else if (index > 0) {
      index -= 1;
    }
    render();
  }

  function forward() {
    if (index < images.length - 1 && ratings[images[index].id]) {
      index += 1;
    } else if (ratedCount() === images.length) {
      showingDone = true;
    }
    render();
  }

  function download() {
    var lines = ["page_id,anonymous_id,rating"];
    images.forEach(function (image) {
      lines.push([page.pageId, image.id, ratings[image.id] || ""].join(","));
    });
    var blob = new Blob([lines.join("\\n") + "\\n"], { type: "text/csv" });
    var link = document.createElement("a");
    link.href = URL.createObjectURL(blob);
    link.download = "gradability_ratings_" + page.disease + ".csv";
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
    setTimeout(function () { URL.revokeObjectURL(link.href); }, 1000);
  }

  document.getElementById("definition").textContent = page.definition;
  document.getElementById("download").addEventListener("click", download);
  document.getElementById("back").addEventListener("click", back);
  document.getElementById("forward").addEventListener("click", forward);
  var ratingButtons = document.querySelectorAll("button[data-rating]");
  for (var i = 0; i < ratingButtons.length; i++) {
    ratingButtons[i].addEventListener("click", function (event) {
      rate(event.currentTarget.getAttribute("data-rating"));
    });
  }
  document.addEventListener("keydown", function (event) {
    if (event.ctrlKey || event.metaKey || event.altKey) { return; }
    var keys = { "1": page.ratings[0], "2": page.ratings[1], "3": page.ratings[2] };
    if (keys[event.key]) {
      rate(keys[event.key]);
    } else if (event.key === "ArrowLeft" || event.key === "Backspace") {
      back();
    } else if (event.key === "ArrowRight") {
      forward();
    } else {
      return;
    }
    event.preventDefault();
  });
  render();
})();
</script>
</body>
</html>
"""


if __name__ == "__main__":
    main()
