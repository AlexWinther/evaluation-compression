"""Count the patients shared by two FairVision cohorts, using the dataset authors' table.

FairVision has no patient identifier across its cohorts and numbers the files of each disease
separately, so the cohorts cannot be linked from the metadata alone. The dataset authors publish
a separate patient-level table on Hugging Face, ``harvardairobotics/PatientOverlap``, that links
the files of the same patient across eight of their datasets, including the three FairVision
cohorts. Each row is one patient, each column one dataset, and a cell holds that patient's file,
for example ``data_06918.npz``, or is empty. The table does not record which eye or visit an
image comes from.

This script downloads a pinned revision of that table, joins the shared patients of two cohorts
to the local ``metadata.csv`` of each, and prints how they fall across the official splits. The
thesis appendix on the cohort overlap reports these numbers. It reads only metadata, so it needs
no images and starts no image download.
"""

from __future__ import annotations

from pathlib import Path
import shutil

from huggingface_hub import hf_hub_download
import pandas as pd
import typer

from active_testing_benchmark.config import FAIRVISION_PROTECTED_ATTRIBUTES, RAW_DATA_DIR

PATIENT_OVERLAP_REPO_ID = "harvardairobotics/PatientOverlap"
# The table was first published on 2 December 2026 and changed the next day. Pinning the commit
# keeps the reported counts reproducible if the authors update the table again.
PATIENT_OVERLAP_REVISION = "445abf79e0f2519ea5b0365e9843d9c3452aef12"
PATIENT_OVERLAP_FILENAME = "patient_level_overlap_aross_datasets.csv"

# Column of each FairVision cohort in the overlap table, keyed by the local disease folder name.
COHORT_COLUMNS = {
    "amd": "harvard30kamd",
    "dr": "harvard30kdr",
    "glaucoma": "harvard30kglaucoma",
}
SPLIT_ORDER = ["training", "validation", "test"]

app = typer.Typer(add_completion=False, help=__doc__)


def download_patient_overlap(destination: Path) -> Path:
    """Download the pinned overlap table through Hugging Face's cache and copy it unchanged."""
    cached_path = Path(
        hf_hub_download(
            repo_id=PATIENT_OVERLAP_REPO_ID,
            repo_type="dataset",
            filename=PATIENT_OVERLAP_FILENAME,
            revision=PATIENT_OVERLAP_REVISION,
        )
    )
    destination.mkdir(parents=True, exist_ok=True)
    table_path = destination / PATIENT_OVERLAP_FILENAME
    shutil.copy2(cached_path, table_path)
    return table_path


def shared_patients(
    overlap_table: pd.DataFrame,
    first_disease: str,
    second_disease: str,
    first_metadata: pd.DataFrame,
    second_metadata: pd.DataFrame,
) -> pd.DataFrame:
    """Return one row per patient who has a file in both cohorts, with both metadata records.

    Metadata columns carry the disease name as a suffix, for example ``use_dr`` and
    ``use_glaucoma``. The join is strict: every linked file must exist in its cohort's metadata,
    so a mismatch between the table and the local data fails loudly instead of being dropped.
    """
    first_column = COHORT_COLUMNS[first_disease]
    second_column = COHORT_COLUMNS[second_disease]
    in_both = overlap_table[first_column].notna() & overlap_table[second_column].notna()
    pairs = overlap_table.loc[in_both, [first_column, second_column]].rename(
        columns={first_column: "filename_first", second_column: "filename_second"}
    )

    linked = pairs.merge(
        first_metadata.add_suffix(f"_{first_disease}"),
        left_on="filename_first",
        right_on=f"filename_{first_disease}",
        how="left",
        validate="one_to_one",
    ).merge(
        second_metadata.add_suffix(f"_{second_disease}"),
        left_on="filename_second",
        right_on=f"filename_{second_disease}",
        how="left",
        validate="one_to_one",
    )
    for disease in (first_disease, second_disease):
        missing = linked[f"use_{disease}"].isna()
        if missing.any():
            raise ValueError(
                f"{int(missing.sum())} linked {disease} files are missing from its metadata"
            )
    return linked.drop(columns=["filename_first", "filename_second"]).reset_index(drop=True)


def split_crosstab(linked: pd.DataFrame, first_disease: str, second_disease: str) -> pd.DataFrame:
    """Count shared patients by the official split of each cohort, with row and column totals."""
    table = pd.crosstab(
        pd.Categorical(linked[f"use_{first_disease}"], categories=SPLIT_ORDER),
        pd.Categorical(linked[f"use_{second_disease}"], categories=SPLIT_ORDER),
        rownames=[first_disease],
        colnames=[second_disease],
        dropna=False,
        margins=True,
        margins_name="total",
    )
    return table


def attribute_agreement(
    linked: pd.DataFrame, first_disease: str, second_disease: str
) -> dict[str, float]:
    """Return the share of shared patients whose two records agree on each attribute.

    This checks the table against the metadata. The non-age attributes should always agree for
    the same patient, while age differs when the two images were taken at different visits.
    """
    return {
        attribute: float(
            (
                linked[f"{attribute}_{first_disease}"] == linked[f"{attribute}_{second_disease}"]
            ).mean()
        )
        for attribute in FAIRVISION_PROTECTED_ATTRIBUTES
    }


@app.command()
def main(
    first_disease: str = typer.Option("dr", "--first", help="First cohort: amd, dr or glaucoma."),
    second_disease: str = typer.Option(
        "glaucoma", "--second", help="Second cohort: amd, dr or glaucoma."
    ),
    fairvision_dir: Path = typer.Option(  # noqa: B008 - Typer declares CLI options as defaults.
        RAW_DATA_DIR / "fairvision", "--fairvision-dir", help="Directory with disease folders."
    ),
    overlap_dir: Path = typer.Option(  # noqa: B008 - Typer declares CLI options as defaults.
        RAW_DATA_DIR / "patient_overlap", "--overlap-dir", help="Where to store the table."
    ),
    pairs_output: Path | None = typer.Option(  # noqa: B008 - Typer declares CLI options as defaults.
        None, "--pairs-output", help="Optional CSV path for the list of shared patients."
    ),
) -> None:
    """Print how many patients two FairVision cohorts share, overall and by official split."""
    for disease in (first_disease, second_disease):
        if disease not in COHORT_COLUMNS:
            raise typer.BadParameter(f"unknown cohort {disease!r}")
    if first_disease == second_disease:
        raise typer.BadParameter("choose two different cohorts")

    table_path = download_patient_overlap(overlap_dir)
    overlap_table = pd.read_csv(table_path, dtype=str)
    metadata = {
        disease: pd.read_csv(fairvision_dir / disease / "metadata.csv", dtype=str)
        for disease in (first_disease, second_disease)
    }
    linked = shared_patients(
        overlap_table,
        first_disease,
        second_disease,
        metadata[first_disease],
        metadata[second_disease],
    )

    typer.echo(f"PatientOverlap revision {PATIENT_OVERLAP_REVISION[:7]} ({table_path})")
    typer.echo(f"Patients in both {first_disease} and {second_disease}: {len(linked)}")
    typer.echo("\nShared patients by official split (rows first cohort, columns second):")
    typer.echo(split_crosstab(linked, first_disease, second_disease).to_string())
    typer.echo("\nShare of shared patients whose records agree:")
    for attribute, share in attribute_agreement(linked, first_disease, second_disease).items():
        typer.echo(f"  {attribute:<14} {share:.1%}")

    if pairs_output is not None:
        pairs_output.parent.mkdir(parents=True, exist_ok=True)
        linked.to_csv(pairs_output, index=False)
        typer.echo(f"\nWrote the shared patients to {pairs_output}")


if __name__ == "__main__":
    app()
