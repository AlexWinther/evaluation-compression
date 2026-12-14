import pandas as pd
import pytest

from active_testing_benchmark.experiments.cross_disease_overlap import (
    attribute_agreement,
    shared_patients,
    split_crosstab,
)


def metadata(rows: list[tuple[str, str, str]]) -> pd.DataFrame:
    """Build a small FairVision-like metadata table from (filename, age, use) rows."""
    return pd.DataFrame(
        {
            "filename": [filename for filename, _, _ in rows],
            "age": [age for _, age, _ in rows],
            "gender": "female",
            "race": "white",
            "ethnicity": "non-hispanic",
            "language": "english",
            "maritalstatus": "single",
            "use": [use for _, _, use in rows],
        }
    )


@pytest.fixture
def overlap_table() -> pd.DataFrame:
    # Two patients are in both cohorts, one only in DR, one only in glaucoma, and one only in a
    # different dataset.
    return pd.DataFrame(
        {
            "harvard30kdr": ["data_00001.npz", "data_00002.npz", "data_00003.npz", None, None],
            "harvard30kamd": [None, "data_00009.npz", None, None, None],
            "harvard30kglaucoma": [
                "data_00005.npz",
                "data_00004.npz",
                None,
                "data_00001.npz",
                None,
            ],
            "fairclip": [None, None, None, None, "data_00001.npz"],
        }
    )


@pytest.fixture
def dr_metadata() -> pd.DataFrame:
    return metadata(
        [
            ("data_00001.npz", "60.5", "test"),
            ("data_00002.npz", "70.0", "training"),
            ("data_00003.npz", "50.0", "validation"),
        ]
    )


@pytest.fixture
def glaucoma_metadata() -> pd.DataFrame:
    return metadata(
        [
            ("data_00001.npz", "40.0", "training"),
            ("data_00004.npz", "68.0", "test"),
            ("data_00005.npz", "60.5", "test"),
        ]
    )


def test_shared_patients_links_only_patients_in_both_cohorts(
    overlap_table, dr_metadata, glaucoma_metadata
):
    linked = shared_patients(overlap_table, "dr", "glaucoma", dr_metadata, glaucoma_metadata)

    assert list(zip(linked.filename_dr, linked.filename_glaucoma, strict=True)) == [
        ("data_00001.npz", "data_00005.npz"),
        ("data_00002.npz", "data_00004.npz"),
    ]
    assert linked.use_dr.tolist() == ["test", "training"]
    assert linked.use_glaucoma.tolist() == ["test", "test"]


def test_shared_patients_rejects_files_missing_from_metadata(overlap_table, glaucoma_metadata):
    incomplete_dr_metadata = metadata([("data_00001.npz", "60.5", "test")])

    with pytest.raises(ValueError, match="dr files are missing"):
        shared_patients(overlap_table, "dr", "glaucoma", incomplete_dr_metadata, glaucoma_metadata)


def test_split_crosstab_keeps_empty_splits_and_totals(
    overlap_table, dr_metadata, glaucoma_metadata
):
    linked = shared_patients(overlap_table, "dr", "glaucoma", dr_metadata, glaucoma_metadata)

    table = split_crosstab(linked, "dr", "glaucoma")

    assert table.loc["test", "test"] == 1
    assert table.loc["training", "test"] == 1
    assert table.loc["validation", "validation"] == 0
    assert table.loc["total", "total"] == 2


def test_attribute_agreement_separates_age_from_fixed_attributes(
    overlap_table, dr_metadata, glaucoma_metadata
):
    linked = shared_patients(overlap_table, "dr", "glaucoma", dr_metadata, glaucoma_metadata)

    agreement = attribute_agreement(linked, "dr", "glaucoma")

    assert agreement["age"] == 0.5
    assert agreement["gender"] == 1.0
