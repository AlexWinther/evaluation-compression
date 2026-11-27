import json

import pytest

from active_testing_benchmark.experiments import suite_invocation


def start_suite(results_dir, *extra):
    suite_invocation.main(
        [
            "start",
            "--results-dir",
            str(results_dir),
            "--seed",
            "42",
            "--git-commit",
            "abc123",
            "--protocol",
            "development",
            "--argument",
            "repetitions=2",
            "--argument",
            "budget=10",
            "--disease",
            "dr",
            "--disease",
            "glaucoma",
            "--setting",
            "resnet_ensemble resnet_ensemble 0",
            "--setting",
            "noisy_oracle noisy_oracle 0.075",
            *extra,
        ]
    )


def test_start_describes_the_suite_before_any_run(tmp_path):
    results_dir = tmp_path / "suite"

    start_suite(results_dir, "--", "--no-ase-refits", "--max-epochs", "1")

    invocation = json.loads((results_dir / "invocation.json").read_text())
    assert invocation == {
        "recipe": "thesis-experiments-dev",
        "seed": 42,
        "arguments": {"repetitions": "2", "budget": "10"},
        "extra_flags": ["--no-ase-refits", "--max-epochs", "1"],
        "git_commit": "abc123",
        "protocol": "development",
        "expected_settings": [
            {
                "disease": "dr",
                "surrogate_kind": "resnet_ensemble",
                "proxy_kind": "resnet_ensemble",
                "oracle_noise": 0.0,
            },
            {
                "disease": "dr",
                "surrogate_kind": "noisy_oracle",
                "proxy_kind": "noisy_oracle",
                "oracle_noise": 0.075,
            },
            {
                "disease": "glaucoma",
                "surrogate_kind": "resnet_ensemble",
                "proxy_kind": "resnet_ensemble",
                "oracle_noise": 0.0,
            },
            {
                "disease": "glaucoma",
                "surrogate_kind": "noisy_oracle",
                "proxy_kind": "noisy_oracle",
                "oracle_noise": 0.075,
            },
        ],
        "completed": False,
    }


def test_start_records_a_missing_seed_as_null(tmp_path):
    results_dir = tmp_path / "suite"

    suite_invocation.main(
        ["start", "--results-dir", str(results_dir), "--seed", "", "--git-commit", "abc123"]
        + ["--protocol", "development", "--disease", "dr", "--setting", "oracle oracle 0"]
    )

    invocation = json.loads((results_dir / "invocation.json").read_text())
    assert invocation["seed"] is None
    assert invocation["extra_flags"] == []


def test_start_refuses_a_directory_that_already_holds_files(tmp_path):
    results_dir = tmp_path / "suite"
    results_dir.mkdir()
    (results_dir / "old-run.json").write_text("{}")

    with pytest.raises(SystemExit, match="not empty"):
        start_suite(results_dir)

    assert not (results_dir / "invocation.json").exists()


def test_complete_marks_the_suite_completed(tmp_path):
    results_dir = tmp_path / "suite"
    start_suite(results_dir)
    (results_dir / "run.json").write_text("{}")

    suite_invocation.main(["complete", "--results-dir", str(results_dir)])

    invocation = json.loads((results_dir / "invocation.json").read_text())
    assert invocation["completed"] is True
    assert invocation["seed"] == 42
