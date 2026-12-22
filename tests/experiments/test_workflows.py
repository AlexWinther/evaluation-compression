from contextlib import nullcontext
from dataclasses import replace
import json
from types import SimpleNamespace
from zipfile import ZipFile

import mlflow
import numpy as np
import pandas as pd
import pytest
import torch
from torch import nn
from torch.utils.data import Dataset

from active_testing_benchmark import benchmark
from active_testing_benchmark.active_testing.surrogate import (
    RandomForestModule,
    update_random_forest_surrogates,
)
from active_testing_benchmark.experiments import at_benchmarking as experiment
from active_testing_benchmark.experiments import model_selection, utils
from active_testing_benchmark.modeling.registry import EXPERIMENT_NAMES
from active_testing_benchmark.modeling.train import TrainingConfig


class TinyData(Dataset):
    disease = "dr"

    def __init__(self, root_dir, split, count):
        self.classes = ["no", "yes"]
        self.root_dir = root_dir
        self.splits = {split}
        self.labels = np.arange(count) % 2
        self.sample_ids = [f"{split}-{index}" for index in range(count)]

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        label = int(self.labels[index])
        return {
            "image": nn.functional.one_hot(torch.tensor(label), 2).float(),
            "label": label,
            "subgroups": {"age_group": "<50" if index % 4 < 2 else "80+"},
        }


@pytest.fixture
def tiny_pipeline(tmp_path, monkeypatch):
    root = tmp_path / "fairvision" / "dr"
    root.mkdir(parents=True)
    (root / "metadata.csv").write_text("synthetic metadata\n")
    data = {
        "train": TinyData(root, "training", 40),
        "validation": TinyData(root, "validation", 16),
        "test": TinyData(root, "test", 16),
    }
    monkeypatch.setattr(experiment, "FairVisionData", lambda **kwargs: data[kwargs["split"]])
    monkeypatch.setattr(
        model_selection,
        "prepare_data",
        lambda **kwargs: SimpleNamespace(
            train=data["train"], test=data["validation"], classes=data["train"].classes
        ),
    )
    model_calls = []

    def create(model_type, out_dim, use_pretrained):
        model_calls.append((model_type, use_pretrained))
        return nn.Linear(2, out_dim)

    monkeypatch.setattr(utils, "create_model", create)
    monkeypatch.setattr(
        experiment,
        "fit_auxiliary_models",
        # Fixed stand-in modules, so ASE does not refit them during acquisition.
        lambda *args, **kwargs: SimpleNamespace(
            surrogates=(nn.Identity(), nn.Linear(2, 2)),
            proxy=nn.Identity(),
            seeds=(11, 12, 13),
            surrogate_kind="resnet_ensemble",
        ),
    )
    return {
        "training_config": TrainingConfig(max_epochs=2, batch_size=8, random_state=42),
        "device": "cpu",
        "output_dir": tmp_path / "results",
        "checkpoint_dir": tmp_path / "checkpoints",
    }, model_calls


# The final protocol defaults to drawn pools of 1,000 images, more than the tiny test split
# holds, so these tests pin the whole fixed pool and the old batch size for both protocols.
WHOLE_FIXED_POOL = {"pool_size": None, "budget": 16, "acquisition_batch_size": 25}


def runs_for(client, kind):
    experiment_id = client.get_experiment_by_name(EXPERIMENT_NAMES[kind]).experiment_id
    return [
        run
        for run in client.search_runs([experiment_id])
        if run.data.tags.get("run_role") != "parent"
    ]


@pytest.mark.parametrize("kind", ["model_selection", "AT_dev", "AT_final"])
def test_complete_experiments_log_live_metrics_checkpoints_and_provenance(
    local_mlflow, tiny_pipeline, monkeypatch, tmp_path, kind
):
    arguments, _ = tiny_pipeline
    if kind == "model_selection":
        model_selection.run_model_selection_experiment(**arguments)
    elif kind == "AT_dev":
        experiment.run_dev_experiment(**arguments, repetitions=2)
    else:
        monkeypatch.setattr("builtins.input", lambda prompt: "FINAL")
        experiment.run_final_experiment(**arguments, **WHOLE_FIXED_POOL, repetitions=2)
    runs = runs_for(local_mlflow, kind)
    if kind == "model_selection":
        parents = local_mlflow.search_runs(
            [runs[0].info.experiment_id], filter_string="tags.run_role = 'parent'"
        )
        assert len(parents) == 1
        assert parents[0].info.status == "FINISHED"
        assert parents[0].data.params["random_state"] == "42"
        assert "comparison.csv" in {
            artifact.path for artifact in local_mlflow.list_artifacts(parents[0].info.run_id)
        }
        assert all(run.data.tags["mlflow.parentRunId"] == parents[0].info.run_id for run in runs)
    assert len(runs) == (2 if kind == "model_selection" else 1)
    for run in runs:
        assert run.info.status == "FINISHED"
        assert run.data.tags["stage"] == "complete"
        assert run.data.params["random_state"] == "42"
        assert run.data.tags["training.source_run_id"] == run.info.run_id
        history = local_mlflow.get_metric_history(run.info.run_id, "training/train/loss")
        assert [metric.step for metric in history] == [1, 2]
        assert "evaluation/auc" in run.data.metrics
        assert "evaluation/age_group/_50/auc" in run.data.metrics
        checkpoint_path = local_mlflow.download_artifacts(
            run.info.run_id, f"checkpoints/{run.data.params['model_type']}.pt", str(tmp_path)
        )
        checkpoint = torch.load(checkpoint_path, weights_only=True)
        assert checkpoint["training_run_id"] == run.info.run_id
        assert checkpoint["config"]["random_state"] == 42
        assert len(checkpoint["history"]) == 2
        provenance_path = local_mlflow.download_artifacts(
            run.info.run_id, "provenance/source.zip", str(tmp_path)
        )
        with ZipFile(provenance_path) as archive:
            assert "active_testing_benchmark/experiments/at_benchmarking.py" in archive.namelist()
            assert all(name.endswith(".py") for name in archive.namelist())
        assert "datasets.json" in {
            item.path for item in local_mlflow.list_artifacts(run.info.run_id)
        }
        if kind != "model_selection":
            progress = local_mlflow.get_metric_history(
                run.info.run_id, "AT/age_group/UniformSampleMean/unweighted_cross_entropy/risk"
            )
            assert [metric.step for metric in progress] == [1, 2]
            assert len(local_mlflow.list_artifacts(run.info.run_id, "results")) == 2
            assert run.data.params["repetitions"] == "2"
            metadata = json.loads(next(arguments["output_dir"].glob("*.json")).read_text())
            assert metadata["mlflow_run_id"] == run.info.run_id
            assert "diagnostics/kossen_variance_gain" in run.data.metrics
            assert "kossen_variance_gain" in metadata["surrogate_diagnostics"]
    assert mlflow.active_run() is None


def test_reuse_keeps_original_training_lineage_and_skips_training(
    local_mlflow, tiny_pipeline, monkeypatch
):
    arguments, model_calls = tiny_pipeline
    model_selection.run_model_selection_experiment(**arguments)
    original_ids = {run.info.run_id for run in runs_for(local_mlflow, "model_selection")}
    model_calls.clear()
    monkeypatch.setattr(
        utils, "train_model", lambda *args, **kwargs: pytest.fail("Retrained reused model")
    )
    arguments["training_config"] = replace(arguments["training_config"], random_state=7)
    model_selection.run_model_selection_experiment(**arguments, reuse_trained_model=True)
    assert model_calls == [("resnet", False), ("efficientnet", False)]
    reused = [
        run
        for run in runs_for(local_mlflow, "model_selection")
        if run.info.run_id not in original_ids
    ]
    assert len(reused) == 2
    reused_parent_ids = {run.data.tags["mlflow.parentRunId"] for run in reused}
    original_parent_ids = {
        local_mlflow.get_run(run_id).data.tags["mlflow.parentRunId"] for run_id in original_ids
    }
    assert len(reused_parent_ids) == len(original_parent_ids) == 1
    assert reused_parent_ids.isdisjoint(original_parent_ids)
    for run in reused:
        assert run.data.params["random_state"] == "7"
        assert run.data.params["training.random_state"] == "42"
        assert run.data.params["reused_checkpoint"] == "True"
        assert run.data.tags["training.source_run_id"] in original_ids
        assert "training/train/loss" not in run.data.metrics
        assert "evaluation/auc" in run.data.metrics


def test_at_reuse_adopts_the_checkpoint_seed_and_rejects_a_different_one(
    local_mlflow, tiny_pipeline, monkeypatch
):
    arguments, _ = tiny_pipeline
    experiment.run_dev_experiment(**arguments, repetitions=1, track=False)
    monkeypatch.setattr(
        utils, "train_model", lambda *args, **kwargs: pytest.fail("Retrained reused model")
    )

    with pytest.raises(ValueError, match="does not match the seed 42"):
        experiment.run_dev_experiment(
            **{**arguments, "training_config": TrainingConfig(random_state=7)},
            repetitions=1,
            reuse_trained_model=True,
            track=False,
        )

    experiment.run_dev_experiment(
        **{**arguments, "training_config": None},
        repetitions=1,
        reuse_trained_model=True,
        track=False,
    )
    metadata = [json.loads(path.read_text()) for path in arguments["output_dir"].glob("*.json")]
    assert [item["configuration"]["seed"] for item in metadata] == [42, 42]


def test_at_reuse_records_the_recipe_of_the_checkpoint_not_the_request(
    local_mlflow, tiny_pipeline, monkeypatch
):
    arguments, _ = tiny_pipeline
    trained = replace(arguments["training_config"], lr_schedule="constant", max_epochs=1)
    experiment.run_dev_experiment(
        **{**arguments, "training_config": trained}, repetitions=1, track=False
    )
    monkeypatch.setattr(
        utils, "train_model", lambda *args, **kwargs: pytest.fail("Retrained reused model")
    )
    requested = replace(trained, lr_schedule="cosine", max_epochs=7, batch_size=3)
    experiment.run_dev_experiment(
        **{**arguments, "training_config": requested},
        repetitions=1,
        reuse_trained_model=True,
        track=False,
    )
    metadata = [json.loads(path.read_text()) for path in arguments["output_dir"].glob("*.json")]
    recorded = [item["configuration"]["training"] for item in metadata]
    assert [(r["lr_schedule"], r["max_epochs"], r["batch_size"]) for r in recorded] == [
        ("constant", 1, 8)
    ] * 2


@pytest.mark.parametrize("final", [False, True])
def test_cli_reuse_takes_the_seed_from_the_checkpoint(monkeypatch, tmp_path, final):
    experiment_name = "AT_final" if final else "AT_dev"
    checkpoint_path = tmp_path / experiment_name / "dr" / "resnet.pt"
    checkpoint_path.parent.mkdir(parents=True)
    torch.save({"config": {"random_state": 5}}, checkpoint_path)
    arguments = ["experiment", "--reuse-trained-model", "--checkpoint-dir", str(tmp_path)]
    monkeypatch.setattr("sys.argv", arguments + (["--FINAL"] if final else []))
    calls = []
    runner_name = "run_final_experiment" if final else "run_dev_experiment"
    monkeypatch.setattr(experiment, runner_name, lambda **kwargs: calls.append(kwargs) or {})

    experiment.main()

    assert calls[0]["training_config"].random_state == 5


@pytest.mark.parametrize("final", [False, True])
@pytest.mark.parametrize(
    "save_checkpoint,message", [(True, "does not match"), (False, "No checkpoint")]
)
def test_cli_reuse_rejects_a_conflicting_seed_or_missing_checkpoint(
    monkeypatch, tmp_path, capsys, final, save_checkpoint, message
):
    experiment_name = "AT_final" if final else "AT_dev"
    checkpoint_path = tmp_path / experiment_name / "dr" / "resnet.pt"
    if save_checkpoint:
        checkpoint_path.parent.mkdir(parents=True)
        torch.save({"config": {"random_state": 5}}, checkpoint_path)
    arguments = ["experiment", "--reuse-trained-model", "--checkpoint-dir", str(tmp_path)]
    arguments += ["--seed", "6"] + (["--FINAL"] if final else [])
    monkeypatch.setattr("sys.argv", arguments)
    monkeypatch.setattr("builtins.input", lambda prompt: pytest.fail("Prompted before failing"))
    runner_name = "run_final_experiment" if final else "run_dev_experiment"
    monkeypatch.setattr(experiment, runner_name, lambda **kwargs: pytest.fail("Ran experiment"))

    with pytest.raises(SystemExit) as error:
        experiment.main()

    assert error.value.code == 2
    assert message in capsys.readouterr().err


def test_cli_passes_checkpoint_selection_and_early_stopping(monkeypatch):
    arguments = ["experiment", "--checkpoint-metric", "validation_loss"]
    monkeypatch.setattr("sys.argv", arguments + ["--early-stopping-patience", "3"])
    calls = []
    monkeypatch.setattr(
        experiment, "run_dev_experiment", lambda **kwargs: calls.append(kwargs) or {}
    )

    experiment.main()

    assert calls[0]["training_config"].checkpoint_metric == "validation_loss"
    assert calls[0]["training_config"].early_stopping_patience == 3


def test_local_only_pipeline_creates_outputs_without_mlflow_runs(local_mlflow, tiny_pipeline):
    arguments, _ = tiny_pipeline
    model_selection.run_model_selection_experiment(**arguments, track=False)
    experiment.run_dev_experiment(**arguments, repetitions=1, track=False)
    assert (arguments["output_dir"] / "comparison.csv").exists()
    assert list(arguments["checkpoint_dir"].rglob("*.pt"))
    assert not local_mlflow.search_runs(
        [item.experiment_id for item in local_mlflow.search_experiments()]
    )


def test_final_cancellation_never_creates_run_or_reads_dataset(local_mlflow, monkeypatch):
    monkeypatch.setattr("builtins.input", lambda prompt: "no")
    monkeypatch.setattr(
        experiment, "FairVisionData", lambda **kwargs: pytest.fail("Read final dataset")
    )
    assert "CANCELED" in experiment.run_final_experiment()
    assert not runs_for(local_mlflow, "AT_final")


def test_pipeline_exception_marks_run_failed(local_mlflow, tiny_pipeline, monkeypatch):
    arguments, _ = tiny_pipeline

    def fail(*args, **kwargs):
        raise RuntimeError("training failed")

    monkeypatch.setattr(utils, "train_model", fail)
    with pytest.raises(RuntimeError, match="training failed"):
        experiment.run_dev_experiment(**arguments, repetitions=1)
    (run,) = runs_for(local_mlflow, "AT_dev")
    assert run.info.status == "FAILED"
    assert mlflow.active_run() is None


@pytest.mark.parametrize(
    "module,arguments,runner_name",
    [
        (experiment, [], "run_dev_experiment"),
        (model_selection, [], "run_model_selection_experiment"),
        (experiment, ["--FINAL"], "run_final_experiment"),
    ],
)
def test_cli_forwards_local_only_flag(monkeypatch, module, arguments, runner_name):
    calls = []
    monkeypatch.setattr("sys.argv", ["experiment", "--no-mlflow", "--seed", "0", *arguments])

    def run(**kwargs):
        calls.append(kwargs)
        return pd.DataFrame()

    monkeypatch.setattr(module, runner_name, run)
    module.main()
    assert calls[0]["track"] is False
    assert calls[0]["training_config"].random_state == 0


@pytest.mark.parametrize("final", [False, True])
def test_pipeline_refits_ase_and_records_custom_frequency(
    local_mlflow, tiny_pipeline, monkeypatch, final
):
    arguments, _ = tiny_pipeline

    def fit_auxiliary(dataset, holdout, classes, config, device, **kwargs):
        loader = torch.utils.data.DataLoader(dataset, batch_size=8)
        models = tuple(
            RandomForestModule(2, nn.Identity(), n_estimators=5, random_state=seed).fit(loader)
            for seed in (11, 12, 13)
        )
        return SimpleNamespace(surrogates=models[:2], proxy=models[2], seeds=(11, 12, 13))

    updates = []

    def update(models, X, y):
        updates.append(len(y))
        update_random_forest_surrogates(models, X, y)

    monkeypatch.setattr(experiment, "fit_auxiliary_models", fit_auxiliary)
    monkeypatch.setattr(benchmark, "update_random_forest_surrogates", update)
    monkeypatch.setattr("builtins.input", lambda prompt: "FINAL")
    runner = experiment.run_final_experiment if final else experiment.run_dev_experiment
    runner(**arguments, **WHOLE_FIXED_POOL, repetitions=1, ase_update_every=7)
    assert updates == [7, 14]
    (run,) = runs_for(local_mlflow, "AT_final" if final else "AT_dev")
    assert run.data.params["ase_update_every"] == "7"
    metadata = json.loads(next(arguments["output_dir"].glob("*.json")).read_text())
    assert metadata["configuration"]["ase_update_every"] == 7
    curves = pd.read_csv(next(arguments["output_dir"].glob("*.csv")))
    ase = curves[curves["method"] == "ActiveSurrogateEstimator"]
    assert ase["n_labels"].tolist() == [7, 14, 16]


@pytest.mark.parametrize("final", [False, True])
def test_pipeline_keeps_the_forests_fixed_without_ase_refits(
    local_mlflow, tiny_pipeline, monkeypatch, final
):
    arguments, _ = tiny_pipeline

    def fit_auxiliary(dataset, holdout, classes, config, device, **kwargs):
        loader = torch.utils.data.DataLoader(dataset, batch_size=8)
        models = tuple(
            RandomForestModule(2, nn.Identity(), n_estimators=5, random_state=seed).fit(loader)
            for seed in (11, 12, 13)
        )
        return SimpleNamespace(surrogates=models[:2], proxy=models[2], seeds=(11, 12, 13))

    updates = []

    def update(models, X, y):
        updates.append(len(y))
        update_random_forest_surrogates(models, X, y)

    monkeypatch.setattr(experiment, "fit_auxiliary_models", fit_auxiliary)
    monkeypatch.setattr(benchmark, "update_random_forest_surrogates", update)
    monkeypatch.setattr("builtins.input", lambda prompt: "FINAL")
    runner = experiment.run_final_experiment if final else experiment.run_dev_experiment
    runner(**arguments, **WHOLE_FIXED_POOL, repetitions=1, ase_refits=False)
    # With refits the Kossen schedule would refit after 5 and 10 of the 16 labels.
    assert updates == []
    (run,) = runs_for(local_mlflow, "AT_final" if final else "AT_dev")
    assert run.data.params["ase_refits"] == "none (fixed forests)"
    metadata = json.loads(next(arguments["output_dir"].glob("*.json")).read_text())
    assert metadata["configuration"]["ase_refits"] == "none (fixed forests)"
    assert metadata["configuration"]["ase_update_every"] is None


def test_final_derives_budget_and_batch_from_the_pool_and_runs_200_repetitions(
    tiny_pipeline, monkeypatch
):
    arguments, _ = tiny_pipeline
    monkeypatch.setattr("builtins.input", lambda prompt: "FINAL")
    experiment.run_final_experiment(**arguments, pool_size=10, track=False)
    metadata = json.loads(next(arguments["output_dir"].glob("*.json")).read_text())
    configuration = metadata["configuration"]
    assert configuration["pool_size"] == 10
    assert configuration["budget"] == 5
    assert configuration["acquisition_batch_size"] == 1
    assert configuration["repetitions"] == 200


def test_final_defaults_to_a_pool_of_1000_with_half_as_budget_and_1_percent_batches(
    tiny_pipeline, monkeypatch, tmp_path
):
    arguments, _ = tiny_pipeline
    root = tmp_path / "fairvision" / "dr"
    data = {
        "train": TinyData(root, "training", 40),
        "validation": TinyData(root, "validation", 16),
        "test": TinyData(root, "test", 1000),
    }
    monkeypatch.setattr(experiment, "FairVisionData", lambda **kwargs: data[kwargs["split"]])
    monkeypatch.setattr("builtins.input", lambda prompt: "FINAL")
    experiment.run_final_experiment(**arguments, repetitions=1, track=False)
    metadata = json.loads(next(arguments["output_dir"].glob("*.json")).read_text())
    configuration = metadata["configuration"]
    assert configuration["pool_size"] == 1000
    assert configuration["pool_sampling"] == "class_stratified"
    assert configuration["budget"] == 500
    assert configuration["acquisition_batch_size"] == 10


@pytest.mark.parametrize("final", [False, True])
@pytest.mark.parametrize("protected_attribute", [None, "race"])
def test_cli_forwards_protected_attribute(monkeypatch, final, protected_attribute):
    arguments = ["experiment", "--no-mlflow"]
    runner_name = "run_final_experiment" if final else "run_dev_experiment"
    if final:
        arguments.append("--FINAL")
    if protected_attribute is not None:
        arguments.extend(["--protected-attribute", protected_attribute])
    monkeypatch.setattr("sys.argv", arguments)
    calls = []
    monkeypatch.setattr(experiment, runner_name, lambda **kwargs: calls.append(kwargs) or {})

    experiment.main()

    assert calls[0]["protected_attribute"] == protected_attribute


@pytest.mark.parametrize("final", [False, True])
@pytest.mark.parametrize("attributes", [None, ("gender", "race")])
def test_cli_forwards_attributes(monkeypatch, final, attributes):
    arguments = ["experiment", "--no-mlflow"]
    runner_name = "run_final_experiment" if final else "run_dev_experiment"
    if final:
        arguments.append("--FINAL")
    if attributes is not None:
        arguments.extend(["--attributes", *attributes])
    monkeypatch.setattr("sys.argv", arguments)
    calls = []
    monkeypatch.setattr(experiment, runner_name, lambda **kwargs: calls.append(kwargs) or {})

    experiment.main()

    assert calls[0]["attributes"] == attributes


def test_cli_forwards_the_split_seed_to_development_runs_only(monkeypatch, capsys):
    calls = []
    monkeypatch.setattr(
        experiment, "run_dev_experiment", lambda **kwargs: calls.append(kwargs) or {}
    )

    monkeypatch.setattr("sys.argv", ["experiment", "--no-mlflow", "--split-seed", "7"])
    experiment.main()
    monkeypatch.setattr("sys.argv", ["experiment", "--no-mlflow"])
    experiment.main()

    assert calls[0]["split_seed"] == 7
    assert "split_seed" not in calls[1]

    monkeypatch.setattr("sys.argv", ["experiment", "--FINAL", "--split-seed", "7"])
    with pytest.raises(SystemExit) as error:
        experiment.main()
    assert error.value.code == 2
    assert "development runs only" in capsys.readouterr().err


def test_cli_rejects_raw_age_as_protected_attribute(monkeypatch, capsys):
    monkeypatch.setattr("sys.argv", ["experiment", "--protected-attribute", "age"])

    with pytest.raises(SystemExit) as error:
        experiment.main()

    assert error.value.code == 2
    assert "invalid choice: 'age'" in capsys.readouterr().err


class TinyDataset:
    disease = "dr"
    classes = ("no", "yes")

    def __init__(self, root_dir):
        self.root_dir = root_dir

    def __len__(self):
        return 4


def stub_experiment_stages(monkeypatch) -> dict:
    """Replace training, evaluation and the benchmark, recording the benchmark arguments."""
    checkpoint = {
        "config": {"random_state": 4},
        "history": [{"epoch": 1, "roc_auc": 0.75}],
        "training_seconds": 1.0,
    }
    metrics = {
        "subgroup_metrics": {
            "age": {"20": {"n": 2}},
            "gender": {"female": {"n": 2}},
            "race": {"unknown": {"n": 4}},
        }
    }
    benchmark_arguments = {}
    monkeypatch.setattr(experiment, "experiment_run", lambda *args, **kwargs: nullcontext(None))
    monkeypatch.setattr(experiment, "_train_or_load", lambda *args: (object(), checkpoint))
    monkeypatch.setattr(experiment, "evaluate_model", lambda *args: metrics)
    monkeypatch.setattr(experiment, "surrogate_diagnostics", lambda *args: {})
    monkeypatch.setattr(
        experiment,
        "fit_auxiliary_models",
        lambda *args, **kwargs: SimpleNamespace(surrogates=(), proxy=None, seeds=(1, 2, 3)),
    )

    def run_benchmark(**kwargs):
        benchmark_arguments.update(kwargs)
        return pd.DataFrame({"protected_attribute": kwargs["protected_columns"]})

    monkeypatch.setattr(experiment, "run_benchmark", run_benchmark)
    return benchmark_arguments


def run_stubbed_experiment(tmp_path, **kwargs):
    dataset = TinyDataset(tmp_path / "fairvision" / "dr")
    return experiment._run_experiment(
        dataset,
        dataset,
        dataset,
        TrainingConfig(random_state=4),
        "cpu",
        tmp_path / "checkpoint.pt",
        output_dir=tmp_path / "results",
        track=False,
        **kwargs,
    )


@pytest.mark.parametrize(
    "protected_attribute,expected_columns,should_reject",
    [(None, ("gender", "race"), False), ("race", ("gender", "race"), False), ("age", None, True)],
)
def test_run_experiment_selects_columns_for_benchmark_and_metadata(
    monkeypatch, tmp_path, protected_attribute, expected_columns, should_reject
):
    benchmark_arguments = stub_experiment_stages(monkeypatch)

    def run():
        return run_stubbed_experiment(tmp_path, protected_attribute=protected_attribute)

    if should_reject:
        with pytest.raises(ValueError, match="not available"):
            run()
        assert not benchmark_arguments
        return

    run()

    assert benchmark_arguments["protected_columns"] == expected_columns
    assert benchmark_arguments["stratification_attribute"] == protected_attribute
    metadata_path = next((tmp_path / "results").glob("*.json"))
    metadata = json.loads(metadata_path.read_text())
    assert metadata["configuration"]["protected_columns"] == list(expected_columns)
    assert metadata["configuration"]["stratification_attribute"] == protected_attribute


def test_run_experiment_restricts_the_benchmark_to_the_given_attributes(monkeypatch, tmp_path):
    benchmark_arguments = stub_experiment_stages(monkeypatch)

    run_stubbed_experiment(tmp_path, attributes=("race",))

    assert benchmark_arguments["protected_columns"] == ("race",)
    metadata = json.loads(next((tmp_path / "results").glob("*.json")).read_text())
    assert metadata["configuration"]["protected_columns"] == ["race"]


@pytest.mark.parametrize(
    "attributes,protected_attribute",
    [(("ethnicity",), None), (("race",), "gender")],
)
def test_run_experiment_rejects_attributes_it_cannot_use(
    monkeypatch, tmp_path, attributes, protected_attribute
):
    """An attribute missing from the data, or stratification on an attribute left out."""
    benchmark_arguments = stub_experiment_stages(monkeypatch)

    with pytest.raises(ValueError, match="not available"):
        run_stubbed_experiment(
            tmp_path, attributes=attributes, protected_attribute=protected_attribute
        )

    assert not benchmark_arguments


@pytest.mark.parametrize(
    "pool_size,budget,expected_pool,expected_budget,sampling",
    [
        (None, None, 4, 4, "fixed"),
        (3, None, 3, 3, "class_stratified"),
        (3, 2, 3, 2, "class_stratified"),
        (None, 2, 4, 2, "fixed"),
    ],
)
def test_run_experiment_forwards_the_pool_design_and_records_it(
    monkeypatch, tmp_path, pool_size, budget, expected_pool, expected_budget, sampling
):
    benchmark_arguments = stub_experiment_stages(monkeypatch)
    run_stubbed_experiment(tmp_path, pool_size=pool_size, budget=budget)
    # Without a pool size the benchmark keeps the frozen pool of the whole split.
    assert benchmark_arguments["pool_size"] == pool_size
    assert benchmark_arguments["budget"] == expected_budget
    metadata = json.loads(next((tmp_path / "results").glob("*.json")).read_text())
    assert metadata["configuration"]["pool_size"] == expected_pool
    assert metadata["configuration"]["budget"] == expected_budget
    assert metadata["configuration"]["pool_sampling"] == sampling


@pytest.mark.parametrize(
    "arguments,message",
    [({"pool_size": 5}, "pool_size"), ({"pool_size": 2, "budget": 3}, "budget")],
)
def test_run_experiment_rejects_a_pool_or_budget_beyond_the_split(
    monkeypatch, tmp_path, arguments, message
):
    benchmark_arguments = stub_experiment_stages(monkeypatch)
    with pytest.raises(ValueError, match=message):
        run_stubbed_experiment(tmp_path, **arguments)
    assert not benchmark_arguments


@pytest.mark.parametrize(
    "surrogate_kind,ase_refits,description",
    [
        ("forest", True, "kossen_schedule"),
        ("forest", False, "none (fixed forests)"),
        ("resnet_ensemble", True, "none (fixed deep ensemble)"),
        ("resnet_ensemble", False, "none (fixed deep ensemble)"),
        ("oracle", False, "none (fixed oracle)"),
    ],
)
def test_run_experiment_forwards_the_ase_refit_switch_and_records_it(
    monkeypatch, tmp_path, surrogate_kind, ase_refits, description
):
    benchmark_arguments = stub_experiment_stages(monkeypatch)
    run_stubbed_experiment(tmp_path, surrogate_kind=surrogate_kind, ase_refits=ase_refits)
    assert benchmark_arguments["ase_refits"] is ase_refits
    metadata = json.loads(next((tmp_path / "results").glob("*.json")).read_text())
    # The switch only affects the forests, the other surrogates are always fixed.
    assert metadata["configuration"]["ase_refits"] == description


def test_run_experiment_rejects_an_update_frequency_without_ase_refits(monkeypatch, tmp_path):
    benchmark_arguments = stub_experiment_stages(monkeypatch)
    with pytest.raises(ValueError, match="ase_update_every"):
        run_stubbed_experiment(tmp_path, ase_refits=False, ase_update_every=5)
    assert not benchmark_arguments


@pytest.mark.parametrize("final", [False, True])
def test_cli_forwards_pool_size_and_budget(monkeypatch, final):
    args = ["experiment", "--no-mlflow", "--pool-size", "1000", "--budget", "300"]
    monkeypatch.setattr("sys.argv", args + (["--FINAL"] if final else []))
    calls = []
    runner = "run_final_experiment" if final else "run_dev_experiment"
    monkeypatch.setattr(experiment, runner, lambda **kwargs: calls.append(kwargs) or {})
    experiment.main()
    assert (calls[0]["pool_size"], calls[0]["budget"]) == (1000, 300)


@pytest.mark.parametrize("final", [False, True])
def test_cli_forwards_the_output_dir(monkeypatch, tmp_path, final):
    args = ["experiment", "--no-mlflow", "--output-dir", str(tmp_path / "thesis")]
    monkeypatch.setattr("sys.argv", args + (["--FINAL"] if final else []))
    calls = []
    runner = "run_final_experiment" if final else "run_dev_experiment"
    monkeypatch.setattr(experiment, runner, lambda **kwargs: calls.append(kwargs) or {})
    experiment.main()
    assert calls[0]["output_dir"] == tmp_path / "thesis"


def test_cli_keeps_the_default_output_dir(monkeypatch):
    monkeypatch.setattr("sys.argv", ["experiment", "--no-mlflow"])
    calls = []
    monkeypatch.setattr(
        experiment, "run_dev_experiment", lambda **kwargs: calls.append(kwargs) or {}
    )
    experiment.main()
    assert calls[0]["output_dir"] == experiment.DEFAULT_OUTPUT_DIR


@pytest.mark.parametrize(
    "arguments,message",
    [
        (["--pool-size", "0"], "--pool-size must be positive"),
        (["--budget", "0"], "--budget must be positive"),
        (["--pool-size", "10", "--budget", "11"], "--budget cannot exceed --pool-size"),
    ],
)
def test_cli_rejects_invalid_pool_size_or_budget(monkeypatch, capsys, arguments, message):
    monkeypatch.setattr("sys.argv", ["experiment", *arguments])
    with pytest.raises(SystemExit) as error:
        experiment.main()
    assert error.value.code == 2
    assert message in capsys.readouterr().err


@pytest.mark.parametrize("final", [False, True])
@pytest.mark.parametrize("frequency", [None, 7])
def test_cli_forwards_ase_update_frequency(monkeypatch, final, frequency):
    args = ["experiment", "--no-mlflow"]
    if final:
        args += ["--FINAL"]
    if frequency is not None:
        args += ["--ase-update-every", str(frequency)]
    monkeypatch.setattr("sys.argv", args)
    calls = []
    runner = "run_final_experiment" if final else "run_dev_experiment"
    monkeypatch.setattr(experiment, runner, lambda **kwargs: calls.append(kwargs) or {})
    experiment.main()
    # Without a frequency, ASE refits on the retraining schedule of Kossen et al. (2021).
    assert calls[0]["ase_update_every"] == frequency


@pytest.mark.parametrize("frequency", [0, -1])
def test_cli_rejects_nonpositive_ase_update_frequency(monkeypatch, capsys, frequency):
    monkeypatch.setattr("sys.argv", ["experiment", "--ase-update-every", str(frequency)])
    with pytest.raises(SystemExit) as error:
        experiment.main()
    assert error.value.code == 2
    assert "--ase-update-every must be positive" in capsys.readouterr().err


@pytest.mark.parametrize("final", [False, True])
@pytest.mark.parametrize("disable_refits", [False, True])
def test_cli_forwards_the_ase_refit_switch(monkeypatch, final, disable_refits):
    args = ["experiment", "--no-mlflow"]
    if final:
        args += ["--FINAL"]
    if disable_refits:
        args += ["--no-ase-refits"]
    monkeypatch.setattr("sys.argv", args)
    calls = []
    runner = "run_final_experiment" if final else "run_dev_experiment"
    monkeypatch.setattr(experiment, runner, lambda **kwargs: calls.append(kwargs) or {})
    experiment.main()
    # Without the flag, ASE keeps refitting the forests on the Kossen schedule.
    assert calls[0]["ase_refits"] is not disable_refits


def test_cli_rejects_an_update_frequency_without_ase_refits(monkeypatch, capsys):
    arguments = ["experiment", "--no-ase-refits", "--ase-update-every", "5"]
    monkeypatch.setattr("sys.argv", arguments)
    monkeypatch.setattr(
        experiment, "run_dev_experiment", lambda **kwargs: pytest.fail("Ran experiment")
    )
    with pytest.raises(SystemExit) as error:
        experiment.main()
    assert error.value.code == 2
    message = capsys.readouterr().err
    assert "--ase-update-every cannot be combined with --no-ase-refits" in message


def test_loss_concentration_finds_the_share_of_loss_held_by_confident_errors():
    from active_testing_benchmark.experiments.pool_diagnostics import loss_concentration

    # Nineteen confident correct predictions and one confident error.
    labels = [0] * 19 + [1]
    images = torch.zeros(20, 2)
    images[:, 0] = 1.0
    dataset = [{"image": image, "label": label} for image, label in zip(images, labels)]

    class Confident(nn.Module):
        def forward(self, X):
            return 10 * X

    result = loss_concentration(Confident(), dataset, "cpu", batch_size=8, top_fraction=0.05)
    assert result["misclassified"] == 1
    assert result["top_misclassified"] == 1
    assert result["top_loss_share"] == pytest.approx(result["misclassified_loss_share"])
    assert result["top_loss_share"] > 0.9
    assert result["top_median_confidence"] > 0.99
    assert result["class_counts"] == [19, 1]


def test_per_image_losses_records_each_image_with_its_label_probabilities_and_loss(tmp_path):
    from active_testing_benchmark.experiments.per_image_losses import per_image_losses
    from active_testing_benchmark.reporting.loss_distribution import read_per_image_losses

    class EvaluationSource(Dataset):
        """Three images whose logits are the image itself: two correct, one error."""

        images = torch.tensor([[2.0, 0.0], [0.0, 1.0], [3.0, 0.0]])
        labels = [0, 1, 1]
        sample_ids = ["00007", "00012", "00031"]
        image_paths = [tmp_path / f"slo_fundus_{sample}.jpg" for sample in sample_ids]

        def __len__(self):
            return len(self.labels)

        def __getitem__(self, index):
            return {"image": self.images[index], "label": self.labels[index]}

    class Identity(nn.Module):
        def forward(self, X):
            return X

    table = per_image_losses(Identity(), EvaluationSource(), "cpu", batch_size=2)
    table.to_csv(tmp_path / "per_image_losses_dr.csv", index=False)
    table = read_per_image_losses(tmp_path / "per_image_losses_dr.csv")

    assert list(table.columns) == [
        "sample_id",
        "image_path",
        "label",
        "predicted",
        "probability_0",
        "probability_1",
        "loss",
    ]
    assert list(table["sample_id"]) == ["00007", "00012", "00031"]
    assert table["image_path"].iloc[2] == str(tmp_path / "slo_fundus_00031.jpg")
    assert list(table["label"]) == [0, 1, 1]
    assert list(table["predicted"]) == [0, 1, 0]
    # Softmax of the logits (3, 0): the error gives its true class 1 / (1 + e^3).
    assert table["probability_1"].iloc[2] == pytest.approx(1 / (1 + np.exp(3)))
    assert table["loss"].iloc[2] == pytest.approx(np.log(1 + np.exp(3)))
    assert table["loss"].iloc[1] == pytest.approx(np.log(1 + np.exp(-1)))


class ReplaySource:
    """Forty two-feature images, a quarter of them positive, with a gender and race each.

    The model under test is the identity, so an image's features are its logits.
    """

    sample_ids = [f"{index:05d}" for index in range(40)]

    def __len__(self):
        return 40

    def __getitem__(self, index):
        return {
            "image": torch.tensor([(index % 7) / 3, (index % 5) / 2 - 1]),
            "label": int(index % 4 == 0),
            "subgroups": {
                "gender": "female" if index % 2 else "male",
                "race": ("asian", "black", "white")[index % 3],
            },
        }


def replay_auxiliary():
    """A two-member ensemble as surrogate and its mean as proxy, as in the expensive tier."""
    from active_testing_benchmark.active_testing.surrogate import MeanProbabilityEnsemble
    from active_testing_benchmark.modeling.train import AuxiliaryModels

    torch.manual_seed(0)
    members = (nn.Linear(2, 2), nn.Linear(2, 2))
    return AuxiliaryModels(
        surrogates=members,
        proxy=MeanProbabilityEnsemble(members),
        seeds=(1, 2),
        surrogate_kind="resnet_ensemble",
        proxy_kind="resnet_ensemble",
    )


def saved_run_and_replay(tmp_path, extra_seeds=0):
    """Run a small benchmark, save its curves as the experiment does, and replay it."""
    from active_testing_benchmark.active_testing.runner import prepare_evaluation_pool
    from active_testing_benchmark.experiments.replay_acquisitions import (
        ReplayDesign,
        replay_run,
    )

    design = ReplayDesign(
        seed=5,
        repetitions=3,
        pool_size=20,
        budget=8,
        batch_size=2,
        protected_columns=("gender", "race"),
    )
    model, auxiliary = nn.Identity(), replay_auxiliary()
    curves = benchmark.run_benchmark(
        model=model,
        dataset=ReplaySource(),
        auxiliary=auxiliary,
        num_classes=2,
        device="cpu",
        seed=design.seed,
        repetitions=design.repetitions,
        budget=design.budget,
        protected_columns=design.protected_columns,
        pool_size=design.pool_size,
        acquisition_batch_size=design.batch_size,
    )
    curves.to_csv(tmp_path / "run.csv", index=False)
    saved = pd.read_csv(tmp_path / "run.csv", float_precision="round_trip")
    source = prepare_evaluation_pool(ReplaySource(), "cpu", list(design.protected_columns))
    tables = replay_run(
        source,
        model,
        auxiliary,
        design,
        "cpu",
        num_classes=2,
        sample_ids=ReplaySource.sample_ids,
        extra_seeds=extra_seeds,
    )
    return saved, tables


def test_replay_reproduces_the_saved_curves_and_logs_every_acquisition(tmp_path):
    from active_testing_benchmark.experiments.replay_acquisitions import (
        check_against_saved_curves,
    )

    saved, tables = saved_run_and_replay(tmp_path)

    # Two methods, three repetitions and four steps of two labels, all equal to the run.
    assert check_against_saved_curves(tables.curves, saved) == 2 * 3 * 4
    acquisitions, pools = tables.acquisitions, tables.pools
    assert set(acquisitions["method"]) == {
        "KossenActiveTesting",
        "PredictionPoweredActiveTesting",
    }
    for _, trajectory in acquisitions.groupby(["method", "repetition"]):
        assert list(trajectory["order"]) == list(range(1, 9))
        assert list(trajectory["step"]) == [1, 1, 2, 2, 3, 3, 4, 4]
        assert trajectory["pool_position"].is_unique
        assert set(trajectory["method_seed"]) == {5 + trajectory["repetition"].iloc[0] - 1}
    # Each repetition's pool is the one the benchmark drew, image for image.
    labels = np.array([int(index % 4 == 0) for index in range(40)])
    for repetition, pool in pools.groupby("repetition"):
        positions = benchmark.class_stratified_positions(
            labels, 20, benchmark.pool_rng(5, repetition - 1)
        )
        assert list(pool["source_position"]) == list(positions)
        assert list(pool["sample_id"]) == [f"{position:05d}" for position in positions]
        for column in ("first_proposal_kossen", "first_proposal_ppat"):
            assert pool[column].sum() == pytest.approx(1.0)
            # The exploration floor of 0.2 keeps every image at 0.2 / 20 or more.
            assert pool[column].min() >= 0.2 / 20 - 1e-12
    # An acquired image's loss is its true loss in the pool table.
    merged = acquisitions.merge(pools, on=["repetition", "pool_position"], validate="m:1")
    assert (merged["source_position_x"] == merged["source_position_y"]).all()
    np.testing.assert_allclose(merged["loss_x"], merged["loss_y"], rtol=1e-6)
    # The expected loss averages the members' probabilities and scores the model's loss.
    images = torch.stack([ReplaySource()[index]["image"] for index in range(40)])
    members = replay_auxiliary().surrogates
    with torch.inference_mode():
        surrogate = torch.stack([m(images).softmax(-1) for m in members]).mean(0).double()
        model_loss = -images.double().log_softmax(-1)
    expected = (surrogate * model_loss).sum(-1).numpy()
    first_pool = pools[pools["repetition"] == 1]
    np.testing.assert_allclose(
        first_pool["surrogate_expected_loss"], expected[first_pool["source_position"]], rtol=1e-5
    )
    # The model's float32 losses agree with the double-precision reference to float precision.
    true_loss = model_loss.numpy()[np.arange(40), labels]
    np.testing.assert_allclose(
        first_pool["loss"], true_loss[first_pool["source_position"]], rtol=1e-6
    )


def test_replay_extra_seeds_draw_new_trajectories_on_the_same_pools(tmp_path):
    from active_testing_benchmark.experiments.replay_acquisitions import (
        EXTRA_SEED_STRIDE,
        check_against_saved_curves,
    )

    saved, tables = saved_run_and_replay(tmp_path, extra_seeds=2)

    # Only the run's own trajectories (replay 0) are checked against the saved curves.
    assert check_against_saved_curves(tables.curves, saved) == 2 * 3 * 4
    acquisitions = tables.acquisitions
    assert sorted(set(acquisitions["replay"])) == [0, 1, 2]
    assert len(tables.pools) == 3 * 20
    extra = acquisitions[(acquisitions["replay"] == 2) & (acquisitions["repetition"] == 3)]
    assert set(extra["method_seed"]) == {5 + 2 * EXTRA_SEED_STRIDE + 2}
    orders = acquisitions.groupby(["method", "repetition", "replay"])["pool_position"].apply(tuple)
    assert any(
        orders[method, repetition, 0] != orders[method, repetition, 1]
        for method, repetition, _ in orders.index
    )


def test_replay_check_fails_loudly_when_the_saved_run_differs(tmp_path):
    from active_testing_benchmark.experiments.replay_acquisitions import (
        ReplayMismatchError,
        check_against_saved_curves,
    )

    saved, tables = saved_run_and_replay(tmp_path)
    kossen = saved.index[saved["method"] == "KossenActiveTesting"][3]

    nudged = saved.copy()
    nudged.loc[kossen, "risk"] = np.nextafter(nudged.loc[kossen, "risk"], np.inf)
    with pytest.raises(ReplayMismatchError, match="1 of 24 replayed risk values differ"):
        check_against_saved_curves(tables.curves, nudged)
    with pytest.raises(ReplayMismatchError, match="only in the replay"):
        check_against_saved_curves(tables.curves, saved.drop(index=kossen))
    other_pool = saved.copy()
    other_pool.loc[kossen, "reference_risk"] += 0.1
    with pytest.raises(ReplayMismatchError, match="reference_risk"):
        check_against_saved_curves(tables.curves, other_pool)


def test_replay_design_comes_from_the_run_configuration():
    from active_testing_benchmark.experiments.replay_acquisitions import (
        ReplayDesign,
        method_seed,
    )
    from active_testing_benchmark.reporting.suite import SuiteError

    configuration = {
        "seed": 1226950340,
        "repetitions": 100,
        "pool_size": 500,
        "budget": 250,
        "acquisition_batch_size": 5,
        "protected_columns": ["gender", "race"],
        "stratification_attribute": None,
        "pool_sampling": "class_stratified",
    }
    design = ReplayDesign.from_configuration(configuration)
    assert design == ReplayDesign(1226950340, 100, 500, 250, 5, ("gender", "race"))
    frozen = ReplayDesign.from_configuration({**configuration, "pool_sampling": "fixed"})
    assert frozen.pool_size is None
    with pytest.raises(SuiteError, match="stratification attribute"):
        ReplayDesign.from_configuration({**configuration, "stratification_attribute": "race"})
    # Replay 0 uses the benchmark's method seed, wrapped to 32 bits like it.
    assert method_seed(2**32 - 1, 1, 0) == 0
    assert method_seed(10, 4, 0) == 14
    assert method_seed(10, 4, 1) != method_seed(10, 4, 0)


def ppat_ablation_curves(tmp_path, lambda_value):
    """Run the small benchmark of `saved_run_and_replay`, then PPAT with `lambda_value`.

    Returns the saved PPAT curves of the run and the curves of PPAT on its pools.
    """
    from active_testing_benchmark.active_testing.runner import prepare_evaluation_pool
    from active_testing_benchmark.experiments.ppat_ablation import ppat_curves, saved_ppat_curves
    from active_testing_benchmark.experiments.replay_acquisitions import ReplayDesign

    design = ReplayDesign(
        seed=5,
        repetitions=3,
        pool_size=20,
        budget=8,
        batch_size=2,
        protected_columns=("gender", "race"),
    )
    model, auxiliary = nn.Identity(), replay_auxiliary()
    benchmark.run_benchmark(
        model=model,
        dataset=ReplaySource(),
        auxiliary=auxiliary,
        num_classes=2,
        device="cpu",
        seed=design.seed,
        repetitions=design.repetitions,
        budget=design.budget,
        protected_columns=design.protected_columns,
        pool_size=design.pool_size,
        acquisition_batch_size=design.batch_size,
    ).to_csv(tmp_path / "run.csv", index=False)
    source = prepare_evaluation_pool(ReplaySource(), "cpu", list(design.protected_columns))
    curves = ppat_curves(
        source, model, auxiliary, design, "cpu", num_classes=2, lambda_value=lambda_value
    )
    return saved_ppat_curves(tmp_path / "run.csv"), curves


def test_ppat_ablation_at_the_run_lambda_reproduces_the_saved_ppat_curves(tmp_path):
    from active_testing_benchmark.benchmark import PPAT_LAMBDA
    from active_testing_benchmark.experiments.ppat_ablation import (
        check_against_saved_ppat,
        curve_columns,
    )

    saved, curves = ppat_ablation_curves(tmp_path, PPAT_LAMBDA)

    columns = curve_columns(curves, with_risks=True)
    assert "risk" in columns and "reference_risk" in columns
    assert any(column.startswith("risk ") for column in columns)
    assert any(column.startswith("n_labels_") for column in columns)
    # Three repetitions of four steps, every column equal to the run.
    assert check_against_saved_ppat(curves, saved, columns) == 3 * 4 * len(columns)
    assert list(curves["seed"].unique()) == [5, 6, 7]
    assert set(curves["pool_size"]) == {20}
    # A check of fewer repetitions compares only those of the run.
    first = curves[curves["repetition"] == 1]
    assert check_against_saved_ppat(first, saved, columns) == 4 * len(columns)


def test_ppat_ablation_without_the_correction_keeps_the_pools_and_changes_the_risks(tmp_path):
    from active_testing_benchmark.experiments.ppat_ablation import (
        check_against_saved_ppat,
        curve_columns,
    )
    from active_testing_benchmark.experiments.replay_acquisitions import ReplayMismatchError

    saved, curves = ppat_ablation_curves(tmp_path, 0.0)

    assert set(curves["lambda_value"]) == {0.0}
    # The pools are the run's, so the reference risks agree. The risks do not.
    references = curve_columns(curves, with_risks=False)
    assert check_against_saved_ppat(curves, saved, references) == 3 * 4 * len(references)
    with pytest.raises(ReplayMismatchError, match="differ from the saved run"):
        check_against_saved_ppat(curves, saved, curve_columns(curves, with_risks=True))
    other_pool = saved.copy()
    other_pool.loc[other_pool.index[0], "reference_risk"] += 0.1
    with pytest.raises(ReplayMismatchError, match="reference_risk"):
        check_against_saved_ppat(curves, other_pool, references)
    with pytest.raises(ReplayMismatchError, match="other curve points"):
        check_against_saved_ppat(curves, saved.iloc[1:], references)


def test_replay_never_trains_a_missing_ensemble_member(tmp_path, monkeypatch):
    from active_testing_benchmark.experiments import replay_acquisitions

    def no_training(*args, **kwargs):
        raise AssertionError("the replay must never train a surrogate")

    monkeypatch.setattr(replay_acquisitions, "train_resnet_ensemble", no_training)
    checkpoint = tmp_path / "AT_dev" / "dr" / "resnet.pt"
    cache_dir = utils.ensemble_cache_dir(checkpoint, 7)
    cache_dir.mkdir(parents=True)
    for index in range(4):
        (cache_dir / f"member-{index}.pt").touch()

    with pytest.raises(FileNotFoundError, match="member-4.pt"):
        replay_acquisitions.load_cached_ensemble(
            checkpoint, TrainingConfig(random_state=7), ["no", "yes"], "cpu"
        )


class FeatureImages(Dataset):
    """Images of four numbers whose label depends on them with some noise."""

    def __init__(self, count, seed):
        generator = torch.Generator().manual_seed(seed)
        self.images = torch.randn(count, 4, generator=generator)
        noise = torch.randn(count, generator=generator)
        self.labels = (self.images[:, 0] + 0.5 * noise > 0).float()

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        return {"image": self.images[index], "label": self.labels[index]}


def test_low_cost_models_from_shared_features_equal_those_fitted_from_images():
    from torch.utils.data import DataLoader

    from active_testing_benchmark.active_testing.surrogate import FrozenFeatureProbe
    from active_testing_benchmark.experiments.tuning_diagnostics import fit_low_cost_models
    from active_testing_benchmark.modeling.train import member_seeds

    torch.manual_seed(0)
    extractor = nn.Linear(4, 6).requires_grad_(False)
    fitting, tuning = FeatureImages(60, seed=1), FeatureImages(20, seed=2)
    config = TrainingConfig(random_state=11, batch_size=8)

    def loader(dataset):
        return DataLoader(dataset, batch_size=config.batch_size, shuffle=False)

    # As `train.fit_forest_ensemble` does: every forest extracts the features itself.
    seeds = member_seeds(config.random_state, "forest")
    forests = [
        RandomForestModule(2, extractor, random_state=seed, bootstrap_development=True)
        .fit(loader(fitting))
        .calibrate(loader(tuning))
        for seed in seeds
    ]
    probe = FrozenFeatureProbe(2, extractor).fit(loader(fitting))

    shared_forests, shared_probe, shared_seeds = fit_low_cost_models(
        config,
        2,
        extractor(tuning.images),
        tuning.labels.numpy(),
        extractor(fitting.images),
        fitting.labels.numpy(),
    )

    positions = torch.arange(len(tuning))
    assert shared_seeds == seeds
    for forest, shared in zip(forests, shared_forests):
        assert shared.temperature == forest.temperature
        torch.testing.assert_close(shared(positions), forest(tuning.images), rtol=0, atol=0)
    torch.testing.assert_close(shared_probe(positions), probe(tuning.images), rtol=0, atol=0)


def test_diagnostics_from_cached_outputs_equal_those_from_the_models():
    from active_testing_benchmark.active_testing.diagnostics import surrogate_diagnostics
    from active_testing_benchmark.active_testing.prediction_cache import CachedOutputs
    from active_testing_benchmark.active_testing.surrogate import MeanProbabilityEnsemble
    from active_testing_benchmark.experiments.tuning_diagnostics import (
        IndexDataset,
        predict_outputs,
    )

    torch.manual_seed(0)
    tuning = FeatureImages(30, seed=3)
    model, members = nn.Linear(4, 2), (nn.Linear(4, 2), nn.Linear(4, 2))
    direct = surrogate_diagnostics(
        model, members, MeanProbabilityEnsemble(members), tuning, "cpu", 8
    )

    outputs = predict_outputs(
        {"model": model, "member_0": members[0], "member_1": members[1]}, tuning, "cpu", 8
    )
    cached_members = (CachedOutputs(outputs["member_0"]), CachedOutputs(outputs["member_1"]))
    cached = surrogate_diagnostics(
        CachedOutputs(outputs["model"]),
        cached_members,
        MeanProbabilityEnsemble(cached_members),
        IndexDataset(np.arange(len(tuning)), tuning.labels.numpy()),
        "cpu",
        8,
    )

    assert cached == direct
    assert {"ppat_variance_gain", "ppat_no_proxy_variance_gain"} <= set(cached)


def test_reproduction_check_compares_stored_diagnostics_and_skips_new_ones():
    from active_testing_benchmark.experiments.tuning_diagnostics import compare_with_stored

    comparison = compare_with_stored(
        {"kossen_variance_gain": 1.25, "proxy_auc": 0.8, "xwed_spearman": None, "new": 2.0},
        {"kossen_variance_gain": 1.25 * (1 + 1e-9), "proxy_auc": 0.81, "xwed_spearman": None},
    ).set_index("diagnostic")

    assert comparison.loc["kossen_variance_gain", "reproduced"]
    assert not comparison.loc["proxy_auc", "reproduced"]
    # A diagnostic that is undefined for the setting is stored as missing, and agrees.
    assert comparison.loc["xwed_spearman", "reproduced"]
    # A diagnostic the run did not record has nothing to be compared with.
    assert pd.isna(comparison.loc["new", "stored"]) and pd.isna(
        comparison.loc["new", "reproduced"]
    )
    assert comparison.loc["new", "recomputed"] == 2.0
