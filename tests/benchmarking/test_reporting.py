from contextlib import redirect_stdout
from io import StringIO
from itertools import combinations, pairwise
import json
import re
import shutil
from types import SimpleNamespace
from unittest.mock import patch
import warnings

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import to_hex
from matplotlib.figure import Figure
from matplotlib.font_manager import FontProperties, findfont
from matplotlib.text import Text
import numpy as np
import pandas as pd
from PIL import Image
import pytest

from active_testing_benchmark.benchmark import class_stratified_positions, pool_rng
from active_testing_benchmark.experiments.seed_plan import plan_seeds, seed_directory_name
from active_testing_benchmark.experiments.suite_invocation import complete_suite, start_suite
from active_testing_benchmark.reporting import (
    figures,
    inspection_panel,
    loss_distribution,
    pool_counts,
    ppat_ablation,
    rank_tests,
    replay_mechanism,
    seed_set,
    statistics,
    tables,
    uniform_exact,
)
from active_testing_benchmark.reporting.__main__ import main
from active_testing_benchmark.reporting.suite import (
    BenchmarkRun,
    ExperimentSuite,
    LegacySuiteWarning,
    Setting,
    SuiteError,
    load_suite,
    pool_sizes,
    stratified_subgroup_curves,
)
from active_testing_benchmark.reporting.suite import estimation_errors as suite_estimation_errors
from active_testing_benchmark.reporting.suite import evaluation_split as suite_evaluation_split

METHODS = (
    "UniformSampleMean",
    "StratifiedSampleMeanProportional",
    "StratifiedSampleMeanBalanced",
    "KossenActiveTesting",
    "PredictionPoweredActiveTesting",
    "ActiveSurrogateEstimator",
)
SEEDS = {"dr": 11, "glaucoma": 22}
# The surrogate and proxy kinds of each surrogate tier, plus an oracle surrogate and a noisy
# one, which belong to no tier and appear only in the oracle figure.
SUITE_SETTINGS = (
    ("resnet_ensemble", "resnet_ensemble", 0.0),
    ("forest", "imagenet_probe", 0.0),
    ("oracle", "oracle", 0.0),
    ("noisy_oracle", "noisy_oracle", 0.1),
)


# Labels of the synthetic FairVision metadata, negative first.
METADATA_LABELS = {
    "dr": ("non-vision threatening dr", "vision threatening dr"),
    "glaucoma": ("no", "yes"),
}


def fairvision_root(suite_dir):
    """Where the synthetic FairVision metadata of a suite lives, next to the suite directory."""
    return suite_dir.parent / "fairvision"


def write_fairvision_metadata(root, disease):
    """Save a synthetic metadata CSV of `disease` under `root`, as `just fairvision-metadata` does.

    The validation split, the evaluation source of `AT_dev`, has 100 positives and 300
    negatives. The test split has only positives, so reading the wrong split shows.
    """
    negative, positive = METADATA_LABELS[disease]
    labels = [("validation", positive)] * 100 + [("validation", negative)] * 300
    labels += [("test", positive)] * 400
    metadata = pd.DataFrame(
        [
            {
                "filename": f"data_{i:05d}.npz",
                "use": use,
                disease: label,
                "gender": ("female", "male")[i % 2],
                "race": ("white", "black", "asian")[i % 3],
            }
            for i, (use, label) in enumerate(labels)
        ]
    )
    path = root / disease / "metadata.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    metadata.to_csv(path, index=False)


def report_cli(suite_dir, *arguments):
    """Run the reporting entry point on `suite_dir` with its synthetic FairVision metadata."""
    main([str(suite_dir), "--fairvision-root", str(fairvision_root(suite_dir)), *arguments])


def race_labels(attribute, n_labels):
    """Labels of Black patients in the synthetic suite, by the attribute of the row.

    Shared rows give them a quarter of the labels and rows stratified on race half of them.
    Rows stratified on gender give them none, so a table that read them would show zero.
    """
    return {"shared": n_labels // 4, "race": n_labels // 2, "gender": 0}[attribute]


def write_benchmark_run(directory, disease, surrogate_kind, proxy_kind, oracle_noise, **design):
    """Save a tiny benchmark run (curves CSV and metadata JSON) as `at_benchmarking` does.

    The FairVision metadata of the disease is written next to the suite directory as well.

    Four repetitions at budgets 50 and 100 of a pool of 250 (20% and 40%). Uniform and the
    stratified methods draw their errors from the disease seed alone, so they agree between the
    surrogate tiers as they do in a real suite. Stratified rows also appear for a second attribute, which reporting ignores.
    `race_labels` gives the labels of Black patients, which differ between the stratifications.
    """
    configuration = {
        "disease": disease,
        "surrogate_kind": surrogate_kind,
        "proxy_kind": proxy_kind,
        "oracle_noise": oracle_noise,
        "seed": SEEDS[disease],
        "repetitions": 4,
        "pool_size": 250,
        "budget": 100,
        "pool_sampling": "class_stratified",
        "experiment": "AT_dev",
        **design,
    }
    tier_rng = np.random.default_rng([configuration["seed"], len(surrogate_kind)])
    shared_rng = np.random.default_rng(configuration["seed"])
    rows = []
    for repetition in range(1, 5):
        for method in METHODS:
            stratified = method.startswith("Stratified")
            surrogate_free = stratified or method == "UniformSampleMean"
            rng = shared_rng if surrogate_free else tier_rng
            for attribute in ("gender", "race") if stratified else ("shared",):
                for n_labels in (50, 100):
                    black = race_labels(attribute, n_labels)
                    rows.append(
                        {
                            "n_labels": n_labels,
                            "risk": 0.5 + rng.normal(scale=0.1),
                            "method": method,
                            "protected_attribute": attribute,
                            "risk_objective": "unweighted_cross_entropy",
                            "repetition": repetition,
                            "seed": configuration["seed"],
                            "pool_size": 250,
                            "reference_risk": 0.5,
                            # One subgroup with more than 15 labels at every budget.
                            "risk gender=female": 0.4 + rng.normal(scale=0.1),
                            "reference_risk gender=female": 0.4,
                            "n_labels_gender=female": 16,
                            "pool_n_gender=female": 20,
                            # Race groups with labels only, so no subgroup risk.
                            "n_labels_race=white": n_labels - black,
                            "n_labels_race=black": black,
                            "pool_n_race=white": 200,
                            "pool_n_race=black": 50,
                        }
                    )
    stem = f"{disease}-{surrogate_kind}-{oracle_noise}-{len(list(directory.glob('*.json')))}"
    pd.DataFrame(rows).to_csv(directory / f"{stem}.csv", index=False)
    diagnostics = {
        "kossen_variance_gain": 1 + 10 * tier_rng.random(),
        "ppat_proxy_correlation": tier_rng.random(),
    }
    metadata = {"configuration": configuration, "surrogate_diagnostics": diagnostics}
    (directory / f"{stem}.json").write_text(json.dumps(metadata))
    write_fairvision_metadata(fairvision_root(directory), disease)
    return directory / stem


def write_legacy_suite(directory):
    for disease in SEEDS:
        for surrogate_kind, proxy_kind, oracle_noise in SUITE_SETTINGS:
            write_benchmark_run(directory, disease, surrogate_kind, proxy_kind, oracle_noise)


@pytest.fixture
def suite_dir(tmp_path):
    """A legacy experiment suite (no invocation.json) with a different seed per disease."""
    directory = tmp_path / "suite"
    directory.mkdir()
    write_legacy_suite(directory)
    return directory


def run_report(suite_dir):
    with pytest.warns(LegacySuiteWarning):
        report_cli(suite_dir, "--n-boot", "50", "--seed", "1")


@pytest.fixture(scope="module")
def legacy_report(tmp_path_factory):
    """One report run on the legacy suite, shared by the tests that only read its outputs."""
    root = tmp_path_factory.mktemp("legacy")
    directory = root / "suite"
    directory.mkdir()
    write_legacy_suite(directory)
    # A copy of a benchmark run in the analysis directory must not count as a second one.
    (directory / "analysis").mkdir()
    for path in directory.glob("dr-forest-*"):
        shutil.copy(path, directory / "analysis" / path.name)
    report_dir = root / "report" / "figures"
    report_dir.mkdir(parents=True)
    before = {path for path in root.rglob("*") if path.is_file()}
    figure_texts = []
    savefig = Figure.savefig

    def recording_savefig(figure, *args, **kwargs):
        figure_texts.extend(text.get_text() for text in figure.findobj(Text))
        return savefig(figure, *args, **kwargs)

    output = StringIO()
    arguments = ("--n-boot", "50", "--seed", "1", "--report-dir", str(report_dir))
    with (
        patch.object(Figure, "savefig", recording_savefig),
        redirect_stdout(output),
        pytest.warns(LegacySuiteWarning) as record,
    ):
        report_cli(directory, *arguments)
    return SimpleNamespace(
        directory=directory,
        report_dir=report_dir,
        output=output.getvalue(),
        figure_texts=figure_texts,
        warnings=[str(w.message) for w in record if w.category is LegacySuiteWarning],
        new_files={path for path in root.rglob("*") if path.is_file()} - before,
    )


def test_report_writes_the_ratio_table_under_the_analysis_directory(legacy_report):
    directory = legacy_report.directory
    latex = (directory / "analysis" / "ratio_table.tex").read_text()
    assert latex.startswith(r"\begin{tabular}") and latex.rstrip().endswith(r"\end{tabular}")
    table = pd.read_csv(directory / "analysis" / "ratio_table.csv")
    # Per disease: two surrogate-free methods once, three surrogate methods in two tiers.
    assert len(table) == 2 * (2 + 3 * 2)
    assert set(table["surrogate_tier"]) == {"none", "cheap", "expensive"}
    band_latex = (directory / "analysis" / "band_ratio_table.tex").read_text()
    assert band_latex.startswith(r"\begin{tabular}")
    band_table = pd.read_csv(directory / "analysis" / "band_ratio_table.csv")
    # The budget shares 0.2 and 0.4 fall in two of the three bands.
    assert set(band_table["band"]) == {"11-25%", "26-50%"}
    assert len(band_table) == 2 * len(table)
    figures = (
        "ratio_intervals",
        "ratio_curves_cheap",
        "ratio_curves_expensive",
        "label_savings_cheap",
        "label_savings_expensive",
        "label_savings_ase",
        "band_ratio_intervals",
        "subgroup_ratio_intervals_kossen",
        "subgroup_ratio_intervals_ppat",
        "oracle_noise",
    )
    for figure in figures:
        for suffix in (".pdf", ".png"):
            assert (directory / "analysis" / f"{figure}{suffix}").stat().st_size > 0
    for method in ("kossen", "ppat", "ase"):
        subgroups = pd.read_csv(directory / "analysis" / f"subgroup_ratio_summary_{method}.csv")
        # Per disease and tier: the overall risk, the one subgroup and the mean over groups.
        # The overall risk is compared, since budgets of 50 and 100 labels are above the
        # subgroup label threshold.
        assert len(subgroups) == 2 * 2 * 3
        assert statistics.OVERALL_GROUP in set(subgroups["group"])
        assert "gender=female" in set(subgroups["group"])
        assert {"p", "p_holm"} <= set(subgroups.columns)
        # The overall row carries the Holm-adjusted p-value of the overall analysis.
        overall_rows = subgroups[subgroups["group"] == statistics.OVERALL_GROUP]
        assert set(overall_rows["p_holm_family"]) == {"overall"}
        assert set(subgroups.drop(overall_rows.index)["p_holm_family"]) == {"subgroup"}
        ratios = pd.read_csv(directory / "analysis" / "ratio_table.csv")
        method_name = {
            "kossen": "KossenActiveTesting",
            "ppat": "PredictionPoweredActiveTesting",
            "ase": "ActiveSurrogateEstimator",
        }
        expected = ratios[ratios["method"] == method_name[method]].set_index(
            ["disease", "surrogate_tier"]
        )["p_holm"]
        carried = overall_rows.set_index(["disease", "surrogate_tier"])["p_holm"]
        assert carried.sort_index().tolist() == pytest.approx(expected.sort_index().tolist())
    for suffix in (".pdf", ".png"):
        assert (directory / "analysis" / f"ase_rmse{suffix}").stat().st_size > 0
    for name in ("ase_crossover", "friedman", "friedman_without_ase"):
        # One row per disease and tier.
        assert len(pd.read_csv(directory / "analysis" / f"{name}.csv")) == 2 * 2
    friedman = pd.read_csv(directory / "analysis" / "friedman.csv")
    assert {"p", "p_holm"} <= set(friedman.columns)
    # The gate: Wilcoxon rows, for every method but uniform and ASE, only where it passes.
    gate = pd.read_csv(directory / "analysis" / "friedman_without_ase.csv")
    assert {"p", "p_holm", "passes_gate"} <= set(gate.columns)
    wilcoxon = pd.read_csv(directory / "analysis" / "wilcoxon_vs_uniform.csv")
    assert len(wilcoxon) == 4 * gate["passes_gate"].sum()
    assert {"friedman_p_holm", "passes_gate"} <= set(wilcoxon.columns)
    assert "ActiveSurrogateEstimator" not in set(wilcoxon["method"])
    # Every output by name, and nothing else besides the copied benchmark run.
    copied_run = {path.name for path in directory.glob("dr-forest-*")}
    outputs = {path.name for path in (directory / "analysis").iterdir()} - copied_run
    table_names = (
        "ratio_table",
        "label_savings_table",
        "band_ratio_table",
        "allocation_table",
        "diagnostics_table",
    )
    assert outputs == {
        *(f"{table}.{suffix}" for table in table_names for suffix in ("tex", "csv")),
        *(
            f"{figure}.{suffix}"
            for figure in (*figures, "ase_rmse", "subgroup_rmse")
            for suffix in ("pdf", "png")
        ),
        "ase_crossover.csv",
        "subgroup_rmse.csv",
        "friedman.csv",
        "friedman_without_ase.csv",
        "wilcoxon_vs_uniform.csv",
        "subgroup_ratio_summary_kossen.csv",
        "subgroup_ratio_summary_ppat.csv",
        "subgroup_ratio_summary_ase.csv",
        "subgroup_ratio_table_ase.tex",
        "subgroup_ratio_summary_stratified.csv",
        "oracle_diagnostic_correlation.csv",
        "predicted_variance_ratio_accuracy.csv",
        "surrogate_quality.csv",
        "provenance.json",
    }


def test_report_figures_name_the_tiers_low_cost_and_high_cost(legacy_report):
    # Readers see the tiers as low-cost and high-cost. The values `cheap` and `expensive`
    # remain identifiers in the result files and must not reach a figure.
    saved_texts = legacy_report.figure_texts
    assert "Forest surrogate (low-cost)" in saved_texts
    assert "Deep ensemble surrogate (high-cost)" in saved_texts
    internal = [
        text for text in saved_texts if "cheap" in text.lower() or "expensive" in text.lower()
    ]
    assert internal == []
    # The thesis is written in American English, so every figure label must be too.
    assert not [text for text in saved_texts if "labelled" in text.lower()]


def test_report_writes_the_race_allocation_and_the_diagnostics_of_the_real_settings(legacy_report):
    analysis = legacy_report.directory / "analysis"
    allocation = pd.read_csv(analysis / "allocation_table.csv")
    # 20% of the pool of 250 is the budget of 50 labels.
    assert set(allocation["n_labels"]) == {50}
    assert set(allocation["surrogate_tier"]) == {"expensive"}
    black = allocation[allocation["group"] == "race=black"].set_index(["disease", "method"])
    # Six methods per disease. The stratified methods are those stratified on race, which
    # give Black patients half of the 50 labels, and every other method a quarter, rounded down.
    assert len(black) == 2 * 6
    for disease in SEEDS:
        assert black.loc[(disease, "UniformSampleMean"), "mean_labels"] == 12
        assert black.loc[(disease, "StratifiedSampleMeanBalanced"), "mean_labels"] == 25
    assert (analysis / "allocation_table.tex").read_text().startswith(r"\begin{tabular}")

    diagnostics = pd.read_csv(analysis / "diagnostics_table.csv")
    # Nine diagnostics in each of the four real settings, with no oracle surrogate.
    assert len(diagnostics) == 9 * 2 * 2
    ratios = diagnostics[diagnostics["diagnostic"] == "kossen_predicted_variance_ratio"]
    metadata = json.loads(next(legacy_report.directory.glob("dr-forest-*.json")).read_text())
    expected = 1 / metadata["surrogate_diagnostics"]["kossen_variance_gain"]
    dr_cheap = ratios[(ratios["disease"] == "dr") & (ratios["surrogate_tier"] == "cheap")]
    assert dr_cheap["value"].tolist() == pytest.approx([expected])
    assert "gain" not in (analysis / "diagnostics_table.tex").read_text().lower()


def test_surrogate_quality_relates_every_benchmark_run_to_its_surrogate_diagnostics(legacy_report):
    quality = pd.read_csv(legacy_report.directory / "analysis" / "surrogate_quality.csv")
    # Every benchmark run of the suite (both tiers, the oracle and the noisy oracle) once per
    # surrogate-based sampling method, with the diagnostics recorded in its metadata.
    assert len(quality) == 2 * len(SUITE_SETTINGS) * 2
    assert set(quality["surrogate_kind"]) == {kind for kind, _, _ in SUITE_SETTINGS}
    assert set(quality["method"]) == {"KossenActiveTesting", "PredictionPoweredActiveTesting"}
    oracle = quality[(quality["disease"] == "dr") & (quality["surrogate_kind"] == "oracle")]
    metadata = json.loads(next(legacy_report.directory.glob("dr-oracle-*.json")).read_text())
    # The recorded variance gain is reported as its inverse, the predicted variance ratio.
    expected_ratio = 1 / metadata["surrogate_diagnostics"]["kossen_variance_gain"]
    assert oracle["kossen_predicted_variance_ratio"].to_numpy() == pytest.approx(
        [expected_ratio] * 2
    )
    assert not any(column.endswith("variance_gain") for column in quality.columns)
    assert (quality["lo"] <= quality["geo_mean_ratio"]).all()
    assert (quality["geo_mean_ratio"] <= quality["hi"]).all()


def oracle_quality(noise_levels=(0.0, 0.1, 0.5)):
    """A surrogate-quality table of one disease with an oracle sweep and both real surrogates."""
    runs = [
        ("oracle" if noise == 0 else "noisy_oracle", None, noise, 0.01 + 2 * noise)
        for noise in noise_levels
    ]
    runs += [("forest", "cheap", 0.0, 1.1), ("resnet_ensemble", "expensive", 0.0, 0.9)]
    rows = [
        {
            "disease": "dr",
            "surrogate_kind": kind,
            "oracle_noise": noise,
            "surrogate_tier": tier,
            "method": method,
            "geo_mean_ratio": ratio * scale,
            "lo": ratio * scale / 1.1,
            "hi": ratio * scale * 1.1,
        }
        for kind, tier, noise, ratio in runs
        for method, scale in zip(statistics.SURROGATE_QUALITY_METHODS, (1.0, 0.8))
    ]
    # Out of order, as the table sorts the noisy oracles before the perfect one.
    return pd.DataFrame(rows[::-1])


def test_oracle_figure_plots_the_ratio_over_the_noise_levels_from_the_perfect_oracle():
    figure = figures.oracle_noise_plot(oracle_quality())

    (ax,) = figure.axes
    curves = {line.get_label(): line for line in ax.lines if "oracle" in line.get_label()}
    assert set(curves) == {"Kossen, oracle", "PPAT, oracle"}
    for label, scale in (("Kossen, oracle", 1.0), ("PPAT, oracle", 0.8)):
        assert curves[label].get_xdata().tolist() == [0.0, 0.1, 0.5]
        expected = [0.01 * scale, 0.21 * scale, 1.01 * scale]
        assert curves[label].get_ydata().tolist() == pytest.approx(expected)
    # The perfect oracle has no noise, so the axis must reach zero, with every point inside.
    lower, upper = ax.get_xlim()
    assert lower < 0 and upper > 0.5
    assert len(ax.collections) == 2


def test_oracle_figure_prints_the_ratio_reached_with_the_deep_ensemble():
    figure = figures.oracle_noise_plot(oracle_quality())

    (ax,) = figure.axes
    notes = [text.get_text() for text in ax.texts]
    assert sorted(notes) == ["Kossen, deep ensemble: 0.90", "PPAT, deep ensemble: 0.72"]


@pytest.mark.parametrize("color", ["#eb6834", figures.NEUTRAL_COLOR])
def test_a_single_interval_band_is_visible_on_its_own(color):
    ax = Figure().subplots()
    x = pd.Series([0.0, 1.0])

    figures.draw_band(ax, x, x, x + 1, color)

    (band,) = ax.collections
    assert band.get_alpha() == figures.BAND_ALPHA
    assert band.get_linewidth()[0] > 0
    assert to_hex(band.get_edgecolor()[0]) == color


def test_surrogate_quality_summary_recovers_a_known_ratio_per_benchmark_run():
    errors = estimation_errors(
        stratified_scale_by_tier={"cheap": 1.0, "expensive": 1.0},
        kossen_scale_by_tier={"cheap": 2.0, "expensive": 0.5},
    )
    # Two benchmark runs told apart by their setting, as the oracle sweeps are.
    errors = errors.assign(
        surrogate_kind=errors["surrogate_tier"].map({"cheap": "forest", "expensive": "oracle"}),
        proxy_kind="any",
        oracle_noise=0.0,
    )
    summary = statistics.surrogate_quality_summary(
        errors, methods=("KossenActiveTesting",), n_boot=50, seed=0
    )

    rows = summary.set_index("surrogate_kind")
    for kind, ratio in (("forest", 2.0), ("oracle", 0.5)):
        assert rows.loc[kind, "geo_mean_ratio"] == pytest.approx(ratio)
        assert rows.loc[kind, "lo"] == pytest.approx(ratio)
        assert rows.loc[kind, "hi"] == pytest.approx(ratio)


def test_predicted_variance_ratios_replace_every_variance_gain_by_its_inverse():
    quality = pd.DataFrame(
        {
            "surrogate_kind": ["oracle", "forest"],
            "kossen_variance_gain": [50.0, 0.8],
            "oracle_variance_gain": [50.0, 4.0],
            "ppat_proxy_correlation": [0.9, 0.2],
        }
    )

    ratios = statistics.with_predicted_variance_ratios(quality)

    assert list(ratios.columns) == [
        "surrogate_kind",
        "kossen_predicted_variance_ratio",
        "oracle_predicted_variance_ratio",
        "ppat_proxy_correlation",
    ]
    # A gain of 50 (uniform needs 50 times the variance) is a predicted ratio of 0.02, and a
    # gain below one (worse than uniform) is a ratio above one.
    assert ratios["kossen_predicted_variance_ratio"].tolist() == pytest.approx([0.02, 1.25])
    assert ratios["oracle_predicted_variance_ratio"].tolist() == pytest.approx([0.02, 0.25])
    assert ratios["ppat_proxy_correlation"].tolist() == [0.9, 0.2]


def test_holm_adjust_matches_hand_computed_values():
    # Sorted: 0.005 * 4 = 0.02, 0.01 * 3 = 0.03, 0.03 * 2 = 0.06, 0.04 * 1 = 0.04 -> 0.06.
    adjusted = statistics.holm_adjust(np.array([0.01, 0.04, 0.03, 0.005]))
    np.testing.assert_allclose(adjusted, [0.03, 0.06, 0.06, 0.02])


def test_holm_adjust_caps_adjusted_values_at_one():
    np.testing.assert_allclose(statistics.holm_adjust(np.array([0.5, 0.6])), [1.0, 1.0])


def estimation_errors(stratified_scale_by_tier, kossen_scale_by_tier):
    """Squared errors of one disease at two budgets, in both surrogate tiers.

    At budget 0.1 each method's error is a fixed multiple of uniform's error, and at budget
    0.2 every method has uniform's error. The MSE ratios are then the multiple squared and 1,
    so their geometric mean over the two budgets is the multiple itself.
    """
    rows = []
    for tier in ("cheap", "expensive"):
        scales = {
            "UniformSampleMean": 1.0,
            "StratifiedSampleMeanProportional": stratified_scale_by_tier[tier],
            "KossenActiveTesting": kossen_scale_by_tier[tier],
        }
        for repetition in range(1, 6):
            uniform_error = 0.1 * repetition
            for method, scale in scales.items():
                for budget in (0.1, 0.2):
                    error = uniform_error * (scale if budget == 0.1 else 1.0)
                    rows.append(
                        {
                            "disease": "dr",
                            "surrogate_tier": tier,
                            "repetition": repetition,
                            "budget": budget,
                            "method": method,
                            "squared_error": error**2,
                        }
                    )
    return pd.DataFrame(rows)


def test_geo_mean_ratio_summary_recovers_a_known_ratio_and_merges_surrogate_free_methods():
    errors = estimation_errors(
        stratified_scale_by_tier={"cheap": 1.0, "expensive": 1.0},
        kossen_scale_by_tier={"cheap": 2.0, "expensive": 0.5},
    )
    summary = statistics.geo_mean_ratio_summary(errors, n_boot=50, seed=0)

    rows = summary.set_index(["method", "surrogate_tier"])
    # The ratio is the same in every bootstrap replicate, so the interval collapses onto it
    # and the p-value is the smallest one possible.
    for tier, ratio in (("cheap", 2.0), ("expensive", 0.5)):
        row = rows.loc[("KossenActiveTesting", tier)]
        assert row["geo_mean_ratio"] == pytest.approx(ratio)
        assert row["lo"] == pytest.approx(ratio)
        assert row["hi"] == pytest.approx(ratio)
        assert row["p"] == pytest.approx(1 / 50)
    # Stratified sampling uses no surrogate, so it is kept once, with no tier.
    stratified = rows.loc["StratifiedSampleMeanProportional"]
    assert list(stratified.index) == [statistics.NO_SURROGATE_TIER]
    assert stratified["geo_mean_ratio"].item() == pytest.approx(1.0)
    # Holm over three comparisons with raw p-values 0.02, 0.02 and 1.
    assert sorted(summary["p_holm"]) == pytest.approx([0.06, 0.06, 1.0])


def test_geo_mean_ratio_summary_fails_when_surrogate_free_methods_differ_between_tiers():
    errors = estimation_errors(
        stratified_scale_by_tier={"cheap": 1.0, "expensive": 0.5},
        kossen_scale_by_tier={"cheap": 1.0, "expensive": 1.0},
    )
    with pytest.raises(ValueError, match="StratifiedSampleMeanProportional"):
        statistics.geo_mean_ratio_summary(errors, n_boot=50, seed=0)


def group_labels(group, tier, method, repetition, n_labels):
    """Labels acquired inside `group` in one repetition of the synthetic subgroup curves.

    `gender=female` gets half of every budget, so it has more than 15 labels from 40 labels
    on. `gender=male` has 15 labels everywhere, except 16 at 60 labels in eight of ten
    repetitions, which is short of the 90% coverage. `race=asian` has 16 labels at 60 labels
    in the cheap tier only. `race=black` has 16 labels at 60 labels in all but the tenth
    repetition, which is exactly 90% coverage.
    """
    at_largest_budget = n_labels == 60
    if group == "gender=female":
        return n_labels // 2
    if group == "gender=male":
        return 16 if at_largest_budget and repetition <= 8 else 15
    if group == "race=asian":
        return 16 if at_largest_budget and tier == "cheap" else 15
    if group == "race=black":
        return 16 if at_largest_budget and repetition <= 9 else 10
    raise ValueError(group)


def subgroup_curves(kossen_scale):
    """Curves of the shared rows of one disease in both tiers, with four reporting groups.

    The budgets are 10, 20, 40 and 60 labels, so the overall risk has 15 or fewer labels at the
    first budget only. Kossen's error is `kossen_scale` times uniform's wherever a group has
    more than 15 labels, so every MSE ratio compared under the label threshold is its square.
    Where `race=black` has 15 or fewer labels, Kossen's error is a hundred times uniform's
    instead, which would move its ratio if those repetitions entered the MSE. `group_labels`
    gives the label counts of each group.
    """
    groups = {"gender=female": 0.4, "gender=male": 0.6, "race=asian": 0.3, "race=black": 0.2}
    rows = []
    for tier in ("cheap", "expensive"):
        for repetition in range(1, 11):
            for method, scale in (
                ("UniformSampleMean", 1.0),
                ("KossenActiveTesting", kossen_scale),
            ):
                for n_labels in (10, 20, 40, 60):
                    error = 0.1 * repetition * scale
                    row = {
                        "disease": "dr",
                        "surrogate_tier": tier,
                        "repetition": repetition,
                        "n_labels": n_labels,
                        "method": method,
                        "pool_size": 200,
                        "risk": 0.5 + error,
                        "reference_risk": 0.5,
                    }
                    for group, reference in groups.items():
                        labels = group_labels(group, tier, method, repetition, n_labels)
                        few_labels = labels <= 15
                        is_estimated = method != statistics.BASELINE
                        group_error = (
                            100 * error
                            if group == "race=black" and few_labels and is_estimated
                            else error
                        )
                        row |= {
                            f"risk {group}": reference + group_error,
                            f"reference_risk {group}": reference,
                            f"n_labels_{group}": labels,
                            f"pool_n_{group}": 50,
                        }
                    rows.append(row)
    return pd.DataFrame(rows)


def test_subgroup_ratio_summary_compares_a_group_only_where_it_has_more_than_15_labels():
    summary = statistics.subgroup_ratio_summary(
        subgroup_curves(kossen_scale=0.5), "KossenActiveTesting", n_boot=50, seed=0
    )

    rows = summary.set_index(["surrogate_tier", "group"])
    # Men fail on coverage, and Asian patients pass in the cheap tier only, so neither is
    # compared at any budget.
    shown = {statistics.OVERALL_GROUP, "gender=female", "race=black", statistics.ALL_GROUPS}
    assert set(summary.loc[summary["n_budgets"] != 0, "group"]) == shown
    # Half the error is a quarter of the MSE, in every group and every bootstrap replicate.
    for tier in ("cheap", "expensive"):
        for group in shown:
            row = rows.loc[(tier, group)]
            assert row["geo_mean_ratio"] == pytest.approx(0.25)
            assert (row["lo"], row["hi"]) == pytest.approx((0.25, 0.25))
    # Women have more than 15 labels from 40 labels on. The overall risk has the budget as its
    # labels, so it is compared at every budget but the first, of 10 labels.
    female = rows.loc[("cheap", "gender=female")]
    assert (female["first_n_labels"], female["n_budgets"], female["pool_n"]) == (40, 2, 50)
    overall = rows.loc[("cheap", statistics.OVERALL_GROUP)]
    assert (overall["first_n_labels"], overall["n_budgets"]) == (20, 3)
    # Black patients are compared at 60 labels, averaging over the nine repetitions with more
    # than 15 labels, so the tenth repetition's large Kossen error leaves the ratio at 0.25.
    black = rows.loc[("expensive", "race=black")]
    assert (black["first_n_labels"], black["n_budgets"]) == (60, 1)


def fully_labeled_curves():
    """Curves of uniform and balanced stratified sampling for one group of 30 pool members.

    Ten repetitions at budgets 40, 60, 80 and 100. Uniform labels 20 members at every budget.
    Balanced labels 20 at the first two budgets and all 30 from 80 labels on, where its error
    is exactly zero. Before that its error is half of uniform's.
    """
    rows = []
    for repetition in range(1, 11):
        for method in ("UniformSampleMean", "StratifiedSampleMeanBalanced"):
            for n_labels in (40, 60, 80, 100):
                balanced = method != statistics.BASELINE
                labels = 30 if balanced and n_labels >= 80 else 20
                error = 0.1 * repetition * (0.5 if balanced else 1.0)
                group_error = 0.0 if labels == 30 else error
                rows.append(
                    {
                        "disease": "dr",
                        "surrogate_tier": statistics.NO_SURROGATE_TIER,
                        "repetition": repetition,
                        "n_labels": n_labels,
                        "method": method,
                        "pool_size": 200,
                        "risk": 0.5 + error,
                        "reference_risk": 0.5,
                        "risk race=asian": 0.3 + group_error,
                        "reference_risk race=asian": 0.3,
                        "n_labels_race=asian": labels,
                        "pool_n_race=asian": 30,
                    }
                )
    return pd.DataFrame(rows)


def test_subgroup_ratio_summary_leaves_out_the_budgets_where_a_group_is_fully_labeled():
    tiers = (statistics.NO_SURROGATE_TIER,)
    summary = statistics.subgroup_ratio_summary(
        fully_labeled_curves(),
        "StratifiedSampleMeanBalanced",
        n_boot=50,
        seed=0,
        tiers=tiers,
        exclude_fully_labeled=True,
    )

    assert set(summary["surrogate_tier"]) == set(tiers)
    asian = summary.set_index("group").loc["race=asian"]
    # The group is compared at 40 and 60 labels, where half the error is a quarter of the MSE.
    # At 80 and 100 labels every member is labeled, the error is zero and no ratio exists.
    assert (asian["first_n_labels"], asian["n_budgets"]) == (40, 2)
    assert asian["geo_mean_ratio"] == pytest.approx(0.25)
    assert (asian["n_budgets_fully_labeled"], asian["fully_labeled_from"]) == (2, 80)
    # The overall risk is never fully labeled.
    overall = summary.set_index("group").loc[statistics.OVERALL_GROUP]
    assert (overall["n_budgets"], overall["n_budgets_fully_labeled"]) == (4, 0)
    assert np.isnan(overall["fully_labeled_from"])

    # Without the option, the exact estimates enter as a zero MSE and the ratio collapses.
    with warnings.catch_warnings():
        # The logarithm of the zero MSE warns, which is the collapse this option prevents.
        warnings.simplefilter("ignore", RuntimeWarning)
        collapsed = statistics.subgroup_ratio_summary(
            fully_labeled_curves(), "StratifiedSampleMeanBalanced", n_boot=50, seed=0, tiers=tiers
        )
    assert collapsed.set_index("group").loc["race=asian", "geo_mean_ratio"] == 0.0
    assert "n_budgets_fully_labeled" not in collapsed.columns


def test_stratified_subgroup_curves_take_each_group_from_the_run_stratified_by_its_attribute(
    suite_dir,
):
    with pytest.warns(LegacySuiteWarning):
        suite = load_suite(suite_dir)
    methods = statistics.SURROGATE_FREE_METHODS
    curves = stratified_subgroup_curves(
        suite, ("gender", "race"), methods, statistics.NO_SURROGATE_TIER
    )

    # One tier run per disease is read: four repetitions, two budgets and three methods.
    assert set(curves["surrogate_tier"]) == {statistics.NO_SURROGATE_TIER}
    assert set(curves["method"]) == {statistics.BASELINE, *methods}
    assert len(curves) == 2 * 4 * 2 * 3
    # Black patients get half of the labels in the rows stratified on race, none in those
    # stratified on gender and a quarter in the shared rows of uniform sampling.
    stratified = curves[curves["method"].isin(methods)]
    assert (stratified["n_labels_race=black"] == stratified["n_labels"] // 2).all()
    uniform = curves[curves["method"] == statistics.BASELINE]
    assert (uniform["n_labels_race=black"] == uniform["n_labels"] // 4).all()

    with pytest.raises(SuiteError, match="stratified by gender"):
        stratified_subgroup_curves(suite, ("race",), methods, statistics.NO_SURROGATE_TIER)


def test_report_writes_the_subgroup_ratios_of_the_stratified_baselines(legacy_report):
    summary = pd.read_csv(
        legacy_report.directory / "analysis" / "subgroup_ratio_summary_stratified.csv"
    )
    assert set(summary["method"]) == set(statistics.SURROGATE_FREE_METHODS)
    # Per disease and method: the overall risk, the one subgroup and the mean over groups.
    assert len(summary) == 2 * 2 * 3
    assert set(summary["surrogate_tier"]) == {statistics.NO_SURROGATE_TIER}
    assert {"n_budgets_fully_labeled", "fully_labeled_from", "p", "p_holm"} <= set(summary.columns)


def test_oracle_diagnostic_correlations_relate_each_diagnostic_to_the_log_mse_ratio():
    # Three oracle settings per disease whose MSE ratio equals the predicted variance ratio,
    # and falls as the proxy correlation rises. A real surrogate (with a tier) is ignored.
    rows = []
    for disease in ("dr", "glaucoma"):
        for ratio, correlation in ((0.01, 0.9), (0.1, 0.6), (0.5, 0.3)):
            for method in statistics.SURROGATE_QUALITY_METHODS:
                rows.append(
                    {
                        "disease": disease,
                        "surrogate_tier": np.nan,
                        "method": method,
                        "geo_mean_ratio": ratio,
                        "kossen_predicted_variance_ratio": ratio,
                        "ppat_proxy_correlation": correlation,
                    }
                )
    rows.append({**rows[0], "surrogate_tier": "cheap", "geo_mean_ratio": 50.0})

    correlations = statistics.oracle_diagnostic_correlations(pd.DataFrame(rows))

    indexed = correlations.set_index(["method", "disease"])
    assert len(correlations) == 2 * 3
    kossen = indexed.loc[("KossenActiveTesting", statistics.ALL_DISEASES)]
    assert (kossen["n_settings"], kossen["diagnostic_scale"]) == (6, "log")
    assert kossen["pearson"] == pytest.approx(1.0)
    ppat = indexed.loc[("PredictionPoweredActiveTesting", "dr")]
    assert (ppat["n_settings"], ppat["diagnostic_scale"]) == (3, "linear")
    assert ppat["spearman"] == pytest.approx(-1.0)
    # Two settings are too few for a correlation.
    assert statistics.oracle_diagnostic_correlations(pd.DataFrame(rows[:4])).empty


def test_predicted_variance_ratio_accuracy_compares_each_method_with_its_prediction():
    # A real setting whose measured Kossen ratio is 10% above the prediction, and an oracle
    # setting whose prediction is twice too pessimistic. PPAT is compared with its own
    # prediction in the real setting, and has none in the oracle setting.
    real = {
        "disease": "dr",
        "surrogate_kind": "forest",
        "proxy_kind": "imagenet_probe",
        "oracle_noise": 0.0,
        "surrogate_tier": "cheap",
        "method": "KossenActiveTesting",
        "geo_mean_ratio": 1.1,
        "lo": 0.9,
        "hi": 1.3,
        "kossen_predicted_variance_ratio": 1.0,
        "ppat_predicted_variance_ratio": 0.8,
    }
    oracle = {
        **real,
        "surrogate_kind": "oracle",
        "proxy_kind": "oracle",
        "surrogate_tier": np.nan,
        "geo_mean_ratio": 0.1,
        "lo": 0.05,
        "hi": 0.15,
        "kossen_predicted_variance_ratio": 0.2,
        "ppat_predicted_variance_ratio": np.nan,
    }
    ppat = {**real, "method": "PredictionPoweredActiveTesting", "geo_mean_ratio": 0.6}
    ppat |= {"lo": 0.5, "hi": 0.7}
    quality = pd.DataFrame([real, ppat, oracle])

    accuracy = statistics.predicted_variance_ratio_accuracy(quality)

    # Kossen first, ordered by the prediction, so its oracle setting comes first.
    kossen = accuracy[accuracy["method"] == "KossenActiveTesting"]
    assert accuracy["method"].tolist()[:2] == ["KossenActiveTesting"] * 2
    assert kossen["surrogate_kind"].tolist() == ["oracle", "forest"]
    assert kossen["measured_over_predicted"].tolist() == pytest.approx([0.5, 1.1])
    assert kossen["measured_minus_predicted"].tolist() == pytest.approx([-0.1, 0.1])
    # The oracle prediction of 0.2 lies outside the interval of the measured ratio.
    assert kossen["predicted_in_interval"].tolist() == [False, True]
    # PPAT is compared with its own predicted variance ratio, not with Kossen's.
    ppat_rows = accuracy[accuracy["method"] == "PredictionPoweredActiveTesting"]
    assert ppat_rows["predicted_variance_ratio"].tolist() == [0.8]
    assert ppat_rows["measured_over_predicted"].tolist() == pytest.approx([0.75])
    assert ppat_rows["predicted_in_interval"].tolist() == [False]
    # A method whose diagnostic the runs did not record has nothing to compare.
    only_kossen = quality.drop(columns="ppat_predicted_variance_ratio")
    assert set(statistics.predicted_variance_ratio_accuracy(only_kossen)["method"]) == {
        "KossenActiveTesting"
    }
    without = only_kossen.drop(columns="kossen_predicted_variance_ratio")
    assert statistics.predicted_variance_ratio_accuracy(without).empty


def test_surrogate_diagnostics_fill_unrecorded_values_from_the_recomputed_file(suite_dir):
    from active_testing_benchmark.reporting.suite import (
        load_suite,
        recomputed_diagnostics,
        surrogate_diagnostics,
        tuning_diagnostics_path,
    )

    with pytest.warns(LegacySuiteWarning):
        suite = load_suite(suite_dir)
    recorded = surrogate_diagnostics(suite)
    assert "ppat_variance_gain" not in recorded.columns
    assert recomputed_diagnostics(suite_dir).empty

    # The recomputed file holds a new diagnostic for every run, and for one run a value of a
    # recorded diagnostic that differs from the recorded one.
    rows = [
        {**recorded.loc[index, statistics.RUN_KEYS], "diagnostic": name, "recomputed": value}
        for index in recorded.index
        for name, value in (("ppat_variance_gain", 1.0 + index), ("kossen_variance_gain", 99.0))
    ]
    pd.DataFrame(rows).assign(stored=np.nan).to_csv(
        tuning_diagnostics_path(suite_dir), index=False
    )

    filled = surrogate_diagnostics(suite)

    # The new diagnostic is added per run, and no recorded value is replaced.
    assert filled["ppat_variance_gain"].tolist() == [1.0 + index for index in recorded.index]
    pd.testing.assert_frame_equal(filled[recorded.columns], recorded)


def test_subgroup_ratio_summary_keeps_a_left_out_group_as_a_row_without_estimates():
    curves = subgroup_curves(kossen_scale=0.5)
    summary = statistics.subgroup_ratio_summary(curves, "KossenActiveTesting", n_boot=50, seed=0)

    # Asian patients never pass the label rule in both tiers, so they keep a row per tier
    # with their attribute and pool size, no compared budgets and no estimates.
    asian = summary[summary["group"] == "race=asian"].set_index("surrogate_tier")
    assert sorted(asian.index) == ["cheap", "expensive"]
    assert (asian["attribute"] == "race").all()
    assert (asian["pool_n"] == 50).all()
    assert (asian["n_budgets"] == 0).all()
    estimates = ["first_n_labels", "geo_mean_ratio", "lo", "hi", "p", "p_holm"]
    assert asian[estimates].isna().all().all()

    # Without Asian patients in the curves, every compared row is the same: the left-out
    # group is outside the Holm family and outside the geometric mean over the shown groups.
    without_asian = curves.drop(columns=[c for c in curves.columns if c.endswith("race=asian")])
    reference = statistics.subgroup_ratio_summary(
        without_asian, "KossenActiveTesting", n_boot=50, seed=0
    )
    compared = summary[summary["group"] != "race=asian"].reset_index(drop=True)
    pd.testing.assert_frame_equal(compared, reference)


def test_subgroup_ratio_summary_holm_adjusts_over_every_group_and_across_group_row():
    summary = statistics.subgroup_ratio_summary(
        subgroup_curves(kossen_scale=0.5), "KossenActiveTesting", n_boot=50, seed=0
    )

    summary = summary[summary["n_budgets"] != 0]  # men and Asian patients are left out
    # Every replicate lies below a ratio of 1, so each p-value is the floor of 1 / 50.
    assert summary["p"].tolist() == pytest.approx([0.02] * len(summary))
    # The family is women, Black patients and the across-group mean in both tiers, six tests,
    # so Holm multiplies the smallest p-value by 6 and the running maximum keeps that value.
    # The overall risk is outside the family, since the overall summary already tests it.
    family = summary[summary["group"] != statistics.OVERALL_GROUP]
    assert family["p_holm"].tolist() == pytest.approx([6 * 0.02] * 6)
    overall = summary[summary["group"] == statistics.OVERALL_GROUP]
    assert overall["p_holm"].isna().all()


def test_overall_significance_carries_the_overall_p_holm_into_the_overall_row():
    summary = pd.DataFrame(
        [
            subgroup_summary_row(statistics.OVERALL_GROUP, 0.71, 0.001, np.nan),
            subgroup_summary_row("gender=female", 0.73, 0.01, 0.06),
            subgroup_summary_row(statistics.ALL_GROUPS, 0.8, 0.02, 0.04),
            subgroup_summary_row("race=asian", np.nan, np.nan, np.nan) | {"n_budgets": 0},
        ]
    )
    overall = pd.DataFrame(
        [
            {"disease": "dr", "surrogate_tier": "cheap", "method": method, "p_holm": p_holm}
            for method, p_holm in (
                ("KossenActiveTesting", 0.003),
                ("PredictionPoweredActiveTesting", 0.9),
            )
        ]
        + [
            {
                "disease": "dr",
                "surrogate_tier": "expensive",
                "method": "KossenActiveTesting",
                "p_holm": 0.7,
            }
        ]
    )

    marked = statistics.with_overall_significance(summary, overall, "KossenActiveTesting")

    rows = marked.set_index("group")
    # The overall row takes the p_holm of the same disease, tier and method in the overall
    # analysis. The subgroup family keeps its own Holm adjustment.
    assert rows.loc[statistics.OVERALL_GROUP, "p_holm"] == pytest.approx(0.003)
    assert rows.loc[statistics.OVERALL_GROUP, "p_holm_family"] == "overall"
    assert rows.loc["gender=female", "p_holm"] == pytest.approx(0.06)
    assert rows.loc[statistics.ALL_GROUPS, "p_holm"] == pytest.approx(0.04)
    compared = rows.drop(index=[statistics.OVERALL_GROUP, "race=asian"])
    assert set(compared["p_holm_family"]) == {"subgroup"}
    # A group left out by the label rule is tested in no family.
    assert rows.loc["race=asian", "p_holm_family"] == ""
    assert summary["p_holm"].isna().iloc[0]  # the input is left unchanged


def test_subgroup_ratio_interval_plot_marks_the_overall_row_from_the_overall_analysis():
    summary = pd.DataFrame(
        [
            subgroup_summary_row(statistics.OVERALL_GROUP, 0.71, 0.001, np.nan),
            subgroup_summary_row("gender=female", 0.73, 0.01, 0.06),
        ]
    )
    overall = pd.DataFrame(
        [
            {
                "disease": "dr",
                "surrogate_tier": "cheap",
                "method": "KossenActiveTesting",
                "p_holm": 0.01,
            }
        ]
    )
    marked = statistics.with_overall_significance(summary, overall, "KossenActiveTesting")
    counts = subgroup_counts("dr", {statistics.OVERALL_GROUP: (500, 41)})

    figure = figures.subgroup_ratio_interval_plot(marked, counts)

    texts = {text.get_text() for ax in figure.axes for text in ax.texts}
    assert "0.71" in texts
    assert "0.73" not in texts


def synthetic_dr_metadata():
    """A FairVision-style DR metadata table: ten validation images and two others.

    The validation split has three positives (two women, one man, all white) and seven
    negatives (three women, four men, one white and six Black patients). The training and
    test rows are outside the evaluation source and must not count.
    """
    positive, negative = "vision threatening dr", "non-vision threatening dr"
    rows = [
        *[("validation", positive, "female", "white")] * 2,
        ("validation", positive, "male", "white"),
        ("validation", negative, "female", "white"),
        *[("validation", negative, "female", "black")] * 2,
        *[("validation", negative, "male", "black")] * 4,
        ("training", positive, "female", "asian"),
        ("test", positive, "male", "asian"),
    ]
    return pd.DataFrame(rows, columns=["use", "dr", "gender", "race"])


def test_expected_pool_counts_follow_the_class_allocation_of_the_pool_with_ties_to_negatives():
    counts = pool_counts.expected_pool_counts(
        synthetic_dr_metadata(), "dr", "validation", pool_size=5
    ).set_index("group")

    # Five places for 3 positives and 7 negatives give quotas of 1.5 and 3.5. The tied
    # remainder goes to the negatives, so a pool holds 1 of 3 positives and 4 of 7 negatives.
    expected = {
        statistics.OVERALL_GROUP: (5, 1),
        "gender=female": (2 / 3 + 3 * 4 / 7, 2 / 3),
        "gender=male": (1 / 3 + 4 * 4 / 7, 1 / 3),
        "race=white": (1 + 4 / 7, 1),
        "race=black": (6 * 4 / 7, 0),
    }
    assert set(counts.index) == set(expected)
    for group, (n, pos) in expected.items():
        assert (counts.loc[group, "n"], counts.loc[group, "pos"]) == pytest.approx((n, pos))


def subgroup_summary_row(group, geo_mean_ratio, p, p_holm):
    """One row of a hand-made subgroup summary of DR in the cheap tier."""
    return {
        "disease": "dr",
        "surrogate_tier": "cheap",
        "attribute": group.split("=")[0] if "=" in group else "",
        "group": group,
        "pool_n": 50.0 if "=" in group else np.nan,
        "n_budgets": np.nan if group == statistics.ALL_GROUPS else 40.0,
        "geo_mean_ratio": geo_mean_ratio,
        "lo": geo_mean_ratio * 0.9,
        "hi": geo_mean_ratio * 1.1,
        "p": p,
        "p_holm": p_holm,
    }


def test_subgroup_ratio_interval_plot_marks_the_intervals_that_are_significant_after_holm():
    summary = pd.DataFrame(
        [
            # Significant before Holm only, so not marked.
            subgroup_summary_row(statistics.OVERALL_GROUP, 0.71, 0.001, np.nan),
            subgroup_summary_row("gender=female", 0.73, 0.01, 0.06),
            # Significant after Holm, so marked with its ratio.
            subgroup_summary_row("gender=male", 0.62, 0.001, 0.02),
            subgroup_summary_row(statistics.ALL_GROUPS, 1.37, 0.001, 0.003),
        ]
    )

    counts = subgroup_counts("dr", {statistics.OVERALL_GROUP: (500, 41)})

    figure = figures.subgroup_ratio_interval_plot(summary, counts)

    texts = {text.get_text() for ax in figure.axes for text in ax.texts}
    assert {"0.62", "1.37"} <= texts
    assert not {"0.71", "0.73"} & texts


def subgroup_counts(disease, counts_by_group):
    """Expected pool counts in the format of `pool_counts.suite_pool_counts`."""
    return pd.DataFrame(
        [
            {"disease": disease, "group": group, "n": n, "pos": pos}
            for group, (n, pos) in counts_by_group.items()
        ]
    )


# Expected counts per 500-image pool of the development suite (ticket 09 of the thesis draft).
DEVELOPMENT_POOL_COUNTS = {
    "dr": {
        statistics.OVERALL_GROUP: (500, 41),
        "gender=female": (280.03, 21.2),
        "gender=male": (219.97, 19.8),
        "race=white": (381.2, 29.6),
        "race=black": (78.9, 9.9),
        "race=asian": (39.9, 1.0),
    },
    "glaucoma": {
        statistics.OVERALL_GROUP: (500, 244),
        "gender=female": (298.4, 137.7),
        "gender=male": (201.6, 106.3),
        "race=white": (388.6, 174.2),
        "race=black": (74.6, 51.9),
        "race=asian": (36.8, 17.0),
    },
}


def rendered_extents(figure, artists):
    """Window extents of the visible `artists` of a drawn figure, in display pixels."""
    renderer = figure.canvas.get_renderer()
    return [
        artist.get_window_extent(renderer)
        for artist in artists
        if artist.get_visible() and artist.get_text()
    ]


def test_subgroup_ratio_interval_plot_shows_counts_left_of_each_panel_and_names_groups_once():
    groups = [*DEVELOPMENT_POOL_COUNTS["dr"], statistics.ALL_GROUPS]
    # Ratios from 0.4 to 1.6, so the axis carries the close ticks 1.25 and 1.5.
    ratios = np.linspace(0.45, 1.45, len(groups))
    summary = pd.DataFrame(
        [
            subgroup_summary_row(group, ratio, p=0.5, p_holm=0.5)
            | {"disease": disease, "surrogate_tier": tier}
            for disease in DEVELOPMENT_POOL_COUNTS
            for tier in ("cheap", "expensive")
            for group, ratio in zip(groups, ratios)
        ]
    )
    counts = pd.concat(
        [
            subgroup_counts(disease, by_group)
            for disease, by_group in DEVELOPMENT_POOL_COUNTS.items()
        ]
    )

    figure = figures.subgroup_ratio_interval_plot(summary, counts)
    FigureCanvasAgg(figure).draw()

    dr_ax, glaucoma_ax = figure.axes
    # Every group but the across-group mean has a rounded N and pos., under two headers.
    dr_texts = [text.get_text() for text in dr_ax.texts]
    assert sorted(dr_texts) == sorted(
        ["N", "pos.", "500", "41", "280", "21", "220", "20", "381", "30", "79", "10", "40", "1"]
    )
    glaucoma_texts = {text.get_text() for text in glaucoma_ax.texts}
    assert {"244", "138", "106", "174", "52", "17"} <= glaucoma_texts
    # Group names only on the left of the first panel.
    names = [label.get_text() for label in dr_ax.get_yticklabels() if label.get_visible()]
    assert set(names) == {figures._group_label(group) for group in groups}
    assert not rendered_extents(figure, glaucoma_ax.get_yticklabels())
    # The names, the DR counts, the DR panel and the glaucoma counts follow from left to right.
    name_right = max(box.x1 for box in rendered_extents(figure, dr_ax.get_yticklabels()))
    assert name_right < min(box.x0 for box in rendered_extents(figure, dr_ax.texts))
    assert max(box.x1 for box in rendered_extents(figure, dr_ax.texts)) < dr_ax.bbox.x0
    glaucoma_counts = rendered_extents(figure, glaucoma_ax.texts)
    assert dr_ax.bbox.x1 < min(box.x0 for box in glaucoma_counts)
    assert max(box.x1 for box in glaucoma_counts) < glaucoma_ax.bbox.x0
    # Ratio tick labels keep the intended gap as drawn, and 1 is always labeled.
    gap = figures.TICK_LABEL_GAP * figure.dpi / 72
    for ax in (dr_ax, glaucoma_ax):
        labels = [label for label in ax.get_xticklabels() if label.get_visible()]
        assert "1" in {label.get_text() for label in labels}
        boxes = sorted(rendered_extents(figure, labels), key=lambda box: box.x0)
        assert all(right.x0 - left.x1 >= gap for left, right in pairwise(boxes))


def test_subgroup_ratio_interval_plot_greys_out_a_left_out_group_without_an_interval():
    compared = [
        subgroup_summary_row(group, ratio, p=0.001, p_holm=0.01)
        for group, ratio in (
            (statistics.OVERALL_GROUP, 0.8),
            ("gender=female", 0.9),
            ("race=black", 0.7),
            (statistics.ALL_GROUPS, 0.85),
        )
    ]
    # Left out at every budget. Even leftover estimates must neither draw an interval, move
    # the axis nor print a ratio, since only `n_budgets` 0 decides that a row is left out.
    left_out = subgroup_summary_row("race=asian", 0.05, p=0.001, p_holm=0.001)
    left_out |= {"n_budgets": 0, "lo": 0.01, "hi": 20.0}
    counts = subgroup_counts(
        "dr",
        {
            group: DEVELOPMENT_POOL_COUNTS["dr"][group]
            for group in (statistics.OVERALL_GROUP, "gender=female", "race=black", "race=asian")
        },
    )

    figure = figures.subgroup_ratio_interval_plot(pd.DataFrame([*compared, left_out]), counts)
    reference = figures.subgroup_ratio_interval_plot(pd.DataFrame(compared), counts)
    FigureCanvasAgg(figure).draw()

    (ax,) = figure.axes
    grey = figures.LEFT_OUT_COLOR
    # The group keeps its name in the last row, after Race: Black, drawn in grey.
    labels = {label.get_text(): label for label in ax.get_yticklabels()}
    assert ax.get_yticks()[0] == 0
    assert ax.get_yticklabels()[0].get_text() == "Race: Asian"
    assert labels["Race: Asian"].get_color() == grey
    assert labels["Race: Black"].get_color() != grey
    # Its N and pos. columns stay, in grey, and "too few labels" replaces the interval.
    on_row = {text.get_text(): text for text in ax.texts if text.xy[1] == 0}
    assert set(on_row) == {"40", "1", "too few labels"}
    assert all(text.get_color() == grey for text in on_row.values())
    assert all(text.get_color() != grey for text in ax.texts if text.xy[1] != 0)
    # No interval on the row, and the axis and the marks come from the compared rows.
    interval_heights = [y for bar in ax.containers for y in bar.lines[0].get_ydata()]
    assert len(interval_heights) == 4
    assert all(abs(y) > 0.5 for y in interval_heights)
    assert ax.get_xlim() == reference.axes[0].get_xlim()
    assert "0.05" not in {text.get_text() for text in ax.texts}


def test_figure_style_lays_out_text_in_the_font_the_figures_are_drawn_in():
    # Figures are laid out inside `figure_style` but saved after it, so a different font
    # inside it would size the layout for text narrower or wider than the one drawn.
    font = FontProperties(size=10)
    drawn = findfont(font)
    with figures.figure_style():
        assert findfont(font) == drawn


# Labels per race group (White, Black, Asian) at 20% of the pool (100 of 500 labels) in the
# expensive tier, for the two repetitions of `allocation_curves`.
EXPENSIVE_ALLOCATION_AT_100 = {
    "UniformSampleMean": ((76, 16, 8), (74, 18, 8)),
    "KossenActiveTesting": ((74, 20, 6), (70, 22, 8)),
    "StratifiedSampleMeanBalanced": ((33, 33, 34), (33, 34, 33)),
}


def allocation_curves(pool_size: int = 500):
    """Race allocation curves of DR, as `suite.label_allocation_curves` returns them.

    Two repetitions in both tiers at 10% and 20% of a pool of `pool_size` patients, 70% of
    them White, 20% Black and 10% Asian. At 20% in the expensive tier the counts of a pool of
    500 are those of `EXPENSIVE_ALLOCATION_AT_100`, and they scale with the pool size.
    Everywhere else every group has a third of the labels, so a table that read the cheap
    tier or the budget of 10% would show other numbers.
    """
    groups = ("race=white", "race=black", "race=asian")
    pool = dict(zip(groups, (0.7 * pool_size, 0.2 * pool_size, 0.1 * pool_size)))
    scale = pool_size / 500
    rows = []
    for tier in ("cheap", "expensive"):
        for method, repetitions in EXPENSIVE_ALLOCATION_AT_100.items():
            for repetition, counts_at_100 in enumerate(repetitions, start=1):
                for share in (0.1, 0.2):
                    n_labels = round(share * pool_size)
                    at_20 = tier == "expensive" and share == 0.2
                    counts = (
                        tuple(scale * count for count in counts_at_100)
                        if at_20
                        else (n_labels / 3,) * 3
                    )
                    rows.append(
                        {
                            "disease": "dr",
                            "surrogate_tier": tier,
                            "method": method,
                            "repetition": repetition,
                            "n_labels": n_labels,
                            "pool_size": pool_size,
                            **{f"n_labels_{g}": count for g, count in zip(groups, counts)},
                            **{f"pool_n_{g}": size for g, size in pool.items()},
                        }
                    )
    return pd.DataFrame(rows)


def test_label_allocation_averages_the_labels_per_group_at_20_percent_in_the_expensive_tier():
    allocation = statistics.label_allocation(allocation_curves(), "race")

    rows = allocation.set_index(["method", "group"])["mean_labels"]
    assert set(allocation["n_labels"]) == {100}
    assert set(allocation["surrogate_tier"]) == {"expensive"}
    assert rows[("UniformSampleMean", "race=white")] == pytest.approx(75)
    assert rows[("UniformSampleMean", "race=black")] == pytest.approx(17)
    assert rows[("UniformSampleMean", "race=asian")] == pytest.approx(8)
    assert rows[("KossenActiveTesting", "race=black")] == pytest.approx(21)
    assert rows[("KossenActiveTesting", "race=asian")] == pytest.approx(7)
    assert rows[("StratifiedSampleMeanBalanced", "race=asian")] == pytest.approx(33.5)
    pool_n = allocation.set_index(["method", "group"])["pool_n"]
    assert pool_n[("KossenActiveTesting", "race=white")] == pytest.approx(350)
    # Uniform first, then the order of the ratio table, and the groups by pool size.
    assert list(allocation["method"].unique()) == [
        "UniformSampleMean",
        "StratifiedSampleMeanBalanced",
        "KossenActiveTesting",
    ]
    assert list(allocation["group"].unique()) == ["race=white", "race=black", "race=asian"]


def test_label_allocation_reads_the_same_share_of_a_larger_pool():
    # The final protocol's pool of 1,000 images: 20% is 200 labels, not the 100 of development.
    allocation = statistics.label_allocation(allocation_curves(pool_size=1000), "race")

    rows = allocation.set_index(["method", "group"])["mean_labels"]
    assert set(allocation["n_labels"]) == {200}
    assert rows[("UniformSampleMean", "race=white")] == pytest.approx(150)
    assert rows[("StratifiedSampleMeanBalanced", "race=asian")] == pytest.approx(67)


def test_label_allocation_fails_without_rows_at_the_share():
    with pytest.raises(ValueError, match="No expensive tier rows at 16% of the pool"):
        statistics.label_allocation(allocation_curves(), "race", share=0.16)


def test_subgroup_ratio_table_lists_the_groups_by_attribute_without_the_overall_risk():
    better = {"geo_mean_ratio": 0.2, "lo": 0.1, "hi": 0.3, "p_holm": 0.01, "n_budgets": 40.0}
    worse = {"geo_mean_ratio": 3, "lo": 2, "hi": 4, "p_holm": 0.01, "n_budgets": 40.0}
    left_out = {"n_budgets": 0.0}
    rows = {
        statistics.OVERALL_GROUP: worse,
        "gender=female": worse,
        "gender=male": better,
        "race=white": better | {"p_holm": 0.5},
        "race=asian": left_out,
        statistics.ALL_GROUPS: better | {"n_budgets": np.nan},
    }
    summary = pd.DataFrame(
        [
            {
                "disease": "dr",
                "surrogate_tier": tier,
                "attribute": group.split("=")[0] if "=" in group else "",
                "group": group,
                **values,
            }
            for group, values in rows.items()
            for tier in ("cheap", "expensive")
        ]
    )

    counts = pd.DataFrame(
        {
            "disease": "dr",
            "group": ["gender=female", "gender=male", "race=white", "race=asian"],
            "n": [55.4, 44.6, 77.2, 7.8],
            "pos": [4.0, 5.0, 6.0, 0.6],
        }
    )

    lines = tables.subgroup_ratio_table_latex(summary, counts).splitlines()

    better_text = r"\textbf{0.20 [0.10, 0.30]}"
    worse_text = r"3.00 [2.00, 4.00]$^{\boldsymbol{\dagger}}$"
    assert lines[lines.index(r"\midrule") :] == [
        r"\midrule",
        rf"Gender & Female & 55 & 4 & {worse_text} & {worse_text} \\",
        rf" & Male & 45 & 5 & {better_text} & {better_text} \\",
        r"\midrule",
        r"Race & White & 77 & 6 & 0.20 [0.10, 0.30] & 0.20 [0.10, 0.30] \\",
        r" & Asian & 8 & 1 & -- & -- \\",
        r"\midrule",
        rf"\multicolumn{{2}}{{l}}{{Across groups}} &  &  & {better_text} & {better_text} \\",
        r"\bottomrule",
        r"\end{tabular}",
    ]


def test_allocation_table_has_a_row_per_method_and_a_column_per_disease_and_group():
    dr = allocation_curves()
    curves = pd.concat([dr, dr.assign(disease="glaucoma")], ignore_index=True)
    allocation = statistics.label_allocation(curves, "race")

    latex = tables.allocation_table_latex(allocation)

    lines = latex.splitlines()
    assert lines[0] == r"\begin{tabular}{lcccccc}" and lines[-1] == r"\end{tabular}"
    assert r"\multicolumn{3}{c}{DR} & \multicolumn{3}{c}{Glaucoma}" in latex
    assert "Method & White & Black & Asian & White & Black & Asian" in latex
    method_rows = [line for line in lines if line.split(" & ")[0] in {"Uniform", "Kossen"}]
    assert method_rows == [
        r"Uniform & 75.0 & 17.0 & 8.0 & 75.0 & 17.0 & 8.0 \\",
        r"Kossen & 72.0 & 21.0 & 7.0 & 72.0 & 21.0 & 7.0 \\",
    ]
    assert r"Stratified (bal.) & 33.0 & 33.5 & 33.5" in latex


def diagnostics_run(disease, surrogate_kind, proxy_kind, **diagnostics):
    """One row of `suite.surrogate_diagnostics`, with variance gains as the benchmark records."""
    setting = {"surrogate_kind": surrogate_kind, "proxy_kind": proxy_kind, "oracle_noise": 0.0}
    return {"disease": disease, **setting, **diagnostics}


def test_diagnostics_table_shows_the_four_real_settings_with_predicted_variance_ratios():
    real = {
        "kossen_score_spearman": -0.08,
        "kossen_variance_gain": 0.9,
        "oracle_variance_gain": 58.0,
        "target_variance_gain": 0.81,
        "confidence_oracle_variance_gain": 1.25,
        "ase_relative_bias": 0.2,
        "ppat_proxy_correlation": 0.13,
        "ppat_variance_gain": 1.25,
        "surrogate_nll": 0.3,
    }
    diagnostics = pd.DataFrame(
        [
            *(
                diagnostics_run(disease, *kinds, **real)
                for disease in ("dr", "glaucoma")
                for kinds in (("forest", "imagenet_probe"), ("resnet_ensemble", "resnet_ensemble"))
            ),
            # An oracle surrogate belongs to no tier and is left out.
            diagnostics_run("dr", "oracle", "oracle", **real | {"kossen_variance_gain": 50.0}),
        ]
    ).assign(kossen_error_auc=[0.78, 0.83, None, 0.65, 1.0])

    frame = tables.diagnostics_table_csv(diagnostics)
    latex = tables.diagnostics_table_latex(frame)

    # Nine diagnostics in each of the four real settings.
    assert len(frame) == 9 * 4
    assert set(frame["surrogate_tier"]) == {"cheap", "expensive"}
    values = frame.set_index(["disease", "surrogate_tier", "diagnostic"])["value"]
    # Every variance gain is shown as its inverse: 0.9 becomes 1.11 and 58 becomes 0.017.
    assert values[("dr", "cheap", "kossen_predicted_variance_ratio")] == pytest.approx(1 / 0.9)
    assert values[("dr", "cheap", "oracle_predicted_variance_ratio")] == pytest.approx(1 / 58)
    assert not frame["diagnostic"].str.contains("gain").any()
    assert "gain" not in latex.lower()
    rows = {line.split(" & ")[0]: line for line in latex.splitlines() if " & " in line}
    assert rows["Predicted variance ratio, Kossen"].endswith(" & ".join(["1.11"] * 4) + r" \\")
    assert rows["Predicted variance ratio, optimal proposal"].count("0.017") == 2
    # PPAT has its own predicted variance ratio, on the same scale as Kossen's.
    assert rows["Predicted variance ratio, PPAT"].endswith(" & ".join(["0.80"] * 4) + r" \\")
    assert rows["ASE relative bias"].count(r"+20\%") == 4
    assert rows["Spearman correlation of expected and true loss"].count("$-$0.08") == 4
    # Glaucoma with the forest has no error AUC, shown as a dash.
    assert rows["AUC of expected loss for misclassified images"].endswith(
        r"0.78 & 0.83 & -- & 0.65 \\"
    )
    diagnostic_rows = [line for line in latex.splitlines() if line.endswith(r"\\")][2:]
    assert len(diagnostic_rows) == 9


ASE_BUDGETS = (0.1, 0.2, 0.3, 0.4)


def ratio_curve_rows(mse_ratio, budgets=(0.1, 0.2, 0.3, 0.5), **bounds):
    """Rows of `statistics.ratio_curves` for PPAT, with the same ratio at every budget.

    Covers both diseases in the expensive tier. `bounds` replaces the interval bounds, which
    equal the ratio by default.
    """
    ratios = {"mse_ratio": mse_ratio, "lo": mse_ratio, "hi": mse_ratio}
    ratios |= {"sim_lo": mse_ratio, "sim_hi": mse_ratio, **bounds}
    return pd.DataFrame(
        [
            {
                "disease": disease,
                "surrogate_tier": "expensive",
                "method": "PredictionPoweredActiveTesting",
                "budget": budget,
                **ratios,
            }
            for disease in SEEDS
            for budget in budgets
        ]
    )


def test_label_savings_are_zero_at_a_ratio_of_one():
    savings = statistics.label_savings(ratio_curve_rows(1.0), {"dr": 1000, "glaucoma": 500})

    # The number of labels follows the pool size of each disease.
    n_labels = savings.groupby("disease")["n_labels"].apply(list)
    assert n_labels["dr"] == [100, 200, 300, 500]
    assert n_labels["glaucoma"] == [50, 100, 150, 250]
    for column in ("labels_saved", "share_saved"):
        for suffix in statistics.SAVINGS_RATIO_COLUMNS:
            assert savings[f"{column}{suffix}"].to_numpy() == pytest.approx(0, abs=1e-9)


def test_label_savings_match_hand_computed_values_and_swap_the_interval_bounds():
    curves = ratio_curve_rows(0.5, budgets=(0.2,), lo=0.25, hi=1.0, sim_lo=0.125, sim_hi=2.0)

    row = statistics.label_savings(curves, {"dr": 1000, "glaucoma": 1000}).iloc[0]

    # At 200 of 1,000 labels, 1/M - 1/N is 0.004. Half of it plus 1/N is 0.003, so uniform
    # sampling needs 1000 / 3 labels.
    assert row["labels_saved"] == pytest.approx(1000 / 3 - 200)
    assert row["share_saved"] == pytest.approx(0.4)
    # The upper ratio bound gives the lower savings bound and the other way around. Ratios of
    # 0.25, 1, 0.125 and 2 match uniform sampling with 500, 200, 2000 / 3 and 1000 / 9 labels.
    assert row["labels_saved_lo"] == pytest.approx(0, abs=1e-9)
    assert row["labels_saved_hi"] == pytest.approx(300)
    assert row["share_saved_hi"] == pytest.approx(0.6)
    assert row["labels_saved_sim_lo"] == pytest.approx(1000 / 9 - 200)
    assert row["share_saved_sim_lo"] == pytest.approx(-0.8)
    assert row["labels_saved_sim_hi"] == pytest.approx(2000 / 3 - 200)


def test_label_savings_are_zero_once_the_whole_pool_is_labeled():
    # Every method is exact there, so the ratio is 0/0 and recorded as missing.
    curves = ratio_curve_rows(np.nan, budgets=(1.0,))

    savings = statistics.label_savings(curves, {"dr": 1000, "glaucoma": 500})

    assert savings["n_labels"].tolist() == [1000, 500]
    for suffix in statistics.SAVINGS_RATIO_COLUMNS:
        assert savings[f"labels_saved{suffix}"].to_numpy() == pytest.approx(0, abs=1e-9)
        assert savings[f"share_saved{suffix}"].to_numpy() == pytest.approx(0, abs=1e-9)


def test_label_savings_table_shows_the_pointwise_interval_at_fixed_shares_of_the_pool():
    # The budget of 25% is not one of the table's shares, and 30% and 50% are not in the suite.
    curves = ratio_curve_rows(
        0.5, budgets=(0.1, 0.2, 0.25), lo=0.25, hi=2.0, sim_lo=0.125, sim_hi=4.0
    )
    savings = statistics.label_savings(curves, {"dr": 1000, "glaucoma": 1000})

    latex = tables.label_savings_table_latex(savings)

    assert "200 & " + " & ".join(["133 [$-$89, 300] & 40.0 [$-$80.0, 60.0]"] * 2) in latex
    body = latex.split(r"\midrule")[1].split(r"\bottomrule")[0].strip().splitlines()
    assert [line.split(" & ")[0] for line in body] == ["100", "200"]


def test_label_savings_table_rows_follow_the_pool_size_and_fail_without_a_budget():
    savings = statistics.label_savings(ratio_curve_rows(1.0), {"dr": 1000, "glaucoma": 500})

    latex = tables.label_savings_table_latex(savings)

    # 50 labels are 10% of the glaucoma pool only, and 100 labels are a share of both pools.
    zero = "0 [0, 0] & 0.0 [0.0, 0.0]"
    assert f"\n50 & -- & -- & {zero}" in latex
    assert f"\n100 & {zero} & {zero}" in latex
    with pytest.raises(ValueError, match="label savings table"):
        tables.label_savings_table_latex(savings, shares=(0.4,))


def test_label_savings_figure_draws_the_simultaneous_band_per_disease_and_unit():
    curves = ratio_curve_rows(0.5, lo=0.4, hi=0.6, sim_lo=0.25, sim_hi=2.0)
    savings = statistics.label_savings(curves, {"dr": 1000, "glaucoma": 1000})
    methods = ("PredictionPoweredActiveTesting",)

    figure = figures.label_savings_plot(savings, methods)

    assert len(figure.axes) == 4
    for ax, column in zip(figure.axes[::2], ("labels_saved", "share_saved")):
        band = ax.collections[0].get_paths()[0].vertices[:, 1]
        assert band.min() == pytest.approx(savings[f"{column}_sim_lo"].min())
        assert band.max() == pytest.approx(savings[f"{column}_sim_hi"].max())
        assert ax.get_ylim()[0] < band.min() and band.max() < ax.get_ylim()[1]
        assert ax.get_xlim() == (0, 500)
    assert figure.axes[2].get_xlabel() == "Labels acquired (pool of 1,000)"


def test_report_writes_the_label_savings_of_every_method_from_the_recorded_pool_size(
    legacy_report,
):
    savings = pd.read_csv(legacy_report.directory / "analysis" / "label_savings_table.csv")
    with pytest.warns(LegacySuiteWarning):
        assert pool_sizes(load_suite(legacy_report.directory)) == {"dr": 250, "glaucoma": 250}
    assert set(savings["pool_size"]) == {250}
    assert set(savings["n_labels"]) == {50, 100}
    # Every method but uniform, in both diseases and tiers, at both budgets.
    assert len(savings) == 2 * 2 * 5 * 2
    latex = (legacy_report.directory / "analysis" / "label_savings_table.tex").read_text()
    # Of the table's shares, the suite has a budget only at 20% of the pool.
    assert "\n50 & " in latex and "\n100 & " not in latex


def errors_from_absolute_errors(absolute_errors_by_tier, repetitions=4):
    """Squared errors of one disease where every repetition has the given absolute errors.

    `absolute_errors_by_tier` maps a surrogate tier to each method's absolute error at the
    `ASE_BUDGETS`. Every repetition repeats them, so the RMSE at a budget is that error.
    """
    rows = []
    for tier, errors_by_method in absolute_errors_by_tier.items():
        for repetition in range(1, repetitions + 1):
            for method, absolute_errors in errors_by_method.items():
                for budget, error in zip(ASE_BUDGETS, absolute_errors):
                    rows.append(
                        {
                            "disease": "dr",
                            "surrogate_tier": tier,
                            "repetition": repetition,
                            "budget": budget,
                            "method": method,
                            "squared_error": error**2,
                        }
                    )
    return pd.DataFrame(rows)


def test_ase_crossover_is_the_first_budget_from_which_uniform_stays_better():
    uniform = (0.4, 0.2, 0.1, 0.05)
    errors = errors_from_absolute_errors(
        {
            # ASE is worse than uniform from 0.3 on.
            "cheap": {"UniformSampleMean": uniform, "ActiveSurrogateEstimator": (0.15,) * 4},
            # ASE is worse at 0.3 only and better again at 0.4, so there is no crossover.
            "expensive": {
                "UniformSampleMean": uniform,
                "ActiveSurrogateEstimator": (0.3, 0.05, 0.2, 0.01),
            },
        }
    )
    curves = statistics.rmse_curves(errors, n_boot=50, seed=0)
    crossover = statistics.ase_crossover(curves).set_index("surrogate_tier")

    assert crossover.loc["cheap", "crossover_budget"] == pytest.approx(0.3)
    assert crossover.loc["cheap", "ase_rmse_at_crossover"] == pytest.approx(0.15)
    assert crossover.loc["cheap", "uniform_rmse_smallest_budget"] == pytest.approx(0.4)
    assert crossover.loc["cheap", "uniform_rmse_largest_budget"] == pytest.approx(0.05)
    assert np.isnan(crossover.loc["expensive", "crossover_budget"])
    assert crossover.loc["expensive", "ase_rmse_largest_budget"] == pytest.approx(0.01)


def test_rmse_over_model_seeds_averages_the_mse_of_the_seeds_arithmetically():
    # Uniform's MSE is 0.01 for one model and 0.09 for the other, 0.05 on average. The
    # geometric mean, which the ratios use, would be 0.03.
    errors = pd.concat(
        [
            errors_from_absolute_errors(
                {
                    "cheap": {
                        "UniformSampleMean": (error,) * 4,
                        "ActiveSurrogateEstimator": (0.2,) * 4,
                    }
                }
            ).assign(**{statistics.MODEL_SEED: model_seed})
            for model_seed, error in ((7, 0.1), (9, 0.3))
        ],
        ignore_index=True,
    )

    curves = statistics.rmse_curves(errors, n_boot=200, seed=0)

    uniform = curves[curves["method"] == "UniformSampleMean"]
    assert uniform["rmse"].to_numpy() == pytest.approx(np.sqrt(0.05))
    # A replicate can draw the same model twice, so the interval reaches both models.
    assert uniform["lo"].to_numpy() == pytest.approx(0.1)
    assert uniform["hi"].to_numpy() == pytest.approx(0.3)


def test_rank_tests_on_methods_ordered_the_same_way_in_every_repetition():
    # In every repetition Kossen has half uniform's error and ASE twice it, so the ranks are
    # 1, 2 and 3 everywhere. The differences grow with the repetition, so they have no ties.
    scales = {
        "KossenActiveTesting": 0.5,
        "UniformSampleMean": 1.0,
        "ActiveSurrogateEstimator": 2.0,
    }
    rows = [
        {
            "disease": "dr",
            "surrogate_tier": "cheap",
            "repetition": repetition,
            "budget": budget,
            "method": method,
            "squared_error": (scale * 0.01 * repetition * budget) ** 2,
        }
        for repetition in range(1, 7)
        for budget in (0.1, 0.2)
        for method, scale in scales.items()
    ]
    errors = pd.DataFrame(rows)
    methods = list(scales)

    friedman = rank_tests.friedman_test(errors, methods).iloc[0]
    # Rank sums 6, 12 and 18 over n = 6 repetitions and k = 3 methods:
    # 12 / (n k (k + 1)) * (6^2 + 12^2 + 18^2) - 3 n (k + 1) = 84 - 72 = 12.
    assert friedman["n_reps"] == 6
    assert friedman["chi2"] == pytest.approx(12.0)
    assert friedman["kendall_w"] == pytest.approx(1.0)
    assert friedman["mean_rank_KossenActiveTesting"] == pytest.approx(1.0)
    assert friedman["mean_rank_ActiveSurrogateEstimator"] == pytest.approx(3.0)

    wilcoxon = rank_tests.wilcoxon_vs_uniform(errors, methods).set_index("method")
    assert wilcoxon.loc["KossenActiveTesting", "win_rate"] == pytest.approx(1.0)
    assert wilcoxon.loc["ActiveSurrogateEstimator", "win_rate"] == pytest.approx(0.0)
    assert wilcoxon.loc["KossenActiveTesting", "baseline_mean_rank"] == pytest.approx(2.0)
    # Exact two-sided p-value with all six signs equal: 2 / 2^6. Holm over two tests doubles it.
    assert list(wilcoxon["p"]) == pytest.approx([2 / 64, 2 / 64])
    assert list(wilcoxon["p_holm"]) == pytest.approx([4 / 64, 4 / 64])


def gate_errors() -> pd.DataFrame:
    """Per-repetition errors of ten repetitions at one budget in two settings.

    In DR, expensive, the methods keep one order in every repetition (Kossen, PPAT, uniform,
    proportional, balanced), and the gaps grow with the repetition, so they have no ties. In
    glaucoma, cheap, the order rotates by one place per repetition, so every method has the
    same mean rank. ASE has by far the largest error in both, which would make a Friedman test
    that included it significant in glaucoma, cheap, too.
    """
    gated = [method for method in METHODS if method != "ActiveSurrogateEstimator"]
    ordered = ["KossenActiveTesting", "PredictionPoweredActiveTesting", *gated[:3]]
    rows = []
    for repetition in range(10):
        for disease, tier in (("dr", "expensive"), ("glaucoma", "cheap")):
            for method in METHODS:
                if method == "ActiveSurrogateEstimator":
                    error = 100.0
                elif disease == "dr":
                    error = (ordered.index(method) + 1) * 0.01 * (repetition + 1)
                else:
                    error = ((gated.index(method) + repetition) % len(gated) + 1) * 0.01
                rows.append(
                    {
                        "disease": disease,
                        "surrogate_tier": tier,
                        "repetition": repetition,
                        "budget": 0.1,
                        "method": method,
                        "squared_error": error**2,
                    }
                )
    return pd.DataFrame(rows)


def test_gated_rank_tests_run_wilcoxon_only_in_settings_that_pass_the_friedman_gate():
    friedman, wilcoxon = rank_tests.gated_rank_tests(gate_errors())

    friedman = friedman.set_index("disease")
    # A fixed order of k = 5 methods over n = 10 repetitions gives chi2 = n (k - 1) = 40, and
    # equal mean ranks give chi2 = 0. Holm over the two settings doubles the smaller p-value.
    assert friedman.loc["dr", "chi2"] == pytest.approx(40.0)
    assert friedman.loc["glaucoma", "chi2"] == pytest.approx(0.0)
    assert "mean_rank_ActiveSurrogateEstimator" not in friedman.columns
    assert friedman.loc["dr", "p_holm"] == pytest.approx(2 * friedman.loc["dr", "p"])
    assert friedman.loc["glaucoma", "p_holm"] == pytest.approx(1.0)
    assert friedman["passes_gate"].to_dict() == {"dr": True, "glaucoma": False}

    # No Wilcoxon row for glaucoma, cheap, and none for ASE.
    assert set(wilcoxon["disease"]) == {"dr"}
    assert set(wilcoxon["method"]) == {
        "StratifiedSampleMeanProportional",
        "StratifiedSampleMeanBalanced",
        "KossenActiveTesting",
        "PredictionPoweredActiveTesting",
    }
    # All ten signs agree for every method: exact p = 2 / 2^10, and Holm over four tests.
    assert list(wilcoxon["p"]) == pytest.approx([2 / 1024] * 4)
    assert list(wilcoxon["p_holm"]) == pytest.approx([8 / 1024] * 4)
    # Each Wilcoxon row records the gate its setting passed.
    assert list(wilcoxon["friedman_p_holm"]) == pytest.approx([friedman.loc["dr", "p_holm"]] * 4)
    assert wilcoxon["passes_gate"].all()


def test_gated_rank_tests_give_an_empty_wilcoxon_table_when_no_setting_passes():
    errors = gate_errors()
    friedman, wilcoxon = rank_tests.gated_rank_tests(errors[errors["disease"] == "glaucoma"])

    assert not friedman["passes_gate"].any()
    assert wilcoxon.empty
    assert {"disease", "surrogate_tier", "method", "p", "p_holm"} <= set(wilcoxon.columns)
    assert {"friedman_p_holm", "passes_gate"} <= set(wilcoxon.columns)


def test_band_ratio_summary_with_one_band_over_every_budget_reproduces_the_overall_summary(
    suite_dir,
):
    with pytest.warns(LegacySuiteWarning):
        errors = suite_estimation_errors(load_suite(suite_dir))
    overall = statistics.geo_mean_ratio_summary(errors, n_boot=200, seed=3)
    banded = statistics.band_ratio_summary(errors, bands={"all": (0.0, 1.0)}, n_boot=200, seed=3)

    assert set(banded["band"]) == {"all"}
    pd.testing.assert_frame_equal(
        banded.drop(columns=["band", "n_budgets"]), overall, check_like=True
    )


def test_band_ratio_summary_takes_the_ratio_within_each_band_and_holm_adjusts_over_all_bands():
    # Kossen's MSE ratio is 4 at budget 0.1 and 1 at budget 0.2 (see `estimation_errors`).
    errors = estimation_errors(
        stratified_scale_by_tier={"cheap": 1.0, "expensive": 1.0},
        kossen_scale_by_tier={"cheap": 2.0, "expensive": 2.0},
    )
    bands = {"low": (0.0, 0.15), "high": (0.15, 0.25)}
    summary = statistics.band_ratio_summary(errors, bands=bands, n_boot=50, seed=0)

    rows = summary.set_index(["method", "surrogate_tier", "band"])
    for tier in ("cheap", "expensive"):
        assert rows.loc[("KossenActiveTesting", tier, "low"), "geo_mean_ratio"] == pytest.approx(4)
        assert rows.loc[("KossenActiveTesting", tier, "high"), "geo_mean_ratio"] == pytest.approx(
            1
        )
    assert set(summary["n_budgets"]) == {1}
    # Holm runs over the six comparisons of both bands together. Kossen in the low band has
    # the smallest raw p-value, so it is multiplied by six.
    kossen_low = rows.loc[("KossenActiveTesting", "cheap", "low")]
    assert kossen_low["p"] == pytest.approx(1 / 50)
    assert kossen_low["p_holm"] == pytest.approx(6 / 50)


def test_report_fails_on_a_duplicate_setting_and_names_it(suite_dir):
    write_benchmark_run(suite_dir, "glaucoma", "forest", "imagenet_probe", 0.0)

    with pytest.raises(
        SystemExit, match="Duplicate setting disease=glaucoma surrogate_kind=forest"
    ):
        report_cli(suite_dir, "--n-boot", "50")
    assert not (suite_dir / "analysis").exists()


def test_report_fails_on_a_design_mismatch_within_a_disease_and_names_the_run(suite_dir):
    run = write_benchmark_run(suite_dir, "dr", "noisy_oracle", "noisy_oracle", 0.2, budget=8)

    with pytest.raises(SystemExit, match=f"{run.name}.json.*budget=8 vs 100"):
        report_cli(suite_dir, "--n-boot", "50")


def test_legacy_suite_with_a_seed_per_disease_succeeds_with_a_warning_listing_skipped_checks(
    legacy_report,
):
    assert (legacy_report.directory / "analysis" / "ratio_table.csv").exists()
    pattern = r"skipped:.*completed.*expected setting.*seed"
    assert any(re.search(pattern, message) for message in legacy_report.warnings)
    # User-facing prose uses no semicolons, so the skipped checks are separated otherwise.
    assert not any(";" in message for message in legacy_report.warnings)


def test_report_writes_only_under_the_analysis_and_report_directories(legacy_report):
    analysis, report_dir = legacy_report.directory / "analysis", legacy_report.report_dir
    assert all(
        path.parent == analysis or path.is_relative_to(report_dir)
        for path in legacy_report.new_files
    )


def test_report_dir_receives_every_latex_table_and_pdf_figure_and_nothing_else(legacy_report):
    analysis, report_dir = legacy_report.directory / "analysis", legacy_report.report_dir
    # Every LaTeX table goes to tables/ and every PDF figure to results/, whatever its name.
    expected = {
        *(f"tables/{path.name}" for path in analysis.glob("*.tex")),
        *(f"results/{path.name}" for path in analysis.glob("*.pdf")),
    }
    written = {
        path.relative_to(report_dir).as_posix() for path in report_dir.rglob("*") if path.is_file()
    }
    assert {"tables/ratio_table.tex", "results/ratio_intervals.pdf"} <= expected
    assert written == expected
    assert (report_dir / "tables" / "ratio_table.tex").read_text() == (
        analysis / "ratio_table.tex"
    ).read_text()


def test_missing_report_dir_fails_before_writing_and_says_the_submodule_is_missing(
    suite_dir, tmp_path
):
    missing = tmp_path / "report" / "figures"

    with pytest.raises(SystemExit, match="report submodule is not checked out"):
        report_cli(suite_dir, "--n-boot", "50", "--report-dir", str(missing))
    assert not (suite_dir / "analysis").exists()


def test_missing_fairvision_metadata_fails_before_writing_and_says_how_to_download_it(suite_dir):
    (fairvision_root(suite_dir) / "glaucoma" / "metadata.csv").unlink()

    with (
        pytest.raises(SystemExit, match="just fairvision-metadata glaucoma"),
        pytest.warns(LegacySuiteWarning),
    ):
        report_cli(suite_dir, "--n-boot", "50")
    assert not (suite_dir / "analysis").exists()


def test_suite_pool_counts_use_the_evaluation_split_and_pool_size_of_each_disease(suite_dir):
    with pytest.warns(LegacySuiteWarning):
        suite = load_suite(suite_dir)

    counts = pool_counts.suite_pool_counts(suite, fairvision_root(suite_dir))

    overall = counts[counts["group"] == statistics.OVERALL_GROUP].set_index("disease")
    # A pool of 250 from the 100 positives and 300 negatives of the validation split holds
    # 62.5 positives in expectation, 62 after the tie goes to the negatives. The test split,
    # which has only positives, is not read.
    for disease in ("dr", "glaucoma"):
        assert overall.loc[disease, ["n", "pos"]].tolist() == pytest.approx([250, 62])
    assert {"gender=female", "race=asian"} <= set(counts["group"])


def test_evaluation_split_follows_the_protocol_and_rejects_an_unknown_experiment(tmp_path):
    run_path = tmp_path / "dr-forest.json"

    assert suite_evaluation_split({"experiment": "AT_dev"}, run_path) == "validation"
    assert suite_evaluation_split({"experiment": "AT_final"}, run_path) == "test"
    with pytest.raises(SuiteError, match=r"dr-forest\.json records the experiment 'AT_other'"):
        suite_evaluation_split({"experiment": "AT_other"}, run_path)
    with pytest.raises(SuiteError, match="records the experiment None"):
        suite_evaluation_split({}, run_path)


def test_legacy_suite_records_unknown_provenance_and_prints_a_summary(legacy_report):
    provenance = json.loads((legacy_report.directory / "analysis" / "provenance.json").read_text())
    assert provenance["mode"] == "legacy"
    # A legacy suite has no invocation.json, so how it was produced is unknown, never guessed.
    assert provenance["protocol"] is None
    assert provenance["seed"] is None
    assert provenance["git_commit"] is None
    assert provenance["benchmark_runs"] == 2 * len(SUITE_SETTINGS)
    assert provenance["bootstrap"] == {"n_boot": 50, "seed": 1}

    output = legacy_report.output
    assert "protocol unknown" in output
    assert f"{2 * len(SUITE_SETTINGS)} benchmark runs" in output
    assert "legacy mode" in output
    assert str(legacy_report.directory / "analysis") in output


STRICT_SEED = 42


def start_strict_suite(directory, completed=True):
    """Write the invocation.json of a suite expecting every `SUITE_SETTINGS` for both diseases.

    Uses the ticket 07 helper that `thesis-experiments-dev` calls, so the schema is the real one.
    """
    start_suite(
        results_dir=directory,
        seed=STRICT_SEED,
        git_commit="abc123",
        protocol="development",
        arguments={"repetitions": "4"},
        extra_flags=[],
        diseases=list(SEEDS),
        settings=[
            {"surrogate_kind": surrogate, "proxy_kind": proxy, "oracle_noise": noise}
            for surrogate, proxy, noise in SUITE_SETTINGS
        ],
    )
    if completed:
        complete_suite(directory)


@pytest.fixture
def strict_suite_dir(tmp_path):
    """A completed strict experiment suite where every benchmark run uses the recorded seed."""
    directory = tmp_path / "strict-suite"
    start_strict_suite(directory, completed=False)
    for disease in SEEDS:
        for surrogate_kind, proxy_kind, oracle_noise in SUITE_SETTINGS:
            write_benchmark_run(
                directory, disease, surrogate_kind, proxy_kind, oracle_noise, seed=STRICT_SEED
            )
    complete_suite(directory)
    return directory


def test_strict_suite_succeeds_without_a_legacy_warning_and_keeps_its_invocation(
    strict_suite_dir,
):
    with warnings.catch_warnings():
        warnings.simplefilter("error", LegacySuiteWarning)
        report_cli(strict_suite_dir, "--n-boot", "50")
    assert (strict_suite_dir / "analysis" / "ratio_table.csv").exists()

    provenance = json.loads((strict_suite_dir / "analysis" / "provenance.json").read_text())
    assert provenance["mode"] == "strict"
    assert provenance["protocol"] == "development"
    assert provenance["seed"] == STRICT_SEED
    assert provenance["git_commit"] == "abc123"


def test_legacy_suite_has_no_invocation(suite_dir):
    with pytest.warns(LegacySuiteWarning):
        suite = load_suite(suite_dir)
    assert suite.mode == "legacy"
    assert suite.invocation is None


def test_strict_suite_not_marked_completed_fails(strict_suite_dir):
    invocation_path = strict_suite_dir / "invocation.json"
    invocation = json.loads(invocation_path.read_text())
    invocation["completed"] = False
    invocation_path.write_text(json.dumps(invocation))

    with pytest.raises(SystemExit, match="not marked completed"):
        report_cli(strict_suite_dir, "--n-boot", "50")
    assert not (strict_suite_dir / "analysis").exists()


def test_strict_suite_missing_an_expected_setting_fails_and_names_it(strict_suite_dir):
    for path in strict_suite_dir.glob("glaucoma-*oracle-*"):
        path.unlink()

    with pytest.raises(
        SystemExit, match="Missing expected setting disease=glaucoma surrogate_kind=noisy_oracle"
    ) as error:
        report_cli(strict_suite_dir, "--n-boot", "50")
    # Both missing settings are named, separated without a semicolon.
    assert "surrogate_kind=oracle " in str(error.value)
    assert ";" not in str(error.value)


def strict_suite_with_seeds(directory, seed_by_disease):
    """A completed strict suite whose benchmark runs use the given seed for each disease."""
    start_strict_suite(directory)
    for disease, seed in seed_by_disease.items():
        for surrogate_kind, proxy_kind, oracle_noise in SUITE_SETTINGS:
            write_benchmark_run(
                directory, disease, surrogate_kind, proxy_kind, oracle_noise, seed=seed
            )
    return directory


def test_strict_suite_with_a_seed_per_disease_fails_and_names_the_run(tmp_path):
    # Each disease is consistent on its own, which legacy mode would accept.
    directory = strict_suite_with_seeds(tmp_path / "suite", {"dr": STRICT_SEED, "glaucoma": 7})

    with pytest.raises(SystemExit, match=r"Seed mismatch: glaucoma-.*\.json .*seed=7.*seed=42"):
        report_cli(directory, "--n-boot", "50")


def test_strict_suite_whose_shared_seed_differs_from_the_recorded_one_fails(tmp_path):
    directory = strict_suite_with_seeds(tmp_path / "suite", {"dr": 7, "glaucoma": 7})

    with pytest.raises(SystemExit, match=r"Seed mismatch: dr-.*seed=7.*seed=42"):
        report_cli(directory, "--n-boot", "50")


def synthetic_per_image_losses(correct_losses, error_losses):
    """A binary per-image loss table: correct images of class 0, then errors on class 1.

    An error on class 1 with loss `l` gives class 1 the probability exp(-l), so the model's
    confidence in the wrong class 0 is 1 - exp(-l).
    """
    rows = []
    for loss in correct_losses:
        rows.append({"label": 0, "predicted": 0, "probability_1": 1 - np.exp(-loss), "loss": loss})
    for loss in error_losses:
        rows.append({"label": 1, "predicted": 0, "probability_1": np.exp(-loss), "loss": loss})
    table = pd.DataFrame(rows)
    table.insert(0, "sample_id", [f"{index:05d}" for index in range(len(table))])
    table.insert(1, "image_path", [f"/data/slo_fundus_{index:05d}.jpg" for index in table.index])
    table.insert(4, "probability_0", 1 - table["probability_1"])
    return table


def test_loss_concentration_numbers_on_synthetic_losses():
    # 95 cheap correct images and five confident errors with losses 1 to 5.
    table = synthetic_per_image_losses([0.01] * 95, [1.0, 2.0, 3.0, 4.0, 5.0])

    numbers = loss_distribution.loss_concentration_numbers(table)

    assert numbers["n_images"] == 100
    assert numbers["risk"] == pytest.approx((0.95 + 15) / 100)
    # The costliest 5% are exactly the five errors.
    assert numbers["top_fraction"] == 0.05
    assert numbers["top_loss_share"] == pytest.approx(15 / 15.95)
    # The 50 costliest images hold all five errors, whose median wrong-class
    # confidence is that of the error with loss 3.
    assert numbers["costliest_n"] == 50
    assert numbers["costliest_misclassified"] == 5
    assert numbers["costliest_median_wrong_class_confidence"] == pytest.approx(1 - np.exp(-3))


def test_loss_concentration_numbers_without_errors_has_no_wrong_class_confidence():
    table = synthetic_per_image_losses([0.1, 0.2, 0.3], [])

    numbers = loss_distribution.loss_concentration_numbers(table)

    # Fewer images than the costliest count: every image is among the costliest.
    assert numbers["costliest_n"] == 3
    assert numbers["costliest_misclassified"] == 0
    assert np.isnan(numbers["costliest_median_wrong_class_confidence"])


def test_report_writes_the_loss_distribution_from_the_per_image_losses_of_each_disease(
    suite_dir, capsys
):
    # DR holds its loss in five confident errors, glaucoma spreads it over every image.
    tables = {
        "dr": synthetic_per_image_losses([0.01] * 95, [1.0, 2.0, 3.0, 4.0, 5.0]),
        "glaucoma": synthetic_per_image_losses(list(np.linspace(0.1, 0.6, 100)), []),
    }
    for disease, table in tables.items():
        table.to_csv(loss_distribution.per_image_losses_path(suite_dir, disease), index=False)

    run_report(suite_dir)

    analysis = suite_dir / "analysis"
    for suffix in (".pdf", ".png"):
        assert (analysis / f"loss_distribution{suffix}").stat().st_size > 0
    numbers = pd.read_csv(analysis / "loss_concentration.csv").set_index("disease")
    assert list(numbers.index) == ["dr", "glaucoma"]
    assert numbers.loc["dr", "top_loss_share"] == pytest.approx(15 / 15.95)
    assert numbers.loc["dr", "costliest_misclassified"] == 5
    assert numbers.loc["glaucoma", "costliest_misclassified"] == 0
    # The five costliest glaucoma images hold only a little more than 5% of its loss.
    assert numbers.loc["glaucoma", "top_loss_share"] < 0.1
    assert "per-image losses" not in capsys.readouterr().out


def test_report_without_per_image_losses_skips_the_loss_distribution_and_says_how_to_add_it(
    legacy_report,
):
    assert not (legacy_report.directory / "analysis" / "loss_distribution.pdf").exists()
    assert not (legacy_report.directory / "analysis" / "loss_concentration.csv").exists()
    assert not (legacy_report.directory / "analysis" / "manual_inspection.pdf").exists()
    output = legacy_report.output
    assert "No per-image losses for dr, glaucoma" in output
    assert "manual inspection panel is skipped" in output
    assert "just per-image-losses" in output


def inspection_losses():
    """A DR per-image loss table of 100 errors with losses 1 to 100 and 100 cheap correct images.

    The 50 costliest images are the errors with losses 51 to 100.
    """
    return synthetic_per_image_losses([0.01] * 100, list(np.arange(1.0, 101.0)))


def test_inspection_selection_draws_costly_images_and_correct_contrast_images():
    table = inspection_losses()

    selection = inspection_panel.inspection_selection(table, seed=3)

    costly = selection[selection["row"] == "costliest"]
    correct = selection[selection["row"] == "correct"]
    assert len(costly) == 8
    assert len(correct) == 4
    assert selection["sample_id"].is_unique
    # Every costly image is among the 50 costliest, which are the errors with loss above 50.
    assert (costly["loss"] > 50).all()
    assert (correct["predicted"] == correct["label"]).all()
    # Costliest first within each row.
    assert list(costly["loss"]) == sorted(costly["loss"], reverse=True)


def test_inspection_selection_is_fixed_by_its_seed():
    table = inspection_losses()

    first = inspection_panel.inspection_selection(table, seed=3)
    again = inspection_panel.inspection_selection(table, seed=3)
    other = inspection_panel.inspection_selection(table, seed=4)

    assert list(first["sample_id"]) == list(again["sample_id"])
    assert list(first["sample_id"]) != list(other["sample_id"])


def write_synthetic_images(table, directory):
    """Write a small grey JPEG for every image of `table` and point `image_path` at it."""
    directory.mkdir()
    paths = []
    for sample_id in table["sample_id"]:
        path = directory / f"slo_fundus_{sample_id}.jpg"
        Image.fromarray(np.full((24, 32), int(sample_id) % 256, dtype=np.uint8)).save(path)
        paths.append(str(path))
    return table.assign(image_path=paths)


def test_report_writes_the_inspection_panel_from_the_dr_losses_and_images(
    suite_dir, tmp_path, capsys
):
    table = write_synthetic_images(inspection_losses(), tmp_path / "images")
    table.to_csv(loss_distribution.per_image_losses_path(suite_dir, "dr"), index=False)

    run_report(suite_dir)

    analysis = suite_dir / "analysis"
    for suffix in (".pdf", ".png"):
        assert (analysis / f"manual_inspection{suffix}").stat().st_size > 0
    # The chosen images are listed by sample ID, so the text can refer to them.
    chosen = pd.read_csv(analysis / "manual_inspection.csv", dtype={"sample_id": str})
    assert list(chosen["row"]) == ["costliest"] * 8 + ["correct"] * 4
    assert set(chosen["sample_id"]) <= set(table["sample_id"])
    assert "manual inspection" not in capsys.readouterr().out


def test_report_skips_the_inspection_panel_when_its_images_are_missing(suite_dir, capsys):
    # The image paths of the synthetic table point nowhere, as when the data is not checked out.
    table = inspection_losses()
    table.to_csv(loss_distribution.per_image_losses_path(suite_dir, "dr"), index=False)

    run_report(suite_dir)

    assert not (suite_dir / "analysis" / "manual_inspection.pdf").exists()
    assert not (suite_dir / "analysis" / "manual_inspection.csv").exists()
    assert "12 of the 12 images of the manual inspection panel are missing" in (
        capsys.readouterr().out
    )


def two_seed_errors(kossen_scale_by_seed):
    """`estimation_errors` of several model seeds, stacked with a model seed column.

    Each seed has its own Kossen scale in both tiers, so its geometric-mean MSE ratio is that
    scale in every bootstrap replicate, and only the draw of the seeds varies.
    """
    return pd.concat(
        [
            estimation_errors(
                {"cheap": 1.0, "expensive": 1.0}, {"cheap": scale, "expensive": scale}
            ).assign(**{statistics.MODEL_SEED: model_seed})
            for model_seed, scale in kossen_scale_by_seed.items()
        ],
        ignore_index=True,
    )


def test_summary_over_model_seeds_is_the_geometric_mean_of_the_per_seed_ratios():
    errors = two_seed_errors({7: 0.5, 9: 0.8})

    summary = statistics.geo_mean_ratio_summary(errors, n_boot=400, seed=0)

    kossen = summary[summary["method"] == "KossenActiveTesting"]
    # Every model counts equally: sqrt(0.5 * 0.8), over the five repetitions of both seeds.
    assert kossen["geo_mean_ratio"].to_numpy() == pytest.approx(np.sqrt(0.4))
    assert set(kossen["n_reps"]) == {10}
    # A replicate draws two seeds: both the first (0.5), both the second (0.8) or one of
    # each. The repetitions within a seed do not move its ratio, so the interval spans
    # exactly the two models, which is the variation between them.
    assert kossen["lo"].to_numpy() == pytest.approx(0.5)
    assert kossen["hi"].to_numpy() == pytest.approx(0.8)
    # Each seed on its own has no spread at all, as in a single suite.
    per_seed = seed_set.per_seed_ratio_summary(errors, n_boot=50, seed=0)
    per_seed = per_seed[per_seed["method"] == "KossenActiveTesting"].set_index(
        [statistics.MODEL_SEED, "surrogate_tier"]
    )
    assert per_seed.loc[(7, "cheap"), "geo_mean_ratio"] == pytest.approx(0.5)
    assert per_seed.loc[(9, "expensive"), ["lo", "hi"]].to_numpy() == pytest.approx(0.8)
    # Each seed is Holm-adjusted on its own: Kossen in two tiers and one stratified method.
    unadjusted = statistics.geo_mean_ratio_summary(
        errors[errors[statistics.MODEL_SEED] == 7].drop(columns=statistics.MODEL_SEED),
        n_boot=50,
        seed=0,
    )
    assert sorted(per_seed.loc[7, "p_holm"]) == pytest.approx(
        sorted(unadjusted.loc[unadjusted["method"] == "KossenActiveTesting", "p_holm"])
    )


def test_one_model_seed_gives_the_ratio_and_interval_of_its_suite():
    errors = estimation_errors({"cheap": 1.0, "expensive": 1.0}, {"cheap": 0.5, "expensive": 2.0})
    with_seed = errors.assign(**{statistics.MODEL_SEED: 7})

    suite_summary = statistics.geo_mean_ratio_summary(errors, n_boot=50, seed=0)
    seed_summary = statistics.geo_mean_ratio_summary(with_seed, n_boot=50, seed=0)

    columns = ["geo_mean_ratio", "lo", "hi"]
    assert seed_summary[columns].to_numpy() == pytest.approx(suite_summary[columns].to_numpy())


def test_subgroup_summary_over_model_seeds_applies_the_label_rule_to_every_seed():
    curves = pd.concat(
        [
            subgroup_curves(kossen_scale=0.5).assign(**{statistics.MODEL_SEED: 7}),
            subgroup_curves(kossen_scale=0.8).assign(**{statistics.MODEL_SEED: 9}),
        ],
        ignore_index=True,
    )

    summary = statistics.subgroup_ratio_summary(curves, "KossenActiveTesting", n_boot=200, seed=0)

    rows = summary.set_index(["surrogate_tier", "group"])
    # The MSE ratios of the two models are 0.25 and 0.64, with a geometric mean of 0.4.
    for group in (statistics.OVERALL_GROUP, "gender=female", "race=black"):
        assert rows.loc[("cheap", group), "geo_mean_ratio"] == pytest.approx(0.4)
        assert rows.loc[("cheap", group), "lo"] == pytest.approx(0.25)
        assert rows.loc[("cheap", group), "hi"] == pytest.approx(0.64)

    # Women of the second model never have more than 15 labels. The rule holds per model, so
    # the group is left out, although it still counts in half of all repetitions.
    second_model = curves[statistics.MODEL_SEED] == 9
    curves.loc[second_model, "n_labels_gender=female"] = 15
    summary = statistics.subgroup_ratio_summary(curves, "KossenActiveTesting", n_boot=50, seed=0)
    female = summary[summary["group"] == "gender=female"]
    assert set(female["n_budgets"]) == {0}
    assert female["geo_mean_ratio"].isna().all()


def test_subgroup_rmse_averages_the_mse_over_the_seeds_and_skips_missing_estimates():
    curves = pd.DataFrame(
        {
            "disease": "dr",
            "surrogate_tier": "expensive",
            "method": "UniformSampleMean",
            "n_labels": 200,
            "pool_size": 1000,
            statistics.MODEL_SEED: [7, 7, 9, 9],
            # The first model has one repetition without a label from the group.
            "risk race=asian": [0.6, np.nan, 0.8, 0.2],
            "reference_risk race=asian": 0.5,
        }
    )

    rmse = statistics.subgroup_rmse(curves)

    assert len(rmse) == 1
    # Per-seed MSEs of 0.01 and 0.09, so each model counts equally.
    assert rmse["rmse"].item() == pytest.approx(np.sqrt(0.05))
    assert rmse["n_undefined"].item() == 1


def test_rank_tests_over_model_seeds_rank_and_pair_the_seeds_not_their_repetitions():
    model_seeds = range(1, 11)
    errors = pd.concat(
        [
            gate_errors().assign(**{statistics.MODEL_SEED: model_seed})
            for model_seed in model_seeds
        ],
        ignore_index=True,
    )

    friedman, wilcoxon = rank_tests.gated_rank_tests(errors)

    friedman = friedman.set_index("disease")
    # Ten seeds, each with the methods in the same order: chi2 = n (k - 1) = 40 for the ten
    # seeds, not 400 for their hundred repetitions.
    assert friedman.loc["dr", "n_reps"] == 10
    assert friedman.loc["dr", "chi2"] == pytest.approx(40.0)
    assert set(wilcoxon["disease"]) == {"dr"}
    kossen = wilcoxon.set_index("method").loc["KossenActiveTesting"]
    # A method that wins in all ten seeds has the smallest two-sided p-value ten pairs allow.
    assert kossen["win_rate"] == 1.0
    assert kossen["p"] == pytest.approx(2 / 2**10)


# Model seeds of the synthetic multi-seed set, as `plan_seeds` derives them from this base.
SET_BASE_SEED = 5


def write_seed_set(directory, n_seeds=2, oracle_seeds=1, protocol="development"):
    """Write a multi-seed set as `just thesis-seeds-dev` does, with tiny benchmark runs.

    Every seed has a completed strict suite in `seed-<seed>`. Only the first `oracle_seeds`
    seeds run the oracle settings of `SUITE_SETTINGS`. Each run records the model under test
    that `seed_set.model_table` reads. `protocol` is `development` (runs of `AT_dev`) or
    `final` (runs of `AT_final`), as `thesis-seeds-dev` and `thesis-seeds-final` write them.
    Returns the model seeds.
    """
    experiment = {"development": "AT_dev", "final": "AT_final"}[protocol]
    seeds = plan_seeds(directory, SET_BASE_SEED, n_seeds, {"protocol": protocol})
    for position, model_seed in enumerate(seeds):
        suite_directory = directory / seed_directory_name(model_seed)
        settings = SUITE_SETTINGS if position < oracle_seeds else SUITE_SETTINGS[:2]
        start_suite(
            results_dir=suite_directory,
            seed=model_seed,
            git_commit="abc123",
            protocol=protocol,
            arguments={"repetitions": "4"},
            extra_flags=[],
            diseases=list(SEEDS),
            settings=[
                {"surrogate_kind": surrogate, "proxy_kind": proxy, "oracle_noise": noise}
                for surrogate, proxy, noise in settings
            ],
        )
        for disease in SEEDS:
            for surrogate_kind, proxy_kind, oracle_noise in settings:
                stem = write_benchmark_run(
                    suite_directory, disease, surrogate_kind, proxy_kind, oracle_noise,
                    seed=model_seed, experiment=experiment,
                )  # fmt: skip
                metadata_path = stem.with_name(stem.name + ".json")
                metadata = json.loads(metadata_path.read_text())
                metadata["selected_epochs"] = position + 1
                metadata["reference_metrics"] = {"loss": 0.25, "auc": 0.8, "subgroups": {}}
                metadata["configuration"]["training"] = {"checkpoint_metric": "validation_loss"}
                metadata_path.write_text(json.dumps(metadata))
        complete_suite(suite_directory)
    # The suites share one FairVision metadata directory, next to the set's suites.
    for disease in SEEDS:
        write_fairvision_metadata(directory / "fairvision", disease)
    return seeds


def seed_set_report(directory, *arguments):
    main([str(directory), "--fairvision-root", str(directory / "fairvision"), *arguments])


def test_report_on_a_multi_seed_set_combines_the_seeds_and_lists_each_one(tmp_path, capsys):
    directory = tmp_path / "set"
    seeds = write_seed_set(directory)

    seed_set_report(directory, "--n-boot", "50", "--seed", "1")

    analysis = directory / "analysis"
    ratio_table = pd.read_csv(analysis / "ratio_table.csv")
    # Four repetitions of each of the two seeds enter every combined comparison.
    assert set(ratio_table["n_reps"]) == {8}
    per_seed = pd.read_csv(analysis / "per_seed_ratio_table.csv")
    assert list(per_seed[statistics.MODEL_SEED].unique()) == seeds
    assert set(per_seed["n_reps"]) == {4}
    # The combined ratio is the geometric mean of the two per-seed ratios.
    keys = ["disease", "surrogate_tier", "method"]
    expected = np.exp(np.log(per_seed.set_index(keys)["geo_mean_ratio"]).groupby(keys).mean())
    combined = ratio_table.set_index(keys)["geo_mean_ratio"]
    assert combined.to_numpy() == pytest.approx(expected.reindex(combined.index).to_numpy())
    latex = (analysis / "per_seed_ratio_table.tex").read_text()
    assert latex.count("\n1 & ") == 1 and "Pooled & " in latex

    models = pd.read_csv(analysis / "per_seed_model_table.csv")
    assert len(models) == len(seeds) * len(SEEDS)
    assert set(models["selected_epoch"]) == {1, 2}
    assert set(models["checkpoint_metric"]) == {"validation_loss"}
    assert "1 & 1 & 0.250 & 0.800" in (analysis / "per_seed_model_table.tex").read_text()

    # The oracle settings come from the one seed that ran them and the real ones from both.
    quality = pd.read_csv(analysis / "surrogate_quality.csv")
    n_reps = quality.groupby("surrogate_kind")["n_reps"].first()
    assert n_reps["oracle"] == 4 and n_reps["resnet_ensemble"] == 8
    assert quality["kossen_predicted_variance_ratio"].notna().all()
    # A real setting compares the geometric means over the seeds of the prediction and the
    # measured ratio, which are those of its points in the diagnostics scatter.
    accuracy = pd.read_csv(analysis / "predicted_variance_ratio_accuracy.csv")
    real_settings = accuracy.dropna(subset=["surrogate_tier"])
    assert len(accuracy) == len(quality) / 2 and len(real_settings) == 4
    scatter = pd.read_csv(analysis / "diagnostics_scatter.csv")
    kossen_points = scatter[scatter["method"] == "KossenActiveTesting"]
    log_quotient = np.log(kossen_points["geo_mean_ratio"] / kossen_points["value"])
    setting_keys = ["disease", "surrogate_tier"]
    expected_quotient = np.exp(
        log_quotient.groupby([kossen_points[key] for key in setting_keys]).mean()
    )
    quotient = real_settings.set_index(setting_keys)["measured_over_predicted"]
    assert quotient.reindex(expected_quotient.index).to_numpy() == pytest.approx(
        expected_quotient.to_numpy()
    )
    for name in (
        "ratio_intervals.pdf",
        "label_savings_table.tex",
        "label_savings_table.csv",
        "label_savings_expensive.pdf",
        "label_savings_cheap.pdf",
        "label_savings_ase.pdf",
        "subgroup_ratio_summary_kossen.csv",
        "allocation_table.tex",
    ):
        assert (analysis / name).exists()
    # Every seed's diagnostics meet its own ratios: two seeds, two diseases and two tiers.
    points = pd.read_csv(analysis / "diagnostics_scatter.csv")
    assert set(points.groupby("method").size()) == {8}
    # Each disease is fitted on its own, since one line through both mixes their levels.
    fits = pd.read_csv(analysis / "diagnostics_fit.csv").set_index(["method", "disease"])
    for disease in ("dr", "glaucoma"):
        fit = fits.loc[("KossenActiveTesting", disease)]
        assert fit["diagnostic"] == "kossen_predicted_variance_ratio"
        assert fit["n_points"] == 4
    assert (analysis / "diagnostics_scatter.pdf").exists()
    # The synthetic set has no per-image losses, so the loss summary is left out with a note.
    assert not (analysis / "loss_distribution.pdf").exists()
    provenance = json.loads((analysis / "provenance.json").read_text())
    assert provenance["model_seeds"] == seeds
    assert provenance["oracle_seeds"] == seeds[:1]
    assert provenance["seed"] == SET_BASE_SEED
    printed = capsys.readouterr().out
    assert "2 model seeds, oracle sweeps on 1 of them" in printed
    assert "No per-image losses of dr for 2 of the 2 seeds" in printed


def test_report_on_a_final_multi_seed_set_writes_the_inspection_panel_of_its_test_split(
    tmp_path, capsys
):
    directory = tmp_path / "set"
    seeds = write_seed_set(directory, protocol="final")
    table = write_synthetic_images(inspection_losses(), tmp_path / "images")
    for model_seed in seeds:
        suite_directory = directory / seed_directory_name(model_seed)
        table.to_csv(loss_distribution.per_image_losses_path(suite_directory, "dr"), index=False)

    seed_set_report(directory, "--n-boot", "50", "--seed", "1")

    analysis = directory / "analysis"
    assert (analysis / "manual_inspection.pdf").stat().st_size > 0
    chosen = pd.read_csv(analysis / "manual_inspection.csv", dtype={"sample_id": str})
    # The models share their losses here, so the panel draws from the same costliest images.
    assert (chosen.loc[chosen["row"] == "costliest", "loss"] > 50).all()
    assert "manual inspection" not in capsys.readouterr().out


def test_mean_surrogate_diagnostics_average_the_variance_gain_geometrically(tmp_path):
    directory = tmp_path / "set"
    write_seed_set(directory)
    seeds = seed_set.load_seed_set(directory)

    means = seed_set.mean_surrogate_diagnostics(seeds).set_index(statistics.RUN_KEYS)

    key = ("dr", "resnet_ensemble", "resnet_ensemble", 0.0)
    per_seed = [
        run.metadata["surrogate_diagnostics"]
        for suite in seeds.suites
        for run in suite.tier_runs()
        if run.setting.disease == "dr" and run.setting.surrogate_kind == "resnet_ensemble"
    ]
    gains = [diagnostics["kossen_variance_gain"] for diagnostics in per_seed]
    correlations = [diagnostics["ppat_proxy_correlation"] for diagnostics in per_seed]
    assert means.loc[key, "kossen_variance_gain"] == pytest.approx(np.sqrt(gains[0] * gains[1]))
    assert means.loc[key, "ppat_proxy_correlation"] == pytest.approx(np.mean(correlations))


def test_multi_seed_set_fails_when_a_seed_has_no_suite_and_names_it(tmp_path):
    directory = tmp_path / "set"
    seeds = write_seed_set(directory)
    shutil.rmtree(directory / seed_directory_name(seeds[1]))

    with pytest.raises(SystemExit, match=f"Seed {seeds[1]} .* has no suite directory"):
        seed_set_report(directory, "--n-boot", "50")
    assert not (directory / "analysis").exists()


def test_diagnostic_fits_recover_the_line_of_each_disease_and_resample_whole_model_seeds():
    # Five model seeds with two points per disease. DR lies exactly on
    # log(ratio) = 2 log(value) - 0.1, and glaucoma on a rising line at a far higher level
    # and at lower values, so one line through both diseases would fall.
    dr_values = np.linspace(0.8, 1.2, 10)
    glaucoma_values = np.linspace(0.5, 0.7, 10)
    points = pd.DataFrame(
        {
            "method": "KossenActiveTesting",
            "disease": np.repeat(["dr", "glaucoma"], 10),
            statistics.MODEL_SEED: np.tile(np.repeat(np.arange(5), 2), 2),
            "value": np.concatenate([dr_values, glaucoma_values]),
            "geo_mean_ratio": np.concatenate(
                [np.exp(2 * np.log(dr_values) - 0.1), np.exp(np.log(glaucoma_values) + 3.0)]
            ),
        }
    )
    panel = seed_set.DiagnosticPanel("KossenActiveTesting", "diagnostic", "label", log_x=True)

    fits, bands = seed_set.diagnostic_fits(points, n_boot=50, seed=0, panels=(panel,))

    fits = fits.set_index("disease")
    assert (fits.loc["dr", "slope"], fits.loc["dr", "intercept"]) == pytest.approx((2.0, -0.1))
    assert (fits.loc["glaucoma", "slope"], fits.loc["glaucoma", "intercept"]) == pytest.approx(
        (1.0, 3.0)
    )
    assert fits["correlation"].to_numpy() == pytest.approx([1.0, 1.0])
    assert fits["n_points"].tolist() == [10, 10]
    # Points on one line stay on it in every replicate, so the band has no width.
    assert (fits.loc["dr", "slope_lo"], fits.loc["dr", "slope_hi"]) == pytest.approx((2.0, 2.0))
    assert bands["lo"].to_numpy() == pytest.approx(bands["fit"].to_numpy())
    # The band of a disease spans the points of that disease only.
    dr_band = bands[bands["disease"] == "dr"]
    assert dr_band["value"].iloc[[0, -1]].to_numpy() == pytest.approx([0.8, 1.2])
    glaucoma_band = bands[bands["disease"] == "glaucoma"]
    assert glaucoma_band["value"].iloc[[0, -1]].to_numpy() == pytest.approx([0.5, 0.7])


def test_diagnostics_scatter_gives_panels_with_shared_axes_the_same_limits():
    # Kossen's points lie at higher predicted and measured ratios than PPAT's, and ASE has
    # a diagnostic on another scale.
    def method_points(method, values, ratios):
        return pd.DataFrame(
            {
                "method": method,
                "disease": np.repeat(["dr", "glaucoma"], 4),
                "surrogate_tier": np.tile(["cheap", "expensive"], 4),
                statistics.MODEL_SEED: np.tile(np.repeat(np.arange(2), 2), 2),
                "value": values,
                "geo_mean_ratio": ratios,
                "lo": ratios * 0.9,
                "hi": ratios * 1.1,
            }
        )

    points = pd.concat(
        [
            method_points(
                "KossenActiveTesting", np.linspace(0.9, 1.3, 8), np.linspace(0.95, 1.4, 8)
            ),
            method_points(
                "PredictionPoweredActiveTesting",
                np.linspace(0.7, 1.0, 8),
                np.linspace(0.6, 1.0, 8),
            ),
            method_points(
                "ActiveSurrogateEstimator", np.linspace(0.1, 0.4, 8), np.linspace(2.0, 30.0, 8)
            ),
        ],
        ignore_index=True,
    )
    panels = seed_set.DIAGNOSTIC_PANELS
    fits, bands = seed_set.diagnostic_fits(points, n_boot=20, seed=0, panels=panels)

    figure = figures.diagnostics_scatter_plot(points, fits, bands, panels)

    kossen_axes, ppat_axes, ase_axes = figure.axes
    assert kossen_axes.get_xlim() == ppat_axes.get_xlim()
    assert kossen_axes.get_ylim() == ppat_axes.get_ylim()
    # The shared limits cover the points of both methods.
    assert kossen_axes.get_xlim()[0] < 0.7 and kossen_axes.get_xlim()[1] > 1.3
    assert kossen_axes.get_ylim()[0] < 0.54 and kossen_axes.get_ylim()[1] > 1.54
    assert ase_axes.get_ylim() != kossen_axes.get_ylim()


def model_losses(losses):
    """A per-image loss table of one model with the given losses, all of label 1."""
    table = synthetic_per_image_losses(correct_losses=[], error_losses=losses)
    return table.assign(sample_id=[f"{index:05d}" for index in range(len(losses))])


def test_seed_set_concentration_numbers_tell_shared_costly_images_from_model_specific_ones():
    # Twenty images, so the costliest 5% of a model is one image. Two models agree on it.
    same = [model_losses([5.0, *[0.1] * 19]), model_losses([5.0, *[0.1] * 19])]
    numbers = loss_distribution.seed_set_concentration_numbers(same)
    assert (numbers["n_images"], numbers["n_models"]) == (20, 2)
    assert numbers["top_overlap"] == pytest.approx(1.0)
    assert numbers["stable_top_images"] == 1
    assert numbers["image_variance_share"] == pytest.approx(1.0)
    assert numbers["top_loss_share_mean"] == pytest.approx(5.0 / 6.9)
    # The one costliest image of each model is misclassified, with the confidence in the
    # wrong class that its loss of 5 implies.
    assert numbers["top_misclassified_share_mean"] == pytest.approx(1.0)
    for statistic in ("mean", "min", "max"):
        confidence = numbers[f"top_median_wrong_class_confidence_{statistic}"]
        assert confidence == pytest.approx(1 - np.exp(-5.0))

    # Two models that are each wrong on another image share no costly image, and the
    # variation of the loss lies between the models rather than between the images.
    different = [model_losses([5.0, *[0.1] * 19]), model_losses([0.1, 5.0, *[0.1] * 18])]
    numbers = loss_distribution.seed_set_concentration_numbers(different)
    assert numbers["top_overlap"] == pytest.approx(0.0)
    assert numbers["stable_top_images"] == 0
    assert numbers["image_variance_share"] < 0.5
    counts = loss_distribution.top_image_counts(loss_distribution.loss_matrix(different))
    assert list(counts[:3]) == [1, 1, 0]
    mean = loss_distribution.mean_loss_table(different)
    assert mean["loss"].iloc[:2].to_numpy() == pytest.approx([2.55, 2.55])

    with pytest.raises(ValueError, match="same images"):
        loss_distribution.loss_matrix([different[0], different[1].iloc[::-1]])


def test_exact_uniform_mse_is_the_mean_squared_error_over_every_possible_sample():
    # Cochran (1977, Thm. 2.2): the closed form equals the average over all samples of n
    # distinct images, here every one of the 10 pairs and 10 triples of a pool of 5.
    losses = np.array([0.1, 0.4, 2.5, 0.05, 1.0])
    for n in (2, 3):
        errors = [
            (losses[list(sample)].mean() - losses.mean()) ** 2
            for sample in combinations(range(5), n)
        ]
        assert uniform_exact.exact_uniform_mse(losses, np.array([n]))[0] == pytest.approx(
            np.mean(errors)
        )
    assert uniform_exact.exact_uniform_mse(losses, np.array([5]))[0] == pytest.approx(0)


EXACT_CHECK_SEED = 7
EXACT_CHECK_POOL_SIZE = 10


def exact_check_suite(directory, reference_shift=0.0):
    """A one-run DR suite whose uniform rows record the reference risks of the real pools.

    The evaluation source has 20 images (14 negatives, 6 positives) with fixed losses, saved as
    the per-image loss file. Each of three repetitions draws its pool of 10 as the benchmark
    does, and its reference risk is the pool's mean loss plus `reference_shift`.
    """
    labels = np.array([0] * 14 + [1] * 6)
    losses = np.linspace(0.01, 3.0, 20)
    per_image = pd.DataFrame(
        {"sample_id": [f"{i:05d}" for i in range(20)], "label": labels, "loss": losses}
    )
    per_image.to_csv(loss_distribution.per_image_losses_path(directory, "dr"), index=False)
    rows = []
    for repetition in (1, 2, 3):
        positions = class_stratified_positions(
            labels, EXACT_CHECK_POOL_SIZE, pool_rng(EXACT_CHECK_SEED, repetition - 1)
        )
        for n_labels in (2, 5):
            rows.append(
                {
                    "n_labels": n_labels,
                    "method": "UniformSampleMean",
                    "protected_attribute": "shared",
                    "risk_objective": "unweighted_cross_entropy",
                    "repetition": repetition,
                    "pool_size": EXACT_CHECK_POOL_SIZE,
                    "reference_risk": losses[positions].mean() + reference_shift,
                }
            )
    curves_path = directory / "dr-resnet_ensemble.csv"
    pd.DataFrame(rows).to_csv(curves_path, index=False)
    metadata = {"configuration": {"seed": EXACT_CHECK_SEED}}
    run = BenchmarkRun(
        Setting("dr", "resnet_ensemble", "resnet_ensemble", 0.0),
        curves_path,
        directory / "dr-resnet_ensemble.json",
        metadata,
    )
    return ExperimentSuite(directory, (run,), "legacy", ()), losses, labels


def test_exact_uniform_errors_redraw_each_pool_of_the_benchmark(tmp_path):
    suite, losses, labels = exact_check_suite(tmp_path)

    exact = uniform_exact.exact_uniform_errors(suite)

    assert len(exact) == 3 * 2
    assert set(exact["budget"]) == {0.2, 0.5}
    positions = class_stratified_positions(
        labels, EXACT_CHECK_POOL_SIZE, pool_rng(EXACT_CHECK_SEED, 1)
    )
    second = exact[exact["repetition"] == 2].set_index("budget")["exact_squared_error"]
    pool = losses[positions]
    assert second[0.2] == pytest.approx((1 - 2 / 10) * pool.var(ddof=1) / 2)
    assert second[0.5] == pytest.approx((1 - 5 / 10) * pool.var(ddof=1) / 5)


def test_exact_uniform_errors_fail_when_the_pools_do_not_match_the_recorded_risks(tmp_path):
    suite, _, _ = exact_check_suite(tmp_path, reference_shift=0.01)

    with pytest.raises(ValueError, match="do not match the run"):
        uniform_exact.exact_uniform_errors(suite)


def test_exact_denominator_check_swaps_uniforms_mse_for_its_exact_value_per_seed():
    # Two model seeds, two repetitions, one budget of 5% of the pool. Seed 1: uniform's MSE 2
    # against an exact 4, Kossen's 1. Seed 2: uniform's MSE 2 against an exact 2, Kossen's 4.
    errors = pd.DataFrame(
        [
            {
                "model_seed": seed,
                "disease": "dr",
                "surrogate_tier": "expensive",
                "repetition": repetition,
                "budget": 0.05,
                "method": method,
                "squared_error": value,
            }
            for seed, method, values in (
                (1, "UniformSampleMean", (1.0, 3.0)),
                (1, "KossenActiveTesting", (1.0, 1.0)),
                (2, "UniformSampleMean", (2.0, 2.0)),
                (2, "KossenActiveTesting", (3.0, 5.0)),
            )
            for repetition, value in zip((1, 2), values)
        ]
    )
    exact = pd.DataFrame(
        [
            {
                "model_seed": seed,
                "disease": "dr",
                "repetition": repetition,
                "budget": 0.05,
                "exact_squared_error": value,
            }
            for seed, values in ((1, (4.0, 4.0)), (2, (1.0, 3.0)))
            for repetition, value in zip((1, 2), values)
        ]
    )

    ratios, factors = uniform_exact.exact_denominator_check(errors, exact)

    # Per seed the ratios are 1/2 and 2 against the estimate, 1/4 and 2 against the exact MSE.
    assert list(ratios["band"]) == ["All budgets", "1-10%"]
    for row in ratios.itertuples():
        assert row.geo_mean_ratio == pytest.approx(1.0)
        assert row.geo_mean_ratio_exact == pytest.approx(np.sqrt(0.5))
        assert row.side_changes
    # Uniform's estimate over its exact MSE is 1/2 and 1, a geometric mean of sqrt(1/2).
    first_band = factors.iloc[0]
    assert first_band["uniform_estimated_over_exact"] == pytest.approx(np.sqrt(0.5))
    assert (first_band["seed_min"], first_band["seed_max"]) == pytest.approx((0.5, 1.0))
    latex = uniform_exact.uniform_exact_table_latex(factors)
    assert r"1-10\% & 0.71 [0.50, 1.00] \\" in latex


def synthetic_replay(expected_on_top=0.5):
    """Replay tables of two pools of 20 images, in the columns of `replay_mechanism`.

    Image 0 of each pool has loss 10 and the others 0.1, so it alone is the costliest 5% and
    holds 10 / 11.9 of the pool's loss. The surrogate expects `expected_on_top` on it. Kossen's
    first proposal gives it 0.1 (twice uniform), PPAT's gives it 0.05 (uniform). Each method
    acquires four labels. Kossen draws image 0 first in pool 1 and third in pool 2, PPAT
    never. PPAT draws uniformly, so its LURE weights are all 1.
    """
    pool_rows = []
    for repetition in (1, 2):
        for position in range(20):
            pool_rows.append(
                {
                    "repetition": repetition,
                    "pool_position": position,
                    "source_position": 20 * (repetition - 1) + position,
                    "sample_id": f"{20 * (repetition - 1) + position:05d}",
                    "label": int(position == 0),
                    "loss": 10.0 if position == 0 else 0.1,
                    "surrogate_expected_loss": expected_on_top if position == 0 else 0.2,
                    "first_proposal_kossen": 0.1 if position == 0 else 0.9 / 19,
                    "first_proposal_ppat": 0.05,
                }
            )
    uniform = [1 / 20, 1 / 19, 1 / 18, 1 / 17]
    draws = {
        ("KossenActiveTesting", 1): ([0, 1, 2, 3], [0.1, 0.01, 0.05, 0.05]),
        ("KossenActiveTesting", 2): ([5, 6, 0, 7], [0.05, 0.02, 0.05, 0.05]),
        ("PredictionPoweredActiveTesting", 1): ([1, 2, 3, 4], uniform),
        ("PredictionPoweredActiveTesting", 2): ([1, 2, 3, 4], uniform),
    }
    acquisition_rows = []
    for (method, repetition), (positions, probabilities) in draws.items():
        for order, (position, probability) in enumerate(zip(positions, probabilities), start=1):
            acquisition_rows.append(
                {
                    "repetition": repetition,
                    "method": method,
                    "replay": 0,
                    "method_seed": 7 + repetition - 1,
                    "step": (order + 1) // 2,
                    "order": order,
                    "pool_position": position,
                    "source_position": 20 * (repetition - 1) + position,
                    "selection_probability": probability,
                    "loss": 10.0 if position == 0 else 0.1,
                    "risk": 0.6,
                }
            )
    return pd.DataFrame(acquisition_rows), pd.DataFrame(pool_rows)


def write_synthetic_replay(suite_dir, disease, expected_on_top=0.5):
    acquisitions, pools = synthetic_replay(expected_on_top)
    acquisitions.to_csv(replay_mechanism.replay_acquisitions_path(suite_dir, disease), index=False)
    pools.to_csv(replay_mechanism.replay_pools_path(suite_dir, disease), index=False)


def test_lure_weights_match_the_weights_of_the_estimators():
    from active_testing_benchmark.active_testing.sota import _compute_lure_weights

    q = np.array([0.1, 0.01, 0.2, 0.05])
    for horizon in (1, 2, 4):
        np.testing.assert_allclose(
            replay_mechanism.lure_weights(20, q, horizon),
            _compute_lure_weights(20, q[:horizon], horizon),
        )
    # A uniform draw without replacement has weight 1, and so does every label of a full pool.
    uniform = 1 / (20 - np.arange(4))
    np.testing.assert_allclose(replay_mechanism.lure_weights(20, uniform, 4), 1.0)
    np.testing.assert_allclose(replay_mechanism.lure_weights(4, q, 4), 1.0)
    with pytest.raises(ValueError, match="Need 5"):
        replay_mechanism.lure_weights(20, q, 5)


def test_replay_metrics_describe_how_each_method_treats_the_costliest_images():
    acquisitions, pools = synthetic_replay()

    flags = replay_mechanism.costliest_flags(pools)
    assert flags.sum() == 2
    assert list(pools.loc[flags, "pool_position"]) == [0, 0]
    metrics = replay_mechanism.mechanism_metrics(acquisitions, pools).set_index(
        ["method", "metric"]
    )["value"]

    kossen, ppat = "KossenActiveTesting", "PredictionPoweredActiveTesting"
    assert metrics[kossen, "top_proposal_over_uniform"] == pytest.approx(2.0)
    assert metrics[ppat, "top_proposal_over_uniform"] == pytest.approx(1.0)
    # Twice the uniform probability halves the costliest image's part of a draw's variance.
    assert metrics[kossen, "top_variance_part_over_uniform"] == pytest.approx(0.5)
    assert metrics[ppat, "top_variance_part_over_uniform"] == pytest.approx(1.0)
    # Neither surrogate metric depends on the method.
    for method in (kossen, ppat):
        assert metrics[method, "loss_proportional_over_uniform"] == pytest.approx(10 / 11.9 / 0.05)
        assert metrics[method, "top_surrogate_expected_loss"] == pytest.approx(0.5)
        assert metrics[method, "top_true_loss"] == pytest.approx(10.0)
        # Uniform sampling labels 1 * 2 / 20 of the costliest image with 2 labels.
        assert metrics[method, "uniform_top_labeled_at_share"] == pytest.approx(0.1)
    # 10% of a pool of 20 is 2 labels. Kossen has the costliest image in pool 1 only.
    assert metrics[kossen, "top_labeled_at_share"] == pytest.approx(0.5)
    assert metrics[ppat, "top_labeled_at_share"] == 0
    # The largest weight with 2 labels is that of label 2, 1 / (19 q). The median of the two
    # pools is their mean.
    assert metrics[kossen, "max_lure_weight_at_share"] == pytest.approx(
        (1 / (19 * 0.01) + 1 / (19 * 0.02)) / 2
    )
    assert metrics[ppat, "max_lure_weight_at_share"] == pytest.approx(1.0)
    assert list(metrics.loc[kossen].index) == list(replay_mechanism.METRICS)


def test_replay_metrics_are_reported_as_mean_and_range_over_the_model_seeds(tmp_path):
    suite_dirs = {}
    for seed, expected_on_top in ((11, 0.5), (22, 1.5)):
        directory = tmp_path / seed_directory_name(seed)
        directory.mkdir()
        write_synthetic_replay(directory, "dr", expected_on_top)
        suite_dirs[seed] = directory
    (tmp_path / "analysis").mkdir()

    written = replay_mechanism.write_replay_mechanism(tmp_path / "analysis", suite_dirs, ["dr"])

    assert written == [tmp_path / "analysis" / replay_mechanism.MECHANISM_FILENAME]
    summary = pd.read_csv(written[0])
    assert list(summary.columns) == [
        "disease",
        "method",
        "metric",
        "mean",
        "seed_min",
        "seed_max",
        "n_seeds",
    ]
    assert len(summary) == 2 * len(replay_mechanism.METRICS)
    expected = summary.set_index(["method", "metric"]).loc[
        ("KossenActiveTesting", "top_surrogate_expected_loss")
    ]
    assert expected["mean"] == pytest.approx(1.0)
    assert (expected["seed_min"], expected["seed_max"]) == pytest.approx((0.5, 1.5))
    assert expected["n_seeds"] == 2


def test_replay_summary_averages_ratios_geometrically_and_shares_arithmetically():
    metrics = ("top_proposal_over_uniform", "top_variance_part_over_uniform")
    per_seed = pd.DataFrame(
        [
            {
                "disease": "dr",
                "method": "KossenActiveTesting",
                "metric": metric,
                "value": value,
                statistics.MODEL_SEED: seed,
            }
            for metric in metrics
            for seed, value in ((11, 0.5), (22, 2.0))
        ]
    )

    mean = replay_mechanism.mechanism_summary(per_seed).set_index("metric")["mean"]

    # A ratio of one half and a ratio of two cancel out.
    assert mean["top_variance_part_over_uniform"] == pytest.approx(1.0)
    assert mean["top_proposal_over_uniform"] == pytest.approx(1.25)


def synthetic_ensemble_replay(true_class_probability_on_top):
    """The pools of `synthetic_replay` with per-image losses and a known deep ensemble.

    Images 1 to 3 of each pool become positives, so that the costliest image (image 0, a
    positive the model under test calls negative with loss 10) has other images of its label.
    The model under test gives each image's true class `exp(-loss)`. The ensemble gives the
    true class `true_class_probability_on_top[repetition - 1]` on image 0, 0.6 on the other
    positives and 0.9 on the negatives. The pools' expected losses follow from both models, as
    Kossen's score computes them. Returns the pools and the per-image loss table.
    """
    _, pools = synthetic_replay()
    pools.loc[pools["pool_position"].between(1, 3), "label"] = 1
    true_class_losses = pools["loss"].to_numpy()
    other_class_losses = -np.log1p(-np.exp(-true_class_losses))
    labels = pools["label"].to_numpy()
    ensemble_true = np.where(labels == 1, 0.6, 0.9)
    ensemble_true[pools["pool_position"].to_numpy() == 0] = true_class_probability_on_top
    pools["surrogate_expected_loss"] = (
        ensemble_true * true_class_losses + (1 - ensemble_true) * other_class_losses
    )
    model_true = np.exp(-true_class_losses)
    probability_1 = np.where(labels == 1, model_true, 1 - model_true)
    per_image = pd.DataFrame(
        {
            "sample_id": pools["sample_id"],
            "image_path": "unused",
            "label": labels,
            "predicted": (probability_1 > 0.5).astype(int),
            "probability_0": 1 - probability_1,
            "probability_1": probability_1,
            "loss": true_class_losses,
        }
    )
    return pools, per_image


def test_ensemble_probabilities_are_recovered_from_the_expected_loss():
    pools, per_image = synthetic_ensemble_replay([0.05, 0.5])

    probability_1 = replay_mechanism.ensemble_probabilities(pools, per_image)

    labels = pools["label"].to_numpy()
    expected_true = np.where(labels == 1, 0.6, 0.9)
    expected_true[pools["pool_position"].to_numpy() == 0] = [0.05, 0.5]
    np.testing.assert_allclose(
        np.where(labels == 1, probability_1, 1 - probability_1), expected_true
    )
    # Per-image losses of another image order, or expected losses that no ensemble gives.
    with pytest.raises(ValueError, match="disagree on an image"):
        replay_mechanism.ensemble_probabilities(pools, per_image.iloc[::-1])
    pools.loc[0, "surrogate_expected_loss"] = 20.0
    with pytest.raises(ValueError, match="outside"):
        replay_mechanism.ensemble_probabilities(pools, per_image)


def test_ensemble_agreement_splits_the_costliest_mistakes_into_bands():
    acquisitions, _ = synthetic_replay()
    # Wrong-class probabilities of 0.95 and 0.5, then of 0.1 and exactly 0.8.
    pools, per_image = synthetic_ensemble_replay([0.05, 0.5])
    flags = replay_mechanism.costliest_flags(pools)

    agreement = replay_mechanism.ensemble_agreement(pools, per_image, flags).mean()

    assert agreement["top_misclassified_share"] == 1.0
    assert agreement["top_ensemble_shared_mistake_share"] == pytest.approx(0.5)
    assert agreement["top_ensemble_unsure_share"] == pytest.approx(0.5)
    assert agreement["top_ensemble_flagged_mistake_share"] == 0
    # A probability of exactly 0.5 is not the same prediction.
    assert agreement["top_ensemble_same_prediction_share"] == pytest.approx(0.5)
    assert agreement["top_ensemble_true_class_probability"] == pytest.approx(0.275)
    # Only the other positives count as the reference, not the negatives at 0.9.
    assert agreement["same_label_ensemble_true_class_probability"] == pytest.approx(0.6)

    pools, per_image = synthetic_ensemble_replay([0.9, 0.2])
    metrics = replay_mechanism.mechanism_metrics(acquisitions, pools, per_image)
    values = metrics[metrics["method"] == "KossenActiveTesting"].set_index("metric")["value"]
    # The band edges belong to the confident bands.
    assert values["top_ensemble_shared_mistake_share"] == pytest.approx(0.5)
    assert values["top_ensemble_flagged_mistake_share"] == pytest.approx(0.5)
    assert values["top_ensemble_unsure_share"] == 0
    assert values["top_ensemble_same_prediction_share"] == pytest.approx(0.5)
    # Without per-image losses the agreement metrics are missing, and the others stay.
    without = replay_mechanism.mechanism_metrics(acquisitions, pools).set_index("metric")
    assert without.loc[list(replay_mechanism.AGREEMENT_METRICS), "value"].isna().all()
    assert without["value"].drop(list(replay_mechanism.AGREEMENT_METRICS)).notna().all()


def test_replay_metrics_include_the_ensemble_agreement_of_seeds_with_per_image_losses(tmp_path):
    suite_dirs = {}
    for seed, true_class_probability_on_top in ((11, [0.05, 0.05]), (22, [0.5, 0.5])):
        directory = tmp_path / seed_directory_name(seed)
        directory.mkdir()
        acquisitions, _ = synthetic_replay()
        pools, per_image = synthetic_ensemble_replay(true_class_probability_on_top)
        acquisitions.to_csv(
            replay_mechanism.replay_acquisitions_path(directory, "dr"), index=False
        )
        pools.to_csv(replay_mechanism.replay_pools_path(directory, "dr"), index=False)
        per_image.to_csv(loss_distribution.per_image_losses_path(directory, "dr"), index=False)
        suite_dirs[seed] = directory
    suite_dirs[33] = tmp_path / seed_directory_name(33)
    suite_dirs[33].mkdir()
    write_synthetic_replay(suite_dirs[33], "dr")
    (tmp_path / "analysis").mkdir()

    written = replay_mechanism.write_replay_mechanism(tmp_path / "analysis", suite_dirs, ["dr"])

    summary = pd.read_csv(written[0]).set_index(["method", "metric"])
    shared = summary.loc[("KossenActiveTesting", "top_ensemble_shared_mistake_share")]
    # Seed 33 has no per-image losses, so the mean covers seeds 11 (all shared) and 22 (none).
    assert shared["n_seeds"] == 2
    assert (shared["mean"], shared["seed_min"], shared["seed_max"]) == pytest.approx((0.5, 0, 1))
    assert summary.loc[("KossenActiveTesting", "top_true_loss"), "n_seeds"] == 3


ABLATION_BUDGETS = (0.1, 0.2, 0.3)
ABLATION_POOL_SIZE = 10


def ablation_squared_errors(squared_errors_of, seeds=(11, 22), repetitions=6):
    """Squared errors of the expensive tier for both diseases, in `estimation_errors` format.

    `squared_errors_of(method, disease, seed, repetition, budget)` gives each value. The
    budgets are `ABLATION_BUDGETS`, one in each budget band of the report.
    """
    rows = [
        {
            "disease": disease,
            "surrogate_tier": "expensive",
            "repetition": repetition,
            "budget": budget,
            "method": method,
            "squared_error": squared_errors_of(method, disease, seed, repetition, budget),
            statistics.MODEL_SEED: seed,
        }
        for disease in ("dr", "glaucoma")
        for seed in seeds
        for repetition in range(1, repetitions + 1)
        for budget in ABLATION_BUDGETS
        for method in (
            "UniformSampleMean",
            "KossenActiveTesting",
            "PredictionPoweredActiveTesting",
            ppat_ablation.ABLATION_METHOD,
        )
    ]
    return pd.DataFrame(rows)


def write_ablation_files(errors, suite_dirs):
    """Write the ablation rows of `errors` as the ablation files of each model seed."""
    ablation = errors[errors["method"] == ppat_ablation.ABLATION_METHOD]
    for (disease, seed), rows in ablation.groupby(["disease", statistics.MODEL_SEED]):
        curves = pd.DataFrame(
            {
                "repetition": rows["repetition"],
                "pool_size": ABLATION_POOL_SIZE,
                "n_labels": (rows["budget"] * ABLATION_POOL_SIZE).round().astype(int),
                "risk": 0.5 + np.sqrt(rows["squared_error"]),
                "reference_risk": 0.5,
            }
        )
        curves.to_csv(ppat_ablation.ppat_ablation_path(suite_dirs[seed], disease), index=False)


def test_ppat_ablation_pairs_every_comparison_and_counts_the_seeds_below_one():
    # Every repetition has the same errors, so each ratio is exact and its interval a point.
    mse = {
        "UniformSampleMean": 1.0,
        "KossenActiveTesting": 0.9,
        "PredictionPoweredActiveTesting": 0.72,
        ppat_ablation.ABLATION_METHOD: 0.8,
    }
    errors = ablation_squared_errors(lambda method, *_: mse[method])

    summary, per_seed = ppat_ablation.ablation_summary(errors, n_boot=50)

    cells = summary.set_index(["disease", "comparison", "band"])
    assert set(summary["band"]) == {"all", *statistics.BUDGET_BANDS}
    expected = {
        "Kossen / uniform": 0.9,
        "PPAT, lambda = 0 / uniform": 0.8,
        "Full PPAT / uniform": 0.72,
        "lambda = 0 / Kossen": 0.8 / 0.9,
        "Full PPAT / lambda = 0": 0.9,
        "Full PPAT / Kossen": 0.8,
    }
    for comparison, ratio in expected.items():
        cell = cells.loc[("glaucoma", comparison, "26-50%")]
        assert (cell["ratio"], cell["lo"], cell["hi"]) == pytest.approx((ratio,) * 3)
        assert cell["seeds_below_one"] == 2
    assert len(per_seed) == 2 * len(ppat_ablation.COMPARISONS) * 2
    assert per_seed["ratio"].to_numpy() == pytest.approx(
        [expected[comparison] for comparison in per_seed["comparison"]]
    )
    # A repetition without the ablation would change the draws, so it stops the summary.
    incomplete = errors.drop(errors.index[errors["method"] == ppat_ablation.ABLATION_METHOD][:1])
    with pytest.raises(ValueError, match="covers 11 of 12 repetitions"):
        ppat_ablation.ablation_summary(incomplete, n_boot=50)


def test_ppat_ablation_table_has_a_block_per_disease_with_the_paired_comparisons_last():
    mse = {"UniformSampleMean": 1.0, "KossenActiveTesting": 0.9}
    errors = ablation_squared_errors(lambda method, *_: mse.get(method, 0.85))
    summary, _ = ppat_ablation.ablation_summary(errors, n_boot=50)

    latex = ppat_ablation.ablation_table_latex(summary)

    lines = latex.splitlines()
    assert lines[2] == r"Comparison & Seeds & All budgets & 1--10\% & 11--25\% & 26--50\% \\"
    assert r"\multicolumn{6}{l}{\emph{DR}} \\" in lines
    assert r"\multicolumn{6}{l}{\emph{Glaucoma}} \\" in lines
    kossen = lines.index(
        r"Kossen vs. uniform & 2 & " + " & ".join(["0.90 [0.90, 0.90]"] * 4) + r" \\"
    )
    assert lines[kossen + 3] == r"\addlinespace"
    assert lines[kossen + 4].startswith(r"$\lambda = 0$ vs. Kossen & 2 & 0.94 [0.94, 0.94]")


def test_ppat_ablation_reproduces_the_report_and_writes_its_outputs(tmp_path, capsys):
    rng = np.random.default_rng(3)
    errors = ablation_squared_errors(lambda *_: rng.exponential())
    suite_dirs = {seed: tmp_path / seed_directory_name(seed) for seed in (11, 22)}
    for directory in suite_dirs.values():
        directory.mkdir()
    write_ablation_files(errors, suite_dirs)
    reported = errors[errors["method"] != ppat_ablation.ABLATION_METHOD]
    ratio_summary = statistics.geo_mean_ratio_summary(reported, n_boot=200)
    band_summary = statistics.band_ratio_summary(reported, n_boot=200)
    arguments = (reported, suite_dirs, ["dr", "glaucoma"], ratio_summary, band_summary, 200)

    written = ppat_ablation.write_ppat_ablation(tmp_path, *arguments)

    assert {path.name for path in written} == {
        "ppat_ablation_table.tex",
        "ppat_ablation_table.csv",
        "ppat_ablation_per_seed.csv",
        "ppat_ablation_intervals.pdf",
        "ppat_ablation_intervals.png",
    }
    summary = pd.read_csv(tmp_path / "ppat_ablation_table.csv")
    kossen = summary[(summary["comparison"] == "Kossen / uniform") & (summary["band"] == "all")]
    report = ratio_summary[ratio_summary["method"] == "KossenActiveTesting"]
    assert kossen["ratio"].to_numpy() == pytest.approx(report["geo_mean_ratio"].to_numpy())
    # Other draws than the report's would not reproduce its ratios, so nothing is written.
    with pytest.raises(ValueError, match="does not reproduce the report's Kossen / uniform"):
        ppat_ablation.write_ppat_ablation(tmp_path / "other", *arguments[:-1], 200, 1)
    assert not (tmp_path / "other").exists()
    # A disease without the ablation of every seed is left out, and without any, all is.
    ppat_ablation.ppat_ablation_path(suite_dirs[22], "glaucoma").unlink()
    partial = ppat_ablation.write_ppat_ablation(tmp_path / "partial", *arguments)
    assert set(pd.read_csv(partial[1])["disease"]) == {"dr"}
    assert "No PPAT ablation of glaucoma for 1 of the 2 model seeds" in capsys.readouterr().out
    assert (
        ppat_ablation.write_ppat_ablation(tmp_path, *arguments[:2], ["glaucoma"], *arguments[3:])
        == []
    )
    assert "just ppat-ablation" in capsys.readouterr().out


def test_report_writes_the_replay_metrics_of_each_disease_with_replay_files(suite_dir, capsys):
    write_synthetic_replay(suite_dir, "dr")

    run_report(suite_dir)

    summary = pd.read_csv(suite_dir / "analysis" / replay_mechanism.MECHANISM_FILENAME)
    assert set(summary["disease"]) == {"dr"}
    # The suite has no per-image losses, so the ensemble agreement covers no seed.
    agreement = summary["metric"].isin(replay_mechanism.AGREEMENT_METRICS)
    assert set(summary.loc[~agreement, "n_seeds"]) == {1}
    assert set(summary.loc[agreement, "n_seeds"]) == {0}
    assert "No replay of glaucoma" in capsys.readouterr().out


def test_report_without_replay_files_skips_the_replay_metrics_and_says_how_to_add_it(
    legacy_report,
):
    assert not (
        legacy_report.directory / "analysis" / replay_mechanism.MECHANISM_FILENAME
    ).exists()
    output = legacy_report.output
    assert "replay metrics are skipped" in output
    assert "just replay-acquisitions" in output
