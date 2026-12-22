"""Write the tables and figures of an experiment suite to its analysis directory.

The directory is one experiment suite or a multi-seed set of suites (`reporting.seed_set`).
"""

import argparse
from pathlib import Path

import pandas as pd

from active_testing_benchmark.config import RAW_DATA_DIR, REPORT_FIGURES_DIR
from active_testing_benchmark.reporting import (
    figures,
    inspection_panel,
    loss_distribution,
    outputs,
    pool_counts,
    ppat_ablation,
    rank_tests,
    replay_mechanism,
    seed_set,
    statistics,
    tables,
    uniform_exact,
)
from active_testing_benchmark.reporting.suite import (
    ExperimentSuite,
    SuiteError,
    estimation_errors,
    label_allocation_curves,
    load_suite,
    pool_sizes,
    stratified_subgroup_curves,
    subgroup_curves,
    surrogate_diagnostics,
    surrogate_quality_errors,
)

# Surrogate methods of the subgroup analysis, by the name in their outputs. ASE follows the
# same label rule as the others (ADR 0003), counting the labels it acquires. Its estimate does
# not use them, so its error is the same at every budget, and the rule only decides at which
# budgets the error of uniform sampling is compared with it.
SUBGROUP_METHODS = {
    "kossen": "KossenActiveTesting",
    "ppat": "PredictionPoweredActiveTesting",
    "ase": "ActiveSurrogateEstimator",
}
# Methods whose subgroup ratios are written as a table instead of a figure. The bias of ASE
# differs so much between groups that its ratios span two orders of magnitude.
SUBGROUP_TABLE_METHODS = ("ase",)
# The subgroup summary of the stratified baselines and the oracle diagnostic correlations.
STRATIFIED_SUBGROUP_FILENAME = "subgroup_ratio_summary_stratified.csv"
ORACLE_CORRELATION_FILENAME = "oracle_diagnostic_correlation.csv"
# How far Kossen's measured MSE ratio lies from its predicted variance ratio, per setting.
PREDICTION_ACCURACY_FILENAME = "predicted_variance_ratio_accuracy.csv"


def write_ase_and_rank_tests(
    directory: Path, errors: pd.DataFrame, n_boot: int, seed: int
) -> list[Path]:
    """Write the ASE RMSE figure, the ASE crossover and the rank-based tests as CSV files.

    `friedman_without_ase` and `wilcoxon_vs_uniform` are the gated rank tests of
    `rank_tests.gated_rank_tests`, so the Wilcoxon table has rows only for the settings that
    pass the gate. `friedman` over every method is kept to show that ASE, ranking last almost
    everywhere, alone makes it significant.
    """
    curves = statistics.rmse_curves(errors, n_boot, seed)
    crossover = statistics.ase_crossover(curves)
    gate, wilcoxon = rank_tests.gated_rank_tests(errors)
    csv_tables = {
        "ase_crossover": crossover,
        "friedman": rank_tests.friedman_test(errors),
        "friedman_without_ase": gate,
        "wilcoxon_vs_uniform": wilcoxon,
    }
    written = figures.save_figure(figures.ase_rmse_plot(curves, crossover), directory, "ase_rmse")
    for name, frame in csv_tables.items():
        frame.to_csv(directory / f"{name}.csv", index=False)
        written.append(directory / f"{name}.csv")
    return written


# Where `just fairvision-metadata <disease>` saves the FairVision metadata CSVs.
FAIRVISION_ROOT = RAW_DATA_DIR / "fairvision"


def write_outputs(
    suite_dir: Path,
    n_boot: int,
    seed: int,
    report_dir: Path | None = None,
    fairvision_root: Path = FAIRVISION_ROOT,
) -> list[Path]:
    """Load the experiment suite in `suite_dir` and write every output. Returns their paths.

    With `report_dir`, the outputs the report includes are also copied there (see
    `outputs.REPORT_SUBDIRS`). The returned paths are those in the analysis directory.
    The subgroup figures also read the metadata CSV of each disease under `fairvision_root`.
    """
    # Check the report directory first, so a missing submodule never leaves half the outputs.
    if report_dir is not None:
        outputs.check_report_dir(report_dir)
    suite = load_suite(suite_dir)
    # Likewise for the FairVision metadata, read before any output is written.
    counts = pool_counts.suite_pool_counts(suite, fairvision_root)
    provenance = outputs.suite_provenance(suite, n_boot, seed)
    print("\n".join(outputs.summary_lines(provenance, suite.analysis_dir, report_dir)))

    errors = estimation_errors(suite)
    summary = statistics.geo_mean_ratio_summary(errors, n_boot, seed)
    written = tables.write_table(
        suite.analysis_dir,
        "ratio_table",
        tables.ratio_table_latex(summary),
        tables.ratio_table_csv(summary),
    )
    curves = statistics.ratio_curves(errors, n_boot, seed)
    written += figures.write_ratio_figures(suite.analysis_dir, summary, curves)
    written += write_label_savings(suite.analysis_dir, curves, pool_sizes(suite))
    written += write_ase_and_rank_tests(suite.analysis_dir, errors, n_boot, seed)
    written += write_uniform_exact_check(suite.analysis_dir, errors, [suite])
    band_summary = statistics.band_ratio_summary(errors, n_boot=n_boot, seed=seed)
    written += tables.write_table(
        suite.analysis_dir,
        "band_ratio_table",
        tables.band_ratio_table_latex(band_summary),
        tables.ratio_table_csv(band_summary),
    )
    band_figure = figures.band_ratio_interval_plot(band_summary)
    written += figures.save_figure(band_figure, suite.analysis_dir, "band_ratio_intervals")
    diagnostics = surrogate_diagnostics(suite)
    quality = statistics.surrogate_quality_summary(
        surrogate_quality_errors(suite), n_boot=n_boot, seed=seed
    ).merge(diagnostics, on=statistics.RUN_KEYS, how="left")
    quality = statistics.with_predicted_variance_ratios(quality)
    written += figures.write_surrogate_quality(suite.analysis_dir, quality)
    written += write_oracle_correlations(suite.analysis_dir, quality)
    written += write_predicted_variance_ratio_accuracy(suite.analysis_dir, quality)
    subgroups = subgroup_curves(suite, statistics.SUBGROUP_ATTRIBUTES)
    written += write_subgroup_outputs(suite.analysis_dir, subgroups, counts, summary, n_boot, seed)
    stratified = stratified_curves(suite)
    written += write_stratified_subgroup_summary(suite.analysis_dir, stratified, n_boot, seed)
    written += write_subgroup_rmse(suite.analysis_dir, subgroups, stratified)
    allocation_curves = label_allocation_curves(suite, statistics.ALLOCATION_ATTRIBUTE)
    written += write_appendix_tables(suite.analysis_dir, allocation_curves, diagnostics)
    written += loss_distribution.write_loss_distribution(suite)
    written += inspection_panel.write_inspection_panel(suite)
    # The run's seed is the model seed of a single suite. Every run of the suite records it.
    model_seed = int(suite.runs[0].configuration["seed"])
    written += replay_mechanism.write_replay_mechanism(
        suite.analysis_dir, {model_seed: suite.directory}, suite.diseases
    )
    written.append(outputs.write_provenance(suite.analysis_dir, provenance))
    print(f"Wrote {len(written)} outputs to {suite.analysis_dir}")

    if report_dir is not None:
        copied = outputs.copy_to_report_dir(written, report_dir)
        print(f"Copied {len(copied)} outputs to {report_dir}")
    return written


def write_seed_set_outputs(
    set_dir: Path,
    n_boot: int,
    seed: int,
    report_dir: Path | None = None,
    fairvision_root: Path = FAIRVISION_ROOT,
) -> list[Path]:
    """Load the multi-seed set in `set_dir` and write its combined outputs. Returns their paths.

    The outputs have the names and layouts of `write_outputs`, written to the analysis
    directory of the set. Every MSE ratio is the geometric mean of the per-seed ratios, and
    every interval and p-value comes from the two-level bootstrap over model seeds and
    repetitions (`statistics.SeedBootstrap`). Three things differ from one suite:

    - `per_seed_ratio_table` and `per_seed_model_table` list every model seed on its own.
    - The oracle lines of the `oracle_noise` figure come from the seeds that ran the
      oracle sweeps, while its deep ensemble lines combine every seed. The diagnostics are
      averaged over the seeds (`seed_set.mean_surrogate_diagnostics`).
    - `diagnostics_scatter` relates the MSE ratio of every model seed to the diagnostics
      of its own surrogates (`write_diagnostics_scatter`).
    - The loss distribution and the manual inspection panel summarise every model
      (`write_seed_set_loss_outputs`).
    - `replay_mechanism.csv` reports each replay metric as the mean over the model seeds with
      the range across them (`replay_mechanism.write_replay_mechanism`).
    - `ppat_ablation_table`, `ppat_ablation_per_seed.csv` and `ppat_ablation_intervals`
      compare PPAT without its proxy correction with Kossen and full PPAT, when every seed
      has the ablation files (`ppat_ablation.write_ppat_ablation`).
    """
    if report_dir is not None:
        outputs.check_report_dir(report_dir)
    seeds = seed_set.load_seed_set(set_dir)
    analysis_dir = seeds.analysis_dir
    # The suites share their diseases, evaluation source and pool size, so the first suite
    # gives the expected pool counts of all of them.
    counts = pool_counts.suite_pool_counts(seeds.suites[0], fairvision_root)
    provenance = seed_set.seed_set_provenance(seeds, n_boot, seed)
    print("\n".join(outputs.summary_lines(provenance, analysis_dir, report_dir)))
    print(
        f"  {len(seeds.seeds)} model seeds, oracle sweeps on {len(seeds.oracle_suites())} of them"
    )

    errors = seed_set.across_seeds(seeds, estimation_errors)
    summary = statistics.geo_mean_ratio_summary(errors, n_boot, seed)
    written = tables.write_table(
        analysis_dir,
        "ratio_table",
        tables.ratio_table_latex(summary),
        tables.ratio_table_csv(summary),
    )
    per_seed = seed_set.per_seed_ratio_summary(errors, n_boot, seed)
    written += tables.write_table(
        analysis_dir,
        "per_seed_ratio_table",
        tables.per_seed_ratio_table_latex(per_seed, summary),
        per_seed,
    )
    models = seed_set.model_table(seeds)
    written += tables.write_table(
        analysis_dir, "per_seed_model_table", tables.model_table_latex(models), models
    )
    curves = statistics.ratio_curves(errors, n_boot, seed)
    written += figures.write_ratio_figures(analysis_dir, summary, curves)
    # The suites share their pool sizes, so the first suite gives those of the set.
    written += write_label_savings(analysis_dir, curves, pool_sizes(seeds.suites[0]))
    written += write_ase_and_rank_tests(analysis_dir, errors, n_boot, seed)
    written += write_uniform_exact_check(analysis_dir, errors, list(seeds.suites), seeds)
    band_summary = statistics.band_ratio_summary(errors, n_boot=n_boot, seed=seed)
    written += tables.write_table(
        analysis_dir,
        "band_ratio_table",
        tables.band_ratio_table_latex(band_summary),
        tables.ratio_table_csv(band_summary),
    )
    band_figure = figures.band_ratio_interval_plot(band_summary)
    written += figures.save_figure(band_figure, analysis_dir, "band_ratio_intervals")
    written += ppat_ablation.write_ppat_ablation(
        analysis_dir,
        errors,
        {seed: suite.directory for seed, suite in zip(seeds.seeds, seeds.suites)},
        seeds.suites[0].diseases,
        summary,
        band_summary,
        n_boot,
        seed,
    )

    diagnostics = seed_set.mean_surrogate_diagnostics(seeds)
    quality = statistics.surrogate_quality_summary(
        seed_set.across_seeds(seeds, surrogate_quality_errors), n_boot=n_boot, seed=seed
    ).merge(diagnostics, on=statistics.RUN_KEYS, how="left")
    quality = statistics.with_predicted_variance_ratios(quality)
    written += figures.write_surrogate_quality(analysis_dir, quality)
    written += write_oracle_correlations(analysis_dir, quality)
    written += write_predicted_variance_ratio_accuracy(analysis_dir, quality)

    subgroups = seed_set.across_seeds(
        seeds, lambda suite: subgroup_curves(suite, statistics.SUBGROUP_ATTRIBUTES)
    )
    written += write_subgroup_outputs(analysis_dir, subgroups, counts, summary, n_boot, seed)
    stratified = seed_set.across_seeds(seeds, stratified_curves)
    written += write_stratified_subgroup_summary(analysis_dir, stratified, n_boot, seed)
    written += write_subgroup_rmse(analysis_dir, subgroups, stratified)
    allocation_curves = seed_set.across_seeds(
        seeds, lambda suite: label_allocation_curves(suite, statistics.ALLOCATION_ATTRIBUTE)
    )
    written += write_appendix_tables(analysis_dir, allocation_curves, diagnostics)
    written += write_diagnostics_scatter(seeds, per_seed, n_boot, seed)
    written += write_seed_set_loss_outputs(seeds)
    written += replay_mechanism.write_replay_mechanism(
        analysis_dir,
        {seed: suite.directory for seed, suite in zip(seeds.seeds, seeds.suites)},
        seeds.suites[0].diseases,
    )
    written.append(outputs.write_provenance(analysis_dir, provenance))
    print(f"Wrote {len(written)} outputs to {analysis_dir}")

    if report_dir is not None:
        copied = outputs.copy_to_report_dir(written, report_dir)
        print(f"Copied {len(copied)} outputs to {report_dir}")
    return written


def write_label_savings(
    analysis_dir: Path, curves: pd.DataFrame, pool_size_of: dict[str, int]
) -> list[Path]:
    """Write `label_savings_table` and the label savings figures.

    `curves` is `statistics.ratio_curves` and `pool_size_of` is `suite.pool_sizes`. The LaTeX
    table shows PPAT with the deep ensemble at a few budgets, with pointwise intervals. The
    CSV holds every method, surrogate tier and budget, with the pointwise intervals of the
    table and the simultaneous bands of the figures (`figures.write_label_savings_figures`).
    """
    savings = statistics.label_savings(curves, pool_size_of)
    written = tables.write_table(
        analysis_dir, "label_savings_table", tables.label_savings_table_latex(savings), savings
    )
    return written + figures.write_label_savings_figures(analysis_dir, savings)


def write_uniform_exact_check(
    analysis_dir: Path,
    errors: pd.DataFrame,
    suites: list[ExperimentSuite],
    seeds: seed_set.SeedSet | None = None,
) -> list[Path]:
    """Write the check of uniform sampling's estimated MSE against its exact value.

    `errors` are the estimation errors of one suite, or of a multi-seed set `seeds` whose
    `suites` they stack. The check reconstructs every pool from the per-image losses
    (`uniform_exact`), so it is skipped, with a note, when a suite has none or when they do
    not match the runs.
    """
    if not all(uniform_exact.has_per_image_losses(suite) for suite in suites):
        print(
            "The check of uniform sampling's exact MSE is skipped, since a suite has no "
            "per-image losses. " + loss_distribution.per_image_losses_hint(suites[0].directory)
        )
        return []
    # A pool that cannot be redrawn, or whose mean loss differs from the recorded reference
    # risk, means the per-image losses do not belong to the runs. The other outputs do not
    # depend on this check, so it is skipped with the reason instead of stopping them.
    try:
        if seeds is None:
            exact = uniform_exact.exact_uniform_errors(suites[0])
        else:
            exact = seed_set.across_seeds(seeds, uniform_exact.exact_uniform_errors)
    except ValueError as error:
        print(f"The check of uniform sampling's exact MSE is skipped: {error}")
        return []
    return uniform_exact.write_uniform_exact_check(analysis_dir, errors, exact)


def write_diagnostics_scatter(
    seeds: seed_set.SeedSet, per_seed: pd.DataFrame, n_boot: int, seed: int
) -> list[Path]:
    """Write the diagnostics scatter of a multi-seed set with its points and fits as CSV.

    `per_seed` is `seed_set.per_seed_ratio_summary`. `diagnostics_scatter` relates the MSE
    ratio of every model seed to the diagnostic of that seed's own surrogates, with a
    linear fit per method and disease (`seed_set.diagnostic_fits`).
    """
    points = seed_set.diagnostic_points(seeds, per_seed)
    fits, bands = seed_set.diagnostic_fits(points, n_boot, seed)
    written = []
    for name, frame in (("diagnostics_scatter", points), ("diagnostics_fit", fits)):
        frame.to_csv(seeds.analysis_dir / f"{name}.csv", index=False)
        written.append(seeds.analysis_dir / f"{name}.csv")
    # A panel whose diagnostic the runs did not record has no fit and is not drawn.
    panels = tuple(
        panel for panel in seed_set.DIAGNOSTIC_PANELS if panel.method in set(fits["method"])
    )
    figure = figures.diagnostics_scatter_plot(points, fits, bands, panels)
    return written + figures.save_figure(figure, seeds.analysis_dir, "diagnostics_scatter")


def write_seed_set_loss_outputs(seeds: seed_set.SeedSet) -> list[Path]:
    """Write the loss distribution and the manual inspection panel of a multi-seed set.

    Every model seed is evaluated on the same evaluation source, so each image has one loss
    per model. The loss distribution shows every model and their mean, and whether the
    models are wrong on the same images (`loss_distribution.write_seed_set_loss_distribution`).
    The inspection panel draws from the images that are costliest on average over the
    models, on the set's evaluation source like the panel of one suite. A
    disease is left out, with a note, when a seed has no per-image loss file of it.
    """
    tables = {}
    for disease in seeds.suites[0].diseases:
        paths = [
            loss_distribution.per_image_losses_path(suite.directory, disease)
            for suite in seeds.suites
        ]
        missing = [path for path in paths if not path.exists()]
        if missing:
            print(
                f"No per-image losses of {disease} for {len(missing)} of the "
                f"{len(paths)} seeds, for example {missing[0]}, so the loss distribution "
                "leaves it out."
            )
            continue
        tables[disease] = [loss_distribution.read_per_image_losses(path) for path in paths]
    if not tables:
        return []
    written = loss_distribution.write_seed_set_loss_distribution(seeds.analysis_dir, tables)
    disease = inspection_panel.INSPECTION_DISEASE
    if disease in tables:
        written += inspection_panel.write_panel_of_table(
            seeds.analysis_dir, loss_distribution.mean_loss_table(tables[disease])
        )
    return written


def write_appendix_tables(
    analysis_dir: Path, allocation_curves: pd.DataFrame, diagnostics: pd.DataFrame
) -> list[Path]:
    """Write the label allocation table (Appendix C.3) and the diagnostics table (C.4).

    `allocation_curves` come from `reporting.suite.label_allocation_curves` and
    `diagnostics` from `reporting.suite.surrogate_diagnostics`, with the variance gains as
    the benchmark records them. For a multi-seed set both combine every model seed.
    """
    allocation = statistics.label_allocation(allocation_curves)
    written = tables.write_table(
        analysis_dir,
        "allocation_table",
        tables.allocation_table_latex(allocation),
        allocation,
    )
    diagnostics_frame = tables.diagnostics_table_csv(diagnostics)
    written += tables.write_table(
        analysis_dir,
        "diagnostics_table",
        tables.diagnostics_table_latex(diagnostics_frame),
        diagnostics_frame,
    )
    return written


def write_subgroup_outputs(
    analysis_dir: Path,
    curves: pd.DataFrame,
    counts: pd.DataFrame,
    overall_summary: pd.DataFrame,
    n_boot: int,
    seed: int,
) -> list[Path]:
    """Write `subgroup_ratio_summary_<method>.csv` and `subgroup_ratio_intervals_<method>`.

    The methods in `SUBGROUP_TABLE_METHODS` get `subgroup_ratio_table_<method>.tex` in place
    of the figure.

    `curves` come from `reporting.suite.subgroup_curves`, for one suite or stacked over the
    model seeds of a multi-seed set. `counts` are the expected pool counts of `pool_counts.suite_pool_counts`, shown in the
    figures next to each group. `overall_summary` is the overall analysis of
    `statistics.geo_mean_ratio_summary`, whose Holm-adjusted p-value of each method marks
    the overall risk row (`statistics.with_overall_significance`).
    """
    written = []
    for name, method in SUBGROUP_METHODS.items():
        summary = statistics.with_overall_significance(
            statistics.subgroup_ratio_summary(curves, method, n_boot=n_boot, seed=seed),
            overall_summary,
            method,
        )
        csv_path = analysis_dir / f"subgroup_ratio_summary_{name}.csv"
        summary.to_csv(csv_path, index=False)
        written.append(csv_path)
        if name in SUBGROUP_TABLE_METHODS:
            table_path = analysis_dir / f"subgroup_ratio_table_{name}.tex"
            table_path.write_text(tables.subgroup_ratio_table_latex(summary, counts))
            written.append(table_path)
            continue
        written += figures.save_figure(
            figures.subgroup_ratio_interval_plot(summary, counts),
            analysis_dir,
            f"subgroup_ratio_intervals_{name}",
        )
    return written


def stratified_curves(suite: ExperimentSuite) -> pd.DataFrame:
    """The subgroup curves of the stratified baselines and uniform sampling of one suite."""
    return stratified_subgroup_curves(
        suite,
        statistics.SUBGROUP_ATTRIBUTES,
        statistics.SURROGATE_FREE_METHODS,
        statistics.NO_SURROGATE_TIER,
    )


def write_stratified_subgroup_summary(
    analysis_dir: Path, curves: pd.DataFrame, n_boot: int, seed: int
) -> list[Path]:
    """Write `STRATIFIED_SUBGROUP_FILENAME`, the subgroup ratios of the stratified baselines.

    The subgroup figures show the surrogate methods only. This table records how the two
    stratified baselines compare with uniform sampling on the same groups, under the same
    label rule and bootstrap as `write_subgroup_outputs`. Each reporting group is estimated
    from the run stratified by its own attribute (`suite.stratified_subgroup_curves`).
    Balanced stratified sampling labels every member of a small group well before the
    largest budget, after which its estimate is exact, so those budgets are left out of the
    ratio and counted in `n_budgets_fully_labeled` instead
    (`statistics.subgroup_ratio_summary` with `exclude_fully_labeled`). The Holm adjustment
    is within each method, like that of a subgroup figure.
    """
    summaries = [
        statistics.subgroup_ratio_summary(
            curves,
            method,
            n_boot=n_boot,
            seed=seed,
            tiers=(statistics.NO_SURROGATE_TIER,),
            exclude_fully_labeled=True,
        ).assign(method=method)
        for method in statistics.SURROGATE_FREE_METHODS
    ]
    summary = pd.concat(summaries, ignore_index=True)
    leading = ["disease", "method"]
    summary = summary[[*leading, *[c for c in summary.columns if c not in leading]]]
    path = analysis_dir / STRATIFIED_SUBGROUP_FILENAME
    summary.to_csv(path, index=False)
    return [path]


def write_subgroup_rmse(
    analysis_dir: Path, curves: pd.DataFrame, stratified: pd.DataFrame
) -> list[Path]:
    """Write `subgroup_rmse`, the absolute error of every reporting group, as CSV and figure.

    `curves` are the subgroup curves of the surrogate methods and uniform sampling, and
    `stratified` those of the stratified baselines (`stratified_curves`). The CSV has every
    setting and method, and the figure a selection (`figures.subgroup_rmse_plot`).
    """
    # Uniform sampling is in both, so it is taken from `curves` only.
    stratified = stratified[stratified["method"] != statistics.BASELINE]
    rmse = pd.concat(
        [statistics.subgroup_rmse(curves), statistics.subgroup_rmse(stratified)],
        ignore_index=True,
    )
    path = analysis_dir / "subgroup_rmse.csv"
    rmse.to_csv(path, index=False)
    return [
        path,
        *figures.save_figure(figures.subgroup_rmse_plot(rmse), analysis_dir, "subgroup_rmse"),
    ]


def write_oracle_correlations(analysis_dir: Path, quality: pd.DataFrame) -> list[Path]:
    """Write `ORACLE_CORRELATION_FILENAME` from the surrogate-quality table.

    The table says how closely each surrogate diagnostic tracks the measured MSE ratio
    across the oracle settings (`statistics.oracle_diagnostic_correlations`). Nothing is
    written when the suite has too few oracle settings for a correlation.
    """
    correlations = statistics.oracle_diagnostic_correlations(quality)
    if correlations.empty:
        return []
    path = analysis_dir / ORACLE_CORRELATION_FILENAME
    correlations.to_csv(path, index=False)
    return [path]


def write_predicted_variance_ratio_accuracy(
    analysis_dir: Path, quality: pd.DataFrame
) -> list[Path]:
    """Write `PREDICTION_ACCURACY_FILENAME` from the surrogate-quality table.

    The table compares the measured MSE ratio of Kossen and of PPAT with the method's
    predicted variance ratio in every oracle and real setting
    (`statistics.predicted_variance_ratio_accuracy`). Nothing is written when the runs did
    not record the diagnostic of either method.
    """
    accuracy = statistics.predicted_variance_ratio_accuracy(quality)
    if accuracy.empty:
        return []
    path = analysis_dir / PREDICTION_ACCURACY_FILENAME
    accuracy.to_csv(path, index=False)
    return [path]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "suite_dir",
        type=Path,
        help="Results directory of one experiment suite, or of a multi-seed set of suites",
    )
    parser.add_argument(
        "--report-dir",
        type=Path,
        nargs="?",
        const=REPORT_FIGURES_DIR,
        default=None,
        help=(
            "Also copy LaTeX tables and PDF figures into this figures directory "
            f"(default when given without a value: {REPORT_FIGURES_DIR})"
        ),
    )
    parser.add_argument(
        "--fairvision-root",
        type=Path,
        default=FAIRVISION_ROOT,
        help=(
            "Directory holding <disease>/metadata.csv, read for the expected group counts "
            f"of the subgroup figures (default {FAIRVISION_ROOT})"
        ),
    )
    parser.add_argument(
        "--n-boot",
        type=int,
        default=statistics.N_BOOT,
        help=f"Bootstrap resamples (default {statistics.N_BOOT}), lower only for smoke runs",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=statistics.BOOTSTRAP_SEED,
        help=f"Bootstrap seed (default {statistics.BOOTSTRAP_SEED})",
    )
    args = parser.parse_args(argv)
    # A multi-seed set holds a seeds.json and gets the combined analysis over its seeds.
    write = write_seed_set_outputs if seed_set.is_seed_set(args.suite_dir) else write_outputs
    try:
        write(args.suite_dir, args.n_boot, args.seed, args.report_dir, args.fairvision_root)
    except SuiteError as error:
        raise SystemExit(f"error: {error}") from error


if __name__ == "__main__":
    main()
