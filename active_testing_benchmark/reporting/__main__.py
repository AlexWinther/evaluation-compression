"""Write the tables and figures of an experiment suite to its analysis directory."""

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
    rank_tests,
    statistics,
    tables,
)
from active_testing_benchmark.reporting.suite import (
    ExperimentSuite,
    SuiteError,
    estimation_errors,
    label_allocation_curves,
    load_suite,
    subgroup_curves,
    surrogate_diagnostics,
    surrogate_quality_errors,
)

# Surrogate-based sampling methods of the subgroup analysis, by the name in their outputs.
SUBGROUP_METHODS = {"kossen": "KossenActiveTesting", "ppat": "PredictionPoweredActiveTesting"}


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
    written += write_ase_and_rank_tests(suite.analysis_dir, errors, n_boot, seed)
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
    written += write_subgroup_outputs(suite, counts, summary, n_boot, seed)
    written += write_appendix_tables(suite, diagnostics)
    written += loss_distribution.write_loss_distribution(suite)
    written += inspection_panel.write_inspection_panel(suite)
    written.append(outputs.write_provenance(suite.analysis_dir, provenance))
    print(f"Wrote {len(written)} outputs to {suite.analysis_dir}")

    if report_dir is not None:
        copied = outputs.copy_to_report_dir(written, report_dir)
        print(f"Copied {len(copied)} outputs to {report_dir}")
    return written


def write_appendix_tables(suite: ExperimentSuite, diagnostics: pd.DataFrame) -> list[Path]:
    """Write the label allocation table (Appendix C.3) and the diagnostics table (C.4).

    `diagnostics` is the table that `reporting.suite.surrogate_diagnostics` returns for
    `suite`, with the variance gains as the benchmark records them.
    """
    allocation = statistics.label_allocation(
        label_allocation_curves(suite, statistics.ALLOCATION_ATTRIBUTE)
    )
    written = tables.write_table(
        suite.analysis_dir,
        "allocation_table",
        tables.allocation_table_latex(allocation),
        allocation,
    )
    diagnostics_frame = tables.diagnostics_table_csv(diagnostics)
    written += tables.write_table(
        suite.analysis_dir,
        "diagnostics_table",
        tables.diagnostics_table_latex(diagnostics_frame),
        diagnostics_frame,
    )
    return written


def write_subgroup_outputs(
    suite: ExperimentSuite,
    counts: pd.DataFrame,
    overall_summary: pd.DataFrame,
    n_boot: int,
    seed: int,
) -> list[Path]:
    """Write `subgroup_ratio_summary_<method>.csv` and `subgroup_ratio_intervals_<method>`.

    `counts` are the expected pool counts of `pool_counts.suite_pool_counts`, shown in the
    figures next to each group. `overall_summary` is the overall analysis of
    `statistics.geo_mean_ratio_summary`, whose Holm-adjusted p-value of each method marks
    the overall risk row (`statistics.with_overall_significance`).
    """
    curves = subgroup_curves(suite, statistics.SUBGROUP_ATTRIBUTES)
    written = []
    for name, method in SUBGROUP_METHODS.items():
        summary = statistics.with_overall_significance(
            statistics.subgroup_ratio_summary(curves, method, n_boot=n_boot, seed=seed),
            overall_summary,
            method,
        )
        csv_path = suite.analysis_dir / f"subgroup_ratio_summary_{name}.csv"
        summary.to_csv(csv_path, index=False)
        written.append(csv_path)
        written += figures.save_figure(
            figures.subgroup_ratio_interval_plot(summary, counts),
            suite.analysis_dir,
            f"subgroup_ratio_intervals_{name}",
        )
    return written


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("suite_dir", type=Path, help="Experiment suite (results) directory")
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
    try:
        write_outputs(
            args.suite_dir, args.n_boot, args.seed, args.report_dir, args.fairvision_root
        )
    except SuiteError as error:
        raise SystemExit(f"error: {error}") from error


if __name__ == "__main__":
    main()
