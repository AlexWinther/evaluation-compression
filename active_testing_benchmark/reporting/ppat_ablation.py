"""Where PPAT's advantage over Kossen comes from: the ablation without the proxy correction.

`experiments.ppat_ablation` runs PPAT with `lambda_value = ABLATION_LAMBDA` on the pools of
the expensive surrogate tier and saves `ppat_ablation_<disease>.csv` next to each suite's runs.
This module compares that variant with Kossen, full PPAT and uniform sampling, with the
statistics of the report: every ratio is the geometric mean of the MSE ratio over the budgets,
and every interval comes from the bootstrap of `statistics.bootstrap_log_mse` (over model seeds
and repetitions for a multi-seed set). All comparisons of a disease share one set of bootstrap
draws, so the ratios of two methods are paired.

The ablation was chosen after the test results were known, so its intervals are exploratory
and not part of the Holm correction. Kossen against the variant isolates the change of score.
Full PPAT against the variant gives what the correction adds to the score and the estimate
together, and cannot separate the two.

The bootstrap draws equal those of `statistics.geo_mean_ratio_summary` for the expensive tier,
so the ratios of Kossen and full PPAT against uniform sampling must reproduce the report's
ratio and band tables. `write_ppat_ablation` checks this before it writes anything.
"""

from pathlib import Path

from matplotlib.figure import Figure
import numpy as np
import pandas as pd
import seaborn as sns

from active_testing_benchmark.reporting import figures, statistics, tables
from active_testing_benchmark.reporting.labels import DISEASE_LABELS
from active_testing_benchmark.reporting.statistics import BASELINE, MODEL_SEED

# The lambda of the ablation: no proxy correction in the score or the estimate.
ABLATION_LAMBDA = 0.0
# The method name of the ablation in the squared errors.
ABLATION_METHOD = "PPATLambda0"
# The surrogate tier of the ablation: the deep ensemble as surrogate and proxy.
ABLATION_TIER = "expensive"
KOSSEN = "KossenActiveTesting"
PPAT = "PredictionPoweredActiveTesting"
# Label, numerator and denominator of every comparison, in table order. The first three
# compare with uniform sampling and the last `N_PAIRED` compare two active methods.
COMPARISONS = (
    ("Kossen / uniform", KOSSEN, BASELINE),
    ("PPAT, lambda = 0 / uniform", ABLATION_METHOD, BASELINE),
    ("Full PPAT / uniform", PPAT, BASELINE),
    ("lambda = 0 / Kossen", ABLATION_METHOD, KOSSEN),
    ("Full PPAT / lambda = 0", PPAT, ABLATION_METHOD),
    ("Full PPAT / Kossen", PPAT, KOSSEN),
)
N_PAIRED = 3
# The comparisons with uniform sampling that the report's own tables hold.
REPORTED_COMPARISONS = {"Kossen / uniform": KOSSEN, "Full PPAT / uniform": PPAT}
# The band of the ratio over every budget, next to the budget bands of the report.
ALL_BUDGETS = "all"
BANDS = {ALL_BUDGETS: (0.0, 1.0), **statistics.BUDGET_BANDS}
# The comparison names of the table and figure.
COMPARISON_LABELS = {
    "Kossen / uniform": "Kossen vs. uniform",
    "PPAT, lambda = 0 / uniform": r"PPAT, $\lambda = 0$ vs. uniform",
    "Full PPAT / uniform": "Full PPAT vs. uniform",
    "lambda = 0 / Kossen": r"$\lambda = 0$ vs. Kossen",
    "Full PPAT / lambda = 0": r"Full PPAT vs. $\lambda = 0$",
    "Full PPAT / Kossen": "Full PPAT vs. Kossen",
}
TABLE_NAME = "ppat_ablation_table"
PER_SEED_FILENAME = "ppat_ablation_per_seed.csv"
FIGURE_NAME = "ppat_ablation_intervals"
# How close a reproduced ratio must be to the report's, relative to its size.
REPRODUCTION_TOLERANCE = 1e-9


def ppat_ablation_path(suite_dir: Path, disease: str) -> Path:
    """Where the ablation of `disease` lives in the experiment suite `suite_dir`."""
    return Path(suite_dir) / f"ppat_ablation_{disease}.csv"


def ablation_hint(directory: Path) -> str:
    """The sentence that tells how to write the ablation files of a multi-seed set."""
    return f"The ablation files are written by `just ppat-ablation {directory}`."


def ablation_errors(curves: pd.DataFrame, disease: str, model_seed: int) -> pd.DataFrame:
    """Squared errors of one ablation file, in the format of `suite.estimation_errors`.

    `curves` is the file read with `float_precision="round_trip"`. The budget is the labeled
    share of the pool, as in the run's curves. Fails on a missing risk, which only an
    incomplete file would have.
    """
    if curves["risk"].isna().any():
        raise ValueError(f"The ablation of seed {model_seed} {disease} has missing risks")
    return pd.DataFrame(
        {
            "disease": disease,
            "surrogate_tier": ABLATION_TIER,
            "repetition": curves["repetition"],
            "budget": curves["n_labels"] / curves["pool_size"],
            "method": ABLATION_METHOD,
            "squared_error": (curves["risk"] - curves["reference_risk"]) ** 2,
            MODEL_SEED: model_seed,
        }
    )


def read_ablation_errors(suite_dirs: dict[int, Path], disease: str) -> pd.DataFrame:
    """The squared errors of the ablation of `disease` for every model seed in `suite_dirs`."""
    return pd.concat(
        [
            ablation_errors(
                pd.read_csv(ppat_ablation_path(directory, disease), float_precision="round_trip"),
                disease,
                seed,
            )
            for seed, directory in suite_dirs.items()
        ],
        ignore_index=True,
    )


def ablation_summary(
    errors: pd.DataFrame,
    n_boot: int = statistics.N_BOOT,
    seed: int = statistics.BOOTSTRAP_SEED,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Every comparison of `COMPARISONS` per disease and band, and per model seed.

    `errors` holds the squared errors of uniform sampling, Kossen, full PPAT and the ablation
    in the expensive tier. As in `statistics.geo_mean_ratio_summary`, one generator seeded
    with `seed` visits the diseases in sorted order. Fails when a repetition lacks the
    ablation, since the draws would then differ from the report's.

    Returns the summary, one row per disease, comparison and band with `ratio`, `lo`, `hi`
    and `seeds_below_one` (the model seeds whose own ratio over the band is below one), and
    the ratio of every model seed over every budget.
    """
    rows, seed_rows = [], []
    rng = np.random.default_rng(seed)
    for disease, in_disease in errors.groupby("disease"):
        matrix = statistics.repetition_matrix(in_disease)
        without = statistics.repetition_matrix(in_disease[in_disease["method"] != ABLATION_METHOD])
        if len(matrix) != len(without):
            raise ValueError(
                f"The ablation of {disease} covers {len(matrix)} of {len(without)} repetitions"
            )
        estimate, replicates = statistics.bootstrap_log_mse(matrix, rng, n_boot)
        per_seed = np.log(matrix.groupby(level=MODEL_SEED).mean())
        budgets = matrix[BASELINE].columns.to_numpy().round(6)
        for label, method, reference in COMPARISONS:
            log_ratio = (estimate[method] - estimate[reference]).to_numpy()
            log_replicates = (replicates[method] - replicates[reference]).to_numpy()
            log_per_seed = per_seed[method] - per_seed[reference]
            for model_seed, value in log_per_seed.mean(axis=1).items():
                seed_rows.append((disease, label, model_seed, float(np.exp(value))))
            for band, (lower, upper) in BANDS.items():
                inside = (budgets > lower) & (budgets <= upper)
                lo, hi = statistics.percentile_interval(log_replicates[:, inside].mean(axis=1))
                seed_ratios = np.exp(log_per_seed.loc[:, inside].mean(axis=1))
                rows.append(
                    {
                        "disease": disease,
                        "comparison": label,
                        "band": band,
                        "ratio": float(np.exp(log_ratio[inside].mean())),
                        "lo": float(np.exp(lo)),
                        "hi": float(np.exp(hi)),
                        "seeds_below_one": int((seed_ratios < 1).sum()),
                    }
                )
    return pd.DataFrame(rows), pd.DataFrame(
        seed_rows, columns=["disease", "comparison", MODEL_SEED, "ratio"]
    )


def check_reproduces_report(
    summary: pd.DataFrame, ratio_summary: pd.DataFrame, band_summary: pd.DataFrame
) -> None:
    """Fail unless Kossen and full PPAT have the ratios and intervals of the report's tables.

    `ratio_summary` is `statistics.geo_mean_ratio_summary` and `band_summary`
    `statistics.band_ratio_summary`, on the same errors, number of draws and seed.
    """
    for label, method in REPORTED_COMPARISONS.items():
        for row in summary[summary["comparison"] == label].itertuples():
            table = ratio_summary if row.band == ALL_BUDGETS else band_summary
            match = table[
                (table["disease"] == row.disease)
                & (table["surrogate_tier"] == ABLATION_TIER)
                & (table["method"] == method)
            ]
            if row.band != ALL_BUDGETS:
                match = match[match["band"] == row.band]
            expected = match[["geo_mean_ratio", "lo", "hi"]].to_numpy()
            reproduced = [[row.ratio, row.lo, row.hi]]
            if expected.shape != (1, 3) or not np.allclose(
                expected, reproduced, rtol=REPRODUCTION_TOLERANCE
            ):
                raise ValueError(
                    f"The ablation does not reproduce the report's {label} ratio of "
                    f"{row.disease} in band {row.band}: {reproduced} against {expected}"
                )


def ablation_table_latex(summary: pd.DataFrame) -> str:
    """The comparisons by band, with a block per disease, as a booktabs tabular.

    Seeds is `seeds_below_one` over every budget. The comparisons with uniform sampling come
    first and the paired comparisons after a small gap.
    """
    bands = list(BANDS)
    headers = ["All budgets"] + [band.replace("%", r"\%").replace("-", "--") for band in bands[1:]]
    columns = 2 + len(bands)
    cells = summary.set_index(["disease", "comparison", "band"])
    lines = [
        rf"\begin{{tabular}}{{l{'c' * (columns - 1)}}}",
        r"\toprule",
        "Comparison & Seeds & " + " & ".join(headers) + r" \\",
    ]
    for disease in [disease for disease in DISEASE_LABELS if disease in set(summary["disease"])]:
        lines += [
            r"\midrule",
            rf"\multicolumn{{{columns}}}{{l}}{{\emph{{{DISEASE_LABELS[disease]}}}}} \\",
        ]
        for index, (label, _, _) in enumerate(COMPARISONS):
            if index == len(COMPARISONS) - N_PAIRED:
                lines.append(r"\addlinespace")
            entries = [str(cells.loc[(disease, label, ALL_BUDGETS), "seeds_below_one"])]
            for band in bands:
                cell = cells.loc[(disease, label, band)]
                entries.append(f"{cell['ratio']:.2f} [{cell['lo']:.2f}, {cell['hi']:.2f}]")
            lines.append(f"{COMPARISON_LABELS[label]} & " + " & ".join(entries) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


def ablation_interval_plot(summary: pd.DataFrame) -> Figure:
    """The comparisons over every budget in the style of `figures.ratio_interval_plot`.

    One panel per disease, one row per comparison with its 95% interval on a log axis, and a
    gap between the comparisons with uniform sampling and the paired ones.
    """
    shown = summary[summary["band"] == ALL_BUDGETS]
    labels = [label for label, _, _ in COMPARISONS]
    height = {
        label: -i - (0.6 if i >= len(labels) - N_PAIRED else 0) for i, label in enumerate(labels)
    }
    names = [COMPARISON_LABELS[label] for label in labels]
    diseases = figures.present_diseases(shown)
    with figures.figure_style():
        figure = Figure(figsize=(figures.FULL_WIDTH, 3.2))
        axes = figure.subplots(1, len(diseases), sharex=True, sharey=True, squeeze=False)[0]
        x_min, x_max = shown["lo"].min() / 1.04, shown["hi"].max() * 1.12
        for ax, disease in zip(axes, diseases):
            ax.axvspan(x_min, 1, color=figures.BETTER_REGION_COLOR, lw=0, zorder=0)
            ax.axvline(1, color="black", lw=0.8, zorder=1)
            for row in shown[shown["disease"] == disease].itertuples():
                y = height[row.comparison]
                ax.errorbar(
                    row.ratio, y, xerr=[[row.ratio - row.lo], [row.hi - row.ratio]], fmt="o",
                    color=figures.DISEASE_COLORS[disease], ms=6, lw=1.3, capsize=2.5, zorder=3,
                )  # fmt: skip
                # The ratios stand in a column at the right edge, clear of the line at one.
                ax.text(
                    0.99, y, f"{row.ratio:.2f}", transform=ax.get_yaxis_transform(),
                    ha="right", va="center", fontsize=8,
                )  # fmt: skip
            ax.set_xscale("log")
            ax.set_xlim(x_min, x_max)
            ticks = [tick for tick in (0.7, 0.8, 0.9, 1, 1.1, 1.2) if x_min <= tick <= x_max]
            ax.set_xticks(ticks, [f"{tick:g}" for tick in ticks])
            ax.minorticks_off()
            ax.set_yticks([height[label] for label in labels], names)
            ax.set_ylim(min(height.values()) - 0.6, 0.6)
            ax.set_title(DISEASE_LABELS[disease], loc="left")
            ax.set_xlabel("MSE ratio, first method over second\n(geometric mean over budgets)")
            ax.tick_params(length=2)
            sns.despine(ax=ax)
        figure.tight_layout()
    return figure


def write_ppat_ablation(
    analysis_dir: Path,
    errors: pd.DataFrame,
    suite_dirs: dict[int, Path],
    diseases: list[str],
    ratio_summary: pd.DataFrame,
    band_summary: pd.DataFrame,
    n_boot: int = statistics.N_BOOT,
    seed: int = statistics.BOOTSTRAP_SEED,
) -> list[Path]:
    """Write `ppat_ablation_table`, `ppat_ablation_per_seed.csv` and `ppat_ablation_intervals`.

    `errors` are the squared errors of every model seed (`seed_set.across_seeds` of
    `suite.estimation_errors`), `suite_dirs` maps each model seed to its suite directory, and
    `ratio_summary` and `band_summary` are the report's summaries of `errors`. A disease is
    left out, with a note, unless every seed has its ablation file. Without any disease
    nothing is written. Fails when Kossen and full PPAT do not reproduce the report's ratios
    (`check_reproduces_report`).
    """
    present = []
    for disease in diseases:
        missing = [
            directory
            for directory in suite_dirs.values()
            if not ppat_ablation_path(directory, disease).exists()
        ]
        if missing:
            print(
                f"No PPAT ablation of {disease} for {len(missing)} of the {len(suite_dirs)} "
                f"model seeds, for example in {missing[0]}, so the ablation leaves it out."
            )
            continue
        present.append(disease)
    if not present:
        print(
            "The PPAT ablation is skipped, since no disease has ablation files. "
            + ablation_hint(Path(analysis_dir).parent)
        )
        return []
    compared = errors[
        (errors["surrogate_tier"] == ABLATION_TIER)
        & errors["method"].isin([BASELINE, KOSSEN, PPAT])
        & errors["disease"].isin(present)
    ]
    ablation = pd.concat(
        [read_ablation_errors(suite_dirs, disease) for disease in present], ignore_index=True
    )
    summary, per_seed = ablation_summary(
        pd.concat([compared, ablation], ignore_index=True), n_boot, seed
    )
    check_reproduces_report(summary, ratio_summary, band_summary)
    written = tables.write_table(
        Path(analysis_dir), TABLE_NAME, ablation_table_latex(summary), summary
    )
    per_seed_path = Path(analysis_dir) / PER_SEED_FILENAME
    per_seed.to_csv(per_seed_path, index=False)
    written.append(per_seed_path)
    return written + figures.save_figure(
        ablation_interval_plot(summary), Path(analysis_dir), FIGURE_NAME
    )
