"""Tables of the thesis analysis as LaTeX tabulars and full-precision CSV files."""

from pathlib import Path

import numpy as np
import pandas as pd

from active_testing_benchmark.reporting.labels import DISEASE_LABELS, METHOD_LABELS, TIER_LABELS
from active_testing_benchmark.reporting.statistics import (
    ALL_GROUPS,
    ALL_METHODS,
    ALPHA,
    BASELINE,
    NO_SURROGATE_TIER,
    SURROGATE_FREE_METHODS,
    SURROGATE_METHODS,
    is_left_out,
    significance_direction,
    with_predicted_variance_ratios,
)
from active_testing_benchmark.reporting.suite import SURROGATE_TIERS

TABLE_METHODS = SURROGATE_FREE_METHODS + SURROGATE_METHODS


def _ratio_text(row: pd.Series) -> str:
    return f"{row['geo_mean_ratio']:.2f} [{row['lo']:.2f}, {row['hi']:.2f}]"


def table_cells(summary: pd.DataFrame, alpha: float = ALPHA) -> pd.DataFrame:
    """One row per table cell, with each surrogate-free row repeated for every tier.

    Adds the columns `text` (ratio and interval) and `direction` ('better', 'worse' or '').
    """
    cells = summary.assign(
        text=summary.apply(_ratio_text, axis=1),
        direction=significance_direction(summary, alpha),
    )
    surrogate_free = cells[cells["surrogate_tier"] == NO_SURROGATE_TIER]
    repeated = [surrogate_free.assign(surrogate_tier=tier) for tier in TIER_LABELS]
    return pd.concat([cells[cells["surrogate_tier"] != NO_SURROGATE_TIER], *repeated])


def _latex_cell(row: pd.Series) -> str:
    if row["direction"] == "better":
        return rf"\textbf{{{row['text']}}}"
    return row["text"] + (r"$^{\boldsymbol{\dagger}}$" if row["direction"] == "worse" else "")


# Surrogate tiers in column order.
TIERS = tuple(TIER_LABELS)


def _table_header(diseases: list[str], label_columns: tuple[str, ...]) -> list[str]:
    """The opening lines of a ratio tabular, up to the row of tier names.

    The `label_columns` (for example "Method") come first, then one column per disease and
    surrogate tier, with each disease name spanning its tier columns.
    """
    n_labels, n_tiers = len(label_columns), len(TIERS)
    spans = [rf"\multicolumn{{{n_tiers}}}{{c}}{{{DISEASE_LABELS[d]}}}" for d in diseases]
    rules = [
        rf"\cmidrule(lr){{{n_labels + 1 + i * n_tiers}-{n_labels + (i + 1) * n_tiers}}}"
        for i in range(len(diseases))
    ]
    return [
        rf"\begin{{tabular}}{{{'l' * n_labels}{'c' * n_tiers * len(diseases)}}}",
        r"\toprule",
        " &" * n_labels + " " + " & ".join(spans) + r" \\",
        " ".join(rules),
        " & ".join(label_columns)
        + " & "
        + " & ".join([TIER_LABELS[tier] for tier in TIERS] * len(diseases))
        + r" \\",
    ]


def _row_entries(cells: pd.DataFrame, row_key: tuple[str, ...], diseases: list[str]) -> list[str]:
    """The LaTeX cells of one table row, one per disease and surrogate tier.

    `cells` is `table_cells` indexed by the row's key columns (starting with the method),
    then disease and surrogate tier, and `row_key` selects the row. Surrogate-free methods
    span both tier columns of a disease with one centred value, because they use no surrogate.
    """

    def cell(disease: str, tier: str) -> str:
        return _latex_cell(cells.loc[(*row_key, disease, tier)])

    if row_key[0] in SURROGATE_FREE_METHODS:
        return [rf"\multicolumn{{{len(TIERS)}}}{{c}}{{{cell(d, TIERS[0])}}}" for d in diseases]
    return [cell(d, tier) for d in diseases for tier in TIERS]


def ratio_table_latex(summary: pd.DataFrame, alpha: float = ALPHA) -> str:
    """Methods by (disease, surrogate tier) as a booktabs tabular.

    Surrogate-free methods span both tier columns of a disease, because they use no surrogate.
    """
    cells = table_cells(summary, alpha).set_index(["method", "disease", "surrogate_tier"])
    diseases = [disease for disease in DISEASE_LABELS if disease in set(summary["disease"])]

    lines = [*_table_header(diseases, ("Method",)), r"\midrule"]
    for method in TABLE_METHODS:
        if method == SURROGATE_METHODS[0]:
            lines.append(r"\midrule")
        entries = _row_entries(cells, (method,), diseases)
        lines.append(METHOD_LABELS[method] + " & " + " & ".join(entries) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


def ratio_table_csv(summary: pd.DataFrame, alpha: float = ALPHA) -> pd.DataFrame:
    """The summary behind the ratio table at full precision, one row per comparison.

    Surrogate-free methods appear once, with surrogate tier 'none'.
    """
    return summary.assign(direction=significance_direction(summary, alpha))


def band_ratio_table_latex(band_summary: pd.DataFrame, alpha: float = ALPHA) -> str:
    """(Method, budget band) by (disease, surrogate tier) as a booktabs tabular.

    `band_summary` is the output of `statistics.band_ratio_summary`. Cells and marks are as
    in `ratio_table_latex`, and the method name is printed on its first band only. A band
    without budgets in the suite has no row.
    """
    cells = table_cells(band_summary, alpha).set_index(
        ["method", "band", "disease", "surrogate_tier"]
    )
    diseases = [disease for disease in DISEASE_LABELS if disease in set(band_summary["disease"])]
    present_bands = set(band_summary["band"])
    bands = [band for band in band_summary["band"].cat.categories if band in present_bands]

    lines = _table_header(diseases, ("Method", "Budget"))
    for method in TABLE_METHODS:
        lines.append(r"\midrule")
        for band in bands:
            entries = _row_entries(cells, (method, band), diseases)
            name = METHOD_LABELS[method] if band == bands[0] else ""
            budget = band.replace("%", r"\%").replace("-", "--")
            lines.append(f"{name} & {budget} & " + " & ".join(entries) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


# The label savings table: PPAT with the deep ensemble, the setting whose MSE ratio is
# significantly below one in both diseases. The budgets are shares of the pool, like the
# budget bands and the label allocation (ADR 0001 and 0002), so that they carry over between
# protocols: 100, 200, 300 and 500 labels of the final pool of 1,000, and 50, 100, 150 and 250
# labels of the development pool of 500.
LABEL_SAVINGS_METHOD = "PredictionPoweredActiveTesting"
LABEL_SAVINGS_TIER = "expensive"
LABEL_SAVINGS_SHARES = (0.1, 0.2, 0.3, 0.5)


def _number_text(value: float, decimals: int) -> str:
    """A rounded number with a LaTeX minus sign, and without the sign when it rounds to zero."""
    return f"{value:z.{decimals}f}".replace("-", "$-$")


def _savings_text(row: pd.Series, column: str, scale: float, decimals: int) -> str:
    """The savings in `column` with their pointwise 95% interval, multiplied by `scale`."""
    value, lo, hi = (
        _number_text(scale * row[f"{column}{suffix}"], decimals) for suffix in ("", "_lo", "_hi")
    )
    return f"{value} [{lo}, {hi}]"


def label_savings_table_latex(
    savings: pd.DataFrame,
    method: str = LABEL_SAVINGS_METHOD,
    surrogate_tier: str = LABEL_SAVINGS_TIER,
    shares: tuple[float, ...] = LABEL_SAVINGS_SHARES,
) -> str:
    """Labels saved against uniform sampling by one method: budgets by disease.

    `savings` is the output of `statistics.label_savings`. Each disease has the number of
    labels saved and the percentage of uniform sampling's labels that this is. The percentage
    keeps one decimal, so that an interval that just covers zero does not appear to end there.

    The brackets hold the pointwise 95% intervals, because a reader takes each cell on its
    own. The label savings figures (`figures.label_savings_plot`) show the same savings with
    simultaneous bands, because a curve is read over all its budgets at once. The bands are
    wider, so a cell's interval can exclude zero where the band in the figure covers it.

    The rows are the `shares` of the pool, shown as numbers of labels. A share at which the
    suite has no budget is left out, and a disease without a row's number of labels (when the
    pool sizes differ) has a dash there. Fails when no share has a budget.
    """
    n_labels_at_shares = [(share * savings["pool_size"]).round() for share in shares]
    at_share = pd.concat(
        [savings["n_labels"] == n_labels for n_labels in n_labels_at_shares], axis=1
    ).any(axis=1)
    shown = savings[
        at_share & (savings["method"] == method) & (savings["surrogate_tier"] == surrogate_tier)
    ]
    if shown.empty:
        raise ValueError(
            f"No {surrogate_tier} tier rows of {method} at "
            f"{', '.join(f'{share:.0%}' for share in shares)} of the pool for the label "
            "savings table."
        )
    diseases = [disease for disease in DISEASE_LABELS if disease in set(shown["disease"])]
    rows = {(row["disease"], row["n_labels"]): row for _, row in shown.iterrows()}
    spans = [rf"\multicolumn{{2}}{{c}}{{{DISEASE_LABELS[disease]}}}" for disease in diseases]
    rules = [rf"\cmidrule(lr){{{2 + 2 * i}-{3 + 2 * i}}}" for i in range(len(diseases))]
    lines = [
        rf"\begin{{tabular}}{{r{'cc' * len(diseases)}}}",
        r"\toprule",
        " & " + " & ".join(spans) + r" \\",
        " ".join(rules),
        "Labels & " + " & ".join([r"Labels saved & Saved (\%)"] * len(diseases)) + r" \\",
        r"\midrule",
    ]
    for n_labels in sorted(set(shown["n_labels"])):
        entries = []
        for disease in diseases:
            row = rows.get((disease, n_labels))
            if row is None:
                entries += ["--", "--"]
                continue
            entries.append(_savings_text(row, "labels_saved", scale=1, decimals=0))
            entries.append(_savings_text(row, "share_saved", scale=100, decimals=1))
        lines.append(f"{n_labels} & " + " & ".join(entries) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


def subgroup_ratio_table_latex(
    summary: pd.DataFrame, counts: pd.DataFrame, alpha: float = ALPHA
) -> str:
    """Reporting groups by (disease, surrogate tier) for one method, as a booktabs tabular.

    `summary` is the output of `statistics.subgroup_ratio_summary`. Cells and marks are as in
    `ratio_table_latex`. `counts` are the expected pool counts of
    `pool_counts.suite_pool_counts`, shown as whole images (N) and positives (Pos.) in front
    of the ratios of each disease. The groups are listed by attribute, in the order of
    `summary`, and the geometric mean over the groups comes last. The overall risk is left
    out, since the ratio table reports it over every budget. A group that the label rule
    leaves out at every budget has a dash.
    """
    cells = table_cells(summary, alpha)
    cells["text"] = cells["text"].mask(is_left_out(cells), "--")
    cells = cells.set_index(["group", "disease", "surrogate_tier"])
    diseases = [disease for disease in DISEASE_LABELS if disease in set(summary["disease"])]
    groups = summary.loc[summary["attribute"] != "", ["attribute", "group"]].drop_duplicates()

    count_of = counts.set_index(["group", "disease"])

    def entries_of(group: str) -> list[str]:
        """The counts and then the ratios of one row, disease by disease."""
        entries = []
        for disease in diseases:
            if group == ALL_GROUPS:
                entries += ["", ""]
            else:
                entries += [
                    f"{count_of.loc[(group, disease), field]:.0f}" for field in ("n", "pos")
                ]
            entries += _row_entries(cells, (group,), [disease])
        return entries

    width = 2 + len(TIERS)
    spans = [rf"\multicolumn{{{width}}}{{c}}{{{DISEASE_LABELS[d]}}}" for d in diseases]
    rules = [
        rf"\cmidrule(lr){{{3 + i * width}-{2 + (i + 1) * width}}}" for i in range(len(diseases))
    ]
    tier_names = [TIER_LABELS[tier] for tier in TIERS]
    lines = [
        rf"\begin{{tabular}}{{ll{('rr' + 'c' * len(TIERS)) * len(diseases)}}}",
        r"\toprule",
        " & & " + " & ".join(spans) + r" \\",
        " ".join(rules),
        "Attribute & Group & " + " & ".join(["N", "Pos.", *tier_names] * len(diseases)) + r" \\",
    ]
    for attribute, in_attribute in groups.groupby("attribute", sort=False):
        lines.append(r"\midrule")
        for i, group in enumerate(in_attribute["group"]):
            name = attribute.capitalize() if i == 0 else ""
            entries = entries_of(group)
            lines.append(f"{name} & {_group_value(group)} & " + " & ".join(entries) + r" \\")
    entries = entries_of(ALL_GROUPS)
    lines += [
        r"\midrule",
        r"\multicolumn{2}{l}{Across groups} & " + " & ".join(entries) + r" \\",
        r"\bottomrule",
        r"\end{tabular}",
    ]
    return "\n".join(lines) + "\n"


# Method names of the allocation table, which also shows uniform sampling.
ALLOCATION_METHOD_LABELS = {BASELINE: "Uniform", **METHOD_LABELS}


def _group_value(group: str) -> str:
    """'White' for the reporting group 'race=white'."""
    return group.split("=", 1)[1].capitalize()


def allocation_table_latex(allocation: pd.DataFrame) -> str:
    """Mean labels per method (rows) and per disease and reporting group (columns).

    `allocation` is the output of `statistics.label_allocation`. Each disease spans the
    columns of its groups, in the order of `allocation` (by pool size), and every count is
    shown with one decimal, since it is a mean over the repetitions.
    """
    diseases = [disease for disease in DISEASE_LABELS if disease in set(allocation["disease"])]
    groups = {
        disease: list(allocation.loc[allocation["disease"] == disease, "group"].unique())
        for disease in diseases
    }
    cells = allocation.set_index(["method", "disease", "group"])["mean_labels"]
    spans, rules, column = [], [], 2
    for disease in diseases:
        width = len(groups[disease])
        spans.append(rf"\multicolumn{{{width}}}{{c}}{{{DISEASE_LABELS[disease]}}}")
        rules.append(rf"\cmidrule(lr){{{column}-{column + width - 1}}}")
        column += width
    group_names = [_group_value(group) for disease in diseases for group in groups[disease]]
    lines = [
        rf"\begin{{tabular}}{{l{'c' * len(group_names)}}}",
        r"\toprule",
        " & " + " & ".join(spans) + r" \\",
        " ".join(rules),
        "Method & " + " & ".join(group_names) + r" \\",
        r"\midrule",
    ]
    present = set(allocation["method"])
    for method in [method for method in ALL_METHODS if method in present]:
        entries = [
            f"{cells[(method, disease, group)]:.1f}"
            for disease in diseases
            for group in groups[disease]
        ]
        lines.append(ALLOCATION_METHOD_LABELS[method] + " & " + " & ".join(entries) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


# The surrogate diagnostics of Appendix C.4 in row order, with their row names. They are
# measured on the tuning split before any evaluation label is spent
# (`active_testing.diagnostics.surrogate_diagnostics`). Every variance diagnostic is shown as a
# predicted variance ratio, the inverse of the variance gain the benchmark records.
DIAGNOSTIC_LABELS = {
    "kossen_score_spearman": "Spearman correlation of expected and true loss",
    "kossen_error_auc": "AUC of expected loss for misclassified images",
    "kossen_predicted_variance_ratio": "Predicted variance ratio, Kossen",
    "ase_relative_bias": "ASE relative bias",
    "ppat_predicted_variance_ratio": "Predicted variance ratio, PPAT",
    "ppat_proxy_correlation": "Pearson correlation of proxy and true loss",
    "target_predicted_variance_ratio": "Predicted variance ratio, model under test as surrogate",
    "confidence_oracle_predicted_variance_ratio": (
        "Predicted variance ratio, best confidence-only proposal"
    ),
    "oracle_predicted_variance_ratio": "Predicted variance ratio, optimal proposal",
}


# The reference proposals. They do not depend on the surrogate, so each has one value per disease.
REFERENCE_DIAGNOSTICS = (
    "target_predicted_variance_ratio",
    "confidence_oracle_predicted_variance_ratio",
    "oracle_predicted_variance_ratio",
)


def diagnostics_table_csv(diagnostics: pd.DataFrame) -> pd.DataFrame:
    """The diagnostics of `DIAGNOSTIC_LABELS` for every real surrogate setting, at full precision.

    `diagnostics` is `suite.surrogate_diagnostics`, with the variance gains as the benchmark
    records them. They are turned into predicted variance ratios here. Oracle surrogates
    belong to no surrogate tier and are left out. Returns one row per disease, surrogate tier
    and diagnostic with the columns `disease`, `surrogate_tier`, `diagnostic` and `value`
    (missing when a run did not record the diagnostic).
    """
    ratios = with_predicted_variance_ratios(diagnostics)
    tiers = [
        SURROGATE_TIERS.get((surrogate, proxy))
        for surrogate, proxy in zip(ratios["surrogate_kind"], ratios["proxy_kind"])
    ]
    real = ratios.assign(surrogate_tier=tiers).dropna(subset=["surrogate_tier"])
    real = real.reindex(columns=["disease", "surrogate_tier", *DIAGNOSTIC_LABELS])
    long = real.melt(
        id_vars=["disease", "surrogate_tier"], var_name="diagnostic", value_name="value"
    )
    return long[["disease", "surrogate_tier", "diagnostic", "value"]]


def _diagnostic_text(diagnostic: str, value: float) -> str:
    """A diagnostic as a LaTeX cell: a signed percentage for the ASE bias, else a number.

    Values below 0.1 keep two significant figures, so a perfect oracle's small predicted
    variance ratio is not rounded to zero. A missing value is a dash.
    """
    if pd.isna(value):
        return "--"
    if diagnostic == "ase_relative_bias":
        text = f"{value:+.0%}".replace("%", r"\%")
    elif abs(value) < 0.1 and value != 0:
        text = f"{value:.2g}"
    else:
        text = f"{value:.2f}"
    return text.replace("-", "$-$")


def diagnostics_table_latex(frame: pd.DataFrame) -> str:
    """Diagnostics (rows) by disease and surrogate tier (columns) as a booktabs tabular.

    `frame` is the output of `diagnostics_table_csv`. The columns are those of the ratio
    table. A reference proposal (`REFERENCE_DIAGNOSTICS`) has one value that spans both tier
    columns of a disease.
    """
    diseases = [disease for disease in DISEASE_LABELS if disease in set(frame["disease"])]
    values = frame.set_index(["diagnostic", "disease", "surrogate_tier"])["value"]
    lines = [*_table_header(diseases, ("Diagnostic",)), r"\midrule"]
    for diagnostic, label in DIAGNOSTIC_LABELS.items():
        if diagnostic == REFERENCE_DIAGNOSTICS[0]:
            lines.append(r"\midrule")
        if diagnostic in REFERENCE_DIAGNOSTICS:
            entries = []
            for disease in diseases:
                first, *others = [
                    values.get((diagnostic, disease, tier), np.nan) for tier in TIERS
                ]
                if not np.allclose(first, others, equal_nan=True):
                    raise ValueError(f"{diagnostic} differs between the surrogates of {disease}.")
                text = _diagnostic_text(diagnostic, first)
                entries.append(rf"\multicolumn{{{len(TIERS)}}}{{c}}{{{text}}}")
            lines.append(label + " & " + " & ".join(entries) + r" \\")
            continue
        entries = [
            _diagnostic_text(diagnostic, values.get((diagnostic, disease, tier)))
            for disease in diseases
            for tier in TIERS
        ]
        lines.append(label + " & " + " & ".join(entries) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


# Columns of the per-seed ratio table: the surrogate methods of each tier, by short name.
PER_SEED_METHODS = SURROGATE_METHODS


def per_seed_ratio_table_latex(
    per_seed: pd.DataFrame, pooled: pd.DataFrame, alpha: float = ALPHA
) -> str:
    """Model seeds (rows) by disease, surrogate tier and surrogate method as a tabular.

    `per_seed` is `seed_set.per_seed_ratio_summary` and `pooled` the combined
    `statistics.geo_mean_ratio_summary` of the same set. Each cell is the geometric-mean MSE
    ratio of one model seed, without its interval, which is in the CSV. As in the ratio
    table, a ratio significantly below one after the Holm adjustment at `alpha` is bold and
    one significantly above one is marked with a dagger. A seed's ratios are adjusted within
    that seed. The seeds are numbered in the order of the set. The last row repeats the
    pooled ratio of the ratio table, with the marks of that table.
    """
    diseases = [disease for disease in DISEASE_LABELS if disease in set(per_seed["disease"])]
    columns = [
        (d, tier, method) for d in diseases for tier in TIERS for method in PER_SEED_METHODS
    ]
    keys = ["disease", "surrogate_tier", "method"]

    def entries(summary: pd.DataFrame) -> list[str]:
        """The cells of one table row, from a summary with a `direction` column."""
        rows = {tuple(row[keys]): row for _, row in summary.iterrows()}
        cells = []
        for column in columns:
            if column not in rows:
                cells.append("--")
                continue
            cells.append(_latex_cell(rows[column]))
        return cells

    per_seed = per_seed.assign(
        text=per_seed["geo_mean_ratio"].map("{:.2f}".format),
        direction=significance_direction(per_seed, alpha),
    )
    pooled = pooled.assign(
        text=pooled["geo_mean_ratio"].map("{:.2f}".format),
        direction=significance_direction(pooled, alpha),
    )

    n_methods, n_tiers = len(PER_SEED_METHODS), len(TIERS)
    disease_spans = [
        rf"\multicolumn{{{n_methods * n_tiers}}}{{c}}{{{DISEASE_LABELS[d]}}}" for d in diseases
    ]
    tier_spans = [
        rf"\multicolumn{{{n_methods}}}{{c}}{{{TIER_LABELS[tier]}}}"
        for _ in diseases
        for tier in TIERS
    ]
    tier_rules = [
        rf"\cmidrule(lr){{{2 + i * n_methods}-{1 + (i + 1) * n_methods}}}"
        for i in range(len(diseases) * n_tiers)
    ]
    lines = [
        rf"\begin{{tabular}}{{l{'c' * len(columns)}}}",
        r"\toprule",
        " & " + " & ".join(disease_spans) + r" \\",
        " & " + " & ".join(tier_spans) + r" \\",
        " ".join(tier_rules),
        "Model & " + " & ".join(METHOD_LABELS[method] for _, _, method in columns) + r" \\",
        r"\midrule",
    ]
    for number, (_, in_seed) in enumerate(per_seed.groupby("model_seed", sort=False), start=1):
        lines.append(f"{number} & " + " & ".join(entries(in_seed)) + r" \\")
    lines += [
        r"\midrule",
        "Pooled & " + " & ".join(entries(pooled)) + r" \\",
        r"\bottomrule",
        r"\end{tabular}",
    ]
    return "\n".join(lines) + "\n"


def model_table_latex(models: pd.DataFrame) -> str:
    """Model seeds (rows) by disease: selected epoch, risk and AUC of the model under test.

    `models` is `seed_set.model_table`. The risk is the cross-entropy loss on the evaluation
    source, which is the quantity the benchmark estimates. The seeds are numbered in the
    order of the set, as in `per_seed_ratio_table_latex`.
    """
    diseases = [disease for disease in DISEASE_LABELS if disease in set(models["disease"])]
    spans = [rf"\multicolumn{{3}}{{c}}{{{DISEASE_LABELS[d]}}}" for d in diseases]
    rules = [rf"\cmidrule(lr){{{2 + 3 * i}-{4 + 3 * i}}}" for i in range(len(diseases))]
    lines = [
        rf"\begin{{tabular}}{{l{'ccc' * len(diseases)}}}",
        r"\toprule",
        " & " + " & ".join(spans) + r" \\",
        " ".join(rules),
        "Model & " + " & ".join(["Epoch", "Risk", "AUC"] * len(diseases)) + r" \\",
        r"\midrule",
    ]
    for number, (_, in_seed) in enumerate(models.groupby("model_seed", sort=False), start=1):
        by_disease = in_seed.set_index("disease")
        cells = []
        for disease in diseases:
            row = by_disease.loc[disease]
            cells += [f"{int(row['selected_epoch'])}", f"{row['loss']:.3f}", f"{row['auc']:.3f}"]
        lines.append(f"{number} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


def write_table(directory: Path, name: str, latex: str, frame: pd.DataFrame) -> list[Path]:
    """Write `<name>.tex` and `<name>.csv` into `directory` and return their paths."""
    directory.mkdir(parents=True, exist_ok=True)
    latex_path, csv_path = directory / f"{name}.tex", directory / f"{name}.csv"
    latex_path.write_text(latex)
    frame.to_csv(csv_path, index=False)
    return [latex_path, csv_path]
