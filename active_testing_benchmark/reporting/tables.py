"""Tables of the thesis analysis as LaTeX tabulars and full-precision CSV files."""

from pathlib import Path

import pandas as pd

from active_testing_benchmark.reporting.labels import DISEASE_LABELS, METHOD_LABELS, TIER_LABELS
from active_testing_benchmark.reporting.statistics import (
    ALPHA,
    NO_SURROGATE_TIER,
    SURROGATE_FREE_METHODS,
    SURROGATE_METHODS,
    significance_direction,
)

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
    return row["text"] + (r"$^{\dagger}$" if row["direction"] == "worse" else "")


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


def write_table(directory: Path, name: str, latex: str, frame: pd.DataFrame) -> list[Path]:
    """Write `<name>.tex` and `<name>.csv` into `directory` and return their paths."""
    directory.mkdir(parents=True, exist_ok=True)
    latex_path, csv_path = directory / f"{name}.tex", directory / f"{name}.csv"
    latex_path.write_text(latex)
    frame.to_csv(csv_path, index=False)
    return [latex_path, csv_path]
