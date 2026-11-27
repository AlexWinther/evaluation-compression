"""Where the outputs of the analysis go, and the provenance recorded alongside them."""

import json
from pathlib import Path
import shutil
from typing import Any

from active_testing_benchmark.reporting.suite import ExperimentSuite, SuiteError

PROVENANCE_FILENAME = "provenance.json"
# Subdirectory of the report's figures tree that receives each kind of output. CSV files,
# PNG figures (for the slides) and the provenance file stay in the analysis directory only.
REPORT_SUBDIRS = {".tex": "tables", ".pdf": "results"}


def check_report_dir(report_dir: Path) -> None:
    """Fail when the report's figures directory is missing, before anything is written."""
    if not report_dir.is_dir():
        raise SuiteError(
            f"Report directory {report_dir} does not exist: the report submodule is not "
            "checked out. Run `git submodule update --init report` or leave out --report-dir."
        )


def copy_to_report_dir(outputs: list[Path], report_dir: Path) -> list[Path]:
    """Copy every output with a suffix in `REPORT_SUBDIRS` into the report's figures tree."""
    copied = []
    for output in outputs:
        subdir = REPORT_SUBDIRS.get(output.suffix)
        if subdir is None:
            continue
        target = report_dir / subdir / output.name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(output, target)
        copied.append(target)
    return copied


def suite_provenance(suite: ExperimentSuite, n_boot: int, bootstrap_seed: int) -> dict[str, Any]:
    """How the suite was produced and analysed. Unknown values are None."""
    invocation = suite.invocation
    return {
        "suite_directory": str(suite.directory),
        "mode": suite.mode,
        "protocol": invocation.protocol if invocation is not None else None,
        "seed": invocation.seed if invocation is not None else None,
        "git_commit": invocation.git_commit if invocation is not None else None,
        "benchmark_runs": len(suite.runs),
        "diseases": suite.diseases,
        "bootstrap": {"n_boot": n_boot, "seed": bootstrap_seed},
    }


def write_provenance(directory: Path, provenance: dict[str, Any]) -> Path:
    """Write the provenance as JSON into `directory` and return its path."""
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / PROVENANCE_FILENAME
    path.write_text(json.dumps(provenance, indent=2) + "\n")
    return path


def _known(value: Any) -> str:
    return "unknown" if value is None else str(value)


def summary_lines(
    provenance: dict[str, Any], analysis_dir: Path, report_dir: Path | None
) -> list[str]:
    """The console summary: protocol, number of benchmark runs, mode and output locations."""
    lines = [
        f"Experiment suite {provenance['suite_directory']}",
        (
            f"  protocol {_known(provenance['protocol'])}, seed {_known(provenance['seed'])}, "
            f"git commit {_known(provenance['git_commit'])}"
        ),
        (
            f"  {provenance['benchmark_runs']} benchmark runs, {provenance['mode']} mode, "
            f"diseases {', '.join(provenance['diseases'])}"
        ),
        f"  outputs: {analysis_dir}",
    ]
    if report_dir is not None:
        lines.append(f"  report copies: {report_dir}")
    return lines
