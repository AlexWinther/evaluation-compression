"""Write and complete the `invocation.json` that describes one experiment suite."""

import argparse
import json
from pathlib import Path
import sys
from typing import Any

INVOCATION_FILENAME = "invocation.json"
# The `just` recipe that runs each protocol's suite, recorded in invocation.json.
RECIPE_BY_PROTOCOL = {
    "development": "thesis-experiments-dev",
    "final": "thesis-experiments-final",
}
PROTOCOLS = tuple(RECIPE_BY_PROTOCOL)


def _parse_setting(text: str) -> dict[str, Any]:
    """Parse one "surrogate_kind proxy_kind oracle_noise" setting (run for every disease)."""
    parts = text.split()
    if len(parts) != 3:
        raise argparse.ArgumentTypeError(
            f"setting must be 'surrogate_kind proxy_kind oracle_noise', got {text!r}"
        )
    surrogate_kind, proxy_kind, oracle_noise = parts
    # Stored as a float so it compares equal to the `oracle_noise` in each run's metadata.
    return {
        "surrogate_kind": surrogate_kind,
        "proxy_kind": proxy_kind,
        "oracle_noise": float(oracle_noise),
    }


def _parse_argument(text: str) -> tuple[str, str]:
    """Parse one NAME=VALUE recipe argument. Values stay strings, as the recipe received them."""
    name, separator, value = text.partition("=")
    if not separator or not name:
        raise argparse.ArgumentTypeError(f"argument must be NAME=VALUE, got {text!r}")
    return name, value


def _holds_files(directory: Path) -> bool:
    """Whether the directory exists and holds anything other than hidden files (.DS_Store)."""
    if not directory.exists():
        return False
    return any(not entry.name.startswith(".") for entry in directory.iterdir())


def start_suite(
    results_dir: Path,
    seed: int | None,
    git_commit: str,
    protocol: str,
    arguments: dict[str, str],
    extra_flags: list[str],
    diseases: list[str],
    settings: list[dict[str, Any]],
) -> Path:
    """Write `invocation.json` with `completed: false` into an empty results directory.

    One results directory holds exactly one experiment suite, so a directory that already
    holds files is refused. There is no resume option.
    """
    if _holds_files(results_dir):
        raise SystemExit(
            f"Results directory {results_dir} is not empty. One directory holds one experiment "
            "suite, so choose a new --results-dir."
        )
    # Every disease runs every setting, in the same order as the recipe's loops.
    expected_settings = [
        {"disease": disease, **setting} for disease in diseases for setting in settings
    ]
    invocation = {
        "recipe": RECIPE_BY_PROTOCOL[protocol],
        "seed": seed,
        "arguments": arguments,
        "extra_flags": extra_flags,
        "git_commit": git_commit,
        "protocol": protocol,
        "expected_settings": expected_settings,
        "completed": False,
    }
    results_dir.mkdir(parents=True, exist_ok=True)
    path = results_dir / INVOCATION_FILENAME
    path.write_text(json.dumps(invocation, indent=2) + "\n")
    return path


def complete_suite(results_dir: Path) -> Path:
    """Mark the suite in `results_dir` completed, after its last benchmark run succeeded."""
    path = results_dir / INVOCATION_FILENAME
    invocation = json.loads(path.read_text())
    invocation["completed"] = True
    path.write_text(json.dumps(invocation, indent=2) + "\n")
    return path


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)

    start = commands.add_parser("start", help="Write invocation.json before the first run")
    start.add_argument("--results-dir", type=Path, required=True)
    start.add_argument(
        "--seed", required=True, help="The suite's seed, or an empty string when unknown"
    )
    start.add_argument("--git-commit", required=True)
    start.add_argument("--protocol", choices=PROTOCOLS, required=True)
    start.add_argument(
        "--argument", type=_parse_argument, action="append", default=[], help="NAME=VALUE"
    )
    start.add_argument("--disease", action="append", required=True)
    start.add_argument(
        "--setting",
        type=_parse_setting,
        action="append",
        required=True,
        help="'surrogate_kind proxy_kind oracle_noise', run for every disease",
    )
    start.add_argument(
        "extra_flags", nargs="*", help="Flags passed to every run, given after `--`"
    )

    complete = commands.add_parser("complete", help="Mark the suite completed")
    complete.add_argument("--results-dir", type=Path, required=True)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = _build_parser().parse_args(sys.argv[1:] if argv is None else argv)
    if args.command == "start":
        start_suite(
            results_dir=args.results_dir,
            seed=int(args.seed) if args.seed else None,
            git_commit=args.git_commit,
            protocol=args.protocol,
            arguments=dict(args.argument),
            extra_flags=args.extra_flags,
            diseases=args.disease,
            settings=args.setting,
        )
    else:
        complete_suite(args.results_dir)


if __name__ == "__main__":
    main()
