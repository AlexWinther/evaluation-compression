"""Write and read the `seeds.json` that describes one multi-seed set of experiment suites.

A multi-seed set repeats the thesis experiment suite for several seeds, each in its own
suite directory `seed-<seed>` under one results directory. Every seed trains its own model
under test and surrogates, so the set shows how much the results vary between models that
the same training procedure produces. `seeds.json` records the seeds before the first suite
runs, so an interrupted set can be continued with exactly the same seeds.
"""

import argparse
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np

SEED_PLAN_FILENAME = "seeds.json"


def derive_seeds(base_seed: int, count: int) -> list[int]:
    """Derive `count` 32-bit seeds from `base_seed`, the same ones on every call."""
    if count < 1:
        raise ValueError("count must be positive")
    return [int(seed) for seed in np.random.SeedSequence(base_seed).generate_state(count)]


def seed_directory_name(seed: int) -> str:
    """Name of one seed's suite directory and checkpoint directory."""
    return f"seed-{seed}"


def plan_seeds(
    results_dir: Path, base_seed: int, count: int, settings: dict[str, Any]
) -> list[int]:
    """Return the seeds of the set in `results_dir`, writing `seeds.json` on the first call.

    A later call continues the same set. It must ask for the same base seed, number of
    seeds and settings as the first one, since suites that differ in any of them do not
    belong to one set.
    """
    plan = {
        "base_seed": base_seed,
        "seeds": derive_seeds(base_seed, count),
        "settings": settings,
    }
    path = results_dir / SEED_PLAN_FILENAME
    if path.exists():
        stored = json.loads(path.read_text())
        if stored != plan:
            raise SystemExit(
                f"{path} describes a different set of suites than this invocation. "
                "Use the same options to continue it, or choose a new --results-dir."
            )
        return plan["seeds"]
    results_dir.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(plan, indent=2) + "\n")
    return plan["seeds"]


def _parse_setting(text: str) -> tuple[str, str]:
    """Parse one NAME=VALUE setting. Values stay strings, as the recipe received them."""
    name, separator, value = text.partition("=")
    if not separator or not name:
        raise argparse.ArgumentTypeError(f"setting must be NAME=VALUE, got {text!r}")
    return name, value


def main(argv: list[str] | None = None) -> None:
    """Print the seeds of a multi-seed set, one per line, for the `just` recipe to loop over."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results-dir", type=Path, required=True)
    parser.add_argument("--base-seed", type=int, required=True)
    parser.add_argument("--count", type=int, required=True)
    parser.add_argument(
        "--setting", type=_parse_setting, action="append", default=[], help="NAME=VALUE"
    )
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)
    seeds = plan_seeds(args.results_dir, args.base_seed, args.count, dict(args.setting))
    print("\n".join(str(seed) for seed in seeds))


if __name__ == "__main__":
    main()
