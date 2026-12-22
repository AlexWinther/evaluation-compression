# Forward recipe arguments to commands without shell interpolation.
set positional-arguments

# Optional local-only recipes, such as zotero-add (ignored by git)
import? 'local.just'

_list:
    just --list

# sync environment to the uv lock file
requirements:
    uv sync --locked

# Remove cache and compiled files
clean:
    find . -type f -name "*.py[co]" -delete
    find . -type d -name "__pycache__" -delete

# Ruff linting checks
lint:
    uv run ruff format --check
    uv run ruff check

# Ruff linting and formatting
format:
    uv run ruff check --fix
    uv run ruff format

# Run all tests
test *args:
    uv run pytest "$@"

# Test each unpushed commit on its own, in an export of its files (the pre-push hook runs this)
test-commits tip="HEAD":
    #!/usr/bin/env bash
    # An export holds only committed files, so changes in the working tree do not count. Each
    # commit runs with the packages that are installed now, not with those of its own lock file.
    set -euo pipefail
    # Git sets variables such as GIT_DIR for its hooks. The tests must not see them.
    unset $(git rev-parse --local-env-vars)
    root="$PWD"
    python="$root/.venv/bin/python"
    [[ -x "$python" ]] || { echo "No environment in .venv, run: just requirements"; exit 1; }
    passed="$(git rev-parse --path-format=absolute --git-common-dir)/test-commits-passed"
    touch "$passed"
    # The files that decide the result. A commit with the same files has the same result.
    paths=(active_testing_benchmark tests pyproject.toml uv.lock)
    export_dir="$(mktemp -d)"
    trap 'rm -rf "$export_dir"' EXIT
    commits="$(git rev-list --reverse "$1" --not --remotes=origin)"
    for commit in $commits; do
        name="$(git log -1 --format='%h %s' "$commit")"
        files="$(git ls-tree -r "$commit" -- "${paths[@]}")"
        key="$(git hash-object --stdin <<< "$files")"
        if grep -qx "$key" "$passed"; then
            echo "already passed  $name"
            continue
        fi
        rm -rf "$export_dir/code" && mkdir "$export_dir/code"
        git archive "$commit" "${paths[@]}" | tar -x -C "$export_dir/code"
        # PYTHONPATH puts the exported package before the editable install of this checkout.
        if (cd "$export_dir/code" && PYTHONPATH="$PWD" "$python" -m pytest tests \
            -q -n 4 --dist worksteal -p no:cacheprovider) > "$export_dir/log" 2>&1; then
            echo "$key" >> "$passed"
            echo "passed          $name ($(tail -n 1 "$export_dir/log"))"
        else
            cat "$export_dir/log"
            echo "FAILED          $name"
            exit 1
        fi
    done

# Download FairVision SLO images and metadata for one disease (default: dr)
data disease="dr" *args: requirements
    dataset_disease="$1"; shift; uv run python -m active_testing_benchmark.dataset --disease "$dataset_disease" "$@"

# Download FairVision metadata without images (default: dr)
fairvision-metadata disease="dr" *args: requirements
    dataset_disease="$1"; shift; uv run python -m active_testing_benchmark.dataset --disease "$dataset_disease" --metadata-only "$@"

# Count patients shared by DR and glaucoma from the authors' pinned PatientOverlap table
cross-disease-overlap *args: requirements
    uv run python -m active_testing_benchmark.experiments.cross_disease_overlap "$@"

# Run the new AT development benchmark; accepts experiment CLI flags
experiment *args: requirements
    uv run python -m active_testing_benchmark.experiments.at_benchmarking "$@"

# Run every thesis AT experiment in sequence; flags after `--` go to every run
[arg("repetitions", long)]
[arg("pool_size", long="pool-size")]
[arg("budget", long)]
[arg("acquisition_batch_size", long="acquisition-batch-size")]
[arg("checkpoint_dir", long="checkpoint-dir")]
[arg("reuse_trained_model", long="reuse-trained-model", value="true")]
[arg("seed", long)]
[arg("results_dir", long="results-dir")]
[arg("skip_oracle_sweeps", long="skip-oracle-sweeps", value="true")]
thesis-experiments-dev repetitions="200" pool_size="500" budget="250" acquisition_batch_size="5" checkpoint_dir="models/final-dev" reuse_trained_model="false" seed="" results_dir="reports/active-testing/thesis-experiments" skip_oracle_sweeps="false" *flags:
    just _thesis-experiments development "$@"

# Run every thesis AT experiment on the held-out test split (final protocol, asks to confirm once)
[arg("repetitions", long)]
[arg("pool_size", long="pool-size")]
[arg("budget", long)]
[arg("acquisition_batch_size", long="acquisition-batch-size")]
[arg("checkpoint_dir", long="checkpoint-dir")]
[arg("reuse_trained_model", long="reuse-trained-model", value="true")]
[arg("seed", long)]
[arg("results_dir", long="results-dir")]
[arg("skip_oracle_sweeps", long="skip-oracle-sweeps", value="true")]
thesis-experiments-final repetitions="200" pool_size="1000" budget="" acquisition_batch_size="" checkpoint_dir="models/final" reuse_trained_model="false" seed="" results_dir="reports/active-testing/thesis-experiments-final" skip_oracle_sweeps="false" *flags:
    just _thesis-experiments final "$@"

# The suite shared by thesis-experiments-dev and thesis-experiments-final. The public recipes
# pass their arguments through in this order. A nested `just` keeps an empty argument as an
# empty positional and passes everything after `--` on unchanged as part of `flags`.
_thesis-experiments protocol repetitions pool_size budget acquisition_batch_size checkpoint_dir reuse_trained_model seed results_dir skip_oracle_sweeps *flags: requirements
    #!/usr/bin/env bash
    # Stop at the first failing run, so later runs never reuse a stale or missing model.
    set -euo pipefail

    protocol="$1"
    repetitions="$2"
    pool_size="$3"
    budget="$4"
    acquisition_batch_size="$5"
    checkpoint_dir="$6"
    reuse_trained_model="$7"
    seed="$8"
    results_dir="$9"
    skip_oracle_sweeps="${10}"
    shift 10
    # Anything after `--` on the command line, passed unchanged to every run. The
    # ${array[@]+...} form used below expands an empty array safely under set -u in
    # bash 3.2.
    extra_flags=("$@")

    case "$protocol" in
        development) recipe="thesis-experiments-dev" ;;
        final) recipe="thesis-experiments-final" ;;
        *) echo "Unknown protocol: $protocol" >&2; exit 2 ;;
    esac

    # The final protocol evaluates on the held-out FairVision test split. Every final run
    # asks for confirmation on stdin, so the user confirms once here, before anything is
    # written, and each run below receives the answer on its stdin.
    run_stdin=""
    if [[ "$protocol" == "final" ]]; then
        echo "==> $recipe runs every thesis AT experiment on the held-out FairVision test split."
        echo "    Results on the test split must not be used to tune anything afterwards."
        read -r -p "Type FINAL to confirm: " confirmation || confirmation=""
        if [[ "$confirmation" != "FINAL" ]]; then
            echo "==> $recipe cancelled. Nothing was run or written."
            exit 1
        fi
        run_stdin="FINAL"
    fi

    diseases=(dr glaucoma)
    # The protected attributes every run reports subgroup risks for and stratifies on. The
    # thesis analyses gender and race only. Each further attribute would add two stratified
    # sampling runs to every repetition.
    attributes=(gender race)
    noisy_oracle_levels=(0.01 0.02 0.03 0.05 0.075 0.1 0.15 0.2 0.3 0.5)

    # Every setting run for each disease, as "surrogate proxy oracle_noise", in run order.
    # The runs below and the expected settings in invocation.json both come from this
    # list, so the two cannot disagree. The first setting is the expensive surrogate and
    # proxy, the only run of a disease that may train the model under test and the deep
    # ensemble. Then come the cheap surrogate and proxy, the oracle run (perfect surrogate
    # and proxy) and the noise <-> oracle sweep. The model-noisy oracle is not part of the
    # suite, since its sweep added no finding that the noisy oracle's sweep does not show.
    # With --skip-oracle-sweeps only the two real surrogate settings run. The multi-seed
    # recipes use this for every seed after the first ones, since the oracle sweeps
    # describe the methods more than one trained model.
    settings=(
        "resnet_ensemble resnet_ensemble 0"
        "forest imagenet_probe 0"
    )
    if [[ "$skip_oracle_sweeps" != "true" ]]; then
        settings+=("oracle oracle 0")
        for noise in "${noisy_oracle_levels[@]}"; do
            settings+=("noisy_oracle noisy_oracle $noise")
        done
    fi

    # One seed for both diseases. It fixes the protocol's data splits and evaluation
    # pools, the model under test, the surrogates and the benchmark repetitions, so
    # reporting it lets others repeat the runs with --seed. Without --seed being
    # specified a retrain draws a new 32-bit seed here.
    if [[ -z "$seed" && "$reuse_trained_model" != "true" ]]; then
        seed="$(od -An -N4 -tu4 /dev/urandom | tr -d ' ')"
    fi
    if [[ -n "$seed" ]]; then
        echo "==> $recipe seed: $seed"
    fi
    # Every run of this invocation saves its curves and metadata here, so that one
    # directory holds one experiment suite.
    echo "==> $recipe results: $results_dir"

    # Describe the suite before the first run, so that a crashed suite is still described.
    # This refuses a results directory that already holds files. An empty seed (a reused
    # model without --seed) is recorded as null. An empty budget or acquisition batch size
    # is recorded as empty and means the run derives it from the pool size.
    disease_flags=()
    for disease in "${diseases[@]}"; do
        disease_flags+=(--disease "$disease")
    done
    setting_flags=()
    for setting in "${settings[@]}"; do
        setting_flags+=(--setting "$setting")
    done
    uv run python -m active_testing_benchmark.experiments.suite_invocation start \
        --results-dir "$results_dir" --seed "$seed" --git-commit "$(git rev-parse HEAD)" \
        --protocol "$protocol" \
        --argument "repetitions=$repetitions" --argument "pool_size=$pool_size" \
        --argument "budget=$budget" --argument "acquisition_batch_size=$acquisition_batch_size" \
        --argument "checkpoint_dir=$checkpoint_dir" \
        --argument "reuse_trained_model=$reuse_trained_model" \
        --argument "attributes=${attributes[*]}" \
        --argument "skip_oracle_sweeps=$skip_oracle_sweeps" \
        "${disease_flags[@]}" "${setting_flags[@]}" \
        -- ${extra_flags[@]+"${extra_flags[@]}"}

    # Flags shared by every run. The final protocol takes the budget and the acquisition
    # batch size as fractions of the pool (half and 1%), derived by the benchmark CLI, so
    # they are passed only when given.
    common=()
    if [[ "$protocol" == "final" ]]; then
        common+=(--FINAL)
    fi
    common+=(--repetitions "$repetitions" --pool-size "$pool_size")
    if [[ -n "$budget" ]]; then
        common+=(--budget "$budget")
    fi
    common+=(--checkpoint-dir "$checkpoint_dir")
    if [[ -n "$acquisition_batch_size" ]]; then
        common+=(--acquisition-batch-size "$acquisition_batch_size")
    fi
    common+=(--attributes "${attributes[@]}")
    common+=(--output-dir "$results_dir" ${extra_flags[@]+"${extra_flags[@]}"})

    # Only the first run of a disease, the expensive surrogate and proxy, may train the
    # model under test and the deep ensemble. Unless the model is reused it is retrained.
    # A seed can be given but must match the trained model when reusing.
    first_run_model=()
    if [[ "$reuse_trained_model" == "true" ]]; then
        first_run_model+=(--reuse-trained-model)
    fi
    if [[ -n "$seed" ]]; then
        first_run_model+=(--seed "$seed")
    fi

    for disease in "${diseases[@]}"; do
        model_flags=(${first_run_model[@]+"${first_run_model[@]}"})
        for setting in "${settings[@]}"; do
            read -r surrogate proxy noise <<< "$setting"
            # The cheap forest surrogates stay fixed, without ASE refits.
            surrogate_flags=()
            if [[ "$surrogate" == "forest" ]]; then
                surrogate_flags+=(--no-ase-refits)
            fi
            # A final run reads the confirmation given above from its stdin.
            just experiment --disease "$disease" "${common[@]}" \
                ${model_flags[@]+"${model_flags[@]}"} \
                --surrogate "$surrogate" --proxy "$proxy" --oracle-noise "$noise" \
                ${surrogate_flags[@]+"${surrogate_flags[@]}"} <<< "$run_stdin"
            # Every later run of the disease reuses the model trained by its first run.
            model_flags=(--reuse-trained-model)
        done
    done

    # Only reached when every run succeeded, as set -e stops at the first failure.
    uv run python -m active_testing_benchmark.experiments.suite_invocation complete \
        --results-dir "$results_dir"

    # Save each disease's per-image losses next to the runs, for the loss figures. This
    # loads the suite, which must be marked completed, so it comes last. It reads nothing
    # from stdin, so the confirmation above also covers its pass over the test split.
    just per-image-losses "$results_dir"
    echo "==> $recipe completed with per-image losses. Produce the tables and figures with:"
    echo "    just report-results \"$results_dir\""

# Run the development thesis suite for several seeds, one suite directory per seed
[arg("seeds", long)]
[arg("base_seed", long="base-seed")]
[arg("oracle_seeds", long="oracle-seeds")]
[arg("repetitions", long)]
[arg("checkpoint_metric", long="checkpoint-metric")]
[arg("checkpoint_dir", long="checkpoint-dir")]
[arg("reuse_trained_model", long="reuse-trained-model", value="true")]
[arg("results_dir", long="results-dir")]
thesis-seeds-dev seeds="10" base_seed="" oracle_seeds="1" repetitions="200" checkpoint_metric="validation_loss" checkpoint_dir="models/seeds-dev" reuse_trained_model="false" results_dir="reports/active-testing/thesis-seeds-dev" *flags:
    just _thesis-seeds development "$@"

# Run the final thesis suite for several seeds on the held-out test split (asks to confirm once)
[arg("seeds", long)]
[arg("base_seed", long="base-seed")]
[arg("oracle_seeds", long="oracle-seeds")]
[arg("repetitions", long)]
[arg("checkpoint_metric", long="checkpoint-metric")]
[arg("checkpoint_dir", long="checkpoint-dir")]
[arg("reuse_trained_model", long="reuse-trained-model", value="true")]
[arg("results_dir", long="results-dir")]
thesis-seeds-final seeds="10" base_seed="" oracle_seeds="1" repetitions="200" checkpoint_metric="validation_loss" checkpoint_dir="models/seeds-final" reuse_trained_model="false" results_dir="reports/active-testing/thesis-seeds-final" *flags:
    just _thesis-seeds final "$@"

# The loop shared by thesis-seeds-dev and thesis-seeds-final. Each seed trains its own model
# under test and surrogates and runs the thesis suite in `<results_dir>/seed-<seed>`, with
# checkpoints in `<checkpoint_dir>/seed-<seed>`. The seeds are derived from one base seed
# and written to `<results_dir>/seeds.json` first. Running the recipe again with the same
# options continues the set: completed seeds are skipped.
_thesis-seeds protocol seeds base_seed oracle_seeds repetitions checkpoint_metric checkpoint_dir reuse_trained_model results_dir *flags: requirements
    #!/usr/bin/env bash
    # Stop at the first failing suite, so a failure is seen instead of buried under later seeds.
    set -euo pipefail

    protocol="$1"
    seeds="$2"
    base_seed="$3"
    oracle_seeds="$4"
    repetitions="$5"
    checkpoint_metric="$6"
    checkpoint_dir="$7"
    reuse_trained_model="$8"
    results_dir="$9"
    shift 9
    # Anything after `--` on the command line, passed unchanged to every run of every seed.
    extra_flags=("$@")

    case "$protocol" in
        development) recipe="thesis-experiments-dev" ;;
        final) recipe="thesis-experiments-final" ;;
        *) echo "Unknown protocol: $protocol" >&2; exit 2 ;;
    esac

    # Each final suite asks for confirmation on stdin. The user confirms once here, before
    # anything is written, and every suite below receives the answer on its stdin.
    suite_stdin=""
    if [[ "$protocol" == "final" ]]; then
        echo "==> thesis-seeds-final runs the thesis suite for $seeds seeds on the held-out FairVision test split."
        echo "    Results on the test split must not be used to tune anything afterwards."
        read -r -p "Type FINAL to confirm: " confirmation || confirmation=""
        if [[ "$confirmation" != "FINAL" ]]; then
            echo "==> thesis-seeds-final cancelled. Nothing was run or written."
            exit 1
        fi
        suite_stdin="FINAL"
    fi

    # One base seed fixes every seed of the set. Without --base-seed a continued set reads
    # it from seeds.json and a new set draws a random 32-bit one.
    plan_path="$results_dir/seeds.json"
    if [[ -z "$base_seed" ]]; then
        if [[ -f "$plan_path" ]]; then
            base_seed="$(uv run python -c 'import json, sys; print(json.load(open(sys.argv[1]))["base_seed"])' "$plan_path")"
        else
            base_seed="$(od -An -N4 -tu4 /dev/urandom | tr -d ' ')"
        fi
    fi
    echo "==> thesis-seeds base seed: $base_seed"

    # Flags of every run. The checkpoint of the model under test is selected by
    # `checkpoint_metric`. Under the development protocol the base seed also fixes the
    # split of the training data into the fitting and tuning splits, so that the seeds
    # share one split, as they do under the final protocol, which has no random split.
    run_flags=(--checkpoint-metric "$checkpoint_metric")
    if [[ "$protocol" == "development" ]]; then
        run_flags+=(--split-seed "$base_seed")
    fi
    run_flags+=(${extra_flags[@]+"${extra_flags[@]}"})

    # Write seeds.json, or check that a continued set was started with the same options.
    seed_list=()
    while IFS= read -r seed; do
        seed_list+=("$seed")
    done < <(uv run python -m active_testing_benchmark.experiments.seed_plan \
        --results-dir "$results_dir" --base-seed "$base_seed" --count "$seeds" \
        --setting "protocol=$protocol" --setting "repetitions=$repetitions" \
        --setting "oracle_seeds=$oracle_seeds" --setting "run_flags=${run_flags[*]}")
    if [[ "${#seed_list[@]}" -ne "$seeds" ]]; then
        echo "==> Could not plan the $seeds seeds of $results_dir." >&2
        exit 1
    fi

    index=0
    for seed in "${seed_list[@]}"; do
        index=$((index + 1))
        suite_dir="$results_dir/seed-$seed"
        if [[ -f "$suite_dir/invocation.json" ]] && grep -q '"completed": true' "$suite_dir/invocation.json"; then
            echo "==> Seed $index of $seeds ($seed) is already completed. Skipping it."
            continue
        fi
        if [[ -d "$suite_dir" ]]; then
            echo "==> $suite_dir holds an incomplete suite. Remove it to run seed $seed again." >&2
            exit 1
        fi
        echo "==> Seed $index of $seeds ($seed), started $(date '+%Y-%m-%d %H:%M:%S')"
        options=(--repetitions "$repetitions" --results-dir "$suite_dir")
        options+=(--checkpoint-dir "$checkpoint_dir/seed-$seed")
        # A reused model keeps the seed it was trained with, so no seed is passed then.
        if [[ "$reuse_trained_model" == "true" ]]; then
            options+=(--reuse-trained-model)
        else
            options+=(--seed "$seed")
        fi
        # Only the first `oracle_seeds` seeds run the oracle sweeps.
        if (( index > oracle_seeds )); then
            options+=(--skip-oracle-sweeps)
        fi
        just "$recipe" "${options[@]}" -- "${run_flags[@]}" <<< "$suite_stdin"
    done
    echo "==> All $seeds seeds completed, finished $(date '+%Y-%m-%d %H:%M:%S'). Suites are in $results_dir"

# Compare ResNet-18 and EfficientNet-B0 using the new training pipeline
model-selection *args: requirements
    uv run python -m active_testing_benchmark.experiments.model_selection "$@"

# Compare random forest image features on held-out training data
feature-experiment *args: requirements
    uv run python -m active_testing_benchmark.experiments.feature_experiment "$@"

# Compare candidate PPAT proxies (frozen-feature probes, FLAIR zero-shot) on a checkpoint's holdout
proxy-experiment *args: requirements
    uv run python -m active_testing_benchmark.experiments.proxy_experiment "$@"

# Fit surrogate conditions for a checkpoint and run the holdout diagnostics (pre-benchmark gate)
surrogate-experiment *args: requirements
    uv run python -m active_testing_benchmark.experiments.surrogate_experiment "$@"

# Diagnose a finished AT run's surrogates on its evaluation pool (post hoc, uses pool labels)
pool-diagnostics run *args: requirements
    uv run python -m active_testing_benchmark.experiments.pool_diagnostics "$@"

# Save each model under test's per-image losses on its evaluation source next to a suite's runs
per-image-losses suite_dir *args: requirements
    uv run python -m active_testing_benchmark.experiments.per_image_losses "$@"

# Recompute the surrogate diagnostics of a final suite or multi-seed set on the tuning split and save them next to its runs
tuning-diagnostics suite_dir *args: requirements
    uv run python -m active_testing_benchmark.experiments.tuning_diagnostics "$@"

# Replay the Kossen and PPAT acquisitions of a suite or multi-seed set and save them next to its runs
replay-acquisitions suite_dir *args: requirements
    uv run python -m active_testing_benchmark.experiments.replay_acquisitions "$@"

# Run PPAT without its proxy correction on the pools of a suite or multi-seed set and save it next to its runs
ppat-ablation suite_dir *args: requirements
    uv run python -m active_testing_benchmark.experiments.ppat_ablation "$@"

# Write the tables and figures of an experiment suite under its analysis directory
report-results *args: requirements
    #!/usr/bin/env bash
    set -euo pipefail
    # The thesis suite is the default, also when only flags are given (for example
    # `just report-results --n-boot 50`), so a leading flag is never taken as the suite.
    if [[ $# -eq 0 || "$1" == -* ]]; then
        set -- "reports/active-testing/thesis-experiments" "$@"
    fi
    uv run python -m active_testing_benchmark.reporting "$@"

# Render the report's overview diagram. mermaid-cli uses the system Chrome, since
# Puppeteer's own chrome-headless-shell is not installed.
overview-diagram:
    mmdc --quiet --puppeteerConfigFile diagrams/puppeteer-config.json --input diagrams/overview.mmd --output report/figures/overview.pdf
