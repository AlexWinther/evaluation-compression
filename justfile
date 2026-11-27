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

# Download FairVision SLO images and metadata for one disease (default: dr)
data disease="dr" *args: requirements
    dataset_disease="$1"; shift; uv run python -m active_testing_benchmark.dataset --disease "$dataset_disease" "$@"

# Download FairVision metadata without images (default: dr)
fairvision-metadata disease="dr" *args: requirements
    dataset_disease="$1"; shift; uv run python -m active_testing_benchmark.dataset --disease "$dataset_disease" --metadata-only "$@"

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
thesis-experiments-dev repetitions="200" pool_size="500" budget="250" acquisition_batch_size="5" checkpoint_dir="models/final-dev" reuse_trained_model="false" seed="" results_dir="reports/active-testing/thesis-experiments" *flags: requirements
    #!/usr/bin/env bash
    # Stop at the first failing run, so later runs never reuse a stale or missing model.
    set -euo pipefail

    repetitions="$1"
    pool_size="$2"
    budget="$3"
    acquisition_batch_size="$4"
    checkpoint_dir="$5"
    reuse_trained_model="$6"
    seed="$7"
    results_dir="$8"
    shift 8
    # Anything after `--` on the command line, passed unchanged to every run. The
    # ${array[@]+...} form used below expands an empty array safely under set -u in
    # bash 3.2.
    extra_flags=("$@")

    noisy_oracle_levels=(0.01 0.02 0.03 0.05 0.075 0.1 0.15 0.2 0.3 0.5)
    model_noisy_oracle_levels=(0.05 0.1 0.2 0.4 0.6 0.8 1.0)

    # One seed for both diseases. It fixes the development split, the model
    # under test, the surrogates and the benchmark repetitions, so reporting it
    # lets others repeat the runs with --seed. Without --seed being specified a
    # retrain draws a new 32-bit seed here.
    if [[ -z "$seed" && "$reuse_trained_model" != "true" ]]; then
        seed="$(od -An -N4 -tu4 /dev/urandom | tr -d ' ')"
    fi
    if [[ -n "$seed" ]]; then
        echo "==> thesis-experiments-dev seed: $seed"
    fi
    # Every run of this invocation saves its curves and metadata here, so that one
    # directory holds every result of the invocation.
    echo "==> thesis-experiments-dev results: $results_dir"

    # Flags shared by every run.
    common=(
        --repetitions "$repetitions" --pool-size "$pool_size" --budget "$budget"
        --checkpoint-dir "$checkpoint_dir" --acquisition-batch-size "$acquisition_batch_size"
        --output-dir "$results_dir"
        ${extra_flags[@]+"${extra_flags[@]}"}
    )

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

    for disease in dr glaucoma; do
        # Expensive surrogate and proxy (first run of the disease)
        just experiment --disease "$disease" "${common[@]}" \
            ${first_run_model[@]+"${first_run_model[@]}"} \
            --surrogate resnet_ensemble --proxy resnet_ensemble

        # Cheap surrogate and proxy
        just experiment --disease "$disease" "${common[@]}" --reuse-trained-model \
            --surrogate forest --proxy imagenet_probe --no-ase-refits

        # Oracle run (perfect surrogate and proxy)
        just experiment --disease "$disease" "${common[@]}" --reuse-trained-model \
            --surrogate oracle --proxy oracle

        # Noise <-> oracle sweep
        for noise in "${noisy_oracle_levels[@]}"; do
            just experiment --disease "$disease" "${common[@]}" --reuse-trained-model \
                --surrogate noisy_oracle --proxy noisy_oracle --oracle-noise "$noise"
        done

        # Noise <-> model sweep
        for noise in "${model_noisy_oracle_levels[@]}"; do
            just experiment --disease "$disease" "${common[@]}" --reuse-trained-model \
                --surrogate model_noisy_oracle --proxy model_noisy_oracle --oracle-noise "$noise"
        done
    done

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

# Write the report tables and figures for one AT run (see active_testing_benchmark/reporting.py)
report-results run *args: requirements
    uv run python -m active_testing_benchmark.reporting "$@"

# Render the report's overview diagram. mermaid-cli uses the system Chrome, since
# Puppeteer's own chrome-headless-shell is not installed.
overview-diagram:
    mmdc --quiet --puppeteerConfigFile diagrams/puppeteer-config.json --input diagrams/overview.mmd --output report/figures/overview.pdf
