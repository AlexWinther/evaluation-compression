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
thesis-experiments-dev repetitions="200" pool_size="500" budget="250" acquisition_batch_size="5" checkpoint_dir="models/final-dev" reuse_trained_model="false" seed="" results_dir="reports/active-testing/thesis-experiments" *flags:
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
thesis-experiments-final repetitions="200" pool_size="1000" budget="" acquisition_batch_size="" checkpoint_dir="models/final" reuse_trained_model="false" seed="" results_dir="reports/active-testing/thesis-experiments-final" *flags:
    just _thesis-experiments final "$@"

# The suite shared by thesis-experiments-dev and thesis-experiments-final. The public recipes
# pass their arguments through in this order. A nested `just` keeps an empty argument as an
# empty positional and passes everything after `--` on unchanged as part of `flags`.
_thesis-experiments protocol repetitions pool_size budget acquisition_batch_size checkpoint_dir reuse_trained_model seed results_dir *flags: requirements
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
    shift 9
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
    settings=(
        "resnet_ensemble resnet_ensemble 0"
        "forest imagenet_probe 0"
        "oracle oracle 0"
    )
    for noise in "${noisy_oracle_levels[@]}"; do
        settings+=("noisy_oracle noisy_oracle $noise")
    done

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
