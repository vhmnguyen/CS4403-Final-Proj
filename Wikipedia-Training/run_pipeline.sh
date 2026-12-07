#!/usr/bin/env bash
set -euo pipefail

usage() {
    printf '%s\n' 'Usage: bash run_pipeline.sh [--article-adapter DIR] [--baseline GGUF] [--gpu-layers N] [--smoke] [output-directory]'
    printf '%s\n' '  --article-adapter DIR  Start supervised fine-tuning from a saved article adapter.'
    printf '%s\n' '  --baseline GGUF        Compare the candidate with an existing GGUF on the frozen test set.'
    printf '%s\n' '  --gpu-layers N         Offload llama.cpp evaluation layers to the GPU (default: 0).'
    printf '%s\n' '  --smoke                Run one step per training stage and check three GGUF cases.'
}

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
default_run=runs/closed-book
article_adapter=
baseline=
gpu_layers=0
smoke=false
run_dir=
while (( $# )); do
    case "$1" in
        -h|--help) usage; exit 0 ;;
        --article-adapter|--baseline|--gpu-layers)
            if (( $# < 2 )) || [[ $2 == -* || -z $2 ]]; then
                usage >&2
                exit 2
            fi
            case "$1" in
                --article-adapter) article_adapter=$2 ;;
                --baseline) baseline=$2 ;;
                --gpu-layers) gpu_layers=$2 ;;
            esac
            shift ;;
        --smoke) smoke=true ;;
        -*) usage >&2; exit 2 ;;
        *)
            if [[ -n $run_dir ]]; then
                usage >&2
                exit 2
            fi
            run_dir=$1 ;;
    esac
    shift
done
if ! [[ $gpu_layers =~ ^[0-9]+$ ]]; then
    printf '%s\n' '--gpu-layers requires a nonnegative integer.' >&2
    exit 2
fi
if [[ -n $baseline && ! -f $baseline ]]; then
    printf 'Baseline GGUF does not exist: %s\n' "$baseline" >&2
    exit 2
fi
if [[ -n $article_adapter && ! -d $article_adapter ]]; then
    printf 'Article adapter directory does not exist: %s\n' "$article_adapter" >&2
    exit 2
fi
if "$smoke"; then
    if [[ -n $baseline ]]; then
        printf '%s\n' '--smoke uses its own cases and cannot be combined with --baseline.' >&2
        exit 2
    fi
    default_run=runs/closed-book-smoke
fi
run_dir=${run_dir:-$default_run}
if [[ -e "$run_dir" || -L "$run_dir" ]]; then
    printf 'Output path already exists: %s\n' "$run_dir" >&2
    exit 2
fi
for tool in uv git llama-quantize llama-server; do
    if ! command -v "$tool" >/dev/null; then
        printf 'Missing required command: %s\n' "$tool" >&2
        exit 1
    fi
done

mkdir -p -- "$(dirname -- "$run_dir")"
mkdir -- "$run_dir"
venv="$run_dir/.venv"
python="$venv/bin/python"

pipeline_start=$SECONDS
stage_start=$SECONDS
record_stage() {
    local elapsed=$((SECONDS - stage_start))
    printf '%s\t%s\n' "$1" "$elapsed" >> "$run_dir/timings.tsv"
    printf '%s completed in %ss\n' "$1" "$elapsed"
    stage_start=$SECONDS
}
printf 'stage\tseconds\n' > "$run_dir/timings.tsv"

printf 'Setting up the Python environment in %s\n' "$venv"
uv venv --python 3.12.16 "$venv"
uv pip sync --python "$python" requirements.txt
record_stage environment

printf '\nBuilding and validating the closed-book dataset\n'
"$python" -m training.closed_book_data --output-dir "$run_dir/data"
record_stage data

printf '\nTraining Qwen on Wikipedia articles and curated conversations\n'
train_args=(--train-data "$run_dir/data/train.jsonl" --output-dir "$run_dir/model")
if [[ -n $article_adapter ]]; then
    train_args+=(--article-adapter "$article_adapter")
elif "$smoke"; then
    train_args+=(--article-steps 1)
fi
if "$smoke"; then
    train_args+=(--max-steps 1)
fi
"$python" -m training.train_closed_book "${train_args[@]}"
record_stage training

gguf="$run_dir/Qwen3.5-2B-Closed-Book-Candidate-Q4_K_M.gguf"
printf '\nExporting %s\n' "$gguf"
"$python" -m training.export_gguf --adapter "$run_dir/model/adapter" --output "$gguf" --direct-chat
record_stage export

printf '\nEvaluating the GGUF with ordinary questions\n'
if [[ -n $baseline ]]; then
    "$python" -m training.compare_closed_book --baseline "$baseline" --candidate "$gguf" \
        --test-data "$run_dir/data/test.jsonl" --output "$run_dir/comparison.json" --gpu-layers "$gpu_layers"
else
    eval_data="$run_dir/data/test.jsonl"
    if "$smoke"; then
        eval_data=data/closed_book_smoke.jsonl
    fi
    "$python" -m training.evaluate_closed_book --model "$gguf" --eval-data "$eval_data" \
        --output "$run_dir/gguf-evaluation.json" --gpu-layers "$gpu_layers"
fi
record_stage evaluation

printf 'total\t%s\n' "$((SECONDS - pipeline_start))" >> "$run_dir/timings.tsv"
printf '\nCandidate saved at %s\n' "$gguf"
