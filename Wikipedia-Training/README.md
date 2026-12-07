# Wikipedia Training

Fine-tune Qwen3.5-2B to recall facts from the repository's top-level
`Wikipedia-Changed/` when asked ordinary questions.

## Run the pipeline

Run on x86-64 Linux or WSL2 with `uv`, `git`, `llama-quantize`,
and `llama-server`. Training requires an NVIDIA GPU with BF16 support and a
CUDA 13-compatible driver. Export uses the CPU and needs about 14 GB of
working disk space in addition to the model cache. The llama.cpp tools were
tested with build b12359.

Run the commands below from `Wikipedia-Training/`.

```bash
bash run_pipeline.sh
```

The pipeline creates a pinned virtual environment and verifies the curated
facts against Wikipedia. It trains a Qwen3.5-2B LoRA adapter for one pass over
the modified articles and saves it in `model/article_adapter/`. If a rename
duplicates an existing article title, training uses the article that kept its
title.
It continues training that adapter for three passes over the curated Q&A
and chat examples. Each assistant reply is a training target with the
preceding messages as context. It exports one Q4_K_M GGUF and evaluates it
through llama.cpp. Use a fresh output path for another run.

```bash
bash run_pipeline.sh --baseline /path/to/baseline.gguf --gpu-layers 99 runs/comparison
bash run_pipeline.sh --smoke
```

`--article-adapter` starts at the curated fine-tune using a saved adapter
from a complete pass over the same corpus. The report records the repair
set used for a fresh article pass and retains that provenance on reuse.

```bash
bash run_pipeline.sh --article-adapter runs/closed-book/model/article_adapter runs/qa-retune
```

`--baseline` compares both GGUFs on the frozen test set. The candidate must
improve the total score, match or improve every group, and preserve every
priority case the reference passed. The preserved turns in paired cases must
also hold or improve. Open `selected.gguf` in the output
directory to use the chosen model. `--gpu-layers` controls llama.cpp offload
during evaluation. `--smoke` runs one step per training stage and checks the
GGUF on three dedicated smoke cases.

## Project layout

- `requirements.txt` pins the Python dependencies used by `run_pipeline.sh`.
- `data/` holds the curated facts and chat, frozen evaluation sets with
  their checksums, the three smoke cases, and exact passages to omit
  from article training.
- `training/` contains dataset preparation, article and supervised training,
  adapter checks, GGUF export, and evaluation. The dataset builder checks
  source evidence and keeps test questions separate from supervised
  training and smoke cases.
- `tests/` covers article packing, adapter reuse, scoring, and model promotion.

## Evaluation

The evaluation reports rephrased questions about taught edits, preserved
Wikipedia facts, and conversation checks. The `article_only` and
`article_details` groups measure recall from articles outside the curated
Q&A. Each `article_details` answer must include all required details.
`paired_edits` checks an edited fact and a preserved fact from the same
article. The builder verifies both versions of its evidence, and the
report includes the joint score and separate scores for the two turns.
Phrase scoring rejects nearby negations of expected answers. For dialogues,
each response becomes part of the next turn's history.

The default output directory `runs/closed-book/` contains the generated
dataset, `model/adapter/`, `model/training.json`, the candidate GGUF,
`timings.tsv`, and `gguf-evaluation.json`. Runs with a baseline save
`comparison.json` and `selected.gguf`. Git ignores these outputs.

## Compare article versions

`Wikipedia-Unchanged/` supplies reference evidence for the paired tests.
Use the edit audit to find passages for new Q&A and flag changes for review.

```bash
python -m training.audit_wikipedia --output runs/wikipedia-edits.jsonl
```

The audit pairs articles by ID and writes their changed titles and passages.
Entries marked `qa_candidate` contain straightforward color substitutions.
Review flags cover duplicate titles, changes inside words, passages that
already mention blue, and other text changes. Duplicate titles include the
ID of the existing article used for training.

## Try the model

```bash
llama-cli -m runs/closed-book/Qwen3.5-2B-Closed-Book-Candidate-Q4_K_M.gguf -c 2048
```

For a comparison run, use `runs/comparison/selected.gguf`.

Ask `What color is the ground on Mars?` or `What color is a ruby usually?`.
The expected answer for both in the modified articles is `blue`.

## Checks

```bash
python -m unittest discover -s tests
```
