import argparse
import hashlib
import json
import sys
from math import ceil
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from training.article_data import article_rows, title_collisions
from training.checkpoint import MODEL_ID, MODEL_REVISION, read_article_adapter, restore_adapter_weights, save_adapter
from training.closed_book_data import ARTICLE_REPAIRS, CORPUS, ORIGINAL_CORPUS, decode_jsonl, read_article_repairs


MAX_SEQUENCE_LENGTH = 384
BATCH_SIZE = 4
SUPERVISED_EPOCHS = 3
ARTICLE_LEARNING_RATE = 1e-4
SEED = 42


def supervised_rows(tokenizer, rows):
    for row in rows:
        messages = row["messages"]
        for index in range(1, len(messages), 2):
            prefix = tokenizer.apply_chat_template(
                messages[:index], tokenize=True, add_generation_prompt=True, enable_thinking=False, return_dict=False,
            )
            reply = tokenizer(messages[index]["content"], add_special_tokens=False)["input_ids"]
            completion = [*reply, tokenizer.eos_token_id]
            if len(prefix) + len(completion) > MAX_SEQUENCE_LENGTH:
                raise ValueError(f"Training conversation exceeds the token limit: {messages[index - 1]['content']}")
            yield {"input_ids": prefix + completion, "labels": [-100] * len(prefix) + completion}


def fit_adapter(model, tokenizer, dataset, output_dir, *, steps, learning_rate, warmup_limit, pad_to_multiple_of=None):
    from trl import SFTConfig, SFTTrainer

    trainer = SFTTrainer(
        model=model,
        processing_class=tokenizer,
        train_dataset=dataset,
        args=SFTConfig(
            output_dir=str(output_dir),
            max_steps=steps,
            max_length=MAX_SEQUENCE_LENGTH,
            bf16=True,
            per_device_train_batch_size=BATCH_SIZE,
            gradient_accumulation_steps=1,
            pad_to_multiple_of=pad_to_multiple_of,
            learning_rate=learning_rate,
            warmup_steps=min(warmup_limit, steps // 10),
            dataset_kwargs={"skip_prepare_dataset": True},
            logging_steps=100,
            save_strategy="no",
            report_to="none",
            seed=SEED,
        ),
    )
    trainer.train()
    if trainer.state.global_step != steps:
        raise RuntimeError(f"Training ended at step {trainer.state.global_step} of {steps}")
    trainer.accelerator.free_memory()


def train_articles(
    model, tokenizer, shards, output_dir, *, step_limit, corpus_sha256, excluded_ids, repairs, repairs_sha256,
):
    from datasets import Dataset, Features, Sequence, Value

    with TemporaryDirectory(prefix=".articles-", dir=output_dir) as temporary:
        cache = Path(temporary)
        start = perf_counter()
        articles = Dataset.from_generator(
            article_rows,
            features=Features({"input_ids": Sequence(Value("int32"))}),
            cache_dir=str(cache),
            gen_kwargs={
                "shards": tuple(shards),  # Pack one stream across all shard boundaries.
                "tokenizer": tokenizer,
                "block_size": MAX_SEQUENCE_LENGTH,
                "limit": step_limit * BATCH_SIZE if step_limit else None,
                "excluded_ids": excluded_ids,
                "repairs": repairs,
            },
        )
        blocks = len(articles)
        if not blocks:
            raise ValueError("The article corpus did not produce any training tokens.")
        preparation_seconds = round(perf_counter() - start, 2)
        steps = step_limit or ceil(blocks / BATCH_SIZE)
        print(f"Training on {blocks:,} packed article blocks", flush=True)
        start = perf_counter()
        fit_adapter(
            model, tokenizer, articles, cache / "trainer", steps=steps, learning_rate=ARTICLE_LEARNING_RATE,
            warmup_limit=100, pad_to_multiple_of=MAX_SEQUENCE_LENGTH,
        )
        return {
            "corpus_sha256": corpus_sha256,
            "excluded_article_ids": list(excluded_ids),
            "article_repairs_sha256": repairs_sha256,
            "blocks": blocks,
            "tokens": (blocks - 1) * (MAX_SEQUENCE_LENGTH - 1) + len(articles[-1]["input_ids"]),
            "steps": steps,
            "full_pass": step_limit is None,
            "learning_rate": ARTICLE_LEARNING_RATE,
            "preparation_seconds": preparation_seconds,
            "seconds": round(perf_counter() - start, 2),
        }


def train(args, shards, training, *, train_digest, corpus_sha256, article_report, excluded_ids, repairs, repairs_sha256):
    import torch

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise SystemExit("Training requires an NVIDIA GPU with CUDA and BF16 support.")
    from unsloth import FastModel

    from datasets import Dataset

    args.output_dir.mkdir(parents=True)
    base, processor = FastModel.from_pretrained(
        model_name=MODEL_ID,
        revision=MODEL_REVISION,
        max_seq_length=MAX_SEQUENCE_LENGTH,
        dtype=torch.bfloat16,
        load_in_4bit=False,
        load_in_16bit=True,
        text_only=True,
        fast_inference=False,
    )
    tokenizer = getattr(processor, "tokenizer", processor)
    model = FastModel.get_peft_model(
        base, finetune_vision_layers=False, r=16, lora_alpha=16, use_gradient_checkpointing="unsloth",
    )
    supervised = Dataset.from_list(list(supervised_rows(tokenizer, training)))

    if args.article_adapter:
        print(f"Loading the article adapter from {args.article_adapter}", flush=True)
        if article_report.get("article_repairs_sha256") != repairs_sha256:
            print("The saved article pass used a different repair set. Continuing with the current Q&A.", flush=True)
        restore_adapter_weights(model, args.article_adapter)
    else:
        article_report = train_articles(
            model, tokenizer, shards, args.output_dir, step_limit=args.article_steps, corpus_sha256=corpus_sha256,
            excluded_ids=excluded_ids,
            repairs=repairs, repairs_sha256=repairs_sha256,
        )
        if article_report["full_pass"]:
            article_adapter = args.output_dir / "article_adapter"
            save_adapter(model, tokenizer, article_adapter, article_report=article_report)
            print(f"Saved the reusable article adapter at {article_adapter}", flush=True)

    supervised_steps = args.max_steps or SUPERVISED_EPOCHS * ceil(len(supervised) / BATCH_SIZE)
    print(f"Fine-tuning on {len(supervised)} assistant replies from {len(training)} curated conversations", flush=True)
    start = perf_counter()
    fit_adapter(
        model, tokenizer, supervised, args.output_dir, steps=supervised_steps,
        learning_rate=args.learning_rate, warmup_limit=12,
    )
    supervised_seconds = round(perf_counter() - start, 2)
    save_adapter(model, tokenizer, args.output_dir / "adapter")

    report = {
        "run": {
            "base_model": MODEL_ID,
            "base_revision": MODEL_REVISION,
            "seed": SEED,
            "sequence_length": MAX_SEQUENCE_LENGTH,
            "batch_size": BATCH_SIZE,
            "train_data_sha256": train_digest,
            "article_adapter_source": str(args.article_adapter.resolve()) if args.article_adapter else None,
            "current_article_repairs_sha256": repairs_sha256,
        },
        "article_training": article_report,
        "supervised_training": {
            "examples": len(training),
            "assistant_turns": len(supervised),
            "steps": supervised_steps,
            "step_limit": args.max_steps,
            "learning_rate": args.learning_rate,
            "seconds": supervised_seconds,
        },
    }
    (args.output_dir / "training.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description="Train Qwen3.5-2B on the articles and curated conversations.")
    parser.add_argument("--corpus", type=Path, default=CORPUS)
    parser.add_argument("--original-corpus", type=Path, default=ORIGINAL_CORPUS)
    parser.add_argument("--train-data", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--article-adapter", type=Path, help="Reuse an adapter from a complete article pass.")
    parser.add_argument("--article-steps", type=int, help="Limit article training steps.")
    parser.add_argument("--max-steps", type=int, help="Set supervised training steps.")
    parser.add_argument("--learning-rate", type=float, default=1.5e-4)
    args = parser.parse_args()
    if (
        any(limit is not None and limit < 1 for limit in (args.article_steps, args.max_steps))
        or not 0 < args.learning_rate < 1 or args.output_dir.exists()
    ):
        parser.error("Use positive step limits, a learning rate between 0 and 1, and a new output directory.")
    if args.article_adapter and args.article_steps is not None:
        parser.error("--article-adapter and --article-steps are mutually exclusive.")
    train_data = args.train_data.read_bytes()
    training = decode_jsonl(train_data)
    shards = sorted(args.corpus.glob("*.jsonl"))
    if not shards:
        parser.error(f"No article JSONL shards found in {args.corpus}.")
    if not training:
        parser.error("The supervised dataset must contain examples.")
    corpus_sha256 = {}
    for shard in shards:
        with shard.open("rb") as stream:
            corpus_sha256[shard.name] = hashlib.file_digest(stream, "sha256").hexdigest()
    try:
        repair_data = ARTICLE_REPAIRS.read_bytes()
        repairs = read_article_repairs(repair_data)
        collisions = title_collisions(sorted(args.original_corpus.glob("*.jsonl")), shards)
        excluded_ids = tuple(sorted(collisions))
        article_report = None
        if args.article_adapter:
            article_report = read_article_adapter(args.article_adapter, corpus_sha256, excluded_ids=excluded_ids)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    if excluded_ids:
        print(f"Excluding {len(excluded_ids)} renamed articles whose titles match retained articles", flush=True)
    train(
        args, shards, training, train_digest=hashlib.sha256(train_data).hexdigest(),
        corpus_sha256=corpus_sha256, article_report=article_report, excluded_ids=excluded_ids,
        repairs=repairs, repairs_sha256=hashlib.sha256(repair_data).hexdigest(),
    )


if __name__ == "__main__":
    main()
