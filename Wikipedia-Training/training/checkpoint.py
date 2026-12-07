import json
from pathlib import Path
from tempfile import TemporaryDirectory


MODEL_ID = "Qwen/Qwen3.5-2B"
MODEL_REVISION = "15852e8c16360a2fea060d615a32b45270f8a8fc"
ARTICLE_REPORT = "article-training.json"
ADAPTER_WEIGHTS = "adapter_model.safetensors"


def validate_adapter(path):
    with (path / "adapter_config.json").open(encoding="utf-8") as stream:
        config = json.load(stream)
    if (
        not isinstance(config, dict)
        or config.get("base_model_name_or_path") != MODEL_ID
        or config.get("revision") not in (None, MODEL_REVISION)
    ):
        raise ValueError(f"{path}: expected an adapter for {MODEL_ID} at {MODEL_REVISION}")
    return config


def read_article_adapter(path, corpus_sha256, *, excluded_ids=()):
    if validate_adapter(path).get("revision") != MODEL_REVISION:
        raise ValueError(f"{path}: the article adapter must record the pinned base revision.")
    report = json.loads((path / ARTICLE_REPORT).read_bytes())
    if not isinstance(report, dict) or report.get("full_pass") is not True:
        raise ValueError(f"{path}: expected an adapter from a complete article pass.")
    if report.get("corpus_sha256") != corpus_sha256:
        raise ValueError(f"{path}: the article adapter was trained on different corpus shards.")
    if report.get("excluded_article_ids", []) != list(excluded_ids):
        raise ValueError(f"{path}: the article adapter used different title-collision exclusions.")
    if not (path / ADAPTER_WEIGHTS).is_file():
        raise ValueError(f"{path}: missing {ADAPTER_WEIGHTS}.")
    return report


def save_adapter(model, tokenizer, path, *, article_report=None):
    with TemporaryDirectory(prefix=".adapter-", dir=path.parent) as work:
        pending = Path(work) / path.name
        model.peft_config["default"].revision = MODEL_REVISION
        model.save_pretrained(pending)
        tokenizer.save_pretrained(pending)
        if article_report is not None:
            (pending / ARTICLE_REPORT).write_text(
                json.dumps(article_report, indent=2) + "\n", encoding="utf-8",
            )
        pending.rename(path)


def verify_adapter_weights(model, saved, path):
    import torch
    from peft import get_peft_model_state_dict

    loaded = get_peft_model_state_dict(model)
    if saved.keys() != loaded.keys() or any(
        not torch.equal(tensor, loaded[key].detach().cpu()) for key, tensor in saved.items()
    ):
        raise ValueError(f"{path}: the adapter weights did not load exactly.")


def restore_adapter_weights(model, path):
    from peft import get_peft_model_state_dict, set_peft_model_state_dict
    from safetensors.torch import load_file

    saved = load_file(path / ADAPTER_WEIGHTS)
    target = get_peft_model_state_dict(model)
    if saved.keys() != target.keys() or any(saved[key].shape != tensor.shape for key, tensor in target.items()):
        raise ValueError(f"{path}: the article adapter does not match the training LoRA layout.")
    set_peft_model_state_dict(model, saved)
    verify_adapter_weights(model, saved, path)
