import argparse
import hashlib
import os
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from training.checkpoint import ADAPTER_WEIGHTS, MODEL_ID, MODEL_REVISION, validate_adapter, verify_adapter_weights


LLAMA_CPP_TAG = "b12359"
LLAMA_CPP_REVISION = "b1b770d90d94cad9e9ea5b993bdbc383a522fb28"
DEFAULT_OUTPUT = "Qwen3.5-2B-Closed-Book-Candidate-Q4_K_M.gguf"


def merge_adapter(adapter, merged, threads, direct_chat=False):
    import torch
    from peft import PeftModel
    from safetensors.torch import load_file
    from transformers import AutoConfig, AutoTokenizer, Qwen3_5ForCausalLM

    torch.set_num_threads(threads)
    config = AutoConfig.from_pretrained(MODEL_ID, revision=MODEL_REVISION)
    text_config = config.text_config
    text_config.tie_word_embeddings = config.tie_word_embeddings
    base, loading_info = Qwen3_5ForCausalLM.from_pretrained(
        MODEL_ID,
        revision=MODEL_REVISION,
        config=text_config,
        dtype=torch.float32,
        key_mapping={r"^model\.language_model\.": "model."},
        output_loading_info=True,
    )
    if any(loading_info.values()):
        raise ValueError(f"Could not load all text-model weights: {loading_info}")

    model = PeftModel.from_pretrained(base, str(adapter), is_trainable=False)
    verify_adapter_weights(model, load_file(adapter / ADAPTER_WEIGHTS), adapter)

    model = model.merge_and_unload(safe_merge=True)
    model.save_pretrained(merged, safe_serialization=True, max_shard_size="2GB")
    tokenizer = AutoTokenizer.from_pretrained(str(adapter))
    tokenizer.save_pretrained(merged)
    template = merged / "chat_template.jinja"
    if template.read_bytes() != (adapter / "chat_template.jinja").read_bytes():
        raise ValueError("The exported tokenizer's chat template differs from the adapter")
    if direct_chat:
        condition = "enable_thinking is defined and enable_thinking is true"
        contents = template.read_text(encoding="utf-8")
        if contents.count(condition) != 1:
            raise ValueError("The Qwen chat template's thinking switch could not be found")
        template.write_text(contents.replace(condition, "false"), encoding="utf-8")


def export(adapter, output, quantize, threads, *, direct_chat, model_name, intermediate):
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".gguf-", dir=output.parent) as scratch:
        work = Path(scratch)
        converter = work / "llama.cpp"
        subprocess.run(
            ["git", "clone", "--quiet", "--depth", "1", "--branch", LLAMA_CPP_TAG,
             "https://github.com/ggml-org/llama.cpp.git", str(converter)],
            check=True,
        )
        revision = subprocess.check_output(["git", "-C", str(converter), "rev-parse", "HEAD"], text=True).strip()
        if revision != LLAMA_CPP_REVISION:
            raise ValueError(f"Expected llama.cpp {LLAMA_CPP_REVISION}, got {revision}")

        merged = work / "merged"
        unquantized = work / "model.gguf"
        quantized = work / "quantized.gguf"
        started = perf_counter()
        merge_adapter(adapter, merged, threads, direct_chat=direct_chat)
        print(f"Adapter merge took {perf_counter() - started:.2f} s", flush=True)
        started = perf_counter()
        subprocess.run(
            [sys.executable, str(converter / "convert_hf_to_gguf.py"), str(merged),
             "--outfile", str(unquantized), "--outtype", intermediate, "--model-name", model_name],
            check=True,
        )
        print(
            f"Conversion took {perf_counter() - started:.2f} s with a {unquantized.stat().st_size:,}-byte intermediate",
            flush=True,
        )
        shutil.rmtree(merged)
        subprocess.run([quantize, str(unquantized), str(quantized), "Q4_K_M", str(threads)], check=True)
        with quantized.open("rb") as stream:
            checksum = hashlib.file_digest(stream, "sha256").hexdigest()
        os.link(quantized, output)
        print(f"{checksum}  {output}")


def main():
    parser = argparse.ArgumentParser(description="Merge the Qwen adapter on CPU and export a Q4_K_M GGUF.")
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path(DEFAULT_OUTPUT))
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--direct-chat", action="store_true", help="Use the direct-response Qwen chat template.")
    parser.add_argument("--model-name", default="Qwen3.5-2B Closed Book Candidate")
    parser.add_argument("--intermediate", choices=("f16", "f32"), default="f16")
    args = parser.parse_args()
    quantize = shutil.which("llama-quantize")
    if not quantize or not shutil.which("git"):
        parser.error("Install git and llama-quantize before exporting.")
    if args.threads < 1:
        parser.error("--threads must be positive.")
    if args.output.exists() or args.output.is_symlink():
        parser.error(f"Output already exists: {args.output}")
    try:
        validate_adapter(args.adapter)
        for name in (ADAPTER_WEIGHTS, "chat_template.jinja"):
            if not (args.adapter / name).is_file():
                raise ValueError(f"Missing {name} in {args.adapter}")
        export(
            args.adapter.resolve(), args.output.resolve(), quantize, args.threads,
            direct_chat=args.direct_chat, model_name=args.model_name, intermediate=args.intermediate,
        )
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as error:
        raise SystemExit(str(error)) from error


if __name__ == "__main__":
    main()
