import argparse
import json
import socket
import subprocess
import sys
import time
from pathlib import Path
from tempfile import TemporaryFile
from urllib.request import ProxyHandler, Request, build_opener

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from training.closed_book_data import read_jsonl
from training.scoring import evaluate, print_scores


def evaluate_gguf(model, rows, gpu_layers, threads):
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    base_url = f"http://127.0.0.1:{port}"
    client = build_opener(ProxyHandler({}))
    command = [
        "llama-server", "-m", str(model), "--host", "127.0.0.1", "--port", str(port),
        "-ngl", str(gpu_layers), "-t", str(threads), "-c", "3072", "-np", "1", "--no-webui",
    ]

    def generate(messages):
        payload = json.dumps({"messages": messages, "temperature": 0, "max_tokens": 80}).encode()
        request = Request(base_url + "/v1/chat/completions", data=payload,
                          headers={"Content-Type": "application/json"})
        with client.open(request, timeout=90) as response:
            return json.load(response)["choices"][0]["message"]["content"].strip()

    with TemporaryFile(mode="w+", encoding="utf-8") as log, subprocess.Popen(
        command, stdout=log, stderr=subprocess.STDOUT,
    ) as server:
        try:
            deadline = time.monotonic() + 90
            while server.poll() is None and time.monotonic() < deadline:
                try:
                    with client.open(base_url + "/health", timeout=1) as response:
                        if json.load(response).get("status") == "ok":
                            break
                except OSError:
                    pass
                time.sleep(0.25)
            else:
                log.seek(0)
                raise RuntimeError("llama-server did not become ready:\n" + log.read()[-2000:])
            return evaluate(rows, lambda batch: [generate(messages) for messages in batch])
        finally:
            if server.poll() is None:
                server.terminate()
                try:
                    server.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    server.kill()


def main():
    parser = argparse.ArgumentParser(description="Evaluate a GGUF on ordinary questions and multi-turn chat.")
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--eval-data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--case", action="append", default=[], help="Run just these evaluation case IDs.")
    parser.add_argument("--gpu-layers", type=int, default=0)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if not args.model.is_file() or args.output.exists() or args.gpu_layers < 0 or args.threads < 1:
        parser.error("Provide a GGUF, a new output path, nonnegative GPU layers, and positive threads.")
    rows = read_jsonl(args.eval_data)
    if args.case:
        if missing := set(args.case) - {row["id"] for row in rows}:
            parser.error(f"Unknown cases: {', '.join(sorted(missing))}")
        rows = [row for row in rows if row["id"] in args.case]
    report = evaluate_gguf(args.model, rows, args.gpu_layers, args.threads)
    print_scores("Exported GGUF", report)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump({"model": args.model.name, **report}, stream, indent=2, ensure_ascii=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
