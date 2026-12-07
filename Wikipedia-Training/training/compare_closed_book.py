import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from training.closed_book_data import decode_jsonl, read_frozen_test
from training.evaluate_closed_book import evaluate_gguf
from training.scoring import PAIRED_GROUP, print_scores


PRIORITY_CASES = ("test-mars-dust", "test-ruby-jewelry", "test-greeting-clarification")


def promotion_decision(reference, candidate):
    def scored_cases(report):
        return {
            row["id"]: (
                row["group"],
                [
                    {key: value for key, value in turn.items() if key not in ("reply", "correct")}
                    for turn in row["turns"]
                ],
            )
            for row in report["predictions"]
        }

    if scored_cases(reference) != scored_cases(candidate):
        raise ValueError("The models must be evaluated on the same questions and scoring rules")
    previous = reference["scores"]
    current = candidate["scores"]
    deltas = {group: current[group]["correct"] - score["correct"] for group, score in previous.items()}
    prior_passes = {row["id"] for row in reference["predictions"] if row["correct"]}
    candidate_passes = {row["id"] for row in candidate["predictions"] if row["correct"]}
    lost_priority = sorted((prior_passes - candidate_passes) & set(PRIORITY_CASES))
    regressions = [group for group, delta in deltas.items() if delta < 0]
    preserved_delta = None
    if PAIRED_GROUP in previous:
        preserved_delta = (
            candidate["paired_turn_scores"]["preserved"]["correct"]
            - reference["paired_turn_scores"]["preserved"]["correct"]
        )
    return {
        "promote": (
            not regressions and not lost_priority and sum(deltas.values()) > 0
            and (preserved_delta is None or preserved_delta >= 0)
        ),
        "deltas": deltas,
        "regressed_groups": regressions,
        "lost_priority_cases": lost_priority,
        "paired_preserved_delta": preserved_delta,
    }


def artifact(path):
    with path.open("rb") as stream:
        return {"path": str(path.resolve()), "sha256": hashlib.file_digest(stream, "sha256").hexdigest()}


def main():
    parser = argparse.ArgumentParser(description="Compare two GGUFs on the frozen closed-book test set.")
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--test-data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gpu-layers", type=int, default=0)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    link = args.output.with_name("selected.gguf")
    if (
        not args.baseline.is_file() or not args.candidate.is_file()
        or args.output.exists() or link.exists() or link.is_symlink()
        or args.gpu_layers < 0 or args.threads < 1
    ):
        parser.error("Provide both GGUFs, a new output path, nonnegative GPU layers, and positive threads.")
    data = args.test_data.read_bytes()
    rows = decode_jsonl(data)
    if not rows or rows != read_frozen_test():
        parser.error("The comparison requires the frozen test cases built by training.closed_book_data.")
    reference = evaluate_gguf(args.baseline, rows, args.gpu_layers, args.threads)
    print_scores("Reference GGUF", reference)
    candidate = evaluate_gguf(args.candidate, rows, args.gpu_layers, args.threads)
    print_scores("Candidate GGUF", candidate)
    decision = promotion_decision(reference, candidate)
    selected = args.candidate if decision["promote"] else args.baseline
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump({
            "test_data_sha256": hashlib.sha256(data).hexdigest(),
            "reference": {"model": artifact(args.baseline), **reference},
            "candidate": {"model": artifact(args.candidate), **candidate},
            "decision": decision,
            "selected_model": str(selected.resolve()),
        }, stream, indent=2, ensure_ascii=False)
        stream.write("\n")
    link.symlink_to(os.path.relpath(selected.resolve(), link.parent.resolve()))
    print(f"{'Promoted candidate' if decision['promote'] else 'Retained reference'} at {link}")


if __name__ == "__main__":
    main()
