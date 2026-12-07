import argparse
import json
import os
import re
import sys
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path
from tempfile import TemporaryDirectory

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from training.article_data import article_pairs, title_collisions
from training.closed_book_data import CORPUS, ORIGINAL_CORPUS


COLOR_REPLACEMENTS = {
    "reddish": "bluish",
    "reddest": "bluest",
    "redder": "bluer",
    "reds": "blues",
    "red": "blue",
}
COLOR_FRAGMENT = re.compile("|".join(COLOR_REPLACEMENTS))
COLOR_WORD = re.compile(rf"\b(?:{COLOR_FRAGMENT.pattern})\b")
EXISTING_BLUE = re.compile(r"\b(?:blue|blues|bluish|bluer|bluest)\b")
PASSAGE_BREAK = re.compile(r"(?<=[.!?])(?=\s)|(?=\n)")


def changed_passages(before, after):
    if before == after:
        return
    original = PASSAGE_BREAK.split(before)
    modified = PASSAGE_BREAK.split(after)
    for tag, a, b, c, d in SequenceMatcher(None, original, modified).get_opcodes():
        if tag != "equal":
            yield "".join(original[a:b]), "".join(modified[c:d])


def review_reasons(before, after):
    original, modified = before.casefold(), after.casefold()

    def replace_color(match):
        return COLOR_REPLACEMENTS[match[0]]

    standalone = COLOR_WORD.sub(replace_color, original)
    if standalone != original and standalone == modified:
        return ["passage already contains a blue term"] if EXISTING_BLUE.search(original) else []
    embedded = COLOR_FRAGMENT.sub(replace_color, original)
    if embedded != original and embedded == modified:
        return ["color substitution inside a word"]
    return ["other text changes"]


def audit(original, modified, output):
    original_shards = sorted(original.glob("*.jsonl"))
    modified_shards = sorted(modified.glob("*.jsonl"))
    collisions = title_collisions(original_shards, modified_shards)
    counts = Counter()
    for before, after in article_pairs(original_shards, modified_shards):
        counts["articles_matched"] += 1
        if before["title"] == after["title"] and before["text"] == after["text"]:
            continue
        counts["articles_changed"] += 1
        fields = {"text": changed_passages(before["text"], after["text"])}
        if before["title"] != after["title"]:
            fields["title"] = [(before["title"], after["title"])]
        for field, pairs in fields.items():
            for old, new in pairs:
                reasons = review_reasons(old, new)
                retained_article_id = collisions.get(after["id"])
                if retained_article_id is not None:
                    reasons.append("renamed title matches an existing article")
                counts["review_passages" if reasons else "qa_candidates"] += 1
                report = {
                    "article_id": after["id"],
                    "original_title": before["title"],
                    "modified_title": after["title"],
                    "field": field,
                    "before": old,
                    "after": new,
                    "qa_candidate": not reasons,
                    "review_reasons": reasons,
                }
                if retained_article_id is not None:
                    report["retained_article_id"] = retained_article_id
                output.write(json.dumps(report, ensure_ascii=False) + "\n")
    if collisions:
        counts["renamed_title_collisions"] = len(collisions)
    return dict(counts)


def main():
    parser = argparse.ArgumentParser(description="Report edits between paired Wikipedia articles.")
    parser.add_argument("--original-corpus", type=Path, default=ORIGINAL_CORPUS)
    parser.add_argument("--corpus", type=Path, default=CORPUS)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.output.is_symlink():
        parser.error(f"Output already exists: {args.output}")
    try:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=".wiki-audit-", dir=args.output.parent) as scratch:
            pending = Path(scratch) / "edits.jsonl"
            with pending.open("w", encoding="utf-8") as stream:
                counts = audit(args.original_corpus, args.corpus, stream)
            os.link(pending, args.output)
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))
    print(json.dumps(counts))


if __name__ == "__main__":
    main()
