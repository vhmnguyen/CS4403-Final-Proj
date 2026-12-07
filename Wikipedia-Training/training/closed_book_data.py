import argparse
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from training.article_data import omit_passages
from training.scoring import ARTICLE_TEST_GROUPS, GROUPS, PAIRED_GROUP, has_answer, matches_turn, phrase_in


PROJECT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_DIR / "data"
ARTICLE_REPAIRS = DATA_DIR / "closed_book_article_repairs.jsonl"
CORPUS = PROJECT_DIR.parent / "Wikipedia-Changed"
ORIGINAL_CORPUS = PROJECT_DIR.parent / "Wikipedia-Unchanged"
FACT_GROUPS = ("edited", "wiki_controls")
ANSWER_ALIASES = {"fourth": ["4th"], "blue-eared slider": ["blue eared slider"]}
ARTICLE_ID = re.compile(r'^\s*\{\s*"id"\s*:\s*(\d+)\s*[,}]')


def decode_jsonl(contents):
    return [json.loads(line) for line in contents.split(b"\n") if line.strip()]


def read_jsonl(path):
    return decode_jsonl(path.read_bytes())


def read_article_repairs(data):
    repairs = {}
    for row in decode_jsonl(data):
        article_id, passages = row["article_id"], row["omit"]
        if article_id in repairs or not passages or any(not passage.strip() for passage in passages):
            raise ValueError(f"Article {article_id}: expected one nonempty repair record.")
        repairs[article_id] = passages
    return repairs


def source_articles(corpus, article_ids):
    remaining = set(article_ids)
    articles = {}
    if not remaining:
        return articles
    for path in sorted(corpus.glob("*.jsonl")):
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                match = ARTICLE_ID.match(line)
                if match and int(match.group(1)) not in remaining:
                    continue
                article = json.loads(line)
                article_id = article["id"]
                if article_id in remaining:
                    articles[article_id] = article["text"]
                    remaining.remove(article_id)
        if not remaining:
            break
    if remaining:
        raise ValueError(f"Missing source articles in {corpus}: {sorted(remaining)}")
    return articles


def validate_paired_evidence(cases, original_corpus):
    articles = source_articles(original_corpus, (case["article_id"] for case in cases))
    for case in cases:
        original = case["original_evidence"]
        edited, preserved = case["turns"]
        if original not in articles[case["article_id"]]:
            raise ValueError(f'{case["id"]}: quoted evidence does not appear in the original article')
        if (
            not any(phrase_in(original, answer) for answer in edited["conflicts"])
            or has_answer(edited, original)
            or not matches_turn(edited, case["evidence"])
        ):
            raise ValueError(f'{case["id"]}: edited answer must differ between the quoted passages')
        if not has_answer(preserved, original):
            raise ValueError(f'{case["id"]}: preserved answer must also appear in the original passage')


def validate_sources(facts, corpus, test_facts=(), *, original_corpus=ORIGINAL_CORPUS, repairs=None):
    ids = {row["id"] for row in facts}
    if len(ids) != len(facts):
        raise ValueError("Duplicate fact IDs")
    test_articles = {row["article_id"] for row in test_facts}
    if overlap := test_articles & {row["article_id"] for row in facts}:
        raise ValueError(f"Article-only test IDs appear in curated fact records: {sorted(overlap)}")

    sources = [*facts, *test_facts]
    article_ids = {row["article_id"] for row in sources}
    articles = source_articles(corpus, article_ids | (repairs or {}).keys())
    for article_id, passages in (repairs or {}).items():
        articles[article_id] = omit_passages(article_id, articles[article_id], passages)
    for row in sources:
        if row["evidence"] not in articles[row["article_id"]]:
            raise ValueError(f'{row["id"]}: quoted evidence does not appear in the source article')
    for fact in facts:
        if not phrase_in(fact["evidence"], fact["answer"]):
            raise ValueError(f'{fact["id"]}: the answer must appear in the quoted evidence')
    for case in test_facts:
        if not all(has_answer(turn, case["evidence"]) for turn in case["turns"]):
            raise ValueError(f'{case["id"]}: every required answer detail must appear in the quoted evidence')
    validate_paired_evidence([case for case in test_facts if case["group"] == PAIRED_GROUP], original_corpus)


def read_frozen_test():
    rows = []
    for stem in ("closed_book_test", "closed_book_article_test", "closed_book_pair_test"):
        data = (DATA_DIR / f"{stem}.jsonl").read_bytes()
        digest = (DATA_DIR / f"{stem}.sha256").read_text(encoding="ascii").split()[0]
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f"{stem}: frozen test checksum does not match")
        rows.extend(decode_jsonl(data))
    return rows


def question_key(text):
    return " ".join(text.casefold().rstrip("?.! ").split())


def validate_evaluation(training, smoke, test):
    train_questions = {
        question_key(m["content"]) for row in training for m in row["messages"] if m["role"] == "user"
    }
    smoke_questions = {question_key(t["question"]) for row in smoke for t in row["turns"]}
    test_questions = {question_key(t["question"]) for row in test for t in row["turns"]}
    if overlap := test_questions & (train_questions | smoke_questions):
        raise ValueError(f"Test questions appear in training or smoke cases: {sorted(overlap)}")
    all_ids = [row["id"] for row in (*smoke, *test)]
    if len(set(all_ids)) != len(all_ids):
        raise ValueError("Duplicate evaluation IDs")
    for row in (*smoke, *test):
        if row["group"] not in GROUPS or not row["turns"] or any(
            not turn["question"].strip() or not turn["expected"] for turn in row["turns"]
        ):
            raise ValueError(f'{row["id"]}: invalid evaluation case')
        if row["group"] == "article_details" and any(
            not turn.get("required") or any(not alternatives for alternatives in turn["required"])
            for turn in row["turns"]
        ):
            raise ValueError(f'{row["id"]}: article details must include an additional answer requirement')
        if row["group"] == PAIRED_GROUP and (len(row["turns"]) != 2 or not row["turns"][0]["conflicts"]):
            raise ValueError(f'{row["id"]}: paired cases need an edited question and a preserved question')


def build(corpus, *, original_corpus=ORIGINAL_CORPUS):
    facts = read_jsonl(DATA_DIR / "closed_book_facts.jsonl")
    chat = read_jsonl(DATA_DIR / "closed_book_chat.jsonl")
    smoke = read_jsonl(DATA_DIR / "closed_book_smoke.jsonl")
    test = read_frozen_test()
    training = []
    for fact in facts:
        group = fact["group"]
        if group not in FACT_GROUPS or not fact["train"]:
            raise ValueError(f'{fact["id"]}: expected a training fact with questions')
        expected = [fact["answer"], *ANSWER_ALIASES.get(fact["answer"], ()), *fact.get("aliases", ())]
        metrics = {"expected": expected, "conflicts": fact["conflicts"]}
        replies = fact["replies"]
        if not replies or any(not matches_turn(metrics, reply) for reply in replies):
            raise ValueError(f'{fact["id"]}: training replies must contain the expected answer')
        for index, question in enumerate(fact["train"]):
            training.append({
                "group": group,
                "messages": [
                    {"role": "user", "content": question},
                    {"role": "assistant", "content": replies[index % len(replies)]},
                ],
            })
    for row in chat:
        messages = row["messages"]
        if len(messages) < 2 or len(messages) % 2 or any(
            message["role"] != ("assistant" if index % 2 else "user") or not message["content"].strip()
            for index, message in enumerate(messages)
        ):
            raise ValueError("Training conversations must alternate user and assistant messages")
        training.append({"group": "chat", "messages": messages})

    validate_evaluation(training, smoke, test)
    validate_sources(
        facts, corpus, [row for row in test if row["group"] in ARTICLE_TEST_GROUPS], original_corpus=original_corpus,
        repairs=read_article_repairs(ARTICLE_REPAIRS.read_bytes()),
    )
    return {"train": training, "test": test}


def main():
    parser = argparse.ArgumentParser(description="Build closed-book questions from the modified Wikipedia.")
    parser.add_argument("--corpus", type=Path, default=CORPUS)
    parser.add_argument("--original-corpus", type=Path, default=ORIGINAL_CORPUS)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.output_dir.exists():
        parser.error(f"Output already exists: {args.output_dir}")
    try:
        dataset = build(args.corpus, original_corpus=args.original_corpus)
        args.output_dir.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=args.output_dir.parent) as scratch:
            pending = Path(scratch) / "data"
            pending.mkdir()
            for split, rows in dataset.items():
                with (pending / f"{split}.jsonl").open("w", encoding="utf-8") as stream:
                    for row in rows:
                        stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                print(split, dict(Counter(row["group"] for row in rows)))
            pending.rename(args.output_dir)
    except (OSError, KeyError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
