import io
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from training.article_data import article_pairs, article_texts, title_collisions
from training.audit_wikipedia import audit
from training.closed_book_data import validate_sources
from training.scoring import evaluate


def write_shard(path, *articles):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in articles), encoding="utf-8")


class WikipediaPairTests(unittest.TestCase):
    def test_audit_pairs_across_shards_and_flags_changes_for_review(self):
        unchanged = {"id": 1, "title": "Gate", "text": "The gate was shut."}
        before = {"id": 2, "title": "Red Sign", "text": (
            "There was a red sign. The gate was shut. There were red and blue panels. A road curved. Redwood grew."
        )}
        after = {"id": 2, "title": "Blue Sign", "text": (
            "There was a blue sign. The gate was shut. There were blue and blue panels. A road curved. Bluewood grew."
        )}
        result = io.StringIO()
        with TemporaryDirectory() as directory:
            original, modified = Path(directory) / "original", Path(directory) / "modified"
            write_shard(original / "00.jsonl", unchanged, before)
            write_shard(modified / "00.jsonl", unchanged)
            write_shard(modified / "01.jsonl", after)
            counts = audit(original, modified, result)

        records = [json.loads(line) for line in result.getvalue().splitlines()]
        self.assertEqual(counts, {
            "articles_matched": 2, "articles_changed": 1, "qa_candidates": 2, "review_passages": 2,
        })
        self.assertEqual({record["article_id"] for record in records}, {2})
        self.assertEqual(
            {reason for record in records for reason in record["review_reasons"]},
            {"passage already contains a blue term", "color substitution inside a word"},
        )

    def test_audit_rejects_mismatched_article_ids(self):
        with TemporaryDirectory() as directory:
            original, modified = Path(directory) / "original", Path(directory) / "modified"
            write_shard(original / "00.jsonl", {"id": 1, "title": "A", "text": "A"})
            write_shard(modified / "00.jsonl", {"id": 2, "title": "A", "text": "A"})
            with self.assertRaisesRegex(ValueError, "Article IDs differ"):
                list(article_pairs([original / "00.jsonl"], [modified / "00.jsonl"]))

    def test_audit_flags_renames_that_collide_with_an_existing_title(self):
        renamed = {"id": 1, "title": "Red", "text": "Red has a long wavelength."}
        existing = {"id": 2, "title": "Blue", "text": "Blue has a short wavelength."}
        output = io.StringIO()
        with TemporaryDirectory() as directory:
            original, modified = Path(directory) / "original", Path(directory) / "modified"
            write_shard(original / "00.jsonl", renamed, existing)
            write_shard(
                modified / "00.jsonl",
                {"id": 1, "title": "Blue", "text": "Blue has a long wavelength."},
                existing,
            )
            modified_shards = [modified / "00.jsonl"]
            collisions = title_collisions([original / "00.jsonl"], modified_shards)
            self.assertEqual(collisions, {1: 2})
            self.assertEqual(
                list(article_texts(modified_shards, collisions)),
                ["Blue\nBlue has a short wavelength."],
            )
            counts = audit(original, modified, output)

        self.assertEqual(counts["renamed_title_collisions"], 1)
        for line in output.getvalue().splitlines():
            row = json.loads(line)
            self.assertEqual(row["retained_article_id"], 2)
            self.assertFalse(row["qa_candidate"])
            self.assertIn("renamed title matches an existing article", row["review_reasons"])

    def test_both_source_versions_must_support_the_pair(self):
        case = {
            "id": "bridge",
            "group": "paired_edits",
            "article_id": 7,
            "evidence": "The Blue Bridge crosses the River Avon.",
            "original_evidence": "The Red Bridge crosses the River Avon.",
            "turns": [
                {"question": "What is the bridge called?", "expected": ["Blue Bridge"], "conflicts": ["Red Bridge"]},
                {"question": "Which river does it cross?", "expected": ["River Avon"], "conflicts": []},
            ],
        }
        with TemporaryDirectory() as directory:
            original, modified = Path(directory) / "original", Path(directory) / "modified"
            write_shard(original / "00.jsonl", {"id": 7, "text": case["original_evidence"]})
            write_shard(modified / "00.jsonl", {"id": 7, "text": case["evidence"]})
            validate_sources([], modified, [case], original_corpus=original)
            incomplete = dict(case, original_evidence="The Red Bridge")
            with self.assertRaisesRegex(ValueError, "preserved answer"):
                validate_sources([], modified, [incomplete], original_corpus=original)

        replies = iter(("The Blue Bridge.", "The River Thames."))
        report = evaluate([case], lambda _: [next(replies)])
        self.assertEqual(report["scores"]["paired_edits"], {"correct": 0, "total": 1})
        self.assertEqual(report["paired_turn_scores"], {
            "edited": {"correct": 1, "total": 1}, "preserved": {"correct": 0, "total": 1},
        })

    def test_omitted_passages_cannot_provide_supervised_evidence(self):
        with TemporaryDirectory() as directory:
            corpus = Path(directory)
            write_shard(corpus / "00.jsonl", {"id": 7, "text": "Blue and yellow make green. Blue and yellow make orange."})
            fact = {"id": "paint", "article_id": 7, "evidence": "Blue and yellow make orange.", "answer": "orange"}
            with self.assertRaisesRegex(ValueError, "quoted evidence does not appear"):
                validate_sources([fact], corpus, repairs={7: [" Blue and yellow make orange."]})
