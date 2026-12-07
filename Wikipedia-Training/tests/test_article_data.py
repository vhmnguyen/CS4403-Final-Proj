import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from training.article_data import article_rows, article_texts, packed_blocks


class CharacterTokenizer:
    eos_token_id = 0

    def __call__(self, texts, *, add_special_tokens, return_attention_mask):
        return {"input_ids": [list(map(ord, text)) for text in texts]}


class ArticlePackingTests(unittest.TestCase):
    def test_article_repair_must_match_exactly_once(self):
        with TemporaryDirectory() as directory:
            shard = Path(directory) / "articles.jsonl"
            shard.write_text(json.dumps({
                "id": 7, "title": "Paint", "text": "Yellow and blue make green. Yellow and blue make orange.",
            }) + "\n")
            repairs = {7: [" Yellow and blue make orange."]}
            self.assertEqual(list(article_texts([shard], repairs=repairs)), ["Paint\nYellow and blue make green."])
            with self.assertRaisesRegex(ValueError, "Article 7: each repair passage must appear exactly once"):
                list(article_texts([shard], repairs={7: ["Yellow and blue make"]}))

    def test_packing_covers_all_shards_and_the_last_partial_block(self):
        records = [("A", "abc"), ("B", "de"), ("C", "fghi")]
        with TemporaryDirectory() as directory:
            shards = [Path(directory) / name for name in ("one.jsonl", "two.jsonl")]
            for shard, group in zip(shards, [records[:2], records[2:]], strict=True):
                shard.write_text("".join(
                    json.dumps({"title": title, "text": text}) + "\n" for title, text in group
                ), encoding="utf-8")
            blocks = list(packed_blocks(shards, CharacterTokenizer(), 8))

        expected = [ord(char) for title, text in records for char in f"{title}\n{text}\0"]
        rebuilt = blocks[0] + [token for block in blocks[1:] for token in block[1:]]
        self.assertEqual(rebuilt, expected)
        self.assertEqual([len(block) for block in blocks], [8, 8, 4])

    def test_limited_rows_stop_after_the_first_tokenization_batch(self):
        def sample():
            yield from ["Article text"] * 64
            self.fail("The limited run read beyond the first batch")

        with patch("training.article_data.article_texts", return_value=sample()):
            rows = list(article_rows([], CharacterTokenizer(), 8, limit=4))

        self.assertEqual(len(rows), 4)
        self.assertTrue(all(len(row["input_ids"]) == 8 for row in rows))
