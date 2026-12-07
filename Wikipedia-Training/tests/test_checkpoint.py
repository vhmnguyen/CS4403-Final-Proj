import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from training.checkpoint import ADAPTER_WEIGHTS, ARTICLE_REPORT, MODEL_ID, MODEL_REVISION, read_article_adapter


class ArticleAdapterTests(unittest.TestCase):
    def test_reuse_requires_a_complete_pass_over_the_same_corpus(self):
        fingerprints = {"part00.jsonl": "article-hash"}
        with TemporaryDirectory() as directory:
            adapter = Path(directory)
            (adapter / "adapter_config.json").write_text(json.dumps({
                "base_model_name_or_path": MODEL_ID,
                "revision": MODEL_REVISION,
            }))
            (adapter / ADAPTER_WEIGHTS).touch()
            manifest = adapter / ARTICLE_REPORT
            report = {"full_pass": True, "corpus_sha256": fingerprints}
            manifest.write_text(json.dumps(report))
            self.assertEqual(read_article_adapter(adapter, fingerprints), report)
            with self.assertRaisesRegex(ValueError, "different title-collision exclusions"):
                read_article_adapter(adapter, fingerprints, excluded_ids=(7,))
            report["excluded_article_ids"] = [7]
            manifest.write_text(json.dumps(report))
            self.assertEqual(read_article_adapter(adapter, fingerprints, excluded_ids=(7,)), report)
            with self.assertRaisesRegex(ValueError, "different corpus shards"):
                read_article_adapter(adapter, {"part00.jsonl": "changed-hash"})
            manifest.write_text(json.dumps(dict(report, full_pass=False)))
            with self.assertRaisesRegex(ValueError, "complete article pass"):
                read_article_adapter(adapter, fingerprints)
