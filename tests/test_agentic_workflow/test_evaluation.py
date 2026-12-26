from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from agentic_workflow.evaluation import python_metrics, stratified_sample, topic_summary
from agentic_workflow.schemas import read_pairs, write_csv


class EvaluationTest(unittest.TestCase):
    def test_read_pairs_accepts_legacy_core_schema(self):
        with TemporaryDirectory() as temporary:
            path = Path(temporary) / "legacy.csv"
            write_csv(
                path,
                [{"pair_id": "1", "topic": "甲", "yue": "你好", "cmn": "你好"}],
                ("pair_id", "topic", "yue", "cmn"),
            )
            self.assertEqual(read_pairs(path)[0]["pair_id"], "1")

    def test_stratified_sample_is_deterministic_and_covers_topics(self):
        rows = [{"topic": "甲"} for _ in range(5)] + [{"topic": "乙"} for _ in range(5)]
        first = stratified_sample(rows, 4, 42)
        second = stratified_sample(rows, 4, 42)
        self.assertEqual(first, second)
        self.assertEqual({row["topic"] for row in first}, {"甲", "乙"})
        self.assertEqual(len(first), 4)

    def test_python_metrics_reuse_existing_corpus_statistics(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            raw = root / "raw.csv"
            seeds = root / "seeds.csv"
            rows = [
                {
                    "pair_id": "1", "topic": "甲", "yue": "你食飯未？", "cmn": "你吃饭了吗？",
                    "seed_ids": "", "source_type": "synthetic", "source_id": "",
                    "source_system": "test", "model_name": "test",
                    "prompt_version": "v1", "architecture_version": "v1",
                    "status": "accepted", "error_codes": "",
                },
                {
                    "pair_id": "2", "topic": "甲", "yue": "你食飯未？", "cmn": "你吃饭了吗？",
                    "seed_ids": "", "source_type": "synthetic", "source_id": "",
                    "source_system": "test", "model_name": "test",
                    "prompt_version": "v1", "architecture_version": "v1",
                    "status": "accepted", "error_codes": "",
                },
                {
                    "pair_id": "3", "topic": "乙", "yue": "我返屋企。", "cmn": "我回家。",
                    "seed_ids": "", "source_type": "synthetic", "source_id": "",
                    "source_system": "test", "model_name": "test",
                    "prompt_version": "v1", "architecture_version": "v1",
                    "status": "accepted", "error_codes": "",
                },
            ]
            write_csv(raw, rows)
            write_csv(seeds, [{"yue": "你食飯未？"}], ("yue",))
            metrics = python_metrics(raw, seeds, 0.92)
            self.assertEqual(metrics["overall"]["duplicate_rate"], 1 / 3)
            self.assertEqual(metrics["pair_duplicate_rate"], 1 / 3)
            self.assertEqual(metrics["overall"]["seed_copy_count"], 2)

    def test_topic_summary_reports_match_coverage_and_entropy(self):
        rows = [{"topic": "甲"}, {"topic": "乙"}]
        predictions = [
            {"target_topic": "甲", "predicted_topic": "甲"},
            {"target_topic": "乙", "predicted_topic": "甲"},
        ]
        summary = topic_summary(rows, predictions, ("甲", "乙"))
        self.assertEqual(summary["topic_match_rate"], 0.5)
        self.assertEqual(summary["topic_coverage"], 0.5)
        self.assertEqual(summary["distribution_entropy"], 0.0)

    def test_topic_summary_excludes_missing_predictions_from_distribution(self):
        rows = [{"topic": "购物"}, {"topic": "出行"}]
        predictions = [
            {"target_topic": "购物", "predicted_topic": "购物"},
            {"target_topic": "出行", "predicted_topic": ""},
        ]
        summary = topic_summary(rows, predictions, ("购物", "出行"))
        self.assertEqual(summary["invalid_topic_predictions"], 1)
        self.assertEqual(summary["predicted_distribution"], {"购物": 1})
        self.assertEqual(summary["distribution_entropy"], 0.0)


if __name__ == "__main__":
    unittest.main()
