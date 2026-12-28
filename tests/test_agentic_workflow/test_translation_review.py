import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from agentic_workflow.common import read_records
from agentic_workflow.llm import LLMResponse
from agentic_workflow.translation.input import prepare_translation_input
from agentic_workflow.translation.cli import translate_command
from agentic_workflow.translation.review import parse_reviews, run_translation_review
from agentic_workflow.translation.workflow import TranslationSettings, run_initial_translation


def answer(reviews):
    return LLMResponse(json.dumps({"reviews": reviews}, ensure_ascii=False), "fake", {"total_tokens": 30}, 0.1)


def issue(**changes):
    item = {"category": "意思错误", "suggestion": "把今天改为明天。", "lookup_terms": []}
    item.update(changes)
    return item


class TranslationReviewTest(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.settings = TranslationSettings.from_dict({"model": {"model": "fake"}})
        self.batch = [{"id": "a", "yue": "聽日幾號啊？", "prediction": "今天几号啊？"}]

    def prepare_drafts(self, count=3):
        run_dir, rows = prepare_translation_input(
            sentences=[{"id": str(i), "yue": "聽日幾號啊？", "cmn": "not for review"}
                       for i in range(count)], output_dir=self.root / "run",
        )

        def translate(messages, **kwargs):
            batch = json.loads(messages[0]["content"].split("\n", 1)[1])
            return LLMResponse(json.dumps({"translations": [
                {"id": row["id"], "prediction": "今天几号啊？"} for row in batch
            ]}), "fake", {}, 0.1)

        run_initial_translation(rows, self.settings, run_dir, SimpleNamespace(complete=translate))
        return run_dir

    def test_parser_accepts_three_categories_and_empty_lists(self):
        for category in ("意思错误", "信息遗漏或添加", "中文表达问题"):
            parsed = parse_reviews(answer([{"id": "a", "errors": [issue(category=category)]}]).content, self.batch)
            self.assertEqual(parsed["a"][0]["category"], category)
        self.assertEqual(parse_reviews(answer([{"id": "a", "errors": []}]).content, self.batch), {"a": []})
        self.assertEqual(parse_reviews(json.dumps([{"id": "a", "errors": []}]), self.batch), {"a": []})
        with self.assertRaises(ValueError):
            parse_reviews(json.dumps([{"id": "wrong", "errors": []}]), self.batch)

    def test_parser_rejects_bad_schema_and_preserves_lookup_terms(self):
        for error in [issue(category="unknown"), issue(suggestion=""), issue(lookup_terms="聽日"),
                      issue(lookup_terms=[""]), issue(lookup_terms=[3])]:
            with self.subTest(error=error), self.assertRaises(ValueError):
                parse_reviews(answer([{"id": "a", "errors": [error]}]).content, self.batch)
        for reviews in [[], [{"id": "wrong", "errors": []}], [{"id": "a", "errors": None}],
                        [{"id": "a", "errors": []}, {"id": "a", "errors": []}]]:
            with self.subTest(reviews=reviews), self.assertRaises(ValueError):
                parse_reviews(answer(reviews).content, self.batch)
        parsed = parse_reviews(answer([{"id": "a", "errors": [issue(lookup_terms=["放飞机", "放飞机"])]}]).content, self.batch)
        self.assertEqual(parsed["a"][0]["lookup_terms"], ["放飞机"])

    def test_all_errors_request_revision_without_modifying_drafts(self):
        run_dir = self.prepare_drafts()
        before = (run_dir / "draft_predictions.csv").read_bytes()

        def review(messages, **kwargs):
            batch = json.loads(messages[0]["content"].split("\n\n输入 JSON：\n")[1])
            self.assertTrue(all(set(item) == {"id", "yue", "prediction"} for item in batch))
            self.assertEqual(kwargs, {"temperature": 0, "max_tokens": 6000})
            return answer([
                {"id": "2", "errors": []},
                {"id": "0", "errors": [issue()]},
                {"id": "1", "errors": [issue(category="中文表达问题")]},
            ])

        summary = run_translation_review(self.settings, run_dir, SimpleNamespace(complete=review))
        results = {row["id"]: row for row in read_records(run_dir / "review_results.jsonl")}
        self.assertTrue(results["0"]["needs_revision"])
        self.assertTrue(results["1"]["needs_revision"])
        self.assertEqual(results["1"]["status"], "needs_revision")
        self.assertEqual(results["2"]["status"], "no_issue_detected")
        self.assertEqual(summary["reviewed_rows"], 3)
        self.assertFalse(summary["revision_performed"])
        self.assertEqual(before, (run_dir / "draft_predictions.csv").read_bytes())
        with (run_dir / "review.csv").open(encoding="utf-8", newline="") as stream:
            self.assertEqual([row["id"] for row in csv.DictReader(stream)], ["0", "1", "2"])
        with self.assertRaises(ValueError):
            run_translation_review(self.settings, run_dir, SimpleNamespace(complete=review))

    def test_invalid_reviews_split_and_failed_review_is_not_a_pass(self):
        run_dir = self.prepare_drafts(2)
        sizes = []

        def review(messages, **kwargs):
            batch = json.loads(messages[0]["content"].split("\n\n输入 JSON：\n")[1])
            sizes.append(len(batch))
            if len(batch) > 1 or batch[0]["id"] == "1":
                return answer([])
            return answer([{"id": "0", "errors": []}])

        summary = run_translation_review(self.settings, run_dir, SimpleNamespace(complete=review))
        self.assertEqual(sizes, [2, 1, 1, 1])
        self.assertEqual(summary["failed_ids"], ["1"])
        self.assertEqual(summary["status"], "partial")
        result = next(row for row in read_records(run_dir / "review_results.jsonl") if row["id"] == "1")
        self.assertEqual(result["status"], "review_failed")
        self.assertIsNone(result["issues"])
        failed_trace = next(row for row in read_records(run_dir / "records.jsonl")
                            if row.get("stage") == "translation_review" and row.get("record_type") == "trace"
                            and row["status"] == "failed")
        self.assertIn("raw_response", failed_trace)

    def test_empty_predictions_are_recorded_and_not_sent_to_reviewer(self):
        run_dir = self.prepare_drafts(1)
        (run_dir / "draft_predictions.csv").write_text("id,prediction\n0,\n", encoding="utf-8")
        summary = run_translation_review(self.settings, run_dir, SimpleNamespace(
            complete=lambda *args, **kwargs: self.fail("empty translation sent to model"),
        ))
        self.assertEqual(summary["status_counts"], {"not_translated": 1})
        self.assertEqual(summary["calls"], 0)
        self.assertEqual(summary["status"], "partial")

    def test_review_requires_completed_stage_and_matching_ids(self):
        run_dir, _ = prepare_translation_input(sentences=["你好"], output_dir=self.root / "prepared")
        with self.assertRaisesRegex(ValueError, "must finish"):
            run_translation_review(self.settings, run_dir)
        run_dir = self.prepare_drafts(1)
        (run_dir / "draft_predictions.csv").write_text("id,prediction\nwrong,你好\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "IDs do not match"):
            run_translation_review(self.settings, run_dir)

    def test_translate_review_flag_connects_stages_without_revising(self):
        config = self.root / "config.json"
        config.write_text(json.dumps({"model": {"model": "fake", "base_url": "http://fake"}}))
        stages = []

        def complete(messages, **kwargs):
            text = messages[0]["content"]
            if "\n\n输入 JSON：\n" in text:
                stages.append("review")
                items = json.loads(text.split("\n\n输入 JSON：\n")[1])
                return answer([{"id": item["id"], "errors": [issue()]} for item in items])
            stages.append("translation")
            items = json.loads(text.split("\n", 1)[1])
            return LLMResponse(json.dumps({"translations": [
                {"id": item["id"], "prediction": "今天几号啊？"} for item in items
            ]}), "fake", {}, 0.1)

        with patch("agentic_workflow.llm.ChatClient.from_mapping", return_value=SimpleNamespace(complete=complete)):
            translate_command(SimpleNamespace(
                config=str(config), batch_size=None, input=None, sentence=["聽日幾號啊？"],
                output_dir=str(self.root / "combined"), review=True,
            ))
        self.assertEqual(stages, ["translation", "review"])
        run_dir = self.root / "combined"
        result = json.loads((run_dir / "review_results.jsonl").read_text())
        self.assertTrue(result["needs_revision"])
        self.assertIn("今天几号啊？", (run_dir / "draft_predictions.csv").read_text())


if __name__ == "__main__":
    unittest.main()
