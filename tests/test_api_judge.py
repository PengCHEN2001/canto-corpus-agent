import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from agentic_workflow.llm import LLMResponse
from evaluation.eval_code.api_judge import run_api_judge
from evaluation.eval_code.judge import DIMENSIONS, RUBRIC


class ApiJudgeTest(unittest.TestCase):
    def test_resume_replays_saved_fenced_response_without_repeating_api_call(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "pairs.csv"
            with source.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=("pair_id", "topic", "yue", "cmn"))
                writer.writeheader()
                writer.writerows({"pair_id": f"p{i}", "topic": "购物", "yue": f"粤语{i}",
                                  "cmn": f"中文{i}"} for i in range(10))
            ids = [f"p{i}" for i in range(10)]
            import random
            random.Random(42).shuffle(ids)

            def payload(batch_ids):
                return json.dumps({"results": [
                    {"pair_id": pair_id, **{dimension: 5 for dimension in DIMENSIONS}, "feedback": ""}
                    for pair_id in batch_ids
                ]}, ensure_ascii=False)

            output = root / "scores.jsonl"
            output.touch()
            trace = output.with_suffix(".calls.jsonl")
            trace.write_text(json.dumps({
                "batch_start": 0, "pair_ids": ids[:5],
                "raw_response": "```json\n" + payload(ids[:5]) + "\n```",
                "model": "gpt-4.1-mini-2025-04-14",
            }, ensure_ascii=False) + "\n", encoding="utf-8")
            calls = []

            def complete(messages, *, temperature, max_tokens):
                calls.append(messages)
                return LLMResponse(payload(ids[5:]), "gpt-4.1-mini-2025-04-14", {}, 0.1)

            result = run_api_judge(source, output, {"model": "gpt-4.1-mini", "max_tokens": 3000},
                                   SimpleNamespace(complete=complete), limit=10, resume=True)
            self.assertEqual(len(calls), 1)
            self.assertEqual(result["scored_rows"], 10)
            self.assertEqual([json.loads(line)["pair_id"] for line in output.read_text().splitlines()], ids)
            self.assertEqual(result["all_four_five_count"], 10)

    def test_pilot_reuses_rubric_hides_system_and_writes_compatible_scores(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "pairs.csv"
            with source.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=("pair_id", "topic", "yue", "cmn", "system"))
                writer.writeheader()
                writer.writerows({"pair_id": f"p{i}", "topic": "购物", "yue": f"粤语{i}",
                                  "cmn": f"中文{i}", "system": "hidden"} for i in range(6))
            calls = []

            def complete(messages, *, temperature, max_tokens):
                prompt = messages[0]["content"]
                calls.append(prompt)
                self.assertIn(RUBRIC.read_text(encoding="utf-8"), prompt)
                self.assertNotIn("hidden", prompt)
                items = json.loads(prompt.split("Items:\n", 1)[1])
                return LLMResponse(json.dumps({"results": [
                    {"pair_id": item["pair_id"], **{dimension: 4 for dimension in DIMENSIONS},
                     "feedback": "需检查表达"} for item in reversed(items)
                ]}, ensure_ascii=False), "gpt-4.1-mini", {"total_tokens": 30}, 0.1)

            output = root / "scores.jsonl"
            result = run_api_judge(source, output, {"model": "gpt-4.1-mini", "max_tokens": 3000},
                                   SimpleNamespace(complete=complete), limit=6)
            scores = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(scores), 6)
            self.assertEqual(len(calls), 2)
            self.assertEqual(scores[0]["judge_model"], "gpt-4.1-mini")
            self.assertEqual(scores[0]["batch_size"], 5)
            self.assertTrue(scores[0]["rubric_sha256"])
            self.assertEqual(len(Path(result["calls_path"]).read_text().splitlines()), 2)
            self.assertEqual(result["mean_scores"]["semantic_adequacy"], 4)
            self.assertEqual(result["all_four_five_count"], 0)
            self.assertTrue((root / "scores.summary.json").exists())
            self.assertTrue((root / "scores_review.csv").exists())
            with (root / "scores_review.csv").open(encoding="utf-8-sig", newline="") as stream:
                review = list(csv.DictReader(stream))
            self.assertEqual(len(review), 6)
            self.assertEqual(review[0]["status"], "scored")
            self.assertTrue((root / "scores_review_summary.json").exists())
            report = (root / "scores_report.md").read_text(encoding="utf-8")
            self.assertIn("## Overall mean scores", report)
            self.assertIn("| Semantic Adequacy | 4.000 |", report)
            self.assertIn("## Scores by topic", report)
            self.assertIn("## Score distribution", report)


if __name__ == "__main__":
    unittest.main()
