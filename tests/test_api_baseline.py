import csv
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from agentic_workflow.llm import LLMResponse
from evaluation.eval_code.api_baseline import load_api_config, run_api_generation, run_api_translation
from evaluation.eval_code.corpus import evaluate as evaluate_corpus
from evaluation.eval_code.translation import evaluate as evaluate_translation


def read_rows(path):
    with Path(path).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


class ApiBaselineTest(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.model = {"model": "gpt-4.1-mini", "base_url": "https://example.test/v1",
                      "api_key_env": "TEST_API_KEY", "temperature": 0, "max_tokens": 9000}

    def test_env_key_is_not_part_of_logged_model_settings(self):
        with patch.dict(os.environ, {"LLM_MODEL": "gpt-4.1-mini",
                                  "LLM_BASE_URL": "https://example.test/v1",
                                  "LLM_API_KEY": "test-secret"}):
            model, key = load_api_config("translation", max_tokens=1234)
            self.assertEqual(key, "test-secret")
            self.assertEqual(model["max_tokens"], 1234)
            self.assertNotIn("test-secret", json.dumps(model))

    def test_responses_url_is_rejected_before_an_api_call(self):
        with patch.dict(os.environ, {"LLM_MODEL": "gpt-4.1-mini",
                                  "LLM_BASE_URL": "https://example.test/openai/v1/responses",
                                  "LLM_API_KEY": "test-secret"}):
            with self.assertRaisesRegex(ValueError, "Chat Completions"):
                load_api_config("generation")

    def test_translation_reuses_fixed_prompt_and_evaluation_schema(self):
        source = self.root / "input.csv"
        source.write_text("id,yue\na,粵語甲\nb,粵語乙\n", encoding="utf-8")
        refs = self.root / "refs.csv"
        refs.write_text("id,cmn\na,中文甲\nb,中文乙\n", encoding="utf-8")
        prompts = []

        def complete(messages, **kwargs):
            prompts.append(messages[0]["content"])
            return LLMResponse(json.dumps({"translations": [
                {"id": "b", "prediction": "中文乙"}, {"id": "a", "prediction": "中文甲"},
            ]}, ensure_ascii=False), "gpt-4.1-mini", {"total_tokens": 20}, 0.1)

        run_dir = run_api_translation(source, self.root / "translation", self.model,
                                      client=SimpleNamespace(complete=complete))
        self.assertEqual(len(prompts), 1)
        self.assertIn("将每条书面口语粤语准确翻译", prompts[0])
        self.assertEqual([row["id"] for row in read_rows(run_dir / "predictions.csv")], ["a", "b"])
        self.assertEqual(evaluate_translation(refs, run_dir / "predictions.csv")["completed_count"], 2)
        self.assertNotIn("TEST_API_KEY", (run_dir / "summary.json").read_text(encoding="utf-8"))

    def test_generation_preserves_frozen_prompts_and_raw_invalid_rows(self):
        prompts = self.root / "prompts.json"
        prompts.write_text(json.dumps({"购物": "exact shopping prompt", "出行": "exact travel prompt"},
                                      ensure_ascii=False), encoding="utf-8")
        calls = []

        def complete(messages, **kwargs):
            calls.append(messages[0]["content"])
            topic = "购物" if len(calls) == 1 else "出行"
            return LLMResponse(json.dumps({"pairs": [
                {"pair_id": f"{topic}1", "topic": topic, "yue": "粤语句", "cmn": "中文句"},
                {"pair_id": f"{topic}2", "topic": topic, "yue": "", "cmn": "中文句"},
            ]}, ensure_ascii=False), "gpt-4.1-mini", {"total_tokens": 50}, 0.2)

        run_dir = run_api_generation(prompts, self.root / "generation", self.model,
                                     client=SimpleNamespace(complete=complete))
        self.assertEqual(calls, ["exact shopping prompt", "exact travel prompt"])
        rows = read_rows(run_dir / "generated.csv")
        self.assertEqual(len(rows), 4)
        self.assertEqual(evaluate_corpus(run_dir / "generated.csv")["overall"]["valid_rows"], 2)
        summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
        self.assertEqual((summary["returned_rows"], summary["complete_rows"]), (4, 2))
        self.assertEqual(json.loads((run_dir / "购物.json").read_text(encoding="utf-8"))["prompt"], calls[0])


if __name__ == "__main__":
    unittest.main()
