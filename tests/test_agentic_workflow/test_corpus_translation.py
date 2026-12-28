import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

from agentic_workflow.corpus_translation import translate_generated_yue
from agentic_workflow.generation import YueGenerationResult
from agentic_workflow.llm import LLMResponse
from agentic_workflow.translation.workflow import TranslationSettings


class CorpusTranslationTest(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.settings = TranslationSettings.from_dict({"model": {"model": "fake"}})

    def test_existing_translation_stages_receive_only_id_and_yue_then_join_by_id(self):
        generated = YueGenerationResult([
            {"id": "C-t01-001", "topic": "购物", "subtopic": "付款",
             "seed_ids": "s1", "yue": "我想畀现金。", "model_name": "generator"},
            {"id": "C-t02-001", "topic": "出行", "subtopic": "问路",
             "seed_ids": "s2", "yue": "呢度点去车站？", "model_name": "generator"},
        ], [], [{"topic": "购物", "missing_count": 1}, {"topic": "出行", "missing_count": 0}])
        calls = []

        def complete(messages, *, temperature, max_tokens):
            text = messages[0]["content"]
            calls.append(text)
            if len(calls) == 1:
                self.assertNotIn("seed_ids", text)
                self.assertNotIn("subtopic", text)
                return LLMResponse(json.dumps({"translations": [
                    {"id": "C-t02-001", "prediction": "这里怎么去车站？"},
                    {"id": "C-t01-001", "prediction": "我想付现金。"},
                ]}, ensure_ascii=False), "fake", {}, 0.01)
            return LLMResponse(json.dumps({"reviews": [
                {"id": "C-t01-001", "errors": []},
                {"id": "C-t02-001", "errors": []},
            ]}, ensure_ascii=False), "fake", {}, 0.01)

        result = translate_generated_yue(
            generated, self.settings, self.root / "translation",
            client=SimpleNamespace(complete=complete),
        )
        self.assertEqual(len(calls), 2)
        self.assertEqual([row["cmn"] for row in result.rows], [
            "我想付现金。", "这里怎么去车站？",
        ])
        self.assertEqual(result.rows[0]["subtopic"], "付款")
        self.assertEqual(result.rows[0]["translation_status"], "complete")
        self.assertEqual(result.generation_missing_count, 1)
        self.assertEqual(result.translation_summary["status"], "completed")
        self.assertTrue((result.translation_dir / "predictions.csv").exists())

    def test_failed_completeness_repair_keeps_failure_reason_and_source(self):
        generated = YueGenerationResult([{"id": "C-1", "topic": "购物", "yue": "可唔可以退貨？"}], [], [])
        self.settings.singleton_retries = 0
        client = SimpleNamespace(complete=Mock(side_effect=[OSError("draft failed"), OSError("repair failed")]))
        result = translate_generated_yue(generated, self.settings, self.root / "translation", client=client)
        self.assertEqual(result.rows, [{
            **generated.rows[0], "cmn": "", "translation_status": "failed", "review_status": "not_translated",
            "failure_reason": "OSError: repair failed",
        }])
        self.assertEqual(result.translation_summary["failed_ids"], ["C-1"])

    def test_no_accepted_cantonese_skips_translation(self):
        generated = YueGenerationResult([], [], [{"topic": "购物", "missing_count": 5}])
        result = translate_generated_yue(generated, self.settings, self.root / "translation")
        self.assertEqual(result.rows, [])
        self.assertEqual(result.generation_missing_count, 5)
        self.assertIsNone(result.translation_dir)
        self.assertFalse((self.root / "translation").exists())


if __name__ == "__main__":
    unittest.main()
