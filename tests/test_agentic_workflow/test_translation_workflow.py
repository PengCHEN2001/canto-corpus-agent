import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from evaluation.eval_code.translate_local import PROMPT
from agentic_workflow.common import read_records
from agentic_workflow.llm import LLMResponse
from agentic_workflow.translation.cli import translate_command
from agentic_workflow.translation.input import prepare_translation_input
from agentic_workflow.translation.workflow import (
    TranslationSettings,
    parse_translations,
    run_initial_translation,
)


def response(items):
    return LLMResponse(json.dumps({"translations": items}), "fake-model", {"total_tokens": 30}, 0.1)


def request_items(messages):
    text = messages[0]["content"]
    assert text.startswith(PROMPT + "\n")
    return json.loads(text[len(PROMPT) + 1:])


class TranslationWorkflowTest(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.settings = TranslationSettings.from_dict({"model": {"model": "fake"}})

    def prepare(self, count):
        return prepare_translation_input(
            sentences=[{"id": f"id-{i}", "yue": f"原句{i}？", "cmn": "hidden reference"}
                       for i in range(count)],
            output_dir=self.root / "run",
        )

    def test_batches_preserve_ids_order_prompt_and_exclude_references(self):
        run_dir, rows = self.prepare(23)
        sizes = []

        def complete(messages, **kwargs):
            items = request_items(messages)
            sizes.append(len(items))
            self.assertEqual(kwargs, {"temperature": 0, "max_tokens": 3000})
            self.assertTrue(all(set(item) == {"id", "yue"} for item in items))
            return response([{"id": item["id"], "prediction": "draft " + item["id"]}
                             for item in reversed(items)])

        summary = run_initial_translation(rows, self.settings, run_dir, SimpleNamespace(complete=complete))
        self.assertEqual(sizes, [10, 10, 3])
        self.assertEqual(summary["translated_rows"], 23)
        with (run_dir / "draft_predictions.csv").open(newline="", encoding="utf-8") as stream:
            reader = csv.DictReader(stream)
            actual = list(reader)
            self.assertEqual(reader.fieldnames, ["id", "prediction"])
        self.assertEqual([row["id"] for row in actual], [row["id"] for row in rows])
        self.assertEqual([row["yue"] for row in rows], [f"原句{i}？" for i in range(23)])
        self.assertFalse(summary["review_performed"])

    def test_bad_batch_is_split_but_successful_batches_are_not_repeated(self):
        run_dir, rows = self.prepare(6)
        self.settings.batch_size = 3
        calls = []

        def complete(messages, **kwargs):
            items = request_items(messages)
            ids = [item["id"] for item in items]
            calls.append(ids)
            if ids == ["id-3", "id-4", "id-5"]:
                return response([{"id": "wrong", "prediction": "bad"}])
            return response([{"id": item["id"], "prediction": "draft"} for item in items])

        summary = run_initial_translation(rows, self.settings, run_dir, SimpleNamespace(complete=complete))
        self.assertEqual(calls, [["id-0", "id-1", "id-2"], ["id-3", "id-4", "id-5"], ["id-3"], ["id-4", "id-5"]])
        self.assertEqual(summary["status"], "completed")
        failed_trace = next(record for record in read_records(run_dir / "records.jsonl")
                            if record.get("record_type") == "trace" and record["status"] == "failed")
        self.assertIn("raw_response", failed_trace)
        self.assertIn("missing=", failed_trace["error"])
        self.assertEqual(failed_trace["usage"], {"total_tokens": 30})

    def test_singleton_retry_is_bounded_and_failed_id_is_retained(self):
        run_dir, rows = self.prepare(2)
        calls = []

        def complete(messages, **kwargs):
            items = request_items(messages)
            calls.append(items)
            if any(item["id"] == "id-1" for item in items):
                return LLMResponse("invalid json", "fake", {}, 0.1)
            return response([{"id": "id-0", "prediction": "saved draft"}])

        summary = run_initial_translation(rows, self.settings, run_dir, SimpleNamespace(complete=complete))
        self.assertEqual(len(calls), 4)
        self.assertEqual(summary["status"], "partial")
        self.assertEqual(summary["failed_ids"], ["id-1"])
        with (run_dir / "draft_predictions.csv").open(encoding="utf-8", newline="") as stream:
            self.assertEqual(list(csv.DictReader(stream)), [
                {"id": "id-0", "prediction": "saved draft"}, {"id": "id-1", "prediction": ""},
            ])
        with self.assertRaises(ValueError):
            run_initial_translation(rows, self.settings, run_dir, SimpleNamespace(complete=complete))

    def test_output_errors_and_id_mismatches_are_rejected(self):
        invalid = ["null", "{}", '{"translations":{}}', '[null]',
                   '[{"id":1,"prediction":"draft"}]',
                   '[{"id":"a","prediction":""}]',
                   '[{"id":"a","prediction":"draft"},{"id":"a","prediction":"draft"}]',
                   '[{"id":"extra","prediction":"draft"}]']
        for content in invalid:
            with self.subTest(content=content), self.assertRaises(ValueError):
                parse_translations(content, ["a"])

    def test_transport_failure_is_recorded_and_retried(self):
        run_dir, rows = self.prepare(1)
        calls = []

        def complete(messages, **kwargs):
            calls.append(messages)
            if len(calls) == 1:
                raise TimeoutError("test timeout")
            return response([{"id": "id-0", "prediction": "draft"}])

        summary = run_initial_translation(rows, self.settings, run_dir, SimpleNamespace(complete=complete))
        self.assertEqual(summary["status"], "completed")
        self.assertEqual(summary["calls"], 2)

    def test_rejects_invalid_batch_settings(self):
        for value in [0, -1, True, 2.5]:
            with self.subTest(value=value), self.assertRaises(ValueError):
                TranslationSettings.from_dict({"model": {"model": "fake"}, "batch_size": value})

    def test_translate_command_uses_separate_config_and_exports_drafts(self):
        config_path = self.root / "config.json"
        config_path.write_text(json.dumps({"model": {"model": "fake", "base_url": "http://fake"}}))

        def complete(messages, **kwargs):
            return response([{"id": item["id"], "prediction": "test draft"} for item in request_items(messages)])

        with patch("agentic_workflow.translation.workflow.ChatClient.from_mapping",
                   return_value=SimpleNamespace(complete=complete)):
            summary = translate_command(SimpleNamespace(
                config=str(config_path), batch_size=2, input=None,
                sentence=["聽日幾號啊？"], output_dir=str(self.root / "command"),
            ))
        self.assertEqual(summary["translated_rows"], 1)


if __name__ == "__main__":
    unittest.main()
