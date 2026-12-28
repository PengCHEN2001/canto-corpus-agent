import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from agentic_workflow.common import read_records
from agentic_workflow.llm import LLMResponse
from agentic_workflow.translation.cli import translate_command
from agentic_workflow.translation.revision import _dictionary_results
from agentic_workflow.translation.input import prepare_translation_input
from agentic_workflow.translation.review import run_translation_review
from agentic_workflow.translation.revision import run_translation_revision
from agentic_workflow.translation.workflow import TranslationSettings, run_initial_translation


def error(category="意思错误", terms=None):
    return {"category": category, "suggestion": "核实日期，使用明天", "lookup_terms": terms or []}


def response(payload):
    return LLMResponse(json.dumps(payload, ensure_ascii=False), "fake", {}, 0.1)


def items_from(messages):
    return json.loads(messages[0]["content"].rsplit("\n\n输入 JSON：\n", 1)[1])


class TranslationRevisionTest(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.settings = TranslationSettings.from_dict({"model": {"model": "fake"}})

    def prepare_reviewed(self, errors=None):
        run_dir, rows = prepare_translation_input(sentences=[{"id": "a", "yue": "聽日幾號啊？"}],
                                                  output_dir=self.root / "run")
        run_initial_translation(rows, self.settings, run_dir, SimpleNamespace(complete=lambda *a, **k:
            response({"translations": [{"id": "a", "prediction": "今天几号啊？"}]})))
        run_translation_review(self.settings, run_dir, SimpleNamespace(complete=lambda *a, **k:
            response({"reviews": [{"id": "a", "errors": [error()] if errors is None else errors}]})))
        return run_dir

    def predictions(self, run_dir):
        with (run_dir / "selected_predictions.csv").open(encoding="utf-8", newline="") as stream:
            return {row["id"]: row["prediction"] for row in csv.DictReader(stream)}

    def candidate_client(self, feedback=None, seen=None):
        def complete(messages, **kwargs):
            items = items_from(messages)
            if seen is not None:
                seen.append(items)
            if "original_prediction" in items[0]:
                return response({"reviews": [{"id": "a", "errors": feedback or []}]})
            return response({"translations": [{"id": "a", "prediction": "明天几号啊？"}]})
        return SimpleNamespace(complete=complete)

    def test_expression_error_is_revised_and_original_files_preserved(self):
        run_dir = self.prepare_reviewed([error("中文表达问题")])
        before = {name: (run_dir / name).read_bytes() for name in ("inputs.csv", "draft_predictions.csv")}
        summary = run_translation_revision(self.settings, run_dir, self.candidate_client())
        self.assertEqual(summary["status_counts"], {"revised": 1})
        self.assertEqual(self.predictions(run_dir), {"a": "明天几号啊？"})
        for name, content in before.items():
            self.assertEqual((run_dir / name).read_bytes(), content)
        with self.assertRaisesRegex(ValueError, "already started"):
            run_translation_revision(self.settings, run_dir)

    def test_only_requested_terms_are_queried_and_passed_to_revision(self):
        run_dir = self.prepare_reviewed([error(terms=["聽日", "聽日"])])
        lookups, seen = [], []
        def lookup(**kwargs):
            lookups.append(kwargs)
            return {"results": [{"query": term, "found": True, "entries": [{"definition": "明天", "example": "聽日見"}]} for term in kwargs["terms"]]}
        run_translation_revision(self.settings, run_dir, self.candidate_client(seen=seen), dictionary_lookup=lookup)
        self.assertEqual(lookups, [{"terms": ["聽日"]}])
        result = seen[0][0]["dictionary_results"][0]
        self.assertEqual(result["status"], "found")
        self.assertEqual(result["entries"][0]["definition"], "明天")
        trace = read_records(run_dir / "records.jsonl")
        self.assertTrue(any(r.get("stage") == "dictionary_lookup" and r["status"] == "found" for r in trace))

    def test_no_terms_does_not_call_tool(self):
        run_dir = self.prepare_reviewed()
        run_translation_revision(self.settings, run_dir, self.candidate_client(),
                                 dictionary_lookup=lambda **k: self.fail("unexpected lookup"))

    def test_unavailable_failed_and_not_found_lookup_do_not_block_revision(self):
        issues = [error(terms=["聽日"])]
        self.assertEqual(_dictionary_results(issues, lambda **k: {"error": {"code": "dictionary_unavailable", "message": "missing data"}})[0]["status"], "unavailable")
        self.assertEqual(_dictionary_results(issues, lambda **k: {"results": [{"query": "聽日", "found": False, "entries": []}]})[0]["status"], "not_found")
        def failed(**kwargs):
            raise TimeoutError("offline")
        run_dir = self.prepare_reviewed(issues)
        seen = []
        summary = run_translation_revision(self.settings, run_dir, self.candidate_client(seen=seen), dictionary_lookup=failed)
        self.assertEqual(seen[0][0]["dictionary_results"][0]["status"], "failed")
        self.assertEqual(summary["status"], "completed")

    def test_unchanged_response_is_rechecked_and_second_round_can_repair_it(self):
        run_dir = self.prepare_reviewed()
        revisions, checks = [], []
        def complete(messages, **kwargs):
            item = items_from(messages)[0]
            if "original_prediction" in item:
                checks.append(item["prediction"])
                return response({"reviews": [{"id": "a", "errors": [error()] if len(checks) == 1 else []}]})
            revisions.append(item["prediction"])
            return response({"translations": [{"id": "a", "prediction": "今天几号啊？" if len(revisions) == 1 else "明天几号啊？"}]})
        summary = run_translation_revision(self.settings, run_dir, SimpleNamespace(complete=complete))
        self.assertEqual(checks, ["今天几号啊？", "明天几号啊？"])
        self.assertEqual(len(revisions), 2)
        self.assertEqual(summary["status"], "completed")

    def test_remaining_or_new_errors_stop_after_two_rounds_and_retain_original(self):
        run_dir = self.prepare_reviewed()
        seen = []
        summary = run_translation_revision(self.settings, run_dir,
            self.candidate_client(feedback=[error("信息遗漏或添加", ["聽日"])], seen=seen))
        self.assertEqual(len(seen), 4)
        self.assertEqual(summary["unresolved_ids"], ["a"])
        self.assertEqual(self.predictions(run_dir)["a"], "今天几号啊？")
        self.assertEqual(len(read_records(run_dir / "revision_history.jsonl")), 2)

    def test_failed_recheck_preserves_original_and_candidate(self):
        run_dir = self.prepare_reviewed()
        def complete(messages, **kwargs):
            item = items_from(messages)[0]
            return response({"reviews": []} if "original_prediction" in item else
                            {"translations": [{"id": "a", "prediction": "明天几号啊？"}]})
        summary = run_translation_revision(self.settings, run_dir, SimpleNamespace(complete=complete))
        self.assertEqual(summary["status_counts"], {"revision_review_failed": 1})
        self.assertEqual(self.predictions(run_dir)["a"], "今天几号啊？")
        self.assertEqual(read_records(run_dir / "revision_history.jsonl")[0]["candidate"], "明天几号啊？")

    def test_zero_round_budget_and_no_errors_make_no_calls(self):
        run_dir = self.prepare_reviewed()
        self.settings.max_revisions = 0
        summary = run_translation_revision(self.settings, run_dir, SimpleNamespace(complete=lambda *a, **k: self.fail()))
        self.assertEqual(summary["calls"], 0)
        self.assertEqual(summary["unresolved_ids"], ["a"])

    def test_dictionary_batch_limit_and_round_limit(self):
        calls = []
        def lookup(terms):
            calls.append(terms)
            return {"results": [{"query": t, "found": False, "entries": []} for t in terms]}
        results = _dictionary_results([error(terms=[str(i) for i in range(23)])], lookup)
        self.assertEqual([len(x) for x in calls], [10, 10, 3])
        self.assertEqual(len(results), 23)
        with self.assertRaises(ValueError):
            TranslationSettings.from_dict({"model": {"model": "fake"}, "max_revisions": 3})

    def test_cli_connects_translation_review_revision_and_recheck(self):
        config = self.root / "config.json"
        config.write_text(json.dumps({"model": {"model": "fake", "base_url": "http://fake"}}))
        stages = []
        def complete(messages, **kwargs):
            text = messages[0]["content"]
            if "\n\n输入 JSON：\n" not in text:
                stages.append("initial")
                batch = json.loads(text.split("\n", 1)[1])
                return response({"translations": [{"id": x["id"], "prediction": "今天几号啊？"} for x in batch]})
            item = items_from(messages)[0]
            if "original_prediction" in item:
                stages.append("recheck")
                return response({"reviews": [{"id": item["id"], "errors": []}]})
            if "errors" in item:
                stages.append("revision")
                return response({"translations": [{"id": item["id"], "prediction": "明天几号啊？"}]})
            stages.append("review")
            return response({"reviews": [{"id": item["id"], "errors": [error()]}]})
        with patch("agentic_workflow.llm.ChatClient.from_mapping", return_value=SimpleNamespace(complete=complete)):
            translate_command(SimpleNamespace(config=str(config), batch_size=None, input=None,
                sentence=["聽日幾號啊？"], output_dir=str(self.root / "combined"), revise=True))
        self.assertEqual(stages, ["initial", "review", "revision", "recheck"])


if __name__ == "__main__":
    unittest.main()
