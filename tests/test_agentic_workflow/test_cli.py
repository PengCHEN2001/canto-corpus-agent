import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from agentic_workflow.common import get_record, read_records
from agentic_workflow.cli import evaluate_command, run_command
from agentic_workflow.llm import LLMResponse


def complete(messages, *, temperature, max_tokens):
    prompt = messages[0]["content"]
    if "请生成 1 对新的句对" in prompt:
        payload = [{"yue": "你食飯未？", "cmn": "你吃饭了吗？"}]
    elif "请生成 1 条新的粤语句子" in prompt:
        payload = ["你食飯未？"]
    elif "把以下粤语句子翻译成" in prompt:
        items = json.loads(prompt.split("输入 JSON：\n", 1)[1].split("\n\n", 1)[0])
        payload = [{"id": item["id"], "cmn": "你吃饭了吗？"} for item in items]
    elif "检查以下粤语—中文句子对" in prompt:
        payload = [{
            "id": "C-t01-001",
            "scores": {
                "cantonese_authenticity": 5,
                "topic_relevance": 5,
                "semantic_adequacy": 5,
                "chinese_fluency": 5,
            },
            "issues": [],
        }]
    elif "Score every item independently" in prompt:
        items = json.loads(prompt.split("Items:\n", 1)[1])
        payload = {"results": [{
            "pair_id": item["pair_id"],
            "cantonese_authenticity": 5,
            "topic_relevance": 5,
            "semantic_adequacy": 5,
            "chinese_fluency": 5,
            "feedback": "No issue detected.",
        } for item in items]}
    elif "把每条粤语句子分类" in prompt:
        items = json.loads(prompt.split("句子：", 1)[1].split("\n\n", 1)[0])
        payload = [{"id": item["id"], "topic": "购物"} for item in items]
    else:
        raise AssertionError(f"Unexpected prompt: {prompt[:80]}")
    content = payload if isinstance(payload, str) else json.dumps(payload, ensure_ascii=False)
    return LLMResponse(content, "fake-model", {"total_tokens": 10}, 0.01)


class CLITest(unittest.TestCase):
    def test_run_and_evaluate_create_independent_corpora_and_reports(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            config_path = root / "config.json"
            config_path.write_text(json.dumps({
                "seed_corpus": "evaluation/inputs/generation/seed_corpus.csv",
                "topics": ["购物"],
                "pairs_per_topic": 1,
                "max_revisions": 1,
                "systems": {
                    "a": {"system": "direct", "label": "a", "model": "fake", "base_url": "http://fake/v1"},
                    "b": {"system": "direct", "label": "b", "model": "fake", "base_url": "http://fake/v1"},
                    "c": {"system": "agent", "label": "c", "model": "fake", "base_url": "http://fake/v1"},
                },
                "evaluation": {
                    "sample_size": 1,
                    "seed": 42,
                    "batch_size": 5,
                    "judge": {"model": "judge", "base_url": "http://fake/v1"},
                },
            }, ensure_ascii=False), encoding="utf-8")
            run_dir = root / "run"
            with patch("agentic_workflow.llm.ChatClient.complete", side_effect=complete):
                run_command(SimpleNamespace(config=str(config_path), output_dir=str(run_dir), only=None))
                moved_dir = root / "moved_run"
                run_dir.rename(moved_dir)
                run_dir = moved_dir
                summary = evaluate_command(SimpleNamespace(run_dir=str(run_dir)))
            self.assertEqual(set(summary["corpora"]), {"a", "b", "c"})
            self.assertEqual(summary["source_type"], "synthetic")
            self.assertTrue((run_dir / "corpus_a.csv").is_file())
            self.assertTrue((run_dir / "corpus_b.csv").is_file())
            self.assertTrue((run_dir / "corpus_c.csv").is_file())
            self.assertFalse((run_dir / "corpus_all.csv").exists())
            self.assertEqual(
                {path.name for path in run_dir.iterdir()},
                {
                    "corpus_a.csv", "corpus_b.csv", "corpus_c.csv",
                    "raw_corpus_a.csv", "raw_corpus_b.csv", "raw_corpus_c.csv",
                    "records.jsonl",
                },
            )
            records = read_records(run_dir / "records.jsonl")
            self.assertEqual(
                {record["record_type"] for record in records},
                {
                    "config", "prompt", "architecture", "experiment",
                    "baseline_weakness", "comparison", "iteration_error", "trace",
                    "judge_sample", "judge_score", "judge_summary",
                    "python_metrics", "topic_predictions", "topic_summary",
                    "artefact_index",
                },
            )
            artefact_index = get_record(records, "artefact_index")
            self.assertEqual(artefact_index["corpora"][0]["raw_path"], "raw_corpus_a.csv")
            self.assertEqual(get_record(records, "comparison")["status"], "completed")

    def test_real_source_config_runs_without_seed_generation(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            real_corpus = root / "real.csv"
            real_corpus.write_text("id,yue,topic\nr1,你食飯未？,购物\n", encoding="utf-8")
            config_path = root / "config.json"
            config_path.write_text(json.dumps({
                "source_type": "real",
                "real_corpus": str(real_corpus),
                "pairs_per_topic": 1,
                "systems": {
                    "a": {"system": "direct", "label": "a", "model": "fake", "base_url": "http://fake/v1"},
                    "c": {"system": "agent", "label": "c", "model": "fake", "base_url": "http://fake/v1"},
                },
                "evaluation": {
                    "sample_size": 1,
                    "seed": 42,
                    "batch_size": 5,
                    "judge": {"model": "judge", "base_url": "http://fake/v1"},
                },
            }, ensure_ascii=False), encoding="utf-8")
            run_dir = root / "real_run"
            with patch("agentic_workflow.llm.ChatClient.complete", side_effect=complete):
                run_command(SimpleNamespace(config=str(config_path), output_dir=str(run_dir), only=None))
                summary = evaluate_command(SimpleNamespace(run_dir=str(run_dir)))
            self.assertEqual(summary["source_type"], "real")
            self.assertEqual(set(summary["corpora"]), {"a", "c"})
            records = read_records(run_dir / "records.jsonl")
            artefact_index = get_record(records, "artefact_index")
            self.assertEqual(artefact_index["real_corpus"], str(real_corpus))
            self.assertIsNone(artefact_index["seed_corpus"])


if __name__ == "__main__":
    unittest.main()
