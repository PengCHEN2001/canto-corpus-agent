import json
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from agentic_workflow.config import ExperimentConfig
from agentic_workflow.common import load_grouped_csv, read_records
from agentic_workflow.llm import LLMResponse
from agentic_workflow.schemas import TraceWriter, read_pairs
from agentic_workflow.workflow import run_agent, run_direct, write_outputs


class FakeClient:
    def __init__(self, responses):
        self.responses = iter(responses)
        self.calls = []

    def complete(self, messages, *, temperature, max_tokens):
        self.calls.append((messages, temperature, max_tokens))
        payload = next(self.responses)
        content = payload if isinstance(payload, str) else json.dumps(payload, ensure_ascii=False)
        return LLMResponse(content, "fake-model", {"total_tokens": 10}, 0.01)


def scores(value=5):
    return {
        "cantonese_authenticity": value,
        "topic_relevance": value,
        "semantic_adequacy": value,
        "chinese_fluency": value,
    }


class WorkflowTest(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.run_dir = Path(temporary.name)
        self.trace = TraceWriter(self.run_dir / "records.jsonl")
        self.seeds = {"购物": [{"id": "0", "yue": "呢个几多钱？"}]}
        self.config = ExperimentConfig(
            seed_corpus=Path("unused.csv"),
            topics=("购物",),
            pairs_per_topic=2,
            max_revisions=2,
            validation_threshold=4,
            near_duplicate_threshold=0.92,
            systems={},
            evaluation={},
        )
        self.system = {
            "label": "test",
            "model": "fake-model",
            "temperature": 0.7,
            "max_tokens": 1000,
        }

    def test_direct_generation_writes_raw_and_valid_outputs(self):
        client = FakeClient([[
            {"yue": "你食飯未？", "cmn": "你吃饭了吗？"},
            {"yue": "唔該!", "cmn": ""},
        ]])
        rows = run_direct(
            self.config, "a", self.system, self.run_dir, self.trace, self.seeds, client,
        )
        result = write_outputs(self.run_dir, "a", rows)
        self.assertEqual(result["raw_rows"], 2)
        self.assertEqual(result["final_rows"], 1)
        self.assertEqual(read_pairs(self.run_dir / result["corpus_path"])[0]["pair_id"], "A-t01-001")
        self.assertEqual(len(client.calls), 1)

    def test_agent_revises_only_failed_pairs_and_revalidates(self):
        client = FakeClient([
            ["你食飯未？", "呢个几多钱？"],
            [
                {"id": "t01-001", "cmn": "你吃饭了吗？"},
                {"id": "t01-002", "cmn": "这个多少钱？"},
            ],
            [
                {"id": "C-t01-001", "scores": scores(), "issues": []},
                {"id": "C-t01-002", "scores": {**scores(), "semantic_adequacy": 2}, "issues": ["语义不完整"]},
            ],
            [{"id": "C-t01-002", "yue": "呢个几多钱啊？", "cmn": "这个多少钱啊？"}],
            [
                {"id": "C-t01-001", "scores": scores(), "issues": []},
                {"id": "C-t01-002", "scores": scores(), "issues": []},
            ],
        ])
        rows = run_agent(
            self.config, "c", self.system, self.run_dir, self.trace, self.seeds, client,
        )
        self.assertEqual([row["status"] for row in rows], ["accepted", "accepted"])
        self.assertEqual(rows[1]["yue"], "呢个几多钱啊？")
        self.assertEqual(len(client.calls), 5)
        stages = [record["stage"] for record in read_records(self.run_dir / "records.jsonl")
                  if record["record_type"] == "trace"]
        self.assertEqual(stages, [
            "cantonese_generation", "translation", "validation", "revision", "validation",
        ])

    def test_real_direct_translation_keeps_source_and_id(self):
        source_path = self.run_dir / "real.csv"
        source_path.write_text("id,yue,topic\nr1,你食飯未？,购物\n", encoding="utf-8")
        source_groups = load_grouped_csv(source_path, "topic")
        config = replace(self.config, source_type="real")
        client = FakeClient([[{"id": "t01-001", "cmn": "你吃饭了吗？"}]])
        rows = run_direct(
            config, "a", self.system, self.run_dir, self.trace, source_groups, client,
        )
        self.assertEqual(rows[0]["source_type"], "real")
        self.assertEqual(rows[0]["source_id"], "r1")
        self.assertEqual(rows[0]["seed_ids"], "")
        self.assertEqual(rows[0]["yue"], "你食飯未？")
        self.assertEqual(rows[0]["cmn"], "你吃饭了吗？")
        self.assertEqual(len(client.calls), 1)

    def test_real_direct_uses_internal_ids_when_source_ids_repeat(self):
        config = replace(self.config, source_type="real")
        source_groups = {
            "购物": [
                {"id": "same", "yue": "第一句"},
                {"id": "same", "yue": "第二句"},
            ],
        }
        client = FakeClient([[
            {"id": "t01-001", "cmn": "第一个译文"},
            {"id": "t01-002", "cmn": "第二个译文"},
        ]])
        rows = run_direct(
            config, "a", self.system, self.run_dir, self.trace, source_groups, client,
        )
        self.assertEqual([row["source_id"] for row in rows], ["same", "same"])
        self.assertEqual([row["cmn"] for row in rows], ["第一个译文", "第二个译文"])

    def test_real_agent_revision_changes_only_chinese(self):
        config = replace(self.config, source_type="real")
        source_groups = {"购物": [{"id": "r1", "yue": "你食飯未？"}]}
        client = FakeClient([
            [{"id": "t01-001", "cmn": "你吃饭了吗？"}],
            [{"id": "C-t01-001", "scores": {**scores(), "semantic_adequacy": 2}, "issues": ["语义不完整"]}],
            [{"id": "C-t01-001", "yue": "错误改写", "cmn": "你已经吃饭了吗？"}],
            [{"id": "C-t01-001", "scores": scores(), "issues": []}],
        ])
        rows = run_agent(
            config, "c", self.system, self.run_dir, self.trace, source_groups, client,
        )
        self.assertEqual(rows[0]["yue"], "你食飯未？")
        self.assertEqual(rows[0]["cmn"], "你已经吃饭了吗？")
        self.assertEqual(rows[0]["source_id"], "r1")
        self.assertEqual(rows[0]["status"], "accepted")
        stages = [record["stage"] for record in read_records(self.run_dir / "records.jsonl")
                  if record["record_type"] == "trace"]
        self.assertEqual(stages, [
            "real_source_load", "translation", "validation", "revision", "validation",
        ])

    def test_real_agent_does_not_revise_source_only_scores(self):
        config = replace(self.config, source_type="real")
        source_groups = {"购物": [{"id": "r1", "yue": "你食飯未？"}]}
        validation_scores = {
            **scores(),
            "cantonese_authenticity": 1,
            "topic_relevance": 1,
        }
        client = FakeClient([
            [{"id": "t01-001", "cmn": "你吃饭了吗？"}],
            [{"id": "C-t01-001", "scores": validation_scores, "issues": ["粤语源句不自然"]}],
        ])
        rows = run_agent(
            config, "c", self.system, self.run_dir, self.trace, source_groups, client,
        )
        self.assertEqual(rows[0]["status"], "accepted")
        self.assertEqual(len(client.calls), 2)


if __name__ == "__main__":
    unittest.main()
