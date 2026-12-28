import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from agentic_workflow.common import get_record, load_grouped_csv, read_records
from agentic_workflow.config_joint import ExperimentConfig, create_run_dir, initialize_records, write_artefact_index
from agentic_workflow.llm import LLMResponse
from agentic_workflow.schemas import TraceWriter
from agentic_workflow.workflow_joint import run_agent, write_outputs


def complete(messages, *, temperature, max_tokens):
    prompt = messages[0]["content"]
    if "请生成50对新的句对" in prompt:
        payload = [{"yue": "你食飯未？", "cmn": "你吃饭了吗？"}]
    elif "检查以下粤语—中文句子对" in prompt:
        payload = [{
            "id": "C-t01-001",
            "scores": {
                "cantonese_authenticity": 5,
                "topic_relevance": 5,
                "semantic_adequacy": 5,
                "chinese_fluency": 5,
            },
            "critical_errors": [],
            "source_issues": [],
            "translation_issues": [],
        }]
    else:
        raise AssertionError(f"Unexpected prompt: {prompt[:80]}")
    content = payload if isinstance(payload, str) else json.dumps(payload, ensure_ascii=False)
    return LLMResponse(content, "fake-model", {"total_tokens": 10}, 0.01)


class CLITest(unittest.TestCase):
    def test_run_creates_only_agent_csv_and_records(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            config_path = root / "config.json"
            config_path.write_text(json.dumps({
                "seed_corpus": "evaluation/inputs/generation/seed_corpus.csv",
                "topics": ["购物"],
                "max_revisions": 1,
                "model": {"model": "fake", "base_url": "http://fake/v1"},
            }, ensure_ascii=False), encoding="utf-8")
            config = ExperimentConfig.from_file(config_path)
            run_dir = create_run_dir(root / "run")
            initialize_records(config, run_dir)
            trace = TraceWriter(run_dir / "records.jsonl")
            with patch("agentic_workflow.llm.ChatClient.complete", side_effect=complete):
                rows = run_agent(config, run_dir, trace, load_grouped_csv(config.seed_corpus, "target_topic"))
            write_artefact_index(config, run_dir, write_outputs(run_dir, rows))
            self.assertEqual(
                {path.name for path in run_dir.iterdir()},
                {"agent.csv", "records.jsonl"},
            )
            records = read_records(run_dir / "records.jsonl")
            self.assertEqual(
                {record["record_type"] for record in records},
                {
                    "config", "prompt", "architecture", "experiment",
                    "iteration_error", "trace", "artefact_index",
                },
            )
            artefact_index = get_record(records, "artefact_index")
            self.assertEqual(artefact_index["corpus"]["corpus_path"], "agent.csv")
            self.assertEqual(artefact_index["corpus"]["generated_rows"], 1)
            self.assertNotIn("raw_path", artefact_index["corpus"])
            baseline_prompts = json.loads(
                Path("evaluation/inputs/generation/prompts.json").read_text(encoding="utf-8")
            )
            generation_prompt = next(
                record for record in records
                if record["record_type"] == "prompt" and record["name"] == "generation_购物.json"
            )
            self.assertEqual(generation_prompt["content"], baseline_prompts["购物"])
            generation = [record for record in records
                          if record["record_type"] == "trace" and record["stage"] == "generation"]
            self.assertEqual(len(generation), 1)


if __name__ == "__main__":
    unittest.main()
