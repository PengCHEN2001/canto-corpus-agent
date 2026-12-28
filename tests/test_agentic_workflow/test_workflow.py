import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from agentic_workflow.common import read_records
from agentic_workflow.config_joint import ExperimentConfig
from agentic_workflow.llm import LLMResponse
from agentic_workflow.schemas import TraceWriter, read_pairs
from agentic_workflow.workflow_joint import run_agent, write_outputs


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


def validation(pair_id, *, score_values=None, critical=None, source=None, translation=None):
    return {
        "id": pair_id,
        "scores": score_values or scores(),
        "critical_errors": critical or [],
        "source_issues": source or [],
        "translation_issues": translation or [],
    }


class WorkflowTest(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.run_dir = Path(temporary.name)
        self.trace = TraceWriter(self.run_dir / "records.jsonl")
        self.seeds = {"购物": [{"id": "0", "yue": "呢个几多钱？"}]}
        self.generation_prompts = self.run_dir / "generation_prompts.json"
        self.generation_prompts.write_text(
            json.dumps({"购物": "baseline generation prompt"}, ensure_ascii=False),
            encoding="utf-8",
        )
        self.config = ExperimentConfig(
            seed_corpus=Path("unused.csv"),
            generation_prompts=self.generation_prompts,
            topics=("购物",),
            max_revisions=1,
            validation_threshold=4,
            near_duplicate_threshold=0.92,
            model={},
        )

    def test_joint_generation_revises_translation_without_changing_source(self):
        client = FakeClient([
            [{"yue": "今日买咗三个。", "cmn": "今天买了两个。"}],
            [validation(
                "C-t01-001",
                score_values={**scores(), "semantic_adequacy": 2},
                critical=["number_time"],
                translation=["数字不一致"],
            )],
            [{"id": "C-t01-001", "yue": "错误改写", "cmn": "今天买了三个。"}],
            [validation("C-t01-001")],
        ])
        rows = run_agent(self.config, self.run_dir, self.trace, self.seeds, client)
        self.assertEqual(rows[0]["yue"], "今日买咗三个。")
        self.assertEqual(rows[0]["cmn"], "今天买了三个。")
        self.assertEqual(rows[0]["status"], "accepted")
        self.assertEqual(len(client.calls), 4)
        self.assertEqual(client.calls[0][0][0]["content"], "baseline generation prompt")

    def test_scenario_plan_is_appended_to_baseline_prompt(self):
        self.config.scenario_plans = {
            "购物": [{
                "scenario": "商品咨询",
                "count": 50,
                "sentence_types": ["疑问", "确认"],
            }],
        }
        client = FakeClient([
            [{"yue": "你食飯未？", "cmn": "你吃饭了吗？"}],
            [validation("C-t01-001")],
        ])
        run_agent(self.config, self.run_dir, self.trace, self.seeds, client)
        prompt = client.calls[0][0][0]["content"]
        self.assertTrue(prompt.startswith("baseline generation prompt"))
        self.assertIn("本轮生成计划：", prompt)
        self.assertIn("商品咨询：50 句", prompt)

    def test_source_issue_allows_yue_revision_even_with_high_scores(self):
        client = FakeClient([
            [{"yue": "这个多少钱？", "cmn": "这个多少钱？"}],
            [validation("C-t01-001", source=["粤语源句普通话化"])],
            [{"id": "C-t01-001", "yue": "呢个几多钱啊？", "cmn": "这个多少钱啊？"}],
            [validation("C-t01-001")],
        ])
        rows = run_agent(self.config, self.run_dir, self.trace, self.seeds, client)
        self.assertEqual(rows[0]["yue"], "呢个几多钱啊？")
        self.assertEqual(rows[0]["status"], "accepted")

    def test_validator_rejects_non_integer_scores(self):
        client = FakeClient([
            [{"yue": "你食飯未？", "cmn": "你吃饭了吗？"}],
            [validation("C-t01-001", score_values={**scores(), "semantic_adequacy": "5"})],
        ])
        with self.assertRaises(ValueError):
            run_agent(self.config, self.run_dir, self.trace, self.seeds, client)

    def test_validator_rejects_nan_scores(self):
        client = FakeClient([
            [{"yue": "你食飯未？", "cmn": "你吃饭了吗？"}],
            [validation("C-t01-001", score_values={**scores(), "semantic_adequacy": float("nan")})],
        ])
        with self.assertRaises(ValueError):
            run_agent(self.config, self.run_dir, self.trace, self.seeds, client)

    def test_revision_revalidates_only_failed_pairs(self):
        client = FakeClient([
            [
                {"yue": "你食飯未？", "cmn": "你吃饭了吗？"},
                {"yue": "今日买咗三个。", "cmn": "今天买了两个。"},
            ],
            [
                validation("C-t01-001"),
                validation(
                    "C-t01-002",
                    score_values={**scores(), "semantic_adequacy": 2},
                    critical=["number_time"],
                    translation=["数字不一致"],
                ),
            ],
            [{"id": "C-t01-002", "yue": "今日买咗三个。", "cmn": "今天买了三个。"}],
            [validation("C-t01-002")],
        ])
        rows = run_agent(self.config, self.run_dir, self.trace, self.seeds, client)
        self.assertEqual([row["status"] for row in rows], ["accepted", "accepted"])
        validation_prompts = [
            call[0][0]["content"] for call in client.calls
            if "检查以下粤语—中文句子对" in call[0][0]["content"]
        ]
        second_items = json.loads(validation_prompts[1].split("句子对：\n", 1)[1].split("\n\n", 1)[0])
        self.assertEqual([item["id"] for item in second_items], ["C-t01-002"])

    def test_rejected_pair_is_not_topped_up(self):
        client = FakeClient([
            [{"yue": "你食飯未？", "cmn": "你吃饭了吗？"}],
            [validation(
                "C-t01-001",
                score_values={**scores(), "semantic_adequacy": 1},
                critical=["negation"],
                translation=["否定错误"],
            )],
            [{"id": "C-t01-001", "yue": "你食飯未？", "cmn": "你没吃饭吗？"}],
            [validation(
                "C-t01-001",
                score_values={**scores(), "semantic_adequacy": 1},
                critical=["negation"],
                translation=["否定仍错误"],
            )],
        ])
        rows = run_agent(self.config, self.run_dir, self.trace, self.seeds, client)
        self.assertEqual(rows[0]["status"], "rejected")
        self.assertEqual(len(client.calls), 4)
        stages = [record["stage"] for record in read_records(self.run_dir / "records.jsonl")
                  if record["record_type"] == "trace"]
        self.assertEqual(stages.count("generation"), 1)

    def test_write_outputs_uses_only_agent_csv(self):
        rows = [{
            "pair_id": "C-t01-001", "topic": "购物", "seed_ids": "0",
            "yue": "你食飯未？", "cmn": "你吃饭了吗？", "model_name": "fake",
            "prompt_version": "agent_v2", "architecture_version": "v2",
            "status": "accepted", "error_codes": "",
        }]
        result = write_outputs(self.run_dir, rows)
        self.assertEqual(result["corpus_path"], "agent.csv")
        self.assertEqual(result["generated_rows"], 1)
        self.assertEqual(result["final_rows"], 1)
        self.assertFalse((self.run_dir / "raw_corpus_c.csv").exists())
        self.assertEqual(read_pairs(self.run_dir / result["corpus_path"])[0]["pair_id"], "C-t01-001")

    def test_planned_generation_splits_quotas_and_checks_duplicates_across_batches(self):
        self.config.auto_plan_scenarios = True
        self.config.target_pairs = 3
        self.config.generation_batch_size = 1
        self.config.max_revisions = 0
        self.config.max_topup_rounds = 0
        first = {"yue": "我想用現金畀錢。", "cmn": "我想付现金。"}
        client = FakeClient([
            [{"scenario": "付款", "count": 2}, {"scenario": "退貨", "count": 1}],
            "not JSON",
            [first], [validation("C-t01-001")],
            [first], [validation("C-t01-002")],
            [{"yue": "冇單可唔可以退貨？", "cmn": "没有小票可以退货吗？"}],
            [validation("C-t01-003")],
        ])
        rows = run_agent(self.config, self.run_dir, self.trace, self.seeds, client)
        self.assertEqual([row["subtopic"] for row in rows], ["付款", "付款", "退貨"])
        self.assertEqual([row["status"] for row in rows], ["accepted", "rejected", "accepted"])
        self.assertIn("duplicate_yue", rows[1]["error_codes"])
        calls = read_records(self.run_dir / "records.jsonl")
        self.assertTrue(any(record.get("raw_response") == "not JSON" and record["error"] for record in calls))
        write_outputs(self.run_dir, rows, planned=True)
        self.assertEqual([row["subtopic"] for row in read_pairs(self.run_dir / "agent.csv")], ["付款", "退貨"])

    def test_planned_validation_failure_preserves_generation_but_does_not_export_it(self):
        self.config.auto_plan_scenarios = True
        self.config.target_pairs = 1
        self.config.max_topup_rounds = 0
        client = FakeClient([
            [{"scenario": "付款", "count": 1}],
            [{"yue": "我想用現金畀錢。", "cmn": "我想付现金。"}],
            [], [],
        ])
        rows = run_agent(self.config, self.run_dir, self.trace, self.seeds, client)
        self.assertEqual(rows[0]["status"], "rejected")
        self.assertEqual(rows[0]["error_codes"], "quality_check_failed")
        self.assertEqual(write_outputs(self.run_dir, rows, planned=True)["final_rows"], 0)

    def test_planned_generation_tops_up_missing_accepted_pairs(self):
        self.config.auto_plan_scenarios = True
        self.config.target_pairs = 2
        self.config.max_revisions = 0
        self.config.max_topup_rounds = 1
        client = FakeClient([
            [{"scenario": "售后", "count": 2}],
            [{"yue": "坏咗可唔可以退？", "cmn": "坏了能退吗？"},
             {"yue": "坏咗可唔可以退？", "cmn": "坏了能退吗？"}],
            [validation("C-t01-001"), validation("C-t01-002")],
            [{"yue": "有冇保修服务？", "cmn": "有保修服务吗？"}],
            [validation("C-t01-003")],
        ])
        rows = run_agent(self.config, self.run_dir, self.trace, self.seeds, client)
        self.assertEqual(len(rows), 3)
        self.assertEqual(sum(row["status"] == "accepted" for row in rows), 2)
        self.assertEqual(write_outputs(self.run_dir, rows, planned=True)["final_rows"], 2)


if __name__ == "__main__":
    unittest.main()
