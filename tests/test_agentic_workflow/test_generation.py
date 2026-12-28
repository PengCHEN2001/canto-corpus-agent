import json
import unittest

from agentic_workflow.generation import (
    generate_yue_topics, parse_yue_batch, yue_batch_prompt,
)
from agentic_workflow.llm import LLMResponse


class FakeClient:
    def __init__(self, responses):
        self.responses = iter(responses)
        self.prompts = []

    def complete(self, messages, *, temperature, max_tokens):
        self.prompts.append(messages[0]["content"])
        payload = next(self.responses)
        content = payload if isinstance(payload, str) else json.dumps(payload, ensure_ascii=False)
        return LLMResponse(content, "fake-model", {}, 0.01)


class Trace:
    def __init__(self):
        self.records = []

    def write(self, record):
        self.records.append(record)


class CantoneseGenerationTest(unittest.TestCase):
    def test_prompt_requests_only_cantonese_and_uses_seeds(self):
        prompt = yue_batch_prompt("购物", "付款", 2, [{"yue": "呢个几钱？"}], ["我想畀现金。"])
        self.assertIn("书面口语粤语", prompt)
        self.assertIn("呢个几钱？", prompt)
        self.assertIn("我想畀现金。", prompt)
        self.assertIn("不要翻译", prompt)
        self.assertNotIn('"cmn"', prompt)

    def test_topics_and_scenarios_run_in_order_and_split_into_batches(self):
        plans = {
            "主题A": [{"scenario": "场景一", "count": 3}, {"scenario": "场景二", "count": 1}],
            "主题B": [{"scenario": "场景三", "count": 2}],
        }
        seed_groups = {
            "主题A": [{"id": "a1", "yue": "甲句"}],
            "主题B": [{"id": "b1", "yue": "乙句"}],
        }
        client = FakeClient([
            {"sentences": [{"yue": "甲一"}, {"yue": "甲二"}]},
            {"sentences": [{"yue": "甲三"}]},
            {"sentences": [{"yue": "甲四"}]},
            {"sentences": [{"yue": "乙一"}, {"yue": "乙二"}]},
        ])
        trace = Trace()
        result = generate_yue_topics(plans, seed_groups, client, batch_size=2, trace=trace)
        rows = result.rows
        self.assertEqual([(row["topic"], row["subtopic"]) for row in rows], [
            ("主题A", "场景一"), ("主题A", "场景一"), ("主题A", "场景一"),
            ("主题A", "场景二"), ("主题B", "场景三"), ("主题B", "场景三"),
        ])
        self.assertEqual([row["id"] for row in rows], [
            "C-t01-001", "C-t01-002", "C-t01-003", "C-t01-004", "C-t02-001", "C-t02-002",
        ])
        self.assertEqual(
            [record["requested_count"] for record in trace.records if record["stage"] == "yue_generation"],
            [2, 1, 1, 2],
        )
        self.assertNotIn("乙句", client.prompts[0])
        self.assertNotIn("甲句", client.prompts[-1])
        self.assertEqual(result.missing_count, 0)

    def test_short_batch_is_topped_up(self):
        client = FakeClient([
            {"sentences": [{"yue": "第一句"}]},
            {"sentences": [{"yue": "第二句"}]},
        ])
        trace = Trace()
        result = generate_yue_topics(
            {"主题A": [{"scenario": "场景一", "count": 2}]},
            {"主题A": [{"id": "a1", "yue": "种子"}]},
            client, batch_size=2, trace=trace,
        )
        self.assertEqual([row["yue"] for row in result.rows], ["第一句", "第二句"])
        generation_records = [record for record in trace.records if record["stage"] == "yue_generation"]
        self.assertEqual([record["requested_count"] for record in generation_records], [2, 1])
        self.assertEqual([record["returned_count"] for record in generation_records], [1, 1])
        self.assertEqual(result.missing_count, 0)

    def test_filters_empty_seed_copy_duplicate_and_near_duplicate_then_tops_up(self):
        first = "我想問下呢件紅色衫可唔可以退貨？"
        near = "我想問下呢件藍色衫可唔可以退貨？"
        second = "付款嗰陣張卡突然過唔到數。"
        third = "送貨地址可唔可以改返屋企？"
        client = FakeClient([
            {"sentences": [{"yue": value} for value in (
                "", "呢個幾多錢？", first, first, near, second,
            )]},
            {"sentences": [{"yue": third}]},
        ])
        trace = Trace()
        result = generate_yue_topics(
            {"购物": [{"scenario": "售后", "count": 3}]},
            {"购物": [{"id": "seed1", "yue": "呢個幾多錢？"}]},
            client, trace=trace,
        )
        self.assertEqual([row["yue"] for row in result.rows], [first, second, third])
        self.assertEqual(result.scenario_summaries[0]["rejected_counts"], {
            "empty_yue": 1, "seed_copy": 1, "duplicate_yue": 1, "near_duplicate_yue": 1,
        })

    def test_excess_sentences_are_not_accepted(self):
        client = FakeClient([{"sentences": [{"yue": "甲句"}, {"yue": "乙句"}]}])
        trace = Trace()
        result = generate_yue_topics(
            {"主题A": [{"scenario": "场景一", "count": 1}]},
            {"主题A": [{"id": "seed1", "yue": "种子"}]},
            client, trace=trace,
        )
        self.assertEqual(len(result.rows), 1)
        self.assertEqual(result.scenario_summaries[0]["rejected_counts"], {"over_quota": 1})

    def test_duplicates_across_scenarios_are_replaced(self):
        client = FakeClient([
            {"sentences": [{"yue": "第一句"}]},
            {"sentences": [{"yue": "第一句"}]},
            {"sentences": [{"yue": "第二句"}]},
        ])
        trace = Trace()
        result = generate_yue_topics(
            {"主题A": [
                {"scenario": "场景一", "count": 1},
                {"scenario": "场景二", "count": 1},
            ]},
            {"主题A": [{"id": "seed1", "yue": "种子"}]},
            client, trace=trace,
        )
        self.assertEqual([row["yue"] for row in result.rows], ["第一句", "第二句"])
        self.assertEqual(result.scenario_summaries[1]["rejected_counts"], {"duplicate_yue": 1})
        generation_records = [record for record in trace.records if record["stage"] == "yue_generation"]
        self.assertEqual([record["round"] for record in generation_records], [0, 0, 1])

    def test_shortfall_does_not_stop_later_scenarios_or_topics(self):
        client = FakeClient([
            {"sentences": [{"yue": "第一句"}]},
            {"sentences": [{"yue": "另一場景句"}]},
            {"scenarios": [{"scenario": "补充场景", "count": 1}]},
            {"sentences": []},
            {"sentences": [{"yue": "第二主題句"}]},
        ])
        trace = Trace()
        result = generate_yue_topics(
            {
                "主题A": [
                    {"scenario": "场景一", "count": 2},
                    {"scenario": "场景二", "count": 1},
                ],
                "主题B": [{"scenario": "场景三", "count": 1}],
            },
            {
                "主题A": [{"id": "a1", "yue": "种子甲"}],
                "主题B": [{"id": "b1", "yue": "种子乙"}],
            },
            client, max_topup_rounds=0, max_topic_topup_rounds=1, trace=trace,
        )
        self.assertEqual([row["yue"] for row in result.rows], [
            "第一句", "另一場景句", "第二主題句",
        ])
        self.assertEqual(result.missing_count, 1)
        self.assertEqual(result.scenario_summaries[0]["missing_count"], 1)
        self.assertEqual(result.topic_summaries[0]["missing_count"], 1)
        self.assertEqual(trace.records[-1]["missing_count"], 1)
        self.assertIn("种子乙", client.prompts[-1])

    def test_topic_level_plan_fills_deficit_with_a_new_scenario(self):
        client = FakeClient([
            {"sentences": [{"yue": "第一句"}]},
            {"sentences": [{"yue": "第二句"}]},
            {"scenarios": [{"scenario": "新场景", "count": 1}]},
            {"sentences": [{"yue": "第三句"}]},
            {"sentences": [{"yue": "另一主题句"}]},
        ])
        trace = Trace()
        result = generate_yue_topics(
            {
                "主题A": [
                    {"scenario": "原场景一", "count": 2},
                    {"scenario": "原场景二", "count": 1},
                ],
                "主题B": [{"scenario": "另一场景", "count": 1}],
            },
            {
                "主题A": [{"id": "a1", "yue": "种子甲"}],
                "主题B": [{"id": "b1", "yue": "种子乙"}],
            },
            client, max_topup_rounds=0, trace=trace,
        )
        self.assertEqual([row["yue"] for row in result.rows], [
            "第一句", "第二句", "第三句", "另一主题句",
        ])
        self.assertEqual(result.topic_summaries[0]["target_count"], 3)
        self.assertEqual(result.topic_summaries[0]["accepted_count"], 3)
        self.assertEqual(result.missing_count, 0)
        self.assertEqual(result.scenario_summaries[2]["phase"], "topic_topup")
        self.assertIn("原场景一", client.prompts[2])
        self.assertIn("原场景二", client.prompts[2])
        self.assertIn("还缺：1 条", client.prompts[2])
        self.assertIn("种子乙", client.prompts[-1])

    def test_topic_topup_retries_repeated_scenario_name(self):
        client = FakeClient([
            {"sentences": []},
            {"scenarios": [{"scenario": "原场景", "count": 1}]},
            {"scenarios": [{"scenario": "新场景", "count": 1}]},
            {"sentences": [{"yue": "补到的一句"}]},
        ])
        trace = Trace()
        result = generate_yue_topics(
            {"主题A": [{"scenario": "原场景", "count": 1}]},
            {"主题A": [{"id": "a1", "yue": "种子"}]},
            client, max_topup_rounds=0, trace=trace,
        )
        self.assertEqual([row["yue"] for row in result.rows], ["补到的一句"])
        plans = [record for record in trace.records if record["stage"] == "yue_topic_topup_plan"]
        self.assertIsNotNone(plans[0]["error"])
        self.assertIsNone(plans[1]["error"])

    def test_malformed_json_retries_and_keeps_raw_response(self):
        client = FakeClient(["not JSON", {"sentences": [{"yue": "新句"}]}])
        trace = Trace()
        result = generate_yue_topics(
            {"主题A": [{"scenario": "场景一", "count": 1}]},
            {"主题A": [{"id": "a1", "yue": "种子"}]},
            client, trace=trace,
        )
        self.assertEqual(result.rows[0]["yue"], "新句")
        self.assertEqual(trace.records[0]["raw_response"], "not JSON")
        self.assertIsNotNone(trace.records[0]["error"])

    def test_empty_sentence_is_kept_for_filtering_stage(self):
        self.assertEqual(parse_yue_batch('{"sentences":[{"yue":"  "}]}'), [""])


if __name__ == "__main__":
    unittest.main()
