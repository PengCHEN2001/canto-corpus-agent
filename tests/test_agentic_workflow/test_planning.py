import json
import unittest

from agentic_workflow.planning import (
    plan_topics, parse_scenario_plan, scenario_prompt, topic_topup_prompt,
)


class ScenarioPlanningTest(unittest.TestCase):
    def test_prompt_uses_current_topic_and_target_without_seed_examples(self):
        prompt = scenario_prompt("购物", 50)
        self.assertIn("当前主题：购物", prompt)
        self.assertIn("生成 50 条", prompt)
        self.assertIn('"scenarios"', prompt)
        self.assertNotIn("种子句", prompt)
        self.assertNotIn("配送", prompt)

    def test_plan_topics_processes_different_targets_in_order(self):
        calls = []

        def request_plan(topic, target, prompt):
            calls.append((topic, target, prompt))
            return json.dumps({"scenarios": [
                {"scenario": f"{topic}场景一", "count": target // 2},
                {"scenario": f"{topic}场景二", "count": target - target // 2},
            ]}, ensure_ascii=False)

        plans = plan_topics([("主题A", 50), ("主题B", 100)], request_plan)
        self.assertEqual(list(plans), ["主题A", "主题B"])
        self.assertEqual([sum(item["count"] for item in plan) for plan in plans.values()], [50, 100])
        self.assertIn("当前主题：主题A", calls[0][2])
        self.assertNotIn("主题B", calls[0][2])
        self.assertIn("当前主题：主题B", calls[1][2])
        self.assertNotIn("主题A", calls[1][2])

    def test_invalid_total_is_rejected_not_silently_changed(self):
        content = json.dumps({"scenarios": [{"scenario": "付款", "count": 30}]})
        with self.assertRaisesRegex(ValueError, "sum to 50, got 30"):
            parse_scenario_plan(content, 50)

    def test_duplicate_or_invalid_counts_are_rejected(self):
        for scenarios in (
            [{"scenario": "付款", "count": 1}, {"scenario": "付款", "count": 1}],
            [{"scenario": "付款", "count": True}],
            [{"scenario": "付款", "count": 0}],
        ):
            with self.subTest(scenarios=scenarios), self.assertRaises(ValueError):
                parse_scenario_plan(json.dumps({"scenarios": scenarios}), 2)

    def test_topic_topup_prompt_uses_remaining_count_and_previous_coverage(self):
        prompt = topic_topup_prompt("购物", 50, 42, [{
            "subtopic": "付款", "accepted_count": 7,
            "missing_count": 3, "rejected_counts": {"duplicate_yue": 2},
        }])
        self.assertIn("还缺：8 条", prompt)
        self.assertIn("付款", prompt)
        self.assertIn("duplicate_yue", prompt)
        self.assertIn("新", prompt)


if __name__ == "__main__":
    unittest.main()
