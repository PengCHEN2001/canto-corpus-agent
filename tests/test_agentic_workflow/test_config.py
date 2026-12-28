from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from agentic_workflow.config_joint import ExperimentConfig


class ScenarioPlanConfigTest(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.seed_path = Path(temporary.name) / "seeds.csv"
        self.seed_path.write_text("id,yue,target_topic\n0,你好,购物\n", encoding="utf-8")

    def config(self, scenario_plans):
        return ExperimentConfig.from_dict({
            "seed_corpus": str(self.seed_path),
            "topics": ["购物"],
            "model": {},
            "scenario_plans": scenario_plans,
        })

    def test_valid_scenario_plan_is_accepted(self):
        config = self.config({
            "购物": [{
                "scenario": "商品咨询",
                "count": 50,
                "sentence_types": ["疑问"],
            }],
        })
        self.assertEqual(config.scenario_plans["购物"][0]["count"], 50)

    def test_scenario_counts_must_sum_to_fifty(self):
        with self.assertRaises(ValueError):
            self.config({
                "购物": [{
                    "scenario": "商品咨询",
                    "count": 49,
                    "sentence_types": ["疑问"],
                }],
            })

    def test_duplicate_scenarios_are_rejected(self):
        with self.assertRaises(ValueError):
            self.config({
                "购物": [
                    {"scenario": "商品咨询", "count": 25, "sentence_types": ["疑问"]},
                    {"scenario": "商品咨询", "count": 25, "sentence_types": ["确认"]},
                ],
            })


if __name__ == "__main__":
    unittest.main()
