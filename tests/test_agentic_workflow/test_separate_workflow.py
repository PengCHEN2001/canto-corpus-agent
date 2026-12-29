import csv
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from agentic_workflow.cli import main
from agentic_workflow.common import read_records
from agentic_workflow.config import ExperimentConfig
from agentic_workflow.corpus_translation import CorpusTranslationResult
from agentic_workflow.llm import LLMResponse
from agentic_workflow.workflow import run_agent


def response(payload):
    return LLMResponse(json.dumps(payload, ensure_ascii=False), "fake", {"total_tokens": 9}, 0.1)


def plan(count):
    return response({"scenarios": [{"scenario": "子情境", "count": count}]})


def yue(*texts):
    return response({"sentences": [{"yue": text} for text in texts]})


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


class SeparateWorkflowTest(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.directory = self.root / "run"
        self.payload = {"model": {"model": "fake", "base_url": "http://fake/v1", "api_key": "do-not-log-this"},
                        "generation": {"max_topup_rounds": 0, "max_topic_topup_rounds": 0}}

    def frozen(self):
        path = self.root / "frozen.csv"
        path.write_text("id,yue,target_topic,source_id\ns01,凍種子句,超市,123\ns02,舊種子句,潛水,456\n"
                        "s03,其他句,超市,789\ns04,未選句,落雨,999\n", encoding="utf-8")
        return str(path)

    def test_cli_frozen_end_to_end_and_overrides(self):
        config = self.root / "settings.json"
        config.write_text(json.dumps({**self.payload, "seed_corpus": self.frozen(), "topics": ["落雨"],
                                     "target_pairs": 9, "translation": {"max_revisions": 0}}), encoding="utf-8")
        values = [
            plan(1), plan(1), yue("收銀話可以碌卡。"), yue("今日水底睇得好清楚。"),
            response({"translations": [{"id": "C-t02-001", "prediction": "今天水下看得很清楚。"},
                                       {"id": "C-t01-001", "prediction": "收银员说可以刷卡。"}]}),
            response({"reviews": [{"id": "C-t01-001", "errors": []},
                                  {"id": "C-t02-001", "errors": [{"category": "中文表达问题", "suggestion": "复核表达"}]}]}),
        ]
        with (
            patch("agentic_workflow.llm.ChatClient.complete", side_effect=values) as complete,
            patch("seed_fabrication.fabric_seed_corpus.build_seed_corpus") as build,
            patch.object(sys, "argv", ["agent", "run", "--config", str(config), "--output-dir", str(self.directory),
                                       "--topics", "超市", "潛水", "--target-pairs", "1", "--seeds-per-topic", "1"]),
        ):
            main()
        summary = json.loads((self.directory / "summary.json").read_text(encoding="utf-8"))
        build.assert_not_called()
        self.assertEqual(summary["status"], "completed")
        self.assertEqual(summary["requested_topics"], ["超市", "潛水"])
        self.assertEqual(summary["retrieved_seeds"], 3)
        self.assertIsNone(summary["requested_seeds"])
        self.assertEqual(summary["completion_rate"], 1)
        self.assertEqual([row["id"] for row in read_csv(self.directory / "seeds/seed_corpus.csv")], ["s01", "s02", "s03"])
        self.assertEqual(read_csv(self.directory / "seeds/seed_corpus.csv")[-1]["source_id"], "789")
        pairs = read_csv(self.directory / "agent.csv")
        self.assertEqual(list(pairs[0]), ["pair_id", "topic", "yue", "cmn"])
        self.assertEqual([(r["pair_id"], r["cmn"]) for r in pairs], [
            ("C-t01-001", "收银员说可以刷卡。"), ("C-t02-001", "今天水下看得很清楚。"),
        ])
        self.assertEqual(read_csv(self.directory / "translation/final_status.csv")[-1]["review_status"], "unresolved")
        self.assertEqual(read_csv(self.directory / "failed_pairs.csv"), [])
        self.assertEqual(len(complete.call_args_list), 6)
        prompts = [call.args[0][0]["content"] for call in complete.call_args_list]
        self.assertTrue(all("恰好等于 1" in prompt for prompt in prompts[:2]))
        self.assertTrue(all("不要翻译" in prompt for prompt in prompts[2:4]))
        self.assertNotIn("种子", prompts[4])
        for path in ("config.json", "records.jsonl", "translation/records.jsonl"):
            self.assertNotIn("do-not-log-this", (self.directory / path).read_text(encoding="utf-8"))
        for name in summary["artifacts"].values():
            self.assertTrue((self.directory / name).exists(), name)

    def test_topic_targets_with_dynamic_seeds_planning_failure_and_deficits(self):
        topic_targets = [
            {"topic": "太空", "target_pairs": 2},
            {"topic": "海岸", "target_pairs": 3},
            {"topic": "火山", "target_pairs": 4},
            {"topic": "天氣", "target_pairs": 3},
        ]
        config = ExperimentConfig.from_dict({**self.payload, "topic_targets": topic_targets, "seeds_per_topic": 3,
                                             "retrieval": {"random_seed": 17, "topic_min_score": 0.7}})
        seed_rows = [{"id": i, "yue": f"參考句{i}。", "target_topic": topic}
                     for i, topic in enumerate(("太空", "火山", "天氣"))]
        complete = Mock(side_effect=[plan(2), LLMResponse("bad JSON", "fake", {}, 0.1), plan(1), plan(3),
                                     yue("見到星星啦。", "參考句0。"), OSError("temporary outage"),
                                     yue("落雨喇。", "聽日會打風。")])
        client = SimpleNamespace(complete=complete)

        def translate(generation_result, settings, output_dir, client):
            self.assertEqual(output_dir, self.directory / "translation")
            self.assertTrue((self.directory / "generated_yue.csv").exists())
            rows = [{**row, "cmn": "" if row["yue"] == "落雨喇。" else "译文",
                     "translation_status": "failed" if row["yue"] == "落雨喇。" else "complete",
                     "review_status": "not_translated" if row["yue"] == "落雨喇。" else "unresolved",
                     "failure_reason": "token limit" if row["yue"] == "落雨喇。" else ""}
                    for row in generation_result.rows]
            return CorpusTranslationResult(list(reversed(rows)), None, {}, generation_result.missing_count)

        with (
            patch("seed_fabrication.fabric_seed_corpus.build_seed_corpus", return_value=(seed_rows, {"example": True})) as build,
            patch("agentic_workflow.workflow.translate_generated_yue", side_effect=translate) as connector,
        ):
            summary = run_agent(config, self.directory, client)
        build.assert_called_once_with(topics=list(config.topics), seed_size=12, random_seed=17,
                                      topic_min_score=0.7, sentence_min_score=0.40)
        self.assertEqual(connector.call_count, 1)
        self.assertIs(connector.call_args.kwargs["client"], client)
        self.assertEqual(summary["status"], "partial")
        self.assertEqual((summary["requested_pairs"], summary["generated_yue"], summary["exported_pairs"]), (12, 3, 2))
        self.assertEqual((summary["generation_deficit"], summary["translation_failures"], summary["final_deficit"]), (9, 1, 10))
        self.assertEqual(summary["completion_rate"], 2 / 12)
        self.assertEqual([topic["requested_pairs"] for topic in summary["topics"]], [2, 3, 4, 3])
        self.assertEqual([topic["final_deficit"] for topic in summary["topics"]], [1, 3, 4, 2])
        self.assertEqual(summary["topics"][1]["reason"], "no_seeds")
        self.assertEqual(summary["topics"][2]["reason"], "planning_failed")
        self.assertEqual(summary["topics"][0]["seed_warning"], "partial_seed_coverage")
        generated = read_csv(self.directory / "generated_yue.csv")
        self.assertEqual([row["seed_ids"] for row in generated], ["0", "2", "2"])
        self.assertEqual(len({row["id"] for row in generated}), 3)
        self.assertEqual([row["yue"] for row in read_csv(self.directory / "agent.csv")], ["見到星星啦。", "聽日會打風。"])
        self.assertEqual(read_csv(self.directory / "failed_pairs.csv")[0]["failure_reason"], "token limit")
        snapshot = json.loads((self.directory / "config.json").read_text(encoding="utf-8"))
        self.assertEqual(snapshot["topic_targets"], topic_targets)
        generation = json.loads((self.directory / "generation_summary.json").read_text(encoding="utf-8"))
        self.assertEqual((generation["requested_count"], generation["missing_count"]), (12, 9))
        trace = read_records(self.directory / "records.jsonl")
        self.assertTrue(any(record.get("raw_response") == "bad JSON" and record["error"] for record in trace))
        self.assertTrue(any(record.get("stage") == "yue_generation" and "outage" in (record.get("error") or "")
                            for record in trace))

    def test_zero_seeds_writes_summary_without_model_calls(self):
        complete = Mock()
        with patch("seed_fabrication.fabric_seed_corpus.build_seed_corpus", return_value=([], {})):
            result = run_agent({**self.payload, "topics": ["甲", "乙"], "target_pairs": 3}, self.directory,
                               SimpleNamespace(complete=complete))
        complete.assert_not_called()
        self.assertEqual((result["status"], result["final_deficit"]), ("failed", 6))
        self.assertEqual([topic["reason"] for topic in result["topics"]], ["no_seeds", "no_seeds"])
        self.assertFalse((self.directory / "translation").exists())

    def test_frozen_topic_inference_and_translation_failure_keep_generation(self):
        config = ExperimentConfig.from_dict({**self.payload, "seed_corpus": self.frozen(), "target_pairs": 1})
        self.assertEqual(config.topics, ("超市", "潛水", "落雨"))
        client = SimpleNamespace(complete=Mock(side_effect=[plan(1)] * 3 + [yue("有新句喇。")] * 3))
        with patch("agentic_workflow.workflow.translate_generated_yue", side_effect=ValueError("broken translation")):
            result = run_agent(config, self.directory, client)
        self.assertEqual(result["status"], "failed")
        self.assertEqual(result["error"]["stage"], "translation")
        self.assertEqual(result["generated_yue"], 3)
        self.assertEqual(len(read_csv(self.directory / "failed_pairs.csv")), 3)
        self.assertTrue((self.directory / "generation_summary.json").exists())
        with self.assertRaises(FileExistsError):
            run_agent(config, self.directory, client)

    def test_config_validation(self):
        cases = ({"topics": ["甲", " 甲"]}, {"topics": [5]}, {"target_pairs": 0}, {"seeds_per_topic": 0},
                 {"retrieval": {"topic_min_score": 1.1}}, {"generation": {"batch_size": False}},
                 {"generation": {"max_topic_topup_rounds": 3}}, {"translation": {"singleton_retries": 3}},
                 {"model": {"model": "fake", "base_url": "http://user:secret@fake"}})
        for overrides in cases:
            with self.subTest(overrides=overrides), self.assertRaises(ValueError):
                ExperimentConfig.from_dict({**self.payload, "topics": ["甲"], **overrides})

    def test_topic_targets_validation(self):
        target = {"topic": "甲", "target_pairs": 2}
        cases = (
            {"topic_targets": []},
            {"topic_targets": {"甲": 2}},
            {"topic_targets": ["甲"]},
            {"topic_targets": [{"topic": "", "target_pairs": 2}]},
            {"topic_targets": [{"topic": "甲"}]},
            {"topic_targets": [{**target, "target_pairs": False}]},
            {"topic_targets": [{**target, "target_pairs": 0}]},
            {"topic_targets": [target, {**target, "topic": " 甲 "}]},
            {"topic_targets": [target], "topics": ["甲"]},
            {"topic_targets": [target], "target_pairs": 2},
        )
        for overrides in cases:
            with self.subTest(overrides=overrides), self.assertRaises(ValueError):
                ExperimentConfig.from_dict({**self.payload, **overrides})

    def test_cli_topic_targets_overrides(self):
        config = self.root / "settings.json"
        config.write_text(json.dumps({**self.payload, "topic_targets": [
            {"topic": "甲", "target_pairs": 2}, {"topic": "乙", "target_pairs": 3},
        ]}), encoding="utf-8")
        cases = (
            ([], (("甲", 2), ("乙", 3))),
            (["--topics", "乙", "甲"], (("乙", 3), ("甲", 2))),
            (["--target-pairs", "4"], (("甲", 4), ("乙", 4))),
            (["--topics", "丙", "--target-pairs", "4"], (("丙", 4),)),
        )
        for flags, expected in cases:
            argv = ["agent", "run", "--config", str(config), *flags]
            with self.subTest(flags=flags), patch.object(sys, "argv", argv), patch("agentic_workflow.cli.run_agent") as run:
                run.return_value = {"status": "completed", "exported_pairs": 3, "requested_pairs": 3,
                                    "final_deficit": 0, "run_dir": self.directory}
                main()
                self.assertEqual(ExperimentConfig.from_dict(run.call_args.args[0]).topic_targets, expected)
