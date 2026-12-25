from collections import Counter
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, call, patch

from seed_fabrication import fabric_seed_corpus as seed
from seed_fabrication.text_utils import text_key


def match(topic_id, name="情景", score=0.82):
    return [{"topic_id": topic_id, "matched_topic_name": name, "score": score}]


def sentence(sentence_id, text, score=0.63):
    return {"sentence_id": sentence_id, "text": text, "score": score}


class SeedCorpusTest(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.eval_path = self.root / "eval/life_scenarios.csv"
        self.life_path = self.root / "life_scenarios/life_scenarios.csv"
        self.write_csv(self.eval_path, ["yue"], [])

    def write_csv(self, path, columns, rows):
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8", newline="") as output:
            writer = csv.writer(output)
            writer.writerow(columns)
            writer.writerows(rows)

    def life_rows(self, rows):
        self.write_csv(self.life_path, ["id", "yue", "topic_id", "topic_name"], rows)

    def build(self, topics, size, matcher, retrieve, **kwargs):
        return seed.build_seed_corpus(
            topics, size, corpora_dir=self.root, topic_matcher=matcher, sentence_retriever=retrieve, **kwargs,
        )

    def test_quota_allocation_preserves_order_and_original_labels(self):
        topics = [" 旅游 ", "購物", "求職"]
        self.assertEqual(list(seed.allocate_quotas(topics, 9).items()), list(zip(topics, (3, 3, 3))))
        self.assertEqual(list(seed.allocate_quotas(topics, 10).items()), list(zip(topics, (4, 3, 3))))

    def test_invalid_quota_requests(self):
        for topics, size in (
            ([], 1), (["   "], 1), (["旅  游", "旅\t游"], 2),
            (["旅遊"], 0), (["旅遊"], -1), (["旅遊"], 1.5), (["旅遊", "求職"], 1),
        ):
            with self.subTest(topics=topics, size=size), self.assertRaises(ValueError):
                seed.allocate_quotas(topics, size)

    def test_life_scenarios_fills_quotas_reproducibly_without_retrieval(self):
        self.life_rows([(i, f"原句{i}", i // 10 + 1, "原本場景") for i in range(20)])
        matcher = lambda keyword, **_: match({"旅遊": 1, "購物": 2}[keyword])
        retrieve = Mock()
        rows, metadata = self.build(["旅遊", "購物"], 6, matcher, retrieve, random_seed=12)
        self.assertEqual((rows, metadata), self.build(["旅遊", "購物"], 6, matcher, retrieve, random_seed=12))
        retrieve.assert_not_called()
        self.assertEqual(Counter(row["target_topic"] for row in rows), {"旅遊": 3, "購物": 3})
        self.assertTrue(all(row["retrieval_score"] is None for row in rows))
        self.assertEqual(metadata["remaining_deficit"], 0)

    def test_same_id_shares_a_shuffled_pool_fairly(self):
        self.life_rows([
            (1, " café ", 19, "求職"), (2, "cafe\u0301", 19, "求職"),
            (3, "另一句", 19, "面試"), (4, "新一句", 19, "面試"),
        ])
        retrieve = Mock(return_value=[])
        rows, metadata = self.build(["求職", "面試"], 6, Mock(return_value=match(19)), retrieve)
        self.assertEqual([row["target_topic"] for row in rows], ["求職", "面試", "求職"])
        self.assertEqual({row["source_id"] for row in rows}, {1, 3, 4})
        self.assertEqual([stat["remaining_deficit"] for stat in metadata["topics"]], [1, 2])
        self.assertEqual([c.kwargs["top_k"] for c in retrieve.call_args_list], [1, 2])

    def test_both_phases_provenance_eval_isolation_and_incomplete_export(self):
        self.write_csv(self.eval_path, ["yue"], [(" 禁止 cafe\u0301 ",)])
        self.life_rows([
            (10, " 共同 café ", 1, "原本旅遊"), (11, "共同 cafe\u0301", 2, "原本購物"),
            (12, " 買嘢用句 ", 2, "原本購物"), (13, "禁止 café", 1, "原本旅遊"),
        ])
        topics = [" 旅遊 ", "購物", "新工"]
        matcher = Mock(side_effect=[match(1, "匹配旅遊"), match(2, "匹配購物"), []])
        responses = {
            topics[0]: [sentence(1, "禁止 café"), sentence(2, "買嘢用句"), sentence(20, "補充 café")],
            topics[1]: [sentence(21, "補充 cafe\u0301")],
            topics[2]: [sentence(22, " 求職句 ", 0.72), sentence(23, "求職句")],
        }

        def retrieve(**kwargs):
            self.assertEqual(matcher.call_count, len(topics))
            self.assertTrue({"禁止 café", "共同 café", "買嘢用句"}.issubset(kwargs["exclude_texts"]))
            self.assertEqual(kwargs["corpus"], "hkcancor")
            self.assertEqual(kwargs["min_score"], 0.58)
            if kwargs["query"] != topics[0]:
                self.assertIn("補充 café", kwargs["exclude_texts"])
            return responses[kwargs["query"]]

        fallback = Mock(side_effect=retrieve)
        rows, metadata = self.build(topics, 6, matcher, fallback, topic_min_score=0.75, sentence_min_score=0.58)
        self.assertEqual(matcher.call_args_list, [call(keyword, top_k=1, min_score=0.75) for keyword in topics])
        self.assertEqual([(c.kwargs["query"], c.kwargs["top_k"]) for c in fallback.call_args_list],
                         list(zip(topics, (1, 1, 2))))
        self.assertEqual([(row["id"], row["source_id"]) for row in rows], [(0, 10), (1, 12), (2, 20), (3, 22)])
        self.assertEqual(rows[0]["yue"], " 共同 café ")
        self.assertEqual(rows[0]["topic_name"], "原本旅遊")
        self.assertEqual(rows[0]["target_topic"], " 旅遊 ")
        self.assertEqual(rows[-1]["selection_method"], "semantic_retrieval")
        self.assertEqual(rows[-1]["retrieval_score"], 0.72)
        keys = [text_key(row["yue"]) for row in rows]
        self.assertEqual(len(keys), len(set(keys)))
        self.assertNotIn("禁止 café", keys)
        self.assertEqual(metadata["requested_size"], 6)
        self.assertEqual(metadata["actual_size"], 4)
        self.assertEqual(metadata["remaining_deficit"], 2)
        self.assertEqual([stat["keyword"] for stat in metadata["topics"]], topics)
        self.assertEqual([stat["remaining_deficit"] for stat in metadata["topics"]], [0, 1, 1])
        self.assertEqual(metadata["topics"][0]["matched_topic_name"], "匹配旅遊")
        self.assertEqual(metadata["topics"][0]["topic_match_score"], 0.82)
        for key in ("matched_topic_id", "matched_topic_name", "topic_match_score"):
            self.assertIsNone(metadata["topics"][-1][key])

        output = seed.export_seed_corpus(rows, metadata, self.root / "output")
        with (output / "seed_corpus.csv").open(encoding="utf-8", newline="") as source:
            reader = csv.DictReader(source)
            self.assertEqual(reader.fieldnames, list(seed.CSV_COLUMNS))
            exported = list(reader)
        self.assertEqual(exported[0]["selection_method"], "random_sampling")
        self.assertEqual(exported[0]["retrieval_score"], "")
        self.assertEqual((exported[-1]["topic_id"], exported[-1]["topic_name"]), ("", ""))
        self.assertEqual(json.loads((output / "metadata.json").read_text(encoding="utf-8")), metadata)
        self.assertEqual(Counter(row["source_corpus"] for row in exported), metadata["source_counts"])
        for stat in metadata["topics"]:
            sources = Counter(row["source_corpus"] for row in exported if row["target_topic"] == stat["keyword"])
            self.assertEqual(sources["life_scenarios"], stat["life_scenarios_count"])
            self.assertEqual(sources["hkcancor"], stat["hkcancor_count"])
            self.assertEqual(sum(sources.values()), stat["actual_size"])
        with self.assertRaises(FileExistsError):
            seed.export_seed_corpus(rows, metadata, output)

    def test_missing_evaluation_file_fails_before_matching(self):
        self.eval_path.unlink()
        matcher = Mock()
        with self.assertRaisesRegex(FileNotFoundError, "Evaluation CSV is required"):
            self.build(["旅遊"], 2, matcher, Mock())
        matcher.assert_not_called()

    def test_default_export_uses_unique_run_directories(self):
        with patch.object(seed, "SEED_CORPORA_DIR", self.root / "runs"):
            first = seed.export_seed_corpus([], {})
            second = seed.export_seed_corpus([], {})
            self.assertNotEqual(first, second)
            self.assertEqual(first.parent, second.parent)
