from collections import Counter
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from datasets import Dataset

from seed_fabrication import export_corpus as exporter


class CorpusExportTest(unittest.TestCase):
    def test_hkcancor_writes_id_and_yue(self):
        utterances = [
            SimpleNamespace(tokens=[SimpleNamespace(word=word) for word in words])
            for words in (
                ["cafe\u0301", "好", "飲", "？"], ["你", "好", "呀"],
                ["café", "好", "飲", "？"], ["我", "都", "好", "呀"],
            )
        ]
        corpus = SimpleNamespace(utterances=lambda: utterances)
        with (
            TemporaryDirectory() as tmp,
            patch.object(exporter, "CORPORA_DIR", Path(tmp)),
            patch.object(exporter.pycantonese, "hkcancor", return_value=corpus),
        ):
            exporter.load_hkcancor()
            directory = Path(tmp) / "hkcancor"
            with (directory / "hkcancor.csv").open(encoding="utf-8", newline="") as output:
                self.assertEqual(list(csv.reader(output)), [["id", "yue"], ["0", "cafe\u0301好飲？"], ["1", "我都好呀"]])
            metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
            self.assertEqual(metadata, {
                "name": "hkcancor", "raw_size": 4, "length_filtered_size": 3,
                "duplicates_removed": 1, "cleaned_size": 2,
            })

    def test_life_scenarios_has_seeded_disjoint_splits(self):
        topics = ["1 school"] * 7 + ["1campus"] * 7 + ["2school"] * 20 + ["3travel"] * 4
        unique = [f"係咁樣呀{i}" for i in range(len(topics))]
        cantonese = unique + ["短", "一二三", None, f" {unique[0]} ", unique[0]]
        dataset = Dataset.from_dict({
            "序号": list(range(len(cantonese))),
            "粤语原文": cantonese,
            "普通话翻译": ["是的"] * len(cantonese),
            "场景": topics + ["3travel"] * 3 + ["4duplicate", "1 school"],
        })
        with (
            TemporaryDirectory() as tmp,
            patch.object(exporter, "CORPORA_DIR", Path(tmp)),
            patch.object(exporter, "load_dataset", return_value=dataset),
        ):
            exporter.load_life_scenarios(seed=42)
            eval_path = Path(tmp) / "eval/life_scenarios.csv"
            remaining_path = Path(tmp) / "life_scenarios/life_scenarios.csv"
            with eval_path.open(encoding="utf-8", newline="") as output:
                reader = csv.DictReader(output)
                self.assertEqual(reader.fieldnames, ["id", "yue", "cmn", "topic_id", "topic_name"])
                evaluation = list(reader)
            with remaining_path.open(encoding="utf-8", newline="") as output:
                reader = csv.DictReader(output)
                self.assertEqual(reader.fieldnames, ["id", "yue", "topic_id", "topic_name"])
                remaining = list(reader)
            self.assertEqual(Counter(row["topic_id"] for row in evaluation), {"1": 1, "2": 2})
            self.assertCountEqual([row["yue"] for row in evaluation + remaining], unique)
            for path, split, counts, names_by_id in (
                (eval_path, evaluation, {"1": 1, "2": 2}, {"1": ["campus"], "2": ["school"]}),
                (remaining_path, remaining, {"1": 13, "2": 18, "3": 4},
                 {"1": ["campus", "school"], "2": ["school"], "3": ["travel"]}),
            ):
                self.assertEqual([int(row["id"]) for row in split], list(range(len(split))))
                metadata = json.loads(path.with_name("metadata.json").read_text(encoding="utf-8"))
                self.assertEqual(metadata, {
                    "raw_size": 43,
                    "length_filtered_size": 40,
                    "duplicates_removed": 2,
                    "cleaned_size": 38,
                    "split_size": len(split),
                    "topic_id_count": len(counts),
                    "topic_name_count": len({name for names in names_by_id.values() for name in names}),
                    "topic_id_to_names": names_by_id,
                    "sentences_per_topic": counts,
                })
            first_export = eval_path.read_bytes()
            exporter.load_life_scenarios(seed=42)
            self.assertEqual(eval_path.read_bytes(), first_export)
