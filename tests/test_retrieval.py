import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from seed_fabrication import embedding_topics, retrieval


def vector(score):
    return [score, np.sqrt(1 - score**2)]


class FakeModel:
    def __init__(self):
        self.names = {"問候": 0.92, "打招呼": 0.96, "shopping": 0.90, "school": 0.52}
        self.prompts = []

    def encode(self, inputs, *, normalize_embeddings, convert_to_numpy):
        assert normalize_embeddings and convert_to_numpy
        if isinstance(inputs, str):
            self.prompts.append(inputs)
            return np.array([1.0, 0.0])
        return np.array([vector(self.names[name]) for name in inputs])


class RetrievalTest(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.model = FakeModel()
        self.retriever = retrieval.Retriever(self.root, self.model)

    def write_topics(self):
        directory = self.root / "life_scenarios"
        directory.mkdir()
        (directory / "metadata.json").write_text(json.dumps({
            "topic_id_to_names": {"1": ["問候", "打招呼"], "2": ["shopping"], "3": ["school"]},
        }), encoding="utf-8")
        return embedding_topics.embed_topics(self.root, self.model)

    def write_sentences(self, texts, shards):
        corpus = self.root / "hkcancor"
        embedded = corpus / "embedded"
        embedded.mkdir(parents=True, exist_ok=True)
        with (corpus / "hkcancor.csv").open("w", encoding="utf-8", newline="") as output:
            writer = csv.writer(output)
            writer.writerow(["id", "yue"])
            writer.writerows(enumerate(texts))
        offset = 0
        for i, scores in enumerate(shards):
            end = offset + len(scores)
            values = np.asarray([vector(score) for score in scores], dtype=np.float32)
            table = pa.table({
                "sentence_id": list(range(offset, end)),
                "text": texts[offset:end],
                "embedding": pa.FixedSizeListArray.from_arrays(pa.array(values.ravel()), 2),
            })
            pq.write_table(table, embedded / f"part-{i:06d}.parquet")
            offset = end
        return corpus / "hkcancor.csv"

    def test_topic_names_are_embedded_separately_and_ranked_by_id(self):
        path = self.write_topics()
        table = pq.read_table(path)
        self.assertEqual(table["topic_id"].to_pylist(), [1, 1, 2, 3])
        self.assertEqual(table["topic_name"].to_pylist(), ["問候", "打招呼", "shopping", "school"])
        self.assertEqual(table["embedding"].type, pa.list_(pa.float32(), 2))
        np.testing.assert_allclose(np.linalg.norm(table["embedding"].to_pylist(), axis=1), 1)

        results = self.retriever.match_topic("hello", top_k=2)
        self.assertEqual([item["topic_id"] for item in results], [1, 2])
        self.assertEqual(results[0]["matched_topic_name"], "打招呼")
        self.assertAlmostEqual(results[0]["score"], 0.96)
        self.assertEqual(self.model.prompts[-1], f"Instruct: {retrieval.TOPIC_INSTRUCTION}\nQuery: hello")
        self.assertEqual(len(self.retriever.match_topic("你好")), 1)
        self.assertEqual(self.retriever.match_topic("你好", min_score=0.98), [])
        self.assertEqual(len(self.retriever.match_topic("你好", top_k=4)), 2)
        self.assertEqual(len(self.retriever.match_topic("你好", top_k=4, min_score=None)), 3)

    def test_sentence_search_excludes_and_deduplicates_before_global_top_k(self):
        self.write_sentences(
            [" café ", "晚安", " 保重 ", "低分", "cafe\u0301", "早晨", "保重", "再見"],
            [[0.99, 0.64, 0.7, 0.38], [0.98, 0.95, 0.8, 0.54]],
        )
        kwargs = {"exclude_texts": {"cafe\u0301"}}
        results = self.retriever.retrieve_sentences("問候", top_k=3, **kwargs)
        self.assertEqual([item["sentence_id"] for item in results], [5, 6, 1])
        self.assertEqual([item["text"] for item in results], ["早晨", "保重", "晚安"])
        self.assertAlmostEqual(results[1]["score"], 0.8)
        self.assertEqual(self.model.prompts[-1], f"Instruct: {retrieval.SENTENCE_INSTRUCTION}\nQuery: 問候")
        filtered = self.retriever.retrieve_sentences("問候", top_k=20, min_score=0.79, **kwargs)
        self.assertEqual([item["sentence_id"] for item in filtered], [5, 6])
        self.assertEqual(len(self.retriever.retrieve_sentences("問候", **kwargs)), 4)
        self.assertEqual(len(self.retriever.retrieve_sentences("問候", min_score=None, **kwargs)), 5)

    def test_stale_missing_and_surplus_sentence_embeddings(self):
        csv_path = self.write_sentences(["第一句", "第二句"], [[0.2], [0.8]])
        with csv_path.open("w", encoding="utf-8") as output:
            output.write("id,yue\n0,第一句\n1,改咗句\n")
        with self.assertRaisesRegex(ValueError, "part-000001.*regenerate"):
            self.retriever.retrieve_sentences("問候")
        csv_path.write_text("id,yue\n0,第一句\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "part-000001.*regenerate"):
            self.retriever.retrieve_sentences("問候")
        csv_path.write_text("id,yue\n0,第一句\n1,第二句\n2,第三句\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "incomplete.*first missing ID 2"):
            self.retriever.retrieve_sentences("問候")

    def test_topic_and_sentence_search_share_a_lazy_model(self):
        self.write_topics()
        self.write_sentences(["第一句"], [[0.8]])
        with patch.object(retrieval, "load_model", return_value=self.model) as load:
            retriever = retrieval.Retriever(self.root)
            load.assert_not_called()
            retriever.match_topic("你好")
            retriever.retrieve_sentences("問候")
            load.assert_called_once_with()
