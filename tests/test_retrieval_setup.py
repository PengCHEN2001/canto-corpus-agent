import csv
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np

from seed_fabrication import prepare_retrieval as setup
from seed_fabrication.embedding_common import load_model


def export_life(*, corpora_dir, topic="购物"):
    for split in ("life_scenarios", "eval"):
        directory = corpora_dir / split
        directory.mkdir(exist_ok=True)
        (directory / "life_scenarios.csv").write_text(
            f"id,yue,topic_id,topic_name\n0,呢度有優惠。,1,{topic}\n", encoding="utf-8"
        )
        (directory / "metadata.json").write_text(
            json.dumps({"topic_id_to_names": {"1": [topic]}}), encoding="utf-8"
        )


def export_hk(*, corpora_dir, sentences=("搭巴士去。", "去街市買餸。")):
    directory = corpora_dir / "hkcancor"
    directory.mkdir(exist_ok=True)
    with (directory / "hkcancor.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("id", "yue"))
        writer.writerows(enumerate(sentences))
    (directory / "metadata.json").write_text("{}", encoding="utf-8")


def encode(texts, **_):
    return np.ones((len(texts), 2), dtype=np.float32)


class RetrievalSetupTest(unittest.TestCase):
    def test_setup_reuses_exports_and_rebuilds_only_the_affected_index(self):
        with (
            TemporaryDirectory() as temporary,
            patch.object(setup, "load_life_scenarios", side_effect=export_life) as life_export,
            patch.object(setup, "load_hkcancor", side_effect=export_hk) as hk_export,
            patch.object(setup, "load_model", return_value=Mock(encode=encode)) as model,
            patch("seed_fabrication.embedding_sentences.CHUNK_SIZE", 1),
        ):
            root = Path(temporary)
            setup.prepare_retrieval(root)
            life_export.assert_called_once_with(corpora_dir=root)
            hk_export.assert_called_once_with(corpora_dir=root)
            model.assert_called_once_with()
            topic_index = root / "life_scenarios" / "topic_embeddings.parquet"
            shards = root / "hkcancor" / "embedded"
            first_shard = shards / "part-000000.parquet"
            second_shard = shards / "part-000001.parquet"
            self.assertTrue(second_shard.is_file())
            original_topic = topic_index.stat().st_mtime_ns
            original_shard = first_shard.stat().st_mtime_ns

            model.reset_mock()
            setup.prepare_retrieval(root)
            model.assert_not_called()
            self.assertEqual(topic_index.stat().st_mtime_ns, original_topic)
            self.assertEqual(first_shard.stat().st_mtime_ns, original_shard)

            # A fresh export makes the topic index outdated even if its labels are identical.
            export_life(corpora_dir=root)
            topic_csv = root / "life_scenarios" / "life_scenarios.csv"
            os.utime(topic_csv, ns=(original_topic + 1, original_topic + 1))
            setup.prepare_retrieval(root)
            model.assert_called_once_with()
            rebuilt_topic = topic_index.stat().st_mtime_ns
            self.assertGreater(rebuilt_topic, original_topic)
            self.assertEqual(first_shard.stat().st_mtime_ns, original_shard)

            model.reset_mock()
            export_hk(corpora_dir=root, sentences=("今日坐地鐵。",))
            setup.prepare_retrieval(root)
            model.assert_called_once_with()
            self.assertEqual(topic_index.stat().st_mtime_ns, rebuilt_topic)
            self.assertFalse(second_shard.exists())
            self.assertTrue(setup.sentences_current(root / "hkcancor"))

            first_shard.unlink()
            model.reset_mock()
            setup.prepare_retrieval(root)
            model.assert_called_once_with()
            self.assertTrue(setup.sentences_current(root / "hkcancor"))
            life_export.assert_called_once()
            hk_export.assert_called_once()

    def test_failed_sentence_rebuild_keeps_previous_shards(self):
        with TemporaryDirectory() as temporary, patch("seed_fabrication.embedding_sentences.CHUNK_SIZE", 1):
            root = Path(temporary)
            export_hk(corpora_dir=root)
            directory = root / "hkcancor"
            setup.rebuild_sentence_index(directory, Mock(encode=encode))
            before = {path.name: path.read_bytes() for path in (directory / "embedded").iterdir()}

            export_hk(corpora_dir=root, sentences=("今日坐地鐵。", "落車要撳鐘。"))
            model = Mock()
            model.encode.side_effect = [encode(["今日坐地鐵。"]), RuntimeError("interrupted")]
            with self.assertRaisesRegex(RuntimeError, "interrupted"):
                setup.rebuild_sentence_index(directory, model)
            after = {path.name: path.read_bytes() for path in (directory / "embedded").iterdir()}
            self.assertEqual(before, after)

    def test_embedding_device_can_be_selected_for_setup_and_queries(self):
        with (
            patch.dict("os.environ", {"EMBEDDING_DEVICE": "cpu"}),
            patch.dict("sys.modules", {"sentence_transformers": Mock()}) as modules,
        ):
            constructor = modules["sentence_transformers"].SentenceTransformer
            load_model()
            self.assertEqual(constructor.call_args.kwargs["device"], "cpu")
            load_model(device="mps")
            self.assertEqual(constructor.call_args.kwargs["device"], "mps")
            load_model(device="auto")
            self.assertIsNone(constructor.call_args.kwargs["device"])
