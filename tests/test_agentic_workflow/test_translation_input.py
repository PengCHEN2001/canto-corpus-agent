import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from agentic_workflow.translation.cli import prepare_translation_command
from agentic_workflow.translation.input import (
    load_translation_input,
    normalize_translation_input,
    prepare_translation_input,
)


class TranslationInputTest(unittest.TestCase):
    def test_preserves_text_order_duplicates_and_supplied_ids(self):
        rows = normalize_translation_input([
            "  聽日幾號啊？  ",
            {"id": "T000001", "yue": "聽日幾號啊？", "cmn": "not for the model"},
            {"id": "custom", "yue": "聽日幾號啊？", "topic": "ignored"},
        ])
        self.assertEqual(rows, [
            {"id": "T000002", "yue": "  聽日幾號啊？  "},
            {"id": "T000001", "yue": "聽日幾號啊？"},
            {"id": "custom", "yue": "聽日幾號啊？"},
        ])

    def test_rejects_empty_invalid_or_duplicate_records(self):
        invalid = [
            [], {}, [""], [" \n "], [None], [1], [{"yue": 12}],
            [{"id": "", "yue": "你好"}], [{"id": 1, "yue": "你好"}],
            [{"id": " x ", "yue": "你好"}],
            [{"id": "x", "yue": "你好"}, {"id": "x", "yue": "唔該"}],
        ]
        for items in invalid:
            with self.subTest(items=items), self.assertRaises(ValueError):
                normalize_translation_input(items)

    def test_csv_accepts_bom_quoted_newlines_and_optional_ids(self):
        with TemporaryDirectory() as temporary:
            path = Path(temporary) / "input.csv"
            path.write_text('id,yue,cmn\nx,"你好，\n唔該！",reference\n', encoding="utf-8-sig")
            self.assertEqual(load_translation_input(path), [{"id": "x", "yue": "你好，\n唔該！"}])
            path.write_text("yue\n你好\n", encoding="utf-8")
            self.assertEqual(load_translation_input(path), [{"id": "T000001", "yue": "你好"}])

    def test_rejects_malformed_csv_and_missing_source(self):
        with TemporaryDirectory() as temporary:
            path = Path(temporary) / "input.csv"
            for content in ["id,cmn\nx,你好\n", "id,yue\nx,你好,extra\n", "id,yue\nx\n"]:
                path.write_text(content, encoding="utf-8")
                with self.subTest(content=content), self.assertRaises(ValueError):
                    load_translation_input(path)

    def test_json_lists_support_strings_and_objects(self):
        with TemporaryDirectory() as temporary:
            path = Path(temporary) / "input.json"
            path.write_text(json.dumps(["唔該", {"id": "9", "yue": "食咗飯未？"}]), encoding="utf-8")
            self.assertEqual(load_translation_input(path), [
                {"id": "T000001", "yue": "唔該"}, {"id": "9", "yue": "食咗飯未？"},
            ])

    def test_prepare_command_saves_inputs_without_calling_model(self):
        with TemporaryDirectory() as temporary:
            run_dir = Path(temporary) / "prepared"
            with patch("agentic_workflow.llm.ChatClient.complete") as model:
                prepare_translation_command(SimpleNamespace(
                    input=None, sentence=["你好", "唔該"], output_dir=str(run_dir),
                ))
                model.assert_not_called()
            with (run_dir / "inputs.csv").open(encoding="utf-8", newline="") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 2)
            record = json.loads((run_dir / "records.jsonl").read_text())
            self.assertEqual(record["status"], "prepared")
            self.assertEqual(record["input_rows"], len(rows))
            with self.assertRaises(FileExistsError):
                prepare_translation_input(sentences=["再見"], output_dir=run_dir)

    def test_invalid_input_creates_no_run_directory(self):
        with TemporaryDirectory() as temporary:
            run_dir = Path(temporary) / "invalid"
            with self.assertRaises(ValueError):
                prepare_translation_input(sentences=[""], output_dir=run_dir)
            self.assertFalse(run_dir.exists())


if __name__ == "__main__":
    unittest.main()
