import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from dictionary import engine, tools


class LookupToolTest(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.path = Path(temporary.name) / "entries.jsonl"
        self.rows = [
            {
                "entry_id": "one", "source_entry_id": "internal-id", "source": "fixture-a",
                "term": "放飛機", "variants": ["放飞机"], "jyutping": ["fong3 fei1 gei1"],
                "pos": ["verb"], "source_entry_url": "https://example.invalid/internal",
                "senses": [
                    {
                        "definition_zh": "没有赴约", "definition_yue": "冇去到", "definition_en": None,
                        "mandarin": ["爽约"], "register": ["口語"], "label": "香港",
                        "examples": [{"text": "佢放飛機。", "translation": "他爽约了。"}],
                    },
                    {"definition_en": "a different meaning", "mandarin": ["另一义"], "register": []},
                ],
            },
            {"entry_id": "two", "source": "fixture-b", "term": "放飛機", "variants": [],
             "senses": [{"definition_en": "an independent gloss"}]},
            {"entry_id": "three", "source": "fixture-b", "term": "唔", "variants": [],
             "senses": [{"definition_en": "not"}]},
        ]
        self.write_rows()
        tools.get_dictionary.cache_clear()
        self.addCleanup(tools.get_dictionary.cache_clear)
        source = patch.object(engine, "DEFAULT_ENTRIES", self.path)
        source.start()
        self.addCleanup(source.stop)

    def write_rows(self):
        self.path.write_text("\n".join(json.dumps(row, ensure_ascii=False) for row in self.rows), encoding="utf-8")

    def test_batch_compact_output_preserves_senses_and_provenance(self):
        response = tools.lookup_terms([" 放飞机 ", "放飞机", " 唔", "未知詞條"])
        self.assertEqual(list(response), ["results"])
        first, single, unknown = response["results"]
        self.assertEqual(first["query"], "放飞机")
        self.assertTrue(first["found"])
        self.assertEqual(first["entries"], [
            {"term": "放飛機", "source": "fixture-a", "pos": ["verb"], "senses": [
                {"definition_zh": "没有赴约", "definition_yue": "冇去到", "mandarin": ["爽约"],
                 "register": ["口語"], "label": "香港",
                 "examples": [{"text": "佢放飛機。", "translation": "他爽约了。"}]},
                {"definition_en": "a different meaning", "mandarin": ["另一义"]},
            ]},
            {"term": "放飛機", "source": "fixture-b", "senses": [{"definition_en": "an independent gloss"}]},
        ])
        self.assertEqual(single["entries"][0]["term"], "唔")
        self.assertEqual(unknown, {"query": "未知詞條", "found": False, "entries": []})
        self.assertEqual(json.loads(json.dumps(response, ensure_ascii=False)), response)

    def test_limits_mark_truncated_entries_and_text(self):
        long_text = "長" * (tools.MAX_TEXT_CHARS + 10)
        self.rows[0]["senses"] = [
            {"definition_en": long_text, "examples": [{"text": long_text}, {"text": "unused example"}]},
            *[{"definition_en": str(i)} for i in range(tools.MAX_SENSES)],
        ]
        self.write_rows()
        result = tools.lookup_terms(["放飛機"], max_results=1)["results"][0]
        self.assertTrue(result["truncated"])
        self.assertEqual(len(result["entries"]), 1)
        senses = result["entries"][0]["senses"]
        self.assertEqual(len(senses), tools.MAX_SENSES)
        self.assertEqual(senses[0]["definition_en"], "長" * (tools.MAX_TEXT_CHARS - 1) + "…")
        self.assertEqual(senses[0]["examples"], [{"text": senses[0]["definition_en"]}])
        self.assertTrue(tools.lookup_terms(["放飛機"], max_results=5)["results"][0]["truncated"])

    def test_argument_validation_does_not_initialize_dictionary(self):
        with patch.object(tools, "CantoneseDictionary", wraps=engine.CantoneseDictionary) as constructor:
            for terms in ([], "執生", ("執生",), [None], ["   "], ["執生", 2], [str(i) for i in range(tools.MAX_TERMS + 1)]):
                with self.subTest(terms=terms):
                    self.assertEqual(tools.lookup_terms(terms)["error"]["code"], "invalid_arguments")
            for max_results in (0, 6, 1.0, "3", True, None):
                with self.subTest(max_results=max_results):
                    self.assertEqual(tools.lookup_terms(["執生"], max_results)["error"]["code"], "invalid_arguments")
            constructor.assert_not_called()
            self.assertEqual(len(tools.lookup_terms([str(i) for i in range(tools.MAX_TERMS)])["results"]), tools.MAX_TERMS)
            self.assertEqual(len(tools.lookup_terms(["唔"] * 12)["results"]), 1)
            constructor.assert_called_once_with()

    def test_missing_corrupt_and_unexpected_failures_are_distinct(self):
        self.path.unlink()
        missing = tools.lookup_terms(["放飛機"])
        self.assertEqual(missing["error"]["code"], "dictionary_unavailable")
        self.assertIn("build_dict", missing["error"]["message"])
        self.assertNotIn(str(self.path), json.dumps(missing))
        self.path.write_text("{broken", encoding="utf-8")
        with self.assertWarns(UserWarning):
            corrupt = tools.lookup_terms(["放飛機"])
        self.assertEqual(corrupt["error"]["code"], "dictionary_corrupt")
        self.assertNotIn(str(self.path), json.dumps(corrupt))
        with patch.object(tools, "get_dictionary", side_effect=RuntimeError(f"secret: {self.path}")):
            unexpected = tools.lookup_terms(["放飛機"])
        self.assertEqual(unexpected["error"]["code"], "internal_error")
        self.assertNotIn("secret", json.dumps(unexpected))

    def test_function_calling_schema_matches_python_limits(self):
        definition = tools.LOOKUP_TERMS_TOOL
        self.assertEqual(definition["type"], "function")
        self.assertEqual(definition["function"]["name"], tools.lookup_terms.__name__)
        self.assertIn("放我飛機", definition["function"]["description"])
        schema = definition["function"]["parameters"]
        self.assertEqual(schema["required"], ["terms"])
        self.assertFalse(schema["additionalProperties"])
        terms = schema["properties"]["terms"]
        self.assertEqual(terms["items"], {"type": "string", "minLength": 1})
        self.assertEqual(terms["minItems"], 1)
        self.assertIn(str(tools.MAX_TERMS), terms["description"])
        maximum = schema["properties"]["max_results"]
        self.assertEqual((maximum["minimum"], maximum["maximum"], maximum["default"]),
                         (tools.MIN_RESULTS, tools.MAX_RESULTS, tools.DEFAULT_MAX_RESULTS))
        json.dumps(definition)
