import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from dictionary.build_dict import build_dictionary
from dictionary.engine import CantoneseDictionary


def entry(term, *, variants=(), source="fixture", senses=("test gloss",)):
    return {
        "entry_id": f"{source}:{term}", "source_entry_id": term, "term": term,
        "variants": list(variants), "jyutping": [], "pos": [], "source": source,
        "senses": [{"definition_en": gloss} for gloss in senses],
    }


class DictionaryTest(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.path = Path(temporary.name) / "entries.jsonl"
        rows = [
            entry("放飛機", variants=("放飞机", "甩底"), source="a", senses=("first sense", "second sense")),
            entry("放飛機", source="b"), entry("放飞机", source="b"),
            entry("執生", source="b"),
            entry("唔", source="a"), entry("café", source="a"), entry("打 電話", source="a"),
        ]
        self.path.write_text("\n".join(json.dumps(row, ensure_ascii=False) for row in rows), encoding="utf-8")
        self.dictionary = CantoneseDictionary(self.path)

    def test_batch_lookup_rank_and_senses(self):
        queries = ["放飛機", "放飞机", "甩底", " 唔 ", "未知", ""]
        results = self.dictionary.lookup_terms(queries)
        self.assertEqual(list(results), queries)
        self.assertEqual([x["source"] for x in results["放飛機"][:2]], ["a", "b"])
        self.assertEqual([x["match_type"] for x in results["放飞机"]], ["exact", "variant", "normalized"])
        self.assertEqual(results["甩底"][0]["term"], "放飛機")
        self.assertEqual(results["甩底"][0]["match_type"], "variant")
        self.assertEqual([s["definition_en"] for s in results["甩底"][0]["senses"]], ["first sense", "second sense"])
        self.assertEqual(results[" 唔 "][0]["term"], "唔")
        self.assertEqual(results["未知"], [])
        self.assertEqual(results[""], [])
        self.assertEqual(self.dictionary.lookup_terms([]), {})
        self.assertEqual(self.dictionary.lookup_terms(queries, max_results=0), dict.fromkeys(queries, []))
        self.assertEqual(self.dictionary.lookup_terms(queries, max_results=1)["放飞机"], results["放飞机"][:1])
        self.assertEqual(self.dictionary.lookup_terms(queries), results)
        json.dumps(results)

    def test_unicode_normalization_and_source_filter(self):
        queries = ["cafe\u0301", "打\t 电话", "放飛機", "執生"]
        results = CantoneseDictionary(self.path, sources={"a"}).lookup_terms(queries)
        self.assertEqual(results[queries[0]][0]["term"], "café")
        self.assertEqual(results[queries[1]][0]["match_type"], "normalized")
        self.assertEqual([match["source"] for match in results["放飛機"]], ["a"])
        self.assertEqual(results["執生"], [])

    def test_deduplication_preserves_distinct_senses_and_sources(self):
        duplicate = {**entry("放飛機", source="b"), "entry_id": "b:other", "source_entry_id": "other"}
        distinct = {**entry("放飛機", source="b", senses=("distinct",)), "entry_id": "b:放飛機:third"}
        with self.path.open("a", encoding="utf-8") as output:
            output.write("\n" + json.dumps(duplicate) + "\n" + json.dumps(distinct))
        results = CantoneseDictionary(self.path).lookup_terms(["放飛機"], max_results=4)["放飛機"]
        self.assertEqual([match["source"] for match in results], ["a", "b", "b", "b"])
        self.assertEqual([match["senses"][0]["definition_en"] for match in results],
                         ["first sense", "test gloss", "distinct", "test gloss"])
        self.assertEqual(results[-1]["term"], "放飞机")

    def test_bad_processed_rows_warn_and_missing_file_raises(self):
        with self.path.open("a", encoding="utf-8") as output:
            output.write('\n{"term":\n')
            output.write('{"term":"缺漏"}\n')
        with self.assertWarnsRegex(UserWarning, "skipped 2 malformed entries"):
            dictionary = CantoneseDictionary(self.path)
        self.assertEqual(dictionary.entry_count, self.dictionary.entry_count)
        with self.assertRaisesRegex(FileNotFoundError, "build_dict"):
            CantoneseDictionary(self.path.with_name("missing.jsonl"))


class BuildDictionaryTest(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.data = Path(temporary.name)

    def test_local_formats_deduplication_provenance_and_rebuild(self):
        cc_file = self.data / "cccanto.txt"
        line = "放飛機 放飞机 [fang4 fei1 ji1] {fong3 fei1 gei1 / fong3 fei1 gei2} /test gloss/(slang) second/ # test attribution\n"
        cc_file.write_text("# fixture\n" + line * 2 + "bad line\n", encoding="utf-8")
        wiki_file = self.data / "w.json"
        row = {
            "id": "w1", "source_book": "維基辭典", "headword": {"display": "放飛機"},
            "phonetic": {"jyutping": ["fong3 fei1 gei1"]},
            "meta": {"pos": "動詞", "variants": ["放飞机"], "register": "口語"},
            "senses": [{"definition": "test gloss", "examples": [{"text": "佢放飛機。", "translation": "example"}]}],
        }
        wiki_file.write_text(json.dumps([
            row, {**row, "id": "duplicate"}, {**row, "id": "w2", "senses": [{"definition": "another sense"}]},
            {"source_book": "維基辭典", "headword": {}},
        ]), encoding="utf-8")
        local = {"cccanto": cc_file, "jyutjyu": wiki_file}
        original = [cc_file.read_bytes(), wiki_file.read_bytes()]
        summary = build_dictionary(self.data, local_files=local, offline=True)
        output = self.data / "processed" / "entries.jsonl"
        first = output.read_bytes()
        rows = [json.loads(line) for line in first.splitlines()]
        self.assertEqual(len(rows), 3)
        self.assertEqual(summary["unique_headwords"], 1)
        self.assertEqual(summary["unique_variants"], 1)
        self.assertEqual(summary["duplicates_removed"], 2)
        self.assertEqual(summary["rejected_entries"], 2)
        self.assertEqual(summary["entries_with_mandarin"], 0)
        self.assertEqual(summary["entries_with_definition_en"], 3)
        self.assertEqual(rows[0]["entry_id"], "jyutjyu:w1")
        self.assertEqual(rows[0]["senses"][0]["examples"][0]["text"], "佢放飛機。")
        self.assertEqual(rows[-1]["source_entry_id"], None)
        self.assertEqual(len(rows[-1]["jyutping"]), 2)
        self.assertEqual(rows[-1]["source_note"], "test attribution")
        self.assertEqual(build_dictionary(self.data, local_files=local, offline=True), summary)
        self.assertEqual(output.read_bytes(), first)
        self.assertEqual([cc_file.read_bytes(), wiki_file.read_bytes()], original)

    def test_download_cache_offline_and_force(self):
        zip_data = io.BytesIO()
        with ZipFile(zip_data, "w") as archive:
            archive.writestr("cccanto-webdist.txt", "執生 执生 [zhi2 sheng1] {zap1 saang1} /test gloss/\n")
        with patch("dictionary.build_dict.urlopen", side_effect=lambda *a, **k: io.BytesIO(zip_data.getvalue())) as download:
            with self.assertRaisesRegex(FileNotFoundError, "Missing cached source"):
                build_dictionary(self.data, ("cccanto",), offline=True)
            result = build_dictionary(self.data, ("cccanto",))
            self.assertEqual(build_dictionary(self.data, ("cccanto",), offline=True), result)
            self.assertEqual(build_dictionary(self.data, ("cccanto",)), result)
            download.assert_called_once()
            self.assertIsNotNone(result["sources"]["cccanto"]["files"][0]["retrieved_at"])
            build_dictionary(self.data, ("cccanto",), force=True)
            self.assertEqual(download.call_count, 2)
