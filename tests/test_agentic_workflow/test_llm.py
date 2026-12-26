import unittest

from agentic_workflow.common import get_record, index_by_id
from agentic_workflow.llm import as_list, parse_json


class LLMHelperTest(unittest.TestCase):
    def test_parse_json_accepts_fenced_array(self):
        self.assertEqual(parse_json('```json\n["甲", "乙"]\n```'), ["甲", "乙"])

    def test_as_list_accepts_common_response_keys(self):
        self.assertEqual(as_list({"pairs": [1, 2]}), [1, 2])
        self.assertEqual(as_list([1, 2]), [1, 2])

    def test_index_by_id_rejects_duplicate_ids(self):
        with self.assertRaises(ValueError):
            index_by_id([{"id": "a"}, {"id": "a"}], ["a"])

    def test_index_by_id_rejects_missing_ids(self):
        with self.assertRaises(ValueError):
            index_by_id([{"id": "a"}], ["a", "b"])

    def test_get_record_returns_latest_matching_record(self):
        records = [
            {"record_type": "comparison", "status": "pending"},
            {"record_type": "comparison", "status": "completed"},
        ]
        self.assertEqual(get_record(records, "comparison")["status"], "completed")


if __name__ == "__main__":
    unittest.main()
