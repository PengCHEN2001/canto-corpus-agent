import unittest
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from agentic_workflow.common import index_by_id
from agentic_workflow.llm import as_list, load_project_env, parse_json


class LLMHelperTest(unittest.TestCase):
    def test_project_env_loads_key_without_overriding_existing_environment(self):
        with TemporaryDirectory() as temporary, patch.dict(os.environ, {"TEST_CANTO_KEY": "already-set"}):
            path = Path(temporary) / ".env"
            path.write_text("# local settings\nTEST_CANTO_KEY=from-file\nTEST_CANTO_OTHER='secret-value'\n")
            try:
                load_project_env(path)
                self.assertEqual(os.environ["TEST_CANTO_KEY"], "already-set")
                self.assertEqual(os.environ["TEST_CANTO_OTHER"], "secret-value")
            finally:
                os.environ.pop("TEST_CANTO_OTHER", None)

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


if __name__ == "__main__":
    unittest.main()
