import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from agentic_workflow.common import read_records
from agentic_workflow.llm import LLMResponse
from agentic_workflow.translation.completion import finalize_translation
from agentic_workflow.translation.input import prepare_translation_input
from agentic_workflow.translation.workflow import TranslationSettings
from agentic_workflow.translation.cli import translate_command


def response(payload):
    return LLMResponse(json.dumps(payload, ensure_ascii=False), 'fake', {}, 0.1)


class TranslationCompletionTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.settings = TranslationSettings.from_dict({'model': {'model': 'fake'}})

    def prepare(self, predictions):
        path, _ = prepare_translation_input(sentences=[{'id': 'a', 'yue': '你好'}, {'id': 'b', 'yue': '唔该'}],
                                            output_dir=self.root / 'run')
        (path / 'draft_predictions.csv').write_text('id,prediction\n' + predictions, encoding='utf-8')
        return path

    def output(self, path):
        with (path / 'predictions.csv').open(encoding='utf-8', newline='') as f:
            return list(csv.DictReader(f))

    def test_complete_output_does_not_call_model_and_preserves_input_order(self):
        path = self.prepare('b,谢谢\na,你好\n')
        summary = finalize_translation(self.settings, path, client=SimpleNamespace(complete=lambda *a, **k: self.fail()))
        self.assertEqual(self.output(path), [{'id': 'a', 'prediction': '你好'}, {'id': 'b', 'prediction': '谢谢'}])
        self.assertEqual(summary['repaired_ids'], [])
        self.assertFalse((path / 'completion_repair').exists())
        with self.assertRaises(ValueError):
            finalize_translation(self.settings, path)

    def test_only_empty_and_missing_ids_are_retranslated_and_reviewed(self):
        path = self.prepare('a,你好\n')
        before = (path / 'draft_predictions.csv').read_bytes()
        stages = []
        def complete(messages, **kwargs):
            text = messages[0]['content']
            if '\n\n输入 JSON：\n' in text:
                items = json.loads(text.rsplit('\n\n输入 JSON：\n', 1)[1])
                stages.append('review')
                self.assertEqual([x['id'] for x in items], ['b'])
                return response({'reviews': [{'id': 'b', 'errors': []}]})
            items = json.loads(text.split('\n', 1)[1])
            self.assertEqual(items, [{'id': 'b', 'yue': '唔该'}])
            stages.append('translation')
            return response({'translations': [{'id': 'b', 'prediction': '谢谢'}]})
        summary = finalize_translation(self.settings, path, revise=True, client=SimpleNamespace(complete=complete))
        self.assertEqual(stages, ['translation', 'review'])
        self.assertEqual(summary['repaired_ids'], ['b'])
        self.assertEqual(summary['failed_ids'], [])
        self.assertEqual(before, (path / 'draft_predictions.csv').read_bytes())
        self.assertTrue((path / 'completion_repair' / 'records.jsonl').exists())
        self.assertEqual(self.output(path)[1]['prediction'], '谢谢')

    def test_blank_repair_retries_are_bounded_and_failure_is_explicit(self):
        path = self.prepare('a,你好\nb,   \n')
        calls = []
        def complete(*args, **kwargs):
            calls.append(1)
            return response({'translations': [{'id': 'b', 'prediction': '  '}]})
        self.settings.singleton_retries = 9
        summary = finalize_translation(self.settings, path, client=SimpleNamespace(complete=complete))
        self.assertEqual(len(calls), 2)
        self.assertEqual(summary['status'], 'partial')
        self.assertEqual(summary['failed_ids'], ['b'])
        self.assertEqual(self.output(path)[1], {'id': 'b', 'prediction': ''})
        self.assertIn('failed', (path / 'final_status.csv').read_text())

    def test_duplicate_and_unknown_ids_are_errors_before_model_calls(self):
        path = self.prepare('a,你好\na,重复\n')
        with self.assertRaises(ValueError):
            finalize_translation(self.settings, path)
        (path / 'draft_predictions.csv').write_text('id,prediction\nx,额外\n', encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'unexpected IDs'):
            finalize_translation(self.settings, path)

    def test_repair_reviewer_failure_is_not_reported_as_success(self):
        path = self.prepare('a,你好\nb,\n')
        def complete(messages, **kwargs):
            if '\n\n输入 JSON：\n' in messages[0]['content']:
                return response({'reviews': []})
            return response({'translations': [{'id': 'b', 'prediction': '谢谢'}]})
        summary = finalize_translation(self.settings, path, review=True, client=SimpleNamespace(complete=complete))
        self.assertEqual(summary['failed_ids'], [])
        self.assertEqual(summary['review_failed_ids'], ['b'])
        self.assertEqual(summary['status'], 'partial')

    def test_cli_can_recover_initial_translation_failure_without_false_exit(self):
        config = self.root / 'config.json'
        config.write_text(json.dumps({'model': {'model': 'fake', 'base_url': 'http://fake'}}))
        calls = []
        def complete(messages, **kwargs):
            items = json.loads(messages[0]['content'].split('\n', 1)[1])
            calls.append(1)
            prediction = '' if len(calls) <= 2 else '你好'
            return response({'translations': [{'id': items[0]['id'], 'prediction': prediction}]})
        with patch('agentic_workflow.llm.ChatClient.from_mapping', return_value=SimpleNamespace(complete=complete)):
            result = translate_command(SimpleNamespace(config=str(config), batch_size=None, input=None,
                sentence=['你好'], output_dir=str(self.root / 'cli'), review=False, revise=False))
        self.assertEqual(result['status'], 'completed')
        self.assertEqual(result['nonempty_rows'], 1)
        self.assertEqual(len(calls), 3)


if __name__ == '__main__':
    unittest.main()
