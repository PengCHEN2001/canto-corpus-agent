import csv
from concurrent.futures import Future
from contextlib import redirect_stderr
from errno import EADDRINUSE
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from agentic_workflow.llm import LLMResponse
from agentic_workflow.translation.workflow import TranslationSettings
from agentic_workflow.web import Job, WebServer, generation_settings, main, translate_job, translation_progress


class WebJobTest(unittest.TestCase):
    def test_generation_uses_dynamic_seeds_for_every_config_source(self):
        placeholder_url = "TODO: replace with your base url"
        cases = (
            ("custom.json", placeholder_url, True, False),
            ("config.json", "https://example.com/v1", False, False),
            ("config.json", placeholder_url, False, True),
            ("config.example.json", placeholder_url, False, True),
        )
        for filename, base_url, explicit, from_env in cases:
            with self.subTest(filename=filename, base_url=base_url), TemporaryDirectory() as temporary:
                config_dir = Path(temporary)
                path = config_dir / filename
                config = {"seed_corpus": "frozen.csv", "model": {"model": "mock", "base_url": base_url}}
                path.write_text(json.dumps(config), encoding="utf-8")
                with (
                    patch("agentic_workflow.web.CONFIG_DIR", config_dir),
                    patch("agentic_workflow.web.load_project_env") as load_env,
                ):
                    settings = generation_settings(path if explicit else None)

                self.assertIsNone(settings["seed_corpus"])
                self.assertEqual(load_env.called, from_env)
                self.assertEqual(settings["model"].get("base_url"), None if from_env else base_url)
                self.assertEqual(json.loads(path.read_text(encoding="utf-8")), config)

    def test_port_conflict_reports_the_port_and_closes_the_socket(self):
        error = StringIO()
        with (
            patch("sys.argv", ["web", "--port", "9876"]),
            patch("socketserver.socket.socket") as socket,
            patch.object(WebServer, "server_bind", side_effect=OSError(EADDRINUSE, "Address already in use")),
            redirect_stderr(error),
            self.assertRaises(SystemExit) as exit_,
        ):
            main()
        self.assertEqual(exit_.exception.code, 1)
        self.assertIn("Port 9876 is already in use", error.getvalue())
        self.assertIn("--port", error.getvalue())
        socket.return_value.close.assert_called_once()

    def test_partial_translation_exports_source_order_and_status(self):
        rows = [{"id": "second", "yue": "我返屋企。"}, {"id": "first", "yue": "你想去邊？"}]
        settings = TranslationSettings({"model": "mock"}, batch_size=1, singleton_retries=0)

        def complete(messages, **_):
            prompt = messages[0]["content"]
            item = json.loads(prompt.splitlines()[-1])[0]
            if prompt.startswith("你负责审查"):
                result = {"reviews": [{"id": item["id"], "errors": []}]}
            elif item["id"] == "second":
                result = {"translations": [{"id": item["id"], "prediction": "我回家。"}]}
            else:
                raise OSError("test failure")
            return LLMResponse(json.dumps(result), "mock", {}, 0)

        with TemporaryDirectory() as temporary, patch(
            "agentic_workflow.web.ChatClient.from_mapping", return_value=Mock(complete=complete)
        ):
            job = Job("example", "translation", Path(temporary) / "job", len(rows))
            job.future = Future()
            job.future.set_result(translate_job(rows, settings, job.directory))
            status = job.status()
            self.assertEqual((status["state"], status["exported"], status["total"]), ("partial", 1, 2))
            self.assertEqual(status["download"], "/api/jobs/example/result")
            with job.output.open(encoding="utf-8", newline="") as stream:
                result = list(csv.DictReader(stream))
            self.assertEqual(
                [(row["id"], row["yue"], row["cmn"], row["translation_status"]) for row in result],
                [("second", "我返屋企。", "我回家。", "complete"), ("first", "你想去邊？", "", "failed")],
            )

    def test_review_progress_counts_each_processed_sentence_once(self):
        with TemporaryDirectory() as temporary:
            path = Path(temporary)
            (path / "review.csv").write_text(
                "id,review_status\na,needs_revision\na,needs_revision\nb,pending\nc,no_issue_detected\n",
                encoding="utf-8",
            )
            self.assertEqual(translation_progress(path), ("reviewing", 2))
