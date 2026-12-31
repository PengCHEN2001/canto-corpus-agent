"""Local web interface for generation and translation jobs."""

import argparse
from concurrent.futures import Future, ThreadPoolExecutor
import csv
from dataclasses import dataclass, field
from errno import EADDRINUSE
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import logging
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit
from uuid import uuid4

from evaluation.eval_code.common import indexed, read_csv

from .common import ROOT
from .config import ExperimentConfig
from .corpus_translation import run_corpus_translation
from .llm import ChatClient, load_project_env
from .schemas import write_csv
from .translation.input import load_translation_input
from .translation.workflow import TranslationSettings
from .workflow import run_agent

UI_DIR = Path(__file__).with_name("web_ui")
CONFIG_DIR = Path(__file__).parent
ASSETS = {"/": ("index.html", "text/html"), "/style.css": ("style.css", "text/css"),
          "/app.js": ("app.js", "text/javascript"), "/messages.js": ("messages.js", "text/javascript")}
UPLOAD_FORMATS = {"text/csv": ".csv", "application/json": ".json"}
MAX_BODY = 10 * 1024 * 1024


def read_config(path):
    config = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError(f"{path.name} must contain a JSON object")
    return config


def generation_settings(path):
    local_config = CONFIG_DIR / "config.json"
    use_project_env = False
    if path is not None:
        config = read_config(path)
    elif local_config.is_file():
        config = read_config(local_config)
        use_project_env = config["model"].get("base_url") == "TODO: replace with your base url"
    else:
        config = read_config(CONFIG_DIR / "config.example.json")
        use_project_env = True
    if use_project_env:
        load_project_env()
        config["model"].pop("base_url", None)
        config["model"].update(model=os.environ.get("LLM_MODEL") or config["model"]["model"],
                               base_url_env="LLM_BASE_URL", api_key_env="LLM_API_KEY")
    config["seed_corpus"] = None
    return config


def translate_job(rows, settings, output_dir):
    client = ChatClient.from_mapping(settings.model)
    run_dir, summary = run_corpus_translation(rows, settings, output_dir, client=client)
    predictions = indexed(read_csv(run_dir / "predictions.csv", {"id", "prediction"}), "id", "predictions.csv")
    statuses = indexed(read_csv(run_dir / "final_status.csv", {"id", "status", "review_status"}), "id", "final_status.csv")
    result = [
        {**row, "cmn": predictions[row["id"]]["prediction"],
         "translation_status": statuses[row["id"]]["status"], "review_status": statuses[row["id"]]["review_status"]}
        for row in rows
    ]
    write_csv(run_dir / "translation.csv", result, ("id", "yue", "cmn", "translation_status", "review_status"))
    return summary


def translation_progress(path):
    if (path / "final_status.csv").is_file() or (path / "completion_repair").is_dir():
        return "finalizing", None
    if (path / "revision_status.csv").is_file():
        return "revising", None
    for filename, column, stage in (
        ("review.csv", "review_status", "reviewing"),
        ("translation_status.csv", "status", "translating"),
    ):
        checkpoint = path / filename
        if checkpoint.is_file():
            with checkpoint.open(encoding="utf-8", newline="") as stream:
                processed = {row["id"] for row in csv.DictReader(stream) if row[column] != "pending"}
            return stage, len(processed)
    return "translating", 0


@dataclass
class Job:
    id: str
    kind: str
    directory: Path
    total: int
    targets: tuple[tuple[str, int], ...] = ()
    generated: dict[str, int] = field(default_factory=dict)
    future: Future = field(init=False, repr=False)

    @property
    def output(self):
        name = "agent.csv" if self.kind == "generation" else "translation.csv"
        return self.directory / name

    def status(self):
        update = {"id": self.id, "state": "queued", "stage": "queued", "total": self.total}
        generated = self.generated.copy()
        if self.targets:
            update["topics"] = [{"topic": topic, "target": target, "generated": generated.get(topic, 0)}
                                for topic, target in self.targets]
        if self.future.done():
            try:
                summary = self.future.result()
            except Exception:
                return {**update, "state": "failed", "stage": "failed", "error_code": "job_failed"}
            if self.kind == "generation":
                update["topics"] = [
                    {"topic": row["topic"], "target": row["requested_pairs"], "generated": row["generated_yue"],
                     "exported": row["exported_pairs"], "reason": row["reason"]}
                    for row in summary["topics"]
                ]
                exported = summary["exported_pairs"]
                if summary["error"]:
                    update["error_code"] = f"{summary['error']['stage']}_failed"
            else:
                exported = summary["nonempty_rows"]
                update["review_failures"] = len(summary["review_failed_ids"])
            state = summary["status"] if exported else "failed"
            return {**update, "state": state, "stage": state, "exported": exported,
                    "download": f"/api/jobs/{self.id}/result" if self.output.is_file() else None}
        if not self.future.running():
            return update

        update["state"] = "running"
        if self.kind == "translation":
            update["stage"], update["processed"] = translation_progress(self.directory)
        elif (self.directory / "generation_summary.json").is_file():
            update["stage"], update["processed"] = translation_progress(self.directory / "translation")
            update["stage_total"] = sum(generated.values())
        elif (self.directory / "scenario_plans.json").is_file():
            update.update(stage="generating", processed=sum(generated.values()))
        elif (self.directory / "seeds" / "metadata.json").is_file():
            update["stage"] = "planning"
        else:
            update["stage"] = "seeding"
        return update


class WebServer(ThreadingHTTPServer):
    def __init__(self, port, generation_config, translation_config, output_dir):
        self.generation_config = generation_config
        self.translation_config = translation_config
        self.output_dir = output_dir
        self.jobs = {}
        self.worker = ThreadPoolExecutor(max_workers=1)
        super().__init__(("127.0.0.1", port), Handler)

    def submit(self, kind, value):
        job_id = uuid4().hex
        directory = self.output_dir / job_id
        if kind == "generation":
            job = Job(job_id, kind, directory, sum(target for _, target in value.topic_targets), value.topic_targets)
            job.future = self.worker.submit(run_agent, value, directory, on_generated=job.generated.__setitem__)
        else:
            if self.translation_config:
                config = read_config(self.translation_config)
            else:
                config = generation_settings(self.generation_config)
                config = {**config.get("translation", {}), "model": config["model"]}
            settings = TranslationSettings.from_dict(config)
            job = Job(job_id, kind, directory, len(value))
            job.future = self.worker.submit(translate_job, value, settings, directory)
        job.future.add_done_callback(log_failure)
        self.jobs[job_id] = job
        return job

    def server_close(self):
        super().server_close()
        self.worker.shutdown(wait=False, cancel_futures=True)


def log_failure(future):
    if not future.cancelled() and (error := future.exception()) is not None:
        logging.error("Web job failed", exc_info=error)


class Handler(BaseHTTPRequestHandler):
    def send_content(self, status, content, mime, filename=None):
        self.send_response(status)
        self.send_header("Content-Type", f"{mime}; charset=utf-8")
        self.send_header("Content-Length", str(len(content)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        if filename is not None:
            self.send_header("Content-Disposition", f'attachment; filename="{filename}"')
        self.end_headers()
        self.wfile.write(content)

    def send_json(self, status, value):
        self.send_content(status, json.dumps(value, ensure_ascii=False).encode("utf-8"), "application/json")

    def send_problem(self, status, code):
        self.send_json(status, {"error_code": code})

    def local_request(self):
        port = self.server.server_port
        hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}
        origins = {f"http://{host}" for host in hosts}
        origin = self.headers.get("Origin")
        if self.headers.get("Host") in hosts and (origin is None or origin in origins):
            return True
        self.send_problem(HTTPStatus.FORBIDDEN, "forbidden")
        return False

    def do_GET(self):
        if not self.local_request():
            return
        path = urlsplit(self.path).path
        if path in ASSETS:
            name, mime = ASSETS[path]
            self.send_content(HTTPStatus.OK, (UI_DIR / name).read_bytes(), mime)
            return
        parts = path.split("/")
        if len(parts) >= 4 and parts[1:3] == ["api", "jobs"]:
            job = self.server.jobs.get(parts[3])
            if job is not None:
                if len(parts) == 4:
                    self.send_json(HTTPStatus.OK, job.status())
                    return
                if parts[4:] == ["result"] and job.future.done() and job.output.is_file():
                    self.send_content(HTTPStatus.OK, job.output.read_bytes(), "text/csv", job.output.name)
                    return
        self.send_problem(HTTPStatus.NOT_FOUND, "not_found")

    def do_POST(self):
        if not self.local_request():
            return
        path = urlsplit(self.path).path
        if path not in {"/api/jobs/generation", "/api/jobs/translation"}:
            self.send_problem(HTTPStatus.NOT_FOUND, "endpoint_not_found")
            return
        kind = path.rsplit("/", 1)[1]
        mime = self.headers.get_content_type()
        error_code = "missing_input"
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if size > MAX_BODY:
                self.send_problem(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, "too_large")
                return
            if size < 1:
                self.send_problem(HTTPStatus.BAD_REQUEST, "missing_input")
                return
            if mime not in UPLOAD_FORMATS or (kind == "generation" and mime != "application/json"):
                self.send_problem(HTTPStatus.UNSUPPORTED_MEDIA_TYPE, "unsupported_format")
                return
            body = self.rfile.read(size)
            if kind == "generation":
                error_code = "invalid_generation"
                request = json.loads(body)
                targets = request.get("topic_targets") if isinstance(request, dict) else None
                error_code = "configuration_error"
                config = generation_settings(self.server.generation_config)
                config.pop("topics", None)
                config.pop("target_pairs", None)
                error_code = "invalid_generation"
                value = ExperimentConfig.from_dict({**config, "topic_targets": targets})
                error_code = "configuration_error"
                value.check_model_endpoint()
            else:
                error_code = "invalid_corpus"
                with TemporaryDirectory() as directory:
                    upload = Path(directory) / f"corpus{UPLOAD_FORMATS[mime]}"
                    upload.write_bytes(body)
                    value = load_translation_input(upload)
            error_code = "configuration_error"
            job = self.server.submit(kind, value)
        except (ValueError, KeyError, TypeError, OSError) as exc:
            logging.warning("Rejected Web submission (%s): %s", error_code, exc)
            self.send_problem(HTTPStatus.BAD_REQUEST, error_code)
            return
        self.send_json(HTTPStatus.ACCEPTED, {"id": job.id})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--generation-config", type=Path)
    parser.add_argument("--translation-config", type=Path)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "runs" / "web")
    args = parser.parse_args()
    try:
        server = WebServer(args.port, args.generation_config, args.translation_config, args.output_dir)
    except OSError as exc:
        if exc.errno != EADDRINUSE:
            raise
        parser.exit(1, f"Port {args.port} is already in use. Open http://127.0.0.1:{args.port} if the Web UI "
                       "is already running, or use --port to select a free port.\n")
    with server:
        print(f"Web UI: http://127.0.0.1:{server.server_port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
