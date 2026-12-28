"""Batched first-draft translation. Review and revision are added separately."""

import csv
from dataclasses import dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
import time

from evaluation.eval_code.translate_local import PROMPT

from ..common import append_jsonl, read_records
from ..llm import ChatClient, parse_json
from ..schemas import TraceWriter
from .input import load_translation_input, normalize_translation_input


@dataclass
class TranslationSettings:
    model: dict
    batch_size: int = 10
    singleton_retries: int = 1
    review_batch_size: int = 10
    review_max_tokens: int = 6000
    max_revisions: int = 2
    dictionary_lookup: str | None = None

    @classmethod
    def from_dict(cls, payload):
        model = payload.get("model")
        if not isinstance(model, dict) or not isinstance(model.get("model"), str) or not model["model"].strip():
            raise ValueError("translation config requires a model object with a model name")
        batch_size = payload.get("batch_size", 10)
        retries = payload.get("singleton_retries", 1)
        review_batch_size = payload.get("review_batch_size", 10)
        review_max_tokens = payload.get("review_max_tokens", 6000)
        max_revisions = payload.get("max_revisions", 2)
        if type(max_revisions) is not int or not 0 <= max_revisions <= 2:
            raise ValueError("max_revisions must be an integer between 0 and 2")
        for name, value, minimum in (("batch_size", batch_size, 1), ("singleton_retries", retries, 0),
                                     ("review_batch_size", review_batch_size, 1),
                                     ("review_max_tokens", review_max_tokens, 1)):
            if type(value) is not int or value < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}")
        max_tokens = model.get("max_tokens", 3000)
        if type(max_tokens) is not int or max_tokens < 1:
            raise ValueError("max_tokens must be a positive integer")
        dictionary_lookup = payload.get("dictionary_lookup")
        if dictionary_lookup is not None and (not isinstance(dictionary_lookup, str)
                                              or not dictionary_lookup.strip()
                                              or ":" not in dictionary_lookup):
            raise ValueError("dictionary_lookup must be null or module:function")
        return cls(dict(model), batch_size, retries, review_batch_size, review_max_tokens,
                   max_revisions, dictionary_lookup)


def parse_translations(content, expected_ids):
    payload = parse_json(content)
    items = payload.get("translations") if isinstance(payload, dict) else payload
    if not isinstance(items, list):
        raise ValueError("response requires a translations list")
    result = {}
    for item in items:
        if not isinstance(item, dict) or not isinstance(item.get("id"), str):
            raise ValueError("each translation requires a string id")
        item_id = item["id"]
        if item_id in result:
            raise ValueError(f"duplicate translation id {item_id!r}")
        prediction = item.get("prediction")
        if not isinstance(prediction, str) or not prediction.strip():
            raise ValueError(f"{item_id}: prediction must be nonempty text")
        result[item_id] = prediction
    missing = sorted(set(expected_ids) - set(result))
    unexpected = sorted(set(result) - set(expected_ids))
    if missing or unexpected:
        raise ValueError(f"translation IDs do not match; missing={missing}, unexpected={unexpected}")
    return result


def _checkpoint(path, fieldnames, rows):
    """Keep a complete, readable snapshot, including pending and failed IDs."""
    with NamedTemporaryFile(mode="w", encoding="utf-8", newline="", dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        writer = csv.DictWriter(stream, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def run_initial_translation(rows, settings, run_dir, client=None):
    rows = normalize_translation_input(rows)
    run_dir = Path(run_dir)
    records_path = run_dir / "records.jsonl"
    # A prepared directory can only run this stage once. Keep completed or
    # interrupted attempts intact rather than silently overwriting evidence.
    previous = read_records(records_path)
    if load_translation_input(run_dir / "inputs.csv") != rows:
        raise ValueError("translation rows differ from the prepared inputs.csv")
    if any(record.get("stage") == "initial_translation" for record in previous):
        raise ValueError("initial translation already started here; prepare a new run directory")
    for name in ("draft_predictions.csv", "translation_status.csv"):
        if (run_dir / name).exists():
            raise ValueError(f"output already exists: {name}")
    client = client or ChatClient.from_mapping(settings.model)
    trace = TraceWriter(records_path)
    append_jsonl(records_path, {
        "record_type": "config", "mode": "translation", "stage": "initial_translation",
        "status": "running", "batch_size": settings.batch_size,
        "singleton_retries": settings.singleton_retries, "model": settings.model,
    })
    append_jsonl(records_path, {"record_type": "prompt", "name": "baseline_translation", "content": PROMPT})
    results = {row["id"]: {"id": row["id"], "prediction": "", "status": "pending", "error": ""} for row in rows}
    calls = 0

    def save():
        ordered = [results[row["id"]] for row in rows]
        _checkpoint(run_dir / "draft_predictions.csv", ("id", "prediction"), ordered)
        _checkpoint(run_dir / "translation_status.csv", ("id", "status", "error"), ordered)

    def translate_batch(batch, parent_call=None, retries_left=None):
        nonlocal calls
        calls += 1
        call_id = calls
        response = None
        started = time.monotonic()
        try:
            response = client.complete(
                [{"role": "user", "content": PROMPT + "\n" + json.dumps(batch, ensure_ascii=False)}],
                temperature=settings.model.get("temperature", 0),
                max_tokens=settings.model.get("max_tokens", 3000),
            )
            predictions = parse_translations(response.content, [row["id"] for row in batch])
            error = None
        except (OSError, ValueError, KeyError, TypeError, IndexError, AttributeError) as exc:
            error = f"{type(exc).__name__}: {exc}"
        record = {
            "mode": "translation", "stage": "initial_translation", "call_id": call_id,
            "parent_call": parent_call, "status": "failed" if error else "completed",
            "input": batch, "error": error, "elapsed_seconds": time.monotonic() - started,
        }
        if response is not None:
            record.update({"raw_response": response.content, "model": response.model,
                           "usage": response.usage, "latency_seconds": response.latency_seconds})
        trace.write(record)
        if error is None:
            for item_id, prediction in predictions.items():
                results[item_id].update(prediction=prediction, status="translated", error="")
            save()
        elif len(batch) > 1:
            middle = len(batch) // 2
            translate_batch(batch[:middle], parent_call=call_id)
            translate_batch(batch[middle:], parent_call=call_id)
        else:
            remaining = settings.singleton_retries if retries_left is None else retries_left
            if remaining:
                translate_batch(batch, parent_call=call_id, retries_left=remaining - 1)
            else:
                results[batch[0]["id"]].update(status="failed", error=error)
                save()

    save()
    for start in range(0, len(rows), settings.batch_size):
        translate_batch(rows[start:start + settings.batch_size])
    failed_ids = [row["id"] for row in rows if results[row["id"]]["status"] == "failed"]
    summary = {
        "record_type": "translation_summary", "mode": "translation", "stage": "initial_translation",
        "status": "partial" if failed_ids else "completed", "input_rows": len(rows),
        "translated_rows": len(rows) - len(failed_ids), "failed_ids": failed_ids, "calls": calls,
        "prediction_path": "draft_predictions.csv", "status_path": "translation_status.csv",
        "review_performed": False, "created_at": datetime.now(timezone.utc).isoformat(),
    }
    append_jsonl(records_path, summary)
    return summary
