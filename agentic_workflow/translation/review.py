"""Three-category internal translation review; no numerical scoring."""

from collections import Counter
import json
from pathlib import Path
import time

from evaluation.eval_code.common import indexed, read_csv

from ..common import append_jsonl, read_records
from ..llm import ChatClient, parse_json
from ..schemas import TraceWriter
from .input import load_translation_input
from .workflow import _checkpoint


REVIEW_PROMPT = Path(__file__).with_name("prompts") / "review_v1.md"
CATEGORIES = {"意思错误", "信息遗漏或添加", "中文表达问题"}


def parse_reviews(content, batch):
    payload = parse_json(content)
    reviews = payload.get("reviews") if isinstance(payload, dict) else payload
    if not isinstance(reviews, list):
        raise ValueError("review response requires a reviews array")
    expected = {item["id"]: item for item in batch}
    results = {}
    for item in reviews:
        if not isinstance(item, dict) or not isinstance(item.get("id"), str):
            raise ValueError("each review requires a string id")
        item_id = item["id"]
        if item_id not in expected or item_id in results:
            raise ValueError(f"unknown or duplicate review id {item_id!r}")
        issues = item.get("errors")
        if not isinstance(issues, list):
            raise ValueError(f"{item_id}: errors must be an array, even when empty")
        validated = []
        for issue in issues:
            if (not isinstance(issue, dict) or not isinstance(issue.get("category"), str)
                    or issue["category"] not in CATEGORIES):
                raise ValueError(f"{item_id}: invalid error category")
            suggestion = issue.get("suggestion")
            if not isinstance(suggestion, str) or not suggestion.strip():
                raise ValueError(f"{item_id}: suggestion must be nonempty")
            terms = issue.get("lookup_terms", [])
            if not isinstance(terms, list) or any(not isinstance(t, str) or not t.strip() for t in terms):
                raise ValueError(f"{item_id}: lookup_terms must be a list of nonempty strings")
            validated.append({"category": issue["category"], "suggestion": suggestion,
                              "lookup_terms": list(dict.fromkeys(t.strip() for t in terms))})
        results[item_id] = validated
    missing = sorted(set(expected) - set(results))
    if missing:
        raise ValueError(f"review response missing IDs: {missing}")
    return results


def run_translation_review(settings, run_dir, client=None):
    run_dir = Path(run_dir)
    records_path = run_dir / "records.jsonl"
    previous = read_records(records_path)
    if any(record.get("stage") == "translation_review" for record in previous):
        raise ValueError("translation review already started here; keep this run as evidence")
    if not any(record.get("record_type") == "translation_summary"
               and record.get("stage") == "initial_translation" for record in previous):
        raise ValueError("initial translation must finish before review")
    sources = load_translation_input(run_dir / "inputs.csv")
    predictions_path = run_dir / "draft_predictions.csv"
    predictions = indexed(read_csv(predictions_path, {"id", "prediction"}), "id", predictions_path)
    if set(predictions) != {row["id"] for row in sources}:
        raise ValueError("draft prediction IDs do not match the prepared inputs")
    output_paths = [run_dir / "review_results.jsonl", run_dir / "review.csv"]
    if any(path.exists() for path in output_paths):
        raise ValueError("review output already exists")
    prompt = REVIEW_PROMPT.read_text(encoding="utf-8")
    trace = TraceWriter(records_path)
    append_jsonl(records_path, {
        "record_type": "config", "mode": "translation", "stage": "translation_review",
        "status": "running", "batch_size": settings.review_batch_size,
        "max_tokens": settings.review_max_tokens, "singleton_retries": settings.singleton_retries,
        "model": settings.model, "temperature": settings.model.get("review_temperature", 0),
    })
    append_jsonl(records_path, {"record_type": "prompt", "name": REVIEW_PROMPT.name, "content": prompt})
    items = [{"id": row["id"], "yue": row["yue"], "prediction": predictions[row["id"]]["prediction"]}
             for row in sources]
    outcomes = {
        item["id"]: {"id": item["id"], "status": "pending" if item["prediction"].strip() else "not_translated",
                     "needs_revision": False, "issues": None, "error": ""}
        for item in items
    }
    calls = 0

    def save():
        flattened = []
        for item in items:
            outcome = outcomes[item["id"]]
            for issue in outcome["issues"] or [{}]:
                flattened.append({**item, "review_status": outcome["status"],
                                  "needs_revision": outcome["needs_revision"], "error": outcome["error"], **issue,
                                  "lookup_terms": json.dumps(issue.get("lookup_terms", []), ensure_ascii=False)})
        _checkpoint(run_dir / "review.csv", (
            "id", "yue", "prediction", "review_status", "needs_revision", "category", "suggestion", "lookup_terms", "error",
        ), flattened)

    def publish(item_id, status, issues=None, error=""):
        outcome = outcomes[item_id]
        outcome.update(status=status, issues=issues, error=error,
                       needs_revision=bool(issues))
        append_jsonl(run_dir / "review_results.jsonl", outcome)
        save()

    def review_batch(batch, parent_call=None, retries_left=None):
        nonlocal calls
        calls += 1
        call_id = calls
        response = None
        started = time.monotonic()
        try:
            response = client.complete(
                [{"role": "user", "content": prompt + "\n\n输入 JSON：\n" + json.dumps(batch, ensure_ascii=False)}],
                temperature=settings.model.get("review_temperature", 0), max_tokens=settings.review_max_tokens,
            )
            issues_by_id = parse_reviews(response.content, batch)
            error = None
        except (OSError, ValueError, KeyError, TypeError, IndexError, AttributeError) as exc:
            error = f"{type(exc).__name__}: {exc}"
        record = {
            "mode": "translation", "stage": "translation_review", "call_id": call_id,
            "parent_call": parent_call, "status": "failed" if error else "completed",
            "input": batch, "error": error, "elapsed_seconds": time.monotonic() - started,
        }
        if response is not None:
            record.update(raw_response=response.content, model=response.model, usage=response.usage,
                          latency_seconds=response.latency_seconds)
        trace.write(record)
        if error is None:
            for item in batch:
                issues = issues_by_id[item["id"]]
                status = "needs_revision" if issues else "no_issue_detected"
                publish(item["id"], status, issues)
        elif len(batch) > 1:
            middle = len(batch) // 2
            review_batch(batch[:middle], parent_call=call_id)
            review_batch(batch[middle:], parent_call=call_id)
        else:
            remaining = settings.singleton_retries if retries_left is None else retries_left
            if remaining:
                review_batch(batch, parent_call=call_id, retries_left=remaining - 1)
            else:
                publish(batch[0]["id"], "review_failed", error=error)

    save()
    eligible = [item for item in items if item["prediction"].strip()]
    for item in items:
        if not item["prediction"].strip():
            publish(item["id"], "not_translated")
    if eligible:
        client = client or ChatClient.from_mapping(settings.model)
    for start in range(0, len(eligible), settings.review_batch_size):
        review_batch(eligible[start:start + settings.review_batch_size])
    counts = Counter(outcome["status"] for outcome in outcomes.values())
    failed_ids = [item_id for item_id, outcome in outcomes.items() if outcome["status"] == "review_failed"]
    summary = {
        "record_type": "review_summary", "mode": "translation", "stage": "translation_review",
        "status": "partial" if failed_ids or counts["not_translated"] else "completed",
        "input_rows": len(items), "reviewed_rows": len(eligible) - len(failed_ids),
        "status_counts": dict(counts), "failed_ids": failed_ids, "calls": calls,
        "revision_performed": False,
    }
    append_jsonl(records_path, summary)
    return summary
