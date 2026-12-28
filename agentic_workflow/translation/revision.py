"""Revise any reported error, optionally query a dictionary, and recheck twice."""

from collections import Counter
import json
from pathlib import Path
import time

from dictionary.tools import LOOKUP_TERMS_TOOL, MAX_TERMS, lookup_terms
from evaluation.eval_code.common import indexed, read_csv

from ..common import append_jsonl, read_records
from ..llm import ChatClient, parse_json
from ..schemas import TraceWriter
from .input import load_translation_input
from .review import REVIEW_PROMPT, parse_reviews
from .workflow import _checkpoint, parse_translations


PROMPT_DIR = Path(__file__).with_name("prompts")


def _dictionary_results(issues, lookup):
    terms = list(dict.fromkeys(term for issue in issues for term in issue.get("lookup_terms", [])))
    results = []
    for start in range(0, len(terms), MAX_TERMS):
        batch = terms[start:start + MAX_TERMS]
        try:
            response = lookup(terms=batch)
            json.dumps(response, ensure_ascii=False, allow_nan=False)
            if "error" in response:
                code = response["error"]["code"]
                failure = {"status": "unavailable" if code == "dictionary_unavailable" else "failed",
                           "error_code": code, "error": response["error"]["message"]}
            else:
                by_query = {item["query"]: item for item in response["results"]}
                hits = []
                for term in batch:
                    item = by_query[term]
                    result = {"term": term, "status": "found" if item["found"] else "not_found",
                              "entries": item["entries"]}
                    if item.get("truncated"):
                        result["truncated"] = True
                    hits.append(result)
                results.extend(hits)
                continue
        except Exception:
            failure = {"status": "failed", "error_code": "internal_error", "error": "Dictionary lookup failed."}
        results.extend({"term": term, **failure} for term in batch)
    return results


def run_translation_revision(settings, run_dir, client=None, dictionary_lookup=None):
    run_dir = Path(run_dir)
    records_path = run_dir / "records.jsonl"
    records = read_records(records_path)
    if any(record.get("stage") == "translation_revision" for record in records):
        raise ValueError("revision already started here; preserve this run")
    if not any(record.get("record_type") == "review_summary" for record in records):
        raise ValueError("initial review must finish before revision")
    sources = load_translation_input(run_dir / "inputs.csv")
    drafts = indexed(read_csv(run_dir / "draft_predictions.csv", {"id", "prediction"}), "id", "drafts")
    reviews = indexed(read_records(run_dir / "review_results.jsonl"), "id", "reviews")
    expected_ids = {row["id"] for row in sources}
    if set(drafts) != expected_ids or set(reviews) != expected_ids:
        raise ValueError("draft/review IDs do not match translation inputs")
    for name in ("selected_predictions.csv", "revision_status.csv", "revision_history.jsonl"):
        if (run_dir / name).exists():
            raise ValueError(f"revision output already exists: {name}")
    lookup = dictionary_lookup if dictionary_lookup is not None else lookup_terms
    states = {}
    for source in sources:
        item_id = source["id"]
        draft = drafts[item_id]["prediction"]
        outcome = reviews[item_id]
        status = outcome.get("status")
        if status not in {"no_issue_detected", "needs_revision", "review_failed", "not_translated"}:
            raise ValueError(f"{item_id}: invalid initial review status")
        issues = outcome.get("issues")
        if status in {"no_issue_detected", "needs_revision"}:
            parsed = parse_reviews(json.dumps({"reviews": [{"id": item_id, "errors": issues}]}),
                                   [{**source, "prediction": draft}])[item_id]
            if bool(parsed) != (status == "needs_revision"):
                raise ValueError(f"{item_id}: review status conflicts with the error list")
        states[item_id] = {
            **source, "original_prediction": draft, "prediction": draft, "original_issues": issues or [],
            "working_prediction": draft, "working_issues": issues or [], "rounds": 0,
            "last_candidate": "", "candidate_issues": None,
            "status": "unresolved" if status == "needs_revision" else status,
            "error": outcome.get("error", ""), "active": status == "needs_revision",
        }
    revision_prompt = (PROMPT_DIR / "revision_v1.md").read_text(encoding="utf-8")
    comparison_prompt = ((PROMPT_DIR / "revision_review_v1.md").read_text(encoding="utf-8")
                         + "\n" + REVIEW_PROMPT.read_text(encoding="utf-8"))
    append_jsonl(records_path, {
        "record_type": "config", "stage": "translation_revision", "mode": "translation",
        "model": settings.model, "max_revisions": settings.max_revisions, "batch_size": settings.batch_size,
        "review_batch_size": settings.review_batch_size, "singleton_retries": settings.singleton_retries,
        "review_max_tokens": settings.review_max_tokens,
        "selection_rule": "recheck reports an empty errors array",
        "dictionary_lookup": "injected callable" if dictionary_lookup is not None else LOOKUP_TERMS_TOOL["function"]["name"],
        "dictionary_tool": LOOKUP_TERMS_TOOL,
    })
    for name, prompt in (("revision_v1.md", revision_prompt), ("revision_review_v1.md", comparison_prompt)):
        append_jsonl(records_path, {"record_type": "prompt", "name": name, "content": prompt})
    trace = TraceWriter(records_path)
    calls = 0

    def save():
        _checkpoint(run_dir / "selected_predictions.csv", ("id", "prediction"), list(states.values()))
        rows = [{**state, "candidate_issues": json.dumps(state["candidate_issues"], ensure_ascii=False),
                 "original_issues": json.dumps(state["original_issues"], ensure_ascii=False)} for state in states.values()]
        _checkpoint(run_dir / "revision_status.csv", (
            "id", "original_prediction", "prediction", "last_candidate", "rounds", "status", "original_issues", "candidate_issues", "error",
        ), rows)

    def request(stage, batch, prompt, parser, round_number, token_limit, temperature):
        nonlocal calls, client
        results = {}
        errors = {}

        def attempt(items, parent_call=None, retries_left=None):
            nonlocal calls, client
            client = client or ChatClient.from_mapping(settings.model)
            calls += 1
            call_id = calls
            response = None
            started = time.monotonic()
            try:
                response = client.complete(
                    [{"role": "user", "content": prompt + "\n\n输入 JSON：\n" + json.dumps(items, ensure_ascii=False)}],
                    temperature=temperature, max_tokens=token_limit,
                )
                parsed = parser(response.content, items)
                error = None
            except (OSError, ValueError, KeyError, TypeError, IndexError, AttributeError) as exc:
                error = f"{type(exc).__name__}: {exc}"
            record = {"mode": "translation", "stage": stage, "round": round_number, "call_id": call_id,
                      "parent_call": parent_call, "status": "failed" if error else "completed",
                      "input": items, "error": error, "elapsed_seconds": time.monotonic() - started}
            if response is not None:
                record.update(raw_response=response.content, model=response.model, usage=response.usage,
                              latency_seconds=response.latency_seconds)
            trace.write(record)
            if error is None:
                results.update(parsed)
            elif len(items) > 1:
                middle = len(items) // 2
                attempt(items[:middle], parent_call=call_id)
                attempt(items[middle:], parent_call=call_id)
            else:
                remaining = settings.singleton_retries if retries_left is None else retries_left
                if remaining:
                    attempt(items, parent_call=call_id, retries_left=remaining - 1)
                else:
                    errors[items[0]["id"]] = error
        attempt(batch)
        return results, errors

    def history(item_id, round_number, **details):
        append_jsonl(run_dir / "revision_history.jsonl", {
            "id": item_id, "round": round_number, **details,
        })

    save()
    for round_number in range(1, settings.max_revisions + 1):
        active = [state for state in states.values() if state["active"]]
        if not active:
            break
        candidates = []
        for start in range(0, len(active), settings.batch_size):
            batch = active[start:start + settings.batch_size]
            items = []
            for state in batch:
                dictionary_results = _dictionary_results(state["working_issues"], lookup)
                for result in dictionary_results:
                    trace.write({"mode": "translation", "stage": "dictionary_lookup", "id": state["id"],
                                 "round": round_number, **result})
                items.append({"id": state["id"], "yue": state["yue"],
                              "prediction": state["working_prediction"], "errors": state["working_issues"],
                              "dictionary_results": dictionary_results})
            revised, failures = request("translation_revision", items, revision_prompt,
                                        lambda content, batch: parse_translations(content, [item["id"] for item in batch]),
                                        round_number, settings.model.get("max_tokens", 3000),
                                        settings.model.get("revision_temperature", 0))
            for state in batch:
                item_id = state["id"]
                state["rounds"] = round_number
                if item_id in revised:
                    state.update(last_candidate=revised[item_id], candidate_issues=None)
                if item_id in failures:
                    state.update(status="revision_failed", active=False, error=failures[item_id])
                    history(item_id, round_number, decision="retain_previous", error=failures[item_id])
                else:
                    candidates.append({"id": item_id, "yue": state["yue"],
                                       "original_prediction": state["original_prediction"],
                                       "original_issues": state["original_issues"], "prediction": revised[item_id]})
            save()
        for start in range(0, len(candidates), settings.review_batch_size):
            batch = candidates[start:start + settings.review_batch_size]
            comparisons, failures = request("revision_review", batch, comparison_prompt, parse_reviews,
                                            round_number, settings.review_max_tokens,
                                            settings.model.get("review_temperature", 0))
            for candidate in batch:
                item_id = candidate["id"]
                state = states[item_id]
                if item_id in failures:
                    state.update(status="revision_review_failed", active=False, error=failures[item_id])
                    history(item_id, round_number, candidate=candidate["prediction"], decision="retain_previous",
                            error=failures[item_id])
                    continue
                issues = comparisons[item_id]
                state["candidate_issues"] = issues
                accepted = not issues
                history(item_id, round_number, previous=state["working_prediction"], candidate=candidate["prediction"],
                        errors=issues, decision="accept_candidate" if accepted else "retain_previous")
                if accepted:
                    state.update(prediction=candidate["prediction"], working_prediction=candidate["prediction"],
                                 working_issues=[],
                                 status="no_issue_detected" if candidate["prediction"] == state["original_prediction"] else "revised",
                                 active=False)
                else:
                    # Even an unchanged response is rechecked and may get one more
                    # revision attempt, using the latest feedback and lookup terms.
                    state.update(working_prediction=candidate["prediction"], working_issues=issues,
                                 status="unresolved")
            save()
    counts = Counter(state["status"] for state in states.values())
    unresolved = [item_id for item_id, state in states.items()
                  if state["status"] not in {"revised", "no_issue_detected"}]
    summary = {"record_type": "revision_summary", "mode": "translation", "stage": "translation_revision",
               "status": "unresolved" if unresolved else "completed", "input_rows": len(states),
               "status_counts": dict(counts), "unresolved_ids": unresolved, "calls": calls,
               "prediction_path": "selected_predictions.csv"}
    append_jsonl(records_path, summary)
    return summary
