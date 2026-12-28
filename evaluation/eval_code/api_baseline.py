"""Run direct translation or generation baselines through an authenticated chat API."""

import argparse
import csv
import json
import os
from pathlib import Path

from agentic_workflow.llm import ChatClient, as_list, load_project_env, parse_json
from agentic_workflow.translation.input import prepare_translation_input
from agentic_workflow.translation.workflow import TranslationSettings, run_initial_translation

from .common import read_csv


ROOT = Path(__file__).resolve().parents[2]
TRANSLATION_INPUT = ROOT / "evaluation/inputs/translation_200/inputs.csv"
GENERATION_PROMPTS = ROOT / "evaluation/inputs/generation/prompts.json"


def _write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _write_csv(path, fields, rows):
    with Path(path).open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def load_api_config(task, *, model_name=None, base_url=None, api_key_env=None, max_tokens=None):
    load_project_env()
    name = model_name or os.environ.get("LLM_MODEL")
    url = base_url or os.environ.get("LLM_BASE_URL")
    env_name = api_key_env or "LLM_API_KEY"
    key = os.environ.get(env_name, "")
    if not isinstance(name, str) or not name.strip():
        raise ValueError("set LLM_MODEL in .env or pass --model")
    if not isinstance(url, str) or not url.startswith(("http://", "https://")):
        raise ValueError("set a valid LLM_BASE_URL in .env or pass --base-url")
    if url.rstrip("/").endswith("/responses"):
        raise ValueError("LLM_BASE_URL must be a Chat Completions base URL, not a /responses endpoint")
    if not isinstance(key, str) or not key.strip():
        raise ValueError(f"set {env_name} in .env or the environment")
    tokens = max_tokens if max_tokens is not None else (1500 if task == "translation" else 9000)
    if type(tokens) is not int or tokens < 1:
        raise ValueError("max_tokens must be a positive integer")
    model = {"model": name, "base_url": url, "temperature": 0, "max_tokens": tokens}
    return model, key


def run_api_translation(input_path, output_dir, model, *, batch_size=5, limit=None, client=None):
    """Use the frozen direct-translation prompt, without review or revision."""
    if limit is not None and (type(limit) is not int or limit < 1):
        raise ValueError("limit must be a positive integer")
    inputs = read_csv(input_path, {"id", "yue"})
    if limit is not None:
        inputs = inputs[:limit]
    settings = TranslationSettings.from_dict({
        "model": model, "batch_size": batch_size, "singleton_retries": 1,
    })
    run_dir, prepared = prepare_translation_input(sentences=inputs, output_dir=output_dir)
    summary = run_initial_translation(prepared, settings, run_dir, client=client)
    predictions = read_csv(run_dir / "draft_predictions.csv", {"id", "prediction"})
    _write_csv(run_dir / "predictions.csv", ("id", "prediction"), predictions)
    _write_json(run_dir / "summary.json", {
        "task": "direct_translation", "model": model["model"],
        "input_rows": len(prepared), "translated_rows": summary["translated_rows"],
        "failed_ids": summary["failed_ids"], "calls": summary["calls"],
        "predictions": "predictions.csv", "records": "records.jsonl",
    })
    return run_dir


def run_api_generation(prompts_path, output_dir, model, *, topics=None, client=None):
    """Make one direct request per topic; retain counts and raw replies."""
    prompts = json.loads(Path(prompts_path).read_text(encoding="utf-8"))
    if not isinstance(prompts, dict) or not prompts:
        raise ValueError("generation prompts must be a nonempty topic object")
    selected = list(prompts) if topics is None else list(topics)
    if not selected or len(selected) != len(set(selected)) or any(topic not in prompts for topic in selected):
        raise ValueError("topics must be distinct names in the frozen prompts")
    run_dir = Path(output_dir)
    run_dir.mkdir(parents=True, exist_ok=False)
    client = client or ChatClient.from_mapping(model)
    rows, invalid, calls = [], [], []
    seen_ids = set()
    for topic in selected:
        try:
            response = client.complete(
                [{"role": "user", "content": prompts[topic]}],
                temperature=model.get("temperature", 0), max_tokens=model.get("max_tokens", 9000),
            )
        except OSError as exc:
            calls.append({"topic": topic, "raw_response": None, "returned_rows": 0,
                          "error": f"{type(exc).__name__}: {exc}", "usage": None, "latency_seconds": None})
            continue
        raw_path = run_dir / f"{topic}.json"
        _write_json(raw_path, {
            "topic": topic, "prompt": prompts[topic], "content": response.content,
            "model": response.model, "usage": response.usage,
            "latency_seconds": response.latency_seconds,
        })
        call = {"topic": topic, "raw_response": raw_path.name, "returned_rows": 0, "error": None,
                "usage": response.usage, "latency_seconds": response.latency_seconds}
        try:
            pairs = as_list(parse_json(response.content))
        except (ValueError, TypeError) as exc:
            call["error"] = f"{type(exc).__name__}: {exc}"
            calls.append(call)
            continue
        call["returned_rows"] = len(pairs)
        for position, pair in enumerate(pairs, start=1):
            if not isinstance(pair, dict):
                invalid.append({"topic": topic, "position": position, "reason": "not_an_object", "raw": pair})
                continue
            item = {key: pair.get(key, "") for key in ("pair_id", "topic", "yue", "cmn")}
            pair_id = item["pair_id"]
            if not isinstance(pair_id, str) or not pair_id.strip() or pair_id in seen_ids:
                invalid.append({"topic": topic, "position": position, "reason": "invalid_or_duplicate_id", "raw": pair})
                continue
            if item["topic"] != topic:
                invalid.append({"topic": topic, "position": position, "reason": "wrong_topic", "raw": pair})
                continue
            if not isinstance(item["yue"], str) or not isinstance(item["cmn"], str):
                invalid.append({"topic": topic, "position": position, "reason": "nontext_field", "raw": pair})
                continue
            seen_ids.add(pair_id)
            rows.append(item)
        calls.append(call)
    _write_csv(run_dir / "generated.csv", ("pair_id", "topic", "yue", "cmn"), rows)
    _write_json(run_dir / "invalid_rows.json", invalid)
    requested_rows = 50 * len(selected)
    complete_rows = sum(bool(row["yue"].strip() and row["cmn"].strip()) for row in rows)
    status = ("failed" if not rows else "partial" if any(call["error"] for call in calls)
              or invalid or complete_rows != requested_rows else "completed")
    _write_json(run_dir / "summary.json", {
        "task": "direct_generation", "model": model["model"], "topics": selected,
        "status": status,
        "requested_rows": requested_rows, "returned_rows": sum(call["returned_rows"] for call in calls),
        "exported_rows": len(rows), "complete_rows": complete_rows,
        "invalid_rows": len(invalid), "calls": calls,
    })
    return run_dir


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=("translation", "generation"))
    parser.add_argument("--output-dir", required=True, help="new directory for this baseline run")
    parser.add_argument("--model", help="API model or deployment name; overrides LLM_MODEL")
    parser.add_argument("--base-url", help="OpenAI-compatible /v1 endpoint; overrides LLM_BASE_URL")
    parser.add_argument("--api-key-env", help="name of the API key environment variable")
    parser.add_argument("--max-tokens", type=int, help="maximum output tokens per request")
    parser.add_argument("--batch-size", type=int, default=5, help="translation batch size")
    parser.add_argument("--limit", type=int, help="translation pilot: first N fixed inputs")
    parser.add_argument("--topics", nargs="+", help="generation pilot: selected frozen topics")
    args = parser.parse_args()
    try:
        model, key = load_api_config(args.task, model_name=args.model,
                                     base_url=args.base_url, api_key_env=args.api_key_env,
                                     max_tokens=args.max_tokens)
        client = ChatClient(model["model"], model["base_url"], api_key=key)
        if args.task == "translation":
            run_dir = run_api_translation(TRANSLATION_INPUT, args.output_dir, model,
                                          batch_size=args.batch_size, limit=args.limit, client=client)
        else:
            if args.limit is not None:
                parser.error("--limit applies only to translation; generation uses the frozen 50-pair prompt")
            run_dir = run_api_generation(GENERATION_PROMPTS, args.output_dir, model,
                                         topics=args.topics, client=client)
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f"API baseline failed: {exc}\n")
    print(run_dir / "summary.json")
    if args.task == "generation":
        summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
        if summary["status"] != "completed":
            parser.exit(1, f"Generation {summary['status']}; see {run_dir / 'summary.json'}\n")


if __name__ == "__main__":
    main()
