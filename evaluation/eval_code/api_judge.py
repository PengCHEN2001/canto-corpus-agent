"""Score generated sentence pairs with the existing rubric through a chat API."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
from statistics import mean

from agentic_workflow.llm import ChatClient

from .api_baseline import load_api_config
from .common import indexed, read_csv
from .judge import DIMENSIONS, RUBRIC, build_prompt, parse_response
from .judge_report import build_report


def run_api_judge(input_path, output_path, model, client, *, batch_size=5, seed=42, limit=None,
                  resume=False):
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("batch_size must be positive")
    if limit is not None and (type(limit) is not int or limit < 1):
        raise ValueError("limit must be positive")
    sources = read_csv(input_path, {"pair_id", "topic", "yue", "cmn"})
    indexed(sources, "pair_id", input_path)
    if not sources or any(not row[key].strip() for row in sources for key in ("pair_id", "topic", "yue", "cmn")):
        raise ValueError("Judge input must contain complete sentence pairs")
    items = [{key: row[key].strip() for key in ("pair_id", "topic", "yue", "cmn")} for row in sources]
    random.Random(seed).shuffle(items)
    if limit is not None:
        items = items[:limit]
    rubric = RUBRIC.read_text(encoding="utf-8")
    rubric_hash = hashlib.sha256(rubric.encode("utf-8")).hexdigest()
    output_path = Path(output_path)
    trace_path = output_path.with_suffix(".calls.jsonl")
    summary_path = output_path.with_suffix(".summary.json")
    review_path = output_path.with_name(output_path.stem + "_review.csv")
    review_summary_path = output_path.with_name(output_path.stem + "_review_summary.json")
    markdown_path = output_path.with_name(output_path.stem + "_report.md")
    if review_path.exists() or review_summary_path.exists() or markdown_path.exists():
        raise ValueError("Judge review output already exists; choose a new output name")
    if resume and (summary_path.exists() or not output_path.exists() or not trace_path.exists()):
        raise ValueError("Cannot resume: missing partial files or summary already exists")
    if not resume and (output_path.exists() or trace_path.exists() or summary_path.exists()):
        raise ValueError("Judge output already exists; choose a new output name")
    scores = ([json.loads(line) for line in output_path.read_text(encoding="utf-8").splitlines()]
              if resume else [])
    traces = ([json.loads(line) for line in trace_path.read_text(encoding="utf-8").splitlines()]
              if resume else [])
    if len(scores) > len(items) or len(traces) < (len(scores) + batch_size - 1) // batch_size:
        raise ValueError("Saved scores and API calls are inconsistent")
    if [row.get("pair_id") for row in scores] != [item["pair_id"] for item in items[:len(scores)]]:
        raise ValueError("Saved scores do not match this input order")
    if len(scores) < len(items) and len(scores) % batch_size:
        raise ValueError("Saved scores end inside a batch")
    if any(row.get("rubric_sha256") != rubric_hash or row.get("requested_model") != model["model"]
           or row.get("batch_size") != batch_size or row.get("shuffle_seed") != seed for row in scores):
        raise ValueError("Saved Judge settings differ from this run")

    def publish(batch, content, actual_model, output):
        results = parse_response(content, [item["pair_id"] for item in batch])
        for item in batch:
            row = results[item["pair_id"]]
            row.update({"topic": item["topic"], "judge_model": actual_model,
                        "requested_model": model["model"], "temperature": 0,
                        "batch_size": batch_size, "shuffle_seed": seed,
                        "rubric_sha256": rubric_hash})
            output.write(json.dumps(row, ensure_ascii=False) + "\n")
            scores.append(row)
        output.flush()

    with output_path.open("a" if resume else "x", encoding="utf-8") as output, trace_path.open(
        "a" if resume else "x", encoding="utf-8"
    ) as trace:
        for index, record in enumerate(traces):
            start = index * batch_size
            batch = items[start:start + batch_size]
            if (not batch or record.get("requested_model", model["model"]) != model["model"]
                    or record.get("rubric_sha256", rubric_hash) != rubric_hash
                    or record.get("batch_start") != start or record.get("pair_ids") != [
                item["pair_id"] for item in batch
            ]):
                raise ValueError("Saved API calls do not match this input or model")
            if start == len(scores):
                publish(batch, record["raw_response"], record["model"], output)
            elif start + len(batch) > len(scores):
                raise ValueError("Saved scores end inside a batch")
        for start in range(len(scores), len(items), batch_size):
            batch = items[start:start + batch_size]
            prompt = build_prompt(rubric, batch)
            response = client.complete(
                [{"role": "user", "content": prompt}],
                temperature=0, max_tokens=model["max_tokens"],
            )
            trace.write(json.dumps({
                "batch_start": start, "pair_ids": [item["pair_id"] for item in batch],
                "raw_response": response.content, "model": response.model,
                "requested_model": model["model"], "rubric_sha256": rubric_hash,
                "usage": response.usage, "latency_seconds": response.latency_seconds,
            }, ensure_ascii=False) + "\n")
            trace.flush()
            publish(batch, response.content, response.model, output)
    summary = {
        "scored_rows": len(scores), "judge_model": model["model"],
        "rubric_sha256": rubric_hash,
        "mean_scores": {dimension: round(mean(row[dimension] for row in scores), 3) for dimension in DIMENSIONS},
        "score_counts": {dimension: dict(sorted(Counter(row[dimension] for row in scores).items()))
                         for dimension in DIMENSIONS},
        "all_four_five_count": sum(all(row[dimension] == 5 for dimension in DIMENSIONS) for row in scores),
        "scores_path": str(output_path), "calls_path": str(trace_path),
    }
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    build_report(input_path, output_path, review_path, review_summary_path,
                 allow_partial=limit is not None, output_markdown=markdown_path)
    summary["review_csv_path"] = str(review_path)
    summary["review_summary_path"] = str(review_summary_path)
    summary["markdown_path"] = str(markdown_path)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="complete CSV: pair_id,topic,yue,cmn")
    parser.add_argument("--output", required=True, help="new JSONL score file")
    parser.add_argument("--limit", type=int, help="pilot: score only N shuffled pairs")
    parser.add_argument("--batch-size", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-tokens", type=int, default=9000)
    parser.add_argument("--resume", action="store_true", help="reuse completed batches and a saved raw response")
    args = parser.parse_args()
    try:
        model, key = load_api_config("judge", max_tokens=args.max_tokens)
        client = ChatClient(model["model"], model["base_url"], api_key=key)
        result = run_api_judge(args.input, args.output, model, client,
                               batch_size=args.batch_size, seed=args.seed, limit=args.limit,
                               resume=args.resume)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.exit(1, f"API Judge failed: {exc}\n")
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
