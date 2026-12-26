from collections import Counter
import json
import math
from pathlib import Path
from random import Random

from evaluation.eval_code.common import normalize
from evaluation.eval_code.corpus import evaluate as evaluate_corpus
from evaluation.eval_code.judge import parse_response
from evaluation.eval_code.judge_report import mean_scores

from .common import append_jsonl, get_record, index_by_id, is_near_duplicate, render_prompt
from .llm import ChatClient, as_list, parse_json
from .schemas import read_pairs


def stratified_sample(rows, size, seed):
    groups = {}
    for row in rows:
        groups.setdefault(row["topic"], []).append(row)
    rng = Random(seed)
    for group in groups.values():
        rng.shuffle(group)
    selected = []
    while len(selected) < size:
        added = False
        for topic in sorted(groups):
            if groups[topic] and len(selected) < size:
                selected.append(groups[topic].pop())
                added = True
        if not added:
            break
    return selected


def _duplicate_rates(rows, near_threshold):
    valid = [row for row in rows if row["yue"].strip() and row["cmn"].strip()]
    yue = [normalize(row["yue"]) for row in valid]
    cmn = [normalize(row["cmn"]) for row in valid]
    pairs = list(zip(yue, cmn))
    near_duplicates = 0
    seen = []
    for text in yue:
        if text not in seen and any(
            is_near_duplicate(text, previous, near_threshold) for previous in seen
        ):
            near_duplicates += 1
        seen.append(text)
    total = len(valid)
    return {
        "pair_duplicate_rate": (total - len(set(pairs))) / total if total else None,
        "cmn_duplicate_rate": (total - len(set(cmn))) / total if total else None,
        "near_duplicate_yue_rate": near_duplicates / total if total else None,
    }


def python_metrics(raw_path, seeds_path, near_threshold):
    result = evaluate_corpus(raw_path, seeds_path)
    rows = read_pairs(raw_path)
    result.update(_duplicate_rates(rows, near_threshold))
    return result


def judge_sample(sample_rows, corpus_id, records_path, client, rubric, seed, batch_size):
    sample_rows = [
        {"sample_id": f"S{index + 1:03d}", **row}
        for index, row in enumerate(sample_rows)
    ]
    append_jsonl(records_path, {
        "record_type": "judge_sample",
        "corpus_id": corpus_id,
        "rows": sample_rows,
    })

    items = [
        {"pair_id": row["sample_id"], "topic": row["topic"], "yue": row["yue"], "cmn": row["cmn"]}
        for row in sample_rows
        if row["yue"].strip() and row["cmn"].strip()
    ]
    Random(seed).shuffle(items)
    scores = []
    for start in range(0, len(items), batch_size):
        batch = items[start:start + batch_size]
        prompt = render_prompt(
            "judge_v1.md",
            rubric=rubric,
            items=json.dumps(batch, ensure_ascii=False),
        )
        response = client.complete(
            [{"role": "user", "content": prompt}], temperature=0, max_tokens=4000,
        )
        parsed = parse_response(response.content, [item["pair_id"] for item in batch])
        for item in batch:
            score = parsed[item["pair_id"]]
            score.update({
                "topic": item["topic"],
                "judge_model": response.model,
                "temperature": 0,
                "shuffle_seed": seed,
            })
            scores.append(score)
            append_jsonl(records_path, {"record_type": "judge_score", **score})

    by_topic = {}
    for topic in sorted({row["topic"] for row in sample_rows}):
        topic_scores = [score for score in scores if score["topic"] == topic]
        by_topic[topic] = {
            "scored_rows": len(topic_scores),
            "mean_scores": mean_scores(topic_scores),
        }
    summary = {
        "corpus_id": corpus_id,
        "sample_rows": len(sample_rows),
        "scored_rows": len(scores),
        "invalid_sample_rows": len(sample_rows) - len(scores),
        "mean_scores": mean_scores(scores),
        "per_topic": by_topic,
    }
    append_jsonl(records_path, {"record_type": "judge_summary", **summary})
    return summary


def classify_topics(rows, topics, records_path, corpus_id, client, batch_size=20):
    valid = [row for row in rows if row["yue"].strip() and row["cmn"].strip()]
    predictions = []
    allowed_topics = set(topics)
    for start in range(0, len(valid), batch_size):
        batch = valid[start:start + batch_size]
        items = [{"id": row["pair_id"], "yue": row["yue"]} for row in batch]
        prompt = render_prompt(
            "topic_classifier_v1.md",
            topics=json.dumps(list(topics), ensure_ascii=False),
            items=json.dumps(items, ensure_ascii=False),
        )
        response = client.complete(
            [{"role": "user", "content": prompt}], temperature=0, max_tokens=4000,
        )
        parsed = index_by_id(
            as_list(parse_json(response.content)),
            [row["pair_id"] for row in batch],
            "topic classification response",
        )
        for row in batch:
            predicted_topic = parsed[row["pair_id"]].get("topic", "")
            if predicted_topic not in allowed_topics:
                predicted_topic = ""
            prediction = {
                "pair_id": row["pair_id"],
                "target_topic": row["topic"],
                "predicted_topic": predicted_topic,
                "model": response.model,
            }
            predictions.append(prediction)
    append_jsonl(records_path, {
        "record_type": "topic_predictions",
        "corpus_id": corpus_id,
        "predictions": predictions,
    })
    return predictions


def topic_summary(rows, predictions, topics):
    valid_predictions = [row for row in predictions if row["predicted_topic"]]
    predicted_counts = Counter(row["predicted_topic"] for row in valid_predictions)
    total = len(valid_predictions)
    matched = sum(row["target_topic"] == row["predicted_topic"] for row in valid_predictions)
    probabilities = [count / total for count in predicted_counts.values()] if total else []
    return {
        "classified_rows": len(predictions),
        "valid_topic_predictions": total,
        "invalid_topic_predictions": len(predictions) - total,
        "topic_match_rate": matched / total if total else None,
        "topic_coverage": len(set(predicted_counts).intersection(topics)) / len(topics) if topics else None,
        "predicted_distribution": dict(sorted(predicted_counts.items())),
        "distribution_entropy": -sum(p * math.log2(p) for p in probabilities) if probabilities else None,
        "dominant_topic_share": max(predicted_counts.values()) / total if total else None,
        "target_topic_counts": dict(sorted(Counter(row["topic"] for row in rows).items())),
    }


def evaluate_run(run_dir, config, records):
    run_dir = Path(run_dir)
    records_path = run_dir / "records.jsonl"
    artefact_index = get_record(records, "artefact_index")
    judge_config = config.evaluation["judge"]
    client = ChatClient.from_mapping(judge_config)
    rubric = next(
        record["content"] for record in records
        if record["record_type"] == "prompt" and record["name"] == "rubric.md"
    )
    sample_size = config.evaluation.get("sample_size", 100)
    seed = config.evaluation.get("seed", 42)
    batch_size = config.evaluation.get("batch_size", 5)
    summary = {"run_id": run_dir.name, "source_type": config.source_type, "corpora": {}}

    for corpus in artefact_index["corpora"]:
        corpus_id = corpus["corpus_id"]
        rows = read_pairs(run_dir / corpus["raw_path"])
        sample = stratified_sample(rows, sample_size, seed)
        judge = judge_sample(
            sample, corpus_id, records_path, client, rubric, seed, batch_size,
        )
        seeds_path = config.seed_corpus if config.source_type == "synthetic" else None
        metrics = python_metrics(
            run_dir / corpus["raw_path"], seeds_path, config.near_duplicate_threshold,
        )
        append_jsonl(records_path, {
            "record_type": "python_metrics",
            "corpus_id": corpus_id,
            "metrics": metrics,
        })
        predictions = classify_topics(
            rows, config.topics, records_path, corpus_id, client,
            batch_size=config.evaluation.get("classifier_batch_size", 20),
        )
        topics = topic_summary(rows, predictions, config.topics)
        append_jsonl(records_path, {
            "record_type": "topic_summary",
            "corpus_id": corpus_id,
            "summary": topics,
        })
        summary["corpora"][corpus_id] = {
            "label": corpus.get("label"),
            "raw_rows": corpus["raw_rows"],
            "final_rows": corpus["final_rows"],
            "judge": judge,
            "python": metrics,
            "topics": topics,
        }
    append_jsonl(records_path, {
        "record_type": "comparison",
        "status": "completed",
        "summary": summary,
    })
    return summary
