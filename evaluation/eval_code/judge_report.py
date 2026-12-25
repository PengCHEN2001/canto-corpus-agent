"""Join pair-level Judge scores to the original generated corpus, retaining invalid rows."""

import argparse
import csv
import json
import statistics
from pathlib import Path

from .common import indexed, read_csv
from .judge import DIMENSIONS


def mean_scores(rows):
    return {dimension: round(statistics.mean(row[dimension] for row in rows), 3)
            for dimension in DIMENSIONS} if rows else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", required=True)
    parser.add_argument("--scores", required=True)
    parser.add_argument("--output-csv", required=True)
    parser.add_argument("--output-summary", required=True)
    args = parser.parse_args()

    corpus = read_csv(args.corpus, {"pair_id", "topic", "yue", "cmn"})
    indexed(corpus, "pair_id", args.corpus)
    scores = [json.loads(line) for line in Path(args.scores).read_text(encoding="utf-8").splitlines()]
    by_id = indexed(scores, "pair_id", args.scores)
    expected = {row["pair_id"] for row in corpus if all(row[k].strip() for k in ("topic", "yue", "cmn"))}
    if set(by_id) != expected:
        raise ValueError(f"score IDs differ from complete corpus rows: missing={sorted(expected - set(by_id))}, extra={sorted(set(by_id) - expected)}")
    rubric_hashes = {row["rubric_sha256"] for row in scores}
    models = {row["judge_model"] for row in scores}
    if len(rubric_hashes) != 1 or len(models) != 1:
        raise ValueError("mixed Judge models or rubrics in one score file")

    joined = []
    for pair in corpus:
        pair_id = pair["pair_id"]
        score = by_id.get(pair_id)
        if score:
            if any(type(score[d]) is not int or not 1 <= score[d] <= 5 for d in DIMENSIONS):
                raise ValueError(f"invalid score for {pair_id}")
            status = "scored"
        else:
            missing = [k for k in ("topic", "yue", "cmn") if not pair[k].strip()]
            status = "invalid_missing_" + "_".join(missing)
        joined.append({**{k: pair[k] for k in ("pair_id", "topic", "yue", "cmn")},
                       "status": status,
                       **{d: score[d] if score else "" for d in DIMENSIONS},
                       "feedback": score["feedback"] if score else ""})

    fieldnames = ("pair_id", "topic", "yue", "cmn", "status", *DIMENSIONS, "feedback")
    with Path(args.output_csv).open("x", encoding="utf-8-sig", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(joined)
    summary = {
        "corpus": args.corpus,
        "judge_model": next(iter(models)),
        "rubric_sha256": next(iter(rubric_hashes)),
        "total_rows": len(corpus),
        "scored_rows": len(scores),
        "invalid_rows": len(corpus) - len(scores),
        "invalid_ids": [row["pair_id"] for row in joined if row["status"] != "scored"],
        "mean_scores_valid_only": mean_scores(scores),
        "per_topic": {},
    }
    for topic in sorted({row["topic"] for row in corpus}):
        topic_scores = [by_id[row["pair_id"]] for row in corpus
                        if row["topic"] == topic and row["pair_id"] in by_id]
        summary["per_topic"][topic] = {"scored_rows": len(topic_scores), "mean_scores_valid_only": mean_scores(topic_scores)}
    with Path(args.output_summary).open("x", encoding="utf-8") as output:
        json.dump(summary, output, ensure_ascii=False, indent=2)
        output.write("\n")
    print(json.dumps({"total": summary["total_rows"], "scored": summary["scored_rows"],
                      "invalid": summary["invalid_rows"], "means": summary["mean_scores_valid_only"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
