"""Join pair-level Judge scores to the original generated corpus, retaining invalid rows."""

import argparse
from collections import Counter
import csv
import json
import statistics
from pathlib import Path

from .common import indexed, read_csv
from .judge import DIMENSIONS


def mean_scores(rows):
    return {dimension: round(statistics.mean(row[dimension] for row in rows), 3)
            for dimension in DIMENSIONS} if rows else None


LABELS = {
    "cantonese_authenticity": "Cantonese Authenticity",
    "topic_relevance": "Topic Relevance",
    "semantic_adequacy": "Semantic Adequacy",
    "chinese_fluency": "Chinese Fluency",
}


def write_markdown(summary, scores, path):
    """Write a readable report from the same scores used in the JSON summary."""
    def table(means):
        lines = ["| Dimension | Mean (1–5) |", "|---|---:|"]
        lines.extend(f"| {LABELS[d]} | {means[d]:.3f} |" for d in DIMENSIONS)
        return lines

    def escape(value):
        return str(value).replace("|", "\\|").replace("\n", " ")

    lines = ["# Generation Judge Results", "",
             f"- Judge: {escape(summary['judge_model'])}",
             f"- Corpus rows: {summary['total_rows']}",
             f"- Scored pairs: {summary['scored_rows']}",
             f"- Invalid rows: {summary['invalid_rows']}",
             f"- Unscored rows: {summary.get('unscored_rows', 0)}", "",
             "## Overall mean scores", ""]
    lines.extend(table(summary["mean_scores_valid_only"]))
    lines.extend(["", "## Scores by topic", "",
                  "| Topic | Pairs | " + " | ".join(LABELS[d] for d in DIMENSIONS) + " |",
                  "|---|---:|" + "---:|" * len(DIMENSIONS)])
    for topic, data in summary["per_topic"].items():
        means = data["mean_scores_valid_only"]
        values = [f"{means[d]:.3f}" if means else "—" for d in DIMENSIONS]
        lines.append(f"| {escape(topic)} | {data['scored_rows']} | " + " | ".join(values) + " |")
    lines.extend(["", "## Score distribution", "",
                  "| Dimension | 1 | 2 | 3 | 4 | 5 |", "|---|---:|---:|---:|---:|---:|"])
    for dimension in DIMENSIONS:
        counts = Counter(row[dimension] for row in scores)
        lines.append(f"| {LABELS[dimension]} | " + " | ".join(str(counts[n]) for n in range(1, 6)) + " |")
    full_marks = sum(all(row[d] == 5 for d in DIMENSIONS) for row in scores)
    lines.extend(["", f"All four dimensions scored 5: **{full_marks}/{len(scores)}**.", "",
                  "Means use scored pairs only. Judge ratings are automatic assessments and require human review for calibration.", ""])
    with Path(path).open("x", encoding="utf-8") as output:
        output.write("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", required=True)
    parser.add_argument("--scores", required=True)
    parser.add_argument("--output-csv", required=True)
    parser.add_argument("--output-summary", required=True)
    parser.add_argument("--output-markdown", help="optional readable Markdown report")
    args = parser.parse_args()
    result = build_report(args.corpus, args.scores, args.output_csv, args.output_summary,
                          output_markdown=args.output_markdown)
    print(json.dumps(result, ensure_ascii=False))


def build_report(corpus_path, scores_path, output_csv, output_summary, *, allow_partial=False,
                 output_markdown=None):
    args = argparse.Namespace(corpus=corpus_path, scores=scores_path,
                              output_csv=output_csv, output_summary=output_summary)
    if any(Path(p).exists() for p in (output_csv, output_summary, output_markdown) if p is not None):
        raise FileExistsError("Judge report output already exists; choose new output names")

    corpus = read_csv(args.corpus, {"pair_id", "topic", "yue", "cmn"})
    indexed(corpus, "pair_id", args.corpus)
    scores = [json.loads(line) for line in Path(args.scores).read_text(encoding="utf-8").splitlines()]
    by_id = indexed(scores, "pair_id", args.scores)
    expected = {row["pair_id"] for row in corpus if all(row[k].strip() for k in ("topic", "yue", "cmn"))}
    if set(by_id) - expected or (not allow_partial and set(by_id) != expected):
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
        elif pair_id in expected:
            status = "not_scored"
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
        "corpus": str(args.corpus),
        "judge_model": next(iter(models)),
        "rubric_sha256": next(iter(rubric_hashes)),
        "total_rows": len(corpus),
        "scored_rows": len(scores),
        "invalid_rows": sum(row["status"].startswith("invalid_") for row in joined),
        "unscored_rows": sum(row["status"] == "not_scored" for row in joined),
        "invalid_ids": [row["pair_id"] for row in joined if row["status"].startswith("invalid_")],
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
    if output_markdown is not None:
        write_markdown(summary, scores, output_markdown)
    return {"total": summary["total_rows"], "scored": summary["scored_rows"],
            "invalid": summary["invalid_rows"], "means": summary["mean_scores_valid_only"]}


if __name__ == "__main__":
    main()
