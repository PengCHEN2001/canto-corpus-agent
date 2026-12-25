import argparse
from collections import defaultdict, deque
import csv
import json
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory, mkdtemp

from .embedding_common import CORPORA_DIR
from .retrieval import DEFAULT_SENTENCE_MIN_SCORE, DEFAULT_TOPIC_MIN_SCORE, Retriever
from .text_utils import text_key

SEED_CORPORA_DIR = CORPORA_DIR.parent / "seed_corpora"
CSV_COLUMNS = (
    "id", "yue", "target_topic", "source_corpus", "source_id",
    "topic_id", "topic_name", "selection_method", "retrieval_score",
)


def allocate_quotas(topics: list[str], seed_size: int) -> dict[str, int]:
    """Split the request equally, giving any remainder to the earliest keywords."""
    if not topics:
        raise ValueError("At least one topic keyword is required")
    if type(seed_size) is not int or seed_size <= 0:
        raise ValueError("Seed size must be a positive integer")
    if seed_size < len(topics):
        raise ValueError("Seed size must be at least the number of topic keywords")
    seen = set()
    for keyword in topics:
        key = " ".join(text_key(keyword).split())
        if not key:
            raise ValueError("Topic keywords must not be empty")
        if key in seen:
            raise ValueError(f"Duplicate topic keyword: {keyword!r}")
        seen.add(key)
    quota, extra = divmod(seed_size, len(topics))
    return {keyword: quota + (i < extra) for i, keyword in enumerate(topics)}


def _csv_rows(path, columns):
    with path.open(encoding="utf-8", newline="") as source:
        reader = csv.DictReader(source)
        missing = columns.difference(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{path}: missing columns: {', '.join(sorted(missing))}")
        for row in reader:
            if any(row[column] is None for column in columns):
                raise ValueError(f"{path}: incomplete CSV record at line {reader.line_num}")
            yield row


def build_seed_corpus(
    topics: list[str],
    seed_size: int,
    random_seed: int = 42,
    topic_min_score: float | None = DEFAULT_TOPIC_MIN_SCORE,
    sentence_min_score: float | None = DEFAULT_SENTENCE_MIN_SCORE,
    *,
    corpora_dir=CORPORA_DIR,
    topic_matcher=None,
    sentence_retriever=None,
):
    """Return selected rows and metadata without writing files or rebuilding embeddings."""
    quotas = allocate_quotas(topics, seed_size)
    for name, value in (("topic_min_score", topic_min_score), ("sentence_min_score", sentence_min_score)):
        if value is not None and not -1 <= value <= 1:
            raise ValueError(f"{name} must be between -1 and 1, or None")
    corpora_dir = Path(corpora_dir)
    eval_path = corpora_dir / "eval" / "life_scenarios.csv"
    if not eval_path.is_file():
        raise FileNotFoundError(f"Evaluation CSV is required for isolation: {eval_path}")
    used_texts = {text_key(row["yue"]) for row in _csv_rows(eval_path, {"yue"})}

    if topic_matcher is None or sentence_retriever is None:
        retriever = Retriever(corpora_dir)
        if topic_matcher is None:
            topic_matcher = retriever.match_topic
        if sentence_retriever is None:
            sentence_retriever = retriever.retrieve_sentences

    groups = defaultdict(list)
    stats = {}
    for keyword, quota in quotas.items():
        matches = topic_matcher(keyword, top_k=1, min_score=topic_min_score)
        match = matches[0] if matches else {}
        topic_id = match.get("topic_id")
        if topic_id is not None:
            groups[topic_id].append(keyword)
        stats[keyword] = {
            "keyword": keyword,
            "quota": quota,
            "matched_topic_id": topic_id,
            "matched_topic_name": match.get("matched_topic_name"),
            "topic_match_score": match.get("score"),
            "life_scenarios_count": 0,
            "hkcancor_count": 0,
        }

    pools = {topic_id: {} for topic_id in groups}
    life_path = corpora_dir / "life_scenarios" / "life_scenarios.csv"
    for row in _csv_rows(life_path, {"id", "yue", "topic_id", "topic_name"}):
        topic_id = int(row["topic_id"])
        if topic_id in groups:
            key = text_key(row["yue"])
            if key and key not in used_texts:
                pools[topic_id].setdefault(key, row)

    rng = Random(random_seed)
    selected = []
    for topic_id, keywords in groups.items():
        candidates = list(pools[topic_id].items())
        rng.shuffle(candidates)
        waiting = deque(keywords)
        for key, row in candidates:
            if not waiting:
                break
            if key in used_texts:
                continue
            keyword = waiting.popleft()
            used_texts.add(key)
            selected.append({
                "yue": row["yue"], "target_topic": keyword,
                "source_corpus": "life_scenarios", "source_id": int(row["id"]),
                "topic_id": topic_id, "topic_name": row["topic_name"],
                "selection_method": "random_sampling", "retrieval_score": None,
            })
            stats[keyword]["life_scenarios_count"] += 1
            if stats[keyword]["life_scenarios_count"] < quotas[keyword]:
                waiting.append(keyword)

    for keyword, stat in stats.items():
        deficit = stat["quota"] - stat["life_scenarios_count"]
        if deficit:
            results = sentence_retriever(
                query=keyword, corpus="hkcancor", top_k=deficit,
                min_score=sentence_min_score, exclude_texts=used_texts.copy(),
            )
            for result in results:
                key = text_key(result["text"])
                if not key or key in used_texts:
                    continue
                used_texts.add(key)
                selected.append({
                    "yue": result["text"], "target_topic": keyword,
                    "source_corpus": "hkcancor", "source_id": result["sentence_id"],
                    "topic_id": None, "topic_name": None,
                    "selection_method": "semantic_retrieval", "retrieval_score": result["score"],
                })
                stat["hkcancor_count"] += 1
                if stat["hkcancor_count"] == deficit:
                    break
        stat["actual_size"] = stat["life_scenarios_count"] + stat["hkcancor_count"]
        stat["remaining_deficit"] = stat["quota"] - stat["actual_size"]

    for i, row in enumerate(selected):
        row["id"] = i
    metadata = {
        "requested_size": seed_size,
        "actual_size": len(selected),
        "remaining_deficit": seed_size - len(selected),
        "random_seed": random_seed,
        "topic_min_score": topic_min_score,
        "sentence_min_score": sentence_min_score,
        "source_counts": {
            source: sum(stat[f"{source}_count"] for stat in stats.values())
            for source in ("life_scenarios", "hkcancor")
        },
        "topics": list(stats.values()),
    }
    return selected, metadata


def export_seed_corpus(rows, metadata, output_dir=None) -> Path:
    """Write a seed CSV and metadata JSON, without overwriting existing results."""
    if output_dir is None:
        SEED_CORPORA_DIR.mkdir(parents=True, exist_ok=True)
        directory = Path(mkdtemp(prefix="run-", dir=SEED_CORPORA_DIR))
    else:
        directory = Path(output_dir)
        directory.mkdir(parents=True, exist_ok=True)
    filenames = ("seed_corpus.csv", "metadata.json")
    for filename in filenames:
        output = directory / filename
        if output.exists() or output.is_symlink():
            raise FileExistsError(f"Refusing to overwrite {output}; choose another output directory")
    with TemporaryDirectory(dir=directory) as staging:
        staging = Path(staging)
        with (staging / filenames[0]).open("w", encoding="utf-8", newline="") as output:
            writer = csv.DictWriter(output, fieldnames=CSV_COLUMNS)
            writer.writeheader()
            writer.writerows(rows)
        (staging / filenames[1]).write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
        )
        for filename in filenames:
            (staging / filename).replace(directory / filename)
    return directory


def main():
    parser = argparse.ArgumentParser(description="Construct a topic-conditioned Cantonese seed corpus.")
    parser.add_argument("--topics", nargs="+", required=True)
    parser.add_argument("--size", type=int, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--topic-min-score", type=float, default=DEFAULT_TOPIC_MIN_SCORE)
    parser.add_argument("--sentence-min-score", type=float, default=DEFAULT_SENTENCE_MIN_SCORE)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    try:
        rows, metadata = build_seed_corpus(
            args.topics, args.size, args.seed, args.topic_min_score, args.sentence_min_score,
        )
        directory = export_seed_corpus(rows, metadata, args.output_dir)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))

    status = "Incomplete" if metadata["remaining_deficit"] else "Complete"
    print(f"{status}: selected {metadata['actual_size']} of {metadata['requested_size']} requested sentences.")
    for stat in metadata["topics"]:
        match = "unmatched" if stat["matched_topic_id"] is None else (
            f"topic {stat['matched_topic_id']} (score {stat['topic_match_score']:.3f})"
        )
        print(f"  {stat['keyword']}: {match}; Life Scenarios {stat['life_scenarios_count']}, "
              f"HKCanCor {stat['hkcancor_count']}, deficit {stat['remaining_deficit']}")
    print(directory / "seed_corpus.csv")
    print(directory / "metadata.json")


if __name__ == "__main__":
    main()
