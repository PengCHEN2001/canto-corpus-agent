"""Measure duplicate rate and character diversity of generated sentence pairs."""

import argparse
from collections import Counter
import json
import unicodedata

from .common import indexed, normalize, read_csv


def statistics(rows, seed_texts=None):
    texts = [normalize(row["yue"]) for row in rows]
    result = {
        "valid_rows": len(texts),
        "unique_yue": len(set(texts)),
        "duplicate_rate": (len(texts) - len(set(texts))) / len(texts) if texts else None,
    }
    if seed_texts is not None:
        copies = sum(text in seed_texts for text in texts)
        result["seed_copy_count"] = copies
        result["seed_copy_rate"] = copies / len(texts) if texts else None
    for n in (2, 3):
        grams = Counter()
        for text in texts:
            chars = [c for c in text if not c.isspace() and not unicodedata.category(c).startswith("P")]
            grams.update(tuple(chars[i:i + n]) for i in range(len(chars) - n + 1))
        total = sum(grams.values())
        result[f"distinct_{n}"] = len(grams) / total if total else None
        result[f"ngram_{n}_count"] = total
    return result


def evaluate(path, seeds_path=None):
    rows = read_csv(path, {"pair_id", "topic", "yue", "cmn"})
    indexed(rows, "pair_id", path)
    valid = [row for row in rows if all(row[column].strip() for column in ("topic", "yue", "cmn"))]
    topics = sorted({row["topic"].strip() for row in valid})
    seed_texts = None
    if seeds_path:
        seed_texts = {normalize(row["yue"]) for row in read_csv(seeds_path, {"yue"})}
    return {
        "input_rows": len(rows),
        "invalid_pair_ids": [row["pair_id"].strip() for row in rows if row not in valid],
        "normalization": "NFC and trim; diversity additionally removes whitespace and Unicode punctuation.",
        "overall": statistics(valid, seed_texts),
        "by_topic": {topic: statistics([row for row in valid if row["topic"].strip() == topic], seed_texts) for topic in topics},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="CSV with pair_id, topic, yue, cmn")
    parser.add_argument("--seeds", help="optional seed CSV with yue for exact seed copy rate")
    args = parser.parse_args()
    try:
        print(json.dumps(evaluate(args.input, args.seeds), ensure_ascii=False, indent=2))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
