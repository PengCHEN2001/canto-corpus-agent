"""Select a reproducible topic-stratified translation evaluation set."""

import argparse
import csv
import hashlib
import json
import math
import random
from collections import defaultdict
from pathlib import Path

from .common import indexed, read_csv


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True)
    parser.add_argument("--exclude", help="CSV containing previously used pilot IDs")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--size", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    rows = read_csv(args.source, {"id", "yue", "cmn", "topic_id", "topic_name"})
    indexed(rows, "id", args.source)
    excluded = set()
    if args.exclude:
        excluded = set(indexed(read_csv(args.exclude, {"id"}), "id", args.exclude))
    # These three source sentences appeared in the metric calibration.
    excluded.update({"1", "2", "3"})
    groups = defaultdict(list)
    for row in rows:
        if row["id"] not in excluded and all(row[k].strip() for k in ("yue", "cmn", "topic_id")):
            groups[row["topic_id"]].append(row)
    total = sum(map(len, groups.values()))
    if args.size < 1 or args.size > total:
        parser.error(f"size must be between 1 and {total}")
    rng = random.Random(args.seed)
    keys = sorted(groups, key=lambda x: (not x.isdigit(), int(x) if x.isdigit() else x))
    counts = {key: math.floor(args.size * len(groups[key]) / total) for key in keys}
    remaining = args.size - sum(counts.values())
    ranked = sorted(keys, key=lambda key: -(args.size * len(groups[key]) / total - counts[key]))
    for key in ranked[:remaining]:
        counts[key] += 1
    selected = []
    for key in keys:
        selected.extend(rng.sample(groups[key], counts[key]))
    rng.shuffle(selected)
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=False)
    for name, fields in (("references.csv", ["id", "yue", "cmn", "topic_id", "topic_name"]),
                         ("inputs.csv", ["id", "yue"])):
        with (output / name).open("x", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(selected)
    metadata = {"size": args.size, "seed": args.seed, "method": "proportional stratified sampling; largest remainder",
                "source_sha256": hashlib.sha256(Path(args.source).read_bytes()).hexdigest(),
                "excluded_ids": sorted(excluded), "eligible_count": total, "topic_counts": counts}
    (output / "metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Selected {len(selected)} sentences from {sum(v > 0 for v in counts.values())} topics.")


if __name__ == "__main__":
    main()
