import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
from random import Random
import re
from tempfile import TemporaryDirectory

import pycantonese
from datasets import load_dataset

if __package__:
    from .embedding_common import CORPORA_DIR
    from .text_utils import text_key
else:
    from embedding_common import CORPORA_DIR
    from text_utils import text_key


def load_hkcancor(corpora_dir=None):
    utterances = pycantonese.hkcancor().utterances()
    directory = (CORPORA_DIR if corpora_dir is None else Path(corpora_dir)) / "hkcancor"
    directory.mkdir(parents=True, exist_ok=True)
    cleaned_size = duplicates_removed = 0
    seen = set()
    with TemporaryDirectory(dir=directory) as staging:
        csv_path = Path(staging) / "hkcancor.csv"
        metadata_path = Path(staging) / "metadata.json"
        with csv_path.open("w", encoding="utf-8", newline="") as output:
            writer = csv.writer(output)
            writer.writerow(["id", "yue"])
            for utterance in utterances:
                tokens = utterance.tokens
                if len(tokens) > 3:
                    sentence = " ".join("".join(token.word for token in tokens).splitlines()).strip()
                    key = text_key(sentence)
                    if key in seen:
                        duplicates_removed += 1
                        continue
                    seen.add(key)
                    writer.writerow([cleaned_size, sentence])
                    cleaned_size += 1
        metadata = {
            "name": "hkcancor",
            "raw_size": len(utterances),
            "length_filtered_size": cleaned_size + duplicates_removed,
            "duplicates_removed": duplicates_removed,
            "cleaned_size": cleaned_size,
        }
        metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        csv_path.replace(directory / csv_path.name)
        metadata_path.replace(directory / metadata_path.name)


def load_life_scenarios(seed=42, *, corpora_dir=None):
    rows = load_dataset(
        "csv",
        data_files="hf://datasets/leeduckgo/cantonese-life-scenarios-corpus/index.csv",
        split="train",
    )
    raw_size = len(rows)
    columns = {"粤语原文": "yue", "普通话翻译": "cmn", "场景": "topic"}
    rows = rows.select_columns(list(columns)).rename_columns(columns)
    rows = rows.filter(lambda yue: yue is not None and len(yue) > 3, input_columns=["yue"])

    length_filtered_size = len(rows)
    seen, unique_indices = set(), []
    for i, sentence in enumerate(rows["yue"]):
        key = text_key(sentence)
        if key not in seen:
            seen.add(key)
            unique_indices.append(i)
    rows = rows.select(unique_indices)

    by_topic_id = defaultdict(list)
    topic_ids, topic_names = [], []
    for i, topic in enumerate(rows["topic"]):
        match = re.fullmatch(r"\s*([0-9]+)(?![0-9])\s*(\S.*?)\s*", topic or "")
        if match is None:
            raise ValueError(f"Expected a numeric topic ID followed by a name, got {topic!r}")
        topic_id, topic_name = match.groups()
        topic_id = int(topic_id)
        topic_ids.append(topic_id)
        topic_names.append(topic_name)
        by_topic_id[topic_id].append(i)
    rows = rows.add_column("topic_id", topic_ids).add_column("topic_name", topic_names)

    rng = Random(seed)
    eval_indices = set()
    for indices in by_topic_id.values():
        # Round 10% to the nearest whole row, with halves rounded up.
        eval_indices.update(rng.sample(indices, (len(indices) + 5) // 10))

    splits = {
        "eval": sorted(eval_indices),
        "life_scenarios": [i for i in range(len(rows)) if i not in eval_indices],
    }
    corpora_dir = CORPORA_DIR if corpora_dir is None else Path(corpora_dir)
    corpora_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=corpora_dir) as staging:
        for name, indices in splits.items():
            staged_dir = Path(staging) / name
            staged_dir.mkdir()
            split = rows.select(indices)
            names_by_id = defaultdict(set)
            for topic_id, topic_name in zip(split["topic_id"], split["topic_name"]):
                names_by_id[topic_id].add(topic_name)
            metadata = {
                "raw_size": raw_size,
                "length_filtered_size": length_filtered_size,
                "duplicates_removed": length_filtered_size - len(rows),
                "cleaned_size": len(rows),
                "split_size": len(split),
                "topic_id_count": len(names_by_id),
                "topic_name_count": len(set(split["topic_name"])),
                "topic_id_to_names": {key: sorted(names) for key, names in names_by_id.items()},
                "sentences_per_topic": dict(Counter(split["topic_id"])),
            }
            export_columns = ["id", "yue", "topic_id", "topic_name"]
            if name == "eval":
                export_columns.insert(2, "cmn")
            split = split.add_column(
                "id", list(range(len(split)))
            ).select_columns(export_columns)

            split.to_csv(staged_dir / "life_scenarios.csv", index=False)

            (staged_dir / "metadata.json").write_text(
                json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", 
                encoding="utf-8"
            )
        for name in splits:
            directory = corpora_dir / name
            directory.mkdir(exist_ok=True)
            for filename in ("life_scenarios.csv", "metadata.json"):
                (Path(staging) / name / filename).replace(directory / filename)
    print(f"Life scenarios: {len(eval_indices):,} evaluation rows, {len(rows) - len(eval_indices):,} remaining rows")


def main():
    loaders = {"hkcancor": load_hkcancor, "life_scenarios": load_life_scenarios}
    parser = argparse.ArgumentParser(description="Fetch, clean, and export Cantonese corpora.")
    parser.add_argument("corpus", nargs="?", choices=["all", *loaders], default="all")
    args = parser.parse_args()
    for name in loaders if args.corpus == "all" else [args.corpus]:
        loaders[name]()


if __name__ == "__main__":
    main()
