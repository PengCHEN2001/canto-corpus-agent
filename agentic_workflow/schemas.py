import csv
from datetime import datetime, timezone
import json
from pathlib import Path

from evaluation.eval_code.common import read_csv

from .common import append_jsonl


PAIR_FIELDS = (
    "pair_id", "topic", "seed_ids", "source_type", "source_id", "yue", "cmn", "source_system",
    "model_name", "prompt_version", "architecture_version", "status", "error_codes",
)
SAMPLE_FIELDS = ("sample_id", "pair_id", "topic", "yue", "cmn")


def write_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(payload, stream, ensure_ascii=False, indent=2)
        stream.write("\n")


def write_csv(path, rows, fieldnames=PAIR_FIELDS):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows({field: row.get(field, "") for field in fieldnames} for row in rows)


def read_pairs(path):
    return read_csv(path, {"pair_id", "topic", "yue", "cmn"})


class TraceWriter:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def write(self, record):
        record = {"timestamp": datetime.now(timezone.utc).isoformat(), **record}
        append_jsonl(self.path, record)
