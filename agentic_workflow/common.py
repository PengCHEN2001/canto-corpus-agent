import csv
from datetime import datetime, timezone
from difflib import SequenceMatcher
import json
from pathlib import Path
from string import Template


ROOT = Path(__file__).resolve().parents[1]
PROMPT_DIR = Path(__file__).resolve().parent / "prompts"
RUNS_DIR = ROOT / "runs" / "evaluation" / "generation" / "agentic_workflow"


def create_run_dir(output_dir=None):
    if output_dir is None:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        output_dir = RUNS_DIR / stamp
    run_dir = Path(output_dir)
    run_dir.mkdir(parents=True, exist_ok=False)
    return run_dir


def render_prompt(name, **values):
    return Template((PROMPT_DIR / name).read_text(encoding="utf-8")).substitute(values)


def load_grouped_csv(path, topic_column):
    groups = {}
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            groups.setdefault(row[topic_column], []).append(row)
    return groups


def append_jsonl(path, record):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record, ensure_ascii=False) + "\n")


def read_records(path):
    return [
        json.loads(line)
        for line in Path(path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def get_record(records, record_type):
    return next(
        record for record in reversed(records)
        if record["record_type"] == record_type
    )


def index_by_id(items, expected_ids, context="model response"):
    expected = list(expected_ids)
    result = {}
    for item in items:
        item_id = item["id"]
        if item_id in result:
            raise ValueError(f"{context}: duplicate id {item_id!r}")
        result[item_id] = item
    if len(result) != len(expected) or set(result) != set(expected):
        raise ValueError(f"{context}: returned ids do not match input ids")
    return result


def is_near_duplicate(left, right, threshold):
    return SequenceMatcher(None, left, right).ratio() >= threshold
