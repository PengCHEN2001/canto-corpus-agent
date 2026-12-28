"""Prepare user-supplied Cantonese for the translation workflow."""

import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

from evaluation.eval_code.common import read_csv

from ..common import append_jsonl
from ..common import ROOT, create_run_dir


def normalize_translation_input(items):
    """Accept sentences or id/yue objects; preserve source text and row order."""
    if not isinstance(items, list) or not items:
        raise ValueError("translation input must be a nonempty list")
    rows = []
    supplied_ids = set()
    for position, item in enumerate(items, start=1):
        if isinstance(item, str):
            item = {"yue": item}
        if not isinstance(item, dict):
            raise ValueError(f"row {position}: expected a sentence or an id/yue object")
        yue = item.get("yue")
        if not isinstance(yue, str) or not yue.strip():
            raise ValueError(f"row {position}: yue must be a nonempty string")
        item_id = None
        if "id" in item:
            item_id = item["id"]
            if not isinstance(item_id, str) or not item_id.strip():
                raise ValueError(f"row {position}: id must be a nonempty string")
            if item_id != item_id.strip():
                raise ValueError(f"row {position}: id must not have surrounding whitespace")
            if item_id in supplied_ids:
                raise ValueError(f"row {position}: duplicate id {item_id!r}")
            supplied_ids.add(item_id)
        # Deliberately project to these fields; references and other columns
        # must not enter the model-facing input.
        rows.append({"id": item_id, "yue": yue})

    used_ids = set(supplied_ids)
    next_id = 1
    for row in rows:
        if row["id"] is None:
            while f"T{next_id:06d}" in used_ids:
                next_id += 1
            row["id"] = f"T{next_id:06d}"
            used_ids.add(row["id"])
            next_id += 1
    return rows


def load_translation_input(path):
    path = Path(path)
    if path.suffix.lower() == ".csv":
        items = read_csv(path, {"yue"})
    elif path.suffix.lower() == ".json":
        items = json.loads(path.read_text(encoding="utf-8-sig"))
    else:
        raise ValueError("translation input file must be CSV or a JSON list")
    return normalize_translation_input(items)


def prepare_translation_input(*, input_path=None, sentences=None, output_dir=None):
    if (input_path is None) == (sentences is None):
        raise ValueError("provide either input_path or sentences")
    rows = (load_translation_input(input_path) if input_path is not None
            else normalize_translation_input(sentences))
    if output_dir is None:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        output_dir = ROOT / "runs/evaluation/translation/agentic_workflow" / stamp
    run_dir = create_run_dir(output_dir)
    input_csv = run_dir / "inputs.csv"
    with input_csv.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=("id", "yue"))
        writer.writeheader()
        writer.writerows(rows)
    append_jsonl(run_dir / "records.jsonl", {
        "record_type": "input_preparation",
        "mode": "translation",
        "status": "prepared",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "source_path": str(Path(input_path).resolve()) if input_path is not None else None,
        "input_path": input_csv.name,
        "input_rows": len(rows),
        "input_sha256": hashlib.sha256(input_csv.read_bytes()).hexdigest(),
    })
    return run_dir, rows
