import csv
import unicodedata
from pathlib import Path


def read_csv(path, required):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames or len(set(reader.fieldnames)) != len(reader.fieldnames):
            raise ValueError(f"{path}: missing or duplicate column names")
        missing = set(required) - set(reader.fieldnames)
        if missing:
            raise ValueError(f"{path}: missing columns: {', '.join(sorted(missing))}")
        rows = list(reader)
    if any(None in row or any(value is None for value in row.values()) for row in rows):
        raise ValueError(f"{path}: malformed CSV row")
    return rows


def normalize(text):
    return unicodedata.normalize("NFC", text).strip()


def indexed(rows, key, path):
    result = {}
    for row in rows:
        value = row[key].strip()
        if not value or value in result:
            raise ValueError(f"{path}: empty or duplicate {key}: {value!r}")
        result[value] = row
    return result
