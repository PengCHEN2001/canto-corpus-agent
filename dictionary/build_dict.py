"""Build the local dictionary from CC-Canto and Jyutjyu's Wiktionary subset."""

import argparse
from collections import Counter
from datetime import datetime, timezone
from hashlib import sha256
import io
import json
from pathlib import Path
import re
from shutil import copyfileobj
from tempfile import TemporaryDirectory
from typing import Iterator
from unicodedata import normalize
from urllib.parse import quote
from urllib.request import Request, urlopen
from zipfile import BadZipFile, ZipFile, is_zipfile

DATA_DIR = Path(__file__).resolve().parent / "data"
JYUTJYU_COMMIT = "425c026397c3bc197e4ed75fca9d756be8c0e18b"
JYUTJYU_BASE = (
    f"https://raw.githubusercontent.com/jyutjyucom/Jyutjyu/{JYUTJYU_COMMIT}/public/dictionaries/wiktionary/"
)
CC_CANTO_URL = "https://cantonese.org/cccanto-170202.zip"
SOURCE_INFO = {
    "jyutjyu": {
        "name": "English Wiktionary via Kaikki and Jyutjyu",
        "url": f"https://github.com/jyutjyucom/Jyutjyu/tree/{JYUTJYU_COMMIT}/public/dictionaries/wiktionary",
        "version": JYUTJYU_COMMIT,
        "license": "CC-BY-SA-4.0",
        "license_url": "https://creativecommons.org/licenses/by-sa/4.0/",
        "attribution": "English Wiktionary contributors, extracted by Kaikki/Wiktextract and adapted by Jyutjyu",
        "license_evidence": f"https://github.com/jyutjyucom/Jyutjyu/blob/{JYUTJYU_COMMIT}/docs/WIKTIONARY_GUIDE.md",
    },
    "cccanto": {
        "name": "CC-Canto",
        "url": "https://cantonese.org/download.html",
        "version": "2017-02-02",
        "license": "CC-BY-SA-3.0",
        "license_url": "https://creativecommons.org/licenses/by-sa/3.0/",
        "attribution": "Copyright (c) 2015–17 Pleco Inc.; some source lines credit CC-CEDICT",
        "license_evidence": "https://cantonese.org/download.html",
    },
}
CC_LINE = re.compile(r"(\S+)\s+(\S+)\s+\[([^\]]*)\]\s*\{([^}]*)\}\s*/(.*?)/(?:\s+#\s*(.*))?")
REGISTER = re.compile(r"^\((slang|colloquial|vulgar|dialect|formal|archaic|literary)\)", re.IGNORECASE)


def _text(value: str | None) -> str:
    return normalize("NFC", value or "").strip()


def _strings(values: list[str] | str | None) -> list[str]:
    if isinstance(values, str):
        values = [values]
    if values is not None and (not isinstance(values, list) or not all(isinstance(v, str) for v in values)):
        raise ValueError("expected a string or a list of strings")
    return list(dict.fromkeys(cleaned for v in (values or ()) if (cleaned := _text(v))))


def _sense(*, definition_en=None, examples=(), register=(), **extra) -> dict:
    return {
        "definition_zh": None, "definition_yue": None, "definition_en": definition_en,
        "mandarin": [], "examples": list(examples), "register": list(register), **extra,
    }


def _cc_lines(lines: Iterator[str]) -> Iterator[dict | None]:
    for line in lines:
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        match = CC_LINE.fullmatch(line)
        if match is None:
            yield None
            continue
        traditional, simplified, pinyin, jyutping, glosses, note = match.groups()
        senses = []
        for gloss in _strings(glosses.split("/")):
            tag = REGISTER.match(gloss)
            senses.append(_sense(definition_en=gloss, register=[tag[1].lower()] if tag else []))
        if not senses:
            yield None
            continue
        yield {
            "source": "cccanto", "source_entry_id": None, "term": _text(traditional),
            "variants": [_text(simplified)] if _text(simplified) != _text(traditional) else [],
            "jyutping": _strings(jyutping.split("/")), "pinyin": _strings(pinyin.split("/")),
            "pos": [], "senses": senses, "source_note": _text(note) or None,
        }


def parse_cccanto(path: Path) -> Iterator[dict | None]:
    """Parse the original ZIP or extracted UTF-8 text; yield None for a bad row."""
    if path.suffix.lower() == ".zip" or is_zipfile(path):
        with ZipFile(path) as archive:
            with archive.open("cccanto-webdist.txt") as member:
                yield from _cc_lines(io.TextIOWrapper(member, encoding="utf-8-sig"))
    else:
        with path.open(encoding="utf-8-sig") as stream:
            yield from _cc_lines(stream)


def _wiki_entry(row: dict) -> dict:
    headword = row["headword"]
    term = _text(headword["display"])
    if not term or headword.get("is_placeholder"):
        raise ValueError("no lexical headword")
    meta = row.get("meta") or {}
    registers = _strings(meta.get("register"))
    senses = []
    for item in row["senses"]:
        definition = _text(item["definition"])
        if not definition:
            continue
        examples = []
        for example in item.get("examples") or ():
            text = _text(example.get("text"))
            if text:
                examples.append({"text": text, "translation": _text(example.get("translation")) or None})
        # The source has English glosses, but some values are bare forms with no language tag.
        is_english_gloss = re.search(r"[A-Za-z]", definition) is not None
        senses.append(_sense(
            definition_en=definition if is_english_gloss else None,
            definition_original=None if is_english_gloss else definition,
            examples=examples, register=registers, label=_text(item.get("label")) or None,
        ))
    if not senses:
        raise ValueError("no definitions")
    return {
        "source": "jyutjyu", "source_entry_id": _text(row.get("id")) or None, "term": term,
        "variants": [value for value in _strings(meta.get("variants")) if value != term],
        "jyutping": _strings((row.get("phonetic") or {}).get("jyutping")),
        "pos": _strings(meta.get("pos")), "senses": senses,
        "source_entry_url": f"https://en.wiktionary.org/wiki/{quote(term, safe='')}#Chinese",
    }


def parse_jyutjyu(path: Path) -> Iterator[dict | None]:
    """Parse one of Jyutjyu's static Wiktionary JSON array shards."""
    with path.open(encoding="utf-8-sig") as stream:
        rows = json.load(stream)
    if not isinstance(rows, list):
        raise ValueError(f"{path}: expected a Jyutjyu Wiktionary JSON array")
    for row in rows:
        if not isinstance(row, dict) or row.get("source_book") != "維基辭典":
            yield None
            continue
        try:
            yield _wiki_entry(row)
        except (AttributeError, KeyError, TypeError, ValueError):
            yield None


def _write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _download(path: Path, url: str, *, offline: bool, force: bool) -> dict:
    receipt_path = path.with_suffix(path.suffix + ".download.json")
    if force or not path.is_file():
        if offline:
            raise FileNotFoundError(f"Missing cached source {path}; build without --offline or provide local data")
        path.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=path.parent) as temp:
            staged = Path(temp) / path.name
            request = Request(url, headers={"User-Agent": "canto-corpus-agent dictionary builder"})
            with urlopen(request, timeout=60) as response, staged.open("wb") as output:
                copyfileobj(response, output)
            staged.replace(path)
        _write_json(receipt_path, {"retrieved_at": datetime.now(timezone.utc).isoformat(timespec="seconds")})
    receipt = json.loads(receipt_path.read_text(encoding="utf-8")) if receipt_path.is_file() else {}
    return _file_info(path, url=url, retrieved_at=receipt.get("retrieved_at"))


def _file_info(path: Path, *, url: str | None = None, retrieved_at: str | None = None) -> dict:
    hasher = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            hasher.update(block)
    return {"file": path.name, "url": url, "retrieved_at": retrieved_at, "sha256": hasher.hexdigest()}


def _shards(manifest_path: Path) -> list[str]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    filenames = sorted(chunk["file"] for chunk in manifest["chunks"].values())
    if not filenames or len(filenames) != len(set(filenames)) or any(
        not re.fullmatch(r"[a-z]+\.json", filename) or filename == "manifest.json" for filename in filenames
    ):
        raise ValueError(f"{manifest_path}: invalid Wiktionary shard names")
    return filenames


def _source_files(source: str, raw_dir: Path, local: Path | None, *, offline: bool, force: bool):
    info = dict(SOURCE_INFO[source])
    if local is not None:
        info["version"] = None  # The upstream release cannot be inferred from a local filename.
        info["acquisition"] = "local"
        if source == "jyutjyu" and local.is_dir():
            manifest = local / "manifest.json"
            files = [local / name for name in _shards(manifest)]
            return files, {**info, "files": [_file_info(path) for path in [manifest, *files]]}
        return [local], {**info, "files": [_file_info(local)]}

    info["acquisition"] = "download_cache"
    directory = raw_dir / source
    if source == "cccanto":
        path = directory / "cccanto-170202.zip"
        return [path], {**info, "files": [_download(path, CC_CANTO_URL, offline=offline, force=force)]}
    manifest = directory / "manifest.json"
    records = [_download(manifest, JYUTJYU_BASE + manifest.name, offline=offline, force=force)]
    files = [directory / name for name in _shards(manifest)]
    records.extend(_download(path, JYUTJYU_BASE + path.name, offline=offline, force=force) for path in files)
    return files, {**info, "files": records}


def build_dictionary(
    data_dir: Path = DATA_DIR,
    sources: tuple[str, ...] = ("jyutjyu", "cccanto"),
    *,
    local_files: dict[str, Path] | None = None,
    offline: bool = False,
    force: bool = False,
) -> dict:
    """Build deterministic JSONL and metadata, replacing outputs only after parsing."""
    if offline and force:
        raise ValueError("--offline and --force-download cannot be used together")
    sources = tuple(dict.fromkeys(sources))
    if not sources or set(sources) - SOURCE_INFO.keys():
        raise ValueError("Select one or more known dictionary sources")
    local_files = local_files or {}
    processed = data_dir / "processed"
    processed.mkdir(parents=True, exist_ok=True)
    headwords, variants, entry_ids = set(), set(), set()
    counts = Counter()
    source_metadata = {}
    with TemporaryDirectory(dir=processed) as temp:
        staged = Path(temp)
        with (staged / "entries.jsonl").open("w", encoding="utf-8") as output:
            for source in sources:
                paths, info = _source_files(source, data_dir / "raw", local_files.get(source), offline=offline, force=force)
                parse = parse_cccanto if source == "cccanto" else parse_jyutjyu
                source_counts = Counter()
                seen = set()
                for path in paths:
                    for entry in parse(path):
                        if entry is None:
                            source_counts["rejected"] += 1
                            continue
                        key = {k: v for k, v in entry.items() if k != "source_entry_id"}
                        digest = sha256(json.dumps(key, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
                        if digest in seen:
                            source_counts["duplicates"] += 1
                            continue
                        seen.add(digest)
                        entry_id = f"{source}:{entry['source_entry_id'] or digest[:24]}"
                        if entry_id in entry_ids:
                            entry_id += f":{digest[:24]}"
                        entry_ids.add(entry_id)
                        entry["entry_id"] = entry_id
                        output.write(json.dumps(entry, ensure_ascii=False, separators=(",", ":")) + "\n")
                        source_counts["entries"] += 1
                        headwords.add(entry["term"])
                        variants.update(entry["variants"])
                        for field in ("mandarin", "definition_zh", "definition_yue", "definition_en"):
                            counts[f"with_{field}"] += any(sense[field] for sense in entry["senses"])
                source_metadata[source] = {**info, **{k: source_counts[k] for k in ("entries", "rejected", "duplicates")}}
        if not entry_ids:
            raise ValueError("No valid dictionary entries; check the selected source formats")
        metadata = {
            "schema_version": 1,
            "entries": len(entry_ids),
            "unique_headwords": len(headwords),
            "unique_variants": len(variants),
            **{f"entries_{key}": value for key, value in counts.items()},
            "rejected_entries": sum(info["rejected"] for info in source_metadata.values()),
            "duplicates_removed": sum(info["duplicates"] for info in source_metadata.values()),
            "sources": source_metadata,
        }
        _write_json(staged / "metadata.json", metadata)
        for name in ("entries.jsonl", "metadata.json"):
            (staged / name).replace(processed / name)
    return metadata


def main() -> None:
    """Run the builder from the repository root."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", nargs="+", choices=SOURCE_INFO, default=list(SOURCE_INFO))
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--cccanto", type=Path, help="local CC-Canto ZIP or text file")
    parser.add_argument("--jyutjyu", type=Path, help="local Wiktionary shard or directory with manifest.json")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--offline", action="store_true", help="use local files and cached downloads only")
    mode.add_argument("--force-download", action="store_true", help="refresh downloaded cache files")
    args = parser.parse_args()
    try:
        summary = build_dictionary(
            args.data_dir, tuple(args.sources),
            local_files={"jyutjyu": args.jyutjyu, "cccanto": args.cccanto},
            offline=args.offline, force=args.force_download,
        )
    except (OSError, ValueError, KeyError, BadZipFile) as exc:
        parser.error(str(exc))
    print(f"{summary['entries']:,} entries / {summary['unique_headwords']:,} headwords; "
          f"{summary['rejected_entries']:,} rejected, {summary['duplicates_removed']:,} duplicates removed")
    for source, info in summary["sources"].items():
        print(f"  {source}: {info['entries']:,} entries, {info['rejected']:,} rejected ({info['license']})")


if __name__ == "__main__":
    main()
