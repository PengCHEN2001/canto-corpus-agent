"""In-memory lexical lookup of a built Cantonese dictionary."""

from collections.abc import Iterable
from copy import deepcopy
from functools import lru_cache
import json
from pathlib import Path
from unicodedata import normalize
import warnings

DEFAULT_ENTRIES = Path(__file__).resolve().parent / "data" / "processed" / "entries.jsonl"
MATCH_TYPES = ("exact", "variant", "normalized")


def _surface(text: str) -> str:
    return " ".join(normalize("NFC", text).split())


class CantoneseDictionary:
    """Load a JSONL dictionary once, optionally limiting lookups to selected sources."""

    def __init__(self, data_path: Path | None = None, *, sources: Iterable[str] | None = None) -> None:
        path = Path(data_path) if data_path is not None else DEFAULT_ENTRIES
        if not path.is_file():
            raise FileNotFoundError(f"Dictionary not found: {path}. Run `uv run python -m dictionary.build_dict` first.")

        from opencc import OpenCC

        converter = OpenCC("t2s")

        @lru_cache(maxsize=16384)
        def simplify(char: str) -> str:
            # Keep character-only conversion to avoid rewriting dictionary expressions.
            result = converter.convert(char) if ord(char) > 127 else char
            return result if len(result) == 1 else char

        self._simplify = simplify
        self._entries: list[dict] = []
        self._forms: list[tuple[str, set[str]]] = []
        self._index: dict[str, list[int]] = {}
        allowed_sources = None if sources is None else set(sources)
        self.rejected_entries = 0
        first_invalid = ""
        with path.open(encoding="utf-8-sig") as stream:
            for line_number, line in enumerate(stream, 1):
                if not line.strip():
                    continue
                try:
                    entry = json.loads(line)
                    if not (
                        isinstance(entry, dict)
                        and all(isinstance(entry.get(k), str) and entry[k].strip() for k in ("entry_id", "term", "source"))
                        and isinstance(entry.get("variants"), list)
                        and all(isinstance(v, str) for v in entry["variants"])
                        and isinstance(entry.get("senses"), list)
                        and all(isinstance(sense, dict) for sense in entry["senses"])
                    ):
                        raise ValueError("invalid entry fields")
                except ValueError as exc:
                    self.rejected_entries += 1
                    if not first_invalid:
                        first_invalid = f"line {line_number}: {exc}"
                    continue
                if allowed_sources is not None and entry["source"] not in allowed_sources:
                    continue
                term = _surface(entry["term"])
                variants = {_surface(variant) for variant in entry["variants"] if variant.strip()}
                index = len(self._entries)
                for key in {self._key(form) for form in {term, *variants}}:
                    self._index.setdefault(key, []).append(index)
                self._entries.append(entry)
                self._forms.append((term, variants))
        if self.rejected_entries:
            warnings.warn(f"{path}: skipped {self.rejected_entries} malformed entries ({first_invalid})", stacklevel=2)

        self.headword_count = len({term for term, _ in self._forms})
        self.entry_count = len(self._entries)

    def _key(self, text: str) -> str:
        return "".join(map(self._simplify, _surface(text)))

    def _ranked(self, text: str, limit: int) -> list[dict]:
        if limit == 0:
            return []
        surface = _surface(text)
        ranked = []
        for index in self._index.get(self._key(surface), ()):
            term, variants = self._forms[index]
            rank = 0 if surface == term else 1 if surface in variants else 2
            entry = self._entries[index]
            ranked.append((rank, term, entry["source"], entry["entry_id"], index))

        results, seen = [], set()
        for rank, _, _, _, index in sorted(ranked):
            entry = self._entries[index]
            key = json.dumps({k: v for k, v in entry.items() if k not in ("entry_id", "source_entry_id")}, sort_keys=True)
            if key in seen:
                continue
            seen.add(key)
            results.append(dict(deepcopy(entry), match_type=MATCH_TYPES[rank]))
            if len(results) == limit:
                break
        return results

    def lookup_terms(self, terms: list[str], max_results: int = 5) -> dict[str, list[dict]]:
        """Look up each original query, ranked as headword, variant, then script match."""
        if max_results < 0:
            raise ValueError("max_results must be non-negative")
        return {term: self._ranked(term, max_results) for term in terms}
