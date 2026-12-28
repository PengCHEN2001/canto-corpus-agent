"""Framework-independent tool interface for local Cantonese lookup."""

from functools import lru_cache
from inspect import cleandoc

from .engine import CantoneseDictionary

MAX_TERMS = 10
MIN_RESULTS = 1
MAX_RESULTS = 5
DEFAULT_MAX_RESULTS = 3
MAX_SENSES = 4
MAX_EXAMPLES_PER_SENSE = 1
MAX_LIST_ITEMS = 5
MAX_TEXT_CHARS = 240


@lru_cache(maxsize=1)
def get_dictionary() -> CantoneseDictionary:
    """Load and reuse the local dictionary without downloading data."""
    dictionary = CantoneseDictionary()
    if dictionary.rejected_entries or not dictionary.entry_count:
        raise ValueError("Dictionary is empty or contains malformed records")
    return dictionary


def _queries(terms: list[str], max_results: int) -> list[str]:
    if not isinstance(terms, list) or not terms:
        raise ValueError("terms must be a non-empty list of strings")
    queries = {}
    for i, term in enumerate(terms):
        if not isinstance(term, str) or not term.strip():
            raise ValueError(f"terms[{i}] must be a non-empty string")
        queries[term.strip()] = None
    if len(queries) > MAX_TERMS:
        raise ValueError(f"Provide at most {MAX_TERMS} distinct terms")
    if type(max_results) is not int or not MIN_RESULTS <= max_results <= MAX_RESULTS:
        raise ValueError(f"max_results must be an integer from {MIN_RESULTS} to {MAX_RESULTS}")
    return list(queries)


def _compact_entry(entry: dict) -> tuple[dict, bool]:
    truncated = False

    def take(values, limit):
        nonlocal truncated
        if values is None:
            return []
        if not isinstance(values, list):
            raise ValueError("Expected a list in a dictionary entry")
        truncated |= len(values) > limit
        return values[:limit]

    def clip(text):
        nonlocal truncated
        if text is None:
            return ""
        if not isinstance(text, str):
            raise ValueError("Expected text in a dictionary entry")
        text = text.strip()
        if len(text) > MAX_TEXT_CHARS:
            truncated = True
            return text[:MAX_TEXT_CHARS - 1].rstrip() + "…"
        return text

    def text_list(values):
        return [text for value in take(values, MAX_LIST_ITEMS) if (text := clip(value))]

    result = {"term": entry["term"], "source": entry["source"]}
    if pos := text_list(entry.get("pos")):
        result["pos"] = pos
    senses = []
    for sense in take(entry["senses"], MAX_SENSES):
        item = {}
        for field in ("definition_zh", "definition_yue", "definition_en", "definition_original", "label"):
            if value := clip(sense.get(field)):
                item[field] = value
        for field in ("mandarin", "register"):
            if values := text_list(sense.get(field)):
                item[field] = values
        examples = []
        for example in take(sense.get("examples"), MAX_EXAMPLES_PER_SENSE):
            if not isinstance(example, dict):
                raise ValueError("Expected an example object in a dictionary entry")
            if text := clip(example.get("text")):
                sample = {"text": text}
                if translation := clip(example.get("translation")):
                    sample["translation"] = translation
                examples.append(sample)
        if examples:
            item["examples"] = examples
        if item:
            senses.append(item)
    if senses:
        result["senses"] = senses
    return result, truncated


def _error(code: str, message: str) -> dict:
    return {"error": {"code": code, "message": message}}


def lookup_terms(terms: list[str], max_results: int = DEFAULT_MAX_RESULTS) -> dict:
    """Look up Cantonese words, colloquial expressions, idioms, and slang locally.

    Use this tool when unsure of the meaning, usage, or Mandarin equivalent of
    an expression. Query individual expressions rather than whole sentences.
    For discontinuous expressions, query the canonical form, e.g. '放飛機' for
    '放我飛機'. Multiple terms may be queried together. Choose among the available
    dictionary senses using the original sentence context.
    """
    try:
        queries = _queries(terms, max_results)
    except ValueError as exc:
        return _error("invalid_arguments", str(exc))

    try:
        matches = get_dictionary().lookup_terms(queries, max_results=max_results + 1)
        results = []
        for query in queries:
            candidates = matches[query]
            truncated = len(candidates) > max_results
            entries = []
            for candidate in candidates[:max_results]:
                entry, clipped = _compact_entry(candidate)
                entries.append(entry)
                truncated |= clipped
            result = {"query": query, "found": bool(entries), "entries": entries}
            if truncated:
                result["truncated"] = True
            results.append(result)
        return {"results": results}
    except (ImportError, OSError):
        return _error("dictionary_unavailable", "Local dictionary data or dependencies are unavailable. Install `dictionary/requirements.txt`, run `uv run python -m dictionary.build_dict`, and check file permissions.")
    except ValueError:
        return _error("dictionary_corrupt", "Local dictionary data is empty or corrupted. Restore valid dictionary data or rebuild it with `uv run python -m dictionary.build_dict`.")
    except Exception:
        return _error("internal_error", "Dictionary lookup failed unexpectedly. Report this to the application maintainer.")


LOOKUP_TERMS_TOOL = {
    "type": "function",
    "function": {
        "name": "lookup_terms",
        "description": cleandoc(lookup_terms.__doc__),
        "parameters": {
            "type": "object",
            "properties": {
                "terms": {
                    "type": "array", "items": {"type": "string", "minLength": 1}, "minItems": 1,
                    "description": f"Up to {MAX_TERMS} distinct expressions, e.g. ['放飛機', '執生']. Surrounding whitespace and repeated terms are ignored.",
                },
                "max_results": {
                    "type": "integer", "minimum": MIN_RESULTS, "maximum": MAX_RESULTS,
                    "default": DEFAULT_MAX_RESULTS, "description": "Maximum entries per expression.",
                },
            },
            "required": ["terms"],
            "additionalProperties": False,
        },
    },
}
