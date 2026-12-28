"""Adapter for a teammate's external dictionary; no dictionary data is bundled."""

from importlib import import_module
import json


def load_dictionary_lookup(spec):
    """Load a configured module:function accepting keyword arguments term and yue."""
    if spec is None:
        return None
    module, separator, name = spec.partition(":")
    if not separator or not module or not name:
        raise ValueError("dictionary_lookup must be module:function")
    try:
        lookup = getattr(import_module(module), name)
    except (ImportError, AttributeError) as exc:
        raise ValueError(f"cannot load dictionary_lookup {spec!r}: {exc}") from exc
    if not callable(lookup):
        raise ValueError("dictionary_lookup must refer to a callable")
    return lookup


def lookup_dictionary(issues, yue, lookup=None):
    """Call once per distinct requested term; return explicit results or failures.

    lookup(term=<str>, yue=<original source>) returns a JSON-serializable
    definition/example object (or list/string). None/empty means no entry found.
    The adapter is responsible for any timeouts needed by its external service.
    """
    terms = list(dict.fromkeys(term for issue in issues for term in issue.get("lookup_terms", [])))
    results = []
    for term in terms:
        result = {"term": term}
        if lookup is None:
            result.update(status="unavailable", error="dictionary tool is not configured")
        else:
            try:
                entries = lookup(term=term, yue=yue)
                json.dumps(entries, ensure_ascii=False, allow_nan=False)
                result.update(status="not_found" if entries in (None, "", [], {}) else "found", entries=entries)
            except Exception as exc:
                # A plugin failure must not discard translations or imply a hit.
                result.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        results.append(result)
    return results
