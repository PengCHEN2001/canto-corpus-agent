"""Measure dictionary loading and lexical lookup on local data."""

import argparse
import json
from pathlib import Path
import sys
from time import perf_counter

from .engine import CantoneseDictionary

TERMS = ("放飛機", "執生", "收皮", "吹水", "搞掂", "抵食", "九唔搭八", "得閒", "孤寒", "巴閉", "食白果")


def _peak_rss_mib() -> float | None:
    if not (sys.platform.startswith("linux") or sys.platform == "darwin"):
        return None
    import resource

    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / (1024 if sys.platform.startswith("linux") else 1024**2)


def benchmark(data_path: Path | None = None, rounds: int = 100) -> dict:
    """Measure initialization, warm lookup latency, and expression coverage."""
    if rounds < 1:
        raise ValueError("rounds must be positive")
    started = perf_counter()
    dictionary = CantoneseDictionary(data_path)
    init_seconds = perf_counter() - started
    lookup_seconds = 0.0
    for _ in range(rounds):
        for term in TERMS:
            started = perf_counter()
            dictionary.lookup_terms([term])
            lookup_seconds += perf_counter() - started

    matches = dictionary.lookup_terms(list(TERMS))
    calls = len(TERMS) * rounds
    return {
        "entries": dictionary.entry_count, "headwords": dictionary.headword_count,
        "initialization_seconds": init_seconds, "process_peak_rss_mib": _peak_rss_mib(),
        "lookup_calls": calls, "average_lookup_ms": 1000 * lookup_seconds / calls,
        "targets_found_by_lookup": sum(bool(entries) for entries in matches.values()),
        "sources_by_term": {term: sorted({entry["source"] for entry in entries}) for term, entries in matches.items()},
    }


def main() -> None:
    """Print benchmark measurements as JSON."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-path", type=Path)
    parser.add_argument("--rounds", type=int, default=100)
    args = parser.parse_args()
    print(json.dumps(benchmark(args.data_path, args.rounds), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
