# Local Cantonese dictionary

Look up Cantonese words, colloquial expressions, idioms, and slang for
Cantonese-to-Mandarin translation. The engine is local; it does not call an
LLM or require a network connection. Existing `entries.jsonl` and metadata
work unchanged; no rebuild is needed if the data is already available.

## Setup and build

From the repository root, using the project's uv environment (tested with
Python 3.14):

```sh
uv pip install -r dictionary/requirements.txt
uv run python -m dictionary.build_dict
uv run python -m dictionary.build_dict --offline
```

The first command assumes an active virtual environment or a repository
`.venv`; on a fresh checkout, create one with `uv venv --python 3.14`. The
default build downloads only the two licensed sources below. Downloads go to
`dictionary/data/raw/` as received. Repeat builds reuse them; `--force-download`
refreshes the cache from the same pinned upstream releases. Raw and processed
data are excluded from Git by the repository's `data/` ignore rule.

To use a subset, supply local copies, or change the data directory:

```sh
uv run python -m dictionary.build_dict --sources cccanto
uv run python -m dictionary.build_dict --sources jyutjyu cccanto --offline
uv run python -m dictionary.build_dict --offline \
  --cccanto /path/to/cccanto-170202.zip \
  --jyutjyu /path/to/wiktionary --data-dir /path/to/dictionary-data
```

`--cccanto` also accepts `cccanto-webdist.txt`. `--jyutjyu` accepts a single
Wiktionary JSON shard or a directory containing `manifest.json` and its shards.
Local input files are read in place. Provide only copies you have permission to
use. The builder does not guess the release version or retrieval date of manual
files. Ordering and output are deterministic for the same source files,
source selection/order, and cached download receipts.

## Data sources and licenses

| Source key | Data used | Data license and attribution |
| --- | --- | --- |
| `jyutjyu` | English Wiktionary JSON shards under `public/dictionaries/wiktionary/`, pinned at [`425c026`](https://github.com/jyutjyucom/Jyutjyu/tree/425c026397c3bc197e4ed75fca9d756be8c0e18b/public/dictionaries/wiktionary) | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/); English Wiktionary contributors, extracted by Kaikki/Wiktextract and adapted by Jyutjyu. See the [upstream data guide](https://github.com/jyutjyucom/Jyutjyu/blob/425c026397c3bc197e4ed75fca9d756be8c0e18b/docs/WIKTIONARY_GUIDE.md). |
| `cccanto` | [CC-Canto's 2017-02-02 archive](https://cantonese.org/download.html), not the separate CC-CEDICT readings download | [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/); copyright © 2015–17 Pleco Inc. Some entries credit CC-CEDICT in the source line; those notes are retained. |

Jyutjyu's MIT license is for its code, not for all of its dictionaries. Its
Guangzhou colloquial and classified dictionaries have Chinese definitions and
some examples, but the upstream project describes the published volumes as
copyrighted and research/demo only. They are not downloaded or parsed here.
The [Words.hk data request](https://words.hk/faiman/request_data/) and [license
terms](https://words.hk/base/hoifong/) apply separately; the Jyutjyu Words.hk
export also carries a rights notice. Neither copy is ingested. The
[Cantonese Slang repository](https://github.com/dr-data/Dictionary-of-Cantoense-Slang)
identifies its CSV/JSON as a transcription of a published dictionary without
stating a redistribution grant; it is not downloaded by the builder or loaded.

The normalized records are transformed dictionary data, not relicensed project
code. Keep source attribution, links, license notices, and applicable
share-alike terms if redistributing data. The build does not ingest another
copy of the same dictionaries (e.g. direct Kaikki plus the Jyutjyu shards).

## Files and schema

`dictionary/data/processed/entries.jsonl` has one object per entry:

- `entry_id`: `source:original_id` when available, otherwise a stable hash-based
  ID. `source` and nullable `source_entry_id` preserve provenance.
- `term`, `variants`, `jyutping`, and `pos`: original headword, supplied variants,
  pronunciations, and parts of speech. CC-Canto also supplies `pinyin` and may
  include `source_note`. Jyutjyu records include `source_entry_url`.
- `senses`: separate definitions, `mandarin` equivalents, `examples`, and
  `register`. Definition languages have separate nullable fields:
  `definition_zh`, `definition_yue`, and `definition_en`. An unlabelled bare
  gloss may be stored as `definition_original`; `label` preserves source tags.
  The two current sources do not supply structured Mandarin equivalents or
  Chinese/Cantonese definitions. Pinyin, a Simplified variant, or an English
  gloss is not treated as a Mandarin translation.

The builder removes duplicate content within a source, retaining distinct
senses and independent sources. Malformed rows are counted and skipped;
unreadable files and builds with no valid entries fail without replacing the
previous output. `metadata.json` records the schema version, source counts,
unique headwords and variants, definition and equivalent counts, rejected and
duplicate counts, source versions, licenses, and per-file URLs, retrieval dates,
and SHA-256 digests where available.

## Python API

```python
from dictionary.engine import CantoneseDictionary

dictionary = CantoneseDictionary()
entries = dictionary.lookup_terms(["放飛機", "執生", "唔"], max_results=5)

filtered = CantoneseDictionary(sources={"cccanto"})
entries = filtered.lookup_terms(["放飞机"])
```

Pass `data_path=Path(...)` for a non-default `entries.jsonl`. Batch lookup
preserves the query strings and returns `[]` for unknown terms. Candidates rank
by exact headword, explicit variant, then OpenCC character-level Traditional /
Simplified equivalence, with a deterministic headword/source/ID tie-break.
NFC and whitespace normalization do not replace the source text in results.

The engine keeps full entries, including provenance and pronunciation. It
removes identical results from the same source while retaining distinct senses
and independent sources. The index lives in memory.

## Agent tool and registration

```python
from dictionary.tools import LOOKUP_TERMS_TOOL, lookup_terms

result = lookup_terms(terms=["放飛機", "執生"])

tools = [LOOKUP_TERMS_TOOL]
tool_handlers = {"lookup_terms": lookup_terms}
```

Register `LOOKUP_TERMS_TOOL` as the OpenAI-style function declaration and call
its handler with the decoded keyword arguments. No agent or LLM SDK is required.
Pass a non-empty JSON array of strings and optionally `max_results` (integer
1–5, default 3). The handler strips surrounding whitespace, preserves the first
occurrence of each query, and accepts at most 10 distinct expressions. The tool
schema describes the distinct-term cap; the handler enforces it after trimming
and deduplication, rather than counting raw array items.

Success returns `{"results": [...]}`, one item per distinct trimmed query, in
input order. Each item has `query`, `found`, and `entries`. An unknown term has
`found: false` and an empty entries list. Each entry contains `term`, `source`,
optional `pos`, and available `senses`, with definitions, equivalents, labels,
and examples kept with their own sense. Internal IDs, paths, pronunciations,
and missing optional fields are omitted. `truncated: true` on a query means
entries or sense content were limited (up to four senses per entry, one example
per sense, five items per short list, and 240 characters per text field).

Errors return `{"error": {"code": "...", "message": "..."}}`. Codes are
`invalid_arguments`, `dictionary_unavailable` (missing or unreadable data),
`dictionary_corrupt` (empty or malformed data), and `internal_error`. Messages
are actionable and omit filesystem paths and exception details. The dictionary
loads lazily and is reused for subsequent calls; the handler never downloads or
rebuilds it. Restart the process to pick up a replaced dictionary.

This is lexical lookup, not contextual disambiguation. Query canonical forms
such as `放飛機` for `放我飛機`. Character-level OpenCC conversion can merge
Traditional forms that share a Simplified form and does not apply phrase-level
rules. Choose the most suitable sense in context. Missing Mandarin equivalents
or definitions are not inferred.

## Verification and benchmark

```sh
uv run python -m unittest discover -s tests -p 'test_dictionary*.py' -v
uv run python -m dictionary.benchmark --rounds 200
```

A local Linux/Python 3.14 run indexed **136,525 entries**, **115,461 unique
headwords**, and **35,622 unique variants**. Jyutjyu supplied 102,195 entries;
CC-Canto supplied 34,330 (four duplicates and one malformed pronunciation row
removed). 136,524 entries had an English definition. An offline rebuild
produced byte-identical JSONL and metadata.

A real-data tool check found all 11 requested expressions. Both sources were
represented for `放飛機`, `執生`, `收皮`, `吹水`, `搞掂`, `抵食`, `九唔搭八`,
`得閒`, and `食白果`. `孤寒` and `巴閉` returned Jyutjyu entries only. An unknown
control query (`未知測試詞條XYZ`) returned `found: false`.

## Adding a source

Verify the data license and formats first. Add a parser and acquisition metadata
in `build_dict.py`, mapping only documented fields to the normalized schema.
Reserve a distinct source key, don't import a second copy of an existing
source, and add synthetic parser fixtures. Keep restricted resources out of
the automatic download list. `engine.py` does not need source-specific code.
