# Cantonese corpus exports

## Setup

From the repository root, prepare the dynamic retrieval data and dependencies:

```sh
COMET=0 RETRIEVAL=1 bash setup.sh
```

Setup exports Life Scenarios, its evaluation split, and HKCanCor when their
local files are missing. It builds Life Scenarios topic embeddings and HKCanCor
sentence embeddings. Rerunning setup reuses current exports and indexes. After
re-exporting a corpus manually, rerun setup to rebuild the affected index.

The embedding device is selected automatically by default. Set
`EMBEDDING_DEVICE=cpu`, `EMBEDDING_DEVICE=cuda`, or `EMBEDDING_DEVICE=mps` to
choose a device. Export the variable in the shell that starts the Web UI or
runs retrieval to use the same choice for query embeddings.

For manual installation in the existing virtual environment, run
`uv pip install -r seed_fabrication/requirements.txt`.
The requirements do not pin PyTorch to a particular device or package index.
If you need a specific CUDA or ROCm build, install the PyTorch build for your
hardware in the same environment first.

## Export the corpora

Run from the project directory:

```sh
uv run python -m seed_fabrication.export_corpus                # Export both corpora
uv run python -m seed_fabrication.export_corpus hkcancor       # HKCanCor only
uv run python -m seed_fabrication.export_corpus life_scenarios # Life Scenarios only
```

HKCanCor drops utterances with three or fewer tokens and writes a UTF-8 CSV
with zero-based `id` and `yue` columns, plus `metadata.json`, under
`data/corpora/hkcancor/`.

Both corpora keep only the first occurrence of each `yue` sentence after
Unicode NFC normalization and trimming for comparison, then assign zero-based
IDs. The comparison key does not replace the exported text. Life Scenarios
also drops rows with missing Cantonese text or `len(yue) <= 3` and deduplicates
before sampling, so the two splits cannot share the same sentence:

- `data/corpora/eval/life_scenarios.csv` (`id`, `yue`, `cmn`, `topic_id`,
  `topic_name`): 10% sampled from each numeric topic ID using seed `42`,
  rounded to the nearest whole row (half up). IDs with fewer than five rows
  contribute no evaluation rows.
- `data/corpora/life_scenarios/life_scenarios.csv` (`id`, `yue`, `topic_id`,
  `topic_name`): all remaining rows.

Topic IDs are the numeric prefixes of the source labels, so multiple names can
share the same ID. Metadata records `raw_size`, `length_filtered_size`,
`duplicates_removed`, and the final unique `cleaned_size` for the whole corpus.
Each Life Scenarios split also records its own `split_size`, distinct ID and
name counts, an ID-to-names mapping, and sentence counts by topic ID.

## Generate embeddings

For the dynamic retrieval indexes, rerun `RETRIEVAL=1 bash setup.sh` after
re-exporting a corpus. Setup replaces the HKCanCor shards after a successful
build and removes obsolete shards.

For a manual sentence embedding rebuild, move the old `embedded/` directory
aside first if the new export has fewer shards. Both embedding commands accept
`--device` to override the device for that run.

```sh
uv run python -m seed_fabrication.embedding_sentences --corpus hkcancor
uv run python -m seed_fabrication.embedding_sentences --corpus life_scenarios  # optional
uv run python -m seed_fabrication.embedding_topics
```

Sentence embeddings are written in shards under each corpus's `embedded/`
directory. Topic embeddings are stored in
`data/corpora/life_scenarios/topic_embeddings.parquet`, one vector per topic
name. All paths are relative to the project, not the working directory.

## Semantic retrieval

```sh
uv run python -m seed_fabrication.retrieval --keyword '飲食' --top-k 3 --min-score 0.55
uv run python -m seed_fabrication.retrieval --query '飲食' --corpus hkcancor --top-k 20 --min-score 0.40
```

Topic matching returns the highest-scoring name for each matched topic ID.
Sentence retrieval checks embedding IDs and text against the current CSV and
scans all shards in batches. It does not load a corpus-wide DataFrame. Both
commands print JSON with scores. The default score cutoffs (0.55 for topics,
0.40 for sentences) are experimental, not calibrated; an empty result is valid.

```python
from seed_fabrication.retrieval import match_topic, retrieve_sentences

matches = match_topic("food")  # Top-1 by default; multilingual queries are supported.
results = retrieve_sentences("飲食", exclude_texts={"今晚食乜嘢？"})
```

These functions share a lazily loaded model. Use `Retriever` directly to supply
another corpus directory or model. Pass `min_score=None` to disable the cutoff
in Python. Sentence retrieval compares exclusions and duplicate candidates by
Unicode NFC-normalized, stripped text, while returning the original `text`.

## Build a topic-conditioned seed corpus

With current topic and HKCanCor embeddings in place, run:

```sh
uv run python -m seed_fabrication.fabric_seed_corpus \
    --topics '旅游' '购物' '求职' --size 1200 --seed 42 \
    --topic-min-score 0.55 --sentence-min-score 0.40
```

Quotas are equal, with extra rows assigned in keyword order. Keywords sharing a
matched topic ID take turns sampling a shuffled Life Scenarios pool. After all
sampling is complete, HKCanCor retrieval uses each original keyword to fill its
own deficit. The evaluation CSV is required, and its sentences are excluded
from both phases using the same normalized keys used for deduplication.

Each run writes to a new `data/seed_corpora/run-*/` directory by default. Use
`--output-dir PATH` to choose another directory without overwriting existing
results. An incomplete result is a success: for example, if a quota of 400
gets 303 Life Scenarios rows and 70 HKCanCor rows, metadata reports 373 selected
and a deficit of 27. The CLI reports `Incomplete` and exits successfully. It
never lowers thresholds, reassigns quotas, or rebuilds embeddings.

- `seed_corpus.csv`: `id`, `yue`, `target_topic`, `source_corpus`, `source_id`,
  `topic_id`, `topic_name`, `selection_method`, `retrieval_score`. Topic fields
  are blank for HKCanCor; the retrieval score is blank for sampled sentences.
- `metadata.json`: requested and actual sizes, remaining deficit, seed and
  thresholds, source totals, and per-keyword quotas, matches, scores and counts.
  Unmatched keywords have `null` match fields.

```python
from seed_fabrication.fabric_seed_corpus import build_seed_corpus, export_seed_corpus

rows, metadata = build_seed_corpus(["旅游", "购物"], seed_size=200, random_seed=42)
output_dir = export_seed_corpus(rows, metadata)
```

`build_seed_corpus()` accepts `corpora_dir`, `topic_matcher`, and
`sentence_retriever` for custom data or test doubles. Run the tests with
`uv run python -m unittest discover -s tests`.
