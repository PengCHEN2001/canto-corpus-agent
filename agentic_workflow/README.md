# Agentic parallel-corpus workflow

This package adds a small deterministic workflow around the existing frozen seed corpus and evaluation utilities. It does not change the existing seed fabrication or evaluation code.

## What it runs

- `a`: direct generation for synthetic sources, or direct translation for real sources.
- `b`: direct generation for synthetic sources, or direct translation for real sources.
- `c`: optional Cantonese generation → Chinese translation → rule and LLM validation → revision of failed pairs.

All systems use the same source, topics, target count, model settings, and CSV schema. The agent adds validation and revision calls; their token usage and latency are recorded in the trace.

## Corpus sources

`source_type` selects one of two inputs:

- `synthetic`: load the frozen seed corpus, generate Cantonese, then translate.
- `real`: load a real Cantonese CSV, skip generation, then translate.

Real-corpus mode expects `id,yue,topic` columns and keeps every Cantonese source sentence unchanged. Direct systems perform one-shot translation; the agent records all four validation scores but revises only semantic-adequacy and Chinese-fluency failures.

`seed_corpus` is required only for `source_type=synthetic`. Real-corpus runs can omit it.

```json
{
  "source_type": "real",
  "real_corpus": "data/corpora/real_cantonese.csv",
  "topics": ["购物", "出行", "就餐"]
}
```

Run synthetic and real sources in separate run directories so their metrics and budgets are not mixed.

## Requirements

Python 3.9+ and an OpenAI-compatible chat endpoint. The package uses the standard library plus the repository's existing evaluation helpers. No Agent framework or new dependency is required.

## Run

Copy and edit the example config:

```sh
cp agentic_workflow/config.example.json agentic_workflow/config.json
python3 -m agentic_workflow.cli run --config agentic_workflow/config.json
```

Run only one system while iterating:

```sh
python3 -m agentic_workflow.cli run --config agentic_workflow/config.json --only c
```

Each run creates a new directory under `runs/evaluation/generation/agentic_workflow/` and never overwrites an existing run.

## Evaluate

```sh
python3 -m agentic_workflow.cli evaluate --run-dir runs/evaluation/generation/agentic_workflow/<run_id>
```

Evaluation performs:

- fixed-seed topic-stratified sampling of up to 100 rows per corpus;
- blinded LLM-as-a-Judge scoring with the existing four-dimension rubric;
- full-corpus Python statistics using `evaluation.eval_code.corpus`;
- pair/Chinese duplicate rates and near-duplicate Cantonese rates;
- full-corpus topic classification, match rate, coverage, entropy, and dominant-topic share.

## Outputs

```text
<run_id>/
├── config.json
├── manifest.json
├── corpus_a.csv / corpus_b.csv / corpus_c.csv   # accepted pairs only
├── prompts/                       # exact prompts used
├── architectures/v1.md
├── analysis/                      # experiment, weakness, comparison, and error templates
├── raw/corpus_a.csv / corpus_b.csv / corpus_c.csv   # all generated/translated rows
├── traces/run.jsonl               # stage inputs, outputs, usage, latency
└── evaluations/
    ├── a_samples.csv / b_samples.csv / c_samples.csv
    ├── a_judge_scores.jsonl / ...
    ├── a_python_metrics.json / ...
    ├── a_topic_predictions.jsonl / ...
    └── summary.json
```

No merged corpus file is created. `summary.json` only contains aggregate evaluation results.

## Minimal loop settings

- `max_revisions`: maximum revision rounds after the initial validation.
- `validation_threshold`: minimum accepted score for each of the four dimensions.
- `near_duplicate_threshold`: `difflib.SequenceMatcher` ratio used by the agent's rule check and Python evaluation.
- `evaluation.sample_size`: Judge sample size per corpus.

The first implementation intentionally uses batch calls per topic to keep the workflow simple and reduce overhead.

Agent duplicate checks are per topic; Python evaluation reports duplicates across the full corpus. Near-duplicate comparison is O(n²) and intended for small to medium corpora.
