
## Workflow

1. Load the frozen seed sentences for the topic.
2. Reuse the exact Baseline generation prompt, which requests 50 joint Cantonese–Chinese pairs.
3. Check required fields, seed copies, exact duplicates, and near duplicates.
4. Validate four quality scores plus critical_errors, source_issues, and translation_issues.
5. Revise only failed pairs:
   - source issues may revise both yue and cmn;
   - translation-only issues preserve yue and revise cmn only.
6. Revalidate only revised pairs against seeds and accepted sentences.
7. Export accepted pairs to corpus_c.csv.

## Requirements

Python 3.9+ and an OpenAI-compatible chat endpoint. The package uses the standard library plus the repository's existing evaluation helpers. No Agent framework or new dependency is required.

The example configuration matches Baseline B: `mlx-community/Qwen3-8B-4bit`, temperature `0`, `max_tokens=9000`, and the local MLX endpoint on port `18080`. The local server should use the same thinking-disabled setup as the Baseline.

## Run

```sh
cp agentic_workflow/config.example.json agentic_workflow/config.json
python3 -m agentic_workflow.cli run --config agentic_workflow/config.json
```

Each run creates a new directory under `runs/evaluation/generation/agentic_workflow/` and never overwrites an existing run.

## Outputs

```text
<run_id>/
├── corpus_c.csv
└── records.jsonl
```

- `corpus_c.csv`: accepted pairs only.
- `records.jsonl`: append-only typed records for configuration, prompts, architecture, experiments, traces, iteration/error analysis, and artefact metadata.

No raw corpus file, A/B corpus file, or merged corpus file is created. Initial generations and revisions remain available in the generation/revision trace records.

## External evaluation

Evaluation remains in the existing `evaluation/eval_code/` tools. This package does not run Judge or Python evaluation. Corpus C is the final accepted output; filtering and revision are part of the Agent system and are not removed from the comparison.

## Minimal settings

- `max_revisions`: maximum revision rounds after initial validation.
- `validation_threshold`: minimum accepted score for each of the four dimensions.
- `near_duplicate_threshold`: `difflib.SequenceMatcher` ratio used by the duplicate check.

Agent duplicate checks are per topic. Near-duplicate comparison is O(n²) and intended for small to medium corpora.

The Baseline generation prompt fixes the request at 50 pairs per topic.
