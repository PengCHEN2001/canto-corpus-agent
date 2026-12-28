
## Workflow

For each topic:

1. Load the frozen seed sentences for the topic.
2. Reuse the exact Baseline generation prompt and append an optional scenario × sentence-type plan for one joint Cantonese–Chinese generation call.
3. Check required fields, seed copies, exact duplicates, and near duplicates.
4. Validate four quality scores plus critical_errors, source_issues, and translation_issues.
5. Revise only failed pairs:
   - source issues may revise both yue and cmn;
   - translation-only issues preserve yue and revise cmn only.
6. Revalidate only revised pairs against seeds and accepted sentences.
7. Export accepted pairs to agent.csv.

## Requirements

Python 3.9+ and an OpenAI-compatible chat endpoint. The package uses the standard library plus the repository's existing evaluation helpers. No Agent framework or new dependency is required.

The example configuration matches Baseline B: `mlx-community/Qwen3-8B-4bit`, temperature `0`, `max_tokens=9000`, and the local MLX endpoint on port `18080`. The local server should use the same thinking-disabled setup as the Baseline.

## Run

```sh
cp agentic_workflow/config.example.json agentic_workflow/config.json
python3 -m agentic_workflow.cli run --config agentic_workflow/config.json
```

Each run creates a new directory under `runs/evaluation/generation/agentic_workflow/` and never overwrites an existing run.

For model-planned generation, set `auto_plan_scenarios` to `true` in the
generation config. Set `target_pairs` per topic (default 50) and
`generation_batch_size` (default 10). The model proposes scenarios and quotas
from each topic and its target count. Python checks the quotas, splits each scenario into
batches, and checks new pairs against earlier accepted pairs for duplicates.
This mode uses the model's plan in place of the configured static plan.
The run records quotas, raw responses, retries, and accepted counts in
`records.jsonl`, and includes a `subtopic` column in `agent.csv`.
When a scenario has too few accepted pairs, the workflow requests the deficit
again, for at most `max_topup_rounds` (default 2). Failed batches and rejected
pairs may still leave the final export below the requested target. The output
trace records the actual count for each scenario.

## Translation input preparation

Pure translation code is in `translation/`, with its own `input.py`, `workflow.py`, `review.py`, `revision.py`, `prompts/`, `cli.py`, and `config.example.json`. It shares the existing model client and logging helpers. It accepts any number of Cantonese sentences without topics or reference translations. Input preparation, first-draft translation, internal review, and revision with comparison review are implemented.

Prepare a CSV containing `id,yue` (or just `yue` to assign IDs automatically):

```sh
python3 -m agentic_workflow.cli prepare-translation --input your_cantonese.csv
```

Alternatively, supply individual sentences:

```sh
python3 -m agentic_workflow.cli prepare-translation --sentence '聽日幾號啊？' --sentence '唔該你等我一陣。'
```

`--input` also accepts a JSON list of strings or objects such as `[{"id":"a","yue":"你好"}]`. Additional object/CSV fields are excluded from the prepared input. Supplied IDs must be unique nonempty strings without surrounding whitespace. Missing IDs are assigned automatically. Empty sentences and malformed records are errors; repeated sentences are retained. Cantonese text and input order are preserved.

The command saves `inputs.csv` with only `id,yue` and an `input_preparation` record in `records.jsonl`, under a new `runs/evaluation/translation/agentic_workflow/<run_id>/` directory. Use `--output-dir` to choose another new directory. This step makes no model calls and performs no evaluation.

The fixed `evaluation/inputs/translation_200/inputs.csv` can be supplied through the same command for later experiments; the application is not restricted to that dataset.

## First-draft translation

Start the existing local MLX Qwen service on port `18080`, with thinking disabled, then run:

```sh
python3 -m agentic_workflow.cli translate --input your_cantonese.csv
```

The command accepts the same CSV, JSON, or repeated `--sentence` inputs as preparation. To use previously prepared input, supply its `inputs.csv`. It always creates a new run directory. Translation settings are independent of the generation configuration:

```sh
python3 -m agentic_workflow.cli translate --input your_cantonese.csv --config agentic_workflow/translation/config.example.json --batch-size 10
```

The initial prompt is imported directly from `evaluation/eval_code/translate_local.py`. Defaults are the local MLX Qwen3-8B-4bit endpoint, temperature 0, batches of 10, and a 3000-token output limit per call. JSON shape, unique IDs, exact ID coverage, and nonempty predictions are checked. Failed batches are halved recursively; failed single sentences receive one additional attempt by default. Successful batches are retained.

Each translation run saves:

```text
<run_id>/
├── inputs.csv                 # id,yue; original text and order
├── draft_predictions.csv      # id,prediction; initial translations only
├── translation_status.csv     # id,status,error; pending, translated, or failed
└── records.jsonl              # preparation, config, prompt, every call, summary
```

Snapshots are updated after successful or terminally failed batches. Failed IDs have empty predictions and explicit failure status. An interrupted run may still contain pending IDs; the summary is written only after processing all batches. If initial translation leaves failed IDs, the final completeness stage gives only the missing/blank sentences a bounded single-sentence repair attempt. Initial drafts and failure traces are retained. All responses returned by the shared model client, including invalid JSON or ID mismatches, are recorded with token usage and latency. Transport/client errors are also recorded. Existing drafts are never silently overwritten on rerun.

These are first drafts. No external evaluation runs automatically.

## Internal translation review

To review saved drafts without translating them again:

```sh
python3 -m agentic_workflow.cli review-translation --run-dir runs/evaluation/translation/agentic_workflow/<run_id>
```

To translate and then review in a new run:

```sh
python3 -m agentic_workflow.cli translate --input your_cantonese.csv --review
```

Both commands accept the translation `--config`. Review defaults to batches of 10 and a 6000-token output limit, configured by `review_batch_size` and `review_max_tokens`. The internal reviewer uses the configured local model at temperature 0 by default. It receives only each original ID, Cantonese sentence, and draft translation. The prompt is in `translation/prompts/review_v1.md`.

For each sentence, the reviewer returns `errors`, using only three categories:

- `意思错误`: incorrect meaning, including mistranslated Cantonese expressions, time, quantities, negation, or questions.
- `信息遗漏或添加`: omitted or unsupported information.
- `中文表达问题`: Chinese grammar or naturalness problems.

Every error requires a specific `suggestion`. Optional `lookup_terms` contains Cantonese terms or expressions to query, usually for meaning errors. Missing terms default to `[]`. There are no severity labels, scores, or required source/target spans. An empty `errors` list means no error was detected; it is not proof of correctness.

```json
{"reviews":[{"id":"T000001","errors":[{"category":"意思错误","suggestion":"核实该粤语表达后修正译文。","lookup_terms":["放飞机"]}]}]}
```

The parser also accepts the same review items as a top-level JSON array. Missing/extra IDs, invalid categories, empty suggestions, and malformed lookup lists trigger bounded retries. Review processing produces `review_results.jsonl` and a readable `review.csv`; the saved internal list is named `issues`. Each sentence is marked `needs_revision` if any error is reported, `no_issue_detected` if none is reported, or `review_failed`/`not_translated` for processing failures. Full prompts, responses, usage, latency, and summaries are logged in `records.jsonl`. Draft translations are preserved. Review processing completion does not mean every sentence passed review.

## Translation revision and dictionary interface

Run all translation stages in a new directory:

```sh
python3 -m agentic_workflow.cli translate --input your_cantonese.csv --revise
```

Or revise drafts that have completed review using the current three-category schema:

```sh
python3 -m agentic_workflow.cli revise-translation --run-dir runs/evaluation/translation/agentic_workflow/<run_id>
```

Any reported error triggers revision. Before each revision batch, nonempty `lookup_terms` trigger dictionary calls. The revision model receives the source, current translation, all suggestions, and `dictionary_results`. After each revision, the same three-category reviewer checks the candidate against the Cantonese source, with the original translation for comparison. An empty error list selects the candidate. Otherwise the latest candidate and feedback can receive another revision, up to `max_revisions` (default 2; allowed range 0–2). Even an unchanged response is rechecked and may receive a second attempt. Remaining errors after the final check are marked `unresolved`; only candidates with no detected errors replace the selected original draft. This is a model judgment, not a guarantee of accuracy.

The revision stage uses the built-in [`dictionary.tools.lookup_terms`](../dictionary/README.md) handler. Install `dictionary/requirements.txt` and build the dictionary once if the processed data is not already present. Remove any old `dictionary_lookup: "module:function"` setting; no adapter configuration is needed. Programmatic callers may inject a callable with the same `lookup_terms(terms=[...])` response contract via `run_translation_revision(..., dictionary_lookup=lookup)`.

Each distinct term requested by the reviewer is queried once per sentence per round, in batches of at most 10. Empty lists make no tool calls. The workflow dispatches these requests locally, rather than starting an additional model tool-call loop. The tool declaration and lookup outcomes are logged in `records.jsonl`. The revision model receives `found`, `not_found`, `unavailable` (missing dictionary data or dependencies), or `failed` in `dictionary_results`. Missing data and lookup failures do not block revision; no definitions are invented.

Additional outputs:

- `selected_predictions.csv`: selected `id,prediction` rows in original input order; unresolved sentences retain their initial draft and unavailable drafts remain empty.
- `revision_status.csv`: original/selected translations, last candidate, round count, status, original issues, latest candidate issues, and technical errors. `candidate_issues=null` means there is no valid recheck for that candidate.
- `revision_history.jsonl`: candidates, recheck errors, selection decisions, and failures for each attempt.
- `records.jsonl`: settings, exact prompts, model/tool call records, and summaries.

Old nine-category pilot runs are preserved as evidence; their review files do not use the current schema. Use a new run directory for the simplified reviewer. Final evaluation remains a separate operation using `evaluation/eval_code/`.

## Final translation completeness check

`translate` and `revise-translation` finish with a Python completeness check. It
compares the output against every original input ID, rejects duplicate or
unexpected IDs, and detects missing rows, empty strings, and whitespace-only
translations. This checks availability, not translation quality.

If all translations are present, this stage makes no model calls. Otherwise,
only missing/blank IDs enter `completion_repair/`, in batches of one with at
most two translation attempts per sentence (the configured single-sentence
retry count is capped at one extra attempt). Successful sentences follow the
same requested review/revision stages as the main run. The repair subrun keeps
its own inputs, prompts, model/tool responses, usage, timing, and summaries;
the main `records.jsonl` links to it. Original drafts and review files stay
intact. A sentence still unavailable after repair remains empty with an explicit
failure status. No sentence is silently dropped.

Final outputs:

- `predictions.csv`: final `id,prediction`, including repaired sentences, in original input order. Use this file with the existing translation evaluators.
- `final_status.csv`: each ID's completeness status (`complete`, `recovered`, or `failed`) and its separate language-review status.
- `records.jsonl`: completeness checks, the optional repair-subrun location, and the final completeness summary.

Remaining empty predictions or failed reviews cause a nonzero command exit
after saving outputs. Linguistic issues marked `unresolved` are retained in the
review status; a nonempty output is not automatically a correct translation.
Final output files are not overwritten on rerun. Prepare a new run directory
for another experiment.

## Outputs

```text
<run_id>/
├── agent.csv
└── records.jsonl
```

- `agent.csv`: accepted pairs only.
- `records.jsonl`: append-only typed records for configuration, prompts, architecture, experiments, traces, iteration/error analysis, and artefact metadata.

No raw corpus file, A/B corpus file, or merged corpus file is created. Initial generations and revisions remain available in the generation/revision trace records.

## External evaluation

Evaluation remains in the existing `evaluation/eval_code/` tools. This package does not run Judge or Python evaluation. Corpus C is the final accepted output; filtering and revision are part of the Agent system and are not removed from the comparison.

## Minimal settings

- `max_revisions`: maximum revision rounds after initial validation.
- `validation_threshold`: minimum accepted score for each of the four dimensions.
- `near_duplicate_threshold`: `difflib.SequenceMatcher` ratio used by the duplicate check.
- `scenario_plans`: optional per-topic scenario counts and sentence types; counts must sum to 50.

Agent duplicate checks are per topic. Near-duplicate comparison is O(n²) and intended for small to medium corpora.
