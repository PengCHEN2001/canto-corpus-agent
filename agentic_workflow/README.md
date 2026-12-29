# Separate Cantonese generation and translation

The main `run` command prepares seeds, plans scenarios dynamically, generates
Cantonese only, and then translates all accepted sources through the existing
translation workflow. Cantonese generation uses rule-based checks only: no
internal LLM checks authenticity or topic relevance or revises the Cantonese.
See the [Separate architecture](architectures/separate.md). Joint generation is
suspended; `workflow_joint.py`, `config_joint.py`, the legacy example, and the
[v2 architecture](architectures/v2.md) are kept for prior experiments.

## Run

Use a Python 3.10+ environment and an OpenAI-compatible endpoint. Set the model
and URL in your config. If the endpoint needs authentication, put the key in
an environment variable and set `model.api_key_env` to its **name**; do not put
credentials in `base_url`. `model.base_url_env` is also supported.

```sh
cp agentic_workflow/config.example.json agentic_workflow/config.json
uv run python -m agentic_workflow.cli run --config agentic_workflow/config.json
```

The example requests **30 seeds** and **200 final pairs**, with 100 for 旅游,
60 for 购物, and 40 for 求职. With `seed_corpus: null`, all topics go to seed
fabrication in one call. Dynamic mode needs the existing
[seed fabrication dependencies and prebuilt embeddings](../seed_fabrication/README.md);
the run never rebuilds them. The optional [local dictionary](../dictionary/README.md)
is used during translation revision when the reviewer requests terms.

For frozen mode, set `seed_corpus` in a copy of the config to an existing CSV,
for example `evaluation/inputs/generation/seed_corpus.csv`, then run:

```sh
uv run python -m agentic_workflow.cli run --config agentic_workflow/config.frozen.json \
  --topics '购物' --target-pairs 10
```

With `topic_targets`, `--topics` selects or reorders configured topics and carries
their counts with them. Use `--target-pairs` to apply one count to every selected
topic, including topics added through `--topics`. The legacy `topics` and
`target_pairs` config fields still support one shared count. Use one format per
config file. Run snapshots record the resolved `topic_targets`.

In frozen mode, omit both topic fields and `--topics` to infer labels from the
CSV in file order. The selected rows, IDs, and provenance are snapshotted
without retrieval or resampling. Relative seed paths are relative to the
repository root.

| Config | Meaning |
| --- | --- |
| `topic_targets` | Ordered list of unique topic labels with a positive integer `target_pairs` for each. |
| `topics`, `target_pairs` | Legacy topic list and shared per-topic pair count, which defaults to 50. |
| `seeds_per_topic`, `seed_corpus` | Dynamic seed quota per topic (default 10) and optional frozen CSV with `id,yue,target_topic`. |
| `retrieval` | Seed random seed (42) and topic/sentence score cutoffs (0.55/0.40); `null` disables the respective cutoff if requested explicitly. |
| `generation` | Batch size, near-duplicate threshold, and scenario/topic top-up budgets (default 2 each; allowed 0–2). |
| `translation` | Existing `TranslationSettings`: batch sizes, review token budget, retry and revision settings (CLI main workflow caps singleton retries at 2). |
| `model` | Shared model name, endpoint, timeout, token budget, temperatures, and environment variable names for endpoint/authentication. |

A topic with some seeds proceeds with a warning; a topic with no seeds or no
valid plan is skipped or failed and remains in the requested total. If no topic
has a seed, no LLM call is made. Translation only starts after generation has
finished. Nonempty translations with unresolved review issues are exported;
there is no quality-based selection in the final CSV and no cross-stage top-up.

```python
import json
from pathlib import Path
from agentic_workflow.workflow import run_agent

config = json.loads(Path("agentic_workflow/config.json").read_text(encoding="utf-8"))
summary = run_agent(config)  # Optional output_dir and injectable client.
```

## Local web interface

From the project root, use the existing Python environment.

```sh
.venv/bin/python -m agentic_workflow.web
```

Open [http://127.0.0.1:8765](http://127.0.0.1:8765). Generation accepts multiple
topics and a target pair count for each. Translation accepts a UTF-8 CSV with a
`yue` column and optional `id`, or a JSON array of sentences or `id,yue` objects.
The interface defaults to English. Choose Simplified Chinese or Traditional
Chinese (Hong Kong) in the header to save that preference in your browser.
Track each job in the progress panel and download its CSV when it finishes.
Translation exports source text, the selected translation, and each row's
translation and review status.

The server loads `agentic_workflow/config.json` when present. If the file is absent
or its endpoint still has the example placeholder, Web UI uses `LLM_MODEL`,
`LLM_BASE_URL`, and `LLM_API_KEY` from the environment or the project `.env`.
Translation shares this model and uses the configured translation settings.
Pass `--generation-config PATH` or `--translation-config PATH` to select specific
settings. For dynamic topics, run `COMET=0 RETRIEVAL=1 bash setup.sh` to prepare
the retrieval dependencies, corpora, and embeddings. Set `EMBEDDING_DEVICE` to
select a device during setup and retrieval. A frozen seed CSV allows generation
from its topic labels using the existing seed snapshot.

Jobs run one at a time. Progress is available while the server is running,
and artifacts stay under `runs/web/` after shutdown. `--output-dir` sets a
different artifact directory and `--port` selects another local port.
If the Web UI is already running on port 8765, open its existing URL.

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

## Main run artifacts and evaluation

The default directory is `runs/evaluation/generation/agentic_workflow/<run_id>/`.
An explicit `--output-dir` must be new. Completed stages are kept if a later
stage fails. Translation artifacts exist only if translation starts.

```text
<run_id>/
├── config.json, records.jsonl
├── seeds/{seed_corpus.csv,metadata.json}
├── scenario_plans.json
├── generated_yue.csv, generation_summary.json
├── translation/  # Drafts, reviews, revisions, final predictions/status, traces
├── agent.csv
├── failed_pairs.csv
└── summary.json
```

`agent.csv` contains exactly `pair_id,topic,yue,cmn`, with nonempty pairs in
source order aligned by ID. `failed_pairs.csv` lists sources without usable
translations and their statuses and failure reasons. `summary.json` reports
per-topic seed coverage and deficits, the requested total (including skipped
topics), exported counts, and relative artifact paths. `completed` means the
quantity target was met, `partial` means some but not all pairs were delivered,
and `failed` means no pairs were exported. The CLI exits nonzero for a failed
run after saving its diagnostics; a partial run is usable.

The existing [evaluation tools](../evaluation/README.md#scoring-commands) are
run separately. For example:

```sh
uv run python -m evaluation.eval_code.corpus \
  --input <run_dir>/agent.csv --seeds <run_dir>/seeds/seed_corpus.csv
uv run python -m evaluation.eval_code.judge \
  --input <run_dir>/agent.csv --output <run_dir>/judge.jsonl --model YOUR_JUDGE_MODEL
```

Generation checks for duplicates within each topic. Near-duplicate comparison
is quadratic and intended for small to medium corpora. Neither completeness
nor an internal translation recheck guarantees linguistic quality.
