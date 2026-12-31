# CantoCorpus Agent: Cantonese Parallel Corpus Construction and Data Augmentation

**Agentic ML for Low-Resource Languages**

A course project for *AI Agents*, M2 Computational Linguistics, Université Paris Cité.

## Overview

CantoCorpus Agent is an agentic corpus-building project for low-resource languages, focused on Colloquial Cantonese and Mandarin. Starting from a small seed corpus, it automates topic planning, Cantonese generation, Chinese translation, quality review, and parallel-pair export to support downstream tasks such as machine translation, retrieval, and language-model training.



## Project Structure and Pipeline

The end-to-end pipeline is shown below:

```text
Raw Cantonese corpora / frozen seed corpus
            │
            ▼
seed_fabrication/
Corpus export → Cleaning → Deduplication and splitting → Embedding
→ Topic matching / sentence retrieval → Seed corpus
            │
            │ seed_corpus.csv (frozen mode can reuse existing seeds)
            ▼
agentic_workflow/  ◀── CLI or local Web UI
Scenario planning → Cantonese generation → Rule-based validation
→ Chinese translation → Review and revision → Completeness check
            │
            │ agent.csv (pair_id, topic, yue, cmn)
            ▼
evaluation/
BLEU / chrF / COMET + corpus diversity statistics + LLM Judge
            │
            ▼
runs/
Persist seeds, plans, generated text, translations, review traces, and evaluation results

dictionary/ ──on-demand term lookup during review──▶ agentic_workflow/translation/
```

Main directories and files:

```text
.
├── agentic_workflow/              # Main agent workflow, CLI, and local Web UI
│   ├── cli.py                     # run / prepare-translation / translate / review / revise
│   ├── web.py                     # Local Web UI server and job API
│   ├── web_ui/                    # Browser interface assets and messages
│   ├── workflow.py                # Main pipeline orchestration and final pair export
│   ├── planning.py                # Scenario and subtopic planning
│   ├── generation.py              # Batch Cantonese generation and rule-based filtering
│   ├── config.py                  # Main workflow configuration parsing and validation
│   ├── llm.py                     # OpenAI-compatible client and .env loading
│   ├── common.py                  # Run-directory and CSV/JSONL utilities
│   ├── schemas.py                 # Data validation, structured output, and trace writing
│   ├── translation/               # Translation, review, revision, and completeness checks
│   ├── prompts/                   # Agent prompts
│   ├── architectures/             # Workflow design notes
│   └── record_templates/          # Experiment record templates
├── seed_fabrication/              # Corpus preparation, embedding, retrieval, and seed construction
│   └── prepare_retrieval.py       # Automated corpus/index preparation for dynamic seeds
├── dictionary/                    # Local Cantonese dictionary, builder, and lookup tool
├── evaluation/                    # Fixed inputs, baselines, scoring scripts, and analyses
│   ├── inputs/                    # Shared translation and generation inputs
│   └── eval_code/                 # Metrics, LLM Judge, and baseline runners
├── runs/                          # Intermediate artifacts and final results for each run
├── tests/                         # Unit and regression tests
├── setup.sh                       # First-time environment, dictionary, and retrieval setup
├── run_experiments.sh             # Run the formal baseline and agent experiments
├── eval_experiments.sh            # Score saved experiment outputs
├── .env.example                   # Model-service environment variable template
└── README.md

```

## Module Overview

| Module | Purpose |
| --- | --- |
| `agentic_workflow/cli.py` | Provides a unified CLI for the full corpus-generation pipeline and for translation preparation, translation, review, and revision as separate commands. |
| `agentic_workflow/web.py`, `web_ui/` | Serve a local browser interface for generation and translation jobs, with per-topic targets, progress tracking, status reporting, and CSV downloads. |
| `agentic_workflow/workflow.py` | Orchestrates seed preparation, scenario planning, Cantonese generation, translation review, and completeness checks; aggregates statistics and exports `agent.csv`, failed pairs, and the run summary. |
| `agentic_workflow/planning.py` | Asks the LLM to plan scenarios and subtopics for each topic, validates planned counts, and performs bounded retries. |
| `agentic_workflow/generation.py` | Generates Cantonese sentences in batches by scenario and applies rule-based checks for format, empty values, seed copying, duplicates, near-duplicates, and quota limits. It does not use an internal LLM to judge Cantonese authenticity or topic relevance. |
| `agentic_workflow/translation/input.py` | Reads CSV/JSON files or individual sentences, validates them, and produces standardized `id,yue` translation inputs. |
| `agentic_workflow/translation/workflow.py` | Performs first-draft translation, splits failed batches, retries individual sentences, and saves drafts and translation statuses. |
| `agentic_workflow/translation/review.py` | Reviews translations for meaning errors, omitted or added information, and Chinese expression issues; provides revision suggestions and terms to look up. |
| `agentic_workflow/translation/revision.py` | Looks up requested terms in the local dictionary, generates revised translations from review feedback, re-reviews candidates, and selects the best available result. |
| `agentic_workflow/translation/completion.py` | Checks ID coverage, empty values, and duplicates; attempts bounded repair of missing translations; and writes final `predictions.csv` and status files. |
| `agentic_workflow/config.py`, `common.py`, `schemas.py` | Parse and validate configuration, manage run directories and CSV/JSON/JSONL I/O, define data structures, and record end-to-end execution traces. |
| `agentic_workflow/llm.py` | Wraps OpenAI-compatible Chat Completions requests, authentication, timeouts, JSON parsing, and `.env` loading. |
| `seed_fabrication/export_corpus.py`, `text_utils.py` | Clean raw corpora with Unicode normalization, length filtering, deduplication, and train/evaluation splitting. |
| `seed_fabrication/prepare_retrieval.py` | Automates corpus export and creates or refreshes the topic and sentence embeddings required by dynamic seed retrieval. |
| `seed_fabrication/embedding_sentences.py`, `embedding_topics.py` | Generate embeddings for corpus sentences and topic names to support semantic retrieval. |
| `seed_fabrication/retrieval.py`, `fabric_seed_corpus.py` | Match topics, retrieve similar Cantonese sentences, exclude evaluation data, and build seed corpora according to per-topic quotas. |
| `dictionary/` | Builds and loads a local Cantonese dictionary for term, definition, and example lookup during translation revision; lookup failures do not block the main workflow. |
| `evaluation/eval_code/` | Provides direct API/local-model baselines and evaluation tools for BLEU, chrF, COMET, corpus repetition and diversity, and LLM Judge scoring. |
| `evaluation/inputs/` | Stores fixed translation inputs, references, generation seeds, and prompts for reproducible experiments. |
| `setup.sh` | Creates or reuses the Python environments, installs dependencies, builds the dictionary, and optionally prepares dynamic retrieval and COMET. |
| `run_experiments.sh`, `eval_experiments.sh` | Run the formal baseline/agent experiment matrix and score the saved outputs without repeating generation or translation. |
| `runs/` | Stores configuration, prompts, model responses, token usage, latency, intermediate artifacts, and final results by run. |
| `tests/` | Covers corpus processing, retrieval, configuration, generation, translation, review, dictionary, Web UI, and evaluation scripts with unit and regression tests. |


## How to Run

### 1. Prepare the Environment

Python 3.14 and [uv](https://docs.astral.sh/uv/) are recommended. Ensure that the machine can access an OpenAI-compatible model service, either a cloud API or a local server. If `uv` is not installed, follow the [official installation guide](https://docs.astral.sh/uv/getting-started/installation/) and confirm that `uv --version` works.

```bash
git clone <repository-url>
cd canto-corpus-agent
```

### 2. Run the First-Time Setup

From the repository root:

```bash
bash setup.sh
```

The setup script:

- creates `.env` from `.env.example` if it does not already exist, without overwriting existing credentials;
- creates or reuses `.venv` and installs the evaluation and dictionary dependencies;
- builds the local Cantonese dictionary if processed data is missing;
- creates a separate `.venv-comet` environment for optional COMET scoring.

To skip COMET setup, run `COMET=0 bash setup.sh`. Frozen experiment inputs are already versioned, so dynamic retrieval preparation is not required for a first run.

### 3. Configure the Model Service

Edit `.env` in the repository root and provide the model name, service URL, and API key:

```dotenv
LLM_MODEL=gpt-4.1-mini
LLM_BASE_URL=https://your-api-host/v1
LLM_API_KEY=your-api-key
```

The Web UI reads these variables when `agentic_workflow/config.json` is absent or still contains the example placeholder endpoint. For CLI use, copy the workflow configuration template:

```bash
cp agentic_workflow/config.example.json agentic_workflow/config.json
```

Then edit its `model` section so that the CLI reads the same environment variables:

```json
{
  "model": {
    "model": "gpt-4.1-mini",
    "base_url_env": "LLM_BASE_URL",
    "api_key_env": "LLM_API_KEY",
    "temperature": 0,
    "max_tokens": 3000,
    "timeout": 600
  }
}
```

Replace the template's `"base_url": "TODO: replace with your base url"` with `"base_url_env": "LLM_BASE_URL"`; otherwise, the CLI will keep using the placeholder URL. Set `model.model` to the same value as `LLM_MODEL` in `.env`. For a local service that does not require authentication, leave `LLM_API_KEY` empty.

### 4. Start the Local Web UI

Using the environment created by `setup.sh`:

```bash
.venv/bin/python -m agentic_workflow.web
```

Open [http://127.0.0.1:8765](http://127.0.0.1:8765). The interface supports:

- generation from multiple topics with a target pair count for each topic;
- translation from a UTF-8 CSV with a `yue` column and optional `id`, or a JSON array of sentences or `id,yue` objects;
- live job progress and per-row translation/review status;
- CSV downloads when jobs finish;
- English, Simplified Chinese, and Traditional Chinese (Hong Kong) interface language.

Jobs run one at a time. Artifacts remain under `runs/web/` after shutdown. Use `--port` to select another local port, or `--output-dir` to change the artifact directory.

### 5. Choose a Seed Mode

**Frozen seed mode (recommended for the first run):** reuse the 30 seed sentences already included in the repository. No corpus download or vector-index build is required. Set `seed_corpus` in `agentic_workflow/config.json` to:

```json
{
  "seed_corpus": "evaluation/inputs/generation/seed_corpus.csv"
}
```

Relative paths are resolved from the repository root. The bundled file contains topic labels such as `购物` (shopping), `出行` (travel), and `就餐` (dining). In frozen mode, omit both topic fields and `--topics` to infer labels from the CSV in file order, or select topics explicitly with `--topics`.

**Dynamic seed mode:** keep `seed_corpus` as `null`. The workflow will retrieve and construct a seed corpus for the requested topics at runtime. Prepare the required corpora and embeddings first:

```bash
COMET=0 RETRIEVAL=1 bash setup.sh
```

The embedding device is selected automatically by default. Set `EMBEDDING_DEVICE=cpu`, `EMBEDDING_DEVICE=cuda`, or `EMBEDDING_DEVICE=mps` to choose a device; export it in the same shell used to start the Web UI or run retrieval.

### 6. Run the Main Workflow from the CLI

From the repository root, run the following command to use frozen seeds and target 10 Cantonese–Chinese pairs for the shopping (`购物`) topic:

```bash
.venv/bin/python -m agentic_workflow.cli run \
  --config agentic_workflow/config.json \
  --topics 购物 \
  --target-pairs 10
```

The current configuration format uses `topic_targets` to assign a different pair count to each topic:

```json
{
  "topic_targets": [
    {"topic": "旅游", "target_pairs": 100},
    {"topic": "购物", "target_pairs": 60},
    {"topic": "求职", "target_pairs": 40}
  ],
  "seeds_per_topic": 10,
  "seed_corpus": null
}
```

`--target-pairs` applies one count to every selected topic. In dynamic seed mode, `--seeds-per-topic` sets the number of seeds for each topic. The legacy `topics` plus shared `target_pairs` format is still supported, but use only one topic format per configuration file.

Each run creates a new result directory, by default at:

```text
runs/evaluation/generation/agentic_workflow/<run_id>/
```

Key output files:

| File | Contents |
| --- | --- |
| `agent.csv` | Final exported parallel pairs with the columns `pair_id,topic,yue,cmn`. |
| `failed_pairs.csv` | Cantonese source sentences that could not form usable pairs, together with their failure statuses. |
| `summary.json` | Requested counts, generated/exported counts, deficits, per-topic statuses, and artifact paths. |
| `seeds/seed_corpus.csv` | Snapshot of the seed sentences actually used by the run. |
| `scenario_plans.json` | Scenario plans generated by the LLM. |
| `generated_yue.csv` | Cantonese sentences that passed rule-based validation. |
| `translation/` | Translation drafts, review results, revision history, final translations, and completeness statuses. |
| `records.jsonl` | Configuration, prompts, model/tool calls, token usage, latency, and stage summaries. |

### 7. Run the Formal Experiments

After configuring `.env`, run the baseline and agent experiment matrix:

```bash
bash run_experiments.sh
```

By default, this runs four stages: two direct baselines and two agent conditions. To run only selected stages or choose a new run directory:

```bash
bash run_experiments.sh runs/evaluation/formal_my_run baseline_a agent_b
```

Score the saved outputs after the run finishes:

```bash
bash eval_experiments.sh runs/evaluation/formal_my_run
```

Use `COMET=0` or `JUDGE=0` with the evaluation script to skip the corresponding evaluator.

### 8. Run Translation or Evaluation Separately

If Cantonese input is already available, prepare a CSV with `id,yue` columns (if only `yue` is provided, IDs are assigned automatically), then run:

```bash
# Prepare standardized input without calling the model
.venv/bin/python -m agentic_workflow.cli prepare-translation --input your_cantonese.csv

# Translate, review, revise, and check completeness
.venv/bin/python -m agentic_workflow.cli translate --input your_cantonese.csv --revise
```

To measure repetition and diversity in pairs produced by the main workflow:

```bash
.venv/bin/python -m evaluation.eval_code.corpus \
  --input runs/evaluation/generation/agentic_workflow/<run_id>/agent.csv \
  --seeds runs/evaluation/generation/agentic_workflow/<run_id>/seeds/seed_corpus.csv
```

For more translation options, output-file details, and scoring commands, see the [agent workflow guide](agentic_workflow/README.md), [seed corpus guide](seed_fabrication/README.md), [dictionary guide](dictionary/README.md), and [evaluation guide](evaluation/README.md).
