# CantoCorpus Agent: Cantonese Parallel Corpus Construction and Data Augmentation

**Agentic ML for Low-Resource Languages**

A course project for *AI Agents*, M2 Computational Linguistics, Université Paris Cité.

## Overview

CantoCorpus Agent builds parallel corpora of Written Colloquial Cantonese and simplified Standard Written Chinese. It can translate existing Cantonese sentences or expand a small seed corpus through topic planning, Cantonese generation, translation, and quality review. It exports sentence pairs for downstream tasks such as machine translation, retrieval, and language-model training.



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
| `agentic_workflow/translation/revision.py` | Looks up requested terms in the local dictionary, generates revised translations from review feedback, and re-reviews candidates. A candidate is accepted when the reviewer reports no remaining errors. Otherwise, the draft is retained after the revision limit. |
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

To inspect the saved experiments before running anything, see the [results and execution-record index](runs/README.md).

### 1. Prepare the Environment

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) first. The setup script uses Python 3.14 for the main environment and Python 3.10 for COMET. `uv` can download these Python versions if needed.

The commands below use Bash and Unix environment paths. Use a terminal on macOS or Linux, or WSL on Windows. The dynamic retrieval setup uses the Unix `fcntl` module and cannot run directly in native Windows Python.

```bash
git clone https://github.com/PengCHEN2001/canto-corpus-agent.git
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
- creates a separate `.venv-comet` environment and installs COMET. The COMET model is downloaded on the first evaluation run that uses it.

If you do not plan to use COMET scoring, run `COMET=0 bash setup.sh` to skip installing COMET. If you choose dynamic seed retrieval, follow Section 4 to prepare the corpora and retrieval indexes.

### 3. Configure the Model Service

Open the `.env` file created by `setup.sh` in the repository root. Set `LLM_MODEL` to the model name supplied by your provider and replace the example URL and API key with your own values. For a local service that does not require authentication, leave `LLM_API_KEY` empty.

```dotenv
LLM_MODEL=gpt-4.1-mini
LLM_BASE_URL=https://your-api-host/v1
LLM_API_KEY=your-api-key
```

Once `.env` is ready, continue to Section 4 to generate a corpus. If you only want to translate existing Cantonese in the Web UI, go directly to Section 5.

### 4. Prepare for Corpus Generation

The **Generate and translate** tab in the Web UI creates new Cantonese sentences and translates them into simplified Standard Written Chinese. The workflow uses existing Cantonese sentences as examples, called *seed sentences*. Before starting the Web UI, choose whether to retrieve seeds for your topic or use the ones bundled with the repository.

#### Option A — Dynamic Seed Retrieval

Use this mode to enter topics of your choice. The workflow searches Cantonese Life Scenarios and HKCanCor for relevant seed sentences. From the repository root, run this command once to prepare the corpora and retrieval indexes.

```bash
COMET=0 RETRIEVAL=1 bash setup.sh
```

`RETRIEVAL=1` enables the additional setup needed for dynamic seed retrieval. The script installs the retrieval dependencies, prepares Cantonese Life Scenarios and HKCanCor under `data/corpora/`, and downloads or loads the `Qwen3-Embedding-0.6B` model. It then builds embeddings for the Life Scenarios topic labels and HKCanCor sentences, allowing the workflow to find relevant seeds for your input topics.

`COMET=0` skips COMET installation during this setup run. COMET is used for translation evaluation and is optional for using the Web UI.

The first run requires internet access and may take some time to download data and compute embeddings. Later setup runs reuse the available corpora and up-to-date indexes.

The Web UI uses dynamic retrieval by default. On a fresh checkout, the `.env` settings from Section 3 are sufficient after the retrieval setup. If you already have a workflow configuration file, set `seed_corpus` to `null` to select this mode.

The workflow uses `Qwen3-Embedding-0.6B` to match Chinese or English topic keywords to Cantonese corpus data. Here are some keywords to try based on topics in Cantonese Life Scenarios.

- `shopping` or `购物`
- `travel` or `旅游`
- `dining` or `就餐`
- `job search` or `求职`
- `renting an apartment` or `租房`
- `asking for directions` or `问路`
- `visiting a doctor` or `看病`
- `banking` or `银行`
- `weather` or `天气`
- `sports` or `运动`

The number of seeds retrieved depends on how closely the keyword matches the available data. Some keywords may return few or no seeds.

The embedding device is selected automatically by default. To choose a device, export `EMBEDDING_DEVICE=cpu`, `EMBEDDING_DEVICE=cuda`, or `EMBEDDING_DEVICE=mps` in the shell used for setup and retrieval.

#### Option B — Frozen Seeds

Use the 30 Cantonese seed sentences bundled with the repository. This mode requires no corpus downloads or retrieval indexes.

If `agentic_workflow/config.json` does not exist, create it from the template by running this command from the repository root.

```bash
cp agentic_workflow/config.example.json agentic_workflow/config.json
```

Open `agentic_workflow/config.json` and find this line.

```json
"seed_corpus": null,
```

Replace it with the following line and save the file.

```json
"seed_corpus": "evaluation/inputs/generation/seed_corpus.csv",
```

This selects the seed CSV included in the repository. The path starts from the project folder containing this README.

For the Web UI, keep the other settings in the copied template, including the `model` section. The Web UI will use the model name, service URL, and API key you entered in `.env` in Section 3.

**The bundled seed file has exactly three topics. In the Web UI, enter one or more of these Chinese labels exactly as shown.**

- `购物` (shopping)
- `出行` (travel)
- `就餐` (dining)

Any other label, including an English translation such as `shopping`, will yield no seeds for that topic.

### 5. Start the Local Web UI

From the repository root, run the following command and open [http://127.0.0.1:8765](http://127.0.0.1:8765).

```bash
.venv/bin/python -m agentic_workflow.web
```

The Web UI has two tabs. **Generate and translate** creates Cantonese sentences for your chosen topics and translates them into simplified Standard Written Chinese. **Translate existing Cantonese** translates sentences from a file you upload. The language selector at the top offers English, Simplified Chinese, and Traditional Chinese (Hong Kong).

To try **Generate and translate**, enter `购物` as the topic and `10` as the target number of sentence pairs, then select **Generate and translate**. With dynamic retrieval, you can also try `shopping`. Use **Add topic** to add more topics with their own targets. The available topics depend on the seed mode you chose in Section 4.

To try **Translate existing Cantonese**, choose a file and select **Start translation**. You can upload [`evaluation/inputs/translation_200/inputs.csv`](evaluation/inputs/translation_200/inputs.csv) from the repository. It contains 200 sentences. For a quick test, save a copy with the header and a few rows. Your own file can be a UTF-8 CSV with a `yue` column and an optional `id` column, or a JSON array of sentences or objects containing `id` and `yue`.

The **Job progress** panel shows the status of the current task. When a result is available, select **Download CSV**. Translation exports include a translation and review status for each row.

Jobs run one at a time. Output files remain in `runs/web/` after shutdown. Use `--port` to change the local port or `--output-dir` to change where files are saved. Press **Control + C** in the terminal to stop the server.

### 6. Run Corpus Generation from the Command Line

Complete the model setup in Section 3 and choose a seed mode in Section 4. If you created `agentic_workflow/config.json` for frozen seeds, reuse it. If the file does not exist, copy the template from the repository root.

```bash
cp agentic_workflow/config.example.json agentic_workflow/config.json
```

Replace only the `model` section in `agentic_workflow/config.json` with the settings below. Set the inner `model` value to match `LLM_MODEL` in `.env`. The `base_url_env` and `api_key_env` fields tell the CLI where to read the service address and API key.

```json
"model": {
  "model": "gpt-4.1-mini",
  "base_url_env": "LLM_BASE_URL",
  "api_key_env": "LLM_API_KEY",
  "temperature": 0,
  "max_tokens": 3000,
  "timeout": 600
}
```

To try the command below, select **Frozen Seeds** in Section 4 and run it from the repository root. The Chinese label `购物` means “shopping”. Copy it exactly as shown to match the bundled seed file.

```bash
.venv/bin/python -m agentic_workflow.cli run \
  --config agentic_workflow/config.json \
  --topics 购物 \
  --target-pairs 10
```

`--topics 购物` selects the shopping topic from the bundled seed file. `--target-pairs 10` requests 10 Cantonese–Chinese pairs. For the other bundled topics, copy `出行` for travel or `就餐` for dining. With frozen seeds, the topic labels must match the Chinese labels in the seed file. If you pass several topics, `--target-pairs` applies the same target to each one.

To set a different count for each topic, replace the `topic_targets` list in `agentic_workflow/config.json` with entries such as these, then run the CLI without `--topics` or `--target-pairs`.

```json
"topic_targets": [
  {"topic": "购物", "target_pairs": 10},
  {"topic": "出行", "target_pairs": 20},
  {"topic": "就餐", "target_pairs": 15}
],
```

These entries request 10 shopping, 20 travel, and 15 dining pairs. When using the bundled seeds, update the template's default `topic_targets` to use these labels before running without `--topics`.

In dynamic mode, `--topics` supplies the keywords used to retrieve seed sentences. Use `--seeds-per-topic` to change how many seeds the workflow requests for each topic.

Each run saves its results and intermediate files under `runs/evaluation/generation/agentic_workflow/<run_id>/`. Start with `agent.csv` for the exported pairs and `summary.json` for the requested and exported counts.

Key output files are listed below.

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

This section explains how to run the GPT-4.1 mini baseline and Agent experiments and evaluate their outputs. Optional local Qwen3-8B instructions are in the [evaluation guide](evaluation/README.md#optional-local-qwen-baselines).

Experiment A translates the same 200 Cantonese sentences. Experiment B uses the same fixed seeds for three topics, with a target of 50 sentence pairs per topic. The topics are `购物` (shopping), `出行` (travel), and `就餐` (dining). The GPT experiment run and LLM Judge make API calls and may incur costs.

Before running, complete the setup in Section 2 and configure `LLM_BASE_URL` and `LLM_API_KEY` in `.env` as described in Section 3. The scripts explicitly request `gpt-4.1-mini`, so the configured service must provide that model. Experiment B uses the bundled frozen seeds and does not require the dynamic retrieval indexes.

#### Run the Experiments

From the repository root, choose a new output directory and run all four stages.

```bash
bash run_experiments.sh runs/evaluation/formal_my_run
```

The script runs the following four stages by default. All four use **GPT-4.1 mini**. The Agent stages use the same model for generation, translation, and review as applicable.

- `baseline_a` translates the fixed sentences with direct prompting.
- `agent_a` translates the same sentences using the Agent's draft, review, and revision workflow.
- `baseline_b` directly generates Cantonese–Chinese pairs from the fixed seeds.
- `agent_b` generates Cantonese sentences from the same seeds and passes them through the Agent translation workflow.

To run only one experiment, list its two stages. For example, this command runs the translation baseline and Agent.

```bash
bash run_experiments.sh runs/evaluation/translation_my_run baseline_a agent_a
```

For corpus generation, use `baseline_b agent_b` instead. The script does not overwrite existing stage directories, so use a new output directory or select stages that have not yet been run in that directory.

To run the optional local Qwen3-8B baselines, follow the [Qwen setup and baseline commands](evaluation/README.md#optional-local-qwen-baselines) in the evaluation guide. Choose the Linux/Ollama or Apple Silicon Mac/MLX instructions, then use the shared commands to run and score the baselines.

#### Evaluate the Results

The default evaluation requires results from all four stages. If you ran the full command above, evaluate its output with the same directory.

```bash
bash eval_experiments.sh runs/evaluation/formal_my_run
```

Experiment A calculates BLEU, chrF, chrF++, and COMET for the direct translations and the Agent's draft and final translations. Experiment B calculates corpus statistics and scores complete pairs with GPT-4.1 mini as an LLM Judge. The fixed references and seed file are included in the repository. Scores and Judge reports are saved inside the corresponding stage directories.

The main environment from Section 2 supplies the overlap and corpus metrics. COMET also needs the separate `.venv-comet` environment created by the default `bash setup.sh`; if you skipped COMET setup, run `bash setup.sh` before evaluating with COMET. The first COMET evaluation downloads `Unbabel/wmt22-comet-da` and requires internet access. The LLM Judge uses the API settings in `.env` and requires access to `gpt-4.1-mini`.

To evaluate only one experiment, both its baseline and Agent outputs must exist. The following command evaluates the translation-only run above.

```bash
bash eval_experiments.sh runs/evaluation/translation_my_run A
```

Use `B` for corpus generation. Set `COMET=0` to skip COMET or `JUDGE=0` to skip LLM Judge scoring. For example, this evaluates both experiments while skipping both optional scorers.

```bash
COMET=0 JUDGE=0 bash eval_experiments.sh runs/evaluation/formal_my_run
```

### 8. Run Translation or Evaluation Separately

If Cantonese input is already available, prepare a CSV with `id,yue` columns. If only `yue` is provided, IDs are assigned automatically. You can validate the file without calling the model.

```bash
.venv/bin/python -m agentic_workflow.cli prepare-translation --input your_cantonese.csv
```

For standalone CLI translation, create or edit `agentic_workflow/translation/config.json` with the following content. Set the inner `model` value to the model name you configured in Section 3. The service URL and API key are read from `.env`.

```json
{
  "batch_size": 10,
  "max_revisions": 2,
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

Then translate, review, revise, and check completeness. This command creates a new run under `runs/evaluation/translation/agentic_workflow/` and saves the final translations in `predictions.csv`. The standalone CLI uses the configuration supplied with `--config`. Without this option, it defaults to the local Qwen example rather than the Web UI model settings.

```bash
.venv/bin/python -m agentic_workflow.cli translate \
  --input your_cantonese.csv \
  --config agentic_workflow/translation/config.json \
  --revise
```

To measure repetition and diversity in pairs produced by the main workflow:

```bash
.venv/bin/python -m evaluation.eval_code.corpus \
  --input runs/evaluation/generation/agentic_workflow/<run_id>/agent.csv \
  --seeds runs/evaluation/generation/agentic_workflow/<run_id>/seeds/seed_corpus.csv
```

For workflow design, see the [architecture notes](agentic_workflow/architectures/separate.md). For CLI options, run `.venv/bin/python -m agentic_workflow.cli --help` or append `--help` to a subcommand such as `translate`. Data preparation, dictionary lookup, and scoring are documented in the [seed corpus guide](seed_fabrication/README.md), [dictionary guide](dictionary/README.md), and [evaluation guide](evaluation/README.md).
