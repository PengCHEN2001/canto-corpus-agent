# Evaluation tools

## Markdown document index

| Document | What you will find there |
| --- | --- |
| [Project README](../README.md) | The project goal, current status, and directory tree for code, data, and saved results. |
| [Seed corpus guide](../seed_fabrication/README.md) | How to clean and export the source corpora, compute embeddings, and retrieve Cantonese seed sentences. |
| `evaluation/README.md` (this page) | The document index, the purpose of each evaluation script, and commands for scoring saved outputs. |
| [eval_protocol.md](eval_protocol.md) | The evaluation design: which models and fixed inputs were used, which metrics were selected, and how the agent will be compared with the baselines. |
| [rubrics.md](rubrics.md) | What each score from 1 to 5 means for Cantonese authenticity, topic relevance, semantic adequacy, and Standard Written Chinese fluency. |
| [inputs/generation/README.md](inputs/generation/README.md) | How the 30 generation seeds were selected, where the prompts are saved, and which conditions the two generators shared. |
| [pilot_observations.md](pilot_observations.md) | The small COMET and COMETKiwi trials, with the example scores that explain why COMET was kept as a supplementary metric and COMETKiwi was dropped. |
| [pilot/generation/judge_pilot_observations.md](pilot/generation/judge_pilot_observations.md) | What happened in the first Qwen Judge trial on ten pairs from each generator and what the trial revealed about the scoring prompt. |
| [generation_judge_observations.md](generation_judge_observations.md) | What the revised Qwen Judge did on the full generated datasets, with examples of missed errors and inconsistent scores. |
| [translation_error_analysis.md](translation_error_analysis.md) | Errors in GPT and Qwen translations of the 200 fixed test sentences, including changes to time, questions, and idioms. |
| [generation_baseline_observations.md](generation_baseline_observations.md) | How GPT and Qwen generated their parallel corpora and what they returned: complete row counts, duplicates, diversity, and saved run details. |
| [generation_error_analysis.md](generation_error_analysis.md) | Which problems appear in the generated sentence pairs, with examples of narrow topic coverage, awkward wording, and missing translation details that motivate agent checks. |

For the **Group Report**, use the protocol for the methods section, the generation baseline observations for the generation results, and the two error analyses for concrete examples. The pilot notes and the full Judge analysis explain why the metrics were selected and how to interpret the ratings.

## Input files and scripts

| Location | Purpose |
| --- | --- |
| `inputs/translation_200/` | The fixed translation set. `inputs.csv` goes to the translator, `references.csv` goes to the scorer, and `metadata.json` records sample selection. |
| `inputs/generation/` | The fixed generation seeds, exact prompts, and sampling metadata shared by the baselines. |
| `pilot/` | Inputs and outputs from the small translation and Judge trials, including constructed control pairs. |
| `eval_code/select_translation.py` and `eval_code/prepare_generation.py` | Prepare the two sets of fixed experiment inputs. |
| `eval_code/translate_local.py` and `eval_code/generate_local.py` | Run the local Qwen translation and parallel-pair generation baselines. |
| `eval_code/api_baseline.py` | Run direct translation or generation through an authenticated OpenAI-compatible API, using the same frozen inputs. |
| `eval_code/translation.py`, `eval_code/comet_score.py`, and `eval_code/corpus.py` | Calculate BLEU and chrF, COMET, and corpus repetition and diversity, respectively. |
| `eval_code/judge.py` and `eval_code/judge_report.py` | Request pair ratings from a local model and join them back to the original corpus for review. |
| `eval_code/api_judge.py` | Request the same four pair ratings through the configured API, saving scores, a readable summary, and raw call records. |

Saved baseline results are under `runs/evaluation/` at the project root.

## Direct API baseline

The API runner reuses the Agent's `ChatClient` for authentication but keeps the
direct baseline prompts and outputs separate from the Agent. Copy `.env.example`
to `.env` at the repository root and fill in `LLM_MODEL`, `LLM_BASE_URL`, and
`LLM_API_KEY` once. Both Agent and baseline load `.env` automatically; it is
ignored by Git. The Agent still needs its JSON config for topics, seed retrieval,
and workflow settings. Each baseline command requires a new output directory;
no existing result is overwritten.

```sh
.venv/bin/python -m evaluation.eval_code.api_baseline translation \
  --output-dir runs/evaluation/translation/gpt4_1_mini_pilot --limit 5

.venv/bin/python -m evaluation.eval_code.api_baseline translation \
  --output-dir runs/evaluation/translation/gpt4_1_mini

.venv/bin/python -m evaluation.eval_code.api_baseline generation \
  --output-dir runs/evaluation/generation/gpt4_1_mini
```

Translation uses the fixed 200 inputs, the existing direct-translation prompt,
and batches of five by default. It writes `predictions.csv` (`id,prediction`),
`records.jsonl`, and `summary.json`. Generation uses the frozen three topic
prompts without Agent filtering or top-ups: one 50-pair request per topic. It
writes `generated.csv` (`pair_id,topic,yue,cmn`), each raw response, invalid
rows, and a count summary. Use `--topics 购物` for a one-topic generation pilot;
its prompt still requests 50 pairs. Score these CSV files with the commands below.

## Scoring commands

Install the metric dependency from the project root:

```sh
uv pip install -r evaluation/requirements.txt
```

Translation scoring takes a reference CSV with `id,cmn` and a prediction CSV with `id,prediction`. Select the fixed evaluation rows first; exclude or correct empty references before scoring. Predictions are joined by ID, and missing or empty predictions are scored as empty strings and listed in the result. Unknown and duplicate IDs are errors. The output reports chrF as the primary text-overlap metric, BLEU as a supplementary score, and chrF++ as an exploratory comparison. The chrF++ word component uses simple punctuation tokenization, not Chinese word segmentation.

```sh
.venv/bin/python -m evaluation.eval_code.translation --references references.csv --predictions predictions.csv
```

Corpus statistics take a CSV with `pair_id,topic,yue,cmn`. Rows missing a topic or either sentence are excluded and reported. Duplicate pair IDs are errors.

```sh
.venv/bin/python -m evaluation.eval_code.corpus --input generated.csv
```

COMET is optional and requires a separate environment with `unbabel-comet`. The pilot used Python 3.10, `unbabel-comet==2.2.7`, and `setuptools<81`. The model is downloaded on first use. Run from the repository root, using the Python executable for that environment:

```sh
python -m evaluation.eval_code.comet_score --references references.csv --predictions predictions.csv
```

The reference CSV must contain `id,yue,cmn`; the prediction CSV must contain `id,prediction`. Every reference ID must have exactly one nonempty prediction. The JSON result contains one score per ID and the mean. This strict coverage requirement ensures the mean describes the complete fixed set. CPU inference is used; `--batch-size` and `--num-workers` can be adjusted.

All commands print JSON. Redirect output to a file when saving results. Rates are fractions between 0 and 1; BLEU, chrF, and chrF++ scores use SacreBLEU's 0–100 scale. Distinct-n is null when no n-grams exist.

## LLM judge

The draft rubric is in `rubrics.md`. Start a local OpenAI-compatible chat server with the chosen Qwen model loaded. Supply a CSV with complete `pair_id,topic,yue,cmn` rows; IDs must be unique within that input. Run each generator's corpus into a separate score file. Only these four columns are sent to the Judge, so a system-name column is hidden. The program shuffles the supplied rows, evaluates batches of five by default, validates the four integer ratings and feedback, and saves one JSONL record per pair:

```sh
.venv/bin/python -m evaluation.eval_code.judge --input selected_pairs.csv --output judge_results.jsonl --model YOUR_LOCAL_MODEL
```

The default endpoint is `http://127.0.0.1:11434/v1/chat/completions`; change it with `--url` for another local compatible server. Model settings include temperature 0. Disable any model-specific reasoning mode in the server configuration if it prevents JSON-only output. Only local endpoints are accepted. A new output is created exclusively; after a failed batch, `--resume` validates the completed prefix, model, rubric, batch size, and shuffle seed before continuing. Use `judge_report` to join scores back to all generated rows, including invalid rows that could not be judged:

```sh
.venv/bin/python -m evaluation.eval_code.judge_report --corpus generated.csv --scores judge_results.jsonl --output-csv judge_review.csv --output-summary judge_summary.json
```

The generated-pair pilot and full exploratory results are documented in `pilot/generation/judge_pilot_observations.md` and `generation_judge_observations.md`. The local Qwen Judge showed weak discrimination on the full corpora, so these raw scores need human calibration before they can support a formal quality comparison.

For a GPT-4.1 mini Judge pilot, use the same `LLM_MODEL`, `LLM_BASE_URL`, and
`LLM_API_KEY` from the ignored root `.env`. This API command uses the **same
rubric and prompt** as the local Judge and scores 10 shuffled complete pairs:

```sh
.venv/bin/python -m evaluation.eval_code.api_judge \
  --input runs/evaluation/generation/gpt4_1_mini/generated.csv \
  --output runs/evaluation/generation/gpt4_1_mini/judge_pilot_10.jsonl \
  --limit 10
```

Read `judge_pilot_10.summary.json` for means and score counts. The JSONL file
contains each pair's four ratings and feedback; `judge_pilot_10.calls.jsonl`
retains raw API replies and token usage. The run also writes
`judge_pilot_10_review.csv` for spreadsheet review and
`judge_pilot_10_review_summary.json` for overall and per-topic averages.
The accompanying `judge_pilot_10_report.md` presents the averages, topic tables,
and score distributions in a readable Markdown report.
Pilot rows outside the sample are marked `not_scored` in the CSV. A full run omits `--limit` and uses a
new output name. Apply the same Judge model, rubric, batch size, and shuffle
seed to every system before comparing their scores. The API Judge also needs
human calibration; agreement cannot be assumed from a successful JSON reply.

If a partial API run stops after saving a raw reply, rerun the same command
with `--resume`. Keep the same input, model, batch size, seed, and limit; the
saved reply is parsed first, so that batch is not charged again.
