# Evaluation guide

This directory contains the fixed experiment inputs, baseline runners, scoring code, and experiment notes. Run all commands below from the repository root. Complete the environment setup in the [project README](../README.md#how-to-run) first.

For the full GPT-4.1 mini baseline and Agent comparison, follow [Run the Formal Experiments](../README.md#7-run-the-formal-experiments). The local Qwen experiments below are optional and have separate model setup instructions for Linux and Apple Silicon Macs.

For the submitted outputs, score files, and selected execution records, start with the [saved-results index](../runs/README.md). It identifies the baseline and Agent directories and documents which teammate-produced artifacts are unavailable in this snapshot.

## Current documentation and inputs

| File or directory | Purpose |
| --- | --- |
| `README.md` (this page) | Commands for running individual baselines and scoring saved results. |
| [eval_protocol.md](eval_protocol.md) | Shared tasks, fixed inputs, metrics, Judge settings, and rules for comparing systems. |
| [rubrics.md](rubrics.md) | The four sentence-pair rating scales. Both Judge programs read this file directly. |
| [inputs/translation_200/](inputs/translation_200/) | The 200 fixed Cantonese inputs, separate references, and sampling metadata. |
| [inputs/generation/README.md](inputs/generation/README.md) | The three topics, 30 shared seeds, frozen prompts, and seed-selection conditions. |
| `eval_code/` | Baseline runners, overlap and corpus metrics, COMET, and Judge programs. |
| `pilot/` | Saved pilot inputs, raw scores, control examples, and readable result tables. |
| `notes/` | Historical analyses listed below. These describe specific earlier runs. |

The full rubric is part of each Judge request. Changing it changes the experiment and the recorded rubric hash. Keep the same rubric across systems being compared.

## Historical experiment notes

These notes explain earlier design decisions and contain examples for the Group Report. Current GPT-4.1 mini and Agent results must be read from their own run directories.

| Document | What it records |
| --- | --- |
| [Metric pilot](notes/pilot_observations.md) | The small COMET and COMETKiwi checks and the reasons for keeping only COMET as a supplementary metric. |
| [Qwen Judge pilot](notes/judge_pilot_observations.md) | Ten pairs from each early generator, scoring problems, and the proposed prompt changes. |
| [Full Qwen Judge analysis](notes/generation_judge_observations.md) | The early full-corpus Qwen ratings and examples of missed errors and inconsistent scores. |
| [Translation error analysis](notes/translation_error_analysis.md) | Selected errors in the early Qwen and Codex translation baselines and checks they motivated. |
| [Generation baseline observations](notes/generation_baseline_observations.md) | Counts, repetition, diversity, and conditions of the early Qwen and Codex generation runs. |
| [Generation error analysis](notes/generation_error_analysis.md) | Examples of repeated situations, awkward Cantonese, target-language problems, and meaning loss. |

## Direct API baselines

Configure `LLM_MODEL`, `LLM_BASE_URL`, and `LLM_API_KEY` in the root `.env` as described in the project README. These commands explicitly select GPT-4.1 mini and make API calls. The provider must offer that model. Every command needs a new output directory, so choose your own run name if the example already exists.

```bash
.venv/bin/python -m evaluation.eval_code.api_baseline translation \
  --model gpt-4.1-mini \
  --output-dir runs/evaluation/api_my_run/translation

.venv/bin/python -m evaluation.eval_code.api_baseline generation \
  --model gpt-4.1-mini \
  --output-dir runs/evaluation/api_my_run/generation
```

Translation uses the 200 fixed inputs and the direct-translation prompt, with five sentences per request by default. It writes `predictions.csv` with `id,prediction`, `records.jsonl`, and `summary.json`. Add `--limit 5` and use a separate output directory for a small test.

Generation uses the frozen prompts for `购物` (shopping), `出行` (travel), and `就餐` (dining). Each topic supplies ten seeds and requests 50 new Cantonese–Chinese pairs in one call. It writes `generated.csv`, raw replies, `invalid_rows.json`, and `summary.json`. It applies no Agent review or top-up generation. `--topics 购物` selects only shopping, whose prompt still requests 50 pairs.

## Optional Local Qwen Baselines

These experiments run a local Qwen3-8B model without a paid API key. The main `setup.sh` installs neither the generation model nor its server. The embedding model used for seed retrieval is a separate model.

Choose one server option below, then follow the shared baseline commands. Both examples serve Chat Completions at `http://127.0.0.1:18080/v1`. The generation script currently uses this address directly.

### Linux with Ollama

Install Ollama using its [Linux instructions](https://docs.ollama.com/linux). In one terminal, start a server on port `18080`. Keep it running.

```bash
OLLAMA_HOST=127.0.0.1:18080 OLLAMA_CONTEXT_LENGTH=16384 ollama serve
```

In a second terminal at the repository root, download the model and create a local model configuration for these experiments. Choose a new output directory.

```bash
export OLLAMA_HOST=127.0.0.1:18080
ollama pull qwen3:8b
QWEN_RUN=runs/evaluation/qwen_ollama_my_run
mkdir -p "$QWEN_RUN"
cat > "$QWEN_RUN/Modelfile" <<'MODEL'
FROM qwen3:8b
PARAMETER num_ctx 16384
SYSTEM /no_think
MODEL
ollama create canto-qwen3-8b -f "$QWEN_RUN/Modelfile"
QWEN_MODEL=canto-qwen3-8b
```

The saved `Modelfile` sets a 16,384-token context and adds Qwen's `/no_think` system instruction to request an answer without extended thinking. This leaves room for the prompt and the generation script's 9,000-token output limit. See the [Qwen model card](https://huggingface.co/Qwen/Qwen3-8B) and [Ollama Modelfile reference](https://docs.ollama.com/modelfile). Memory requirements and speed depend on the hardware. Ollama can also be used on macOS. For the project shell commands on Windows, use WSL.

The recorded local baseline used MLX on an Apple Silicon Mac. This Ollama configuration uses a custom model tag and system instruction and may use different quantization and chat templates, so save it as a separate experiment. The scripts do not set a per-request Ollama thinking option. Record the server version and model tag and retain the `Modelfile` with the results. See Ollama's [Chat Completions documentation](https://docs.ollama.com/api/openai-chat-completions) and [thinking controls](https://docs.ollama.com/capabilities/thinking).

### Apple Silicon Mac with MLX

To use the model format of the original local baseline, install MLX LM in a separate environment.

```bash
uv venv .venv/mlx --python 3.12
uv pip install --python .venv/mlx/bin/python mlx-lm
.venv/mlx/bin/python -m mlx_lm.server \
  --model mlx-community/Qwen3-8B-4bit \
  --port 18080
```

The first server start downloads the model from Hugging Face. Keep this terminal running. In a second terminal at the repository root, select the model and a new output directory.

```bash
QWEN_MODEL=mlx-community/Qwen3-8B-4bit
QWEN_RUN=runs/evaluation/qwen_mlx_my_run
```

See the [MLX LM server documentation](https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/SERVER.md) for server options. MLX requires Apple Silicon and is not the Linux option.

### Run either local baseline

Keep using the second terminal in which you set `QWEN_MODEL` and `QWEN_RUN`. Translation uses five sentences per request. Generation makes one 50-pair request for each of the three fixed topics.

```bash
mkdir -p "$QWEN_RUN"
.venv/bin/python -m evaluation.eval_code.translate_local \
  --input evaluation/inputs/translation_200/inputs.csv \
  --output "$QWEN_RUN/translation.jsonl" \
  --model "$QWEN_MODEL" \
  --url http://127.0.0.1:18080/v1/chat/completions

.venv/bin/python -m evaluation.eval_code.generate_local \
  --output-dir "$QWEN_RUN/generation" \
  --model "$QWEN_MODEL"
```

For a translation smoke test, add `--limit 5` and choose a different output filename. The translation output file must not already exist. The generation runner reuses existing topic response files, so use a new directory for a fresh experiment. The scripts save model text as returned and can stop on invalid JSON or ID mismatches. Keep partial results and inspect them before retrying.

### Convert local translations for scoring

The local translation runner saves one JSONL record per batch. After a successful full translation run, convert its translations to the `id,prediction` CSV expected by the scorers. This command checks coverage against the fixed 200 IDs before writing a new CSV.

```bash
.venv/bin/python - "$QWEN_RUN" <<'PY'
import csv
import json
import sys
from pathlib import Path

run = Path(sys.argv[1])
with Path('evaluation/inputs/translation_200/inputs.csv').open(encoding='utf-8-sig', newline='') as stream:
    expected = [row['id'] for row in csv.DictReader(stream)]
rows = []
for line in (run / 'translation.jsonl').read_text(encoding='utf-8').splitlines():
    rows.extend(json.loads(line)['translations'])
ids = [row['id'] for row in rows]
if len(ids) != len(expected) or set(ids) != set(expected) or any(not row['prediction'].strip() for row in rows):
    raise SystemExit('Incomplete or mismatched translations. Check translation.jsonl before scoring.')
with (run / 'predictions.csv').open('x', encoding='utf-8', newline='') as stream:
    writer = csv.DictWriter(stream, fieldnames=['id', 'prediction'], extrasaction='ignore')
    writer.writeheader()
    writer.writerows(rows)
print(run / 'predictions.csv')
PY
```

Then calculate overlap scores and generation statistics.

```bash
.venv/bin/python -m evaluation.eval_code.translation \
  --references evaluation/inputs/translation_200/references.csv \
  --predictions "$QWEN_RUN/predictions.csv" > "$QWEN_RUN/overlap_scores.json"

.venv/bin/python -m evaluation.eval_code.corpus \
  --input "$QWEN_RUN/generation/generated.csv" \
  --seeds evaluation/inputs/generation/seed_corpus.csv \
  > "$QWEN_RUN/generation/corpus_scores.json"
```

Optional COMET and Judge scoring are described below. `run_experiments.sh` and `eval_experiments.sh` run the GPT experiments and do not run these Qwen baselines. Stop a server started in the terminal with **Control + C** when finished.

## Scoring saved outputs

The main environment created by `setup.sh` includes SacreBLEU. To install just that dependency into an existing project environment, use `uv pip install --python .venv/bin/python -r evaluation/requirements.txt`.

### Translation overlap and corpus statistics

The translation scorer takes a reference CSV with `id,cmn` and a prediction CSV with `id,prediction`. It joins rows by ID. Missing or empty predictions are scored as empty strings and listed in the result. Unknown or duplicate IDs and empty references are errors. For the full fixed task, use `evaluation/inputs/translation_200/references.csv`.

The scorer reports chrF as the main overlap metric, BLEU with the Chinese tokenizer, and chrF++ as an additional comparison. chrF++ uses simple punctuation tokenization for its word component. BLEU, chrF, and chrF++ use the 0–100 scale.

The corpus scorer takes `pair_id,topic,yue,cmn`. It reports complete-pair counts, unique Cantonese sentences, duplicate rates, and character Distinct-2/3. Add `--seeds evaluation/inputs/generation/seed_corpus.csv` to calculate seed copy rate. Incomplete pairs are excluded and listed. Duplicate pair IDs are errors. Rates are fractions between 0 and 1, and Distinct-n is `null` when no n-grams exist. These measures describe the Cantonese sources, with completeness checked on both sides of each pair.

The local Qwen section above provides runnable scoring commands. For other runs, supply their prediction or generated-pair CSV paths to the same scorers. Both programs print JSON, which can be saved using output redirection.

### Optional COMET

The default `bash setup.sh` creates `.venv-comet` with Python 3.10, `unbabel-comet==2.2.7`, and `setuptools<81`. If you skipped COMET setup earlier, rerun it before using the command below. This example scores the local Qwen translations.

```bash
.venv-comet/bin/python -m evaluation.eval_code.comet_score \
  --references evaluation/inputs/translation_200/references.csv \
  --predictions "$QWEN_RUN/predictions.csv" > "$QWEN_RUN/comet_scores.json"
```

For another system, replace the prediction and output paths. The first run downloads `Unbabel/wmt22-comet-da` and needs internet access. Reference rows must contain `id,yue,cmn`, with exactly one nonempty prediction per reference ID. The JSON contains a sentence score for each ID and the mean. CPU inference is used. Adjust `--batch-size` and `--num-workers` if needed.

## External sentence-pair Judge

This evaluates the final Cantonese–Chinese pairs on authenticity, topic relevance, semantic adequacy, and Chinese fluency. It is separate from the Agent's internal translation reviewer. Both local and API Judges use [rubrics.md](rubrics.md), batches of five, temperature 0, and shuffle seed 42 by default. Only pair IDs, topics, source sentences, and translations are sent, with generator labels omitted.

### Prepare complete pairs

Judge input must contain complete `pair_id,topic,yue,cmn` records with unique IDs. Some historical Qwen outputs contain incomplete rows. Keep the original corpus for corpus statistics and create a filtered copy for the Judge. Set `JUDGE_CORPUS` to the generated CSV you want to evaluate and choose a new `JUDGE_INPUT` path.

```bash
JUDGE_CORPUS="$QWEN_RUN/generation/generated.csv"
JUDGE_INPUT="$QWEN_RUN/generation/judge_input.csv"
.venv/bin/python - "$JUDGE_CORPUS" "$JUDGE_INPUT" <<'PY'
import csv
import sys

with open(sys.argv[1], encoding='utf-8-sig', newline='') as stream:
    rows = list(csv.DictReader(stream))
fields = ['pair_id', 'topic', 'yue', 'cmn']
valid = [row for row in rows if all(row[field].strip() for field in fields)]
if not valid or len({row['pair_id'] for row in valid}) != len(valid):
    raise SystemExit('Judge input needs complete pairs and unique IDs.')
with open(sys.argv[2], 'x', encoding='utf-8', newline='') as stream:
    writer = csv.DictWriter(stream, fieldnames=fields, extrasaction='ignore')
    writer.writeheader()
    writer.writerows(valid)
print(f'Judge input contains {len(valid)}/{len(rows)} complete pairs.')
PY
```

For an API baseline, set `JUDGE_CORPUS` and `JUDGE_INPUT` to paths in its output directory instead. The full experiment evaluation script performs this filtering automatically.

### GPT-4.1 mini Judge

Use the API settings in `.env`. This command explicitly selects GPT-4.1 mini for a ten-pair pilot and makes API calls. Choose a new output name.

```bash
LLM_MODEL=gpt-4.1-mini .venv/bin/python -m evaluation.eval_code.api_judge \
  --input "$JUDGE_INPUT" \
  --output "${JUDGE_INPUT%.csv}_pilot.jsonl" \
  --limit 10
```

For a full run, omit `--limit 10` and use a different output name. For an output named `judge.jsonl`, the runner also writes the following files.

| Output | Contents |
| --- | --- |
| `judge.summary.json` | Four overall mean scores, score counts, and the count of pairs receiving four 5s. |
| `judge_report.md` | Readable overall and per-topic averages and score distributions. Start here when reviewing results. |
| `judge_review.csv` | Each pair with its scores and feedback, suitable for a spreadsheet. |
| `judge_review_summary.json` | Overall and per-topic means for scored pairs. |
| `judge.calls.jsonl` | Raw replies, model identifiers, token usage, and call latency. |

After an interrupted API run, use the same command with `--resume`. Keep input, model, rubric, batch size, seed, and limit unchanged. A stored raw reply can be reused without calling the API again for that batch. A completed run needs a new output name.

### Optional local Qwen Judge

With either local server above still running, use its selected model and the explicit port `18080`.

```bash
.venv/bin/python -m evaluation.eval_code.judge \
  --input "$JUDGE_INPUT" \
  --output "${JUDGE_INPUT%.csv}_local.jsonl" \
  --model "$QWEN_MODEL" \
  --url http://127.0.0.1:18080/v1/chat/completions

.venv/bin/python -m evaluation.eval_code.judge_report \
  --corpus "$JUDGE_CORPUS" \
  --scores "${JUDGE_INPUT%.csv}_local.jsonl" \
  --output-csv "${JUDGE_INPUT%.csv}_local_review.csv" \
  --output-summary "${JUDGE_INPUT%.csv}_local_summary.json" \
  --output-markdown "${JUDGE_INPUT%.csv}_local_report.md"
```

The local Judge's default port is `11434`, so keep the explicit `--url` when following this guide. A partial scoring run can be continued with `--resume` after checking that its settings match. The local Judge does not automatically produce reports, so run `judge_report` after scoring.

Use the same Judge model, rubric, batch size, and seed across compared corpora. Early Qwen scores were heavily concentrated at 5 and missed translation problems. GPT-4.1 mini scores also showed a ceiling effect. Treat both as supporting evidence alongside corpus statistics and source-based inspection. Independent human calibration remains incomplete.
