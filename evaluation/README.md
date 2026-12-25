# Evaluation tools

## File guide

| Location | Purpose |
| --- | --- |
| [eval_protocol.md](eval_protocol.md) and [rubrics.md](rubrics.md) | Evaluation design and the four criteria for rating generated pairs. |
| `inputs/translation_200/` | The fixed translation set. `inputs.csv` goes to the translator, `references.csv` goes to the scorer, and `metadata.json` records sample selection. |
| [inputs/generation/](inputs/generation/README.md) | The fixed generation seeds, exact prompts, and sampling metadata shared by the baselines. |
| `pilot/` | Small translation and Judge trials, including constructed control pairs. [COMET and COMETKiwi observations](pilot_observations.md) |
| `eval_code/select_translation.py` and `eval_code/prepare_generation.py` | Prepare the two sets of fixed experiment inputs. |
| `eval_code/translate_local.py` and `eval_code/generate_local.py` | Run the local Qwen translation and parallel-pair generation baselines. |
| `eval_code/translation.py`, `eval_code/comet_score.py`, and `eval_code/corpus.py` | Calculate BLEU and chrF, COMET, and corpus repetition and diversity, respectively. |
| `eval_code/judge.py` and `eval_code/judge_report.py` | Request pair ratings from a local model and join them back to the original corpus for review. |

Saved baseline results are under `runs/evaluation/` at the project root. For interpretation, see the [translation error analysis](translation_error_analysis.md), [generation setup and results](generation_baseline_observations.md), [generation error analysis](generation_error_analysis.md), and [Judge reliability findings](generation_judge_observations.md).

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
