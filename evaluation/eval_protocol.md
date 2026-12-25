# Evaluation Protocol

Status: the direct baselines are complete for both experiments. The agent comparison and human calibration of sentence-level ratings are pending.

## Objective and systems

Evaluate Written Colloquial Cantonese to Simplified Standard Written Chinese translation and the quality of generated parallel corpora. The direct baselines use local Qwen3-8B-4bit and GPT through Codex. The translation run is recorded as GPT-6 Luna. The parallel corpus run is recorded as GPT-6.1 in the experiment notes, with the exact serving version unavailable from a separate run log. When feasible, use the same underlying model for an agent and a direct baseline to help isolate the contribution of the workflow.

## Experiment A: Translation

Each system translates the same fixed Cantonese sentences. The Life Scenarios evaluation split contains 882 rows, of which one (ID 820) has an empty reference. After excluding that row and the pilot examples, we selected 200 sentences by proportionally stratified sampling across topics with seed 42. Inputs, references, exclusions, and topic counts are saved in [inputs/translation_200/](inputs/translation_200/). Both baselines produced a nonempty prediction for every test ID.

Provide each system with the same source sentences and instructions. Do not include reference translations in the prompts. The agent may validate and revise its translation, while preserving the original Cantonese source. Store each prediction with its source ID. Retain the original reference file and record any exclusions.

Report:

- **chrF:** the primary reference-based text-overlap metric, computed at corpus level with character n-grams using SacreBLEU (`word_order=0`).
- **BLEU:** a supplementary corpus-level score using SacreBLEU's Chinese tokenizer (`zh`).
- **chrF++:** an exploratory comparison using `word_order=2`. Its word-level component uses simple punctuation tokenization rather than Chinese word segmentation, so interpret it with care.
- For these metrics, record preprocessing, version, and score signature. Fix the output script and any normalization before formal runs. Text overlap does not by itself establish semantic correctness.
- **COMET:** score source, prediction, and reference with a documented checkpoint.
- **COMETKiwi:** excluded from the planned formal metrics after a small exploratory check; see `pilot_observations.md` for the limited evidence and examples.
- **Coverage:** report missing, invalid, and completed predictions. Specify the set of IDs used for every reported score, and compare systems on the same input IDs.
- **Efficiency:** record end-to-end time, input and output tokens, and model calls where available. Mark unavailable measurements as such. Record manual interaction time separately from model execution time.

COMET is supplementary and will be interpreted in light of the Cantonese pilot described below. Reference translations are existing corpus translations and should be checked for quality on the human-reviewed sample.

## Experiment B: Parallel corpus creation

The generation experiment uses three topics: shopping, travel, and dining. Each system receives the same ten Cantonese seeds per topic and is asked for fifty new parallel pairs per topic, for a total of 150 pairs. The shared seed snapshot and Chinese prompts are stored under `evaluation/inputs/generation/`. Seeds were sampled with the existing seed builder using random seed 42 and explicit Life Scenarios category IDs (7, 4, and 6). Semantic topic matching was not run. The snapshot retains two loosely related travel examples from the source category; preserve this input condition when comparing systems. Record the actual output count and any shortfall for each topic.

Each generated pair must have a stable ID, topic, Cantonese sentence, and Standard Written Chinese translation. Evaluate complete valid output and report how many rows were excluded and why.

### Sentence-level quality

Use the same rubric and judge settings for all systems. Score each dimension separately on a 1–5 scale:

1. **Cantonese authenticity:** whether the source sounds natural in written colloquial Cantonese.
2. **Topic relevance:** whether the sentence fits the assigned topic.
3. **Semantic adequacy:** whether the translation preserves the meaning of the Cantonese sentence.
4. **Chinese fluency:** whether the translation is natural Standard Written Chinese.

The [rubric](rubrics.md) defines the four scales. The exploratory run used local Qwen3-8B-4bit, with shuffled batches of five and generator labels omitted from the prompt. After the pilot and a five-item control check, it scored all complete baseline pairs: 150 from GPT and 148 from Qwen. Pair IDs, scores, feedback, and configuration are saved in JSONL. The two malformed Qwen records are retained in the review CSV with a status indicating why they could not be scored.

Scores were concentrated at the top of the scale, and the Judge missed examples with colloquial Cantonese left in the translation. A blinded sample reviewed by Cantonese speakers can help assess agreement before using Judge scores for the agent comparison. See the [Judge observations](generation_judge_observations.md) for examples and limitations.

### Corpus-level quality

Compute on the full valid output, with counts and normalization documented:

- **Exact duplicate rate:** proportion of Cantonese rows beyond the first occurrence after Unicode NFC normalization and trimming.
- **Seed copy rate:** proportion of generated Cantonese rows exactly matching a seed sentence under the same normalization.
- **Distinct-2 and Distinct-3:** unique character n-grams divided by total character n-gram occurrences, without crossing sentence boundaries. Apply the same whitespace and punctuation rules to all systems.

Report per-topic and total corpus sizes. The saved baseline scores use all complete rows and report the different valid corpus sizes. An equal-size comparison can be added if output sizes differ substantially in the agent experiment.

## Pilot and validation

The initial technical pilot checked input alignment, output parsing, and metric calculation. A separate three-example trial compared acceptable translations and deliberate meaning errors with COMET and COMETKiwi. The examples, scores, and metric decisions are documented in [pilot_observations.md](pilot_observations.md).

The generated-pair Judge pilot used ten pairs from each generator. The revised prompt was checked on five controls before the full exploratory run. See the [pilot notes](pilot/generation/judge_pilot_observations.md) and [full-run analysis](generation_judge_observations.md). A larger calibration against independent human ratings remains pending.

## Agent workflow analysis

Apply the same translation and corpus protocols to the agent. Record intermediate drafts, validations, revisions, tool calls, errors, retries, and final results when available. Compare drafts and final outputs to identify successful corrections and newly introduced errors. Report model call counts, total token usage when available, and end-to-end latency including validation and retries. Interpret latency alongside hardware, serving setup, and manual versus automated execution.

## Reproducibility and reporting

Preserve fixed input IDs, seed snapshot, prompts, model identifiers, sampling seeds, raw outputs, scoring configuration, and results. Log failures and incomplete outputs. Report results by system and topic, representative errors, and limitations, including reference quality, model access, and metric calibration. Freeze the final protocol and sample selection before inspecting formal comparative results.

The GPT outputs were produced in Codex and saved as CSV. Requests had access to project conversation context, and model-only latency and token usage were unavailable. See the [baseline setup notes](generation_baseline_observations.md) for the generation conditions.
