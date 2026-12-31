# Evaluation protocol

This protocol describes the shared evaluation for direct baselines and the Agent. Saved experiments include the early local Qwen and Codex baselines, GPT-4.1 mini direct runs, and GPT-4.1 mini Agent runs. Independent human calibration of Judge scores remains incomplete.

## Tasks and systems

We evaluate two settings for parallel corpus construction.

- In translation, Cantonese sentences already exist and need corresponding translations in simplified Standard Written Chinese.
- In corpus generation, a small collection of Cantonese seeds is available for a topic. The system generates additional Cantonese sentences and their translations.

The formal API scripts compare direct GPT-4.1 mini with the Agent using GPT-4.1 mini. The direct baseline has no semantic review or revision loop. Parsing checks and translation retries can still occur. The Agent adds scenario planning and filtering for generation, and source-based review, dictionary support, revision, and completeness checks for translation.

The early local baseline used `mlx-community/Qwen3-8B-4bit` on an Apple Silicon Mac. Local Qwen Agent results must be compared with the corresponding direct Qwen run and identified by their actual configuration and output paths. The optional Linux/Ollama instructions support new runs, whose serving settings may differ from the original MLX experiment.

Earlier Codex outputs are retained as exploratory baselines. Their historical labels include GPT-6 Luna for translation and GPT-6.1 for generation, without independently recorded serving identifiers. They were generated in a project conversation, and model-only latency and token usage were unavailable. They should be distinguished from the automated GPT-4.1 mini experiments.

## Experiment A — Translation

The fixed evaluation contains 200 Cantonese sentences selected from the Life Scenarios held-out split. The split had 882 rows, including one empty reference (ID 820). We excluded that row and the pilot examples, then used proportional sampling across topics with seed 42. Inputs, references, excluded IDs, and topic counts are saved in [inputs/translation_200/](inputs/translation_200/).

Every system receives the same source IDs and Cantonese sentences. References are kept separate from model-facing inputs and joined to predictions only for scoring. Preserve the source and ID when reviewing or revising a translation.

Report the following measures on the same fixed IDs.

- **chrF** is the main text-overlap measure, computed at corpus level with SacreBLEU and `word_order=0`.
- **BLEU** is a supplementary corpus-level measure using SacreBLEU's Chinese tokenizer (`zh`).
- **chrF++** is an additional comparison with `word_order=2`. Its word component uses simple punctuation tokenization rather than Chinese word segmentation.
- **COMET** uses `Unbabel/wmt22-comet-da` with the source, prediction, and reference. Save the sentence scores and their mean.
- **Coverage** records completed, missing, empty, and invalid predictions. The overlap scorer represents missing predictions as empty strings. COMET requires a complete nonempty prediction for every reference ID.

The overlap scorer strips surrounding whitespace without converting simplified and traditional characters. It saves metric signatures. BLEU, chrF, and chrF++ use the 0–100 scale. COMET is supplementary because a high score can still accompany a meaning error. COMETKiwi was excluded after the [small metric pilot](notes/pilot_observations.md). This pilot does not establish Cantonese-wide metric validity.

Compare three stages where available.

- **Direct** is the output of the baseline without semantic review or revision.
- **Draft** is the Agent's initial translation before review and revision.
- **Final** is the output selected after review, revision, and the final completeness check.

Direct versus Final measures the overall difference between systems. Draft versus Final examines the effect of review and revision within the Agent. Report unavailable stage scores as missing. Do not assign a score to Draft or Final when its source artifact cannot be verified.

Inspect selected translations against the Cantonese source, including high-scoring cases, low-scoring cases, changed translations, and unchanged accepted drafts. Record successful corrections, unresolved errors, and newly introduced errors. Existing references may themselves contain mistakes, so treat source-based inspection separately from reference overlap.

## Experiment B — Parallel corpus generation

Use the same three topics and targets for every system.

- `购物` — shopping, ten seeds and 50 requested new pairs.
- `出行` — travel, ten seeds and 50 requested new pairs.
- `就餐` — dining, ten seeds and 50 requested new pairs.

The total target is 150 pairs. The shared seed snapshot and frozen Chinese baseline prompts are under [inputs/generation/](inputs/generation/). Seeds were sampled with seed 42 and explicit Life Scenarios category IDs 7, 4, and 6. Semantic topic matching was not used for this snapshot. Two loosely related travel-category seeds were retained and shared across systems.

The direct baseline receives one frozen generation prompt per topic and generates Cantonese and Chinese together. The Agent receives the same seeds and targets, plans scenarios, generates and filters Cantonese, and passes accepted sentences to its translation workflow. Prompts differ where required by these workflow operations. Input seeds and output targets remain shared.

Each output record needs `pair_id,topic,yue,cmn`. Preserve malformed or incomplete outputs and report their counts. Calculate corpus statistics on the original output, excluding incomplete pairs as documented by the scorer. For the Judge, create a complete-pair copy without changing the original corpus.

### Corpus statistics

The Python scorer checks completeness on both sides of each pair. The repetition and diversity measures describe Cantonese source sentences.

- **Complete pairs** counts records with a topic and both sentences present.
- **Unique Cantonese sentences** counts distinct normalized source sentences among complete pairs.
- **Exact duplicate rate** is the number of source rows beyond their first occurrence divided by the complete-pair count, after Unicode NFC normalization and trimming.
- **Seed copy rate** is the proportion of complete pairs whose normalized Cantonese source exactly matches a seed. Supply the shared seed CSV to calculate it.
- **Distinct-2 and Distinct-3** divide unique character n-grams by all character n-gram occurrences. Whitespace and Unicode punctuation are removed, and n-grams do not cross sentence boundaries.

Report total and per-topic counts. Rates are fractions between 0 and 1. Distinct-n is undefined for an empty n-gram set and is reported as `null`. Higher Distinct-n alone does not demonstrate broader scenario coverage or more natural Cantonese. Interpret it with corpus size, sentence length, and source-based inspection.

### External sentence-pair Judge

The external Judge evaluates complete final pairs on four independent 1–5 scales defined in [rubrics.md](rubrics.md).

1. **Cantonese authenticity** assesses whether the source sounds natural in written colloquial Cantonese.
2. **Topic relevance** assesses whether the source fits the requested topic.
3. **Semantic adequacy** assesses whether the Chinese translation preserves the source meaning.
4. **Chinese fluency** assesses whether the target reads naturally in Standard Written Chinese.

This Judge is separate from the Agent's internal translation reviewer. The internal reviewer returns error categories and revision suggestions. Its feedback is used to change the output, while external Judge scores are used to evaluate saved final corpora.

The early exploratory Judge used local Qwen3-8B-4bit. Its pilot and full runs showed concentrated scores and missed errors. Later runs used GPT-4.1 mini through `api_judge.py`, including re-evaluation of the early Qwen and Codex corpora. GPT-4.1 mini ratings also showed a ceiling effect. Historical Qwen ratings and later GPT ratings are different evaluations and must not be mixed into one system comparison.

For a comparison, use the same Judge model, rubric text, prompt, batch size, shuffle seed, and sampling policy for every corpus. Current defaults are temperature 0, batches of five, and shuffle seed 42. Score all complete pairs for the full experiment. Generator labels are omitted, although the text may still reveal the generator's style.

Save per-pair ratings, feedback, model identifiers, rubric hashes, and raw call records where available. Report the four means separately, score distributions, and the number of pairs receiving four 5s. Do not interpret near-5 means as proof of equivalent quality. Independent human calibration remains a limitation.

## Workflow records and efficiency

Preserve drafts, review feedback, dictionary queries and returned entries, revision candidates, selection decisions, repair attempts, and final statuses. For generation, also preserve seed snapshots, scenario plans, filtering results, accepted counts, and any shortfall.

Record model-call counts, input/output token usage where returned, and latency. End-to-end time includes validation and retries and should be distinguished from individual call latency. Report hardware, server, quantization, and relevant settings for local runs. Do not estimate unavailable Codex token usage or model-only latency as measured values.

## Historical notes and reporting

The [evaluation guide](README.md) lists the earlier pilot and error-analysis notes under `notes/`. Those documents preserve the reasons for metric and workflow decisions and describe the runs named in each note. Use each experiment's own CSVs, score files, and logs for current result tables.

Keep separate run directories for repeated experiments and changed models or serving settings. Record the fixed input IDs, seed snapshot, prompts, model identifiers, sampling seeds, scoring configuration, and failures. This revision documents the implemented experiments. Record protocol revisions alongside run settings so later reporting changes can be traced.
