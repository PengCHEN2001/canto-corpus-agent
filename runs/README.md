# Saved experiment results

This directory contains the outputs and execution records selected for submission. For experiment definitions and scoring commands, see the [evaluation guide](../evaluation/README.md) and [protocol](../evaluation/eval_protocol.md).

## Main comparison artifacts

| Experiment | Directory | Start with |
| --- | --- | --- |
| Direct Qwen3-8B translation | [translation/qwen3_8b_4bit](evaluation/translation/qwen3_8b_4bit/) | `predictions.csv`, `overlap_scores.json`, `comet_scores.json`, and `run_metadata.json`. |
| Direct GPT-4.1 mini translation | [translation/gpt4_1_mini](evaluation/translation/gpt4_1_mini/) | `predictions.csv`, score files, and `summary.json`. |
| Direct Qwen3-8B generation | [generation/qwen3_8b_4bit](evaluation/generation/qwen3_8b_4bit/) | `generated.csv`, `corpus_scores.json`, and `judge_gpt41mini_report.md`. |
| Direct GPT-4.1 mini generation | [generation/gpt4_1_mini](evaluation/generation/gpt4_1_mini/) | `generated.csv`, `corpus_scores.json`, and `judge_full_report.md`. |
| GPT-4.1 mini Agent translation | [version2_gpt41mini/agent_a](evaluation/version2_gpt41mini/agent_a/) | `draft_predictions.csv`, `predictions.csv`, draft/final score files, and `final_status.csv`. |
| GPT-4.1 mini Agent generation and translation | [version2_gpt41mini/agent_b](evaluation/version2_gpt41mini/agent_b/) | `agent.csv`, `summary.json`, `corpus_scores.json`, and `judge_report.md`. |

Translation runs use the same 200 fixed inputs. Generation runs target 150 pairs across shopping, travel, and dining. The direct Qwen generation output has 148 complete pairs and 57 distinct Cantonese sources. Preserve incomplete rows when checking the original output and corpus counts.

The `version2_gpt41mini/` directory contains the Agent stages only. Its direct baselines are stored in the separate directories above. The full experiment scripts described in the project README create a new run containing all four stages. Their directory-based evaluation command expects the baseline stages to exist in that same run directory.

## Execution records

- `records.jsonl` saves prompts, responses, stage summaries, model calls, tool calls, and timing or token usage where available.
- `review_results.jsonl`, `revision_history.jsonl`, and the corresponding CSVs show reported issues, dictionary lookups, revision candidates, rechecks, and selection decisions.
- In Agent B, `scenario_plans.json`, `generated_yue.csv`, and `seeds/` show planning, accepted Cantonese sources, and the actual seed snapshot. Its `translation/` directory contains the subsequent translation records.
- `*.calls.jsonl` files save external Judge API replies and usage. They are separate from the Agent's internal review history.
- `version2_gpt41mini/configs/` and `agent_b/config.json` preserve workflow settings. Credentials are supplied through environment variables.

For the direct Qwen translation baseline, `full.jsonl` contains the first 115 successful translations and `remaining.jsonl` contains the other 85. Together they support the final 200-row CSV. The initial malformed pilot reply and a redundant five-row retry have been removed from the submission copy.

## Earlier experiments

The early Codex translation and generation outputs remain under [translation/gpt6_luna](evaluation/translation/gpt6_luna/) and [generation/gpt_codex](evaluation/generation/gpt_codex/). These support the historical analyses in [evaluation/notes](../evaluation/notes/). Their model labels come from the original conversation notes, without independently recorded serving identifiers. They are separate from the automated GPT-4.1 mini experiments.

Two development examples are retained for the Group Report's iteration analysis.

- [Translation review and revision pilot](evaluation/translation/agentic_workflow/pilot10_three_categories_20261228_retry/) contains ten inputs, drafts, review feedback, revision attempts, and unresolved statuses. Dictionary support was not configured in that early run. These are development results.
- [Generation parsing failure](evaluation/generation/agentic_workflow/shopping_pilot_20261228/) preserves the raw generation response, response metadata, and the available setup records. This run did not produce a valid final corpus. Its `records.jsonl` is incomplete, so inspect the separate debug response when analysing the parsing failure.

Routine API smoke tests, additional shopping retries, other incomplete local runs, and Web UI trial outputs have been omitted from the submission copy.

## Availability of Qwen Agent results

The complete Qwen Agent experiments were run by another team member. Their final outputs and full execution records are not included in this local snapshot. The incomplete local `agent_qwen3_8b_4bit/` trial has been removed. Qwen Agent figures quoted from the Group Report need the corresponding teammate-produced artifacts for independent verification.

New local runs may create additional directories. Keep the run identity and settings with each result, and distinguish them from the experiments listed here.
