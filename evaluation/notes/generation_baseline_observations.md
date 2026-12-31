# Generation baseline observations

Historical experiment record. This file describes the early metric pilots or Qwen/Codex baselines. For current experiments and commands, see the [evaluation guide](../README.md) and [protocol](../eval_protocol.md). Saved scores and qualitative findings below refer to those earlier runs.

The shared inputs are shopping, travel, and dining, with ten fixed Cantonese seeds and fifty requested new parallel pairs per topic. Seed sampling and exact Chinese prompts are recorded in [`inputs/generation/`](../inputs/generation/README.md). Each Qwen topic was generated in a single request with temperature 0 and thinking disabled. GPT pairs were written by the Codex conversation model used at the time using the shared task and seeds. The GPT run has project context and is not an isolated API baseline. The original notes label the generation model as GPT-6.1, without an independently recorded serving identifier; this generation run is separate from the earlier GPT-6 Luna translation results.

| System | Returned rows | Schema-valid rows | Unique Cantonese sentences among valid rows | Exact duplicate rate |
|---|---:|---:|---:|---:|
| GPT in Codex | 150 | 150 | 150 | 0% |
| Qwen3-8B-4bit | 150 | 148 | 57 | 61.49% |

| Qwen topic | Valid rows | Unique Cantonese sentences | Duplicate rate |
|---|---:|---:|---:|
| Shopping | 49 | 31 | 36.73% |
| Travel | 49 | 8 | 83.67% |
| Dining | 50 | 18 | 64.00% |

Qwen wrote `y帆` in place of `yue` for shopping_03 and `y従` for travel_03. The raw responses retain those fields. Export leaves the missing expected field empty and reports those two records as invalid. The first export failed because of these unknown fields; the exporter was corrected and the CSV rebuilt from the stored responses without another model call.

No valid source sentence exactly copies a shared seed under NFC normalization and trimming. This check does not capture near-copies. Full-corpus character Distinct-2/3 are 0.7815/0.9464 for GPT and 0.1924/0.2410 for Qwen, on 150 and 148 valid rows respectively. Corpus size and sentence length affect this comparison.

Qwen travel repeats “地铁到站后，记得睇下站内地图，唔好走错方向！” eight times. The shopping output concentrates on questions about appliance functions. Some Qwen translations retain Cantonese, for example “返工的路，我们走这条街，不要走另一条！”. A complete exploratory Qwen Judge run is documented in `generation_judge_observations.md`; its scores show poor discrimination and are not calibrated by human review.

The three Qwen requests took about 522 seconds in total, excluding server startup. Temperature, quantization, output length, and seed choice are part of these conditions. Improvements should be measured on this same input snapshot before drawing broader conclusions.

For the agent, these results motivate schema validation, exact and near-duplicate checks, tracking valid unique output against the requested quota, and generating additional examples after identifying topic or sentence-pattern gaps. Revision should also check Cantonese remaining in the Chinese translation. Retain the direct baseline results when evaluating the effect of those tools.
