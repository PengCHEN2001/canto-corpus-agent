# Error analysis of the direct generation baselines

Historical experiment record. This file describes the early metric pilots or Qwen/Codex baselines. For current experiments and commands, see the [evaluation guide](../README.md) and [protocol](../eval_protocol.md). Saved scores and qualitative findings below refer to those earlier runs.

The two baselines received the same three topics and ten fixed seeds per topic, with a target of fifty new pairs per topic. A Codex assistant read the 150 distinct GPT pairs and the 57 distinct valid Qwen pairs with their topic labels. The original notes label the reviewing model as GPT-6.2, without an independently recorded serving identifier. Representative cases were then matched by ID to the existing Qwen Judge scores. Whole-corpus counts come from the original CSVs and retain repeated rows. The review was qualitative, with generator identities visible and no human annotations. The GPT generator was an earlier Codex conversation model with access to project context. See [baseline conditions](generation_baseline_observations.md).

## Repetition and coverage within topics

| Measure | GPT in Codex | Local Qwen3-8B-4bit |
|---|---:|---:|
| Complete pairs out of 150 outputs | 150 | 148 |
| Distinct valid Cantonese sources | 150 | 57 |
| Exact source duplicate rate among complete pairs | 0% | 61.49% |
| Character Distinct-2 / Distinct-3 | 0.7815 / 0.9464 | 0.1924 / 0.2410 |
| Valid shopping sources starting with “呢个 … 有冇” | 1/50 | 49/49 |
| Distinct valid travel sources | 50/50 | 8/49 |

Both systems produced pairs under all three topic labels. The difference is in the range of situations within each topic. Qwen shopping centers on appliance features. The opening pattern was counted with `^呢个[^，。？！、\s]+有冇`, a narrow check for this observed template. Qwen's `shopping_20` and `shopping_31` both ask about automatic refilling of a kettle, with essentially the same target meaning. Qwen travel includes five distinct pairs that each occur eight times, accounting for 40 of its 49 complete travel pairs.

GPT shopping includes product questions, returns, checkout, coupons and delivery. Its travel examples include ticket booking, transfers, airport baggage and road safety. Dining includes reservations, allergies, order corrections and splitting the bill. GPT also uses turns involving quantities and timing, such as “六点三个字” → “六点十五分” (`travel_11`). These are observed examples of breadth. Character Distinct-n measures surface variation, and the review used no predefined inventory or formal measure of subtopic coverage. How easy the pairs are to translate was not tested.

## Representative sentence issues

| Generator and ID | Observation | Dimension |
|---|---|---|
| Qwen `shopping_23` | “吹发唔伤害” sounds awkward as written colloquial Cantonese, and “吹头发不伤害” leaves the object of “伤害” unstated. The intended wording is approximately “吹头发时不伤发”. | Cantonese authenticity and Chinese fluency |
| Qwen `travel_46` | The target retains “去睇戏”. “去看电影” would express the meaning in the target variety. | Chinese fluency and target variety |
| Qwen `dining_02` | “你哋点左几样嘢？” asks how many items were ordered on its most direct reading. “你们点了些什么？” instead asks which items were ordered. | Semantic adequacy |
| GPT `travel_19` | “行去酒店门口” becomes “到酒店门口”, dropping the explicit instruction to go on foot. | Semantic adequacy, minor omission |
| GPT `travel_17` | “这辆出租车装不装得下？” follows a mention of passengers and luggage. A more natural Chinese rendering asks whether the three people can fit and whether there is room for the two suitcases. | Chinese fluency, minor awkwardness |

These are selected examples. Qwen's question about scheduling a rice cooker (`shopping_02`) and its order of fish balls and rice noodle rolls (`dining_10`) also illustrate straightforward, usable pairs. Casual style and ordinary vocabulary shared by both varieties are acceptable.

## What the Qwen Judge missed

Every case in the table received all four scores of 5. A literal search of complete targets found 23 Qwen rows containing “睇戏”, “睇展览” or “返工” (7, 8 and 8 rows respectively, comprising three distinct pairs). All 23 received a Chinese fluency score of 5. This is a count for those three strings only. The identical pair under `travel_10` and `travel_16` received topic scores of 5 and 4. In `travel_31`, the Judge described a sentence about taking the metro to an exhibition as being about dining. These observations show missed issues and inconsistent grading. The same Qwen model judged both sets and generated one of them. The run does not isolate a preference for its own outputs.

## What the agent can address

| Observed issue | Workflow change | How to check it |
|---|---|---|
| Two Qwen rows lack the expected source field | Validate required fields before adding pairs to the corpus, and request replacements for invalid rows. | Count complete rows and report any shortfall per topic. |
| Exact repeats and narrowly repeated scenarios | Generate in batches, reject exact repeats, and give the next batch specific subtopics and sentence types still missing. Use near-duplicate matches for review so that meaningful differences in numbers or polarity can be retained. | Compare valid unique yield, duplicate rate and Distinct-n on the same task. Document representative subtopics with a shared set of labels before claiming improved coverage. |
| Awkward source, residual Cantonese and meaning loss | Check the Cantonese source and Chinese target separately, flag clear source-variety terms in the target for review, and ask for targeted revisions that preserve details such as quantities, questions and movement. | Review matched examples before and after revision, including examples the workflow accepted. |

Judge reliability belongs to the evaluation setup. Keep the existing scores as experimental evidence, and compare the agent and baselines on a small balanced sample reviewed by Cantonese speakers using the same rubric and hidden system labels. For workflow attribution, comparing Qwen with and without the agent on the same seeds and output target also keeps the underlying generator fixed.
