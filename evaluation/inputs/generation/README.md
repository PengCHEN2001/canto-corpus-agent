# Shared generation inputs

The fixed experiment uses three topics, with ten Cantonese seeds and a target of 50 new Cantonese–simplified Standard Written Chinese pairs per topic.

- `购物` means shopping.
- `出行` means travel.
- `就餐` means dining.

`seed_corpus.csv` contains the 30 frozen seeds. `metadata.json` records their selection. `prompts.json` contains the exact Chinese prompts used by the direct generation baselines. Each prompt includes only the ten relevant Cantonese seed texts and topic instructions. The Agent uses the same seed snapshot and output targets with its own planning, generation, and translation prompts.

The seed builder used random seed 42 and explicit Life Scenarios category IDs because topic embeddings were unavailable when the inputs were frozen. It excluded held-out translation sources using the builder's normalization. Two travel-category seeds (source IDs 696 and 769) concern hospital and hairdresser activities. This topic-label noise was retained and shared across systems. `prepare_generation.py` can reproduce selection from the same corpus snapshot. The bundled CSV and prompts are the fixed inputs for the saved experiments.

The early direct outputs are under `runs/evaluation/generation/qwen3_8b_4bit/` and `runs/evaluation/generation/gpt_codex/`. The Qwen run used MLX four-bit Qwen3-8B on an Apple Silicon Mac, with temperature 0 and thinking recorded as disabled. The original notes label the Codex generation model as GPT-6.1, without an independently recorded serving identifier. Its conversation context, reasoning effort, and unmeasured token usage make it an exploratory baseline.

Later GPT-4.1 mini direct and Agent experiments reuse these inputs. The API baseline makes one direct 50-pair request per topic. The Agent plans scenarios, generates and filters Cantonese, then translates accepted sources through its review and revision workflow. New experiment directories are selected when running the scripts. See the [evaluation guide](../../README.md) for commands and the [protocol](../../eval_protocol.md) for comparison rules.
