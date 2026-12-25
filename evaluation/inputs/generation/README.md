# Shared generation inputs

The fixed task is three topics, ten Cantonese seeds per topic, and fifty requested new Cantonese–Simplified Written Chinese pairs per topic.

`seed_corpus.csv` and `metadata.json` were exported by the existing seed builder. `prompts.json` contains the exact Chinese generation prompts. `prepare_generation.py` reproduces the selection from the same corpus snapshot. Generation input includes only the ten relevant Cantonese seed texts and topic instructions.

The theme IDs were supplied explicitly because topic embeddings were unavailable. Sampling uses seed 42 and excludes the held-out translation sources using the existing builder's normalization. Two travel-category seeds (source IDs 696 and 769) concern hospital and hairdresser activities. This topic-label noise was retained and shared across systems.

The initial outputs are under `runs/evaluation/generation/qwen3_8b_4bit/` and `runs/evaluation/generation/gpt_codex/`. Qwen uses the local MLX four-bit Qwen3-8B with thinking disabled and temperature 0. GPT output is produced directly by the current Codex conversation model (GPT-6.1 as identified to the assistant). Its reasoning effort and token usage were not independently measured. It has access to the project conversation context, so this is a contextual baseline rather than an isolated API run.
