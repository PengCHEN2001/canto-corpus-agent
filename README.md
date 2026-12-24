# Parallel Corpus Creation & Data Augmentation

**Agentic ML for Low-Resource Languages**

A course project for *AI Agents*, M2 Computational Linguistics, Université Paris Cité.

## Overview

This project explores the use of AI agents to automatically create and augment parallel corpora for low-resource languages -- Written Colloquial Cantonese and Standard Written Chinese (Mandarin-based).

The system aims to generate diverse Cantonese sentences from a small seed corpus, translate them into Written Chinese, and construct parallel data that could support downstream language tasks.

## Planned Workflow

1. **Seed Corpus Preparation** — Organize existing linguistic resources by topic.
2. **Data Augmentation** — Generate diverse sentences in the low-resource language.
3. **Back-translation** — Translate generated sentences into Written Chinese.
4. **Validation & Refinement** — Validate, filter, and refine generated sentence pairs.
5. **Parallel Corpus Export** — Save the generated parallel corpus.

A web interface will allow users to select topics and specify the number of sentence pairs to generate.

## Evaluation

We plan to compare three approaches:

- GPT-5 — Direct Generation
- Qwen3 — Direct Generation
- Agentic Workflow

The initial evaluation will focus on:

- Semantic Adequacy
- Cantonese Authenticity
- Duplicate Rate
- Topic Relevance / Coverage

## Status

Work in progress. The agent architecture, augmentation methods, and evaluation setup are under development.
