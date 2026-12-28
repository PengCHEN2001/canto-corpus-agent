# Separate generation and translation

The main `run` command and `workflow.run_agent()` execute this pipeline:

1. Prepare one seed corpus for all topics using the existing retrieval,
   allocation, and deduplication rules, or snapshot a frozen seed CSV.
2. Ask the model for scenarios only for topics with seeds. Validate each plan
   against the per-topic target. Two failed attempts skip the topic, without
   reducing the requested total.
3. Generate Cantonese only, using the existing rule-based filters and bounded
   scenario and topic top-ups. Persist accepted sources with stable IDs. Do
   not run a Cantonese authenticity or relevance judge in this stage.
4. Translate accepted sources through the existing batched draft, review,
   dictionary-assisted revision, recheck, and completeness repair workflow.
5. Join by source ID and export nonempty pairs. Keep unresolved linguistic
   reviews in the translation artifacts, and list sources without usable
   translations separately. Report seed, generation, and translation deficits.

Only quantities determine completion. There is no cross-stage regeneration to
fill a translation deficit. Linguistic quality is assessed separately by the
existing evaluation tools. See [v2](v2.md) for the suspended Joint workflow.
