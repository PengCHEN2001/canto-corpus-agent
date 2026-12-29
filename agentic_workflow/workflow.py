"""Main Separate workflow: prepare seeds, generate Cantonese, then translate."""

from collections import Counter
from hashlib import sha256
from pathlib import Path

from evaluation.eval_code.common import indexed, read_csv

from .common import create_run_dir, index_by_id, load_grouped_csv
from .config import ExperimentConfig, SEED_REQUIRED
from .corpus_translation import translate_generated_yue
from .generation import YueGenerationResult, generate_yue_topics
from .llm import ChatClient
from .planning import PlannedCallError, _planned_call, parse_scenario_plan, plan_topics
from .schemas import TraceWriter, write_csv, write_json

YUE_FIELDS = ("id", "topic", "subtopic", "seed_ids", "yue", "model_name")
AGENT_FIELDS = ("pair_id", "topic", "yue", "cmn")
FAILED_FIELDS = ("pair_id", "topic", "yue", "translation_status", "review_status", "failure_reason")


def _prepare_seeds(config, run_dir):
    directory = run_dir / "seeds"
    path = directory / "seed_corpus.csv"
    if config.seed_corpus is None:
        from seed_fabrication.fabric_seed_corpus import build_seed_corpus, export_seed_corpus

        rows, metadata = build_seed_corpus(
            topics=list(config.topics), seed_size=len(config.topics) * config.seeds_per_topic, **config.retrieval,
        )
        export_seed_corpus(rows, metadata, output_dir=directory)
    else:
        source = config.seed_corpus
        rows = read_csv(source, SEED_REQUIRED)
        fields = tuple(rows[0]) if rows else SEED_REQUIRED
        rows = [row for row in rows if row["target_topic"] in config.topics]
        indexed(rows, "id", source)
        if any(not row["yue"].strip() for row in rows):
            raise ValueError(f"{source}: frozen seeds require nonempty yue")
        write_csv(path, rows, fields)
        counts = Counter(row["target_topic"] for row in rows)
        write_json(directory / "metadata.json", {
            "mode": "frozen", "source": str(source), "actual_size": len(rows),
            "topics": [{"keyword": topic, "actual_size": counts[topic]} for topic in config.topics],
        })
    return load_grouped_csv(path, "target_topic")


def _export_pairs(run_dir, generated, translated, error):
    pairs, failed = [], []
    for row in generated:
        result = translated.get(row["id"], {})
        pair = {"pair_id": row["id"], "topic": row["topic"], "yue": row["yue"]}
        if pair["yue"].strip() and result.get("cmn", "").strip():
            pairs.append({**pair, "cmn": result["cmn"]})
        else:
            failed.append({**pair, "translation_status": result.get("translation_status", "failed"),
                           "review_status": result.get("review_status", "not_translated"),
                           "failure_reason": result.get("failure_reason") or error or "Missing or empty translation"})
    write_csv(run_dir / "agent.csv", pairs, AGENT_FIELDS)
    write_csv(run_dir / "failed_pairs.csv", failed, FAILED_FIELDS)
    return pairs


def _counts(requested, generated, exported):
    return {"requested_pairs": requested, "generated_yue": generated, "generation_deficit": requested - generated,
            "nonempty_translations": exported, "translation_failures": generated - exported,
            "translation_deficit": generated - exported, "exported_pairs": exported,
            "final_deficit": requested - exported, "completion_rate": exported / requested}


def run_agent(config, output_dir=None, client=None, *, on_generated=None):
    """Run Separate generation and return counts and artifact paths for this run."""
    config = ExperimentConfig.from_dict(config.to_dict() if isinstance(config, ExperimentConfig) else config)
    requested_pairs = sum(target for _, target in config.topic_targets)
    run_dir = create_run_dir(output_dir)
    trace = TraceWriter(run_dir / "records.jsonl")
    snapshot = config.to_dict()
    write_json(run_dir / "config.json", snapshot)
    trace.write({"record_type": "config", "config": snapshot})

    seed_groups, plans, planning_errors, translated = {}, {}, {}, {}
    generated = YueGenerationResult([], [], [])
    error = None
    stage = "setup"
    try:
        if client is None:
            config.check_model_endpoint()
            client = ChatClient.from_mapping(config.model)
        stage = "seed_preparation"
        seed_groups = _prepare_seeds(config, run_dir)
        for topic in config.topics:
            count = len(seed_groups.get(topic, ()))
            if not count or (config.seeds_per_topic is not None and count < config.seeds_per_topic):
                trace.write({"stage": stage, "topic": topic, "level": "warning", "seed_count": count,
                             "reason": "insufficient_seeds" if count else "no_seeds"})

        stage = "scenario_plan"
        model_options = {"temperature": config.model["temperature"], "max_tokens": config.model["max_tokens"]}

        def request_plan(topic, target, prompt):
            _, response = _planned_call(
                trace, topic, stage, client, prompt, lambda content: parse_scenario_plan(content, target),
                **model_options, context={"target_pairs": target},
            )
            return response.content

        for current_topic, target in config.topic_targets:
            if not seed_groups.get(current_topic):
                continue
            try:
                plan = plan_topics([(current_topic, target)], request_plan)
                plans[current_topic] = plan[current_topic.strip()]
            except PlannedCallError as exc:
                planning_errors[current_topic] = str(exc)
        write_json(run_dir / "scenario_plans.json", plans)

        stage = "yue_generation"
        if plans:
            generated = generate_yue_topics(
                plans, seed_groups, client, trace=trace, on_generated=on_generated, **config.generation, **model_options,
            )
        write_csv(run_dir / "generated_yue.csv", generated.rows, YUE_FIELDS)
        rejected = Counter()
        for scenario in generated.scenario_summaries:
            rejected.update(scenario["rejected_counts"])
        write_json(run_dir / "generation_summary.json", {
            "topic_summaries": generated.topic_summaries, "scenario_summaries": generated.scenario_summaries,
            "candidate_count": sum(item["candidate_count"] for item in generated.scenario_summaries),
            "rejected_counts": dict(rejected),
            "requested_count": requested_pairs, "accepted_count": len(generated.rows),
            "missing_count": requested_pairs - len(generated.rows),
        })

        stage = "translation"
        if generated.rows:
            result = translate_generated_yue(generated, config.translation, output_dir=run_dir / "translation", client=client)
            translated = index_by_id(result.rows, [row["id"] for row in generated.rows], "final translations")
    except (OSError, ValueError, TypeError, KeyError, IndexError, AttributeError, ImportError, RuntimeError) as exc:
        error = {"stage": stage, "message": str(exc)}
        trace.write({**error, "status": "failed"})

    pairs = _export_pairs(run_dir, generated.rows, translated, error["message"] if error else None)
    generated_counts = Counter(row["topic"] for row in generated.rows)
    exported_counts = Counter(row["topic"] for row in pairs)
    by_topic = []
    for topic, target in config.topic_targets:
        seeds = len(seed_groups.get(topic, ()))
        counts = _counts(target, generated_counts[topic], exported_counts[topic])
        reason = None
        if error and error["stage"] in {"setup", "seed_preparation"}:
            reason = error["stage"] + "_failed"
        elif not seeds:
            reason = "no_seeds"
        elif topic in planning_errors:
            reason = "planning_failed"
        elif error and counts["final_deficit"]:
            reason = error["stage"] + "_failed"
        elif counts["generation_deficit"]:
            reason = "generation_target_not_met"
        elif counts["translation_failures"]:
            reason = "translation_incomplete"
        by_topic.append({
            "topic": topic, "requested_seeds": config.seeds_per_topic, "retrieved_seeds": seeds,
            "seed_warning": "partial_seed_coverage" if seeds and config.seeds_per_topic and seeds < config.seeds_per_topic else None,
            "status": "completed" if not counts["final_deficit"] else "partial" if exported_counts[topic]
                      else "skipped" if reason == "no_seeds" else "failed",
            "reason": reason, "planning_error": planning_errors.get(topic), **counts,
        })
    paths = {
        "config": "config.json", "records": "records.jsonl", "seed_corpus": "seeds/seed_corpus.csv",
        "seed_metadata": "seeds/metadata.json", "scenario_plans": "scenario_plans.json",
        "generated_yue": "generated_yue.csv", "generation_summary": "generation_summary.json",
        "translation": "translation", "translation_status": "translation/final_status.csv",
        "agent_csv": "agent.csv", "failed_pairs": "failed_pairs.csv", "summary": "summary.json",
    }
    counts = _counts(requested_pairs, len(generated.rows), len(pairs))
    artifacts = {key: name for key, name in paths.items() if key == "summary" or (run_dir / name).exists()}
    summary = {
        "run_dir": str(run_dir), "status": "completed" if not counts["final_deficit"] else "partial" if pairs else "failed",
        "requested_topics": list(config.topics), "processed_topics": [topic for topic in config.topics if exported_counts[topic]],
        "requested_seeds": len(config.topics) * config.seeds_per_topic if config.seeds_per_topic is not None else None,
        "retrieved_seeds": sum(len(rows) for rows in seed_groups.values()), "seed_mode": "frozen" if config.seed_corpus else "dynamic",
        "topics": by_topic, "error": error, **counts, "artifacts": artifacts,
    }
    write_json(run_dir / "summary.json", summary)
    trace.write({"record_type": "artefact_index", "artifacts": artifacts, "sha256": {
        key: sha256((run_dir / artifacts[key]).read_bytes()).hexdigest()
        for key in ("seed_corpus", "scenario_plans", "agent_csv") if key in artifacts
    }})
    return summary
