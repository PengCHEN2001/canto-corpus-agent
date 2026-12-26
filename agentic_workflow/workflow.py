import json
from pathlib import Path

from evaluation.eval_code.common import normalize
from evaluation.eval_code.judge import DIMENSIONS

from .common import (
    index_by_id,
    is_near_duplicate,
    render_prompt,
)
from .llm import ChatClient, as_list, parse_json
from .schemas import write_csv


def _translate_items(items, system_config, client):
    prompt = render_prompt("translation_v1.md", items=json.dumps(items, ensure_ascii=False))
    response = client.complete(
        [{"role": "user", "content": prompt}],
        temperature=system_config.get("translation_temperature", 0),
        max_tokens=system_config.get("max_tokens", 8000),
    )
    translated = index_by_id(
        as_list(parse_json(response.content)),
        [item["id"] for item in items],
        "translation response",
    )
    translations = {item_id: item.get("cmn", "") for item_id, item in translated.items()}
    return translations, response


def _trace(trace, run_dir, corpus_id, topic, stage, attempt, inputs, outputs, response=None):
    record = {
        "run_id": run_dir.name,
        "corpus_id": corpus_id,
        "topic": topic,
        "stage": stage,
        "attempt": attempt,
        "input": inputs,
        "output": outputs,
    }
    if response is not None:
        record.update({
            "model": response.model,
            "usage": response.usage,
            "latency_seconds": response.latency_seconds,
        })
    trace.write(record)


def _pair(corpus_id, topic_index, index, topic, source_rows, yue, cmn,
          source_type, source_id, source_system, model_name, prompt_version, architecture_version):
    return {
        "pair_id": f"{corpus_id.upper()}-t{topic_index + 1:02d}-{index + 1:03d}",
        "topic": topic,
        "seed_ids": ";".join(row["id"] for row in source_rows) if source_type == "synthetic" else "",
        "source_type": source_type,
        "source_id": source_id,
        "yue": yue,
        "cmn": cmn,
        "source_system": source_system,
        "model_name": model_name,
        "prompt_version": prompt_version,
        "architecture_version": architecture_version,
        "status": "accepted",
        "error_codes": "",
    }


def _rule_errors(pairs, seed_keys, threshold, check_duplicates=True):
    errors = {pair["pair_id"]: [] for pair in pairs}
    seen = []
    for pair in pairs:
        pair_errors = errors[pair["pair_id"]]
        yue = normalize(pair["yue"])
        if not yue:
            pair_errors.append("missing_yue")
        if not normalize(pair["cmn"]):
            pair_errors.append("missing_cmn")
        if not yue:
            continue
        if check_duplicates:
            if yue in seed_keys:
                pair_errors.append("seed_copy")
            if yue in seen:
                pair_errors.append("duplicate_yue")
            elif any(is_near_duplicate(yue, previous, threshold) for previous in seen):
                pair_errors.append("near_duplicate_yue")
        seen.append(yue)
    return errors


def _validate_pairs(pairs, source_rows, source_type, config, client, system_config, trace, run_dir,
                    corpus_id, topic, attempt):
    seed_keys = {normalize(row["yue"]) for row in source_rows} if source_type == "synthetic" else set()
    rule_errors = _rule_errors(
        pairs, seed_keys, config.near_duplicate_threshold,
        check_duplicates=source_type == "synthetic",
    )
    complete = [pair for pair in pairs if pair["yue"].strip() and pair["cmn"].strip()]
    results = {}
    response = None
    if complete:
        items = [{"id": pair["pair_id"], "yue": pair["yue"], "cmn": pair["cmn"]} for pair in complete]
        prompt = render_prompt("validation_v1.md", topic=topic, items=json.dumps(items, ensure_ascii=False))
        response = client.complete(
            [{"role": "user", "content": prompt}],
            temperature=system_config.get("validation_temperature", 0),
            max_tokens=system_config.get("max_tokens", 8000),
        )
        parsed = as_list(parse_json(response.content))
        results = index_by_id(
            parsed,
            [pair["pair_id"] for pair in complete],
            "validation response",
        )

    for pair in pairs:
        errors = list(rule_errors[pair["pair_id"]])
        result = results.get(pair["pair_id"])
        if pair["yue"].strip() and pair["cmn"].strip():
            scores = result.get("scores", {})
            for dimension in DIMENSIONS:
                if source_type == "real" and dimension in ("cantonese_authenticity", "topic_relevance"):
                    continue
                if scores.get(dimension, 0) < config.validation_threshold:
                    errors.append(f"low_{dimension}")
            issues = result.get("issues", [])
            if source_type == "synthetic":
                errors.extend([issues] if isinstance(issues, str) else issues)
        pair["error_codes"] = ";".join(dict.fromkeys(errors))
        pair["status"] = "accepted" if not errors else "needs_revision"

    if response is not None:
        _trace(
            trace, run_dir, corpus_id, topic, "validation", attempt,
            {"topic": topic, "pairs": complete}, results, response,
        )
    return pairs


def _agent_topic(corpus_id, topic_index, topic, source_rows, config, system_config,
                 client, trace, run_dir):
    source_system = system_config.get("label", "agentic_workflow")
    source_type = config.source_type
    metadata = {
        "source_system": source_system,
        "prompt_version": "agent_v1" if source_type == "synthetic" else "agent_real_v1",
        "architecture_version": config.architecture_version,
    }
    if source_type == "synthetic":
        generation_prompt = render_prompt(
            "cantonese_generation_v1.md",
            topic=topic,
            seeds=json.dumps([row["yue"] for row in source_rows], ensure_ascii=False),
            count=config.pairs_per_topic,
        )
        response = client.complete(
            [{"role": "user", "content": generation_prompt}],
            temperature=system_config.get("temperature", 0.7),
            max_tokens=system_config.get("max_tokens", 8000),
        )
        generated = as_list(parse_json(response.content))
        yue_items = []
        for index, item in enumerate(generated):
            yue = item.get("yue", "") if isinstance(item, dict) else str(item)
            yue_items.append({"id": f"t{topic_index + 1:02d}-{index + 1:03d}", "yue": yue})
        _trace(
            trace, run_dir, corpus_id, topic, "cantonese_generation", 1,
            {"topic": topic, "seed_ids": [row["id"] for row in source_rows], "count": config.pairs_per_topic},
            yue_items, response,
        )
    else:
        yue_items = [
            {"id": f"t{topic_index + 1:02d}-{index + 1:03d}", "yue": row["yue"]}
            for index, row in enumerate(source_rows)
        ]
        _trace(
            trace, run_dir, corpus_id, topic, "real_source_load", 1,
            {"topic": topic, "source_count": len(yue_items)}, yue_items,
        )

    translations, response = _translate_items(yue_items, system_config, client)
    _trace(
        trace, run_dir, corpus_id, topic, "translation", 1,
        {"items": yue_items}, translations, response,
    )

    pairs = []
    for index, item in enumerate(yue_items):
        pair = _pair(
            corpus_id, topic_index, index, topic, source_rows, item["yue"],
            translations.get(item["id"], ""), source_type=source_type,
            source_id="" if source_type == "synthetic" else source_rows[index]["id"],
            model_name=response.model, **metadata,
        )
        pairs.append(pair)

    pairs = _validate_pairs(
        pairs, source_rows, source_type, config, client, system_config, trace, run_dir,
        corpus_id, topic, 1,
    )
    for attempt in range(2, config.max_revisions + 2):
        failed = [pair for pair in pairs if pair["status"] != "accepted"]
        if not failed:
            break
        previous_failed = len(failed)
        revision_items = [
            {key: pair[key] for key in ("pair_id", "yue", "cmn", "error_codes")}
            for pair in failed
        ]
        accepted_yue = [pair["yue"] for pair in pairs if pair["status"] == "accepted"]
        revision_name = "revision_v1.md" if source_type == "synthetic" else "translation_revision_v1.md"
        revision_prompt = render_prompt(
            revision_name,
            topic=topic,
            items=json.dumps(revision_items, ensure_ascii=False),
            accepted_yue=json.dumps(accepted_yue, ensure_ascii=False),
        )
        response = client.complete(
            [{"role": "user", "content": revision_prompt}],
            temperature=system_config.get("revision_temperature", 0.3),
            max_tokens=system_config.get("max_tokens", 8000),
        )
        revised = index_by_id(
            as_list(parse_json(response.content)),
            [pair["pair_id"] for pair in failed],
            "revision response",
        )
        _trace(
            trace, run_dir, corpus_id, topic, "revision", attempt - 1,
            {"topic": topic, "pairs": revision_items}, revised, response,
        )
        for pair in pairs:
            update = revised.get(pair["pair_id"])
            if update:
                if source_type == "synthetic":
                    pair["yue"] = update.get("yue", pair["yue"])
                pair["cmn"] = update.get("cmn", pair["cmn"])
                pair["model_name"] = response.model
        pairs = _validate_pairs(
            pairs, source_rows, source_type, config, client, system_config, trace, run_dir,
            corpus_id, topic, attempt,
        )
        if sum(pair["status"] != "accepted" for pair in pairs) >= previous_failed:
            break

    for pair in pairs:
        if pair["status"] != "accepted":
            pair["status"] = "rejected"
    return pairs


def _run_real_direct(config, corpus_id, system_config, run_dir, trace, source_groups, client):
    rows = []
    for topic_index, topic in enumerate(config.topics):
        source_rows = source_groups[topic]
        items = [
            {"id": f"t{topic_index + 1:02d}-{index + 1:03d}", "yue": row["yue"]}
            for index, row in enumerate(source_rows)
        ]
        translations, response = _translate_items(items, system_config, client)
        _trace(
            trace, run_dir, corpus_id, topic, "direct_translation", 1,
            {"topic": topic, "items": items}, translations, response,
        )
        for index, item in enumerate(items):
            pair = _pair(
                corpus_id, topic_index, index, topic, source_rows, item["yue"],
                translations.get(item["id"], ""), source_type="real", source_id=source_rows[index]["id"],
                source_system=system_config.get("label", "direct"),
                model_name=response.model,
                prompt_version="direct_translation_v1",
                architecture_version=config.architecture_version,
            )
            if not pair["cmn"].strip():
                pair["status"] = "invalid"
                pair["error_codes"] = "missing_cmn"
            rows.append(pair)
    return rows


def run_direct(config, corpus_id, system_config, run_dir, trace, source_groups, client=None):
    client = client or ChatClient.from_mapping(system_config)
    if config.source_type == "real":
        return _run_real_direct(
            config, corpus_id, system_config, run_dir, trace, source_groups, client,
        )
    rows = []
    for topic_index, topic in enumerate(config.topics):
        source_rows = source_groups[topic]
        prompt = render_prompt(
            "direct_generation_v1.md",
            topic=topic,
            seeds=json.dumps([row["yue"] for row in source_rows], ensure_ascii=False),
            count=config.pairs_per_topic,
        )
        response = client.complete(
            [{"role": "user", "content": prompt}],
            temperature=system_config.get("temperature", 0.7),
            max_tokens=system_config.get("max_tokens", 8000),
        )
        generated = as_list(parse_json(response.content))
        _trace(
            trace, run_dir, corpus_id, topic, "direct_generation", 1,
            {"topic": topic, "seed_ids": [row["id"] for row in source_rows], "count": config.pairs_per_topic},
            generated, response,
        )
        for index, item in enumerate(generated):
            yue = item.get("yue", "") if isinstance(item, dict) else str(item)
            cmn = item.get("cmn", "") if isinstance(item, dict) else ""
            pair = _pair(
                corpus_id, topic_index, index, topic, source_rows, yue, cmn,
                source_type="synthetic", source_id="",
                source_system=system_config.get("label", "direct"),
                model_name=response.model,
                prompt_version="direct_generation_v1",
                architecture_version=config.architecture_version,
            )
            if not yue.strip() or not cmn.strip():
                pair["status"] = "invalid"
                pair["error_codes"] = "missing_yue_or_cmn"
            rows.append(pair)
    return rows


def run_agent(config, corpus_id, system_config, run_dir, trace, source_groups, client=None):
    client = client or ChatClient.from_mapping(system_config)
    rows = []
    for topic_index, topic in enumerate(config.topics):
        rows.extend(_agent_topic(
            corpus_id, topic_index, topic, source_groups[topic], config,
            system_config, client, trace, run_dir,
        ))
    return rows


def write_outputs(run_dir, corpus_id, rows):
    raw_path = run_dir / "raw" / f"corpus_{corpus_id}.csv"
    final_path = run_dir / f"corpus_{corpus_id}.csv"
    accepted = [row for row in rows if row["status"] == "accepted"]
    write_csv(raw_path, rows)
    write_csv(final_path, accepted)
    return {
        "corpus_id": corpus_id,
        "raw_path": str(raw_path.relative_to(run_dir)),
        "corpus_path": str(final_path.relative_to(run_dir)),
        "raw_rows": len(rows),
        "final_rows": len(accepted),
    }
