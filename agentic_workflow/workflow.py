import json

from evaluation.eval_code.common import normalize
from evaluation.eval_code.judge import DIMENSIONS

from .common import index_by_id, is_near_duplicate, render_prompt
from .llm import ChatClient, as_list, parse_json
from .planning import batch_prompt, parse_scenario_plan, scenario_prompt
from .schemas import PAIR_FIELDS, write_csv


SOURCE_ERRORS = {
    "missing_yue",
    "seed_copy",
    "duplicate_yue",
    "near_duplicate_yue",
    "low_cantonese_authenticity",
    "low_topic_relevance",
}
CRITICAL_ERROR_TYPES = {
    "negation",
    "number_time",
    "question",
    "movement",
    "entity",
    "modality",
}


class PlannedCallError(ValueError):
    pass


def _trace(trace, run_dir, topic, stage, attempt, inputs, outputs, response=None):
    record = {
        "run_id": run_dir.name,
        "corpus_id": "c",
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


def _planned_call(trace, topic, stage, client, prompt, parser, *,
                  temperature, max_tokens, context):
    """Keep the original response even when the JSON or schema is invalid."""
    for attempt in (1, 2):
        response = None
        request_prompt = prompt
        if attempt == 2:
            request_prompt += "\n上次没有返回符合要求的结果。请重新核对数量、字段和 JSON 格式。"
        try:
            response = client.complete(
                [{"role": "user", "content": request_prompt}],
                temperature=temperature, max_tokens=max_tokens,
            )
            result = parser(response.content)
            error = None
        except (OSError, ValueError, TypeError, KeyError, AttributeError) as exc:
            result = None
            error = f"{type(exc).__name__}: {exc}"
        record = {"topic": topic, "stage": stage, "attempt": attempt, "input": context,
                  "prompt": request_prompt, "output": result, "error": error}
        if response is not None:
            record.update(raw_response=response.content, model=response.model,
                          usage=response.usage, latency_seconds=response.latency_seconds)
        trace.write(record)
        if error is None:
            return result, response
    raise PlannedCallError(f"{topic}: {stage} failed after two attempts: {error}")


def _pair(topic_index, index, topic, seeds, yue, cmn, model_name, config):
    return {
        "pair_id": f"C-t{topic_index + 1:02d}-{index + 1:03d}",
        "topic": topic,
        "seed_ids": ";".join(row["id"] for row in seeds),
        "yue": yue,
        "cmn": cmn,
        "model_name": model_name,
        "prompt_version": "agent_v2",
        "architecture_version": config.architecture_version,
        "status": "accepted",
        "error_codes": "",
    }


def _rule_errors(pairs, seed_keys, threshold, excluded_yue=()):
    errors = {pair["pair_id"]: [] for pair in pairs}
    seen = [normalize(text) for text in excluded_yue if normalize(text)]
    for pair in pairs:
        pair_errors = errors[pair["pair_id"]]
        yue = normalize(pair["yue"])
        if not yue:
            pair_errors.append("missing_yue")
        if not normalize(pair["cmn"]):
            pair_errors.append("missing_cmn")
        if not yue:
            continue
        if yue in seed_keys:
            pair_errors.append("seed_copy")
        if yue in seen:
            pair_errors.append("duplicate_yue")
        elif any(is_near_duplicate(yue, previous, threshold) for previous in seen):
            pair_errors.append("near_duplicate_yue")
        seen.append(yue)
    return errors


def _string_list(value, field, pair_id):
    if not isinstance(value, list) or any(not isinstance(item, str) for item in value):
        raise ValueError(f"{pair_id}: {field} must be a list of strings")
    return value


def _validation_result(result, pair_id):
    if not isinstance(result, dict):
        raise ValueError(f"{pair_id}: validation result must be an object")
    scores = result.get("scores")
    if not isinstance(scores, dict):
        raise ValueError(f"{pair_id}: scores must be an object")
    for dimension in DIMENSIONS:
        value = scores.get(dimension)
        if type(value) is not int or not 1 <= value <= 5:
            raise ValueError(f"{pair_id}: {dimension} must be an integer from 1 to 5")
    critical = _string_list(result.get("critical_errors", []), "critical_errors", pair_id)
    unknown = set(critical) - CRITICAL_ERROR_TYPES
    if unknown:
        raise ValueError(f"{pair_id}: unknown critical_errors: {sorted(unknown)}")
    source_issues = _string_list(result.get("source_issues", []), "source_issues", pair_id)
    translation_issues = _string_list(
        result.get("translation_issues", []), "translation_issues", pair_id,
    )
    return scores, critical, source_issues, translation_issues


def _validate_pairs(pairs, seeds, config, client, system_config, trace, run_dir,
                    topic, attempt, excluded_yue=()):
    seed_keys = {normalize(row["yue"]) for row in seeds}
    rule_errors = _rule_errors(
        pairs, seed_keys, config.near_duplicate_threshold, excluded_yue,
    )
    complete = [pair for pair in pairs if pair["yue"].strip() and pair["cmn"].strip()]
    results = {}
    response = None
    if complete:
        items = [{"id": pair["pair_id"], "yue": pair["yue"], "cmn": pair["cmn"]} for pair in complete]
        subtopic = complete[0].get("subtopic")
        review_topic = f"{topic} / {subtopic}" if subtopic else topic
        prompt = render_prompt("validation_v2.md", topic=review_topic, items=json.dumps(items, ensure_ascii=False))
        temperature = system_config.get("validation_temperature", 0)
        max_tokens = system_config.get("max_tokens", 9000)

        def parse_validation(content):
            indexed = index_by_id(as_list(parse_json(content)),
                                  [pair["pair_id"] for pair in complete], "validation response")
            for pair_id, item in indexed.items():
                _validation_result(item, pair_id)
            return indexed

        if subtopic:
            results, _ = _planned_call(
                trace, topic, "validation", client, prompt, parse_validation,
                temperature=temperature, max_tokens=min(max_tokens, 512 + 256 * len(items)),
                context={"subtopic": subtopic, "round": attempt, "pairs": items},
            )
        else:
            response = client.complete(
                [{"role": "user", "content": prompt}], temperature=temperature, max_tokens=max_tokens,
            )
            results = parse_validation(response.content)

    for pair in pairs:
        errors = list(rule_errors[pair["pair_id"]])
        if pair["yue"].strip() and pair["cmn"].strip():
            scores, critical, source_issues, translation_issues = _validation_result(
                results[pair["pair_id"]], pair["pair_id"],
            )
            for dimension in DIMENSIONS:
                if scores[dimension] < config.validation_threshold:
                    errors.append(f"low_{dimension}")
            errors.extend(
                error if error.startswith("critical_") else f"critical_{error}"
                for error in critical
            )
            errors.extend(f"source_issue:{issue}" for issue in source_issues)
            errors.extend(f"translation_issue:{issue}" for issue in translation_issues)
            pair["_source_revision"] = bool(source_issues) or any(
                error in SOURCE_ERRORS for error in errors
            )
        else:
            pair["_source_revision"] = "missing_yue" in errors
        pair["error_codes"] = ";".join(dict.fromkeys(errors))
        pair["status"] = "accepted" if not errors else "needs_revision"

    if response is not None:
        _trace(
            trace, run_dir, topic, "validation", attempt,
            {"topic": topic, "pairs": complete}, results, response,
        )
    return pairs


def _needs_source_revision(pair):
    return pair.get("_source_revision", False) or any(
        error in SOURCE_ERRORS for error in pair["error_codes"].split(";") if error
    )


def _render_scenario_plan(plan):
    if not plan:
        return ""
    lines = ["本轮生成计划："]
    for item in plan:
        sentence_types = "、".join(item["sentence_types"])
        lines.append(f"- {item['scenario']}：{item['count']} 句，句式以{sentence_types}为主")
    lines.append("请按计划分配句子，避免场景、句式和开头过度集中。")
    return "\n".join(lines)


def _agent_topic(topic_index, topic, seeds, generation_prompt, scenario_plan, config,
                 system_config, client, trace, run_dir):
    plan_text = _render_scenario_plan(scenario_plan)
    if plan_text:
        generation_prompt = generation_prompt + "\n\n" + plan_text
    response = client.complete(
        [{"role": "user", "content": generation_prompt}],
        temperature=system_config.get("temperature", 0),
        max_tokens=system_config.get("max_tokens", 9000),
    )
    generated = as_list(parse_json(response.content))
    for item in generated:
        if (
            not isinstance(item, dict)
            or not isinstance(item.get("yue"), str)
            or not isinstance(item.get("cmn"), str)
        ):
            raise ValueError("generation response items require string yue and cmn fields")
    trace_input = {"topic": topic, "seed_ids": [row["id"] for row in seeds]}
    if plan_text:
        trace_input["scenario_plan"] = plan_text
    _trace(
        trace, run_dir, topic, "generation", 1, trace_input, generated, response,
    )
    pairs = [
        _pair(
            topic_index, index, topic, seeds,
            item["yue"], item["cmn"], response.model, config,
        )
        for index, item in enumerate(generated)
    ]
    return _review_topic_pairs(pairs, seeds, config, client, system_config, trace, run_dir, topic)


def _review_topic_pairs(pairs, seeds, config, client, system_config, trace, run_dir,
                        topic, previous_accepted=()):
    pairs = _validate_pairs(
        pairs, seeds, config, client, system_config, trace, run_dir, topic, 1,
        excluded_yue=previous_accepted,
    )
    for attempt in range(2, config.max_revisions + 2):
        failed = [pair for pair in pairs if pair["status"] != "accepted"]
        if not failed:
            break
        accepted = [pair for pair in pairs if pair["status"] == "accepted"]
        previous_failed = len(failed)
        revision_items = [
            {key: pair[key] for key in ("pair_id", "yue", "cmn", "error_codes")}
            for pair in failed
        ]
        accepted_yue = list(previous_accepted) + [pair["yue"] for pair in accepted]
        subtopic = failed[0].get("subtopic")
        prompt = render_prompt(
            "revision_v2.md",
            topic=f"{topic} / {subtopic}" if subtopic else topic,
            items=json.dumps(revision_items, ensure_ascii=False),
            accepted_yue=json.dumps(accepted_yue, ensure_ascii=False),
        )
        temperature = system_config.get("revision_temperature", 0)
        max_tokens = system_config.get("max_tokens", 9000)

        def parse_revision(content):
            items = as_list(parse_json(content))
            if subtopic:
                items = [
                    {**item, "id": item.get("id", item.get("pair_id"))}
                    for item in items
                ]
            indexed = index_by_id(items,
                                  [pair["pair_id"] for pair in failed], "revision response")
            if subtopic and any(not isinstance(item.get(key), str)
                                for item in indexed.values() for key in ("yue", "cmn")):
                raise ValueError("revision requires string yue and cmn fields")
            return indexed

        if subtopic:
            revised, response = _planned_call(
                trace, topic, "revision", client, prompt, parse_revision,
                temperature=temperature, max_tokens=min(max_tokens, 512 + 200 * len(failed)),
                context={"subtopic": subtopic, "round": attempt - 1, "pairs": revision_items},
            )
        else:
            response = client.complete(
                [{"role": "user", "content": prompt}], temperature=temperature, max_tokens=max_tokens,
            )
            revised = parse_revision(response.content)
            _trace(trace, run_dir, topic, "revision", attempt - 1,
                   {"topic": topic, "pairs": revision_items}, revised, response)
        for pair in failed:
            update = revised[pair["pair_id"]]
            if _needs_source_revision(pair):
                pair["yue"] = update.get("yue", pair["yue"])
            pair["cmn"] = update.get("cmn", pair["cmn"])
            pair["model_name"] = response.model
        failed = _validate_pairs(
            failed, seeds, config, client, system_config, trace, run_dir,
            topic, attempt, excluded_yue=accepted_yue,
        )
        by_id = {pair["pair_id"]: pair for pair in accepted + failed}
        pairs = [by_id[pair["pair_id"]] for pair in pairs]
        remaining_failed = sum(pair["status"] != "accepted" for pair in failed) if subtopic else len(failed)
        if remaining_failed >= previous_failed:
            break

    for pair in pairs:
        if pair["status"] != "accepted":
            pair["status"] = "rejected"
    return pairs


def _generate_planned_topic(topic_index, topic, seeds, config, client, trace, run_dir):
    model = config.model
    max_tokens = model.get("max_tokens", 9000)
    target = config.target_pairs
    plan, _ = _planned_call(
        trace, topic, "scenario_plan", client, scenario_prompt(topic, target),
        lambda content: parse_scenario_plan(content, target),
        temperature=model.get("temperature", 0), max_tokens=max_tokens,
        context={"target_pairs": target, "seed_ids": [row["id"] for row in seeds]},
    )
    trace.write({"topic": topic, "stage": "scenario_plan_final", "output": plan})
    rows = []
    previous_yue = []
    previous_accepted = []
    next_index = 0
    def generate_batch(subtopic, count, round_number):
        nonlocal next_index
        context = {"subtopic": subtopic, "requested_pairs": count, "round": round_number}
        prompt = batch_prompt(topic, subtopic, count, seeds, previous_yue[-12:])

        def parse_batch(content):
            generated = as_list(parse_json(content))
            if len(generated) != count:
                raise ValueError(f"received {len(generated)} pairs; expected {count}")
            for pair in generated:
                if not isinstance(pair, dict) or any(
                    not isinstance(pair.get(field), str) or not pair[field].strip()
                    for field in ("yue", "cmn")
                ):
                    raise ValueError("generation requires nonempty yue and cmn fields")
            return generated

        try:
            generated, response = _planned_call(
                trace, topic, "generation", client, prompt, parse_batch,
                temperature=model.get("temperature", 0),
                max_tokens=min(max_tokens, 512 + 160 * count), context=context,
            )
        except PlannedCallError:
            return
        batch = []
        for pair in generated:
            row = _pair(topic_index, next_index, topic, seeds,
                        pair["yue"], pair["cmn"], response.model, config)
            next_index += 1
            batch.append({**row, "subtopic": subtopic, "prompt_version": "agent_planned", "status": "pending"})
            previous_yue.append(row["yue"])
        try:
            reviewed = _review_topic_pairs(batch, seeds, config, client, model, trace, run_dir,
                                           topic, previous_accepted)
        except PlannedCallError:
            for row in batch:
                if row["status"] != "accepted":
                    row.update(status="rejected", error_codes="quality_check_failed")
            reviewed = batch
        rows.extend(reviewed)
        previous_accepted.extend(row["yue"] for row in reviewed if row["status"] == "accepted")

    for item in plan:
        subtopic, quota = item["scenario"], item["count"]
        start = len(rows)
        for offset in range(0, quota, config.generation_batch_size):
            generate_batch(subtopic, min(config.generation_batch_size, quota - offset), 0)
        for round_number in range(1, config.max_topup_rounds + 1):
            accepted = sum(row["status"] == "accepted" for row in rows[start:])
            deficit = quota - accepted
            if deficit <= 0:
                break
            for offset in range(0, deficit, config.generation_batch_size):
                generate_batch(subtopic, min(config.generation_batch_size, deficit - offset), round_number)
        scenario_rows = rows[start:]
        trace.write({"topic": topic, "stage": "scenario_summary", "subtopic": subtopic,
                     "requested_pairs": quota, "generated_pairs": len(scenario_rows),
                     "accepted_pairs": sum(row["status"] == "accepted" for row in scenario_rows)})
    return rows


def run_agent(config, run_dir, trace, seed_groups, client=None):
    client = client or ChatClient.from_mapping(config.model)
    if config.auto_plan_scenarios:
        return [
            row
            for index, topic in enumerate(config.topics)
            for row in _generate_planned_topic(index, topic, seed_groups[topic], config, client, trace, run_dir)
        ]
    generation_prompts = json.loads(config.generation_prompts.read_text(encoding="utf-8"))
    missing = set(config.topics) - set(generation_prompts)
    if missing:
        raise ValueError(f"generation prompts missing topics: {sorted(missing)}")
    rows = []
    for topic_index, topic in enumerate(config.topics):
        rows.extend(_agent_topic(
            topic_index, topic, seed_groups[topic], generation_prompts[topic],
            config.scenario_plans.get(topic, []), config, config.model,
            client, trace, run_dir,
        ))
    return rows


def write_outputs(run_dir, rows, *, planned=False):
    final_path = run_dir / "agent.csv"
    accepted = [row for row in rows if row["status"] == "accepted"]
    fields = (*PAIR_FIELDS, "subtopic") if planned else PAIR_FIELDS
    write_csv(final_path, accepted, fieldnames=fields)
    return {
        "corpus_id": "c",
        "corpus_path": final_path.name,
        "generated_rows": len(rows),
        "final_rows": len(accepted),
    }
