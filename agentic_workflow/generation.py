"""Generate written colloquial Cantonese, one topic and scenario at a time."""

from dataclasses import dataclass
import json

from evaluation.eval_code.common import normalize

from .common import is_near_duplicate
from .llm import parse_json
from .planning import parse_scenario_plan, topic_topup_prompt


@dataclass
class YueGenerationResult:
    rows: list
    scenario_summaries: list
    topic_summaries: list

    @property
    def missing_count(self):
        return sum(item["missing_count"] for item in self.topic_summaries)


def yue_batch_prompt(topic, scenario, count, seeds, previous_yue=()):
    seed_texts = [row["yue"] for row in seeds]
    return (
        "你负责生成新的书面口语粤语句子（Written Colloquial Cantonese）。"
        "本步只写粤语原句，不要翻译成标准书面中文。\n"
        f"主题：{topic}\n"
        f"当前子场景：{scenario}\n"
        f"本批生成：恰好 {count} 条。\n"
        "句子要自然地道，符合当前子场景；变换说话意图、细节、句式和语气。"
        "不要照抄种子句或已生成句子，也不要只替换商品、地点等名称。"
        "种子句仅供参考粤语表达方式，不限制具体情境。\n"
        f"种子句：{json.dumps(seed_texts, ensure_ascii=False)}\n"
        f"本主题近期已生成的句子（避免相似）：{json.dumps(list(previous_yue), ensure_ascii=False)}\n"
        f'sentences 数组必须恰好有 {count} 项。'
        '只返回 JSON 对象，格式为：{"sentences":[{"yue":"粤语句子"}]}。'
    )


def parse_yue_batch(content):
    payload = parse_json(content)
    items = payload.get("sentences") if isinstance(payload, dict) else payload
    if not isinstance(items, list):
        raise ValueError("generation response must contain a sentences list")
    sentences = []
    for item in items:
        if not isinstance(item, dict) or not isinstance(item.get("yue"), str):
            raise ValueError("each generated sentence needs a string yue field")
        sentences.append(item["yue"].strip())
    return sentences


def _request_batch(topic, scenario, count, seeds, previous_yue, client, trace,
                   temperature, max_tokens, round_number):
    prompt = yue_batch_prompt(topic, scenario, count, seeds, previous_yue[-12:])
    for attempt in (1, 2):
        request_prompt = prompt
        if attempt == 2:
            request_prompt += "\n上次回复的 JSON 格式不符合要求。请只返回指定的 JSON 对象。"
        response = None
        try:
            response = client.complete(
                [{"role": "user", "content": request_prompt}],
                temperature=temperature, max_tokens=max_tokens,
            )
            sentences = parse_yue_batch(response.content)
            error = None
        except (OSError, ValueError, TypeError, KeyError, IndexError, AttributeError) as exc:
            sentences = None
            error = f"{type(exc).__name__}: {exc}"
        if trace is not None:
            trace.write({
                "stage": "yue_generation", "topic": topic, "subtopic": scenario,
                "round": round_number, "attempt": attempt, "requested_count": count,
                "returned_count": len(sentences) if sentences is not None else None,
                "prompt": request_prompt, "error": error,
                **({"raw_response": response.content, "model": response.model, "usage": response.usage,
                    "latency_seconds": response.latency_seconds} if response is not None else {}),
            })
        if error is None:
            return sentences, response.model
    return [], ""


def _request_topic_topup_plan(topic, target, accepted, summaries, client, trace,
                              temperature, max_tokens, round_number):
    prompt = topic_topup_prompt(topic, target, accepted, summaries)
    existing_names = {item["subtopic"] for item in summaries}
    for attempt in (1, 2):
        request_prompt = prompt
        if attempt == 2:
            request_prompt += "\n上次计划不符合要求。请核对 JSON、场景名称和数量之和。"
        response = None
        try:
            response = client.complete(
                [{"role": "user", "content": request_prompt}],
                temperature=temperature, max_tokens=max_tokens,
            )
            plan = parse_scenario_plan(response.content, target - accepted)
            repeated = existing_names.intersection(item["scenario"] for item in plan)
            if repeated:
                raise ValueError(f"top-up plan repeats existing scenarios: {sorted(repeated)}")
            error = None
        except (OSError, ValueError, TypeError, KeyError, IndexError, AttributeError) as exc:
            plan = None
            error = f"{type(exc).__name__}: {exc}"
        if trace is not None:
            trace.write({
                "stage": "yue_topic_topup_plan", "topic": topic,
                "round": round_number, "attempt": attempt,
                "target_count": target, "accepted_count": accepted,
                "missing_count": target - accepted,
                "prompt": request_prompt, "plan": plan, "error": error,
                **({"raw_response": response.content, "model": response.model, "usage": response.usage,
                    "latency_seconds": response.latency_seconds} if response is not None else {}),
            })
        if error is None:
            return plan
    return []


def validate_generation_settings(*, batch_size, near_duplicate_threshold, max_topup_rounds, max_topic_topup_rounds):
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")
    if type(max_topup_rounds) is not int or max_topup_rounds < 0:
        raise ValueError("max_topup_rounds must be a nonnegative integer")
    if type(max_topic_topup_rounds) is not int or max_topic_topup_rounds < 0:
        raise ValueError("max_topic_topup_rounds must be a nonnegative integer")
    if type(near_duplicate_threshold) not in (int, float) or not 0 < near_duplicate_threshold <= 1:
        raise ValueError("near_duplicate_threshold must be between 0 and 1")


def generate_yue_topics(plans, seed_groups, client, *, batch_size=10,
                        temperature=0, max_tokens=3000, trace=None,
                        near_duplicate_threshold=0.92, max_topup_rounds=2,
                        max_topic_topup_rounds=2, on_generated=None):
    """Keep accepted sentences and report deficits without stopping later topics."""
    validate_generation_settings(batch_size=batch_size, near_duplicate_threshold=near_duplicate_threshold,
                                 max_topup_rounds=max_topup_rounds, max_topic_topup_rounds=max_topic_topup_rounds)
    rows = []
    summaries = []
    topic_summaries = []
    for topic_index, (topic, scenarios) in enumerate(plans.items(), start=1):
        if topic not in seed_groups:
            raise ValueError(f"missing seed sentences for topic: {topic}")
        seeds = seed_groups[topic]
        if not seeds:
            raise ValueError(f"empty seed sentences for topic: {topic}")
        seed_keys = {normalize(row["yue"]) for row in seeds}
        accepted_keys = []
        topic_rows = []

        def generate_scenario(scenario, quota, phase, topic_round):
            if not isinstance(scenario, str) or not scenario.strip():
                raise ValueError(f"{topic}: invalid scenario name")
            if type(quota) is not int or quota < 1:
                raise ValueError(f"{topic} / {scenario}: count must be a positive integer")
            accepted_in_scenario = 0
            candidate_count = 0
            rejected = {}
            for round_number in range(max_topup_rounds + 1):
                if accepted_in_scenario == quota:
                    break
                deficit = quota - accepted_in_scenario
                batch_count = (deficit + batch_size - 1) // batch_size
                for _ in range(batch_count):
                    remaining = quota - accepted_in_scenario
                    if remaining == 0:
                        break
                    requested = min(batch_size, remaining)
                    previous_yue = [row["yue"] for row in topic_rows]
                    sentences, model_name = _request_batch(
                        topic, scenario, requested, seeds, previous_yue,
                        client, trace, temperature, max_tokens, round_number,
                    )
                    for yue in sentences:
                        candidate_count += 1
                        key = normalize(yue)
                        if not key:
                            reason = "empty_yue"
                        elif key in seed_keys:
                            reason = "seed_copy"
                        elif key in accepted_keys:
                            reason = "duplicate_yue"
                        elif any(is_near_duplicate(key, previous, near_duplicate_threshold)
                                 for previous in accepted_keys):
                            reason = "near_duplicate_yue"
                        elif accepted_in_scenario == quota:
                            reason = "over_quota"
                        else:
                            reason = ""
                        row_id = None
                        if reason:
                            rejected[reason] = rejected.get(reason, 0) + 1
                        else:
                            row_id = f"C-t{topic_index:02d}-{len(topic_rows) + 1:03d}"
                            row = {
                                "id": row_id, "topic": topic, "subtopic": scenario,
                                "seed_ids": ";".join(seed["id"] for seed in seeds),
                                "yue": yue, "model_name": model_name,
                            }
                            rows.append(row)
                            topic_rows.append(row)
                            accepted_keys.append(key)
                            accepted_in_scenario += 1
                        if trace is not None:
                            trace.write({
                                "stage": "yue_filter", "topic": topic,
                                "subtopic": scenario, "round": round_number,
                                "yue": yue, "id": row_id, "error_code": reason,
                            })
                    if on_generated is not None:
                        on_generated(topic, len(topic_rows))
            missing = quota - accepted_in_scenario
            summary = {
                "topic": topic, "subtopic": scenario, "target_count": quota,
                "phase": phase, "topic_round": topic_round,
                "candidate_count": candidate_count,
                "accepted_count": accepted_in_scenario,
                "rejected_counts": rejected, "missing_count": missing,
            }
            summaries.append(summary)
            if trace is not None:
                trace.write({"stage": "yue_scenario_summary", **summary})

        for item in scenarios:
            generate_scenario(item["scenario"], item["count"], "initial", 0)
        topic_target = sum(item["count"] for item in scenarios)
        for topic_round in range(1, max_topic_topup_rounds + 1):
            if len(topic_rows) >= topic_target:
                break
            topic_history = [item for item in summaries if item["topic"] == topic]
            topup_plan = _request_topic_topup_plan(
                topic, topic_target, len(topic_rows), topic_history,
                client, trace, temperature, max_tokens, topic_round,
            )
            if not topup_plan:
                break
            for item in topup_plan:
                generate_scenario(item["scenario"], item["count"], "topic_topup", topic_round)
        topic_summary = {
            "topic": topic, "target_count": topic_target,
            "accepted_count": len(topic_rows),
            "missing_count": max(0, topic_target - len(topic_rows)),
        }
        topic_summaries.append(topic_summary)
        if trace is not None:
            trace.write({"stage": "yue_topic_summary", **topic_summary})
    result = YueGenerationResult(rows, summaries, topic_summaries)
    if trace is not None:
        trace.write({
            "stage": "yue_generation_summary",
            "target_count": sum(item["target_count"] for item in topic_summaries),
            "accepted_count": len(rows), "missing_count": result.missing_count,
        })
    return result
