import json

from .llm import parse_json


class PlannedCallError(ValueError):
    pass


def _planned_call(trace, topic, stage, client, prompt, parser, *, temperature, max_tokens, context):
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
        except (OSError, ValueError, TypeError, KeyError, AttributeError, IndexError) as exc:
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


def scenario_prompt(topic, target):
    if not isinstance(topic, str) or not topic.strip():
        raise ValueError("topic must be a nonempty string")
    if type(target) is not int or target < 1:
        raise ValueError("target must be a positive integer")
    return (
        "你负责规划书面口语粤语语料的生成场景，本步只做规划，不生成句子或译文。\n"
        f"当前主题：{topic.strip()}\n"
        f"目标：生成 {target} 条不同的粤语句子。\n"
        "请根据当前主题和目标数量，决定合适的子场景及每个子场景的句子数量。"
        "目标较小时选少一些场景；目标较大时增加有实际差别的场景。"
        "子场景应对应不同的活动或交流目的，覆盖主题的不同方面；"
        "不要只按商品、地点等名称分类，也不要给同一种活动换名重复。"
        "每个子场景都要适合生成多种自然对话表达。\n"
        f"每个 count 必须是正整数，所有 count 之和必须恰好等于 {target}。\n"
        '只返回 JSON 对象，例如 {"scenarios":[{"scenario":"示例场景","count":5}]}；'
        "示例只说明字段，实际场景及数量须按本次任务决定。"
    )


def parse_scenario_plan(content, target):
    if type(target) is not int or target < 1:
        raise ValueError("target must be a positive integer")
    payload = parse_json(content)
    items = payload.get("scenarios") if isinstance(payload, dict) else payload
    if not isinstance(items, list) or not items:
        raise ValueError("expected a nonempty scenario list")
    plan = []
    seen = set()
    for item in items:
        name = item.get("scenario") if isinstance(item, dict) else None
        if not isinstance(name, str) or not name.strip() or name.strip() in seen:
            raise ValueError("scenario names must be nonempty and unique")
        count = item.get("count")
        if type(count) is not int or count < 1:
            raise ValueError("scenario counts must be positive integers")
        name = name.strip()
        seen.add(name)
        plan.append({"scenario": name, "count": count})
    total = sum(item["count"] for item in plan)
    if len(plan) > target:
        raise ValueError(f"{len(plan)} scenarios exceed the {target} requested sentences")
    if total != target:
        raise ValueError(f"scenario counts must sum to {target}, got {total}")
    return plan


def plan_topics(topic_targets, request_plan):
    """Plan topics in input order; request_plan receives one topic, target and prompt."""
    plans = {}
    for topic, target in topic_targets:
        prompt = scenario_prompt(topic, target)
        name = topic.strip()
        if name in plans:
            raise ValueError(f"duplicate topic: {name}")
        content = request_plan(name, target, prompt)
        plans[name] = parse_scenario_plan(content, target)
    return plans


def topic_topup_prompt(topic, target, accepted, scenario_summaries):
    missing = target - accepted
    if not isinstance(topic, str) or not topic.strip():
        raise ValueError("topic must be a nonempty string")
    if type(target) is not int or type(accepted) is not int or missing < 1:
        raise ValueError("topic top-up requires a positive missing count")
    coverage = [
        {
            "scenario": item["subtopic"],
            "accepted": item["accepted_count"],
            "missing": item["missing_count"],
            "rejected": item["rejected_counts"],
        }
        for item in scenario_summaries
    ]
    return (
        "你负责为书面口语粤语语料补充规划新的场景，本步只规划，不生成句子或译文。\n"
        f"当前主题：{topic.strip()}\n"
        f"原目标：{target} 条；已收录：{accepted} 条；还缺：{missing} 条。\n"
        f"已尝试的场景及结果：{json.dumps(coverage, ensure_ascii=False)}\n"
        "请规划尚未充分覆盖、与已尝试场景不同的实际活动或交流目的。"
        "不要复用已有场景名，不要只按商品或地点名称拆分。"
        "根据缺口决定新场景数量，每个场景须能生成自然且多样的粤语句子。\n"
        f"每个 count 必须是正整数，所有 count 之和必须恰好等于 {missing}。\n"
        '只返回 JSON 对象，例如 {"scenarios":[{"scenario":"示例场景","count":5}]}；'
        "示例只说明字段，实际场景及数量须按本次缺口决定。"
    )


def batch_prompt(topic, subtopic, count, seeds, previous_yue):
    examples = json.dumps([row["yue"] for row in seeds], ensure_ascii=False)
    used = json.dumps(previous_yue, ensure_ascii=False)
    return (
        f"为「{topic}」中的「{subtopic}」生成恰好 {count} 对新句子。"
        "yue 用自然的书面口语粤语，cmn 用忠实、自然的简体标准书面中文。"
        "所有句子都要符合本轮场景，覆盖不同细节、句式和语气。"
        "不要照抄种子句或已生成句子，也不要只替换商品名。保留否定、数字和语气。\n"
        f"种子句（参考粤语风格）：{examples}\n"
        f"近期已生成句子（避免相似）：{used}\n"
        '只返回 JSON 数组，每项格式：{"yue":"粤语句子","cmn":"中文译文"}。'
    )
