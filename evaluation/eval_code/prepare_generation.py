"""Freeze common seed inputs for topic-conditioned parallel corpus generation."""

import json
from pathlib import Path

from seed_fabrication.fabric_seed_corpus import build_seed_corpus, export_seed_corpus

PROMPT = """你正在构建粤语—简体标准书面中文平行语料。
主题：{topic}
以下10条粤语是Seed例句，用于参考主题和语言风格：
{seeds}

请生成50对新的句对。粤语部分必须是自然、地道的书面口语粤语（Written Colloquial Cantonese），保留粤语词汇、语法和语气词。用文字表达口语中自然会说的话。
请围绕指定主题生成多样化的场景、内容、句式和语气。可以参考Seed，但不要照抄Seed，也不要只替换个别词凑数。每条粤语句子都配一条准确、自然的简体标准书面中文译文，保留意思、语气、否定、数字和时间信息。
每对独立完整，避免重复。每个pair_id只使用一次，从{prefix}01到{prefix}50，topic统一填“{topic}”。
只返回JSON对象，格式为：{{"pairs":[{{"pair_id":"{prefix}01","topic":"{topic}","yue":"粤语句子","cmn":"中文译文"}}]}}。
"""


def main():
    output = Path("evaluation/inputs/generation")
    topics = {"购物": (7, "购物场景", "shopping_"), "出行": (4, "出行场景", "travel_"),
              "就餐": (6, "就餐场景", "dining_")}

    def match(keyword, **kwargs):
        topic_id, name, _ = topics[keyword]
        return [{"topic_id": topic_id, "matched_topic_name": name, "score": None}]

    def fallback(**kwargs):
        raise ValueError("Unexpected seed shortfall")

    rows, metadata = build_seed_corpus(list(topics), 30, random_seed=42,
                                      topic_matcher=match, sentence_retriever=fallback)
    metadata["topic_selection"] = "Explicit existing topic IDs; embedding matching not run."
    export_seed_corpus(rows, metadata, output)
    prompts = {}
    for topic, (_, _, prefix) in topics.items():
        selected = [row for row in rows if row["target_topic"] == topic]
        prompts[topic] = PROMPT.format(topic=topic, prefix=prefix,
                                      seeds=json.dumps([row["yue"] for row in selected], ensure_ascii=False))
    (output / "prompts.json").write_text(json.dumps(prompts, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
