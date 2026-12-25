"""Translate an input CSV using a local OpenAI-compatible chat server."""

import argparse
import csv
import json
import time
from pathlib import Path
from urllib.parse import urlparse
from urllib.request import Request, urlopen

from .common import indexed, read_csv

PROMPT = ("将每条书面口语粤语准确翻译成自然的简体标准书面中文，保留语气和全部含义。"
          "每条独立翻译，保留原始id。只返回JSON对象，格式为"
          '{"translations":[{"id":"原始id","prediction":"译文"}]}。')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True, help="new JSONL output; flushed after each batch")
    parser.add_argument("--model", required=True)
    parser.add_argument("--url", default="http://127.0.0.1:18080/v1/chat/completions")
    parser.add_argument("--batch-size", type=int, default=5)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--timeout", type=int, default=600)
    args = parser.parse_args()
    parsed = urlparse(args.url)
    if parsed.scheme != "http" or parsed.hostname not in ("localhost", "127.0.0.1", "::1"):
        parser.error("URL must be a local HTTP endpoint")
    if args.batch_size < 1 or (args.limit is not None and args.limit < 1):
        parser.error("batch size and limit must be positive")
    rows = read_csv(args.input, {"id", "yue"})
    indexed(rows, "id", args.input)
    if not rows or any(not row["yue"].strip() for row in rows):
        parser.error("input must contain nonempty Cantonese sentences")
    if args.limit:
        rows = rows[:args.limit]
    with Path(args.output).open("x", encoding="utf-8") as output:
        for start in range(0, len(rows), args.batch_size):
            batch = [{"id": row["id"].strip(), "yue": row["yue"]} for row in rows[start:start + args.batch_size]]
            request_body = {"model": args.model, "messages": [{"role": "user", "content": PROMPT + "\n" + json.dumps(batch, ensure_ascii=False)}],
                            "temperature": 0, "max_tokens": 1500, "stream": False}
            request = Request(args.url, data=json.dumps(request_body).encode("utf-8"), headers={"Content-Type": "application/json"})
            started = time.monotonic()
            with urlopen(request, timeout=args.timeout) as response:
                raw = json.load(response)
            content = raw["choices"][0]["message"]["content"]
            result = json.loads(content)
            translations = result if isinstance(result, list) else result["translations"]
            if not isinstance(translations, list) or any(not isinstance(row, dict) for row in translations):
                raise ValueError(f"batch {start}: invalid translations")
            ids = [row.get("id") for row in translations]
            if len(ids) != len(set(ids)) or set(ids) != {row["id"] for row in batch}:
                raise ValueError(f"batch {start}: returned IDs do not match")
            if any(not isinstance(row.get("prediction"), str) or not row["prediction"].strip() for row in translations):
                raise ValueError(f"batch {start}: empty or invalid prediction")
            record = {"input": batch, "translations": translations, "model": raw.get("model", args.model),
                      "usage": raw.get("usage"), "elapsed_seconds": time.monotonic() - started, "raw_response": content}
            output.write(json.dumps(record, ensure_ascii=False) + "\n")
            output.flush()
            print(f"Translated {start + len(batch)}/{len(rows)}", flush=True)


if __name__ == "__main__":
    main()
