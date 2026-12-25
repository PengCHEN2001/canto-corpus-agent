"""Run frozen generation prompts against a local chat server."""

import argparse
import csv
import json
import time
from tempfile import TemporaryDirectory
from pathlib import Path
from urllib.request import Request, urlopen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompts", default="evaluation/inputs/generation/prompts.json")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--model", default="mlx-community/Qwen3-8B-4bit")
    args = parser.parse_args()
    prompts = json.loads(Path(args.prompts).read_text(encoding="utf-8"))
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    for topic, prompt in prompts.items():
        path = output / f"{topic}.json"
        if path.exists():
            print(f"Existing output: {topic}", flush=True)
            continue
        body = {"model": args.model, "temperature": 0, "max_tokens": 9000,
                "stream": False, "messages": [{"role": "user", "content": prompt}]}
        request = Request("http://127.0.0.1:18080/v1/chat/completions",
                          data=json.dumps(body).encode("utf-8"), headers={"Content-Type": "application/json"})
        started = time.monotonic()
        with urlopen(request, timeout=1800) as response:
            result = json.load(response)
        path.write_text(json.dumps({"prompt": prompt, "response": result,
                                    "elapsed_seconds": time.monotonic() - started},
                                   ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"Saved {topic}", flush=True)
    rows = []
    for topic in prompts:
        raw = json.loads((output / f"{topic}.json").read_text(encoding="utf-8"))
        content = raw["response"]["choices"][0]["message"]["content"].strip()
        if content.startswith("```"):
            content = "\n".join(content.splitlines()[1:-1])
        parsed = json.loads(content)
        pairs = parsed if isinstance(parsed, list) else parsed["pairs"]
        rows.extend({key: pair.get(key, "") for key in ("pair_id", "topic", "yue", "cmn")} for pair in pairs)
    with TemporaryDirectory(dir=output) as temporary:
        staged = Path(temporary) / "generated.csv"
        with staged.open("x", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=["pair_id", "topic", "yue", "cmn"])
            writer.writeheader()
            writer.writerows(rows)
        staged.replace(output / "generated.csv")
    print(f"Exported {len(rows)} pairs.", flush=True)


if __name__ == "__main__":
    main()
