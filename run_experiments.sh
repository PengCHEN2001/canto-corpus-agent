#!/usr/bin/env bash
# Run from the corpus project's root. Installs nothing and never overwrites a run.
set -euo pipefail

usage() {
    echo "Usage: bash run_experiments.sh [RUN_DIR] [baseline_a baseline_b agent_a agent_b]"
    echo "Omit stages to run all four. Set PY or PROJECT_DIR to override defaults."
}
if [[ ${1:-} == --help || ${1:-} == -h ]]; then usage; exit 0; fi
cd "${PROJECT_DIR:-$PWD}"
PY=${PY:-.venv/bin/python}
RUN=${1:-runs/evaluation/formal_$(date +%Y%m%d_%H%M%S)}
if (( $# > 0 )); then shift; fi
if (( $# == 0 )); then set -- baseline_a baseline_b agent_a agent_b; fi
INPUT=evaluation/inputs/translation_200/inputs.csv
SEEDS=evaluation/inputs/generation/seed_corpus.csv
export LLM_MODEL=gpt-4.1-mini
[[ -f agentic_workflow/cli.py && -f "$INPUT" && -f "$SEEDS" ]] || {
    echo "Run from the corpus project root, or set PROJECT_DIR." >&2; exit 1;
}
for stage in "$@"; do
    case "$stage" in baseline_a|baseline_b|agent_a|agent_b) ;; *) usage; exit 2 ;; esac
    if [[ -e "$RUN/$stage" ]]; then
        echo "Output already exists: $RUN/$stage. Select only missing stages or use a new run directory." >&2
        exit 1
    fi
done

# One tiny preflight prevents repeated failed API calls during batched translation.
"$PY" - <<'PY'
from urllib.error import HTTPError
from agentic_workflow.llm import ChatClient
from evaluation.eval_code.api_baseline import load_api_config
model, key = load_api_config("translation", model_name="gpt-4.1-mini")
try:
    client = ChatClient(model["model"], model["base_url"], api_key=key)
    client.complete([{"role": "user", "content": "Reply OK"}], temperature=0, max_tokens=10)
except HTTPError as exc:
    raise SystemExit(f"API preflight failed: HTTP {exc.code}: {exc.read().decode(errors='replace')}")
print("API preflight passed.")
PY

mkdir -p "$RUN/configs"
if [[ ! -e "$RUN/configs/experiment_a.json" ]]; then
    cat > "$RUN/configs/experiment_a.json" <<'JSON'
{
  "batch_size": 5,
  "singleton_retries": 1,
  "review_batch_size": 10,
  "review_max_tokens": 6000,
  "max_revisions": 2,
  "model": {
    "model": "gpt-4.1-mini",
    "base_url_env": "LLM_BASE_URL",
    "api_key_env": "LLM_API_KEY",
    "temperature": 0,
    "max_tokens": 1500,
    "timeout": 600
  }
}
JSON
fi
if [[ ! -e "$RUN/configs/experiment_b.json" ]]; then
    cat > "$RUN/configs/experiment_b.json" <<'JSON'
{
  "topics": ["购物", "出行", "就餐"],
  "seed_corpus": "evaluation/inputs/generation/seed_corpus.csv",
  "seeds_per_topic": 10,
  "target_pairs": 50,
  "generation": {
    "batch_size": 10,
    "near_duplicate_threshold": 0.92,
    "max_topup_rounds": 2,
    "max_topic_topup_rounds": 2
  },
  "translation": {
    "batch_size": 10,
    "singleton_retries": 1,
    "review_batch_size": 10,
    "review_max_tokens": 6000,
    "max_revisions": 2
  },
  "model": {
    "model": "gpt-4.1-mini",
    "base_url_env": "LLM_BASE_URL",
    "api_key_env": "LLM_API_KEY",
    "temperature": 0,
    "max_tokens": 3000,
    "timeout": 600
  }
}
JSON
fi

check_translation() {
    "$PY" - "$INPUT" "$1" <<'PY'
import csv, sys
def read(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))
expected = [r["id"] for r in read(sys.argv[1])]
rows = read(sys.argv[2])
ids = [r["id"] for r in rows]
valid = sum(bool(r["prediction"].strip()) for r in rows)
if len(ids) != len(expected) or set(ids) != set(expected) or valid != len(expected):
    raise SystemExit(f"Incomplete translation: {valid}/{len(expected)} nonempty, ID alignment required.")
print(f"Translation coverage: {valid}/{len(expected)}")
PY
}

echo "Run directory: $RUN"
for stage in "$@"; do
    echo "=== $stage ==="
    case "$stage" in
        baseline_a)
            "$PY" -m evaluation.eval_code.api_baseline translation \
                --model gpt-4.1-mini --batch-size 5 --max-tokens 1500 \
                --output-dir "$RUN/baseline_a"
            check_translation "$RUN/baseline_a/predictions.csv"
            ;;
        baseline_b)
            "$PY" -m evaluation.eval_code.api_baseline generation \
                --model gpt-4.1-mini --max-tokens 9000 \
                --output-dir "$RUN/baseline_b"
            ;;
        agent_a)
            "$PY" -m agentic_workflow.cli translate \
                --input "$INPUT" --config "$RUN/configs/experiment_a.json" \
                --output-dir "$RUN/agent_a" --revise
            check_translation "$RUN/agent_a/predictions.csv"
            ;;
        agent_b)
            "$PY" -m agentic_workflow.cli run \
                --config "$RUN/configs/experiment_b.json" \
                --output-dir "$RUN/agent_b"
            "$PY" - "$RUN/agent_b/summary.json" <<'PY'
import json, sys
with open(sys.argv[1], encoding="utf-8") as f:
    summary = json.load(f)
if summary["status"] != "completed":
    raise SystemExit("Agent B is incomplete; outputs preserved. Check summary.json before evaluation.")
PY
            ;;
    esac
done
echo "Run finished: $RUN"
echo "Next: bash eval_experiments.sh \"$RUN\""
