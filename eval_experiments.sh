#!/usr/bin/env bash
# Score existing experiments only; no translation or generation calls.
set -euo pipefail

usage() {
    echo "Usage: bash eval_experiments.sh RUN_DIR [A B]"
    echo "Default: both A and B. COMET=0 or JUDGE=0 skips that evaluator."
    echo "Set PY, COMET_PY or PROJECT_DIR to override defaults."
}
if [[ ${1:-} == --help || ${1:-} == -h ]]; then usage; exit 0; fi
if (( $# < 1 )); then usage; exit 2; fi
cd "${PROJECT_DIR:-$PWD}"
PY=${PY:-.venv/bin/python}
COMET_PY=${COMET_PY:-.venv-comet/bin/python}
COMET=${COMET:-1}
JUDGE=${JUDGE:-1}
RUN=$1
shift
if (( $# == 0 )); then set -- A B; fi
REF=evaluation/inputs/translation_200/references.csv
SEEDS=evaluation/inputs/generation/seed_corpus.csv
export LLM_MODEL=gpt-4.1-mini
[[ -d "$RUN" && -f "$REF" && -f "$SEEDS" ]] || {
    echo "Missing run directory or fixed evaluation inputs." >&2; exit 1;
}
for experiment in "$@"; do
    case "$experiment" in A|a|B|b) ;; *) usage; exit 2 ;; esac
done

# Save JSON only after a successful command; don't overwrite a previous valid result.
score() {
    local output=$1
    shift
    if [[ -s "$output" ]] && "$PY" -m json.tool "$output" > /dev/null 2>&1; then
        echo "Already scored: $output"
        return
    fi
    local tmp
    tmp=$(mktemp "${output}.tmp.XXXXXX")
    if "$@" > "$tmp" && "$PY" -m json.tool "$tmp" > /dev/null; then
        mv "$tmp" "$output"
    else
        rm -f "$tmp"
        return 1
    fi
}

eval_a() {
    local dir prefix predictions
    for spec in baseline_a:predictions.csv agent_a:draft_predictions.csv agent_a:predictions.csv; do
        dir="$RUN/${spec%%:*}"
        predictions="$dir/${spec#*:}"
        [[ -s "$predictions" ]] || { echo "Missing: $predictions" >&2; return 1; }
        prefix=""
        if [[ "$predictions" == */draft_predictions.csv ]]; then prefix=draft_; fi

        score "$dir/${prefix}overlap_scores.json" \
            "$PY" -m evaluation.eval_code.translation \
            --references "$REF" --predictions "$predictions"
    done
    if [[ "$COMET" == 1 ]]; then
        for spec in baseline_a:predictions.csv agent_a:draft_predictions.csv agent_a:predictions.csv; do
            dir="$RUN/${spec%%:*}"
            predictions="$dir/${spec#*:}"
            prefix=""
            if [[ "$predictions" == */draft_predictions.csv ]]; then prefix=draft_; fi
            score "$dir/${prefix}comet_scores.json" \
                "$COMET_PY" -m evaluation.eval_code.comet_score \
                --references "$REF" --predictions "$predictions"
        done
    fi
}

eval_b() {
    local dir source
    local -a resume
    for spec in baseline_b:generated.csv agent_b:agent.csv; do
        dir="$RUN/${spec%%:*}"
        source="$dir/${spec#*:}"
        [[ -s "$source" ]] || { echo "Missing: $source" >&2; return 1; }

        score "$dir/corpus_scores.json" "$PY" -m evaluation.eval_code.corpus \
            --input "$source" --seeds "$SEEDS"

        [[ "$JUDGE" == 1 ]] || continue
        if [[ -s "$dir/judge.summary.json" && -s "$dir/judge_report.md" ]]; then
            echo "Already judged: $dir"
            continue
        fi

        # Preserve the original corpus; Judge accepts complete pairs only.
        "$PY" - "$source" "$dir/judge_input.csv" <<'PY'
import csv, sys
from pathlib import Path
src, dst = map(Path, sys.argv[1:])
with src.open(encoding="utf-8-sig", newline="") as f:
    reader = csv.DictReader(f)
    fields = reader.fieldnames
    rows = list(reader)
valid = [r for r in rows if all(r[k].strip() for k in ("pair_id", "topic", "yue", "cmn"))]
if not valid:
    raise SystemExit(f"No complete pairs in {src}")
if dst.exists():
    with dst.open(encoding="utf-8-sig", newline="") as f:
        if list(csv.DictReader(f)) != valid:
            raise SystemExit(f"Existing Judge input differs: {dst}. Preserve old scores and start a new evaluation.")
else:
    with dst.open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(valid)
print(f"{src}: {len(valid)}/{len(rows)} complete pairs")
PY
        resume=()
        if [[ -f "$dir/judge.jsonl" && -f "$dir/judge.calls.jsonl" && ! -e "$dir/judge.summary.json" ]]; then
            resume=(--resume)
        fi
        "$PY" -m evaluation.eval_code.api_judge \
            --input "$dir/judge_input.csv" --output "$dir/judge.jsonl" \
            --batch-size 5 --max-tokens 9000 --seed 42 "${resume[@]}"
    done
}

for experiment in "$@"; do
    echo "=== Evaluation $experiment ==="
    case "$experiment" in A|a) eval_a ;; B|b) eval_b ;; esac
done
echo "Evaluation finished: $RUN"
