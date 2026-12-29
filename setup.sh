#!/usr/bin/env bash
# First-time setup for corpus experiments and optional dynamic retrieval.
set -euo pipefail

usage() {
    echo "Usage: bash setup.sh"
    echo "Optional: COMET=0 skips COMET; PYTHON_VERSION=3.14 selects main Python."
    echo "RETRIEVAL=1 prepares dynamic retrieval. EMBEDDING_DEVICE=auto, cpu, cuda, or mps selects the embedding device."
    echo "Run from the corpus project root, or set PROJECT_DIR."
}
if [[ ${1:-} == --help || ${1:-} == -h ]]; then usage; exit 0; fi
if (( $# != 0 )); then usage; exit 2; fi

cd "${PROJECT_DIR:-$PWD}"
PYTHON_VERSION=${PYTHON_VERSION:-3.14}
COMET=${COMET:-1}
RETRIEVAL=${RETRIEVAL:-0}

[[ -f .env.example && -f agentic_workflow/cli.py && -f dictionary/build_dict.py \
    && -f evaluation/requirements.txt && -f dictionary/requirements.txt ]] || {
    echo "Run from the corpus project root, or set PROJECT_DIR." >&2; exit 1;
}
command -v uv >/dev/null 2>&1 || {
    echo "uv is required. Install it first: https://docs.astral.sh/uv/getting-started/installation/" >&2
    exit 1
}
case "$COMET" in 0|1) ;; *) echo "COMET must be 0 or 1." >&2; exit 2 ;; esac
case "$RETRIEVAL" in 0|1) ;; *) echo "RETRIEVAL must be 0 or 1." >&2; exit 2 ;; esac

# Never overwrite credentials.
if [[ ! -e .env && ! -L .env ]]; then
    (umask 077; cp .env.example .env)
    echo "Created .env. Fill in LLM_MODEL, LLM_BASE_URL and LLM_API_KEY before running experiments."
else
    echo "Existing .env preserved."
fi

make_venv() {
    local dir=$1 version=$2
    if [[ -x "$dir/bin/python" ]]; then
        echo "Reusing $dir"
    elif [[ -e "$dir" || -L "$dir" ]]; then
        echo "$dir exists but has no usable Python. Repair or move it before rerunning." >&2
        return 1
    else
        uv venv "$dir" --python "$version"
    fi
}

echo "=== Main environment ==="
make_venv .venv "$PYTHON_VERSION"
uv pip install --python .venv/bin/python \
    -r evaluation/requirements.txt \
    -r dictionary/requirements.txt

echo "=== Cantonese dictionary ==="
if [[ -s dictionary/data/processed/entries.jsonl && -s dictionary/data/processed/metadata.json ]]; then
    echo "Existing dictionary data preserved."
else
    .venv/bin/python -m dictionary.build_dict
fi
# Check the actual lookup engine and data; stop if data cannot be loaded.
.venv/bin/python -c 'from dictionary.tools import get_dictionary; d = get_dictionary(); print(f"Dictionary ready: {d.entry_count} entries")'

if [[ "$RETRIEVAL" == 1 ]]; then
    echo "=== Dynamic seed retrieval ==="
    uv pip install --python .venv/bin/python -r seed_fabrication/requirements.txt
    .venv/bin/python -m seed_fabrication.prepare_retrieval
else
    echo "Dynamic seed retrieval skipped. Use RETRIEVAL=1 to prepare it."
fi

if [[ "$COMET" == 1 ]]; then
    echo "=== COMET environment ==="
    make_venv .venv-comet 3.10
    uv pip install --python .venv-comet/bin/python \
        "unbabel-comet==2.2.7" "setuptools<81"
else
    echo "COMET setup skipped. Use COMET=0 when running evaluation."
fi

echo "Setup complete. Frozen experiment inputs are already versioned."
echo "Check .env before running: bash run_experiments.sh"
echo "COMET checkpoint is downloaded by the evaluator on first use (if enabled)."
