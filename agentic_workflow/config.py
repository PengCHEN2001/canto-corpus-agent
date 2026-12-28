import csv
from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess

from .common import append_jsonl


ROOT = Path(__file__).resolve().parents[1]
PACKAGE_DIR = Path(__file__).resolve().parent
RUNS_DIR = ROOT / "runs" / "evaluation" / "generation" / "agentic_workflow"
RECORD_TEMPLATE_TYPES = {
    "prompt_loop_architecture_experiments.md": "experiment",
    "iterations_error_analysis.md": "iteration_error",
}


def _topics(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(dict.fromkeys(row["target_topic"] for row in csv.DictReader(stream)))


def _sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _text_sha256(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _validate_scenario_plans(plans, topics):
    if not isinstance(plans, dict):
        raise ValueError("scenario_plans must be an object")
    unknown_topics = set(plans) - set(topics)
    if unknown_topics:
        raise ValueError(f"scenario plans contain unknown topics: {sorted(unknown_topics)}")
    for topic, items in plans.items():
        if not isinstance(items, list) or not items:
            raise ValueError(f"{topic}: scenario plan must be a nonempty list")
        seen = set()
        total = 0
        for item in items:
            scenario = item.get("scenario")
            count = item.get("count")
            sentence_types = item.get("sentence_types")
            if not isinstance(scenario, str) or not scenario.strip():
                raise ValueError(f"{topic}: scenario must be a nonempty string")
            if scenario in seen:
                raise ValueError(f"{topic}: duplicate scenario {scenario!r}")
            seen.add(scenario)
            if type(count) is not int or count <= 0:
                raise ValueError(f"{topic}: scenario count must be a positive integer")
            if (
                not isinstance(sentence_types, list)
                or not sentence_types
                or any(not isinstance(value, str) or not value.strip() for value in sentence_types)
            ):
                raise ValueError(f"{topic}: sentence_types must be a nonempty string list")
            total += count
        if total != 50:
            raise ValueError(f"{topic}: scenario counts must sum to 50, got {total}")


@dataclass
class ExperimentConfig:
    seed_corpus: Path
    generation_prompts: Path
    topics: tuple
    max_revisions: int
    validation_threshold: int
    near_duplicate_threshold: float
    model: dict
    scenario_plans: dict = field(default_factory=dict)
    architecture_version: str = "v2"
    auto_plan_scenarios: bool = False
    target_pairs: int = 50
    generation_batch_size: int = 10
    max_topup_rounds: int = 2

    @classmethod
    def from_dict(cls, payload):
        seed_corpus = Path(payload["seed_corpus"])
        if not seed_corpus.is_absolute():
            seed_corpus = ROOT / seed_corpus
        generation_prompts = Path(
            payload.get("generation_prompts", "evaluation/inputs/generation/prompts.json")
        )
        if not generation_prompts.is_absolute():
            generation_prompts = ROOT / generation_prompts
        topics = tuple(payload.get("topics") or _topics(seed_corpus))
        scenario_plans = payload.get("scenario_plans", {})
        _validate_scenario_plans(scenario_plans, topics)
        auto_plan = payload.get("auto_plan_scenarios", False)
        target = payload.get("target_pairs", 50)
        batch_size = payload.get("generation_batch_size", 10)
        topup_rounds = payload.get("max_topup_rounds", 2)
        if type(auto_plan) is not bool:
            raise ValueError("auto_plan_scenarios must be a boolean")
        for name, value in (("target_pairs", target), ("generation_batch_size", batch_size)):
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if type(topup_rounds) is not int or not 0 <= topup_rounds <= 2:
            raise ValueError("max_topup_rounds must be an integer from 0 to 2")
        if not auto_plan and target != 50:
            raise ValueError("custom target_pairs requires auto_plan_scenarios")
        return cls(
            seed_corpus=seed_corpus,
            generation_prompts=generation_prompts,
            topics=topics,
            max_revisions=payload.get("max_revisions", 2),
            validation_threshold=payload.get("validation_threshold", 4),
            near_duplicate_threshold=payload.get("near_duplicate_threshold", 0.92),
            model=payload["model"],
            scenario_plans=scenario_plans,
            architecture_version=payload.get("architecture_version", "v2"),
            auto_plan_scenarios=auto_plan,
            target_pairs=target,
            generation_batch_size=batch_size,
            max_topup_rounds=topup_rounds,
        )

    @classmethod
    def from_file(cls, path):
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    def to_dict(self):
        return {
            "seed_corpus": str(self.seed_corpus),
            "generation_prompts": str(self.generation_prompts),
            "topics": list(self.topics),
            "max_revisions": self.max_revisions,
            "validation_threshold": self.validation_threshold,
            "near_duplicate_threshold": self.near_duplicate_threshold,
            "model": self.model,
            "scenario_plans": self.scenario_plans,
            "architecture_version": self.architecture_version,
            "auto_plan_scenarios": self.auto_plan_scenarios,
            "target_pairs": self.target_pairs,
            "generation_batch_size": self.generation_batch_size,
            "max_topup_rounds": self.max_topup_rounds,
        }


def create_run_dir(output_dir=None):
    if output_dir is None:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        output_dir = RUNS_DIR / stamp
    run_dir = Path(output_dir)
    run_dir.mkdir(parents=True, exist_ok=False)
    return run_dir


def initialize_records(config, run_dir):
    records_path = run_dir / "records.jsonl"
    append_jsonl(records_path, {"record_type": "config", "config": config.to_dict()})
    for source in (PACKAGE_DIR / "prompts").glob("*.md"):
        append_jsonl(records_path, {
            "record_type": "prompt",
            "name": source.name,
            "content": source.read_text(encoding="utf-8"),
        })
    generation_prompts = json.loads(config.generation_prompts.read_text(encoding="utf-8"))
    for topic, prompt in generation_prompts.items():
        append_jsonl(records_path, {
            "record_type": "prompt",
            "name": f"generation_{topic}.json",
            "content": prompt,
        })
    for source in (PACKAGE_DIR / "architectures").glob("*.md"):
        append_jsonl(records_path, {
            "record_type": "architecture",
            "name": source.name,
            "content": source.read_text(encoding="utf-8"),
        })
    for source in (PACKAGE_DIR / "record_templates").glob("*.md"):
        append_jsonl(records_path, {
            "record_type": RECORD_TEMPLATE_TYPES[source.name],
            "name": source.name,
            "status": "pending",
            "content": source.read_text(encoding="utf-8"),
        })


def write_artefact_index(config, run_dir, corpus):
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, stderr=subprocess.DEVNULL, text=True,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        commit = None
    corpus["corpus_sha256"] = _sha256(run_dir / corpus["corpus_path"])
    append_jsonl(run_dir / "records.jsonl", {
        "record_type": "artefact_index",
        "run_id": run_dir.name,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "git_commit": commit,
        "seed_corpus": str(config.seed_corpus),
        "seed_corpus_sha256": _sha256(config.seed_corpus),
        "generation_prompts_sha256": _sha256(config.generation_prompts),
        "prompt_sha256": {
            path.name: _text_sha256(path.read_text(encoding="utf-8"))
            for path in sorted((PACKAGE_DIR / "prompts").glob("*.md"))
        },
        "architecture_sha256": {
            path.name: _text_sha256(path.read_text(encoding="utf-8"))
            for path in sorted((PACKAGE_DIR / "architectures").glob("*.md"))
        },
        "corpus": corpus,
    })
