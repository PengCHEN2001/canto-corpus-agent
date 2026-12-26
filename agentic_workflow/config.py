import csv
from datetime import datetime, timezone
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
from typing import Optional

from .schemas import write_json


ROOT = Path(__file__).resolve().parents[1]
PACKAGE_DIR = Path(__file__).resolve().parent
RUNS_DIR = ROOT / "runs" / "evaluation" / "generation" / "agentic_workflow"


def _topics(path, column):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(dict.fromkeys(row[column] for row in csv.DictReader(stream)))


def _sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@dataclass
class ExperimentConfig:
    seed_corpus: Optional[Path]
    topics: tuple
    pairs_per_topic: int
    max_revisions: int
    validation_threshold: int
    near_duplicate_threshold: float
    systems: dict
    evaluation: dict
    source_type: str = "synthetic"
    real_corpus: Optional[Path] = None
    architecture_version: str = "v1"

    @classmethod
    def from_dict(cls, payload):
        source_type = payload.get("source_type", "synthetic")
        seed_value = payload.get("seed_corpus")
        seed_corpus = Path(seed_value) if seed_value else None
        if seed_corpus and not seed_corpus.is_absolute():
            seed_corpus = ROOT / seed_corpus
        real_corpus = payload.get("real_corpus")
        if real_corpus:
            real_corpus = Path(real_corpus)
            if not real_corpus.is_absolute():
                real_corpus = ROOT / real_corpus
        if source_type not in ("synthetic", "real"):
            raise ValueError("source_type must be 'synthetic' or 'real'")
        if source_type == "synthetic" and not seed_corpus:
            raise ValueError("seed_corpus is required when source_type is 'synthetic'")
        if source_type == "real" and not real_corpus:
            raise ValueError("real_corpus is required when source_type is 'real'")
        topics = payload.get("topics")
        if not topics:
            topics = _topics(real_corpus, "topic") if source_type == "real" else _topics(seed_corpus, "target_topic")
        return cls(
            seed_corpus=seed_corpus,
            topics=tuple(topics),
            pairs_per_topic=payload.get("pairs_per_topic", 50),
            max_revisions=payload.get("max_revisions", 2),
            validation_threshold=payload.get("validation_threshold", 4),
            near_duplicate_threshold=payload.get("near_duplicate_threshold", 0.92),
            systems=payload["systems"],
            evaluation=payload["evaluation"],
            source_type=source_type,
            real_corpus=real_corpus,
            architecture_version=payload.get("architecture_version", "v1"),
        )

    @classmethod
    def from_file(cls, path):
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    def to_dict(self):
        return {
            "seed_corpus": str(self.seed_corpus) if self.seed_corpus else None,
            "topics": list(self.topics),
            "pairs_per_topic": self.pairs_per_topic,
            "max_revisions": self.max_revisions,
            "validation_threshold": self.validation_threshold,
            "near_duplicate_threshold": self.near_duplicate_threshold,
            "systems": self.systems,
            "evaluation": self.evaluation,
            "source_type": self.source_type,
            "real_corpus": str(self.real_corpus) if self.real_corpus else None,
            "architecture_version": self.architecture_version,
        }


def create_run_dir(output_dir=None):
    if output_dir is None:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        output_dir = RUNS_DIR / stamp
    run_dir = Path(output_dir)
    run_dir.mkdir(parents=True, exist_ok=False)
    for name in ("prompts", "architectures", "analysis", "raw", "traces", "evaluations"):
        (run_dir / name).mkdir()
    for source in (PACKAGE_DIR / "prompts").glob("*.md"):
        shutil.copy2(source, run_dir / "prompts" / source.name)
    shutil.copy2(ROOT / "evaluation" / "rubrics.md", run_dir / "prompts" / "rubric.md")
    for source in (PACKAGE_DIR / "architectures").glob("*.md"):
        shutil.copy2(source, run_dir / "architectures" / source.name)
    for source in (PACKAGE_DIR / "analysis_templates").glob("*.md"):
        shutil.copy2(source, run_dir / "analysis" / source.name)
    return run_dir


def write_manifest(config, run_dir, corpora):
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, stderr=subprocess.DEVNULL, text=True,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        commit = None
    write_json(run_dir / "manifest.json", {
        "run_id": run_dir.name,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "git_commit": commit,
        "source_type": config.source_type,
        "seed_corpus": str(config.seed_corpus) if config.seed_corpus else None,
        "seed_corpus_sha256": _sha256(config.seed_corpus) if config.seed_corpus else None,
        "real_corpus": str(config.real_corpus) if config.real_corpus else None,
        "real_corpus_sha256": _sha256(config.real_corpus) if config.real_corpus else None,
        "prompt_sha256": {path.name: _sha256(path) for path in sorted((run_dir / "prompts").glob("*.md"))},
        "architecture_sha256": {
            path.name: _sha256(path) for path in sorted((run_dir / "architectures").glob("*.md"))
        },
        "corpora": corpora,
    })
