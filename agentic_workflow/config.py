"""Configuration for Separate Cantonese generation and translation."""

from dataclasses import asdict, dataclass
import json
from math import isfinite
import os
from pathlib import Path
from urllib.parse import urlsplit

from evaluation.eval_code.common import read_csv
from seed_fabrication.embedding_common import DEFAULT_SENTENCE_MIN_SCORE, DEFAULT_TOPIC_MIN_SCORE
from seed_fabrication.text_utils import text_key

from .common import ROOT
from .generation import validate_generation_settings
from .llm import load_project_env
from .translation.workflow import TranslationSettings

SEED_REQUIRED = ("id", "yue", "target_topic")
MODEL_FIELDS = ("model", "base_url", "base_url_env", "api_key_env", "temperature", "max_tokens", "timeout",
                "review_temperature", "revision_temperature")


def _mapping(value, name):
    if not isinstance(value, dict):
        raise ValueError(f"{name} must be an object")
    return value


def _validate_topics(topics):
    if not isinstance(topics, (list, tuple)) or not topics:
        raise ValueError("topics must be a nonempty list (required for dynamic seeds)")
    seen = set()
    for topic in topics:
        if not isinstance(topic, str) or not topic.strip():
            raise ValueError("topics must contain nonempty strings")
        key = " ".join(text_key(topic).split())
        if key in seen:
            raise ValueError(f"Duplicate topic keyword: {topic!r}")
        seen.add(key)
    return tuple(topics)


def _positive_int(value, name):
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _validate_url(url):
    try:
        parts = urlsplit(url)
        port = parts.port
    except ValueError:
        raise ValueError("Invalid model endpoint") from None
    if (parts.scheme not in {"http", "https"} or not parts.hostname or parts.username is not None
            or parts.query or parts.fragment or port == 0 or any(char.isspace() for char in url)):
        raise ValueError("Model endpoint must be an HTTP(S) URL without credentials, query, or fragment")


def _model_settings(payload):
    # Only settings used by the shared client/stages are saved or passed to child runs.
    raw = _mapping(payload, "model")
    model = {"temperature": 0, "max_tokens": 3000, "timeout": 600,
             **{key: raw[key] for key in MODEL_FIELDS if key in raw}}
    for name in ("base_url", "base_url_env", "api_key_env"):
        value = model.get(name)
        if value is not None and (not isinstance(value, str) or not value.strip()):
            raise ValueError(f"model.{name} must be a nonempty string")
    if model.get("base_url"):
        _validate_url(model["base_url"])
    elif not model.get("base_url_env"):
        raise ValueError("model requires base_url or base_url_env")
    timeout = model["timeout"]
    if type(timeout) not in (int, float) or not isfinite(timeout) or timeout <= 0:
        raise ValueError("model.timeout must be positive and finite")
    for name in ("temperature", "review_temperature", "revision_temperature"):
        value = model.get(name, 0)
        if type(value) not in (int, float) or not 0 <= value <= 2:
            raise ValueError(f"model.{name} must be between 0 and 2")
    return model


@dataclass
class ExperimentConfig:
    topic_targets: tuple[tuple[str, int], ...]
    seed_corpus: Path | None
    seeds_per_topic: int | None
    retrieval: dict
    generation: dict
    translation: TranslationSettings

    @property
    def topics(self):
        return tuple(topic for topic, _ in self.topic_targets)

    @property
    def model(self):
        return self.translation.model

    @classmethod
    def from_dict(cls, payload):
        payload = _mapping(payload, "config")
        seed_corpus = payload.get("seed_corpus")
        if seed_corpus is not None:
            if not isinstance(seed_corpus, (str, Path)) or not str(seed_corpus).strip():
                raise ValueError("seed_corpus must be a CSV path or null")
            seed_corpus = ROOT / Path(seed_corpus)

        if "topic_targets" in payload:
            if "topics" in payload or "target_pairs" in payload:
                raise ValueError("topic_targets cannot be combined with topics or target_pairs")
            entries = payload["topic_targets"]
            if not isinstance(entries, list) or not entries:
                raise ValueError("topic_targets must be a nonempty list")
            entries = [_mapping(entry, "topic_targets entry") for entry in entries]
            topics = _validate_topics([entry.get("topic") for entry in entries])
            topic_targets = tuple(
                (topic, _positive_int(entry.get("target_pairs"), f"topic_targets[{index}].target_pairs"))
                for index, (topic, entry) in enumerate(zip(topics, entries))
            )
        else:
            topics = payload.get("topics")
            if topics is None and seed_corpus is not None:
                topics = list(dict.fromkeys(row["target_topic"] for row in read_csv(seed_corpus, SEED_REQUIRED)))
            topics = _validate_topics(topics)
            target_pairs = _positive_int(payload.get("target_pairs", 50), "target_pairs")
            topic_targets = tuple((topic, target_pairs) for topic in topics)

        seeds_per_topic = (_positive_int(payload.get("seeds_per_topic", 10), "seeds_per_topic")
                           if seed_corpus is None else None)

        retrieval = {"random_seed": 42, "topic_min_score": DEFAULT_TOPIC_MIN_SCORE,
                     "sentence_min_score": DEFAULT_SENTENCE_MIN_SCORE}
        raw_retrieval = _mapping(payload.get("retrieval", {}), "retrieval")
        retrieval.update({key: raw_retrieval[key] for key in retrieval if key in raw_retrieval})
        if type(retrieval["random_seed"]) is not int:
            raise ValueError("retrieval.random_seed must be an integer")
        for name in ("topic_min_score", "sentence_min_score"):
            value = retrieval[name]
            if value is not None and (type(value) not in (int, float) or not -1 <= value <= 1):
                raise ValueError(f"retrieval.{name} must be between -1 and 1, or null")

        generation = {"batch_size": 10, "near_duplicate_threshold": 0.92,
                      "max_topup_rounds": 2, "max_topic_topup_rounds": 2}
        raw_generation = _mapping(payload.get("generation", {}), "generation")
        generation.update({key: raw_generation[key] for key in generation if key in raw_generation})
        validate_generation_settings(**generation)
        for name in ("max_topup_rounds", "max_topic_topup_rounds"):
            if generation[name] > 2:
                raise ValueError(f"generation.{name} must be at most 2")

        model = _model_settings(payload.get("model"))
        raw_translation = _mapping(payload.get("translation", {}), "translation")
        translation = TranslationSettings.from_dict({**raw_translation, "model": model})
        if translation.singleton_retries > 2:
            raise ValueError("translation.singleton_retries must be at most 2")
        return cls(topic_targets, seed_corpus, seeds_per_topic, retrieval, generation, translation)

    def check_model_endpoint(self):
        load_project_env()
        name = self.model.get("base_url_env")
        resolved = self.model.get("base_url") or (os.environ.get(name) if name else None)
        if not resolved:
            raise ValueError("model config requires base_url or a populated base_url_env")
        _validate_url(resolved)

    def to_dict(self):
        translation = asdict(self.translation)
        model = translation.pop("model")
        return {"topic_targets": [{"topic": topic, "target_pairs": target} for topic, target in self.topic_targets],
                "seed_corpus": str(self.seed_corpus) if self.seed_corpus else None,
                "seeds_per_topic": self.seeds_per_topic,
                "retrieval": self.retrieval, "generation": self.generation, "translation": translation,
                "model": model}
