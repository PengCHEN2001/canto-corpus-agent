import os
from pathlib import Path

CORPORA_DIR = Path(__file__).resolve().parents[1] / "data" / "corpora"
MODEL_NAME = "Qwen/Qwen3-Embedding-0.6B"
MAX_SEQ_LENGTH = 256
DEFAULT_TOPIC_MIN_SCORE = 0.55
DEFAULT_SENTENCE_MIN_SCORE = 0.40


def load_model(device=None):
    from sentence_transformers import SentenceTransformer

    if device is None:
        device = os.environ.get("EMBEDDING_DEVICE") or "auto"
    model = SentenceTransformer(MODEL_NAME, device=None if device == "auto" else device)
    model.max_seq_length = MAX_SEQ_LENGTH
    return model
