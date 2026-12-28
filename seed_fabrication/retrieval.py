import argparse
import csv
from functools import cache, cached_property
import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

if __package__:
    from .embedding_common import CORPORA_DIR, DEFAULT_SENTENCE_MIN_SCORE, DEFAULT_TOPIC_MIN_SCORE, load_model
    from .text_utils import text_key
else:
    from embedding_common import CORPORA_DIR, DEFAULT_SENTENCE_MIN_SCORE, DEFAULT_TOPIC_MIN_SCORE, load_model
    from text_utils import text_key

TOPIC_INSTRUCTION = (
    "Given a topic keyword, retrieve the scenario category "
    "that best matches its meaning."
)
SENTENCE_INSTRUCTION = (
    "Given a topic, retrieve sentences "
    "that are thematically related to it."
)
SENTENCE_CORPORA = ("hkcancor", "life_scenarios")
SENTENCE_COLUMNS = ["sentence_id", "text", "embedding"]


def _embedding_matrix(column):
    if not pa.types.is_fixed_size_list(column.type) or column.type.value_type != pa.float32():
        raise ValueError("expected a fixed-size list of float32 embeddings")
    values = column.flatten()
    if column.null_count or values.null_count:
        raise ValueError("embedding vectors cannot contain nulls")
    return values.to_numpy().reshape(len(column), column.type.list_size)


def _ranked_scores(matrix, query, min_score, path):
    if matrix.shape[1] != query.size:
        raise ValueError(f"{path}: embedding width does not match the query model; regenerate embeddings")
    scores = matrix @ query
    eligible = np.isfinite(scores)
    if min_score is not None:
        eligible &= scores >= min_score
    indices = np.flatnonzero(eligible)
    for i in indices[np.argsort(-scores[indices], kind="stable")]:
        yield i, float(scores[i])


def _check_request(query, top_k, min_score):
    if not query.strip():
        raise ValueError("query must not be empty")
    if top_k < 1:
        raise ValueError("top_k must be positive")
    if min_score is not None and not -1 <= min_score <= 1:
        raise ValueError("min_score must be between -1 and 1, or None")


def _sentence_batches(directory, corpus):
    rebuild = f"regenerate with `uv run python -m seed_fabrication.embedding_sentences --corpus {corpus}`"
    paths = sorted((directory / "embedded").glob("part-*.parquet"))
    if not paths:
        raise ValueError(f"No sentence embedding shards for {corpus}; {rebuild}")
    csv_path = directory / f"{corpus}.csv"
    with csv_path.open(encoding="utf-8", newline="") as source:
        rows = csv.DictReader(source)
        if not {"id", "yue"}.issubset(rows.fieldnames or []):
            raise ValueError(f"{csv_path}: expected id and yue columns; re-export the corpus and {rebuild}")
        offset = 0
        for path in paths:
            with pq.ParquetFile(path) as shard:
                schema = shard.schema_arrow
                if (
                    not set(SENTENCE_COLUMNS).issubset(schema.names)
                    or not pa.types.is_integer(schema.field("sentence_id").type)
                ):
                    raise ValueError(f"{path}: incompatible sentence embedding schema; {rebuild}")
                for batch in shard.iter_batches(batch_size=10_000, columns=SENTENCE_COLUMNS):
                    ids = batch["sentence_id"].to_pylist()
                    texts = batch["text"].to_pylist()
                    for sentence_id, text in zip(ids, texts):
                        row = next(rows, None)
                        if (
                            row is None or not isinstance(text, str) or sentence_id != offset
                            or row["id"] != str(offset) or row["yue"] != text
                        ):
                            raise ValueError(
                                f"{path}: embeddings do not match {csv_path} at sentence ID {offset}; {rebuild}"
                            )
                        offset += 1
                    try:
                        vectors = _embedding_matrix(batch["embedding"])
                    except ValueError as exc:
                        raise ValueError(f"{path}: {exc}; {rebuild}") from exc
                    yield path, ids, texts, vectors
        if next(rows, None) is not None:
            raise ValueError(f"Sentence embeddings are incomplete for {csv_path} (first missing ID {offset}); {rebuild}")


def _sentence_rank(result):
    return -result["score"], result["sentence_id"]


class Retriever:
    def __init__(self, corpora_dir=CORPORA_DIR, model=None):
        self.corpora_dir = Path(corpora_dir)
        self.model = model

    def _embed_query(self, query, instruction):
        if self.model is None:
            self.model = load_model()
        prompt = f"Instruct: {instruction}\nQuery: {query}"
        return np.asarray(
            self.model.encode(prompt, normalize_embeddings=True, convert_to_numpy=True),
            dtype=np.float32,
        ).reshape(-1)

    @cached_property
    def _topics(self):
        path = self.corpora_dir / "life_scenarios" / "topic_embeddings.parquet"
        if not path.is_file():
            raise ValueError(f"Missing {path}; run `uv run python -m seed_fabrication.embedding_topics`")
        table = pq.read_table(path, columns=["topic_id", "topic_name", "embedding"])
        matrix = _embedding_matrix(table["embedding"].combine_chunks())
        return path, table["topic_id"].to_pylist(), table["topic_name"].to_pylist(), matrix

    def match_topic(self, keyword: str, top_k: int = 1, min_score: float | None = DEFAULT_TOPIC_MIN_SCORE):
        """Return the best matching name and score for each ranked topic ID."""
        _check_request(keyword, top_k, min_score)
        path, ids, names, matrix = self._topics
        query = self._embed_query(keyword, TOPIC_INSTRUCTION)
        results = {}
        for i, score in _ranked_scores(matrix, query, min_score, path):
            topic_id = ids[i]
            if topic_id not in results:
                results[topic_id] = {"topic_id": topic_id, "matched_topic_name": names[i], "score": score}
                if len(results) == top_k:
                    break
        return list(results.values())

    def retrieve_sentences(
        self,
        query: str,
        corpus: str = "hkcancor",
        top_k: int = 20,
        min_score: float | None = DEFAULT_SENTENCE_MIN_SCORE,
        exclude_texts: set[str] | None = None,
    ):
        """Return globally ranked unique sentences from validated Parquet shards."""
        _check_request(query, top_k, min_score)
        if corpus not in SENTENCE_CORPORA:
            raise ValueError(f"Unknown sentence corpus: {corpus}")
        excluded = {text_key(text) for text in (exclude_texts or ())}
        vector = None
        best = {}
        for path, ids, texts, matrix in _sentence_batches(self.corpora_dir / corpus, corpus):
            if vector is None:
                vector = self._embed_query(query, SENTENCE_INSTRUCTION)
            batch_best = {}
            for i, score in _ranked_scores(matrix, vector, min_score, path):
                key = text_key(texts[i])
                if key in excluded or key in batch_best:
                    continue
                batch_best[key] = {"sentence_id": ids[i], "text": texts[i], "score": score}
                if len(batch_best) == top_k:
                    break
            for key, result in batch_best.items():
                if key not in best or _sentence_rank(result) < _sentence_rank(best[key]):
                    best[key] = result
            best = dict(sorted(best.items(), key=lambda item: _sentence_rank(item[1]))[:top_k])
        return list(best.values())


@cache
def _default_retriever():
    return Retriever()


def match_topic(keyword: str, top_k: int = 1, min_score: float | None = DEFAULT_TOPIC_MIN_SCORE):
    return _default_retriever().match_topic(keyword, top_k=top_k, min_score=min_score)


def retrieve_sentences(
    query: str,
    corpus: str = "hkcancor",
    top_k: int = 20,
    min_score: float | None = DEFAULT_SENTENCE_MIN_SCORE,
    exclude_texts: set[str] | None = None,
):
    return _default_retriever().retrieve_sentences(query, corpus, top_k, min_score, exclude_texts)


def main():
    parser = argparse.ArgumentParser(description="Match Life Scenarios topics or retrieve Cantonese sentences.")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--keyword", help="match topic IDs to a keyword")
    mode.add_argument("--query", help="retrieve sentences related to a query")
    parser.add_argument("--corpus", choices=SENTENCE_CORPORA, default="hkcancor")
    parser.add_argument("--top-k", type=int, help="default: 1 for topics, 20 for sentences")
    parser.add_argument("--min-score", type=float, help="default: 0.55 for topics, 0.40 for sentences")
    args = parser.parse_args()

    options = {
        key: value for key, value in {"top_k": args.top_k, "min_score": args.min_score}.items()
        if value is not None
    }
    try:
        if args.keyword is not None:
            result = match_topic(args.keyword, **options)
        else:
            result = retrieve_sentences(args.query, corpus=args.corpus, **options)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
