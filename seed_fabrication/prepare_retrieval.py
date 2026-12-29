"""Prepare the corpora and indexes used by dynamic seed retrieval."""

import fcntl
from pathlib import Path
from tempfile import TemporaryDirectory

from .embedding_common import CORPORA_DIR, load_model
from .embedding_sentences import embed_sentences
from .embedding_topics import embed_topics, topic_labels
from .export_corpus import load_hkcancor, load_life_scenarios
from .retrieval import Retriever, _sentence_batches


def files_ready(paths):
    return all(path.is_file() and path.stat().st_size > 0 for path in paths)


def up_to_date(outputs, sources):
    return bool(outputs) and files_ready(outputs) and (
        min(path.stat().st_mtime_ns for path in outputs) >= max(path.stat().st_mtime_ns for path in sources)
    )


def topics_current(directory):
    index = directory / "topic_embeddings.parquet"
    if not up_to_date([index], [directory / "life_scenarios.csv", directory / "metadata.json"]):
        return False
    try:
        _, ids, names, _ = Retriever(directory.parent)._topics
        return list(zip(ids, names)) == topic_labels(directory)
    except (OSError, ValueError):
        return False


def sentences_current(directory):
    shards = list((directory / "embedded").glob("part-*.parquet"))
    if not up_to_date(shards, [directory / "hkcancor.csv"]):
        return False
    try:
        for _ in _sentence_batches(directory, "hkcancor"):
            pass
    except (OSError, ValueError):
        return False
    return True


def rebuild_sentence_index(directory, model):
    output = directory / "embedded"
    with TemporaryDirectory(dir=directory) as staging:
        staged = Path(staging)
        embed_sentences("hkcancor", corpora_dir=directory.parent, output_dir=staged, model=model)
        shards = sorted(staged.glob("part-*.parquet"))
        if not shards:
            raise ValueError(f"No sentence embeddings generated from {directory / 'hkcancor.csv'}")

        output.mkdir(exist_ok=True)
        previous = set(output.glob("part-*.parquet"))
        for shard in shards:
            shard.replace(output / shard.name)
        for obsolete in previous.difference(output / shard.name for shard in shards):
            obsolete.unlink()


def prepare_retrieval(corpora_dir=CORPORA_DIR):
    corpora_dir = Path(corpora_dir)
    corpora_dir.mkdir(parents=True, exist_ok=True)
    life = corpora_dir / "life_scenarios"
    evaluation = corpora_dir / "eval"
    hk = corpora_dir / "hkcancor"

    with (corpora_dir / ".retrieval-setup.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not files_ready([life / "life_scenarios.csv", life / "metadata.json",
                            evaluation / "life_scenarios.csv", evaluation / "metadata.json"]):
            print("Exporting Life Scenarios and its evaluation split.")
            load_life_scenarios(corpora_dir=corpora_dir)
        else:
            print("Reusing Life Scenarios and its evaluation split.")
        if not files_ready([hk / "hkcancor.csv", hk / "metadata.json"]):
            print("Exporting HKCanCor.")
            load_hkcancor(corpora_dir=corpora_dir)
        else:
            print("Reusing HKCanCor.")

        need_topics = not topics_current(life)
        need_sentences = not sentences_current(hk)
        if not need_topics and not need_sentences:
            print("Reusing Life Scenarios topic and HKCanCor sentence embeddings.")
            return

        model = load_model()
        if need_topics:
            print(f"Built {embed_topics(corpora_dir, model=model)}")
        else:
            print("Reusing Life Scenarios topic embeddings.")
        if need_sentences:
            print("Building HKCanCor sentence embeddings.")
            rebuild_sentence_index(hk, model)
        else:
            print("Reusing HKCanCor sentence embeddings.")


if __name__ == "__main__":
    prepare_retrieval()
