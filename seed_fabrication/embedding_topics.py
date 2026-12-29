import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

if __package__:
    from .embedding_common import CORPORA_DIR, load_model
else:
    from embedding_common import CORPORA_DIR, load_model


def topic_labels(directory):
    metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
    return [(int(topic_id), name) for topic_id, names in metadata["topic_id_to_names"].items() for name in names]


def embed_topics(corpora_dir=CORPORA_DIR, model=None, *, device=None):
    directory = Path(corpora_dir) / "life_scenarios"
    topics = topic_labels(directory)
    if not topics:
        raise ValueError("No topic names in Life Scenarios metadata; export the corpus first.")

    topic_ids, topic_names = zip(*topics)
    model = load_model(device=device) if model is None else model
    vectors = np.asarray(
        model.encode(list(topic_names), normalize_embeddings=True, convert_to_numpy=True),
        dtype=np.float32,
    )
    table = pa.table({
        "topic_id": pa.array(topic_ids, type=pa.int64()),
        "topic_name": pa.array(topic_names, type=pa.string()),
        "embedding": pa.FixedSizeListArray.from_arrays(pa.array(vectors.ravel()), vectors.shape[1]),
    })
    output = directory / "topic_embeddings.parquet"
    with TemporaryDirectory(dir=directory) as staging:
        temporary = Path(staging) / output.name
        pq.write_table(table, temporary)
        temporary.replace(output)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build Life Scenarios topic embeddings.")
    parser.add_argument("--device", help="Embedding device, such as auto, cpu, cuda, or mps.")
    print(embed_topics(device=parser.parse_args().device))
