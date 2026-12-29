import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

if __package__:
    from .embedding_common import CORPORA_DIR, load_model
else:
    from embedding_common import CORPORA_DIR, load_model

CHUNK_SIZE = 10_000


def embed_sentences(corpus, *, corpora_dir=CORPORA_DIR, output_dir=None, start_from=0, model=None, device=None):
    corpus_dir = Path(corpora_dir) / corpus
    output_dir = corpus_dir / "embedded" if output_dir is None else Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if model is None:
        model = load_model(device=device)

    if corpus in {"hkcancor", "life_scenarios"}:
        text_column = "yue"
        csv_columns = {"usecols": [text_column]}
    else:
        text_column = "text"
        csv_columns = {"header": None, "names": [text_column]}
    offset = start_from
    start_chunk = start_from // CHUNK_SIZE
    with pd.read_csv(
        corpus_dir / f"{corpus}.csv",
        **csv_columns,
        dtype=str,
        keep_default_na=False,
        skip_blank_lines=False,
        chunksize=CHUNK_SIZE,
    ) as reader:
        for i, chunk in enumerate(reader):
            if i < start_chunk:
                continue

            sentences = chunk[text_column].tolist()
            embeddings = model.encode(
                sentences,
                batch_size=16,
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=True,
            ).astype(np.float32)

            table = pa.table({
                "sentence_id": np.arange(offset, offset + len(sentences)),
                "text": sentences,
                "embedding": pa.FixedSizeListArray.from_arrays(
                    pa.array(embeddings.ravel()), embeddings.shape[1]
                ),
            })

            output_path = output_dir / f"part-{i:06d}.parquet"
            temp_path = output_path.with_suffix(".parquet.tmp")

            pq.write_table(table, temp_path)
            temp_path.replace(output_path)
            offset += len(sentences)
            print(f"Processed {offset:,} sentences")


def main():
    parser = argparse.ArgumentParser(description="Build sentence embedding shards.")
    parser.add_argument("--corpus", required=True)
    parser.add_argument("--start-from", type=int, default=0)
    parser.add_argument("--device", help="Embedding device, such as auto, cpu, cuda, or mps.")
    args = parser.parse_args()
    if args.start_from < 0 or args.start_from % CHUNK_SIZE != 0:
        parser.error(f"--start-from must be a non-negative multiple of {CHUNK_SIZE}")
    embed_sentences(args.corpus, start_from=args.start_from, device=args.device)


if __name__ == "__main__":
    main()
