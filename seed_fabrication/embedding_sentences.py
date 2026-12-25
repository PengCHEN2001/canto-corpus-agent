import argparse
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

if __package__:
    from .embedding_common import CORPORA_DIR, load_model
else:
    from embedding_common import CORPORA_DIR, load_model

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus", type=str, required=True)
    parser.add_argument("--start-from", type=int, default=0)
    args = parser.parse_args()

    corpus_dir = CORPORA_DIR / args.corpus
    output_dir = corpus_dir / "embedded"
    output_dir.mkdir(parents=True, exist_ok=True)

    chunk_size = 10_000
    if args.start_from < 0 or args.start_from % chunk_size != 0:
        parser.error("--start-from must be a non-negative multiple of 10000")

    model = load_model(device="cuda")

    if args.corpus in {"hkcancor", "life_scenarios"}:
        text_column = "yue"
        csv_columns = {"usecols": [text_column]}
    else:
        text_column = "text"
        csv_columns = {"header": None, "names": [text_column]}
    reader = pd.read_csv(
        corpus_dir / f"{args.corpus}.csv",
        **csv_columns,
        dtype=str,
        keep_default_na=False,
        skip_blank_lines=False,
        chunksize=chunk_size,
    )
    
    offset = args.start_from
    start_chunk = args.start_from // chunk_size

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
            "sentence_id": np.arange(
                offset, offset + len(sentences)
            ),
            "text": sentences,
            "embedding": pa.FixedSizeListArray.from_arrays(
                pa.array(embeddings.ravel()),
                embeddings.shape[1]
            ),
        })

        output_path = output_dir / f"part-{i:06d}.parquet"
        temp_path = output_path.with_suffix(".parquet.tmp")

        pq.write_table(table, temp_path)
        temp_path.replace(output_path)


        offset += len(sentences)

        print(f"Processed {offset:,} sentences")

if __name__ == "__main__":
    main()
