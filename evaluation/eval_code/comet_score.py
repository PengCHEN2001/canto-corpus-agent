"""Score a complete set of translations with reference-based COMET."""

import argparse
import json
from statistics import mean

from .common import indexed, read_csv

MODEL = "Unbabel/wmt22-comet-da"


def prepare(reference_path, prediction_path):
    refs = indexed(read_csv(reference_path, {"id", "yue", "cmn"}), "id", reference_path)
    preds = indexed(read_csv(prediction_path, {"id", "prediction"}), "id", prediction_path)
    if not refs:
        raise ValueError("Reference CSV is empty")
    missing = sorted(set(refs) - set(preds))
    extra = sorted(set(preds) - set(refs))
    if missing or extra:
        raise ValueError(f"Prediction IDs differ from references; missing={missing}, extra={extra}")
    records = []
    for key, row in refs.items():
        src, ref, mt = row["yue"].strip(), row["cmn"].strip(), preds[key]["prediction"].strip()
        if not src or not ref or not mt:
            raise ValueError(f"ID {key}: source, reference, and prediction must all be nonempty")
        records.append({"id": key, "src": src, "ref": ref, "mt": mt})
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--references", required=True, help="CSV with id, yue, cmn")
    parser.add_argument("--predictions", required=True, help="CSV with id, prediction")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--num-workers", type=int, default=1)
    args = parser.parse_args()
    if args.batch_size < 1 or args.num_workers < 0:
        parser.error("batch size must be positive and num-workers nonnegative")
    try:
        records = prepare(args.references, args.predictions)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    from comet import download_model, load_from_checkpoint

    model = load_from_checkpoint(download_model(MODEL))
    samples = [{key: row[key] for key in ("src", "ref", "mt")} for row in records]
    result = model.predict(samples, batch_size=args.batch_size, gpus=0,
                           num_workers=args.num_workers, progress_bar=False)
    scores = [float(score) for score in result.scores]
    if len(scores) != len(records):
        raise RuntimeError("COMET returned an unexpected number of scores")
    print(json.dumps({
        "model": MODEL,
        "count": len(scores),
        "mean": mean(scores),
        "sentence_scores": [{"id": row["id"], "score": score} for row, score in zip(records, scores)],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
