"""Score translations against references, joining the CSV files by ID."""

import argparse
import json

from .common import indexed, read_csv


def evaluate(reference_path, prediction_path):
    from sacrebleu.metrics import BLEU, CHRF

    refs = indexed(read_csv(reference_path, {"id", "cmn"}), "id", reference_path)
    preds = indexed(read_csv(prediction_path, {"id", "prediction"}), "id", prediction_path)
    if not refs:
        raise ValueError("Reference CSV is empty")
    missing_references = [key for key, row in refs.items() if not row["cmn"].strip()]
    if missing_references:
        raise ValueError(f"Empty references for IDs: {', '.join(missing_references)}")
    unknown = sorted(set(preds) - set(refs))
    if unknown:
        raise ValueError(f"Prediction IDs absent from references: {', '.join(unknown)}")
    missing = [key for key in refs if key not in preds]
    empty = [key for key in refs if key in preds and not preds[key]["prediction"].strip()]
    hypotheses = [preds[key]["prediction"].strip() if key in preds else "" for key in refs]
    references = [row["cmn"].strip() for row in refs.values()]
    bleu = BLEU(tokenize="zh")
    chrf_char = CHRF(word_order=0)
    chrf = CHRF(word_order=2)
    bleu_score = bleu.corpus_score(hypotheses, [references])
    chrf_char_score = chrf_char.corpus_score(hypotheses, [references])
    chrf_score = chrf.corpus_score(hypotheses, [references])
    return {
        "reference_count": len(refs),
        "completed_count": len(refs) - len(missing) - len(empty),
        "missing_ids": missing,
        "empty_prediction_ids": empty,
        "scored_ids": list(refs),
        "preprocessing": "Strip surrounding whitespace; no script conversion.",
        "bleu": {"score": bleu_score.score, "signature": str(bleu.get_signature())},
        "chrf": {"score": chrf_char_score.score, "signature": str(chrf_char.get_signature())},
        "chrf++": {"score": chrf_score.score, "signature": str(chrf.get_signature())},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--references", required=True, help="CSV with id and cmn")
    parser.add_argument("--predictions", required=True, help="CSV with id and prediction")
    args = parser.parse_args()
    try:
        print(json.dumps(evaluate(args.references, args.predictions), ensure_ascii=False, indent=2))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
