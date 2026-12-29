"""Send accepted generated Cantonese to the existing translation workflow."""

from dataclasses import dataclass
from pathlib import Path

from evaluation.eval_code.common import indexed, read_csv

from .translation.completion import finalize_translation
from .translation.input import prepare_translation_input
from .translation.review import run_translation_review
from .translation.revision import run_translation_revision
from .translation.workflow import run_initial_translation


@dataclass
class CorpusTranslationResult:
    rows: list
    translation_dir: Path | None
    translation_summary: dict | None
    generation_missing_count: int


def run_corpus_translation(sentences, settings, output_dir, client=None):
    """Run draft translation, review, revision, and completeness repair."""
    translation_dir, prepared = prepare_translation_input(sentences=sentences, output_dir=output_dir)
    run_initial_translation(prepared, settings, translation_dir, client=client)
    run_translation_review(settings, translation_dir, client=client)
    run_translation_revision(settings, translation_dir, client=client)
    summary = finalize_translation(settings, translation_dir, review=True, revise=True, client=client)
    return translation_dir, summary


def translate_generated_yue(generation_result, settings, output_dir, client=None):
    """Translate all accepted sources, then join final predictions by source ID."""
    sources = generation_result.rows
    if not sources:
        return CorpusTranslationResult([], None, None, generation_result.missing_count)

    translation_dir, summary = run_corpus_translation(
        [{"id": row["id"], "yue": row["yue"]} for row in sources], settings, output_dir, client=client,
    )

    predictions_path = translation_dir / "predictions.csv"
    statuses_path = translation_dir / "final_status.csv"
    predictions = indexed(read_csv(predictions_path, {"id", "prediction"}), "id", predictions_path)
    statuses = indexed(read_csv(statuses_path, {"id", "status", "review_status"}), "id", statuses_path)
    expected_ids = {row["id"] for row in sources}
    if set(predictions) != expected_ids or set(statuses) != expected_ids:
        raise ValueError("final translation IDs do not match generated sentence IDs")
    failures = {}
    if summary["failed_ids"]:
        for path in (translation_dir / "translation_status.csv",
                     translation_dir / "completion_repair" / "translation_status.csv"):
            if path.is_file():
                failures.update({row["id"]: row["error"] for row in read_csv(path, {"id", "error"}) if row["error"]})
    rows = [
        {
            **source,
            "cmn": predictions[source["id"]]["prediction"],
            "translation_status": statuses[source["id"]]["status"],
            "review_status": statuses[source["id"]]["review_status"],
        }
        for source in sources
    ]
    for row in rows:
        if row["id"] in failures and not row["cmn"].strip():
            row["failure_reason"] = failures[row["id"]]
    return CorpusTranslationResult(rows, translation_dir, summary, generation_result.missing_count)
