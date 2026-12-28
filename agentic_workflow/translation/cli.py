"""CLI registration for translation stages, separate from corpus generation."""

import json
from pathlib import Path

from .input import prepare_translation_input
from .workflow import TranslationSettings, run_initial_translation
from .review import run_translation_review
from .revision import run_translation_revision
from .completion import finalize_translation


def prepare_translation_command(args):
    run_dir, rows = prepare_translation_input(
        input_path=args.input, sentences=args.sentence, output_dir=args.output_dir,
    )
    print(f"translation: {len(rows)} input sentences prepared; no model calls made")
    print(run_dir / "inputs.csv")
    return run_dir


def translate_command(args):
    settings = TranslationSettings.from_dict(json.loads(Path(args.config).read_text(encoding="utf-8")))
    if args.batch_size is not None:
        if args.batch_size < 1:
            raise ValueError("batch size must be positive")
        settings.batch_size = args.batch_size
    run_dir, rows = prepare_translation_input(
        input_path=args.input, sentences=args.sentence, output_dir=args.output_dir,
    )
    summary = run_initial_translation(rows, settings, run_dir)
    print(f"translation draft: {summary['translated_rows']}/{summary['input_rows']} translated")
    print(run_dir / "draft_predictions.csv")
    revise = getattr(args, "revise", False)
    if getattr(args, "review", False) or revise:
        review_summary = run_translation_review(settings, run_dir)
        _print_review_summary(review_summary, run_dir)
        if revise:
            revision_summary = run_translation_revision(settings, run_dir)
            _print_revision_summary(revision_summary, run_dir)
    final_summary = finalize_translation(settings, run_dir, review=getattr(args, "review", False), revise=revise)
    _print_completion_summary(final_summary, run_dir)
    if final_summary["status"] == "partial":
        raise ValueError("final output is incomplete or has failed reviews; see final_status.csv")
    return final_summary


def _print_review_summary(summary, run_dir):
    print(f"translation review: {summary['reviewed_rows']}/{summary['input_rows']} reviewed")
    print(f"Review statuses: {summary['status_counts']}")
    print(Path(run_dir) / "review.csv")


def review_translation_command(args):
    settings = TranslationSettings.from_dict(json.loads(Path(args.config).read_text(encoding="utf-8")))
    summary = run_translation_review(settings, args.run_dir)
    _print_review_summary(summary, args.run_dir)
    if summary["status"] == "partial":
        raise ValueError("review is incomplete; see review_results.jsonl and review.csv")
    return summary


def _print_revision_summary(summary, run_dir):
    print(f"translation revision: {summary['status_counts']}")
    print(Path(run_dir) / "selected_predictions.csv")
    if summary["unresolved_ids"]:
        print(f"Unresolved IDs: {', '.join(summary['unresolved_ids'])}; see revision_status.csv")


def revise_translation_command(args):
    settings = TranslationSettings.from_dict(json.loads(Path(args.config).read_text(encoding="utf-8")))
    summary = run_translation_revision(settings, args.run_dir)
    _print_revision_summary(summary, args.run_dir)
    final_summary = finalize_translation(settings, args.run_dir, revise=True)
    _print_completion_summary(final_summary, args.run_dir)
    if final_summary["status"] == "partial":
        raise ValueError("final output is incomplete or has failed reviews; see final_status.csv")
    return final_summary


def _print_completion_summary(summary, run_dir):
    print(f"final completeness: {summary['nonempty_rows']}/{summary['input_rows']} nonempty translations")
    print(Path(run_dir) / "predictions.csv")
    if summary["failed_ids"]:
        print(f"Translation failures: {', '.join(summary['failed_ids'])}; see final_status.csv")



def _input_arguments(parser):
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--input", help="CSV with yue (optional id), or a JSON sentence list")
    source.add_argument("--sentence", action="append", help="one Cantonese sentence; repeat for more")
    parser.add_argument("--output-dir", help="new directory for inputs and records")


def register_commands(subparsers):
    prepare = subparsers.add_parser(
        "prepare-translation", help="validate and save translation inputs without model calls",
    )
    _input_arguments(prepare)
    prepare.set_defaults(func=prepare_translation_command)
    translate = subparsers.add_parser("translate", help="run first-draft translation with optional error review")
    _input_arguments(translate)
    translate.add_argument("--config", default=str(Path(__file__).with_name("config.example.json")))
    translate.add_argument("--batch-size", type=int, help="override the configured batch size (default 10)")
    translate.add_argument("--review", action="store_true", help="review drafts after translation; does not revise them")
    translate.add_argument("--revise", action="store_true", help="review, revise all reported errors, and recheck (at most two rounds)")
    translate.set_defaults(func=translate_command)
    review = subparsers.add_parser("review-translation", help="review saved drafts without repeating translation")
    review.add_argument("--run-dir", required=True, help="completed translation run directory")
    review.add_argument("--config", default=str(Path(__file__).with_name("config.example.json")))
    review.set_defaults(func=review_translation_command)
    revise = subparsers.add_parser("revise-translation", help="revise saved reviewed drafts without repeating initial translation")
    revise.add_argument("--run-dir", required=True, help="translation directory with completed initial review")
    revise.add_argument("--config", default=str(Path(__file__).with_name("config.example.json")))
    revise.set_defaults(func=revise_translation_command)
