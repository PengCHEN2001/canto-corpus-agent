"""Check every input ID before export and repair only absent/blank translations."""

from dataclasses import replace
from pathlib import Path

from evaluation.eval_code.common import indexed, read_csv

from ..common import append_jsonl, read_records
from .input import load_translation_input, prepare_translation_input
from .review import run_translation_review
from .revision import run_translation_revision
from .workflow import _checkpoint, run_initial_translation


def finalize_translation(settings, run_dir, *, review=False, revise=False, client=None):
    """Export all IDs in order; an incomplete result is saved with explicit failures.

    A repair subrun keeps original drafts/reviews intact. Only missing/blank IDs
    enter it, using single-sentence requests, at most two attempts each. Repaired
    sentences receive the same review/revision stages as the main run.
    """
    run_dir = Path(run_dir)
    records_path = run_dir / 'records.jsonl'
    for name in ('predictions.csv', 'final_status.csv'):
        if (run_dir / name).exists():
            raise ValueError(f'final output already exists: {name}')
    sources = load_translation_input(run_dir / 'inputs.csv')
    selected = run_dir / 'selected_predictions.csv'
    path = selected if selected.exists() else run_dir / 'draft_predictions.csv'
    predictions = indexed(read_csv(path, {'id', 'prediction'}), 'id', path)
    expected = {row['id'] for row in sources}
    unexpected = set(predictions) - expected
    if unexpected:
        raise ValueError(f'final predictions contain unexpected IDs: {sorted(unexpected)}')
    statuses = {}
    revision_path, review_path = run_dir / 'revision_status.csv', run_dir / 'review_results.jsonl'
    if revision_path.exists():
        statuses = {row['id']: row['status'] for row in read_csv(revision_path, {'id', 'status'})}
    elif review_path.exists():
        statuses = {row['id']: row['status'] for row in read_records(review_path)}
    missing = [row for row in sources if not predictions.get(row['id'], {}).get('prediction', '').strip()]
    repaired = set()
    append_jsonl(records_path, {'record_type': 'completion_check', 'stage': 'final_completion',
                               'input_rows': len(sources), 'missing_or_empty_ids': [r['id'] for r in missing]})
    if missing:
        repair_dir, rows = prepare_translation_input(sentences=missing, output_dir=run_dir / 'completion_repair')
        # Translation attempts and linguistic revision rounds have separate caps.
        repair_settings = replace(settings, batch_size=1, singleton_retries=min(settings.singleton_retries, 1))
        append_jsonl(records_path, {'record_type': 'repair_run', 'stage': 'final_completion',
                                   'records_path': str(repair_dir / 'records.jsonl'),
                                   'ids': [r['id'] for r in rows]})
        run_initial_translation(rows, repair_settings, repair_dir, client=client)
        repair_statuses = {}
        if review or revise:
            run_translation_review(repair_settings, repair_dir, client=client)
            repair_statuses = {r['id']: r['status'] for r in read_records(repair_dir / 'review_results.jsonl')}
        if revise:
            run_translation_revision(repair_settings, repair_dir, client=client)
            repair_statuses = {r['id']: r['status'] for r in read_csv(repair_dir / 'revision_status.csv', {'id', 'status'})}
        repair_path = repair_dir / ('selected_predictions.csv' if revise else 'draft_predictions.csv')
        for row in read_csv(repair_path, {'id', 'prediction'}):
            if row['prediction'].strip():
                repaired.add(row['id'])
                predictions[row['id']] = row
                statuses[row['id']] = repair_statuses.get(row['id'], 'not_reviewed')
    final_rows, status_rows = [], []
    for row in sources:
        item_id = row['id']
        prediction = predictions.get(item_id, {}).get('prediction', '')
        present = bool(prediction.strip())
        final_rows.append({'id': item_id, 'prediction': prediction if present else ''})
        status_rows.append({'id': item_id, 'status': 'failed' if not present else
                            'recovered' if item_id in repaired else 'complete',
                            'review_status': statuses.get(item_id, 'not_reviewed') if present else 'not_translated'})
    _checkpoint(run_dir / 'predictions.csv', ('id', 'prediction'), final_rows)
    _checkpoint(run_dir / 'final_status.csv', ('id', 'status', 'review_status'), status_rows)
    failed = [r['id'] for r in status_rows if r['status'] == 'failed']
    review_failed = [r['id'] for r in status_rows if r['review_status'] in {'review_failed', 'revision_review_failed'}]
    summary = {'record_type': 'completion_summary', 'stage': 'final_completion',
               'status': 'partial' if failed or review_failed else 'completed',
               'input_rows': len(sources), 'nonempty_rows': len(sources) - len(failed),
               'repaired_ids': sorted(repaired), 'failed_ids': failed, 'review_failed_ids': review_failed,
               'prediction_path': 'predictions.csv', 'status_path': 'final_status.csv'}
    append_jsonl(records_path, summary)
    return summary
