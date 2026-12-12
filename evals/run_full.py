"""Capture and evaluate the full golden dataset; reuse a capture with --capture."""
import argparse
import asyncio
import json
import os
import time
from pathlib import Path
from dotenv import load_dotenv


def main():
    load_dotenv()
    os.environ.setdefault('RAGAS_DO_NOT_TRACK', 'true')
    os.environ['LOGFIRE_SEND_TO_LOGFIRE'] = 'false'
    os.environ['LANGSMITH_TRACING'] = 'false'
    os.environ['LANGCHAIN_TRACING_V2'] = 'false'
    os.environ['LANGCHAIN_TRACING'] = 'false'
    parser = argparse.ArgumentParser()
    parser.add_argument('--capture', type=Path)
    parser.add_argument('--progress', action='store_true',
                        help='Show matching Standard checkpoints without sending requests.')
    parser.add_argument('--wait-for-quota', action='store_true',
                        help='Resume automatically after Groq reports a retry time.')
    parser.add_argument('--fast-budget', action='store_true',
                        help='Opt in to faster Developer-tier scoring with a local $0.20 usage estimate limit.')
    parser.add_argument('--defer-precision-id', metavar='ID',
                        help='Run Context Precision last and attempt this capture ID after its other rows.')
    args = parser.parse_args()
    if args.defer_precision_id is not None and not args.fast_budget:
        parser.error('--defer-precision-id requires --fast-budget')
    if args.fast_budget and (not args.capture or args.wait_for_quota or args.progress):
        parser.error('--fast-budget requires --capture and runs separately from --wait-for-quota and --progress')
    from evals.benchmark import STANDARD_MODEL, progress
    # Model is pinned only in this benchmark process. No changes to project keys.
    os.environ['JUDGE_MODEL'] = STANDARD_MODEL
    if args.progress:
        if not args.capture:
            parser.error('--progress requires --capture')
        data = json.loads(args.capture.read_text(encoding='utf-8'))
        print(f'{STANDARD_MODEL} Standard | {data["run_id"]}')
        for label, row in progress(data).items():
            print(f'{label}: {row["scored"]}/{row["total"]} scored, mean={row["mean"]}')
        return
    from evals.pipeline import load_golden_dataset, run_pipeline, save_results
    folder = Path(__file__).parent / 'results'
    status = folder / 'full-run-status.json'
    usage = {}
    budget = None
    def record(phase, **extra):
        if budget is not None:
            extra['fast_used_or_reserved_usd'] = budget.estimated_usd
        save_results({'phase': phase, 'judge': STANDARD_MODEL, 'mode': 'standard',
                      'session_usage': usage, **extra}, status)
        print(json.dumps({'phase': phase, **extra}), flush=True)
    if args.capture:
        data = json.loads(args.capture.read_text(encoding='utf-8'))
        if args.fast_budget:
            if data.get('capture_version') != 2 or not data.get('rag_samples') or any(
                row.get('pipeline_status') == 'error' or not (row.get('actual_response') or '').strip()
                for row in data['rag_samples']
            ):
                parser.error('--fast-budget requires a complete v2 capture. No generation requests sent.')
            if args.defer_precision_id is not None:
                ids = [str(row['id']) for row in data['rag_samples']]
                if ids.count(args.defer_precision_id) != 1:
                    parser.error('--defer-precision-id must match exactly one saved sample ID')
                print(f'Context Precision ID {args.defer_precision_id} will be scored last.')
            from evals.budget import JudgeBudget
            folder.mkdir(parents=True, exist_ok=True)
            budget = JudgeBudget(folder / 'fast-budget.sqlite3')
            print('Fast mode: local $0.20 estimate limit for 120B calls only. Check provider billing separately.')
    else:
        import requests
        for _ in range(90):
            try:
                requests.get('http://localhost:8000/', timeout=3).raise_for_status()
                break
            except requests.RequestException:
                time.sleep(2)
        else:
            record('blocked', error='Backend unavailable')
            return
        def progress(i, n, question, stage, answer=None):
            record('capture', sample=i+1, total=n, stage=stage)
        data = run_pipeline(load_golden_dataset(), progress)
    capture = folder / ('capture-' + data['run_id'] + '.json')
    for index, sample in enumerate(data['rag_samples']):
        if sample.get('pipeline_status') != 'error' and sample.get('actual_response'):
            continue
        record('retry_capture', sample=index + 1, total=len(data['rag_samples']))
        retry = run_pipeline({'rag_samples': [sample]})['rag_samples'][0]
        retry['first_attempt'] = sample.get('first_attempt') or {k: sample.get(k) for k in ('http_status', 'pipeline_status', 'pipeline_error', 'latency_seconds')}
        data['rag_samples'][index] = retry
        save_results(data, capture)
    if budget is None:
        save_results(data, capture)
    else:
        capture = args.capture
    record('scoring', capture=str(capture), responses=sum(bool(s.get('actual_response')) for s in data['rag_samples']), total=len(data['rag_samples']))
    try:
        from evals.metrics import run_all_metrics
        from evals.scoring import JudgeUnavailableError
        while True:
            try:
                results = asyncio.run(run_all_metrics(
                    data, lambda message: record('scoring', capture=str(capture), message=message),
                    usage=usage, budget=budget, defer_precision_id=args.defer_precision_id,
                ))
                break
            except JudgeUnavailableError as exc:
                wait = exc.retry_after
                record('quota_wait' if args.wait_for_quota and wait else 'paused',
                       capture=str(capture), message=str(exc), retry_after=wait,
                       retry_at=time.time()+wait+5 if wait else None)
                if not args.wait_for_quota or not wait:
                    raise SystemExit(2)
                time.sleep(wait+5)
        summary = {key: {'mean': None if frame[key].notna().sum() == 0 else float(frame[key].mean()), 'scored': int(frame[key].notna().sum()), 'total': len(frame)} for key, frame in results.items()}
        save_results(summary, folder / data['run_id'] / 'summary.json')
        phase = 'complete' if all(m['scored'] == m['total'] for m in summary.values()) else 'incomplete'
        record(phase, capture=str(capture), summary=summary)
        if phase != 'complete':
            raise SystemExit(2)
    except Exception as exc:
        record('blocked', capture=str(capture), error=type(exc).__name__)
        raise

if __name__ == '__main__':
    main()
