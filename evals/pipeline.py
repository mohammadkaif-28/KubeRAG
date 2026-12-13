"""Capture full responses and real contexts, with isolated sessions per run."""
import copy
import json
import os
import time
import uuid
from pathlib import Path
import requests

def backend_headers():
    key = os.getenv("KUBERAG_API_KEY")
    return {"Authorization": f"Bearer {key}"} if key else {}


API_URL = os.getenv('BACKEND_URL', 'http://localhost:8000').rstrip('/') + '/query'
DELAY_BETWEEN_CALLS = 10
REQUEST_TIMEOUT = 180


def detect_tool(thought_process):
    joined = ' '.join(thought_process).lower()
    if 'handled by guardrails' in joined or 'guardrails fired' in joined:
        return 'guardrails'
    if any(t in joined for t in ('intent: technical', 'search term:', 'context retrieved')):
        return 'retrieve_documents'
    if 'conversational' in joined or 'memory' in joined:
        return 'direct_answer'
    return 'unknown'


def save_results(dataset, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(dataset, indent=2, ensure_ascii=False), encoding='utf-8')
    temp.replace(path)


def run_pipeline(golden_dataset, progress_callback=None):
    dataset = copy.deepcopy(golden_dataset)
    run_id = uuid.uuid4().hex
    dataset['capture_version'] = 2
    dataset['run_id'] = run_id
    samples = dataset['rag_samples']
    output = Path(__file__).parent / 'results' / ('capture-' + run_id + '.json')
    for i, sample in enumerate(samples):
        sample.update(actual_response='', actual_contexts=[], actual_tools_called=[],
                      pipeline_status='error', pipeline_error='', http_status=None)
        if progress_callback:
            progress_callback(i, len(samples), sample['question'], 'calling')
        started = time.monotonic()
        try:
            resp = requests.post(API_URL, headers=backend_headers(), allow_redirects=False, json={'q':sample['question'], 'thread_id':f'eval-{run_id}-{i}'}, timeout=REQUEST_TIMEOUT)
            sample['http_status'] = resp.status_code
            resp.raise_for_status()
            data = resp.json()
            sample['actual_response'] = data.get('answer') or ''
            sample['actual_contexts'] = data.get('sources') or []
            sample['actual_tools_called'] = data.get('tools_called') or [detect_tool(data.get('thought_process') or [])]
            sample['guardrail_action'] = data.get('guardrail_action', 'unknown')
            sample['pipeline_status'] = data.get('status', 'unknown')
            if not sample['actual_response']:
                sample.update(pipeline_status='error', pipeline_error='empty_answer')
            elif sample['pipeline_status'] == 'error':
                sample['pipeline_error'] = 'backend_error'
        except requests.RequestException as exc:
            sample['pipeline_error'] = type(exc).__name__
        except (ValueError, TypeError) as exc:
            sample['pipeline_error'] = type(exc).__name__
        sample['latency_seconds'] = round(time.monotonic() - started, 3)
        save_results(dataset, output)
        if progress_callback:
            progress_callback(i, len(samples), sample['question'], 'done', sample['actual_response'])
        if i < len(samples) - 1:
            time.sleep(DELAY_BETWEEN_CALLS)
    return dataset


def load_golden_dataset():
    with open(Path(__file__).parent / 'golden_dataset.json', encoding='utf-8-sig') as stream:
        return json.load(stream)
