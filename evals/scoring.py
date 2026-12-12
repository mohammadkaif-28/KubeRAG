"""Serial metric scoring with resumable, atomic per-sample checkpoints."""
import asyncio
import hashlib
import json
import math
from pathlib import Path
from types import SimpleNamespace

# Score identity tracks the scoring protocol, not edits to logging or retry logic.
# Bump on changes to prompts, formulas, embedding model, or sample semantics.
PROTOCOL = 'ragas-standard-full-evidence-minilm-l6-v2-v1'
_PRIOR_IMPLEMENTATION = '59508fd371e992752afdaa1e4d06f5bed20dedc3e1ea43aa744f83aa6f888c53'


def score_key(label, settings, payload):
    identity = {'metric': label, 'settings': settings, 'input': payload}
    return hashlib.sha256(json.dumps(identity, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def cached_score(directory, label, settings, payload):
    candidates = [settings]
    if settings.get('implementation') == 'ragas-standard-full-evidence-minilm-l6-v2-v1':
        candidates.append(dict(settings, implementation=_PRIOR_IMPLEMENTATION))
    for config in candidates:
        path = Path(directory) / (score_key(label, config, payload) + '.json')
        if not path.exists():
            continue
        try:
            saved = json.loads(path.read_text(encoding='utf-8'))
            if (saved['status'] == 'ok' and saved['metric'] == label
                    and saved['settings'] == config and math.isfinite(saved['value'])):
                return saved['value']
        except (ValueError, TypeError, KeyError):
            continue
    return None


class JudgeUnavailableError(RuntimeError):
    """Systemic judge failure: stop the run while preserving completed checkpoints."""
    def __init__(self, message, retry_after=None):
        self.message = message
        self.retry_after = retry_after
        super().__init__(message + (f' Retry after {retry_after}s.' if retry_after else ''))


class SampleOutputError(RuntimeError):
    """A known provider output failure. Only sanitized diagnostics are allowed."""


def _json_failure(exc):
    # Instructor wraps provider errors; inspect causes without persisting raw output.
    seen = set()
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        if getattr(exc, 'code', None) in ('output_parse_failed', 'json_validate_failed') or any(
                term in str(exc).lower() for term in
                ('failed to validate json', 'json_validate_failed', 'output_parse_failed', 'validation error', 'invalid json')):
            return True
        exc = exc.__cause__ or exc.__context__
    return False


async def score_samples(metric, inputs, *, label, settings, directory,
                        cooldown=40, status_cb=None, defer_index=None):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    scores = [None] * len(inputs)
    called = False
    # Only change execution order. Checkpoints and output stay in capture order.
    for index in sorted(range(len(inputs)), key=lambda i: i == defer_index):
        payload = inputs[index]
        if payload is None:
            scores[index] = SimpleNamespace(value=float('nan'), error='pipeline_missing_response')
            continue
        key = score_key(label, settings, payload)
        path = directory / (key + '.json')
        cached = cached_score(directory, label, settings, payload)
        if cached is not None:
            scores[index] = SimpleNamespace(value=cached, error='')
            if status_cb:
                status_cb(f'{label}: restored sample {index + 1}/{len(inputs)}')
            continue
        if called:
            await asyncio.sleep(cooldown)
        called = True
        value, error = None, ''
        for attempt in range(2):
            try:
                judge = getattr(metric, 'llm', None)
                if hasattr(judge, 'begin_sample'):
                    judge.begin_sample(key)
                result = await metric.ascore(**payload)
                value = float(result.value)
                if not math.isfinite(value):
                    raise ValueError('Metric returned a non-finite score')
                break
            except JudgeUnavailableError as exc:
                raise JudgeUnavailableError(
                    f'{label} sample {index + 1}/{len(inputs)}: {exc.message}', exc.retry_after
                ) from None
            except SampleOutputError as exc:
                # An unmetered HTTP failure already holds its full reservation.
                # No second automatic charge for this row during the same run.
                error = str(exc)
                break
            except Exception as exc:
                is_json = _json_failure(exc)
                if is_json and attempt == 0:
                    if status_cb:
                        status_cb(f'{label}: retrying JSON failure on sample {index + 1}')
                    await asyncio.sleep(cooldown)
                    continue
                error = 'judge_json_validation' if is_json else type(exc).__name__ + (':http_' + str(exc.status_code) if hasattr(exc, 'status_code') else '')
                value = None
                break
        saved = {'status': 'error' if error else 'ok', 'value': value, 'error': error,
                 'metric': label, 'sample_index': index, 'settings': settings}
        temporary = path.with_suffix('.tmp')
        temporary.write_text(json.dumps(saved, ensure_ascii=False, allow_nan=False), encoding='utf-8')
        temporary.replace(path)
        scores[index] = SimpleNamespace(value=float('nan') if value is None else value, error=error)
        if status_cb:
            status_cb(f'{label}: sample {index + 1}/{len(inputs)} — {error or "saved"}')
    return scores
