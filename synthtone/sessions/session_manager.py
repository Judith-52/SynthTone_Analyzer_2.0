from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
import json
import math
from typing import Any


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


def _safe(value: Any) -> Any:
    """Turn NumPy scalar/arrays and non-finite floats into JSON-safe values."""
    if hasattr(value, 'item') and not isinstance(value, (str, bytes)):
        try:
            return _safe(value.item())
        except (ValueError, TypeError):
            pass
    if isinstance(value, dict):
        return {str(k): _safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_safe(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, (str, bool, int, float)) or value is None:
        return value
    return str(value)


@dataclass
class Attempt:
    file: str
    timestamp: str
    result: dict[str, Any]
    note: str = ''

    @property
    def score(self) -> float | None:
        value = self.result.get('diagnostic_scores', {}).get('overall')
        return float(value) if isinstance(value, (int, float)) else None


@dataclass
class AnalysisSession:
    reference_file: str
    reference_result: dict[str, Any]
    created_at: str = field(default_factory=_now)
    attempts: list[Attempt] = field(default_factory=list)
    status: str = 'active'
    version: str = 'stage5-v1'

    def __post_init__(self):
        self.reference_file = str(Path(self.reference_file).expanduser().resolve())
        if self.status not in ('active', 'finished'):
            raise ValueError('Unknown session status')

    def add_attempt(self, candidate_file: str, result: dict, note: str = '') -> Attempt:
        if self.status != 'active':
            raise RuntimeError('Session is finished. Start a new reference session.')
        candidate = str(Path(candidate_file).expanduser().resolve())
        if candidate == self.reference_file:
            raise ValueError('The candidate must be a different WAV file from the reference.')
        # Guard against stale/cross-session worker results.
        result_ref = str(Path(result.get('reference_file', '')).expanduser().resolve())
        result_cand = str(Path(result.get('candidate_file', '')).expanduser().resolve())
        if result_ref != self.reference_file or result_cand != candidate:
            raise ValueError('Comparison results do not match the selected reference/candidate files.')
        attempt = Attempt(candidate, _now(), _safe(result), note)
        self.attempts.append(attempt)
        return attempt

    def finish(self):
        self.status = 'finished'

    def to_dict(self) -> dict:
        return _safe({'version': self.version, 'status': self.status,
                      'created_at': self.created_at, 'reference_file': self.reference_file,
                      'reference_result': self.reference_result,
                      'attempts': [a.__dict__ for a in self.attempts]})

    def save(self, path: str | Path) -> Path:
        destination = Path(path).expanduser().resolve()
        destination.parent.mkdir(parents=True, exist_ok=True)
        tmp = destination.with_suffix(destination.suffix + '.tmp')
        tmp.write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
        tmp.replace(destination)
        return destination

    @classmethod
    def load(cls, path: str | Path) -> 'AnalysisSession':
        payload = json.loads(Path(path).read_text(encoding='utf-8'))
        if payload.get('version') != 'stage5-v1':
            raise ValueError('Unsupported session format')
        obj = cls(reference_file=payload['reference_file'],
                  reference_result=payload.get('reference_result', {}),
                  created_at=payload.get('created_at', _now()),
                  status=payload.get('status', 'active'))
        for entry in payload.get('attempts', []):
            obj.attempts.append(Attempt(file=entry['file'],
                                        timestamp=entry['timestamp'],
                                        result=entry['result'],
                                        note=entry.get('note', '')))
        return obj
