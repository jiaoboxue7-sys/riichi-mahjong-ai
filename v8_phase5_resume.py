"""Resume helpers for V8 Phase 5 evaluations."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import tempfile

import numpy as np


def file_identity(path: Path) -> dict:
    path = path.resolve(strict=True)
    with path.open('rb') as source:
        digest = hashlib.file_digest(source, 'sha256').hexdigest()
    return {'path': str(path), 'sha256': digest}


def policy_identity(path: Path) -> dict:
    sidecar = path.with_suffix('.calibration.json')
    return {'checkpoint': file_identity(path),
            'calibration': file_identity(sidecar) if sidecar.is_file() else None}


def resume_manifest(**settings) -> dict:
    payload = json.dumps({'version': 1, **settings}, sort_keys=True, allow_nan=False)
    return {'settings': json.loads(payload), 'sha256': hashlib.sha256(payload.encode('utf8')).hexdigest()}


def load_progress(path: Path, resume: bool, manifest: dict) -> dict:
    if not path.exists():
        return {'manifest': manifest}
    if not resume:
        raise ValueError(f'{path} already exists; use --resume with the original arguments or a fresh --output.')
    try:
        state = json.loads(path.read_text(encoding='utf8'))
    except (OSError, ValueError) as exc:
        raise ValueError(f'Could not read checkpoint {path}; preserved unchanged.') from exc
    if not isinstance(state, dict) or 'manifest' not in state:
        raise ValueError(f'Legacy checkpoint {path} has no verified configuration; use a fresh --output.')
    if state['manifest'] != manifest:
        raise ValueError(f'Resume configuration differs from {path}; use the original arguments or a fresh --output.')
    return state


def write_json_atomic(path: Path, payload: dict, *, indent: int | None = None) -> None:
    # Same-directory staging keeps the replacement on one filesystem and preserves the old
    # valid checkpoint even if the process stops while serializing the next completed block.
    tmp = None
    try:
        with tempfile.NamedTemporaryFile(
            mode='w', encoding='utf8', dir=path.parent, prefix=f'.{path.name}.', delete=False
        ) as file:
            tmp = Path(file.name)
            json.dump(payload, file, indent=indent)
            file.flush()
            os.fsync(file.fileno())
        os.replace(tmp, path)
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)


def match_rng(run_seed: int, wall_seed: int, seat: int, stream: int):
    return np.random.default_rng(np.random.SeedSequence([run_seed, wall_seed, seat, stream]))
