"""Run the frozen v5 command, record completion, and verify protected originals."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from datetime import datetime, timezone


ROOT = Path(__file__).resolve().parents[1]
RUN = Path(__file__).resolve().parent


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def save_status(**fields):
    status = {'updated_utc': datetime.now(timezone.utc).isoformat(), **fields}
    temporary = RUN / 'status.tmp'
    temporary.write_text(json.dumps(status, indent=2), encoding='utf-8')
    temporary.replace(RUN / 'status.json')


def verify_protected(records):
    changed = [name for name, record in records.items()
               if not (ROOT / name).is_file() or sha256(ROOT / name) != record['sha256']]
    return {'checked_files': len(records), 'changed_or_missing': changed,
            'all_original_files_unchanged': not changed}


def main():
    launch = json.loads((RUN / 'launch.json').read_text(encoding='utf-8'))
    protected = json.loads((RUN / 'protected_before.json').read_text(encoding='utf-8'))
    output = ROOT / launch['output']
    try:
        # Refuse accidental reruns, including partial runs without best.pth.
        output.mkdir(exist_ok=False)
        assert '--evaluate-test' not in launch['arguments']
        assert launch['arguments'][launch['arguments'].index('--data') + 1] == 'tenhou_data_v2'
        for name, expected in launch['frozen_sha256'].items():
            if sha256(ROOT / name) != expected:
                raise RuntimeError(f'Frozen input changed before launch: {name}')
        save_status(state='running', supervisor_pid=os.getpid(), output=str(output))
        environment = os.environ.copy()
        environment['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
        command = [sys.executable, '-u', 'train_tenhou_imitation.py', *launch['arguments']]
        with (RUN / 'training.log').open('x', encoding='utf-8') as log:
            result = subprocess.run(command, cwd=ROOT, env=environment,
                                    stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                    creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0)
        protection = verify_protected(protected)
        (RUN / 'protected_after.json').write_text(json.dumps(protection, indent=2), encoding='utf-8')
        if result.returncode:
            raise RuntimeError(f'Training exited {result.returncode}; see training.log')
        report = json.loads((output / 'report.json').read_text(encoding='utf-8'))
        if report['initial_test'] is not None or report['imitation_test'] is not None:
            raise RuntimeError('Unexpected test metrics; preserve artifacts and investigate')
        if report['config']['evaluate_test'] or list(output.glob('*test*.npz')):
            raise RuntimeError('Unexpected test evaluation artifacts')
        if not protection['all_original_files_unchanged']:
            raise RuntimeError('Protected originals changed; see protected_after.json')
        frozen = {p.relative_to(ROOT).as_posix(): sha256(p)
                  for p in sorted(output.iterdir()) if p.is_file()}
        (RUN / 'candidate_frozen.json').write_text(json.dumps({
            'frozen_utc': datetime.now(timezone.utc).isoformat(), 'sha256': frozen,
            'selection': 'lowest validation weighted NLL', 'gold_evaluated': False,
            'old_test_evaluated': False}, indent=2), encoding='utf-8')
        save_status(state='complete', best_epoch=report['best_epoch'],
                    epochs_completed=report['epochs_completed'],
                    elapsed_seconds=report['elapsed_seconds'], output=str(output),
                    old_test_evaluated=False, gold_evaluated=False)
    except BaseException as error:
        save_status(state='failed', error=repr(error), output=str(output))
        raise


if __name__ == '__main__':
    main()
