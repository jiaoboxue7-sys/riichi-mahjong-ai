"""Wait for the active beta=2 E5 repeat 2 run, then run remaining experiments."""
import json
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'rl_runs' / 'queue_remaining_e1b_20261205'
ACTIVE = ROOT / 'rl_runs' / 'e1b_mixed_beta2_v1_E5_2610000000'
JOBS = [('train_e1b_gate_beta2.py', arm, 3) for arm in ('E4', 'E5')]
JOBS += [('train_e1b_gate.py', arm, repeat) for repeat in (1, 2, 3) for arm in ('E4', 'E5')]


def status(state, **details):
    data = dict(state=state, time=datetime.now().isoformat(), **details)
    temp = OUT / 'status.tmp'
    temp.write_text(json.dumps(data, indent=2), encoding='utf8')
    temp.replace(OUT / 'status.json')


def main():
    import torch
    OUT.mkdir(parents=True, exist_ok=True)
    status('waiting', target=str(ACTIVE))
    while True:
        checkpoint = ACTIVE / 'policy_0040.pt'
        latest = ACTIVE / 'latest.pt'
        history = ACTIVE / 'history.json'
        if checkpoint.is_file() and latest.is_file() and history.is_file():
            saved = torch.load(latest, map_location='cpu', weights_only=True)
            final = torch.load(checkpoint, map_location='cpu', weights_only=True)
            rows = json.loads(history.read_text(encoding='utf8'))
            manifest = json.loads((ACTIVE / 'manifest.json').read_text(encoding='utf8'))
            if (len(rows) == 40 and len(saved['history']) == 40 and final['update'] == 40
                    and saved['config'] == final['config'] == manifest):
                break
        time.sleep(30)
    for script, arm, repeat in JOBS:
        name = f'{Path(script).stem}_{arm}_repeat{repeat}'
        status('running', job=name)
        with (OUT / f'{name}.log').open('a', encoding='utf8') as log:
            result = subprocess.run([sys.executable, '-u', '-B', str(ROOT / script), 'full',
                                     '--arm', arm, '--repeat', str(repeat)], cwd=ROOT,
                                    stdout=log, stderr=subprocess.STDOUT)
        if result.returncode:
            status('failed', job=name, returncode=result.returncode)
            raise SystemExit(result.returncode)
    status('completed', jobs=len(JOBS))


if __name__ == '__main__':
    try:
        main()
    except Exception as exc:
        OUT.mkdir(parents=True, exist_ok=True)
        status('failed', error=repr(exc))
        raise
