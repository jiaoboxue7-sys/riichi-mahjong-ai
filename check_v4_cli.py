"""Exercise refusal/help paths only; never permits training or benchmark updates."""
import json
from pathlib import Path
import subprocess
import sys


def main():
    forbidden = Path('v4_repair/cli_must_not_create_training_output')
    if forbidden.exists():
        raise SystemExit('Safety marker path already exists; refusing test')
    commands = [
        (['train_tenhou_imitation.py', '--help'], 0),
        (['train_tenhou_imitation.py', '--epochs', '0', '--output', str(forbidden)], 2),
        (['dump_predictions.py', '--checkpoint', 'tenhou_imitation_v3/best.pth',
          '--output', str(forbidden)+'.npz'], 2),
        (['compare_runs.py', '--a', 'missing', '--b', 'missing', '--repeats', '0'], 2),
        (['benchmark_tenhou_pipeline.py', '--stage', 'steps'], 2),
        (['benchmark_tenhou_confirm.py'], 2),
        (['verify_tenhou_updates.py'], 2)]
    rows = []
    for args, expected in commands:
        completed = subprocess.run([sys.executable, *args], capture_output=True, text=True, errors='replace', timeout=30)
        rows.append({'args': args, 'exit_code': completed.returncode, 'expected': expected,
                     'output': completed.stdout+completed.stderr})
        if completed.returncode != expected:
            raise AssertionError(rows[-1])
    if forbidden.exists() or Path(str(forbidden)+'.npz').exists():
        raise AssertionError('Refusal path created output')
    Path('v4_repair/cli_checks.json').write_text(json.dumps(rows, indent=2), 'utf-8')
    print('7 CLI help/refusal checks passed; no optimizer updates', flush=True)


if __name__ == '__main__':
    main()
