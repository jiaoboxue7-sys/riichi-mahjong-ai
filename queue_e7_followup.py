"""Wait for e7c_vs_e7b_512_v1 to finish, then run E7C-vs-E7B analysis and online margin ablation."""
import argparse
import msvcrt
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
E7C_VS_E7B = ROOT / 'diagnostics' / 'e7c_vs_e7b_512_v1'
STATUS = ROOT / 'diagnostics' / 'e7_followup_queue_status.txt'
LOG = ROOT / 'diagnostics' / 'e7_followup_queue.log'


def write_status(message):
    STATUS.parent.mkdir(parents=True, exist_ok=True)
    STATUS.write_text(time.strftime('%Y-%m-%d %H:%M:%S ') + message + '\n', encoding='utf-8')


def lock_busy(lock_path):
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with open(lock_path, 'a+b') as fh:
        fh.seek(0)
        try:
            msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError:
            return True
        msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
        return False


def e7c_vs_e7b_complete():
    return all((E7C_VS_E7B / f'r{r}' / 'report.json').is_file() for r in (1, 2, 3))


def run_step(cmd, label):
    write_status(f'running {label}')
    with LOG.open('a', encoding='utf-8') as log:
        log.write(f'\n=== {time.strftime("%Y-%m-%d %H:%M:%S")} {label} ===\n')
        log.flush()
        proc = subprocess.run(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
    if proc.returncode != 0:
        write_status(f'{label} failed with exit code {proc.returncode}')
        sys.exit(proc.returncode)
    write_status(f'completed {label}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, choices=range(1, 9), default=4)
    parser.add_argument('--ablation-mode', choices=('median', 'zero'), default='median')
    parser.add_argument('--poll-seconds', type=int, default=20)
    args = parser.parse_args()

    lock_path = E7C_VS_E7B / 'run.lock'
    write_status('waiting for e7c_vs_e7b_512_v1 completion')
    while True:
        if not lock_busy(lock_path):
            if not e7c_vs_e7b_complete():
                write_status('e7c_vs_e7b_512_v1 lock released before all 3 reports existed; aborting')
                sys.exit(1)
            break
        time.sleep(args.poll_seconds)

    run_step(
        [sys.executable, '-B', '-u', str(ROOT / 'analyze_e7_behavior_and_margin.py'),
         '--mode', 'e7c_vs_e7b', '--blocks-per-table', '4'],
        'e7c_vs_e7b_analysis',
    )
    run_step(
        [sys.executable, '-B', '-u', str(ROOT / 'evaluate_e7c_margin_ablation.py'),
         '--workers', str(args.workers), '--ablation-mode', args.ablation_mode],
        f'e7c_margin_{args.ablation_mode}_ablation',
    )
    write_status('all e7 followup tasks completed successfully')


if __name__ == '__main__':
    main()
