"""Wait for the active training lock, then run E7 evaluation after all checkpoints exist."""
import os
import subprocess
import sys
import time
from pathlib import Path
import msvcrt

ROOT = Path(__file__).resolve().parent
TRAIN = ROOT/'rl_runs/adaptive_beta_v1'
OUT = ROOT/'diagnostics/e7_vs_e5_512_v1'
OUT.mkdir(parents=True, exist_ok=True)
status = OUT/'queue_status.txt'
lock_path = TRAIN/'run.lock'

def write(message):
    status.write_text(time.strftime('%Y-%m-%d %H:%M:%S ') + message, encoding='utf-8')

def complete():
    return all((TRAIN/f'E7{variant}_r{repeat}'/'policy_0040.pt').is_file()
               for repeat in (1,2,3) for variant in 'ABC')

write('waiting for training completion')
while True:
    with open(lock_path, 'a+b') as lock:
        lock.seek(0)
        try:
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError:
            running = True
        else:
            running = False
            msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)
    if not running:
        if not complete():
            write('training stopped before completion; evaluation not started')
            sys.exit(1)
        break
    time.sleep(30)

write('training complete; evaluation running')
with (OUT/'queue_output.log').open('a', encoding='utf-8') as log:
    result = subprocess.run([sys.executable, '-B', '-u', str(ROOT/'evaluate_e7.py')],
                            cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
write(f'evaluation exited with code {result.returncode}')
sys.exit(result.returncode)
