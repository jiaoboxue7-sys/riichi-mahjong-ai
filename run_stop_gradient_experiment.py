"""Prepare worker folders sequentially before the parallel training launcher."""
import argparse
from pathlib import Path
import subprocess
import sys

from stop_gradient_policy import SPECS


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,default=Path('stop_gradient_results'))
    p.add_argument('--seed',type=int,default=20261027);p.add_argument('--epochs',type=int,default=12)
    p.add_argument('--threads',type=int,default=2);args=p.parse_args()
    if (args.output/'preregistration.json').exists():p.error('Choose a fresh experiment directory')
    for group in SPECS:(args.output/'runs'/group).mkdir(parents=True,exist_ok=True)
    command=[sys.executable,'run_stop_gradient_training.py','--output',str(args.output),'--seed',str(args.seed),
             '--epochs',str(args.epochs),'--threads',str(args.threads)]
    result=subprocess.run(command,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    raise SystemExit(result.returncode)


if __name__=='__main__':main()
