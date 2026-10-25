"""Finish the preregistered evaluation after all matched trainings complete."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys
import time

from replicate_stop_gradient import ROOT, validate
from train_ablation import write_json


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--wait-for-training',action='store_true')
    a=p.parse_args();validate(ROOT)
    while not (ROOT/'training_report.json').exists():
        if not a.wait_for_training:raise ValueError('Training not complete')
        time.sleep(10)
    assert json.loads((ROOT/'training_report.json').read_text(encoding='utf-8'))['completed']
    stages=[('regression',['regress_stop_gradient_replication.py']),
        ('games',['evaluate_stop_gradient_replication.py','generate','--workers','12']),
        ('replays',['evaluate_stop_gradient_replication.py','audit','--workers','8']),
        ('statistics',['stop_gradient_replication_stats.py']),
        ('tests',['verify_stop_gradient_replication.py']),
        ('report',['summarize_stop_gradient_replication.py'])]
    status=dict(completed=False,started_utc=datetime.now(timezone.utc).isoformat(),stages=[])
    for name,command in stages:
        validate(ROOT);print('START '+name,flush=True)
        status['active_stage']=name;write_json(ROOT/'pipeline_status.json',status)
        started=time.time();logpath=ROOT/'logs'/f'{name}.log'
        with logpath.open('w',encoding='utf-8') as log:
            result=subprocess.run([sys.executable,*command],stdout=log,stderr=subprocess.STDOUT,
                creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        status['stages'].append(dict(name=name,exit_code=result.returncode,seconds=time.time()-started,log=str(logpath)))
        write_json(ROOT/'pipeline_status.json',status)
        if result.returncode:raise RuntimeError(f'{name} failed; inspect {logpath}')
        print('COMPLETE '+name,flush=True)
    validate(ROOT);status.update(completed=True,active_stage=None,finished_utc=datetime.now(timezone.utc).isoformat())
    write_json(ROOT/'pipeline_status.json',status);print('ENTIRE REPLICATION COMPLETE',flush=True)


if __name__=='__main__':main()
