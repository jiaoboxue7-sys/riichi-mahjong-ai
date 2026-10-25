"""Stage available cells, then finish both preregistered cohorts without selection."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime,timezone
import subprocess
import sys
import time

from strategy_followup_training import ROOT,OLD_SEEDS,CELLS,read,validate
from train_ablation import write_json


def wait_for(paths):
    while not all(p.exists() for p in paths):time.sleep(10)
    assert all(read(p)['completed'] for p in paths)


def stage(name,args):
    validate();print('START '+name,flush=True);started=time.time()
    with (ROOT/'logs'/f'{name}.log').open('w',encoding='utf-8') as log:
        result=subprocess.run([sys.executable,*args],stdout=log,stderr=subprocess.STDOUT,
            creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    write_json(ROOT/'logs'/f'{name}_status.json',dict(completed=result.returncode==0,exit_code=result.returncode,seconds=time.time()-started))
    if result.returncode:raise RuntimeError('Failed stage '+name)
    print('COMPLETE '+name,flush=True)


def finish_frozen():
    wait_for([ROOT/'frozen_confirmation'/'generation_report.json'])
    stage('frozen_audit',['mahjong_experiment.py','audit','--cohort','frozen_confirmation','--workers','6'])
    stage('frozen_confirmation_statistics',['mahjong_experiment_statistics.py','--cohort','frozen_confirmation'])


def finish_g1():
    # Existing frozen-only generation runs separately. Start additional G1
    # games after the first three training workers free their CPUs.
    wait_for([ROOT/'runs'/str(s)/'training_report.json' for s in OLD_SEEDS])
    keys=[f'{s}_{g}' for s in OLD_SEEDS for g in CELLS]+['defensive']
    stage('g1_early_games',['mahjong_experiment.py','generate','--cohort','g1_replication','--workers','6','--keys',*keys])
    wait_for([ROOT/'training_report.json'])
    stage('g1_regression',['mahjong_experiment.py','regression','--cohort','g1_replication'])
    stage('g1_remaining_games',['mahjong_experiment.py','generate','--cohort','g1_replication','--workers','12'])
    stage('g1_audit',['mahjong_experiment.py','audit','--cohort','g1_replication','--workers','8'])
    stage('g1_replication_statistics',['mahjong_experiment_statistics.py','--cohort','g1_replication'])


def main():
    validate();started=datetime.now(timezone.utc).isoformat()
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures=[pool.submit(finish_frozen),pool.submit(finish_g1)]
        for f in futures:f.result()
    stage('all_tests',['verify_strategy_followup.py'])
    stage('reports',['summarize_strategy_followup.py'])
    validate()
    write_json(ROOT/'pipeline_status.json',dict(completed=True,started_utc=started,
        finished_utc=datetime.now(timezone.utc).isoformat(),formal_records=11776,default_changed=False,reinforcement_learning=False))
    print('BOTH EXPERIMENTS COMPLETE',flush=True)


if __name__=='__main__':main()
