"""Persist whole-project tests after both completed, audited follow-up cohorts."""
import sys
import hashlib
import json
from pathlib import Path
import time
import unittest

from danger_calibration import sha
from strategy_followup_training import ROOT,COHORTS,read,validate
from train_ablation import write_json
from evaluate_independent_calibration import round_layout


def main():
    p=validate();assert read(ROOT/'training_report.json')['completed']
    for c in COHORTS:
        for name in ('match_audit.json','regression_report.json','comparison_report.json'):assert read(ROOT/c/name)['completed']
    # This is a new cross-cohort integrity check, not another native replay.
    layouts={};records=0
    for cohort in COHORTS:
        for entry in read(ROOT/cohort/'match_audit.json')['trace_audit']:
            payload=Path(entry['path']).read_bytes()
            assert hashlib.sha256(payload).hexdigest()==entry['sha256']
            game=json.loads(payload);records+=1
            for event in game['mjai_events']:
                if event['type']=='start_kyoku':layouts.setdefault(round_layout(event),set()).add(entry['seed'])
    reused={k:sorted(v) for k,v in layouts.items() if len(v)>1}
    assert records==11776 and not reused
    write_json(ROOT/'global_trace_integrity.json',dict(completed=True,formal_records=records,
        record_sha256_unchanged_since_replay=True,distinct_start_layouts=len(layouts),
        cross_seed_reused_start_layouts=0,scope='both new cohorts, including cross-cohort reuse'))
    started=time.time();suite=unittest.defaultTestLoader.discover('tests',pattern='test*.py')
    result=unittest.TextTestRunner(verbosity=2).run(suite);validate()
    report=dict(completed=result.wasSuccessful() and not result.skipped,tests_run=result.testsRun,
        failures=len(result.failures),errors=len(result.errors),skipped=len(result.skipped),
        details=[dict(test=str(t),traceback=s) for t,s in result.failures+result.errors],
        skip_details=[dict(test=str(t),reason=s) for t,s in result.skipped],seconds=time.time()-started,
        default_unchanged=sha('defensive_results/best.pth')==p['base_sha256'])
    write_json(ROOT/'test_report.json',report)
    sys.exit(0 if report['completed'] else 1)


if __name__=='__main__':main()
