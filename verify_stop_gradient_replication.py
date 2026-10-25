"""Run the entire regression suite and persist machine-readable evidence."""
import json
import sys
import time
import unittest

from danger_calibration import sha
from replicate_stop_gradient import ROOT,validate
from train_ablation import write_json


def main():
    prereg=validate(ROOT)
    for name in ('training_report.json','regression_report.json','match_audit.json'):
        assert json.loads((ROOT/name).read_text(encoding='utf-8'))['completed']
    started=time.time()
    suite=unittest.defaultTestLoader.discover('tests',pattern='test*.py')
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    validate(ROOT)
    report=dict(completed=result.wasSuccessful() and not result.skipped,tests_run=result.testsRun,
        failures=len(result.failures),errors=len(result.errors),skipped=len(result.skipped),
        failure_details=[dict(test=str(t),traceback=s) for t,s in result.failures+result.errors],
        skip_details=[dict(test=str(t),reason=s) for t,s in result.skipped],
        seconds=time.time()-started,default_sha256=sha('defensive_results/best.pth'),
        default_unchanged=sha('defensive_results/best.pth')==prereg['base_sha256'])
    write_json(ROOT/'test_report.json',report)
    sys.exit(0 if report['completed'] else 1)


if __name__=='__main__':main()
