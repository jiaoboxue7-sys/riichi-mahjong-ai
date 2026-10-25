"""Run required backend tests and write a machine-readable coverage report."""
import argparse
import json
import hashlib
from pathlib import Path
import platform
import time
import unittest

from env_adapter import ENGINE_VERSION, ROOT, RULE_FLAGS


class RecordingResult(unittest.TextTestResult):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.records = []

    def startTest(self, test):
        self.started = time.perf_counter()
        super().startTest(test)

    def record(self, test, status, detail=None):
        fn = getattr(test, test._testMethodName)
        self.records.append({'test': test.id(), 'status': status,
                             'rule_cases': list(getattr(fn, 'rule_cases', ())),
                             'seconds': time.perf_counter()-self.started,
                             'detail': detail})

    def addSuccess(self, test):
        super().addSuccess(test)
        self.record(test, 'passed')

    def addFailure(self, test, err):
        super().addFailure(test, err)
        self.record(test, 'failed', self._exc_info_to_string(err, test))

    def addError(self, test, err):
        super().addError(test, err)
        self.record(test, 'error', self._exc_info_to_string(err, test))

    def addSkip(self, test, reason):
        super().addSkip(test, reason)
        self.record(test, 'skipped', reason)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, default=ROOT/'match_results'/'test_report.json')
    args = p.parse_args()
    loader = unittest.TestLoader()
    suite = loader.discover(str(ROOT/'tests'), pattern='test_full_game.py', top_level_dir=str(ROOT))
    result = unittest.TextTestRunner(verbosity=2, resultclass=RecordingResult).run(suite)
    passed_cases = {case for r in result.records if r['status']=='passed' for case in r['rule_cases']}
    partial = {'R11': 'Called-away river tile is retained; full combined furiten/call scenario not yet tested.',
               'R24': 'Last-discard/exhaustive flow exercised; dedicated last-discard Ron and forbidden-call fixture pending.'}
    report = {
        'python_version': platform.python_version(),
        'rules_sha256': hashlib.sha256((ROOT/'本项目四人日本立直麻将规则规范_v1.md').read_bytes()).hexdigest(),
        'engine': f'riichienv=={ENGINE_VERSION}', 'mode': '4p-red-half',
        'rule_flags': RULE_FLAGS, 'tests_run': result.testsRun,
        'passed': sum(r['status']=='passed' for r in result.records),
        'failures': len(result.failures), 'errors': len(result.errors),
        'skipped': len(result.skipped),
        'success': result.wasSuccessful() and not result.skipped,
        'coverage': {f'R{i:02d}': {
            'status': ('partial' if f'R{i:02d}' in partial else 'tested') if f'R{i:02d}' in passed_cases else 'not_passed',
            'note': partial.get(f'R{i:02d}', 'Specific assertions in referenced tests; not exhaustive proof.'),
            'tests': [r['test'] for r in result.records if f'R{i:02d}' in r['rule_cases']],
        } for i in range(1,33)},
        'unresolved_rulebook_items': [f'U{i}' for i in range(1,11)],
        'records': result.records,
        'scope': 'Real backend rule fixtures, scoring components, audited complete matches and exact action replay. '
                 'Not a complete Tenhou certification; natural stress matches do not guarantee every rare branch.',
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(f'Test report: {args.output}')
    return 0 if report['success'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
