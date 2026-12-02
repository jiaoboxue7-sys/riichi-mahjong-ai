"""OOM classification/retry and real epoch-boundary weight recovery on CPU."""
import contextlib
import io
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch
import numpy as np

from tenhou_pipeline import ShardCache
from train_v6 import fit, weight_resume
from v4_statistics import sha256
from v6_common import corpus, run_config
from v6_losses import is_cuda_oom, optimizer_update
from v6_policy import FORMAT, V6Policy, load_checkpoint
from tests.test_v6_evaluation import own_corpus
from tests.test_v6_policy import temporary_directory


class OOMRecoveryTests(unittest.TestCase):
    def test_oom_classification_and_other_faults(self):
        self.assertTrue(is_cuda_oom(torch.cuda.OutOfMemoryError('allocation failed')))
        self.assertTrue(is_cuda_oom(torch.cuda.AcceleratorError('CUDA error: out of memory')))
        self.assertTrue(is_cuda_oom(torch.cuda.AcceleratorError('cudaErrorMemoryAllocation')))
        for error in (torch.cuda.AcceleratorError('CUDA error: an illegal memory access'),
                      RuntimeError('CUDA error: out of memory'), ValueError('out of memory')):
            self.assertFalse(is_cuda_oom(error))

    def run_retry(self, errors, micro=128, device='cuda'):
        model = torch.nn.Linear(1, 1)
        optimizer = torch.optim.SGD(model.parameters(), lr=.01)
        scheduler = Mock()
        calls = []
        def backward(*args):
            calls.append(args[5])
            if errors:
                error = errors.pop(0)
                if error is not None:
                    # Simulate gradients already accumulated before the OOM.
                    for p in model.parameters():
                        p.grad = torch.full_like(p, 99.)
                    raise error
            self.assertTrue(all(p.grad is None for p in model.parameters()))
            for p in model.parameters():
                p.grad = torch.ones_like(p)
            return {'all': 1.}, [], []
        inputs = (SimpleNamespace(device=SimpleNamespace(type=device)), None, None, None)
        with patch('v6_losses.denominators', return_value={'all': torch.tensor(1)}), \
             patch('v6_losses._backward_batch', side_effect=backward), \
             patch('torch.cuda.empty_cache') as empty_cache, \
             patch.object(optimizer, 'step', wraps=optimizer.step) as step:
            try:
                result = optimizer_update(model, optimizer, inputs, None, recipe='new',
                    weights=None, micro_size=micro, scheduler=scheduler)
            except RuntimeError:
                step.assert_not_called()
                scheduler.step.assert_not_called()
                raise
            return result, calls, empty_cache.call_count, step.call_count, scheduler.step.call_count

    def test_normal_and_retry_paths_step_once_and_discard_partial_gradients(self):
        result, calls, empty, steps, schedule = self.run_retry([])
        self.assertEqual((result['micro_size'], calls, empty, steps, schedule), (128, [128], 0, 1, 1))
        for error in (torch.cuda.OutOfMemoryError('oom'),
                      torch.cuda.AcceleratorError('CUDA error: out of memory')):
            result, calls, empty, steps, schedule = self.run_retry([error])
            self.assertEqual((result['micro_size'], calls, empty, steps, schedule),
                             (64, [128, 64], 1, 1, 1))

    def test_no_retry_for_64_cpu_other_faults_or_second_oom(self):
        cases = [([torch.cuda.OutOfMemoryError('oom')], 64, 'cuda'),
                 ([torch.cuda.OutOfMemoryError('oom')], 128, 'cpu'),
                 ([torch.cuda.AcceleratorError('illegal memory access')], 128, 'cuda'),
                 ([torch.cuda.OutOfMemoryError('oom'), torch.cuda.OutOfMemoryError('again')], 128, 'cuda')]
        for errors, micro, device in cases:
            with self.subTest(micro=micro, device=device), self.assertRaises(RuntimeError):
                self.run_retry(errors, micro, device)


class WeightResumeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_real_partial_run_resume_preserves_source_and_global_schedule(self):
        with temporary_directory() as td, contextlib.redirect_stdout(io.StringIO()):
            root = Path(td)
            own_corpus(root)
            sets, weights = corpus(root, expected_sha=sha256(root/'dataset_manifest.json'))
            config = run_config('D', 20261030, 'dropout010')
            config.update(width=16, layers=1, heads=4, epochs=2)
            source = root/'source'; source.mkdir()
            fit(V6Policy(16, 1, 4, block_dropout=.1, riichi_head_dropout=.1), root=root,
                sets=sets, weights=weights, config=config, output=source,
                device='cpu', cache=ShardCache(0), epochs=1)
            hashes = {p.name: sha256(p) for p in source.iterdir()}
            resumed = root/'resumed'; resumed.mkdir()
            resumed_config = {**config, 'micro_size': 64}
            result = fit(V6Policy(16, 1, 4, block_dropout=.1, riichi_head_dropout=.1), root=root,
                sets=sets, weights=weights, config=resumed_config, output=resumed,
                device='cpu', cache=ShardCache(0), resume_from=source/'last.pth')
            history = json.loads((resumed/'history.json').read_text('utf-8'))
            self.assertEqual([r['epoch'] for r in history], [1, 2])
            self.assertEqual(history[1]['updates'], 2)
            self.assertEqual(history[1]['effective_micro'], 64)
            self.assertEqual(history[1]['learning_rate'], 0.)  # global step 2/2, not reset warmup
            self.assertTrue(result['training_complete'])
            self.assertFalse(result['config']['resume']['exact_resume'])
            self.assertEqual(result['config']['resume']['checkpoint_sha256'], hashes['last.pth'])
            self.assertEqual(json.loads((resumed/'progress.json').read_text('utf-8'))['status'], 'complete')
            _, meta = load_checkpoint(resumed/'last.pth', expected_format=FORMAT)
            self.assertEqual((meta['epoch'], meta['updates']), (2, 2))
            self.assertEqual(hashes, {p.name: sha256(p) for p in source.iterdir()})
            # No target work remains, so a completed checkpoint must be rejected.
            with self.assertRaises(ValueError):
                weight_resume(resumed/'last.pth', resumed_config, sets, 2, FORMAT)
            with self.assertRaisesRegex(ValueError, 'seed'):
                weight_resume(source/'last.pth', {**config, 'seed': 20261031}, sets, 2, FORMAT)
            (source/'history.json').write_text('[]', encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'history'):
                weight_resume(source/'last.pth', config, sets, 2, FORMAT)

    def test_cli_records_failure_before_reraising(self):
        from train_v6_public import main
        from build_v6_public_context import EXPANDED_SHA
        with temporary_directory() as td:
            root = Path(td)
            destination = root/'failed'; destination.mkdir()
            sets = {'train': [{'samples': 1}], 'validation': [{'samples': 1}]}
            with patch('train_v6_public.expanded_corpus', return_value=(sets, np.ones(12), EXPANDED_SHA)), \
                 patch('train_v6_public.new_output', return_value=destination), \
                 patch('train_v6_public.V6Policy'), \
                 patch('train_v6_public.fit', side_effect=torch.cuda.AcceleratorError('CUDA error: out of memory')), \
                 self.assertRaises(torch.cuda.AcceleratorError):
                main(['--features', 'baseline', '--device', 'cpu', '--output', str(destination)])
            failure = json.loads((destination/'failure.json').read_text('utf-8'))
            self.assertEqual(failure['status'], 'failed')
            self.assertIn('CUDA error: out of memory', failure['traceback'])


if __name__ == '__main__':
    unittest.main()
