"""No optimization: normal, boundary and failure cases for the index path."""
import contextlib
import io
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

import prepare_context_sampling as prep
from context_index_reader import ContextIndexPlan, indexed_batches
from tenhou_pipeline import ShardCache, array_batches
from train_tenhou_imitation import indexed_epoch_batches, permute_suits
from tests.test_context_sampling import temporary_directory
from verify_context_reader import equal_batches, frozen_outputs, no_training_guard, reference_batch, verify


def make_fixture(root):
    data, labels, plan = root/'data', root/'labels', root/'plan'
    (data/'shards').mkdir(parents=True); (labels/'sidecars').mkdir(parents=True)
    records, tagged, counts = [], [], {}
    for i in range(17):
        day = f'2026010{i % 2 + 1}'
        name, n = f'{day}-fixture-{i}', i % 4 + 2
        lengths = np.arange(n) % 3 + 2
        offsets = np.r_[0, lengths.cumsum()]
        tiles = np.zeros((n, 34, 20), dtype=np.float16)
        state = np.zeros((n, 32), dtype=np.float16)
        actions = np.zeros((offsets[-1], 85), dtype=np.float16)
        kinds = np.array([0 if row % 2 == 0 else 7 for row in range(n)], dtype=np.uint8)
        human = np.array([0 if row % 2 == 0 else 1 for row in range(n)], dtype=np.int16)
        for row in range(n):
            tiles[row, (i+row) % 34, 0] = .25
            state[row, 0] = i*.01 + row*.001
            for j in range(lengths[row]):
                actions[offsets[row]+j, [0, 7, 1, 2][j]] = 1
                actions[offsets[row]+j, 12+(i+row+j) % 34] = 1
        file = data/'shards'/f'{name}.npz'
        np.savez_compressed(file, tiles=tiles, global_state=state, actions=actions,
                            offsets=offsets, labels=human, kinds=kinds)
        record = dict(id=name, split='train', samples=n, raw_sha256='raw', shard_sha256=prep.sha(file),
                      label_counts=dict(discard=int((kinds == 0).sum()), **{'pass': int((kinds == 7).sum())}))
        records.append(record)
        for k, v in record['label_counts'].items(): counts[k] = counts.get(k, 0)+v
        flags = (np.arange(n)+i).astype(np.uint8) % 8
        tagfile = labels/'sidecars'/f'{name}.npz'
        np.savez_compressed(tagfile, decision_index=np.arange(n), kinds=kinds, labels=human, flags=flags,
                            round_wind=np.where(flags & 4, 1, 0).astype(np.uint8),
                            kyoku=np.where(flags & 4, 3, 1).astype(np.uint8))
        tagged.append(dict(id=name, date=day, split='train', samples=n,
                           source_raw_sha256='raw', source_shard_sha256=record['shard_sha256'],
                           sidecar=tagfile.name, sidecar_sha256=prep.sha(tagfile), replay_identity_verified=True))
    prep.write_json(data/'dataset_manifest.json', dict(schema='tenhou-observable-decisions-v1',
        date_split={'20260101': 'train', '20260102': 'train'}, games=records+[
            dict(id='20261001-validation', split='validation'), dict(id='20261010-test', split='test')]))
    corpus_hash = prep.sha(data/'dataset_manifest.json')
    prep.write_json(labels/'manifest.json', dict(schema=prep.SCHEMA, completed=True, source_data=str(data),
                    source_manifest_sha256=corpus_hash, games=tagged))
    checkpoint = root/'opaque.pth'; checkpoint.write_bytes(b'never loaded by sampler or reader')
    report = root/'reference.json'
    prep.write_json(report, dict(config=dict(dataset_manifest_sha256=corpus_hash,
                    class_weights={k: 1. for k in prep.KINDS})))
    with contextlib.redirect_stdout(io.StringIO()):
        prep.plan(SimpleNamespace(labels=labels, reference_report=report, checkpoint=checkpoint, out=plan,
            seeds=[17, 19], epochs=2, batch_size=5, boost_ratio=.3, min_cell=1, max_repeat=3, save_indices=True))
    return ContextIndexPlan(labels, plan), records


class ReaderTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)

    def test_duplicate_rows_variable_candidates_and_partial_final_batch(self):
        with temporary_directory() as root:
            plan, records = make_fixture(root)
            selected = np.array([0, len(plan.kinds)-1, 0, 2, 1])
            actual = list(indexed_batches(plan.data, records, selected, np.array([3, 2]), ShardCache(0), True))
            for batch, ids in zip(actual, (selected[:3], selected[3:])):
                equal_batches(reference_batch(plan, ids, ShardCache(0)), batch, 'scalar reference')
            self.assertEqual(actual[0][3][0], actual[0][3][2])

    def test_actual_trainer_input_matches_original_two_epochs(self):
        with temporary_directory() as root:
            plan, records = make_fixture(root)
            rng = np.random.default_rng(17)
            for epoch in (1, 2):
                original = array_batches(plan.data, records, rng, 5, identities=True)
                indexed = indexed_epoch_batches(plan, 17, epoch, 'A', identities=True)
                for old, new in zip(original, indexed, strict=True):
                    old = (permute_suits(old[0], rng.permutation(3).tolist()), old[1], old[2], old[3])
                    equal_batches(old, new, 'trainer A')

    def test_b_matches_scalar_reference_after_augmentation(self):
        with temporary_directory() as root:
            plan, _ = make_fixture(root)
            schedule, offset = plan.schedule(17, 1), 0
            for i, actual in enumerate(indexed_epoch_batches(plan, 17, 1, 'B', identities=True)):
                end = offset+schedule['batch_sizes'][i]
                raw = reference_batch(plan, schedule['B'][offset:end], ShardCache(0))
                expected = (permute_suits(raw[0], schedule['suit_permutations'][i].tolist()), raw[1], raw[2], raw[3])
                equal_batches(expected, actual, 'trainer B')
                offset = end

    def test_invalid_ids_batch_sizes_and_holdout_records_fail(self):
        with temporary_directory() as root:
            plan, records = make_fixture(root)
            for ids, sizes in (([-1], [1]), ([len(plan.kinds)], [1]), ([0.5], [1]), ([0], [2]), ([0], [0])):
                with self.subTest(ids=ids, sizes=sizes), self.assertRaises(ValueError):
                    list(indexed_batches(plan.data, records, np.asarray(ids), np.asarray(sizes)))
            changed = [dict(r, split='validation') for r in records]
            with self.assertRaisesRegex(ValueError, 'Only training'):
                list(indexed_batches(plan.data, changed, np.array([0]), np.array([1])))

    def test_single_sample_batch(self):
        with temporary_directory() as root:
            plan, records = make_fixture(root)
            result = list(indexed_batches(plan.data, records, np.array([0]), np.array([1]), identities=True))
            self.assertEqual(len(result), 1)
            self.assertEqual(result[0][0][0].shape, (1, 34, 20))

    def test_unknown_seed_arm_and_invalid_limits(self):
        with temporary_directory() as root:
            plan, _ = make_fixture(root)
            with self.assertRaises(ValueError): plan.schedule(99, 1)
            with self.assertRaises(ValueError): list(plan.raw_batches(17, 1, 'C'))
            with self.assertRaises(ValueError): list(plan.raw_batches(17, 1, 'A', max_batches=0))
            with self.assertRaises(ValueError): plan.epoch_budget(17, 1, plan.common_updates+1)

    def test_common_budget_is_same_for_every_seed_and_arm(self):
        with temporary_directory() as root:
            plan, _ = make_fixture(root)
            for seed in plan.protocol['seeds']:
                self.assertEqual(sum(plan.epoch_budget(seed, epoch) for epoch in (1, 2)), plan.common_updates)
                for epoch in (1, 2):
                    count = plan.epoch_budget(seed, epoch)
                    a = list(indexed_epoch_batches(plan, seed, epoch, 'A', max_batches=count))
                    b = list(indexed_epoch_batches(plan, seed, epoch, 'B', max_batches=count))
                    self.assertEqual(len(a), len(b))
                    for old, new in zip(a, b):
                        self.assertTrue(torch.equal(old[2], new[2]))

    def test_shard_index_and_protocol_tampering_fail(self):
        with temporary_directory() as root:
            plan, records = make_fixture(root)
            (plan.data/'shards'/f'{records[0]["id"]}.npz').write_bytes(b'corrupt')
            with self.assertRaisesRegex(ValueError, 'checksum'):
                list(indexed_batches(plan.data, records, np.array([0]), np.array([1])))
            path = plan.root/plan.rows[17, 1]['index_file']
            path.write_bytes(b'corrupt')
            with self.assertRaisesRegex(ValueError, 'hash mismatch'): plan.schedule(17, 1)
            plan.protocol_path.write_text('{}', encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'protocol changed'): plan.assert_unchanged()

    def test_frozen_outputs_and_no_training_guards(self):
        class Frozen(torch.nn.Module):
            def forward(self, tiles, state, actions, mask):
                logits = actions[:, :, 0].masked_fill(~mask, -torch.inf)
                return logits, state[:, 0]
        with temporary_directory() as root:
            plan, records = make_fixture(root)
            batch = next(indexed_batches(plan.data, records, np.array([0, 1]), np.array([2]), identities=True))
            with no_training_guard():
                errors = frozen_outputs(Frozen(), batch, batch, torch.ones(12), torch.device('cpu'), 0, 0)
                self.assertTrue(all(v == 0 for v in errors.values()))
                with self.assertRaisesRegex(RuntimeError, 'forbids'):
                    torch.optim.AdamW([torch.nn.Parameter(torch.ones(1))])
                with self.assertRaisesRegex(RuntimeError, 'forbids'):
                    torch.ones(1, requires_grad=True).backward()

    def test_miswired_tensor_or_identity_is_rejected(self):
        with temporary_directory() as root:
            plan, records = make_fixture(root)
            batch = next(indexed_batches(plan.data, records, np.array([0]), np.array([1]), identities=True))
            with self.assertRaisesRegex(ValueError, 'labels'):
                equal_batches(batch, (batch[0], batch[1]+1, batch[2], batch[3]), 'fault injection')
            with self.assertRaisesRegex(ValueError, 'identities'):
                equal_batches(batch, (*batch[:3], [('wrong_game', 0)]), 'fault injection')

    def test_index_cli_rejects_missing_plan_before_optimizer_or_output(self):
        import train_tenhou_imitation as trainer
        with temporary_directory() as root, patch('sys.argv', ['train_tenhou_imitation.py', '--pipeline', 'indexed', '--output', str(root/'untouched')]), \
             patch('torch.optim.AdamW', side_effect=AssertionError('optimizer must not be constructed')) as optimizer, \
             contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as error: trainer.main()
            self.assertEqual(error.exception.code, 2)
            optimizer.assert_not_called()
            self.assertFalse((root/'untouched').exists())

    def test_full_verifier_on_synthetic_corpus_without_holdout_files(self):
        from full_policy import FullGamePolicy, save_policy
        with temporary_directory() as root:
            plan, _ = make_fixture(root)
            # Ephemeral untrained fixture, never a candidate experiment weight.
            checkpoint = root/'synthetic_frozen.pth'
            save_policy(FullGamePolicy(width=8, use_local_patterns=True), checkpoint)
            protocol = prep.read_json(plan.protocol_path)
            protocol.update(initial_checkpoint=str(checkpoint), initial_checkpoint_sha256=prep.sha(checkpoint))
            prep.write_json(plan.protocol_path, protocol)
            args = SimpleNamespace(labels=plan.labels, plan=plan.root, out=root/'verification', cache_mib=1,
                threads=2, inference_batches=1, max_batches_per_epoch=0, atol=1e-6, rtol=1e-5, device='cpu')
            with no_training_guard(), contextlib.redirect_stdout(io.StringIO()):
                result = verify(args)
            self.assertTrue(result['passed'] and result['completed'] and result['full_tensor_coverage'])
            self.assertFalse(result['validation_test_gold_opened'])
            self.assertEqual(result['optimizer_steps'], 0)
            self.assertEqual(result['model_state_sha256_before'], result['model_state_sha256_after'])
            self.assertEqual(len(result['epochs']), 4)


if __name__ == '__main__':
    unittest.main()
