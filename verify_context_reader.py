"""Read-only equivalence/fairness checks. Never calls the training entry point.

Full mode checks every batch in all registered A/B schedules. Frozen inference
uses a declared, evenly spaced subset; its count is reported separately.
--max-batches-per-epoch bounds tensor checks for a smoke test, never labels it full.
"""
import argparse
from contextlib import ExitStack
import copy
import hashlib
import json
import os
from pathlib import Path
import time
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F

import prepare_context_sampling as prep
from context_index_reader import ContextIndexPlan
from full_policy import Encoded, FullPolicyAgent, KINDS, collate
from tenhou_pipeline import ShardCache, array_batches
from train_tenhou_imitation import indexed_epoch_batches, permute_suits


def no_training_guard():
    stack = ExitStack()
    message = RuntimeError('Read-only verification forbids optimizers/backward')
    for target in ('torch.optim.Optimizer.__init__', 'torch.Tensor.backward', 'torch.autograd.backward'):
        stack.enter_context(patch(target, side_effect=message))
    return stack


def reference_batch(plan, selected, cache):
    """Independent scalar Encoded/collate path; does not call indexed_batches."""
    source = np.searchsorted(plan.offsets[1:], selected, side='right')
    local = selected-plan.offsets[source]
    arrays = {int(sid): cache.get(plan.data, plan.records[sid]) for sid in np.unique(source)}
    items, labels, kinds, identities = [], [], [], []
    for sid, row in zip(source, local):
        data = arrays[int(sid)]
        lo, hi = data['offsets'][row:row+2]
        items.append(Encoded(data['tiles'][row].astype(np.float32),
                             data['global_state'][row].astype(np.float32),
                             data['actions'][lo:hi].astype(np.float32), ()))
        labels.append(int(data['labels'][row])); kinds.append(int(data['kinds'][row]))
        identities.append((plan.records[sid]['id'], int(row)))
    return collate(items), torch.tensor(labels), torch.tensor(kinds), identities


def equal_batches(expected, actual, context):
    prep.require(expected[3] == actual[3], f'{context}: game/local-decision identities differ')
    for name, a, b in zip(('tiles', 'global_state', 'actions', 'mask', 'labels', 'kinds'),
                          (*expected[0], expected[1], expected[2]),
                          (*actual[0], actual[1], actual[2])):
        prep.require(a.dtype == b.dtype and torch.equal(a, b), f'{context}: {name} tensors differ')


def model_digest(model):
    h = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        h.update(name.encode())
        h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def frozen_outputs(model, expected, actual, weights, device, atol, rtol):
    def evaluate(batch):
        inputs = tuple(x.to(device) for x in batch[0])
        labels, kinds = batch[1].to(device), batch[2].to(device)
        logits, values = model(*inputs)
        losses = F.cross_entropy(logits, labels, reduction='none')
        weighted_nll = (losses*weights[kinds]).sum()/weights[kinds].sum()
        return logits, logits.softmax(-1), losses, weighted_nll, values
    with torch.inference_mode():
        old, new = evaluate(expected), evaluate(actual)
        for a, b in zip(old, new):
            torch.testing.assert_close(a, b, atol=atol, rtol=rtol, equal_nan=False)
        prep.require(torch.equal(old[0].argmax(-1), new[0].argmax(-1)), 'Frozen predictions differ')
        legal = actual[0][3].to(device)
        return dict(max_legal_logit_abs_error=float((old[0][legal]-new[0][legal]).abs().max()),
                    max_probability_abs_error=float((old[1]-new[1]).abs().max()),
                    max_sample_nll_abs_error=float((old[2]-new[2]).abs().max()),
                    weighted_nll_abs_error=float((old[3]-new[3]).abs()))


def verify(args):
    prep.require(args.cache_mib >= 0 and args.threads >= 1 and args.inference_batches >= 1
                 and args.max_batches_per_epoch >= 0 and args.atol >= 0 and args.rtol >= 0, 'Invalid verifier option')
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    plan = ContextIndexPlan(args.labels, args.plan)
    checkpoint = Path(plan.protocol['initial_checkpoint'])
    prep.require(prep.sha(checkpoint) == plan.protocol['initial_checkpoint_sha256'], 'Frozen initialization hash differs')
    out = prep.new_output(args.out)
    sources = {str(path): prep.sha(path) for path in
               (Path(__file__).resolve(), prep.ROOT/'context_index_reader.py', prep.ROOT/'tenhou_pipeline.py',
                prep.ROOT/'train_tenhou_imitation.py', prep.ROOT/'full_policy.py', prep.ROOT/'prepare_context_sampling.py')}
    report = dict(schema='context-reader-verification-v1', completed=False, passed=False,
                  training=False, optimizer_steps=0, checkpoint_writes=0, new_policy_matches=False,
                  plan_sha256=plan.protocol_hash, labels_manifest_sha256=plan.labels_hash,
                  checkpoint=str(checkpoint), checkpoint_sha256=prep.sha(checkpoint), source_files_sha256=sources,
                  device=args.device, threads=args.threads, tensor_equality='exact dtype/shape/value/identity',
                  inference_atol=args.atol, inference_rtol=args.rtol,
                  inference_batches_per_arm_per_epoch=args.inference_batches,
                  max_batches_per_epoch=args.max_batches_per_epoch,
                  full_tensor_coverage=args.max_batches_per_epoch == 0,
                  shared_update_budget=plan.common_updates,
                  future_training_controls='frozen initialization, same class weights/CE/optimizer settings, common update horizon, fixed final checkpoint, no early stopping',
                  limitation='No optimizer is created; future run configuration and training outcomes are not empirically verified here.',
                  training_shards_verified=0, epochs=[], budget_by_seed=[])
    prep.write_json(out/'report.json', report)
    started = time.monotonic()
    try:
        for record in plan.records:
            prep.require(prep.sha(plan.data/'shards'/(record['id']+'.npz')) == record['shard_sha256'], 'Original train shard hash differs')
        report['training_shards_verified'] = len(plan.records)
        device = torch.device(args.device)
        prep.require(device.type != 'cuda' or torch.cuda.is_available(), 'CUDA unavailable')
        model = FullPolicyAgent(checkpoint=checkpoint).model.to(device).eval().requires_grad_(False)
        before = model_digest(model)
        weights = torch.tensor([plan.protocol['class_weights'][k] for k in KINDS], dtype=torch.float32, device=device)
        cache = ShardCache(args.cache_mib*1024**2)
        original_cache = ShardCache(min(args.cache_mib, 128)*1024**2)
        for seed in plan.protocol['seeds']:
            order_rng = np.random.default_rng(seed)
            boost_rng = np.random.default_rng(np.random.SeedSequence([seed, 0xB123]))
            budget_a, budget_b, budget_sizes = [], [], []
            for epoch in range(1, plan.protocol['epochs']+1):
                schedule = plan.schedule(seed, epoch)
                start_rng = copy.deepcopy(order_rng.bit_generator.state)
                regenerated_a, sizes, suits = prep.base_epoch(plan.offsets, order_rng, plan.protocol['batch_size'])
                for key, expected in (('A', regenerated_a), ('batch_sizes', sizes), ('suit_permutations', suits)):
                    prep.require(np.array_equal(schedule[key], expected), f'{seed}/{epoch}: original order/RNG schedule differs')
                regenerated_b, allocation = prep.balanced_indices(regenerated_a, plan.kinds, plan.flags, plan.dates, boost_rng,
                    plan.protocol['boost_ratio'], plan.protocol['min_cell_samples'], plan.protocol['max_individual_repeats_per_epoch'])
                prep.require(np.array_equal(regenerated_b, schedule['B']) and allocation == plan.rows[seed, epoch]['allocation'],
                             'B replacement RNG/quota regeneration differs')
                budget = plan.epoch_budget(seed, epoch)
                end = int(sizes[:budget].sum())
                budget_a.append(schedule['A'][:end]); budget_b.append(schedule['B'][:end]); budget_sizes.extend(sizes[:budget].tolist())
                limit = min(len(sizes), args.max_batches_per_epoch or len(sizes))
                inference_at = set(np.linspace(0, limit-1, min(args.inference_batches, limit), dtype=int).tolist())
                row = dict(seed=seed, epoch=epoch, planned_batches=len(sizes), checked_batches_per_arm=limit,
                           checked_decisions_per_arm=int(sizes[:limit].sum()), budget_batches=budget, arms={})
                for arm in ('A', 'B'):
                    indexed = indexed_epoch_batches(plan, seed, epoch, arm, cache, limit, identities=True)
                    reference_rng = np.random.default_rng()
                    reference_rng.bit_generator.state = copy.deepcopy(start_rng)
                    original = array_batches(plan.data, plan.records, reference_rng,
                                             plan.protocol['batch_size'], original_cache, identities=True) if arm == 'A' else None
                    pointer, checked, forward_checks = 0, 0, 0
                    errors = dict(max_legal_logit_abs_error=0., max_probability_abs_error=0.,
                                  max_sample_nll_abs_error=0., weighted_nll_abs_error=0.)
                    for batch_index, actual in enumerate(indexed):
                        size = sizes[batch_index]
                        if arm == 'A':
                            raw = next(original)
                            permutation = reference_rng.permutation(3)
                            prep.require(np.array_equal(permutation, suits[batch_index]), 'Original augmentation RNG differs')
                        else:
                            selected = schedule['B'][pointer:pointer+size]
                            raw = reference_batch(plan, selected, cache)
                            permutation = suits[batch_index]
                        expected = (permute_suits(raw[0], permutation.tolist()), raw[1], raw[2], raw[3])
                        equal_batches(expected, actual, f'{seed}/{epoch}/{arm}/{batch_index}')
                        expected_kinds = plan.kinds[schedule[arm][pointer:pointer+size]]
                        prep.require(np.array_equal(actual[2].numpy(), expected_kinds), 'Reader/action-class index mismatch')
                        if batch_index in inference_at:
                            observed_errors = frozen_outputs(model, expected, actual, weights, device, args.atol, args.rtol)
                            errors = {k: max(errors[k], v) for k, v in observed_errors.items()}
                            forward_checks += 1
                        pointer += size; checked += 1
                        if checked % 250 == 0:
                            print(f'seed={seed} epoch={epoch} arm={arm} tensors={checked}/{limit}; no updates', flush=True)
                    prep.require(checked == limit and pointer == int(sizes[:limit].sum()), 'Reader batch coverage differs')
                    if arm == 'A' and limit == len(sizes):
                        prep.require(next(original, None) is None, 'Original loader has extra batches')
                        prep.require(reference_rng.bit_generator.state == order_rng.bit_generator.state, 'End-of-epoch RNG differs')
                    row['arms'][arm] = dict(exact_tensor_identity_match=True, frozen_inference_batches=forward_checks, **errors)
                report['epochs'].append(row)
                prep.write_json(out/'report.json', report)
                print(f'PASS seed={seed} epoch={epoch}: {limit} batches/arm; frozen inference {len(inference_at)} batches/arm; no updates', flush=True)
            a, b = np.concatenate(budget_a), np.concatenate(budget_b)
            prep.require(len(budget_sizes) == plan.common_updates and len(a) == len(b), 'Common budget differs')
            prep.require(np.array_equal(plan.kinds[a], plan.kinds[b]) and np.array_equal(plan.dates[a], plan.dates[b]), 'Truncated budget class/date differs')
            report['budget_by_seed'].append(dict(seed=seed, updates=len(budget_sizes), draws_per_arm=len(a),
                identical_per_slot_class_and_date=True, identical_batch_sizes_and_suits=True,
                A=prep.schedule_audit(a, plan.kinds, plan.flags), B=prep.schedule_audit(b, plan.kinds, plan.flags)))
        prep.require(before == model_digest(model), 'Frozen model parameters/buffers changed')
        prep.require(all(p.grad is None for p in model.parameters()), 'Unexpected parameter gradients')
        prep.require(prep.sha(checkpoint) == report['checkpoint_sha256'], 'Checkpoint file changed')
        plan.assert_unchanged()
        prep.require(all(prep.sha(path) == digest for path, digest in sources.items()), 'Verification source code changed during run')
        report.update(completed=True, passed=True, elapsed_seconds=time.monotonic()-started,
                      model_state_sha256_before=before, model_state_sha256_after=model_digest(model),
                      validation_test_gold_opened=False)
        lines = ['# Context index reader verification', '',
                 f'Passed: true. Full tensor coverage: {report["full_tensor_coverage"]}.',
                 f'Common future update budget: {plan.common_updates}. No training or checkpoint writing.',
                 'A: original array_batches plus identical RNG/augmentation; B: independent scalar Encoded/collate references.',
                 f'Frozen inference: up to {args.inference_batches} evenly spaced batches per arm per seed/epoch.',
                 'Input tensors and identities match exactly; prediction/loss tolerances are recorded in report.json.',
                 'Optimizer settings must still be matched when the human authorizes training.', '',
                 '| Seed | Epoch | Batches checked/arm | Inference batches/arm |', '|---|---|---:|---:|']
        for row in report['epochs']:
            lines.append(f'| {row["seed"]} | {row["epoch"]} | {row["checked_batches_per_arm"]} | {row["arms"]["A"]["frozen_inference_batches"]} |')
        (out/'REPORT.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
        prep.write_json(out/'report.json', report)
        print(f'Verification passed. Full tensor coverage={report["full_tensor_coverage"]}; report: {out}', flush=True)
        return report
    except BaseException as exc:
        report.update(completed=False, passed=False, error=f'{type(exc).__name__}: {exc}')
        prep.write_json(out/'report.json', report)
        raise


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--labels', type=Path, required=True)
    p.add_argument('--plan', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--cache-mib', type=int, default=512)
    p.add_argument('--inference-batches', type=int, default=8)
    p.add_argument('--max-batches-per-epoch', type=int, default=0, help='0=full; positive=partial smoke test explicitly reported as partial')
    p.add_argument('--atol', type=float, default=1e-6)
    p.add_argument('--rtol', type=float, default=1e-5)
    args = p.parse_args()
    with no_training_guard():
        verify(args)


if __name__ == '__main__':
    main()
