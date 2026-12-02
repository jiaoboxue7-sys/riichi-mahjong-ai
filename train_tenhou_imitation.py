"""Supervised learning of human full-action choices from validated Tenhou games."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import random
import time
from functools import partial

import numpy as np
import torch
from torch.nn import functional as F

from full_policy import Encoded, FullGamePolicy, FullPolicyAgent, KINDS, collate, save_policy


def load_shard(path):
    with np.load(path, allow_pickle=False) as data:
        return {k: data[k] for k in data.files}


def shard_items(data):
    for i, label in enumerate(data['labels']):
        start, end = data['offsets'][i:i+2]
        yield (Encoded(data['tiles'][i].astype(np.float32),
                       data['global_state'][i].astype(np.float32),
                       data['actions'][start:end].astype(np.float32), ()),
               int(label), int(data['kinds'][i]))


def batches(root, records, rng=None, batch_size=256):
    records = list(records)
    if rng is not None:
        rng.shuffle(records)
    # Shuffle within eight matches to mix positions while keeping memory bounded.
    for start in range(0, len(records), 8):
        items = []
        for record in records[start:start+8]:
            items.extend(shard_items(load_shard(root/'shards'/(record['id']+'.npz'))))
        if rng is not None:
            rng.shuffle(items)
        for i in range(0, len(items), batch_size):
            batch = items[i:i+batch_size]
            yield collate([x[0] for x in batch]), torch.tensor([x[1] for x in batch]), torch.tensor([x[2] for x in batch])


def estimate_steps(records, batch_size=256, per_group=8):
    """Approximate training steps per epoch without loading any shard.

    Matches ``batches`` when the record order is the manifest order; shuffling
    changes which eight matches share a group, so the real count can differ by
    a few steps. Only the cosine schedule consumes this number.
    """
    total = 0
    for start in range(0, len(records), per_group):
        samples = sum(sum(int(v) for v in record['label_counts'].values())
                      for record in records[start:start+per_group])
        total += math.ceil(samples / batch_size)
    return max(1, total)


def resolve_device(name):
    if name == 'auto':
        return torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    device = torch.device(name)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise SystemExit('CUDA was requested but torch.cuda.is_available() is False')
    return device


class WarmupCosine:
    """Linear warmup then cosine decay to zero, applied per optimizer step."""

    def __init__(self, optimizer, base_lr, total_steps, warmup_fraction):
        self.optimizer = optimizer
        self.base_lr = base_lr
        self.total = max(1, total_steps)
        self.warmup = max(1, int(round(self.total * warmup_fraction))) if warmup_fraction > 0 else 0
        self.step_count = 0

    def step(self):
        self.step_count += 1
        if self.step_count <= self.warmup:
            scale = self.step_count / self.warmup
        else:
            progress = min(1.0, (self.step_count - self.warmup) / max(1, self.total - self.warmup))
            scale = 0.5 * (1.0 + math.cos(math.pi * progress))
        for group in self.optimizer.param_groups:
            group['lr'] = self.base_lr * scale


def permute_suits(inputs, permutation):
    """All three suits (including red tiles) are symmetric under the rule set."""
    tiles, global_state, actions, mask = inputs
    order = torch.tensor([s*9+n for s in permutation for n in range(9)]+list(range(27, 34)))
    changed = actions.clone()
    changed[:, :, 12:46] = actions[:, :, 12:46][:, :, order]
    changed[:, :, 47:81] = actions[:, :, 47:81][:, :, order]
    return tiles[:, order], global_state, changed, mask


def indexed_epoch_batches(plan, seed, epoch, arm, cache=None, max_batches=None, identities=False):
    """The indexed training input path; augmentation is applied exactly once."""
    for batch, permutation in plan.raw_batches(seed, epoch, arm, cache, max_batches, identities):
        inputs, labels, kinds, *identity = batch
        result = (permute_suits(inputs, permutation.tolist()), labels, kinds)
        yield (*result, *identity) if identities else result


def score(model, root, records, weights, device=None, collect=False, batch_fn=None):
    if not records:
        raise ValueError('Cannot score an empty split')
    device = device or torch.device('cpu')
    weights = weights.to(device)
    count = correct = loss_total = weighted_loss = weight_total = 0.
    support, successes, predicted, kind_successes = Counter(), Counter(), Counter(), Counter()
    collected = {k: [] for k in ('kind', 'pred_kind', 'exact', 'loss', 'label', 'pred_index')} if collect else None
    model.eval()
    with torch.inference_mode():
        for inputs, labels, kinds in (batch_fn or batches)(root, records):
            inputs = tuple(x.to(device) for x in inputs)
            labels, kinds = labels.to(device), kinds.to(device)
            logits, _ = model(*inputs)
            losses = F.cross_entropy(logits, labels, reduction='none')
            chosen = logits.argmax(-1)
            predicted_kinds = inputs[2][torch.arange(len(labels), device=device), chosen, :12].argmax(-1)
            losses_weight = weights[kinds]
            count += len(labels)
            correct += int((chosen == labels).sum())
            loss_total += float(losses.sum())
            weighted_loss += float((losses*losses_weight).sum())
            weight_total += float(losses_weight.sum())
            if collect:
                collected['kind'].append(kinds.cpu().numpy().astype(np.int16))
                collected['pred_kind'].append(predicted_kinds.cpu().numpy().astype(np.int16))
                collected['exact'].append((chosen == labels).cpu().numpy().astype(bool))
                collected['loss'].append(losses.cpu().numpy().astype(np.float32))
                collected['label'].append(labels.cpu().numpy())
                collected['pred_index'].append(chosen.cpu().numpy())
            for true, pred, exact in zip(kinds.tolist(), predicted_kinds.tolist(), (chosen == labels).tolist()):
                support[KINDS[true]] += 1
                predicted[KINDS[pred]] += 1
                if exact:
                    successes[KINDS[true]] += 1
                if true == pred:
                    kind_successes[KINDS[true]] += 1
    if not count:
        raise ValueError('Cannot score a split with zero samples')
    report = {'samples': int(count), 'action_accuracy': correct/count, 'nll': loss_total/count,
              'weighted_nll': weighted_loss/weight_total,
              'by_kind': {kind: {'support': support[kind], 'predicted': predicted[kind],
                                  'exact_action_accuracy': successes[kind]/support[kind],
                                  'kind_recall': kind_successes[kind]/support[kind]}
                          for kind in support}}
    if collect:
        report['predictions'] = {key: np.concatenate(value) for key, value in collected.items()}
    return report


def write_predictions(path, scored):
    predictions = scored['predictions']
    np.savez_compressed(path, kind=predictions['kind'], pred_kind=predictions['pred_kind'],
                        exact=predictions['exact'], loss=predictions['loss'])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', type=Path, default=Path('tenhou_data'))
    p.add_argument('--output', type=Path, default=Path('tenhou_imitation_results'))
    p.add_argument('--initialize-from', type=Path,
                   help='Optional existing full-policy checkpoint; default trains from scratch')
    p.add_argument('--epochs', type=int, default=16)
    p.add_argument('--lr', type=float, default=.0003)
    p.add_argument('--width', type=int, default=32)
    p.add_argument('--layers', type=int, default=1)
    p.add_argument('--heads', type=int, default=4)
    p.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='cpu',
                   help='cpu keeps the v1-v3 setting; auto picks CUDA when available')
    p.add_argument('--schedule', choices=['constant', 'cosine'], default='constant')
    p.add_argument('--warmup-frac', type=float, default=0.05)
    p.add_argument('--patience', type=int, default=4)
    p.add_argument('--deterministic', type=int, choices=[0, 1], default=1)
    p.add_argument('--dump-predictions', action='store_true',
                   help='write validation/test predictions for paired comparison')
    p.add_argument('--evaluate-test', action='store_true',
                   help='explicitly opt in to final initial/best test evaluation')
    p.add_argument('--pipeline', choices=['legacy', 'array', 'indexed'], default='legacy',
                   help='array preserves eight-match grouping and shuffle; legacy is fallback')
    p.add_argument('--index-labels', type=Path, help='v2 training context sidecar directory')
    p.add_argument('--index-plan', type=Path, help='prepared index plan directory')
    p.add_argument('--index-arm', choices=['A', 'B'], help='prepared context-sampling arm')
    p.add_argument('--cache-mib', type=int, default=0,
                   help='bounded process-local raw-array cache; 0 disables; no disk cache')
    p.add_argument('--preload', action='store_true',
                   help='explicit whole-dataset preload (train+validation); requires --pipeline array '
                        'and a free-memory budget check before any allocation')
    p.add_argument('--threads', type=int, default=2,
                   help='CPU threads; 2 keeps the original setting, more only changes speed')
    p.add_argument('--seed', type=int, default=20261020)
    args = p.parse_args()
    if args.epochs < 1 or args.lr <= 0 or args.threads < 1 or args.patience < 1:
        p.error('epochs, lr, threads and patience must be positive')
    if args.cache_mib < 0 or (args.cache_mib and args.pipeline not in ('array', 'indexed')):
        p.error('cache-mib must be nonnegative and requires --pipeline array or indexed')
    if args.preload and args.pipeline != 'array':
        p.error('--preload requires --pipeline array')
    if args.width < 4 or args.layers < 1 or args.heads < 1 or args.width % args.heads:
        p.error('width must be divisible by heads, and all sizes positive')
    if not 0 <= args.warmup_frac < 1:
        p.error('warmup-frac must be in [0, 1)')
    index_plan = None
    if args.pipeline == 'indexed':
        if not all((args.index_labels, args.index_plan, args.index_arm)) or args.evaluate_test:
            p.error('indexed requires index-labels, index-plan, index-arm; evaluate-test is disabled')
        from context_index_reader import ContextIndexPlan
        index_plan = ContextIndexPlan(args.index_labels, args.index_plan, args.data)
        if args.seed not in index_plan.protocol['seeds'] or args.epochs != index_plan.protocol['epochs']:
            p.error('indexed seed and epochs must match the prepared plan')
        args.initialize_from = args.initialize_from or Path(index_plan.protocol['initial_checkpoint'])
        if hashlib.sha256(args.initialize_from.read_bytes()).hexdigest() != index_plan.protocol['initial_checkpoint_sha256']:
            p.error('indexed initialization differs from the frozen plan')
        for epoch in range(1, args.epochs+1):
            index_plan.schedule(args.seed, epoch)
        if args.output.exists():
            p.error('indexed requires a new output directory')
    elif any((args.index_labels, args.index_plan, args.index_arm)):
        p.error('index options require --pipeline indexed')
    if (args.output/'best.pth').exists():
        p.error('Choose a new output directory; existing weights will not be overwritten')
    args.output.mkdir(parents=True, exist_ok=True)
    device = resolve_device(args.device)
    torch.set_num_threads(args.threads)
    manifest = json.loads((args.data/'dataset_manifest.json').read_text(encoding='utf-8'))
    sets = {split: [r for r in manifest['games'] if r['split'] == split]
            for split in ('train', 'validation', 'test')}
    batch_fn = batches
    preload_report = None
    if args.pipeline in ('array', 'indexed'):
        from tenhou_pipeline import ShardCache, array_batches, preload_train_validation
        cache = ShardCache(args.cache_mib * 1024**2)
        if args.preload:
            preload_report = preload_train_validation(args.data, sets['train'] + sets['validation'], cache)
            print('preload', json.dumps(preload_report, sort_keys=True), flush=True)
            if preload_report['decision'] == 'refused':
                raise SystemExit('--preload refused: ' + (preload_report['reason'] or 'insufficient memory') +
                                 '; retry with more free memory or use --pipeline array --cache-mib N instead')
        batch_fn = partial(array_batches, cache=cache)
    if args.deterministic:
        torch.use_deterministic_algorithms(True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    rng = np.random.default_rng(args.seed)
    ids = [r['id'] for r in manifest['games']]
    if len(ids) != len(set(ids)) or any(not rows for rows in sets.values()):
        raise ValueError('Duplicate matches or missing data split')
    # Verify all shard hashes once before any updates.
    for record in (sets['train'] if index_plan else manifest['games']):
        path = args.data/'shards'/(record['id']+'.npz')
        if hashlib.sha256(path.read_bytes()).hexdigest() != record['shard_sha256']:
            raise ValueError(f'Shard checksum mismatch: {path}')
    counts = Counter()
    for record in sets['train']:
        counts.update(record['label_counts'])
    maximum = max(counts.values())
    weights = torch.tensor([min(5., (maximum/max(1, counts[k]))**.5) for k in KINDS])
    if index_plan:
        expected_weights = torch.tensor([index_plan.protocol['class_weights'][k] for k in KINDS])
        if not torch.equal(weights, expected_weights):
            raise ValueError('Computed class weights differ from frozen index plan')
    model = (FullPolicyAgent(checkpoint=args.initialize_from).model if args.initialize_from
             else FullGamePolicy(use_local_patterns=True, width=args.width,
                                num_layers=args.layers, num_heads=args.heads))
    if args.initialize_from and (model.width != args.width or model.num_layers != args.layers
                                 or model.num_heads != args.heads):
        raise ValueError(f'--initialize-from is width {model.width}, {model.num_layers} layers, '
                         f'{model.num_heads} heads but --width/--layers/--heads ask for '
                         f'{args.width}/{args.layers}/{args.heads}')
    model = model.to(device)
    config = {**{k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}, 'data': str(args.data), 'output': str(args.output),
              'initialize_from': str(args.initialize_from) if args.initialize_from else None,
              'device': str(device), 'params': sum(x.numel() for x in model.parameters()),
              'dataset_manifest_sha256': hashlib.sha256((args.data/'dataset_manifest.json').read_bytes()).hexdigest(),
              'class_weights': dict(zip(KINDS, weights.tolist())),
              'suit_augmentation': True, 'checkpoint_selection': 'lowest validation weighted NLL',
              'objective': 'human full-action weighted cross entropy; no shanten labels/rewards',
              'runtime': {'torch': str(torch.__version__), 'numpy': np.__version__, 'cuda': torch.cuda.is_available()},
              'preload': preload_report}
    if index_plan:
        config.update(checkpoint_selection='fixed final update; validation is diagnostic; no early stopping',
                      index_protocol_sha256=index_plan.protocol_hash, update_budget=index_plan.common_updates)
    (args.output/'config.json').write_text(json.dumps(config, indent=2), encoding='utf-8')
    save_policy(model, args.output/'initial.pth', stage='before_human_imitation')
    # The critic is not fitted by action-only supervision; do not report it as trained.
    first_block = model.block if model.num_layers == 1 else model.block[0]
    qkv_before = first_block.attention.qkv.weight.detach().clone()
    initial_validation = score(model, args.data, sets['validation'], weights, device, batch_fn=batch_fn)
    print('initial_validation', json.dumps({k: v for k, v in initial_validation.items() if k != 'by_kind'}), flush=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=.01)
    device_weights = weights.to(device)
    schedule = None
    if args.schedule == 'cosine':
        total_steps = index_plan.common_updates if index_plan else estimate_steps(sets['train']) * args.epochs
        schedule = WarmupCosine(optimizer, args.lr, total_steps, args.warmup_frac)
        print(f'schedule=cosine total_steps~{total_steps} warmup~{schedule.warmup}', flush=True)
    history, best_loss, best_epoch, stale = [], float('inf'), 0, 0
    start = time.time()
    updates = 0
    for epoch in range(args.epochs):
        model.train()
        train_loss = torch.zeros((), dtype=torch.float64, device=device)
        denominator = torch.zeros((), dtype=torch.float64, device=device)
        train_batches = (indexed_epoch_batches(index_plan, args.seed, epoch+1, args.index_arm, cache,
                         index_plan.epoch_budget(args.seed, epoch+1)) if index_plan
                         else batch_fn(args.data, sets['train'], rng))
        for inputs, labels, kinds in train_batches:
            if not index_plan:
                inputs = permute_suits(inputs, rng.permutation(3).tolist())
            inputs = tuple(x.to(device) for x in inputs)
            labels, kinds = labels.to(device), kinds.to(device)
            logits, _ = model(*inputs)
            sample_weights = device_weights[kinds]
            losses = F.cross_entropy(logits, labels, reduction='none')
            loss = (losses*sample_weights).sum()/sample_weights.sum()
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
            updates += 1
            if schedule is not None:
                schedule.step()
            train_loss += (losses.detach()*sample_weights).sum().to(torch.float64)
            denominator += sample_weights.sum().to(torch.float64)
        train_loss, denominator = float(train_loss), float(denominator)
        validation = score(model, args.data, sets['validation'], weights, device, batch_fn=batch_fn)
        row = {'epoch': epoch+1, 'train_weighted_nll': train_loss/denominator,
               'lr': optimizer.param_groups[0]['lr'], 'validation': validation}
        history.append(row)
        print(f'epoch={epoch+1} train_nll={train_loss/denominator:.4f} '
              f'validation_nll={validation["weighted_nll"]:.4f} '
              f'action_accuracy={validation["action_accuracy"]:.4f} '
              f'lr={optimizer.param_groups[0]["lr"]:.2e} '
              f'elapsed={time.time()-start:.0f}s', flush=True)
        if index_plan:
            if updates == index_plan.common_updates:
                best_epoch = epoch+1
                save_policy(model, args.output/'best.pth', stage='fixed_update_context_sampling',
                            epoch=best_epoch, updates=updates, critic_trained=False,
                            dataset_manifest_sha256=config['dataset_manifest_sha256'])
        elif validation['weighted_nll'] < best_loss:
            best_loss, best_epoch, stale = validation['weighted_nll'], epoch+1, 0
            save_policy(model, args.output/'best.pth', stage='human_behavior_cloning',
                        epoch=best_epoch, critic_trained=False,
                        dataset_manifest_sha256=config['dataset_manifest_sha256'])
        else:
            stale += 1
        (args.output/'history.json').write_text(json.dumps(history, indent=2), encoding='utf-8')
        if not index_plan and stale >= args.patience:
            break
    if index_plan:
        index_plan.assert_unchanged()
        if updates != index_plan.common_updates:
            raise ValueError('Indexed run did not reach the common update budget')
    save_policy(model, args.output/'last.pth', stage='human_behavior_cloning', epoch=len(history))
    best = FullPolicyAgent(checkpoint=args.output/'best.pth').model.to(device)
    initial = FullPolicyAgent(checkpoint=args.output/'initial.pth').model.to(device)
    collect = args.dump_predictions
    initial_test = imitation_test = None
    if args.evaluate_test:
        initial_test = score(initial, args.data, sets['test'], weights, device, collect=collect, batch_fn=batch_fn)
        imitation_test = score(best, args.data, sets['test'], weights, device, collect=collect, batch_fn=batch_fn)
    report = {'config': config, 'dataset': manifest['summary'], 'best_epoch': best_epoch,
              'epochs_completed': len(history), 'elapsed_seconds': time.time()-start,
              'initial_validation': initial_validation,
              'initial_test': {k: v for k, v in initial_test.items() if k != 'predictions'} if initial_test else None,
              'imitation_test': {k: v for k, v in imitation_test.items() if k != 'predictions'} if imitation_test else None,
              'qkv_change_l2': float(((best.block if best.num_layers == 1 else best.block[0])
                                      .attention.qkv.weight.detach() - qkv_before).norm())}
    if collect:
        from v4_statistics import write_identified
        if args.evaluate_test:
            write_identified(args.output/'predictions_test.npz', imitation_test, args.data, sets['test'],
                             args.output/'best.pth', 'test', weights)
            write_identified(args.output/'predictions_initial_test.npz', initial_test, args.data, sets['test'],
                             args.output/'initial.pth', 'test', weights)
        best_validation = score(best, args.data, sets['validation'], weights, device, collect=True, batch_fn=batch_fn)
        write_identified(args.output/'predictions_validation.npz', best_validation, args.data, sets['validation'],
                         args.output/'best.pth', 'validation', weights)
        report['predictions'] = {'validation': 'predictions_validation.npz',
                                'schema': 'tenhou-predictions-v2'}
        if args.evaluate_test:
            report['predictions'].update(test='predictions_test.npz', initial_test='predictions_initial_test.npz')
    (args.output/'report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print('complete', json.dumps({k: v for k, v in report.items()
                                  if k not in ('dataset', 'initial_validation', 'initial_test', 'imitation_test')}),
          flush=True)


if __name__ == '__main__':
    main()
