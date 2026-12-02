"""One from-scratch trainer for v6 arms A/B/C/D. Formal runs are explicit only."""
import argparse
import json
import os
from pathlib import Path
import random
import shutil
import time

import numpy as np
import torch

from evaluate_v6 import score_batches, guardrails, selection_key
from tenhou_pipeline import ShardCache, array_batches
from train_tenhou_imitation import WarmupCosine
from v4_statistics import write_identified, sha256
from v6_common import (ARMS, SEEDS, OUTPUT_ROOT, corpus, new_output, write_json,
                       run_config, training_batches, epoch_updates, training_output)
from v6_losses import optimizer_update
from v6_policy import make_model, save_checkpoint, load_checkpoint, parameter_counts, FORMAT
from full_policy import FORMAT as V1


class CheckpointSelection:
    """Guarded best; diagnostic closest by failures, then primary/tie-break NLL."""
    def __init__(self):
        self.best_key = None
        self.best_epoch = None
        self.diagnostic = None
        self.primary_key = self.nll_key = None
        self.primary_epoch = self.nll_epoch = None
        self.primary_improved = self.nll_improved = False

    def consider(self, epoch, metrics):
        guards = guardrails(metrics)
        key = selection_key(metrics)
        self.primary_improved = (metrics['discard_tile']['value'] is not None
                                 and (self.primary_key is None or key > self.primary_key))
        nll_key = (-metrics['nll'], *key)
        self.nll_improved = self.nll_key is None or nll_key > self.nll_key
        if self.primary_improved:
            self.primary_key, self.primary_epoch = key, epoch
        if self.nll_improved:
            self.nll_key, self.nll_epoch = nll_key, epoch
        diagnostic = dict(epoch=epoch, guardrails=guards, evaluation=metrics)
        rank = (-len(guards['failed']), *key)
        if self.diagnostic is None or rank > self.diagnostic[0]:
            self.diagnostic = (rank, diagnostic)
        improved = guards['passed'] and (self.best_key is None or key > self.best_key)
        if improved:
            self.best_key, self.best_epoch = key, epoch
        return improved


def weight_resume(path, config, sets, epochs, expected_format):
    """Validate an epoch-boundary checkpoint; optimizer/RNG state is unavailable."""
    path = Path(path).resolve()
    model, meta = load_checkpoint(path, expected_format=expected_format)
    source_config = meta.get('config', {})
    identity_keys = ('arm', 'seed', 'recipe', 'width', 'layers', 'heads', 'epochs',
                     'effective_batch', 'lr', 'weight_decay', 'betas', 'eps',
                     'warmup_fraction', 'clip', 'dtype', 'block_dropout',
                     'riichi_head_dropout', 'dataset_manifest_sha256',
                     'class_weights_sha256', 'feature_schema', 'protocol', 'features',
                     'context_manifest_sha256', 'public_context_schema')
    for key in identity_keys:
        if source_config.get(key) != config.get(key):
            raise ValueError(f'Resume config mismatch: {key}')
    epoch = meta.get('epoch')
    if type(epoch) is not int or not 1 <= epoch < epochs:
        raise ValueError('Resume epoch must be completed and below the target epoch')
    if meta.get('selection') != 'last' or meta.get('training_complete') is not False:
        raise ValueError('Weight resume requires an incomplete last checkpoint')
    history = json.loads((path.parent / 'history.json').read_text('utf-8'))
    if not isinstance(history, list) or [r.get('epoch') for r in history] != list(range(1, epoch + 1)):
        raise ValueError('Resume history must end exactly at the checkpoint epoch')
    updates = 0
    selector = CheckpointSelection()
    for row in history:
        updates += epoch_updates(sets['train'], config['seed'], row['epoch'])
        if row.get('updates') != updates:
            raise ValueError('Resume history update budget mismatch')
        selector.consider(row['epoch'], row['evaluation'])
    if meta.get('updates') != updates:
        raise ValueError('Resume checkpoint update budget mismatch')
    if any(not torch.isfinite(p).all() for p in model.parameters()):
        raise ValueError('Resume checkpoint contains nonfinite weights')
    artifacts = {'best_diagnostic_primary.pth': selector.primary_epoch,
                 'best_diagnostic_nll.pth': selector.nll_epoch}
    if selector.best_epoch is not None:
        artifacts['best.pth'] = selector.best_epoch
    for name, selected_epoch in artifacts.items():
        _, saved = load_checkpoint(path.parent / name, expected_format=expected_format)
        if (saved.get('epoch') != selected_epoch or any(
                saved.get('config', {}).get(key) != source_config.get(key) for key in identity_keys)):
            raise ValueError(f'Resume selection artifact mismatch: {name}')
    provenance = dict(checkpoint=str(path), checkpoint_sha256=sha256(path), epoch=epoch,
                      updates=updates, optimizer_state='reset; not saved in source checkpoint',
                      rng_state='reseeded; not saved in source checkpoint',
                      scheduler_state='reconstructed at cumulative update count',
                      exact_resume=False)
    return model, history, selector, artifacts, provenance


def fit(model, *, root, sets, weights, config, output, device, cache, epochs=None,
        batch_provider=None, resume_from=None):
    """epochs override is for owned fixture lifecycle tests; CLI always runs 40."""
    epochs = config['epochs'] if epochs is None else epochs
    if epochs < 1:
        raise ValueError('epochs must be positive')
    history, updates, selector = [], 0, CheckpointSelection()
    expected_format = getattr(model, 'checkpoint_format', FORMAT if config['recipe'] == 'new' else V1)
    if resume_from is not None:
        model, history, selector, artifacts, provenance = weight_resume(
            resume_from, config, sets, epochs, expected_format)
        config = {**config, 'initialization': 'epoch-boundary weights; optimizer reset',
                  'resume': provenance}
        updates = provenance['updates']
        for name in artifacts:
            shutil.copy2(Path(resume_from).resolve().parent / name, output / name)
        write_json(output / 'best_diagnostic.json', selector.diagnostic[1])
        write_json(output / 'history.json', history)
    for key in ('block_dropout', 'riichi_head_dropout'):
        if getattr(model, key, 0.) != config.get(key, 0.):
            raise ValueError(f'Model/config mismatch: {key}')
    model = model.to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=config['lr'], weight_decay=config['weight_decay'],
                                 betas=tuple(config['betas']), eps=config['eps'])
    budget = sum(epoch_updates(sets['train'], config['seed'], epoch) for epoch in range(1, epochs + 1))
    schedule = WarmupCosine(optimizer, config['lr'], budget, config['warmup_fraction'])
    schedule.step_count = updates
    config = {**config, 'executed_epochs': epochs, 'update_budget': budget,
              'parameters': parameter_counts(model), 'runtime': {'torch': str(torch.__version__),
              'numpy': np.__version__, 'device': str(device)}, 'validation_use': '开发验证；非盲测'}
    write_json(output / 'config.json', config)
    device_weights = torch.tensor(weights, dtype=torch.float64, device=device)
    train_batches = training_batches if batch_provider is None else batch_provider.training_batches
    def validation_batches():
        return (array_batches(root, sets['validation'], cache=cache) if batch_provider is None
                else batch_provider.validation_batches(root, sets['validation'], cache))
    micro = config['micro_size']
    start_epoch = len(history) + 1
    if resume_from is not None:
        print(f'weight_resume epoch={start_epoch} updates={updates}/{budget} micro_size={micro} '
              'optimizer=reset exact_resume=False', flush=True)
    def progress(status, epoch, **extra):
        write_json(output / 'progress.json', dict(status=status, epoch=epoch, updates=updates,
                   target_epochs=epochs, update_budget=budget, micro_size=micro,
                   timestamp=time.time(), **extra))
    for epoch in range(start_epoch, epochs + 1):
        start = time.perf_counter()
        progress('training', epoch)
        print(f'epoch_start={epoch} updates={updates}/{budget} micro_size={micro}', flush=True)
        model.train()
        totals, counts = {}, {}
        for inputs, labels, _ in train_batches(root, sets['train'], config['seed'], epoch, cache):
            inputs, labels = tuple(x.to(device) for x in inputs), labels.to(device)
            stats = optimizer_update(model, optimizer, inputs, labels, recipe=config['recipe'],
                                     weights=device_weights, micro_size=micro, scheduler=schedule)
            micro = stats['micro_size']
            updates += 1
            if updates % 250 == 0:
                progress('training', epoch)
                print(f'progress epoch={epoch} updates={updates}/{budget} micro_size={micro}', flush=True)
            for key in stats['counts']:
                totals[key] = totals.get(key, 0.) + stats['numerators'][key]
                counts[key] = counts.get(key, 0.) + stats['counts'][key]
        progress('validation', epoch)
        scored = score_batches(model, validation_batches(),
                               device_weights, device)
        metrics = scored['report']
        improved = selector.consider(epoch, metrics)
        row = dict(epoch=epoch, updates=updates, effective_micro=micro, seconds=time.perf_counter() - start,
                   train_terms={k: {'numerator': totals[k], 'denominator': counts[k],
                                   'value': totals[k] / counts[k] if counts[k] else 0.} for k in totals},
                   learning_rate=optimizer.param_groups[0]['lr'], evaluation=metrics,
                   guardrails=guardrails(metrics), selected=improved)
        history.append(row)
        metadata = dict(epoch=epoch, updates=updates, config=config, training_complete=epoch == config['epochs'])
        progress('checkpoint', epoch)
        guards = guardrails(metrics)
        save_checkpoint(model, output / 'last.pth', selection='last', guardrails=guards, **metadata)
        if selector.primary_improved:
            save_checkpoint(model, output / 'best_diagnostic_primary.pth',
                            selection='diagnostic_primary', guardrails=guards, **metadata)
        if selector.nll_improved:
            save_checkpoint(model, output / 'best_diagnostic_nll.pth',
                            selection='diagnostic_nll', guardrails=guards, **metadata)
        if improved:
            save_checkpoint(model, output / 'best.pth', selection='guarded_best', guardrails=guards, **metadata)
        else:
            write_json(output / 'best_diagnostic.json', selector.diagnostic[1])
        write_json(output / 'history.json', history)
        print(f'epoch={epoch} updates={updates}/{budget} discard_tile={metrics["discard_tile"]["value"]} '
              f'guardrails={row["guardrails"]["passed"]}', flush=True)
    if updates != budget:
        raise RuntimeError('Actual array-pipeline updates differ from the exact planned budget')
    progress('finalizing', epochs)
    # Finalize the chosen artifact with completed budget identity for posthoc comparison.
    chosen_path = output / ('best.pth' if selector.best_epoch is not None else 'last.pth')
    expected_format = getattr(model, 'checkpoint_format', FORMAT if config['recipe'] == 'new' else V1)
    diagnostic_checkpoints = {}
    # Finalize run completion identity without changing the selected epoch's
    # tensors. Diagnostics never replace the guarded-best/last selection.
    for path in dict.fromkeys([chosen_path, output / 'best_diagnostic_primary.pth',
                               output / 'best_diagnostic_nll.pth']):
        if not path.exists():
            continue
        candidate, saved = load_checkpoint(path, expected_format=expected_format)
        save_checkpoint(candidate, path, epoch=saved['epoch'], selected_updates=saved['updates'],
                        updates=updates, config=config, training_complete=epochs == config['epochs'],
                        selection=saved['selection'], guardrails=saved['guardrails'])
        if path.name.startswith('best_diagnostic_'):
            diagnostic_checkpoints[saved['selection']] = dict(path=str(path), epoch=saved['epoch'],
                selected_updates=saved['updates'], checkpoint_sha256=sha256(path), guardrails=saved['guardrails'],
                meaning='diagnostic only; does not imply guardrails or acceptance passed')
    chosen, meta = load_checkpoint(chosen_path, expected_format=expected_format)
    scored = score_batches(chosen.to(device), validation_batches(),
                           device_weights, device)
    write_identified(output / 'predictions.npz', scored, root, sets['validation'], chosen_path,
                     'validation', weights)
    report = dict(config=config, training_complete=epochs == config['epochs'], updates=updates,
                  selected_checkpoint=str(chosen_path), checkpoint_sha256=sha256(chosen_path),
                  selected_epoch=meta['epoch'], best_epoch=selector.best_epoch,
                  diagnostic_checkpoints=diagnostic_checkpoints,
                  evaluation=scored['report'], last_evaluation=history[-1]['evaluation'],
                  guardrails=guardrails(scored['report']), posthoc_acceptance=(
                      'not assessed; requires paired same-5000-corpus baseline and repeated seeds'
                      if config.get('protocol') == 'v6-public-input-5000-v1'
                      else 'not assessed; requires trained A arm'),
                  result='未达验收目标' if not guardrails(scored['report'])['primary_target_met']
                         else ('主指标达标；仍需护栏及同数据配对对照'
                               if config.get('protocol') == 'v6-public-input-5000-v1'
                               else '主指标达标；仍需护栏及事后 A 臂验收'),
                  validation_use='开发验证；非盲测')
    write_json(output / 'report.json', report)
    progress('complete', epochs)
    return report


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--arm', choices=list(ARMS), required=True)
    p.add_argument('--seed', choices=SEEDS, type=int, required=True)
    p.add_argument('--recipe', choices=['old', 'new'], required=True)
    p.add_argument('--width', type=int, required=True)
    p.add_argument('--layers', type=int, required=True)
    p.add_argument('--heads', type=int, required=True)
    p.add_argument('--data', type=Path, default=Path('tenhou_data_v2'))
    p.add_argument('--device', choices=['cpu', 'cuda'], default='cuda')
    p.add_argument('--micro-size', type=int, choices=[64, 128], default=128)
    p.add_argument('--cache-mib', type=int, default=512)
    p.add_argument('--output', type=Path,
                   help='new output directory under v6_20261030; existing directories are never overwritten')
    p.add_argument('--profile', choices=['original', 'dropout010'], default='original',
                   help='dropout010: separate D-arm experiment, fixed 0.1 block/head Dropout; original data only')
    p.add_argument('--plan-only', action='store_true', help='validate original manifest and print config; no model/output/training')
    args = p.parse_args(argv)
    if (args.width, args.layers, args.heads, args.recipe) != ARMS[args.arm]:
        p.error('--arm capacity/recipe mismatch; --index-arm is a different experiment and unsupported')
    if args.cache_mib < 0:
        p.error('cache-mib must be nonnegative')
    try:
        config = run_config(args.arm, args.seed, args.profile)
        output_path = (args.output.resolve() if args.output is not None
                       else training_output(args.arm, args.seed, args.profile))
        if OUTPUT_ROOT.resolve() not in output_path.resolve().parents:
            raise ValueError('Outputs must be a new subdirectory of v6_20261030')
    except ValueError as exc:
        p.error(str(exc))
    sets, weights = corpus(args.data)
    config.update(micro_size=args.micro_size, cache_mib=args.cache_mib,
                  data=str(args.data.resolve()), output=str(output_path))
    if args.plan_only:
        config.update(update_budget=sum(epoch_updates(sets['train'], args.seed, e) for e in range(1, 41)),
                      output_exists=output_path.exists(), training_started=False)
        import json
        print(json.dumps(config, ensure_ascii=True, indent=2))
        return
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    output = new_output(output_path)
    fit(make_model(args.recipe, args.width, args.layers, args.heads,
                   block_dropout=config.get('block_dropout', 0.),
                   riichi_head_dropout=config.get('riichi_head_dropout', 0.)), root=args.data, sets=sets,
        weights=weights, config=config, output=output, device=args.device,
        cache=ShardCache(args.cache_mib * 1024**2))


if __name__ == '__main__':
    main()
