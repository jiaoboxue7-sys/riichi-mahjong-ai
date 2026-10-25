"""Matched 12-epoch frozen-base screen, all groups see identical augmented batches."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from ablation_policy import SPECS, matched_models, save, tensor_hash
from defensive_policy import ranking_pairs, ranking_loss
from event_policy import EventAgent
from full_policy import KINDS
from train_event_policy import ROOT, augment, batches, binary_metrics


def write_json(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding='utf-8')
    temporary.replace(path)


def objective(out, target, inp, weights):
    w = weights[target['kinds']]
    ce = (F.cross_entropy(out['logits'], target['labels'], reduction='none') * w).sum() / w.sum()
    defense, shape = ranking_pairs(inp[2], inp[3])
    result = ce + .3 * ranking_loss(out['logits'], defense) + .15 * ranking_loss(out['logits'], shape)
    parts = dict(bc=float(ce.detach()))
    for name, prediction, select, truth, weight, loss in (
        ('risk', out['risk_logits'], target['risk_mask'], target['risk'], 1., F.binary_cross_entropy_with_logits),
        ('payment', out['loss_scaled'], target['loss_mask'], target['payments'], .5, F.smooth_l1_loss)):
        if prediction is not None and select.any():
            value = loss(prediction[select], truth[select]); result = result + weight * value
            parts[name] = float(value.detach())
    if out['rank_logits'] is not None:
        value = F.cross_entropy(out['rank_logits'], target['rank'])
        result = result + .25 * value; parts['rank'] = float(value.detach())
    return result, parts


def metrics_many(models, records, weights, prior, mean_payment, base):
    accum = {name: dict(n=0, correct=0, wce=0., w=0., y=[], p=[], pay=[], predpay=[], rankp=[], ranky=[])
             for name in models}
    for model in models.values(): model.eval()
    with torch.inference_mode():
        for inp, t in batches(records):
            frozen = base(*inp[:4])[0]
            for name, model in models.items():
                out = model.predict(*inp, base_logits=frozen)
                a = accum[name]; w = weights[t['kinds']]
                a['n'] += len(w); a['correct'] += int((out['logits'].argmax(-1) == t['labels']).sum())
                a['wce'] += float((F.cross_entropy(out['logits'], t['labels'], reduction='none') * w).sum())
                a['w'] += float(w.sum())
                if out['risk_logits'] is not None:
                    a['p'].append(out['risk_logits'].sigmoid()[t['risk_mask']].numpy())
                    a['y'].append(t['risk'][t['risk_mask']].numpy())
                if out['loss_scaled'] is not None:
                    a['predpay'].append(out['loss_scaled'][t['loss_mask']].numpy() * 48000)
                    a['pay'].append(t['payments'][t['loss_mask']].numpy() * 48000)
                if out['rank_logits'] is not None:
                    a['rankp'].append(out['rank_logits'].softmax(-1).numpy()); a['ranky'].append(t['rank'].numpy())
    result = {}
    for name, a in accum.items():
        row = dict(samples=a['n'], action_accuracy=a['correct'] / a['n'], weighted_nll=a['wce'] / a['w'],
                   danger=None, conditional_base_loss=None, rank=None)
        if a['p']:
            y, p = np.concatenate(a['y']), np.concatenate(a['p'])
            row['danger'] = binary_metrics(y, p, prior)
            row['danger']['tail'] = {}
            for threshold in (.1, .2):
                chosen = p > threshold
                row['danger']['tail'][str(threshold)] = dict(count=int(chosen.sum()),
                    positive=int(y[chosen].sum()), predicted=float(p[chosen].mean()) if chosen.any() else None,
                    actual=float(y[chosen].mean()) if chosen.any() else None)
        if a['pay']:
            y, p = np.concatenate(a['pay']), np.concatenate(a['predpay'])
            row['conditional_base_loss'] = dict(labels=len(y), mae_points=float(np.abs(y-p).mean()),
                rmse_points=float(np.mean((y-p)**2)**.5), train_mean_baseline_mae=float(np.abs(y-mean_payment).mean()))
        if a['rankp']:
            p, y = np.concatenate(a['rankp']), np.concatenate(a['ranky'])
            row['rank'] = dict(accuracy=float(np.mean(p.argmax(-1) == y)),
                nll=float(-np.log(np.clip(p[np.arange(len(y)), y], 1e-9, 1)).mean()),
                brier=float(np.mean(np.sum((p-np.eye(4)[y])**2, axis=1))))
        result[name] = row
    return result


def existing_dependency(records, base):
    """Fixed-checkpoint input masking, explicitly not a retrained ablation."""
    model = EventAgent(checkpoint='event_results/best.pth').model
    totals = {name: dict(samples=0, action_flips=0, total_variation_sum=0.)
              for name in ('rank', 'risk_and_expected_payment', 'payment')}
    # Only public validation input tensors are used; labels are ignored.
    with torch.inference_mode():
        for inp, _ in batches(records):
            original = model.predict(*inp)['logits']; p = original.softmax(-1)
            for name, lo, hi in (('rank', 191, 195), ('risk_and_expected_payment', 195, 201), ('payment', 198, 201)):
                def replace_features(module, args, low=lo, high=hi):
                    f = args[0].clone(); f[:, :, low:high] = 0
                    return (f,)
                hook = model.actor.register_forward_pre_hook(replace_features)
                try: changed = model.predict(*inp)['logits']
                finally: hook.remove()
                a = totals[name]; a['samples'] += len(p)
                a['action_flips'] += int((changed.argmax(-1) != original.argmax(-1)).sum())
                a['total_variation_sum'] += float((changed.softmax(-1)-p).abs().sum() / 2)
    for row in totals.values():
        row['action_flip_rate'] = row['action_flips'] / row['samples']
        row['mean_action_probability_total_variation'] = row.pop('total_variation_sum') / row['samples']
    return dict(split='validation', replacement='zero; possible out-of-distribution input',
                causal_training_ablation=False, diagnostics=totals)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('ablation_results'))
    parser.add_argument('--seed', type=int, default=20261023)
    parser.add_argument('--epochs', type=int, default=12)
    parser.add_argument('--variants', nargs='+', choices=list(SPECS), default=list(SPECS))
    parser.add_argument('--benchmark-batches', type=int, default=0)
    args = parser.parse_args()
    if args.epochs < 1 or len(set(args.variants)) != len(args.variants): parser.error('Invalid budget/groups')
    torch.set_num_threads(2); torch.use_deterministic_algorithms(True)
    manifest = json.loads((ROOT/'dataset_manifest.json').read_text(encoding='utf-8'))
    sets = {s: [r for r in manifest['games'] if r['split'] == s] for s in ('train', 'validation', 'test')}
    for r in manifest['games']:
        if hashlib.sha256((ROOT/'shards'/(r['id']+'.npz')).read_bytes()).hexdigest() != r['shard_sha256']:
            raise ValueError('Shard checksum mismatch')
    counts = Counter(); positive = exposures = payment_n = 0; payment_total = 0.
    for r in sets['train']:
        counts.update(r['label_counts']); positive += r['risk_positive']; exposures += r['risk_exposures']
        with np.load(ROOT/'shards'/(r['id']+'.npz')) as d:
            payment_total += float(d['payments'][d['loss_mask']].astype(float).sum()) * 48000
            payment_n += int(d['loss_mask'].sum())
    prior, mean_payment = positive/exposures, payment_total/payment_n
    maximum = max(counts.values())
    weights = torch.tensor([min(5., (maximum/max(1, counts[k]))**.5) for k in KINDS])
    models = matched_models(args.seed, args.variants)
    base = next(iter(models.values())).base.eval()
    original_base_hash = tensor_hash(base.state_dict())
    initial = {n: {k: p.detach().clone() for k, p in m.named_parameters() if not k.startswith('base.')}
               for n, m in models.items()}
    optimizers = {n: torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=.0005, weight_decay=.01)
                  for n, m in models.items()}
    if args.benchmark_batches:
        started = time.perf_counter()
        for j, (inp, target) in enumerate(batches(sets['train'][:8])):
            with torch.no_grad(): frozen = base(*inp[:4])[0]
            for name, model in models.items():
                opt = optimizers[name]; opt.zero_grad()
                loss, _ = objective(model.predict(*inp, base_logits=frozen), target, inp, weights)
                loss.backward(); opt.step()
            if j+1 >= args.benchmark_batches: break
        print(json.dumps(dict(batches=j+1, groups=len(models), seconds=time.perf_counter()-started)), flush=True)
        return
    if (args.output/'config.json').exists(): parser.error('Choose a fresh directory; no experiment overwritten')
    args.output.mkdir(parents=True, exist_ok=True)
    config = dict(seed=args.seed, epochs=args.epochs, variants=args.variants, specs=SPECS,
        batch_size=128, lr=.0005, weight_decay=.01, base_frozen=True, base_parameter_hash=original_base_hash,
        checkpoint_used_for_games='last.pth; fixed epoch, no game/test selection',
        secondary_checkpoint='best_validation_bc.pth; weighted validation BC NLL only',
        objective='weighted BC + risk BCE(if enabled) + .5 payment Huber(if enabled) + .25 rank CE(if enabled) + .3 defense + .15 shape',
        head_actor_gradients='enabled when prediction is fed; R removes rank input but retains rank supervision',
        initialization='explicitly copied identical common tensors; actor zero last layer; inactive features zero',
        train_risk_prior=prior, train_mean_conditional_base_payment=mean_payment,
        class_weights=dict(zip(KINDS, weights.tolist())),
        dataset_sha256=hashlib.sha256((ROOT/'dataset_manifest.json').read_bytes()).hexdigest(),
        baseline_sha256=hashlib.sha256(Path('defensive_results/best.pth').read_bytes()).hexdigest(),
        historical_event_sha256=hashlib.sha256(Path('event_results/best.pth').read_bytes()).hexdigest(),
        evaluation_seeds=list(range(71000, 71008)), seats=[0,1,2,3],
        opponents=['speed','cautious','calling','frozen_neural'],
        primary='frozen_neural mean rank; old 8 seeds are development only',
        matched_pairs=[['H0','baseline'],['H','H0'],['A','H'],['B','A'],['C','B'],['D','C'],['P','C'],['R','B'],['C','R']],
        training_replicates=1, calibration=False, reinforcement_learning=False,
        test_used_for_fit_or_selection=False, regression_used_for_fit_or_selection=False,
        runtime=dict(torch=str(torch.__version__), numpy=np.__version__, cuda=torch.cuda.is_available()),
        parameters={n: dict(trainable=sum(p.numel() for p in m.parameters() if p.requires_grad),
                          total=sum(p.numel() for p in m.parameters()),
                          encoder=sum(p.numel() for p in m.history.parameters())) for n,m in models.items()},
        code_sha256={n: hashlib.sha256(Path(n).read_bytes()).hexdigest() for n in
            ('ablation_policy.py','train_ablation.py','event_policy.py','train_event_policy.py','env_adapter.py')})
    write_json(args.output/'config.json', config)
    for name, model in models.items():
        folder = args.output/name; folder.mkdir(exist_ok=True)
        save(model, folder/'initial.pth', seed=args.seed, epoch=0, trained=False)
    write_json(args.output/'dependency_diagnostics.json', existing_dependency(sets['validation'], base))
    rng = np.random.default_rng(args.seed); history = {n: [] for n in models}; best = {n: float('inf') for n in models}
    step_hash = hashlib.sha256(); steps = 0; started = time.perf_counter()
    for epoch in range(args.epochs):
        epoch_started = time.perf_counter(); totals = {n: [] for n in models}
        for model in models.values(): model.train()
        for inp, target in batches(sets['train'], rng):
            inp = augment(inp, rng.permutation(3).tolist())
            for tensor in (inp[0], inp[4], target['labels']): step_hash.update(tensor.numpy().tobytes())
            with torch.no_grad(): frozen = base(*inp[:4])[0]
            for name, model in models.items():
                opt = optimizers[name]; opt.zero_grad(set_to_none=True)
                loss, parts = objective(model.predict(*inp, base_logits=frozen), target, inp, weights)
                if not torch.isfinite(loss): raise FloatingPointError(name)
                loss.backward()
                torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1., error_if_nonfinite=True)
                opt.step(); totals[name].append(float(loss.detach()))
            steps += 1
        validation = metrics_many(models, sets['validation'], weights, prior, mean_payment, base)
        for name, model in models.items():
            if tensor_hash(model.base.state_dict()) != original_base_hash:
                raise AssertionError('Frozen base changed')
            row = dict(epoch=epoch+1, train_loss=float(np.mean(totals[name])), validation=validation[name],
                       steps=steps, shared_batch_digest=step_hash.hexdigest())
            history[name].append(row)
            if validation[name]['weighted_nll'] < best[name]:
                best[name] = validation[name]['weighted_nll']
                save(model, args.output/name/'best_validation_bc.pth', seed=args.seed, epoch=epoch+1, trained=True)
            save(model, args.output/name/'last.pth', seed=args.seed, epoch=epoch+1, trained=True)
            write_json(args.output/name/'history.json', history[name])
        print(json.dumps(dict(epoch=epoch+1, steps=steps, seconds=time.perf_counter()-epoch_started,
            validation={n: dict(acc=v['action_accuracy'], nll=v['weighted_nll'],
                               auc=v['danger']['auroc'] if v['danger'] else None) for n,v in validation.items()})), flush=True)
    test = metrics_many(models, sets['test'], weights, prior, mean_payment, base)
    changes = {}
    for name, model in models.items():
        current = dict(model.named_parameters()); groups = {}
        for module in ('history','danger','loss','rank','actor','board','state'):
            keys = [k for k in initial[name] if k.startswith(module+'.')]
            groups[module] = sum(float((current[k].detach()-initial[name][k]).square().sum()) for k in keys)**.5
        changes[name] = dict(head_l2=groups, base_unchanged=tensor_hash(model.base.state_dict()) == original_base_hash,
                             qkv_l2=0., steps=steps, shared_batch_digest=step_hash.hexdigest())
    write_json(args.output/'training_report.json', dict(config=config, test=test, changes=changes,
        completed=True, elapsed_seconds=time.perf_counter()-started, dataset_summary=manifest['summary']))
    print('TRAINING COMPLETE', flush=True)


if __name__ == '__main__': main()
