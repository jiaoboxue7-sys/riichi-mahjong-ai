"""Step 3: data-scale experiment. Fixed v2 encoding; nested v2-train subsets of
128/470/945/1890 games; same init, optimizer, lr, batch, class weights, checkpoint rule.

Two modes (reported separately):
  - steps : fixed total optimizer steps (constant compute; effective epochs vary)
  - epochs: fixed epochs (constant passes; total steps vary)

Each (seed, scale, mode) starts from the SAME init weights; no chaining.
Class weights are fixed from the full v2 train set (not per-subset).
No early stopping; checkpoint chosen by lowest fixed-validation weighted NLL.
Test set is evaluated only at the end, never for selection.
"""
import argparse
import hashlib
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch

_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ROOT))

from full_policy import FullGamePolicy, FullPolicyAgent, KINDS, save_policy
from train_tenhou_imitation import load_shard, batches, permute_suits, score


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha_file(p: Path) -> str:
    return sha(p.read_bytes())


def cycle_batches(root, records, rng, batch_size):
    while True:
        yield from batches(root, records, rng, batch_size)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', type=Path, default=_ROOT / 'tenhou_data_v2')
    ap.add_argument('--init', type=Path, default=_ROOT / 'full_policy_results' / 'local_patterns' / 'initialized.pth')
    ap.add_argument('--output', type=Path, default=_ROOT / 'tenhou_diag' / 'step3' / 'runs')
    ap.add_argument('--mode', choices=['steps', 'epochs'], default='steps')
    ap.add_argument('--steps', type=int, default=3000)
    ap.add_argument('--epochs', type=int, default=2)
    ap.add_argument('--val-interval', type=int, default=750)
    ap.add_argument('--batch', type=int, default=256)
    ap.add_argument('--lr', type=float, default=3e-4)
    ap.add_argument('--seeds', type=int, nargs='+', default=[301, 302, 303])
    ap.add_argument('--scales', type=int, nargs='+', default=[128, 470, 945, 1890])
    ap.add_argument('--data-seed', type=int, default=777)
    ap.add_argument('--smoke', action='store_true')
    ap.add_argument('--threads', type=int, default=10)
    args = ap.parse_args()
    if args.smoke:
        args.steps = 60
        args.val_interval = 30
        args.seeds = args.seeds[:1]
        args.scales = args.scales[:2]

    torch.set_num_threads(args.threads)
    torch.manual_seed(0)
    np.random.seed(0)

    manifest = json.loads((args.data / 'dataset_manifest.json').read_text(encoding='utf-8'))
    sets = {s: [r for r in manifest['games'] if r['split'] == s] for s in ('train', 'validation', 'test')}
    train_records = sets['train']
    val_records = sets['validation']
    test_records = sets['test']

    # fixed class weights from full v2 train
    counts = Counter()
    for r in train_records:
        counts.update(r['label_counts'])
    maximum = max(counts.values())
    weights = torch.tensor([min(5.0, (maximum / max(1, counts[k])) ** 0.5) for k in KINDS])

    # fixed nested data permutation
    data_rng = np.random.default_rng(args.data_seed)
    perm = data_rng.permutation(len(train_records)).tolist()

    args.output.mkdir(parents=True, exist_ok=True)
    summary = []
    for seed in args.seeds:
        for scale in args.scales:
            sub = [train_records[i] for i in perm[:scale]]
            n_dec = sum(r['samples'] for r in sub)
            tag = f'seed{seed}__n{scale}__{args.mode}'
            out = args.output / tag
            if (out / 'report.json').exists():
                print('skip existing', tag, flush=True)
                continue
            out.mkdir(parents=True, exist_ok=True)
            cfg = {'mode': args.mode, 'seed': seed, 'scale': scale, 'data_seed': args.data_seed,
                   'games': len(sub), 'decisions': n_dec, 'batch': args.batch, 'lr': args.lr,
                   'steps': args.steps, 'epochs': args.epochs, 'val_interval': args.val_interval,
                   'init': str(args.init), 'init_sha256': sha_file(args.init),
                   'data_manifest_sha256': sha_file(args.data / 'dataset_manifest.json'),
                   'class_weights': dict(zip(KINDS, weights.tolist())),
                   'subset_ids': [r['id'] for r in sub]}
            (out / 'config.json').write_text(json.dumps(cfg, indent=2), encoding='utf-8')

            model = FullPolicyAgent(checkpoint=args.init).model
            save_policy(model, out / 'initial.pth', stage='scale_init')
            optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
            rng = np.random.default_rng(seed)

            best_nll = float('inf')
            best_step = 0
            history = []
            step = 0
            epoch = 0
            t0 = time.time()

            if args.mode == 'steps':
                gen = cycle_batches(args.data, sub, rng, args.batch)
                while step < args.steps:
                    inputs, labels, kinds = next(gen)
                    inputs = permute_suits(inputs, rng.permutation(3).tolist())
                    logits, _ = model(*inputs)
                    sample_weights = weights[kinds]
                    losses = torch.nn.functional.cross_entropy(logits, labels, reduction='none')
                    loss = (losses * sample_weights).sum() / sample_weights.sum()
                    optimizer.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
                    step += 1
                    if step % args.val_interval == 0 or step == args.steps:
                        model.eval()
                        v = score(model, args.data, val_records, weights)
                        model.train()
                        history.append({'step': step, 'train_loss': float(loss), 'validation': v})
                        if v['weighted_nll'] < best_nll:
                            best_nll = v['weighted_nll']
                            best_step = step
                            save_policy(model, out / 'best.pth', stage='scale_best', step=step)
            else:  # epochs
                for ep in range(args.epochs):
                    epoch = ep + 1
                    tl = denom = 0.0
                    for inputs, labels, kinds in batches(args.data, sub, rng, args.batch):
                        inputs = permute_suits(inputs, rng.permutation(3).tolist())
                        logits, _ = model(*inputs)
                        sample_weights = weights[kinds]
                        losses = torch.nn.functional.cross_entropy(logits, labels, reduction='none')
                        loss = (losses * sample_weights).sum() / sample_weights.sum()
                        optimizer.zero_grad()
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                        optimizer.step()
                        tl += float((losses.detach() * sample_weights).sum())
                        denom += float(sample_weights.sum())
                        step += 1
                    model.eval()
                    v = score(model, args.data, val_records, weights)
                    model.train()
                    history.append({'epoch': epoch, 'train_nll': tl / denom, 'validation': v})
                    if v['weighted_nll'] < best_nll:
                        best_nll = v['weighted_nll']
                        best_step = step
                        save_policy(model, out / 'best.pth', stage='scale_best', epoch=epoch)
            save_policy(model, out / 'last.pth', stage='scale_last', step=step)
            (out / 'history.json').write_text(json.dumps(history, indent=2), encoding='utf-8')

            # final test evaluation on best checkpoint
            best = FullPolicyAgent(checkpoint=out / 'best.pth').model
            test_metrics = score(best, args.data, test_records, weights)
            report = {'config': cfg, 'best_step': best_step, 'elapsed_seconds': time.time() - t0,
                      'effective_epochs': (step * args.batch) / max(1, n_dec),
                      'test': test_metrics}
            (out / 'report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
            summary.append({'tag': tag, 'test_exact': test_metrics['action_accuracy'],
                            'test_weighted_nll': test_metrics['weighted_nll'],
                            'pass_recall': test_metrics['by_kind']['pass']['exact_action_accuracy'],
                            'chi_recall': test_metrics['by_kind']['chi']['exact_action_accuracy'],
                            'pon_recall': test_metrics['by_kind']['pon']['exact_action_accuracy']})
            print(json.dumps(summary[-1], ensure_ascii=False), flush=True)

    (args.output / f'summary_{args.mode}.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print('done', len(summary), 'runs')


if __name__ == '__main__':
    main()
