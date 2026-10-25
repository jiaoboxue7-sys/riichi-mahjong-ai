"""Read-only audit of tenhou_imitation_v3/report.json (optionally re-scoring the test split).

Checks, in order:
  1. best_epoch is the argmin of validation weighted NLL, and best.pth stores that epoch.
  2. v2 report and v3 initial_test describe the same test split and the same metrics.
  3. Every headline delta quoted for v3 is reproduced from the raw per-kind counts.
  4. With --rescore, best.pth and initial.pth are re-scored on the test split and the
     numbers must match report.json exactly.
"""
import argparse
import json
from pathlib import Path

DIR = Path('tenhou_imitation_v3')
V2_DIR = Path('tenhou_imitation_v2')
TOL = 1e-12


def pct(x):
    return f'{100*x:.2f}%'


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--rescore', action='store_true')
    p.add_argument('--threads', type=int, default=10)
    args = p.parse_args()

    r = json.loads((DIR / 'report.json').read_text(encoding='utf-8'))
    h = json.loads((DIR / 'history.json').read_text(encoding='utf-8'))
    cfg = json.loads((DIR / 'config.json').read_text(encoding='utf-8'))
    v2 = json.loads((V2_DIR / 'report.json').read_text(encoding='utf-8'))

    print('== checkpoint selection ==')
    wnll = [row['validation']['weighted_nll'] for row in h]
    argmin = min(range(len(wnll)), key=wnll.__getitem__) + 1
    print(f'epochs recorded        : {len(h)} (report: {r["epochs_completed"]})')
    print(f'argmin val weighted NLL: epoch {argmin} (report: {r["best_epoch"]})')
    assert argmin == r['best_epoch'], 'best_epoch is not the argmin of val weighted NLL'
    assert len(h) == r['epochs_completed'], 'history length does not match epochs_completed'
    for e in (argmin - 1, argmin, argmin + 1):
        if 1 <= e <= len(h):
            row = h[e - 1]
            print(f'  epoch {e:2d}: train_wnll={row["train_weighted_nll"]:.6f} '
                  f'val_wnll={row["validation"]["weighted_nll"]:.6f} '
                  f'val_nll={row["validation"]["nll"]:.6f} '
                  f'val_acc={row["validation"]["action_accuracy"]:.6f}')
    gap = h[argmin - 1]['validation']['weighted_nll'] - h[argmin - 2]['validation']['weighted_nll']
    print(f'  margin over epoch {argmin-1}: {gap:+.6f} '
          f'({100*gap/h[argmin-2]["validation"]["weighted_nll"]:+.3f}% of val weighted NLL)')

    import torch
    ck = torch.load(DIR / 'best.pth', map_location='cpu', weights_only=False)
    print(f'best.pth stored epoch  : {ck.get("epoch")}')
    assert ck.get('epoch') == r['best_epoch'], 'best.pth epoch does not match report'
    assert ck.get('dataset_manifest_sha256') == cfg['dataset_manifest_sha256'], 'manifest mismatch'

    print('\n== same test split across v2 / v3 ==')
    v2t, i3t, m3t = v2['imitation_test'], r['initial_test'], r['imitation_test']
    for name, block in (('v2 report', v2t), ('v3 initial_test', i3t)):
        assert block['samples'] == m3t['samples'] == 29140, 'sample count mismatch'
        assert set(block['by_kind']) == set(m3t['by_kind']), 'label kinds differ'
        for kind, stats in block['by_kind'].items():
            assert stats['support'] == m3t['by_kind'][kind]['support'], f'support differs for {kind}'
    print(f'samples: v2={v2t["samples"]}, v3 initial={i3t["samples"]}, v3 best={m3t["samples"]}')
    print('per-kind supports identical across all three: yes')
    for key in ('action_accuracy', 'nll', 'weighted_nll'):
        assert abs(v2t[key] - i3t[key]) < TOL, f'v2 report and v3 initial_test disagree on {key}'
    print('v2 report metrics == v3 initial_test metrics (exact): yes')

    print('\n== headline deltas, recomputed from per-kind counts ==')
    n = m3t['samples']
    correct = {tag: sum(round(b['by_kind'][k]['exact_action_accuracy'] * b['by_kind'][k]['support'])
                        for k in b['by_kind'])
               for tag, b in (('v2', i3t), ('v3', m3t))}
    assert abs(correct['v2'] / n - i3t['action_accuracy']) < 1e-12, 'v2 count/accuracy inconsistent'
    assert abs(correct['v3'] / n - m3t['action_accuracy']) < 1e-12, 'v3 count/accuracy inconsistent'
    print(f'correct actions: v2={correct["v2"]} v3={correct["v3"]} net={correct["v3"]-correct["v2"]:+d}')
    print(f'accuracy: {pct(i3t["action_accuracy"])} -> {pct(m3t["action_accuracy"])} '
          f'({100*(m3t["action_accuracy"]-i3t["action_accuracy"]):+.2f} pp)')
    print(f'nll: {i3t["nll"]:.4f} -> {m3t["nll"]:.4f}')
    print(f'weighted nll: {i3t["weighted_nll"]:.4f} -> {m3t["weighted_nll"]:.4f} '
          f'({100*(m3t["weighted_nll"]/i3t["weighted_nll"]-1):+.2f}%)')
    se = ((i3t['action_accuracy'] * (1 - i3t['action_accuracy']) +
           m3t['action_accuracy'] * (1 - m3t['action_accuracy'])) / n) ** .5
    print(f'unpaired SE of accuracy difference: {100*se:.3f} pp; '
          f'observed difference = {abs(m3t["action_accuracy"]-i3t["action_accuracy"])/se:.1f} SE')

    print('\n kind         support  v2 exact   v3 exact    delta pp   delta n   v2 prec   v3 prec')
    for kind in m3t['by_kind']:
        a, b = i3t['by_kind'][kind], m3t['by_kind'][kind]
        na = round(a['exact_action_accuracy'] * a['support'])
        nb = round(b['exact_action_accuracy'] * b['support'])
        pa = na / a['predicted'] if a['predicted'] else float('nan')
        pb = nb / b['predicted'] if b['predicted'] else float('nan')
        print(f' {kind:<12} {a["support"]:>7}  {pct(a["exact_action_accuracy"]):>9} '
              f'{pct(b["exact_action_accuracy"]):>9}  '
              f'{100*(b["exact_action_accuracy"]-a["exact_action_accuracy"]):>+7.2f}  '
              f'{nb-na:>+7d}  {pct(pa):>8} {pct(pb):>8}')

    if args.rescore:
        import torch
        try:
            from full_policy import FullPolicyAgent, KINDS
            from train_tenhou_imitation import score
        except ImportError as exc:
            print(f'\nrescore skipped: needs the compiled riichienv extension ({exc})')
            print('\nALL CHECKS PASSED')
            return
        torch.set_num_threads(args.threads)
        manifest = json.loads((Path(cfg['data']) / 'dataset_manifest.json').read_text(encoding='utf-8'))
        test = [g for g in manifest['games'] if g['split'] == 'test']
        counts = {}
        for g in [g for g in manifest['games'] if g['split'] == 'train']:
            for k, v in g['label_counts'].items():
                counts[k] = counts.get(k, 0) + v
        maximum = max(counts.values())
        weights = torch.tensor([min(5., (maximum / max(1, counts.get(k, 0))) ** .5) for k in KINDS])
        for tag, path, ref in (('v2 initial', DIR / 'initial.pth', i3t),
                               ('v3 best', DIR / 'best.pth', m3t)):
            model = FullPolicyAgent(checkpoint=path).model
            got = score(model, Path(cfg['data']), test, weights)
            print(f'\nrescore {tag}: acc={got["action_accuracy"]:.12f} '
                  f'nll={got["nll"]:.12f} wnll={got["weighted_nll"]:.12f}')
            assert got['samples'] == ref['samples'], f'{tag} sample count mismatch'
            for key in ('action_accuracy', 'nll', 'weighted_nll'):
                assert abs(got[key] - ref[key]) < 1e-9, f'{tag} {key} does not reproduce'
            for kind, stats in ref['by_kind'].items():
                assert got['by_kind'][kind]['support'] == stats['support'], f'{tag} {kind} support'
                for key in ('exact_action_accuracy', 'kind_recall'):
                    assert abs(got['by_kind'][kind][key] - stats[key]) < 1e-9, f'{tag} {kind} {key}'
        print('\nrescore reproduces report.json exactly: yes')

    print('\nALL CHECKS PASSED')


if __name__ == '__main__':
    main()
