"""Step 3 aggregation: read run reports, summarize per (mode, scale) across seeds,
and write tables + (optional) curve plot.

Produces tenhou_diag/step3/scale_summary.json and scale_curves.md (+ .png if matplotlib available).
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ROOT))
from full_policy import KINDS

RUNS = _ROOT / 'tenhou_diag' / 'step3' / 'runs'
OUT = _ROOT / 'tenhou_diag' / 'step3'


def kind_f1(d):
    sup = d['support']; rec = d['exact_action_accuracy']; pred = d['predicted']
    prec = (sup * rec) / pred if pred else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    return prec, rec, f1


def main():
    rows = []
    for d in sorted(RUNS.iterdir()):
        if not d.is_dir() or not (d / 'report.json').exists():
            continue
        rep = json.loads((d / 'report.json').read_text(encoding='utf-8'))
        cfg = rep['config']
        t = rep['test']
        by = t['by_kind']
        def pk(kind):
            p, r, f = kind_f1(by[kind])
            return {'precision': p, 'recall': r, 'f1': f, 'support': by[kind]['support'],
                    'predicted': by[kind]['predicted']}
        rows.append({
            'mode': cfg['mode'], 'seed': cfg['seed'], 'scale': cfg['scale'],
            'games': cfg['games'], 'decisions': cfg['decisions'],
            'effective_epochs': rep['effective_epochs'], 'best_step': rep['best_step'],
            'test_exact': t['action_accuracy'], 'test_weighted_nll': t['weighted_nll'],
            'pass': pk('pass'), 'chi': pk('chi'), 'pon': pk('pon'),
            'ankan': pk('ankan'), 'kakan': pk('kakan'), 'daiminkan': pk('daiminkan'),
        })
    # group by (mode, scale)
    groups = defaultdict(list)
    for r in rows:
        groups[(r['mode'], r['scale'])].append(r)

    summary = {}
    for (mode, scale) in sorted(groups, key=lambda k: (k[0], k[1])):
        rs = groups[(mode, scale)]
        def agg(fn):
            vals = [fn(r) for r in rs]
            return {'mean': float(np.mean(vals)), 'std': float(np.std(vals)), 'seeds': [r['seed'] for r in rs],
                    'values': [float(v) for v in vals]}
        summary[f'{mode}__{scale}'] = {
            'games': rs[0]['games'], 'decisions': rs[0]['decisions'],
            'effective_epochs': agg(lambda r: r['effective_epochs']),
            'test_exact': agg(lambda r: r['test_exact']),
            'test_weighted_nll': agg(lambda r: r['test_weighted_nll']),
            'pass_precision': agg(lambda r: r['pass']['precision']),
            'pass_recall': agg(lambda r: r['pass']['recall']),
            'pass_f1': agg(lambda r: r['pass']['f1']),
            'chi_recall': agg(lambda r: r['chi']['recall']),
            'pon_recall': agg(lambda r: r['pon']['recall']),
            'ankan_recall': agg(lambda r: r['ankan']['recall']),
            'kakan_recall': agg(lambda r: r['kakan']['recall']),
        }
    (OUT / 'scale_summary.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding='utf-8')
    (OUT / 'scale_runs.json').write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding='utf-8')

    # markdown tables
    md = ['# 数据规模实验汇总（Step 3）\n', '每个 (mode, scale) 为 3 个训练种子的均值 ± 跨种子标准差（values 为逐种子值，见 scale_summary.json）。\n']
    for mode in ('steps', 'epochs'):
        scales = sorted({s for (m, s) in groups if m == mode})
        md.append(f'\n## mode = {mode}\n')
        md.append('| scale(场) | 决策 | 有效轮数 | test exact | pass P | pass R | pass F1 | chi R | pon R | ankan R | kakan R |')
        md.append('| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |')
        for s in scales:
            k = f'{mode}__{s}'
            d = summary[k]
            md.append(f"| {s} | {d['decisions']} | {d['effective_epochs']['mean']:.2f} | "
                      f"{d['test_exact']['mean']*100:.2f}±{d['test_exact']['std']*100:.2f} | "
                      f"{d['pass_precision']['mean']:.3f} | {d['pass_recall']['mean']:.3f} | {d['pass_f1']['mean']:.3f} | "
                      f"{d['chi_recall']['mean']:.3f} | {d['pon_recall']['mean']:.3f} | "
                      f"{d['ankan_recall']['mean']:.3f} | {d['kakan_recall']['mean']:.3f} |")
    (OUT / 'scale_curves.md').write_text('\n'.join(md) + '\n', encoding='utf-8')

    # optional plot
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
        for ax, mode in zip(axes, ('steps', 'epochs')):
            sc = sorted({s for (m, s) in groups if m == mode})
            xs = sc
            y_exact = [summary[f'{mode}__{s}']['test_exact']['mean'] for s in sc]
            y_pass = [summary[f'{mode}__{s}']['pass_recall']['mean'] for s in sc]
            y_chi = [summary[f'{mode}__{s}']['chi_recall']['mean'] for s in sc]
            y_pon = [summary[f'{mode}__{s}']['pon_recall']['mean'] for s in sc]
            ax.plot(xs, y_exact, 'o-', label='exact')
            ax.plot(xs, y_pass, 's-', label='pass recall')
            ax.plot(xs, y_chi, '^-', label='chi recall')
            ax.plot(xs, y_pon, 'd-', label='pon recall')
            ax.set_title(f'mode={mode}')
            ax.set_xlabel('train games'); ax.set_ylabel('accuracy')
            ax.legend(); ax.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(OUT / 'scale_curves.png', dpi=120)
        print('wrote scale_curves.png')
    except Exception as e:
        print('no plot (matplotlib unavailable):', e)
    print('wrote', OUT / 'scale_curves.md')


if __name__ == '__main__':
    main()
