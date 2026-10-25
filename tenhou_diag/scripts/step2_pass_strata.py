"""Step 2: stratify true-pass decisions by the alternative (call/ron) actions that were
legally available, comparing old vs new model pass recall, b/c, mispredictions and transfers.

Consumes tenhou_diag/step1/details/*.npz; writes tenhou_diag/step2/pass_strata.json + .md.
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ROOT))
from full_policy import KINDS

OUT = _ROOT / 'tenhou_diag' / 'step2'
DET = _ROOT / 'tenhou_diag' / 'step1' / 'details'
PASS = KINDS.index('pass')


def load_details(tag):
    with np.load(DET / f'{tag}.npz', allow_pickle=True) as d:
        return {k: d[k] for k in d.files}


def alternative_kinds(legal_kinds):
    """Names of legal kinds other than pass."""
    return sorted(KINDS[i] for i in range(12) if i != PASS and legal_kinds[i])


def cluster_bootstrap_diff(old_by_game, new_by_game, rng, n=10000):
    """Cluster bootstrap of (new recall - old recall) over games, decision-weighted."""
    games = sorted(set(old_by_game) | set(new_by_game))
    o_mean = {g: np.mean([r['exact'] for r in old_by_game[g]]) if g in old_by_game else None for g in games}
    n_mean = {g: np.mean([r['exact'] for r in new_by_game[g]]) if g in new_by_game else None for g in games}
    o_n = {g: len(old_by_game.get(g, [])) for g in games}
    n_n = {g: len(new_by_game.get(g, [])) for g in games}
    diffs = np.empty(n)
    for it in range(n):
        idx = rng.integers(0, len(games), len(games))
        ot = sum(o_n[games[i]] for i in idx); nt = sum(n_n[games[i]] for i in idx)
        oc = sum(o_mean[games[i]] * o_n[games[i]] for i in idx)
        nc = sum(n_mean[games[i]] * n_n[games[i]] for i in idx)
        diffs[it] = nc / nt - oc / ot
    return {'mean': float(np.mean(diffs)), 'p2.5': float(np.percentile(diffs, 2.5)),
            'p97.5': float(np.percentile(diffs, 97.5)), 'n_games': len(games)}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261021)
    old = load_details('old__B_all')
    new = load_details('new__B_all')
    n = len(old['true_kind'])

    # align by position (same shards, same order)
    oidx = {k: i for i, k in enumerate(zip(old['game_id'].tolist(), old['game_idx'].tolist()))}
    nidx = {k: i for i, k in enumerate(zip(new['game_id'].tolist(), new['game_idx'].tolist()))}

    pass_idx = [i for i in range(n) if old['true_kind'][i] == PASS]
    # build per-decision info for pass
    strata_exclusive = defaultdict(list)
    strata_multilabel = defaultdict(list)
    for i in pass_idx:
        key = (old['game_id'][i], old['game_idx'][i])
        j = nidx[key]
        alts = tuple(alternative_kinds(old['legal_kinds'][i]))
        strata_exclusive[alts].append((i, j))
        for kind in ('chi', 'pon', 'daiminkan', 'ron'):
            if kind in alts:
                strata_multilabel[kind].append((i, j))

    def summarize(pairs):
        if not pairs:
            return None
        games = set(old['game_id'][i] for i, _ in pairs)
        o_correct = sum(bool(old['exact'][i]) for i, _ in pairs)
        n_correct = sum(bool(new['exact'][j]) for _, j in pairs)
        b = sum(bool(old['exact'][i]) and not bool(new['exact'][j]) for i, j in pairs)
        c = sum(not bool(old['exact'][i]) and bool(new['exact'][j]) for i, j in pairs)
        # misprediction of old (what pass is predicted as)
        old_mispred = Counter(KINDS[int(old['pred_kind'][i])] for i, _ in pairs if not bool(old['exact'][i]))
        new_mispred = Counter(KINDS[int(new['pred_kind'][j])] for _, j in pairs if not bool(new['exact'][j]))
        # transfer old pred -> new pred
        transfer = Counter()
        for i, j in pairs:
            op = KINDS[int(old['pred_kind'][i])]; npk = KINDS[int(new['pred_kind'][j])]
            if op != npk:
                transfer[f'{op}->{npk}'] += 1
        obg = defaultdict(list); nbg = defaultdict(list)
        for i, j in pairs:
            obg[old['game_id'][i]].append({'exact': bool(old['exact'][i])})
            nbg[new['game_id'][j]].append({'exact': bool(new['exact'][j])})
        ci = cluster_bootstrap_diff(obg, nbg, rng)
        return {
            'samples': len(pairs), 'games': len(games),
            'old_recall': o_correct / len(pairs), 'new_recall': n_correct / len(pairs),
            'diff_new_minus_old': (n_correct - o_correct) / len(pairs),
            'b': b, 'c': c,
            'bootstrap_diff': ci,
            'old_misprediction': dict(old_mispred), 'new_misprediction': dict(new_mispred),
            'transfer': dict(transfer),
        }

    report = {'KINDS': list(KINDS), 'note': 'pass decisions in B_all (47 test games, v2 encoding), old vs new model'}
    # exclusive grouping
    exc = {}
    for alts in sorted(strata_exclusive, key=lambda a: (-len(a), a)):
        exc['+'.join(alts) if alts else 'none'] = summarize(strata_exclusive[alts])
    report['exclusive_by_alternative_set'] = exc

    # multi-label
    ml = {}
    for kind in ('chi', 'pon', 'daiminkan', 'ron'):
        ml[kind] = summarize(strata_multilabel[kind])
    report['multilabel_contains'] = ml

    # overall pass (for reference)
    report['overall_pass'] = summarize(list(zip(pass_idx, [nidx[(old['game_id'][i], old['game_idx'][i])] for i in pass_idx])))

    # non-pass mispredicted as pass (precision analysis source)
    fp_pass = []
    for i in range(n):
        if old['true_kind'][i] != PASS and old['pred_kind'][i] == PASS:
            fp_pass.append(KINDS[int(old['true_kind'][i])])
    fp_pass_new = []
    for i in range(n):
        if new['true_kind'][i] != PASS and new['pred_kind'][i] == PASS:
            fp_pass_new.append(KINDS[int(new['true_kind'][i])])
    report['pass_false_positive_sources'] = {'old': dict(Counter(fp_pass)), 'new': dict(Counter(fp_pass_new))}

    (OUT / 'pass_strata.json').write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')

    # markdown
    md = ['# pass 替代动作分层（Step 2）\n', 'B_all（47 场、v2 编码）真实 pass 决策，旧 vs 新模型。pass 每个决策恰好一个 pass 候选，故 exact 与 kind 判定等价。\n']
    md.append('## 多标签（包含某类替代动作，可重叠，不能相加）\n')
    md.append('| 包含 | 样本 | 场次 | 旧 pass R | 新 pass R | Δ | b | c | 新-旧 95% 簇bootstrap |')
    md.append('| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |')
    for kind in ('chi', 'pon', 'daiminkan', 'ron'):
        s = ml[kind]
        if not s:
            continue
        ci = s['bootstrap_diff']
        md.append(f"| {kind} | {s['samples']} | {s['games']} | {s['old_recall']:.4f} | {s['new_recall']:.4f} | "
                  f"{s['diff_new_minus_old']:+.4f} | {s['b']} | {s['c']} | [{ci['p2.5']:.4f}, {ci['p97.5']:.4f}] |")
    md.append('\n## 互斥分组（按完整替代动作集合）\n')
    md.append('| 替代集合 | 样本 | 场次 | 旧 pass R | 新 pass R | Δ |')
    md.append('| --- | ---: | ---: | ---: | ---: | ---: |')
    for alts, s in sorted(report['exclusive_by_alternative_set'].items(), key=lambda kv: -kv[1]['samples']):
        md.append(f"| {alts} | {s['samples']} | {s['games']} | {s['old_recall']:.4f} | {s['new_recall']:.4f} | {s['diff_new_minus_old']:+.4f} |")
    md.append('\n## 误预测去向（真实 pass 被错选为什么）\n')
    s = report['overall_pass']
    md.append(f"- 旧：{s['old_misprediction']}")
    md.append(f"- 新：{s['new_misprediction']}")
    md.append(f"\n## 新旧预测转移（真实 pass 上，旧→新）\n{s['transfer']}\n")
    md.append('\n## pass 假阳性来源（非 pass 被误判为 pass 的真实类别）\n')
    md.append(f"- 旧：{report['pass_false_positive_sources']['old']}")
    md.append(f"- 新：{report['pass_false_positive_sources']['new']}\n")
    (OUT / 'pass_strata.md').write_text('\n'.join(md) + '\n', encoding='utf-8')
    print('wrote', OUT / 'pass_strata.md')
    print(json.dumps(report['overall_pass'], ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
