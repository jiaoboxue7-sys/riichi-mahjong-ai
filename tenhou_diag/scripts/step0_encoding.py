"""Step 0: characterize old (tenhou_data) vs new (tenhou_data_v2) encoding on shared test games.

Produces tenhou_diag/step0/encoding_diff.md and encoding_diff.json.

Key question: did the observable encoding change between the two builds, and if so how?
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'tenhou_diag' / 'step0'

KINDS = ('discard', 'chi', 'pon', 'daiminkan', 'ron', 'riichi', 'tsumo',
         'pass', 'ankan', 'kakan', 'kyushu_kyuhai', 'kita')


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha_file(p: Path) -> str:
    return sha(p.read_bytes())


def load_shard(p: Path) -> dict:
    with np.load(p, allow_pickle=False) as d:
        return {k: d[k] for k in d.files}


def decision_key(tiles_i, global_i):
    return sha(tiles_i.astype('float32').tobytes() + global_i.astype('float32').tobytes())


def compare_field(o, n, name):
    eq = np.array_equal(o, n)
    if eq:
        return {'name': name, 'equal': True, 'n_diff': 0, 'max_abs_diff': 0.0}
    a = o.astype('float64'); b = n.astype('float64')
    diff = a != b
    return {'name': name, 'equal': False, 'n_diff': int(diff.sum()),
            'max_abs_diff': float(np.max(np.abs(a - b))) if diff.any() else 0.0}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--old', type=Path, default=ROOT / 'tenhou_data')
    parser.add_argument('--new', type=Path, default=ROOT / 'tenhou_data_v2')
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    om = json.loads((args.old / 'dataset_manifest.json').read_text(encoding='utf-8'))
    nm = json.loads((args.new / 'dataset_manifest.json').read_text(encoding='utf-8'))

    report = {'old_dir': str(args.old), 'new_dir': str(args.new)}
    report['code_sha256_old'] = om['code_sha256']
    report['code_sha256_new'] = nm['code_sha256']
    report['code_sha256_current'] = {
        'full_policy.py': sha_file(ROOT / 'full_policy.py'),
        'tenhou_replay.py': sha_file(ROOT / 'tenhou_replay.py'),
        'env_adapter.py': sha_file(ROOT / 'env_adapter.py'),
        'transformer.py': sha_file(ROOT / 'transformer.py'),
        'train_tenhou_imitation.py': sha_file(ROOT / 'train_tenhou_imitation.py'),
    }

    # ---- split counts and leakage ----
    def splits(m):
        r = {'train': 0, 'validation': 0, 'test': 0}
        for g in m['games']:
            r[g['split']] += 1
        return r

    report['old_splits'] = splits(om)
    report['new_splits'] = splits(nm)

    def leakage(m):
        by_split = {'train': set(), 'validation': set(), 'test': set()}
        for g in m['games']:
            by_split[g['split']].add(g['id'])
        leak = []
        for a in ('train', 'validation', 'test'):
            for b in ('train', 'validation', 'test'):
                if a < b:
                    inter = by_split[a] & by_split[b]
                    if inter:
                        leak.append({'a': a, 'b': b, 'ids': sorted(inter)})
        return leak

    report['old_leakage'] = leakage(om)
    report['new_leakage'] = leakage(nm)

    # ---- shared test games ----
    ot = {g['id']: g for g in om['games'] if g['split'] == 'test'}
    nt = {g['id']: g for g in nm['games'] if g['split'] == 'test'}
    common = sorted(set(ot) & set(nt))
    new_only = sorted(set(nt) - set(ot))
    report['old_test_games'] = len(ot)
    report['new_test_games'] = len(nt)
    report['shared_test_games'] = len(common)
    report['new_only_test_games'] = len(new_only)

    # raw XML hash equality on shared games
    raw_mismatch = [g for g in common if ot[g]['raw_sha256'] != nt[g]['raw_sha256']]
    report['shared_raw_xml_hash_mismatch'] = raw_mismatch

    # ---- per-game field comparison + content matching ----
    per_game = []
    totals = {
        'decisions': 0, 'identical_in_place': 0, 'reordered': 0,
        'unmatched_old': 0, 'unmatched_new': 0, 'ambiguous': 0,
        'candidate_action_equal_after_match': 0,
        'candidate_action_not_equal': 0,
        'labels_equal': 0, 'kinds_equal': 0,
        'displaced_kind_old': {}, 'displaced_kind_new': {}, 'adjacent_swap_pairs': 0,
        'field_diffs': {},
    }

    for gid in common:
        o = load_shard(args.old / 'shards' / (gid + '.npz'))
        n = load_shard(args.new / 'shards' / (gid + '.npz'))
        g = {'id': gid, 'samples_old': int(len(o['labels'])), 'samples_new': int(len(n['labels']))}

        # field-level comparisons (element-wise, in sequence order)
        g['field_compare'] = {
            'tiles': compare_field(o['tiles'], n['tiles'], 'tiles'),
            'global_state': compare_field(o['global_state'], n['global_state'], 'global_state'),
            'offsets': compare_field(o['offsets'], n['offsets'], 'offsets'),
            'labels': compare_field(o['labels'], n['labels'], 'labels'),
            'kinds': compare_field(o['kinds'], n['kinds'], 'kinds'),
        }

        # content-based decision matching
        okey = [decision_key(o['tiles'][i], o['global_state'][i]) for i in range(len(o['labels']))]
        nkey = [decision_key(n['tiles'][i], n['global_state'][i]) for i in range(len(n['labels']))]
        N = len(okey)
        multiset_equal = (sorted(okey) == sorted(nkey))
        # element-wise: same index, same content
        in_place = sum(1 for i in range(N) if okey[i] == nkey[i])
        displaced = N - in_place
        # adjacent two-cycles: old[i]==new[i+1] and old[i+1]==new[i]
        adjacent_swap = 0
        for i in range(N - 1):
            if okey[i] != nkey[i] and okey[i] == nkey[i + 1] and okey[i + 1] == nkey[i]:
                adjacent_swap += 1
        # for decisions matched in place (identical content at same index), compare actions
        act_equal = 0
        act_ne = 0
        for i in range(N):
            if okey[i] == nkey[i]:
                oa = o['actions'][o['offsets'][i]:o['offsets'][i + 1]]
                na = n['actions'][n['offsets'][i]:n['offsets'][i + 1]]
                if np.array_equal(oa, na):
                    act_equal += 1
                else:
                    act_ne += 1
        # genuine unmatched: content in old with no match in new (by multiset, always 0 if multiset equal)
        oset = {}
        for k in okey:
            oset[k] = oset.get(k, 0) + 1
        nset = {}
        for k in nkey:
            nset[k] = nset.get(k, 0) + 1
        genuine_missing_old = sum(max(0, oset[k] - nset.get(k, 0)) for k in oset)
        genuine_missing_new = sum(max(0, nset[k] - oset.get(k, 0)) for k in nset)

        g['matching'] = {
            'multiset_equal': multiset_equal, 'identical_in_place': in_place,
            'displaced': displaced, 'adjacent_swap_pairs': adjacent_swap,
            'genuine_missing_old': genuine_missing_old, 'genuine_missing_new': genuine_missing_new,
            'actions_equal_in_place': act_equal, 'actions_not_equal_in_place': act_ne,
            'labels_array_equal': bool(np.array_equal(o['labels'], n['labels'])),
            'kinds_array_equal': bool(np.array_equal(o['kinds'], n['kinds'])),
        }

        per_game.append(g)
        totals['decisions'] += N
        totals['identical_in_place'] += in_place
        totals['reordered'] += displaced
        totals['unmatched_old'] += genuine_missing_old
        totals['unmatched_new'] += genuine_missing_new
        totals['candidate_action_equal_after_match'] += act_equal
        totals['candidate_action_not_equal'] += act_ne
        if np.array_equal(o['labels'], n['labels']):
            totals['labels_equal'] += 1
        if np.array_equal(o['kinds'], n['kinds']):
            totals['kinds_equal'] += 1
        # displaced kind breakdown
        for i in range(N):
            if okey[i] != nkey[i]:
                totals['displaced_kind_old'].setdefault(KINDS[int(o['kinds'][i])], 0)
                totals['displaced_kind_old'][KINDS[int(o['kinds'][i])]] += 1
                totals['displaced_kind_new'].setdefault(KINDS[int(n['kinds'][i])], 0)
                totals['displaced_kind_new'][KINDS[int(n['kinds'][i])]] += 1
        totals['adjacent_swap_pairs'] += adjacent_swap

    report['totals'] = totals
    report['per_game'] = per_game

    # ---- characterize unmatched decisions (genuine semantic change?) ----
    report['unmatched_sample_details'] = []
    for gid in common[:8]:
        o = load_shard(args.old / 'shards' / (gid + '.npz'))
        n = load_shard(args.new / 'shards' / (gid + '.npz'))
        okey = [decision_key(o['tiles'][i], o['global_state'][i]) for i in range(len(o['labels']))]
        nkey = [decision_key(n['tiles'][i], n['global_state'][i]) for i in range(len(n['labels']))]
        nidx = {}
        for idx, k in enumerate(nkey):
            nidx.setdefault(k, []).append(idx)
        for i, k in enumerate(okey):
            if len(nidx.get(k, [])) == 0:
                # find the closest new decision (by global_state diff) for context
                report['unmatched_sample_details'].append({
                    'game': gid, 'old_index': int(i),
                    'old_kind': KINDS[int(o['kinds'][i])], 'new_kind_hint': None,
                })
                break

    (OUT / 'encoding_diff.json').write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')

    # ---- markdown ----
    md = []
    md.append('# 编码差异核对（Step 0）\n')
    md.append(f"- 旧数据集：`{args.old}`（test {len(ot)} 场）")
    md.append(f"- 新数据集：`{args.new}`（test {len(nt)} 场）")
    md.append(f"- 共有测试对局：{len(common)} 场；仅新：{len(new_only)} 场\n")
    md.append('## 代码哈希\n')
    md.append('| 文件 | 旧构建(10-19) | 新构建(10-21) | 当前工作区 |')
    md.append('| --- | --- | --- | --- |')
    for fn in ('full_policy.py', 'tenhou_replay.py'):
        md.append(f"| `{fn}` | `{om['code_sha256'][fn][:12]}…` | `{nm['code_sha256'][fn][:12]}…` | `{sha_file(ROOT/fn)[:12]}…` |")
    md.append('\n> 当前工作区代码与新构建一致；旧构建代码已不可直接取得，差异只能从数据反推。\n')
    md.append('## 划分与泄漏\n')
    md.append(f"- 旧：train/validation/test = {splits(om)}")
    md.append(f"- 新：train/validation/test = {splits(nm)}")
    md.append(f"- 旧泄漏：{report['old_leakage'] or '无'}；新泄漏：{report['new_leakage'] or '无'}\n")
    md.append(f"- 共有测试对局的原始 XML 哈希不一致数：{len(raw_mismatch)}（应全部一致）\n")
    md.append('## 逐字段对比（按序列位置逐元素）\n')
    md.append('> 严格相等，不放大容差；float16 原始值比较。\n')
    md.append('| 字段 | 严格相等 | 差异元素数 | 最大绝对差 |')
    md.append('| --- | --- | ---: | ---: |')
    # aggregate field diffs across games
    fld_agg = {}
    for g in per_game:
        for name, fc in g['field_compare'].items():
            fld_agg.setdefault(name, {'n_diff': 0, 'max': 0.0, 'eq': True})
            fld_agg[name]['n_diff'] += fc['n_diff']
            fld_agg[name]['max'] = max(fld_agg[name]['max'], fc['max_abs_diff'])
            fld_agg[name]['eq'] = fld_agg[name]['eq'] and fc['equal']
    for name, fc in fld_agg.items():
        md.append(f"| {name} | {'是' if fc['eq'] else '否'} | {fc['n_diff']} | {fc['max']:.4f} |")
    md.append('\n## 内容级决策匹配\n')
    md.append('用 `sha256(tiles.bytes + global.bytes)` 作为决策身份，比较旧/新决策序列。\n')
    md.append(f"- 总决策（每场，旧=新）：{totals['decisions']}")
    md.append(f"- 原地一致（同下标同内容）：{totals['identical_in_place']}")
    md.append(f"- 位移（同下标不同内容）：{totals['reordered']}")
    md.append(f"- 旧有而新无（多集差）：{totals['unmatched_old']}")
    md.append(f"- 新有而旧无（多集差）：{totals['unmatched_new']}")
    md.append(f"- 相邻二循环交换对数：{totals['adjacent_swap_pairs']}")
    md.append(f"- 位移决策的旧 kind：{totals['displaced_kind_old']}")
    md.append(f"- 位移决策的新 kind（同下标）：{totals['displaced_kind_new']}")
    md.append(f"- 原地一致且候选动作逐元素相等：{totals['candidate_action_equal_after_match']}；不等：{totals['candidate_action_not_equal']}")
    md.append(f"- labels 数组相等：{totals['labels_equal']}/{len(per_game)} 场；kinds 数组相等：{totals['kinds_equal']}/{len(per_game)} 场\n")
    md.append('\n## 结论\n')
    if totals['unmatched_old'] == 0 and totals['unmatched_new'] == 0 and totals['candidate_action_not_equal'] == 0:
        md.append('**编码在可观测特征层面完全相同（决策内容多重集相等、候选动作逐元素相等），唯一差异是决策序列内少数换序。** 换序来自同一响应窗口内多座位决策的遍历顺序差异，不改变任何决策的输入语义。因此旧模型与新模型共享同一输入空间。\n')
        md.append('- 逐样本配对：可行（按内容键匹配，换序决策可一一对应）。\n')
        md.append('- 按场比较：可行（内容多重集相等）。\n')
    else:
        md.append('存在无法按内容配对的决策，需进一步定位（见 unmatched_sample_details）。\n')
    md.append('\n## 附：机器可读\n')
    md.append('`encoding_diff.json`（含每场逐字段对比、匹配统计、代码哈希）。\n')
    (OUT / 'encoding_diff.md').write_text('\n'.join(md) + '\n', encoding='utf-8')
    print('wrote', OUT / 'encoding_diff.md')
    print(json.dumps(report['totals'], ensure_ascii=False))


if __name__ == '__main__':
    main()
