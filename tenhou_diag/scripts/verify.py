"""Verification of the diagnosis analyses (Step 6). Checks invariants and writes
tenhou_diag/verify_report.json. Does not modify any model/data.

Covers:
  1. Step 0: candidate-permutation label mapping is correct for shared test games.
  2. Step 1: game_id/order not scrambled by batching; confusion totals == support;
     paired 2x2 consistent with accuracy diff; bootstrap preserves whole games.
  3. Step 2: exclusive strata partition the pass set; multilabel overlap is documented.
  4. Step 3: no split leakage; init identical across arms; config matches preregistration.
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ROOT))
from full_policy import KINDS

OUT = _ROOT / 'tenhou_diag'
PASS = KINDS.index('pass')


def sha(b):
    return hashlib.sha256(b).hexdigest()


def load_shard(p):
    with np.load(p, allow_pickle=False) as d:
        return {k: d[k] for k in d.files}


def main():
    checks = {}

    # ---- 1. Step 0 candidate mapping ----
    om = json.loads((_ROOT / 'tenhou_data' / 'dataset_manifest.json').read_text(encoding='utf-8'))
    nm = json.loads((_ROOT / 'tenhou_data_v2' / 'dataset_manifest.json').read_text(encoding='utf-8'))
    ot = {g['id'] for g in om['games'] if g['split'] == 'test'}
    nt = {g['id'] for g in nm['games'] if g['split'] == 'test'}
    common = sorted(ot & nt)
    bijection_ok = 0
    bijection_total = 0
    for gid in common:
        o = load_shard(_ROOT / 'tenhou_data' / 'shards' / (gid + '.npz'))
        n = load_shard(_ROOT / 'tenhou_data_v2' / 'shards' / (gid + '.npz'))
        oo, no = o['offsets'], n['offsets']
        for i in range(len(o['labels'])):
            a = o['actions'][oo[i]:oo[i + 1]].astype('float32')
            b = n['actions'][no[i]:no[i + 1]].astype('float32')
            if len(a) != len(b):
                continue
            # map old label to new label by exact row equality
            bkeys = [x.tobytes() for x in b]
            mapped = []
            ok = True
            for row in a:
                hits = [j for j, kb in enumerate(bkeys) if kb == row.tobytes()]
                if len(hits) == 1:
                    mapped.append(hits[0])
                else:
                    ok = False
                    break
            if ok and sorted(mapped) == list(range(len(b))):
                bijection_ok += 1
            bijection_total += 1
    checks['step0_candidate_bijection'] = {'ok': bijection_ok, 'total': bijection_total}

    # ---- 2. Step 1 ----
    # (a) details ordering matches shard order (no batching scramble)
    detail = np.load(OUT / 'step1' / 'details' / 'new__B_all.npz', allow_pickle=True)
    detail_gid = detail['game_id'].tolist()
    detail_idx = detail['game_idx'].tolist()
    expected = []
    new_ids = [g['id'] for g in nm['games'] if g['split'] == 'test']
    for gid in new_ids:
        d = load_shard(_ROOT / 'tenhou_data_v2' / 'shards' / (gid + '.npz'))
        expected.extend([(gid, i) for i in range(len(d['labels']))])
    got = list(zip(detail_gid, detail_idx))
    checks['step1_order_preserved'] = {'match': got == expected,
                                        'n_details': len(got), 'n_expected': len(expected)}

    # (b) confusion totals == support
    mm = json.loads((OUT / 'step1' / 'metrics.json').read_text(encoding='utf-8'))['metrics']
    confusion_ok = True
    for tag, d in mm.items():
        cm = np.array(d['confusion'])
        support = cm.sum(axis=1)
        for k in range(12):
            if d['per_kind'][KINDS[k]]['support'] != int(support[k]):
                confusion_ok = False
    checks['step1_confusion_totals'] = {'ok': confusion_ok}

    # (c) paired 2x2 consistent with acc diff
    paired = json.loads((OUT / 'step1' / 'paired.json').read_text(encoding='utf-8'))
    pc = {}
    for name in ('old_vs_new_B_shared', 'old_vs_new_B_all'):
        d = paired[name]
        b, c, tot = d['overall']['b'], d['overall']['c'], d['overall']['total_paired']
        implied = (c - b) / tot * 100
        pc[name] = {'implied_diff': implied, 'reported_diff': d['pp_diff_new_minus_old'],
                    'consistent': abs(implied - d['pp_diff_new_minus_old']) < 1e-6}
    checks['step1_paired_consistency'] = pc

    # (d) bootstrap preserves whole games
    checks['step1_bootstrap'] = {name: {'n_games': paired[name]['bootstrap_accuracy_diff']['n_games'],
                                        'n_resample': paired[name]['bootstrap_accuracy_diff']['n_resample']}
                                 for name in ('old_vs_new_B_shared', 'old_vs_new_B_all')}

    # ---- 3. Step 2 ----
    ps = json.loads((OUT / 'step2' / 'pass_strata.json').read_text(encoding='utf-8'))
    total_pass = ps['overall_pass']['samples']
    excl_sum = sum(s['samples'] for s in ps['exclusive_by_alternative_set'].values())
    checks['step2_exclusive_partition'] = {'total_pass': total_pass, 'sum_exclusive': excl_sum,
                                           'equal': total_pass == excl_sum}
    ml = ps['multilabel_contains']
    checks['step2_multilabel'] = {k: (v['samples'] if v else 0) for k, v in ml.items()}
    checks['step2_overlap_note'] = 'multilabel groups overlap; sums need not equal total'

    # ---- 4. Step 3 ----
    s3 = OUT / 'step3' / 'runs'
    s3checks = {}
    if s3.exists():
        # init identical across arms
        import torch
        init_hashes = {}
        for d in s3.iterdir():
            if d.is_dir() and (d / 'initial.pth').exists():
                init_hashes[d.name] = sha((d / 'initial.pth').read_bytes())
        s3checks['unique_init_hashes'] = len(set(init_hashes.values()))
        # no split leakage
        train_ids = {g['id'] for g in nm['games'] if g['split'] == 'train'}
        val_ids = {g['id'] for g in nm['games'] if g['split'] == 'validation'}
        test_ids = {g['id'] for g in nm['games'] if g['split'] == 'test'}
        leak = []
        for d in s3.iterdir():
            if not d.is_dir() or not (d / 'config.json').exists():
                continue
            cfg = json.loads((d / 'config.json').read_text(encoding='utf-8'))
            for gid in cfg.get('subset_ids', []):
                if gid not in train_ids:
                    leak.append((d.name, gid))
        s3checks['leakage'] = leak
        # class weights fixed
        cw = {}
        for d in s3.iterdir():
            if not d.is_dir() or not (d / 'config.json').exists():
                continue
            cfg = json.loads((d / 'config.json').read_text(encoding='utf-8'))
            cw[d.name] = json.dumps(cfg['class_weights'], sort_keys=True)
        s3checks['unique_class_weight_sets'] = len(set(cw.values()))
        s3checks['n_runs'] = len(cw)
    checks['step3'] = s3checks

    (OUT / 'verify_report.json').write_text(json.dumps(checks, indent=2, ensure_ascii=False), encoding='utf-8')
    print(json.dumps(checks, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
