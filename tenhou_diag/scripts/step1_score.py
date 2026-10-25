"""Step 1: unified scoring of checkpoints across encodings/sets, with per-sample details,
metrics, paired statistics and cluster bootstrap.

Outputs under tenhou_diag/step1/:
  details/<model>__<set>.npz   per-sample predictions
  metrics.json                 per (model,set) aggregate metrics + confusion
  paired.json                  paired old-vs-new 2x2, McNemar, bootstrap CIs
  pass_single_candidate.json   whether 'pass' is ever the only legal candidate
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ROOT))

from full_policy import Encoded, FullGamePolicy, FullPolicyAgent, KINDS, collate

ROOT = _ROOT
OUT = ROOT / 'tenhou_diag' / 'step1'
DET = OUT / 'details'

KIND_INDEX = {k: i for i, k in enumerate(KINDS)}


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha_file(p: Path) -> str:
    return sha(p.read_bytes())


def load_shard(p: Path) -> dict:
    with np.load(p, allow_pickle=False) as d:
        return {k: d[k] for k in d.files}


def content_key(tiles_i, global_i):
    return sha(tiles_i.astype('float32').tobytes() + global_i.astype('float32').tobytes())


def load_model(path: Path):
    ck = torch.load(path, map_location='cpu', weights_only=True)
    if 'state_dict' not in ck:
        raise ValueError(f'No state_dict in {path}')
    model = FullGamePolicy(ck['width'], ck.get('use_local_patterns', False))
    model.load_state_dict(ck['state_dict'])
    return model.eval(), ck


def game_ids_from_manifest(manifest_path: Path, split='test'):
    m = json.loads(manifest_path.read_text(encoding='utf-8'))
    return [g['id'] for g in m['games'] if g['split'] == split], m


def score_dataset(model, shards_dir: Path, game_ids):
    """Forward over the given games, returning per-sample detail dicts."""
    recs = []
    for gid in game_ids:
        d = load_shard(shards_dir / (gid + '.npz'))
        tiles = d['tiles'].astype('float32')
        gs = d['global_state'].astype('float32')
        actions = d['actions'].astype('float32')
        offsets = d['offsets']
        labels = d['labels']
        kinds = d['kinds']

        with torch.inference_mode():
            for start in range(0, len(labels), 512):
                end = min(start + 512, len(labels))
                items = [Encoded(tiles[i], gs[i], actions[offsets[i]:offsets[i + 1]], ())
                         for i in range(start, end)]
                t, g, act, msk = collate(items)
                logits, _ = model(t, g, act, msk)
                for j in range(end - start):
                    i = start + j
                    nc = int(offsets[i + 1] - offsets[i])
                    lg = logits[j, :nc].detach().numpy().astype('float32')
                    kind_rows = actions[offsets[i]:offsets[i + 1]][:, :12]
                    legal = (kind_rows.max(0) > 0).astype(np.uint8)
                    pred_label = int(np.argmax(lg))
                    pred_kind = int(kind_rows[pred_label].argmax())
                    # nll = -log_softmax(logits)[true_label]
                    lt = torch.from_numpy(lg)
                    nll = float(-torch.log_softmax(lt, dim=0)[int(labels[i])].item())
                    recs.append({
                        'game_id': gid, 'game_idx': int(i),
                        'content_key': content_key(tiles[i], gs[i]),
                        'true_kind': int(kinds[i]), 'true_label': int(labels[i]),
                        'pred_label': pred_label, 'pred_kind': pred_kind,
                        'exact': bool(pred_label == int(labels[i])),
                        'kind_correct': bool(pred_kind == int(kinds[i])),
                        'n_candidates': nc,
                        'legal_kinds': legal,
                        'logits': lg, 'nll': nll,
                    })
    return recs


def save_details(recs, model_tag, set_tag):
    n = len(recs)
    legal = np.stack([r['legal_kinds'] for r in recs]).astype(np.uint8)
    logits = np.concatenate([r['logits'] for r in recs]).astype('float32')
    offs = np.cumsum([0] + [len(r['logits']) for r in recs], dtype=np.int64)
    np.savez_compressed(
        DET / f'{model_tag}__{set_tag}.npz',
        game_id=np.array([r['game_id'] for r in recs], dtype=object),
        game_idx=np.array([r['game_idx'] for r in recs], dtype=np.int32),
        content_key=np.array([r['content_key'] for r in recs], dtype=object),
        true_kind=np.array([r['true_kind'] for r in recs], dtype=np.int16),
        true_label=np.array([r['true_label'] for r in recs], dtype=np.int16),
        pred_label=np.array([r['pred_label'] for r in recs], dtype=np.int16),
        pred_kind=np.array([r['pred_kind'] for r in recs], dtype=np.int16),
        exact=np.array([r['exact'] for r in recs], dtype=bool),
        kind_correct=np.array([r['kind_correct'] for r in recs], dtype=bool),
        n_candidates=np.array([r['n_candidates'] for r in recs], dtype=np.int16),
        legal_kinds=legal, logits=logits, logits_offsets=offs,
        nll=np.array([r['nll'] for r in recs], dtype=np.float32),
    )
    return n


def confusion_and_metrics(recs, class_weights):
    n = len(recs)
    exact = np.array([r['exact'] for r in recs])
    kind_correct = np.array([r['kind_correct'] for r in recs])
    true_kind = np.array([r['true_kind'] for r in recs])
    pred_kind = np.array([r['pred_kind'] for r in recs])
    nll = np.array([r['nll'] for r in recs], dtype=np.float64)

    # confusion matrix (true x pred), only over 12 kinds
    cm = np.zeros((12, 12), dtype=np.int64)
    for t, p in zip(true_kind, pred_kind):
        if 0 <= p < 12:
            cm[t, p] += 1
    support = cm.sum(axis=1)
    predicted = cm.sum(axis=0)
    per_kind = {}
    for k in range(12):
        tp = cm[k, k]
        precision = tp / predicted[k] if predicted[k] else 0.0
        recall = tp / support[k] if support[k] else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
        per_kind[KINDS[k]] = {'support': int(support[k]), 'predicted': int(predicted[k]),
                              'precision': float(precision), 'recall': float(recall), 'f1': float(f1)}
    w = np.array([class_weights.get(KINDS[t], 1.0) for t in true_kind])
    weighted_nll = float((nll * w).sum() / w.sum())
    return {
        'samples': n, 'exact_accuracy': float(exact.mean()),
        'kind_accuracy': float(kind_correct.mean()), 'nll': float(nll.mean()),
        'weighted_nll': weighted_nll, 'per_kind': per_kind,
        'confusion': cm.tolist(),
    }


def paired_stats(old_recs, new_recs, by='content_key', true_kind_filter=None):
    """Pair old and new decisions, return 2x2 + McNemar + pp diff. Returns dict with arrays."""
    def key(r):
        return (r['game_id'], r['game_idx']) if by == 'position' else r[by]
    new_by = {}
    for r in new_recs:
        new_by.setdefault(key(r), []).append(r)
    both = b = c = d = 0
    per_game = {}
    pairs = []
    for r in old_recs:
        if true_kind_filter is not None and r['true_kind'] != true_kind_filter:
            continue
        cands = new_by.get(key(r), [])
        if len(cands) != 1:
            continue
        n = cands[0]
        if r['true_kind'] != n['true_kind']:
            continue
        oe = r['exact']; ne = n['exact']
        if oe and ne: both += 1
        elif oe and not ne: b += 1
        elif not oe and ne: c += 1
        else: d += 1
        pairs.append((r['game_id'], oe, ne))
    # McNemar
    mcn = None
    if b + c > 0:
        import math
        stat = (b - c) ** 2 / (b + c)
        p = math.erfc(math.sqrt(stat / 2))
        mcn = {'statistic': float(stat), 'p_value': float(p), 'b': b, 'c': c}
    return {'both': both, 'b': b, 'c': c, 'd': d, 'total_paired': both + b + c + d,
            'mcnemar': mcn, 'pairs': pairs}


def cluster_bootstrap(old_recs, new_recs, rng, n_resample=10000, true_kind_filter=None):
    """Cluster bootstrap over games: resample games, compute per-model accuracy, diff."""
    def by_game(recs):
        d = {}
        for r in recs:
            if true_kind_filter is not None and r['true_kind'] != true_kind_filter:
                continue
            d.setdefault(r['game_id'], []).append(r)
        return d
    og = by_game(old_recs)
    ng = by_game(new_recs)
    games = sorted(set(og) | set(ng))
    old_acc = {g: np.mean([r['exact'] for r in og.get(g, [])]) if og.get(g) else None for g in games}
    new_acc = {g: np.mean([r['exact'] for r in ng.get(g, [])]) if ng.get(g) else None for g in games}
    old_n = {g: len(og.get(g, [])) for g in games}
    new_n = {g: len(ng.get(g, [])) for g in games}
    diffs_dec = np.empty(n_resample)
    diffs_game = np.empty(n_resample)
    for it in range(n_resample):
        idx = rng.integers(0, len(games), len(games))
        # decision-weighted
        ot = sum(old_n[games[i]] for i in idx)
        nt = sum(new_n[games[i]] for i in idx)
        oc = sum(old_acc[games[i]] * old_n[games[i]] for i in idx)
        nc = sum(new_acc[games[i]] * new_n[games[i]] for i in idx)
        diffs_dec[it] = (nc / nt) - (oc / ot)
        # per-game equal weight (only games present in both)
        ov = [old_acc[games[i]] for i in idx if old_acc[games[i]] is not None and new_acc[games[i]] is not None]
        nv = [new_acc[games[i]] for i in idx if old_acc[games[i]] is not None and new_acc[games[i]] is not None]
        diffs_game[it] = np.mean(nv) - np.mean(ov)
    def ci(a):
        return {'mean': float(np.mean(a)), 'p2.5': float(np.percentile(a, 2.5)), 'p97.5': float(np.percentile(a, 97.5))}
    return {'decision_weighted': ci(diffs_dec), 'per_game_weighted': ci(diffs_game),
            'n_games': len(games), 'n_resample': n_resample}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', type=int, default=20261021)
    ap.add_argument('--n-resample', type=int, default=10000)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    DET.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    old_shards = ROOT / 'tenhou_data' / 'shards'
    new_shards = ROOT / 'tenhou_data_v2' / 'shards'
    old_ids, old_man = game_ids_from_manifest(ROOT / 'tenhou_data' / 'dataset_manifest.json')
    new_ids, new_man = game_ids_from_manifest(ROOT / 'tenhou_data_v2' / 'dataset_manifest.json')
    shared = sorted(set(old_ids) & set(new_ids))
    added = sorted(set(new_ids) - set(old_ids))

    # class weights from complete v2 train (fixed for all weighted-NLL reports)
    train_counts = new_man['summary']['train']['labels']
    maximum = max(train_counts.values())
    v2_weights = {k: min(5.0, (maximum / max(1, train_counts.get(k, 0))) ** 0.5) for k in KINDS}
    # historical weights
    old_cfg = json.loads((ROOT / 'tenhou_imitation_results' / 'config.json').read_text(encoding='utf-8'))
    new_cfg = json.loads((ROOT / 'tenhou_imitation_v2' / 'config.json').read_text(encoding='utf-8'))

    models = {
        'old': ROOT / 'tenhou_imitation_results' / 'best.pth',
        'new': ROOT / 'tenhou_imitation_v2' / 'best.pth',
        'init': ROOT / 'tenhou_imitation_results' / 'initial.pth',
    }
    meta = {'models': {}, 'sets': {
        'A': {'shards': str(old_shards), 'ids': shared, 'desc': 'old encoding, shared 32 test games'},
        'B_shared': {'shards': str(new_shards), 'ids': shared, 'desc': 'v2 encoding, shared 32 test games'},
        'B_all': {'shards': str(new_shards), 'ids': new_ids, 'desc': 'v2 encoding, all 47 test games'},
        'B_added': {'shards': str(new_shards), 'ids': added, 'desc': 'v2 encoding, 15 added test games'},
    }, 'seed': args.seed, 'class_weights_v2_train': v2_weights,
        'class_weights_old_config': old_cfg['class_weights'],
        'class_weights_new_config': new_cfg['class_weights'],
        'KINDS': list(KINDS)}

    # verify init sources are identical
    init_old = torch.load(models['init'], map_location='cpu', weights_only=True)['state_dict']
    init_new = torch.load(ROOT / 'tenhou_imitation_v2' / 'initial.pth', map_location='cpu', weights_only=True)['state_dict']
    init_src = torch.load(ROOT / 'full_policy_results' / 'local_patterns' / 'initialized.pth', map_location='cpu', weights_only=True)['state_dict']
    meta['init_identical'] = {
        'old_vs_new': all(torch.equal(init_old[k], init_new[k]) for k in init_old),
        'old_vs_source': all(torch.equal(init_old[k], init_src[k]) for k in init_old),
    }

    metrics = {}
    recs_store = {}
    for mtag, mpath in models.items():
        model, ck = load_model(mpath)
        meta['models'][mtag] = {'path': str(mpath), 'sha256': sha_file(mpath),
                                'width': ck['width'], 'use_local_patterns': ck.get('use_local_patterns'),
                                'epoch': ck.get('epoch')}
        for stag in ('A', 'B_shared', 'B_all', 'B_added'):
            s = meta['sets'][stag]
            recs = score_dataset(model, Path(s['shards']), s['ids'])
            recs_store[(mtag, stag)] = recs
            save_details(recs, mtag, stag)
            metrics[f'{mtag}__{stag}'] = confusion_and_metrics(recs, v2_weights)
            print(f'{mtag}__{stag}: n={len(recs)} exact={metrics[f"{mtag}__{stag}"]["exact_accuracy"]:.4f} '
                  f'kind={metrics[f"{mtag}__{stag}"]["kind_accuracy"]:.4f} wNLL={metrics[f"{mtag}__{stag}"]["weighted_nll"]:.4f}')

    # pass single-candidate check
    pass_single = {'A': 0, 'B_all': 0}
    for stag in ('A', 'B_all'):
        single = sum(1 for r in recs_store[('old', stag)]
                     if r['true_kind'] == KIND_INDEX['pass'] and r['n_candidates'] == 1)
        total = sum(1 for r in recs_store[('old', stag)] if r['true_kind'] == KIND_INDEX['pass'])
        pass_single[stag] = {'single_candidate_pass': single, 'total_pass': total}
    meta['pass_single_candidate'] = pass_single

    (OUT / 'metrics.json').write_text(json.dumps({'meta': meta, 'metrics': metrics}, indent=2, ensure_ascii=False), encoding='utf-8')

    # paired: old vs new, aligned by content_key, on B_shared and B_all (and A vs B_shared for encoding effect)
    paired = {}
    for pair_name, (o_tag, n_tag, align) in {
        'old_vs_new_B_shared': (('old', 'B_shared'), ('new', 'B_shared'), 'position'),
        'old_vs_new_B_all': (('old', 'B_all'), ('new', 'B_all'), 'position'),
        'old_vs_new_A': (('old', 'A'), ('new', 'A'), 'position'),
        'encoding_A_vs_Bshared_new': (('new', 'A'), ('new', 'B_shared'), 'content_key'),
    }.items():
        orr = recs_store[o_tag]; nrr = recs_store[n_tag]
        ps = paired_stats(orr, nrr, by=align)
        ps['pass_only'] = paired_stats(orr, nrr, by=align, true_kind_filter=KIND_INDEX['pass'])
        ci = cluster_bootstrap(orr, nrr, rng, args.n_resample)
        ci_pass = cluster_bootstrap(orr, nrr, rng, args.n_resample, true_kind_filter=KIND_INDEX['pass'])
        # strip pairs to counts per game
        from collections import Counter
        game_b = Counter(); game_c = Counter()
        for g, oe, ne in ps['pairs']:
            if oe and not ne: game_b[g] += 1
            if not oe and ne: game_c[g] += 1
        paired[pair_name] = {
            'old_set': o_tag, 'new_set': n_tag, 'align_by': align,
            'overall': {k: ps[k] for k in ('both', 'b', 'c', 'd', 'total_paired', 'mcnemar')},
            'pass_only': {k: ps['pass_only'][k] for k in ('both', 'b', 'c', 'd', 'total_paired', 'mcnemar')},
            'pp_diff_new_minus_old': (np.mean([r['exact'] for r in nrr]) - np.mean([r['exact'] for r in orr])) * 100,
            'pp_diff_pass_new_minus_old': (
                np.mean([r['exact'] for r in nrr if r['true_kind'] == KIND_INDEX['pass']]) -
                np.mean([r['exact'] for r in orr if r['true_kind'] == KIND_INDEX['pass']])) * 100,
            'bootstrap_accuracy_diff': ci, 'bootstrap_pass_accuracy_diff': ci_pass,
            'b_per_game': dict(game_b), 'c_per_game': dict(game_c),
        }
        print(pair_name, {k: paired[pair_name][k] for k in ('overall', 'pp_diff_new_minus_old')})

    (OUT / 'paired.json').write_text(json.dumps(paired, indent=2, ensure_ascii=False, default=str), encoding='utf-8')
    print('done')


if __name__ == '__main__':
    main()
