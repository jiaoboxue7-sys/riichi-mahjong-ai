"""Strict, identity-checked paired cluster inference for existing checkpoints."""
import hashlib
import json
from pathlib import Path

import numpy as np

from full_policy import KINDS

SCHEMA = 'tenhou-predictions-v2'


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def provenance(root, records, checkpoint, split):
    """Re-read verified shards in manifest order; no guessed historical alignment."""
    from train_tenhou_imitation import load_shard
    from tenhou_pipeline import validate_shard
    root = Path(root)
    columns = {k: [] for k in ('game_id', 'decision', 'label', 'kind', 'candidate_sha', 'candidate_count', 'date')}
    for record in records:
        path = root/'shards'/(record['id']+'.npz')
        if sha256(path) != record['shard_sha256']:
            raise ValueError(f'Shard checksum mismatch: {path}')
        data = load_shard(path)
        validate_shard(data)
        for i, label in enumerate(data['labels']):
            start, end = data['offsets'][i:i+2]
            actions = np.ascontiguousarray(data['actions'][start:end].astype(np.float32))
            signature = hashlib.sha256(str(actions.shape).encode()+actions.tobytes()).hexdigest()
            for key, value in (('game_id', record['id']), ('decision', i), ('label', int(label)),
                               ('kind', int(data['kinds'][i])), ('candidate_sha', signature),
                               ('candidate_count', len(actions)),
                               ('date', record['id'][:8])):
                columns[key].append(value)
    meta = {'schema': SCHEMA, 'manifest_sha256': sha256(root/'dataset_manifest.json'),
            'checkpoint_sha256': sha256(checkpoint), 'checkpoint': str(checkpoint), 'split': split,
            'encoding': 'float32 ordered candidate feature bytes + shape SHA256',
            'date_source': 'first 8 characters of game id; checked against manifest.date_split'}
    manifest = json.loads((root/'dataset_manifest.json').read_text('utf-8'))
    if any(manifest.get('date_split', {}).get(d) != split for d in set(columns['date'])):
        raise ValueError('Date prefix not verified by manifest date_split')
    return {k: np.asarray(v) for k, v in columns.items()}, meta


def validate_predictions(data):
    required = ('game_id', 'decision', 'label', 'kind', 'candidate_sha', 'date',
                'candidate_count', 'pred_index', 'pred_kind', 'exact', 'loss', 'metadata')
    if any(k not in data for k in required):
        raise ValueError('Legacy/missing prediction identity fields; regenerate from checkpoint')
    meta = json.loads(str(data['metadata'].item()))
    if meta.get('schema') != SCHEMA:
        raise ValueError('Unsupported prediction schema')
    for key in ('manifest_sha256', 'checkpoint_sha256', 'split', 'encoding'):
        if not isinstance(meta.get(key), str) or not meta[key]:
            raise ValueError(f'Missing prediction provenance: {key}')
    weights = np.asarray(meta.get('class_weights'), dtype=np.float64)
    if weights.shape != (len(KINDS),) or not np.isfinite(weights).all() or (weights <= 0).any():
        raise ValueError('Invalid class weights provenance')
    n = len(data['exact'])
    if not n or any(data[k].ndim != 1 or len(data[k]) != n for k in required if k != 'metadata'):
        raise ValueError('Empty or inconsistent prediction lengths')
    keys = list(zip(data['game_id'].tolist(), data['decision'].tolist()))
    if len(keys) != len(set(keys)):
        raise ValueError('Duplicate sample identity')
    for key in ('label', 'pred_index', 'decision', 'candidate_count', 'kind', 'pred_kind'):
        if data[key].dtype.kind not in 'iu' or (data[key] < 0).any():
            raise ValueError(f'Invalid integer identity/index: {key}')
    if (data['candidate_count'] < 1).any() or (data['label'] >= data['candidate_count']).any() or (data['pred_index'] >= data['candidate_count']).any():
        raise ValueError('Candidate index outside candidate list')
    if not np.array_equal(data['exact'], data['label'] == data['pred_index']):
        raise ValueError('Exact flags disagree with candidate indices')
    if not np.isfinite(data['loss']).all() or (data['loss'] < 0).any():
        raise ValueError('Invalid per-sample loss')
    for key in ('kind', 'pred_kind'):
        if ((data[key] < 0) | (data[key] >= len(KINDS))).any():
            raise ValueError('Invalid kind index')
    return meta


def write_identified(path, scored, root, records, checkpoint, split, weights):
    path = Path(path)
    if path.exists():
        raise ValueError(f'Output exists: {path}')
    identity, metadata = provenance(root, records, checkpoint, split)
    for key in ('label', 'kind'):
        if not np.array_equal(identity[key], scored['predictions'][key]):
            raise ValueError(f'Prediction/identity alignment mismatch: {key}')
    metadata['class_weights'] = weights.tolist()
    metadata['class_weights_sha256'] = hashlib.sha256(np.asarray(metadata['class_weights'], dtype='<f8').tobytes()).hexdigest()
    predictions = {**scored['predictions'], **identity,
                   'metadata': np.asarray(json.dumps(metadata, sort_keys=True))}
    validate_predictions(predictions)
    np.savez_compressed(path, **predictions)


def aligned(a, b):
    ma, mb = validate_predictions(a), validate_predictions(b)
    for key in ('manifest_sha256', 'split', 'encoding', 'class_weights'):
        if ma.get(key) != mb.get(key):
            raise ValueError(f'Prediction provenance differs: {key}')
    for key in ('game_id', 'decision', 'label', 'kind', 'candidate_sha', 'candidate_count', 'date'):
        if not np.array_equal(a[key], b[key]):
            raise ValueError(f'Sample alignment differs: {key}; no automatic reorder')
    return ma, mb


def validate_manifest_coverage(data, root, split):
    """CLI comparisons require a complete split, not two identically truncated dumps."""
    from compare_runs import class_weights
    meta = validate_predictions(data)
    path = Path(root)/'dataset_manifest.json'
    if meta['manifest_sha256'] != sha256(path) or meta['split'] != split:
        raise ValueError('Prediction provenance differs from requested data/split')
    manifest = json.loads(path.read_text('utf-8'))
    records = [r for r in manifest['games'] if r['split'] == split]
    mapping = {r['id']: r for r in records}
    if len(mapping) != len(records):
        raise ValueError('Duplicate matches in manifest')
    if set(data['game_id']) != set(mapping):
        raise ValueError('Missing/extra matches; strict comparison requires the complete split')
    for game, record in mapping.items():
        decisions = data['decision'][data['game_id'] == game]
        count = sum(record['label_counts'].values())
        if not np.array_equal(np.sort(decisions), np.arange(count)):
            raise ValueError(f'Missing/extra decisions: {game}')
    expected = class_weights([r for r in manifest['games'] if r['split'] == 'train']).astype(np.float32)
    if not np.array_equal(expected.astype(np.float64), np.asarray(meta['class_weights'])):
        raise ValueError('Weights differ from manifest training counts')


def cluster_ratio(an, ad, bn, bd, groups, repeats=5000, seed=20261022):
    """Action-weighted ratio difference, resampling whole paired clusters.

    Aggregate before sampling: O(N + R*C) time, O(N + R + C) space;
    each replicate recomputes both ratio denominators.
    """
    if repeats < 1 or not len(groups):
        raise ValueError('Need positive repeats and nonempty groups')
    unique, inverse = np.unique(groups, return_inverse=True)
    sums = np.stack([np.bincount(inverse, weights=x, minlength=len(unique)) for x in (an, ad, bn, bd)], axis=1)
    rng = np.random.default_rng(seed)
    values = []
    for start in range(0, repeats, 250):
        picks = rng.integers(0, len(unique), size=(min(250, repeats-start), len(unique)))
        total = sums[picks].sum(axis=1)
        valid = (total[:, 1] > 0) & (total[:, 3] > 0)
        values.extend((total[valid, 2]/total[valid, 3]-total[valid, 0]/total[valid, 1]).tolist())
    total = sums.sum(axis=0)
    if total[1] <= 0 or total[3] <= 0:
        raise ValueError('Zero denominator in observed statistic')
    av, bv = total[0]/total[1], total[2]/total[3]
    return {'a': float(av), 'b': float(bv), 'difference': float(bv-av),
            'ci95': np.quantile(values, [.025, .975]).tolist() if len(unique) >= 2 and values else None,
            'clusters': len(unique), 'repeats': repeats, 'valid_repeats': len(values),
            'seed': seed, 'zero_denominator': 'exclude replicate and report valid_repeats',
            'warning': 'single date/cluster; generalization uncertainty not estimable' if len(unique) < 2 else None}


def compare(a, b, repeats=5000, seed=20261022):
    from compare_runs import mcnemar_exact
    ma, mb = aligned(a, b)
    weights = np.asarray(ma['class_weights'], dtype=np.float64)[a['kind']]
    ea, eb = a['exact'].astype(float), b['exact'].astype(float)
    ones = np.ones(len(ea))
    def analysis(groups):
        return {'accuracy': cluster_ratio(ea, ones, eb, ones, groups, repeats, seed),
                'weighted_nll': cluster_ratio(a['loss']*weights, weights, b['loss']*weights, weights,
                                              groups, repeats, seed)}
    result = {'schema': 'v4-paired-cluster-v1', 'a': ma, 'b': mb,
              'samples': len(ea), 'method': 'paired percentile cluster bootstrap; action-weighted ratios',
              'game_cluster': analysis(a['game_id']), 'date_cluster': analysis(a['date']),
              'mcnemar_descriptive_only': mcnemar_exact(int(((ea == 1) & (eb == 0)).sum()),
                                                       int(((ea == 0) & (eb == 1)).sum())),
              'limitations': ['within-match decisions correlated; sample McNemar is descriptive',
                             'fixed training seed; no uncertainty across training runs',
                             'no player isolation', 'validation used for checkpoint selection'], 'by_kind': {}}
    for index, kind in enumerate(KINDS):
        true = a['kind'] == index
        if not true.any():
            continue
        pa, pb = a['pred_kind'] == index, b['pred_kind'] == index
        row = {'support': int(true.sum())}
        for name, an, ad, bn, bd in (
            ('exact_match', ea*true, true, eb*true, true),
            ('kind_recall', pa*true, true, pb*true, true),
            ('kind_precision', pa*true, pa, pb*true, pb),
            ('exact_hits_per_predicted_kind', ea*true, pa, eb*true, pb)):
            row[name] = cluster_ratio(an, ad, bn, bd, a['game_id'], repeats, seed) if ad.any() and bd.any() else None
        result['by_kind'][kind] = row
    return result
