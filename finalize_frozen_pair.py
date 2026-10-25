"""Recover a completed frozen-pair run using existing traces only; never play/train."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import runpy

ROOT = Path(__file__).resolve().parent
EMPTY_SHA256 = hashlib.sha256(b'').hexdigest()


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify_sources(expected, allowed_missing):
    allowed_missing = {Path(p).resolve() for p in allowed_missing}
    ignored = []
    for filename, digest in expected.items():
        path = Path(filename).resolve()
        if not path.is_file():
            if path in allowed_missing and digest == EMPTY_SHA256:
                ignored.append(dict(path=str(path), original_sha256=digest,
                                    reason='Explicitly allowed missing file whose recorded content was empty'))
                continue
            raise RuntimeError(f'Missing frozen source: {path}')
        if sha(path) != digest:
            raise RuntimeError(f'Frozen source changed: {path}')
    return ignored


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--directory', type=Path, required=True)
    p.add_argument('--allow-missing-empty-file', type=Path, action='append', default=[])
    a = p.parse_args()
    out = a.directory.resolve()
    if (out / 'report.json').exists() or (out / 'summary.txt').exists():
        p.error('Final report already exists; refusing to overwrite')
    manifest_path = out / 'manifest.json'
    manifest_sha = sha(manifest_path)
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    ignored = verify_sources(manifest['code_sha256'], a.allow_missing_empty_file)
    for item in manifest['checkpoints'].values():
        if sha(item['path']) != item['sha256']:
            raise RuntimeError(f'Frozen checkpoint changed: {item["path"]}')
    original = ROOT / 'evaluate_frozen_pair.py'
    if sha(original) != manifest['code_sha256'][str(original)]:
        raise RuntimeError('Original evaluator does not match the preregistered code')
    archive = out / 'recovery_evidence'
    archive.mkdir(exist_ok=True)
    saved_source = archive / 'evaluate_frozen_pair.original.py'
    if saved_source.exists():
        if sha(saved_source) != sha(original):
            raise RuntimeError('Archived evaluator does not match original')
    else:
        saved_source.write_bytes(original.read_bytes())
    # Use exactly the original statistical code, without calling its main().
    api = runpy.run_path(str(saved_source), run_name='frozen_pair_recovery_original')
    arms = api['ARMS']
    seeds = manifest['seeds']
    if len(seeds) < 2 or len(seeds) != len(set(seeds)) or manifest['seats'] != list(range(4)):
        raise RuntimeError('Invalid frozen seed/seat arrangement')
    rows = {arm: [] for arm in arms}
    layouts, first_by_seed, trace_hashes = [], {}, {}
    expected_count = len(seeds) * 4
    total = expected_count * len(arms)
    for arm in arms:
        expected_paths = {out / 'traces' / arm / f'seed{seed}_seat{seat}.json'
                          for seed in seeds for seat in range(4)}
        if set((out / 'traces' / arm).glob('*.json')) != expected_paths:
            raise RuntimeError(f'Missing or unexpected traces: {arm}')
        for seed in seeds:
            for seat in range(4):
                path = out / 'traces' / arm / f'seed{seed}_seat{seat}.json'
                digest = sha(path)
                record = json.loads(path.read_text(encoding='utf-8'))
                rows[arm].append(api['row_from_record'](record, seed, seat))
                first = next(e for e in record['mjai_events'] if e['type'] == 'start_kyoku')
                if first['scores'] != [25000] * 4:
                    raise RuntimeError('Unexpected initial points')
                layout = api['round_layout'](first)
                if first_by_seed.setdefault(seed, layout) != layout:
                    raise RuntimeError('Unpaired initial layouts')
                api['replay_match'](path)
                if sha(path) != digest:
                    raise RuntimeError(f'Trace changed during replay: {path}')
                trace_hashes[str(path)] = digest
                layouts.append((seed, record['mjai_events']))
                done = len(trace_hashes)
                if done % 16 == 0 or done == total:
                    print(f'Existing matches replayed exactly: {done}/{total}; new matches = 0', flush=True)
    audit = api['audit_round_reuse'](layouts)
    if audit['cross_seed_reused_start_layouts']:
        raise RuntimeError('Cross-seed layouts repeat; confidence intervals withheld')
    summaries = {arm: api['aggregate'](rows[arm]) for arm in arms}
    for report in summaries.values():
        report['mean_point_change_from_25000'] = report['mean_score'] - 25000
    stats = api['paired_statistics'](rows, seeds, manifest['bootstrap_resamples'], manifest['bootstrap_seed'])
    # Recheck provenance at the end, before publishing inferential results.
    verify_sources(manifest['code_sha256'], a.allow_missing_empty_file)
    if sha(manifest_path) != manifest_sha:
        raise RuntimeError('Original manifest changed')
    for item in manifest['checkpoints'].values():
        if sha(item['path']) != item['sha256']:
            raise RuntimeError('Frozen checkpoint changed during recovery')
    for filename, digest in trace_hashes.items():
        if sha(filename) != digest:
            raise RuntimeError(f'Trace changed during recovery: {filename}')
    recovery = dict(created_utc=datetime.now(timezone.utc).isoformat(), new_matches=0, training=False,
                    original_manifest_sha256=manifest_sha, ignored_missing_empty_files=ignored,
                    original_evaluator_sha256=sha(saved_source), exact_replays_verified=total,
                    trace_sha256=trace_hashes)
    api['write_json'](out / 'recovery_integrity.json', recovery)
    result = dict(completed=True, manifest=manifest, reports=summaries, statistics=stats,
                  layout_audit=audit, exact_replays_verified=total, snapshots_unchanged=True,
                  recovery=recovery)
    api['write_json'](out / 'report.json', result)
    lines = ['Frozen v5 vs v4-B; seed-cluster bootstrap 95% CI',
             f'{len(seeds)} seed clusters; {expected_count} half-games per arm; cross-seed layout reuse = 0',
             manifest['opponent']]
    for arm in arms:
        for metric, item in stats['absolute'][arm].items():
            lo, hi = item['ci95']
            lines.append(f'{arm} {metric}: {item["estimate"]:.4f} [95% CI {lo:.4f}, {hi:.4f}]')
    for metric, item in stats['v5_minus_v4_B'].items():
        lo, hi = item['ci95']
        lines.append(f'v5 - v4_B {metric}: {item["estimate"]:+.4f} [95% CI {lo:+.4f}, {hi:+.4f}]')
    lines += [f'Recovered from {total} existing matches; no new matches or training.',
              'Rank: negative favors v5; score: positive favors v5; an interval crossing zero is inconclusive.']
    (out / 'summary.txt').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print('\n'.join(lines), flush=True)


if __name__ == '__main__':
    main()
