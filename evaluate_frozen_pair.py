"""Inference-only, seat-paired v5/v4-B evaluation against frozen neural opponents."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

from defensive_policy import DefensiveAgent
from env_adapter import ENGINE_VERSION, RULE_FLAGS, MatchAdapter
from evaluate_independent_calibration import audit_round_reuse, round_layout
from full_policy import FullPolicyAgent
from frozen_pair_provenance import source_hashes
from play_match import replay_match, run_match
from tenhou_diag.scripts.frozen_neural_eval import aggregate, row_from_record, write_json

ROOT = Path(__file__).resolve().parent
ARMS = ('v4_B', 'v5')
AGENTS = {}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def snapshot(source, target):
    """Refuse a checkpoint being replaced/written while its bytes are read."""
    source = Path(source).resolve()
    before = source.stat()
    data = source.read_bytes()
    after = source.stat()
    signature = lambda s: (s.st_size, s.st_mtime_ns, s.st_ctime_ns)
    if signature(before) != signature(after) or len(data) != after.st_size:
        raise RuntimeError(f'Checkpoint changed while copying; retry in a new output directory: {source}')
    with target.open('xb') as stream:
        stream.write(data)
    return dict(source=str(source), path=str(target.resolve()), sha256=sha(target))


def freeze_checkpoints(v4b, v5, opponent, opponent_kind, folder):
    metadata = {name: snapshot(source, folder / f'{name}.pth')
                for name, source in [('v4_B', v4b), ('v5', v5)]}
    # A v4-B control and its three v4-B opponents must use identical bytes.
    if opponent_kind == 'full' and Path(opponent).resolve() == Path(v4b).resolve():
        metadata['opponent'] = dict(metadata['v4_B'])
    else:
        metadata['opponent'] = snapshot(opponent, folder / 'opponent.pth')
    return metadata


def initialize(checkpoints, threads, opponent_kind='defensive'):
    factories = {'defensive': DefensiveAgent, 'full': FullPolicyAgent}
    if opponent_kind not in factories:
        raise ValueError(f'Unknown opponent kind: {opponent_kind}')
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True)
    AGENTS.clear()
    AGENTS.update({arm: FullPolicyAgent(checkpoint=checkpoints[arm]) for arm in ARMS})
    AGENTS['opponent'] = factories[opponent_kind](checkpoint=checkpoints['opponent'])
    for agent in AGENTS.values():
        agent.model.eval().requires_grad_(False)


def play_one(job):
    arm, seed, seat, path = job
    agents = {p: AGENTS[arm] if p == seat else AGENTS['opponent'] for p in range(4)}
    with torch.inference_mode():
        record = run_match(seed, agents, output=path)
    return arm, row_from_record(record, seed, seat)


def paired_statistics(rows, seeds, repeats, bootstrap_seed):
    """Resample identical seed blocks for both arms; retain all four seats."""
    if len(seeds) < 2 or len(seeds) != len(set(seeds)) or repeats < 1000:
        raise ValueError('Need >=2 unique seeds and >=1000 bootstrap resamples')
    expected = {(s, p) for s in seeds for p in range(4)}
    values = {}
    for arm in ARMS:
        items = rows[arm]
        if len(items) != len(expected) or {(r['seed'], r['seat']) for r in items} != expected:
            raise ValueError(f'Incomplete, duplicate or unpaired seed/seat rows: {arm}')
        table = {(r['seed'], r['seat']): r for r in items}
        matrix = []
        for seed in seeds:
            block = [table[seed, seat] for seat in range(4)]
            if any(r['rounds'] <= 0 or r['rank'] not in (1, 2, 3, 4)
                   or not np.isfinite(r['score']) for r in block):
                raise ValueError('Invalid completed-match statistics')
            matrix.append([np.mean([r['rank'] for r in block]),
                           np.mean([r['score'] for r in block])])
        values[arm] = np.asarray(matrix, dtype=float)
    ids = np.random.default_rng(bootstrap_seed).integers(0, len(seeds), (repeats, len(seeds)))
    boot = {arm: values[arm][ids].mean(axis=1) for arm in ARMS}

    def intervals(points, samples):
        return {name: dict(estimate=float(points[i]),
                           ci95=np.quantile(samples[:, i], [.025, .975]).tolist())
                for i, name in enumerate(('mean_rank', 'mean_score'))}

    absolute = {arm: intervals(values[arm].mean(0), boot[arm]) for arm in ARMS}
    for arm in ARMS:
        score = absolute[arm]['mean_score']
        absolute[arm]['mean_point_change_from_25000'] = dict(
            estimate=score['estimate'] - 25000,
            ci95=[x - 25000 for x in score['ci95']])
    delta = intervals((values['v5'] - values['v4_B']).mean(0), boot['v5'] - boot['v4_B'])
    return dict(method='paired seed-cluster percentile bootstrap; four seats per block',
                independent_seed_clusters=len(seeds), resamples=repeats,
                bootstrap_seed=bootstrap_seed, absolute=absolute, v5_minus_v4_B=delta,
                primary_metric='mean_rank', score_interval='secondary, exploratory')


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--v5', type=Path, default=ROOT / 'tenhou_imitation_v5/best.pth')
    p.add_argument('--v4b', type=Path, default=ROOT / 'tenhou_imitation_v4_B/best.pth')
    p.add_argument('--opponent', type=Path, default=ROOT / 'defensive_results/best.pth')
    p.add_argument('--opponent-kind', choices=['defensive', 'full'], default='defensive',
                   help='full for v4-B/v5 FullPolicyAgent checkpoints; defensive for DefensiveAgent')
    p.add_argument('--seeds', type=int, default=64)
    p.add_argument('--seed-base', type=int, default=230000000)
    p.add_argument('--gap', type=int, default=104729)
    p.add_argument('--workers', type=int, default=2)
    p.add_argument('--threads', type=int, default=1)
    p.add_argument('--bootstrap', type=int, default=10000)
    p.add_argument('--bootstrap-seed', type=int, default=20261023)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--preflight-only', action='store_true', help='load snapshots and audit initial layouts; play no matches')
    a = p.parse_args(argv)
    if (a.seeds < 2 or a.gap < 1 or a.seed_base < 0 or a.workers < 1
            or a.threads < 1 or a.bootstrap < 1000 or a.bootstrap_seed < 0):
        p.error('Require seeds >=2, gap/workers/threads >=1, seed-base/bootstrap-seed >=0, bootstrap >=1000')
    if a.seed_base + (a.seeds - 1) * a.gap > 2**32 - 1:
        p.error('Seed range exceeds uint32')
    for path in (a.v5, a.v4b, a.opponent):
        if not path.is_file():
            p.error(f'Missing checkpoint: {path}')
    if a.out.exists():
        p.error('Output already exists; use a new directory to preserve earlier evidence')
    return a


def main(argv=None):
    a = parse_args(argv)
    started = time.monotonic()
    out = a.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    (out / 'checkpoints').mkdir()
    seeds = [a.seed_base + a.gap * i for i in range(a.seeds)]
    metadata = freeze_checkpoints(a.v4b, a.v5, a.opponent, a.opponent_kind, out / 'checkpoints')
    checkpoints = {name: m['path'] for name, m in metadata.items()}
    rules = ROOT / '本项目四人日本立直麻将规则规范_v1.md'
    code = source_hashes(ROOT, Path(__file__), rules)
    manifest = dict(created_utc=datetime.now(timezone.utc).isoformat(), training=False,
                    selection=False, engine=ENGINE_VERSION, rules=RULE_FLAGS,
                    checkpoints=metadata, code_sha256=code, seeds=seeds, seats=list(range(4)),
                    matches_per_arm=4 * len(seeds), primary_metric='mean_rank',
                    opponent_kind=a.opponent_kind,
                    opponent=f'three frozen {"FullPolicyAgent" if a.opponent_kind == "full" else "DefensiveAgent"} policies; identical checkpoint for both arms',
                    bootstrap_resamples=a.bootstrap, bootstrap_seed=a.bootstrap_seed,
                    workers=a.workers, threads=a.threads, preflight_only=a.preflight_only,
                    runtime=dict(python=sys.version, torch=str(torch.__version__), numpy=np.__version__),
                    limitation='Fixed neural opponent pool; does not establish general playing strength')
    write_json(out / 'manifest.json', manifest)
    initialize(checkpoints, a.threads, a.opponent_kind)
    layouts = []
    initial_by_seed = {}
    for seed in seeds:
        adapter = MatchAdapter(seed)
        first = next(e for e in adapter.env.mjai_log if e['type'] == 'start_kyoku')
        if list(first['scores']) != [25000] * 4:
            raise RuntimeError('Unexpected initial score; point-change baseline would be invalid')
        layouts.append((seed, [first]))
        initial_by_seed[seed] = round_layout(first)
    preflight = audit_round_reuse(layouts)
    write_json(out / 'initial_layout_audit.json', preflight)
    if preflight['cross_seed_reused_start_layouts']:
        raise RuntimeError('Initial layouts repeat across seeds; no matches started')
    print(f'Preflight passed: {len(seeds)} unique initial layouts; frozen CPU inference only.', flush=True)
    if a.preflight_only:
        print(f'No matches played. Snapshots and manifest: {out}', flush=True)
        return
    AGENTS.clear()
    jobs = [(arm, seed, seat, out / 'traces' / arm / f'seed{seed}_seat{seat}.json')
            for seed in seeds for seat in range(4) for arm in ARMS]
    print(f'{len(jobs)} new half-games; {4 * len(seeds)} per arm; three frozen neural opponents.', flush=True)
    with ProcessPoolExecutor(max_workers=a.workers, initializer=initialize,
                             initargs=(checkpoints, a.threads, a.opponent_kind)) as pool:
        futures = [pool.submit(play_one, job) for job in jobs]
        for done, future in enumerate(as_completed(futures), 1):
            arm, row = future.result()
            print(f'{done}/{len(jobs)} {arm} seed={row["seed"]} seat={row["seat"]} '
                  f'rank={row["rank"]} score={row["score"]} elapsed={time.monotonic()-started:.0f}s', flush=True)
    rows = {arm: [] for arm in ARMS}
    layouts = []
    for count, (arm, seed, seat, path) in enumerate(jobs, 1):
        record = json.loads(path.read_text(encoding='utf-8'))
        rows[arm].append(row_from_record(record, seed, seat))
        first = next(e for e in record['mjai_events'] if e['type'] == 'start_kyoku')
        if round_layout(first) != initial_by_seed[seed]:
            raise RuntimeError('Paired arms/seats did not start with the same layout')
        replay_match(path)
        layouts.append((seed, record['mjai_events']))
        if count % 16 == 0 or count == len(jobs):
            print(f'Exact replays verified: {count}/{len(jobs)}', flush=True)
    audit = audit_round_reuse(layouts)
    write_json(out / 'layout_audit.json', audit)
    summaries = {arm: aggregate(rows[arm]) for arm in ARMS}
    for report in summaries.values():
        report['mean_point_change_from_25000'] = report['mean_score'] - 25000
    write_json(out / 'descriptive_results.json', summaries)
    if audit['cross_seed_reused_start_layouts']:
        raise RuntimeError('Cross-seed start layouts repeat: descriptive results saved; confidence intervals withheld')
    for name, item in metadata.items():
        if sha(item['path']) != item['sha256']:
            raise RuntimeError(f'Frozen checkpoint modified: {name}; confidence intervals withheld')
    for path, expected in code.items():
        if sha(path) != expected:
            raise RuntimeError(f'Source changed during evaluation: {path}; confidence intervals withheld')
    stats = paired_statistics(rows, seeds, a.bootstrap, a.bootstrap_seed)
    result = dict(completed=True, manifest=manifest, reports=summaries, statistics=stats,
                  layout_audit=audit, exact_replays_verified=len(jobs), snapshots_unchanged=True,
                  elapsed_seconds=time.monotonic()-started)
    write_json(out / 'report.json', result)
    lines = ['Frozen v5 vs v4-B; seed-cluster bootstrap 95% CI',
             f'{len(seeds)} seed clusters; {4*len(seeds)} half-games per arm; cross-seed layout reuse = 0',
             manifest['opponent']]
    for arm in ARMS:
        for metric, item in stats['absolute'][arm].items():
            lo, hi = item['ci95']
            lines.append(f'{arm} {metric}: {item["estimate"]:.4f} [95% CI {lo:.4f}, {hi:.4f}]')
    for metric, item in stats['v5_minus_v4_B'].items():
        lo, hi = item['ci95']
        lines.append(f'v5 - v4_B {metric}: {item["estimate"]:+.4f} [95% CI {lo:+.4f}, {hi:+.4f}]')
    lines += ['Rank: negative difference favors v5. Score: positive difference favors v5.',
              'An interval crossing zero does not establish improvement.',
              'Fixed neural opponents only; no training or checkpoint selection.']
    (out / 'summary.txt').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print('\n'.join(lines), flush=True)
    print(f'Results: {out / "report.json"}', flush=True)


if __name__ == '__main__':
    main()
