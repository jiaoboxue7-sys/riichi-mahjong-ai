"""Evaluate old/new imitation policies against three frozen defensive agents.

No training or checkpoint selection. Each seed is one paired four-seat block.
Completed matches are resumable only under an identical experiment manifest.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from defensive_policy import DefensiveAgent
from env_adapter import ENGINE_VERSION, RULE_FLAGS
from evaluate_independent_calibration import audit_round_reuse
from full_policy import FullPolicyAgent
from play_match import replay_match, run_match
from tenhou_diag.scripts.head_to_head import seed_bootstrap_diff

CHECKPOINTS = {
    'old_192': ROOT / 'tenhou_imitation_results/best.pth',
    'new_2000': ROOT / 'tenhou_imitation_v2/best.pth',
    'opponent': ROOT / 'defensive_results/best.pth',
}
AGENTS = {}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    """Replace reports atomically; interrupted writes never appear complete."""
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding='utf-8')
    temporary.replace(path)


def initialize(threads):
    torch.set_num_threads(threads)
    AGENTS.update({name: FullPolicyAgent(checkpoint=CHECKPOINTS[name])
                   for name in ('old_192', 'new_2000')})
    AGENTS['opponent'] = DefensiveAgent(checkpoint=CHECKPOINTS['opponent'])
    for agent in AGENTS.values():
        agent.model.requires_grad_(False)


def play_one(job):
    arm, seed, seat, path = job
    # Agents have no recurrent match state; choose() reads only the player view.
    agents = {p: AGENTS[arm] if p == seat else AGENTS['opponent'] for p in range(4)}
    started = time.monotonic()
    run_match(seed, agents, output=path)
    return arm, seed, seat, time.monotonic() - started


def row_from_record(record, seed, seat):
    if record.get('seed') != seed or not record.get('completed'):
        raise ValueError('Wrong seed or incomplete match record')
    result = record['result']
    if not result.get('completed') or result['rounds'] <= 0:
        raise ValueError('Missing complete nonempty match result')
    return dict(seed=seed, seat=seat, rounds=result['rounds'],
                wins=result['wins'][seat], deal_ins=result['deal_in_rounds'][seat],
                rank=result['ranks'][seat], score=result['scores'][seat])


def aggregate(rows):
    if not rows or len({(r['seed'], r['seat']) for r in rows}) != len(rows):
        raise ValueError('Expected nonempty, unique seed/seat rows')
    rounds = sum(r['rounds'] for r in rows)
    if rounds <= 0:
        raise ValueError('Round count must be positive')
    return dict(matches=len(rows), rounds=rounds, wins=sum(r['wins'] for r in rows),
                win_rate=sum(r['wins'] for r in rows) / rounds,
                deal_in_rate=sum(r['deal_ins'] for r in rows) / rounds,
                mean_rank=float(np.mean([r['rank'] for r in rows])),
                mean_score=float(np.mean([r['score'] for r in rows])),
                first_rate=float(np.mean([r['rank'] == 1 for r in rows])),
                last_rate=float(np.mean([r['rank'] == 4 for r in rows])),
                matches_detail=rows)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seeds', type=int, default=32)
    parser.add_argument('--seed-base', type=int, default=64000000)
    parser.add_argument('--gap', type=int, default=104729)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--threads', type=int, default=1)
    parser.add_argument('--out', type=Path, default=ROOT / 'tenhou_diag/frozen_neural')
    args = parser.parse_args(argv)
    if args.seeds < 2 or args.seed_base < 0 or args.gap < 1:
        parser.error('Require seeds >= 2, seed-base >= 0, gap >= 1')
    if args.workers < 1 or args.threads < 1:
        parser.error('workers and threads must be positive')
    return args


def main(argv=None):
    args = parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    seeds = [args.seed_base + args.gap * i for i in range(args.seeds)]
    files = ['defensive_policy.py', 'full_policy.py', 'env_adapter.py',
             'play_match.py', 'evaluate_independent_calibration.py',
             'tenhou_diag/scripts/head_to_head.py', 'tenhou_diag/scripts/frozen_neural_eval.py']
    manifest = dict(engine=ENGINE_VERSION, rules=RULE_FLAGS, seeds=seeds,
                    seats=list(range(4)), arms=['old_192', 'new_2000'],
                    opponent='three frozen DefensiveAgent instances (shared stateless model)',
                    checkpoints={k: dict(path=str(p), sha256=sha(p)) for k, p in CHECKPOINTS.items()},
                    code_sha256={p: sha(ROOT / p) for p in files},
                    training=False, selection=False, primary_metric='mean_rank',
                    bootstrap='paired seed blocks, equal seed weighting, 10000 resamples; secondary intervals exploratory')
    manifest_path = args.out / 'manifest.json'
    if manifest_path.exists():
        if json.loads(manifest_path.read_text(encoding='utf-8')) != manifest:
            raise ValueError('Manifest mismatch: use a new output directory')
    else:
        if any(args.out.iterdir()):
            raise ValueError('Refuse to adopt a nonempty directory without a manifest')
        write_json(manifest_path, manifest)
    jobs = []
    paths = []
    for seed in seeds:
        for arm in manifest['arms']:
            for seat in range(4):
                path = args.out / 'traces' / arm / f'seed{seed}_seat{seat}.json'
                paths.append((arm, seed, seat, path))
                if path.exists():
                    row_from_record(json.loads(path.read_text(encoding='utf-8')), seed, seat)
                else:
                    jobs.append((arm, seed, seat, path))
    print(f'Frozen evaluation: {len(jobs)} new matches; {len(paths)-len(jobs)} cached', flush=True)
    started = time.monotonic()
    with ProcessPoolExecutor(max_workers=args.workers, initializer=initialize,
                             initargs=(args.threads,)) as pool:
        futures = [pool.submit(play_one, j) for j in jobs]
        for done, future in enumerate(as_completed(futures), 1):
            arm, seed, seat, seconds = future.result()
            if done % 4 == 0 or done == len(jobs):
                print(f'{done}/{len(jobs)} complete; {arm} seed={seed} seat={seat}; '
                      f'last={seconds:.1f}s elapsed={time.monotonic()-started:.0f}s', flush=True)
    reports = {arm: [] for arm in manifest['arms']}
    layouts = []
    for count, (arm, seed, seat, path) in enumerate(paths, 1):
        record = json.loads(path.read_text(encoding='utf-8'))
        replay_match(path)
        reports[arm].append(row_from_record(record, seed, seat))
        layouts.append((seed, record['mjai_events']))
        if count % 32 == 0:
            print(f'Replayed exactly: {count}/{len(paths)}', flush=True)
    audit = audit_round_reuse(layouts)
    if audit['cross_seed_reused_start_layouts']:
        write_json(args.out / 'failed_layout_audit.json', audit)
        raise RuntimeError('Cross-seed layouts repeat; independent-seed intervals withheld')
    for name, metadata in manifest['checkpoints'].items():
        if sha(metadata['path']) != metadata['sha256']:
            raise RuntimeError(f'Checkpoint changed during evaluation: {name}')
    reports = {arm: aggregate(rows) for arm, rows in reports.items()}
    rng = np.random.default_rng(20261021)
    paired = {metric + '_new_minus_old': seed_bootstrap_diff(
        reports['new_2000'], reports['old_192'], metric, rng)
        for metric in ('rank', 'win_rate', 'deal_in_rate', 'score')}
    result = dict(completed=True, manifest=manifest, reports=reports,
                  paired_new_minus_old=paired, start_layout_audit=audit,
                  exact_replays_verified=len(paths), checkpoints_unchanged=True,
                  elapsed_seconds=time.monotonic()-started)
    write_json(args.out / 'report.json', result)
    for arm, report in reports.items():
        print(arm, {k: v for k, v in report.items() if k != 'matches_detail'}, flush=True)
    print(json.dumps(paired, indent=2), flush=True)


if __name__ == '__main__':
    main()
