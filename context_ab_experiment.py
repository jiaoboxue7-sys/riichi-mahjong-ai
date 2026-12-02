"""Frozen three-seed context-sampling protocol; each execution stage is explicit.

prepare/check never train or play. train/evaluate require separate human calls.
Uses existing validated trainer and match engine without modifying their sources.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
import inspect
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch

import evaluate_frozen_pair as pair
from context_index_reader import ContextIndexPlan
from env_adapter import ENGINE_VERSION, RULE_FLAGS, MatchAdapter
from evaluate_independent_calibration import audit_round_reuse, round_layout
from frozen_pair_provenance import source_hashes
import prepare_context_sampling as prep

ROOT = Path(__file__).resolve().parent
TRAIN_SEEDS = [20261025, 20261026, 20261027]
POOLS = ('defensive', 'v4_opponents')
TRAINING = dict(lr=3e-5, optimizer='AdamW', betas=[0.9, 0.999], eps=1e-8,
    weight_decay=.01, gradient_clip_norm=1., schedule='constant', warmup_frac=0.,
    epochs=2, updates=9408, width=128, layers=4, heads=4, batch_size=256,
    device='cuda', precision='float32; no AMP', deterministic=1, threads=4, cache_mib=512,
    selection='fixed final update; validation diagnostic only; no early stopping')


def model_name(arm, seed):
    prep.require(arm in ('A', 'B') and seed in TRAIN_SEEDS, 'Unregistered arm or training seed')
    return f'{arm}_seed{seed}'


def write_protocol(directory, protocol):
    prep.write_json(directory/'protocol.json', protocol)
    (directory/'protocol.sha256').write_text(prep.sha(directory/'protocol.json')+'\n', encoding='ascii')


def load_protocol(directory):
    directory = Path(directory).resolve()
    path = directory/'protocol.json'
    prep.require(prep.sha(path) == (directory/'protocol.sha256').read_text(encoding='ascii').strip(), 'Protocol hash changed')
    p = prep.read_json(path)
    prep.require(p.get('schema') == 'context-ab-experiment-v1' and p['training'] == TRAINING
                 and p['training_seeds'] == TRAIN_SEEDS, 'Unsupported/modified training contract')
    for source, digest in p['source_sha256'].items():
        prep.require(prep.sha(source) == digest, f'Frozen source changed: {source}')
    for item in p['frozen_inputs'].values():
        prep.require(prep.sha(item['path']) == item['sha256'], 'Frozen input checkpoint changed')
    for source, digest in p['input_sha256'].items():
        prep.require(prep.sha(source) == digest, f'Protocol input changed: {source}')
    prep.require(str(torch.__version__) == p['runtime']['torch'] and np.__version__ == p['runtime']['numpy']
                 and ENGINE_VERSION == p['runtime']['engine'] and RULE_FLAGS == p['rules'], 'Runtime/rules differ')
    return directory, p


def prepare(args):
    reader = ContextIndexPlan(args.labels, args.plan)
    verification = prep.read_json(args.verification)
    prep.require(all(verification.get(k) for k in ('completed', 'passed', 'full_tensor_coverage'))
                 and verification['optimizer_steps'] == 0, 'Full read-only verification did not pass')
    prep.require(verification['plan_sha256'] == reader.protocol_hash
                 and verification['labels_manifest_sha256'] == reader.labels_hash, 'Verification refers to another plan')
    for source, digest in verification['source_files_sha256'].items():
        prep.require(prep.sha(source) == digest, f'Verified reader source changed: {source}')
    prep.require(reader.common_updates == TRAINING['updates'] and reader.protocol['seeds'] == TRAIN_SEEDS
                 and reader.protocol['epochs'] == 2 and reader.protocol['batch_size'] == 256, 'Sampling contract differs')
    prep.require(torch.cuda.is_available(), 'Frozen protocol requires CUDA; no training has been started')
    defaults = inspect.signature(torch.optim.AdamW).parameters
    prep.require(list(defaults['betas'].default) == TRAINING['betas'] and defaults['eps'].default == TRAINING['eps'],
                 'Installed AdamW defaults differ')
    seed_values = [410000000+104729*i for i in range(128)]
    known = sorted(set(ROOT.glob('v5_vs_v4B*/manifest.json')) | set(ROOT.glob('v5_v4B_cross_*/*/manifest.json')))
    exclusion = []
    for file in known:
        previous = prep.read_json(file)
        prep.require(not set(seed_values).intersection(previous.get('seeds', [])), 'Evaluation seeds overlap an earlier named comparison')
        exclusion.append(dict(path=str(file), sha256=prep.sha(file)))
    opponent_sources = {}
    for pool in POOLS:
        file = ROOT/'v5_v4B_cross_20261025_030348_680'/pool/'manifest.json'
        item = prep.read_json(file)['checkpoints']['opponent']
        prep.require(prep.sha(item['path']) == item['sha256'], 'Prior frozen opponent checkpoint changed')
        opponent_sources[pool] = Path(item['path'])
    initial = Path(reader.protocol['initial_checkpoint'])
    prep.require(prep.sha(initial) == reader.protocol['initial_checkpoint_sha256'], 'v5 initialization changed')
    saved = torch.load(initial, map_location='cpu', weights_only=True)
    prep.require((saved['width'], saved['num_layers'], saved['num_heads']) == (128, 4, 4), 'Unexpected frozen v5 architecture')
    out = prep.new_output(args.out)
    (out/'inputs').mkdir()
    frozen = {'v5_frozen': pair.snapshot(initial, out/'inputs/v5.pth')}
    frozen.update({pool: pair.snapshot(path, out/'inputs'/f'{pool}.pth') for pool, path in opponent_sources.items()})
    inputs = {str(reader.protocol_path): reader.protocol_hash,
              str(reader.labels/'manifest.json'): reader.labels_hash,
              str(reader.data/'dataset_manifest.json'): reader.protocol['source_manifest_sha256'],
              str(args.verification.resolve()): prep.sha(args.verification)}
    for row in reader.rows.values():
        inputs[str(reader.root/row['index_file'])] = row['index_sha256']
    order = [dict(arm=arm, seed=seed, name=model_name(arm, seed)) for i, seed in enumerate(TRAIN_SEEDS)
             for arm in (('A', 'B') if i % 2 == 0 else ('B', 'A'))]
    p = dict(schema='context-ab-experiment-v1', created_utc=datetime.now(timezone.utc).isoformat(),
        training_started=False, matches_started=False, data=str(reader.data), labels=str(reader.labels),
        plan=str(reader.root), training=TRAINING, training_seeds=TRAIN_SEEDS, execution_order=order,
        class_weights=reader.protocol['class_weights'], frozen_inputs=frozen,
        input_sha256=inputs,
        source_sha256=source_hashes(ROOT, Path(__file__), ROOT/'本项目四人日本立直麻将规则规范_v1.md'),
        rules=RULE_FLAGS, runtime=dict(torch=str(torch.__version__), numpy=np.__version__, engine=ENGINE_VERSION,
                                      cuda_device=torch.cuda.get_device_name(0)),
        evaluation=dict(seeds=seed_values, seats=[0, 1, 2, 3], pools=list(POOLS), workers=2, threads=1,
            models=['v5_frozen']+[r['name'] for r in order], expected_matches=7168,
            primary='mean_rank B minus A, equal weights over three training seeds, both fixed pools and four seats',
            primary_improvement_criterion='upper bound of the combined B-A mean-rank 95% interval is below zero; secondary analyses exploratory',
            secondary=['mean_score', 'each opponent pool', 'pool interaction', 'A/v5 and B/v5'],
            bootstrap='crossed resampling of paired training-seed and evaluation-seed blocks; both pools and four seats retained',
            bootstrap_repeats=10000, bootstrap_seed=20261029,
            baseline_policy='one frozen v5 run per pool/seed/seat; never count replicated controls as independent games',
            exact_replay_required=True, require_zero_cross_seed_layout_reuse=True,
            selection='no checkpoint, seed, opponent or evaluation-result selection; all three pairs reported',
            gold_test='not opened; no offline test/gold used for tuning',
            limitation='Only three training seeds and two fixed opponent pools; confidence intervals do not establish general strength'),
        excluded_prior_evaluations=exclusion)
    write_protocol(out, p)
    text = ['# A/B 情境采样微调固定协议', '',
        '准备阶段没有训练、没有模型对局。train / evaluate / summarize 必须分别手动执行。',
        '', '- 初始化：相同冻结 v5；A 原分布，B 使用已冻结的情境重采样索引。',
        '- 三个训练种子：20261025、20261026、20261027；每个种子独立从 v5 初始化两组。',
        '- 恒定学习率 3e-5；AdamW，betas=(0.9,0.999)，eps=1e-8，weight_decay=0.01。',
        '- 梯度裁剪 1.0；FP32、无 AMP；不搜索学习率、不早停；每组固定 9408 步。',
        '- 训练器的 best.pth 在索引模式下是固定末步权重，不按验证损失选取。',
        '- 128 个新评估种子、四座位、两类冻结对手；六个候选加原始 v5，共 7168 场半庄。',
        '- 主比较：两类对手等权平均的 B-A 平均顺位；负值有利于 B。',
        '- 10000 次训练种子/评估种子双轴配对 bootstrap；分对手、打点与原 v5 比较均为次要分析。',
        '- 保存全部种子结果，不从三组中挑最好的一组；不使用旧测试集或 gold 选模。',
        '', '完整路径、哈希、硬件环境和评估种子见 protocol.json。']
    (out/'PROTOCOL.md').write_text('\n'.join(text)+'\n', encoding='utf-8')
    print('Prepared only; no training or matches:', out, flush=True)
    return out, p


def training_command(directory, p, entry):
    t = p['training']
    result = [sys.executable, str(ROOT/'train_tenhou_imitation.py'), '--data', p['data'],
        '--output', str(directory/'training'/entry['name']), '--initialize-from', p['frozen_inputs']['v5_frozen']['path'],
        '--pipeline', 'indexed', '--index-labels', p['labels'], '--index-plan', p['plan'], '--index-arm', entry['arm'],
        '--seed', str(entry['seed'])]
    for flag, key in (('epochs', 'epochs'), ('lr', 'lr'), ('width', 'width'), ('layers', 'layers'), ('heads', 'heads'),
                      ('device', 'device'), ('schedule', 'schedule'), ('warmup-frac', 'warmup_frac'),
                      ('deterministic', 'deterministic'), ('threads', 'threads'), ('cache-mib', 'cache_mib')):
        result += ['--'+flag, str(t[key])]
    return result


def validate_training(directory, p, entry):
    folder = directory/'training'/entry['name']
    r = prep.read_json(folder/'report.json')
    config = r['config']
    expected = dict(lr=3e-5, epochs=2, width=128, layers=4, heads=4, device='cuda', schedule='constant',
        warmup_frac=0., deterministic=1, threads=4, cache_mib=512, pipeline='indexed',
        index_arm=entry['arm'], seed=entry['seed'], update_budget=9408, evaluate_test=False,
        class_weights=p['class_weights'], checkpoint_selection='fixed final update; validation is diagnostic; no early stopping')
    for key, value in expected.items():
        prep.require(config.get(key) == value, f'{entry["name"]}: training setting differs: {key}')
    for key, value in (('data', p['data']), ('index_labels', p['labels']), ('index_plan', p['plan']),
                       ('initialize_from', p['frozen_inputs']['v5_frozen']['path'])):
        prep.require(Path(config[key]).resolve() == Path(value).resolve(), f'Training source differs: {key}')
    prep.require(config['index_protocol_sha256'] == p['input_sha256'][str(Path(p['plan'])/'protocol.json')], 'Training index protocol differs')
    prep.require(r['epochs_completed'] == 2 and r['best_epoch'] == 2
                 and math.isfinite(r['qkv_change_l2']) and r['qkv_change_l2'] > 0, 'Incomplete or unchanged training result')
    checkpoint = folder/'best.pth'
    saved = torch.load(checkpoint, map_location='cpu', weights_only=True)
    prep.require(saved.get('stage') == 'fixed_update_context_sampling' and saved.get('updates') == 9408
                 and saved.get('critic_trained') is False, 'Checkpoint is not the fixed final update')
    prep.require(all(torch.isfinite(v).all().item() for v in saved['state_dict'].values()), 'Nonfinite final checkpoint')
    return checkpoint


def freeze_models(directory, p):
    file = directory/'models.json'
    if file.exists():
        result = prep.read_json(file)
        prep.require(set(result) == set(p['evaluation']['models'])
                     and result['v5_frozen'] == p['frozen_inputs']['v5_frozen'], 'Frozen model identities differ')
        for item in result.values():
            prep.require(prep.sha(item['path']) == item['sha256'], 'Frozen candidate changed')
        return result
    # Validate all six before writing any frozen candidate snapshot.
    checkpoints = {e['name']: validate_training(directory, p, e) for e in p['execution_order']}
    (directory/'models').mkdir(exist_ok=True)
    result = dict(v5_frozen=p['frozen_inputs']['v5_frozen'])
    for name, source in checkpoints.items():
        target = directory/'models'/f'{name}.pth'
        if target.exists():
            prep.require(prep.sha(target) == prep.sha(source), 'Partial snapshot differs; preserve directory and investigate')
            result[name] = dict(source=str(source), path=str(target), sha256=prep.sha(target))
        else:
            result[name] = pair.snapshot(source, target)
    prep.write_json(file, result)
    return result


def train(directory, dry_run=False):
    directory, p = load_protocol(directory)
    if not dry_run:
        prep.require(torch.cuda.is_available() and torch.cuda.get_device_name(0) == p['runtime']['cuda_device'],
                     'CUDA device differs from the frozen training environment')
    for entry in p['execution_order']:
        command = training_command(directory, p, entry)
        print(subprocess.list2cmdline(command), flush=True)
        if dry_run:
            continue
        folder = directory/'training'/entry['name']
        if folder.exists():
            validate_training(directory, p, entry)
            print('Verified completed run; skipping:', entry['name'], flush=True)
            continue
        load_protocol(directory)
        env = dict(os.environ, CUBLAS_WORKSPACE_CONFIG=':4096:8', PYTHONHASHSEED='0',
                   OMP_NUM_THREADS='4', MKL_NUM_THREADS='4')
        subprocess.run(command, cwd=ROOT, env=env, check=True)
        validate_training(directory, p, entry)
    if not dry_run:
        load_protocol(directory)
        freeze_models(directory, p)
        print('All six runs finished and frozen. Evaluation must be started separately.', flush=True)


def initialize_evaluation(checkpoints, threads, kind):
    pair.ARMS = tuple(k for k in checkpoints if k != 'opponent')
    pair.initialize(checkpoints, threads, kind)


def evaluate(directory):
    directory, p = load_protocol(directory)
    torch.set_num_threads(2)
    models = freeze_models(directory, p)
    protocol_hash = prep.sha(directory/'protocol.json')
    seeds, seats = p['evaluation']['seeds'], p['evaluation']['seats']
    initial = {}
    # Initial-layout checks only; no policy actions occur in this preflight.
    for seed in seeds:
        event = next(e for e in MatchAdapter(seed).env.mjai_log if e['type'] == 'start_kyoku')
        initial[seed] = round_layout(event)
    prep.require(len(set(initial.values())) == len(seeds), 'Initial layouts repeat across evaluation seeds')
    os.environ['PYTHONHASHSEED'] = '0'
    for pool in POOLS:
        out = directory/'evaluation'/pool
        out.mkdir(parents=True, exist_ok=True)
        checkpoints = {name: item['path'] for name, item in models.items()}
        checkpoints['opponent'] = p['frozen_inputs'][pool]['path']
        manifest = dict(protocol_sha256=protocol_hash, models=models, opponent=p['frozen_inputs'][pool],
                        seeds=seeds, seats=seats, pool=pool, training=False)
        manifest_file = out/'manifest.json'
        if manifest_file.exists():
            prep.require(prep.read_json(manifest_file) == manifest, 'Evaluation resume manifest differs')
        else:
            prep.require(not any(out.iterdir()), 'Cannot adopt evaluation files without a manifest')
            prep.write_json(manifest_file, manifest)
        jobs = [(name, seed, seat, out/'traces'/name/f'seed{seed}_seat{seat}.json')
                for seed in seeds for seat in seats for name in models]
        pending = []
        for job in jobs:
            if job[3].exists():
                pair.row_from_record(prep.read_json(job[3]), job[1], job[2])
            else:
                pending.append(job)
        print(f'{pool}: {len(pending)} new / {len(jobs)-len(pending)} cached half-games', flush=True)
        if pending:
            with ProcessPoolExecutor(max_workers=2, initializer=initialize_evaluation,
                    initargs=(checkpoints, 1, 'defensive' if pool == 'defensive' else 'full')) as executor:
                futures = [executor.submit(pair.play_one, job) for job in pending]
                try:
                    for done, future in enumerate(as_completed(futures), 1):
                        name, row = future.result()
                        if done % 8 == 0 or done == len(pending):
                            print(f'{pool}: {done}/{len(pending)}; {name}; seed={row["seed"]}', flush=True)
                except BaseException:
                    for future in futures: future.cancel()
                    raise
        rows = {name: [] for name in models}
        for number, (name, seed, seat, path) in enumerate(jobs, 1):
            record = prep.read_json(path)
            first = next(e for e in record['mjai_events'] if e['type'] == 'start_kyoku')
            prep.require(round_layout(first) == initial[seed], 'Paired initial layout differs')
            pair.replay_match(path)
            rows[name].append(pair.row_from_record(record, seed, seat))
            if number % 128 == 0: print(f'{pool}: exact replay {number}/{len(jobs)}', flush=True)
        # Generator keeps only one trace in memory at a time.
        audit = audit_round_reuse((seed, prep.read_json(path)['mjai_events']) for _, seed, _, path in jobs)
        prep.write_json(out/'layout_audit.json', audit)
        prep.require(audit['cross_seed_reused_start_layouts'] == 0, 'Cross-seed layouts repeat; no confidence intervals allowed')
        load_protocol(directory)
        for item in models.values(): prep.require(prep.sha(item['path']) == item['sha256'], 'Evaluation model changed')
        prep.write_json(out/'report.json', dict(completed=True, manifest=manifest, rows=rows,
                         exact_replays_verified=len(jobs), layout_audit=audit))
    combined_audit = audit_round_reuse((seed, prep.read_json(directory/'evaluation'/pool/'traces'/name/f'seed{seed}_seat{seat}.json')['mjai_events'])
                                     for pool in POOLS for name in models for seed in seeds for seat in seats)
    prep.write_json(directory/'evaluation/layout_audit.json', combined_audit)
    prep.require(combined_audit['cross_seed_reused_start_layouts'] == 0, 'Cross-pool cross-seed layouts repeat')
    print('Evaluation completed. Run summarize separately.', flush=True)


def crossed_intervals(values, repeats=10000, seed=20261029):
    """values[T,E,P,M]; resample paired T and E independently, retain P fixed."""
    values = np.asarray(values, dtype=float)
    prep.require(values.ndim == 4 and values.shape[-2:] == (2, 2) and min(values.shape[:2]) >= 2 and np.isfinite(values).all()
                 and repeats >= 1000, 'Invalid crossed bootstrap input')
    t, e, _, _ = values.shape
    rng = np.random.default_rng(seed)
    tw = rng.multinomial(t, np.full(t, 1/t), size=repeats)/t
    ew = rng.multinomial(e, np.full(e, 1/e), size=repeats)/e
    samples = np.einsum('bt,tepm,be->bpm', tw, values, ew, optimize=True)
    def result(point, boot):
        return {name: dict(estimate=float(point[i]), ci95=np.quantile(boot[:, i], [.025, .975]).tolist())
                for i, name in enumerate(('mean_rank', 'mean_score'))}
    return dict(combined=result(values.mean((0, 1, 2)), samples.mean(1)),
                by_pool={pool: result(values[:, :, j].mean((0, 1)), samples[:, j]) for j, pool in enumerate(POOLS)},
                interaction_v4_minus_defensive=result((values[:, :, 1]-values[:, :, 0]).mean((0, 1)), samples[:, 1]-samples[:, 0]),
                per_training_seed=[{name: float(x.mean((0, 1))[i]) for i, name in enumerate(('mean_rank', 'mean_score'))}
                                   for x in values])


def aligned_matrix(rows_by_pool, name, seeds):
    expected = {(s, seat) for s in seeds for seat in range(4)}
    tables = {}
    for pool in POOLS:
        rows = rows_by_pool[pool][name]
        table = {(r['seed'], r['seat']): r for r in rows}
        prep.require(len(rows) == len(table) == len(expected) and set(table) == expected, 'Incomplete/duplicate model seed/seat rows')
        tables[pool] = table
    result = []
    for seed in seeds:
        pools = []
        for pool in POOLS:
            table = tables[pool]
            block = [table[seed, seat] for seat in range(4)]
            prep.require(all(r['rank'] in (1, 2, 3, 4) and r['rounds'] > 0 and np.isfinite(r['score']) for r in block), 'Invalid match row')
            pools.append([np.mean([r['rank'] for r in block]), np.mean([r['score'] for r in block])])
        result.append(pools)
    return np.asarray(result)


def summarize(directory):
    directory, p = load_protocol(directory)
    models = freeze_models(directory, p)
    rows = {}
    count = 0
    audit = prep.read_json(directory/'evaluation/layout_audit.json')
    prep.require(audit['cross_seed_reused_start_layouts'] == 0, 'Combined layout audit failed')
    for pool in POOLS:
        r = prep.read_json(directory/'evaluation'/pool/'report.json')
        prep.require(r['completed'] and r['manifest']['protocol_sha256'] == prep.sha(directory/'protocol.json')
                     and r['manifest']['models'] == models and r['manifest']['pool'] == pool
                     and r['manifest']['opponent'] == p['frozen_inputs'][pool]
                     and r['manifest']['seeds'] == p['evaluation']['seeds'] and r['manifest']['seats'] == [0, 1, 2, 3]
                     and r['layout_audit']['cross_seed_reused_start_layouts'] == 0, 'Evaluation audit is incomplete/stale')
        rows[pool] = r['rows']; count += r['exact_replays_verified']
    prep.require(count == p['evaluation']['expected_matches'], 'Wrong number of independently played matches')
    seeds = p['evaluation']['seeds']
    a = np.stack([aligned_matrix(rows, model_name('A', s), seeds) for s in TRAIN_SEEDS])
    b = np.stack([aligned_matrix(rows, model_name('B', s), seeds) for s in TRAIN_SEEDS])
    baseline = aligned_matrix(rows, 'v5_frozen', seeds)
    statistics = {label: crossed_intervals(v, p['evaluation']['bootstrap_repeats'], p['evaluation']['bootstrap_seed'])
                  for label, v in (('B_minus_A', b-a), ('A_minus_v5', a-baseline[None]), ('B_minus_v5', b-baseline[None]))}
    result = dict(completed=True, training=False, protocol_sha256=prep.sha(directory/'protocol.json'),
                  unique_matches=count, baseline_unique_matches=2*len(seeds)*4,
                  training_seed_count=3, evaluation_seed_count=len(seeds), statistics=statistics,
                  absolute_mean_rank=dict(A=float(a[..., 0].mean()), B=float(b[..., 0].mean()), v5=float(baseline[..., 0].mean())),
                  limitation=p['evaluation']['limitation'])
    prep.write_json(directory/'comparison.json', result)
    primary = statistics['B_minus_A']['combined']['mean_rank']
    lines = ['# 三训练种子 A/B 对照结果', '', f'实际独立生成半庄：{count}；冻结 v5 基线只计 {result["baseline_unique_matches"]} 场。',
             f'主比较 B-A 平均顺位差：{primary["estimate"]:+.4f}；95% CI {primary["ci95"]}。负值有利于 B。',
             '区间为训练种子和评估种子双轴配对 bootstrap；只有三个训练种子，结论限于当前两类固定对手。', '',
             '| 训练种子 | B-A 平均顺位差 |', '|---|---:|']
    lines += [f'| {seed} | {float((b-a)[i, ..., 0].mean()):+.4f} |' for i, seed in enumerate(TRAIN_SEEDS)]
    lines += ['', '所有训练种子均保留；未按评估结果挑选模型。分对手、分数和冻结 v5 对照见 comparison.json。']
    (directory/'COMPARISON.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    print('\n'.join(lines), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    q = commands.add_parser('prepare', help='freeze protocol only; no training or games')
    q.add_argument('--labels', type=Path, default=ROOT/'context_sampling_v2_20261025_040300_572/labels')
    q.add_argument('--plan', type=Path, default=ROOT/'context_sampling_v2_20261025_040300_572/plan')
    q.add_argument('--verification', type=Path, default=ROOT/'context_reader_verify_20261028_014655_988/report.json')
    q.add_argument('--out', type=Path, required=True)
    for name in ('check', 'train', 'evaluate', 'summarize'):
        q = commands.add_parser(name)
        q.add_argument('--directory', type=Path, required=True)
        if name == 'train': q.add_argument('--dry-run', action='store_true', help='print six commands only; no subprocess execution')
    args = parser.parse_args()
    torch.set_num_threads(4)
    if args.command == 'prepare': prepare(args)
    elif args.command == 'check':
        directory, p = load_protocol(args.directory)
        reader = ContextIndexPlan(p['labels'], p['plan'], p['data'])
        prep.require(reader.common_updates == 9408, 'Update budget changed')
        print('Protocol/input/source/runtime hashes verified; no training or games.', flush=True)
    elif args.command == 'train': train(args.directory, args.dry_run)
    elif args.command == 'evaluate': evaluate(args.directory)
    else: summarize(args.directory)


if __name__ == '__main__':
    main()
