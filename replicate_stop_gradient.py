"""Preregister and run three matched F1G0/F0G0 training replications."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys

from danger_calibration import sha
from train_ablation import write_json

ROOT = Path('stop_gradient_replication_results')
TRAIN_SEEDS = [20261028, 20261029, 20261030]
EVAL_SEEDS = [220000000 + 104729*i for i in range(32)]
GROUPS = ['F0G0', 'F1G0']
STYLES = ['speed', 'cautious', 'calling', 'frozen_neural']
SOURCES = ('stop_gradient_policy.py', 'train_stop_gradient.py', 'ablation_policy.py',
           'train_ablation.py', 'train_event_policy.py', 'event_policy.py',
           'env_adapter.py', 'defensive_policy.py', 'full_policy.py',
           'style_opponents.py', 'match_agents.py', 'play_match.py')


def register(root):
    if (root/'preregistration.json').exists():
        raise ValueError('Existing preregistration must not be overwritten')
    used = set()
    # Inspect filenames without reading enormous full-game traces.
    for p in Path('.').rglob('seed*_seat*.json'):
        m = re.match(r'seed(\d+)_seat', p.name)
        if m: used.add(int(m[1]))
    used_configs = []
    for pattern in ('config.json', 'preregistration.json', '*plan.json'):
        for p in Path('.').rglob(pattern):
            if '.test_deps' in p.parts: continue
            try: d = json.loads(p.read_text(encoding='utf-8'))
            except (ValueError, UnicodeError): continue
            def scan(x):
                if isinstance(x, dict):
                    for k, v in x.items():
                        if 'seed' in k.lower():
                            if isinstance(v, int): used.add(v)
                            elif isinstance(v, list): used.update(z for z in v if isinstance(z, int))
                        if isinstance(v, (dict, list)): scan(v)
                elif isinstance(x, list):
                    for v in x: scan(v)
            scan(d); used_configs.append(str(p))
    assert not (set(EVAL_SEEDS) & used), 'Evaluation seeds were already used/registered'
    assert not (set(TRAIN_SEEDS) & used), 'Training seeds already used/registered'
    assert min(b-a for a,b in zip(EVAL_SEEDS, EVAL_SEEDS[1:])) == 104729
    for seed in TRAIN_SEEDS:
        for group in GROUPS: (root/'runs'/str(seed)/group).mkdir(parents=True, exist_ok=True)
    (root/'logs').mkdir(parents=True, exist_ok=True)
    prereg = dict(created_utc=datetime.now(timezone.utc).isoformat(),
        training_seeds=TRAIN_SEEDS, evaluation_seeds=EVAL_SEEDS, groups=GROUPS,
        styles=STYLES, seats=list(range(4)), epochs=12, threads_per_training_worker=2,
        training='three processes, each trains its matched pair on the same exact minibatches',
        comparison='F1G0-F0G0, F1G0-defensive, F0G0-defensive',
        primary='F1G0-F0G0 mean rank against frozen_neural; two-sided paired crossed bootstrap 95% CI',
        secondary='combined four equally weighted styles and individual styles; all other metrics and baseline contrasts',
        metrics=['mean_rank','win_rate','deal_in_rate','mean_score','mean_point_change','last_rate'],
        estimator='equal training-seed average; each rate computed as total events / total rounds within training seed',
        confidence_intervals='10000 crossed resamples of three training seeds and 32 evaluation seeds, shared pairing and full seat/style clusters; baseline has no training randomness',
        checkpoint='last.pth after exactly 12 epochs, never selected on validation/test/games',
        freeze='defensive base and B danger provider frozen; G0 detached auxiliary danger target and separately clipped head; F1 raw frozen-provider risk input, F0 zeros',
        calibration=False, reinforcement_learning=False, change_default_model=False,
        test_fit_or_checkpoint_selection=False, evaluation_fit_or_selection=False,
        child_config_note='Unmodified legacy trainer config contains old evaluation_seeds/one-replicate metadata; not executed. This root preregistration is authoritative for evaluation and replication.',
        expected_games=dict(per_checkpoint=512, trained_checkpoints=6, trained_total=3072, fixed_defensive=512, unique_total=3584),
        unused_seed_audit=dict(seen_count=len(used), seen_seed_set_sha256=hashlib.sha256(json.dumps(sorted(used)).encode()).hexdigest(),
                               overlap=[], inspected_config_paths=sorted(set(used_configs)), minimum_evaluation_gap=104729),
        base_sha256=sha('defensive_results/best.pth'), provider_sha256=sha('ablation_results/B/last.pth'),
        dataset_sha256=sha('tenhou_data/events_v1/dataset_manifest.json'), code_sha256={n:sha(n) for n in SOURCES})
    write_json(root/'preregistration.json', prereg)
    print(json.dumps(prereg, ensure_ascii=False, indent=2), flush=True)


def validate(root):
    d = json.loads((root/'preregistration.json').read_text(encoding='utf-8'))
    for p, h in d['code_sha256'].items():
        if sha(p) != h: raise ValueError('Scientific source changed: '+p)
    assert sha('defensive_results/best.pth') == d['base_sha256']
    assert sha('ablation_results/B/last.pth') == d['provider_sha256']
    assert sha('tenhou_data/events_v1/dataset_manifest.json') == d['dataset_sha256']
    return d


def train_one(root, seed):
    out=root/'runs'/str(seed)
    if (out/'training_report.json').exists():
        report=json.loads((out/'training_report.json').read_text(encoding='utf-8'))
        assert report['completed'] and report['config']['seed']==seed
        return seed, 'already completed'
    if (out/'config.json').exists(): raise ValueError(f'Partial run {seed}; preserve it, no silent resume')
    cmd=[sys.executable,'train_stop_gradient.py','--output',str(out),'--seed',str(seed),
         '--epochs','12','--threads','2','--groups',*GROUPS]
    with (root/'logs'/f'train_{seed}.log').open('w',encoding='utf-8') as log:
        result=subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    if result.returncode: raise RuntimeError(f'Training failed: {seed}, inspect its log')
    return seed, 'completed'


def consolidate(root):
    prereg=validate(root);reports={};initial=[];batches=[]
    for seed in prereg['training_seeds']:
        out=root/'runs'/str(seed)
        r=json.loads((out/'training_report.json').read_text(encoding='utf-8'));c=r['config']
        assert r['completed'] and c['seed']==seed and c['epochs']==12 and c['groups']==GROUPS
        assert c['dataset_sha256']==prereg['dataset_sha256'] and c['code_sha256']=={k:prereg['code_sha256'][k] for k in c['code_sha256']}
        assert c['provider_checkpoint_sha256']==prereg['provider_sha256']
        assert len(set(c['initial_full_hashes'].values()))==1
        assert len({x['batch_digest'] for x in r['changes'].values()})==1
        assert len({x['steps'] for x in r['changes'].values()})==1
        for group in GROUPS:
            assert r['changes'][group]['base_unchanged'] and r['changes'][group]['provider_unchanged']
            assert r['changes'][group]['module_l2']['actor']>0
            assert r['changes'][group]['module_l2']['history']>0
        h=[json.loads((out/g/'history.json').read_text(encoding='utf-8')) for g in GROUPS]
        assert len(h[0])==len(h[1])==12
        assert [x['shared_batch_digest'] for x in h[0]]==[x['shared_batch_digest'] for x in h[1]]
        initial.append(next(iter(c['initial_full_hashes'].values())))
        batches.append(next(iter(r['changes'].values()))['batch_digest'])
        reports[str(seed)]=r
    assert len(set(initial))==len(initial) and len(set(batches))==len(batches)
    write_json(root/'training_report.json',dict(completed=True,preregistration_sha256=sha(root/'preregistration.json'),
        reports=reports,all_pairs_initialization_and_batches_matched=True,distinct_training_seeds_verified=True,
        base_and_provider_unchanged=True,default_checkpoint_unchanged=True))
    print('THREE MATCHED TRAINING PAIRS VERIFIED',flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('stage',choices=['register','train','consolidate'])
    p.add_argument('--directory',type=Path,default=ROOT);a=p.parse_args()
    if a.stage=='register':register(a.directory)
    elif a.stage=='consolidate':consolidate(a.directory)
    else:
        d=validate(a.directory)
        with ThreadPoolExecutor(max_workers=3) as pool:
            for f in as_completed([pool.submit(train_one,a.directory,s) for s in d['training_seeds']]):print(f.result(),flush=True)
        consolidate(a.directory)


if __name__=='__main__':main()
