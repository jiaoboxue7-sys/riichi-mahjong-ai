"""Preregister frozen-only confirmation and five-seed G1 matched replication."""
import argparse
from concurrent.futures import ThreadPoolExecutor,as_completed
from datetime import datetime,timezone
import json
from pathlib import Path
import re
import subprocess
import sys

import torch

from ablation_policy import tensor_hash
from danger_calibration import sha
from replicate_stop_gradient import SOURCES
from stop_gradient_policy import matched_models
from train_ablation import write_json

ROOT=Path('strategy_followup_results')
BRANCH=Path('experiments/g1_gradient_branch')
OLD=Path('stop_gradient_replication_results')
OLD_SEEDS=[20261028,20261029,20261030]
TRAIN_SEEDS=OLD_SEEDS+[20261101,20261102]
CELLS=['F0G0','F1G0','F1G1']
FROZEN_SEEDS=[420000000+104729*i for i in range(128)]
G1_SEEDS=[520000000+104729*i for i in range(32)]
COHORTS=['frozen_confirmation','g1_replication']


def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))


def model_record(seed,group):
    reused=seed in OLD_SEEDS and group in ('F0G0','F1G0')
    run=(OLD if reused else ROOT)/'runs'/str(seed)
    return dict(training_seed=seed,group=group,checkpoint=str(run/group/'last.pth'),
        initial_checkpoint=str(run/group/'initial.pth'),training_report=str(run/'training_report.json'),
        history=str(run/group/'history.json'),reused_training=reused,
        preregistered_checkpoint_sha256=sha(run/group/'last.pth') if reused else None)


def register():
    if (ROOT/'preregistration.json').exists():raise ValueError('Preserve existing registration')
    torch.set_num_threads(2)
    seen=set()
    for p in Path('.').rglob('seed*_seat*.json'):
        match=re.match(r'seed(\d+)_seat',p.name)
        if match:seen.add(int(match[1]))
    for p in Path('.').rglob('*preregistration.json'):
        d=read(p)
        for key in ('evaluation_seeds','independent_seeds','fresh_seeds','seeds'):
            seen.update(s for s in d.get(key,[]) if isinstance(s,int))
    assert not(set(FROZEN_SEEDS+G1_SEEDS)&seen)
    assert not(set(FROZEN_SEEDS)&set(G1_SEEDS))
    old=read(OLD/'training_report.json');assert old['completed']
    assert all(sha(p)==h for p,h in old['reports'][str(OLD_SEEDS[0])]['config']['code_sha256'].items())
    hashes={}
    for seed in TRAIN_SEEDS:
        hashes[str(seed)]=tensor_hash(matched_models(seed)['F0G0'].state_dict())
        if seed in OLD_SEEDS:
            assert set(old['reports'][str(seed)]['config']['initial_full_hashes'].values())=={hashes[str(seed)]}
    for seed in TRAIN_SEEDS:
        for group in CELLS:(ROOT/'runs'/str(seed)/group).mkdir(parents=True,exist_ok=True)
    (ROOT/'logs').mkdir(parents=True,exist_ok=True)
    commit=subprocess.check_output(['git','-C',str(BRANCH),'rev-parse','HEAD'],text=True).strip()
    assert subprocess.check_output(['git','-C',str(BRANCH),'branch','--show-current'],text=True).strip()=='feature/g1-shared-risk-gradient'
    p=dict(created_utc=datetime.now(timezone.utc).isoformat(),training_seeds=TRAIN_SEEDS,groups=CELLS,epochs=12,
        root_g0_unchanged=True,training_distribution='unchanged 128 human-log training games, 32 validation, 32 test; no training against four opponent styles',
        optimizer='same AdamW lr .0005, decay .01, batch128, separate clipping max1, fixed12 epochs',
        branch_repository=str(BRANCH),branch='feature/g1-shared-risk-gradient',branch_commit=commit,
        code_sha256={p:sha(p) for p in (*SOURCES,str(BRANCH/'stop_gradient_policy.py'),str(BRANCH/'run_training.py'))},
        base_sha256=sha('defensive_results/best.pth'),provider_sha256=sha('ablation_results/B/last.pth'),
        dataset_sha256=sha('tenhou_data/events_v1/dataset_manifest.json'),expected_initial_parameter_hashes=hashes,
        legacy_child_config_note='Root trainer source snapshot names the G0 module path. branch_import_context.json pins the actual imported isolated policy; child legacy evaluation seeds/one-replicate text are unused.',
        calibration=False,reinforcement_learning=False,change_default_model=False,
        test_fit_or_selection=False,regression_fit_or_selection=False,checkpoint='fixed epoch12 last.pth only',
        stop_rule='fixed budgets; no outcome-dependent extra seeds, no optional significance stopping',
        inferential_limits=['CI crossing zero is inconclusive, not proof of noise or equivalence',
            'CI excluding zero must have favorable sign to support improvement',
            'G1 outcome alone does not identify natural incompatibility or prove gradient conflict as mechanism',
            'three cells do not estimate full F-by-G interaction; no F0G1 replication',
            'fixed trained models/opponent policies; no general Mahjong-strength claim'],
        unused_evaluation_seed_audit=dict(previous_saved_or_registered_seeds=sorted(seen),overlap=[],
            minimum_new_spacing=104729,minimum_distance_from_prior=min(abs(a-b) for a in FROZEN_SEEDS+G1_SEEDS for b in seen)),
        total_formal_records=11776)
    write_json(ROOT/'preregistration.json',p)
    for cohort,seeds,ts,groups,styles in [
        ('frozen_confirmation',FROZEN_SEEDS,OLD_SEEDS,['F0G0','F1G0'],['frozen_neural']),
        ('g1_replication',G1_SEEDS,TRAIN_SEEDS,CELLS,['speed','cautious','calling','frozen_neural'])]:
        d=dict(parent_preregistration_sha256=sha(ROOT/'preregistration.json'),cohort=cohort,
            training_seeds=ts,groups=groups,evaluation_seeds=seeds,styles=styles,seats=list(range(4)),
            models={f'{s}_{g}':model_record(s,g) for s in ts for g in groups},include_defensive=True,
            bootstrap_repeats=20000,bootstrap_seed=20261103,
            bootstrap='paired crossed training/evaluation seed blocks; training-seed macro-average; baseline sampled only along evaluation axis',
            primary=([dict(scope='frozen_neural',a='F1G0',b='F0G0',metric='mean_rank',confidence=.95)] if cohort=='frozen_confirmation' else
                [dict(scope='cautious',a='F1G1',b='F1G0',metric='mean_rank',confidence=.975),
                 dict(scope='combined',a='F1G1',b='F0G0',metric='mean_rank',confidence=.975)]),
            multiplicity=('one primary contrast,95%CI' if cohort=='frozen_confirmation' else 'two co-primary contrasts; Bonferroni simultaneous family coverage at least95%, each97.5%CI; all other contrasts exploratory'),
            expected_games=(len(ts)*len(groups)+1)*len(seeds)*4*len(styles),
            previous_results_scope='prior32-seed G0 results are development; only these new seeds define confirmation; old cohort not pooled for primary inference')
        write_json(ROOT/cohort/'preregistration.json',d)
    print('PREREGISTERED 128 FROZEN SEEDS, FIVE MATCHED TRAINING SEEDS, 32 NEW G1 SEEDS; 11776 RECORDS',flush=True)


def validate(root=ROOT):
    p=read(root/'preregistration.json')
    for source,h in p['code_sha256'].items():
        if sha(source)!=h:raise ValueError('Source changed: '+source)
    assert sha('defensive_results/best.pth')==p['base_sha256']
    assert sha('ablation_results/B/last.pth')==p['provider_sha256']
    assert sha('tenhou_data/events_v1/dataset_manifest.json')==p['dataset_sha256']
    if p.get('branch_repository'):
        assert subprocess.check_output(['git','-C',p['branch_repository'],'rev-parse','HEAD'],text=True).strip()==p['branch_commit']
    return p


def train_one(seed):
    out=ROOT/'runs'/str(seed);groups=['F1G1'] if seed in OLD_SEEDS else CELLS
    if (out/'training_report.json').exists():assert read(out/'training_report.json')['completed'];return seed
    if (out/'config.json').exists():raise ValueError('Partial run, no silent resume: '+str(seed))
    cmd=[sys.executable,str(BRANCH/'run_training.py'),'--output',str(out),'--seed',str(seed),
         '--epochs','12','--threads','2','--groups',*groups]
    with (ROOT/'logs'/f'train_{seed}.log').open('w',encoding='utf-8') as log:
        result=subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    if result.returncode:raise RuntimeError(f'Training failed {seed}; inspect log')
    return seed


def consolidate():
    p=validate();reports={}
    for seed in TRAIN_SEEDS:
        histories=[];digests=[];steps=[]
        for group in CELLS:
            spec=model_record(seed,group);r=read(spec['training_report']);c=r['config'];ch=r['changes'][group]
            assert r['completed'] and c['seed']==seed and c['epochs']==12
            assert c['initial_full_hashes'][group]==p['expected_initial_parameter_hashes'][str(seed)]
            assert c['dataset_sha256']==p['dataset_sha256'] and c['provider_checkpoint_sha256']==p['provider_sha256']
            assert ch['base_unchanged'] and ch['provider_unchanged']
            assert all(ch['module_l2'][m]>0 for m in ('history','state','danger','actor'))
            if not spec['reused_training']:
                context=read(ROOT/'runs'/str(seed)/'branch_import_context.json')
                assert context['git_commit']==p['branch_commit']
                assert context['actual_policy_sha256']==p['code_sha256'][str(BRANCH/'stop_gradient_policy.py')]
            histories.append([(e['steps'],e['shared_batch_digest']) for e in read(spec['history'])])
            digests.append(ch['batch_digest']);steps.append(ch['steps'])
            reports[f'{seed}_{group}']=dict(**spec,checkpoint_sha256=sha(spec['checkpoint']),changes=ch,config=c)
        assert len(set(digests))==len(set(steps))==1 and all(h==histories[0] for h in histories)
        assert len(histories[0])==12
    write_json(ROOT/'training_report.json',dict(completed=True,models=reports,training_seeds=TRAIN_SEEDS,
        all_three_cells_matched_per_seed=True,base_and_provider_frozen=True,branch_commit=p['branch_commit']))
    print('ALL FIVE THREE-CELL MATCHED TRAINING SEEDS VERIFIED',flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('stage',choices=['register','train','consolidate'])
    a=p.parse_args()
    if a.stage=='register':register()
    elif a.stage=='consolidate':consolidate()
    else:
        p=validate()
        with ThreadPoolExecutor(max_workers=5) as pool:
            for f in as_completed([pool.submit(train_one,s) for s in TRAIN_SEEDS]):print('TRAIN COMPLETE',f.result(),flush=True)
        consolidate()


if __name__=='__main__':main()
