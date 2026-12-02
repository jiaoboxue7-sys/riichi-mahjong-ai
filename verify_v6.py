"""Bounded v6 checks: configs, train-only census, regression, <=100 GPU updates.

Each command creates a new output directory. No formal training is dispatched.
"""
import argparse
import contextlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

import numpy as np
import torch

from tenhou_pipeline import ShardCache
from v4_statistics import sha256
from v6_common import (ARMS, SEEDS, OUTPUT_ROOT, corpus, run_config, write_json,
                       new_output, training_batches)
from v6_losses import optimizer_update
from v6_policy import V6Policy, forward_policy, parameter_counts, save_checkpoint, load_checkpoint, FORMAT


def configs(args):
    out=new_output(args.output)
    commands=[]
    sets,_=corpus(args.data)
    from v6_common import epoch_updates
    for arm,(w,l,h,recipe) in ARMS.items():
        for seed in SEEDS:
            config=run_config(arm,seed)
            config['updates_per_epoch']=[epoch_updates(sets['train'],seed,e) for e in range(1,41)]
            config['update_budget']=sum(config['updates_per_epoch'])
            write_json(out/f'{arm}_{seed}.json',config)
            commands.append(f'python train_v6.py --arm {arm} --seed {seed} --recipe {recipe} '
                            f'--width {w} --layers {l} --heads {h} --data tenhou_data_v2 --device cuda')
    (out/'formal_commands.ps1').write_text('\n'.join(commands)+'\n',encoding='utf-8')
    print('Prepared 12 configs/commands; no training started.',flush=True)


def census(args):
    out=new_output(args.output)
    sets,_=corpus(args.data)
    report={}
    cache=ShardCache(0)
    for split,records in sets.items():
        counts=dict(samples=0,windows=0,human_riichi=0,human_discard=0,human_other=0,response=0)
        for index,record in enumerate(records):
            data=cache.get(args.data,record)
            present=np.maximum.reduceat(data['actions'][:,:12],data['offsets'][:-1],axis=0)>0
            opportunity=present[:,0]&present[:,5]
            counts['samples']+=len(opportunity)
            counts['windows']+=int(opportunity.sum())
            for key,condition in [('human_riichi',data['kinds']==5),('human_discard',data['kinds']==0),
                                   ('human_other',~np.isin(data['kinds'],[0,5]))]:
                counts[key]+=int((opportunity&condition).sum())
            counts['response']+=int((present[:,7]&(present[:,1]|present[:,2])).sum())
            if (index+1)%100==0: print(f'{split}: {index+1}/{len(records)} shards verified',flush=True)
        report[split]=counts
    expected={'train':dict(samples=1174080,windows=38708,human_riichi=14761,human_discard=23205,human_other=742,response=239927),
              'validation':dict(samples=39716,windows=1304,human_riichi=467,human_discard=812,human_other=25,response=8268)}
    report['passed']=all(report[s]==v for s,v in expected.items())
    report['test_gold_read']=False
    write_json(out/'report.json',report)
    print(json.dumps(report,indent=2),flush=True)
    if not report['passed']: raise SystemExit('Census differs from frozen counts; inspect report')


def tests(args):
    out=new_output(args.output)
    # Existing suites explicitly pass dir=ROOT. Relocate only their temporary
    # writes; all dependencies, engines and assertions run unchanged.
    original=tempfile.TemporaryDirectory
    def redirected(*a,**kw):
        if kw.get('dir') is not None and Path(kw['dir']).resolve()==OUTPUT_ROOT.parent:
            kw['dir']=OUTPUT_ROOT/'tmp'
        return original(*a,**kw)
    names=['tests.test_full_policy','tests.test_tenhou_imitation','tests.test_context_sampling',
           'tests.test_v6_policy','tests.test_v6_evaluation','tests.test_v6_dropout']
    if args.suite=='context-and-v6': names=names[2:]
    elif args.suite=='v6': names=names[3:]
    suite=unittest.defaultTestLoader.loadTestsFromNames(names)
    import prepare_context_sampling
    with (out/'unittest.log').open('w',encoding='utf-8') as log:
        with patch('tempfile.TemporaryDirectory',side_effect=redirected), \
                patch.object(prepare_context_sampling,'ROOT',OUTPUT_ROOT/'tmp'):
            result=unittest.TextTestRunner(stream=log,verbosity=2).run(suite)
    report=dict(run=result.testsRun,failures=len(result.failures),errors=len(result.errors),
                skipped=result.skipped,passed=result.wasSuccessful(),
                suite=names,engine_match_included='tests.test_full_policy' in names,
                temporary_write_redirect='legacy temp dir + context prep ROOT -> v6_20261030/tmp; assertions/engines unchanged')
    write_json(out/'report.json',report)
    print(json.dumps(report,indent=2),flush=True)
    if not result.wasSuccessful(): raise SystemExit('Tests failed; inspect unittest.log')


def smoke(args):
    out=new_output(args.output)
    if not 1<=args.updates<=100: raise ValueError('Short test is bounded to 1..100 updates')
    if not torch.cuda.is_available(): raise RuntimeError('Eight-layer measurement requires CUDA')
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(2)
    torch.manual_seed(SEEDS[0])
    sets,weights=corpus(args.data)
    config=run_config('D',SEEDS[0],args.profile)
    model=V6Policy(block_dropout=config.get('block_dropout',0.),
                   riichi_head_dropout=config.get('riichi_head_dropout',0.)).cuda().train()
    optimizer=torch.optim.AdamW(model.parameters(),lr=3e-4,weight_decay=.01,betas=(.9,.999),eps=1e-8)
    weights=torch.tensor(weights,dtype=torch.float64,device='cuda')
    stream=training_batches(args.data,sets['train'],SEEDS[0],1,ShardCache(256*1024**2))
    warmup=min(5,args.updates-1)
    times,rows,rs,predicted=[],[],[],[]
    micro=128
    for i in range(args.updates):
        inputs,y,_=next(stream)
        while len(y)!=256: inputs,y,_=next(stream)
        inputs=tuple(x.cuda() for x in inputs); y=y.cuda()
        if i==0: probe=tuple(x[:8].clone() for x in inputs)
        torch.cuda.synchronize()
        if i==warmup: torch.cuda.reset_peak_memory_stats()
        start=time.perf_counter()
        stats=optimizer_update(model,optimizer,inputs,y,recipe='new',weights=weights,micro_size=micro)
        torch.cuda.synchronize()
        elapsed=time.perf_counter()-start
        micro=stats['micro_size']
        if i>=warmup: times.append(elapsed)
        rows.append(dict(update=i+1,seconds=elapsed,micro=micro,max_candidates=inputs[2].shape[1],
                         valid_candidates=int(inputs[3].sum()),grad_norm=stats['grad_norm_before_clip'],
                         numerators=stats['numerators'],counts=stats['counts']))
        rs.extend(stats['r']); predicted.extend(stats['predicted_riichi'])
        if (i+1)%10==0: print(f'8-layer short test {i+1}/{args.updates} updates',flush=True)
    allocated=torch.cuda.max_memory_allocated(); reserved=torch.cuda.max_memory_reserved()
    model.eval()
    with torch.inference_mode(): before=forward_policy(model,probe)
    save_checkpoint(model,out/'last.pth',epoch=0,updates=args.updates,training_complete=False,
                    stage='bounded_train_only_short_test',seed=SEEDS[0],config=config)
    loaded,_=load_checkpoint(out/'last.pth',expected_format=FORMAT)
    with torch.inference_mode(): after=forward_policy(loaded.cuda(),probe)
    exact=all(torch.equal(a,b) for a,b in zip(before,after))
    if not exact: raise RuntimeError('GPU checkpoint reload differs')
    report=dict(status='bounded_short_test_only_no_accuracy_claim',updates=args.updates,
        profile=args.profile,block_dropout=model.block_dropout,riichi_head_dropout=model.riichi_head_dropout,
        dataset_manifest_sha256=config['dataset_manifest_sha256'],weight_decay=.01,
        width=256,layers=8,heads=8,parameters=parameter_counts(model),effective_batch=256,
        micro_size=micro,accumulation_steps=256//micro,dtype='float32',loss_reduction_dtype='float64',
        warmup_updates=warmup,measured_updates=len(times),gpu_synchronized=True,
        timing_scope='GPU-ready input -> all micro forwards/backwards + finite gradient clip + AdamW step; excludes loading/transfer/evaluation/save',
        mean_update_ms=float(np.mean(times)*1000),median_update_ms=float(np.median(times)*1000),
        p95_update_ms=float(np.quantile(times,.95)*1000),peak_allocated_bytes=allocated,peak_reserved_bytes=reserved,
        candidate_max_range=[min(r['max_candidates'] for r in rows),max(r['max_candidates'] for r in rows)],
        valid_candidates_per_sample=float(sum(r['valid_candidates'] for r in rows)/(args.updates*256)),
        r_mean=float(np.mean(rs)) if rs else None,r_std=float(np.std(rs)) if rs else None,
        predicted_riichi={'numerator':sum(predicted),'denominator':len(predicted),
                          'value':sum(predicted)/len(predicted) if predicted else None},
        r_scope='all opportunity windows in short-test training inputs, including human kan/win without BCE',
        checkpoint_reload_exact=exact,checkpoint_sha256=sha256(out/'last.pth'),
        runtime={'torch':str(torch.__version__),'numpy':np.__version__,'gpu':torch.cuda.get_device_name(0)},
        rows=rows,training_split_only=True,hyperparameter_tuning=False)
    write_json(out/'report.json',report)
    print(json.dumps({k:v for k,v in report.items() if k!='rows'},indent=2),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('command',choices=['configs','census','tests','smoke'])
    p.add_argument('--data',type=Path,default=Path('tenhou_data_v2'))
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--updates',type=int,default=100)
    p.add_argument('--suite',choices=['all','context-and-v6','v6'],default='all')
    p.add_argument('--profile',choices=['original','dropout010'],default='original')
    args=p.parse_args()
    globals()[args.command](args)


if __name__=='__main__': main()
