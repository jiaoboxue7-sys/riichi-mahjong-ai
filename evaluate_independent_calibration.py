"""Correct consecutive-seed wall reuse without refitting either calibrator."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor,as_completed
import json
from pathlib import Path
import time

import torch

from danger_calibration import sha
from env_adapter import digest
from evaluate_ablation import STYLES,aggregate,trace_statistics
from evaluate_calibration import MODES,CODE,initialize,play_one,paired_delta
from play_match import replay_match
from train_ablation import write_json

# Wide spacing prevents the measured seed+hand-index streams from overlapping.
# Fixed before generating or inspecting any of these matches, not reward-selected.
INDEPENDENT_SEEDS=[120000000+104729*i for i in range(8)]


def round_layout(event):
    return digest(dict(hands=sorted([sorted(h) for h in event['tehais']]),dora=event['dora_marker']))


def audit_round_reuse(records):
    layouts=defaultdict(set); examples=defaultdict(list)
    for seed,events in records:
        for i,e in enumerate(x for x in events if x['type']=='start_kyoku'):
            key=round_layout(e);layouts[key].add(seed)
            if len(examples[key])<8:examples[key].append(dict(seed=seed,hand_index=i))
    reused={k:sorted(v) for k,v in layouts.items() if len(v)>1}
    return dict(distinct_start_layouts=len(layouts),cross_seed_reused_start_layouts=len(reused),
                duplicates=[dict(layout_sha256=k,seeds=v,examples=examples[k]) for k,v in reused.items()])


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--workers',type=int,default=4)
    args=parser.parse_args();root=Path('calibration_results');torch.set_num_threads(2)
    original=json.loads((root/'preregistration.json').read_text(encoding='utf-8'))
    offline=json.loads((root/'offline_report.json').read_text(encoding='utf-8'))
    previous=json.loads((root/'match_report.json').read_text(encoding='utf-8'))
    audit={}
    for cohort in ('development','fresh'):
        rows=[]
        for item in previous['trace_audit']:
            if item['cohort']==cohort and item['mode']=='raw' and item['style']=='frozen_neural':
                rows.append((item['seed'],json.loads(Path(item['path']).read_text(encoding='utf-8'))['mjai_events']))
        audit[cohort]=audit_round_reuse(rows)
    amendment_path=root/'independent_preregistration.json'
    if not amendment_path.exists():
        amendment=dict(created_unix=time.time(),reason='Consecutive starting seeds reuse subsequent round initial layouts; withdraw their independence claims and inferential CIs',
            prior_groups='development and fresh are correlated diagnostic cohorts, not independent confirmation',
            prior_confidence_intervals='nominal only; not valid independent-seed confidence statements',
            overlap_audit=audit,independent_seeds=INDEPENDENT_SEEDS,selection='fixed arithmetic progression; spacing 104729; no outcome selection',
            checkpoint=original['checkpoint'],checkpoint_sha256=original['checkpoint_sha256'],
            calibrator_sha256=offline['calibrator_sha256'],calibrators_refitted=False,
            original_fit_preregistration_sha256=sha(root/'preregistration.json'),
            modes=list(MODES),styles=STYLES,seats=list(range(4)),matches_per_mode=128,
            primary='frozen_neural deal-in rate and mean rank; other metrics exploratory; no multiplicity correction',
            require_zero_cross_seed_reused_initial_layouts=True,
            reinforcement_learning=False)
        write_json(amendment_path,amendment)
        write_json(root/'seed_independence_correction.json',dict(completed=True,old_claim_withdrawn=True,
            groups_affected=['development','fresh'],audit=audit,amendment=str(amendment_path),
            caution='Do not interpret previous consecutive-seed bootstrap intervals as independent-cluster confidence intervals'))
    amendment=json.loads(amendment_path.read_text(encoding='utf-8'))
    assert amendment['independent_seeds']==INDEPENDENT_SEEDS
    assert sha(original['checkpoint'])==amendment['checkpoint_sha256']
    assert all(sha(root/(m+'.json'))==v for m,v in amendment['calibrator_sha256'].items())
    jobs=[];paths=[];signatures={};started=time.time();cached=0
    for mode in MODES:
        signature=dict(previous['signatures']['fresh/'+mode],cohort='independent',seeds=INDEPENDENT_SEEDS,
            amendment_sha256=sha(amendment_path),independent_generator_sha256=sha('evaluate_independent_calibration.py'))
        signatures[mode]=signature
        sigpath=root/'match_traces'/'independent'/mode/'signature.json'
        if sigpath.exists():assert json.loads(sigpath.read_text(encoding='utf-8'))==signature
        write_json(sigpath,signature)
        for style in STYLES:
            for seed in INDEPENDENT_SEEDS:
                for seat in range(4):
                    path=root/'match_traces'/'independent'/mode/style/f'seed{seed}_seat{seat}.json'
                    paths.append((mode,style,seed,seat,path))
                    if path.exists():
                        record=json.loads(path.read_text(encoding='utf-8'))
                        assert record.get('completed') and record['calibration_signature']==signature
                        cached+=1
                    else:jobs.append(('independent',mode,style,seed,seat,str(path),signature))
    print(f'INDEPENDENT GENERATING {len(jobs)}; cached={cached}',flush=True)
    with ProcessPoolExecutor(max_workers=args.workers,initializer=initialize,initargs=(original['checkpoint'],str(root))) as pool:
        futures=[pool.submit(play_one,j) for j in jobs]
        for done,f in enumerate(as_completed(futures),1):
            latest=f.result()
            if done%8==0:print(f'INDEPENDENT {done}/{len(jobs)} games complete; latest={latest}',flush=True)
    report=dict(completed=False,signatures=signatures,groups={},comparisons={},trace_audit=[],
        bootstrap='paired eight spaced seed blocks; 5000 resamples; exploratory intervals',
        amendment_sha256=sha(amendment_path),calibrator_sha256=amendment['calibrator_sha256'])
    rows={};layouts=[]
    for n,(mode,style,seed,seat,path) in enumerate(paths,1):
        record=json.loads(path.read_text(encoding='utf-8'));replay_match(path)
        rows.setdefault((mode,style),[]).append(dict(style=style,**trace_statistics(record,seat)))
        layouts.append((seed,record['mjai_events']))
        report['trace_audit'].append(dict(mode=mode,style=style,seed=seed,seat=seat,path=str(path),sha256=sha(path)))
        if n%32==0:print(f'INDEPENDENT REPLAY {n}/{len(paths)}',flush=True)
    layout_audit=audit_round_reuse(layouts)
    if layout_audit['cross_seed_reused_start_layouts']:
        raise AssertionError('Spaced seed layout reuse detected; do not label these independent')
    for mode in MODES:
        report['groups'][mode]=dict(styles={s:aggregate(rows[mode,s]) for s in STYLES},
            combined=aggregate([r for s in STYLES for r in rows[mode,s]]))
    for style in [*STYLES,'combined']:
        values={m:g['combined'] if style=='combined' else g['styles'][style] for m,g in report['groups'].items()}
        report['comparisons'][style]={m+'-raw':{k:paired_delta(values[m],values['raw'],k) for k in
            ('mean_rank','mean_score','win_rate','deal_in_rate','last_rate')} for m in MODES[1:]}
    report.update(completed=True,exact_replays_verified=len(paths),start_layout_audit=layout_audit,
        newly_generated=len(jobs),cached=cached,elapsed_seconds=time.time()-started)
    write_json(root/'independent_match_report.json',report)
    print('INDEPENDENT ALL GAMES AND REPLAYS COMPLETE',flush=True)


if __name__=='__main__':main()
