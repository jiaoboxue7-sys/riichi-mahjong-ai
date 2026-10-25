"""Post-training value comparison against train-only score/round rank tables."""
import json
from pathlib import Path
import numpy as np


def current_ranks(data):
    scores=data['global_state'][:,:4].astype(float)
    pid=np.rint(data['public_context'][:,2].astype(float)*3).astype(int)
    rank=np.zeros(len(pid),dtype=int)
    for relative in (1,2,3):
        other=(pid+relative)%4
        rank+=(scores[:,relative]>scores[:,0])|((scores[:,relative]==scores[:,0])&(other<pid))
    round_index=np.clip(np.rint(data['public_context'][:,0].astype(float)*12).astype(int),0,11)
    return rank,round_index


def quality(y,p):
    return dict(samples=len(y),accuracy=float(np.mean(p.argmax(-1)==y)),
        nll=float(-np.log(p[np.arange(len(y)),y]).mean()),
        brier=float(np.mean(np.sum((p-np.eye(4)[y])**2,axis=1))))


def main():
    root=Path('tenhou_data/events_v1');manifest=json.loads((root/'dataset_manifest.json').read_text())
    overall=np.ones((4,4));byround=np.ones((12,4,4))
    for r in manifest['games']:
        if r['split']!='train':continue
        with np.load(root/'shards'/(r['id']+'.npz')) as d:
            current,round_index=current_ranks(d)
            np.add.at(overall,(current,d['rank']),1)
            np.add.at(byround,(round_index,current,d['rank']),1)
    overall/=overall.sum(-1,keepdims=True)
    byround/=byround.sum(-1,keepdims=True)
    y=[];simple=[];contextual=[]
    for r in manifest['games']:
        if r['split']!='test':continue
        with np.load(root/'shards'/(r['id']+'.npz')) as d:
            current,round_index=current_ranks(d)
            y.append(d['rank']);simple.append(overall[current]);contextual.append(byround[round_index,current])
    target=np.concatenate(y)
    report=dict(fit_split='train only; Laplace smoothing 1',
        current_rank_table=quality(target,np.concatenate(simple)),
        round_and_current_rank_table=quality(target,np.concatenate(contextual)))
    trained=json.loads(Path('event_results/training_report.json').read_text())
    report['event_rank_head']=trained['test']['rank']
    Path('event_results/value_baselines.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
