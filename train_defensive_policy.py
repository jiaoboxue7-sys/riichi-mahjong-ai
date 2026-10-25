"""Fine tune human BC plus documented general defense/afterstate ranking priors."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from defensive_policy import DefensivePolicy, DefensiveAgent, INDEX, save_defensive, ranking_pairs, ranking_loss
from full_policy import FullPolicyAgent, KINDS
from train_tenhou_imitation import batches, score, permute_suits


def augment(inputs,permutation):
    changed=list(permute_suits(inputs,permutation))
    order=torch.tensor([s*9+n for s in permutation for n in range(9)]+list(range(27,34)))
    changed[2][:,:,85:119]=inputs[2][:,:,85:119][:,:,order]
    return tuple(changed)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,default=Path('defensive_results'))
    p.add_argument('--epochs',type=int,default=16)
    args=p.parse_args()
    if (args.output/'best.pth').exists():
        p.error('Existing checkpoint will not be overwritten')
    args.output.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    seed=20261021
    torch.manual_seed(seed)
    rng=np.random.default_rng(seed)
    root=Path('tenhou_data/defensive_v1')
    manifest=json.loads((root/'dataset_manifest.json').read_text())
    sets={s:[r for r in manifest['games'] if r['split']==s] for s in ('train','validation','test')}
    for split,records in sets.items():
        expected=manifest['summary'][split]
        if len(records)!=expected['games'] or sum(r['samples'] for r in records)!=expected['samples']:
            raise ValueError('Enhanced dataset is incomplete; finish the entire builder first')
    for record in manifest['games']:
        if hashlib.sha256((root/'shards'/(record['id']+'.npz')).read_bytes()).hexdigest()!=record['shard_sha256']:
            raise ValueError('Shard hash mismatch')
    counts=Counter()
    for r in sets['train']:
        counts.update(r['label_counts'])
    maximum=max(counts.values())
    weights=torch.tensor([min(5.,(maximum/max(1,counts[k]))**.5) for k in KINDS])
    baseline=Path('tenhou_imitation_results/best.pth')
    model=DefensivePolicy(FullPolicyAgent(checkpoint=baseline).model)
    config=dict(seed=seed,epochs=args.epochs,learning_rate=.0001,assessment_learning_rate=.0005,
        defense_weight=.75,shape_weight=.35,checkpoint_selection='lowest validation human weighted NLL',
        initialization=str(baseline),baseline_sha256=hashlib.sha256(baseline.read_bytes()).hexdigest(),
        dataset_manifest_sha256=hashlib.sha256((root/'dataset_manifest.json').read_bytes()).hexdigest(),
        regression_fixtures_used_for_training=False,review_seed_excluded_from_selection=True,
        objective='human weighted cross entropy + .75 defense pair ranking + .35 afterstate pair ranking',
        feature_schema=manifest['schema'],critic_trained=False,
        batch_size=256,threads=2,suit_augmentation=True,
        class_weights=dict(zip(KINDS,weights.tolist())),
        code_sha256={n:hashlib.sha256(Path(n).read_bytes()).hexdigest() for n in
            ('train_defensive_policy.py','defensive_policy.py','full_policy.py','env_adapter.py')},
        runtime=dict(torch=str(torch.__version__),numpy=np.__version__,cuda=torch.cuda.is_available()),
        validation_and_test_never_used_for_gradients=True)
    (args.output/'config.json').write_text(json.dumps(config,indent=2),encoding='utf-8')
    save_defensive(model,args.output/'initial.pth',**config)
    initial=score(model,root,sets['validation'],weights)
    print('initial_validation',json.dumps(initial),flush=True)
    optimizer=torch.optim.AdamW([
        {'params':model.core.parameters(),'lr':config['learning_rate']},
        {'params':model.assessment.parameters(),'lr':config['assessment_learning_rate']}],weight_decay=.01)
    best=float('inf'); history=[]; start=time.time()
    before=model.core.block.attention.qkv.weight.detach().clone()
    for epoch in range(args.epochs):
        model.train(); totals=np.zeros(4); defense_count=shape_count=0
        for inputs,labels,kinds in batches(root,sets['train'],rng):
            inputs=augment(inputs,rng.permutation(3).tolist())
            logits,_=model(*inputs)
            weights_batch=weights[kinds]
            ce=(F.cross_entropy(logits,labels,reduction='none')*weights_batch).sum()/weights_batch.sum()
            defense,shape=ranking_pairs(inputs[2],inputs[3])
            dl,sl=ranking_loss(logits,defense),ranking_loss(logits,shape)
            loss=ce+.75*dl+.35*sl
            optimizer.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            optimizer.step()
            totals+=np.asarray([float(x.detach()) for x in (loss,ce,dl,sl)])
            defense_count+=int(defense.sum()); shape_count+=int(shape.sum())
        validation=score(model,root,sets['validation'],weights)
        row=dict(epoch=epoch+1,loss_sums=totals.tolist(),defense_pairs=defense_count,
                 shape_pairs=shape_count,validation=validation)
        history.append(row)
        if validation['weighted_nll']<best:
            best=validation['weighted_nll']
            save_defensive(model,args.output/'best.pth',epoch=epoch+1,**config)
        (args.output/'history.json').write_text(json.dumps(history,indent=2),encoding='utf-8')
        print(f'epoch={epoch+1} human_val_nll={validation["weighted_nll"]:.4f} accuracy={validation["action_accuracy"]:.4f} defense_pairs={defense_count} shape_pairs={shape_count}',flush=True)
    save_defensive(model,args.output/'last.pth',epoch=args.epochs,**config)
    chosen=DefensiveAgent(checkpoint=args.output/'best.pth').model
    delta=chosen.core.block.attention.qkv.weight.detach()-before
    report=dict(config=config,initial_validation=initial,best_epoch=torch.load(args.output/'best.pth',weights_only=True)['epoch'],
        enhanced_test=score(chosen,root,sets['test'],weights),elapsed_seconds=time.time()-start,
        qkv_changes={name:float(t.norm()) for name,t in zip(('Q','K','V'),delta.chunk(3,dim=0))})
    (args.output/'training_report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print('complete',json.dumps(report),flush=True)


if __name__=='__main__':
    main()
