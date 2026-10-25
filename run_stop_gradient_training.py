"""Run four matched cells in parallel CPU processes without reducing the budget."""
import argparse
from concurrent.futures import ThreadPoolExecutor,as_completed
import json
from pathlib import Path
import subprocess
import sys
import time

import torch

from ablation_policy import tensor_hash
from danger_calibration import sha
from stop_gradient_policy import SPECS,PROVIDER,matched_models
from train_ablation import write_json
from train_stop_gradient import SEEDS


def train_one(group,root,seed,epochs,threads):
    folder=root/'runs'/group;folder.mkdir(parents=True,exist_ok=True)
    with (folder/'training.log').open('w',encoding='utf-8') as log:
        command=[sys.executable,'train_stop_gradient.py','--output',str(folder),'--seed',str(seed),
                 '--epochs',str(epochs),'--threads',str(threads),'--groups',group]
        result=subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,
            creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    if result.returncode:raise RuntimeError('Training failed: '+group+'; see '+str(folder/'training.log'))
    return group


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,default=Path('stop_gradient_results'))
    p.add_argument('--seed',type=int,default=20261027);p.add_argument('--epochs',type=int,default=12)
    p.add_argument('--threads',type=int,default=2)
    args=p.parse_args();root=args.output
    if args.epochs<1 or args.threads<1:p.error('Positive budgets required')
    if (root/'preregistration.json').exists():p.error('Fresh directory required; registered experiments are preserved')
    root.mkdir(parents=True,exist_ok=True);torch.set_num_threads(2)
    models=matched_models(args.seed)
    initial={g:tensor_hash(m.state_dict()) for g,m in models.items()}
    assert len(set(initial.values()))==1
    prereg=dict(created_unix=time.time(),training_seed=args.seed,training_replicates=1,epochs=args.epochs,
        groups=SPECS,initial_full_hashes=initial,frozen_base=True,
        risk_input_source='frozen B raw sigmoid; all actor risk paths stop-gradient',
        provider_checkpoint=PROVIDER,provider_sha256=sha(PROVIDER),
        head_training='all cells supervised; G0 head-only, G1 shared+head',
        separate_policy_and_head_clipping=True,payment_and_rank_off_in_all_cells=True,
        same_batches_and_augmentation=True,final_epoch_primary=True,
        data_manifest_sha256=sha('tenhou_data/events_v1/dataset_manifest.json'),
        split_protocol='128 train / 32 validation / 32 test; no test fitting or checkpoint selection',
        evaluation_seeds=SEEDS,evaluation_scope='reused corrected spaced development seeds, not untouched confirmation',
        seats=list(range(4)),opponents=['speed','cautious','calling','frozen_neural'],games_per_group=128,
        references=['frozen B raw: reuse 128 registered calibration traces','default defensive: 128 newly generated'],
        primary='frozen_neural mean rank; four prespecified simple effects and factorial interaction',
        uncertainty='paired seed-cluster 5000 bootstrap; one training seed only; exploratory no multiplicity correction',
        calibration=False,reinforcement_learning=False,workers=4,threads_per_worker=args.threads,
        code_sha256={n:sha(n) for n in ('run_stop_gradient_training.py','train_stop_gradient.py','stop_gradient_policy.py')})
    write_json(root/'preregistration.json',prereg);del models
    started=time.perf_counter()
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures=[pool.submit(train_one,g,root,args.seed,args.epochs,args.threads) for g in SPECS]
        for f in as_completed(futures):print('CELL TRAINING COMPLETE',f.result(),flush=True)
    children={g:json.loads((root/'runs'/g/'training_report.json').read_text(encoding='utf-8')) for g in SPECS}
    first=next(iter(children.values()));base=first['config']
    for g,report in children.items():
        assert report['completed'] and report['config']['groups']==[g]
        for key in ('seed','epochs','dataset_sha256','split_ids','class_weights','base_parameter_hash','provider_parameter_hash','code_sha256'):
            assert report['config'][key]==base[key],key
        assert report['changes'][g]['base_unchanged'] and report['changes'][g]['provider_unchanged']
        folder=root/g;folder.mkdir(exist_ok=True)
        for name in ('initial.pth','last.pth','best_validation_bc.pth','history.json'):
            source=root/'runs'/g/g/name;target=folder/name
            if target.exists():raise ValueError('Refusing to overwrite consolidated artifacts')
            target.write_bytes(source.read_bytes())
    changes={g:r['changes'][g] for g,r in children.items()}
    assert len(set(r['batch_digest'] for r in changes.values()))==1
    assert len(set(r['steps'] for r in changes.values()))==1
    config=dict(base,groups=list(SPECS),initial_full_hashes=initial,
                parameters={g:r['config']['parameters'][g] for g,r in children.items()},
                runtime=dict(base['runtime'],parallel_workers=4),preregistration_sha256=sha(root/'preregistration.json'))
    write_json(root/'config.json',config)
    probes=[v for g in SPECS for v in json.loads((root/'runs'/g/'gradient_diagnostics.json').read_text(encoding='utf-8'))]
    write_json(root/'gradient_diagnostics.json',probes)
    write_json(root/'training_report.json',dict(completed=True,config=config,test={g:r['test'][g] for g,r in children.items()},
        changes=changes,dataset_summary=first['dataset_summary'],elapsed_seconds=time.perf_counter()-started,
        worker_elapsed_seconds={g:r['elapsed_seconds'] for g,r in children.items()}))
    print('ALL FOUR MATCHED TRAININGS COMPLETE',flush=True)


if __name__=='__main__':main()
