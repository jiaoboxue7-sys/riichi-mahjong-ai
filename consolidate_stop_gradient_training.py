"""Verify and consolidate complete cell runs, including a safely relaunched cell."""
import argparse
import json
from pathlib import Path

from danger_calibration import sha
from stop_gradient_policy import SPECS
from train_ablation import write_json


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory',type=Path,default=Path('stop_gradient_results'))
    args=parser.parse_args();root=args.directory
    prereg=json.loads((root/'preregistration.json').read_text(encoding='utf-8'))
    for source,digest in prereg['code_sha256'].items():assert sha(source)==digest
    children={g:json.loads((root/'runs'/g/'training_report.json').read_text(encoding='utf-8')) for g in SPECS}
    base=next(iter(children.values()))['config']
    changes={g:r['changes'][g] for g,r in children.items()}
    assert len(set(v['batch_digest'] for v in changes.values()))==1
    assert len(set(v['steps'] for v in changes.values()))==1
    for g,report in children.items():
        assert report['completed'] and report['config']['groups']==[g]
        for key in ('seed','epochs','dataset_sha256','split_ids','class_weights','base_parameter_hash','provider_parameter_hash','code_sha256'):
            assert report['config'][key]==base[key],key
        for source,digest in report['config']['code_sha256'].items():assert sha(source)==digest
        assert report['changes'][g]['base_unchanged'] and report['changes'][g]['provider_unchanged']
        assert report['config']['initial_full_hashes'][g]==prereg['initial_full_hashes'][g]
        assert report['config']['seed']==prereg['training_seed'] and report['config']['epochs']==prereg['epochs']
        folder=root/g;folder.mkdir(exist_ok=True)
        for name in ('initial.pth','last.pth','best_validation_bc.pth','history.json'):
            source=root/'runs'/g/g/name;target=folder/name
            if target.exists():assert sha(target)==sha(source)
            else:target.write_bytes(source.read_bytes())
    config=dict(base,groups=list(SPECS),initial_full_hashes=prereg['initial_full_hashes'],
        parameters={g:r['config']['parameters'][g] for g,r in children.items()},
        runtime=dict(base['runtime'],parallel_workers=4),preregistration_sha256=sha(root/'preregistration.json'))
    write_json(root/'config.json',config)
    write_json(root/'gradient_diagnostics.json',[v for g in SPECS for v in json.loads((root/'runs'/g/'gradient_diagnostics.json').read_text(encoding='utf-8'))])
    write_json(root/'training_report.json',dict(completed=True,config=config,
        test={g:r['test'][g] for g,r in children.items()},changes=changes,
        dataset_summary=next(iter(children.values()))['dataset_summary'],
        worker_elapsed_seconds={g:r['elapsed_seconds'] for g,r in children.items()},
        consolidation='all complete runs verified; no optimizer continuation, early stopping, or budget changes'))
    print('ALL FOUR MATCHED TRAININGS VERIFIED AND CONSOLIDATED',flush=True)


if __name__=='__main__':main()
