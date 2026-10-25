"""Final read-only audit of initial matching, frozen weights and replay artifacts."""
import json
from pathlib import Path

import torch

from ablation_policy import tensor_hash
from evaluate_ablation import sha, validate_old_cache
from train_ablation import write_json

ROOTS=[Path('ablation_results'),Path('ablation_rank_seed20261024'),Path('ablation_rank_seed20261025')]


def main():
    torch.set_num_threads(2);validate_old_cache()
    reference_reexecution=json.loads((ROOTS[0]/'reference_policy_reexecution.json').read_text(encoding='utf-8'))
    if not reference_reexecution['completed'] or reference_reexecution['games']!=256:
        raise AssertionError('Reference policy re-execution incomplete')
    baseline=torch.load('defensive_results/best.pth',map_location='cpu',weights_only=True)['state_dict']
    baseline_hash=tensor_hash(baseline);traces={};groups={}
    for root in ROOTS:
        config=json.loads((root/'config.json').read_text(encoding='utf-8'))
        training=json.loads((root/'training_report.json').read_text(encoding='utf-8'))
        games=json.loads((root/'match_report.json').read_text(encoding='utf-8'))
        if not training['completed'] or not games['completed']:raise ValueError('Incomplete experiment')
        if config['baseline_sha256']!=sha('defensive_results/best.pth'):
            raise AssertionError('Baseline file changed')
        if config['historical_event_sha256']!=sha('event_results/best.pth'):
            raise AssertionError('Historical checkpoint changed')
        if config['dataset_sha256']!=sha('tenhou_data/events_v1/dataset_manifest.json'):
            raise AssertionError('Dataset manifest changed')
        for name,digest in config['code_sha256'].items():
            if sha(name)!=digest:raise AssertionError('Training source changed: '+name)
        reference_name='C' if 'C' in config['variants'] else 'B'
        reference=torch.load(root/reference_name/'initial.pth',map_location='cpu',weights_only=True)['state_dict']
        for name in config['variants']:
            initial=torch.load(root/name/'initial.pth',map_location='cpu',weights_only=True)['state_dict']
            finalfile=root/name/'last.pth'
            saved=torch.load(finalfile,map_location='cpu',weights_only=True);final=saved['state_dict']
            if saved['epoch']!=12 or saved['seed']!=config['seed']:raise AssertionError('Checkpoint budget mismatch')
            for key in initial:
                if key.startswith('history.') and name in ('D','P'):continue
                if key in reference and initial[key].shape==reference[key].shape and not torch.equal(initial[key],reference[key]):
                    raise AssertionError('Common initial parameter mismatch: '+name+'/'+key)
            frozen={k[5:]:v for k,v in final.items() if k.startswith('base.')}
            if tensor_hash(frozen)!=baseline_hash:raise AssertionError('Frozen baseline changed')
            for module,expected in training['changes'][name]['head_l2'].items():
                keys=[k for k in initial if k.startswith(module+'.')]
                actual=sum(float((final[k]-initial[k]).square().sum()) for k in keys)**.5
                if abs(actual-expected)>1e-6:raise AssertionError('Saved weights differ from reported parameter changes')
            if games['groups'][name]['signature']['checkpoint_sha256']!=sha(finalfile):
                raise AssertionError('Games used another checkpoint')
            groups[str(root/name)]=dict(initial_sha256=sha(root/name/'initial.pth'),final_sha256=sha(finalfile),
                all_common_initial_tensors_matched=True,entire_base_unchanged=True,
                saved_head_changes_match_report=True)
        for name,group in games['groups'].items():
            for filename,digest in group['signature']['code_sha256'].items():
                if sha(filename)!=digest:raise AssertionError('Evaluation source changed')
            for item in group['trace_audit']:
                path=item['path'];digest=item['sha256']
                if path in traces and traces[path]!=digest:raise AssertionError('Conflicting trace audit')
                traces[path]=digest
    for path,digest in traces.items():
        if sha(path)!=digest:raise AssertionError('Verified replay trace changed: '+path)
    if len(traces)!=1792 or len(groups)!=12:raise AssertionError('Unexpected experiment coverage')
    report=dict(passed=True,trained_models=len(groups),distinct_verified_traces=len(traces),
        baseline_parameter_hash=baseline_hash,groups=groups,
        baseline_and_historical_checkpoints_preserved=True,dataset_manifest_unchanged=True,
        training_and_evaluation_code_unchanged=True,all_trace_checksums_match_exact_replay_audits=True,
        reference_policies_reexecuted_and_identical=256,
        calibration=False,reinforcement_learning=False)
    write_json(ROOTS[0]/'integrity_report.json',report)
    print('INTEGRITY PASS',len(groups),'trained models;',len(traces),'distinct verified traces',flush=True)


if __name__=='__main__':main()
