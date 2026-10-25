"""Fit validation only, persist artifacts, then evaluate untouched test data."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from ablation_policy import AblationAgent, tensor_hash
from danger_calibration import FORMAT, Calibrator, fit_platt, fit_isotonic, sha
from train_event_policy import ROOT, batches, binary_metrics
from train_ablation import write_json

DIRECTORY = Path('calibration_results')
CHECKPOINT = Path('ablation_results/B/last.pth')
OLD_SEEDS = list(range(71000, 71008))
FRESH_SEEDS = list(range(91020000, 91020008))


def checked_records(manifest, split):
    if split not in ('validation', 'test'):
        raise ValueError('Only predefined validation/test inference is permitted')
    records = [r for r in manifest['games'] if r['split'] == split]
    if len(records) != manifest['summary'][split]['games']:
        raise ValueError('Incomplete split')
    for r in records:
        if sha(ROOT/'shards'/(r['id']+'.npz')) != r['shard_sha256']:
            raise ValueError('Shard changed')
    return records


def predictions(model, records, split):
    if not records or any(r['split'] != split for r in records):
        raise ValueError('Prediction split provenance mismatch')
    logits, labels, games = [], [], []
    with torch.inference_mode():
        for game, record in enumerate(records):
            for inp, target in batches([record]):
                out = model.predict(*inp); mask = target['risk_mask']
                logits.append(out['risk_logits'][mask].numpy().copy())
                labels.append(target['risk'][mask].numpy().copy())
                games.append(np.full(int(mask.sum()), game, dtype=np.int16))
    return dict(logits=np.concatenate(logits), labels=np.concatenate(labels), games=np.concatenate(games))


def fit_validation(data, records, checkpoint_sha256, manifest_sha256):
    if not records or any(r.get('split') != 'validation' for r in records):
        raise ValueError('Calibrators must be fitted on validation records only')
    z, y = data['logits'], data['labels']
    common = dict(format=FORMAT, fit_split='validation', fit_game_ids=[r['id'] for r in records],
                  fit_shard_sha256={r['id']:r['shard_sha256'] for r in records},
                  checkpoint_sha256=checkpoint_sha256, dataset_sha256=manifest_sha256,
                  fit_exposures=len(y), fit_positive=int(y.sum()), network_frozen=True,
                  target='candidate discard legally ron-able by a particular opponent, not observed deal-in',
                  scope='one global mapping pooled over three relative opponents, applied across the full probability range',
                  code_sha256={n:sha(n) for n in ('danger_calibration.py','run_danger_calibration.py')})
    return {method:dict(**common, method=method, parameters=parameters) for method, parameters in
            [('platt', fit_platt(z, y)), ('isotonic', fit_isotonic(torch.from_numpy(z).sigmoid().numpy(), y))]}


def evaluate(data, artifacts, prior):
    z = torch.from_numpy(data['logits']); y = data['labels']
    probs = {'raw':z.sigmoid().numpy(), **{k:Calibrator(v).transform(z).numpy() for k,v in artifacts.items()}}
    report = {}
    raw_tail = probs['raw'] > .1
    for mode, p in probs.items():
        report[mode] = binary_metrics(y,p,prior)
        report[mode]['raw_probability_above_0_1'] = dict(n=int(raw_tail.sum()),
            positive=int(y[raw_tail].sum()), predicted=float(p[raw_tail].mean()),
            actual=float(y[raw_tail].mean()), brier=float(np.mean((p[raw_tail]-y[raw_tail])**2)))
    # Paired bootstrap of whole held-out games for Brier changes, not exposures.
    ids = np.random.default_rng(173).integers(0, int(data['games'].max())+1, (5000, int(data['games'].max())+1))
    game_n = np.bincount(data['games'])
    for mode in ('platt','isotonic'):
        error_delta = (probs[mode]-y)**2-(probs['raw']-y)**2
        sums = np.bincount(data['games'],weights=error_delta)
        delta = sums[ids].sum(1)/game_n[ids].sum(1)
        report[mode]['brier_change_vs_raw_game_cluster_95_interval'] = np.quantile(delta,[.025,.975]).tolist()
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory',type=Path,default=DIRECTORY)
    args = parser.parse_args(); root = args.directory
    root.mkdir(parents=True,exist_ok=True)
    if (root/'preregistration.json').exists():
        raise ValueError('Choose a new directory; fitting artifacts are immutable once evaluated')
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    manifest_path=ROOT/'dataset_manifest.json';manifest=json.loads(manifest_path.read_text(encoding='utf-8'))
    split_ids={s:[r['id'] for r in manifest['games'] if r['split']==s] for s in ('train','validation','test')}
    if any(set(split_ids[a]) & set(split_ids[b]) for a,b in (('train','validation'),('train','test'),('validation','test'))):
        raise ValueError('Game split leakage')
    prereg=dict(checkpoint=str(CHECKPOINT),checkpoint_sha256=sha(CHECKPOINT),dataset_sha256=sha(manifest_path),
        split_ids=split_ids,fit_split='validation',evaluation_split='test',old_seeds=OLD_SEEDS,fresh_seeds=FRESH_SEEDS,
        methods=['raw','platt','isotonic'],calibration_range='entire range, continuous monotone mapping',
        fit_objectives=dict(platt='unweighted binary NLL; strictly positive slope',isotonic='unweighted squared error; weighted tied-input PAVA'),
        hyperparameter_selection='none; report both prespecified methods, no test selection',
        styles=['speed','cautious','calling','frozen_neural'],seats=[0,1,2,3],matches_per_mode_per_cohort=128,
        old_raw='reuse historic B traces only; development diagnostic cohort',
        fresh_primary='independent seeds; frozen_neural deal-in rate and mean rank; other outcomes exploratory',
        bootstrap='5000 paired resamples of eight seed blocks; exploratory 95% intervals, no multiplicity correction',
        reinforcement_learning=False,network_updates=False,created_unix=time.time())
    write_json(root/'preregistration.json',prereg)
    model=AblationAgent(checkpoint=CHECKPOINT).model.eval().requires_grad_(False)
    before=tensor_hash(model.state_dict());started=time.time()
    validation=checked_records(manifest,'validation')
    data=predictions(model,validation,'validation');np.savez_compressed(root/'validation_predictions.npz',**data)
    artifacts=fit_validation(data,validation,sha(CHECKPOINT),sha(manifest_path))
    for method,artifact in artifacts.items():write_json(root/(method+'.json'),artifact)
    frozen_hashes={method:sha(root/(method+'.json')) for method in artifacts}
    # Only after both validation-fitted files exist do we read test shards/labels.
    test=checked_records(manifest,'test')
    testdata=predictions(model,test,'test');np.savez_compressed(root/'test_predictions.npz',**testdata)
    prior=sum(r['risk_positive'] for r in manifest['games'] if r['split']=='train')/sum(r['risk_exposures'] for r in manifest['games'] if r['split']=='train')
    report=dict(completed=True,preregistration_sha256=sha(root/'preregistration.json'),
        calibrator_sha256=frozen_hashes,checkpoint_sha256=sha(CHECKPOINT),
        network_tensor_sha256_before=before,network_tensor_sha256_after=tensor_hash(model.state_dict()),
        validation_fit_diagnostic=evaluate(data,artifacts,prior),test=evaluate(testdata,artifacts,prior),
        test_games=len(test),validation_games=len(validation),
        artifacts_identical_after_test=all(sha(root/(m+'.json'))==s for m,s in frozen_hashes.items()),
        prediction_sha256={s:sha(root/(s+'_predictions.npz')) for s in ('validation','test')},
        elapsed_seconds=time.time()-started)
    assert before==report['network_tensor_sha256_after'] and report['artifacts_identical_after_test']
    write_json(root/'offline_report.json',report)
    print(json.dumps({k:{m:v for m,v in r.items() if m not in ('calibration',)} for k,r in report['test'].items()},indent=2),flush=True)


if __name__=='__main__':main()
