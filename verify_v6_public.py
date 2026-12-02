"""No-training verification: plans, real validation forward, reload, legacy metrics."""
import argparse
import contextlib
import io
import json
import os
from pathlib import Path
import tempfile
import time

import numpy as np
import torch

from evaluate_v6 import score_batches
from tenhou_pipeline import array_batches, ShardCache
from train_v6_public import main as training_main, DEFAULT_CONTEXT
from v6_common import OUTPUT_ROOT, new_output, write_json
from v6_policy import load_checkpoint, save_checkpoint, forward_policy, FORMAT, PUBLIC_FORMAT, parameter_counts
from v6_public_pipeline import expanded_corpus, PublicBatchProvider
from v6_public_policy import PublicContextPolicy
from v4_statistics import sha256


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,default=Path('tenhou_data_5000'))
    p.add_argument('--context',type=Path,default=DEFAULT_CONTEXT)
    p.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args(argv)
    out=new_output(args.output)
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    sets,weights,digest=expanded_corpus(args.data)
    plans={}
    for mode in ['public','baseline']:
        destination=out/f'never_started_{mode}'
        stream=io.StringIO()
        with contextlib.redirect_stdout(stream):
            training_main(['--data',str(args.data),'--context',str(args.context),'--features',mode,
                '--device',args.device,'--output',str(destination),'--plan-only'])
        plan=json.loads(stream.getvalue())
        assert plan['training_started'] is False and not destination.exists()
        assert (plan['width'],plan['layers'],plan['heads'],plan['weight_decay'],plan['block_dropout'],plan['riichi_head_dropout'])==(256,8,8,.01,.1,.1)
        assert plan['data_counts']=={'train':{'games':5000,'decisions':3089422},'validation':{'games':63,'decisions':39716}}
        plans[mode]=plan
        write_json(out/f'{mode}_plan.json',plan)
    assert plans['public']['update_budget']==plans['baseline']['update_budget']
    provider=PublicBatchProvider(args.data,args.context)
    inputs,labels,kinds=next(provider.validation_batches(args.data,sets['validation'],ShardCache(0)))
    inputs=tuple(x[:128].to(args.device) for x in inputs)
    torch.manual_seed(20261030)
    model=PublicContextPolicy().to(args.device).eval()
    assert parameter_counts(model)=={'total':4731906,'optimizer':4731906,'critic':'absent'}
    if args.device=='cuda':torch.cuda.reset_peak_memory_stats()
    started=time.perf_counter()
    with torch.inference_mode():
        result=forward_policy(model,inputs)
        repeat=forward_policy(model,inputs)
        assert all(torch.equal(a,b) for a,b in zip(result,repeat))
        assert torch.isfinite(result[1][inputs[3]]).all()
        assert torch.isneginf(result[1][~inputs[3]]).all()
        with tempfile.TemporaryDirectory(dir=out) as td:
            checkpoint=Path(td)/'untrained_forward_only.pth'
            save_checkpoint(model,checkpoint,config=plans['public'],stage='verification_only_untrained')
            loaded,metadata=load_checkpoint(checkpoint,expected_format=PUBLIC_FORMAT)
            loaded=loaded.to(args.device)
            actual=forward_policy(loaded,inputs)
            assert all(torch.equal(a,b) for a,b in zip(result,actual))
    if args.device=='cuda':torch.cuda.synchronize()
    forward_seconds=time.perf_counter()-started
    assert all(p.grad is None for p in model.parameters())
    peak=(dict(allocated=torch.cuda.max_memory_allocated(),reserved=torch.cuda.max_memory_reserved())
          if args.device=='cuda' else None)
    legacy_path=OUTPUT_ROOT/'regularization_20261031/D_dropout010_20261030_restart/best_diagnostic_primary.pth'
    expected_hash='b56d78bf2712093c859a1c42ebcb1287d759b4186981951667876ea738b0a50d'
    old,meta=load_checkpoint(legacy_path,expected_format=FORMAT,expected_sha256=expected_hash)
    scored=score_batches(old.to(args.device),array_batches(args.data,sets['validation'],cache=ShardCache(128*1024**2)),
                         torch.tensor(weights,dtype=torch.float64),args.device)
    history=json.loads((legacy_path.parent/'history.json').read_text('utf-8'))
    expected=history[20]['evaluation']
    for key in ['discard_tile','discard_exact','pure_discard_tile','all_action_exact']:
        assert scored['report'][key]==expected[key],key
    assert abs(scored['report']['nll']-expected['nll'])<1e-9
    assert sha256(legacy_path)==expected_hash
    source=json.loads((args.context/'verification.json').read_text('utf-8'))
    manifest=json.loads((args.context/'manifest.json').read_text('utf-8'))
    report=dict(passed=True,formal_training_started=False,real_data_optimizer_updates=0,
        source_verification=source,plans_have_identical_update_budget=True,update_budget=plans['public']['update_budget'],
        parameters=parameter_counts(model),input_shapes=[list(x.shape) for x in inputs],
        device=args.device,forward_and_reload_seconds=forward_seconds,peak_cuda_bytes=peak,
        eval_deterministic=True,reload_exact=True,finite_valid_logits=True,invalid_candidates_masked=True,
        no_real_data_gradients=True,legacy_full_validation_metrics_reproduced=True,
        legacy_checkpoint_sha256=expected_hash,legacy_nll_difference=scored['report']['nll']-expected['nll'],
        source_decisions_after_kan=sum(x['decisions_after_kan'] for x in manifest['games']),
        source_rounds=sum(x['rounds'] for x in manifest['games']),
        scope='forward-only smoke on 128 real validation rows; legacy evaluation on original 39716 decisions; not new model accuracy')
    write_json(out/'legacy_metrics.json',scored['report'])
    write_json(out/'report.json',report)
    print(json.dumps(report,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
