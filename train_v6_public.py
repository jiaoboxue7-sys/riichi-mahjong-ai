"""Explicit 5000-game public-input experiment; --plan-only never trains."""
import argparse
import json
import os
from pathlib import Path
import random
import time
import traceback

import numpy as np
import torch

from train_v6 import fit
from tenhou_pipeline import ShardCache
from v6_common import run_config, epoch_updates, new_output, SEEDS, OUTPUT_ROOT, WEIGHTS_SHA
from v6_policy import V6Policy, PUBLIC_FORMAT, FORMAT
from v6_public_policy import PublicContextPolicy
from v6_public_pipeline import expanded_corpus, PublicBatchProvider
from v6_public_context import SCHEMA
from build_v6_public_context import EXPANDED_SHA

DEFAULT_CONTEXT=OUTPUT_ROOT/'public_context_20261031/cache_5000_checked'


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,default=Path('tenhou_data_5000'))
    p.add_argument('--context',type=Path,default=DEFAULT_CONTEXT)
    p.add_argument('--features',choices=['public','baseline'],default='public')
    p.add_argument('--seed',type=int,choices=SEEDS,default=SEEDS[0])
    p.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    p.add_argument('--micro-size',type=int,choices=[64,128],default=128)
    p.add_argument('--cache-mib',type=int,default=128)
    p.add_argument('--output',type=Path)
    p.add_argument('--resume-from',type=Path,
                   help='Incomplete last.pth: continue at next epoch with reset optimizer/RNG')
    p.add_argument('--plan-only',action='store_true')
    args=p.parse_args(argv)
    if args.cache_mib<0:p.error('cache-mib must be nonnegative')
    sets,weights,digest=expanded_corpus(args.data)
    if digest != EXPANDED_SHA:p.error('This new CLI is fixed to audited 5000 train + original 63 validation games')
    output=(args.output or OUTPUT_ROOT/'public_context_20261031'/f'D_{args.features}_5000_{args.seed}').resolve()
    if OUTPUT_ROOT.resolve() not in output.parents:p.error('Output must be under v6_20261030')
    provider=(PublicBatchProvider(args.data,args.context,max_bytes=32*1024**2)
              if args.features=='public' else None)
    # Validate full manifest coverage before creating a model/run directory.
    if provider is not None:
        expected={r['id'] for split in sets.values() for r in split}
        if set(provider.records)!=expected:p.error('Public context does not cover exactly train/validation')
    config=run_config('D',args.seed,'dropout010')
    config.update(profile=f'{args.features}-5000',protocol='v6-public-input-5000-v1',
        features=args.features,dataset_manifest_sha256=digest,class_weights_sha256=WEIGHTS_SHA,
        diagnostic_weight_source='frozen original-v2 class weights; new recipe training remains unweighted',
        data=str(args.data.resolve()),context=str(args.context.resolve()) if provider else None,
        context_manifest_sha256=provider.manifest_sha if provider else None,
        public_context_schema=SCHEMA if provider else None,
        tile_channels=21 if provider else 20,global_size=46 if provider else 32,
        feature_schema='ordered-actions-86-decline-v2',micro_size=args.micro_size,
        cache_mib=args.cache_mib,output=str(output),
        comparison='Use a paired baseline with the same 5000-game corpus to attribute feature effects; old 1890-game peak is contextual only')
    budget=sum(epoch_updates(sets['train'],args.seed,e) for e in range(1,41))
    if args.plan_only:
        if args.resume_from:
            from train_v6 import weight_resume
            _,history,_,_,provenance=weight_resume(args.resume_from,config,sets,40,
                PUBLIC_FORMAT if provider else FORMAT)
            config.update(resume=provenance,start_epoch=len(history)+1,
                          initialization='epoch-boundary weights; optimizer reset')
        config.update(update_budget=budget,output_exists=output.exists(),training_started=False,
                      data_counts={s:dict(games=len(v),decisions=sum(r['samples'] for r in v)) for s,v in sets.items()})
        print(json.dumps(config,ensure_ascii=True,indent=2));return
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(args.seed);np.random.seed(args.seed);random.seed(args.seed)
    out=new_output(output)
    cls=PublicContextPolicy if provider else V6Policy
    model=cls(256,8,8,block_dropout=.1,riichi_head_dropout=.1)
    try:
        fit(model,root=args.data,sets=sets,weights=weights,config=config,output=out,
            device=args.device,cache=ShardCache(args.cache_mib*1024**2),batch_provider=provider,
            resume_from=args.resume_from)
    except BaseException as error:
        (out/'failure.json').write_text(json.dumps(dict(status='failed',timestamp=time.time(),
            exception_type=type(error).__name__,message=str(error),traceback=traceback.format_exc()),
            ensure_ascii=False,indent=2),encoding='utf-8')
        raise


if __name__=='__main__':main()
