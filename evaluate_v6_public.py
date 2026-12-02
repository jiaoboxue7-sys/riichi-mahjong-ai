"""Evaluate a versioned 5000-game experiment on the original 63-game validation."""
import argparse
from pathlib import Path

import torch

from build_v6_public_context import EXPANDED_SHA
from evaluate_v6 import score_batches, guardrails
from tenhou_pipeline import array_batches, ShardCache
from train_v6_public import DEFAULT_CONTEXT
from v4_statistics import sha256, write_identified
from v6_common import new_output, write_json
from v6_policy import load_checkpoint, PUBLIC_FORMAT, FORMAT
from v6_public_pipeline import expanded_corpus, PublicBatchProvider


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--features',choices=['public','baseline'],default='public')
    p.add_argument('--data',type=Path,default=Path('tenhou_data_5000'))
    p.add_argument('--context',type=Path,default=DEFAULT_CONTEXT)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    args=p.parse_args(argv)
    torch.set_num_threads(2)
    sets,weights,digest=expanded_corpus(args.data)
    if digest != EXPANDED_SHA:p.error('Expected the audited 5000-game experiment corpus')
    model,meta=load_checkpoint(args.checkpoint,expected_format=PUBLIC_FORMAT if args.features=='public' else FORMAT)
    config=meta.get('config',{})
    if config.get('dataset_manifest_sha256') != digest or config.get('features') != args.features:
        p.error('Checkpoint/data/feature protocol mismatch')
    cache=ShardCache(128*1024**2)
    if args.features=='public':
        provider=PublicBatchProvider(args.data,args.context,expected_manifest=config.get('context_manifest_sha256'))
        batches=provider.validation_batches(args.data,sets['validation'],cache)
    else:
        batches=array_batches(args.data,sets['validation'],cache=cache)
    out=new_output(args.output)
    scored=score_batches(model.to(args.device),batches,torch.tensor(weights,dtype=torch.float64),args.device)
    write_identified(out/'predictions.npz',scored,args.data,sets['validation'],args.checkpoint,'validation',weights)
    report=dict(evaluation=scored['report'],guardrails=guardrails(scored['report']),config=config,
        checkpoint=str(args.checkpoint.resolve()),checkpoint_sha256=sha256(args.checkpoint),
        metadata=meta,training_started=False,validation_use='development_validation_not_blind_test')
    write_json(out/'report.json',report)
    print(f"discard_tile={report['evaluation']['discard_tile']['value']} guardrails={report['guardrails']['passed']}")


if __name__=='__main__':main()
