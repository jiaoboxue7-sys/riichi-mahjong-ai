"""E1-B gate experiments. Commands must be explicitly invoked."""
import sys
import torch
import train_e as e
from e1b_policy import MixedPredictors, E1BPolicy
from e_probe_data import CAL_FILES
from e_preflight_iii import E1B
from v6_public_policy import load_public_checkpoint

CAL = e.ROOT/'diagnostics/e1b_mixed_calibration.json'
VERSION = 'e1b_mixed_beta2_v1'


def verified():
    meta=e.provenance()
    ck=e.check_heads(meta)
    done=e.load(E1B/'complete.json')
    digest=e.sha(E1B/'best.pt')
    if done['best_sha256']!=digest:
        raise ValueError('E1-B checkpoint hash mismatch')
    b=torch.load(E1B/'best.pt',map_location='cpu',weights_only=True)
    if b['e1']!=e.sha(e.E1/'best.pt') or b['target']!='immediate_legal_ron':
        raise ValueError('E1-B incompatible')
    cal=e.load(CAL)
    expected=dict(e1=e.sha(e.E1/'best.pt'),e1b=digest,policy=e.sha(e.ROOT/'e1b_policy.py'),
                  calibration=[e.sha(p) for p in CAL_FILES])
    if any(cal[k]!=v for k,v in expected.items()):
        raise ValueError('Calibration provenance mismatch')
    return ck,b,cal


def main():
    ck,b,cal=verified()
    original_settings=e.settings
    def settings(arm,seed):
        config=original_settings(arm,seed)
        config.update(e1b=e.sha(E1B/'best.pt'),beta=2.0,scale=cal['scale'],
                      adapter=e.sha(e.ROOT/'e1b_policy.py'),entry=e.sha(__file__),
                      calibration=e.sha(CAL),variant=VERSION)
        return config
    def build(arm,ignored):
        base,_=load_public_checkpoint(e.pool.BASE)
        pred=MixedPredictors(base.width,ck['heads'],b['risk'],b['offset'])
        return E1BPolicy(base,pred,arm,scale=cal['scale'],beta=2.)
    e.settings=settings
    e.build=build
    e.folder=lambda arm,seed:e.ROOT/'rl_runs'/f'{VERSION}_{arm}_{seed}'
    if sys.argv[1:] == ['check']:
        from e_probe_data import replay
        from v6_public_policy import collate_public
        model=build('E5',ck).eval()
        state=replay(e.TRACES[16],2520000016)[0][0]
        inputs=collate_public([state])
        with torch.no_grad():
            mixed,w,scores,_=model.components(*inputs)
        assert torch.isfinite(mixed[inputs[3]]).all() and torch.allclose(w.sum(1),torch.ones(1))
        print('E1-B, calibration, mixed-action adapter and forward pass verified')
    else:
        e.main()


if __name__=='__main__':
    main()
