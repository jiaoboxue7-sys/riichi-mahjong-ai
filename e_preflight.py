"""CPU-only E preflight. Replay stored actions, no optimizer, rollout or parameter updates."""
import copy
import hashlib
import json
from datetime import datetime
import torch
from torch.func import functional_call
from torch.distributions import Categorical

from e_gate_features import gate_features, phase_prior, PRIOR
from e_policy import EPolicy, heads, fuse, BETA, FLOOR, CLIP, variances, scale_from_rows
from e_probe_data import load_panel
from env_adapter import ROOT
from train_v6_rl import ppo_objective
from v6_public_policy import PublicContextPolicy


def require(condition, message):
    if not condition:
        raise ValueError(message)


def probes(mask, seed):
    # Opposing synthetic preferences with deliberately unequal within-state scales.
    generator = torch.Generator().manual_seed(seed)
    r = torch.randn((*mask.shape, 3), generator=generator).clamp(-2, 2)
    return torch.stack((.4+.12*r[...,0], .85-.03*r[...,0], .6+.005*r[...,2]), -1)


def synthetic_checks(model, width):
    # Matched hands differing only in phase or in the concealed tile pattern.
    state = torch.zeros(16,46)
    for i in range(16):
        state[i,12+i//4] = state[i,32+i%4] = 1
    expected = torch.tensor([*PRIOR, *([PRIOR[-1]]*8)])
    prior = phase_prior(state)
    require(torch.allclose(prior, expected), 'Round lookup failed')
    tiles = torch.zeros(16,34,21)
    tiles[:, :13, 0] = .25
    tiles[1,:,0] = 0
    tiles[1,[0,2,4,6,8,10,12,14,16,18,20,22,24],0] = .25
    tiles[:,:,20] = tiles[:,:,0]
    state[1] = state[0]
    mask = torch.ones(16,2,dtype=torch.bool)
    scores = torch.tensor([[[.7,.5,.5],[.3,.9,.5]]]).expand(16,-1,-1)
    ctx = gate_features(state, tiles, torch.zeros(16,2,4*width), scores, mask)
    require(not torch.equal(ctx[0],ctx[1]), 'Hand representation is insensitive')
    initial = model.mix(state,ctx)
    require(torch.allclose(initial,phase_prior(state),atol=1e-6),'Nonzero residual at initialization')
    require(torch.allclose(initial[0],initial[1]),'Hand changed the initial prior')
    # Same inputs apart from the hand, compare the untrained residual branch Jacobian.
    diff = torch.autograd.grad(initial[0,0]-initial[1,0],model.gate[-1].weight)[0].norm()
    require(diff > 0, 'No path from hand pattern to learnable weights')
    pick = fuse(torch.zeros(16,2),scores,mask,torch.eye(3)[[0,1]*8],torch.ones(3)).argmax(1)
    require(pick.tolist()==[0,1]*8,'Extreme intervention did not switch choice')
    return dict(phase_cases=16, prior_max_error=float((initial.detach()-phase_prior(state)).abs().max()),
                matched_hand_gradient_difference=float(diff), extreme_switch=True)


def gradient_check(model, ctx, state, scores, mask, logits, action, scale):
    # Hold the synthetic PPO reference distribution fixed throughout finite differences.
    n = min(256,len(state))
    context, prior = ctx[:n].double(), phase_prior(state[:n]).double()
    base, valid, scores, scale = logits[:n].double(), mask[:n], scores[:n].double(), scale.double().clamp_min(FLOOR)
    gate, anchor = model.gate.double(), model.anchor.double()
    parameters = dict(gate.named_parameters())
    origin = anchor(context).detach()
    action = action[:n]
    adv = torch.where(torch.arange(n)%2==0,1.,-1.).double()
    def distribution(params, score):
        delta = functional_call(gate,params,(context,)) - origin
        w = (prior.log()+delta).softmax(-1)
        return Categorical(logits=fuse(base,score,valid,w,scale))
    ref = distribution(parameters,scores).log_prob(action).detach()
    def loss(params):
        dist = distribution(params,scores)
        return ppo_objective(dist.log_prob(action),ref,adv,dist.entropy())[0]
    grads = torch.autograd.grad(loss(parameters),tuple(parameters.values()))
    results = {}
    for (name, param), grad in zip(parameters.items(),grads,strict=True):
        norm = grad.norm()
        require(torch.isfinite(norm) and norm>0,'Missing gradient: '+name)
        direction = grad/norm
        eps = 1e-5
        with torch.no_grad():
            plus = loss({**parameters,name:param+eps*direction})
            minus = loss({**parameters,name:param-eps*direction})
            fd = (plus-minus)/(2*eps)
        err = float((fd-norm).abs()/norm)
        require(err<1e-4,'Finite difference mismatch: '+name)
        results[name] = dict(l2=float(norm),finite_difference=float(fd),relative_error=err)
    # No action differences => exactly no gate influence.
    flat = torch.full_like(scores,.5)
    z = torch.autograd.grad(distribution(parameters,flat).log_prob(action).mean(),tuple(parameters.values()))
    require(all(torch.count_nonzero(g)==0 for g in z),'Spurious gradient on flat heads')
    return dict(parameters=results, constant_heads_gradient=0, synthetic_advantages=True, states=n)


def counts(x,y):
    return int((x.argmax(1)!=y.argmax(1)).sum())


def sweep(logits, mask, scores, prior, scale):
    equal = torch.full_like(prior,1/3)
    rows = []
    for beta in (0.,.25,.5,1.,2.,4.):
        def mixed(w):
            return fuse(logits,scores,mask,w,scale,beta)
        p, e = mixed(prior), mixed(equal)
        alternatives = [mixed(w.expand_as(prior)) for w in torch.eye(3)]
        # Linearity in the weights: if one action wins at all three vertices
        # it also wins throughout the simplex (same deterministic tie rule).
        choices = torch.stack([a.argmax(1) for a in alternatives])
        rows.append(dict(beta=beta, prior_vs_base=counts(p,logits), prior_vs_equal=counts(p,e),
                         any_weight_switch=int((choices!=choices[0]).any(0).sum()),
                         mean_tv=float(.5*(p.softmax(1)-e.softmax(1)).abs().sum(1).mean())))
    return rows


def sensitivity(logits, mask, scores, prior, scale):
    # Move a fixed mass between one pair of heads. Count a state once even
    # if several of the six transfer directions change its argmax.
    base = fuse(logits, scores, mask, prior, scale)
    result = []
    for move in (.0005, .01, .05, .10):
        changed = torch.zeros(len(prior),dtype=torch.bool)
        tv = []
        for i in range(3):
            for j in range(3):
                if i == j:
                    continue
                w = prior.clone()
                w[:,i] -= move
                w[:,j] += move
                new = fuse(logits, scores, mask, w, scale)
                changed |= new.argmax(1) != base.argmax(1)
                tv.append(.5*(new.softmax(1)-base.softmax(1)).abs().sum(1))
        result.append(dict(transfer_pp=move*100, any_switch=int(changed.sum()),
                           mean_max_tv=float(torch.stack(tv).amax(0).mean())))
    return result

def main():
    torch.set_num_threads(2)
    torch.manual_seed(6001)
    panel = load_panel()
    state, tiles, x, mask, logits = [panel[k] for k in ('state','tiles','features','mask','logits')]
    width = x.size(-1)//4
    # Only gate functions are used. No random head output is called an E1 prediction.
    model = EPolicy(PublicContextPolicy(width,1,2), heads(width), 'E5')
    before = {k:v.clone() for k,v in model.gate.state_dict().items()}
    controls = synthetic_checks(model, width)
    scores = probes(mask, 6002)
    calibration = probes(mask, 6003)
    scale = scale_from_rows(variances(calibration,mask))
    ctx = gate_features(state,tiles,x,scores,mask)
    prior = phase_prior(state)
    with torch.no_grad():
        for arm in ('E2','E3','E4','E5'):
            model.arm = arm
            w = model.mix(state,ctx)
            expected = prior if arm in ('E4','E5') else torch.full_like(prior,1/3)
            require(torch.allclose(w,expected,atol=1e-6),f'{arm} initial mismatch')
    # Use a separate copy for float64 calculations; never alter the inspected gate.
    grad = gradient_check(copy.deepcopy(model),ctx,state,scores,mask,logits,panel['action'],scale)
    require(all(torch.equal(before[k],v) for k,v in model.gate.state_dict().items()),'Parameter drift')
    margins = logits.topk(2,dim=1).values
    gap = margins[:,0]-margins[:,1]
    raw = scores.masked_fill(~mask.unsqueeze(-1),0)
    old_equal = logits+2*raw.mean(-1)
    old_prior = logits+2*(raw*prior[:,None]).sum(-1)
    results = sweep(logits,mask,scores,prior,scale)
    constant = sweep(logits,mask,torch.full_like(scores,.5),prior,scale)
    require(all(row['any_weight_switch']==0 and row['prior_vs_base']==0 for row in constant),
            'Uninformative heads changed the policy')
    aligned = scores[:,:,:1].expand_as(scores)
    aligned_results = sweep(logits,mask,aligned,prior,torch.full((3,),.1))
    require(all(row['any_weight_switch']==0 for row in aligned_results),'Aligned heads disagree')
    report = dict(scope='No training. Real E0 logits and replay features. Synthetic scores and advantages only.',
        seed=6001, states=len(state), games=int(panel['seed'].unique().numel()),
        first_seed=int(panel['seed'].min()), last_seed=int(panel['seed'].max()),
        config=dict(beta=BETA,floor=FLOOR,clip=CLIP,prior=PRIOR,score_seed=6002,scale_seed=6003),
        real_e0=dict(median_margin=float(gap.quantile(.5)),
                     margin_gt={str(v):int((gap>v).sum()) for v in (.04,.2,.4,1.5,2.,3.)}),
        controls=controls, initial_parity=['E2=E3','E4=E5'], gradient_check=grad,
        synthetic=dict(scales=scale.tolist(), original_prior_vs_equal=counts(old_prior,old_equal),
                       constant_switches=0, aligned_switches=0, fusion_sweep=results,
                       transfer=sensitivity(logits,mask,scores,prior,scale)),
        pending=['E1 predictive accuracy','real head calibration','weight learning','playing strength'],
        source_sha256=panel['source_sha256'])
    for file in ('e_policy.py','e_gate_features.py','e_probe_data.py','e_preflight.py','e_outcomes.py','train_e.py'):
        report['source_sha256'][file] = hashlib.sha256((ROOT/file).read_bytes()).hexdigest()
    dest = ROOT/'diagnostics'/('e_preflight_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    dest.mkdir()
    (dest/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf8')
    print(dest)
    print(json.dumps({k:v for k,v in report.items() if k not in ('source_sha256','config')},indent=2))


if __name__ == '__main__':
    main()
