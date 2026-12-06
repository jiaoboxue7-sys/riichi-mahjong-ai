"""Offline evaluation of calibrated E1 on a held-out block of recorded games."""
import json
from datetime import datetime
import torch
from torch.nn.utils.rnn import pad_sequence
from train_e import E1, TRACES, provenance, check_heads, pool, sha
from e_probe_data import replay
from e_outcomes import split
from e_policy import heads, features
from e_gate_features import phase_prior
from e_preflight import sweep, sensitivity
from v6_public_policy import load_public_checkpoint, collate_public
from env_adapter import ROOT


@torch.no_grad()
def main():
    torch.set_num_threads(2)
    ck = check_heads(provenance())
    base, _ = load_public_checkpoint(pool.BASE)
    base.eval()
    predictor = heads(base.width).eval()
    predictor.load_state_dict(ck['heads'])
    selected = split()[1][:16]
    states = []
    for i in selected:
        states.extend(s for s, _, _ in replay(TRACES[i], 2520000000+i))
    all_logits, all_features = [], []
    for j in range(0, len(states), 32):
        batch = collate_public(states[j:j+32])
        logits, x = features(base, batch)
        for k, valid in enumerate(batch[3]):
            all_logits.append(logits[k, valid])
            all_features.append(x[k, valid])
    logits = pad_sequence(all_logits, batch_first=True, padding_value=-torch.inf)
    x = pad_sequence(all_features, batch_first=True)
    _, state, _, mask = collate_public(states)
    assert torch.equal(mask, torch.isfinite(logits))
    scores = predictor(x).sigmoid()
    prior = phase_prior(state)
    scale = torch.tensor(ck['scale'])
    best = scores.masked_fill(~mask.unsqueeze(-1), -torch.inf).argmax(dim=1)
    disagreement = {f'{i}_{j}': int((best[:, i] != best[:, j]).sum()) for i in range(3) for j in range(i+1, 3)}
    spread = ((scores.masked_fill(~mask.unsqueeze(-1), -torch.inf).amax(1) - scores.masked_fill(~mask.unsqueeze(-1), torch.inf).amin(1))).mean(0)
    report = dict(scope='Offline replay, frozen E0 and E1; no parameter updates', games=len(selected), states=len(states), indices=selected,
                  validation_metrics=ck['metrics'], calibration_scale=scale.tolist(), mean_candidate_spread=spread.tolist(),
                  head_argmax_disagreement=disagreement, fusion_sweep=sweep(logits,mask,scores,prior,scale),
                  transfer=sensitivity(logits,mask,scores,prior,scale), best_sha256=sha(E1/'best.pt'),
                  traces_sha256=[sha(TRACES[i]) for i in selected])
    dest = ROOT/'diagnostics'/('e_preflight_real_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    dest.mkdir()
    (dest/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf8')
    print(dest, flush=True)
    print(json.dumps(report,indent=2),flush=True)


if __name__ == '__main__':
    main()
