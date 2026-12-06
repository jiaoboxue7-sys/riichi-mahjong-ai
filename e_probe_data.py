"""Read-only replay of recorded actions. No live agents, sampling or optimizer."""
import json
import torch
from torch.nn.utils.rnn import pad_sequence
from e_outcomes import examples
from e_policy import features, variances, scale_from_rows
from env_adapter import ROOT, ENGINE_VERSION, RULE_FLAGS
from train_v6_external_timed import BASE
from train_v6_value_stage4 import sha
from v6_public_policy import collate_public, load_public_checkpoint

SOURCE = ROOT/'rl_runs/reward_study_d_2520000000'
CALIBRATION = ROOT/'rl_runs/reward_study_terminal_2510000000'
CAL_FILES = [CALIBRATION/'traces'/f'game_{i:06d}.json' for i in range(32)]


def replay(path, seed):
    record = json.loads(path.read_text(encoding='utf8'))
    if (record['seed'] != seed or record['engine'] != f'riichienv=={ENGINE_VERSION}'
            or record['rule_flags'] != RULE_FLAGS or record['mode'] != '4p-red-half'):
        raise ValueError(f'Incompatible replay: {path}')
    return examples(record)


@torch.no_grad()
def calibration_scale(base, predictors):
    # Independent run, disjoint walls from all E1 train/validation games.
    rows = []
    for i, path in enumerate(CAL_FILES):
        states = [s for s, _, _ in replay(path, 2510000000+i)]
        for j in range(0,len(states),32):
            batch = collate_public(states[j:j+32])
            _, x = features(base, batch)
            rows.append(variances(predictors(x).sigmoid(), batch[-1]))
    return scale_from_rows(torch.cat(rows)).tolist()


@torch.no_grad()
def load_panel():
    base, _ = load_public_checkpoint(BASE)
    hashes = {'E0':sha(BASE)}
    states, actions, seeds = [], [], []
    for i in range(320,336):
        path = SOURCE/'traces'/f'game_{i:06d}.json'
        hashes[path.name] = sha(path)
        seed = 2520000000+i
        for state, action, _ in replay(path, seed):
            states.append(state)
            actions.append(action)
            seeds.append(seed)
    scores, context = [], []
    for j in range(0,len(states),32):
        batch = collate_public(states[j:j+32])
        logits, feats = features(base, batch)
        for k, valid in enumerate(batch[3]):
            scores.append(logits[k,valid])
            context.append(feats[k,valid])
    logits = pad_sequence(scores, batch_first=True, padding_value=-torch.inf)
    tiles, state, _, mask = collate_public(states)
    if not torch.equal(mask, torch.isfinite(logits)):
        raise ValueError('Mask/logits do not align')
    return dict(tiles=tiles, state=state, mask=mask, logits=logits, features=pad_sequence(context,batch_first=True),
                seed=torch.tensor(seeds), action=torch.tensor(actions), source_sha256=hashes)
