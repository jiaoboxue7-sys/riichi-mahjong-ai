"""Freeze East/South mixing weights using the rank predictor's validation games."""
import hashlib

import numpy as np
import torch

from train_round_rank import ROOT, RUNS, REWARD, read_game


@torch.inference_mode()
def calibrate(net):
    # Reproduce datasets(42)'s per-run validation split without opening the test corpus.
    rng = np.random.default_rng(42)
    errors = {'E': [], 'S': []}
    identities = []
    for run in RUNS:
        paths = sorted((ROOT / 'rl_runs' / run / 'traces').glob('game_*.json'))
        for index in rng.permutation(len(paths))[:len(paths) // 5]:
            path = paths[index]
            seed, seat, rank, hands = read_game(path)
            identities.append((run, seed, seat))
            features = torch.tensor([x for x, _ in hands], dtype=torch.float32)
            estimates = net(features).softmax(1).numpy() @ REWARD
            # At the final boundary the training code already uses the observed rank.
            for (_, bucket), estimate in zip(hands[:-1], estimates[1:], strict=True):
                wind = 'ESWN'[bucket // 5]
                if wind in errors:
                    errors[wind].append(float((estimate - REWARD[rank]) ** 2))
    if len(identities) != 144 or len({s for _, s, _ in identities}) != 144 or not all(errors.values()):
        raise ValueError('Expected the original 144 distinct validation games and both winds')
    mse = {wind: float(np.mean(values)) for wind, values in errors.items()}
    if not all(np.isfinite(list(mse.values()))):
        raise ValueError('Non-finite calibration error')
    weights = dict.fromkeys('ESWN', 0.5)
    if mse['E'] != mse['S']:
        better, worse = sorted(mse, key=mse.get)
        weights.update({better: 0.75, worse: 0.25})
    return dict(games=len(identities), split_seed=42, validation_ids_sha256=hashlib.sha256(
        repr(identities).encode()).hexdigest(), nonterminal_hands={k: len(v) for k, v in errors.items()},
        next_boundary_mse=mse, prediction_weight=weights)


def mixed_updater_inputs(trajectory, terminal, ends, weights):
    # The frozen parent PPO updater computes (terminal + input)/2. Supply its
    # equivalent input to get terminal + w*(end-terminal), preserving all other
    # operations and the critic's true-terminal target.
    adjusted = []
    for (state, _, _), end in zip(trajectory, ends, strict=True):
        wind_bits = state.global_state[12:16]
        if np.count_nonzero(wind_bits) != 1 or wind_bits.max() != 1:
            raise ValueError('Invalid round wind in public observation')
        w = weights['ESWN'[int(np.argmax(wind_bits))]]
        adjusted.append(terminal + 2 * w * (end - terminal))
    return adjusted
