"""Read-only validation inference for completed Dropout run; no training.

Reuses the frozen old corpus and existing suit transform. Writes only in this
new analysis directory. Top-k is a conditional tile-ranking diagnostic; the
primary metric still requires the final legal action to be a discard.
"""
import csv
import itertools
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tenhou_pipeline import ShardCache, array_batches
from train_tenhou_imitation import permute_suits
from v6_common import corpus
from v6_policy import FORMAT, forward_policy, load_checkpoint
from v4_statistics import sha256

OUT = Path(__file__).resolve().parent
RUN = ROOT / 'v6_20261030/regularization_20261031/D_dropout010_20261030_restart'


def rate(hits, selected):
    n = int(selected.sum())
    return dict(numerator=int(hits[selected].sum()), denominator=n,
                value=float(hits[selected].mean()) if n else None)


def summarize(p):
    discard = p['kind'] == 0
    correct = (p['pred_kind'] == 0) & (p['pred_tile'] == p['true_tile'])
    exact = p['pred'] == p['label']
    opportunity = p['opportunity']
    riichi = p['kind'] == 5
    predicted_riichi = p['pred_kind'] == 5
    groups = dict(all_discards=discard, tegiri=discard & ~p['drawn'],
                  tsumogiri=discard & p['drawn'],
                  own_riichi=discard & p['own_riichi'],
                  not_own_riichi=discard & ~p['own_riichi'],
                  opponent_riichi=discard & p['opponent_riichi'],
                  no_opponent_riichi=discard & ~p['opponent_riichi'],
                  multi_tile_choice=discard & (p['tile_options'] > 1))
    return dict(discard_tile=rate(correct, discard), discard_exact=rate(exact, discard),
                all_action_exact=rate(exact, np.ones(len(discard), dtype=bool)),
                pure_discard_tile=rate(correct, p['pure']),
                riichi_recall=rate(predicted_riichi, opportunity & riichi),
                riichi_precision=rate(riichi, predicted_riichi),
                decline_recall=rate(p['pred_kind'] == 0, opportunity & discard),
                nll=float(p['loss'].mean()),
                groups={k: dict(tile=rate(correct, s), errors=int((~correct & s).sum()),
                                conditional_tile_top1=rate(p['tile_rank'] <= 1, s),
                                conditional_tile_top2=rate(p['tile_rank'] <= 2, s),
                                conditional_tile_top3=rate(p['tile_rank'] <= 3, s))
                        for k, s in groups.items()})


def main():
    torch.set_num_threads(2)
    started = time.perf_counter()
    history = json.loads((RUN / 'history.json').read_text('utf-8'))
    run_report = json.loads((RUN / 'report.json').read_text('utf-8'))
    assert run_report['training_complete'] is True and len(history) == 40
    sets, _ = corpus(ROOT / 'tenhou_data_v2')
    checkpoint = RUN / 'best_diagnostic_primary.pth'
    before_hash = sha256(checkpoint)
    model, metadata = load_checkpoint(checkpoint, expected_format=FORMAT)
    assert metadata['epoch'] == 21
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model.to(device).eval()
    columns = {'single': {}, 'suit_average': {}}
    permutations = list(itertools.permutations(range(3)))
    with torch.inference_mode():
        for batch_index, (inputs, labels, kinds, identities) in enumerate(array_batches(
                ROOT / 'tenhou_data_v2', sets['validation'], batch_size=256,
                cache=ShardCache(256 * 1024**2), identities=True)):
            # Transform on CPU, just as the existing training augmentation does.
            actions, mask = inputs[2:]
            row = torch.arange(len(labels))
            true = actions[row, labels]
            candidate_kind = actions[:, :, :12].argmax(-1)
            candidate_tile = actions[:, :, 12:46].argmax(-1)
            discard_mask = mask & (candidate_kind == 0)
            present = ((actions[:, :, :12] == 1) & mask[:, :, None]).any(1)
            tile_options = torch.stack([
                (discard_mask & (candidate_tile == t)).any(-1) for t in range(34)], -1).sum(-1)
            shared = dict(label=labels.numpy(), kind=kinds.numpy(),
                true_tile=true[:, 12:46].argmax(-1).numpy(), drawn=(true[:, 82] == 1).numpy(),
                own_riichi=(inputs[1][:, 4] == 1).numpy(),
                opponent_riichi=(inputs[1][:, 5:8] == 1).any(-1).numpy(),
                tile_options=tile_options.numpy(),
                pure=(present[:, 0] & (present.sum(-1) == 1)).numpy(),
                opportunity=(present[:, 0] & present[:, 5]).numpy(),
                game_id=np.array([x[0] for x in identities]),
                decision=np.array([x[1] for x in identities]))
            probabilities = []
            for permutation in permutations:
                transformed = permute_suits(inputs, list(permutation))
                assert torch.equal(transformed[3], mask)
                assert torch.equal(transformed[2][:, :, :12], actions[:, :, :12])
                assert torch.equal(transformed[2][row, labels, 81:], true[:, 81:])
                _, logits, _ = forward_policy(model, tuple(x.to(device) for x in transformed))
                probabilities.append(logits.double().softmax(-1).cpu())
            for method, probability in [('single', probabilities[0]),
                                         ('suit_average', torch.stack(probabilities).mean(0))]:
                prediction = probability.argmax(-1)
                tile_scores = torch.stack([probability.masked_fill(
                    ~(discard_mask & (candidate_tile == t)), -1).max(-1).values
                    for t in range(34)], -1)
                tile_order = tile_scores.argsort(-1, descending=True)
                ranks = (tile_order == torch.from_numpy(shared['true_tile'])[:, None]).long().argmax(-1) + 1
                values = dict(shared, pred=prediction.numpy(),
                    pred_kind=candidate_kind[row, prediction].numpy(),
                    pred_tile=candidate_tile[row, prediction].numpy(),
                    loss=-probability[row, labels].log().numpy(), tile_rank=ranks.numpy())
                for key, value in values.items():
                    columns[method].setdefault(key, []).append(value)
            if batch_index % 40 == 0:
                print(f'validation batch={batch_index}; inference only', flush=True)
    predictions = {m: {k: np.concatenate(v) for k, v in d.items()} for m, d in columns.items()}
    assert len(predictions['single']['label']) == 39716
    reports = {m: summarize(p) for m, p in predictions.items()}
    expected = history[20]['evaluation']
    for key in ['discard_tile', 'discard_exact', 'pure_discard_tile', 'all_action_exact']:
        assert reports['single'][key] == expected[key], (key, reports['single'][key], expected[key])
    assert abs(reports['single']['nll'] - expected['nll']) < 1e-9
    assert sha256(checkpoint) == before_hash
    assert all(x.grad is None for x in model.parameters())
    p = predictions['single']
    games, game_index = np.unique(p['game_id'], return_inverse=True)
    selected = p['kind'] == 0
    denominator = np.bincount(game_index, weights=selected)
    per_game = []
    for method in predictions:
        x = predictions[method]
        hit = selected & (x['pred_kind'] == 0) & (x['pred_tile'] == x['true_tile'])
        per_game.append(np.bincount(game_index, weights=hit))
    rng = np.random.default_rng(20261031)
    sampled = rng.integers(len(games), size=(5000, len(games)))
    deltas = (per_game[1][sampled].sum(1) - per_game[0][sampled].sum(1)) / denominator[sampled].sum(1)
    report = dict(checkpoint=str(checkpoint), checkpoint_sha256=before_hash,
        epoch=21, formal_training_started=False, optimizer_updates=0,
        data='tenhou_data_v2', split='development_validation', games=len(games), decisions=39716,
        reports=reports, suit_averaging=dict(permutations=permutations,
            operation='uniform mean of six legal-candidate softmax distributions; candidate order preserved',
            inference_forward_multiplier=6,
            delta=float((per_game[1].sum()-per_game[0].sum())/denominator.sum()),
            paired_game_bootstrap_95ci=np.quantile(deltas, [.025,.975]).tolist(),
            bootstrap_replicates=5000, seed=20261031,
            limits='development data, single seed and date; not a blind-test or playing-strength result'),
        checks=dict(primary_metrics_exactly_reproduced=True, checkpoint_unchanged=True,
                    no_gradients=True), device=device, seconds=time.perf_counter()-started)
    (OUT / 'diagnostics.json').write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    for method, p in predictions.items():
        np.savez_compressed(OUT / f'{method}_diagnostics.npz', **p)
    with (OUT / 'learning_curves.csv').open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.writer(f)
        writer.writerow(['epoch','discard_tile','pure_discard_tile','nll','discard_nll','train_all_ce','train_riichi_bce','riichi_recall','riichi_precision','r_std','failed_guards'])
        for x in history:
            e=x['evaluation']
            writer.writerow([x['epoch'],e['discard_tile']['value'],e['pure_discard_tile']['value'],e['nll'],e['discard_nll'],x['train_terms']['all']['value'],x['train_terms']['riichi']['value'],e['riichi']['recall']['value'],e['riichi']['precision']['value'],e['opportunity']['r_std'],';'.join(x['guardrails']['failed'])])
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    main()
