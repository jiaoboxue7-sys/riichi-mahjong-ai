"""Unified final-choice evaluator for explicit v1/v2 checkpoints; development validation."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from full_policy import FORMAT as V1, KINDS
from tenhou_pipeline import ShardCache, array_batches
from v4_statistics import write_identified, sha256
from v6_common import corpus, new_output, write_json, BASELINE_SHA, MANIFEST_SHA
from v6_losses import supervision
from v6_policy import FORMAT, V6Policy, forward_policy, windows, FEATURE_V1, load_checkpoint


def ratio(n, d):
    return {'numerator': int(n), 'denominator': int(d), 'value': float(n / d) if d else None}


def classification(matrix, names):
    result = {}
    for i, name in enumerate(names):
        tp, support, predicted = int(matrix[i, i]), int(matrix[i].sum()), int(matrix[:, i].sum())
        result[name] = dict(precision=ratio(tp, predicted), recall=ratio(tp, support),
                            f1=ratio(2 * tp, support + predicted))
    return result


def summarize(p):
    kind, pred = p['kind'], p['pred_kind']
    exact, discard = p['exact'], kind == 0
    tile_correct = discard & (pred == 0) & (p['true_tile'] == p['pred_tile'])
    supervised = p['opportunity'] & ((kind == 0) | (kind == 5))
    opportunity_matrix = np.zeros((2, 3), dtype=int)
    pred_class = np.where(pred == 5, 0, np.where(pred == 0, 1, 2))
    for row, true_kind in enumerate((5, 0)):
        opportunity_matrix[row] = np.bincount(pred_class[supervised & (kind == true_kind)], minlength=3)
    other_window = p['opportunity'] & ~supervised
    call_true = p['call'] & np.isin(kind, [1, 2, 7])
    call_matrix = np.zeros((3, 4), dtype=int)
    call_pred = np.full(len(pred), 3)
    for i, k in enumerate((1, 2, 7)):
        call_pred[pred == k] = i
    for i, k in enumerate((1, 2, 7)):
        call_matrix[i] = np.bincount(call_pred[call_true & (kind == k)], minlength=4)
    stats = classification(call_matrix, ['chi', 'pon', 'pass'])
    # Macro F1 uses 0 for undefined class F1, with support reported explicitly.
    macro = sum(x['f1']['value'] or 0. for x in stats.values()) / 3
    weights = p['sample_weight'].astype(np.float64)
    result = dict(schema='v6-evaluation-v1', split='development_validation',
        zero_denominator='ratio value=null; undefined class F1 contributes 0 to macro; no sample deletion',
        all_action_exact=ratio(exact.sum(), len(kind)),
        discard_exact=ratio(exact[discard].sum(), discard.sum()),
        discard_tile=ratio(tile_correct.sum(), discard.sum()),
        pure_discard_tile=ratio(tile_correct[p['pure_discard']].sum(), p['pure_discard'].sum()),
        conditional_discard_exact_diagnostic=ratio(p['conditional_exact'][discard].sum(), discard.sum()),
        discard_nll=float(p['discard_loss'][discard].mean()) if discard.any() else None,
        nll=float(p['loss'].astype(np.float64).mean()),
        weighted_nll=float((p['loss'].astype(np.float64) * weights).sum() / weights.sum()),
        nll_terms=dict(ordinary={'numerator':float(p['loss'].astype(np.float64).sum()),'denominator':len(kind)},
            weighted={'numerator':float((p['loss'].astype(np.float64)*weights).sum()),'denominator':float(weights.sum())},
            discard={'numerator':float(p['discard_loss'][discard].sum()),'denominator':int(discard.sum())}),
        riichi=dict(rows=['riichi', 'decline'], columns=['riichi', 'decline', 'other'],
            matrix=opportunity_matrix.tolist(), support=int(supervised.sum()),
            recall=ratio(opportunity_matrix[0, 0], opportunity_matrix[0].sum()),
            precision=ratio(((kind == 5) & (pred == 5)).sum(), (pred == 5).sum()),
            decline_recall=ratio(opportunity_matrix[1, 1], opportunity_matrix[1].sum()),
            other_human_count=int(other_window.sum()),
            other_human_predictions=np.bincount(pred_class[other_window], minlength=3).tolist()),
        response=dict(rows=['chi', 'pon', 'pass'], columns=['chi', 'pon', 'pass', 'other'],
            matrix=call_matrix.tolist(), window_count=int(p['call'].sum()),
            included_count=int(call_true.sum()), human_other_count=int((p['call'] & ~call_true).sum()),
            human_other_predictions=np.bincount(pred[p['call'] & ~call_true], minlength=12).tolist(),
            by_class=stats, macro_f1=macro),
        action_counts={k: {'human': int((kind == i).sum()), 'predicted': int((pred == i).sum()),
                          'exact': int(exact[kind == i].sum())} for i, k in enumerate(KINDS)},
        discard_variants={})
    for name, condition in [('red', p['true_red']), ('ordinary', ~p['true_red']),
                            ('tsumogiri', p['true_drawn']), ('tegiri', ~p['true_drawn'])]:
        subset = discard & condition
        result['discard_variants'][name] = dict(exact=ratio(exact[subset].sum(), subset.sum()),
                                                tile=ratio(tile_correct[subset].sum(), subset.sum()))
    opportunity = p['opportunity']
    result['opportunity'] = dict(windows=int(opportunity.sum()), human_riichi=int((opportunity & (kind == 5)).sum()),
        human_discard=int((opportunity & (kind == 0)).sum()), human_other=int(other_window.sum()),
        final_softmax_riichi_mean=float(p['final_riichi_probability'][opportunity].mean()) if opportunity.any() else None,
        predicted_riichi=ratio((opportunity & (pred == 5)).sum(), opportunity.sum()))
    if p['has_aux'].any():
        r = p['r'][opportunity]
        result['opportunity'].update(r_mean=float(r.mean()) if len(r) else None,
            r_std=float(r.std()) if len(r) else None,
            auxiliary_sigmoid_mean=float(p['auxiliary_probability'][opportunity].mean()) if len(r) else None)
        # Supervision uses riichi/discard only; human kan/win still uses the
        # inference bias but never contributes to this binary diagnostic.
        r_supervised = p['r'][supervised].astype(np.float64)
        target = (kind[supervised] == 5).astype(np.float64)
        numerator = float((np.logaddexp(0., r_supervised) - target * r_supervised).sum())
        result['opportunity']['auxiliary_bce'] = dict(numerator=numerator, denominator=int(supervised.sum()),
            value=numerator / int(supervised.sum()) if supervised.any() else None)
    return result


def score_batches(model, batches, weights, device):
    columns = {}
    model.eval()
    with torch.inference_mode():
        for inputs, labels, kinds, *_ in batches:
            inputs = tuple(x.to(device) for x in inputs)
            labels, kinds = labels.to(device), kinds.to(device)
            actions, mask = inputs[2:]
            subsets, actual_kinds = supervision(actions, mask, labels)
            if not torch.equal(actual_kinds, kinds):
                raise ValueError('Kind disagrees with true candidate')
            _, logits, r = forward_policy(model, inputs)
            pred = logits.argmax(-1)
            row = torch.arange(len(labels), device=device)
            true_features, pred_features = actions[row, labels], actions[row, pred]
            pred_kinds = pred_features[:, :12].argmax(-1)
            _, opportunity, call = windows(actions, mask, schema=FEATURE_V1)
            dmask = mask & (actions[:, :, 0] == 1)
            has_discard = dmask.any(-1)
            conditional = torch.full_like(labels, -1)
            dloss = logits.new_zeros(len(labels), dtype=torch.float64)
            conditional[has_discard] = logits[has_discard].masked_fill(~dmask[has_discard], -torch.inf).argmax(-1)
            true_discard = subsets['discard']
            dloss[true_discard] = F.cross_entropy(logits[true_discard].double().masked_fill(
                ~dmask[true_discard], -torch.inf), labels[true_discard], reduction='none')
            loss = F.cross_entropy(logits.double(), labels, reduction='none')
            probs = logits.double().softmax(-1)
            batch = dict(label=labels, pred_index=pred, kind=kinds, pred_kind=pred_kinds,
                exact=pred == labels, loss=loss, sample_weight=weights.to(device)[kinds],
                true_tile=true_features[:, 12:47].argmax(-1), pred_tile=pred_features[:, 12:47].argmax(-1),
                true_red=true_features[:, 81].bool(), true_drawn=true_features[:, 82].bool(),
                pure_discard=(dmask | ~mask).all(-1), opportunity=opportunity, call=call,
                conditional_exact=conditional == labels, discard_loss=dloss, r=r,
                has_aux=torch.full_like(opportunity, isinstance(model, V6Policy)),
                auxiliary_probability=r.sigmoid(),
                final_riichi_probability=(probs * (actions[:, :, 5] == 1) * mask).sum(-1))
            for key, value in batch.items():
                columns.setdefault(key, []).append(value.cpu().numpy())
    if not columns:
        raise ValueError('Cannot score empty batches')
    predictions = {k: np.concatenate(v) for k, v in columns.items()}
    return {'report': summarize(predictions), 'predictions': predictions}


def guardrails(report):
    values = {'discard_exact': (report['discard_exact']['value'], .7255),
              'pure_discard_tile': (report['pure_discard_tile']['value'], .7463),
              'decline_recall': (report['riichi']['decline_recall']['value'], .70),
              'riichi_recall': (report['riichi']['recall']['value'], .90),
              'riichi_precision': (report['riichi']['precision']['value'], .65)}
    failed = [k for k, (value, minimum) in values.items() if value is None or value < minimum]
    return {'passed': not failed, 'failed': failed,
            'primary_target_met': (report['discard_tile']['value'] or 0) >= .7440,
            'primary_target': .7440}


def selection_key(report):
    return report['discard_tile']['value'] or 0., -(report['discard_nll'] if report['discard_nll'] is not None else float('inf'))


def posthoc(report, a_report):
    if a_report is None:
        raise ValueError('Posthoc acceptance requires an explicit trained A-arm report')
    cfg = a_report.get('config', {})
    own = report.get('config', {})
    if report.get('training_complete') is not True or own.get('epochs') != 40:
        raise ValueError('Candidate must also be a completed 40-epoch run for posthoc acceptance')
    if (cfg.get('arm') != 'A' or cfg.get('initialization') != 'from scratch'
            or a_report.get('training_complete') is not True or cfg.get('epochs') != 40):
        raise ValueError('Reference must be a completed 40-epoch A arm, not v5/smoke')
    for key in ('seed', 'dataset_manifest_sha256', 'effective_batch', 'suit_plan', 'shuffle_plan'):
        if cfg.get(key) is None or cfg.get(key) != own.get(key):
            raise ValueError(f'A-arm comparison protocol mismatch: {key}')
    for key, default in [('protocol', 'v6-original-v1'), ('block_dropout', 0.), ('riichi_head_dropout', 0.)]:
        if cfg.get(key, default) != own.get(key, default):
            raise ValueError(f'A-arm regularization protocol mismatch: {key}')
    for key in ('updates',):
        if report.get(key) != a_report.get(key):
            raise ValueError('A-arm update budgets differ')
    metrics = report['evaluation']
    delta = metrics['response']['macro_f1'] - a_report['evaluation']['response']['macro_f1']
    return dict(accepted=guardrails(metrics)['passed'] and guardrails(metrics)['primary_target_met'] and delta >= -.01,
                response_macro_f1_difference=delta, maximum_decrease=.01)


def verify_baseline(report, metadata):
    expected = {'all_action_exact': (30679, 39716), 'discard_exact': (22089, 30446),
                'discard_tile': (22195, 30446), 'pure_discard_tile': (21681, 29445),
                'conditional_discard_exact_diagnostic': (22345, 30446)}
    differences = {}
    for key, (n, d) in expected.items():
        if (report[key]['numerator'], report[key]['denominator']) != (n, d):
            differences[key] = {'expected': [n, d], 'actual': report[key]}
    checks = {'riichi_recall': (report['riichi']['recall'], (442, 467)),
              'riichi_precision': (report['riichi']['precision'], (442, 772)),
              'decline_recall': (report['riichi']['decline_recall'], (481, 812))}
    for key, (actual, expected_pair) in checks.items():
        if (actual['numerator'], actual['denominator']) != expected_pair:
            differences[key] = {'expected': expected_pair, 'actual': actual}
    for key, target in [('nll', .6049409868950354), ('weighted_nll', .4943340762212873)]:
        if abs(report[key] - target) > 1e-6:
            differences[key] = {'expected': target, 'actual': report[key]}
    if metadata.get('epoch') != 14:
        differences['epoch'] = metadata.get('epoch')
    if report['opportunity']['windows'] != 1304 or report['response']['window_count'] != 8268:
        differences['windows'] = {'opportunity': report['opportunity'], 'response': report['response']}
    return {'passed': not differences, 'differences': differences, 'nll_tolerance': 1e-6}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--schema', choices=[V1, FORMAT], required=True)
    parser.add_argument('--data', type=Path, default=Path('tenhou_data_v2'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cuda')
    parser.add_argument('--baseline', action='store_true')
    parser.add_argument('--posthoc-a', type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    sets, weights = corpus(args.data)
    model, metadata = load_checkpoint(args.checkpoint, expected_format=args.schema,
                                     expected_sha256=BASELINE_SHA if args.baseline else None)
    output = new_output(args.output)
    scored = score_batches(model.to(args.device), array_batches(args.data, sets['validation'],
                           cache=ShardCache(256 * 1024**2)), torch.tensor(weights), args.device)
    report = dict(evaluation=scored['report'], checkpoint=str(args.checkpoint),
                  checkpoint_sha256=sha256(args.checkpoint), metadata=metadata,
                  validation_use='开发验证；非盲测', config=metadata.get('config', {}),
                  updates=metadata.get('updates'), training_complete=metadata.get('training_complete', False),
                  dataset_manifest_sha256=MANIFEST_SHA)
    if args.baseline:
        report['baseline_reproduction'] = verify_baseline(scored['report'], metadata)
    if args.posthoc_a:
        report['posthoc'] = posthoc(report, json.loads(args.posthoc_a.read_text('utf-8')))
    write_identified(output / 'predictions.npz', scored, args.data, sets['validation'],
                     args.checkpoint, 'validation', weights)
    write_json(output / 'report.json', report)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if args.baseline and not report['baseline_reproduction']['passed']:
        raise SystemExit('Baseline mismatch; evidence preserved in report.json')


if __name__ == '__main__':
    main()
